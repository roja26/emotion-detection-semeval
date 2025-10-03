import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn import BCEWithLogitsLoss
from transformers import RobertaTokenizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from transformers import RobertaModel, RobertaTokenizer


texting_df = pd.read_parquet("hf://datasets/dair-ai/emotion/unsplit/train-00000-of-00001.parquet")
label_columns = ['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise']

id_to_label = {
    0: "Sadness",
    1: "Joy",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

df_og = pd.read_csv('preprocessed_multilabel_dataset.csv')
label_columns = ['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise']

df_ext = pd.read_csv('/kaggle/input/semeval-extension/preprocessed_tweets.csv')
df_ext['text'], df_ext['clean_text'] = df_ext['clean_text'], df_ext['text']


df = pd.concat([df_og, df_ext])


class MultilabelTextDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=128):
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe[label_columns].values
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # Tokenize the text using RoBERTa tokenizer
        encoded = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Extract input_ids and attention_mask
        input_ids = encoded["input_ids"].squeeze()  # Remove batch dimension
        attention_mask = encoded["attention_mask"].squeeze()

        # Convert labels to tensor
        labels = torch.tensor(self.labels[idx], dtype=torch.float32)

        return input_ids, attention_mask, labels



class RoBERTaLSTMClassifier(nn.Module):
    def __init__(self, roberta_model_name: str, lstm_hidden_size: int, num_classes: int, lstm_num_layers: int = 1, dropout: float = 0.3):
        super(RoBERTaLSTMClassifier, self).__init__()
        
        # Load pretrained RoBERTa model
        self.roberta = RobertaModel.from_pretrained(roberta_model_name)
        
        # Freeze RoBERTa parameters if fine-tuning is not desired
        # for param in self.roberta.parameters():
        #     param.requires_grad = True
        
        # Define LSTM layer
        roberta_hidden_size = self.roberta.config.hidden_size
        self.lstm = nn.LSTM(input_size=roberta_hidden_size, 
                            hidden_size=lstm_hidden_size, 
                            num_layers=lstm_num_layers, 
                            batch_first=True, 
                            bidirectional=True)
        
        # Define dropout and classification layers
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * lstm_hidden_size, num_classes)  # Bidirectional LSTM doubles hidden size

    def forward(self, input_ids, attention_mask):
        # Step 1: Pass data through RoBERTa
        roberta_outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = roberta_outputs.last_hidden_state  # Shape: (batch_size, sequence_length, roberta_hidden_size)
        
        # Step 2: Pass through LSTM
        lstm_out, _ = self.lstm(last_hidden_state)  # Shape: (batch_size, sequence_length, 2 * lstm_hidden_size)
        
        # Take the hidden state of the last token for classification
        final_hidden_state = lstm_out[:, -1, :]  # Shape: (batch_size, 2 * lstm_hidden_size)
        
        # Step 3: Apply dropout and classification head
        final_hidden_state = self.dropout(final_hidden_state)
        logits = self.classifier(final_hidden_state)  # Shape: (batch_size, num_classes)
        
        return logits


# Load and split the dataset (assuming dataframe with "clean_text" and label_columns defined)
train_df, test_df = train_test_split(df, test_size=0.1, random_state=42)

# Initialize tokenizer
tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

# Create dataset and dataloader
train_dataset = MultilabelTextDataset(train_df, tokenizer, max_length=128)
test_dataset = MultilabelTextDataset(test_df, tokenizer, max_length=128)

train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Instantiate model
model = RoBERTaLSTMClassifier('roberta-base', lstm_hidden_size=128, num_classes=len(label_columns))
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)

# Define optimizer, scheduler, and loss function
optimizer = Adam(model.parameters(), lr=1e-5)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2, verbose=True)
criterion = BCEWithLogitsLoss()

# Training function
def train(model, dataloader, optimizer, criterion, device, clip_grad=1.0):
    model.train()
    total_loss = 0

    for input_ids, attention_mask, labels in dataloader:
        input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()

        # Clip gradients to avoid exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)

# Evaluation function
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for input_ids, attention_mask, labels in dataloader:
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            total_loss += loss.item()

            preds = torch.sigmoid(logits) > 0.5
            all_labels.append(labels.cpu())
            all_preds.append(preds.cpu())

    all_labels = torch.cat(all_labels)
    all_preds = torch.cat(all_preds)

    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")

    return total_loss / len(dataloader), accuracy, f1, all_labels, all_preds

# Training loop with early stopping
epochs = 20
best_loss = np.inf
early_stop_counter = 0
early_stop_patience = 3  # Stop if no improvement for 3 epochs

for epoch in range(epochs):
    train_loss = train(model, train_dataloader, optimizer, criterion, device)
    val_loss, accuracy, f1, labs, preds = evaluate(model, test_dataloader, criterion, device)

    # Learning rate scheduling based on validation loss
    scheduler.step(val_loss)

    print(f"Epoch {epoch+1}/{epochs}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # Early stopping check
    if val_loss < best_loss:
        best_loss = val_loss
        early_stop_counter = 0
        # Save the model
        torch.save(model.state_dict(), 'best_model.pth')
        print("Model improved and saved.")
    else:
        early_stop_counter += 1
        print(f"No improvement for {early_stop_counter} epochs.")

    if early_stop_counter >= early_stop_patience:
        print("Early stopping triggered.")
        break

# Load the best model after training loop
model.load_state_dict(torch.load('best_model.pth'))
print("Training complete. Best model loaded for evaluation.")

val_loss, accuracy, f1, labs, preds = evaluate(model, test_dataloader, criterion, device)
print(classification_report(labs, preds))

class TestDataset(Dataset):

    def __init__(self, dataframe, tokenizer, max_length=128):
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe[label_columns].values
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):

        # Tokenize the text using RoBERTa tokenizer

        encoded = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Extract input_ids and attention_mask
        input_ids = encoded["input_ids"].squeeze()  # Remove batch dimension
        attention_mask = encoded["attention_mask"].squeeze()
        return input_ids, attention_mask

test_df = pd.read_csv('/kaggle/input/devset/eng_a.csv')
dev_dataset = TestDataset(test_df, tokenizer)
dev_dl = DataLoader(dev_dataset, batch_size=64, shuffle=False)


def test(model, dataloader, device):
    model.eval()
    all_preds = []

    with torch.no_grad():
        for input_ids, attention_mask in dataloader:
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
            logits = model(input_ids, attention_mask)

            preds = torch.sigmoid(logits) > 0.5
            all_preds.append(preds.cpu())

    all_preds = torch.cat(all_preds)


    return all_preds

preds = test(model, dev_dl, device)

id_df = test_df['id']

all_preds = np.array(preds).astype(int)

pred_df = pd.DataFrame(all_preds, columns=label_columns)

final_df = pd.concat([id_df, pred_df], axis=1)

final_df.to_csv("pred_eng_a.csv", index=False)