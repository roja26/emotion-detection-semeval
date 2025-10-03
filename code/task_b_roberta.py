import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
import re

df = pd.read_csv("preprocessed_intense_dataset.csv")

label_columns = ['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise']

# save the cleaned data
df.to_csv('preprocessed_intense_data.csv', index=False)


import torch
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaModel

# Load the RoBERTa tokenizer
tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

# Custom Dataset class using RoBERTa tokenizer
class MultilabelTextDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=128):
        self.texts = dataframe['clean_text'].tolist()
        self.labels = dataframe[label_columns].values
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # Tokenize the text using RoBERTa tokenizer
        encoded = self.tokenizer(
            self.texts[idx],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        # Extract input_ids and attention_mask
        input_ids = encoded['input_ids'].squeeze()  # Remove batch dimension
        attention_mask = encoded['attention_mask'].squeeze()

        # Convert labels to tensor
        temp_labels = torch.tensor(self.labels[idx], dtype=torch.float32)
        labels = torch.zeros(5,4)
        # each item in label is an ordinal value, convert it to a one-hot vector
        OUTPUT_DIM = 4
        for i in range(5):
            labels[i] = torch.nn.functional.one_hot(temp_labels[i].to(torch.int64), num_classes=OUTPUT_DIM)
        
        # make sure labels is a float tensor
        labels = labels.type(torch.FloatTensor)

        return input_ids, attention_mask, labels
    
class TestDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=128):
        self.texts = dataframe['clean_text'].tolist()
        self.labels = dataframe[label_columns].values
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # Tokenize the text using RoBERTa tokenizer
        encoded = self.tokenizer(
            self.texts[idx],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        # Extract input_ids and attention_mask
        input_ids = encoded['input_ids'].squeeze()  # Remove batch dimension
        attention_mask = encoded['attention_mask'].squeeze()

        return input_ids, attention_mask


batch_size = 16
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# Create training and testing datasets
train_dataset = MultilabelTextDataset(train_df, tokenizer=tokenizer)
test_dataset = MultilabelTextDataset(test_df, tokenizer=tokenizer)

train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

class BaselineModel(torch.nn.Module):
    def __init__(self, num_labels, device, num_emotions=5, hidden_size=None):
        super(BaselineModel, self).__init__()
        self.roberta = RobertaModel.from_pretrained('roberta-base')
        
        self.roberta = self.roberta.to(device)
        
        if hidden_size is None:
            hidden_size = self.roberta.config.hidden_size
        
        self.classifiers = [
            torch.nn.Linear(hidden_size, num_labels).to(device) for _ in range(num_emotions)
        ]
        
        self.logits = None

    def forward(self, input_ids, attention_mask):
        # Extract features from RoBERTa
        features = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        # Get the last hidden state
        last_hidden_state = features['pooler_output']
        
        # Feed the last hidden state to each classifier
        logits = [classifier(last_hidden_state) for classifier in self.classifiers]
        
        self.logits = torch.stack(logits, dim=1)
        
        return self.logits
    
    def get_softmax(self):
        return torch.nn.functional.softmax(self.logits, dim=-1)

# training loop
from tqdm.auto import tqdm, trange

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0

    for batch in tqdm(dataloader, desc='Training'):
        # Unpack the data
        input_ids, attention_mask, labels = batch
        input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)

        # Zero the gradients
        optimizer.zero_grad()

        # Forward pass
        logits = model(input_ids, attention_mask)
        
        loss = criterion(logits, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

def val_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in dataloader:
            # Unpack the data
            input_ids, attention_mask, labels = batch
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)

            # Forward pass
            logits = model(input_ids, attention_mask)
            
            loss = criterion(logits, labels)

            total_loss += loss.item()

    return total_loss / len(dataloader)

def train(model, train_dataloader, optimizer, criterion, device, num_epochs=10):
    for epoch in trange(num_epochs, desc='Epoch'):
        loss = train_epoch(model, train_dataloader, optimizer, criterion, device)
        print(f"Epoch {epoch + 1} Loss: {loss:.4f}")
        
        # # val
        # val_loss = val_epoch(model, test_dataloader, criterion, device)
        # print(f"Epoch {epoch + 1} Val Loss: {val_loss:.4f}")
        
def test(model, test_dataloader, device):
    model.eval()
    predictions = []

    with torch.no_grad():
        for batch in test_dataloader:
            # Unpack the data
            input_ids, attention_mask, _ = batch
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)

            # Forward pass
            logits = model(input_ids, attention_mask)
            softmax = model.get_softmax()
            predictions.extend(torch.argmax(softmax, dim=-1).cpu().numpy())
            
    return predictions

device = torch.device('mps')
model = BaselineModel(num_labels=4, num_emotions=5, device=device)

model.to(device)

# Define optimizer and loss function
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
criterion = torch.nn.CrossEntropyLoss()

train(model, train_dataloader, optimizer, criterion, device, num_epochs=4)


predictions = test(model, test_dataloader, device)

predictions = np.array(predictions)

# calc jaccard, f1, precision, recall, classification report
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, jaccard_score
from scipy.stats import pearsonr

# Calculate Pearson correlation
def pearson_corr(y_true, y_pred):
    pearson_corr = []
    for i in range(5):
        corr, _ = pearsonr(y_true[:, i], y_pred[:, i])
        pearson_corr.append(corr)
        
    avg_pearson_corr = np.mean(pearson_corr)
    return pearson_corr, avg_pearson_corr

pr, avg_pr = pearson_corr(test_df[label_columns].values, predictions)

print("Pearson Correlation:")
for i, emotion in enumerate(label_columns):
    print(f"{emotion}: {pr[i]:.4f}")
print(f"Avg: {avg_pr:.4f}")

def test_dev(model, test_dataloader, device):
    model.eval()
    predictions = []

    with torch.no_grad():
        for batch in test_dataloader:
            # Unpack the data
            input_ids, attention_mask = batch
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)

            # Forward pass
            logits = model(input_ids, attention_mask)
            softmax = model.get_softmax()
            predictions.extend(torch.argmax(softmax, dim=-1).cpu().numpy())
            
    return predictions

test_df = pd.read_csv('public_data/dev/track_b/eng_b.csv')
test_df['clean_text'] = test_df['text'].apply(preprocess_text)
test_data = TestDataset(test_df, tokenizer=tokenizer)

test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

predictions = test_dev(model, test_dataloader, device)

predictions = np.array(predictions)

# get the id and the predictions and concatenate them into 1 df
id_df = test_df['id']

# convert the predictions to a dataframe
pred_df = pd.DataFrame(predictions, columns=label_columns)

# concatenate the id and the predictions
final_df = pd.concat([id_df, pred_df], axis=1)

# save the final df to a csv
final_df.to_csv("pred_eng_b.csv", index=False)


