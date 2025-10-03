import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW
from transformers import get_scheduler
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import seaborn as sns
from sklearn.preprocessing import normalize
from matplotlib.colors import to_hex

texting_df = pd.read_parquet("hf://datasets/dair-ai/emotion/unsplit/train-00000-of-00001.parquet")
label_columns = ['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise']

id_to_label = {
    0: "Sadness",
    1: "Joy",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

df_og = pd.read_csv('/kaggle/input/semeval-task-11/preprocessed_multilabel_dataset.csv')
label_columns = ['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise']

df_ext = pd.read_csv('/kaggle/input/semeval-extension/preprocessed_tweets.csv')
df_ext['text'], df_ext['clean_text'] = df_ext['clean_text'], df_ext['text']


df = pd.concat([df_og, df_ext])


# Custom Dataset class using RoBERTa tokenizer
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

# # PEFT





# Dataset and model configuration
MODEL_NAME = "roberta-base"
MAX_LENGTH = 128
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 5e-4
PATIENCE = 3  # Early stopping patience

# Define tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
base_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(label_columns)  # Ensure num_labels matches dataset
)

# LoRA configuration and wrapping the model
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    bias="none",
    task_type="SEQ_CLS",
)
model = get_peft_model(base_model, peft_config)

# Load and split the dataset (assuming dataframe with "clean_text" and label_columns defined)
train_df, test_df = train_test_split(df, test_size=0.1, random_state=42)

# Prepare dataset and dataloaders
train_dataset = MultilabelTextDataset(train_df, tokenizer, max_length=MAX_LENGTH)
val_dataset = MultilabelTextDataset(test_df, tokenizer, max_length=MAX_LENGTH)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# Define optimizer and learning rate scheduler
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
num_training_steps = len(train_loader) * EPOCHS
lr_scheduler = get_scheduler(
    "linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Training loop
def train(model, train_loader, optimizer, lr_scheduler):
    model.train()
    total_loss = 0
    for input_ids, attention_mask, labels in tqdm(train_loader):
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        total_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        lr_scheduler.step()

    avg_loss = total_loss / len(train_loader)
    return avg_loss

# Evaluation loop
def evaluate(model, val_loader):
    model.eval()
    all_labels = []
    all_preds = []
    total_loss = 0

    with torch.no_grad():
        for input_ids, attention_mask, labels in val_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()

            logits = outputs.logits
            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy().astype(int)
            labels = labels.cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels)

    avg_loss = total_loss / len(val_loader)

    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, accuracy, f1, all_labels, all_preds

# Training with Early Stopping
best_val_loss = float("inf")
early_stop_counter = 0
train_losses = []
val_losses = []
lrs = []

for epoch in range(EPOCHS):
    print(f"Epoch {epoch + 1}/{EPOCHS}")
    train_loss = train(model, train_loader, optimizer, lr_scheduler)
    val_loss, accuracy, f1, _, _ = evaluate(model, val_loader)

    # Log metrics
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    lrs.append(optimizer.param_groups[0]['lr'])

    print(f"Train Loss: {train_loss:.4f} | Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.4f} | Validation F1 Score: {f1:.4f}")

    # Save the best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        early_stop_counter = 0
        model.save_pretrained("best_lora_roberta_multilabel")
        tokenizer.save_pretrained("best_lora_roberta_multilabel")
        print("Best model saved!")
    else:
        early_stop_counter += 1

    # Early stopping check
    if early_stop_counter >= PATIENCE:
        print("Early stopping triggered.")
        break

# Plot training and validation loss
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss")
plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.show()



best_model_path = "/kaggle/working/best_lora_roberta_multilabel"

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(best_model_path)

# Load the base model
base_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(label_columns)  # Ensure num_labels matches your task
)

# Recreate the LoRA configuration
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    bias="none",
    task_type="SEQ_CLS",
)

# Wrap the base model with the LoRA configuration
# model = get_peft_model(base_model, peft_config)

# Load the trained weights into the LoRA model
model = PeftModel.from_pretrained(base_model, best_model_path)
model.to(device)
print("Best LoRA-adapted model and tokenizer loaded successfully!")

val_loss, accuracy, f1, _, _ = evaluate(model, val_loader)
print(val_loss, accuracy, f1)

test_df = pd.read_csv('/kaggle/input/devset/eng_a.csv')
dev_dataset = TestDataset(test_df, tokenizer)
dev_dl = DataLoader(dev_dataset, batch_size=64, shuffle=False)

def test(model, dataloader, device):
    model.eval()
    all_preds = []

    with torch.no_grad():
        for input_ids, attention_mask in dataloader:
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
            outputs = model(input_ids, attention_mask)

            preds = torch.sigmoid(outputs.logits) > 0.5
            all_preds.append(preds.cpu())

    all_preds = torch.cat(all_preds)


    return all_preds

preds = test(model, dev_dl, device)

# get the id and the predictions and concatenate them into 1 df
id_df = test_df['id']

# convert the predictions to 0 1
all_preds = np.array(preds).astype(int)

# convert the predictions to a dataframe
pred_df = pd.DataFrame(all_preds, columns=label_columns)

# concatenate the id and the predictions
final_df = pd.concat([id_df, pred_df], axis=1)

# save the final df to a csv

final_df.to_csv("pred_eng_a.csv", index=False)

def evaluate(model, val_loader):
    model.eval()
    all_labels = []
    all_preds = []
    all_logits = []
    total_loss = 0

    with torch.no_grad():
        for input_ids, attention_mask, labels in val_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()

            logits = outputs.logits
            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy().astype(int)
            labels = labels.cpu().numpy()

            all_logits.extend(logits.cpu().numpy())
            all_preds.extend(preds)
            all_labels.extend(labels)

    avg_loss = total_loss / len(val_loader)

    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, accuracy, f1, all_labels, all_logits

val_loss, accuracy, f1, lbls, preds = evaluate(model, val_loader)


def get_datapoint_colors(one_hot_data):
    # Define colors for each label as RGB tuples
    label_colors = {
        0: (255, 0, 0),    # Red
        1: (0, 255, 0),    # Green
        2: (0, 0, 255),    # Blue
        3: (255, 255, 0),  # Yellow
        4: (255, 0, 255)   # Magenta
    }
    label_names = []    
    # To store the output colors
    output_colors = []
    
    for one_hot_vector in one_hot_data:
        # Find indices of labels in the one-hot vector
        present_labels = [i for i, present in enumerate(one_hot_vector) if present == 1]
        label_names.append(present_labels)
        # Compute the average color
        if present_labels:
            avg_color = np.mean([label_colors[label] for label in present_labels], axis=0)
            output_colors.append(to_hex(avg_color / 255.0))  # Convert to hex
        else:
            output_colors.append(to_hex((0, 0, 0)))  # Default to black
    
    return output_colors, label_names

def plot_model_tsne_embeddings(
    model, 
    dataloader, 
    labels=None, 
    colors=None, 
    device="cpu", 
    title="t-SNE Embeddings"
):
    """
    Creates a t-SNE plot of the embeddings from the last hidden state of a model.

    Parameters:
    - model (torch.nn.Module): The model from which embeddings are extracted.
    - dataloader (torch.utils.data.DataLoader): DataLoader providing input_ids, attention_mask, and labels.
    - labels (list or array, optional): Class or category labels for the samples.
    - colors (list of str, optional): Hex color codes for each sample.
    - device (str): The device to run the model on ('cpu' or 'cuda').
    - title (str): Title of the plot.

    Returns:
    - None: Displays the plot.
    """
    model.to(device)
    model.eval()

    # Collect embeddings and labels
    all_embeddings = []
    all_labels = [] if labels is None else labels

    with torch.no_grad():
        for input_ids, attention_mask, batch_labels in val_loader:
            # Unpack the batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            batch_labels = batch_labels.cpu().numpy()
            # Forward pass through the model
            outputs = model.roberta(input_ids=input_ids, attention_mask=attention_mask)
            embeddings = outputs.last_hidden_state[:, 0, :]  # Extract [CLS] token embeddings
            all_embeddings.append(embeddings.cpu().numpy())

            # Collect labels if not provided
            if labels is None:
                all_labels.extend(batch_labels)

    # Combine all embeddings
    all_embeddings = np.concatenate(all_embeddings, axis=0)

    colors, label_idx = get_datapoint_colors(all_labels)

    label_names = []
    for idxs in label_idx:
        lbl = ""
        for idx in idxs:
            lbl += label_columns[idx]
            lbl += ","
        label_names.append(lbl)

    # Reduce dimensionality using t-SNE
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(normalize(all_embeddings))

    # Prepare a DataFrame for Seaborn visualization
    data = {
        "TSNE_1": embeddings_2d[:, 0],
        "TSNE_2": embeddings_2d[:, 1],
        "Labels": label_names,
    }

    # Create colors if not provided
    if colors is None:
        # palette = sns.color_palette("hsv", len(set(data["Labels"])))
        # color_mapping = {label: palette[i] for i, label in enumerate(set(data["Labels"]))}
        data["Color"] = ["cyan" for label in data["Labels"]]
    else:
        if len(colors) != embeddings_2d.shape[0]:
            raise ValueError("The number of colors must match the number of samples in embeddings.")
        data["Color"] = colors

    # Convert to Pandas DataFrame
    import pandas as pd
    df = pd.DataFrame(data)

    # Create the plot
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x="TSNE_1",
        y="TSNE_2",
        hue="Labels",
        palette=colors if colors is None else None,
        style="Labels",
        s=100,
        data=df,
        alpha=0.8,
    )
    plt.title(title, fontsize=16)
    plt.xlabel("t-SNE Dimension 1", fontsize=12)
    plt.ylabel("t-SNE Dimension 2", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{title}.png")
    plt.show()


plot_model_tsne_embeddings(model, train_loader, device="cuda", title="TSNE from train samples")
plot_model_tsne_embeddings(model, val_loader, device="cuda", title="TSNE from val samples")