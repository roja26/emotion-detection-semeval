import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, jaccard_score
from gensim.models import Word2Vec
import nltk
from nltk.tokenize import word_tokenize
from sklearn.utils.class_weight import compute_class_weight
from torch.optim.lr_scheduler import ReduceLROnPlateau

MAX_LEN = 128
BATCH_SIZE = 32  # Reduced batch size
EPOCHS = 15
EMBEDDING_DIM = 300
HIDDEN_DIM = 256  # Reduced hidden dim
NUM_LSTM_LAYERS = 2  # Reduced layers
NUM_LABELS = 5
DROPOUT_RATE = 0.2  # Added dropout
LEARNING_RATE = 1e-4  # Reduced learning rate

# Load the train and test datasets
train_data = pd.read_csv("preprocessed_multilabel_dataset.csv")
test_data = pd.read_csv("preprocessed_multilabel_dataset_dev.csv")

# Fill any missing label cells in test data with zeros (since labels are unknown in test)
test_data[['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise']] = test_data[['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise']].fillna(0)

# Convert labels to tensors for training
train_labels = train_data[['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise']].values
train_labels = torch.tensor(train_labels, dtype=torch.float32)

# Use clean_text column for input text processing
train_texts = train_data['clean_text'].fillna("")
test_texts = test_data['clean_text'].fillna("")
test_ids = test_data['id']

# Tokenization and Word2Vec model training
sentences = [word_tokenize(text.lower()) for text in train_texts]
word2vec = Word2Vec(sentences, vector_size=EMBEDDING_DIM, window=5, min_count=1, workers=4)

# Embedding lookup function
def text_pipeline(text):
    tokens = word_tokenize(text.lower())
    vectors = [word2vec.wv[token] if token in word2vec.wv else np.zeros(EMBEDDING_DIM) for token in tokens]
    return vectors[:MAX_LEN]  # Truncate to MAX_LEN

# Pad sequences with zero vectors up to MAX_LEN
def pad_sequence(seq, max_len=MAX_LEN):
    padding = [np.zeros(EMBEDDING_DIM)] * (max_len - len(seq))
    return np.array(seq + padding)[:max_len]

# Dataset class
class EmotionDataset(Dataset):
    def __init__(self, texts, labels=None):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = pad_sequence(text_pipeline(self.texts[idx]))
        if self.labels is not None:
            label = self.labels[idx]
            return torch.tensor(text, dtype=torch.float32), label
        else:
            return torch.tensor(text, dtype=torch.float32)
        
# Split train data into training and validation sets
train_texts, val_texts, train_labels, val_labels = train_test_split(
    train_data['clean_text'], train_labels, test_size=0.2, random_state=42
)

# Create dataset and dataloader for training and testing
train_dataset = EmotionDataset(train_texts.tolist(), train_labels)
val_dataset = EmotionDataset(val_texts.tolist(), val_labels)
test_dataset = EmotionDataset(test_texts.tolist())

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

class ImprovedEmotionLSTM(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super(ImprovedEmotionLSTM, self).__init__()
        
        self.lstm = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers=num_layers, 
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Batch normalization layers
        self.bn1 = nn.BatchNorm1d(hidden_dim * 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        
        # Reduced dropout
        self.dropout = nn.Dropout(dropout)
        
        # Two fully connected layers with skip connection
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, output_dim)
        
        self.relu = nn.ReLU()

    def forward(self, x):
        # Get all LSTM outputs
        lstm_out, (hidden, _) = self.lstm(x)
        
        # Use both last hidden state and max pooling of all outputs
        hidden_cat = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        max_pool, _ = torch.max(lstm_out, dim=1)
        
        # Combine both features
        combined = hidden_cat + max_pool
        
        # Apply batch norm and dropout
        combined = self.bn1(combined)
        combined = self.dropout(combined)
        
        # First dense layer with skip connection
        dense1 = self.relu(self.fc1(combined))
        dense1 = self.bn2(dense1)
        dense1 = self.dropout(dense1)
        
        # Second dense layer
        dense2 = self.relu(self.fc2(dense1))
        dense2 = dense2 + dense1  # Skip connection
        
        # Output layer
        output = self.output(dense2)
        return output
    
def train_improved_model(model, train_loader, val_loader, device, epochs=15):
    # Adjusted class weights calculation
    def get_improved_weights(labels):
        pos_counts = labels.sum(dim=0)
        neg_counts = len(labels) - pos_counts
        weights = torch.sqrt(neg_counts / pos_counts)  # Square root smoothing
        weights = torch.clamp(weights, min=0.5, max=2.0)  # Less extreme clipping
        return weights
    
    # Initialize optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)
    
    # Get class weights
    class_weights = get_improved_weights(train_labels).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
    
    best_val_loss = float('inf')
    best_model = None
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        total_loss = 0
        for batch_idx, (texts, labels) in enumerate(train_loader):
            texts, labels = texts.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(texts)
            loss = criterion(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            
            optimizer.step()
            total_loss += loss.item()
            
        avg_train_loss = total_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for texts, labels in val_loader:
                texts, labels = texts.to(device), labels.to(device)
                outputs = model(texts)
                val_loss += criterion(outputs, labels).item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model = model.state_dict().copy()
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss: {avg_val_loss:.4f}")
        print("Current LR:", optimizer.param_groups[0]['lr'])
        
    # Load best model
    # model.load_state_dict(best_model)
    return model

def predict_with_threshold(model, loader, device):
    model.eval()
    all_preds = []
    
    # Class-specific thresholds (can be tuned)
    thresholds = {
        'Anger': 0.3,    # Lower threshold for minority class
        'Fear': 0.45,    # Keep original for majority class
        'Joy': 0.35,     # Adjusted for better recall
        'Sadness': 0.35, # Adjusted for better recall
        'Surprise': 0.35 # Adjusted for better recall
    }
    
    with torch.no_grad():
        for texts in loader:
            texts = texts.to(device)
            outputs = model(texts)
            probs = torch.sigmoid(outputs)
            
            # Apply different thresholds for each class
            preds = torch.zeros_like(probs)
            for i, (emotion, threshold) in enumerate(thresholds.items()):
                preds[:, i] = (probs[:, i] > threshold).float()
            
            all_preds.append(preds.cpu().numpy())
    
    return np.vstack(all_preds)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ImprovedEmotionLSTM(EMBEDDING_DIM, HIDDEN_DIM, NUM_LABELS, NUM_LSTM_LAYERS, DROPOUT_RATE).to(device)
model = train_improved_model(model, train_loader, val_loader, device)

predictions = predict_with_threshold(model, test_loader, device)

def evaluate_model_test(loader):
    model.eval()
    all_preds = []
    
    with torch.no_grad():
        for texts in loader:
            texts = texts.to(device)
            outputs = model(texts)
            preds = (torch.sigmoid(outputs) > 0.45).cpu().numpy()  # Added sigmoid
            all_preds.append(preds)
    
    return np.vstack(all_preds)

# Save predictions to output CSV
def save_predictions(preds, ids, filename="output.csv"):
    # Convert predictions to binary format (0 or 1)
    preds = preds.astype(int)
    output_df = pd.DataFrame(preds, columns=['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise'])
    output_df.insert(0, 'id', ids)  # Insert 'id' column at the beginning
    output_df.to_csv(filename, index=False)
    print(f"Predictions saved to {filename}")
    
# Optional: Run evaluation and save predictions for test set without metrics
predictions = predict_with_threshold(model, test_loader, device)
save_predictions(predictions, test_ids, "output.csv")

def predict_with_threshold(model, loader, device):
    model.eval()
    all_preds = []
    
    # Class-specific thresholds (can be tuned)
    thresholds = {
        'Anger': 0.3,    # Lower threshold for minority class
        'Fear': 0.45,    # Keep original for majority class
        'Joy': 0.35,     # Adjusted for better recall
        'Sadness': 0.35, # Adjusted for better recall
        'Surprise': 0.35 # Adjusted for better recall
    }
    
    with torch.no_grad():
        for texts, _ in loader:
            texts = texts.to(device)
            outputs = model(texts)
            probs = torch.sigmoid(outputs)
            
            # Apply different thresholds for each class
            preds = torch.zeros_like(probs)
            for i, (emotion, threshold) in enumerate(thresholds.items()):
                preds[:, i] = (probs[:, i] > threshold).float()
            
            all_preds.append(preds.cpu().numpy())
    
    return np.vstack(all_preds)
val_preds = predict_with_threshold(model, val_loader, device)
val_true_labels = val_labels.numpy()

# Calculate metrics for validation set
print("Classification Report:")
print(classification_report(val_true_labels, val_preds, 
                            target_names=['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise'], 
                            zero_division=0))
jaccard = jaccard_score(val_true_labels, val_preds, average="samples")
print(f"Jaccard Score: {jaccard:.4f}")