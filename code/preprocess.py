import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re

# Download stopwords
nltk.download('stopwords')
nltk.download('punkt')

# Load dataset
df = pd.read_csv('public_data/train/track_a/eng.csv')

# Preprocessing function for text
def preprocess_text(text):
    # Lowercase text
    text = text.lower()
    # Remove punctuation and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Tokenize text
    tokens = word_tokenize(text)
    
    # remove articles
    tokens = [word for word in tokens if word not in ['a', 'an', 'the']]
    
    # Remove stopwords
    # stop_words = set(stopwords.words('english'))
    # tokens = [word for word in tokens if word not in stop_words]
    # Join tokens back to string
    return ' '.join(tokens)

# Apply preprocessing to 'text' column
df['clean_text'] = df['text'].apply(preprocess_text)

# Preprocessing labels (convert to NumPy array)
label_columns = ['Anger', 'Fear', 'Joy', 'Sadness', 'Surprise']
labels = df[label_columns].values

df['text_length'] = df['clean_text'].apply(lambda x: len(x.split()))

df.to_csv('preprocessed_multilabel_dataset.csv', index=False)
