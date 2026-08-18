"""
Preprocessing Module for Mental Health Sentiment Analysis.
Contains clean_text() matching the training preprocessing pipeline.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Automatically download required NLTK datasets quietly on startup
NLTK_RESOURCES = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']
for resource in NLTK_RESOURCES:
    try:
        nltk.download(resource, quiet=True)
    except Exception as e:
        print(f"Notice: Failed to download NLTK resource '{resource}': {e}")

# Comprehensive Contractions Expansion Dictionary
CONTRACTIONS = {
    "i'm": "i am", "you're": "you are", "he's": "he is", "she's": "she is",
    "it's": "it is", "we're": "we are", "they're": "they are", "i've": "i have",
    "you've": "you have", "we've": "we have", "they've": "they have",
    "i'd": "i would", "you'd": "you would", "he'd": "he would", "she'd": "she would",
    "we'd": "we would", "they'd": "they would", "i'll": "i will", "you'll": "you will",
    "he'll": "he will", "she'll": "she will", "we'll": "we will", "they'll": "they will",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "hasn't": "has not", "haven't": "have not", "hadn't": "had not", "won't": "will not",
    "wouldn't": "would not", "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "cannot", "couldn't": "could not", "shouldn't": "should not", "mightn't": "might not",
    "mustn't": "must not", "that's": "that is", "what's": "what is", "where's": "where is",
    "who's": "who is", "how's": "how is", "let's": "let us", "there's": "there is",
    "aint": "is not", "im": "i am", "dont": "do not", "cant": "cannot", "ive": "i have"
}

def expand_contractions(text: str) -> str:
    """Expand common English contractions in text."""
    words = text.split()
    expanded_words = []
    for word in words:
        lower_word = word.lower()
        if lower_word in CONTRACTIONS:
            expanded_words.append(CONTRACTIONS[lower_word])
        else:
            expanded_words.append(word)
    return " ".join(expanded_words)

# Initialize reusable stop words set and lemmatizer
try:
    STOP_WORDS = set(stopwords.words('english'))
except Exception:
    STOP_WORDS = set()

LEMMATIZER = WordNetLemmatizer()

def clean_text(text: str) -> str:
    """
    Clean input text following the exact preprocessing pipeline:
    1. Convert text to string
    2. Expand contractions
    3. Convert to lowercase
    4. Remove URLs
    5. Remove mentions (@user)
    6. Remove hashtags (#hashtag)
    7. Remove numbers
    8. Remove punctuation
    9. Remove extra spaces
    10. Tokenization
    11. Stopword removal
    12. Lemmatization
    """
    # 1. Convert to string
    text = str(text) if text is not None else ""
    
    # 2. Expand contractions
    text = expand_contractions(text)
    
    # 3. Convert to lowercase
    text = text.lower()
    
    # 4. Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # 5. Remove mentions (@username)
    text = re.sub(r'@\w+', '', text)
    
    # 6. Remove hashtags (#hashtag)
    text = re.sub(r'#\w+', '', text)
    
    # 7. Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # 8. Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # 9. Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    if not text:
        return ""

    # 10. Tokenization
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
    
    # 11. Stopword removal
    if STOP_WORDS:
        tokens = [w for w in tokens if w not in STOP_WORDS]
    
    # 12. Lemmatization
    try:
        tokens = [LEMMATIZER.lemmatize(w) for w in tokens]
    except Exception:
        pass
    
    return " ".join(tokens)
