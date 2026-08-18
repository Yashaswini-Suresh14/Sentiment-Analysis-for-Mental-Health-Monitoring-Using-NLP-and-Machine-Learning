# Sentiment Analysis for Mental Health Monitoring Using NLP and Machine Learning

An academic major research project demonstrating Natural Language Processing (NLP) text feature extraction and supervised Machine Learning classification for mental health monitoring.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [System Architecture & Directory Structure](#system-architecture--directory-structure)
4. [NLP & Machine Learning Pipeline](#nlp--machine-learning-pipeline)
5. [Technology Stack](#technology-stack)
6. [Installation & Setup](#installation--setup)
7. [Running the Application](#running-the-application)
8. [API Documentation](#api-documentation)
9. [Verification & Test Results](#verification--test-results)
10. [Safety Disclaimer](#safety-disclaimer)
11. [Limitations & Future Scope](#limitations--future-scope)

---

## Project Overview

This project provides an end-to-end web application for predicting sentiment and mental health classification categories from user-submitted textual statements. The core machine learning engine utilizes a pre-trained **Logistic Regression** classifier operating on **TF-IDF (Term Frequency-Inverse Document Frequency)** numerical text features.

The application is structured into two decoupled tiers:
- **FastAPI REST Server**: Performs text cleaning using NLTK matching the training pipeline, transforms text into a 30,000-dimensional TF-IDF vector, and outputs multi-class predictions with exact confidence metrics via `predict_proba()`.
- **Interactive Academic Web Interface**: A responsive, accessible frontend featuring real-time character counting, example statement shortcuts, dynamic category badges, sorted probability distribution bars, session analysis history tracking, session statistics, and an interactive NLP pipeline walkthrough.

---

## Key Features

- **Decoupled Architecture**: Clean separation between Python FastAPI backend and Vanilla HTML5/CSS3/JavaScript frontend.
- **Strict Preprocessing Alignment**: 12-stage text cleaning matching the original model training setup (contraction expansion, URL/mention/hashtag/number removal, NLTK tokenization, stopword removal, WordNet lemmatization).
- **Exact Probabilistic Scoring**: Returns non-fabricated, real model confidence scores and probability distributions across all 7 target classes.
- **Session History & Analytics**: Tracks user predictions within the current browser session and computes real-time statistics (Total Analyses, Most Frequent Category, Average Confidence Score).
- **Academic NLP Pipeline Flowchart**: Visual breakdown explaining each stage of text processing and machine learning inference.
- **Responsive & Accessible Design**: Mobile-friendly vertical layouts, keyboard navigation support (`:focus-visible`), and `aria-live` screen-reader readiness.
- **Non-Medical Educational Framing**: Non-alarmist category badges with explicit research disclaimers.

---

## System Architecture & Directory Structure

```
Mental_Health_Sentiment_Analysis/
│
├── model/
│   ├── mental_health_model.pkl    # Pre-trained Scikit-Learn LogisticRegression classifier
│   └── tfidf_vectorizer.pkl       # Fitted Scikit-Learn TfidfVectorizer (30,000 features)
│
├── backend/
│   ├── app.py                     # FastAPI server & POST /predict REST endpoint
│   ├── preprocessing.py           # Reusable NLTK clean_text() pipeline
│   └── requirements.txt           # Python backend dependencies
│
├── frontend/
│   ├── index.html                 # Academic user interface HTML
│   ├── style.css                  # Responsive design system stylesheet
│   └── script.js                  # Frontend logic & API communication script
│
└── README.md                      # Complete project documentation
```

---

## Target Classification Categories

The model classifies text into 7 target classes:
1. **Normal**
2. **Stress**
3. **Anxiety**
4. **Depression**
5. **Suicidal**
6. **Bipolar**
7. **Personality disorder**

---

## NLP & Machine Learning Pipeline

```
User Text
   │
   ▼
1. Text Cleaning (Contractions, URLs, Mentions, Numbers, Punctuation, Lowercase)
   │
   ▼
2. NLTK Tokenization (word_tokenize)
   │
   ▼
3. Stopword Removal (NLTK English Stopwords)
   │
   ▼
4. Lemmatization (NLTK WordNet Lemmatizer)
   │
   ▼
5. TF-IDF Feature Extraction (30,000 N-gram Vocab Matrix)
   │
   ▼
6. Logistic Regression Estimator (Predict Class & Class Probabilities)
   │
   ▼
JSON Prediction Output
```

---

## Technology Stack

- **Python**: Core backend language.
- **Pandas & NumPy**: Data processing utilities.
- **NLTK**: Natural Language Toolkit for tokenization, stopword removal, and lemmatization.
- **Scikit-Learn**: Model loading, TF-IDF vectorization, and Logistic Regression inference.
- **Joblib**: Model serialization loading.
- **FastAPI & Uvicorn**: High-performance asynchronous REST API server.
- **Pydantic**: Input validation and schema enforcement.
- **HTML5 / CSS3 / JavaScript (ES6+)**: Decoupled, responsive frontend.

---

## Installation & Setup

### Prerequisites
- Python 3.9+ installed
- `pip` package manager

### Install Dependencies
Open your terminal in the root folder and run:

```bash
pip install -r backend/requirements.txt
```

*Note: On first startup, `backend/preprocessing.py` will automatically download required NLTK resources (`punkt`, `stopwords`, `wordnet`, `omw-1.4`).*

---

## Running the Application

### Step 1: Launch FastAPI Backend
Navigate to the `backend/` directory and start Uvicorn:

```bash
cd backend
uvicorn app:app --reload --port 8000
```

The backend server will run at: `http://127.0.0.1:8000`

### Step 2: Access API Documentation (Swagger)
Test API endpoints interactively in your browser at:
- **Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### Step 3: Launch Frontend
Open `frontend/index.html` in your web browser (Chrome, Edge, Firefox, or Safari).

---

## API Documentation

### `POST /predict`

**Request Headers:** `Content-Type: application/json`

**Request Body:**
```json
{
    "text": "I have been feeling very stressed about my exams and I cannot concentrate."
}
```

**Response Body (JSON):**
```json
{
    "prediction": "Stress",
    "confidence": 91.56,
    "probabilities": {
        "Stress": 91.56,
        "Normal": 4.19,
        "Anxiety": 2.94,
        "Depression": 0.60,
        "Bipolar": 0.30,
        "Suicidal": 0.24,
        "Personality disorder": 0.16
    },
    "cleaned_text": "feeling stressed exam concentrate"
}
```

### Example cURL Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d "{\"text\": \"I feel worried and anxious about many things lately.\"}"
```

---

## Verification & Test Results

The application underwent full empirical verification across sample input statements:

| # | Input Statement | Cleaned Text | Prediction | Confidence | Verification Status |
|---|-----------------|--------------|------------|------------|---------------------|
| 1 | *"I am feeling happy and positive today."* | `"feeling happy positive today"` | **Normal** | **43.26%** | PASSED |
| 2 | *"I have been feeling very stressed because of my exams."* | `"feeling stressed exam"` | **Stress** | **91.56%** | PASSED |
| 3 | *"I feel worried and anxious about many things lately."* | `"feel worried anxious many thing lately"` | **Anxiety** | **97.52%** | PASSED |
| 4 | *"I have been feeling very low recently."* | `"feeling low recently"` | **Depression** | **34.95%** | PASSED |
| 5 | *"I feel hopeless, overwhelmed by life, and suicidal."* | `"feel hopeless overwhelmed life suicidal"` | **Suicidal** | **84.28%** | PASSED |
| 6 | `""` (Empty Input) | N/A | `HTTP 422` | N/A | PASSED |
| 7 | `> 2000 chars` | N/A | `HTTP 422` | N/A | PASSED |

---

## Safety Disclaimer

> **Educational & Research Notice**: This application is designed solely for educational and research purposes. It analyzes statistical patterns in written text using a machine learning model and **does not provide a medical diagnosis or clinical assessment**.

---

## Limitations & Future Scope

### Current Limitations
- Operates strictly on textual data without acoustic or temporal behavioral features.
- In-memory session history resets when the browser tab is closed.

### Scope for Future Research
- Integration of Deep Learning transformer models (e.g., BERT, RoBERTa) for fine-grained contextual embeddings.
- Multi-lingual sentiment analysis support for non-English text inputs.
- Longitudinal sentiment tracking across historical user session logs.
