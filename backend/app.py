"""
FastAPI Backend Application for Mental Health Sentiment Analysis.
"""

import os
import sys
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# Ensure backend directory is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from preprocessing import clean_text

# Initialize FastAPI App
app = FastAPI(
    title="Mental Health Sentiment Analysis API",
    description="NLP-based machine learning API for mental health text classification.",
    version="1.0.0"
)

# Enable CORS Middleware for local frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins for local development & file:// execution
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained Model and Vectorizer
MODEL_PATH = os.path.abspath(os.path.join(current_dir, "..", "model", "mental_health_model.pkl"))
VECTORIZER_PATH = os.path.abspath(os.path.join(current_dir, "..", "model", "tfidf_vectorizer.pkl"))

try:
    print(f"Loading model from: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    print(f"Loading vectorizer from: {VECTORIZER_PATH}")
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("Model and Vectorizer loaded successfully!")
except Exception as e:
    print(f"ERROR loading model or vectorizer: {e}")
    model = None
    vectorizer = None

# Input Pydantic Schema
class TextPayload(BaseModel):
    text: str = Field(
        ...,
        description="User text statement describing feelings or mental state",
        example="I have been feeling very stressed about my exams and I cannot concentrate."
    )

    @field_validator('text')
    @classmethod
    def validate_text(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Input text cannot be empty or contain only whitespace.")
        if len(v.strip()) > 2000:
            raise ValueError("Input text exceeds the maximum limit of 2000 characters.")
        return v.strip()

# Response Pydantic Schema
class PredictionResponse(BaseModel):
    prediction: str
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
    cleaned_text: str | None = None

@app.get("/")
def root():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "Mental Health Sentiment Analysis API",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TextPayload):
    """
    Predict mental health sentiment category for the given text.
    Uses pre-trained TF-IDF vectorizer and Logistic Regression model.
    """
    if model is None or vectorizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Machine learning model or vectorizer is not available."
        )
    
    raw_text = payload.text
    
    # Preprocess input text matching training pipeline
    cleaned = clean_text(raw_text)
    
    # Fallback if cleaned text becomes empty (e.g. only numbers/punctuation)
    text_to_transform = cleaned if cleaned else raw_text.lower()
    
    try:
        # Transform using trained vectorizer
        tfidf_features = vectorizer.transform([text_to_transform])
        
        # Predict class
        prediction_arr = model.predict(tfidf_features)
        predicted_category = str(prediction_arr[0])
        
        confidence_val = None
        probabilities_dict = None
        
        # Calculate real probability/confidence scores if supported by model
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(tfidf_features)[0]
            classes = model.classes_
            
            # Create category -> probability mapping
            probabilities_dict = {
                str(cls): round(float(prob) * 100, 2)
                for cls, prob in zip(classes, probs)
            }
            
            # Confidence score of the predicted class
            predicted_idx = list(classes).index(predicted_category)
            confidence_val = round(float(probs[predicted_idx]) * 100, 2)
            
        return PredictionResponse(
            prediction=predicted_category,
            confidence=confidence_val,
            probabilities=probabilities_dict,
            cleaned_text=cleaned
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )
