import joblib
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Initialize FastAPI
app = FastAPI(
    title="Breast Cancer Prediction API",
    description="ML model deployed using FastAPI, Docker and Hugging Face Spaces",
    version="1.0.0"
)

# Load trained model
MODEL_PATH = Path(__file__).parent / "model.joblib"
model = joblib.load(MODEL_PATH)

# Expected input schema
class PredictionInput(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=30,
        max_length=30,
        description="Enter exactly 30 numerical features"
    )

# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Breast Cancer Prediction API is running",
        "status": "success"
    }

# Health endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }

# Prediction endpoint
@app.post("/predict")
def predict(data: PredictionInput):

    try:
        input_data = np.array(data.features).reshape(1, -1)

        prediction = int(model.predict(input_data)[0])

        probability = model.predict_proba(input_data)[0]

        result = "Malignant" if prediction == 0 else "Benign"

        return {
            "prediction": prediction,
            "result": result,
            "confidence": round(float(max(probability)) * 100, 2),
            "status": "success"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
