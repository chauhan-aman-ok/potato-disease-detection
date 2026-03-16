# ============================================================
# api/main.py - FastAPI Backend
# Potato Disease Detection System
# ============================================================
# Run with:
#   uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
#
# API Docs available at:
#   http://localhost:8000/docs   (Swagger UI)
#   http://localhost:8000/redoc  (ReDoc UI)
# ============================================================

import os
import sys
import io
import numpy as np
from PIL import Image
import tensorflow as tf

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict

# ── Add parent directory to path so we can import predict.py ──
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Configuration ─────────────────────────────────────────────
MODEL_PATH = os.path.join("model", "potato_model.h5")
IMAGE_SIZE = 128

# Class names must match training order (alphabetical)
CLASS_NAMES = [
    "Potato Early Blight",
    "Potato Late Blight",
    "Healthy Potato Leaf"
]

# Disease details returned in the API response
DISEASE_INFO: Dict[str, dict] = {
    "Potato Early Blight": {
        "cause"      : "Caused by the fungus Alternaria solani.",
        "symptoms"   : "Dark brown spots with concentric rings on older leaves.",
        "treatment"  : "Apply fungicides. Remove infected leaves. Practice crop rotation.",
        "severity"   : "Moderate"
    },
    "Potato Late Blight": {
        "cause"      : "Caused by Phytophthora infestans (water mold).",
        "symptoms"   : "Water-soaked dark lesions on leaves, white mold beneath.",
        "treatment"  : "Apply copper-based fungicides. Destroy infected plants immediately.",
        "severity"   : "High"
    },
    "Healthy Potato Leaf": {
        "cause"      : "No disease detected.",
        "symptoms"   : "Leaf appears healthy.",
        "treatment"  : "Continue regular crop management.",
        "severity"   : "None"
    }
}

# Allowed image MIME types
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/webp"}


# ── Pydantic Response Models ──────────────────────────────────

class DiseaseInfoModel(BaseModel):
    """Disease information returned with prediction."""
    cause     : str
    symptoms  : str
    treatment : str
    severity  : str


class PredictionResponse(BaseModel):
    """Full prediction response payload."""
    predicted_class  : str
    confidence       : float
    all_scores       : Dict[str, float]
    disease_info     : DiseaseInfoModel
    status           : str = "success"


class HealthResponse(BaseModel):
    """Health check response."""
    status       : str
    model_loaded : bool
    message      : str


# ── FastAPI App Setup ─────────────────────────────────────────

app = FastAPI(
    title="Potato Disease Detection API",
    description=(
        "Upload a potato leaf image to detect diseases. "
        "Supports: Early Blight, Late Blight, and Healthy leaves."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Allow requests from any origin (needed for Streamlit frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global Model Variable ─────────────────────────────────────
# Model is loaded once at startup and reused for all requests
model: tf.keras.Model = None


@app.on_event("startup")
async def load_model_on_startup():
    """Load the trained Keras model when the server starts."""
    global model
    if os.path.exists(MODEL_PATH):
        print(f"[API] Loading model from: {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("[API] Model loaded and ready for inference.")
    else:
        print(f"[API WARNING] Model not found at {MODEL_PATH}")
        print("[API] Please run train.py first, then restart the server.")


# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Preprocess raw image bytes for model inference.

    Args:
        image_bytes: Raw bytes from uploaded file.

    Returns:
        NumPy array with shape (1, 128, 128, 3), values in [0, 1].
    """
    # Open image from bytes using Pillow
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Resize to model input size
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))

    # Convert to float32 NumPy array and normalize
    img_array = np.array(img, dtype=np.float32) / 255.0

    # Add batch dimension: (128, 128, 3) → (1, 128, 128, 3)
    return np.expand_dims(img_array, axis=0)


def run_inference(img_array: np.ndarray) -> dict:
    """
    Run model inference and return prediction results.

    Args:
        img_array: Preprocessed image array.

    Returns:
        Dictionary with predicted class, confidence, and all scores.
    """
    predictions = model.predict(img_array, verbose=0)
    scores = predictions[0]

    predicted_index = int(np.argmax(scores))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence      = round(float(scores[predicted_index]) * 100, 2)

    all_scores = {
        CLASS_NAMES[i]: round(float(scores[i]) * 100, 2)
        for i in range(len(CLASS_NAMES))
    }

    return {
        "predicted_class" : predicted_class,
        "confidence"      : confidence,
        "all_scores"      : all_scores
    }


# ─────────────────────────────────────────────────────────────
# API ENDPOINTS
# ─────────────────────────────────────────────────────────────

@app.get("/", summary="Root endpoint")
async def root():
    """Welcome message and API info."""
    return {
        "message" : "Welcome to the Potato Disease Detection API!",
        "docs"    : "/docs",
        "predict" : "/predict"
    }


@app.get("/health", response_model=HealthResponse, summary="Health check")
async def health_check():
    """
    Check if the API server and model are running correctly.
    Use this endpoint to verify the service is up before sending images.
    """
    is_loaded = model is not None
    return HealthResponse(
        status       = "healthy" if is_loaded else "degraded",
        model_loaded = is_loaded,
        message      = "Model ready for inference." if is_loaded
                       else "Model not loaded. Run train.py first."
    )


@app.post("/predict", response_model=PredictionResponse, summary="Predict potato disease")
async def predict_disease(file: UploadFile = File(...)):
    """
    Upload a potato leaf image and get a disease prediction.

    **Parameters:**
    - `file`: Image file (JPEG or PNG) of a potato leaf.

    **Returns:**
    - Predicted disease class with confidence score
    - Per-class probability breakdown
    - Disease information (cause, symptoms, treatment)
    """
    # Check model is loaded
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first using train.py."
        )

    # Validate content type
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload JPEG or PNG."
        )

    # Read uploaded file bytes
    image_bytes = await file.read()

    # Validate file is not empty
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    # Preprocess and run inference
    try:
        img_array = preprocess_image(image_bytes)
        result    = run_inference(img_array)
    except Exception as e:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to process image: {str(e)}"
        )

    # Build response
    predicted = result["predicted_class"]
    info      = DISEASE_INFO[predicted]

    return PredictionResponse(
        predicted_class = predicted,
        confidence      = result["confidence"],
        all_scores      = result["all_scores"],
        disease_info    = DiseaseInfoModel(**info),
        status          = "success"
    )
