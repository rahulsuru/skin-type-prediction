"""
Skin Type Prediction API
========================
FastAPI application for skin type classification.
"""

import os
import io
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import torch
import torch.nn as nn
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ============== CONFIGURATION ==============
class Config:
    MODEL_NAME = "efficientnet_b0"
    NUM_CLASSES = 5
    IMAGE_SIZE = 224
    CLASS_NAMES = ["acne", "combination", "dry", "normal", "oily"]
    CLASS_DESCRIPTIONS = {
        "acne": "Acne-prone skin with visible breakouts",
        "combination": "Mix of oily and dry areas",
        "dry": "Dry skin, may appear flaky",
        "normal": "Balanced, healthy skin",
        "oily": "Excess oil production, shiny appearance"
    }
    MODEL_PATH = Path(__file__).parent.parent / "skin_type_models" / "best_model.pth"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


config = Config()


# ============== MODEL ARCHITECTURE ==============
class SkinTypeClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int, pretrained: bool = False):
        super(SkinTypeClassifier, self).__init__()
        
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes
        )
        
        if hasattr(self.model, "classifier"):
            in_features = self.model.classifier.in_features
            self.model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
        elif hasattr(self.model, "fc"):
            in_features = self.model.fc.in_features
            self.model.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
    
    def forward(self, x):
        return self.model(x)


# ============== TRANSFORMS ==============
def get_transforms():
    return A.Compose([
        A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])


transform = get_transforms()


# ============== LOAD MODEL ==============
def load_model():
    """Load the trained model."""
    model = SkinTypeClassifier(
        model_name=config.MODEL_NAME,
        num_classes=config.NUM_CLASSES,
        pretrained=False
    )
    
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {config.MODEL_PATH}")
    
    checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE, weights_only=False)
    
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(config.DEVICE)
    model.eval()
    
    return model


# ============== FASTAPI APP ==============
app = FastAPI(
    title="Skin Type Prediction API",
    description="API for classifying skin types using deep learning (EfficientNet-B0)",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variable
model: Optional[SkinTypeClassifier] = None


# ============== RESPONSE MODELS ==============
class PredictionResult(BaseModel):
    predicted_class: str
    confidence: float
    description: str
    probabilities: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


class ModelInfoResponse(BaseModel):
    model_name: str
    num_classes: int
    classes: list[str]
    image_size: int
    device: str


# ============== STARTUP EVENT ==============
@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global model
    try:
        model = load_model()
        print(f"✅ Model loaded successfully on {config.DEVICE}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        model = None


# ============== ENDPOINTS ==============
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Skin Type Prediction API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health status."""
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        device=str(config.DEVICE)
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info():
    """Get model information."""
    return ModelInfoResponse(
        model_name=config.MODEL_NAME,
        num_classes=config.NUM_CLASSES,
        classes=config.CLASS_NAMES,
        image_size=config.IMAGE_SIZE,
        device=str(config.DEVICE)
    )


@app.post("/predict", response_model=PredictionResult, tags=["Prediction"])
async def predict(file: UploadFile = File(...)):
    """
    Predict skin type from an uploaded image.
    
    - **file**: Image file (JPG, JPEG, PNG, BMP, WEBP)
    
    Returns predicted skin type with confidence scores.
    """
    global model
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file type
    allowed_types = {"image/jpeg", "image/png", "image/bmp", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Allowed: {allowed_types}"
        )
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Preprocess
        image_array = np.array(image)
        augmented = transform(image=image_array)
        image_tensor = augmented["image"].unsqueeze(0).to(config.DEVICE)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        predicted_class = config.CLASS_NAMES[predicted_idx.item()]
        confidence_value = round(confidence.item(), 4)
        
        all_probs = {
            config.CLASS_NAMES[i]: round(probabilities[0][i].item(), 4)
            for i in range(len(config.CLASS_NAMES))
        }
        
        return PredictionResult(
            predicted_class=predicted_class,
            confidence=confidence_value,
            description=config.CLASS_DESCRIPTIONS[predicted_class],
            probabilities=all_probs
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    Predict skin type for multiple images.
    
    - **files**: List of image files (max 10)
    
    Returns predictions for all images.
    """
    global model
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images allowed per batch")
    
    results = []
    
    for file in files:
        try:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert("RGB")
            
            image_array = np.array(image)
            augmented = transform(image=image_array)
            image_tensor = augmented["image"].unsqueeze(0).to(config.DEVICE)
            
            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probabilities, 1)
            
            predicted_class = config.CLASS_NAMES[predicted_idx.item()]
            
            results.append({
                "filename": file.filename,
                "predicted_class": predicted_class,
                "confidence": round(confidence.item(), 4),
                "description": config.CLASS_DESCRIPTIONS[predicted_class],
                "probabilities": {
                    config.CLASS_NAMES[i]: round(probabilities[0][i].item(), 4)
                    for i in range(len(config.CLASS_NAMES))
                }
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })
    
    return {"predictions": results, "total": len(results)}


# ============== MAIN ==============
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
