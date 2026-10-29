from fastapi import APIRouter, UploadFile, File, HTTPException, status
from pydantic import BaseModel
from typing import List, Optional

from app.services.detector import detector_service

router = APIRouter()

class HealthResponse(BaseModel):
    status: str
    version: str

class PredictionResponse(BaseModel):
    filename: str
    plant: str
    disease: str
    status: str
    confidence: float
    severity: str
    description: str
    recommendations: List[str]

@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="ok", version="1.0.0")

@router.get("/supported-plants")
async def get_supported_plants():
    return {
        "supported_species": [
            "Apple", "Bell Pepper", "Corn", "Grape", 
            "Potato", "Strawberry", "Tomato"
        ]
    }

@router.post("/predict", response_model=PredictionResponse)
async def predict_plant_disease(file: UploadFile = File(...)):
    # Validate content type
    allowed_types = ["image/jpeg", "image/png", "image/webp", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format: {file.content_type}. Please upload a JPEG or PNG image."
        )

    try:
        content = await file.read()
        prediction = await detector_service.predict_disease(content, file.filename or "uploaded_leaf.jpg")
        return prediction
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error analyzing image: {str(exc)}"
        )

