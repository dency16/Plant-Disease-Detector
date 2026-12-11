from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel

from app.config import settings
from app.services.detector import detector_service

router = APIRouter()

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/jpg"}


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    num_classes: int


class TopPrediction(BaseModel):
    class_name: str
    confidence: float


class PredictionResponse(BaseModel):
    filename: str
    predicted_class: str
    plant: str
    disease: str
    scientific_name: Optional[str] = None
    status: str
    confidence: float
    severity: str
    description: str
    visual_symptoms: List[str] = []
    recommendations: List[str]
    is_low_confidence: bool = False
    uncertainty_warning: Optional[str] = None
    disclaimer: str
    top_predictions: List[TopPrediction] = []


@router.get("/health", response_model=HealthResponse)
async def health_check():
    info = detector_service.get_supported_info()
    return HealthResponse(
        status="ok",
        version=settings.VERSION,
        model_loaded=detector_service.is_model_loaded,
        num_classes=info["num_classes"],
    )


@router.get("/supported-plants")
async def get_supported_plants():
    return detector_service.get_supported_info()


@router.post("/predict", response_model=PredictionResponse)
async def predict_plant_disease(file: UploadFile = File(...)):
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file format: {file.content_type}. "
                "Please upload a JPEG, PNG, or WEBP image."
            ),
        )

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(content) > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"File exceeds maximum allowed size of "
                f"{settings.MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
            ),
        )

    try:
        return await detector_service.predict_disease(
            content,
            file.filename or "uploaded_leaf.jpg",
        )
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except RuntimeError as rt_err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(rt_err),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error analyzing image: {str(exc)}",
        )
