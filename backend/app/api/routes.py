from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, UploadFile, status
from pydantic import BaseModel

from app.config import settings
from app.db import save_prediction_record
from app.services.advisory import normalize_language
from app.services.auth import get_optional_current_user
from app.services.detector import detector_service
from app.services.preprocessing import create_thumbnail_b64

router = APIRouter()

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/jpg"}


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    multitask_model: bool
    num_classes: int
    num_plants: int


class TopPrediction(BaseModel):
    class_name: str
    confidence: float


class PurchaseLink(BaseModel):
    store: str
    url: str


class MedicineRecommendation(BaseModel):
    name: str
    active_ingredient: str
    category: str
    usage_note: str
    purchase_links: List[PurchaseLink] = []


class PredictionResponse(BaseModel):
    filename: str
    language: str = "en"
    predicted_class: str
    plant: str
    plant_confidence: Optional[float] = None
    disease: str
    scientific_name: Optional[str] = None
    status: str
    confidence: float
    severity: str
    description: str
    visual_symptoms: List[str] = []
    recommendations: List[str]
    medicines: List[MedicineRecommendation] = []
    is_low_confidence: bool = False
    uncertainty_warning: Optional[str] = None
    disclaimer: str
    top_predictions: List[TopPrediction] = []
    history_id: Optional[int] = None


def _resolve_request_language(
    lang: Optional[str],
    accept_language: Optional[str],
) -> str:
    return normalize_language(lang or accept_language or "en")


@router.get("/health", response_model=HealthResponse)
async def health_check():
    info = detector_service.get_supported_info()
    return HealthResponse(
        status="ok",
        version=settings.VERSION,
        model_loaded=detector_service.is_model_loaded,
        multitask_model=info["multitask_model"],
        num_classes=info["num_classes"],
        num_plants=info["num_plants"],
    )


@router.get("/supported-plants")
async def get_supported_plants(
    lang: Optional[str] = Query(default=None),
    accept_language: Optional[str] = Header(default=None, alias="Accept-Language"),
):
    resolved_lang = _resolve_request_language(lang, accept_language)
    return detector_service.get_supported_info(lang=resolved_lang)


@router.post("/predict", response_model=PredictionResponse)
async def predict_plant_disease(
    file: UploadFile = File(...),
    lang: Optional[str] = Query(default=None),
    accept_language: Optional[str] = Header(default=None, alias="Accept-Language"),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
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

    resolved_lang = _resolve_request_language(lang, accept_language)

    try:
        result = await detector_service.predict_disease(
            content,
            file.filename or "uploaded_leaf.jpg",
            lang=resolved_lang,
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

    if current_user is not None:
        thumb_b64 = (
            create_thumbnail_b64(content) if settings.SAVE_HISTORY_THUMBNAILS else None
        )
        history_id = save_prediction_record(
            user_id=current_user["id"],
            prediction_result=result,
            language=resolved_lang,
            thumbnail_b64=thumb_b64,
        )
        result["history_id"] = history_id

    return result
