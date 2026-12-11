import logging
from typing import Any, Dict, List, Optional

import numpy as np

from app.config import settings
from app.services.advisory import get_disease_advisory, load_disease_info
from app.services.preprocessing import get_class_mappings, preprocess_uploaded_image

logger = logging.getLogger(__name__)

AGRICULTURAL_DISCLAIMER = (
    "AI screening result only — not a confirmed laboratory diagnosis. "
    "Inspect multiple leaves on the plant and consult a local agricultural "
    "extension specialist before applying chemical treatments."
)


class DiseaseDetectorService:
    def __init__(self) -> None:
        self.model: Any = None
        self.class_to_index: Dict[str, int] = {}
        self.index_to_class: Dict[int, str] = {}
        self.knowledge_base: Dict[str, Any] = {}
        self._load_assets()

    def _load_assets(self) -> None:
        """Load trained Keras model, class mapping, and disease advisory JSON once at startup."""
        self.class_to_index, self.index_to_class = get_class_mappings()
        self.knowledge_base = load_disease_info()

        model_path = settings.resolved_model_path
        if not model_path.is_file():
            logger.warning("Trained model file not found at %s", model_path)
            self.model = None
            return

        import tensorflow as tf

        self.model = tf.keras.models.load_model(model_path)
        logger.info("Loaded plant disease model from %s", model_path)

    @property
    def is_model_loaded(self) -> bool:
        return self.model is not None

    def get_supported_info(self) -> Dict[str, Any]:
        classes_dict = self.knowledge_base.get("classes", {})
        species = sorted(
            {
                entry.get("plant", "")
                for entry in classes_dict.values()
                if entry.get("plant") and "healthy" not in entry.get("status", "").lower()
            }
        )
        supported_classes = [self.index_to_class[i] for i in sorted(self.index_to_class)]
        return {
            "supported_species": species,
            "supported_classes": supported_classes,
            "num_classes": len(supported_classes),
        }

    def _run_model_probabilities(self, input_tensor: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError(
                f"Trained model is not loaded (expected at {settings.resolved_model_path})."
            )
        preds = self.model.predict(input_tensor, verbose=0)
        return np.asarray(preds[0], dtype=np.float32)

    async def predict_disease(self, image_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Validate, preprocess, run MobileNetV2 inference, and map the prediction
        against `disease_info.json` (applying < 70% low-confidence fallback).
        """
        input_tensor = preprocess_uploaded_image(image_bytes)
        probs = self._run_model_probabilities(input_tensor)

        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        predicted_class = self.index_to_class.get(top_idx, "Unknown")

        ranked_indices = np.argsort(probs)[::-1][:3]
        top_predictions: List[Dict[str, Any]] = [
            {
                "class_name": self.index_to_class.get(int(idx), f"Class {idx}"),
                "confidence": round(float(probs[int(idx)]), 4),
            }
            for idx in ranked_indices
        ]

        threshold = float(
            self.knowledge_base.get("confidence_threshold", settings.CONFIDENCE_THRESHOLD)
        )
        advisory = get_disease_advisory(
            predicted_class,
            confidence,
            knowledge_base={**self.knowledge_base, "confidence_threshold": threshold},
        )
        is_low_conf = bool(advisory.get("is_low_confidence", confidence < threshold))

        uncertainty_warning: Optional[str] = None
        if is_low_conf:
            uncertainty_warning = (
                f"Low confidence ({confidence * 100:.1f}% < {int(threshold * 100)}%). "
                f"Closest visual match was '{predicted_class}', but the image may be blurry, "
                "poorly lit, or outside the supported plant conditions."
            )

        return {
            "filename": filename,
            "predicted_class": predicted_class,
            "plant": advisory.get("plant", "Unknown"),
            "disease": advisory.get("disease", predicted_class),
            "scientific_name": advisory.get("scientific_name", "N/A"),
            "status": advisory.get("status", "Uncertain"),
            "confidence": round(confidence, 4),
            "severity": advisory.get("severity", "Moderate"),
            "description": advisory.get("description", ""),
            "visual_symptoms": advisory.get("visual_symptoms", []),
            "recommendations": advisory.get("recommendations", []),
            "is_low_confidence": is_low_conf,
            "uncertainty_warning": uncertainty_warning,
            "disclaimer": AGRICULTURAL_DISCLAIMER,
            "top_predictions": top_predictions,
        }


detector_service = DiseaseDetectorService()
