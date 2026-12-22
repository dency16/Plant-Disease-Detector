import logging
from typing import Any, Dict, List, Optional

import numpy as np

from app.config import settings
from app.services.advisory import (
    get_disease_advisory,
    get_localized_disclaimer,
    load_disease_info,
    normalize_language,
    translate_plant_name,
)
from app.services.preprocessing import (
    get_class_mappings,
    get_plant_mappings,
    preprocess_uploaded_image,
)

logger = logging.getLogger(__name__)


class DiseaseDetectorService:
    def __init__(self) -> None:
        self.model: Any = None
        self.class_to_index: Dict[str, int] = {}
        self.index_to_class: Dict[int, str] = {}
        self.plant_to_index: Dict[str, int] = {}
        self.index_to_plant: Dict[int, str] = {}
        self.knowledge_base: Dict[str, Any] = {}
        self._load_assets()

    def _load_assets(self) -> None:
        """Load trained Keras model, class/plant mappings, and disease advisory JSON."""
        self.class_to_index, self.index_to_class = get_class_mappings()
        self.plant_to_index, self.index_to_plant = get_plant_mappings()
        self.knowledge_base = load_disease_info()

        model_path = settings.resolved_model_path
        if not model_path.is_file():
            logger.warning("Trained model file not found at %s", model_path)
            self.model = None
            return

        import tensorflow as tf

        self.model = tf.keras.models.load_model(model_path)
        logger.info("Loaded plant disease model from %s", model_path)

    def reload_assets(self) -> None:
        """Reload model and mappings (used after retraining)."""
        load_disease_info.cache_clear()
        self._load_assets()

    @property
    def is_model_loaded(self) -> bool:
        return self.model is not None

    @property
    def is_multitask(self) -> bool:
        if self.model is None:
            return False
        output_names = set(getattr(self.model, "output_names", []))
        return "plant_prediction" in output_names and "disease_prediction" in output_names

    def get_supported_info(self, lang: Optional[str] = "en") -> Dict[str, Any]:
        norm_lang = normalize_language(lang)
        classes_dict = self.knowledge_base.get("classes", {})
        species_raw = sorted(
            {
                entry.get("plant", "")
                for entry in classes_dict.values()
                if entry.get("plant") and "healthy" not in entry.get("status", "").lower()
            }
        )
        if self.index_to_plant:
            for plant_name in self.index_to_plant.values():
                if plant_name not in species_raw:
                    species_raw.append(plant_name)
            species_raw = sorted(set(species_raw))

        supported_species = [
            translate_plant_name(sp, lang=norm_lang, knowledge_base=self.knowledge_base)
            for sp in species_raw
        ]
        supported_classes = [self.index_to_class[i] for i in sorted(self.index_to_class)]
        return {
            "language": norm_lang,
            "supported_species": supported_species,
            "supported_classes": supported_classes,
            "num_classes": len(supported_classes),
            "num_plants": len(self.index_to_plant),
            "multitask_model": self.is_multitask,
        }

    def _run_model_probabilities(self, input_tensor: np.ndarray) -> Dict[str, Optional[np.ndarray]]:
        if self.model is None:
            raise RuntimeError(
                f"Trained model is not loaded (expected at {settings.resolved_model_path})."
            )
        preds = self.model.predict(input_tensor, verbose=0)
        if isinstance(preds, dict):
            return {
                "plant_probs": np.asarray(preds["plant_prediction"][0], dtype=np.float32),
                "disease_probs": np.asarray(preds["disease_prediction"][0], dtype=np.float32),
            }
        if isinstance(preds, (list, tuple)) and len(preds) == 2:
            return {
                "plant_probs": np.asarray(preds[0][0], dtype=np.float32),
                "disease_probs": np.asarray(preds[1][0], dtype=np.float32),
            }
        return {
            "plant_probs": None,
            "disease_probs": np.asarray(preds[0], dtype=np.float32),
        }

    async def predict_disease(
        self,
        image_bytes: bytes,
        filename: str,
        lang: Optional[str] = "en",
    ) -> Dict[str, Any]:
        """
        Validate, preprocess, run MobileNetV2 inference (dual-head plant + disease
        when available), and return localized advisory + medicine purchase links.
        """
        norm_lang = normalize_language(lang)
        input_tensor = preprocess_uploaded_image(image_bytes)
        prob_outputs = self._run_model_probabilities(input_tensor)

        disease_probs = prob_outputs["disease_probs"]
        assert disease_probs is not None
        plant_probs = prob_outputs.get("plant_probs")

        top_idx = int(np.argmax(disease_probs))
        confidence = float(disease_probs[top_idx])
        predicted_class = self.index_to_class.get(top_idx, "Unknown")

        ranked_indices = np.argsort(disease_probs)[::-1][:3]
        top_predictions: List[Dict[str, Any]] = [
            {
                "class_name": self.index_to_class.get(int(idx), f"Class {idx}"),
                "confidence": round(float(disease_probs[int(idx)]), 4),
            }
            for idx in ranked_indices
        ]

        plant_confidence: Optional[float] = None
        detected_plant_raw: Optional[str] = None
        if plant_probs is not None and self.index_to_plant:
            p_idx = int(np.argmax(plant_probs))
            plant_confidence = float(plant_probs[p_idx])
            detected_plant_raw = self.index_to_plant.get(p_idx)

        threshold = float(
            self.knowledge_base.get("confidence_threshold", settings.CONFIDENCE_THRESHOLD)
        )
        advisory = get_disease_advisory(
            predicted_class,
            confidence,
            knowledge_base={**self.knowledge_base, "confidence_threshold": threshold},
            lang=norm_lang,
            store_region=settings.STORE_REGION,
        )
        is_low_conf = bool(advisory.get("is_low_confidence", confidence < threshold))

        # Resolve final display plant name:
        # 1) When dual-head detects species on Healthy leaves or generic hosts with good confidence,
        #    surface the detected plant species instead of generic "Plant Leaf (Healthy)".
        # 2) When low confidence (<70%), only surface detected plant if plant_confidence >= threshold.
        resolved_plant = advisory.get("plant", "Unknown")
        if detected_plant_raw:
            localized_detected = translate_plant_name(
                detected_plant_raw,
                lang=norm_lang,
                knowledge_base=self.knowledge_base,
            )
            if not is_low_conf and predicted_class.lower() == "healthy" and (plant_confidence or 0.0) >= 0.55:
                resolved_plant = localized_detected
            elif is_low_conf and (plant_confidence or 0.0) >= threshold:
                resolved_plant = localized_detected

        uncertainty_warning: Optional[str] = None
        if is_low_conf:
            if norm_lang == "gu":
                uncertainty_warning = (
                    f"ઓછો વિશ્વાસ ({confidence * 100:.1f}% < {int(threshold * 100)}%). "
                    f"સંભવિત મેચ '{predicted_class}' હતો, પરંતુ ફોટો ઝાંખો, ઓછા પ્રકાશવાળો અથવા અસમર્થિત પાકનો હોઈ શકે છે."
                )
            elif norm_lang == "hi":
                uncertainty_warning = (
                    f"कम विश्वास ({confidence * 100:.1f}% < {int(threshold * 100)}%). "
                    f"निकटतम मिलान '{predicted_class}' था, लेकिन छवि धुंधली, कम रोशनी या असमर्थित फसल की हो सकती है।"
                )
            else:
                uncertainty_warning = (
                    f"Low confidence ({confidence * 100:.1f}% < {int(threshold * 100)}%). "
                    f"Closest visual match was '{predicted_class}', but the image may be blurry, "
                    "poorly lit, or outside the supported plant conditions."
                )

        return {
            "filename": filename,
            "language": norm_lang,
            "predicted_class": predicted_class,
            "plant": resolved_plant,
            "plant_confidence": round(plant_confidence, 4) if plant_confidence is not None else None,
            "disease": advisory.get("disease", predicted_class),
            "scientific_name": advisory.get("scientific_name", "N/A"),
            "status": advisory.get("status", "Uncertain"),
            "confidence": round(confidence, 4),
            "severity": advisory.get("severity", "Moderate"),
            "description": advisory.get("description", ""),
            "visual_symptoms": advisory.get("visual_symptoms", []),
            "recommendations": advisory.get("recommendations", []),
            "medicines": advisory.get("medicines", []),
            "is_low_confidence": is_low_conf,
            "uncertainty_warning": uncertainty_warning,
            "disclaimer": get_localized_disclaimer(norm_lang, self.knowledge_base),
            "top_predictions": top_predictions,
            "history_id": None,
        }


detector_service = DiseaseDetectorService()
