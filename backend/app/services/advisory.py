"""
Disease Advisory Knowledge Base lookup helper for PlantCare AI.

Loads `backend/app/disease_info.json` and resolves class predictions (with
automatic low-confidence < 70% fallback handling) into structured advisories.
"""

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_DISEASE_INFO_PATH: Path = Path(__file__).resolve().parents[1] / "disease_info.json"


@lru_cache(maxsize=4)
def load_disease_info(path: Optional[str] = None) -> Dict[str, Any]:
    """Load and cache the disease advisory knowledge base JSON."""
    target = Path(path) if path else DEFAULT_DISEASE_INFO_PATH
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_disease_advisory(
    class_name: Optional[str],
    confidence: float,
    knowledge_base: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Return the advisory entry for `class_name`, automatically returning the
    low-confidence fallback when `confidence < threshold` (default 0.70).
    """
    kb = knowledge_base if knowledge_base is not None else load_disease_info()
    threshold = float(kb.get("confidence_threshold", 0.70))
    classes = kb.get("classes", {})
    fallbacks = kb.get("fallbacks", {})

    if confidence < threshold:
        fallback = dict(fallbacks.get("low_confidence", {}))
        fallback["is_low_confidence"] = True
        fallback["top_candidate_class"] = class_name
        return fallback

    if class_name and class_name in classes:
        entry = dict(classes[class_name])
        entry["is_low_confidence"] = False
        return entry

    unknown = dict(fallbacks.get("unknown", {}))
    unknown["is_low_confidence"] = True
    unknown["top_candidate_class"] = class_name
    return unknown
