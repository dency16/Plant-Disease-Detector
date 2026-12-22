"""
Disease Advisory, Medicine Purchase Link & Localization Helper for PlantCare AI.

Loads `backend/app/disease_info.json`, resolves class predictions (with
automatic < 70% low-confidence fallback), builds region-configured purchase links
for diseased/pest detections, and applies English (`en`), Gujarati (`gu`), or
Hindi (`hi`) translations with safe English fallback.
"""

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

from app.config import settings

DEFAULT_DISEASE_INFO_PATH: Path = Path(__file__).resolve().parents[1] / "disease_info.json"
SUPPORTED_LANGUAGES = {"en", "gu", "hi"}

STORE_TEMPLATES: Dict[str, List[Dict[str, str]]] = {
    "IN": [
        {"store": "Amazon India", "template": "https://www.amazon.in/s?k={query}"},
        {"store": "BigHaat", "template": "https://www.bighaat.com/search?q={query}"},
        {"store": "AgroStar / Google Shopping", "template": "https://www.google.com/search?tbm=shop&q={query}"},
    ],
    "US": [
        {"store": "Amazon US", "template": "https://www.amazon.com/s?k={query}"},
        {"store": "Tractor Supply", "template": "https://www.tractorsupply.com/tsc/search/{query}"},
    ],
}


def normalize_language(lang: Optional[str]) -> str:
    """Normalize language code (`en`, `gu`, `hi`), supporting `Accept-Language` strings."""
    if not lang:
        return "en"
    primary = lang.split(",")[0].split("-")[0].split("_")[0].strip().lower()
    return primary if primary in SUPPORTED_LANGUAGES else "en"


@lru_cache(maxsize=4)
def load_disease_info(path: Optional[str] = None) -> Dict[str, Any]:
    """Load and cache the disease advisory knowledge base JSON."""
    target = Path(path) if path else DEFAULT_DISEASE_INFO_PATH
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_purchase_links(search_query: str, region: Optional[str] = None) -> List[Dict[str, str]]:
    """Build valid storefront search URLs for a medicine query based on region."""
    active_region = (region or settings.STORE_REGION or "IN").upper()
    stores = STORE_TEMPLATES.get(active_region, STORE_TEMPLATES["IN"])
    encoded = quote_plus(search_query.strip())
    return [
        {"store": entry["store"], "url": entry["template"].format(query=encoded)}
        for entry in stores
    ]


def _localize_medicines(
    medicines: List[Dict[str, Any]],
    lang: str,
    region: Optional[str] = None,
) -> List[Dict[str, Any]]:
    localized: List[Dict[str, Any]] = []
    for med in medicines:
        translations = med.get("translations", {})
        lang_fields = translations.get(lang, {}) if lang != "en" else {}
        query = med.get("search_query") or med.get("name", "")
        links = med.get("purchase_links") or build_purchase_links(query, region=region)
        localized.append(
            {
                "name": med.get("name", ""),
                "active_ingredient": med.get("active_ingredient", ""),
                "category": lang_fields.get("category") or med.get("category", ""),
                "usage_note": lang_fields.get("usage_note") or med.get("usage_note", ""),
                "purchase_links": links,
            }
        )
    return localized


def get_localized_disclaimer(
    lang: Optional[str] = "en",
    knowledge_base: Optional[Dict[str, Any]] = None,
) -> str:
    kb = knowledge_base if knowledge_base is not None else load_disease_info()
    norm_lang = normalize_language(lang)
    disclaimers = kb.get("disclaimers", {})
    return disclaimers.get(norm_lang) or disclaimers.get("en") or (
        "AI screening result only — not a confirmed laboratory diagnosis."
    )


def translate_plant_name(
    plant_name: str,
    lang: Optional[str] = "en",
    knowledge_base: Optional[Dict[str, Any]] = None,
) -> str:
    norm_lang = normalize_language(lang)
    if norm_lang == "en" or not plant_name:
        return plant_name
    kb = knowledge_base if knowledge_base is not None else load_disease_info()
    plant_translations = kb.get("plant_translations", {})
    return plant_translations.get(plant_name, {}).get(norm_lang, plant_name)


def _apply_entry_translation(entry: Dict[str, Any], lang: str) -> Dict[str, Any]:
    if lang == "en":
        return dict(entry)
    trans = entry.get("translations", {}).get(lang, {})
    if not trans:
        return dict(entry)
    merged = dict(entry)
    for field in ("plant", "disease", "description", "visual_symptoms", "recommendations"):
        if trans.get(field):
            merged[field] = trans[field]
    return merged


def get_disease_advisory(
    class_name: Optional[str],
    confidence: float,
    knowledge_base: Optional[Dict[str, Any]] = None,
    lang: Optional[str] = "en",
    store_region: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve advisory entry for `class_name`, returning the `< 70%` low-confidence
    fallback when `confidence < threshold` and suppressing medicines on Healthy or
    low-confidence predictions.
    """
    kb = knowledge_base if knowledge_base is not None else load_disease_info()
    norm_lang = normalize_language(lang)
    threshold = float(kb.get("confidence_threshold", 0.70))
    classes = kb.get("classes", {})
    fallbacks = kb.get("fallbacks", {})

    if confidence < threshold:
        fallback = _apply_entry_translation(fallbacks.get("low_confidence", {}), norm_lang)
        fallback["is_low_confidence"] = True
        fallback["top_candidate_class"] = class_name
        fallback["medicines"] = []
        return fallback

    if class_name and class_name in classes:
        entry = _apply_entry_translation(classes[class_name], norm_lang)
        entry["is_low_confidence"] = False
        status_lower = str(entry.get("status", "")).lower()
        if status_lower in {"diseased", "pest detected"}:
            entry["medicines"] = _localize_medicines(
                entry.get("medicines", []),
                lang=norm_lang,
                region=store_region,
            )
        else:
            entry["medicines"] = []
        return entry

    unknown = _apply_entry_translation(fallbacks.get("unknown", {}), norm_lang)
    unknown["is_low_confidence"] = True
    unknown["top_candidate_class"] = class_name
    unknown["medicines"] = []
    return unknown
