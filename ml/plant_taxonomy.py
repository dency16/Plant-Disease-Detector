"""
Species-Aware Plant & Disease Taxonomy Helpers for PlantCare AI.

Derives normalized `(plant_type, disease_condition, has_known_plant)` tuples
from dataset class labels and paired text descriptions so the dual-head model
can learn plant species and disease condition simultaneously without letting
unlabeled generic classes (e.g. "Healthy") pollute the plant classifier.
"""

import json
from pathlib import Path
import re
from typing import Dict, Iterable, Optional, Tuple, Union

from ml.preprocess import build_class_to_index, load_class_mapping

DEFAULT_PLANT_NAMES_PATH: Path = Path(__file__).resolve().parent / "plant_names.json"

# Canonical plant species extraction rules from class names / text
SPECIES_PATTERNS = (
    ("Tomato", re.compile(r"\btomato(?:es)?\b", re.IGNORECASE)),
    ("Grape", re.compile(r"\bgrapes?\b", re.IGNORECASE)),
    ("Corn", re.compile(r"\b(?:corn|maize)\b", re.IGNORECASE)),
    ("Citrus", re.compile(r"\b(?:citrus|orange|lemon|lime|grapefruit)\b", re.IGNORECASE)),
    ("Peach", re.compile(r"\bpeach(?:es)?\b", re.IGNORECASE)),
    ("Potato", re.compile(r"\bpotato(?:es)?\b", re.IGNORECASE)),
    ("Apple", re.compile(r"\bapples?\b", re.IGNORECASE)),
    ("Pumpkin", re.compile(r"\bpumpkin\b", re.IGNORECASE)),
    ("Pepper", re.compile(r"\b(?:bell\s+pepper|pepper)\b", re.IGNORECASE)),
    ("Strawberry", re.compile(r"\bstrawberr(?:y|ies)\b", re.IGNORECASE)),
    ("Rice", re.compile(r"\brice\b", re.IGNORECASE)),
)

KNOWN_CLASS_TO_PLANT: Dict[str, str] = {
    "Black Rot Of Grapes": "Grape",
    "Leaf Blight Of Grape": "Grape",
    "Grape Black Measles Disease": "Grape",
    "Grape Ulcer Disease": "Grape",
    "One Of The Symptoms Of Grape Ulcer Disease": "Grape",
    "Citrus Greening": "Citrus",
    "Corn Rust": "Corn",
    "Corn Leaf Blight": "Corn",
    "Tomato Early Blight": "Tomato",
    "Tomato Leaf Blight": "Tomato",
    "Tomato Leaf Mold": "Tomato",
    "Tomato Mosaic Virus Disease": "Tomato",
    "Tomato Spot Blight": "Tomato",
    "Tomato Target Spot": "Tomato",
    "Tomato Verticillium Wilts": "Tomato",
    "Tomato Yellow Leaf Curl Virus Disease": "Tomato",
    "Bacterial Spot Of Tomato": "Tomato",
    "Bacterial Spot Disease Of Peach Tree": "Peach",
    "Symptom Of Pumpkin Powder Mildew": "Pumpkin",
    "Asian Rice Borers": "Rice",
}


def extract_plant_species(
    class_name: str,
    paired_text: Optional[str] = None,
) -> Optional[str]:
    """
    Resolve canonical plant species from class name (including PlantVillage
    `Plant___Disease` format) or paired diagnostic text. Returns None when the
    label/text does not specify a plant species (e.g. generic 'Healthy').
    """
    cleaned = str(class_name or "").strip()
    if not cleaned:
        return None

    if "___" in cleaned:
        prefix = cleaned.split("___", 1)[0].replace("_", " ").strip()
        for canonical, pattern in SPECIES_PATTERNS:
            if pattern.search(prefix):
                return canonical
        if prefix:
            return prefix.title()

    if cleaned in KNOWN_CLASS_TO_PLANT:
        return KNOWN_CLASS_TO_PLANT[cleaned]

    for canonical, pattern in SPECIES_PATTERNS:
        if pattern.search(cleaned):
            return canonical

    if paired_text:
        for canonical, pattern in SPECIES_PATTERNS:
            if pattern.search(paired_text):
                return canonical

    return None


def derive_taxonomy(
    class_name: str,
    paired_text: Optional[str] = None,
) -> Tuple[Optional[str], str, bool]:
    """
    Return `(plant_species_or_none, disease_label, has_known_plant)`.
    """
    disease_label = str(class_name or "").strip()
    plant_species = extract_plant_species(disease_label, paired_text=paired_text)
    return plant_species, disease_label, (plant_species is not None)


def export_plant_mapping(
    plants: Iterable[str],
    output_path: Union[str, Path] = DEFAULT_PLANT_NAMES_PATH,
) -> Dict[str, int]:
    """Export sorted plant-species-to-index mapping into `ml/plant_names.json`."""
    mapping = build_class_to_index(plants)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
    return mapping


def load_plant_mapping(
    input_path: Union[str, Path] = DEFAULT_PLANT_NAMES_PATH,
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Load plant-species-to-index and index-to-plant mappings."""
    return load_class_mapping(input_path)
