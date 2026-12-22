"""
Shared image preprocessing adapter for the FastAPI backend.

Reuses the exact preprocessing functions and class/plant mappings from `ml/`
so training and inference apply identical resizing (224x224x3) and [-1, 1] scaling.
"""

import base64
import io
from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.plant_taxonomy import DEFAULT_PLANT_NAMES_PATH  # noqa: E402
from ml.preprocess import (  # noqa: E402
    DEFAULT_CLASS_NAMES_PATH,
    TARGET_SIZE,
    load_and_preprocess_image,
    load_class_mapping,
    open_rgb_image,
)


def preprocess_uploaded_image(image_bytes: bytes) -> np.ndarray:
    """
    Validate raw uploaded image bytes and convert them into a MobileNetV2-ready
    tensor of shape (1, 224, 224, 3) normalized to [-1.0, 1.0].

    Raises:
        ValueError: If the bytes cannot be decoded as a valid image.
    """
    try:
        return load_and_preprocess_image(image_bytes, target_size=TARGET_SIZE)
    except Exception as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc


def create_thumbnail_b64(image_bytes: bytes, max_size: Tuple[int, int] = (160, 160)) -> str:
    """Create a small JPEG data-URI thumbnail for scan history cards."""
    img = open_rgb_image(image_bytes)
    img.thumbnail(max_size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def get_class_mappings() -> Tuple[Dict[str, int], Dict[int, str]]:
    """Load disease class-to-index and index-to-class mappings from `ml/class_names.json`."""
    return load_class_mapping(DEFAULT_CLASS_NAMES_PATH)


def get_plant_mappings() -> Tuple[Dict[str, int], Dict[int, str]]:
    """Load plant-species mappings from `ml/plant_names.json` if available."""
    if not DEFAULT_PLANT_NAMES_PATH.is_file():
        return {}, {}
    return load_class_mapping(DEFAULT_PLANT_NAMES_PATH)


__all__ = [
    "TARGET_SIZE",
    "create_thumbnail_b64",
    "get_class_mappings",
    "get_plant_mappings",
    "open_rgb_image",
    "preprocess_uploaded_image",
]
