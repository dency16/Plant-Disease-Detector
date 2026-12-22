"""
Image Preprocessing, Data Augmentation, and Class Mapping Pipeline for PlantCare AI.

Shared across ML training and FastAPI backend inference to guarantee identical
image decoding, resizing (224x224x3 RGB), and MobileNetV2 normalization ([-1, 1]).
"""

import io
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

TARGET_SIZE: Tuple[int, int] = (224, 224)
NUM_CHANNELS: int = 3
DEFAULT_CLASS_NAMES_PATH: Path = Path(__file__).resolve().parent / "class_names.json"

ImageInput = Union[str, Path, bytes, bytearray, io.BytesIO, Image.Image]


def open_rgb_image(image_input: ImageInput) -> Image.Image:
    """
    Decode an image input, validate integrity, and convert it to 3-channel RGB.

    Args:
        image_input: Filepath (str/Path), raw bytes, BytesIO stream, or PIL Image.

    Returns:
        PIL.Image.Image: Decoded image in RGB mode.
    """
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as opened:
            opened.load()
            img = opened.copy()
    elif isinstance(image_input, (bytes, bytearray)):
        with Image.open(io.BytesIO(image_input)) as opened:
            opened.load()
            img = opened.copy()
    elif isinstance(image_input, io.BytesIO):
        image_input.seek(0)
        with Image.open(image_input) as opened:
            opened.load()
            img = opened.copy()
    elif isinstance(image_input, Image.Image):
        img = image_input.copy()
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    if img.mode != "RGB":
        img = img.convert("RGB")

    return img


def preprocess_pil_image(
    img: Image.Image,
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> np.ndarray:
    """
    Resize an RGB PIL Image to target_size and apply MobileNetV2 [-1, 1] scaling.

    Args:
        img: Input PIL Image (converted to RGB if needed).
        target_size: Tuple (width, height), default (224, 224).

    Returns:
        np.ndarray: Float32 tensor of shape (224, 224, 3) scaled to [-1.0, 1.0].
    """
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Bilinear resize matches TensorFlow's default resize interpolation
    resized = img.resize(target_size, Image.Resampling.BILINEAR)
    img_array = np.asarray(resized, dtype=np.float32)

    # MobileNetV2 normalization: [0, 255] -> [-1.0, 1.0]
    return (img_array / 127.5) - 1.0


def preprocess_single_image(
    image_input: ImageInput,
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> np.ndarray:
    """
    Preprocess a single image into an unbatched (224, 224, 3) float32 tensor.
    """
    rgb_img = open_rgb_image(image_input)
    return preprocess_pil_image(rgb_img, target_size=target_size)


def load_and_preprocess_image(
    image_input: ImageInput,
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> np.ndarray:
    """
    Standardize any input image into a batched NumPy tensor ready for MobileNetV2 inference.

    Args:
        image_input: Filepath (str/Path), raw bytes, BytesIO stream, or PIL Image.
        target_size: Tuple (height, width), default (224, 224).

    Returns:
        np.ndarray: Batch tensor with shape (1, 224, 224, 3) and values normalized to [-1.0, 1.0].
    """
    tensor = preprocess_single_image(image_input, target_size=target_size)
    return np.expand_dims(tensor, axis=0)


def preprocess_tf_image(
    image: Any,
    label: Optional[Any] = None,
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> Any:
    """
    TensorFlow-native preprocessing matching `preprocess_pil_image` for tf.data pipelines.
    Scales pixel values from [0, 255] to [-1.0, 1.0] after resizing to 224x224.
    """
    import tensorflow as tf

    resized = tf.image.resize(image, target_size, method=tf.image.ResizeMethod.BILINEAR)
    normalized = (tf.cast(resized, tf.float32) / 127.5) - 1.0
    if label is None:
        return normalized
    return normalized, label


def build_training_augmentation(seed: Optional[int] = 42) -> Any:
    """
    Build a Keras Sequential augmentation pipeline applied ONLY to training data.

    Includes:
      - Random horizontal and vertical flips
      - Subtle rotations (+/- 15 degrees)
      - Mild zoom (+/- 10%)
      - Mild brightness variation (+/- 15% over [-1.0, 1.0] value range)
    """
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=seed),
            tf.keras.layers.RandomRotation(
                factor=15.0 / 360.0,
                fill_mode="reflect",
                seed=seed,
            ),
            tf.keras.layers.RandomZoom(
                height_factor=0.1,
                width_factor=0.1,
                fill_mode="reflect",
                seed=seed,
            ),
            tf.keras.layers.RandomBrightness(
                factor=0.15,
                value_range=(-1.0, 1.0),
                seed=seed,
            ),
        ],
        name="training_augmentation",
    )


def build_tf_dataset(
    images: Sequence[ImageInput],
    labels: Sequence[Union[int, str]],
    class_to_index: Optional[Dict[str, int]] = None,
    batch_size: int = 32,
    training: bool = False,
    shuffle_buffer: int = 1000,
    seed: int = 42,
    one_hot_num_classes: Optional[int] = None,
) -> Any:
    """
    Create a preprocessed tf.data.Dataset from image inputs and labels.
    Training-only augmentation is enabled exclusively when `training=True`.
    If `one_hot_num_classes` is set, labels are encoded as one-hot vectors for CategoricalCrossentropy.
    """
    import tensorflow as tf

    if len(images) != len(labels):
        raise ValueError(f"Mismatched lengths: {len(images)} images vs {len(labels)} labels.")

    resolved_labels: List[int] = []
    for lbl in labels:
        if isinstance(lbl, str):
            if class_to_index is None or lbl not in class_to_index:
                raise KeyError(f"Label '{lbl}' not found in class_to_index mapping.")
            resolved_labels.append(int(class_to_index[lbl]))
        else:
            resolved_labels.append(int(lbl))

    processed_images = np.stack(
        [preprocess_single_image(img) for img in images],
        axis=0,
    ).astype(np.float32)
    label_array = np.asarray(resolved_labels, dtype=np.int32)

    if one_hot_num_classes is not None:
        encoded_labels = tf.keras.utils.to_categorical(
            label_array,
            num_classes=one_hot_num_classes,
        ).astype(np.float32)
        ds = tf.data.Dataset.from_tensor_slices((processed_images, encoded_labels))
    else:
        ds = tf.data.Dataset.from_tensor_slices((processed_images, label_array))
    if training:
        ds = ds.shuffle(buffer_size=min(shuffle_buffer, max(1, len(images))), seed=seed)

    ds = ds.batch(batch_size)

    if training:
        augmentation = build_training_augmentation(seed=seed)
        ds = ds.map(
            lambda x, y: (tf.clip_by_value(augmentation(x, training=True), -1.0, 1.0), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return ds.prefetch(tf.data.AUTOTUNE)


def build_multitask_tf_dataset(
    images: Sequence[ImageInput],
    plant_indices: Sequence[int],
    disease_indices: Sequence[int],
    plant_weights: Sequence[float],
    num_plants: int,
    num_diseases: int,
    batch_size: int = 32,
    training: bool = False,
    shuffle_buffer: int = 1000,
    seed: int = 42,
) -> Any:
    """
    Create a preprocessed tf.data.Dataset yielding `(x, y_dict, sample_weight_dict)`
    for dual-head (plant_prediction + disease_prediction) training and evaluation.
    """
    import tensorflow as tf

    if not (len(images) == len(plant_indices) == len(disease_indices) == len(plant_weights)):
        raise ValueError("Input sequences for multitask dataset must have identical lengths.")

    processed_images = np.stack(
        [preprocess_single_image(img) for img in images],
        axis=0,
    ).astype(np.float32)

    y_plant = tf.keras.utils.to_categorical(
        np.asarray(plant_indices, dtype=np.int32),
        num_classes=max(2, num_plants),
    ).astype(np.float32)
    y_disease = tf.keras.utils.to_categorical(
        np.asarray(disease_indices, dtype=np.int32),
        num_classes=num_diseases,
    ).astype(np.float32)

    w_plant = np.asarray(plant_weights, dtype=np.float32)
    w_disease = np.ones(len(images), dtype=np.float32)

    ds = tf.data.Dataset.from_tensor_slices(
        (
            processed_images,
            {"plant_prediction": y_plant, "disease_prediction": y_disease},
            {"plant_prediction": w_plant, "disease_prediction": w_disease},
        )
    )
    if training:
        ds = ds.shuffle(buffer_size=min(shuffle_buffer, max(1, len(images))), seed=seed)

    ds = ds.batch(batch_size)

    if training:
        augmentation = build_training_augmentation(seed=seed)
        ds = ds.map(
            lambda x, y, w: (tf.clip_by_value(augmentation(x, training=True), -1.0, 1.0), y, w),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return ds.prefetch(tf.data.AUTOTUNE)


def build_class_to_index(classes: Iterable[str]) -> Dict[str, int]:
    """
    Build a deterministic, alphabetically sorted class-to-index mapping.
    """
    unique_sorted = sorted({str(c).strip() for c in classes if str(c).strip()})
    return {class_name: idx for idx, class_name in enumerate(unique_sorted)}


def export_class_mapping(
    classes: Iterable[str],
    output_path: Union[str, Path] = DEFAULT_CLASS_NAMES_PATH,
) -> Dict[str, int]:
    """
    Export the exact class-to-index mapping (`{class_name: index}`) to JSON.
    """
    mapping = build_class_to_index(classes)
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
    return mapping


def load_class_mapping(
    input_path: Union[str, Path] = DEFAULT_CLASS_NAMES_PATH,
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Load class-to-index and index-to-class mappings from JSON.
    Supports both `{class_name: idx}` dict format and legacy `[class_name, ...]` list format.
    """
    source_path = Path(input_path)
    with source_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        class_to_index = {str(name): idx for idx, name in enumerate(raw)}
    elif isinstance(raw, dict):
        if "class_to_index" in raw and isinstance(raw["class_to_index"], dict):
            class_to_index = {str(k): int(v) for k, v in raw["class_to_index"].items()}
        else:
            class_to_index = {str(k): int(v) for k, v in raw.items()}
    else:
        raise ValueError(f"Unsupported class mapping format in {source_path}")

    index_to_class = {idx: name for name, idx in class_to_index.items()}
    return class_to_index, index_to_class


def verify_preprocessing() -> None:
    """
    Self-test to ensure preprocessor produces exact expected shape and value bounds.
    """
    print("Testing Preprocessing Pipeline...")
    test_img = Image.new("RGB", (500, 350), color=(128, 64, 200))

    tensor = load_and_preprocess_image(test_img)

    print(f"  * Output tensor shape: {tensor.shape}")
    print(f"  * Data type:           {tensor.dtype}")
    print(f"  * Min value:           {tensor.min():.4f} (expected >= -1.0)")
    print(f"  * Max value:           {tensor.max():.4f} (expected <=  1.0)")

    assert tensor.shape == (1, 224, 224, 3), f"Incorrect shape: {tensor.shape}"
    assert -1.01 <= tensor.min() and tensor.max() <= 1.01, "Normalization out of [-1, 1] range"
    print("\n[OK] Preprocessing pipeline verified successfully!")


if __name__ == "__main__":
    verify_preprocessing()
