"""
Verification suite for Step 3: Data Preprocessing, Splitting, Augmentation & Class Mapping.
"""

import asyncio
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.detector import detector_service  # noqa: E402
from app.services.preprocessing import (  # noqa: E402
    get_class_mappings,
    preprocess_uploaded_image,
)
from ml.data_pipeline import (  # noqa: E402
    partition_local_image_dir,
    partition_records,
)
from ml.preprocess import (  # noqa: E402
    DEFAULT_CLASS_NAMES_PATH,
    TARGET_SIZE,
    build_tf_dataset,
    build_training_augmentation,
    load_and_preprocess_image,
    load_class_mapping,
    preprocess_tf_image,
)


def _make_pil_image(width: int, height: int, color: tuple, mode: str = "RGB") -> Image.Image:
    return Image.new(mode, (width, height), color=color)


def _to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestStep3Pipeline(unittest.TestCase):
    def test_resize_rgb_and_normalization(self):
        # Test RGBA and Grayscale conversion + 224x224 + [-1, 1] range
        rgba = _make_pil_image(320, 240, (255, 0, 128, 200), mode="RGBA")
        gray = _make_pil_image(150, 400, 128, mode="L")

        for img in (rgba, gray):
            tensor = load_and_preprocess_image(img)
            self.assertEqual(tensor.shape, (1, 224, 224, 3))
            self.assertEqual(tensor.dtype, np.float32)
            self.assertGreaterEqual(float(tensor.min()), -1.0)
            self.assertLessEqual(float(tensor.max()), 1.0)

        # Black -> -1.0, White -> +1.0
        black = load_and_preprocess_image(_make_pil_image(64, 64, (0, 0, 0)))
        white = load_and_preprocess_image(_make_pil_image(64, 64, (255, 255, 255)))
        self.assertTrue(np.allclose(black, -1.0))
        self.assertTrue(np.allclose(white, 1.0))

    def test_backend_shares_exact_preprocessing(self):
        img = _make_pil_image(300, 200, (64, 180, 95))
        raw_bytes = _to_png_bytes(img)

        ml_tensor = load_and_preprocess_image(raw_bytes)
        backend_tensor = preprocess_uploaded_image(raw_bytes)
        self.assertTrue(np.array_equal(ml_tensor, backend_tensor))

    def test_invalid_image_rejected_by_backend(self):
        with self.assertRaises(ValueError):
            preprocess_uploaded_image(b"not-a-valid-image-file")

        with self.assertRaises(ValueError):
            asyncio.run(detector_service.predict_disease(b"corrupt-bytes", "fake.jpg"))

    def test_tf_preprocessing_parity_with_pil(self):
        import tensorflow as tf

        img = _make_pil_image(120, 90, (51, 102, 204))
        pil_tensor = load_and_preprocess_image(img)[0]
        tf_input = tf.constant(np.asarray(img, dtype=np.uint8))
        tf_tensor = preprocess_tf_image(tf_input, target_size=TARGET_SIZE).numpy()
        self.assertEqual(tf_tensor.shape, (224, 224, 3))
        self.assertTrue(np.allclose(pil_tensor, tf_tensor, atol=1e-4))

    def test_leakage_resistant_70_15_15_split_and_deduplication(self):
        records = []
        # 20 unique samples per class across 3 classes = 60 unique + 6 duplicates
        for cls_idx, cls_name in enumerate(["Healthy", "Tomato Early Blight", "Corn Rust"]):
            for i in range(20):
                color = ((cls_idx * 70 + i * 3) % 255, (i * 11) % 255, (cls_idx * 40 + i) % 255)
                img = _make_pil_image(100, 100, color)
                records.append({"image": img, "class": cls_name})
                if i < 2:
                    # Exact duplicate sample
                    records.append({"image": img.copy(), "class": cls_name})

        result = partition_records(records, seed=42, deduplicate=True)
        stats = result["stats"]

        self.assertEqual(stats["total_unique"], 60)
        self.assertEqual(stats["duplicates_removed"], 6)
        self.assertEqual(stats["num_classes"], 3)
        self.assertEqual(stats["counts"], {"train": 42, "val": 9, "test": 9})

        train_hashes = {r["image_hash"] for r in result["splits"]["train"]}
        val_hashes = {r["image_hash"] for r in result["splits"]["val"]}
        test_hashes = {r["image_hash"] for r in result["splits"]["test"]}
        self.assertFalse(train_hashes & val_hashes)
        self.assertFalse(train_hashes & test_hashes)
        self.assertFalse(val_hashes & test_hashes)

    def test_partition_local_image_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for cls_idx, cls_name in enumerate(["Healthy", "Corn Rust"]):
                cls_dir = root / cls_name
                cls_dir.mkdir(parents=True)
                for i in range(20):
                    img = _make_pil_image(80, 80, (cls_idx * 100 + i, i * 10, 50))
                    img.save(cls_dir / f"sample_{i}.png")

            result = partition_local_image_dir(root, class_names_output=None)
            self.assertEqual(result["stats"]["total_unique"], 40)
            self.assertEqual(result["stats"]["counts"], {"train": 28, "val": 6, "test": 6})

    def test_training_only_augmentation(self):
        aug = build_training_augmentation(seed=42)
        layer_types = [type(layer).__name__ for layer in aug.layers]
        self.assertEqual(
            layer_types,
            ["RandomFlip", "RandomRotation", "RandomZoom", "RandomBrightness"],
        )

        # Create patterned images (gradient) so flips/rotations produce visible differences
        arr = np.linspace(0, 255, 64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
        img1 = Image.fromarray(arr, mode="RGB")
        img2 = Image.fromarray(np.flipud(arr), mode="RGB")

        train_ds = build_tf_dataset([img1, img2], [0, 1], batch_size=2, training=True, seed=42)
        val_ds = build_tf_dataset([img1, img2], [0, 1], batch_size=2, training=False, seed=42)

        train_x, _ = next(iter(train_ds))
        val_x, _ = next(iter(val_ds))

        expected_val = np.stack([
            load_and_preprocess_image(img1)[0],
            load_and_preprocess_image(img2)[0],
        ])
        self.assertTrue(np.allclose(val_x.numpy(), expected_val, atol=1e-6))
        self.assertFalse(np.allclose(train_x.numpy(), expected_val, atol=1e-3))
        self.assertGreaterEqual(float(train_x.numpy().min()), -1.0)
        self.assertLessEqual(float(train_x.numpy().max()), 1.0)

    def test_class_names_json_mapping(self):
        with DEFAULT_CLASS_NAMES_PATH.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        self.assertIsInstance(raw, dict)
        self.assertGreaterEqual(len(raw), 2)
        self.assertEqual(sorted(raw.values()), list(range(len(raw))))

        c2i, i2c = load_class_mapping()
        backend_c2i, backend_i2c = get_class_mappings()
        self.assertEqual(c2i, backend_c2i)
        self.assertEqual(i2c, backend_i2c)


if __name__ == "__main__":
    unittest.main(verbosity=2)
