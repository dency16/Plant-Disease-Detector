"""
End-to-End Integration & Edge-Case Verification Suite for Steps 7 & 9.

Tests real HTTP endpoints (/api/health, /api/supported-plants, /api/predict, /docs)
against a live uvicorn server with the trained MobileNetV2 model, real leaf images
from multiple crops, invalid/corrupted uploads, oversized payloads, and < 70%
low-confidence uncertainty handling.
"""

import asyncio
import io
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import requests
import uvicorn

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.main import app  # noqa: E402
from app.services.detector import detector_service  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pil_to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()


class TestBackendApiIntegration(unittest.TestCase):
    server = None
    thread = None
    base_url = ""

    @classmethod
    def setUpClass(cls):
        port = _find_free_port()
        cls.base_url = f"http://127.0.0.1:{port}"
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()

        deadline = time.time() + 15.0
        while time.time() < deadline:
            try:
                resp = requests.get(f"{cls.base_url}/api/health", timeout=1.0)
                if resp.status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("Timed out waiting for test uvicorn server startup.")

    @classmethod
    def tearDownClass(cls):
        if cls.server is not None:
            cls.server.should_exit = True
        if cls.thread is not None:
            cls.thread.join(timeout=5.0)

    def test_health_supported_plants_and_swagger_docs(self):
        health = requests.get(f"{self.base_url}/api/health", timeout=5.0)
        self.assertEqual(health.status_code, 200)
        h_json = health.json()
        self.assertEqual(h_json["status"], "ok")
        self.assertTrue(h_json["model_loaded"])
        self.assertEqual(h_json["num_classes"], 8)

        supported = requests.get(f"{self.base_url}/api/supported-plants", timeout=5.0)
        self.assertEqual(supported.status_code, 200)
        s_json = supported.json()
        self.assertIn("Tomato", s_json["supported_species"])
        self.assertIn("Citrus", s_json["supported_species"])
        self.assertIn("Grape", s_json["supported_species"])
        self.assertEqual(len(s_json["supported_classes"]), 8)

        docs = requests.get(f"{self.base_url}/docs", timeout=5.0)
        self.assertEqual(docs.status_code, 200)
        self.assertIn("Swagger UI", docs.text)

    def test_valid_multi_crop_leaf_predictions_and_latency(self):
        from datasets import load_dataset

        targets = {
            "Citrus Greening",
            "Black Rot Of Grapes",
            "Corn Rust",
            "Tomato Target Spot",
            "Healthy",
        }
        samples = {}
        ds = load_dataset(
            "Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified",
            split="train",
            streaming=True,
        )
        for idx, ex in enumerate(ds):
            if idx >= 800 or len(samples) == len(targets):
                break
            cls_name = ex.get("class")
            if cls_name in targets and cls_name not in samples:
                samples[cls_name] = _pil_to_jpeg_bytes(ex["image"])

        self.assertEqual(len(samples), len(targets))

        # Warm-up inference once before latency check
        first_key = next(iter(samples))
        requests.post(
            f"{self.base_url}/api/predict",
            files={"file": ("warmup.jpg", samples[first_key], "image/jpeg")},
            timeout=10.0,
        )

        for cls_name, img_bytes in samples.items():
            t0 = time.perf_counter()
            resp = requests.post(
                f"{self.base_url}/api/predict",
                files={"file": (f"{cls_name}.jpg", img_bytes, "image/jpeg")},
                timeout=10.0,
            )
            elapsed = time.perf_counter() - t0
            self.assertEqual(resp.status_code, 200, msg=resp.text)
            self.assertLess(elapsed, 3.0, msg=f"Inference took {elapsed:.2f}s for {cls_name}")

            data = resp.json()
            self.assertIn("disclaimer", data)
            self.assertIn("not a confirmed laboratory diagnosis", data["disclaimer"].lower())
            self.assertGreater(len(data["recommendations"]), 0)
            self.assertGreater(len(data["top_predictions"]), 0)
            self.assertEqual(data["predicted_class"], cls_name)

    def test_invalid_corrupted_and_oversized_uploads_rejected(self):
        # 1. Text file renamed as .jpg
        fake_jpg = requests.post(
            f"{self.base_url}/api/predict",
            files={"file": ("fake.jpg", b"This is plain text disguised as JPEG", "image/jpeg")},
            timeout=5.0,
        )
        self.assertEqual(fake_jpg.status_code, 400)

        # 2. Corrupted partial JPEG header
        corrupt = requests.post(
            f"{self.base_url}/api/predict",
            files={"file": ("corrupt.jpg", b"\xff\xd8\xff\xe0\x00\x10JFIFbroken", "image/jpeg")},
            timeout=5.0,
        )
        self.assertEqual(corrupt.status_code, 400)

        # 3. Unsupported MIME type
        wrong_mime = requests.post(
            f"{self.base_url}/api/predict",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            timeout=5.0,
        )
        self.assertEqual(wrong_mime.status_code, 400)

        # 4. Empty payload
        empty = requests.post(
            f"{self.base_url}/api/predict",
            files={"file": ("empty.png", b"", "image/png")},
            timeout=5.0,
        )
        self.assertEqual(empty.status_code, 400)

        # 5. Oversized payload (> MAX_UPLOAD_BYTES)
        with patch("app.api.routes.settings.MAX_UPLOAD_BYTES", 1024):
            oversized = requests.post(
                f"{self.base_url}/api/predict",
                files={"file": ("big.jpg", b"x" * 2048, "image/jpeg")},
                timeout=5.0,
            )
            self.assertEqual(oversized.status_code, 413)

    def test_low_confidence_uncertainty_warning_and_disclaimer(self):
        rng = np.random.default_rng(42)
        noise_img = Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
        noise_bytes = _pil_to_jpeg_bytes(noise_img)

        # Verify uniform/low-confidence probabilities (< 70%) trigger uncertainty fallback
        low_probs = np.array([0.35, 0.25, 0.10, 0.10, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
        with patch.object(detector_service, "_run_model_probabilities", return_value=low_probs):
            result = asyncio.run(detector_service.predict_disease(noise_bytes, "non_leaf.jpg"))

        self.assertTrue(result["is_low_confidence"])
        self.assertEqual(result["status"], "Uncertain")
        self.assertIn("Low confidence", result["uncertainty_warning"])
        self.assertIn("Low Confidence < 70%", result["disease"])
        self.assertIn("not a confirmed laboratory diagnosis", result["disclaimer"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
