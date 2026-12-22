"""
End-to-End Integration & Edge-Case Verification Suite:
- Dual-head plant + disease inference & latency (< 3s)
- Medicine recommendations & purchase links (suppressed on Healthy & < 70%)
- Gujarati (gu) & Hindi (hi) localized API responses
- User registration, login, JWT Bearer auth & user-scoped scan history isolation
- Invalid, corrupted, and oversized upload rejections
"""

import asyncio
import io
import socket
import sys
import tempfile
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

from app.config import settings  # noqa: E402
from app.db import init_db  # noqa: E402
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
    tmpdir = None
    orig_db_path = None

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.orig_db_path = settings.DATABASE_PATH
        settings.DATABASE_PATH = str(Path(cls.tmpdir.name) / "test_plantcare.db")
        init_db(Path(settings.DATABASE_PATH))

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
        if cls.orig_db_path is not None:
            settings.DATABASE_PATH = cls.orig_db_path
        if cls.tmpdir is not None:
            cls.tmpdir.cleanup()

    def test_health_supported_plants_localization_and_swagger(self):
        health = requests.get(f"{self.base_url}/api/health", timeout=5.0)
        self.assertEqual(health.status_code, 200)
        h_json = health.json()
        self.assertEqual(h_json["status"], "ok")
        self.assertTrue(h_json["model_loaded"])
        self.assertTrue(h_json["multitask_model"])
        self.assertEqual(h_json["num_classes"], 8)
        self.assertEqual(h_json["num_plants"], 4)

        supported_en = requests.get(f"{self.base_url}/api/supported-plants?lang=en", timeout=5.0).json()
        supported_gu = requests.get(f"{self.base_url}/api/supported-plants?lang=gu", timeout=5.0).json()
        supported_hi = requests.get(f"{self.base_url}/api/supported-plants?lang=hi", timeout=5.0).json()

        self.assertIn("Tomato", supported_en["supported_species"])
        self.assertTrue(any("ટામેટા" in s for s in supported_gu["supported_species"]))
        self.assertTrue(any("टमाटर" in s for s in supported_hi["supported_species"]))

        docs = requests.get(f"{self.base_url}/docs", timeout=5.0)
        self.assertEqual(docs.status_code, 200)
        self.assertIn("Swagger UI", docs.text)

    def test_valid_multi_crop_predictions_medicines_and_languages(self):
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

        # Warm-up inference
        first_key = next(iter(samples))
        requests.post(
            f"{self.base_url}/api/predict",
            files={"file": ("warmup.jpg", samples[first_key], "image/jpeg")},
            timeout=10.0,
        )

        for cls_name, img_bytes in samples.items():
            t0 = time.perf_counter()
            resp = requests.post(
                f"{self.base_url}/api/predict?lang=en",
                files={"file": (f"{cls_name}.jpg", img_bytes, "image/jpeg")},
                timeout=10.0,
            )
            elapsed = time.perf_counter() - t0
            self.assertEqual(resp.status_code, 200, msg=resp.text)
            self.assertLess(elapsed, 3.0, msg=f"Inference took {elapsed:.2f}s for {cls_name}")

            data = resp.json()
            self.assertEqual(data["predicted_class"], cls_name)
            self.assertIsNotNone(data["plant_confidence"])
            self.assertIsNone(data["history_id"])
            self.assertIn("not a confirmed laboratory diagnosis", data["disclaimer"].lower())

            if cls_name == "Healthy":
                self.assertEqual(data["medicines"], [])
            else:
                self.assertGreater(len(data["medicines"]), 0)
                self.assertTrue(
                    all(
                        link["url"].startswith("https://")
                        for med in data["medicines"]
                        for link in med["purchase_links"]
                    )
                )

        # Verify Gujarati & Hindi localized predict responses
        tomato_bytes = samples["Tomato Target Spot"]
        gu_resp = requests.post(
            f"{self.base_url}/api/predict?lang=gu",
            files={"file": ("tomato.jpg", tomato_bytes, "image/jpeg")},
            timeout=10.0,
        ).json()
        hi_resp = requests.post(
            f"{self.base_url}/api/predict?lang=hi",
            files={"file": ("tomato.jpg", tomato_bytes, "image/jpeg")},
            timeout=10.0,
        ).json()
        self.assertEqual(gu_resp["language"], "gu")
        self.assertIn("ટામેટા", gu_resp["plant"])
        self.assertEqual(hi_resp["language"], "hi")
        self.assertIn("टमाटर", hi_resp["plant"])

    def test_auth_and_user_scoped_history_isolation(self):
        # 1. Register User A
        reg_a = requests.post(
            f"{self.base_url}/api/auth/register",
            json={"name": "Alice Grower", "email": "alice@example.com", "password": "password123"},
            timeout=5.0,
        )
        self.assertEqual(reg_a.status_code, 201)
        token_a = reg_a.json()["access_token"]

        # Duplicate email rejected (409)
        dup = requests.post(
            f"{self.base_url}/api/auth/register",
            json={"name": "Alice 2", "email": "alice@example.com", "password": "password123"},
            timeout=5.0,
        )
        self.assertEqual(dup.status_code, 409)

        # Login with wrong password -> 401; valid password -> 200
        bad_login = requests.post(
            f"{self.base_url}/api/auth/login",
            json={"email": "alice@example.com", "password": "wrongpassword"},
            timeout=5.0,
        )
        self.assertEqual(bad_login.status_code, 401)

        good_login = requests.post(
            f"{self.base_url}/api/auth/login",
            json={"email": "alice@example.com", "password": "password123"},
            timeout=5.0,
        )
        self.assertEqual(good_login.status_code, 200)
        token_a = good_login.json()["access_token"]

        # /api/auth/me requires Bearer token
        self.assertEqual(requests.get(f"{self.base_url}/api/auth/me", timeout=5.0).status_code, 401)
        me_a = requests.get(
            f"{self.base_url}/api/auth/me",
            headers={"Authorization": f"Bearer {token_a}"},
            timeout=5.0,
        )
        self.assertEqual(me_a.status_code, 200)
        self.assertEqual(me_a.json()["email"], "alice@example.com")

        # 2. Run authenticated /api/predict as User A -> auto-saves to history
        leaf_bytes = _pil_to_jpeg_bytes(Image.new("RGB", (224, 224), color=(50, 140, 60)))
        pred_a = requests.post(
            f"{self.base_url}/api/predict",
            headers={"Authorization": f"Bearer {token_a}"},
            files={"file": ("alice_leaf.jpg", leaf_bytes, "image/jpeg")},
            timeout=10.0,
        )
        self.assertEqual(pred_a.status_code, 200)
        history_id_a = pred_a.json()["history_id"]
        self.assertIsNotNone(history_id_a)

        hist_a = requests.get(
            f"{self.base_url}/api/history",
            headers={"Authorization": f"Bearer {token_a}"},
            timeout=5.0,
        ).json()
        self.assertEqual(hist_a["total"], 1)
        self.assertEqual(hist_a["items"][0]["id"], history_id_a)
        self.assertTrue(hist_a["items"][0]["image_thumbnail_b64"].startswith("data:image/jpeg;base64,"))

        # 3. Register User B and verify User B cannot read or delete User A's scan
        reg_b = requests.post(
            f"{self.base_url}/api/auth/register",
            json={"name": "Bob Farmer", "email": "bob@example.com", "password": "password123"},
            timeout=5.0,
        )
        self.assertEqual(reg_b.status_code, 201)
        token_b = reg_b.json()["access_token"]

        hist_b = requests.get(
            f"{self.base_url}/api/history",
            headers={"Authorization": f"Bearer {token_b}"},
            timeout=5.0,
        ).json()
        self.assertEqual(hist_b["total"], 0)

        self.assertEqual(
            requests.get(
                f"{self.base_url}/api/history/{history_id_a}",
                headers={"Authorization": f"Bearer {token_b}"},
                timeout=5.0,
            ).status_code,
            404,
        )
        self.assertEqual(
            requests.delete(
                f"{self.base_url}/api/history/{history_id_a}",
                headers={"Authorization": f"Bearer {token_b}"},
                timeout=5.0,
            ).status_code,
            404,
        )

        # 4. User A deletes their own record and clears remaining history
        del_a = requests.delete(
            f"{self.base_url}/api/history/{history_id_a}",
            headers={"Authorization": f"Bearer {token_a}"},
            timeout=5.0,
        )
        self.assertEqual(del_a.status_code, 200)
        self.assertTrue(del_a.json()["deleted"])

        clear_a = requests.delete(
            f"{self.base_url}/api/history",
            headers={"Authorization": f"Bearer {token_a}"},
            timeout=5.0,
        )
        self.assertEqual(clear_a.status_code, 200)

    def test_invalid_corrupted_and_oversized_uploads_rejected(self):
        fake_jpg = requests.post(
            f"{self.base_url}/api/predict",
            files={"file": ("fake.jpg", b"This is plain text disguised as JPEG", "image/jpeg")},
            timeout=5.0,
        )
        self.assertEqual(fake_jpg.status_code, 400)

        corrupt = requests.post(
            f"{self.base_url}/api/predict",
            files={"file": ("corrupt.jpg", b"\xff\xd8\xff\xe0\x00\x10JFIFbroken", "image/jpeg")},
            timeout=5.0,
        )
        self.assertEqual(corrupt.status_code, 400)

        wrong_mime = requests.post(
            f"{self.base_url}/api/predict",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            timeout=5.0,
        )
        self.assertEqual(wrong_mime.status_code, 400)

        empty = requests.post(
            f"{self.base_url}/api/predict",
            files={"file": ("empty.png", b"", "image/png")},
            timeout=5.0,
        )
        self.assertEqual(empty.status_code, 400)

        with patch("app.api.routes.settings.MAX_UPLOAD_BYTES", 1024):
            oversized = requests.post(
                f"{self.base_url}/api/predict",
                files={"file": ("big.jpg", b"x" * 2048, "image/jpeg")},
                timeout=5.0,
            )
            self.assertEqual(oversized.status_code, 413)

    def test_low_confidence_suppresses_medicines_and_triggers_warning(self):
        rng = np.random.default_rng(42)
        noise_img = Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
        noise_bytes = _pil_to_jpeg_bytes(noise_img)

        low_probs = {
            "plant_probs": np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float32),
            "disease_probs": np.array([0.35, 0.25, 0.10, 0.10, 0.05, 0.05, 0.05, 0.05], dtype=np.float32),
        }
        with patch.object(detector_service, "_run_model_probabilities", return_value=low_probs):
            result = asyncio.run(detector_service.predict_disease(noise_bytes, "non_leaf.jpg", lang="en"))

        self.assertTrue(result["is_low_confidence"])
        self.assertEqual(result["status"], "Uncertain")
        self.assertEqual(result["medicines"], [])
        self.assertIn("Low confidence", result["uncertainty_warning"])
        self.assertIn("not a confirmed laboratory diagnosis", result["disclaimer"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
