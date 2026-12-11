"""
Verification suite for Step 6: Disease Advisory Knowledge Base Extraction.
"""

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.advisory import DEFAULT_DISEASE_INFO_PATH, get_disease_advisory, load_disease_info  # noqa: E402
from ml.extract_disease_info import extract_symptom_sentences  # noqa: E402
from ml.preprocess import load_class_mapping  # noqa: E402


class TestStep6AdvisoryKnowledgeBase(unittest.TestCase):
    def test_disease_info_json_covers_all_trained_classes(self):
        self.assertTrue(DEFAULT_DISEASE_INFO_PATH.is_file())
        with DEFAULT_DISEASE_INFO_PATH.open("r", encoding="utf-8") as f:
            kb = json.load(f)

        self.assertAlmostEqual(float(kb["confidence_threshold"]), 0.70)
        class_to_index, _ = load_class_mapping()
        classes = kb["classes"]

        for cls_name in class_to_index:
            self.assertIn(cls_name, classes)
            entry = classes[cls_name]
            self.assertTrue(entry["plant"])
            self.assertTrue(entry["disease"])
            self.assertTrue(entry["scientific_name"])
            self.assertIn(entry["severity"], {"Low", "Moderate", "High"})
            self.assertGreater(len(entry["visual_symptoms"]), 0)
            self.assertTrue(entry["dataset_text_sample"])

            remedies = entry["remedies"]
            for key in ("organic", "sanitation", "chemical"):
                self.assertIn(key, remedies)
                self.assertGreater(len(remedies[key]), 0)
            self.assertGreater(len(entry["recommendations"]), 0)

    def test_low_confidence_and_unknown_fallbacks(self):
        load_disease_info.cache_clear()
        kb = load_disease_info()
        self.assertIn("low_confidence", kb["fallbacks"])
        self.assertIn("unknown", kb["fallbacks"])

        high_conf = get_disease_advisory("Citrus Greening", 0.91, knowledge_base=kb)
        self.assertFalse(high_conf["is_low_confidence"])
        self.assertEqual(high_conf["plant"], "Citrus")

        low_conf = get_disease_advisory("Citrus Greening", 0.69, knowledge_base=kb)
        self.assertTrue(low_conf["is_low_confidence"])
        self.assertEqual(low_conf["status"], "Uncertain")
        self.assertEqual(low_conf["top_candidate_class"], "Citrus Greening")

        unknown = get_disease_advisory("NonExistentDisease", 0.95, knowledge_base=kb)
        self.assertTrue(unknown["is_low_confidence"])
        self.assertEqual(unknown["status"], "Uncertain")

    def test_extract_symptom_sentences_strips_boilerplate(self):
        samples = [
            "It is evident from the image that the surface of the leaves is covered with dense spots. "
            "This may be caused by Corn rust. "
            "Corn rust mainly occurs on maize leaves and can also infect leaf sheaths."
        ]
        bullets = extract_symptom_sentences(samples, max_bullets=3)
        self.assertEqual(len(bullets), 2)
        self.assertTrue(bullets[0].startswith("The surface of the leaves"))
        self.assertTrue(bullets[1].startswith("Corn rust mainly occurs"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
