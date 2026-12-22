"""
Verification suite for Step 6 & Upgrade: Disease Advisory, Medicines, Purchase Links & EN/GU/HI Localization.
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

from app.services.advisory import (  # noqa: E402
    DEFAULT_DISEASE_INFO_PATH,
    get_disease_advisory,
    get_localized_disclaimer,
    load_disease_info,
    normalize_language,
)
from ml.extract_disease_info import extract_symptom_sentences  # noqa: E402
from ml.preprocess import load_class_mapping  # noqa: E402


class TestStep6AdvisoryKnowledgeBase(unittest.TestCase):
    def test_disease_info_json_covers_all_trained_classes_and_medicines(self):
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

            if entry["status"].lower() in {"diseased", "pest detected"}:
                self.assertGreater(len(entry["medicines"]), 0)
            else:
                self.assertEqual(entry["medicines"], [])

    def test_low_confidence_and_unknown_fallbacks_suppress_medicines(self):
        load_disease_info.cache_clear()
        kb = load_disease_info()
        self.assertIn("low_confidence", kb["fallbacks"])
        self.assertIn("unknown", kb["fallbacks"])

        high_conf = get_disease_advisory("Citrus Greening", 0.91, knowledge_base=kb)
        self.assertFalse(high_conf["is_low_confidence"])
        self.assertEqual(high_conf["plant"], "Citrus")
        self.assertGreater(len(high_conf["medicines"]), 0)
        for med in high_conf["medicines"]:
            self.assertGreater(len(med["purchase_links"]), 0)
            for link in med["purchase_links"]:
                self.assertTrue(link["url"].startswith("https://"))

        healthy = get_disease_advisory("Healthy", 0.96, knowledge_base=kb)
        self.assertEqual(healthy["medicines"], [])

        low_conf = get_disease_advisory("Citrus Greening", 0.69, knowledge_base=kb)
        self.assertTrue(low_conf["is_low_confidence"])
        self.assertEqual(low_conf["status"], "Uncertain")
        self.assertEqual(low_conf["medicines"], [])
        self.assertEqual(low_conf["top_candidate_class"], "Citrus Greening")

        unknown = get_disease_advisory("NonExistentDisease", 0.95, knowledge_base=kb)
        self.assertTrue(unknown["is_low_confidence"])
        self.assertEqual(unknown["medicines"], [])

    def test_gujarati_and_hindi_localization_with_english_fallback(self):
        load_disease_info.cache_clear()
        kb = load_disease_info()

        gu = get_disease_advisory("Tomato Target Spot", 0.92, knowledge_base=kb, lang="gu")
        hi = get_disease_advisory("Tomato Target Spot", 0.92, knowledge_base=kb, lang="hi")
        fallback_en = get_disease_advisory("Tomato Target Spot", 0.92, knowledge_base=kb, lang="fr")

        self.assertIn("ટામેટા", gu["plant"])
        self.assertIn("टमाटर", hi["plant"])
        self.assertEqual(fallback_en["plant"], "Tomato")
        self.assertEqual(normalize_language("gu-IN,gu;q=0.9"), "gu")
        self.assertEqual(normalize_language("hi_IN"), "hi")
        self.assertEqual(normalize_language("es"), "en")

        self.assertNotEqual(get_localized_disclaimer("gu", kb), get_localized_disclaimer("en", kb))
        self.assertNotEqual(get_localized_disclaimer("hi", kb), get_localized_disclaimer("en", kb))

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
