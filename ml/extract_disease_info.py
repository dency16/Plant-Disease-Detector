"""
Disease Advisory Knowledge Base Extractor for PlantCare AI (Step 6).

Streams paired diagnostic text from `Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified`
for the trained classes in `ml/class_names.json`, extracts visual symptom cues,
combines them with structured agricultural guidance (plant, scientific name,
severity, organic/sanitation/chemical remedies), adds low-confidence (< 70%)
fallback advisories, and writes `backend/app/disease_info.json`.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence

from ml.dataset_loader import load_plant_dataset
from ml.preprocess import DEFAULT_CLASS_NAMES_PATH, load_class_mapping

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH: Path = REPO_ROOT / "backend" / "app" / "disease_info.json"
LOW_CONFIDENCE_THRESHOLD: float = 0.70

# Reviewed agricultural metadata complementing dataset visual-symptom text
CURATED_CLASS_METADATA: Dict[str, Dict[str, Any]] = {
    "Black Rot Of Grapes": {
        "plant": "Grape",
        "disease": "Black Rot of Grapes",
        "scientific_name": "Guignardia bidwellii (anamorph: Phyllosticta ampelicida)",
        "status": "Diseased",
        "severity": "High",
        "remedies": {
            "organic": [
                "Apply wettable sulfur or copper-based organic fungicide early in the growing season according to label directions.",
                "Improve canopy airflow via selective shoot thinning and trellis pruning so foliage dries quickly after rain.",
            ],
            "sanitation": [
                "Remove and destroy mummified berries, infected leaves, and lesioned canes during pruning and harvest.",
                "Clear fallen vineyard debris before spring bud break to reduce overwintering spore inoculum.",
            ],
            "chemical": [
                "Consult local viticulture extension guidance for targeted protectant fungicides (e.g., mancozeb or captan) or QoI/DMI rotations during high-risk bloom periods.",
                "Rotate fungicide FRAC groups to prevent resistance development.",
            ],
        },
    },
    "Citrus Greening": {
        "plant": "Citrus",
        "disease": "Citrus Greening (Huanglongbing / HLB)",
        "scientific_name": "Candidatus Liberibacter asiaticus",
        "status": "Diseased",
        "severity": "High",
        "remedies": {
            "organic": [
                "Use horticultural mineral oils or neem/insecticidal soaps to help suppress Asian citrus psyllid nymph populations on new flush.",
                "Support tree vigor with balanced micronutrients (zinc, iron, manganese, boron) to reduce stress symptoms.",
            ],
            "sanitation": [
                "Report suspected Huanglongbing cases to your local agricultural extension office immediately; it is a regulated quarantine disease in many regions.",
                "Remove and safely destroy severely infected trees so they do not serve as inoculum reservoirs, and never propagate budwood from infected trees.",
            ],
            "chemical": [
                "Implement area-wide Asian citrus psyllid vector management using extension-approved systemic or foliar insecticides.",
                "Note that no curative chemical spray eliminates the causal bacterium once a tree is systemically infected.",
            ],
        },
    },
    "Corn Rust": {
        "plant": "Corn (Maize)",
        "disease": "Corn Rust (Common Maize Rust)",
        "scientific_name": "Puccinia sorghi",
        "status": "Diseased",
        "severity": "Moderate",
        "remedies": {
            "organic": [
                "Prioritize rust-resistant corn hybrids in future plantings and stagger planting dates to avoid peak spore arrival.",
                "Avoid excessive nitrogen fertilization, which promotes dense, humid canopies favorable to rust pustules.",
            ],
            "sanitation": [
                "Scout lower and mid-canopy leaves regularly during cool, humid weather to catch early pustule development.",
                "Till or compost heavily infected crop residue after harvest where compatible with soil conservation practices.",
            ],
            "chemical": [
                "For susceptible sweet corn or high-value seed fields exceeding economic thresholds, apply an extension-recommended strobilurin (QoI) or triazole (DMI) fungicide.",
                "Avoid unnecessary late-season sprays once the crop approaches physiological maturity.",
            ],
        },
    },
    "Healthy": {
        "plant": "Plant Leaf (Healthy)",
        "disease": "Healthy — No Disease Detected",
        "scientific_name": "No pathogen detected",
        "status": "Healthy",
        "severity": "Low",
        "remedies": {
            "organic": [
                "Maintain consistent root-zone watering and balanced organic nutrition to sustain natural disease resistance.",
                "Encourage beneficial insects and soil biodiversity with compost mulch.",
            ],
            "sanitation": [
                "Keep garden tools clean and inspect foliage periodically for early spots, curling, or pests.",
                "Avoid overhead evening irrigation to keep leaf surfaces dry overnight.",
            ],
            "chemical": [
                "No fungicide or pesticide treatment is needed for healthy foliage.",
                "Avoid preventive broad-spectrum sprays unless local disease pressure warrants protection.",
            ],
        },
    },
    "Leaf Blight Of Grape": {
        "plant": "Grape",
        "disease": "Leaf Blight of Grape (Isariopsis Leaf Spot)",
        "scientific_name": "Pseudocercospora vitis",
        "status": "Diseased",
        "severity": "Moderate",
        "remedies": {
            "organic": [
                "Apply copper hydroxide or Bordeaux-style organic copper sprays preventively during humid weather, following label pre-harvest intervals.",
                "Train and prune vines to maximize sunlight penetration and airflow through the canopy.",
            ],
            "sanitation": [
                "Prune out heavily blighted leaves and collect fallen leaf litter after leaf drop to reduce overwintering fungi.",
                "Keep weeds controlled beneath vines to reduce lower-canopy humidity.",
            ],
            "chemical": [
                "Apply registered protectant or systemic grape fungicides (e.g., mancozeb or triazole-based programs) per local viticulture guidelines when wet conditions persist.",
                "Alternate modes of action across consecutive sprays.",
            ],
        },
    },
    "Lycorma Delicatula": {
        "plant": "Multiple Woody Hosts (Grape, Fruit & Ornamental Trees)",
        "disease": "Spotted Lanternfly Infestation",
        "scientific_name": "Lycorma delicatula",
        "status": "Pest Detected",
        "severity": "High",
        "remedies": {
            "organic": [
                "Scrape and destroy overwintering egg masses (coated in gray mud-like secretion) into rubbing alcohol or hand sanitizer during fall and winter.",
                "Use wildlife-safe sticky/circle trunk traps and insecticidal soap or neem oil sprays on early instar nymphs.",
            ],
            "sanitation": [
                "Check vehicles, firewood, outdoor furniture, and nursery stock before moving them out of quarantined areas.",
                "Remove preferred invasive host trees such as Tree of Heaven (Ailanthus altissima) where permitted, and clean honeydew/sooty mold residue.",
            ],
            "chemical": [
                "Report sightings to state or local agriculture authorities if Spotted Lanternfly is newly detected in your region.",
                "For severe vineyard or orchard infestations, consult extension specialists for targeted contact or systemic insecticide options (avoiding applications during bloom to protect pollinators).",
            ],
        },
    },
    "Tomato Spot Blight": {
        "plant": "Tomato",
        "disease": "Tomato Spot Blight (Septoria / Fish-Eye Leaf Spot)",
        "scientific_name": "Septoria lycopersici",
        "status": "Diseased",
        "severity": "Moderate",
        "remedies": {
            "organic": [
                "Apply organic copper-based or Bacillus subtilis bio-fungicide sprays at the first sign of lower-leaf spots.",
                "Mulch beneath tomato plants with clean straw or plastic mulch to block soil splash onto lower foliage.",
            ],
            "sanitation": [
                "Remove and discard infected lower leaves promptly (do not compost diseased foliage) and sanitize pruning shears between plants.",
                "Water only at the base via drip irrigation and practice a 2–3 year rotation away from solanaceous crops.",
            ],
            "chemical": [
                "Use a labeled protectant fungicide such as chlorothalonil or mancozeb on a 7–10 day schedule during wet weather, observing pre-harvest intervals.",
                "Ensure thorough coverage of lower leaf undersides.",
            ],
        },
    },
    "Tomato Target Spot": {
        "plant": "Tomato",
        "disease": "Tomato Target Spot",
        "scientific_name": "Corynespora cassiicola",
        "status": "Diseased",
        "severity": "Moderate",
        "remedies": {
            "organic": [
                "Apply copper or biological protectant sprays (e.g., Bacillus amyloliquefaciens) early when warm, humid conditions favor spread.",
                "Increase plant spacing and stake/prune lower suckers to improve inner-canopy ventilation.",
            ],
            "sanitation": [
                "Remove heavily spotted lower leaves from the inner crown and clear all plant debris at the end of the season.",
                "Avoid working in wet tomato foliage to prevent mechanical spore transfer, and rotate crops away from tomatoes/peppers.",
            ],
            "chemical": [
                "Apply extension-recommended fungicides targeting Corynespora (such as azoxystrobin, difenoconazole, or chlorothalonil rotations) in high-humidity periods.",
                "Follow label rotation limits to avoid fungicide resistance.",
            ],
        },
    },
}

FALLBACK_ADVISORIES: Dict[str, Dict[str, Any]] = {
    "low_confidence": {
        "plant": "Unconfirmed Plant Species",
        "disease": "Inconclusive Screening Result (Low Confidence < 70%)",
        "scientific_name": "N/A — Confidence below 70% threshold",
        "status": "Uncertain",
        "severity": "Moderate",
        "description": (
            "The model's prediction confidence is below 70%. The image may contain "
            "poor lighting, motion blur, complex background clutter, multiple overlapping "
            "symptoms, or a plant condition outside the currently trained classes."
        ),
        "visual_symptoms": [
            "Automated screening could not reliably match visual patterns to a known class.",
            "Consider capturing a sharp, well-lit close-up of a single affected leaf against a plain background.",
        ],
        "remedies": {
            "organic": [
                "Retake the photograph in natural daylight with the affected leaf filling most of the frame.",
                "Avoid drastic chemical treatments until the condition is confirmed.",
            ],
            "sanitation": [
                "Isolate or monitor the plant and inspect nearby leaves for clearer diagnostic symptoms.",
                "Sanitize pruning tools after handling symptomatic foliage as a precaution.",
            ],
            "chemical": [
                "Do not apply targeted pesticides or fungicides based solely on an inconclusive (< 70%) prediction.",
                "Consult a local agricultural extension office or certified agronomist for confirmation.",
            ],
        },
        "recommendations": [
            "Retake a clear, well-lit close-up photo of a single leaf against a neutral background.",
            "Compare symptoms on multiple leaves of the same plant rather than relying on one photo.",
            "Avoid applying targeted chemical sprays until a higher-confidence match or expert review is obtained.",
            "Consult a local agricultural extension specialist if symptoms worsen or spread.",
        ],
    },
    "unknown": {
        "plant": "Unsupported or Unrecognized Subject",
        "disease": "Unsupported Class / Non-Leaf Input",
        "scientific_name": "N/A",
        "status": "Uncertain",
        "severity": "Low",
        "description": (
            "This input could not be matched to any supported plant disease class in the "
            "knowledge base. AI screening is limited to the supported crop conditions."
        ),
        "visual_symptoms": [
            "No matching visual profile found in the current disease advisory database.",
        ],
        "remedies": {
            "organic": [
                "Upload a close-up photo of a plant leaf from a supported crop.",
            ],
            "sanitation": [
                "Monitor plant health and keep tools clean when inspecting symptomatic crops.",
            ],
            "chemical": [
                "Seek local agronomic advice before applying any chemical treatment.",
            ],
        },
        "recommendations": [
            "Verify that the uploaded photo clearly shows a plant leaf from a supported crop.",
            "Ensure the leaf is in focus, well-lit, and free of heavy glare or shadows.",
            "Consult an agricultural expert for plants or pests not covered by the model.",
        ],
    },
}


def extract_symptom_sentences(raw_texts: Sequence[str], max_bullets: int = 3) -> List[str]:
    """
    Parse paired dataset descriptions and extract concise, non-boilerplate
    visual symptom sentences.
    """
    if not raw_texts:
        return []

    boilerplate_patterns = (
        r"^based on (my )?observation",
        r"^through observation",
        r"^according to (the )?(observation|image)",
        r"^after observation",
        r"^for this image",
        r"^it is evident from the image",
        r"^i (notice|see|have noticed|confirm)",
        r"^this (anomaly|situation|symptom )?may be caused by",
        r"^these (abnormal situations|spots) (are|may be)",
    )

    seen = set()
    bullets: List[str] = []

    for text in raw_texts:
        # Split into sentences cleanly
        cleaned = re.sub(r"\s+", " ", text).strip()
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        for sentence in sentences:
            s = sentence.strip()
            if len(s) < 25:
                continue
            lower = s.lower()
            # Keep the initial visual observation if it describes concrete symptoms,
            # while stripping leading observation filler phrasing.
            s = re.sub(
                r"^(based on (my )?observation|through observation|according to (the )?(observation|image)|after observation|for this image|it is evident from the image(?: that)?),?\s*",
                "",
                s,
                flags=re.IGNORECASE,
            ).strip()
            s = re.sub(
                r"^(i (find that|notice|see|have noticed)(?: that)?|you can see)\s*",
                "",
                s,
                flags=re.IGNORECASE,
            ).strip()
            if not s:
                continue
            s = s[0].upper() + s[1:]
            lower = s.lower()
            if any(re.match(pat, lower) for pat in boilerplate_patterns):
                continue
            if lower in seen:
                continue
            seen.add(lower)
            bullets.append(s)
            if len(bullets) >= max_bullets:
                return bullets

    return bullets


def build_recommendations_list(remedies: Dict[str, List[str]]) -> List[str]:
    """Flatten categorized remedies into a concise ordered recommendations list."""
    ordered: List[str] = []
    for category, label in (
        ("sanitation", "Sanitation"),
        ("organic", "Organic / Cultural"),
        ("chemical", "Chemical / Extension"),
    ):
        for item in remedies.get(category, []):
            ordered.append(f"[{label}] {item}")
    return ordered


def collect_dataset_texts(
    target_classes: Sequence[str],
    max_scan: int = 3000,
    samples_per_class: int = 3,
) -> Dict[str, List[str]]:
    """
    Stream the Hugging Face dataset and collect representative paired `text`
    entries for each class in `target_classes`.
    """
    targets = set(target_classes)
    collected: Dict[str, List[str]] = defaultdict(list)
    dataset = load_plant_dataset(split="train", streaming=True)

    for idx, example in enumerate(dataset):
        if idx >= max_scan:
            break
        cls_name = str(example.get("class", "")).strip()
        text_val = str(example.get("text", "")).strip()
        if cls_name in targets and text_val and len(collected[cls_name]) < samples_per_class:
            if text_val not in collected[cls_name]:
                collected[cls_name].append(text_val)
        if len(collected) == len(targets) and all(
            len(collected[c]) >= samples_per_class for c in targets
        ):
            break

    return dict(collected)


def build_disease_info(
    target_classes: Sequence[str],
    dataset_texts: Dict[str, List[str]],
    confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Assemble the complete structured advisory dictionary ready to write to
    `backend/app/disease_info.json`.
    """
    classes_payload: Dict[str, Dict[str, Any]] = {}

    for cls_name in target_classes:
        meta = CURATED_CLASS_METADATA.get(cls_name)
        raw_texts = dataset_texts.get(cls_name, [])
        extracted_symptoms = extract_symptom_sentences(raw_texts, max_bullets=3)
        excerpt = raw_texts[0][:400].strip() if raw_texts else ""
        if raw_texts and len(raw_texts[0]) > 400:
            excerpt += "..."

        if meta is None:
            remedies = {
                "organic": ["Improve airflow, monitor moisture, and remove heavily affected leaves."],
                "sanitation": ["Sanitize pruning tools and isolate symptomatic plants."],
                "chemical": ["Consult local agricultural extension guidance before applying treatments."],
            }
            entry = {
                "plant": cls_name.split()[0] if cls_name else "Plant",
                "disease": cls_name,
                "scientific_name": "Pending taxonomic review",
                "status": "Healthy" if "healthy" in cls_name.lower() else "Diseased",
                "severity": "Low" if "healthy" in cls_name.lower() else "Moderate",
                "description": extracted_symptoms[0] if extracted_symptoms else f"Condition classified as {cls_name}.",
                "visual_symptoms": extracted_symptoms or [f"Visual symptoms consistent with {cls_name}."],
                "dataset_text_sample": excerpt,
                "remedies": remedies,
                "recommendations": build_recommendations_list(remedies),
            }
        else:
            remedies = meta["remedies"]
            description = (
                " ".join(extracted_symptoms[:2])
                if extracted_symptoms
                else f"{meta['disease']} ({meta['scientific_name']})."
            )
            entry = {
                "plant": meta["plant"],
                "disease": meta["disease"],
                "scientific_name": meta["scientific_name"],
                "status": meta["status"],
                "severity": meta["severity"],
                "description": description,
                "visual_symptoms": extracted_symptoms or [f"Characteristic symptoms of {meta['disease']}."],
                "dataset_text_sample": excerpt,
                "remedies": remedies,
                "recommendations": build_recommendations_list(remedies),
            }

        classes_payload[cls_name] = entry

    return {
        "schema_version": "1.0.0",
        "source_dataset": "Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified",
        "confidence_threshold": confidence_threshold,
        "classes": classes_payload,
        "fallbacks": FALLBACK_ADVISORIES,
    }


def extract_and_save_disease_info(
    class_names_path: Path = DEFAULT_CLASS_NAMES_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    max_scan: int = 3000,
) -> Dict[str, Any]:
    """Run extraction from Hugging Face paired text and write `backend/app/disease_info.json`."""
    class_to_index, _ = load_class_mapping(class_names_path)
    target_classes = list(class_to_index.keys())

    dataset_texts = collect_dataset_texts(target_classes, max_scan=max_scan)
    payload = build_disease_info(target_classes, dataset_texts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"[OK] Exported advisory knowledge base for {len(payload['classes'])} classes "
        f"(plus {len(payload['fallbacks'])} fallback entries) to {output_path}"
    )
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract disease advisory JSON from Hugging Face dataset.")
    parser.add_argument("--class-names", type=Path, default=DEFAULT_CLASS_NAMES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--max-scan", type=int, default=3000)
    args = parser.parse_args()

    extract_and_save_disease_info(
        class_names_path=args.class_names,
        output_path=args.output,
        max_scan=args.max_scan,
    )
