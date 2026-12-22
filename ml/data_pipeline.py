"""
Dataset Partitioning and Leakage-Prevention Pipeline for PlantCare AI.

Provides deterministic, stratified 70% Train / 15% Validation / 15% Test
splitting with content-hash deduplication so identical images never leak
across splits.
"""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ml.plant_taxonomy import (
    DEFAULT_PLANT_NAMES_PATH,
    derive_taxonomy,
    export_plant_mapping,
)
from ml.preprocess import (
    DEFAULT_CLASS_NAMES_PATH,
    ImageInput,
    build_class_to_index,
    export_class_mapping,
    open_rgb_image,
)

DEFAULT_SPLIT_RATIOS: Tuple[float, float, float] = (0.70, 0.15, 0.15)
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def compute_image_hash(image_input: ImageInput) -> str:
    """
    Compute a deterministic SHA-256 content hash over decoded RGB pixel data
    and image dimensions to detect duplicate images regardless of file metadata.
    """
    rgb_img = open_rgb_image(image_input)
    hasher = hashlib.sha256()
    hasher.update(f"{rgb_img.size[0]}x{rgb_img.size[1]}:".encode("ascii"))
    hasher.update(rgb_img.tobytes())
    return hasher.hexdigest()


def deduplicate_records(
    records: Iterable[Any],
    image_getter: Callable[[Any], ImageInput] = lambda r: r["image"],
) -> Tuple[List[Any], int]:
    """
    Remove duplicate images by content hash before splitting to prevent data leakage.

    Returns:
        (unique_records, duplicates_removed)
    """
    seen_hashes = set()
    unique_records: List[Any] = []
    duplicates_removed = 0

    for record in records:
        img_hash = compute_image_hash(image_getter(record))
        if img_hash in seen_hashes:
            duplicates_removed += 1
            continue
        seen_hashes.add(img_hash)
        if isinstance(record, dict) and "image_hash" not in record:
            record = {**record, "image_hash": img_hash}
        unique_records.append(record)

    return unique_records, duplicates_removed


def _validate_split_ratios(
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> None:
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("All split ratios must be strictly positive.")
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total:.6f} "
            f"({train_ratio}, {val_ratio}, {test_ratio})."
        )


def stratified_train_val_test_split(
    labels: Sequence[Any],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """
    Partition sample indices into disjoint train (70%), val (15%), and test (15%) sets.

    Uses stratified splitting via scikit-learn for classes with >= 3 samples and
    safely routes rare classes (< 3 samples) to avoid stratification errors while
    preventing empty/overlapping splits.
    """
    from sklearn.model_selection import train_test_split

    _validate_split_ratios(train_ratio, val_ratio, test_ratio)
    n_samples = len(labels)
    if n_samples == 0:
        return {"train": [], "val": [], "test": []}

    indices_by_label: Dict[Any, List[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        indices_by_label[lbl].append(idx)

    stratifiable_indices: List[int] = []
    stratifiable_labels: List[Any] = []
    rare_indices: List[int] = []

    for lbl, idxs in indices_by_label.items():
        if len(idxs) >= 3:
            stratifiable_indices.extend(idxs)
            stratifiable_labels.extend([lbl] * len(idxs))
        else:
            # Keep rare classes (< 3 instances) in training so no class is lost from training
            rare_indices.extend(idxs)

    train_idx: List[int] = list(rare_indices)
    val_idx: List[int] = []
    test_idx: List[int] = []

    if stratifiable_indices:
        holdout_ratio = val_ratio + test_ratio
        # Ensure holdout has at least 2 samples per class when possible for the second split
        tr_idx, temp_idx, _, temp_labels = train_test_split(
            stratifiable_indices,
            stratifiable_labels,
            test_size=holdout_ratio,
            random_state=seed,
            stratify=stratifiable_labels,
        )
        train_idx.extend(tr_idx)

        temp_counts = Counter(temp_labels)
        can_stratify_temp = len(temp_idx) >= 2 and all(c >= 2 for c in temp_counts.values())
        test_share_of_holdout = test_ratio / holdout_ratio

        v_idx, te_idx = train_test_split(
            temp_idx,
            test_size=test_share_of_holdout,
            random_state=seed,
            stratify=temp_labels if can_stratify_temp else None,
        )
        val_idx.extend(v_idx)
        test_idx.extend(te_idx)

    train_set, val_set, test_set = set(train_idx), set(val_idx), set(test_idx)
    assert not (train_set & val_set), "Data leakage detected between train and val."
    assert not (train_set & test_set), "Data leakage detected between train and test."
    assert not (val_set & test_set), "Data leakage detected between val and test."
    assert len(train_set) + len(val_set) + len(test_set) == n_samples

    return {
        "train": sorted(train_idx),
        "val": sorted(val_idx),
        "test": sorted(test_idx),
    }


def partition_records(
    records: Sequence[Dict[str, Any]],
    class_key: str = "class",
    image_key: str = "image",
    text_key: str = "text",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    deduplicate: bool = True,
    class_names_output: Optional[Union[str, Path]] = None,
    plant_names_output: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Deduplicate, perform stratified 70/15/15 partitioning, and map both
    disease classes and plant species to deterministic integer indices.
    """
    working_records = list(records)
    duplicates_removed = 0
    if deduplicate:
        working_records, duplicates_removed = deduplicate_records(
            working_records,
            image_getter=lambda r: r[image_key],
        )

    labels = [str(r[class_key]).strip() for r in working_records]
    if class_names_output is not None:
        class_to_index = export_class_mapping(labels, output_path=class_names_output)
    else:
        class_to_index = build_class_to_index(labels)
    index_to_class = {idx: name for name, idx in class_to_index.items()}

    # Derive plant taxonomy for every record
    derived_plants: List[Optional[str]] = []
    for rec in working_records:
        plant_sp, _, _ = derive_taxonomy(
            str(rec[class_key]).strip(),
            paired_text=rec.get(text_key),
        )
        derived_plants.append(plant_sp)

    known_plants = [p for p in derived_plants if p is not None]
    if plant_names_output is not None and known_plants:
        plant_to_index = export_plant_mapping(known_plants, output_path=plant_names_output)
    else:
        plant_to_index = build_class_to_index(known_plants)
    index_to_plant = {idx: name for name, idx in plant_to_index.items()}

    split_indices = stratified_train_val_test_split(
        labels,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    splits: Dict[str, List[Dict[str, Any]]] = {}
    for split_name, idxs in split_indices.items():
        split_items: List[Dict[str, Any]] = []
        for idx in idxs:
            rec = dict(working_records[idx])
            cls_label = str(rec[class_key]).strip()
            plant_sp = derived_plants[idx]
            has_known_plant = plant_sp is not None and plant_sp in plant_to_index
            rec["label_index"] = class_to_index[cls_label]
            rec["disease_label_index"] = class_to_index[cls_label]
            rec["plant_species"] = plant_sp
            rec["has_known_plant"] = has_known_plant
            rec["plant_label_index"] = plant_to_index[plant_sp] if has_known_plant else 0
            split_items.append(rec)
        splits[split_name] = split_items

    return {
        "splits": splits,
        "class_to_index": class_to_index,
        "index_to_class": index_to_class,
        "plant_to_index": plant_to_index,
        "index_to_plant": index_to_plant,
        "stats": {
            "total_unique": len(working_records),
            "duplicates_removed": duplicates_removed,
            "num_classes": len(class_to_index),
            "num_plants": len(plant_to_index),
            "known_plant_samples": len(known_plants),
            "counts": {k: len(v) for k, v in splits.items()},
        },
    }


def partition_hf_dataset(
    dataset: Iterable[Dict[str, Any]],
    class_column: str = "class",
    image_column: str = "image",
    max_samples: Optional[int] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    deduplicate: bool = True,
    class_names_output: Optional[Union[str, Path]] = DEFAULT_CLASS_NAMES_PATH,
    plant_names_output: Optional[Union[str, Path]] = DEFAULT_PLANT_NAMES_PATH,
) -> Dict[str, Any]:
    """
    Collect records from a Hugging Face Dataset or IterableDataset (streaming),
    deduplicate, and partition into 70% train / 15% validation / 15% test splits.
    """
    collected: List[Dict[str, Any]] = []
    for idx, example in enumerate(dataset):
        if max_samples is not None and idx >= max_samples:
            break
        if example.get(image_column) is None or not example.get(class_column):
            continue
        collected.append(dict(example))

    return partition_records(
        collected,
        class_key=class_column,
        image_key=image_column,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        deduplicate=deduplicate,
        class_names_output=class_names_output,
        plant_names_output=plant_names_output,
    )


def partition_local_image_dir(
    root_dir: Union[str, Path],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    deduplicate: bool = True,
    class_names_output: Optional[Union[str, Path]] = DEFAULT_CLASS_NAMES_PATH,
    plant_names_output: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Scan a directory of `<root_dir>/<class_name>/*` images and partition into
    leakage-free 70% train / 15% val / 15% test splits.
    """
    root_path = Path(root_dir)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root_path}")

    records: List[Dict[str, Any]] = []
    for class_dir in sorted(p for p in root_path.iterdir() if p.is_dir()):
        class_name = class_dir.name
        for file_path in sorted(class_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                records.append({"image": str(file_path), "class": class_name})

    return partition_records(
        records,
        class_key="class",
        image_key="image",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        deduplicate=deduplicate,
        class_names_output=class_names_output,
        plant_names_output=plant_names_output,
    )


def save_split_manifest(
    partition_result: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """
    Save split metadata (class mapping, counts, and serializable record references)
    to a JSON manifest file.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    serializable_splits: Dict[str, List[Dict[str, Any]]] = {}
    for split_name, items in partition_result["splits"].items():
        serializable_splits[split_name] = [
            {
                "class": item.get("class"),
                "label_index": item.get("label_index"),
                "image_hash": item.get("image_hash"),
                **({"image_path": item["image"]} if isinstance(item.get("image"), str) else {}),
            }
            for item in items
        ]

    payload = {
        "stats": partition_result["stats"],
        "class_to_index": partition_result["class_to_index"],
        "splits": serializable_splits,
    }
    with target.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return target
