"""
End-to-End Training, Fine-Tuning & Evaluation Script for PlantCare AI.

Supports dual-head (plant species + disease condition) training by default when
>= 2 plant species are present in the dataset, with single-head fallback.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import tensorflow as tf

from ml.data_pipeline import partition_local_image_dir, partition_records
from ml.dataset_loader import load_plant_dataset
from ml.evaluate import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_REPORT_MD_PATH,
    evaluate_model,
    evaluate_multitask_model,
)
from ml.model import (
    build_mobilenetv2_model,
    build_multitask_mobilenetv2_model,
    unfreeze_for_fine_tuning,
)
from ml.plant_taxonomy import DEFAULT_PLANT_NAMES_PATH
from ml.preprocess import (
    DEFAULT_CLASS_NAMES_PATH,
    build_multitask_tf_dataset,
    build_tf_dataset,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_EXPORT_MODEL_PATH: Path = REPO_ROOT / "backend" / "models" / "plant_disease_model.keras"
DEFAULT_CHECKPOINT_PATH: Path = DEFAULT_ARTIFACTS_DIR / "best_model.keras"


def _filter_records_for_training(
    records: Sequence[Dict[str, Any]],
    top_classes: Optional[int] = None,
    min_samples_per_class: int = 10,
    exclude_classes: Sequence[str] = ("Unknown", "Certain Disease"),
) -> List[Dict[str, Any]]:
    """
    Optionally filter long-tail / noisy labels so every kept class has enough
    samples for stratified 70/15/15 splitting.
    """
    excluded = {c.strip().lower() for c in exclude_classes}
    cleaned = [
        r
        for r in records
        if r.get("image") is not None
        and r.get("class")
        and str(r["class"]).strip().lower() not in excluded
    ]

    counts = Counter(str(r["class"]).strip() for r in cleaned)
    eligible = [
        cls_name
        for cls_name, count in counts.most_common()
        if count >= min_samples_per_class
    ]
    if top_classes is not None:
        eligible = eligible[:top_classes]

    allowed = set(eligible)
    return [r for r in cleaned if str(r["class"]).strip() in allowed]


def collect_hf_records(
    max_samples: Optional[int] = None,
    streaming: bool = True,
    top_classes: Optional[int] = None,
    min_samples_per_class: int = 10,
) -> List[Dict[str, Any]]:
    """Stream or load records from Hugging Face and apply optional class filtering."""
    dataset = load_plant_dataset(split="train", streaming=streaming)
    raw_records: List[Dict[str, Any]] = []
    for idx, example in enumerate(dataset):
        if max_samples is not None and idx >= max_samples:
            break
        if example.get("image") is None or not example.get("class"):
            continue
        raw_records.append(dict(example))

    if top_classes is not None or min_samples_per_class > 1:
        filtered = _filter_records_for_training(
            raw_records,
            top_classes=top_classes,
            min_samples_per_class=min_samples_per_class,
        )
        if filtered:
            return filtered
    return raw_records


def _build_split_datasets(
    partitioned: Dict[str, Any],
    batch_size: int = 32,
    seed: int = 42,
    multitask: bool = False,
) -> Dict[str, tf.data.Dataset]:
    """Convert partitioned splits into preprocessed single-head or dual-head tf.data.Datasets."""
    class_to_index = partitioned["class_to_index"]
    num_classes = len(class_to_index)
    plant_to_index = partitioned.get("plant_to_index", {})
    num_plants = len(plant_to_index)

    datasets: Dict[str, tf.data.Dataset] = {}
    for split_name in ("train", "val", "test"):
        split_records = partitioned["splits"][split_name]
        if not split_records:
            raise ValueError(f"Split '{split_name}' is empty; provide more samples per class.")
        if multitask:
            datasets[split_name] = build_multitask_tf_dataset(
                images=[r["image"] for r in split_records],
                plant_indices=[r["plant_label_index"] for r in split_records],
                disease_indices=[r["disease_label_index"] for r in split_records],
                plant_weights=[1.0 if r.get("has_known_plant") else 0.0 for r in split_records],
                num_plants=num_plants,
                num_diseases=num_classes,
                batch_size=batch_size,
                training=(split_name == "train"),
                seed=seed,
            )
        else:
            datasets[split_name] = build_tf_dataset(
                [r["image"] for r in split_records],
                [r["class"] for r in split_records],
                class_to_index=class_to_index,
                batch_size=batch_size,
                training=(split_name == "train"),
                seed=seed,
                one_hot_num_classes=num_classes,
            )
    return datasets


def train_pipeline(
    partitioned: Dict[str, Any],
    export_model_path: Union[str, Path] = DEFAULT_EXPORT_MODEL_PATH,
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH,
    artifacts_dir: Union[str, Path] = DEFAULT_ARTIFACTS_DIR,
    report_md_path: Optional[Union[str, Path]] = DEFAULT_REPORT_MD_PATH,
    head_epochs: int = 12,
    fine_tune_epochs: int = 5,
    unfreeze_top_layers: int = 25,
    head_lr: float = 1e-3,
    fine_tune_lr: float = 1e-5,
    batch_size: int = 32,
    dropout_rate: float = 0.25,
    weights: Optional[str] = "imagenet",
    seed: int = 42,
    dataset_scope: str = "Held-out test split",
    multitask: bool = True,
) -> Dict[str, Any]:
    """
    Execute model creation, head training, fine-tuning, held-out test
    evaluation, and export to `backend/models/plant_disease_model.keras`.
    """
    tf.keras.utils.set_random_seed(seed)

    class_to_index = partitioned["class_to_index"]
    index_to_class = partitioned["index_to_class"]
    plant_to_index = partitioned.get("plant_to_index", {})
    index_to_plant = partitioned.get("index_to_plant", {})
    num_classes = len(class_to_index)
    num_plants = len(plant_to_index)

    use_multitask = bool(multitask and num_plants >= 2)
    datasets = _build_split_datasets(
        partitioned,
        batch_size=batch_size,
        seed=seed,
        multitask=use_multitask,
    )

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    export_path = Path(export_model_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    if use_multitask:
        model = build_multitask_mobilenetv2_model(
            num_plants=num_plants,
            num_diseases=num_classes,
            dropout_rate=dropout_rate,
            learning_rate=head_lr,
            weights=weights,
        )
    else:
        model = build_mobilenetv2_model(
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            learning_rate=head_lr,
            weights=weights,
        )

    head_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    print(
        f"\n[Phase 1] Training {'dual-head' if use_multitask else 'single-head'} classifier "
        f"for up to {head_epochs} epochs ({num_classes} disease classes, {num_plants} plants, lr={head_lr})..."
    )
    head_history = model.fit(
        datasets["train"],
        validation_data=datasets["val"],
        epochs=head_epochs,
        callbacks=head_callbacks,
        verbose=1,
    )

    fine_tune_history = None
    if fine_tune_epochs > 0:
        unfreeze_for_fine_tuning(
            model,
            unfreeze_top_layers=unfreeze_top_layers,
            learning_rate=fine_tune_lr,
        )
        ft_callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(ckpt_path),
                monitor="val_loss",
                save_best_only=True,
            ),
        ]
        print(
            f"\n[Phase 2] Fine-tuning top {unfreeze_top_layers} MobileNetV2 layers "
            f"for up to {fine_tune_epochs} epochs (lr={fine_tune_lr})..."
        )
        fine_tune_history = model.fit(
            datasets["train"],
            validation_data=datasets["val"],
            epochs=fine_tune_epochs,
            callbacks=ft_callbacks,
            verbose=1,
        )

    model.save(export_path)
    print(f"\n[OK] Exported trained model to {export_path}")

    if use_multitask:
        metrics = evaluate_multitask_model(
            model,
            datasets["test"],
            index_to_plant=index_to_plant,
            index_to_class=index_to_class,
            output_dir=art_dir,
            report_md_path=report_md_path,
            dataset_scope=dataset_scope,
        )
    else:
        metrics = evaluate_model(
            model,
            datasets["test"],
            index_to_class=index_to_class,
            output_dir=art_dir,
            report_md_path=report_md_path,
            dataset_scope=dataset_scope,
        )

    history_payload = {
        "multitask": use_multitask,
        "stats": partitioned["stats"],
        "class_to_index": class_to_index,
        "plant_to_index": plant_to_index,
        "head_epochs_ran": len(head_history.history.get("loss", [])),
        "head_history": {
            k: [float(v) for v in vals] for k, vals in head_history.history.items()
        },
        "fine_tune_epochs_ran": (
            len(fine_tune_history.history.get("loss", [])) if fine_tune_history else 0
        ),
        "fine_tune_history": (
            {k: [float(v) for v in vals] for k, vals in fine_tune_history.history.items()}
            if fine_tune_history
            else {}
        ),
        "evaluation": {
            "accuracy": metrics["accuracy"],
            "plant_accuracy": metrics.get("plant_accuracy"),
            "meets_90_percent_target": metrics["meets_90_percent_target"],
            "macro_avg": metrics["macro_avg"],
            "weighted_avg": metrics["weighted_avg"],
        },
        "export_model_path": str(export_path),
    }

    with (art_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    return {
        "model": model,
        "metrics": metrics,
        "history": history_payload,
        "export_model_path": str(export_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train, fine-tune, evaluate, and export PlantCare AI MobileNetV2."
    )
    parser.add_argument("--source", choices=["hf", "local"], default="hf")
    parser.add_argument("--data-dir", type=str, default=None, help="Local dataset dir when --source local")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap streamed HF samples")
    parser.add_argument("--top-classes", type=int, default=None, help="Keep top N most frequent classes")
    parser.add_argument("--min-samples-per-class", type=int, default=10)
    parser.add_argument("--head-epochs", type=int, default=12)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--unfreeze-top-layers", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--single-head", action="store_true", help="Disable dual-head plant+disease mode.")
    parser.add_argument("--export-path", type=str, default=str(DEFAULT_EXPORT_MODEL_PATH))
    args = parser.parse_args()

    if args.source == "local":
        if not args.data_dir:
            raise ValueError("--data-dir is required when --source local.")
        partitioned = partition_local_image_dir(
            args.data_dir,
            seed=args.seed,
            class_names_output=DEFAULT_CLASS_NAMES_PATH,
        )
        scope = f"Local dataset ({args.data_dir}), 70/15/15 split"
    else:
        records = collect_hf_records(
            max_samples=args.max_samples,
            streaming=True,
            top_classes=args.top_classes,
            min_samples_per_class=args.min_samples_per_class,
        )
        partitioned = partition_records(
            records,
            seed=args.seed,
            deduplicate=True,
            class_names_output=DEFAULT_CLASS_NAMES_PATH,
            plant_names_output=DEFAULT_PLANT_NAMES_PATH,
        )
        scope = (
            f"Hugging Face Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified "
            f"(max_samples={args.max_samples}, top_classes={args.top_classes}, "
            f"unique_samples={partitioned['stats']['total_unique']})"
        )

    result = train_pipeline(
        partitioned,
        export_model_path=args.export_path,
        head_epochs=args.head_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        unfreeze_top_layers=args.unfreeze_top_layers,
        batch_size=args.batch_size,
        seed=args.seed,
        dataset_scope=scope,
        multitask=(not args.single_head),
    )
    print(f"Final Held-out Disease Test Accuracy: {result['metrics']['accuracy'] * 100:.2f}%")
    if result["metrics"].get("plant_accuracy") is not None:
        print(f"Final Held-out Plant Test Accuracy:   {result['metrics']['plant_accuracy'] * 100:.2f}%")


if __name__ == "__main__":
    main()
