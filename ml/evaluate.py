"""
Model Evaluation & Reporting Pipeline for PlantCare AI (Step 5).

Computes held-out test Accuracy, per-class Precision / Recall / F1-Score,
Confusion Matrix, confusion pairs, and writes JSON, PNG, and Markdown reports.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DEFAULT_ARTIFACTS_DIR: Path = Path(__file__).resolve().parent / "artifacts"
DEFAULT_REPORT_MD_PATH: Path = Path(__file__).resolve().parents[1] / "docs" / "model_evaluation.md"


def _extract_targets_and_predictions(
    model: Any,
    test_ds: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a tf.data.Dataset and return (y_true, y_pred, probs)."""
    y_true_parts: List[np.ndarray] = []
    prob_parts: List[np.ndarray] = []

    for batch_x, batch_y in test_ds:
        y_np = batch_y.numpy() if hasattr(batch_y, "numpy") else np.asarray(batch_y)
        if y_np.ndim > 1:
            y_np = np.argmax(y_np, axis=1)
        y_true_parts.append(y_np.astype(np.int32))

        preds = model.predict(batch_x, verbose=0)
        prob_parts.append(np.asarray(preds, dtype=np.float32))

    if not y_true_parts:
        raise ValueError("Test dataset is empty; cannot compute evaluation metrics.")

    y_true = np.concatenate(y_true_parts, axis=0)
    probs = np.concatenate(prob_parts, axis=0)
    y_pred = np.argmax(probs, axis=1).astype(np.int32)
    return y_true, y_pred, probs


def _top_confused_pairs(
    cm: np.ndarray,
    class_names: List[str],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Return the most frequent misclassified (true -> predicted) class pairs."""
    pairs: List[Dict[str, Any]] = []
    num_classes = len(class_names)
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true_class": class_names[i],
                        "predicted_class": class_names[j],
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda item: item["count"], reverse=True)
    return pairs[:top_k]


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Union[str, Path],
) -> Path:
    """Render and save a labeled confusion matrix PNG using headless matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    n = len(class_names)
    fig_size = max(6.0, min(18.0, 0.55 * n + 3.0))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_names = [name[:24] + "..." if len(name) > 27 else name for name in class_names]
    ticks = np.arange(n)
    ax.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=short_names,
        yticklabels=short_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="PlantCare AI — Test Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    if n <= 20:
        thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
        for i in range(n):
            for j in range(n):
                ax.text(
                    j,
                    i,
                    format(int(cm[i, j]), "d"),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8,
                )

    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def write_evaluation_markdown(
    metrics: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """Write a concise Markdown evaluation report summarizing Step 5 metrics."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    overall_acc = metrics["accuracy"] * 100.0
    macro = metrics["macro_avg"]
    weighted = metrics["weighted_avg"]

    lines = [
        "# PlantCare AI — Model Evaluation Report",
        "",
        f"- **Dataset Scope**: {metrics['dataset_scope']}",
        f"- **Test Samples**: {metrics['num_test_samples']}",
        f"- **Classes Evaluated**: {metrics['num_classes']}",
        f"- **Overall Test Accuracy**: **{overall_acc:.2f}%** (PRD/Guide Target: ≥ 90.00% — "
        f"{'MET' if metrics['meets_90_percent_target'] else 'NOT YET MET on current scope'})",
        f"- **Macro Avg (Precision / Recall / F1)**: "
        f"{macro['precision']:.4f} / {macro['recall']:.4f} / {macro['f1-score']:.4f}",
        f"- **Weighted Avg (Precision / Recall / F1)**: "
        f"{weighted['precision']:.4f} / {weighted['recall']:.4f} / {weighted['f1-score']:.4f}",
        "",
        "## Per-Class Metrics",
        "",
        "| Class | Precision | Recall | F1-Score | Support |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]

    for cls_name, cls_stats in metrics["per_class"].items():
        lines.append(
            f"| {cls_name} | {cls_stats['precision']:.4f} | {cls_stats['recall']:.4f} "
            f"| {cls_stats['f1-score']:.4f} | {cls_stats['support']} |"
        )

    lines.extend(["", "## Top Confused Pairs", ""])
    if metrics["top_confused_pairs"]:
        lines.append("| True Class | Predicted Class | Count |")
        lines.append("| :--- | :--- | ---: |")
        for pair in metrics["top_confused_pairs"]:
            lines.append(
                f"| {pair['true_class']} | {pair['predicted_class']} | {pair['count']} |"
            )
    else:
        lines.append("No misclassifications observed on the evaluated test set.")

    lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def evaluate_model(
    model: Any,
    test_ds: Any,
    index_to_class: Dict[int, str],
    output_dir: Union[str, Path] = DEFAULT_ARTIFACTS_DIR,
    report_md_path: Optional[Union[str, Path]] = DEFAULT_REPORT_MD_PATH,
    dataset_scope: str = "Held-out test split",
) -> Dict[str, Any]:
    """
    Evaluate a trained Keras model on held-out test data and export metrics,
    confusion matrix PNG, and an evaluation summary report.
    """
    num_classes = len(index_to_class)
    class_names = [index_to_class[i] for i in range(num_classes)]
    labels_list = list(range(num_classes))

    y_true, y_pred, _ = _extract_targets_and_predictions(model, test_ds)

    accuracy = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_list,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_list)

    per_class: Dict[str, Dict[str, Any]] = {}
    for cls_name in class_names:
        cls_metrics = report.get(cls_name, {})
        per_class[cls_name] = {
            "precision": float(cls_metrics.get("precision", 0.0)),
            "recall": float(cls_metrics.get("recall", 0.0)),
            "f1-score": float(cls_metrics.get("f1-score", 0.0)),
            "support": int(cls_metrics.get("support", 0)),
        }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_path = save_confusion_matrix_plot(cm, class_names, out_dir / "confusion_matrix.png")

    metrics: Dict[str, Any] = {
        "dataset_scope": dataset_scope,
        "num_test_samples": int(len(y_true)),
        "num_classes": num_classes,
        "accuracy": accuracy,
        "meets_90_percent_target": accuracy >= 0.90,
        "macro_avg": {
            "precision": float(report["macro avg"]["precision"]),
            "recall": float(report["macro avg"]["recall"]),
            "f1-score": float(report["macro avg"]["f1-score"]),
        },
        "weighted_avg": {
            "precision": float(report["weighted avg"]["precision"]),
            "recall": float(report["weighted avg"]["recall"]),
            "f1-score": float(report["weighted avg"]["f1-score"]),
        },
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "top_confused_pairs": _top_confused_pairs(cm, class_names),
        "confusion_matrix_plot": str(cm_path),
    }

    metrics_path = out_dir / "evaluation_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if report_md_path is not None:
        write_evaluation_markdown(metrics, report_md_path)

    return metrics


if __name__ == "__main__":
    import argparse
    import tensorflow as tf
    from ml.data_pipeline import partition_local_image_dir
    from ml.preprocess import build_tf_dataset, load_class_mapping

    parser = argparse.ArgumentParser(description="Evaluate a saved Keras model on a local test dataset.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="backend/models/plant_disease_model.keras",
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    loaded_model = tf.keras.models.load_model(args.model_path)
    class_to_index, index_to_class = load_class_mapping()
    partitioned = partition_local_image_dir(args.data_dir, class_names_output=None)
    test_records = partitioned["splits"]["test"]
    test_ds = build_tf_dataset(
        [r["image"] for r in test_records],
        [r["class"] for r in test_records],
        class_to_index=class_to_index,
        batch_size=args.batch_size,
        training=False,
        one_hot_num_classes=len(class_to_index),
    )
    result = evaluate_model(loaded_model, test_ds, index_to_class)
    print(f"Test Accuracy: {result['accuracy'] * 100:.2f}%")
