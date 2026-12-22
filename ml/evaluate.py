"""
Model Evaluation & Reporting Pipeline for PlantCare AI (Step 5 & Dual-Head Upgrade).

Computes held-out test Accuracy, per-class Precision / Recall / F1-Score,
Confusion Matrix, confusion pairs, and writes JSON, PNG, and Markdown reports
for both single-head disease models and dual-head (plant + disease) models.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DEFAULT_ARTIFACTS_DIR: Path = Path(__file__).resolve().parent / "artifacts"
DEFAULT_REPORT_MD_PATH: Path = Path(__file__).resolve().parents[1] / "docs" / "model_evaluation.md"


def _to_class_indices(arr: Any) -> np.ndarray:
    y_np = arr.numpy() if hasattr(arr, "numpy") else np.asarray(arr)
    if y_np.ndim > 1:
        y_np = np.argmax(y_np, axis=1)
    return y_np.astype(np.int32)


def _extract_targets_and_predictions(
    model: Any,
    test_ds: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a single-head tf.data.Dataset and return (y_true, y_pred, probs)."""
    y_true_parts: List[np.ndarray] = []
    prob_parts: List[np.ndarray] = []

    for batch_x, batch_y in test_ds:
        y_true_parts.append(_to_class_indices(batch_y))
        preds = model.predict(batch_x, verbose=0)
        prob_parts.append(np.asarray(preds, dtype=np.float32))

    if not y_true_parts:
        raise ValueError("Test dataset is empty; cannot compute evaluation metrics.")

    y_true = np.concatenate(y_true_parts, axis=0)
    probs = np.concatenate(prob_parts, axis=0)
    y_pred = np.argmax(probs, axis=1).astype(np.int32)
    return y_true, y_pred, probs


def _extract_multitask_targets_and_predictions(
    model: Any,
    test_ds: Any,
) -> Dict[str, Any]:
    """Run inference over a dual-head tf.data.Dataset yielding (x, y_dict[, w_dict])."""
    y_plant_true_parts: List[np.ndarray] = []
    y_disease_true_parts: List[np.ndarray] = []
    w_plant_parts: List[np.ndarray] = []
    plant_prob_parts: List[np.ndarray] = []
    disease_prob_parts: List[np.ndarray] = []

    for batch in test_ds:
        if len(batch) == 3:
            batch_x, batch_y, batch_w = batch
            w_np = batch_w["plant_prediction"].numpy() if hasattr(batch_w["plant_prediction"], "numpy") else np.asarray(batch_w["plant_prediction"])
        else:
            batch_x, batch_y = batch
            w_np = np.ones(len(batch_y["plant_prediction"]), dtype=np.float32)

        y_plant_true_parts.append(_to_class_indices(batch_y["plant_prediction"]))
        y_disease_true_parts.append(_to_class_indices(batch_y["disease_prediction"]))
        w_plant_parts.append(w_np.astype(np.float32))

        preds = model.predict(batch_x, verbose=0)
        if isinstance(preds, dict):
            plant_probs = preds["plant_prediction"]
            disease_probs = preds["disease_prediction"]
        else:
            plant_probs, disease_probs = preds[0], preds[1]
        plant_prob_parts.append(np.asarray(plant_probs, dtype=np.float32))
        disease_prob_parts.append(np.asarray(disease_probs, dtype=np.float32))

    if not y_disease_true_parts:
        raise ValueError("Test dataset is empty; cannot compute evaluation metrics.")

    y_plant_true = np.concatenate(y_plant_true_parts, axis=0)
    y_disease_true = np.concatenate(y_disease_true_parts, axis=0)
    w_plant = np.concatenate(w_plant_parts, axis=0)
    plant_probs = np.concatenate(plant_prob_parts, axis=0)
    disease_probs = np.concatenate(disease_prob_parts, axis=0)

    known_mask = w_plant > 0.0
    return {
        "y_plant_true": y_plant_true[known_mask],
        "y_plant_pred": np.argmax(plant_probs[known_mask], axis=1).astype(np.int32) if np.any(known_mask) else np.array([], dtype=np.int32),
        "y_disease_true": y_disease_true,
        "y_disease_pred": np.argmax(disease_probs, axis=1).astype(np.int32),
    }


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
    title: str = "PlantCare AI — Test Confusion Matrix",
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
        title=title,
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


def _compute_head_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    plot_path: Path,
    plot_title: str,
) -> Dict[str, Any]:
    """Compute accuracy, P/R/F1 report, confusion matrix, and plot for one head."""
    labels_list = list(range(len(class_names)))
    accuracy = float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0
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

    saved_plot = save_confusion_matrix_plot(cm, class_names, plot_path, title=plot_title)
    return {
        "num_samples": int(len(y_true)),
        "num_classes": len(class_names),
        "accuracy": accuracy,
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
        "confusion_matrix_plot": str(saved_plot),
    }


def write_evaluation_markdown(
    metrics: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """Write a concise Markdown evaluation report summarizing Step 5 / Dual-Head metrics."""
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
        f"- **Disease Classes Evaluated**: {metrics['num_classes']}",
        f"- **Overall Disease Test Accuracy**: **{overall_acc:.2f}%** (PRD/Guide Target: ≥ 90.00% — "
        f"{'MET' if metrics['meets_90_percent_target'] else 'NOT YET MET on current scope'})",
        f"- **Macro Avg (Precision / Recall / F1)**: "
        f"{macro['precision']:.4f} / {macro['recall']:.4f} / {macro['f1-score']:.4f}",
        f"- **Weighted Avg (Precision / Recall / F1)**: "
        f"{weighted['precision']:.4f} / {weighted['recall']:.4f} / {weighted['f1-score']:.4f}",
    ]

    if "plant_accuracy" in metrics:
        plant_acc = metrics["plant_accuracy"] * 100.0
        lines.append(
            f"- **Plant Species Test Accuracy** ({metrics['num_plant_test_samples']} labeled species samples, "
            f"{metrics['num_plants']} species): **{plant_acc:.2f}%**"
        )

    lines.extend(
        [
            "",
            "## Per-Class Disease Metrics",
            "",
            "| Class | Precision | Recall | F1-Score | Support |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )

    for cls_name, cls_stats in metrics["per_class"].items():
        lines.append(
            f"| {cls_name} | {cls_stats['precision']:.4f} | {cls_stats['recall']:.4f} "
            f"| {cls_stats['f1-score']:.4f} | {cls_stats['support']} |"
        )

    if "plant_per_class" in metrics:
        lines.extend(
            [
                "",
                "## Per-Species Plant Metrics",
                "",
                "| Plant Species | Precision | Recall | F1-Score | Support |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for plant_name, p_stats in metrics["plant_per_class"].items():
            lines.append(
                f"| {plant_name} | {p_stats['precision']:.4f} | {p_stats['recall']:.4f} "
                f"| {p_stats['f1-score']:.4f} | {p_stats['support']} |"
            )

    lines.extend(["", "## Top Confused Disease Pairs", ""])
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
    """Evaluate a single-head Keras model on held-out test data."""
    num_classes = len(index_to_class)
    class_names = [index_to_class[i] for i in range(num_classes)]
    y_true, y_pred, _ = _extract_targets_and_predictions(model, test_ds)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = _compute_head_metrics(
        y_true,
        y_pred,
        class_names,
        out_dir / "confusion_matrix.png",
        "PlantCare AI — Disease Confusion Matrix",
    )

    metrics: Dict[str, Any] = {
        "dataset_scope": dataset_scope,
        "num_test_samples": summary["num_samples"],
        "num_classes": num_classes,
        "accuracy": summary["accuracy"],
        "meets_90_percent_target": summary["accuracy"] >= 0.90,
        "macro_avg": summary["macro_avg"],
        "weighted_avg": summary["weighted_avg"],
        "per_class": summary["per_class"],
        "confusion_matrix": summary["confusion_matrix"],
        "top_confused_pairs": summary["top_confused_pairs"],
        "confusion_matrix_plot": summary["confusion_matrix_plot"],
    }

    with (out_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if report_md_path is not None:
        write_evaluation_markdown(metrics, report_md_path)

    return metrics


def evaluate_multitask_model(
    model: Any,
    test_ds: Any,
    index_to_plant: Dict[int, str],
    index_to_class: Dict[int, str],
    output_dir: Union[str, Path] = DEFAULT_ARTIFACTS_DIR,
    report_md_path: Optional[Union[str, Path]] = DEFAULT_REPORT_MD_PATH,
    dataset_scope: str = "Held-out test split (Dual-Head)",
) -> Dict[str, Any]:
    """Evaluate a dual-head (plant + disease) model on held-out test data."""
    plant_names = [index_to_plant[i] for i in range(len(index_to_plant))]
    class_names = [index_to_class[i] for i in range(len(index_to_class))]
    extracted = _extract_multitask_targets_and_predictions(model, test_ds)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    disease_summary = _compute_head_metrics(
        extracted["y_disease_true"],
        extracted["y_disease_pred"],
        class_names,
        out_dir / "confusion_matrix.png",
        "PlantCare AI — Disease Confusion Matrix",
    )
    plant_summary = _compute_head_metrics(
        extracted["y_plant_true"],
        extracted["y_plant_pred"],
        plant_names,
        out_dir / "plant_confusion_matrix.png",
        "PlantCare AI — Plant Species Confusion Matrix",
    )

    metrics: Dict[str, Any] = {
        "dataset_scope": dataset_scope,
        "num_test_samples": disease_summary["num_samples"],
        "num_classes": len(class_names),
        "accuracy": disease_summary["accuracy"],
        "meets_90_percent_target": disease_summary["accuracy"] >= 0.90,
        "macro_avg": disease_summary["macro_avg"],
        "weighted_avg": disease_summary["weighted_avg"],
        "per_class": disease_summary["per_class"],
        "confusion_matrix": disease_summary["confusion_matrix"],
        "top_confused_pairs": disease_summary["top_confused_pairs"],
        "confusion_matrix_plot": disease_summary["confusion_matrix_plot"],
        "num_plants": len(plant_names),
        "num_plant_test_samples": plant_summary["num_samples"],
        "plant_accuracy": plant_summary["accuracy"],
        "plant_macro_avg": plant_summary["macro_avg"],
        "plant_weighted_avg": plant_summary["weighted_avg"],
        "plant_per_class": plant_summary["per_class"],
        "plant_confusion_matrix": plant_summary["confusion_matrix"],
        "plant_confusion_matrix_plot": plant_summary["confusion_matrix_plot"],
    }

    with (out_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if report_md_path is not None:
        write_evaluation_markdown(metrics, report_md_path)

    return metrics
