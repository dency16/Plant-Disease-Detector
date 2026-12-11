"""
Verification suite for Step 4 (MobileNetV2 Architecture) and Step 5 (Training, Fine-Tuning & Evaluation).
"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.data_pipeline import partition_records  # noqa: E402
from ml.model import build_mobilenetv2_model, unfreeze_for_fine_tuning  # noqa: E402
from ml.train import train_pipeline  # noqa: E402


class TestStep4And5Pipeline(unittest.TestCase):
    def test_step4_mobilenetv2_architecture_and_compile(self):
        model = build_mobilenetv2_model(num_classes=5, weights=None)

        self.assertEqual(model.input_shape, (None, 224, 224, 3))
        self.assertEqual(model.output_shape, (None, 5))

        backbone = next(
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower()
        )
        self.assertFalse(backbone.trainable)

        layer_types = [type(layer).__name__ for layer in model.layers]
        self.assertIn("GlobalAveragePooling2D", layer_types)
        self.assertIn("Dropout", layer_types)
        self.assertIn("Dense", layer_types)

        dropout_layer = model.get_layer("head_dropout")
        self.assertAlmostEqual(float(dropout_layer.rate), 0.25)

        dense_layer = model.get_layer("disease_predictions")
        self.assertEqual(dense_layer.activation.__name__, "softmax")

        self.assertIsInstance(model.optimizer, tf.keras.optimizers.Adam)
        self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 1e-3, places=6)
        self.assertIsInstance(model.loss, tf.keras.losses.CategoricalCrossentropy)

    def test_step5_unfreeze_top_layers_and_keep_batchnorm_frozen(self):
        model = build_mobilenetv2_model(num_classes=4, weights=None)
        unfreeze_for_fine_tuning(model, unfreeze_top_layers=25, learning_rate=1e-5)

        backbone = next(
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower()
        )
        self.assertTrue(backbone.trainable)

        total_layers = len(backbone.layers)
        trainable_non_bn = [
            layer
            for layer in backbone.layers[-25:]
            if not isinstance(layer, tf.keras.layers.BatchNormalization) and layer.trainable
        ]
        frozen_bn = [
            layer
            for layer in backbone.layers[-25:]
            if isinstance(layer, tf.keras.layers.BatchNormalization) and not layer.trainable
        ]
        self.assertGreater(len(trainable_non_bn), 0)
        self.assertEqual(
            len(frozen_bn),
            sum(1 for l in backbone.layers[-25:] if isinstance(l, tf.keras.layers.BatchNormalization)),
        )
        self.assertTrue(all(not l.trainable for l in backbone.layers[: total_layers - 25]))
        self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 1e-5, places=7)

    def test_step5_end_to_end_training_finetune_evaluate_and_export(self):
        # Build synthetic 3-class dataset with 20 distinct images per class
        records = []
        colors = [(200, 30, 30), (30, 200, 30), (30, 30, 200)]
        class_names = ["ClassA", "ClassB", "ClassC"]
        for cls_idx, cls_name in enumerate(class_names):
            base_r, base_g, base_b = colors[cls_idx]
            for i in range(20):
                img = Image.new(
                    "RGB",
                    (96, 96),
                    color=((base_r + i) % 255, (base_g + i) % 255, (base_b + i) % 255),
                )
                records.append({"image": img, "class": cls_name})

        partitioned = partition_records(records, seed=42, deduplicate=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            export_path = tmp / "plant_disease_model.keras"
            ckpt_path = tmp / "best_model.keras"
            artifacts_dir = tmp / "artifacts"
            report_md = tmp / "model_evaluation.md"

            result = train_pipeline(
                partitioned,
                export_model_path=export_path,
                checkpoint_path=ckpt_path,
                artifacts_dir=artifacts_dir,
                report_md_path=report_md,
                head_epochs=2,
                fine_tune_epochs=1,
                unfreeze_top_layers=20,
                batch_size=8,
                weights=None,
                seed=42,
                dataset_scope="Synthetic unit-test dataset",
            )

            self.assertTrue(export_path.is_file())
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue((artifacts_dir / "evaluation_metrics.json").is_file())
            self.assertTrue((artifacts_dir / "confusion_matrix.png").is_file())
            self.assertTrue((artifacts_dir / "training_history.json").is_file())
            self.assertTrue(report_md.is_file())

            metrics = result["metrics"]
            self.assertEqual(metrics["num_classes"], 3)
            self.assertEqual(metrics["num_test_samples"], 9)
            self.assertEqual(len(metrics["confusion_matrix"]), 3)
            self.assertEqual(set(metrics["per_class"].keys()), set(class_names))

            reloaded = tf.keras.models.load_model(export_path)
            sample_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
            orig_pred = result["model"].predict(sample_input, verbose=0)
            reloaded_pred = reloaded.predict(sample_input, verbose=0)
            self.assertTrue(np.allclose(orig_pred, reloaded_pred, atol=1e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
