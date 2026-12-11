"""
MobileNetV2 Transfer Learning Architecture for PlantCare AI (Step 4).

Builds a lightweight image classifier using an ImageNet-pretrained MobileNetV2
backbone and a regularized GlobalAveragePooling2D + Dropout + Softmax head,
plus a helper to unfreeze top layers for Step 5 fine-tuning.
"""

from typing import Optional, Tuple

import tensorflow as tf

DEFAULT_INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)


def build_mobilenetv2_model(
    num_classes: int,
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    dropout_rate: float = 0.25,
    learning_rate: float = 1e-3,
    weights: Optional[str] = "imagenet",
) -> tf.keras.Model:
    """
    Instantiate MobileNetV2 without its top classifier, freeze its backbone,
    attach the classification head, and compile with Adam + Categorical Cross-Entropy.

    Args:
        num_classes: Number of target plant/disease classes.
        input_shape: Expected input tensor shape, default (224, 224, 3).
        dropout_rate: Dropout probability before the final Dense layer (default 0.25).
        learning_rate: Initial Adam learning rate for head training (default 1e-3).
        weights: Backbone initialization ('imagenet' or None for offline tests).

    Returns:
        Compiled tf.keras.Model ready for head training.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="leaf_image")
    features = base_model(inputs, training=False)
    pooled = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(features)
    dropped = tf.keras.layers.Dropout(dropout_rate, name="head_dropout")(pooled)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="disease_predictions",
    )(dropped)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="plantcare_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def _get_backbone_layer(model: tf.keras.Model) -> tf.keras.Model:
    """Locate the MobileNetV2 backbone submodel inside the classifier."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
            return layer
    raise ValueError("MobileNetV2 backbone layer not found in model.")


def unfreeze_for_fine_tuning(
    model: tf.keras.Model,
    unfreeze_top_layers: int = 25,
    learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """
    Unfreeze the top `unfreeze_top_layers` layers of MobileNetV2 (keeping
    BatchNormalization layers frozen for stability) and recompile with a lower
    learning rate for fine-tuning.
    """
    if not 1 <= unfreeze_top_layers:
        raise ValueError("unfreeze_top_layers must be >= 1.")

    base_model = _get_backbone_layer(model)
    base_model.trainable = True

    total_layers = len(base_model.layers)
    freeze_until = max(0, total_layers - unfreeze_top_layers)

    for idx, layer in enumerate(base_model.layers):
        if idx < freeze_until or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    import argparse
    from ml.preprocess import load_class_mapping

    parser = argparse.ArgumentParser(description="Build and inspect Step 4 MobileNetV2 model.")
    parser.add_argument("--num-classes", type=int, default=None, help="Override class count.")
    parser.add_argument(
        "--weights",
        type=str,
        default="imagenet",
        help="Weights to load ('imagenet' or 'none').",
    )
    args = parser.parse_args()

    if args.num_classes is not None:
        num_classes = args.num_classes
    else:
        c2i, _ = load_class_mapping()
        num_classes = len(c2i)

    weights = None if args.weights.lower() == "none" else args.weights
    classifier = build_mobilenetv2_model(num_classes=num_classes, weights=weights)
    classifier.summary()
