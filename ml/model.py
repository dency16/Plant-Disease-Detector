"""
MobileNetV2 Transfer Learning Architecture for PlantCare AI (Steps 4 & Dual-Head Upgrade).

Supports both the single-head disease classifier (`build_mobilenetv2_model`) and the
dual-head multitask classifier (`build_multitask_mobilenetv2_model`) that predicts
plant species and disease condition simultaneously from a single leaf image.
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
    Instantiate single-head MobileNetV2 without top layers, freeze backbone,
    attach GlobalAveragePooling2D + Dropout(0.25) + Softmax, and compile.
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


def _compile_multitask_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            "plant_prediction": tf.keras.losses.CategoricalCrossentropy(),
            "disease_prediction": tf.keras.losses.CategoricalCrossentropy(),
        },
        loss_weights={"plant_prediction": 1.0, "disease_prediction": 1.0},
        metrics={
            "plant_prediction": ["accuracy"],
            "disease_prediction": ["accuracy"],
        },
    )
    return model


def build_multitask_mobilenetv2_model(
    num_plants: int,
    num_diseases: int,
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    dropout_rate: float = 0.25,
    learning_rate: float = 1e-3,
    weights: Optional[str] = "imagenet",
) -> tf.keras.Model:
    """
    Instantiate dual-head MobileNetV2 predicting both `plant_prediction` (plant species)
    and `disease_prediction` (health/disease condition) from a shared backbone.
    """
    if num_plants < 2:
        raise ValueError(f"num_plants must be >= 2, got {num_plants}.")
    if num_diseases < 2:
        raise ValueError(f"num_diseases must be >= 2, got {num_diseases}.")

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

    plant_out = tf.keras.layers.Dense(
        num_plants,
        activation="softmax",
        name="plant_prediction",
    )(dropped)
    disease_out = tf.keras.layers.Dense(
        num_diseases,
        activation="softmax",
        name="disease_prediction",
    )(dropped)

    model = tf.keras.Model(
        inputs=inputs,
        outputs={"plant_prediction": plant_out, "disease_prediction": disease_out},
        name="plantcare_multitask_mobilenetv2",
    )
    return _compile_multitask_model(model, learning_rate=learning_rate)


def _get_backbone_layer(model: tf.keras.Model) -> tf.keras.Model:
    """Locate the MobileNetV2 backbone submodel inside the classifier."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
            return layer
    raise ValueError("MobileNetV2 backbone layer not found in model.")


def is_multitask_model(model: tf.keras.Model) -> bool:
    """Return True if the model exposes both plant and disease output heads."""
    output_names = set(getattr(model, "output_names", []))
    return "plant_prediction" in output_names and "disease_prediction" in output_names


def unfreeze_for_fine_tuning(
    model: tf.keras.Model,
    unfreeze_top_layers: int = 25,
    learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """
    Unfreeze the top `unfreeze_top_layers` layers of MobileNetV2 (keeping
    BatchNormalization layers frozen for stability) and recompile for fine-tuning.
    """
    if unfreeze_top_layers < 1:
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

    if is_multitask_model(model):
        return _compile_multitask_model(model, learning_rate=learning_rate)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    import argparse
    from ml.preprocess import load_class_mapping

    parser = argparse.ArgumentParser(description="Build and inspect MobileNetV2 model.")
    parser.add_argument("--num-classes", type=int, default=None, help="Override disease class count.")
    parser.add_argument("--num-plants", type=int, default=None, help="If set, inspect dual-head model.")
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
    if args.num_plants is not None:
        classifier = build_multitask_mobilenetv2_model(
            num_plants=args.num_plants,
            num_diseases=num_classes,
            weights=weights,
        )
    else:
        classifier = build_mobilenetv2_model(num_classes=num_classes, weights=weights)
    classifier.summary()
