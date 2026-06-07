"""
ml/model.py
CNN model for Diabetic Retinopathy classification.
Uses EfficientNetB3 as backbone with custom classification head.
5-class output: No DR, Mild, Moderate, Severe, Proliferative DR
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3


def build_dr_model(num_classes: int = 5, input_shape: tuple = (224, 224, 3),
                   dropout_rate: float = 0.4) -> Model:
    """
    Build the DR classification model.

    Architecture:
        EfficientNetB3 (pretrained ImageNet backbone, frozen initially)
        → Global Average Pooling
        → BatchNorm → Dense(512, relu) → Dropout
        → BatchNorm → Dense(256, relu) → Dropout
        → Dense(num_classes, softmax)

    Args:
        num_classes:   Number of DR severity stages (default 5)
        input_shape:   (H, W, C) — must be ≥ (32, 32, 3)
        dropout_rate:  Dropout probability on FC layers

    Returns:
        Compiled Keras Model
    """
    base = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape
    )
    base.trainable = False  # Freeze backbone for initial training

    inputs = layers.Input(shape=input_shape, name="retinal_image")
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu", name="fc1")(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu", name="fc2")(x)
    x = layers.Dropout(dropout_rate / 2)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs, outputs, name="DR_EfficientNetB3")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def unfreeze_top_layers(model: Model, num_layers: int = 30) -> Model:
    """
    Unfreeze the top N layers of EfficientNetB3 for fine-tuning.
    Call this after initial training converges.

    Args:
        model:      The compiled DR model
        num_layers: Number of backbone layers to unfreeze from the top

    Returns:
        Re-compiled model with fine-tuning learning rate
    """
    backbone = model.get_layer("efficientnetb3")
    backbone.trainable = True

    for layer in backbone.layers[:-num_layers]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    print(f"Unfrozen top {num_layers} layers of EfficientNetB3 for fine-tuning.")
    return model


DR_STAGES = {
    0: {"label": "No DR",            "color": "#1D9E75", "risk": "Low"},
    1: {"label": "Mild DR",          "color": "#639922", "risk": "Low-Moderate"},
    2: {"label": "Moderate DR",      "color": "#BA7517", "risk": "Moderate"},
    3: {"label": "Severe DR",        "color": "#D85A30", "risk": "High"},
    4: {"label": "Proliferative DR", "color": "#993C1D", "risk": "Critical"},
}


def decode_prediction(probabilities: list) -> dict:
    """
    Convert model output probabilities to a human-readable result dict.

    Args:
        probabilities: List of 5 floats (softmax output)

    Returns:
        dict with predicted_class, label, confidence, risk, all_stages
    """
    predicted_class = int(tf.argmax(probabilities))
    confidence = float(max(probabilities)) * 100

    return {
        "predicted_class": predicted_class,
        "label": DR_STAGES[predicted_class]["label"],
        "confidence": round(confidence, 2),
        "risk_level": DR_STAGES[predicted_class]["risk"],
        "color": DR_STAGES[predicted_class]["color"],
        "all_stages": [
            {
                "stage": i,
                "label": DR_STAGES[i]["label"],
                "probability": round(float(p) * 100, 2)
            }
            for i, p in enumerate(probabilities)
        ]
    }


if __name__ == "__main__":
    model = build_dr_model()
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
