"""
ml/train.py
Full training pipeline for the DR CNN model.
Supports: initial training (frozen backbone) + fine-tuning (unfrozen top layers).
Usage: python ml/train.py --data_dir ./data --epochs 30 --batch_size 32
"""

import os
import argparse
import json
from datetime import datetime

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from model import build_dr_model, unfreeze_top_layers
from preprocess import build_dataset
from evaluate import compute_qwk, plot_confusion_matrix


CHECKPOINT_DIR = "./checkpoints"
LOG_DIR = "./logs"
WEIGHTS_PATH = "./checkpoints/dr_model_best.h5"


def load_dataset_paths(data_dir: str):
    """
    Expects data_dir with subdirectories named 0, 1, 2, 3, 4
    (each folder = one DR stage class).

    Example:
        data/
          0/  ← No DR images
          1/  ← Mild DR images
          ...
          4/  ← Proliferative DR images
    """
    paths, labels = [], []
    for class_id in range(5):
        class_dir = os.path.join(data_dir, str(class_id))
        if not os.path.exists(class_dir):
            print(f"Warning: class dir not found: {class_dir}")
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".tiff")):
                paths.append(os.path.join(class_dir, fname))
                labels.append(class_id)

    print(f"Loaded {len(paths)} images across {len(set(labels))} classes")
    return paths, labels


def train(data_dir: str, epochs: int = 30, batch_size: int = 32,
          fine_tune: bool = True, fine_tune_epochs: int = 10):

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── 1. Load data ──────────────────────────────────────────────────────────
    paths, labels = load_dataset_paths(data_dir)
    X_train, X_val, y_train, y_val = train_test_split(
        paths, labels, test_size=0.2, stratify=labels, random_state=42
    )
    print(f"Train: {len(X_train)} | Val: {len(X_val)}")

    # ── 2. Class weights (handles class imbalance common in DR datasets) ───────
    weights = compute_class_weight("balanced", classes=np.arange(5),
                                   y=np.array(y_train))
    class_weights = {i: w for i, w in enumerate(weights)}
    print(f"Class weights: {class_weights}")

    # ── 3. tf.data pipelines ──────────────────────────────────────────────────
    train_ds = build_dataset(X_train, y_train, batch_size=batch_size, augment=True)
    val_ds   = build_dataset(X_val,   y_val,   batch_size=batch_size, augment=False)

    # ── 4. Build model ────────────────────────────────────────────────────────
    model = build_dr_model()
    model.summary()

    # ── 5. Callbacks ──────────────────────────────────────────────────────────
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=WEIGHTS_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join(LOG_DIR, run_id),
            histogram_freq=1
        ),
        tf.keras.callbacks.CSVLogger(
            os.path.join(LOG_DIR, f"training_{run_id}.csv")
        )
    ]

    # ── 6. Phase 1: Train with frozen backbone ────────────────────────────────
    print("\n===== Phase 1: Training classification head (backbone frozen) =====")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks
    )

    # ── 7. Phase 2: Fine-tune top backbone layers ─────────────────────────────
    if fine_tune:
        print("\n===== Phase 2: Fine-tuning top backbone layers =====")
        model = unfreeze_top_layers(model, num_layers=30)
        history_ft = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=class_weights,
            callbacks=callbacks
        )

    # ── 8. Final evaluation ───────────────────────────────────────────────────
    print("\n===== Final Evaluation =====")
    y_pred_probs = model.predict(val_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.concatenate([y for _, y in val_ds], axis=0)

    qwk = compute_qwk(y_true, y_pred)
    print(f"Quadratic Weighted Kappa (QWK): {qwk:.4f}")

    plot_confusion_matrix(y_true, y_pred,
                          save_path=os.path.join(LOG_DIR, f"confusion_{run_id}.png"))

    # ── 9. Save final model ───────────────────────────────────────────────────
    final_path = os.path.join(CHECKPOINT_DIR, f"dr_model_final_{run_id}.h5")
    model.save(final_path)
    print(f"\nModel saved to: {final_path}")

    # Save training summary
    summary = {
        "run_id": run_id,
        "epochs": epochs,
        "fine_tune_epochs": fine_tune_epochs if fine_tune else 0,
        "val_accuracy": float(max(history.history["val_accuracy"])),
        "qwk": float(qwk),
        "train_samples": len(X_train),
        "val_samples": len(X_val)
    }
    with open(os.path.join(LOG_DIR, f"summary_{run_id}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete.")
    print(f"Best Val Accuracy : {summary['val_accuracy']:.4f}")
    print(f"QWK Score         : {summary['qwk']:.4f}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DR CNN Model")
    parser.add_argument("--data_dir",        type=str,  default="./data")
    parser.add_argument("--epochs",          type=int,  default=30)
    parser.add_argument("--batch_size",      type=int,  default=32)
    parser.add_argument("--fine_tune",       type=bool, default=True)
    parser.add_argument("--fine_tune_epochs",type=int,  default=10)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        fine_tune=args.fine_tune,
        fine_tune_epochs=args.fine_tune_epochs
    )
