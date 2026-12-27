"""
train.py
--------
Trains a plant leaf disease classifier on the PlantVillage dataset (38 classes)
using TensorFlow/Keras MobileNetV2 transfer learning.

Pipeline Overview (for project presentation):
1. PREPROCESSING:
   - Load images from `data/train` and `data/val` resized to 224x224, batch size 32.
   - Apply lightweight data augmentation (random flips, rotations, zoom) on the
     training pipeline to reduce overfitting.
   - Normalize pixel values from [0, 255] to [-1, 1] using MobileNetV2 scaling
     (equivalent to `tf.keras.applications.mobilenet_v2.preprocess_input`).
2. FEATURE EXTRACTION (Transfer Learning):
   - Load MobileNetV2 pre-trained on ImageNet (`include_top=False`) with frozen
     weights so it acts as a general-purpose visual feature extractor (capturing
     leaf textures, spots, discoloration, and lesion shapes).
   - Apply `GlobalAveragePooling2D` to compress the 7x7x1280 spatial feature maps
     into a compact 1,280-dimensional feature vector per image.
3. CLASSIFICATION:
   - Apply `Dropout(0.2)` for regularization.
   - Use a `Dense(38, activation='softmax')` output layer to produce class
     probabilities across all 38 plant/disease categories.

Outputs:
- Trained Keras model saved to: `model/plant_disease_model.keras`
- Ordered class labels saved to: `model/class_names.json`
"""

import argparse
import json
from pathlib import Path
import tensorflow as tf

# ==============================================================================
# Configuration Constants
# ==============================================================================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DEFAULT_EPOCHS = 5
LEARNING_RATE = 1e-3
SEED = 42


def build_datasets(train_dir: Path, val_dir: Path):
    """
    1. PREPROCESSING: DATA LOADING & PIPELINE OPTIMIZATION
    Loads directory-structured images into tf.data.Dataset objects with
    224x224 resizing and batch size 32.
    """
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=SEED,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    class_names = train_ds.class_names

    # Prefetch batches asynchronously so data loading overlaps with model computation
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names


def build_model(num_classes: int) -> tf.keras.Model:
    """
    Constructs the MobileNetV2 transfer learning model consisting of:
    - Preprocessing & Augmentation layers
    - Frozen MobileNetV2 Feature Extractor
    - Custom Classification Head
    """
    # --------------------------------------------------------------------------
    # STAGE 1: PREPROCESSING & DATA AUGMENTATION
    # --------------------------------------------------------------------------
    # Data augmentation runs only during training (`training=True`) to expose the
    # model to varied leaf orientations and zoom levels.
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    # MobileNetV2 expects pixel intensities scaled to [-1, 1].
    # Scaling [0, 255] -> [-1, 1] via (x / 127.5) - 1.0 matches
    # `tf.keras.applications.mobilenet_v2.preprocess_input`.
    preprocess_layer = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1.0,
        name="mobilenetv2_preprocess",
    )

    # --------------------------------------------------------------------------
    # STAGE 2: FEATURE EXTRACTION (TRANSFER LEARNING)
    # --------------------------------------------------------------------------
    # Load MobileNetV2 pre-trained on 1.4M ImageNet images without the top
    # 1000-class ImageNet classifier (`include_top=False`).
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    # Freeze the convolutional base so pre-trained feature detectors are preserved
    # and training focuses on adapting the classification head to plant leaves.
    base_model.trainable = False

    # --------------------------------------------------------------------------
    # STAGE 3: CLASSIFICATION HEAD
    # --------------------------------------------------------------------------
    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="leaf_image")
    x = data_augmentation(inputs)
    x = preprocess_layer(x)

    # Pass preprocessed images through the frozen MobileNetV2 backbone
    # (`training=False` keeps BatchNorm layers in inference mode).
    x = base_model(x, training=False)

    # Convert 7x7x1280 spatial feature maps into a 1280-D feature vector
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)

    # Regularize before final classification to reduce overfitting
    x = tf.keras.layers.Dropout(0.2, name="head_dropout")(x)

    # Final softmax layer outputs probabilities for each of the 38 classes
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="disease_classifier",
    )(x)

    model = tf.keras.Model(inputs, outputs, name="plant_disease_mobilenetv2")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train PlantVillage MobileNetV2 classifier.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    train_dir = base_dir / "data" / "train"
    val_dir = base_dir / "data" / "val"
    model_dir = base_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "plant_disease_model.keras"
    labels_path = model_dir / "class_names.json"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            "Dataset directories not found. Run `download_data.py` first to populate data/train and data/val."
        )

    print("Loading training and validation datasets...")
    train_ds, val_ds, class_names = build_datasets(train_dir, val_dir)
    num_classes = len(class_names)
    print(f"Found {num_classes} classes.")

    # Save class names immediately so inference always matches training label indices
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"Saved class labels to {labels_path}")

    print("Building MobileNetV2 transfer learning model...")
    model = build_model(num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # Callbacks: save best model based on validation accuracy, and stop early if plateaued
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print(f"\nStarting training for up to {args.epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    val_loss, val_acc = model.evaluate(val_ds, verbose=1)
    print(f"\nFinal Validation Accuracy: {val_acc * 100:.2f}% | Validation Loss: {val_loss:.4f}")
    print(f"Best model saved to: {model_path}")


if __name__ == "__main__":
    main()
