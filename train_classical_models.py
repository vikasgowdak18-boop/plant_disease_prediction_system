"""
train_classical_models.py
-------------------------
Extracts 1,280-dimensional MobileNetV2 features from the PlantVillage dataset
and trains + evaluates 6 classical scikit-learn classifiers alongside the
existing MobileNetV2 CNN on the exact same validation set.

Textbook Chapter Mapping:
- Chapter 4  : K-Nearest Neighbors (KNeighborsClassifier)
- Chapter 5  : Logistic Regression (LogisticRegression)
- Chapter 6  : Decision Tree / CART (DecisionTreeClassifier)
- Chapter 8  : Naive Bayes (GaussianNB)
- Chapter 11 : Support Vector Machine (LinearSVC)
- Chapter 12 : Random Forest (RandomForestClassifier)
- Chapter 16 : Deep Learning / CNN (MobileNetV2)
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
CNN_MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.keras"
LABELS_PATH = BASE_DIR / "model" / "class_names.json"

CLASSICAL_MODEL_DIR = BASE_DIR / "model" / "classical"
CACHE_DIR = BASE_DIR / "artifacts" / "features_cache"
REPORTS_DIR = BASE_DIR / "reports"
CM_DIR = REPORTS_DIR / "confusion_matrices"
CR_DIR = REPORTS_DIR / "classification_reports"
CHARTS_DIR = REPORTS_DIR / "charts"

IMG_SIZE = (224, 224)
BATCH_SIZE = 64
SEED = 42


def load_class_names() -> list[str]:
    return json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def build_feature_extractor(cnn_model: tf.keras.Model) -> tf.keras.Model:
    return tf.keras.Model(
        inputs=cnn_model.input,
        outputs=cnn_model.get_layer("global_avg_pool").output,
        name="mobilenetv2_feature_extractor",
    )


def extract_split_features(
    split_dir: Path,
    feature_extractor: tf.keras.Model,
    class_names: list[str],
    cache_path: Path,
    max_per_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if cache_path.exists() and max_per_class is None:
        print(f"Loading cached features from {cache_path}...")
        data = np.load(cache_path)
        return data["X"], data["y"]

    if max_per_class is not None:
        rng = np.random.default_rng(SEED)
        file_paths = []
        labels = []
        for cls_idx, cls_name in enumerate(class_names):
            cls_dir = split_dir / cls_name
            imgs = sorted([p for p in cls_dir.iterdir() if p.is_file()])
            if len(imgs) > max_per_class:
                chosen_idx = rng.choice(len(imgs), size=max_per_class, replace=False)
                imgs = [imgs[i] for i in chosen_idx]
            file_paths.extend([str(p) for p in imgs])
            labels.extend([cls_idx] * len(imgs))

        print(f"Extracting features for balanced subset: {len(file_paths)} images from {split_dir} (max {max_per_class}/class)...")
        features_list = []
        for i in range(0, len(file_paths), BATCH_SIZE):
            batch_paths = file_paths[i : i + BATCH_SIZE]
            batch_imgs = np.stack(
                [
                    tf.keras.utils.img_to_array(tf.keras.utils.load_img(p, target_size=IMG_SIZE))
                    for p in batch_paths
                ],
                axis=0,
            )
            feats = feature_extractor.predict(batch_imgs, verbose=0)
            features_list.append(feats.astype(np.float32))
        X = np.concatenate(features_list, axis=0)
        y = np.array(labels, dtype=np.int32)
        return X, y

    print(f"Extracting features from {split_dir} (batch_size={BATCH_SIZE})...")
    ds = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    features_list = []
    labels_list = []
    for batch_imgs, batch_labels in ds:
        feats = feature_extractor.predict(batch_imgs, verbose=0)
        features_list.append(feats.astype(np.float32))
        labels_list.append(batch_labels.numpy().astype(np.int32))

    X = np.concatenate(features_list, axis=0)
    y = np.concatenate(labels_list, axis=0)

    if max_per_class is not None:
        rng = np.random.default_rng(SEED)
        selected_idx = []
        for cls_idx in range(len(class_names)):
            cls_indices = np.where(y == cls_idx)[0]
            if len(cls_indices) > max_per_class:
                cls_indices = rng.choice(cls_indices, size=max_per_class, replace=False)
            selected_idx.append(cls_indices)
        idx = np.concatenate(selected_idx)
        X, y = X[idx], y[idx]
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X, y=y)
        print(f"Saved cached features to {cache_path} ({X.shape})")

    return X, y


def save_confusion_matrix_plot(cm: np.ndarray, class_names: list[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cm, cmap="Blues", cbar=True, ax=ax, xticklabels=False, yticklabels=False)
    ax.set_title(f"{title} — Confusion Matrix (38 Classes)", fontsize=14, pad=12)
    ax.set_xlabel("Predicted Class Index", fontsize=11)
    ax.set_ylabel("True Class Index", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_comparison_charts(df: pd.DataFrame) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Accuracy Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5))
    df_sorted = df.sort_values("accuracy", ascending=True)
    colors = ["#2e7d32" if m == df_sorted.iloc[-1]["model"] else "#4caf50" for m in df_sorted["model"]]
    bars = ax.barh(df_sorted["model"], df_sorted["accuracy"] * 100, color=colors)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Validation Accuracy (%)")
    ax.set_title("Plant Disease Classification — Validation Accuracy Comparison")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "accuracy_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Macro Precision, Recall, F1 Comparison
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(df))
    width = 0.25
    ax.bar(x - width, df["precision_macro"] * 100, width, label="Macro Precision", color="#1976d2")
    ax.bar(x, df["recall_macro"] * 100, width, label="Macro Recall", color="#388e3c")
    ax.bar(x + width, df["f1_macro"] * 100, width, label="Macro F1-Score", color="#f57c00")
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=20, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("Macro-Averaged Precision, Recall & F1-Score Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "metrics_comparison.png", dpi=150)
    plt.close(fig)


def evaluate_predictions(
    name: str,
    key: str,
    chapter: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    train_time_s: float,
    infer_time_s: float,
    model_size_mb: float,
    supports_proba: bool,
) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)
    np.save(CM_DIR / f"{key}_cm.npy", cm)
    save_confusion_matrix_plot(cm, class_names, name, CM_DIR / f"{key}_cm.png")

    cr_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    (CR_DIR / f"{key}_report.json").write_text(json.dumps(cr_dict, indent=2), encoding="utf-8")

    return {
        "model": name,
        "key": key,
        "chapter": chapter,
        "accuracy": round(acc, 6),
        "precision_macro": round(float(p_macro), 6),
        "recall_macro": round(float(r_macro), 6),
        "f1_macro": round(float(f1_macro), 6),
        "precision_weighted": round(float(p_weighted), 6),
        "recall_weighted": round(float(r_weighted), 6),
        "f1_weighted": round(float(f1_weighted), 6),
        "train_time_sec": round(train_time_s, 3),
        "inference_time_sec": round(infer_time_s, 3),
        "ms_per_image": round((infer_time_s / len(y_true)) * 1000.0, 4),
        "model_size_mb": round(model_size_mb, 3),
        "supports_proba": supports_proba,
    }


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate classical ML models on MobileNetV2 features.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional balanced subset cap per class.")
    args = parser.parse_args()

    CLASSICAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)
    CR_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names()
    print(f"Loaded {len(class_names)} classes.")

    cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
    feature_extractor = build_feature_extractor(cnn_model)

    X_train, y_train = extract_split_features(
        TRAIN_DIR, feature_extractor, class_names, CACHE_DIR / "train_features.npz", args.max_per_class
    )
    X_val, y_val = extract_split_features(
        VAL_DIR, feature_extractor, class_names, CACHE_DIR / "val_features.npz", None
    )

    print(f"Training features: {X_train.shape}, Validation features: {X_val.shape}")

    # Fit StandardScaler on training data ONLY
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    joblib.dump(scaler, CLASSICAL_MODEL_DIR / "scaler.joblib")

    models_spec = [
        ("KNN (k=5, distance)", "knn", "Chapter 4", KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1), True, True),
        ("Logistic Regression", "logistic_regression", "Chapter 5", LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1), True, True),
        ("Decision Tree (CART)", "decision_tree", "Chapter 6", DecisionTreeClassifier(criterion="gini", max_depth=25, random_state=SEED), False, True),
        ("Naive Bayes (Gaussian)", "naive_bayes", "Chapter 8", GaussianNB(), True, True),
        ("SVM (LinearSVC)", "svm", "Chapter 11", LinearSVC(C=1.0, max_iter=2000, random_state=SEED), True, False),
        ("Random Forest", "random_forest", "Chapter 12", RandomForestClassifier(n_estimators=100, max_depth=25, random_state=SEED, n_jobs=-1), False, True),
    ]

    results = []
    for name, key, chapter, clf, use_scaled, supports_proba in models_spec:
        print(f"\n--- Training {name} ({chapter}) ---")
        X_tr = X_train_scaled if use_scaled else X_train
        X_va = X_val_scaled if use_scaled else X_val

        t0 = time.perf_counter()
        clf.fit(X_tr, y_train)
        train_time = time.perf_counter() - t0

        model_path = CLASSICAL_MODEL_DIR / f"{key}.joblib"
        joblib.dump(clf, model_path)
        size_mb = model_path.stat().st_size / (1024 * 1024)

        t1 = time.perf_counter()
        y_pred = clf.predict(X_va)
        infer_time = time.perf_counter() - t1

        res = evaluate_predictions(
            name, key, chapter, y_val, y_pred, class_names, train_time, infer_time, size_mb, supports_proba
        )
        results.append(res)
        print(f"{name}: Val Acc={res['accuracy']*100:.2f}%, F1(macro)={res['f1_macro']*100:.2f}%, Train={train_time:.2f}s, Infer={infer_time:.2f}s")

    # Evaluate existing CNN on the exact same validation set
    print("\n--- Evaluating Existing MobileNetV2 CNN (Chapter 16) ---")
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    t1 = time.perf_counter()
    cnn_probs = cnn_model.predict(val_ds, verbose=0)
    cnn_infer_time = time.perf_counter() - t1
    cnn_pred = np.argmax(cnn_probs, axis=1)
    cnn_size_mb = CNN_MODEL_PATH.stat().st_size / (1024 * 1024)

    cnn_res = evaluate_predictions(
        "MobileNetV2 CNN", "cnn", "Chapter 16", y_val, cnn_pred, class_names, 0.0, cnn_infer_time, cnn_size_mb, True
    )
    results.append(cnn_res)
    print(f"MobileNetV2 CNN: Val Acc={cnn_res['accuracy']*100:.2f}%, F1(macro)={cnn_res['f1_macro']*100:.2f}%, Infer={cnn_infer_time:.2f}s")

    df = pd.DataFrame(results).sort_values("accuracy", ascending=False)
    df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    summary_payload = {
        "train_images_used": int(len(y_train)),
        "val_images_used": int(len(y_val)),
        "num_classes": len(class_names),
        "feature_dim": int(X_train.shape[1]),
        "seed": SEED,
        "best_model": df.iloc[0]["model"],
        "best_val_accuracy": float(df.iloc[0]["accuracy"]),
        "models": df.to_dict(orient="records"),
    }
    (REPORTS_DIR / "model_comparison.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    save_comparison_charts(df)
    print("\nSaved comparison reports and charts to reports/")


if __name__ == "__main__":
    main()
