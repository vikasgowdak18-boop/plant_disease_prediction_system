"""
ml_comparison_ui.py
-------------------
Streamlit view for the "Algorithm Comparison" tab, comparing MobileNetV2 CNN
against the 6 classical scikit-learn classifiers trained on MobileNetV2 features.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
COMPARISON_JSON = REPORTS_DIR / "model_comparison.json"
COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
CLASSICAL_DIR = BASE_DIR / "model" / "classical"

SCALED_MODELS = {"knn", "logistic_regression", "naive_bayes", "svm"}


@st.cache_resource(show_spinner=False)
def load_classical_artifacts():
    artifacts = {}
    scaler_path = CLASSICAL_DIR / "scaler.joblib"
    if scaler_path.exists():
        artifacts["scaler"] = joblib.load(scaler_path)
    for key in ["knn", "logistic_regression", "decision_tree", "naive_bayes", "svm", "random_forest"]:
        p = CLASSICAL_DIR / f"{key}.joblib"
        if p.exists():
            artifacts[key] = joblib.load(p)
    return artifacts


@st.cache_resource(show_spinner=False)
def get_feature_extractor(_cnn_model: tf.keras.Model) -> tf.keras.Model:
    return tf.keras.Model(
        inputs=_cnn_model.input,
        outputs=_cnn_model.get_layer("global_avg_pool").output,
    )


def format_label(raw_label: str) -> str:
    if "___" in raw_label:
        plant, cond = raw_label.split("___", 1)
        return f"{plant.replace('_', ' ')} — {cond.replace('_', ' ')}"
    return raw_label.replace("_", " ")


def predict_with_model(
    key: str,
    img_batch: np.ndarray,
    cnn_model: tf.keras.Model,
    feature_extractor: tf.keras.Model,
    artifacts: dict,
    class_names: list[str],
) -> tuple[str, float | None]:
    if key == "cnn":
        probs = cnn_model.predict(img_batch, verbose=0)[0]
        idx = int(np.argmax(probs))
        return class_names[idx], float(probs[idx] * 100.0)

    clf = artifacts.get(key)
    if clf is None:
        return "Model not trained", None

    feats = feature_extractor.predict(img_batch, verbose=0)
    if key in SCALED_MODELS and "scaler" in artifacts:
        feats_in = artifacts["scaler"].transform(feats)
    else:
        feats_in = feats

    pred_idx = int(clf.predict(feats_in)[0])
    conf = None
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(feats_in)[0]
        conf = float(probs[pred_idx] * 100.0)
    return class_names[pred_idx], conf


def render_comparison_view(
    cnn_model: tf.keras.Model,
    class_names: list[str],
    validate_image_fn,
    preprocess_image_fn,
) -> None:
    st.subheader("Algorithm Comparison (Hybrid ML vs. MobileNetV2 CNN)")

    if not COMPARISON_JSON.exists() or not COMPARISON_CSV.exists():
        st.warning(
            "Evaluation reports not found yet. Run `python train_classical_models.py` to train "
            "and evaluate all classical ML models."
        )
        return

    summary = json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))
    df_metrics = pd.read_csv(COMPARISON_CSV)
    artifacts = load_classical_artifacts()
    feature_extractor = get_feature_extractor(cnn_model)

    st.info(
        f"**Best Model (Measured Validation Accuracy):** `{summary['best_model']}` "
        f"with **{summary['best_val_accuracy'] * 100:.2f}%** on **{summary['val_images_used']:,}** "
        f"validation images ({summary['num_classes']} classes, {summary['feature_dim']}-D MobileNetV2 features). "
        "Note: Metrics below reflect **validation accuracy** on PlantVillage `data/val`, not a separate independent test set."
    )

    model_options = {row["model"]: row["key"] for _, row in df_metrics.iterrows()}
    selected_name = st.selectbox("Select Algorithm to Inspect & Test", list(model_options.keys()))
    selected_key = model_options[selected_name]

    # Live Leaf Image Prediction Comparison
    st.markdown("### Test on a Leaf Image")
    uploaded = st.file_uploader(
        "Upload a leaf image (JPG/PNG) to compare predictions across all trained models",
        type=["jpg", "jpeg", "png"],
        key="comparison_uploader",
    )

    if uploaded is not None:
        is_valid, err_msg, image = validate_image_fn(uploaded)
        if not is_valid or image is None:
            st.error(err_msg)
        else:
            col_img, col_res = st.columns([1, 2])
            with col_img:
                st.image(image, caption="Uploaded Leaf", width="stretch")
            with col_res:
                img_batch = preprocess_image_fn(image)
                sel_label, sel_conf = predict_with_model(
                    selected_key, img_batch, cnn_model, feature_extractor, artifacts, class_names
                )
                conf_str = f"{sel_conf:.2f}%" if sel_conf is not None else "N/A (LinearSVC has no native probability)"
                st.success(f"**{selected_name} Prediction:** {format_label(sel_label)}  \n**Confidence:** {conf_str}")

                rows = []
                for m_name, m_key in model_options.items():
                    lbl, c = predict_with_model(
                        m_key, img_batch, cnn_model, feature_extractor, artifacts, class_names
                    )
                    rows.append(
                        {
                            "Algorithm": m_name,
                            "Predicted Disease": format_label(lbl),
                            "Confidence": f"{c:.2f}%" if c is not None else "N/A (margin-based)",
                        }
                    )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # Quantitative Comparison Table & Charts
    st.markdown("### Validation Evaluation Metrics (10,858 Images)")
    display_df = df_metrics.copy()
    for col in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]:
        display_df[col] = (display_df[col] * 100).round(2)
    display_df = display_df.rename(
        columns={
            "model": "Algorithm",
            "chapter": "Textbook",
            "accuracy": "Val Acc (%)",
            "precision_macro": "Macro Prec (%)",
            "recall_macro": "Macro Rec (%)",
            "f1_macro": "Macro F1 (%)",
            "f1_weighted": "Weighted F1 (%)",
            "train_time_sec": "Train (s)",
            "inference_time_sec": "Infer (s)",
            "model_size_mb": "Size (MB)",
        }
    )
    st.dataframe(
        display_df[
            [
                "Algorithm",
                "Textbook",
                "Val Acc (%)",
                "Macro Prec (%)",
                "Macro Rec (%)",
                "Macro F1 (%)",
                "Weighted F1 (%)",
                "Train (s)",
                "Infer (s)",
                "Size (MB)",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    c1, c2 = st.columns(2)
    acc_chart = REPORTS_DIR / "charts" / "accuracy_comparison.png"
    met_chart = REPORTS_DIR / "charts" / "metrics_comparison.png"
    with c1:
        if acc_chart.exists():
            st.image(str(acc_chart), caption="Validation Accuracy Comparison", width="stretch")
    with c2:
        if met_chart.exists():
            st.image(str(met_chart), caption="Macro Precision, Recall & F1-Score", width="stretch")

    cm_path = REPORTS_DIR / "confusion_matrices" / f"{selected_key}_cm.png"
    if cm_path.exists():
        st.markdown(f"### Confusion Matrix — {selected_name}")
        st.image(str(cm_path), caption=f"{selected_name} (38 Classes)", width="stretch")
