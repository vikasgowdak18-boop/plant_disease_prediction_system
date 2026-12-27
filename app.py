"""
app.py
------
Streamlit web application for Plant Leaf Disease Detection using a trained
MobileNetV2 transfer learning model (`model/plant_disease_model.keras`).

How Inference Works (for project presentation):
1. PREPROCESSING:
   - The uploaded leaf image is converted to RGB, resized to 224x224 pixels,
     and converted to a NumPy float32 batch tensor of shape (1, 224, 224, 3).
   - Inside the saved Keras model, pixel values are scaled from [0, 255] to [-1, 1]
     to match MobileNetV2's expected input distribution.
2. FEATURE EXTRACTION:
   - The frozen MobileNetV2 backbone extracts high-level visual features
     (leaf venation, spots, lesions, discoloration) and pools them into a
     1,280-dimensional feature vector.
3. CLASSIFICATION:
   - The Dense + Softmax head converts the feature vector into confidence
     probabilities across all 38 PlantVillage plant/disease classes.
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
import tensorflow as tf

from database import clear_history, fetch_history, get_analytics_summary, init_db, log_prediction
from disease_kb import get_symptoms_and_causes
from ml_comparison_ui import render_comparison_view
from ml_learning_ui import render_learning_view
from ui_effects import (
    build_3d_analytics_chart,
    build_3d_neural_pipeline,
    build_3d_prediction_landscape,
    inject_animated_background,
    render_hero_banner,
)

# ==============================================================================
# Paths & Constants
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.keras"
LABELS_PATH = BASE_DIR / "model" / "class_names.json"
IMG_SIZE = (224, 224)

# Upload validation & confidence thresholds
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_IMAGE_DIMENSION = 6000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}
DEFAULT_CONFIDENCE_THRESHOLD = 60.0


# ==============================================================================
# Treatment & Prevention Knowledge Base
# ==============================================================================
TREATMENT_TIPS = {
    "healthy": {
        "treatment": [
            "No chemical treatment needed — the leaf appears healthy.",
            "Continue regular monitoring for early signs of spots, curling, or pests.",
        ],
        "prevention": [
            "Water at the base of the plant in the morning to keep foliage dry.",
            "Maintain balanced fertilization and proper plant spacing for airflow.",
        ],
    },
    "Apple_scab": {
        "treatment": [
            "Prune and destroy infected leaves and fallen leaf litter around the tree.",
            "Apply a targeted fungicide (e.g., captan, myclobutanil, or sulfur) per label directions.",
        ],
        "prevention": [
            "Plant scab-resistant apple varieties when possible.",
            "Prune canopy annually to improve air circulation and speed leaf drying.",
        ],
    },
    "Black_rot": {
        "treatment": [
            "Remove infected leaves, mummified fruit, and cankered branches immediately.",
            "Apply copper-based or captan fungicides during early spring growth.",
        ],
        "prevention": [
            "Sanitize pruning tools between cuts with 70% isopropyl alcohol.",
            "Keep the orchard/vineyard floor free of dead wood and fallen debris.",
        ],
    },
    "Cedar_apple_rust": {
        "treatment": [
            "Remove nearby juniper/cedar galls if feasible and prune infected apple leaves.",
            "Apply protectant fungicides (e.g., myclobutanil) at pink-bud through petal-fall stages.",
        ],
        "prevention": [
            "Avoid planting apples close to eastern red cedar or ornamental junipers.",
            "Choose rust-resistant apple cultivars.",
        ],
    },
    "Powdery_mildew": {
        "treatment": [
            "Remove heavily coated leaves and apply sulfur, neem oil, or potassium bicarbonate sprays.",
            "Avoid overhead watering, which can spread spores while stressing the plant.",
        ],
        "prevention": [
            "Ensure full sunlight exposure and good airflow between plants.",
            "Avoid excessive nitrogen fertilizer, which produces tender, susceptible shoots.",
        ],
    },
    "Cercospora_leaf_spot": {
        "treatment": [
            "Remove and dispose of lower infected leaves; avoid composting diseased tissue.",
            "Apply a registered broad-spectrum fungicide (e.g., chlorothalonil or azoxystrobin) if severe.",
        ],
        "prevention": [
            "Rotate crops with non-host species for 1–2 seasons.",
            "Use drip irrigation and mulch to prevent soil-borne spores from splashing onto leaves.",
        ],
    },
    "Common_rust": {
        "treatment": [
            "For severe infections in high-value crops, apply a triazole or strobilurin fungicide.",
            "Remove heavily rusted leaves on small garden plots.",
        ],
        "prevention": [
            "Plant rust-resistant corn hybrids.",
            "Plant early in the season so crops mature before peak rust spore pressure.",
        ],
    },
    "Northern_Leaf_Blight": {
        "treatment": [
            "Apply foliar fungicides (e.g., azoxystrobin or propiconazole) if lesions appear before tasseling.",
            "Remove severely blighted foliage in small gardens.",
        ],
        "prevention": [
            "Rotate away from corn and till or remove infected crop residue after harvest.",
            "Select hybrids with strong genetic resistance to Northern Corn Leaf Blight.",
        ],
    },
    "Esca_(Black_Measles)": {
        "treatment": [
            "Prune out dead cordons and trunks showing internal wood decay; no curative chemical spray exists.",
            "Protect large pruning wounds with wound sealant or biological Trichoderma pastes.",
        ],
        "prevention": [
            "Prune during dry weather to minimize fungal entry through fresh cuts.",
            "Avoid mechanical injury to trunks and vine roots.",
        ],
    },
    "Leaf_blight": {
        "treatment": [
            "Prune affected leaves and improve canopy ventilation.",
            "Apply copper-based or mancozeb fungicides if disease spreads rapidly.",
        ],
        "prevention": [
            "Avoid overhead irrigation late in the day.",
            "Remove fallen leaves at the end of the growing season.",
        ],
    },
    "Haunglongbing_(Citrus_greening)": {
        "treatment": [
            "There is no known cure; remove and destroy confirmed infected trees to protect nearby citrus.",
            "Control Asian citrus psyllid vectors with approved insecticidal sprays or biological controls.",
        ],
        "prevention": [
            "Use certified disease-free nursery stock.",
            "Monitor regularly for psyllids and yellow shoot mottling.",
        ],
    },
    "Bacterial_spot": {
        "treatment": [
            "Apply copper-based bactericides (often combined with mancozeb) early to slow spread.",
            "Remove and discard badly spotted leaves; do not work around plants when wet.",
        ],
        "prevention": [
            "Use certified disease-free seeds and transplants.",
            "Practice a 2–3 year crop rotation away from peppers and tomatoes.",
        ],
    },
    "Early_blight": {
        "treatment": [
            "Remove lower infected leaves immediately to stop upward spore splash.",
            "Apply chlorothalonil, copper, or mancozeb fungicides at 7–10 day intervals if needed.",
        ],
        "prevention": [
            "Mulch soil surface and stake/prune plants to keep leaves off the ground.",
            "Water at the root zone and rotate solanaceous crops yearly.",
        ],
    },
    "Late_blight": {
        "treatment": [
            "Act quickly: remove and bag infected plants/leaves (do not compost) to halt rapid spread.",
            "Apply protective fungicides containing chlorothalonil, copper, or fluopicolide.",
        ],
        "prevention": [
            "Avoid overhead watering, especially in cool, damp weather.",
            "Plant certified blight-free seed potatoes and resistant tomato cultivars.",
        ],
    },
    "Leaf_scorch": {
        "treatment": [
            "Remove scorched older leaves and apply a labeled fungicide if fungal scorch persists.",
            "Ensure consistent soil moisture without waterlogging.",
        ],
        "prevention": [
            "Plant in well-drained soil with full sun and good air circulation.",
            "Renovate strawberry beds after harvest and remove old foliage.",
        ],
    },
    "Leaf_Mold": {
        "treatment": [
            "Increase greenhouse/tunnel ventilation and lower relative humidity below 85%.",
            "Remove infected lower leaves and apply copper or chlorothalonil fungicides.",
        ],
        "prevention": [
            "Space plants generously and prune suckers for airflow.",
            "Choose leaf-mold-resistant tomato varieties.",
        ],
    },
    "Septoria_leaf_spot": {
        "treatment": [
            "Strip off spotted lower leaves and sanitize hands/tools afterward.",
            "Apply chlorothalonil or copper-based fungicide to protect new upper growth.",
        ],
        "prevention": [
            "Mulch around plant bases and use drip irrigation.",
            "Remove all tomato debris at season's end and rotate crops.",
        ],
    },
    "Spider_mites": {
        "treatment": [
            "Spray the undersides of leaves with a strong jet of water to dislodge mites.",
            "Apply insecticidal soap, horticultural oil, or neem oil thoroughly to leaf undersides.",
        ],
        "prevention": [
            "Keep plants well-watered; drought-stressed plants attract spider mites.",
            "Encourage natural predators like ladybugs and predatory mites.",
        ],
    },
    "Target_Spot": {
        "treatment": [
            "Remove heavily infected leaves and improve air movement through pruning.",
            "Apply a broad-spectrum fungicide (e.g., azoxystrobin or chlorothalonil) if spreading.",
        ],
        "prevention": [
            "Avoid overhead irrigation and excessive nitrogen fertilization.",
            "Rotate crops and clear plant residue after harvest.",
        ],
    },
    "Yellow_Leaf_Curl_Virus": {
        "treatment": [
            "No chemical cure exists for viral infections; remove and destroy infected plants to prevent spread.",
            "Control whitefly vectors using yellow sticky traps, reflective mulches, or insecticidal soap.",
        ],
        "prevention": [
            "Plant TYLCV-resistant tomato varieties.",
            "Use fine insect-proof netting on seedlings and control weeds that host whiteflies.",
        ],
    },
    "mosaic_virus": {
        "treatment": [
            "Remove and discard infected plants promptly; do not compost viral material.",
            "Disinfect hands and tools with soap or 10% bleach solution after handling plants.",
        ],
        "prevention": [
            "Wash hands thoroughly if using tobacco products before handling tomatoes.",
            "Control aphids and use certified virus-free seeds.",
        ],
    },
}


def format_class_name(raw_label: str) -> tuple[str, str]:
    """Converts a PlantVillage label like 'Tomato___Early_blight' into ('Tomato', 'Early Blight')."""
    if "___" in raw_label:
        plant, condition = raw_label.split("___", 1)
    else:
        plant, condition = raw_label, "Unknown"

    plant_clean = plant.replace("_", " ").replace("(maize)", "(Maize)").strip()
    condition_clean = condition.replace("_", " ").strip()
    if condition_clean.lower() == "healthy":
        condition_clean = "Healthy"
    else:
        condition_clean = condition_clean.title()
    return plant_clean, condition_clean


def get_treatment_advice(raw_label: str) -> dict:
    """Matches a raw PlantVillage class label to tailored treatment and prevention tips."""
    for key, advice in TREATMENT_TIPS.items():
        if key.lower() in raw_label.lower():
            return advice
    return {
        "treatment": [
            "Isolate affected leaves and prune away visibly damaged tissue.",
            "Consult a local agricultural extension office for targeted treatment options.",
        ],
        "prevention": [
            "Maintain good airflow, avoid overhead watering, and practice crop rotation.",
            "Sanitize gardening tools between plants.",
        ],
    }


def make_upload_history_key(filename: str, contents: bytes) -> str:
    """Identifies one upload consistently across Streamlit reruns."""
    digest = hashlib.sha256(contents).hexdigest()
    return f"{filename}:{digest}"


@st.cache_resource
def load_model_and_labels():
    """Safely loads the saved Keras model and class names list once and caches them."""
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        return (
            None,
            None,
            "Trained model or class labels not found. Please run `download_data.py` and `train.py` "
            "first to generate `model/plant_disease_model.keras` and `model/class_names.json`.",
        )
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            class_names = json.load(f)
        if not isinstance(class_names, list) or len(class_names) == 0:
            return None, None, "Invalid `class_names.json`: expected a non-empty list of class labels."
        expected_classes = model.output_shape[-1]
        if expected_classes is not None and len(class_names) != expected_classes:
            return (
                None,
                None,
                f"Model/label mismatch: model outputs {expected_classes} classes, "
                f"but `class_names.json` has {len(class_names)} labels.",
            )
        return model, class_names, None
    except Exception as exc:
        return None, None, f"Failed to load model or class labels: {exc}"


def validate_and_load_image(uploaded_file) -> tuple[Image.Image | None, str | None]:
    """Validates uploaded file size, format, dimensions, and integrity before inference."""
    if uploaded_file.size == 0:
        return None, "The uploaded file is empty. Please upload a valid leaf image."
    if uploaded_file.size > MAX_FILE_SIZE_BYTES:
        size_mb = uploaded_file.size / (1024 * 1024)
        return (
            None,
            f"Image file is too large ({size_mb:.1f} MB). Maximum allowed size is {MAX_FILE_SIZE_MB} MB.",
        )

    try:
        uploaded_file.seek(0)
        with Image.open(uploaded_file) as probe:
            img_format = (probe.format or "").upper()
            if img_format not in ALLOWED_IMAGE_FORMATS:
                return (
                    None,
                    f"Unsupported image format ({img_format or 'unknown'}). Please upload a JPG or PNG image.",
                )
            width, height = probe.size
            if width <= 0 or height <= 0:
                return None, "Invalid image dimensions. Please upload a valid leaf image."
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                return (
                    None,
                    f"Image resolution ({width}×{height}) exceeds the maximum allowed "
                    f"{MAX_IMAGE_DIMENSION}×{MAX_IMAGE_DIMENSION} pixels. Please resize and try again.",
                )
            probe.verify()

        uploaded_file.seek(0)
        image = Image.open(uploaded_file)
        image.load()
        return image, None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return None, "The uploaded file appears to be corrupted or is not a valid image."


def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """
    STAGE 1: PREPROCESSING
    Converts the uploaded PIL image to RGB, resizes to 224x224, and adds a
    batch dimension -> shape (1, 224, 224, 3).
    (Pixel rescaling to [-1, 1] is built directly into the saved Keras model.)
    """
    img = pil_image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    img_array = np.asarray(img, dtype=np.float32)
    return np.expand_dims(img_array, axis=0)


def main():
    st.set_page_config(
        page_title="Plant Leaf Disease AI",
        page_icon=":material/eco:",
        layout="wide",
    )

    inject_animated_background()
    render_hero_banner()

    with st.sidebar:
        st.header("Model Architecture")
        st.markdown(
            """
            1. **Preprocessing**: Resize to `224×224` RGB & scale pixels to `[-1, 1]`.
            2. **Feature Extraction**: Frozen **MobileNetV2** (ImageNet) + `GlobalAveragePooling2D` (1,280-D vector).
            3. **Classification**: `Dropout(0.2)` + `Dense(38, softmax)` across 38 PlantVillage classes.
            """
        )
        st.divider()
        st.header("Prediction Settings")
        confidence_threshold = st.slider(
            "Low-Confidence Warning Threshold (%)",
            min_value=30,
            max_value=95,
            value=int(DEFAULT_CONFIDENCE_THRESHOLD),
            step=5,
            help="Predictions below this confidence percentage will be flagged as uncertain.",
        )

    if not st.session_state.get("_db_initialized"):
        init_db()
        st.session_state["_db_initialized"] = True
    model, class_names, load_error = load_model_and_labels()
    if load_error is not None or model is None or class_names is None:
        st.error(load_error or "Unable to load model or class labels.")
        st.stop()

    tab_diagnose, tab_library, tab_history, tab_analytics, tab_comparison, tab_learning = st.tabs(
        [
            "🌿 Diagnose Leaf",
            "📚 Disease Library",
            "🕒 Prediction History",
            "📊 Dashboard Analytics",
            "⚖️ Algorithm Comparison",
            "🎓 ML Textbook Learning",
        ]
    )

    with tab_diagnose:
        uploaded_file = st.file_uploader(
            "Choose a leaf image...",
            type=["jpg", "jpeg", "png"],
            help=f"Upload a clear JPG or PNG photo of a single plant leaf (max {MAX_FILE_SIZE_MB} MB).",
        )

        if uploaded_file is None:
            st.info("Upload a leaf image above to run live diagnosis, or explore the 3D MobileNetV2 pipeline below.")
            st.plotly_chart(build_3d_neural_pipeline(), width="stretch")
        else:
            image, image_error = validate_and_load_image(uploaded_file)
            if image_error is not None or image is None:
                st.error(image_error)
            else:
                col1, col2 = st.columns([1, 1.2])
                with col1:
                    st.image(image, caption="Uploaded Leaf Image", width="stretch")

                # Run Preprocessing -> Feature Extraction -> Classification
                try:
                    with st.spinner("Analyzing leaf with MobileNetV2..."):
                        input_batch = preprocess_image(image)
                        predictions = model.predict(input_batch, verbose=0)[0]
                    if predictions.shape != (len(class_names),) or not np.isfinite(predictions).all():
                        raise ValueError("Model returned an unexpected or non-finite prediction vector.")
                except Exception as exc:
                    st.error(f"Prediction failed while analyzing the image: {exc}")
                    predictions = None

                if predictions is not None:
                    top_indices = np.argsort(predictions)[::-1][:3]
                    best_idx = int(top_indices[0])
                    best_label = class_names[best_idx]
                    confidence = float(predictions[best_idx]) * 100.0

                    plant_name, disease_name = format_class_name(best_label)
                    is_healthy = disease_name.lower() == "healthy"
                    is_low_confidence = confidence < float(confidence_threshold)

                    # Log each newly uploaded prediction once per session upload
                    upload_key = make_upload_history_key(uploaded_file.name, uploaded_file.getvalue())
                    if st.session_state.get("last_logged_upload") != upload_key:
                        log_prediction(
                            filename=uploaded_file.name,
                            raw_label=best_label,
                            plant=plant_name,
                            condition=disease_name,
                            confidence=confidence,
                            is_healthy=is_healthy,
                            is_uncertain=is_low_confidence,
                        )
                        st.session_state["last_logged_upload"] = upload_key

                    with col2:
                        st.subheader("Uncertain Prediction" if is_low_confidence else "Prediction Result")
                        st.metric("Plant", plant_name)
                        st.metric("Condition", disease_name)
                        st.metric("Confidence", f"{confidence:.2f}%")
                        st.progress(min(max(confidence / 100.0, 0.0), 1.0))

                        if is_low_confidence:
                            st.warning(
                                f"Low confidence ({confidence:.2f}% < {confidence_threshold}%). "
                                "This result is uncertain — please upload a clearer, well-lit photo of a single leaf."
                            )
                        elif is_healthy:
                            st.success("Status: Healthy Leaf")
                        else:
                            st.warning(f"Detected: {disease_name}")

                    # Top-3 breakdown + Interactive 3D Confidence Landscape
                    st.markdown("### Top 3 Predictions & 3D Confidence Landscape")
                    for rank, idx in enumerate(top_indices, start=1):
                        p_name, d_name = format_class_name(class_names[int(idx)])
                        prob = float(predictions[int(idx)]) * 100.0
                        st.write(f"**{rank}. {p_name} — {d_name}**: `{prob:.2f}%`")

                    st.plotly_chart(
                        build_3d_prediction_landscape(predictions, class_names, format_class_name, top_k=10),
                        width="stretch",
                    )

                    # Symptoms, Causes, Treatment & Prevention Tips
                    details = get_symptoms_and_causes(best_label)
                    advice = get_treatment_advice(best_label)

                    st.markdown(f"### Disease Profile ({details['category']})")
                    s_col, c_col = st.columns(2)
                    with s_col:
                        st.markdown("**Symptoms**")
                        for item in details["symptoms"]:
                            st.markdown(f"- {item}")
                    with c_col:
                        st.markdown("**Causes**")
                        for item in details["causes"]:
                            st.markdown(f"- {item}")

                    st.markdown("### Treatment & Prevention Tips")
                    t_col, p_col = st.columns(2)
                    with t_col:
                        st.markdown("**Recommended Treatment**")
                        for tip in advice["treatment"]:
                            st.markdown(f"- {tip}")
                    with p_col:
                        st.markdown("**Prevention**")
                        for tip in advice["prevention"]:
                            st.markdown(f"- {tip}")

    with tab_library:
        st.subheader("PlantVillage Disease Library (38 Classes)")
        plant_options = sorted({format_class_name(c)[0] for c in class_names})
        filter_col1, filter_col2 = st.columns([1, 1.5])
        with filter_col1:
            selected_plant = st.selectbox("Filter by Plant", ["All Plants"] + plant_options)
        with filter_col2:
            search_query = st.text_input("Search condition or symptom", placeholder="e.g. blight, rust, curl...")

        matching_classes = []
        for raw_label in class_names:
            p_name, d_name = format_class_name(raw_label)
            if selected_plant != "All Plants" and p_name != selected_plant:
                continue
            details = get_symptoms_and_causes(raw_label)
            searchable = f"{p_name} {d_name} {details['category']} {' '.join(details['symptoms'])}".lower()
            if search_query.strip() and search_query.strip().lower() not in searchable:
                continue
            matching_classes.append((raw_label, p_name, d_name, details))

        st.caption(f"Showing {len(matching_classes)} of {len(class_names)} classes")
        for raw_label, p_name, d_name, details in matching_classes:
            advice = get_treatment_advice(raw_label)
            with st.expander(f"{p_name} — {d_name} ({details['category']})"):
                st.markdown("**Symptoms**")
                for item in details["symptoms"]:
                    st.markdown(f"- {item}")
                st.markdown("**Causes**")
                for item in details["causes"]:
                    st.markdown(f"- {item}")
                st.markdown("**Recommended Treatment**")
                for tip in advice["treatment"]:
                    st.markdown(f"- {tip}")
                st.markdown("**Prevention**")
                for tip in advice["prevention"]:
                    st.markdown(f"- {tip}")

    with tab_history:
        st.subheader("Prediction History")
        try:
            history_rows = fetch_history(limit=200)
        except Exception as exc:
            st.error(f"Could not load prediction history: {exc}")
            history_rows = []
        if not history_rows:
            st.info("No predictions logged yet. Upload a leaf image in the **Diagnose Leaf** tab to begin.")
        else:
            df_history = pd.DataFrame(history_rows)
            df_display = df_history[
                ["timestamp", "filename", "plant", "condition", "confidence", "is_healthy", "is_uncertain"]
            ].rename(
                columns={
                    "timestamp": "Timestamp",
                    "filename": "File",
                    "plant": "Plant",
                    "condition": "Condition",
                    "confidence": "Confidence (%)",
                    "is_healthy": "Healthy",
                    "is_uncertain": "Uncertain",
                }
            )
            df_display["Healthy"] = df_display["Healthy"].map({1: "Yes", 0: "No"})
            df_display["Uncertain"] = df_display["Uncertain"].map({1: "Yes", 0: "No"})
            st.dataframe(df_display, width="stretch", hide_index=True)

            h_col1, h_col2 = st.columns([1, 1])
            with h_col1:
                st.download_button(
                    "Download History (CSV)",
                    data=df_display.to_csv(index=False).encode("utf-8"),
                    file_name="plant_disease_history.csv",
                    mime="text/csv",
                )
            with h_col2:
                if st.button("Clear Prediction History"):
                    clear_history()
                    st.session_state.pop("last_logged_upload", None)
                    st.rerun()

    with tab_analytics:
        st.subheader("Dashboard Analytics")
        summary = get_analytics_summary()
        if summary["total_scans"] == 0:
            st.info("No scan analytics yet. Run predictions in **Diagnose Leaf** to populate the dashboard.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Scans", summary["total_scans"])
            m2.metric("Healthy Leaves", summary["healthy_count"])
            m3.metric("Diseased Leaves", summary["diseased_count"])
            m4.metric("Avg Confidence", f"{summary['avg_confidence']:.1f}%")

            if summary["uncertain_count"] > 0:
                st.caption(f"Uncertain (low-confidence) scans flagged: {summary['uncertain_count']}")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Top Detected Conditions**")
                if summary["top_conditions"]:
                    st.bar_chart(pd.Series(summary["top_conditions"], name="Scans"))
            with c2:
                st.markdown("**Scans by Plant Species**")
                if summary["by_plant"]:
                    st.bar_chart(pd.Series(summary["by_plant"], name="Scans"))

            history_for_3d = fetch_history(limit=200)
            if history_for_3d:
                st.plotly_chart(build_3d_analytics_chart(history_for_3d), width="stretch")

    with tab_comparison:
        render_comparison_view(model, class_names, validate_uploaded_image, preprocess_image)

    with tab_learning:
        render_learning_view()


if __name__ == "__main__":
    main()
