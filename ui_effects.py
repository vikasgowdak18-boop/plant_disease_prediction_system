"""
ui_effects.py
-------------
Animated floating background, glassmorphic CSS polish, and interactive 3D
Plotly visualizations for the Plant Leaf Disease Prediction System.
"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st


def inject_animated_background() -> None:
    """Injects an animated floating orb & particle background with glassmorphic polish."""
    st.html(
        """
        <style>
        /* Keep main Streamlit app above the floating background layer */
        .stApp {
            background: radial-gradient(circle at 15% 15%, rgba(16, 185, 129, 0.10), transparent 45%),
                        radial-gradient(circle at 85% 25%, rgba(6, 182, 212, 0.08), transparent 40%),
                        radial-gradient(circle at 50% 90%, rgba(5, 150, 105, 0.10), transparent 50%),
                        #06110D;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        .main .block-container {
            position: relative;
            z-index: 1;
        }

        /* Floating animated background layer */
        .bio-bg-layer {
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 0;
            overflow: hidden;
        }
        .bio-orb {
            position: absolute;
            border-radius: 50%;
            filter: blur(55px);
            opacity: 0.42;
            will-change: transform;
        }
        .bio-orb-1 {
            width: 420px;
            height: 420px;
            top: -80px;
            left: -90px;
            background: radial-gradient(circle, rgba(16, 185, 129, 0.55), rgba(5, 150, 105, 0.05));
            animation: floatOrbA 18s ease-in-out infinite alternate;
        }
        .bio-orb-2 {
            width: 360px;
            height: 360px;
            top: 22%;
            right: -70px;
            background: radial-gradient(circle, rgba(20, 184, 166, 0.45), rgba(6, 182, 212, 0.04));
            animation: floatOrbB 22s ease-in-out infinite alternate;
        }
        .bio-orb-3 {
            width: 460px;
            height: 460px;
            bottom: -120px;
            left: 28%;
            background: radial-gradient(circle, rgba(52, 211, 153, 0.32), rgba(16, 185, 129, 0.03));
            animation: floatOrbC 26s ease-in-out infinite alternate;
        }

        /* Floating botanical spore particles */
        .bio-particle {
            position: absolute;
            bottom: -20px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(110, 231, 183, 0.85), rgba(16, 185, 129, 0.0));
            box-shadow: 0 0 12px rgba(52, 211, 153, 0.45);
            animation: floatUp linear infinite;
        }
        .p1 { width: 7px; height: 7px; left: 8%;  animation-duration: 15s; animation-delay: 0s; }
        .p2 { width: 5px; height: 5px; left: 19%; animation-duration: 21s; animation-delay: 3s; }
        .p3 { width: 9px; height: 9px; left: 32%; animation-duration: 18s; animation-delay: 1s; }
        .p4 { width: 6px; height: 6px; left: 47%; animation-duration: 24s; animation-delay: 5s; }
        .p5 { width: 8px; height: 8px; left: 61%; animation-duration: 17s; animation-delay: 2s; }
        .p6 { width: 5px; height: 5px; left: 74%; animation-duration: 22s; animation-delay: 4s; }
        .p7 { width: 10px; height: 10px; left: 86%; animation-duration: 19s; animation-delay: 0.5s; }
        .p8 { width: 6px; height: 6px; left: 93%; animation-duration: 25s; animation-delay: 6s; }

        @keyframes floatOrbA {
            0%   { transform: translate3d(0, 0, 0) scale(1); }
            50%  { transform: translate3d(90px, 60px, 0) scale(1.12); }
            100% { transform: translate3d(30px, 120px, 0) scale(0.95); }
        }
        @keyframes floatOrbB {
            0%   { transform: translate3d(0, 0, 0) scale(1); }
            50%  { transform: translate3d(-80px, 70px, 0) scale(1.08); }
            100% { transform: translate3d(-40px, -60px, 0) scale(1.15); }
        }
        @keyframes floatOrbC {
            0%   { transform: translate3d(0, 0, 0) scale(1); }
            50%  { transform: translate3d(-70px, -50px, 0) scale(1.1); }
            100% { transform: translate3d(80px, -80px, 0) scale(0.96); }
        }
        @keyframes floatUp {
            0%   { transform: translate3d(0, 0, 0) scale(0.7); opacity: 0; }
            15%  { opacity: 0.75; }
            85%  { opacity: 0.6; }
            100% { transform: translate3d(35px, -105vh, 0) scale(1.25); opacity: 0; }
        }

        /* Animated hero banner & glassmorphic card polish */
        .hero-banner {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(6, 78, 59, 0.28));
            border: 1px solid rgba(52, 211, 153, 0.28);
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
            backdrop-filter: blur(12px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
            animation: fadeSlideIn 0.65s ease-out;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            background: linear-gradient(90deg, #ECFDF5, #34D399, #2DD4BF);
            background-size: 200% auto;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            animation: shimmerTitle 6s linear infinite;
        }
        .hero-subtitle {
            color: #A7F3D0;
            font-size: 0.96rem;
            margin: 0;
            line-height: 1.5;
        }
        @keyframes shimmerTitle {
            0%   { background-position: 0% center; }
            100% { background-position: 200% center; }
        }
        @keyframes fadeSlideIn {
            from { opacity: 0; transform: translateY(10px); }
            to   { opacity: 1; transform: translateY(0); }
        }

        /* Subtle glass lift on metric cards */
        [data-testid="stMetric"] {
            background: rgba(13, 30, 23, 0.72);
            border: 1px solid rgba(52, 211, 153, 0.22);
            border-radius: 12px;
            padding: 0.75rem 0.95rem;
            backdrop-filter: blur(10px);
            transition: transform 0.22s ease, border-color 0.22s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: rgba(52, 211, 153, 0.55);
        }
        </style>

        <div class="bio-bg-layer" aria-hidden="true">
            <div class="bio-orb bio-orb-1"></div>
            <div class="bio-orb bio-orb-2"></div>
            <div class="bio-orb bio-orb-3"></div>
            <div class="bio-particle p1"></div>
            <div class="bio-particle p2"></div>
            <div class="bio-particle p3"></div>
            <div class="bio-particle p4"></div>
            <div class="bio-particle p5"></div>
            <div class="bio-particle p6"></div>
            <div class="bio-particle p7"></div>
            <div class="bio-particle p8"></div>
        </div>
        """
    )


def render_hero_banner() -> None:
    """Renders an animated glassmorphic hero header."""
    st.html(
        """
        <div class="hero-banner">
            <div class="hero-title">Plant Leaf Disease AI</div>
            <p class="hero-subtitle">
                MobileNetV2 Transfer Learning &bull; 38 PlantVillage Classes &bull;
                Interactive 3D Confidence Landscape &amp; Agronomic Knowledge Base
            </p>
        </div>
        """
    )


def _dark_3d_scene(x_title: str, y_title: str, z_title: str) -> dict:
    axis_style = dict(
        gridcolor="rgba(52, 211, 153, 0.16)",
        zerolinecolor="rgba(52, 211, 153, 0.25)",
        backgroundcolor="rgba(6, 17, 13, 0.45)",
        showbackground=True,
        color="#A7F3D0",
    )
    return dict(
        xaxis=dict(title=x_title, **axis_style),
        yaxis=dict(title=y_title, **axis_style),
        zaxis=dict(title=z_title, **axis_style),
        bgcolor="rgba(0,0,0,0)",
        camera=dict(eye=dict(x=1.55, y=1.55, z=1.15)),
    )


def build_3d_prediction_landscape(
    predictions: np.ndarray,
    class_names: list[str],
    format_fn,
    top_k: int = 10,
) -> go.Figure:
    """Builds an interactive 3D confidence stem-and-sphere plot for top-k predictions."""
    top_indices = np.argsort(predictions)[::-1][:top_k]
    ranks = list(range(1, len(top_indices) + 1))
    confidences = [float(predictions[int(i)]) * 100.0 for i in top_indices]
    plants = []
    labels_text = []
    for i in top_indices:
        p_name, d_name = format_fn(class_names[int(i)])
        plants.append(p_name)
        labels_text.append(f"{p_name} — {d_name}")

    unique_plants = list(dict.fromkeys(plants))
    plant_y = [unique_plants.index(p) + 1 for p in plants]

    fig = go.Figure()

    # Vertical 3D stems from z=0 to z=confidence
    for r, y_val, conf in zip(ranks, plant_y, confidences):
        fig.add_trace(
            go.Scatter3d(
                x=[r, r],
                y=[y_val, y_val],
                z=[0, conf],
                mode="lines",
                line=dict(color="rgba(52, 211, 153, 0.55)", width=5),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Glowing 3D nodes sized and colored by confidence
    fig.add_trace(
        go.Scatter3d(
            x=ranks,
            y=plant_y,
            z=confidences,
            mode="markers+text",
            text=[f"#{r}" for r in ranks],
            textposition="top center",
            textfont=dict(color="#ECFDF5", size=11),
            customdata=list(zip(labels_text, confidences)),
            hovertemplate="<b>%{customdata[0]}</b><br>Rank: #%{x}<br>Confidence: %{customdata[1]:.2f}%<extra></extra>",
            marker=dict(
                size=[max(8, min(22, 8 + c * 0.16)) for c in confidences],
                color=confidences,
                colorscale=[[0.0, "#0F766E"], [0.5, "#10B981"], [1.0, "#6EE7B7"]],
                opacity=0.95,
                line=dict(color="#ECFDF5", width=1.2),
            ),
            showlegend=False,
        )
    )

    scene = _dark_3d_scene("Prediction Rank", "Plant Group", "Confidence (%)")
    scene["yaxis"]["tickvals"] = list(range(1, len(unique_plants) + 1))
    scene["yaxis"]["ticktext"] = unique_plants

    fig.update_layout(
        title=dict(text="3D Prediction Confidence Landscape (Top 10)", font=dict(color="#ECFDF5", size=15)),
        scene=scene,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=42, b=0),
        height=430,
    )
    return fig


def build_3d_neural_pipeline() -> go.Figure:
    """Builds an interactive 3D visualization of the MobileNetV2 transfer learning pipeline."""
    stages = [
        ("Input Leaf<br>(224×224×3)", 0, 0, 1.0, "#38BDF8", 14),
        ("Rescaling<br>[-1, 1]", 1.5, 0.3, 1.2, "#2DD4BF", 13),
        ("MobileNetV2<br>(Frozen Base)", 3.2, -0.2, 1.6, "#10B981", 20),
        ("GlobalAvgPool2D<br>(1,280-D)", 4.9, 0.25, 1.3, "#34D399", 15),
        ("Dropout (0.2)", 6.4, -0.15, 1.1, "#6EE7B7", 12),
        ("Softmax<br>(38 Classes)", 8.0, 0, 1.5, "#FBBF24", 18),
    ]

    xs = [s[1] for s in stages]
    ys = [s[2] for s in stages]
    zs = [s[3] for s in stages]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines",
            line=dict(color="rgba(52, 211, 153, 0.7)", width=6),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="markers+text",
            text=[s[0] for s in stages],
            textposition="top center",
            textfont=dict(color="#ECFDF5", size=11),
            hovertemplate="<b>%{text}</b><extra></extra>",
            marker=dict(
                size=[s[5] for s in stages],
                color=[s[4] for s in stages],
                opacity=0.95,
                line=dict(color="#ECFDF5", width=1.5),
            ),
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(text="3D MobileNetV2 Transfer Learning Pipeline (Drag to Rotate)", font=dict(color="#ECFDF5", size=15)),
        scene=_dark_3d_scene("Pipeline Stage", "Feature Depth", "Representation"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=42, b=0),
        height=390,
    )
    return fig


def build_3d_analytics_chart(history_rows: list[dict]) -> go.Figure:
    """Builds an interactive 3D Scan History Explorer (Scan # x Plant x Confidence)."""
    ordered = list(reversed(history_rows))
    scan_nums = list(range(1, len(ordered) + 1))
    plants = [r["plant"] for r in ordered]
    unique_plants = list(dict.fromkeys(plants))
    plant_y = [unique_plants.index(p) + 1 for p in plants]
    confs = [float(r["confidence"]) for r in ordered]

    colors = []
    statuses = []
    for r in ordered:
        if r["is_uncertain"]:
            colors.append("#94A3B8")
            statuses.append("Uncertain")
        elif r["is_healthy"]:
            colors.append("#10B981")
            statuses.append("Healthy")
        else:
            colors.append("#F59E0B")
            statuses.append("Diseased")

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=scan_nums,
                y=plant_y,
                z=confs,
                mode="markers",
                customdata=list(zip([r["plant"] for r in ordered], [r["condition"] for r in ordered], statuses, confs)),
                hovertemplate=(
                    "<b>%{customdata[0]} — %{customdata[1]}</b><br>"
                    "Status: %{customdata[2]}<br>"
                    "Confidence: %{customdata[3]:.2f}%<extra></extra>"
                ),
                marker=dict(
                    size=8,
                    color=colors,
                    opacity=0.92,
                    line=dict(color="#ECFDF5", width=1),
                ),
            )
        ]
    )

    scene = _dark_3d_scene("Scan #", "Plant Species", "Confidence (%)")
    scene["yaxis"]["tickvals"] = list(range(1, len(unique_plants) + 1))
    scene["yaxis"]["ticktext"] = unique_plants

    fig.update_layout(
        title=dict(text="3D Scan History Explorer (Healthy=Green, Diseased=Amber, Uncertain=Gray)", font=dict(color="#ECFDF5", size=14)),
        scene=scene,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=42, b=0),
        height=420,
    )
    return fig
