from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.dispatch_model import (
    FEATURE_IMPORTANCE,
    DispatchInput,
    format_seconds,
    load_candidates,
    rank_candidates,
    score_scenario,
)


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "synthetic_dispatch_samples.csv"


st.set_page_config(
    page_title="Delivery Dispatch Optimization Demo",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .metric-card {
        border: 1px solid #e7e7e7;
        border-radius: 8px;
        padding: 14px 16px;
        background: #ffffff;
    }
    .small-caption {color: #6b7280; font-size: 0.88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("外卖骑手派单优化 Demo")
st.caption(
    "A public, privacy-safe case demo for next-action classification and delivery-time estimation."
)

with st.sidebar:
    st.header("Scenario controls")
    source_type = st.selectbox("Current event", ["ASSIGN", "PICKUP", "DELIVERY"], index=0)
    weather_grade = st.selectbox(
        "Weather",
        ["Normal Weather", "Slightly Bad Weather", "Bad Weather", "Very Bad Weather"],
        index=0,
    )
    grid_distance = st.slider("Road-grid distance (meters)", 100, 3000, 780, 10)
    urgency = st.slider("Remaining SLA buffer (seconds)", 300, 2400, 1240, 10)
    hour = st.slider("Hour of day", 7, 23, 12, 1)
    level = st.slider("Courier level", 1, 5, 3, 1)
    speed = st.slider("Courier speed score", 2.5, 6.5, 4.8, 0.1)
    current_load = st.slider("Current load", 0, 11, 4, 1)
    max_load = st.slider("Max load", 5, 15, 11, 1)


payload = DispatchInput(
    source_type=source_type,
    weather_grade=weather_grade,
    grid_distance=grid_distance,
    urgency=urgency,
    hour=hour,
    level=level,
    speed=speed,
    current_load=current_load,
    max_load=max_load,
)
result = score_scenario(payload)

metric_cols = st.columns(4)
metric_cols[0].metric("Predicted next action", result["predicted_action"])
metric_cols[1].metric(
    "Delivery probability", f"{result['delivery_probability'] * 100:.1f}%"
)
metric_cols[2].metric("Estimated use time", format_seconds(result["expected_seconds"]))
metric_cols[3].metric("Dispatch score", f"{result['efficiency_score']}/100")

left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.subheader("Dispatch recommendation")
    st.markdown(
        f"""
        <div class="metric-card">
            <strong>Risk level:</strong> {result["risk_level"]}<br>
            <strong>SLA slack after action:</strong> {format_seconds(result["slack_after_action"])}<br>
            <strong>Recommendation:</strong> {result["recommendation"]}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")
    st.bar_chart(result["drivers"].set_index("driver"), height=260)

with right:
    st.subheader("Project evidence")
    st.markdown(
        """
        - Framed dispatch optimization as two prediction tasks:
          next action classification and expected time regression.
        - Built geo, distance-ratio, weather, urgency, time-window and ID-like
          context features from 509K+ trajectory records.
        - CatBoost classification holdout F1 reached **0.9957**; regression
          holdout MAE reached **174.9 seconds**.
        - Public demo uses synthetic data and transparent scoring logic to
          avoid exposing private/raw coursework data.
        """
    )
    st.dataframe(
        FEATURE_IMPORTANCE,
        hide_index=True,
        use_container_width=True,
        height=300,
    )

st.divider()

st.subheader("Candidate order ranking")
candidates = load_candidates(DATA_PATH)
ranked = rank_candidates(candidates)
ranked["estimated_time"] = ranked["expected_seconds"].map(format_seconds)
st.dataframe(
    ranked[
        [
            "order_id",
            "predicted_action",
            "estimated_time",
            "slack_after_action",
            "efficiency_score",
            "risk_level",
        ]
    ],
    hide_index=True,
    use_container_width=True,
)

map_df = pd.concat(
    [
        candidates[["source_lat", "source_lng"]].rename(
            columns={"source_lat": "lat", "source_lng": "lon"}
        ),
        candidates[["target_lat", "target_lng"]].rename(
            columns={"target_lat": "lat", "target_lng": "lon"}
        ),
    ],
    ignore_index=True,
)
st.map(map_df, latitude="lat", longitude="lon", size=40, zoom=13)

st.caption(
    "This demo is a recruiter-facing product case. It intentionally excludes raw trajectory data, private IDs, and trained artifacts."
)
