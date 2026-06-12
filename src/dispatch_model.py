from __future__ import annotations

from dataclasses import dataclass
from math import exp
from pathlib import Path
from typing import Any

import pandas as pd


WEATHER_FACTOR = {
    "Normal Weather": 1.00,
    "Slightly Bad Weather": 1.08,
    "Bad Weather": 1.18,
    "Very Bad Weather": 1.32,
}

SOURCE_PRIOR = {
    "ASSIGN": -0.45,
    "PICKUP": 0.85,
    "DELIVERY": -0.15,
}

FEATURE_IMPORTANCE = pd.DataFrame(
    [
        ("Straight-line distance to target", 0.117),
        ("Courier-to-source distance", 0.105),
        ("Current source event", 0.079),
        ("Road-grid distance", 0.076),
        ("Source-to-target distance", 0.073),
        ("SLA urgency buffer", 0.071),
        ("Distance efficiency ratio", 0.044),
        ("Time of day", 0.036),
        ("Target coordinates", 0.027),
        ("Courier speed", 0.026),
        ("Weather grade", 0.006),
    ],
    columns=["feature", "importance"],
)


@dataclass(frozen=True)
class DispatchInput:
    source_type: str
    weather_grade: str
    grid_distance: float
    urgency: float
    hour: int
    level: int
    speed: float
    current_load: int
    max_load: int
    courier_wave_start_lng: float = 114.0579
    courier_wave_start_lat: float = 22.5431
    source_lng: float = 114.0586
    source_lat: float = 22.5422
    target_lng: float = 114.0634
    target_lat: float = 22.5469


def sigmoid(value: float) -> float:
    return 1 / (1 + exp(-value))


def load_factor(current_load: int, max_load: int) -> float:
    if max_load <= 0:
        return 1.0
    return min(max(current_load / max_load, 0), 1.5)


def peak_hour_factor(hour: int) -> float:
    if 11 <= hour <= 13 or 18 <= hour <= 20:
        return 1.16
    if 7 <= hour <= 9 or 21 <= hour <= 22:
        return 1.07
    return 1.0


def score_scenario(payload: DispatchInput | dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload, dict):
        payload = DispatchInput(**payload)

    weather = WEATHER_FACTOR.get(payload.weather_grade, 1.0)
    load_ratio = load_factor(payload.current_load, payload.max_load)
    peak_factor = peak_hour_factor(payload.hour)
    urgency_ratio = min(max(payload.urgency / 1800, 0), 1.5)
    distance_km = max(payload.grid_distance, 1) / 1000

    logit = (
        SOURCE_PRIOR.get(payload.source_type, 0)
        + 1.05 * (1 - min(distance_km / 3.0, 1.2))
        + 0.75 * (1 - min(urgency_ratio, 1.2))
        - 0.70 * load_ratio
        - 0.35 * (weather - 1)
        + 0.18 * (payload.level - 3)
    )
    delivery_probability = sigmoid(logit)
    predicted_action = "DELIVERY" if delivery_probability >= 0.55 else "PICKUP"

    # The public demo uses a transparent simulator calibrated to the project
    # findings, not the private coursework data or trained CatBoost artifact.
    speed_mps = max(payload.speed, 1.0)
    travel_seconds = payload.grid_distance / speed_mps
    service_seconds = 120 if predicted_action == "PICKUP" else 80
    load_penalty = 1 + 0.25 * load_ratio
    expected_seconds = travel_seconds * weather * peak_factor * load_penalty + service_seconds
    expected_seconds = max(30, round(expected_seconds))

    slack_after_action = payload.urgency - expected_seconds
    efficiency_score = max(0, min(100, round(100 - expected_seconds / 18 - load_ratio * 12)))

    if slack_after_action < 0:
        risk_level = "High"
        recommendation = "Do not add this task unless no closer rider is available."
    elif load_ratio >= 0.85 or payload.weather_grade in {"Bad Weather", "Very Bad Weather"}:
        risk_level = "Medium"
        recommendation = "Assign only if the route is already aligned with the rider wave."
    else:
        risk_level = "Low"
        recommendation = "Candidate is feasible; prioritize if it reduces empty travel."

    drivers = pd.DataFrame(
        [
            ("Distance", -min(payload.grid_distance / 35, 45)),
            ("SLA buffer", min(payload.urgency / 50, 30)),
            ("Weather", -(weather - 1) * 80),
            ("Load", -load_ratio * 20),
            ("Peak hour", -(peak_factor - 1) * 90),
            ("Courier level", (payload.level - 3) * 5),
        ],
        columns=["driver", "impact"],
    )

    return {
        "predicted_action": predicted_action,
        "delivery_probability": round(delivery_probability, 3),
        "expected_seconds": expected_seconds,
        "slack_after_action": round(slack_after_action),
        "efficiency_score": efficiency_score,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "drivers": drivers,
    }


def rank_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in candidates.iterrows():
        payload = DispatchInput(
            source_type=row["source_type"],
            weather_grade=row["weather_grade"],
            grid_distance=float(row["grid_distance"]),
            urgency=float(row["urgency"]),
            hour=int(row["hour"]),
            level=int(row["level"]),
            speed=float(row["speed"]),
            current_load=int(row["current_load"]),
            max_load=int(row["max_load"]),
            source_lng=float(row["source_lng"]),
            source_lat=float(row["source_lat"]),
            target_lng=float(row["target_lng"]),
            target_lat=float(row["target_lat"]),
        )
        score = score_scenario(payload)
        rows.append(
            {
                "order_id": row["order_id"],
                "predicted_action": score["predicted_action"],
                "expected_seconds": score["expected_seconds"],
                "slack_after_action": score["slack_after_action"],
                "efficiency_score": score["efficiency_score"],
                "risk_level": score["risk_level"],
            }
        )
    ranked = pd.DataFrame(rows)
    risk_order = {"Low": 0, "Medium": 1, "High": 2}
    ranked["_risk_order"] = ranked["risk_level"].map(risk_order)
    return ranked.sort_values(
        ["_risk_order", "efficiency_score"], ascending=[True, False]
    ).drop(columns=["_risk_order"])


def load_candidates(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    prefix = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    minutes, sec = divmod(seconds, 60)
    return f"{prefix}{minutes}m {sec:02d}s"
