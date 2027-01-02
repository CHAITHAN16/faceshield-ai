"""Thresholded facial movement labels and webcam mouth signals."""

from __future__ import annotations

import math
from collections.abc import Mapping


DEFAULT_THRESHOLDS = {
    "happy": 0.38,
    "sad": 0.34,
    "angry": 0.42,
    "surprised": 0.40,
    "confused": 0.42,
    "mouth_open": 0.10,
}


def _score(blendshapes: Mapping[str, float], name: str) -> float:
    try:
        value = float(blendshapes.get(name, 0.0))
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0


def _average(blendshapes: Mapping[str, float], *names: str) -> float:
    return sum(_score(blendshapes, name) for name in names) / len(names)


def analyze_expressions(blendshapes: Mapping[str, float], thresholds: Mapping[str, float] | None = None) -> dict:
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    smile = _average(blendshapes, "mouthSmileLeft", "mouthSmileRight")
    frown = _average(blendshapes, "mouthFrownLeft", "mouthFrownRight")
    brow_down_left = _score(blendshapes, "browDownLeft")
    brow_down_right = _score(blendshapes, "browDownRight")
    brow_inner_up = _score(blendshapes, "browInnerUp")
    brow_outer_up = _average(blendshapes, "browOuterUpLeft", "browOuterUpRight")
    eye_wide = _average(blendshapes, "eyeWideLeft", "eyeWideRight")
    eye_squint = _average(blendshapes, "eyeSquintLeft", "eyeSquintRight")
    nose_sneer = _average(blendshapes, "noseSneerLeft", "noseSneerRight")
    jaw_open = _score(blendshapes, "jawOpen")
    mouth_close = _score(blendshapes, "mouthClose")
    mouth_open = jaw_open * (1 - mouth_close * 0.35)
    brow_asymmetry = abs(brow_down_left - brow_down_right)

    scores = {
        "happy": max(smile, _average(blendshapes, "cheekSquintLeft", "cheekSquintRight") * 0.55),
        "sad": max(frown, brow_inner_up * 0.55),
        "angry": min(1.0, brow_down_left * 0.34 + brow_down_right * 0.34 + eye_squint * 0.20 + nose_sneer * 0.12),
        "surprised": min(1.0, max(brow_inner_up * 0.78, eye_wide * 0.70, mouth_open * 0.72)),
        "confused": min(1.0, max(brow_asymmetry * 0.82, brow_outer_up * 0.55 + eye_squint * 0.35)),
    }
    expression, strongest = max(scores.items(), key=lambda item: item[1])
    if strongest < float(limits[expression]):
        expression = "neutral"
        expression_weight = 1.0
    else:
        expression_weight = min(1.0, max(0.0, (strongest - float(limits[expression])) / max(0.01, 1 - float(limits[expression]))))

    funnel = _score(blendshapes, "mouthFunnel")
    pucker = _score(blendshapes, "mouthPucker")
    stretch = _average(blendshapes, "mouthStretchLeft", "mouthStretchRight")
    mouth = {
        "jaw_open": jaw_open,
        "mouth_open": mouth_open,
        "mouth_close": mouth_close,
        "smile": smile,
        "movement": max(mouth_open, funnel, pucker, stretch, smile),
        "visemes": {
            "aa": mouth_open * (1 - max(funnel, pucker) * 0.45),
            "oh": max(funnel, mouth_open * 0.55),
            "ou": max(pucker, funnel * 0.6),
            "ee": max(stretch, smile * (1 - mouth_open * 0.75)),
            "ih": mouth_open * 0.35 * (1 - pucker),
        },
    }
    return {
        "expression": expression,
        "expression_weight": expression_weight,
        "scores": scores,
        "mouth": mouth,
        "lip_sync_status": "Mouth moving · webcam" if mouth_open >= limits["mouth_open"] else (
            "Expression movement · webcam" if mouth["movement"] > 0.2 else "Mouth closed · webcam"
        ),
    }
