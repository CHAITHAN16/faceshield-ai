"""Convert MediaPipe eye blendshapes into normalized gaze directions."""

from __future__ import annotations

import math
from collections.abc import Mapping


def _score(blendshapes: Mapping[str, float], name: str) -> float:
    try:
        value = float(blendshapes.get(name, 0.0))
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0


def gaze_from_blendshapes(blendshapes: Mapping[str, float]) -> dict:
    left = {
        "horizontal": _score(blendshapes, "eyeLookOutLeft") - _score(blendshapes, "eyeLookInLeft"),
        "vertical": _score(blendshapes, "eyeLookUpLeft") - _score(blendshapes, "eyeLookDownLeft"),
    }
    right = {
        "horizontal": _score(blendshapes, "eyeLookInRight") - _score(blendshapes, "eyeLookOutRight"),
        "vertical": _score(blendshapes, "eyeLookUpRight") - _score(blendshapes, "eyeLookDownRight"),
    }
    return {
        "horizontal": (left["horizontal"] + right["horizontal"]) / 2,
        "vertical": (left["vertical"] + right["vertical"]) / 2,
        "left": left,
        "right": right,
    }
