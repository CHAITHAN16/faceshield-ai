"""Frame-rate-independent smoothing primitives for avatar control signals."""

from __future__ import annotations

import math
from collections.abc import Mapping


def smooth_toward(current: float, target: float, delta_seconds: float, sharpness: float = 12.0) -> float:
    elapsed = max(0.0, float(delta_seconds))
    speed = max(0.0, float(sharpness))
    alpha = 1.0 - math.exp(-elapsed * speed)
    return float(current) + (float(target) - float(current)) * alpha


def smooth_blendshapes(
    current: Mapping[str, float], target: Mapping[str, float], delta_seconds: float, *, sharpness: float = 16.0
) -> dict[str, float]:
    names = set(current) | set(target)
    return {
        name: smooth_toward(
            float(current.get(name, 0.0)),
            float(target.get(name, 0.0)),
            delta_seconds,
            30.0 if "blink" in name.lower() else sharpness,
        )
        for name in names
    }


class RollingMetrics:
    def __init__(self, capacity: int = 300):
        if capacity <= 0:
            raise ValueError("Metric capacity must be positive.")
        self.capacity = capacity
        self._samples: dict[str, list[float]] = {}

    def add(self, name: str, value: float) -> None:
        number = float(value)
        if not math.isfinite(number) or number < 0:
            return
        values = self._samples.setdefault(name, [])
        values.append(number)
        if len(values) > self.capacity:
            del values[0]

    def summary(self, name: str) -> dict | None:
        values = self._samples.get(name, [])
        if not values:
            return None
        ordered = sorted(values)

        def percentile(percent: float) -> float:
            return ordered[max(0, math.ceil(percent * len(ordered)) - 1)]

        return {
            "latest": values[-1],
            "mean": sum(values) / len(values),
            "p50": percentile(0.50),
            "p95": percentile(0.95),
            "count": len(values),
        }
