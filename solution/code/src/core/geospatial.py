"""Geospatial heatmap for the plant layout.

Each zone has an (x, y) coordinate; we generate a smoothed risk heatmap
across the plant by placing a 2D Gaussian at each zone weighted by its
current compound risk score.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .data_simulator import ZONE_COORDS


def plant_grid(width: int = 500, height: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.arange(width)
    ys = np.arange(height)
    return np.meshgrid(xs, ys)


def heatmap(zone_scores: Dict[str, float], sigma: float = 40.0,
            width: int = 500, height: int = 400) -> np.ndarray:
    """Generate a (height, width) heat array."""
    X, Y = plant_grid(width, height)
    Z = np.zeros_like(X, dtype=float)
    for zone, score in zone_scores.items():
        if score <= 0:
            continue
        cx, cy = ZONE_COORDS.get(zone, (width // 2, height // 2))
        d2 = (X - cx) ** 2 + (Y - cy) ** 2
        Z += float(score) * np.exp(-d2 / (2 * sigma ** 2))
    return Z


def annotate_zones(ax) -> None:
    """Add zone labels to an existing matplotlib axis."""
    for zone, (x, y) in ZONE_COORDS.items():
        ax.text(x, y, zone.replace("_", "\n"), ha="center", va="center",
                fontsize=7, color="white",
                bbox={"facecolor": "black", "alpha": 0.5, "boxstyle": "round,pad=0.2"})
