#!/usr/bin/env python3
"""Configuration dataclass for adaptive DD inference."""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class AdaptiveInferenceConfig:
    """All hyperparameters for adaptive DD tile-freezing.

    Exactly one free parameter (tau_scale) — all others are fixed heuristics.
    """
    tile_doppler: int = 4
    tile_delay: int = 4
    tau_scale: float = 0.24
    warmup_steps: int = 2
    snr_aggr_min: float = 0.75
    snr_aggr_max: float = 1.35
    step_aggr_base: float = 0.70
    step_aggr_slope: float = 0.18
    change_thresh_base: float = 0.10
    force_refresh_every: int = 0
    use_change_score: bool = True
    tau_sweep_values: Tuple[float, ...] = (
        0.16, 0.20, 0.22, 0.24, 0.26, 0.28, 0.32
    )
    target_loss_db: float = 0.30
