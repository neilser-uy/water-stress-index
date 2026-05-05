from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class AugmentationV2Config:
    """Config for dual-input Gaussian augmentation.

    Notes:
    - historical_noise_std_fraction applies per feature as a fraction of that
      feature empirical std across batch/time.
    - forecast_noise_std_fraction_by_feature is indexed by feature position in
      forecast input. Missing indices are treated as no-noise.
    """

    historical_apply_probability: float = 0.7
    historical_noise_std_fraction: float = 0.05
    historical_frozen_feature_indices: tuple[int, ...] = (9,)

    forecast_apply_probability: float = 0.6
    forecast_noise_std_fraction_by_feature: tuple[float, ...] = (0.15, 0.20, 0.25, 0.25, 0.10, 0.0)
    forecast_frozen_feature_indices: tuple[int, ...] = (5,)


def _validate_3d(name: str, arr: np.ndarray) -> None:
    if arr.ndim != 3:
        raise ValueError(f"{name} must be 3D (batch, time, features), got shape={arr.shape}")


def _validate_probability(name: str, p: float) -> None:
    if p < 0.0 or p > 1.0:
        raise ValueError(f"{name} must be in [0,1], got {p}")


def _resolve_rng(seed: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> np.random.Generator:
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


def _sample_apply_mask(batch_size: int, apply_probability: float, rng: np.random.Generator) -> np.ndarray:
    _validate_probability("apply_probability", apply_probability)
    return rng.random(batch_size) < apply_probability


def add_gaussian_noise_historical(
    x_hist: np.ndarray,
    noise_std_fraction: float = 0.05,
    apply_probability: float = 0.7,
    frozen_feature_indices: Sequence[int] = (9,),
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply Gaussian noise to historical input (N, T, F).

    Noise is applied sample-wise with probability `apply_probability` and skipped
    for features listed in `frozen_feature_indices` (e.g. quality flags).
    """
    _validate_3d("x_hist", x_hist)
    if noise_std_fraction < 0:
        raise ValueError(f"noise_std_fraction must be >= 0, got {noise_std_fraction}")

    x = np.asarray(x_hist, dtype=float).copy()
    n, _, f = x.shape

    rng_ = _resolve_rng(seed=seed, rng=rng)
    apply_mask = _sample_apply_mask(batch_size=n, apply_probability=apply_probability, rng=rng_)

    frozen = set(int(i) for i in frozen_feature_indices)

    for feature_idx in range(f):
        if feature_idx in frozen:
            continue

        feature_vals = x[:, :, feature_idx]
        sigma_feature = float(np.nanstd(feature_vals)) * noise_std_fraction
        if sigma_feature <= 0.0 or np.isnan(sigma_feature):
            continue

        noise = rng_.normal(loc=0.0, scale=sigma_feature, size=feature_vals.shape)
        noise *= apply_mask[:, None]
        x[:, :, feature_idx] = feature_vals + noise

    return x.astype(np.float32)


def add_gaussian_noise_forecast(
    x_forecast: np.ndarray,
    noise_std_fraction_by_feature: Sequence[float] = (0.15, 0.20, 0.25, 0.25, 0.10, 0.0),
    apply_probability: float = 0.6,
    frozen_feature_indices: Sequence[int] = (5,),
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply Gaussian noise to forecast input (N, H, F).

    Each feature uses its own noise fraction from `noise_std_fraction_by_feature`.
    Missing entries in the sequence default to 0.0 noise.
    """
    _validate_3d("x_forecast", x_forecast)

    x = np.asarray(x_forecast, dtype=float).copy()
    n, _, f = x.shape

    rng_ = _resolve_rng(seed=seed, rng=rng)
    apply_mask = _sample_apply_mask(batch_size=n, apply_probability=apply_probability, rng=rng_)

    frozen = set(int(i) for i in frozen_feature_indices)

    for feature_idx in range(f):
        if feature_idx in frozen:
            continue

        frac = noise_std_fraction_by_feature[feature_idx] if feature_idx < len(noise_std_fraction_by_feature) else 0.0
        if frac < 0:
            raise ValueError(f"noise fraction must be >= 0, got {frac} for feature {feature_idx}")
        if frac == 0.0:
            continue

        feature_vals = x[:, :, feature_idx]
        sigma_feature = float(np.nanstd(feature_vals)) * float(frac)
        if sigma_feature <= 0.0 or np.isnan(sigma_feature):
            continue

        noise = rng_.normal(loc=0.0, scale=sigma_feature, size=feature_vals.shape)
        noise *= apply_mask[:, None]
        x[:, :, feature_idx] = feature_vals + noise

    return x.astype(np.float32)


def augment_dual_inputs(
    x_hist: np.ndarray,
    x_forecast: np.ndarray,
    config: Optional[AugmentationV2Config] = None,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply configured Gaussian augmentation to both model inputs."""
    cfg = config or AugmentationV2Config()
    rng = np.random.default_rng(seed)

    x_hist_aug = add_gaussian_noise_historical(
        x_hist=x_hist,
        noise_std_fraction=cfg.historical_noise_std_fraction,
        apply_probability=cfg.historical_apply_probability,
        frozen_feature_indices=cfg.historical_frozen_feature_indices,
        rng=rng,
    )
    x_forecast_aug = add_gaussian_noise_forecast(
        x_forecast=x_forecast,
        noise_std_fraction_by_feature=cfg.forecast_noise_std_fraction_by_feature,
        apply_probability=cfg.forecast_apply_probability,
        frozen_feature_indices=cfg.forecast_frozen_feature_indices,
        rng=rng,
    )
    return x_hist_aug, x_forecast_aug
