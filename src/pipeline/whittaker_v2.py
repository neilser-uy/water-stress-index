from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, diags, eye
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class WhittakerV2Config:
    lam: float = 100.0
    iterations: int = 3
    small_gap_threshold: int = 2
    large_gap_threshold: int = 15


def _find_nan_runs(values: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive (start, end) indices for NaN runs in a 1D array."""
    runs: list[tuple[int, int]] = []
    n = len(values)
    i = 0
    while i < n:
        if not np.isnan(values[i]):
            i += 1
            continue
        start = i
        while i < n and np.isnan(values[i]):
            i += 1
        end = i - 1
        runs.append((start, end))
    return runs


def _initial_fill_linear(values: np.ndarray) -> np.ndarray:
    out = values.astype(float).copy()
    n = len(out)
    idx = np.arange(n)
    mask = ~np.isnan(out)

    if mask.sum() == 0:
        return np.zeros(n, dtype=float)
    if mask.sum() == 1:
        out[~mask] = out[mask][0]
        return out

    out[~mask] = np.interp(idx[~mask], idx[mask], out[mask])
    return out


def whittaker_interpolate_series(
    values: Iterable[float],
    lam: float = 100.0,
    iterations: int = 3,
) -> np.ndarray:
    """Interpolate missing values with Whittaker smoothing.

    The objective solved at each iteration is:
      min ||W(y - z)||^2 + lam * ||D2 z||^2
    where W down-weights missing observations.
    """
    y = np.asarray(list(values), dtype=float)
    n = len(y)
    if n == 0:
        return y

    z = _initial_fill_linear(y)
    observed = ~np.isnan(y)

    if lam < 0:
        raise ValueError("lam must be >= 0")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    # W gives full weight to observed samples and low weight to originally missing samples.
    w = np.where(observed, 1.0, 0.15)
    W = diags(w, 0, shape=(n, n), format="csc")

    # 2nd-order difference operator.
    D2 = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(max(n - 2, 1), n), format="csc")
    penalty = D2.T @ D2

    I = eye(n, format="csc")

    for _ in range(iterations):
        A = W + lam * penalty + 1e-9 * I
        b = w * z
        z = spsolve(csc_matrix(A), b)

    return np.asarray(z, dtype=float)


def _quality_from_runs(n: int, runs: list[tuple[int, int]], large_gap_threshold: int) -> np.ndarray:
    quality = np.ones(n, dtype=int)
    for start, end in runs:
        gap_size = end - start + 1
        if gap_size >= large_gap_threshold:
            quality[start : end + 1] = 2
        else:
            quality[start : end + 1] = 0
    return quality


def interpolate_with_quality_flags(
    df: pd.DataFrame,
    columns: list[str],
    config: Optional[WhittakerV2Config] = None,
) -> pd.DataFrame:
    """Apply Whittaker interpolation + quality flags to selected columns.

    Output columns:
      - original column overwritten with interpolated values
      - <column>_quality with values:
          1: observed
          0: interpolated gap below large threshold
          2: interpolated large gap (low confidence)
    """
    cfg = config or WhittakerV2Config()
    out = df.copy()

    if cfg.large_gap_threshold <= 0:
        raise ValueError("large_gap_threshold must be > 0")

    for col in columns:
        if col not in out.columns:
            raise ValueError(f"Column not found for interpolation: {col}")

        vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
        runs = _find_nan_runs(vals)

        interp = whittaker_interpolate_series(
            values=vals,
            lam=cfg.lam,
            iterations=cfg.iterations,
        )
        quality = _quality_from_runs(
            n=len(vals),
            runs=runs,
            large_gap_threshold=cfg.large_gap_threshold,
        )

        out[col] = interp
        out[f"{col}_quality"] = quality

    return out
