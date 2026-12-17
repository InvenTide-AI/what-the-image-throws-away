"""Cartesian undersampling masks along the phase-encode (ky) axis.

All masks are 1D over ky (shape (ny,)) and broadcast over kx and coils. A fixed fraction of
central lines (the auto-calibration region) is always acquired, as in clinical parallel imaging.
"""
import numpy as np


def center_fraction_for(accel: float) -> float:
    # fastMRI-style convention: 8% centre at R=4, 4% at R=8; scale ~0.32/R, floor 2%.
    if accel <= 1:
        return 1.0
    return max(0.02, min(0.32 / accel, 0.5))


def make_mask(ny: int, accel: float, kind: str = "random", rng: np.random.Generator | None = None,
              center_fraction: float | None = None) -> np.ndarray:
    """Return a boolean ky mask with ~ny/accel sampled lines.

    kind: 'random' (uniform random outer lines), 'equispaced' (regular outer lines), or
          'lowres' (centre only; equivalent to a low-resolution acquisition).
    """
    if accel <= 1:
        return np.ones(ny, dtype=bool)
    rng = rng or np.random.default_rng()
    cf = center_fraction if center_fraction is not None else center_fraction_for(accel)
    n_center = max(2, int(round(ny * cf)))
    n_total = max(n_center, int(round(ny / accel)))
    mask = np.zeros(ny, dtype=bool)
    c0 = (ny - n_center) // 2
    mask[c0:c0 + n_center] = True
    if kind == "lowres":
        mask[:] = False
        c0 = (ny - n_total) // 2
        mask[c0:c0 + n_total] = True
        return mask
    n_outer = n_total - n_center
    outer = np.flatnonzero(~mask)
    if n_outer <= 0:
        return mask
    if kind == "random":
        mask[rng.choice(outer, size=n_outer, replace=False)] = True
    elif kind == "equispaced":
        step = len(outer) / n_outer
        offset = rng.uniform(0, step)
        idx = np.floor(offset + step * np.arange(n_outer)).astype(int)
        mask[outer[np.clip(idx, 0, len(outer) - 1)]] = True
    else:
        raise ValueError(kind)
    return mask
