"""Coil sensitivity estimation from the fully sampled k-space centre (auto-calibration region)."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .fft import ifft2c_np


def lowres_sens(kspace: np.ndarray, calib: int = 24, eps_frac: float = 0.02) -> np.ndarray:
    """Sensitivity maps from a Hann-windowed low-resolution centre: S_c = x_c_lr / rss(x_lr).

    Simple and robust; ESPIRiT (espirit_sens) is the higher-quality alternative.
    kspace: (C, ny, nx). Returns (C, ny, nx) complex maps, normalised so sum_c |S_c|^2 = 1
    where there is signal.
    """
    c, ny, nx = kspace.shape
    wy = np.zeros(ny); wx = np.zeros(nx)
    cy, cx = min(calib, ny), min(calib, nx)
    wy[(ny - cy) // 2:(ny - cy) // 2 + cy] = np.hanning(cy)
    wx[(nx - cx) // 2:(nx - cx) // 2 + cx] = np.hanning(cx)
    lr = ifft2c_np(kspace * (wy[:, None] * wx[None, :])[None])
    r = np.sqrt((np.abs(lr) ** 2).sum(0))
    eps = eps_frac * r.max()
    return lr / np.maximum(r, eps)[None]


def espirit_sens(kspace: np.ndarray, calib: int = 24, thresh: float = 0.02, crop: float = 0.95,
                 device=-1) -> np.ndarray:
    """ESPIRiT maps via sigpy (CPU by default)."""
    import sigpy.mri as mr
    import sigpy as sp
    return sp.to_device(mr.app.EspiritCalib(kspace, calib_width=calib, thresh=thresh, crop=crop,
                                            device=sp.Device(device), show_pbar=False).run(), -1)


def sense_combine(coil_imgs: np.ndarray, sens: np.ndarray) -> np.ndarray:
    """Complex coil combination sum_c conj(S_c) x_c / sum_c |S_c|^2 (keeps phase)."""
    return (np.conj(sens) * coil_imgs).sum(0) / ((np.abs(sens) ** 2).sum(0) + 1e-12)
