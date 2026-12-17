"""Physically grounded degradations applied to raw multi-coil k-space (C, ny, nx).

- add_noise: complex Gaussian noise. Emulates lower field / shorter scan. With noise_std_rel = s,
  the added per-sample std is s * (noise std estimated from k-space corners), so the SNR drops by
  a factor sqrt(1 + s^2). The real acquisition noise is kept; noise is never removed.
- rigid_motion: in-plane translation (linear phase ramp in k-space) and rotation applied to a
  random subset of ky lines (segments), emulating inter-shot patient motion in Cartesian sequences.
"""
import numpy as np
from .fft import fft2c_np, ifft2c_np


def estimate_noise_std(kspace: np.ndarray, bg_quantile: float = 0.25) -> float:
    """Noise std per real/imag component, estimated from object-free background of the coil images.

    With an orthonormal FFT, k-space and image noise have the same per-sample std. Background
    pixels are those whose smoothed RSS lies in the lowest `bg_quantile`, then dilated away from
    the object. A robust MAD estimate over real and imaginary parts is used. Zero-filled k-space
    (partial Fourier) lowers image-domain noise by roughly sqrt(sampled fraction); the
    correction is applied below.
    """
    from scipy.ndimage import gaussian_filter, binary_dilation
    imgs = ifft2c_np(kspace)
    r = gaussian_filter(np.sqrt((np.abs(imgs) ** 2).sum(0)), 3)
    obj = binary_dilation(r > np.quantile(r, bg_quantile) * 1.5, iterations=4)
    bg = imgs[:, ~obj]
    if bg.size < 100:
        bg = imgs[:, r <= np.quantile(r, 0.05)]
    re = np.concatenate([bg.real.ravel(), bg.imag.ravel()])
    s = 1.4826 * np.median(np.abs(re - np.median(re)))
    sampled = np.mean(kspace != 0)
    return float(s / np.sqrt(max(sampled, 1e-3)))


def add_noise(kspace: np.ndarray, noise_std_rel: float, rng: np.random.Generator,
              base_std: float | None = None) -> np.ndarray:
    if noise_std_rel <= 0:
        return kspace
    s = (base_std if base_std is not None else estimate_noise_std(kspace)) * noise_std_rel
    noise = rng.normal(0, s, kspace.shape) + 1j * rng.normal(0, s, kspace.shape)
    out = kspace + noise.astype(kspace.dtype)
    out[kspace == 0] = 0  # keep zero-filled regions zero
    return out


def _rotate_complex(img: np.ndarray, angle_deg: float) -> np.ndarray:
    from scipy.ndimage import rotate
    re = rotate(img.real, angle_deg, axes=(-2, -1), reshape=False, order=1, mode="constant")
    im = rotate(img.imag, angle_deg, axes=(-2, -1), reshape=False, order=1, mode="constant")
    return re + 1j * im


def rigid_motion(kspace: np.ndarray, rng: np.random.Generator, max_shift_px: float = 4.0,
                 max_rot_deg: float = 3.0, n_events: int = 2, center_protect: float = 0.08) -> np.ndarray:
    """Apply n_events step motions at random ky positions (outside a protected centre)."""
    c, ny, nx = kspace.shape
    out = kspace.copy()
    img = ifft2c_np(kspace)
    ky = np.arange(ny)
    lo, hi = int(ny * (0.5 - center_protect / 2)), int(ny * (0.5 + center_protect / 2))
    candidates = np.concatenate([np.arange(1, lo), np.arange(hi, ny - 1)])
    starts = np.sort(rng.choice(candidates, size=n_events, replace=False))
    # ky lines are acquired sequentially (linear ordering); after each event the head stays moved
    for s in starts:
        dy, dx = rng.uniform(-max_shift_px, max_shift_px, 2)
        rot = rng.uniform(-max_rot_deg, max_rot_deg)
        moved = fft2c_np(_rotate_complex(img, rot))
        ramp = np.exp(-2j * np.pi * (dy * (ky[:, None] - ny / 2) / ny + dx * (np.arange(nx)[None] - nx / 2) / nx))
        moved = moved * ramp[None]
        lines = ky >= s if s >= ny // 2 else ky <= s
        out[:, lines, :] = moved[:, lines, :]
    out[kspace == 0] = 0
    return out
