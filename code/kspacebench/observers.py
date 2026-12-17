"""Model observers giving theory-based predictions of task performance for each representation.

1) Analytic ideal observer, signal-known-exactly / background-known-exactly (SKE/BKE), in k-space.
   The noise is complex circular Gaussian, white over samples, with coil covariance Psi
   (per-real-component variance folded in). For a signal-present minus signal-absent k-space
   difference s (C, ny, nx), acquired with a line mask:
        d'^2 = 2 * sum_{acquired (ky,kx)} s^H Psi^{-1} s
   (Psi is the complex covariance E[n n^H] across coils.) At full sampling, the orthonormal FFT
   makes this identical for multi-coil complex images: information equivalence. Undersampling
   keeps only the acquired energy.

2) Channelized Hotelling observer (CHO) with Laguerre-Gauss channels centred on the known lesion
   location. Applied to sample images of any representation (magnitude, complex combined,
   multi-coil complex). Captures realistic background variability and the non-linearity of
   magnitude/reconstruction. Reports d' and the AUC implied by a Gaussian decision variable,
   AUC = Phi(d'/sqrt(2)).
"""
from __future__ import annotations
import numpy as np
from scipy.special import eval_laguerre
from scipy.stats import norm


def ideal_dprime_kspace(signal_k: np.ndarray, coil_cov: np.ndarray, line_mask: np.ndarray | None = None) -> float:
    """signal_k: (C, ny, nx) complex; coil_cov: (C, C) complex covariance of the k-space noise."""
    s = signal_k if line_mask is None else signal_k[:, line_mask, :]
    s = s.reshape(s.shape[0], -1)
    w = np.linalg.solve(coil_cov, s)
    return float(np.sqrt(max(2.0 * np.real(np.sum(np.conj(s) * w)), 0.0)))


def coil_noise_cov(kspace_or_imgs_bg: np.ndarray) -> np.ndarray:
    """Coil noise covariance from background samples, array (C, N) complex (e.g. image background)."""
    x = kspace_or_imgs_bg - kspace_or_imgs_bg.mean(1, keepdims=True)
    return (x @ x.conj().T) / x.shape[1]


def laguerre_gauss_channels(size: int, n_channels: int = 6, width_px: float = 6.0) -> np.ndarray:
    """(n_channels, size, size) rotationally symmetric LG channels centred in a size x size ROI."""
    c = (size - 1) / 2
    y, x = np.mgrid[:size, :size]
    r2 = ((y - c) ** 2 + (x - c) ** 2) / width_px ** 2
    ch = np.stack([np.sqrt(2) / width_px * np.exp(-np.pi * r2) * eval_laguerre(j, 2 * np.pi * r2)
                   for j in range(n_channels)])
    return ch


def cho_dprime(feats_present: np.ndarray, feats_absent: np.ndarray, ridge: float = 1e-6) -> float:
    """Hotelling d' from channel outputs (n_samples, n_features), each class separately."""
    dm = feats_present.mean(0) - feats_absent.mean(0)
    K = 0.5 * (np.cov(feats_present, rowvar=False) + np.cov(feats_absent, rowvar=False))
    K = np.atleast_2d(K) + ridge * np.trace(np.atleast_2d(K)) / max(len(dm), 1) * np.eye(len(dm))
    return float(np.sqrt(max(dm @ np.linalg.solve(K, dm), 0.0)))


def channelize(rois: np.ndarray, channels: np.ndarray) -> np.ndarray:
    """rois: (n, P, size, size) real, P = real feature planes (e.g. 1 for magnitude, 2 for re/im,
    2C for multi-coil). Returns (n, P * n_channels) channel outputs."""
    return np.einsum("npyx,cyx->npc", rois, channels).reshape(rois.shape[0], -1)


def auc_from_dprime(d: float) -> float:
    return float(norm.cdf(d / np.sqrt(2)))
