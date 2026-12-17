"""Centred, orthonormal 2D Fourier transforms over the last two axes (numpy and torch).

Convention: k-space arrays have shape (..., ky, kx). Coil-images = ifft2c(kspace).
"""
import numpy as np
import torch


def fft2c_np(x):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))


def ifft2c_np(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))


def fft2c(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def ifft2c(k: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def rss(coil_imgs, axis=-3):
    """Root-sum-of-squares coil combination of complex coil images (numpy or torch)."""
    if isinstance(coil_imgs, torch.Tensor):
        return torch.sqrt((coil_imgs.abs() ** 2).sum(dim=axis))
    return np.sqrt((np.abs(coil_imgs) ** 2).sum(axis=axis))


def center_crop_kspace_np(k, shape):
    """Crop the centre of k-space (equivalent to lowering resolution, keeps FOV)."""
    ny, nx = k.shape[-2:]
    cy, cx = shape
    y0, x0 = (ny - cy) // 2, (nx - cx) // 2
    return k[..., y0:y0 + cy, x0:x0 + cx]


def center_crop_np(x, shape):
    """Crop the centre of an image (keeps resolution, reduces FOV)."""
    return center_crop_kspace_np(x, shape)
