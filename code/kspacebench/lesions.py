"""Physics-based synthetic pathology insertion into *real* raw multi-coil k-space.

Principle (signal-only insertion, real noise preserved; per-coil, see insert_lesion):
    y'_c = y_c + F( x~_c * (f(r) - 1) ),   x~_c = denoised image of coil c
where y_c is the measured k-space of coil c and f(r) the complex lesion modulation of the transverse
magnetisation (no coil-sensitivity estimate is needed).
Because only a (near) noise-free signal change is added, the acquisition noise, coil
correlations, vendor filtering and any zero-filling in y stay exactly as measured.

Lesion classes
--------------
'mass'           Smooth spherical lesion with relative magnitude contrast a (hyper- or hypo-intense).
                 f = 1 + a*L(r). No phase change. Visible in magnitude images (control condition).
'susceptibility' Sphere with susceptibility difference dchi (ppm) in a gradient-echo acquisition.
                 Field (Lorentz-corrected): 0 inside; outside dB/B0 = dchi * R^3/3 * (3cos^2(t)-1)/r^3.
                 Phase phi = gamma * B0 * TE * dB/B0. Inside signal is scaled by (1 - d) (T2*/proton-
                 density loss). f is averaged over a supersampled sub-voxel grid, so intravoxel
                 dephasing ("blooming") follows from the physics. |f| does not depend on the sign
                 of dchi: magnitude images cannot tell paramagnetic (haemorrhage/microbleed) from
                 diamagnetic (calcification) lesions, but phase can. This is a real clinical problem
                 that susceptibility-weighted imaging uses phase to solve.
Only use 'susceptibility' on gradient-echo data (spin echoes refocus static dephasing).
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, asdict
from scipy.ndimage import gaussian_filter, binary_erosion
from .fft import fft2c_np, ifft2c_np

GAMMA = 2 * np.pi * 42.577e6  # rad/s/T (1H)


@dataclass
class LesionParams:
    kind: str                 # 'mass' | 'susceptibility'
    cy: float                 # centre (pixels, image coordinates)
    cx: float
    dz_mm: float              # through-plane offset of the sphere centre from the slice centre
    radius_mm: float
    contrast: float = 0.0     # 'mass': relative magnitude change a
    dchi_ppm: float = 0.0     # 'susceptibility': susceptibility difference
    signal_loss: float = 0.0  # 'susceptibility': fractional magnitude loss inside the sphere

    def to_dict(self):
        return asdict(self)


def object_estimate(coil_imgs: np.ndarray, sens: np.ndarray, smooth_px: float = 1.0) -> np.ndarray:
    """Denoised complex object estimate m_hat = sum_c conj(S_c) x_c / sum_c |S_c|^2, lightly smoothed."""
    num = (np.conj(sens) * coil_imgs).sum(0)
    den = (np.abs(sens) ** 2).sum(0) + 1e-12
    m = num / den
    if smooth_px > 0:
        m = gaussian_filter(m.real, smooth_px) + 1j * gaussian_filter(m.imag, smooth_px)
    return m


def _grid(shape, pixel_mm, cy, cx, supersample):
    ny, nx = shape
    s = supersample
    off = (np.arange(s) + 0.5) / s - 0.5
    yy = (np.arange(ny)[:, None] + off[None, :]).reshape(-1)
    xx = (np.arange(nx)[:, None] + off[None, :]).reshape(-1)
    Y, X = np.meshgrid((yy - cy) * pixel_mm[0], (xx - cx) * pixel_mm[1], indexing="ij")
    return Y, X


def modulation(p: LesionParams, shape, pixel_mm=(1.0, 1.0), b0_dir=(0.0, 0.0, 1.0),
               B0: float = 3.0, TE: float = 0.005, supersample: int = 4, edge_mm: float = 0.5,
               slice_mm: float = 1.0, n_z: int | None = None, box_factor: float = 6.0) -> np.ndarray:
    """Complex modulation f(r) on the pixel grid, averaged over each voxel in 3D.

    In-plane: supersample x supersample sub-voxels. Through-plane: n_z sub-slices across the
    slice thickness slice_mm, which gives partial-volume averaging and through-plane
    dephasing. f is evaluated only inside a box of half-width max(box_factor * R, 12 mm) around
    the lesion; outside it f = 1. The dipole field falls as 1/r^3, so at 6R it is < 0.5% of
    the surface field.

    b0_dir: unit vector of B0 in (y, x, z) image coordinates; z is through-plane.
    """
    ny, nx = shape
    R = p.radius_mm
    half = max(box_factor * R, 12.0) if p.kind == "susceptibility" else 1.5 * R + 2 * edge_mm
    y0 = max(0, int(np.floor(p.cy - half / pixel_mm[0]))); y1 = min(ny, int(np.ceil(p.cy + half / pixel_mm[0])) + 1)
    x0 = max(0, int(np.floor(p.cx - half / pixel_mm[1]))); x1 = min(nx, int(np.ceil(p.cx + half / pixel_mm[1])) + 1)
    out = np.ones(shape, dtype=np.complex64 if p.kind == "susceptibility" else np.float32)
    if y1 <= y0 or x1 <= x0:
        return out
    Y, X = _grid((y1 - y0, x1 - x0), pixel_mm, p.cy - y0, p.cx - x0, supersample)
    if n_z is None:
        n_z = max(1, int(np.ceil(slice_mm / (pixel_mm[0] / supersample))) // 2 * 2 + 1)
        n_z = min(n_z, 15)
    zs = p.dz_mm + (np.arange(n_z) + 0.5) / n_z * slice_mm - slice_mm / 2
    acc = 0.0
    b = np.asarray(b0_dir, float); b = b / np.linalg.norm(b)
    for z in zs:
        r = np.sqrt(Y ** 2 + X ** 2 + z ** 2) + 1e-9
        inside = 1.0 / (1.0 + np.exp(np.clip((r - R) / (edge_mm / 4), -50, 50)))  # smooth indicator
        if p.kind == "mass":
            f = 1.0 + p.contrast * inside
        elif p.kind == "susceptibility":
            cos_t = (Y * b[0] + X * b[1] + z * b[2]) / r
            dB_rel = p.dchi_ppm * 1e-6 * (R ** 3 / 3.0) * (3 * cos_t ** 2 - 1) / np.maximum(r, R) ** 3
            dB_rel = dB_rel * (1 - inside)  # zero field inside (Lorentz-corrected sphere)
            f = (1.0 - p.signal_loss * inside) * np.exp(1j * GAMMA * B0 * TE * dB_rel)
        else:
            raise ValueError(p.kind)
        acc = acc + f
    f = acc / n_z
    s = supersample
    out[y0:y1, x0:x1] = f.reshape(y1 - y0, s, x1 - x0, s).mean(axis=(1, 3))  # intravoxel averaging
    return out


def insert_lesion(kspace: np.ndarray, p: LesionParams, pixel_mm=(1.0, 1.0), b0_dir=(0.0, 0.0, 1.0),
                  B0=3.0, TE=0.005, clean_coil_imgs: np.ndarray | None = None,
                  smooth_px: float = 1.0, slice_mm: float = 1.0) -> np.ndarray:
    """Return k-space (C, ny, nx) with the lesion inserted.

    Per-coil signal-only insertion: delta_c = x~_c * (f - 1), where x~_c is a denoised version of
    coil image c. By default x~_c is a Gaussian smoothing with sigma = smooth_px; pass
    clean_coil_imgs to supply it directly, e.g. noise-free data in simulations.

    Each coil's *own* image is modulated; estimated sensitivity maps are not used. With a
    sensitivity-based delta (S_c * m_hat * (f - 1)), any error in S_c leaks the sign of dchi into
    the magnitude image. A phantom test measured magnitude d' of about 59 for bleed vs
    calcification, a task that should be at chance. Per-coil modulation keeps
    |x~_c f+| == |x~_c f-|.
    """
    zero = kspace == 0
    if clean_coil_imgs is None:
        coil_imgs = ifft2c_np(kspace)
        clean_coil_imgs = np.stack([gaussian_filter(c.real, smooth_px) + 1j * gaussian_filter(c.imag, smooth_px)
                                    for c in coil_imgs]) if smooth_px > 0 else coil_imgs
    f = modulation(p, kspace.shape[-2:], pixel_mm, b0_dir, B0, TE, slice_mm=slice_mm)
    delta = clean_coil_imgs * (f - 1.0)[None]
    out = kspace + fft2c_np(delta).astype(kspace.dtype)
    out[zero] = 0  # respect partial-Fourier / zero-filled regions of the original acquisition
    return out


def sample_lesion(kind: str, tissue_mask: np.ndarray, pixel_mm, rng: np.random.Generator,
                  radius_mm=(1.5, 4.0), contrast=(0.08, 0.30), dchi_ppm=(0.3, 1.0),
                  signal_loss=(0.2, 0.6), sign: int | None = None) -> LesionParams | None:
    """Sample lesion parameters with the centre inside the eroded tissue mask.

    For 'susceptibility', `sign` = +1 (paramagnetic, e.g. microbleed) or -1 (diamagnetic,
    e.g. calcification); |dchi| and signal_loss use the *same* distribution for both signs.
    For 'mass', the contrast sign is random (hyper/hypo) unless `sign` is given.
    """
    R = rng.uniform(*radius_mm)
    erode_px = int(np.ceil(1.5 * R / min(pixel_mm))) + 1
    ok = binary_erosion(tissue_mask, iterations=erode_px)
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return None
    cy, cx = np.unravel_index(rng.choice(idx), tissue_mask.shape)
    cy, cx = cy + rng.uniform(-0.5, 0.5), cx + rng.uniform(-0.5, 0.5)
    dz = rng.uniform(-0.6, 0.6) * R
    if kind == "mass":
        s = sign if sign is not None else rng.choice([-1, 1])
        return LesionParams("mass", cy, cx, dz, R, contrast=s * rng.uniform(*contrast))
    if kind == "susceptibility":
        s = sign if sign is not None else 1
        return LesionParams("susceptibility", cy, cx, dz, R, dchi_ppm=s * rng.uniform(*dchi_ppm),
                            signal_loss=rng.uniform(*signal_loss))
    raise ValueError(kind)


def tissue_mask_from_rss(rss_img: np.ndarray, frac: float | None = None, smooth_px: float = 2.0,
                         min_thr: float = 0.0) -> np.ndarray:
    """Foreground (head) mask: smoothed RSS above an Otsu threshold, largest component, holes filled.

    Otsu adapts to the image's own signal and noise levels. A fixed fraction of p99 (frac) failed at
    0.3 T, where the smoothed noise floor (about 0.09) reached the threshold and the mask covered
    the whole FOV (QC 2026-11-04). frac, if given, overrides Otsu.
    """
    from scipy.ndimage import label, binary_fill_holes
    from skimage.filters import threshold_otsu
    sm = gaussian_filter(rss_img, smooth_px)
    thr = frac * np.percentile(sm, 99) if frac is not None else threshold_otsu(sm)
    thr = max(thr, min_thr)  # absolute floor: Otsu splits pure-noise (air-only) slices in two
    m = sm > thr
    lab, n = label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    return binary_fill_holes(lab == sizes.argmax())
