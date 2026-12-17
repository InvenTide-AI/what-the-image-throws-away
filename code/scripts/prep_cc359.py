"""Build a slice store from Calgary-Campinas 12-channel raw data (GE MR750 3 T, 3D T1 GRE).

Facts verified 2026-11-04, from the data and from Beauferris et al., arXiv:2011.07952:
- HDF5 'kspace' (x, ky, kz, 2C) float32. Channels are interleaved [re0, im0, re1, im1, ...];
  the "blocked" reading gives a point-reflected ghost image. x is the readout, already inverse
  Fourier transformed by the scanner ("hybrid"), and is head-foot. ky = AP (218), kz = LR
  (170-180).
- ky/kz are centred, but the data carry a (-1)^(ky+kz) modulation; without removing it the
  images come out quadrant-swapped. We multiply by the checkerboard in k-space.
- kz partial Fourier: about 15% of kz lines at the end are zero (e.g. 145..169 of 170). Kept as
  acquired. Undersampling masks act on ky (axis -2).
- 1 mm isotropic, so slice_mm = 1. B0 is head-foot, i.e. along x, through-plane: b0 = (0, 0, 1).
- TE is 2.6 ms (93 scans) or 3.1 ms (74 scans); per-file assignment is unknown. We use
  2.85 ms (+/-9% phase uncertainty; a stated limitation). TR/TI 6.3/650 or 7.4/400 ms.

Usage: prep_cc359.py OUT_DIR H5_DIR [--step 3] [--n_slices 40]
"""
import argparse, glob, os
import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from kspacebench.fft import ifft2c_np, rss
from kspacebench.lesions import tissue_mask_from_rss
from kspacebench.degrade import estimate_noise_std

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("h5dir")
ap.add_argument("--step", type=int, default=3); ap.add_argument("--n_slices", type=int, default=40)
ap.add_argument("--start_mm", type=float, default=10.0, help="first slice below the vertex")
ap.add_argument("--brain_erode_mm", type=float, default=10.0); ap.add_argument("--nz", type=int, default=170)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
files = sorted(glob.glob(os.path.join(a.h5dir, "**", "*.h5"), recursive=True))
print(len(files), "files")
NY, NZ = 218, a.nz
cb = ((-1.0) ** (np.arange(NY)[:, None] + np.arange(NZ)[None, :])).astype(np.float32)
with h5py.File(files[0], "r") as f:
    C = f["kspace"].shape[-1] // 2
N = len(files) * a.n_slices
K = np.lib.format.open_memmap(os.path.join(a.out, "kspace.npy"), "w+", np.complex64, (N, C, NY, NZ))
T = np.lib.format.open_memmap(os.path.join(a.out, "tissue.npy"), "w+", bool, (N, NY, NZ))
rows, n = [], 0
for vi, fn in enumerate(files):
    with h5py.File(fn, "r") as f:
        d = f["kspace"][()]
    if d.shape[1] != NY or d.shape[-1] != 2 * C:
        print("skip", fn, d.shape); continue
    k = d[..., ::2] + 1j * d[..., 1::2]  # (x, ky, kz, C)
    nz0 = k.shape[2]
    if nz0 != NZ:  # centred crop/pad of kz to NZ, keeping the centre at NZ//2
        c = nz0 // 2
        lo = c - NZ // 2
        if lo >= 0 and lo + NZ <= nz0:
            k = k[:, :, lo:lo + NZ]
        else:
            print("skip kz", fn, nz0); continue
    k = np.moveaxis(k, -1, 1).astype(np.complex64) * cb[None, None]  # (x, C, ky, kz)
    # locate the vertex: first x (from top) with substantial head area
    # head present where >5% of pixels exceed 20% of the volume's 99th-percentile RSS (absolute,
    # so pure-noise air slices above the vertex are not mistaken for head; Otsu alone fails there)
    coarse = np.stack([rss(ifft2c_np(k[i])) for i in range(0, k.shape[0], 2)])
    p99 = np.percentile(coarse, 99)
    frac_bright = (coarse > 0.2 * p99).mean(axis=(1, 2))
    top = int(np.argmax(frac_bright > 0.05)) * 2
    xs = top + int(a.start_mm) + a.step * np.arange(a.n_slices)
    xs = xs[xs < k.shape[0]]
    imgs = np.stack([rss(ifft2c_np(k[i])) for i in xs])
    scale = np.percentile(imgs, 99)
    nstd = float(np.median([estimate_noise_std(k[i] / scale) for i in xs[::5]]))
    sub = os.path.basename(fn)[:-3]
    for i, x in enumerate(xs):
        head = tissue_mask_from_rss(imgs[i] / scale, min_thr=0.15)
        brain = binary_erosion(head, iterations=int(a.brain_erode_mm))
        if brain.mean() < 0.03:
            continue
        K[n] = k[x] / scale; T[n] = brain
        rows.append(dict(subject=sub, volume=vi, slice=int(x), sequence="T1GRE3D", B0=3.0, TE=0.00285,
                         pixel_y=1.0, pixel_x=1.0, slice_mm=1.0, b0_y=0.0, b0_x=0.0, b0_z=1.0, is_gre=1,
                         noise_std=nstd, scale=float(scale), kz_orig=nz0, mm_below_vertex=int(x - top)))
        n += 1
    print(vi, sub, "top", top, "kept", n, flush=True)
del K, T
for name, dt in [("kspace.npy", np.complex64), ("tissue.npy", bool)]:
    arr = np.load(os.path.join(a.out, name), mmap_mode="r")
    out = np.lib.format.open_memmap(os.path.join(a.out, name + ".tmp"), "w+", dt, (n,) + arr.shape[1:])
    for i in range(0, n, 256):
        out[i:i + 256] = arr[i:min(n, i + 256)]
    del out, arr
    os.replace(os.path.join(a.out, name + ".tmp"), os.path.join(a.out, name))
pd.DataFrame(rows).to_csv(os.path.join(a.out, "meta.csv"), index=False)
print("wrote", n, "slices", (C, NY, NZ))
