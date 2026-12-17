"""Toy slice store from perturbed Shepp-Logan phantoms (pipeline testing only)."""
import sys, os, numpy as np, pandas as pd, sigpy as sp, sigpy.mri as mr
from scipy.ndimage import rotate
from kspacebench.fft import fft2c_np, ifft2c_np, rss
from kspacebench.lesions import tissue_mask_from_rss
from kspacebench.degrade import estimate_noise_std
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0); N, C, n_sub, n_sl = 96, 4, 12, 6
S = mr.birdcage_maps((C, N, N)).astype(np.complex64)
K = np.lib.format.open_memmap(f"{out}/kspace.npy", "w+", np.complex64, (n_sub * n_sl, C, N, N))
T = np.lib.format.open_memmap(f"{out}/tissue.npy", "w+", bool, (n_sub * n_sl, N, N)); rows = []
for s in range(n_sub):
    for z in range(n_sl):
        o = rotate(sp.shepp_logan((N, N)).real, rng.uniform(-10, 10), reshape=False) * np.exp(1j * rng.uniform(0, 1))
        k = fft2c_np(S * o[None]); k += 0.003 * np.abs(k).max() * (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape))
        sc = np.percentile(rss(ifft2c_np(k)), 99); k = k / sc
        i = s * n_sl + z; K[i] = k; T[i] = tissue_mask_from_rss(rss(ifft2c_np(k)))
        rows.append(dict(subject=f"S{s:02d}", volume=s, slice=z, sequence="GRE", B0=3.0, TE=0.01, pixel_y=1.0, pixel_x=1.0,
                         b0_y=0, b0_x=0, b0_z=1, is_gre=1, noise_std=estimate_noise_std(k)))
pd.DataFrame(rows).to_csv(f"{out}/meta.csv", index=False); K.flush(); T.flush(); print("ok", K.shape)
