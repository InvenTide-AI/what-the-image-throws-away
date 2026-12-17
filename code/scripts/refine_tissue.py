"""Restrict lesion-placement masks to parenchyma with adequate signal (in place).

tissue := tissue AND (Gaussian-smoothed RSS > thr), with thr on the volume-normalised scale
(volume p99 = 1). This removes CSF, sinuses and signal voids, where an inserted lesion would be
undetectable label noise (QC 2026-11-04, skull-base slices). The original mask is kept as
tissue_head.npy.

Usage: refine_tissue.py STORE_DIR [--thr 0.3]
"""
import argparse, os, shutil
import numpy as np
from scipy.ndimage import gaussian_filter
from kspacebench.fft import ifft2c_np, rss

ap = argparse.ArgumentParser(); ap.add_argument("store"); ap.add_argument("--thr", type=float, default=0.3)
a = ap.parse_args()
t_path = os.path.join(a.store, "tissue.npy"); h_path = os.path.join(a.store, "tissue_head.npy")
if not os.path.exists(h_path):
    shutil.copy(t_path, h_path)
K = np.load(os.path.join(a.store, "kspace.npy"), mmap_mode="r")
H = np.load(h_path, mmap_mode="r")
T = np.lib.format.open_memmap(t_path, "r+")
before = after = 0
for i in range(K.shape[0]):
    sm = gaussian_filter(rss(ifft2c_np(np.array(K[i]))), 1.5)
    m = np.array(H[i]) & (sm > a.thr)
    before += H[i].sum(); after += m.sum(); T[i] = m
T.flush()
print(f"{a.store}: mask pixels kept {after / max(before, 1):.2%}; slices with empty mask: "
      f"{int((T.reshape(T.shape[0], -1).sum(1) == 0).sum())}")
