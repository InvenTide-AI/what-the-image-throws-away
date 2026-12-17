"""Build slice stores from M4Raw (0.3 T, 4-ch, fastMRI-style HDF5).

Facts verified on the data (2026-11-04):
- kspace (18 slices, 4 coils, 256, 256). The header's DimOrder says PE is axis 2, but the zero
  padding is on the LAST axis (about 196 contiguous acquired lines, e.g. 30..224). Axis 3 is
  the phase-encode direction (left-right); axis 2 is the readout (anterior-posterior, top to
  bottom).
- We transpose to (coil, PE, RO), so masks act on axis -2, and crop PE to the acquired lines.
- Pixel size: FOV 240 mm / n_PE along PE, 240/256 along RO. Slice thickness 5 mm.
- B0: the OPER-0.3 is an open permanent magnet with a vertical field, so B0 is
  anterior-posterior. The PE axis is auto-detected (GRE has PE = AP on axis 2). Stored image
  axes are (PE, RO): b0 = (0, 1, 0) if PE = LR, else (1, 0, 0).
  This is an ASSUMPTION from the system type. It only matters for GRE susceptibility tasks.

Usage: prep_m4raw.py OUT_DIR CONTRAST [--avg] H5_DIR [H5_DIR ...]
  CONTRAST in {T1, T2, FLAIR, GRE}. --avg writes the complex average of all repetitions per
  subject (higher-SNR store) instead of one entry per repetition.
"""
import argparse, glob, os, re
import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from kspacebench.fft import ifft2c_np, rss
from kspacebench.lesions import tissue_mask_from_rss
from kspacebench.degrade import estimate_noise_std

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("contrast"); ap.add_argument("dirs", nargs="+")
ap.add_argument("--avg", action="store_true"); ap.add_argument("--min_tissue", type=float, default=0.15)
ap.add_argument("--n_pe", type=int, default=192, help="fixed PE size after crop (centred)")
ap.add_argument("--brain_erode_mm", type=float, default=12.0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def hdr_val(h, tag):
    m = re.search(rf"<(?:\w+:)?{tag}>(.*?)</(?:\w+:)?{tag}>", h, re.S)
    return m.group(1).strip() if m else None


files = []
for d in a.dirs:
    for fn in sorted(glob.glob(os.path.join(d, "*.h5"))):
        b = os.path.basename(fn)[:-3]
        m = re.match(r"(\d+)_([A-Z0-9]+?)(\d{2})$", b)
        if not m:
            continue
        sub, con, rep = m.group(1), m.group(2), int(m.group(3))
        if con == a.contrast or (a.contrast == "GRE" and "GRE" in con):
            files.append((sub, con, rep, fn, os.path.basename(os.path.normpath(d))))
print(len(files), "files for", a.contrast)


def load(fn):
    with h5py.File(fn, "r") as f:
        k = f["kspace"][()]  # (S, C, RO, PE)
        h = f["ismrmrd_header"][()]
        h = h.decode() if isinstance(h, bytes) else str(h)
    # Detect the phase-encode axis = the one with zero-padded (never acquired) lines.
    # T1/T2/FLAIR: PE on the last axis (LR). GRE (v1.5): PE on axis 2 (AP). Verified 2026-11-04.
    nz = np.abs(k) > 0
    acq2, acq3 = nz.any(axis=(0, 1, 3)).sum(), nz.any(axis=(0, 1, 2)).sum()
    transposed = bool(acq3 < acq2)
    if transposed:
        k = np.ascontiguousarray(np.transpose(k, (0, 1, 3, 2)))  # (S, C, PE, RO)
    c0 = k.shape[2] // 2 - a.n_pe // 2  # centred fixed PE crop (inside the acquired range)
    k = k[:, :, c0:c0 + a.n_pe, :]
    return k, h, transposed


groups = {}
for sub, con, rep, fn, src in files:
    groups.setdefault((sub, con), []).append((rep, fn, src))
entries = []  # (subject, contrast, rep_label, [files], src)
for (sub, con), lst in sorted(groups.items()):
    lst = sorted(lst)
    if a.avg:
        entries.append((sub, con, "avg%d" % len(lst), [x[1] for x in lst], lst[0][2]))
    else:
        entries += [(sub, con, "rep%d" % r, [fn], src) for r, fn, src in lst]

# first pass: count slices to preallocate
probe_k, probe_h, _ = load(entries[0][3][0])
S, C, NY, NX = probe_k.shape
K = np.lib.format.open_memmap(os.path.join(a.out, "kspace.npy"), "w+", np.complex64, (len(entries) * S, C, NY, NX))
T = np.lib.format.open_memmap(os.path.join(a.out, "tissue.npy"), "w+", bool, (len(entries) * S, NY, NX))
rows, n = [], 0
for vi, (sub, con, rlab, fns, src) in enumerate(entries):
    ks = []
    for fn in fns:
        k, h, transposed = load(fn)
        if k.shape != (S, C, NY, NX):
            print("skip shape", fn, k.shape); ks = []; break
        ks.append(k)
    if not ks:
        continue
    k = np.mean(ks, 0) if len(ks) > 1 else ks[0]  # complex average across repetitions
    img = rss(ifft2c_np(k))
    scale = np.percentile(img, 99)
    k = (k / scale).astype(np.complex64); img = img / scale
    fov_pe, fov_ro = 240.0, float(hdr_val(h, "x") or 240.0)
    py, px = 240.0 / NY, 240.0 / NX  # k-space spacing unchanged by the crop: FOV stays 240 mm
    TE = float(hdr_val(h, "TE") or 0) / 1000.0
    seq = hdr_val(h, "sequence_type") or ""
    is_gre = int(("GRE" in con) or ("Gradient" in seq) or ("GR" in seq.upper() and "SPIN" not in seq.upper()))
    nstd = np.median([estimate_noise_std(k[s]) for s in range(0, S, 3)])
    for s in range(S):
        head = tissue_mask_from_rss(img[s])
        if head.mean() < a.min_tissue:
            continue
        brain = binary_erosion(head, iterations=max(1, int(round(a.brain_erode_mm / min(py, px)))))
        if brain.mean() < 0.05:
            continue
        K[n] = k[s]; T[n] = brain
        rows.append(dict(subject=sub, volume=vi, slice=s, sequence=con, rep=rlab, n_avg=len(fns), source=src,
                         B0=0.3, TE=TE, pixel_y=py, pixel_x=px, slice_mm=5.0, b0_y=0.0 if transposed else 1.0, b0_x=1.0 if transposed else 0.0, b0_z=0.0, pe_axis='LR' if transposed else 'AP', is_gre=is_gre,
                         noise_std=float(nstd), seq_type=seq, scale=float(scale)))
        n += 1
    if vi % 50 == 0:
        print(vi, len(entries), n, flush=True)
del K, T
# truncate memmaps to n rows
for name, dt in [("kspace.npy", np.complex64), ("tissue.npy", bool)]:
    arr = np.load(os.path.join(a.out, name), mmap_mode="r")
    out = np.lib.format.open_memmap(os.path.join(a.out, name + ".tmp"), "w+", dt, (n,) + arr.shape[1:])
    for i in range(0, n, 512):
        out[i:i + 512] = arr[i:min(n, i + 512)]
    del out, arr
    os.replace(os.path.join(a.out, name + ".tmp"), os.path.join(a.out, name))
pd.DataFrame(rows).to_csv(os.path.join(a.out, "meta.csv"), index=False)
print("wrote", n, "slices", (C, NY, NX), "to", a.out)
