"""Theory arm: channelized Hotelling observer (CHO) detectability per representation on REAL data.

For each (store, task, scenario) it draws N signal-present and N signal-absent samples. Each
sample is a random test-split slice with a random lesion location, which is known to the
observer (location-known-exactly, background random). It extracts a size x size ROI centred on
the lesion and computes CHO d' with Laguerre-Gauss channels for each representation:

  mag   : RSS magnitude of zero-filled data
  cplx  : coil-combined complex (re, im), demodulated by its own low-pass phase
  mc    : multi-coil complex (re, im per coil), each coil demodulated by its own low-pass phase

Phase demodulation (as in SWI phase high-pass filtering) removes the random background phase,
which would otherwise cancel the mean signal difference for a linear observer. It is a fixed
operation that a network can also learn.

Tasks:
- mass / susceptibility: present = lesion, absent = none.
- bleed_vs_calc: present = +dchi, absent = -dchi, same location and magnitude parameters.

Output: CSV rows with store, task, accel, noise, rep, dprime, auc, n.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter
from kspacebench.data import SliceStore, load_split, _seed
from kspacebench.lesions import sample_lesion, insert_lesion
from kspacebench.degrade import add_noise
from kspacebench.masks import make_mask
from kspacebench.coils import lowres_sens, sense_combine
from kspacebench.fft import ifft2c_np
from kspacebench.observers import laguerre_gauss_channels, channelize, cho_dprime, auc_from_dprime

G = {}


def demod(z, sigma=4.0):
    lp = gaussian_filter(z.real, sigma) + 1j * gaussian_filter(z.imag, sigma)
    return z * np.exp(-1j * np.angle(lp))


def one(args):
    i, task, accel, noise, size = args
    s, idx, tj = G["store"], G["idx"], G["task_json"]
    rng = _seed(99, i, int(accel * 10), int(noise * 10))
    j = int(rng.choice(idx)); m = s.meta.iloc[j]
    k = np.array(s.kspace[j]); tissue = np.array(s.tissue[j]); px = (float(m.pixel_y), float(m.pixel_x))
    phys = dict(pixel_mm=px, b0_dir=(float(m.b0_y), float(m.b0_x), float(m.b0_z)), B0=float(m.B0), TE=float(m.TE),
                slice_mm=float(m.get("slice_mm", 1.0)))
    kind = "mass" if task == "mass" else "susceptibility"
    kw = {k_: tuple(v) for k_, v in tj.items()}
    # sign known (+1: hyperintense mass; paramagnetic for susceptibility). A linear observer cannot
    # detect a random-sign signal (the class means cancel), which made mass d' = 0 in round 1.
    p = sample_lesion(kind, tissue, px, rng, sign=+1, **kw)
    if p is None:
        return None
    if task == "bleed_vs_calc":
        q = type(p)(**{**p.to_dict(), "dchi_ppm": -abs(p.dchi_ppm)}); k1, k0 = insert_lesion(k, p, **phys), insert_lesion(k, q, **phys)
    else:
        k1, k0 = insert_lesion(k, p, **phys), k
    # independent noise / mask realisations per class (the class-conditional distributions differ only by the signal)
    out = {}
    lm = make_mask(k.shape[1], accel, "random", rng)
    for lab, kk in ((1, k1), (0, k0)):
        if noise > 0:
            kk = add_noise(kk, noise, rng, base_std=float(m.noise_std))
        km = kk * lm[None, :, None]
        im = ifft2c_np(km)
        cy, cx = int(round(p.cy)), int(round(p.cx)); h = size // 2
        if cy - h < 0 or cx - h < 0 or cy + h > im.shape[1] or cx + h > im.shape[2]:
            return None
        sl = (slice(cy - h, cy + h), slice(cx - h, cx + h))
        mag = np.sqrt((np.abs(im) ** 2).sum(0))[sl][None]
        c = demod(sense_combine(im, lowres_sens(km)))[sl]
        mc = np.stack([demod(im[q_]) for q_ in range(im.shape[0])])[:, sl[0], sl[1]]
        out[lab] = dict(mag=mag, cplx=np.stack([c.real, c.imag]), mc=np.concatenate([mc.real, mc.imag]))
    return out


def init(store, idx, tj):
    G["store"] = SliceStore(store); G["idx"] = idx; G["task_json"] = tj


ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--task", required=True); ap.add_argument("--task_json", required=True)
ap.add_argument("--accels", default="1,4,8,16"); ap.add_argument("--noises", default="0,2")
ap.add_argument("--n", type=int, default=1500); ap.add_argument("--size", type=int, default=32)
ap.add_argument("--procs", type=int, default=32); ap.add_argument("--out", required=True)
a = ap.parse_args()
idx = load_split(a.split)["test"]["indices"]; tj = json.loads(a.task_json)
ch = laguerre_gauss_channels(a.size, 6, a.size / 6)
rows = []
with Pool(a.procs, initializer=init, initargs=(a.store, idx, tj)) as pool:
    for accel in map(float, a.accels.split(",")):
        for noise in map(float, a.noises.split(",")):
            res = [r for r in pool.map(one, [(i, a.task, accel, noise, a.size) for i in range(a.n)], chunksize=8) if r]
            for rep in ("mag", "cplx", "mc"):
                f1 = channelize(np.array([r[1][rep] for r in res]), ch); f0 = channelize(np.array([r[0][rep] for r in res]), ch)
                # 2-fold cross-validated Hotelling (train template on half, test on other half) to avoid optimism
                h_ = len(f1) // 2
                dm = f1[:h_].mean(0) - f0[:h_].mean(0)
                K = 0.5 * (np.cov(f1[:h_], rowvar=False) + np.cov(f0[:h_], rowvar=False)); K += 1e-6 * np.trace(K) / len(dm) * np.eye(len(dm))
                w = np.linalg.solve(K, dm); t1, t0 = f1[h_:] @ w, f0[h_:] @ w
                d_cv = (t1.mean() - t0.mean()) / np.sqrt(0.5 * (t1.var() + t0.var()))
                rows.append(dict(store=os.path.basename(a.store), task=a.task, accel=accel, noise=noise, rep=rep,
                                 dprime_cv=float(d_cv), auc_cv=auc_from_dprime(float(d_cv)),
                                 dprime_resub=cho_dprime(f1, f0), n=len(res)))
                print(json.dumps(rows[-1]), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
pd.DataFrame(rows).to_csv(a.out, index=False)
