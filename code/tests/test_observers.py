import numpy as np, sigpy.mri as mr, sigpy as sp
from kspacebench.fft import fft2c_np, ifft2c_np, rss
from kspacebench.lesions import LesionParams, insert_lesion
from kspacebench.coils import lowres_sens, sense_combine
from kspacebench.masks import make_mask
from kspacebench.observers import *

rng = np.random.default_rng(1)
N, C = 128, 8
obj = (sp.shepp_logan((N, N)) * np.exp(1j * 0.4)).astype(np.complex64)
S = mr.birdcage_maps((C, N, N)).astype(np.complex64)
k0 = fft2c_np(S * obj[None]); sig = 0.004 * np.abs(k0).max()
sens = lowres_sens(k0)  # noise-free maps for the test
cy, cx, R = 88, 64, 2.5   # bright region of the phantom
print("obj at lesion:", abs(obj[cy, cx]).round(2))
kw = dict(pixel_mm=(1, 1), b0_dir=(0, 0, 1), B0=3.0, TE=0.02)
L = {"mass": LesionParams("mass", cy, cx, 0, R, contrast=0.15),
     "bleed": LesionParams("susceptibility", cy, cx, 0, R, dchi_ppm=+0.5, signal_loss=0.3),
     "calc": LesionParams("susceptibility", cy, cx, 0, R, dchi_ppm=-0.5, signal_loss=0.3)}
kL = {n: insert_lesion(k0, p, clean_coil_imgs=S * obj[None], **kw) for n, p in L.items()}
cov = np.eye(C) * 2 * sig ** 2
print("\nIdeal SKE d' in k-space (noise-free signal difference):")
for R_ in (1, 4, 8, 16):
    m = make_mask(N, R_, "equispaced", np.random.default_rng(0))
    print(f" R={R_:2d}  mass {ideal_dprime_kspace(kL['mass']-k0, cov, m):6.2f}  bleed-vs-none "
          f"{ideal_dprime_kspace(kL['bleed']-k0, cov, m):6.2f}  bleed-vs-calc {ideal_dprime_kspace(kL['bleed']-kL['calc'], cov, m):6.2f}")

def sample(k_clean, n):
    out = {"mag": [], "cplx": [], "mc": []}
    sl = (slice(cy-8, cy+8), slice(cx-8, cx+8))
    for _ in range(n):
        kn = k_clean + sig * (rng.standard_normal(k_clean.shape) + 1j * rng.standard_normal(k_clean.shape))
        im = ifft2c_np(kn)
        out["mag"].append(rss(im)[sl][None])
        c = sense_combine(im, sens)[sl]; out["cplx"].append(np.stack([c.real, c.imag]))
        out["mc"].append(np.concatenate([im[:, sl[0], sl[1]].real, im[:, sl[0], sl[1]].imag]))
    return {k: np.array(v) for k, v in out.items()}

ch = laguerre_gauss_channels(16, 6, 4.0)
print("\nCHO d' (AUC) from 400 noise realisations per class:")
for task, (a, b) in {"mass-vs-none": ("mass", None), "bleed-vs-none": ("bleed", None), "bleed-vs-calc": ("bleed", "calc")}.items():
    A = sample(kL[a], 400); B = sample(k0 if b is None else kL[b], 400)
    res = {r: cho_dprime(channelize(A[r], ch), channelize(B[r], ch)) for r in A}
    print(f" {task:14s} " + "  ".join(f"{r}: {d:5.2f} ({auc_from_dprime(d):.3f})" for r, d in res.items()))
