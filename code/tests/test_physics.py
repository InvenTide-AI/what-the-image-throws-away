"""Sanity checks of the lesion physics on a numerical phantom with realistic noise."""
import numpy as np, sigpy.mri as mr, sigpy as sp
from kspacebench.fft import fft2c_np, ifft2c_np, rss
from kspacebench.lesions import LesionParams, insert_lesion, modulation, tissue_mask_from_rss
from kspacebench.coils import lowres_sens, sense_combine
from kspacebench.masks import make_mask
from kspacebench.degrade import add_noise, estimate_noise_std, rigid_motion

rng = np.random.default_rng(0)
N, C = 192, 8
obj = sp.shepp_logan((N, N)).astype(np.complex64) * np.exp(1j * 0.3)  # smooth background phase
S = mr.birdcage_maps((C, N, N)).astype(np.complex64)
k = fft2c_np(S * obj[None]); sig = 0.002 * np.abs(k).max()
k = k + sig * (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape))
print("noise est / true:", estimate_noise_std(k) / sig)

sens = lowres_sens(k)
img = rss(ifft2c_np(k)); mask = tissue_mask_from_rss(img)
print("mask frac:", mask.mean().round(3))

kw = dict(pixel_mm=(1.0, 1.0), b0_dir=(0, 0, 1), B0=3.0, TE=0.02)
pp = LesionParams("susceptibility", 96, 110, 0.0, 2.0, dchi_ppm=+0.8, signal_loss=0.4)
pn = LesionParams("susceptibility", 96, 110, 0.0, 2.0, dchi_ppm=-0.8, signal_loss=0.4)
fp, fn = modulation(pp, (N, N), **kw), modulation(pn, (N, N), **kw)
print("|f+| == |f-| :", np.allclose(np.abs(fp), np.abs(fn)), " max|phase|:", np.abs(np.angle(fp)).max().round(3))
kp, kn = insert_lesion(k, pp, **kw), insert_lesion(k, pn, **kw)
ip, in_ = ifft2c_np(kp), ifft2c_np(kn)
roi = (slice(86, 106), slice(100, 120))
d_mag = np.abs(rss(ip) - rss(in_))[roi].mean() / rss(ip)[roi].mean()
cp, cn = sense_combine(ip, sens), sense_combine(in_, sens)
d_ph = np.abs(np.angle(cp * np.conj(cn)))[roi].mean()
print(f"RSS magnitude diff (+ vs -): {d_mag:.4f}   phase diff: {d_ph:.3f} rad")
outside = np.ones((N, N), bool); outside[60:132, 74:146] = False
print("k-space change outside-lesion image region (rel):",
      (np.abs(ifft2c_np(kp - k))[:, outside].max() / np.abs(ifft2c_np(kp - k)).max()).round(4))
pm = LesionParams("mass", 129, 92, 0.0, 4.0, contrast=0.2)
km = insert_lesion(k, pm, **kw)
print("mass contrast measured:", (rss(ifft2c_np(km))[129, 92] / img[129, 92] - 1).round(3))
for R in (4, 8):
    m = make_mask(N, R, "random", rng); print(f"R={R}: sampled frac {m.mean():.3f}")
kn2 = add_noise(k, 2.0, rng); print("noise x after add(2.0):", (estimate_noise_std(kn2) / sig).round(2), "expect", np.sqrt(5).round(2))
km2 = rigid_motion(k, rng); print("motion rel. change:", (np.linalg.norm(km2 - k) / np.linalg.norm(k)).round(3))
