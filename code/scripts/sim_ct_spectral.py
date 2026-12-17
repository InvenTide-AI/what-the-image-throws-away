"""Cross-modality case study 1: photon-counting (spectral) CT, iodine vs calcium at matched HU.

The CT analogue of the MRI bleed-vs-calcification task. A conventional CT image collapses the
energy dimension into a single attenuation number (HU). Two materials with the same HU on that
image (an iodine-enhancing focus and a small calcification) differ in how their attenuation
changes with photon energy; iodine has a K-edge at 33.2 keV. That energy dependence is measured
by a photon-counting detector's energy bins and then thrown away when the bins are summed into one
image.

Simulation (2D, parallel beam, polychromatic, NIST XCOM attenuation):
  - phantom: 160 x 160 px at 1.2 mm. Water-equivalent body ellipse with lumpy density
    variation, a vertebra (cortical bone), an iodinated aorta and small iodinated vessels, all
    randomised per sample;
  - lesion: disc of radius 3-6 mm, either iodine or cortical-bone mineral. The concentration is
    chosen so the lesion's conventional HU contrast is the same draw (U[40, 120] HU) for both
    classes, using HU-per-concentration slopes calibrated on noise-free conventional reconstructions;
  - spectrum: 120 kVp Kramers spectrum with 6 mm Al filtration, N0 photons per ray;
  - energy-integrating detector (EID): energy-weighted signal with compound-Poisson (Gaussian)
    noise; water beam-hardening correction; FBP; integer HU (what DICOM stores);
  - photon-counting detector (PCD): ideal, with bins [20,35), [35,50), [50,65), [65,120] keV and
    Poisson counts. Per-bin water correction and FBP. (A total-count PCD image is not HU-matched
    by the EID calibration, so it is not reported.)
  - observers: 2-fold cross-validated channelized Hotelling (Laguerre-Gauss) on a 24 x 24 px ROI
    at the known lesion location, per representation. Also the SKE/BKE ideal observer in the raw
    projection domain (Poisson, small-signal):
        d'^2 = sum_rays sum_bins (lambda_I - lambda_Ca)^2 / lambda
    and the same for EID raw data, with variance equal to the compound-Poisson variance.

Pairs share background, location, radius and target HU, and differ only in lesion material, with
independent noise. Output: CSV with dose, rep, d'(CV), AUC.

Usage: sim_ct_spectral.py --n 2000 --procs 32 --out results/xmod/ct_spectral.csv
"""
import argparse, json, os
import numpy as np
import pandas as pd
from multiprocessing import Pool
from skimage.transform import radon, iradon
from scipy.stats import norm
from scipy.ndimage import gaussian_filter
import sys
ROOT = os.environ.get("KSPACE_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "code"))
from kspacebench.observers import laguerre_gauss_channels, channelize

N, PX = 160, 0.12              # pixels, pixel size in cm
THETA = np.linspace(0., 180., 180, endpoint=False)
E = np.arange(20, 121, 1.0)    # keV
BINS = [(20, 35), (35, 50), (50, 65), (65, 121)]
ROI = 24

# ---------------------------------------------------------------- attenuation (NIST XCOM)
X = json.load(open(os.path.join(ROOT, "data/nist_xcom/xcom_10_200keV.json")))


def mu_rho(name, e):
    t = np.array(X[name]); te, tm = t[:, 0], t[:, 1]
    out = np.empty_like(e)
    if name == "z53":  # split at the K edge (33.1694 keV) and interpolate each side log-log
        k = np.flatnonzero(np.isclose(te, 33.1694))
        lo, hi = slice(0, k[0] + 1), slice(k[1], None)
        for sl, m in ((lo, e < 33.1694), (hi, e >= 33.1694)):
            out[m] = np.exp(np.interp(np.log(e[m]), np.log(te[sl]), np.log(tm[sl])))
        return out
    return np.exp(np.interp(np.log(e), np.log(te), np.log(tm)))


MU_W, MU_B, MU_I, MU_AL = mu_rho("water", E), mu_rho("bone", E), mu_rho("z53", E), mu_rho("z13", E)
RHO_BONE = 1.92
# spectrum: Kramers photon-number spectrum, 6 mm Al
SPEC = np.clip(120 - E, 0, None) / E * np.exp(-MU_AL * 2.699 * 0.6)
SPEC /= SPEC.sum()
E_EFF = 70.0
MU_W_EFF = float(np.interp(E_EFF, E, MU_W))


# ---------------------------------------------------------------- forward model
def detect(Lw, Lb, Li, n0):
    """Expected EID signal / variance and PCD bin counts for line integrals (any shape)."""
    tau = (MU_W[:, None] * Lw.ravel()[None] + MU_B[:, None] * Lb.ravel()[None] * RHO_BONE
           + MU_I[:, None] * Li.ravel()[None])                  # (nE, nrays)
    ph = n0 * SPEC[:, None] * np.exp(-tau)                      # photons per energy
    eid = (ph * E[:, None]).sum(0); eid_var = (ph * E[:, None] ** 2).sum(0)
    pcd = np.stack([ph[(E >= a) & (E < b)].sum(0) for a, b in BINS])
    sh = Lw.shape
    return eid.reshape(sh), eid_var.reshape(sh), pcd.reshape((len(BINS),) + sh)


def _air(n0):
    z = np.zeros(1)
    return detect(z, z, z, n0)


# water beam-hardening correction tables: measured log-attenuation -> water length -> mono mu_w,eff
_T = np.linspace(0, 40, 2001)


def _wcorr_tables():
    e, _, p = detect(_T, 0 * _T, 0 * _T, 1.0)
    ea, _, pa = detect(np.zeros(1), np.zeros(1), np.zeros(1), 1.0)
    return -np.log(e / ea[0]), [-np.log(p[b] / pa[b, 0]) for b in range(len(BINS))]


WC_EID, WC_PCD = _wcorr_tables()


def to_hu_image(logsino, table):
    """water-corrected FBP; returns HU image."""
    t = np.interp(logsino, table, _T)          # equivalent water length (cm)
    mu = iradon(t * MU_W_EFF / PX, theta=THETA, filter_name="shepp-logan", output_size=N, circle=True)
    return 1000 * (mu - MU_W_EFF) / MU_W_EFF


# ---------------------------------------------------------------- phantom
yy, xx = (np.mgrid[:N, :N] - (N - 1) / 2) * PX * 10  # mm


def disc(cy, cx, r):
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2).astype(float)


def phantom(rng):
    a, b = rng.uniform(78, 88), rng.uniform(58, 68)
    body = ((yy / b) ** 2 + (xx / a) ** 2 <= 1).astype(float)
    lumps = np.zeros((N, N))
    for _ in range(40):
        lumps += rng.normal(0, 0.03) * np.exp(-((yy - rng.uniform(-b, b)) ** 2 + (xx - rng.uniform(-a, a)) ** 2)
                                              / (2 * rng.uniform(3, 9) ** 2))
    rho_w = body * (1.0 + lumps)
    vy, vx = rng.uniform(0.45, 0.6) * b, rng.uniform(-8, 8)
    bone = disc(vy, vx, rng.uniform(11, 14)) - 0.6 * disc(vy, vx, rng.uniform(6, 8))  # cortical shell + marrow
    ay, ax = rng.uniform(0.1, 0.3) * b, rng.uniform(-15, 5)
    iod = disc(ay, ax, rng.uniform(9, 12)) * rng.uniform(4, 10) / 1000         # g/cm^3 (4-10 mg/mL)
    for _ in range(rng.integers(4, 9)):
        iod += disc(rng.uniform(-0.8, 0.8) * b, rng.uniform(-0.8, 0.8) * a, rng.uniform(1.5, 3)) \
               * rng.uniform(1, 6) / 1000
    occupied = (bone > 0) | (iod > 0) | ((yy / (b - 12)) ** 2 + (xx / (a - 12)) ** 2 > 1)
    return rho_w, bone * body, iod * body, occupied


def place_lesion(rng, occupied, r):
    from scipy.ndimage import distance_transform_edt
    free = distance_transform_edt(~occupied) * PX * 10 > r + 4
    h = ROI // 2 + 1
    free[:h], free[-h:], free[:, :h], free[:, -h:] = False, False, False, False
    ys, xs = np.nonzero(free)
    i = rng.integers(len(ys))
    return ys[i], xs[i]


# ---------------------------------------------------------------- calibration of HU slopes
def calibrate():
    """HU per (g/cm^3) for iodine and bone-mineral on the noise-free EID image (10 mm disc, centre)."""
    rng = np.random.default_rng(0)
    rho_w = ((yy / 63) ** 2 + (xx / 83) ** 2 <= 1).astype(float); z = np.zeros((N, N))
    les = disc(0, 0, 10)
    rad = lambda m: radon(m, THETA, circle=True) * PX
    Lw = rad(rho_w); n0 = 1e5; air = _air(n0)
    base = to_hu_image(-np.log(detect(Lw, 0 * Lw, 0 * Lw, n0)[0] / air[0][0]), WC_EID)
    out = {}
    for name, c in (("iodine", 0.010), ("bone", 0.10)):
        Ll = rad(les) * c
        e = detect(Lw, Ll / RHO_BONE if name == "bone" else 0 * Lw, Ll if name == "iodine" else 0 * Lw, n0)[0]
        img = to_hu_image(-np.log(e / air[0][0]), WC_EID)
        out[name] = float((img - base)[les > 0].mean() / c)
    return out


G = {}


def one(args):
    i, doses = args
    rng = np.random.default_rng([7, i])
    rho_w, bone, iod, occ = phantom(rng)
    r = rng.uniform(3, 6); cy, cx = place_lesion(rng, occ, r)
    les = disc(yy[cy, cx], xx[cy, cx], r)
    dhu = rng.uniform(*G["dhu"])
    c_i, c_b = dhu / G["slope"]["iodine"], dhu / G["slope"]["bone"]
    rad = lambda m: radon(m, THETA, circle=True) * PX
    Lw, Lb, Li, Ll = rad(rho_w), rad(bone), rad(iod), rad(les)
    sl = (slice(cy - ROI // 2, cy + ROI // 2), slice(cx - ROI // 2, cx + ROI // 2))
    res = {}
    for n0 in doses:
        air = _air(n0)
        cls = {1: detect(Lw, Lb, Li + c_i * Ll, n0), 0: detect(Lw, Lb + c_b * Ll / RHO_BONE, Li, n0)}
        # raw-domain SKE/BKE ideal observer (small signal, variance of the mean of both classes)
        e1, v1, p1 = cls[1]; e0, v0, p0 = cls[0]
        d2_eid = float(((e1 - e0) ** 2 / (0.5 * (v1 + v0))).sum())
        d2_pcd = float(((p1 - p0) ** 2 / (0.5 * (p1 + p0))).sum())
        d2_pcdsum = float(((p1.sum(0) - p0.sum(0)) ** 2 / (0.5 * (p1.sum(0) + p0.sum(0)))).sum())
        rois = {}
        for lab, (e, v, p) in cls.items():
            en = np.clip(e + rng.normal(size=e.shape) * np.sqrt(v), 1e-3, None)
            pn = np.clip(rng.poisson(p).astype(float), 0.5, None)
            hu_eid = np.round(to_hu_image(-np.log(en / air[0][0]), WC_EID))     # integer HU (DICOM)
            bins = np.stack([to_hu_image(-np.log(pn[b] / air[2][b, 0]), WC_PCD[b]) for b in range(len(BINS))])
            rois[lab] = {"EID-HU": hu_eid[sl][None], "PCD-bins": bins[:, sl[0], sl[1]]}
        res[n0] = dict(rois=rois, d2_eid=d2_eid, d2_pcd=d2_pcd, d2_pcdsum=d2_pcdsum)
    # noise-free conventional HU contrast check (matched by design)
    return res, dhu


def init(slope, dhu):
    G["slope"] = slope; G["dhu"] = dhu
    e, _, p = detect(_T, 0 * _T, 0 * _T, 1.0); _, _, pa = detect(np.zeros(1), np.zeros(1), np.zeros(1), 1.0)
    G["wc_pcdsum"] = -np.log(p.sum(0) / pa.sum(0)[0])


def cv_dprime(f1, f0):
    h = len(f1) // 2
    dm = f1[:h].mean(0) - f0[:h].mean(0)
    K = 0.5 * (np.cov(f1[:h], rowvar=False) + np.cov(f0[:h], rowvar=False)); K += 1e-6 * np.trace(K) / len(dm) * np.eye(len(dm))
    w = np.linalg.solve(K, dm); t1, t0 = f1[h:] @ w, f0[h:] @ w
    return float((t1.mean() - t0.mean()) / np.sqrt(0.5 * (t1.var() + t0.var())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--doses", default="1e4,3e4,1e5,3e5"); ap.add_argument("--dhu", default="40,120"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doses = [float(x) for x in a.doses.split(",")]
    slope = calibrate(); print("HU slopes (HU per g/cm^3):", slope, flush=True)
    ch = laguerre_gauss_channels(ROI, 6, ROI / 6)
    with Pool(a.procs, initializer=init, initargs=(slope, tuple(float(v) for v in a.dhu.split(",")))) as pool:
        res = pool.map(one, [(i, doses) for i in range(a.n)], chunksize=4)
    rows = []
    for n0 in doses:
        for rep in ("EID-HU", "PCD-bins"):
            f1 = channelize(np.array([r[n0]["rois"][1][rep] for r, _ in res]), ch)
            f0 = channelize(np.array([r[n0]["rois"][0][rep] for r, _ in res]), ch)
            d = cv_dprime(f1, f0)
            rows.append(dict(modality="CT", task="iodine_vs_calcium", dhu=a.dhu, dose_n0=n0, rep=rep, observer="CHO",
                             dprime=d, auc=float(norm.cdf(d / np.sqrt(2))), n=len(res)))
            # mean ROI-centre value per class (sanity: matched HU on the conventional image)
            if rep != "PCD-bins":
                m1 = np.mean([r[n0]["rois"][1][rep][0, ROI // 2 - 1:ROI // 2 + 1, ROI // 2 - 1:ROI // 2 + 1].mean() for r, _ in res])
                m0 = np.mean([r[n0]["rois"][0][rep][0, ROI // 2 - 1:ROI // 2 + 1, ROI // 2 - 1:ROI // 2 + 1].mean() for r, _ in res])
                rows[-1].update(centre_hu_iodine=float(m1), centre_hu_calcium=float(m0))
            print(json.dumps(rows[-1]), flush=True)
        for key, rep in (("d2_eid", "EID-raw"), ("d2_pcd", "PCD-bins-raw")):
            d = np.sqrt(np.array([r[n0][key] for r, _ in res]))
            # AUC of the SKE/BKE ideal observer, averaged over backgrounds
            rows.append(dict(modality="CT", task="iodine_vs_calcium", dhu=a.dhu, dose_n0=n0, rep=rep, observer="ideal_SKE_BKE",
                             dprime=float(np.median(d)), auc=float(np.mean(norm.cdf(d / np.sqrt(2)))), n=len(res)))
            print(json.dumps(rows[-1]), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    json.dump(slope, open(a.out.replace(".csv", "_slopes.json"), "w"))


if __name__ == "__main__":
    main()
