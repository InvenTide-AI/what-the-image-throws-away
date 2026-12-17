"""Cross-modality case study 2: ultrasound RF / IQ data versus B-mode images.

An ultrasound scanner records radio-frequency (RF) echoes. The clinical image is made by
demodulation to complex baseband (IQ), envelope detection (magnitude, which drops the phase),
log compression to 8 bits over a fixed dynamic range, and display processing (resampling to a
display grid and speckle-reduction filtering). This is the ultrasound counterpart of the MRI
ladder: raw k-space -> complex image -> magnitude -> DICOM.

Two tissue-characterisation tasks, each with matched mean echogenicity (equal expected
backscattered power), so that "brightness" alone carries no label information:
  A "size"    : Gaussian scatterers with effective radius a0 vs a1. Backscatter coefficient
                ~ f^4 exp(-0.827 (k a)^2), so the classes differ in the *frequency dependence*
                of backscatter (the basis of quantitative-ultrasound BSC estimation).
  B "density" : dense scatterers (fully developed speckle) vs sparse scatterers (rho per sample),
                same spectrum and power, so the classes differ in *echo amplitude statistics*
                (the basis of Nakagami / homodyned-K envelope statistics).

Each stationary patch is 256 axial samples (fs 40 MHz, so 19.25 um per sample, 4.9 mm) by 64
lines (0.15 mm pitch). Pulse: f0 5 MHz, 60% fractional bandwidth; Gaussian lateral PSF; per-patch
random gain (+/-3 dB); white electronic noise at a given SNR.

Representations:
  RF       (1 x 256 x 64)
  IQ       (2 x 64 x 64)  complex baseband, decimated x4
  ENV      (1 x 64 x 64)  |IQ|
  BMODE    (1 x 64 x 64)  20 log10, 60 dB dynamic range, 8-bit
  DISPLAY  (1 x 48 x 96)  B-mode resampled to a 0.1 mm display grid, 3x3 median + Gaussian
                          (sigma 1 px) speckle reduction, 8-bit

The same small CNN (global average pooling) is trained per representation with matched
budgets. Task A also has a near-ideal observer on RF: a Fourier-domain generalised likelihood
ratio with the gain profiled out (exact for the circulant Gaussian model used to simulate).

Usage: sim_us_rf.py --out results/xmod/us_rf.csv [--steps 3000 --seeds 0,1,2]
"""
import argparse, json, math, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FS, F0, BW, C = 40e6, 5e6, 0.6, 1540.0
NZ, NX, DEC = 256, 64, 4
SIG_F = F0 * BW / (2 * math.sqrt(2 * math.log(2)))
LAT_SIG_LINES = 0.25 / 0.15

fz = torch.fft.fftfreq(NZ, d=1 / FS)            # Hz, axial
fxl = torch.fft.fftfreq(NX)                     # cycles/line, lateral


def transfer(a_um: float) -> torch.Tensor:
    """|H(fz, fx)| for scatterer radius a (um): pulse x sqrt(BSC) x lateral PSF; unit energy."""
    f = fz.abs()
    pulse = torch.exp(-(f - F0) ** 2 / (2 * SIG_F ** 2))
    k = 2 * math.pi * f / C
    bsc = (f / F0) ** 4 * torch.exp(-0.827 * (k * a_um * 1e-6) ** 2)
    lat = torch.exp(-2 * (math.pi * fxl * LAT_SIG_LINES) ** 2)
    h = pulse[:, None] * bsc.sqrt()[:, None] * lat[None, :]
    return (h / h.pow(2).sum().sqrt() * math.sqrt(NZ * NX)).to(DEV)   # unit mean output power


def make_rf(n, label, task, cfg, g: torch.Generator):
    """RF patches (n, NZ, NX) for one class, with per-patch random gain and electronic noise."""
    if task == "size":
        h = cfg["H1"] if label else cfg["H0"]
        w = torch.randn(n, NZ, NX, generator=g, device=DEV)
    else:  # density
        h = cfg["H0"]
        w = torch.randn(n, NZ, NX, generator=g, device=DEV)
        if label:
            rho = cfg["rho"]
            w = w * (torch.rand(n, NZ, NX, generator=g, device=DEV) < rho) / math.sqrt(rho)
    rf = torch.fft.ifft2(torch.fft.fft2(w) * h).real
    gain = 10 ** (((torch.rand(n, 1, 1, generator=g, device=DEV) * 6) - 3) / 20)
    rf = rf * gain
    rf = rf + torch.randn(n, NZ, NX, generator=g, device=DEV) * 10 ** (-cfg["snr_db"] / 20)
    return rf


# analytic-signal / demodulation filters
_t = torch.arange(NZ, device=DEV) / FS
_hil = torch.zeros(NZ, device=DEV); _hil[0] = 1; _hil[1:NZ // 2] = 2; _hil[NZ // 2] = 1


def to_iq(rf):
    an = torch.fft.ifft(torch.fft.fft(rf, dim=1) * _hil[None, :, None], dim=1)   # analytic signal
    bb = an * torch.exp(-2j * math.pi * F0 * _t)[None, :, None]
    # low-pass by block averaging (x DEC) then decimate
    bb = bb.reshape(rf.shape[0], NZ // DEC, DEC, NX).mean(2)
    return bb


def bmode(env, ref=1.0, dr=60.0):
    db = 20 * torch.log10(env / ref + 1e-12)
    return torch.round(torch.clamp((db + dr) / dr, 0, 1) * 255)


def median3(x):
    p = F.pad(x[:, None], (1, 1, 1, 1), mode="reflect")
    return p.unfold(2, 3, 1).unfold(3, 3, 1).reshape(*x.shape, 9).median(-1).values


def gauss1(x):
    k = torch.tensor([0.27901, 0.44198, 0.27901], device=x.device)
    k2 = (k[:, None] * k[None, :])[None, None]
    return F.conv2d(F.pad(x[:, None], (1, 1, 1, 1), mode="reflect"), k2)[:, 0]


def represent(rf, rep):
    if rep == "RF":
        return rf[:, None] / 1.0
    iq = to_iq(rf)
    if rep == "IQ":
        return torch.stack([iq.real, iq.imag], 1)
    env = iq.abs()
    if rep == "ENV":
        return env[:, None]
    # fixed reference: 2x the expected envelope RMS (unit-power RF -> baseband RMS ~ 0.5 after x2 analytic / 2)
    ref = 12.0  # mean envelope sits ~20 dB below the top of the 60 dB display range (no saturation)
    if rep == "BMODE":
        return bmode(env, ref)[:, None] / 255.0
    if rep == "DISPLAY":
        # axial 77 um -> 100 um (64 -> 48 px, area), lateral 150 um -> 100 um (64 -> 96, linear)
        e = F.interpolate(env[:, None], size=(48, 96), mode="bilinear", align_corners=False, antialias=True)[:, 0]
        b = bmode(e, ref).float()
        b = torch.round(gauss1(median3(b)))
        return b[:, None] / 255.0
    raise ValueError(rep)


class Net(nn.Module):
    def __init__(self, in_ch, rep):
        super().__init__()
        s1 = (2, 1) if rep == "RF" else (1, 1)   # RF has 4x axial samples: one extra axial stride
        ch = [in_ch, 32, 64, 96, 128]
        L = []
        for i in range(4):
            L += [nn.Conv2d(ch[i], ch[i + 1], 3, padding=1, stride=(s1 if i == 0 else 1)), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(),
                  nn.Conv2d(ch[i + 1], ch[i + 1], 3, padding=1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU()]
            if i < 3:
                L += [nn.MaxPool2d((2, 1) if (rep == "RF" and i == 0) else 2)]
        self.f = nn.Sequential(*L); self.head = nn.Linear(128, 1)

    def forward(self, x):
        return self.head(self.f(x).mean((2, 3))).squeeze(1)


def batch(n, task, cfg, g, rep):
    y = (torch.rand(n, generator=g, device=DEV) < 0.5)
    n1 = int(y.sum()); rf = torch.empty(n, NZ, NX, device=DEV)
    if n1: rf[y] = make_rf(n1, 1, task, cfg, g)
    if n - n1: rf[~y] = make_rf(n - n1, 0, task, cfg, g)
    return represent(rf, rep), y.float(), rf


def glrt_size(rf, cfg):
    """Near-ideal observer for task A: Fourier-domain Gaussian log-likelihood ratio, gain profiled out."""
    X = torch.fft.rfft2(rf).abs() ** 2 / (NZ * NX)            # periodogram
    nf = X.shape[-1]
    ll = []
    for h in (cfg["H0"], cfg["H1"]):
        S0 = h[:, :nf] ** 2
        best = None
        for gdb in torch.linspace(-4, 4, 33):
            S = (10 ** (gdb / 10)) * S0 + 10 ** (-cfg["snr_db"] / 10)
            v = -(torch.log(S) + X / S).sum((1, 2))
            best = v if best is None else torch.maximum(best, v)
        ll.append(best)
    return (ll[1] - ll[0]).cpu().numpy()


def run_cell(task, rep, cfg, seed, steps, bs, n_test):
    torch.manual_seed(seed)
    gtr = torch.Generator(device=DEV); gtr.manual_seed(1000 + seed)
    gte = torch.Generator(device=DEV); gte.manual_seed(424242)       # identical test set for all reps
    xt, yt = [], []
    for _ in range(n_test // 500):
        x, y, _ = batch(500, task, cfg, gte, rep); xt.append(x); yt.append(y)
    xt, yt = torch.cat(xt), torch.cat(yt)
    model = Net(xt.shape[1], rep).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    # fixed input scale per representation (from a pilot batch; not per sample)
    xs, _, _ = batch(256, task, cfg, gtr, rep); mu, sd = xs.mean().item(), xs.std().item()
    model.train()
    for s in range(steps):
        x, y, _ = batch(bs, task, cfg, gtr, rep)
        loss = F.binary_cross_entropy_with_logits(model((x - mu) / sd), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        lg = torch.cat([model((xt[i:i + 500] - mu) / sd) for i in range(0, len(xt), 500)]).cpu().numpy()
    return float(roc_auc_score(yt.cpu().numpy(), lg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--snrs", default="30,10,0"); ap.add_argument("--n_test", type=int, default=4000)
    ap.add_argument("--a0", type=float, default=20.0); ap.add_argument("--a1", type=float, default=25.0)
    ap.add_argument("--rho", type=float, default=0.02); ap.add_argument("--reps", default="RF,IQ,ENV,BMODE,DISPLAY")
    ap.add_argument("--tasks", default="size,density")
    a = ap.parse_args()
    rows = []
    if os.path.exists(a.out):
        rows = pd.read_csv(a.out).to_dict("records")
    done = {(r["task"], r["snr_db"], r["rep"], r["seed"]) for r in rows}
    for task in a.tasks.split(","):
        for snr in map(float, a.snrs.split(",")):
            cfg = dict(H0=transfer(a.a0), H1=transfer(a.a1), rho=a.rho, snr_db=snr)
            if task == "size" and (task, snr, "RF-GLRT", -1) not in done:
                g = torch.Generator(device=DEV); g.manual_seed(424242)
                ys, ss = [], []
                for _ in range(a.n_test // 500):
                    _, y, rf = batch(500, task, cfg, g, "RF"); ys.append(y.cpu().numpy()); ss.append(glrt_size(rf, cfg))
                auc = float(roc_auc_score(np.concatenate(ys), np.concatenate(ss)))
                rows.append(dict(modality="US", task=task, snr_db=snr, rep="RF-GLRT", seed=-1, auc=auc, observer="near-ideal"))
                print(json.dumps(rows[-1]), flush=True)
            for rep in a.reps.split(","):
                for seed in map(int, a.seeds.split(",")):
                    if (task, snr, rep, seed) in done:
                        continue
                    t0 = time.time()
                    auc = run_cell(task, rep, cfg, seed, a.steps, a.bs, a.n_test)
                    rows.append(dict(modality="US", task=task, snr_db=snr, rep=rep, seed=seed, auc=auc, observer="CNN",
                                     sec=time.time() - t0))
                    print(json.dumps(rows[-1]), flush=True)
                    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                    pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
