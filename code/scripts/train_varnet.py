"""Train an E2E-VarNet for one (store, acceleration) on lesion-free training-split slices.

Reconstruction networks in practice are trained on mostly normal anatomy and then meet
pathology they never saw, so we train without lesions. Loss: SSIM against the fully sampled
RSS image, i.e. the image every other arm is derived from. A fresh random mask is drawn per
sample per epoch; validation uses fixed masks.

Usage: train_varnet.py --store data/stores/X --split splits/X.json --accel 4 --out models/varnet/X_R4.pt
"""
import argparse, json, os, time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from fastmri.losses import SSIMLoss
from kspacebench.data import SliceStore, load_split, _seed
from kspacebench.masks import make_mask
from kspacebench.fft import ifft2c_np, rss
from kspacebench.recon import VarNetRecon


class ReconDS(Dataset):
    def __init__(self, store, idx, accel, train, kind="random"):
        self.s, self.idx, self.R, self.train, self.kind, self.epoch = store, np.asarray(idx), accel, train, kind, 0

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i]); rng = _seed(7, self.epoch if self.train else 10_000, j)
        k = np.array(self.s.kspace[j]); lm = make_mask(k.shape[1], self.R, self.kind, rng)
        tgt = rss(ifft2c_np(k)).astype(np.float32)
        return {"k": torch.from_numpy((k * lm[None, :, None]).astype(np.complex64)),
                "m": torch.from_numpy(lm), "t": torch.from_numpy(tgt)}


ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--accel", type=float, required=True); ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--cascades", type=int, default=8)
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
s = SliceStore(a.store); sp = load_split(a.split)
tr, va = ReconDS(s, sp["train"]["indices"], a.accel, True), ReconDS(s, sp["val"]["indices"][::4], a.accel, False)
dv = DataLoader(va, batch_size=a.batch, num_workers=a.workers)
cfg = dict(num_cascades=a.cascades, chans=18, sens_chans=8)
model = VarNetRecon(**cfg).cuda(); opt = torch.optim.Adam(model.parameters(), a.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * (len(tr) // a.batch))
ssim = SSIMLoss().cuda(); best, hist = -1, []
for ep in range(a.epochs):
    tr.epoch = ep; model.train(); t0 = time.time(); L = []
    for b in DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True):
        out = model(b["k"].cuda(), b["m"].cuda()); t = b["t"].cuda()
        dr = t.flatten(1).amax(1)
        loss = ssim(out[:, None], t[:, None], data_range=dr)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); L.append(loss.item())
    model.eval(); V = []
    with torch.no_grad():
        for b in dv:
            out = model(b["k"].cuda(), b["m"].cuda()); t = b["t"].cuda()
            V.append(1 - ssim(out[:, None], t[:, None], data_range=t.flatten(1).amax(1)).item())
    hist.append(dict(epoch=ep, train_loss=float(np.mean(L)), val_ssim=float(np.mean(V)), sec=time.time() - t0))
    print(json.dumps(hist[-1]), flush=True)
    if hist[-1]["val_ssim"] > best:
        best = hist[-1]["val_ssim"]
        torch.save({"cfg": cfg, "state_dict": model.state_dict(), "accel": a.accel, "val_ssim": best,
                    "store": a.store}, a.out)
json.dump(hist, open(a.out.replace(".pt", "_history.json"), "w"), indent=1)
print("best val SSIM", best)
