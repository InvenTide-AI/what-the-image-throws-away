"""Train/evaluate one (dataset, task, scenario, arm, seed) cell.

Usage:
  kpy -m kspacebench.train --store data/stores/cc359_gre --split splits/cc359.json \
      --task bleed_vs_calc --arm K-line --accel 4 --noise 0 --seed 0 --out results/runs/...

Writes, in the --out directory:
- config.json
- history.csv
- preds_val.csv and preds_test.csv: index, subject, label, logit
- metrics.json: AUROC, AUPRC, sens@90spec and ECE for the best-val epoch
"""
from __future__ import annotations
import argparse, json, os, time, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from .data import SliceStore, Task, Scenario, TaskDataset, load_split
from .models import build_model, complex_to_channels


def forward(model, arm, batch, device):
    x = batch["x"].to(device, non_blocking=True)
    if arm in ("K-line", "R-varnet", "J-joint", "R-phys", "J-phys", "F-varnet", "J-fm"):
        return model(x, batch["line_mask"].to(device)).squeeze(1)
    if arm == "K-cnn":
        return model(complex_to_channels(x)).squeeze(1)
    return model(x).squeeze(1)


def metrics(y, logit):
    y = np.asarray(y); p = 1 / (1 + np.exp(-np.asarray(logit)))
    out = {"n": int(len(y)), "prevalence": float(y.mean())}
    if len(np.unique(y)) < 2:
        return out
    out["auroc"] = float(roc_auc_score(y, p))
    out["auprc"] = float(average_precision_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    out["sens_at_90spec"] = float(np.interp(0.10, fpr, tpr))
    bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    out["ece"] = float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                           for b in range(10) if (idx == b).any()))
    return out


@torch.no_grad()
def predict(model, arm, loader, device, amp):
    model.eval(); ys, ls, ids = [], [], []
    for b in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and arm not in ("K-hybrid", "K-hybridpn", "R-varnet", "J-joint", "K-phys", "R-phys", "J-phys", "F-varnet", "J-fm")):
            lg = forward(model, arm, b, device)
        ys.append(b["y"].numpy()); ls.append(lg.float().cpu().numpy()); ids.append(b["index"].numpy())
    return np.concatenate(ids), np.concatenate(ys), np.concatenate(ls)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--task", required=True); ap.add_argument("--task_json", default=None,
                    help="JSON dict of Task overrides, e.g. '{\"dchi_ppm\":[0.1,0.3]}'")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--accel", type=float, default=1); ap.add_argument("--mask_kind", default="random")
    ap.add_argument("--noise", type=float, default=0); ap.add_argument("--motion", action="store_true")
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true"); ap.add_argument("--out", required=True)
    ap.add_argument("--max_steps_per_epoch", type=int, default=0)
    ap.add_argument("--recon_ckpt", default=None)
    ap.add_argument("--curriculum_mult", type=float, default=3.0); ap.add_argument("--curriculum_frac", type=float, default=0.4)
    ap.add_argument("--curriculum_radius", type=float, default=2.0)
    ap.add_argument("--total_steps", type=int, default=0,
                    help="if >0, epochs = ceil(total_steps / steps_per_epoch): equal optimisation across stores")
    a = ap.parse_args(argv)
    # data rendering (FFTs, lesion insertion) is the bottleneck: use all allocated CPUs for workers.
    # Does not affect results; every random draw is keyed by (seed, epoch, index).
    if os.environ.get("SLURM_JOB_ID"):
        a.workers = max(a.workers, len(os.sched_getaffinity(0)) - 2)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "metrics.json")):
        print("already done:", a.out); return
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (not a.no_amp) and device == "cuda"

    store = SliceStore(a.store); split = load_split(a.split)
    task = Task(a.task, **({k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(a.task_json).items()}
                           if a.task_json else {}))
    sc = Scenario(accel=a.accel, mask_kind=a.mask_kind, noise_rel=a.noise, motion=a.motion)
    tr_idx = np.array(split["train"]["indices"])
    if a.train_frac < 1:  # subject-level subsampling of the training set
        subs = np.array(split["train"]["subjects"]); rng = np.random.default_rng(1234)
        keep = rng.choice(subs, max(1, int(round(a.train_frac * len(subs)))), replace=False)
        tr_idx = tr_idx[np.isin(store.meta["subject"].values[tr_idx], keep)]
    ds = {g: TaskDataset(store, idx, task, sc, a.arm, seed=a.seed if g == "train" else 0, train=(g == "train"),
                         curriculum=(a.curriculum_mult, a.curriculum_frac, a.curriculum_radius), n_epochs=a.epochs)
          for g, idx in [("train", tr_idx), ("val", split["val"]["indices"]), ("test", split["test"]["indices"])]}
    dl = {g: DataLoader(d, batch_size=a.batch, shuffle=(g == "train"), num_workers=a.workers,
                        pin_memory=True, drop_last=(g == "train"),
                        # train: NOT persistent, so workers pick up set_epoch() and lesions are re-drawn each epoch
                        # (persistent workers kept epoch 0 -> identical samples -> memorisation; pilot 2026-11-04)
                        persistent_workers=(a.workers > 0 and g != "train"))
          for g, d in ds.items()}

    if a.total_steps > 0:
        a.epochs = int(math.ceil(a.total_steps / max(1, len(dl["train"]))))
        ds["train"].n_epochs = a.epochs
        json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    C, ny, nx = store.shape
    recon_ckpt = a.recon_ckpt
    if a.arm in ("R-varnet", "J-joint", "R-phys", "J-phys", "F-varnet", "J-fm") and recon_ckpt is None:
        recon_ckpt = f"models/varnet/{os.path.basename(os.path.normpath(a.store))}_R{a.accel:g}.pt"
    model = build_model(a.arm, C, ny, nx, recon_ckpt=recon_ckpt).to(device)
    if a.arm in ("J-joint", "J-phys"):  # pretrained reconstruction fine-tuned at 10x lower LR
        opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": a.lr},
                                 {"params": model.recon.parameters(), "lr": a.lr / 10, "weight_decay": 0.0}],
                                weight_decay=a.wd)
    elif a.arm in ("F-dicom", "F-varnet", "J-fm"):  # pretrained ViT fine-tuned at 10x lower LR than its new head
        fb = model if a.arm == "F-dicom" else model.backbone
        groups = [{"params": fb.vit.parameters(), "lr": a.lr / 10}, {"params": fb.head.parameters(), "lr": a.lr}]
        if a.arm == "J-fm":  # reconstruction fine-tuned at 10x lower LR, as in J-joint
            groups.append({"params": model.recon.parameters(), "lr": a.lr / 10, "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = len(dl["train"]) if not a.max_steps_per_epoch else min(len(dl["train"]), a.max_steps_per_epoch)
    total = a.epochs * steps_per_epoch; warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    lossf = nn.BCEWithLogitsLoss()
    hist, best, best_state = [], -1, None
    for ep in range(a.epochs):
        ds["train"].set_epoch(ep); model.train(); t0 = time.time(); tl = []
        for it, b in enumerate(dl["train"]):
            if a.max_steps_per_epoch and it >= a.max_steps_per_epoch:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and a.arm not in ("K-hybrid", "K-hybridpn", "R-varnet", "J-joint", "K-phys", "R-phys", "J-phys", "F-varnet", "J-fm")):
                loss = lossf(forward(model, a.arm, b, device).float(), b["y"].to(device))
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tl.append(loss.item())
        _, yv, lv = predict(model, a.arm, dl["val"], device, amp)
        mv = metrics(yv, lv)
        hist.append({"epoch": ep, "train_loss": float(np.mean(tl)), "val_auroc": mv.get("auroc", np.nan), "sec": time.time() - t0})
        print(json.dumps(hist[-1]), flush=True)
        if mv.get("auroc", -1) > best:
            best = mv["auroc"]; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    pd.DataFrame(hist).to_csv(os.path.join(a.out, "history.csv"), index=False)
    model.load_state_dict(best_state)
    res = {"best_epoch": int(np.nanargmax([h["val_auroc"] for h in hist]))}
    for g in ("val", "test"):
        ids, y, lg = predict(model, a.arm, dl[g], device, amp)
        pd.DataFrame({"index": ids, "subject": store.meta["subject"].values[ids], "label": y, "logit": lg}) \
            .to_csv(os.path.join(a.out, f"preds_{g}.csv"), index=False)
        res[g] = metrics(y, lg)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print("DONE", json.dumps(res["test"]))


if __name__ == "__main__":
    main()
