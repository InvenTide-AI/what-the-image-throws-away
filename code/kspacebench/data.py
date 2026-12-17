"""Slice store + on-the-fly task generation shared by all arms.

Slice store layout (one directory per dataset, written by scripts/prep_*.py):
    kspace.npy   complex64 memmap (N, C, ny, nx). Fully sampled multi-coil 2D k-space, scaled so
                 the RSS image of its volume has 99th percentile 1 (a label-independent scalar).
    tissue.npy   bool (N, ny, nx), foreground mask for lesion placement.
    meta.csv     one row per slice: subject, volume, slice, sequence, B0, TE, pixel_y, pixel_x,
                 b0_y, b0_x, b0_z, is_gre, noise_std, slice_mm, plus dataset-specific columns.

A TaskDataset turns slice indices into labelled samples. Determinism: every random choice is
derived from (seed, epoch, index), so all arms see identical lesions, noise and masks.
"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
import torch
from dataclasses import dataclass, field
from torch.utils.data import Dataset

from .fft import ifft2c_np, fft2c_np
from .lesions import sample_lesion, insert_lesion
from .degrade import add_noise, rigid_motion
from .masks import make_mask
from .coils import lowres_sens, sense_combine


class SliceStore:
    def __init__(self, root: str):
        self.root = root
        self.kspace = np.load(os.path.join(root, "kspace.npy"), mmap_mode="r")
        self.tissue = np.load(os.path.join(root, "tissue.npy"), mmap_mode="r")
        self.meta = pd.read_csv(os.path.join(root, "meta.csv"), dtype={"subject": str})
        assert len(self.meta) == self.kspace.shape[0] == self.tissue.shape[0]

    @property
    def shape(self):
        return self.kspace.shape[1:]  # (C, ny, nx)


@dataclass
class Scenario:
    accel: float = 1.0
    mask_kind: str = "random"
    noise_rel: float = 0.0        # added noise std relative to the measured noise std
    motion: bool = False
    motion_shift_px: float = 4.0
    motion_rot_deg: float = 3.0

    def key(self):
        return f"R{self.accel:g}_{self.mask_kind}_n{self.noise_rel:g}_m{int(self.motion)}"


@dataclass
class Task:
    """name: 'mass' | 'susceptibility' | 'bleed_vs_calc'. Parameters set lesion difficulty."""
    name: str
    radius_mm: tuple = (1.5, 4.0)
    contrast: tuple = (0.08, 0.30)
    dchi_ppm: tuple = (0.3, 1.0)
    signal_loss: tuple = (0.2, 0.6)
    p_positive: float = 0.5


def _seed(*xs) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(x) & 0xFFFFFFFF for x in xs]))


def render(arm: str, k: np.ndarray, line_mask: np.ndarray, calib: int):
    """Arm-specific input from masked k-space k (C, ny, nx). Returns dict of torch tensors."""
    km = k * line_mask[None, :, None]
    out = {"line_mask": torch.from_numpy(line_mask.copy())}
    if arm == "F-dicom":  # foundation-model control reads exactly the I-dicom input
        arm = "I-dicom"
    if arm.startswith("K-") or arm in ("R-varnet", "J-joint", "R-phys", "J-phys", "F-varnet", "J-fm"):
        out["x"] = torch.from_numpy(km.astype(np.complex64))
        return out
    imgs = ifft2c_np(km)
    if arm == "I-mc":
        x = np.concatenate([imgs.real, imgs.imag], 0)
    elif arm == "I-mcpn":
        # phase-normalised multi-coil: each coil demodulated by its own low-pass phase (SWI-style).
        # Removes the smooth coil + background phase, keeps lesion-scale phase and all coil information.
        from scipy.ndimage import gaussian_filter
        lp = np.stack([gaussian_filter(c.real, 4.0) + 1j * gaussian_filter(c.imag, 4.0) for c in imgs])
        z = imgs * np.exp(-1j * np.angle(lp))
        x = np.concatenate([z.real, z.imag], 0)
    elif arm == "I-cplx":
        c = sense_combine(imgs, lowres_sens(km, calib=calib))
        x = np.stack([c.real, c.imag])
    elif arm == "I-mag":
        x = np.sqrt((np.abs(imgs) ** 2).sum(0))[None]
    elif arm == "I-dicom":
        # Vendor-like pipeline: Fermi apodisation in k-space, RSS magnitude, 12-bit quantisation
        # (fixed window [0, 2] on the volume-normalised scale, as stored integers).
        c_, ny, nx = km.shape
        ry = (np.arange(ny) - ny / 2) / (ny / 2); rx = (np.arange(nx) - nx / 2) / (nx / 2)
        rr = np.sqrt(ry[:, None] ** 2 + rx[None, :] ** 2)
        fermi = 1.0 / (1.0 + np.exp((rr - 0.9) / 0.03))
        mag = np.sqrt((np.abs(ifft2c_np(km * fermi[None])) ** 2).sum(0))
        x = (np.round(np.clip(mag / 2.0, 0, 1) * 4095) / 4095 * 2.0)[None]
    else:
        raise ValueError(arm)
    out["x"] = torch.from_numpy(x.astype(np.float32))
    return out


class TaskDataset(Dataset):
    def __init__(self, store: SliceStore, indices, task: Task, scenario: Scenario, arm: str,
                 seed: int = 0, train: bool = True, calib: int = 24, curriculum: tuple = (3.0, 0.4, 2.0),
                 n_epochs: int = 30):
        self.s, self.idx, self.task, self.sc, self.arm = store, np.asarray(indices), task, scenario, arm
        self.seed, self.train, self.calib, self.epoch = seed, train, calib, 0
        # Difficulty curriculum (training only, identical for every arm): lesion contrast /
        # |dchi| / signal loss are scaled by M at epoch 0, annealing linearly to 1 by
        # epoch frac * n_epochs. Without it, learning onset is delayed and stochastic
        # (diagnostics 2026-11-04), so an arm could fail to take off by chance.
        self.curriculum, self.n_epochs = curriculum, n_epochs
        if task.name == "susceptibility" or task.name == "bleed_vs_calc":
            gre = store.meta["is_gre"].values[self.idx].astype(bool)
            if not gre.all():
                raise ValueError("susceptibility tasks require gradient-echo slices only")

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return len(self.idx)

    def sample_raw(self, i):
        """Returns (k-space after lesion + degradation, ky line mask, label, lesion params dict)."""
        j = int(self.idx[i])
        # eval sets are fixed (epoch-independent); train sets are re-drawn every epoch
        rng = _seed(self.seed, self.epoch if self.train else 10_000, j, 1 if self.train else 2)
        m = self.s.meta.iloc[j]
        k = np.array(self.s.kspace[j])
        tissue = np.array(self.s.tissue[j])
        px = (float(m.pixel_y), float(m.pixel_x))
        phys = dict(pixel_mm=px, b0_dir=(float(m.b0_y), float(m.b0_x), float(m.b0_z)), B0=float(m.B0), TE=float(m.TE),
                    slice_mm=float(m.get("slice_mm", 1.0)))
        t = self.task
        label = int(rng.random() < t.p_positive)
        params = None
        g, gr = 1.0, 1.0
        if self.train and self.curriculum and self.curriculum[0] > 1:
            M, frac = self.curriculum[:2]
            Mr = self.curriculum[2] if len(self.curriculum) > 2 else 1.0
            ramp = max(0.0, 1.0 - self.epoch / max(1e-9, frac * self.n_epochs))
            g, gr = 1.0 + (M - 1.0) * ramp, 1.0 + (Mr - 1.0) * ramp   # contrast-type and radius multipliers
        sc_ = lambda r, cap=None: tuple(min(v * g, cap) if cap else v * g for v in r)
        kw = dict(contrast=sc_(t.contrast, 0.95), dchi_ppm=sc_(t.dchi_ppm), signal_loss=sc_(t.signal_loss, 0.95))

        def place(kind, sign=None):
            # retry with shrinking radius if the eroded mask cannot hold the lesion
            r0, r1 = t.radius_mm[0] * gr, t.radius_mm[1] * gr
            for shrink in (1.0, 0.75, 0.5, 0.35):
                p = sample_lesion(kind, tissue, px, rng, radius_mm=(max(1.0, r0 * shrink), max(1.0, r1 * shrink)),
                                  sign=sign, **kw)
                if p is not None:
                    return p
            return None

        if t.name == "mass" and label:
            params = place("mass")
        elif t.name == "susceptibility" and label:
            params = place("susceptibility", +1)
        elif t.name == "bleed_vs_calc":
            # both classes have a lesion; only the sign of dchi differs (label 1 = paramagnetic)
            params = place("susceptibility", +1 if label else -1)
            if params is None:  # force a minimal lesion at the mask's most interior point
                from scipy.ndimage import distance_transform_edt
                dt = distance_transform_edt(tissue); cy, cx = np.unravel_index(dt.argmax(), dt.shape)
                from .lesions import LesionParams
                params = LesionParams("susceptibility", float(cy), float(cx), 0.0, 1.0,
                                      dchi_ppm=(1 if label else -1) * rng.uniform(*kw["dchi_ppm"]),
                                      signal_loss=rng.uniform(*kw["signal_loss"]))
        if label and params is None and t.name != "bleed_vs_calc":
            label = 0  # keep labels truthful: no lesion could be placed
        if params is not None:
            k = insert_lesion(k, params, **phys)
        if self.sc.noise_rel > 0:
            k = add_noise(k, self.sc.noise_rel, rng, base_std=float(m.noise_std))
        if self.sc.motion:
            k = rigid_motion(k, rng, self.sc.motion_shift_px, self.sc.motion_rot_deg)
        # mask: fixed per sample for eval; re-drawn for training
        line_mask = make_mask(k.shape[1], self.sc.accel, self.sc.mask_kind, rng)
        return k, line_mask, label, (params.to_dict() if params is not None else None)

    def __getitem__(self, i):
        k, line_mask, label, _ = self.sample_raw(i)
        out = render(self.arm, k, line_mask, self.calib)
        out["y"] = torch.tensor(label, dtype=torch.float32)
        out["index"] = torch.tensor(int(self.idx[i]))
        return out


def subject_split(meta: pd.DataFrame, fracs=(0.6, 0.2, 0.2), seed: int = 2026, stratify: str | None = None):
    """Subject-level train/val/test split. Returns dict of slice-index arrays + subject lists."""
    subs = np.array(sorted(meta["subject"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(subs)
    n = len(subs)
    n_tr, n_va = int(round(fracs[0] * n)), int(round(fracs[1] * n))
    groups = {"train": subs[:n_tr], "val": subs[n_tr:n_tr + n_va], "test": subs[n_tr + n_va:]}
    return {g: {"subjects": s.tolist(), "indices": np.flatnonzero(meta["subject"].isin(s).values).tolist()}
            for g, s in groups.items()}


def save_split(split, path):
    with open(path, "w") as f:
        json.dump(split, f)


def load_split(path):
    with open(path) as f:
        return json.load(f)
