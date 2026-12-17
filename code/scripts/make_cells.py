"""Generate a benchmark grid as a cells file (one line of kspacebench.train args per cell).

Usage: make_cells.py GRID_NAME OUT_FILE
Each grid is defined below; difficulty settings come from calibration (results/calib/calibration.json).
Output dirs follow results/<grid>/<store>/<task>/<scenario>/<arm>/s<seed>, and the trainer
skips cells whose metrics.json exists, so the file can be re-submitted safely.

Arm decision (2026-11-12, from diagnostic runs): at 6k steps, naive multi-coil / k-space arms
(I-mc, K-cnn, K-hybrid, K-line) fail to start learning or are seed-unstable. Phase-normalised
multi-coil (I-mcpn, 0.825) and the k-space-native K-hybridpn (0.786) learn. The main grid uses
the phase-normalised arms; the naive arms are characterised separately in panel_v1 (mechanism M3).
"""
import itertools, json, os, sys

MAIN_ARMS = ["I-dicom", "I-mag", "I-cplx", "I-mcpn", "K-hybridpn", "R-varnet", "J-joint"]
PANEL_ARMS = ["I-mc", "K-cnn", "K-hybrid", "K-line"]
FRAC_ARMS = ["I-mag", "I-cplx", "I-mcpn", "K-hybridpn"]
RECON_ARMS = ("R-varnet", "J-joint", "R-phys", "J-phys", "F-varnet", "J-fm")  # only meaningful for accel > 1
SOTA_ARMS = ["F-dicom", "F-varnet"]  # added 2026-12-10: pretrained DINOv2 foundation-model controls
PHYS_ARMS = ["K-phys", "R-phys", "J-phys"]  # added 2026-12-06: fixed physics front end

# (store, split, task)
TASKS = {
    "m4raw_T1_mass": ("m4raw_T1", "m4raw_T1", "mass"),
    "m4raw_GRE_susc": ("m4raw_GRE", "m4raw_GRE", "susceptibility"),
    "m4raw_GRE_bvc": ("m4raw_GRE", "m4raw_GRE", "bleed_vs_calc"),
    "cc359_mass": ("cc359_gre", "cc359_gre", "mass"),
    "cc359_susc": ("cc359_gre", "cc359_gre", "susceptibility"),
    "cc359_bvc": ("cc359_gre", "cc359_gre", "bleed_vs_calc"),
}
ROOT = os.environ.get("KSPACE_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
CALIB_FILE = os.path.join(ROOT, "results/calib/calibration.json")  # {task_key: task_json}

GRIDS = {
    # main grid: acceleration x added noise, plus motion at R in {1, 4}
    "main_v1": dict(arms=MAIN_ARMS,
                    scenarios=[dict(accel=r, noise=n, motion=False) for r in (1, 4, 8, 16) for n in (0, 2)]
                    + [dict(accel=r, noise=0, motion=True) for r in (1, 4)],
                    seeds=(0, 1, 2), total_steps=6000),
    # inductive-bias panel: naive arms, one seed
    "panel_v1": dict(arms=PANEL_ARMS, scenarios=[dict(accel=r, noise=0, motion=False) for r in (1, 4)],
                     seeds=(0,), total_steps=6000),
    # data efficiency: subject-level training fraction
    "frac_v1": dict(arms=FRAC_ARMS, scenarios=[dict(accel=1, noise=0, motion=False)], seeds=(0, 1),
                    total_steps=6000, fracs=(0.1, 0.25, 0.5),
                    tasks=("m4raw_T1_mass", "cc359_susc", "cc359_bvc")),
    # physics-front-end arms on the main-grid scenarios; written into results/main_v1 so they share its analysis
    "phys_v1": dict(arms=PHYS_ARMS, scenarios=[dict(accel=r, noise=n, motion=False) for r in (1, 4, 8, 16) for n in (0, 2)]
                    + [dict(accel=r, noise=0, motion=True) for r in (1, 4)],
                    seeds=(0, 1, 2), total_steps=6000, out_grid="main_v1"),
    # state-of-the-art image-model control: pretrained foundation model on the archived image (and after VarNet)
    # joint reconstruction + foundation model: is the raw-data (M2) gain additive to a strong backbone?
    "sotaj_v1": dict(arms=["J-fm"], scenarios=[dict(accel=4, noise=0, motion=False)],
                     seeds=(0, 1, 2), total_steps=6000, out_grid="main_v1"),
    "sota_v1": dict(arms=SOTA_ARMS, scenarios=[dict(accel=r, noise=0, motion=False) for r in (1, 4)],
                    seeds=(0, 1, 2), total_steps=6000, out_grid="main_v1"),
}


def main():
    grid, out = sys.argv[1], sys.argv[2]
    g = GRIDS[grid]
    try:
        calib = json.load(open(CALIB_FILE))
    except FileNotFoundError:
        sys.exit(f"missing {CALIB_FILE}: run calibration first")
    lines = []
    fracs = g.get("fracs", (1.0,))
    # seed-major order, so a partially finished grid already has complete seed-0 coverage
    for seed in g["seeds"]:
        for tkey, (store, split, task) in TASKS.items():
            if tkey not in calib or ("tasks" in g and tkey not in g["tasks"]):
                continue
            tj = json.dumps(calib[tkey], separators=(",", ":"))
            for sc, arm, fr in itertools.product(g["scenarios"], g["arms"], fracs):
                if arm in RECON_ARMS and sc["accel"] <= 1:
                    continue
                sk = f"R{sc['accel']:g}_n{sc['noise']:g}_m{int(sc['motion'])}"
                if fr < 1:
                    sk += f"_f{fr:g}"
                outdir = f"results/{g.get('out_grid', grid)}/{store}/{tkey}/{sk}/{arm}/s{seed}"
                line = (f"--store data/stores/{store} --split splits/{split}.json --task {task} "
                        f"--task_json '{tj}' --arm {arm} --accel {sc['accel']} --noise {sc['noise']} "
                        f"{'--motion ' if sc['motion'] else ''}{f'--train_frac {fr:g} ' if fr < 1 else ''}"
                        f"--total_steps {g['total_steps']} --seed {seed} --out {outdir}")
                lines.append(line)
    open(out, "w").write("\n".join(lines) + "\n")
    print(len(lines), "cells ->", out)


if __name__ == "__main__":
    main()
