"""Supplementary tables (LaTeX) generated directly from results/. Usage: si_tables.py

Writes paper/sections/si_tab_{calib,varnet,auroc,delta,observer,panel}.tex. Re-run after any grid changes.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.environ.get("KSPACE_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "code", "scripts"))
sys.argv = sys.argv[:1]
import figures as F  # noqa: E402  (loaders, labels)

OUT = os.path.join(ROOT, "paper", "sections")
TASK_LAB = dict(F.TASKS)
SCEN = F.SCEN_ORDER
SCEN_LAB = {"R1_n0_m0": "$R$=1", "R1_n2_m0": "$R$=1, noise", "R1_n0_m1": "$R$=1, motion", "R4_n0_m0": "$R$=4",
            "R4_n2_m0": "$R$=4, noise", "R4_n0_m1": "$R$=4, motion", "R8_n0_m0": "$R$=8", "R8_n2_m0": "$R$=8, noise",
            "R16_n0_m0": "$R$=16", "R16_n2_m0": "$R$=16, noise"}
ARMS = ["I-dicom", "F-dicom", "I-mag", "I-cplx", "I-mcpn", "K-hybridpn", "K-phys", "R-varnet", "F-varnet", "J-joint",
        "R-phys", "J-phys", "J-fm"]
ARM_TEX = {"I-dicom": "DICOM", "I-mag": "Mag.", "I-cplx": "Cplx", "I-mcpn": "MC", "K-hybridpn": "K-learn",
           "K-phys": "K-phys", "R-varnet": "R-mag", "J-joint": "J-mag", "R-phys": "R-phase", "J-phys": "J-phase",
           "F-dicom": "FM", "F-varnet": "R-FM", "J-fm": "J-FM"}


def w(name, s):
    open(os.path.join(OUT, name), "w").write(s); print("wrote", name)


def tab_calib():
    cal = json.load(open(os.path.join(ROOT, "results/calib/calibration.json")))
    df = F.load_grid("main_v1")
    ref = {"cc359_bvc": "I-cplx"}
    desc = {"m4raw_T1_mass": ("M4Raw T1 (0.3\\,T)", "Mass"), "cc359_mass": ("Calgary--Campinas (3\\,T)", "Mass"),
            "m4raw_GRE_susc": ("M4Raw GRE (0.3\\,T)", "Microbleed detection"),
            "cc359_susc": ("Calgary--Campinas (3\\,T)", "Microbleed detection"),
            "cc359_bvc": ("Calgary--Campinas (3\\,T)", "Microbleed vs calcification")}
    default_r = {"mass": "2.5--6", "susc": "1.5--4", "bvc": "1.5--4"}
    rows = []
    for k, (ds, task) in desc.items():
        c = cal[k]
        par = []
        if "contrast" in c: par.append(f"contrast {c['contrast'][0]}--{c['contrast'][1]}")
        if "signal_loss" in c: par.append(f"signal loss {c['signal_loss'][0]}--{c['signal_loss'][1]}")
        if "dchi_ppm" in c: par.append(f"$|\\Delta\\chi|$ {c['dchi_ppm'][0]}--{c['dchi_ppm'][1]}\\,ppm")
        r = c.get("radius_mm"); rad = f"{r[0]:g}--{r[1]:g}" if r else default_r[k.split('_')[-1]]
        a = ref.get(k, "I-mag")
        v = df[(df.task == k) & (df.scenario == "R1_n0_m0") & (df.arm == a)].auroc
        rows.append(f"{ds} & {task} & {'; '.join(par)} & {rad} & {F.ARM_LABEL[a]} & {v.mean():.3f} $\\pm$ {v.std():.3f} \\\\")
    s = ("\\begin{table}[h]\\centering\\footnotesize\n\\caption{\\textbf{Calibrated lesion settings.} Settings were fixed "
         "before the main grid so that the reference model reached a test AUROC of about 0.80--0.85 at full sampling with no "
         "added noise. The last column gives the reference model's test AUROC in the main grid (mean $\\pm$ s.d., three seeds).}\n"
         "\\label{tab:si_calib}\n\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{@{}llllll@{}}\\toprule\nDataset & Task & Strength & Radius (mm) & Reference & AUROC \\\\\n\\midrule\n"
         + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    w("si_tab_calib.tex", s)


def tab_varnet():
    if not os.path.isdir(os.path.join(ROOT, "models", "varnet")):  # checkpoints come from train_varnet.py, not the release
        print("skip si_tab_varnet.tex: no checkpoints in models/varnet"); return
    import torch
    rows = []
    for st, lab in [("m4raw_T1", "M4Raw T1 (0.3\\,T, 4 coils)"), ("m4raw_GRE", "M4Raw GRE (0.3\\,T, 4 coils)"),
                    ("cc359_gre", "Calgary--Campinas (3\\,T, 12 coils)")]:
        v = []
        for R in (4, 8, 16):
            ck = torch.load(os.path.join(ROOT, f"models/varnet/{st}_R{R}.pt"), map_location="cpu", weights_only=False)
            v.append(f"{ck['val_ssim']:.3f}")
        rows.append(f"{lab} & " + " & ".join(v) + " \\\\")
    s = ("\\begin{table}[h]\\centering\\footnotesize\n\\caption{\\textbf{Reconstruction quality of the E2E-VarNet models.} "
         "Best validation SSIM against the fully sampled RSS image (lesion-free slices, 20 epochs, 8 cascades).}\n"
         "\\label{tab:si_varnet}\n\\begin{tabular}{lccc}\\toprule\nDataset & $R$=4 & $R$=8 & $R$=16 \\\\\n\\midrule\n"
         + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    w("si_tab_varnet.tex", s)


def tab_auroc():
    df = F.load_grid("main_v1")
    g = df.groupby(["task", "scenario", "arm"]).auroc.agg(["mean", "std", "count"])
    cols = " ".join(["c"] * len(ARMS))
    head = "Scenario & " + " & ".join(ARM_TEX[a] for a in ARMS) + " \\\\"
    body = []
    for tk, ttl in F.TASKS:
        body.append(f"\\midrule\\multicolumn{{{len(ARMS) + 1}}}{{l}}{{\\textbf{{{ttl}}}}} \\\\")
        for sc in SCEN:
            cells = []
            for a in ARMS:
                if (tk, sc, a) in g.index:
                    m, sd, n = g.loc[(tk, sc, a)]
                    cells.append(f"{m:.2f}" + (f"$_{{\\pm{sd:.2f}}}$" if n > 1 else "$^{\\dagger}$"))
                else:
                    cells.append("--")
            body.append(SCEN_LAB[sc] + " & " + " & ".join(cells) + " \\\\")
    s = ("{\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\begin{longtable}{l" + cols + "}\n"
         "\\caption{\\textbf{Test AUROC for every task, scenario and model.} Mean over three seeds with s.d. as subscript "
         "($^{\\dagger}$ fewer seeds). DICOM, clinical-like image; Mag., magnitude; Cplx, coil-combined complex; MC, "
         "phase-normalised multi-coil; FM, pretrained DINOv2 foundation model fine-tuned on the DICOM-like image; R-FM, frozen "
         "VarNet magnitude reconstruction read by the same foundation model; J-FM, the same fine-tuned jointly; K-learn, raw k-space through a learned transform with phase normalisation; K-phys, raw "
         "k-space through the fixed physics front end; R-mag/J-mag, VarNet magnitude reconstruction frozen/fine-tuned; "
         "R-phase/J-phase, the same with phase kept. Reconstruction models are defined only for $R>1$.}\\label{tab:si_auroc}\\\\\n"
         "\\toprule\n" + head + "\n\\endfirsthead\n\\toprule\n" + head + "\n\\midrule\\endhead\n"
         + "\n".join(body) + "\n\\bottomrule\n\\end{longtable}}\n")
    w("si_tab_auroc.tex", s)


def tab_sota():
    """Raw-data models against the state-of-the-art image pipelines (foundation model on the archived image; VarNet then
    foundation model). Paired, same test set; refs F-dicom (R=1) and F-varnet (R=4)."""
    d = pd.read_csv(os.path.join(ROOT, "results/main_v1/analysis/delta.csv"))
    body = []
    for tk, ttl in F.TASKS:
        x = d[d.task == tk]
        if x.empty:
            continue
        body.append(f"\\midrule\\multicolumn{{6}}{{l}}{{\\textbf{{{ttl}}}}} \\\\")
        for sc, ref, arms in [("R1_n0_m0", "F-dicom", ["I-cplx", "K-phys"]),
                              ("R4_n0_m0", "F-dicom", ["I-cplx", "K-phys", "J-joint", "J-phys"]),
                              ("R4_n0_m0", "F-varnet", ["I-cplx", "K-phys", "J-joint", "J-phys", "J-fm"])]:
            for a in arms:
                r = x[(x.scenario == sc) & (x.arm == a) & (x.ref == ref)]
                if r.empty:
                    continue
                r = r.iloc[0]; q = r.q_bh
                qs = "$<$0.001" if q < 0.001 else f"{q:.3f}"
                body.append(f"{SCEN_LAB[sc]} & {ARM_TEX[a]} vs {ARM_TEX[ref]} & {r.auroc_arm:.3f} & {r.auroc_ref:.3f} & "
                            f"{r.delta:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {qs} \\\\")
    s = ("{\\footnotesize\n\\begin{longtable}{llcccc}\n\\caption{\\textbf{Raw-data models against state-of-the-art image "
         "pipelines.} Seed-ensemble AUROC on the identical test set. FM, pretrained DINOv2 ViT-B/14 fine-tuned on the "
         "DICOM-like image; R-FM, VarNet reconstruction read by the same foundation model; J-FM, the same with the VarNet fine-tuned jointly. $\\Delta$ with subject-level "
         "cluster bootstrap 95\\% interval and Benjamini--Hochberg-adjusted paired DeLong $q$ (within each reference).}"
         "\\label{tab:si_sota}\\\\\n\\toprule\nScenario & Comparison & AUROC & AUROC (ref.) & $\\Delta$ [95\\% CI] & $q$ \\\\\n"
         "\\endfirsthead\n\\toprule\nScenario & Comparison & AUROC & AUROC (ref.) & $\\Delta$ [95\\% CI] & $q$ \\\\\n\\midrule\\endhead\n"
         + "\n".join(body) + "\n\\bottomrule\n\\end{longtable}}\n")
    w("si_tab_sota.tex", s)


def tab_delta():
    d = pd.read_csv(os.path.join(ROOT, "results/main_v1/analysis/delta.csv"))
    d = d[(d.ref == "I-dicom") & d.scenario.isin(["R1_n0_m0", "R4_n0_m0", "R8_n0_m0"]) &
          d.arm.isin(["I-cplx", "K-phys", "R-varnet", "J-joint", "R-phys", "J-phys"])]
    body = []
    for tk, ttl in F.TASKS:
        x = d[d.task == tk]
        if x.empty:
            continue
        body.append(f"\\midrule\\multicolumn{{6}}{{l}}{{\\textbf{{{ttl}}}}} \\\\")
        for sc in ["R1_n0_m0", "R4_n0_m0", "R8_n0_m0"]:
            for a in ["I-cplx", "K-phys", "R-varnet", "J-joint", "R-phys", "J-phys"]:
                r = x[(x.scenario == sc) & (x.arm == a)]
                if r.empty:
                    continue
                r = r.iloc[0]
                q = r.q_bh
                qs = "$<$0.001" if q < 0.001 else f"{q:.3f}"
                body.append(f"{SCEN_LAB[sc]} & {ARM_TEX[a]} & {r.auroc_arm:.3f} & {r.auroc_ref:.3f} & "
                            f"{r.delta:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {qs} \\\\")
    s = ("{\\footnotesize\n\\begin{longtable}{llcccc}\n\\caption{\\textbf{Paired comparisons with the clinical-like image.} "
         "Seed-ensemble AUROC of each model and of the DICOM-like model on the identical test set, the difference with a "
         "subject-level cluster bootstrap 95\\% interval (2,000 resamples), and the Benjamini--Hochberg-adjusted paired "
         "DeLong $q$ value (all comparisons against DICOM). Abbreviations as in Supplementary Table~\\ref{tab:si_auroc}.}"
         "\\label{tab:si_delta}\\\\\n\\toprule\nScenario & Model & AUROC & AUROC (DICOM) & $\\Delta$ [95\\% CI] & $q$ \\\\\n"
         "\\endfirsthead\n\\toprule\nScenario & Model & AUROC & AUROC (DICOM) & $\\Delta$ [95\\% CI] & $q$ \\\\\n\\midrule\\endhead\n"
         + "\n".join(body) + "\n\\bottomrule\n\\end{longtable}}\n")
    w("si_tab_delta.tex", s)


def tab_observer():
    files = [("m4raw_T1_mass", "Mass, 0.3\\,T"), ("cc359_mass", "Mass, 3\\,T"), ("m4raw_GRE_susc", "Microbleed, 0.3\\,T"),
             ("cc359_susc", "Microbleed, 3\\,T"), ("cc359_bvc", "Bleed vs calc., 3\\,T"),
             ("m4raw_GRE_bvc_0.3-1", "Bleed vs calc., 0.3\\,T, 0.3--1\\,ppm"),
             ("m4raw_GRE_bvc_1.2-4", "Bleed vs calc., 0.3\\,T, 1.2--4\\,ppm")]
    body = []
    for f, lab in files:
        o = pd.read_csv(os.path.join(ROOT, f"results/observer/{f}.csv"))
        o = o[o.noise == 0]
        for rep, rl in [("mag", "Magnitude"), ("cplx", "Complex"), ("mc", "Multi-coil")]:
            v = [o[(o.rep == rep) & (o.accel == R)].auc_cv for R in (1, 4, 8, 16)]
            body.append(f"{lab if rep == 'mag' else ''} & {rl} & " + " & ".join(f"{x.iloc[0]:.2f}" if len(x) else "--" for x in v) + " \\\\")
        body.append("\\addlinespace")
    s = ("\\begin{table}[h]\\centering\\footnotesize\n\\caption{\\textbf{Channelized Hotelling observer AUC by representation "
         "and acceleration} (acquired noise; 1,500 pairs; two-fold cross-validated; known lesion location and contrast sign).}\n"
         "\\label{tab:si_observer}\n\\begin{tabular}{llcccc}\\toprule\nTask & Representation & $R$=1 & $R$=4 & $R$=8 & $R$=16 \\\\\n\\midrule\n"
         + "\n".join(body) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    w("si_tab_observer.tex", s)


def tab_panel():
    p = F.load_grid("panel_v1"); m = F.load_grid("main_v1")
    arms = ["I-mag", "I-mc", "I-mcpn", "K-cnn", "K-line", "K-hybrid", "K-hybridpn", "K-phys"]
    lab = {"I-mag": "Magnitude image", "I-mc": "Multi-coil, raw phase", "I-mcpn": "Multi-coil, phase-normalised",
           "K-cnn": "k-space $\\to$ CNN", "K-line": "k-space $\\to$ line transformer", "K-hybrid": "k-space $\\to$ learned FT",
           "K-hybridpn": "k-space $\\to$ learned FT + phase norm.", "K-phys": "k-space $\\to$ fixed physics front end"}
    allg = pd.concat([m[m.seed == 0], p[p.seed == 0]])
    body = []
    for a in arms:
        cells = []
        for tk, _ in F.TASKS:
            v = allg[(allg.task == tk) & (allg.scenario == "R1_n0_m0") & (allg.arm == a) & (allg.frac == 1)].auroc
            cells.append(f"{v.iloc[0]:.2f}" if len(v) else "--")
        body.append(lab[a] + " & " + " & ".join(cells) + " \\\\")
    s = ("\\begin{table}[h]\\centering\\footnotesize\n\\caption{\\textbf{Learnability panel.} Test AUROC at $R$=1 (seed 0, "
         "6,000 steps) for representations that hold at least the information of the magnitude image.}\n\\label{tab:si_panel}\n"
         "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}l*{5}{>{\\centering\\arraybackslash}p{2.1cm}}@{}}\\toprule\nInput & " + " & ".join(t.replace(", ", ",\\newline ") for _, t in F.TASKS).replace("\\newline", "") +
         " \\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    w("si_tab_panel.tex", s)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (tab_calib, tab_varnet, tab_auroc, tab_delta, tab_sota, tab_observer, tab_panel):
        f()
