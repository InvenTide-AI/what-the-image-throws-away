"""Figures for the manuscript. Usage: figures.py [fig1 fig2 ...]  (default: all)

Writes paper/figures/figN.{pdf,png}. Every figure is built only from files under results/, so it
can be re-run as the grids fill in. Palette: dataviz reference palette, slots in fixed order,
validated (adjacent CVD dE >= 9.1). Three slots are below 3:1 contrast, so every series is also
direct-labelled or marker-coded.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.environ.get("KSPACE_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
OUT = f"{ROOT}/paper/figures"
os.makedirs(OUT, exist_ok=True)

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ARM_COL = {"I-dicom": INK2, "I-mag": S[0], "I-cplx": S[1], "I-mcpn": S[2], "K-hybridpn": S[3],
           "R-varnet": S[4], "J-joint": S[5], "K-phys": S[6], "R-phys": S[4], "J-phys": S[5],
           "F-dicom": INK, "F-varnet": S[4], "J-fm": S[5]}
ARM_MK = {"I-dicom": "s", "I-mag": "o", "I-cplx": "D", "I-mcpn": "^", "K-hybridpn": "v", "R-varnet": "P", "J-joint": "X",
          "K-phys": "*", "R-phys": "p", "J-phys": "h", "F-dicom": "d", "F-varnet": "d", "J-fm": "d"}
ARM_LS = {"R-phys": "--", "J-phys": "--"}
ARM_LABEL = {"I-dicom": "Clinical image (DICOM-like)", "I-mag": "Magnitude image", "I-cplx": "Complex image",
             "I-mcpn": "Multi-coil complex", "K-hybridpn": "Raw k-space (learned transform)",
             "R-varnet": "VarNet recon → classifier", "J-joint": "Joint recon + classifier",
             "K-phys": "Raw k-space (physics front end)", "R-phys": "VarNet recon, phase kept → classifier",
             "J-phys": "Joint recon + classifier, phase kept",
             "F-dicom": "Foundation model (DINOv2) on clinical image", "F-varnet": "VarNet recon → foundation model",
             "J-fm": "Joint recon + foundation model"}
MAIN_ARMS = [a for a in ARM_COL if not a.startswith("F-")]
FIG4_ARMS = ["I-dicom", "I-mag", "I-cplx", "K-phys", "R-varnet", "J-joint", "R-phys", "J-phys"]
TASKS = [("m4raw_T1_mass", "Mass, 0.3 T T1"), ("cc359_mass", "Mass, 3 T GRE"),
         ("m4raw_GRE_susc", "Microbleed, 0.3 T GRE"), ("cc359_susc", "Microbleed, 3 T GRE"),
         ("cc359_bvc", "Bleed vs calcification, 3 T")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "figure.facecolor": "white", "savefig.dpi": 300, "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "pdf.fonttype": 42,
})
MM = 1 / 25.4


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight")
    plt.close(fig); print("wrote", name)


def panel(ax, letter, x=-0.18, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


# ------------------------------------------------------------------ data loaders
def load_grid(grid):
    rows = []
    for mf in glob.glob(f"{ROOT}/results/{grid}/*/*/*/*/s*/metrics.json"):
        p = mf.split(os.sep)
        m = json.load(open(mf))
        rows.append(dict(store=p[-6], task=p[-5], scenario=p[-4], arm=p[-3], seed=int(p[-2][1:]),
                         auroc=m["test"].get("auroc"), auprc=m["test"].get("auprc"), sens90=m["test"].get("sens_at_90spec")))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    sc = df.scenario.str.extract(r"R(?P<R>[\d.]+)_n(?P<noise>[\d.]+)_m(?P<motion>\d)(?:_f(?P<frac>[\d.]+))?")
    df = pd.concat([df, sc], axis=1)
    df["R"] = df.R.astype(float); df["noise"] = df.noise.astype(float); df["motion"] = df.motion.astype(int)
    df["frac"] = df.frac.astype(float).fillna(1.0)
    return df


def mean_ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan
    if len(v) == 1:
        return v[0], 0.0
    return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))


# ------------------------------------------------------------------ Fig 1: concept
def fig1():
    fig = plt.figure(figsize=(180 * MM, 100 * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 180); ax.set_ylim(0, 100); ax.axis("off")
    rows = [
        ("MRI", ["Multi-coil\nk-space", "Coil images\n(complex)", "Combined\ncomplex", "Magnitude\nDICOM"],
         ["inverse FFT\n(lossless)", "coil combination\n(drops coil data)", "magnitude, filter,\n12-bit (drops phase)"],
         "undersampling → learned recon\ncan erase or invent detail"),
        ("CT", ["Photon counts\nper energy bin", "Per-bin\nsinograms", "Per-bin\nimages", "Single HU\nimage"],
         ["log, calibration", "filtered back-\nprojection", "sum over energy,\nwindow (drops spectrum)"],
         "low dose / sparse views → denoiser\nsmooths small findings"),
        ("Ultrasound", ["RF channel\ndata", "Beamformed\nRF", "IQ\n(complex)", "8-bit B-mode\n(displayed)"],
         ["beamforming", "demodulation", "envelope, log, 60 dB,\nspeckle filter (drops phase,\nspectrum, statistics)"],
         "operator presets and display\nprocessing vary across scanners"),
        ("PET /\noptical", ["List-mode events\n/ sensor RAW", "Sinograms\n/ demosaiced", "Reconstructed\n/ processed", "Static image\n(SUV / JPEG)"],
         ["binning (drops timing)", "reconstruction /\nISP", "frame averaging,\ntone mapping, compression"],
         "dynamics, time-of-flight and\nsensor noise model are lost"),
    ]
    x0, w, gap, h = 22, 27, 9, 13
    for i, (mod, boxes, arrows, note) in enumerate(rows):
        y = 84 - i * 21
        ax.text(2, y + h / 2, mod, fontsize=8, fontweight="bold", va="center")
        for j, b in enumerate(boxes):
            x = x0 + j * (w + gap)
            shade = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#f0efec"][j]
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", lw=0.6,
                                        ec=MUTED, fc=shade))
            ax.text(x + w / 2, y + h / 2, b, ha="center", va="center", fontsize=6.3)
            if j < 3:
                ax.add_patch(FancyArrowPatch((x + w + 0.6, y + h / 2), (x + w + gap - 0.6, y + h / 2),
                                             arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK2))
                ax.text(x + w + gap / 2, y - 1.2, arrows[j], ha="center", va="top", fontsize=5, color=INK2)
        ax.text(x0 + 4 * (w + gap) - 4, y + h / 2, note, fontsize=5.3, va="center", color=INK2, style="italic")
    # information gradient bar
    ax.annotate("", xy=(x0 + 3 * (w + gap) + w, 97.5), xytext=(x0, 97.5),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
    ax.text(x0, 99, "raw measurement", fontsize=6, color=INK2, va="bottom")
    ax.text(x0 + 3 * (w + gap) + w, 99, "what is archived and read", fontsize=6, color=INK2, va="bottom", ha="right")
    ax.text(90, 5.5, "A radiologist needs the last box; an AI model can read any box.", ha="center", fontsize=6.8,
            color=INK, fontweight="bold")
    ax.text(90, 1.0, "Each arrow can only keep or lose task information (data-processing inequality), so AI trained on "
            "archived images inherits every loss on the way.", ha="center", fontsize=6.3, color=INK)
    save(fig, "fig1")


# ------------------------------------------------------------------ Fig 2: physics + observer
def example_images():
    sys.path.insert(0, f"{ROOT}/code")
    from kspacebench.data import SliceStore, load_split
    from kspacebench.lesions import sample_lesion, insert_lesion
    from kspacebench.fft import ifft2c_np
    from kspacebench.coils import lowres_sens, sense_combine
    from scipy.ndimage import gaussian_filter
    st = SliceStore(f"{ROOT}/data/stores/cc359_gre"); sp = load_split(f"{ROOT}/splits/cc359_gre.json")
    idx = sp["test"]["indices"]; j = idx[len(idx) // 2 + 20]; m = st.meta.iloc[j]
    k = np.array(st.kspace[j]); tissue = np.array(st.tissue[j]); px = (float(m.pixel_y), float(m.pixel_x))
    phys = dict(pixel_mm=px, b0_dir=(float(m.b0_y), float(m.b0_x), float(m.b0_z)), B0=float(m.B0), TE=float(m.TE),
                slice_mm=float(m.get("slice_mm", 1.0)))
    rng = np.random.default_rng(3)
    p = sample_lesion("susceptibility", tissue, px, rng, radius_mm=(3.5, 3.5), dchi_ppm=(1.0, 1.0), signal_loss=(0.4, 0.4), sign=+1)
    q = type(p)(**{**p.to_dict(), "dchi_ppm": -abs(p.dchi_ppm)})
    out = {}
    for name, kk in (("none", k), ("bleed", insert_lesion(k, p, **phys)), ("calc", insert_lesion(k, q, **phys))):
        im = ifft2c_np(kk); c = sense_combine(im, lowres_sens(kk))
        lp = gaussian_filter(c.real, 4) + 1j * gaussian_filter(c.imag, 4)
        out[name] = dict(mag=np.sqrt((np.abs(im) ** 2).sum(0)), phase=np.angle(c * np.exp(-1j * np.angle(lp))))
    return out, (p.cy, p.cx)


def fig2():
    fig = plt.figure(figsize=(180 * MM, 95 * MM))
    gs = fig.add_gridspec(1, 6, left=0.04, right=0.98, top=0.93, bottom=0.58, wspace=0.12)
    gb = fig.add_gridspec(1, 4, left=0.07, right=0.98, top=0.42, bottom=0.08, wspace=0.3)
    try:
        ex, (cy, cx) = example_images()
        h = 16
        sl = (slice(int(cy) - h, int(cy) + h), slice(int(cx) - h, int(cx) + h))
        vmax = np.percentile(ex["none"]["mag"], 99.5)
        for i, (nm, title) in enumerate((("bleed", "Microbleed (Δχ > 0)"), ("calc", "Calcification (Δχ < 0)"))):
            a1 = fig.add_subplot(gs[0, 2 * i]); a2 = fig.add_subplot(gs[0, 2 * i + 1])
            a1.imshow(ex[nm]["mag"][sl], cmap="gray", vmin=0, vmax=vmax); a1.set_title(f"{title}\nmagnitude", fontsize=6.5)
            a2.imshow(ex[nm]["phase"][sl], cmap="RdBu_r", vmin=-0.8, vmax=0.8); a2.set_title("phase", fontsize=6.5)
            for a in (a1, a2):
                a.add_patch(plt.Circle((cx - int(cx) + h, cy - int(cy) + h), 7, fill=False, ec="#eda100", lw=0.7, ls="-"))
                a.set_xticks([]); a.set_yticks([]); a.grid(False)
                for s_ in a.spines.values(): s_.set_visible(False)
            if i == 0:
                panel(a1, "a", x=-0.25, y=1.25)
        d = ex["bleed"]["mag"][sl] - ex["calc"]["mag"][sl]
        a3 = fig.add_subplot(gs[0, 4])
        a3.imshow(d, cmap="RdBu_r", vmin=-0.05 * vmax, vmax=0.05 * vmax); a3.set_title("magnitude difference\n(bleed − calc), ×20", fontsize=6.5)
        dp = ex["bleed"]["phase"][sl] - ex["calc"]["phase"][sl]
        a4 = fig.add_subplot(gs[0, 5])
        a4.imshow(dp, cmap="RdBu_r", vmin=-2, vmax=2); a4.set_title("phase difference\n(bleed − calc)", fontsize=6.5)
        for a in (a3, a4):
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for s_ in a.spines.values(): s_.set_visible(False)
    except Exception as e:  # keep the figure buildable without data access
        print("example images skipped:", e)
    # b: observer predictions
    obs = {k: pd.read_csv(f"{ROOT}/results/observer/{k}.csv") for k in
           ("cc359_bvc", "cc359_susc", "cc359_mass", "m4raw_GRE_bvc_1.2-4") if os.path.exists(f"{ROOT}/results/observer/{k}.csv")}
    titles = {"cc359_mass": "Mass (3 T)", "cc359_susc": "Microbleed (3 T)", "cc359_bvc": "Bleed vs calc. (3 T)",
              "m4raw_GRE_bvc_1.2-4": "Bleed vs calc. (0.3 T, 1.2–4 ppm)"}
    reps = [("mag", "Magnitude", S[0], "o"), ("cplx", "Complex", S[1], "D"), ("mc", "Multi-coil complex", S[2], "^")]
    for i, k in enumerate(["cc359_mass", "cc359_susc", "cc359_bvc", "m4raw_GRE_bvc_1.2-4"]):
        ax = fig.add_subplot(gb[0, i])
        if k not in obs:
            ax.set_title(titles[k] + " (pending)"); continue
        o = obs[k][obs[k].noise == 0]
        for rep, lab, col, mk in reps:
            r = o[o.rep == rep].sort_values("accel")
            ax.plot(r.accel, r.auc_cv, color=col, marker=mk, label=lab, ms=3.5, lw=1.2)
        ax.set_xscale("log", base=2); ax.set_xticks([1, 4, 8, 16]); ax.set_xticklabels(["1", "4", "8", "16"])
        ax.set_ylim(0.45, 1.0); ax.set_title(titles[k]); ax.set_xlabel("Acceleration R")
        if i == 0:
            ax.set_ylabel("Observer AUC (CHO)"); panel(ax, "b", x=-0.3)
        else:
            ax.set_yticklabels([])
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig2")


# ------------------------------------------------------------------ Fig 3: pipeline ladder at full sampling
def _arm_points(ax, d, arms, x_of, y="auroc"):
    for arm in arms:
        v = d[d.arm == arm][y].values
        if len(v) == 0:
            continue
        m, ci = mean_ci(v)
        ax.errorbar(x_of[arm], m, yerr=ci, fmt=ARM_MK[arm], color=ARM_COL[arm], ms=4.5, capsize=0, lw=1.0,
                    mec="white", mew=0.5)
        ax.scatter(np.full(len(v), x_of[arm]) + 0.18, v, s=4, color=ARM_COL[arm], alpha=0.5, lw=0)


def fig3():
    df = load_grid("main_v1")
    arms = ["I-dicom", "I-mag", "I-cplx", "I-mcpn", "K-hybridpn", "K-phys"]
    fig, axs = plt.subplots(1, 5, figsize=(180 * MM, 62 * MM), sharey=True)
    x_of = {a: i for i, a in enumerate(arms)}
    for ax, (tk, title) in zip(axs, TASKS):
        d = df[(df.task == tk) & (df.R == 1) & (df.noise == 0) & (df.motion == 0)] if not df.empty else df
        if not df.empty:
            _arm_points(ax, d, arms, x_of)
        ax.axhline(0.5, color=MUTED, lw=0.6, zorder=0)
        ax.set_title(title.replace(", ", ",\n", 1)); ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(["DICOM", "Mag.", "Complex", "Multi-coil", "k-space (learned)", "k-space (physics)"], fontsize=5.5, rotation=90)
        ax.set_ylim(0.4, 1.0)
    axs[0].set_ylabel("Test AUROC (fully sampled, no added noise)")
    save(fig, "fig3")


# ------------------------------------------------------------------ Fig 4: acceleration x noise
def fig4():
    df = load_grid("main_v1")
    if df.empty:
        print("fig4: no data"); return
    fig, axs = plt.subplots(2, 5, figsize=(180 * MM, 95 * MM), sharex=True, sharey="row")
    for c, (tk, title) in enumerate(TASKS):
        for r, nz in enumerate((0, 2)):
            ax = axs[r, c]
            d = df[(df.task == tk) & (df.noise == nz) & (df.motion == 0)]
            for arm in FIG4_ARMS:
                g = d[d.arm == arm].groupby("R").auroc.agg(["mean", "std", "count"]).reset_index()
                if g.empty:
                    continue
                ax.plot(g.R, g["mean"], color=ARM_COL[arm], marker=ARM_MK[arm], ms=3.6 if arm == "K-phys" else 3.2, lw=1.1,
                        ls=ARM_LS.get(arm, "-"), label=ARM_LABEL[arm], mec="white", mew=0.4)
            ax.axhline(0.5, color=MUTED, lw=0.6, zorder=0)
            ax.set_xscale("log", base=2); ax.set_xticks([1, 4, 8, 16]); ax.set_xticklabels(["1", "4", "8", "16"])
            ax.set_ylim(0.4, 1.0)
            if r == 0:
                ax.set_title(title.replace(", ", ",\n", 1))
            else:
                ax.set_xlabel("Acceleration R")
        axs[0, 0].set_ylabel("AUROC, acquired noise"); axs[1, 0].set_ylabel("AUROC, added noise 2σ₀")
    h, l = axs[0, 4].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.10))
    save(fig, "fig4")


# ------------------------------------------------------------------ Fig 5: learnability (M3) + data efficiency
def fig5():
    fig = plt.figure(figsize=(180 * MM, 70 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1], wspace=0.45)
    # a: same information, different learnability (m4raw T1 mass, R1, 6k steps unless noted)
    ax = fig.add_subplot(gs[0, 0])
    main = load_grid("main_v1"); pan = load_grid("panel_v1")
    allg = pd.concat([main, pan]) if not pan.empty else main
    rows = []
    for tk, title in TASKS:
        d = allg[(allg.task == tk) & (allg.R == 1) & (allg.noise == 0) & (allg.motion == 0) & (allg.frac == 1)]
        for arm in ["I-mag", "I-mc", "I-mcpn", "K-cnn", "K-line", "K-hybrid", "K-hybridpn", "K-phys"]:
            v = d[d.arm == arm].auroc
            if len(v):
                rows.append(dict(task=title, arm=arm, auroc=v.mean()))
    t = pd.DataFrame(rows)
    order = ["I-mag", "I-mc", "I-mcpn", "K-cnn", "K-line", "K-hybrid", "K-hybridpn", "K-phys"]
    lab = {"I-mag": "Magnitude", "I-mc": "Multi-coil (raw phase)", "I-mcpn": "Multi-coil (phase-normalised)",
           "K-cnn": "k-space → CNN", "K-line": "k-space → line transformer", "K-hybrid": "k-space → learned FT",
           "K-hybridpn": "k-space → learned FT + phase norm.", "K-phys": "k-space → fixed physics front end"}
    if not t.empty:
        piv = t.pivot(index="arm", columns="task", values="auroc").reindex(order)[[title for _, title in TASKS]]
        im = ax.imshow(piv.values, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_yticks(range(len(order))); ax.set_yticklabels([lab[o] for o in order])
        ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([c.replace(", ", "\n").replace("Bleed vs calcification", "Bleed vs\ncalcification") for c in piv.columns], fontsize=5.5, rotation=90)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color="white" if v > 0.8 else INK)
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.set_title("AUROC", fontsize=5.5); cb.ax.tick_params(labelsize=5.5)
    panel(ax, "a", x=-0.75)
    # b, c: data efficiency
    fr = load_grid("frac_v1")
    for k, (tk, title) in enumerate([("m4raw_T1_mass", "Mass, 0.3 T T1"), ("cc359_bvc", "Bleed vs calc., 3 T")]):
        ax = fig.add_subplot(gs[0, 1 + k])
        full = main[(main.task == tk) & (main.R == 1) & (main.noise == 0) & (main.motion == 0)] if not main.empty else main
        d = pd.concat([fr[fr.task == tk], full]) if not fr.empty else full
        for arm in ["I-mag", "I-cplx", "I-mcpn", "K-hybridpn"]:
            g = d[d.arm == arm].groupby("frac").auroc.mean().reset_index()
            if len(g):
                ax.plot(g.frac * 100, g.auroc, color=ARM_COL[arm], marker=ARM_MK[arm], ms=3.2, lw=1.1, label=ARM_LABEL[arm],
                        mec="white", mew=0.4)
        ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10", "25", "50", "100"])
        ax.set_ylim(0.4, 1.0); ax.axhline(0.5, color=MUTED, lw=0.6, zorder=0)
        ax.set_title(title); ax.set_xlabel("Training subjects (%)")
        if k == 0:
            ax.set_ylabel("Test AUROC"); panel(ax, "b", x=-0.3)
        else:
            h, l = ax.get_legend_handles_labels()
            ax.legend(h, [x.replace(" transform)", ")") for x in l], frameon=False, fontsize=5.5, loc="center right",
                      bbox_to_anchor=(1.03, 0.55), handlelength=1.3, handletextpad=0.5)
    save(fig, "fig5")


# ------------------------------------------------------------------ Fig 6: cross-modality
def fig6():
    fig = plt.figure(figsize=(180 * MM, 72 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 1.1], wspace=0.36)
    ax = fig.add_subplot(gs[0, 0])
    styles = {("EID-HU", "CHO"): ("Conventional HU image", INK2, "s", "-"),
              ("PCD-bins", "CHO"): ("Energy-bin images", S[1], "D", "-"),
              ("EID-raw", "ideal_SKE_BKE"): ("Raw projections, conventional (ideal)", INK2, "s", ":"),
              ("PCD-bins-raw", "ideal_SKE_BKE"): ("Raw energy-bin projections (ideal)", S[1], "D", ":")}
    for fn, lw_, tag in (("ct_spectral_dhu10-40.csv", 1.3, "10–40 HU"), ):
        fpath = f"{ROOT}/results/xmod/{fn}"
        if not os.path.exists(fpath):
            fpath = f"{ROOT}/results/xmod/ct_spectral.csv"; tag = "40–120 HU"
        if not os.path.exists(fpath):
            continue
        d = pd.read_csv(fpath)
        for (rep, obs), (lab, col, mk, ls) in styles.items():
            r = d[(d.rep == rep) & (d.observer == obs)].sort_values("dose_n0")
            ax.plot(r.dose_n0, r.auc, color=col, marker=mk, ls=ls, ms=3.2, lw=1.1, label=lab, mec="white", mew=0.4)
        ax.set_title(f"CT: iodine vs calcium\n(matched HU, contrast {tag})")
    ax.set_xscale("log"); ax.set_xlabel("Photons per ray, N₀"); ax.set_ylabel("AUC"); ax.set_ylim(0.45, 1.02)
    ax.axhline(0.5, color=MUTED, lw=0.6, zorder=0)
    ax.legend(frameon=False, fontsize=5.3, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    panel(ax, "a", x=-0.3, y=1.12)
    us = f"{ROOT}/results/xmod/us_rf.csv"
    reps = ["RF", "IQ", "ENV", "BMODE", "DISPLAY"]
    rlab = ["RF", "IQ\n(cplx)", "Env.", "B-mode\n8-bit", "Disp-\nlayed"]
    for k, (task, title) in enumerate([("size", "Ultrasound: scatterer size\n(matched echogenicity)"),
                                       ("density", "Ultrasound: scatterer density\n(matched echogenicity)")]):
        ax = fig.add_subplot(gs[0, 1 + k])
        if os.path.exists(us):
            d = pd.read_csv(us); d = d[d.task == task]
            for j, (snr, col, mk) in enumerate([(30, S[0], "o"), (10, S[1], "D"), (0, S[2], "^")]):
                g = d[(d.snr_db == snr) & (d.observer == "CNN")].groupby("rep").auc.agg(["mean", "std"]).reindex(reps)
                ax.errorbar(np.arange(5) + (j - 1) * 0.12, g["mean"], yerr=g["std"], color=col, marker=mk, ms=3.5, lw=1.1,
                            capsize=0, label=f"SNR {snr} dB", mec="white", mew=0.4)
                gl = d[(d.snr_db == snr) & (d.rep == "RF-GLRT")]
                if len(gl):
                    ax.scatter([-0.45], gl.auc, marker="*", s=30, color=col, zorder=5,
                               label="near-ideal on RF" if snr == 30 else None)
        ax.set_xticks(range(5)); ax.set_xticklabels(rlab, fontsize=5.8); ax.set_ylim(0.4, 1.02)
        ax.axhline(0.5, color=MUTED, lw=0.6, zorder=0); ax.set_title(title)
        if k == 0:
            ax.set_ylabel("CNN test AUC"); panel(ax, "b", x=-0.25, y=1.12)
            ax.legend(frameon=False, fontsize=5.5, loc="upper right")
        else:
            panel(ax, "c", x=-0.15, y=1.12)
    save(fig, "fig6")


# ================================================================== Supplementary figures
SCEN_ORDER = ["R1_n0_m0", "R1_n2_m0", "R1_n0_m1", "R4_n0_m0", "R4_n2_m0", "R4_n0_m1", "R8_n0_m0", "R8_n2_m0",
              "R16_n0_m0", "R16_n2_m0"]
SCEN_LAB = {"R1_n0_m0": "R1", "R1_n2_m0": "R1 noise", "R1_n0_m1": "R1 motion", "R4_n0_m0": "R4", "R4_n2_m0": "R4 noise",
            "R4_n0_m1": "R4 motion", "R8_n0_m0": "R8", "R8_n2_m0": "R8 noise", "R16_n0_m0": "R16", "R16_n2_m0": "R16 noise"}
SI_ARMS = ["I-mag", "I-cplx", "I-mcpn", "K-hybridpn", "K-phys", "R-varnet", "J-joint", "R-phys", "J-phys"]


def figS_inputs():
    """Example of every input representation for one 3 T bleed-vs-calcification test sample."""
    sys.path.insert(0, f"{ROOT}/code")
    import torch
    from kspacebench.data import SliceStore, Task, Scenario, TaskDataset, render, load_split
    from kspacebench.models import PhysFrontEnd
    from kspacebench.fft import ifft2c
    st = SliceStore(f"{ROOT}/data/stores/cc359_gre"); sp = load_split(f"{ROOT}/splits/cc359_gre.json")
    t = Task("bleed_vs_calc", dchi_ppm=(0.8, 1.0), radius_mm=(3.5, 4))
    ds = TaskDataset(st, sp["test"]["indices"][300:301], t, Scenario(accel=1), "I-mag", train=False)
    k, lm, y, p = ds.sample_raw(0)
    full = np.ones(k.shape[1], bool)
    dic = render("I-dicom", k, full, 24)["x"][0].numpy()
    cp = render("I-cplx", k, full, 24)["x"].numpy()
    mc = render("I-mcpn", k, full, 24)["x"].numpy()
    ph = PhysFrontEnd(*k.shape[-2:])(ifft2c(torch.from_numpy(k.astype(np.complex64))[None]))[0].numpy()
    panels = [("Raw k-space, coil 1\n(log magnitude)", np.log10(np.abs(k[0]) + 1e-4), "gray", None),
              ("Clinical image\n(DICOM-like)", dic, "gray", None),
              ("Complex image,\nreal part", cp[0], "gray", None),
              ("Complex image,\nimaginary part", cp[1], "RdBu_r", "sym"),
              ("Multi-coil, coil 1,\nimaginary (phase-norm.)", mc[k.shape[0]], "RdBu_r", "sym"),
              ("Physics front end,\nfiltered phase channel", ph[1], "RdBu_r", "sym")]
    fig, axs = plt.subplots(1, 6, figsize=(180 * MM, 42 * MM))
    for ax, (ttl, im, cm, mode) in zip(axs, panels):
        if mode == "sym":
            v = np.percentile(np.abs(im), 99.5); ax.imshow(im, cmap=cm, vmin=-v, vmax=v)
        else:
            ax.imshow(im, cmap=cm, vmin=np.percentile(im, 1), vmax=np.percentile(im, 99.7))
        ax.set_title(ttl, fontsize=6); ax.axis("off")
    for ax in axs[1:]:
        ax.add_patch(plt.Circle((p["cx"], p["cy"]), 9, fill=False, color=S[3], lw=0.8))
    save(fig, "figS_inputs")


def figS_curves():
    """Training loss: representations that hold the information but never start learning."""
    cases = [("cc359_gre", "cc359_susc", "Microbleed, 3 T"), ("m4raw_GRE", "m4raw_GRE_susc", "Microbleed, 0.3 T"),
             ("cc359_gre", "cc359_bvc", "Bleed vs calc., 3 T")]
    arms = ["I-mag", "I-cplx", "I-mcpn", "K-hybridpn", "K-phys"]
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 55 * MM), sharey=True)
    for ax, (st, tk, ttl) in zip(axs, cases):
        for arm in arms:
            f = f"{ROOT}/results/main_v1/{st}/{tk}/R1_n0_m0/{arm}/s0/history.csv"
            if not os.path.exists(f):
                continue
            h = pd.read_csv(f)
            ax.plot(h.epoch / h.epoch.max(), h.train_loss.rolling(3, min_periods=1).mean(), color=ARM_COL[arm], lw=1.0,
                    label=ARM_LABEL[arm])
        ax.axhline(np.log(2), color=MUTED, lw=0.6, ls=":"); ax.text(0.99, np.log(2) + 0.01, "ln 2 (chance)", ha="right",
                                                                    va="bottom", fontsize=5.5, color=INK2)
        ax.axvline(0.4, color=GRID, lw=0.8); ax.set_title(ttl); ax.set_xlabel("Fraction of training")
        ax.set_ylim(0.1, 0.85)
    axs[0].set_ylabel("Training loss (seed 0, R = 1)")
    axs[-1].legend(frameon=False, fontsize=5.5, loc="lower left")
    save(fig, "figS_curves")


def figS_delta(ref="I-dicom"):
    """Ensemble ΔAUROC versus the clinical image for every task, scenario and arm; dots mark BH q < 0.05."""
    d = pd.read_csv(f"{ROOT}/results/main_v1/analysis/delta.csv"); d = d[d.ref == ref]
    arms = [a for a in SI_ARMS + ["F-dicom", "F-varnet", "J-fm"] if a in set(d.arm)]
    fig, axs = plt.subplots(1, 5, figsize=(180 * MM, 82 * MM), sharey=True)
    for ax, (tk, ttl) in zip(axs, TASKS):
        x = d[d.task == tk]
        piv = x.pivot(index="arm", columns="scenario", values="delta").reindex(index=arms, columns=SCEN_ORDER)
        q = x.pivot(index="arm", columns="scenario", values="q_bh").reindex(index=arms, columns=SCEN_ORDER)
        im = ax.imshow(piv.values.T, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
        yy, xx = np.where((q.values.T < 0.05))
        ax.scatter(xx, yy, s=2.5, color=INK, lw=0)
        short = {"I-dicom": "DICOM", "I-mag": "Mag.", "I-cplx": "Cplx", "I-mcpn": "MC", "K-hybridpn": "K-learn",
                 "K-phys": "K-phys", "R-varnet": "R-mag", "J-joint": "J-mag", "R-phys": "R-phase", "J-phys": "J-phase",
                 "F-dicom": "FM", "F-varnet": "R-FM", "J-fm": "J-FM"}
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([short[a] for a in arms], rotation=90, fontsize=5)
        ax.set_yticks(range(len(SCEN_ORDER))); ax.set_yticklabels([SCEN_LAB[s] for s in SCEN_ORDER], fontsize=5.5)
        ax.tick_params(length=0); ax.set_title(ttl.replace(", ", ",\n", 1), fontsize=6.5); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01); cb.set_label(f"ΔAUROC vs {ref}", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    save(fig, f"figS_delta_{ref}")


def figS_frac():
    fr = load_grid("frac_v1"); main = load_grid("main_v1")
    tks = [("m4raw_T1_mass", "Mass, 0.3 T T1"), ("cc359_susc", "Microbleed, 3 T"), ("cc359_bvc", "Bleed vs calc., 3 T")]
    fig, axs = plt.subplots(1, 3, figsize=(150 * MM, 55 * MM), sharey=True)
    for ax, (tk, ttl) in zip(axs, tks):
        full = main[(main.task == tk) & (main.R == 1) & (main.noise == 0) & (main.motion == 0)]
        d = pd.concat([fr[fr.task == tk], full])
        for arm in ["I-mag", "I-cplx", "I-mcpn", "K-hybridpn"]:
            g = d[d.arm == arm].groupby("frac").auroc.agg(["mean", "min", "max"]).reset_index()
            ax.plot(g.frac * 100, g["mean"], color=ARM_COL[arm], marker=ARM_MK[arm], ms=3.2, lw=1.1, label=ARM_LABEL[arm])
            ax.fill_between(g.frac * 100, g["min"], g["max"], color=ARM_COL[arm], alpha=0.12, lw=0)
        ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10", "25", "50", "100"])
        ax.set_ylim(0.4, 1.0); ax.axhline(0.5, color=MUTED, lw=0.6); ax.set_title(ttl); ax.set_xlabel("Training subjects (%)")
    axs[0].set_ylabel("Test AUROC (R = 1)"); axs[-1].legend(frameon=False, fontsize=5.5, loc="lower right")
    save(fig, "figS_frac")


# ------------------------------------------------------------------ Fig SOTA: archived-image pipelines vs raw-data models
ARCHIVED = {1: ["I-dicom", "F-dicom"], 4: ["I-dicom", "F-dicom", "R-varnet", "F-varnet"]}
_SZ = {"*": 70, "P": 45, "X": 40, "d": 40}
RAWDATA = {1: ["I-cplx", "K-phys"], 4: ["I-cplx", "K-phys", "J-joint", "J-phys", "J-fm"]}


def figSOTA():
    """Per task and acceleration: models that can be trained on what the archive keeps (DICOM-like image,
    with a ResNet or a pretrained foundation model, optionally after a state-of-the-art reconstruction) versus
    models that need the raw data (complex image, raw k-space with physics front end, joint reconstruction).
    Points: mean over three seeds; bar: best archived-image pipeline to best raw-data model."""
    df = load_grid("main_v1")
    if df.empty:
        print("figSOTA: no data"); return
    d0 = df[(df.noise == 0) & (df.motion == 0)]
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 72 * MM), sharey=True)
    rows = []
    for ax, R in zip(axs, (1, 4)):
        for yi, (tk, title) in enumerate(TASKS[::-1]):
            d = d0[(d0.task == tk) & (d0.R == R)]
            mean = d.groupby("arm").auroc.mean()
            arch = {a: mean[a] for a in ARCHIVED[R] if a in mean}
            raw = {a: mean[a] for a in RAWDATA[R] if a in mean}
            if not arch or not raw:
                continue
            ba, br = max(arch, key=arch.get), max(raw, key=raw.get)
            col = S[5] if raw[br] > arch[ba] + 0.02 else MUTED
            ax.plot([arch[ba], raw[br]], [yi, yi], color=col, lw=3.2, alpha=0.35, solid_capstyle="round", zorder=1)
            for a, v in arch.items():
                ax.scatter(v, yi + 0.17, marker=ARM_MK[a], s=_SZ.get(ARM_MK[a], 30), color=ARM_COL[a], edgecolor="white", lw=0.4, zorder=3)
            for a, v in raw.items():
                ax.scatter(v, yi - 0.17, marker=ARM_MK[a], s=_SZ.get(ARM_MK[a], 30), color=ARM_COL[a], edgecolor="white", lw=0.4, zorder=3)
            ax.text(1.005, yi, f"{raw[br] - arch[ba]:+.2f}", va="center", ha="left", fontsize=6,
                    color=S[5] if col != MUTED else INK2, transform=ax.get_yaxis_transform())
            rows.append(dict(R=R, task=tk, best_archived=ba, auroc_archived=arch[ba], best_raw=br, auroc_raw=raw[br]))
        ax.axvline(0.5, color=MUTED, lw=0.6, zorder=0)
        ax.set_xlim(0.45, 1.0); ax.set_xlabel("Test AUROC (mean of 3 seeds)")
        ax.set_title("Fully sampled (R = 1)" if R == 1 else "Four-fold undersampled (R = 4)")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(len(TASKS))); axs[0].set_yticklabels([t for _, t in TASKS[::-1]])
    panel(axs[0], "a", x=-0.42); panel(axs[1], "b", x=-0.05)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker=ARM_MK[a], color=ARM_COL[a], mec="white", ms=7 if ARM_MK[a] == "*" else 5.5, label=ARM_LABEL[a])
          for a in ["I-dicom", "F-dicom", "R-varnet", "F-varnet", "I-cplx", "K-phys", "J-joint", "J-phys", "J-fm"]]
    fig.legend(handles=hs, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.13), fontsize=6)
    fig.text(0.5, -0.15, "", ha="center")
    pd.DataFrame(rows).to_csv(f"{ROOT}/results/main_v1/analysis/sota_gap.csv", index=False)
    save(fig, "figSOTA")


if __name__ == "__main__":
    which = sys.argv[1:] or [f"fig{i}" for i in range(1, 7)]
    for w in which:
        if w in globals():
            globals()[w]()
