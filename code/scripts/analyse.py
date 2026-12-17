"""Aggregate a benchmark grid: per-cell AUROCs and paired ΔAUROC against reference arms.

Layout: results/<grid>/<store>/<task_key>/<scenario>/<arm>/s<seed>/{metrics.json, preds_test.csv}.
The test sets are identical across arms and seeds (evaluation sampling uses a fixed seed), so all
comparisons are paired on the same samples.

Outputs in results/<grid>/analysis/:
- auroc_by_seed.csv: one row per run.
- summary.csv: per (task, scenario, arm): mean/sd over seeds, ensemble AUROC (seed-averaged logits)
  and n_seeds.
- delta.csv: per (task, scenario, arm, ref): ensemble ΔAUROC with a subject-cluster bootstrap 95% CI,
  paired DeLong p, bootstrap p, and BH q-values (across all rows of a given ref).

Usage: analyse.py results/main_v1 [--refs I-dicom,I-mag] [--n_boot 2000]
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from kspacebench.stats import delong_paired, bootstrap_delta_auc, benjamini_hochberg

ap = argparse.ArgumentParser(); ap.add_argument("grid")
ap.add_argument("--refs", default="I-dicom,I-mag"); ap.add_argument("--n_boot", type=int, default=2000)
a = ap.parse_args()
out = os.path.join(a.grid, "analysis"); os.makedirs(out, exist_ok=True)

rows, preds = [], {}
for mf in glob.glob(os.path.join(a.grid, "*", "*", "*", "*", "s*", "metrics.json")):
    parts = mf.split(os.sep)
    store, task, scen, arm, seed = parts[-6], parts[-5], parts[-4], parts[-3], parts[-2]
    m = json.load(open(mf))
    rows.append(dict(store=store, task=task, scenario=scen, arm=arm, seed=seed, test_auroc=m["test"].get("auroc"),
                     val_auroc=m["val"].get("auroc"), best_epoch=m.get("best_epoch"),
                     test_auprc=m["test"].get("auprc"), sens90=m["test"].get("sens_at_90spec"), ece=m["test"].get("ece")))
    p = pd.read_csv(os.path.join(os.path.dirname(mf), "preds_test.csv"), dtype={"subject": str}).sort_values("index")
    preds.setdefault((task, scen, arm), []).append(p)
df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("no finished runs under " + a.grid)
df.to_csv(os.path.join(out, "auroc_by_seed.csv"), index=False)


def ensemble(lst):
    base = lst[0][["index", "subject", "label"]].reset_index(drop=True)
    for p in lst[1:]:
        assert (p["index"].values == base["index"].values).all() and (p["label"].values == base["label"].values).all()
    return base.assign(logit=np.mean([p["logit"].values for p in lst], 0))


ens = {k: ensemble(v) for k, v in preds.items()}
summ = df.groupby(["store", "task", "scenario", "arm"]).agg(mean_auroc=("test_auroc", "mean"), sd_auroc=("test_auroc", "std"),
                                                           n_seeds=("seed", "nunique")).reset_index()
summ["ens_auroc"] = [roc_auc_score(ens[(t, s, r)]["label"], ens[(t, s, r)]["logit"]) for t, s, r in zip(summ.task, summ.scenario, summ.arm)]
summ.to_csv(os.path.join(out, "summary.csv"), index=False)

drows = []
for ref in a.refs.split(","):
    for (t, s, r), e in ens.items():
        if r == ref or (t, s, ref) not in ens:
            continue
        b = ens[(t, s, ref)]
        auc1, auc2, d, se, p = delong_paired(e["label"].values, e["logit"].values, b["logit"].values)
        bs = bootstrap_delta_auc(e, b, n_boot=a.n_boot, seed=0)
        drows.append(dict(task=t, scenario=s, arm=r, ref=ref, auroc_arm=auc1, auroc_ref=auc2, delta=d,
                          ci_lo=bs["ci_lo"], ci_hi=bs["ci_hi"], p_delong=p, p_boot=bs["p_boot"],
                          n_seeds_arm=len(preds[(t, s, r)]), n_seeds_ref=len(preds[(t, s, ref)])))
dd = pd.DataFrame(drows)
if not dd.empty:
    dd["q_bh"] = np.nan
    for ref, g in dd.groupby("ref"):
        dd.loc[g.index, "q_bh"] = benjamini_hochberg(g["p_delong"].values)
    dd = dd.sort_values(["task", "scenario", "ref", "delta"], ascending=[True, True, True, False])
    dd.to_csv(os.path.join(out, "delta.csv"), index=False)
print(f"{len(df)} runs, {len(summ)} cells, {len(dd)} comparisons -> {out}")
