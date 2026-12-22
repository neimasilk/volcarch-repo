"""E239: verdict quantities of DESIGN.md from results/<part>_raw.csv. usage: python 02_summarise.py"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parent / "results"
ALG = ["maxent", "xgboost", "randomforest"]
out = {}
CON = {"D1": ("Hc", "R0"), "D2": ("Hc", "R1"), "D3": ("Hl", "R0"), "Hl-Hc": ("Hl", "Hc"), "R1-R0": ("R1", "R0")}


def diffs(df, idx):
    p = df.assign(m=df[ALG].mean(axis=1)).pivot_table(index=idx, columns="design", values="m")
    return pd.DataFrame({k: p[a] - p[b] for k, (a, b) in CON.items() if a in p and b in p})


for unit in ("block", "site"):
    f = R / f"boot_{unit}_raw.csv"
    if f.exists():
        d = pd.read_csv(f)
        sk = d[d.design == "skipped"].rep.nunique()
        d = d[d.design != "skipped"]
        x = diffs(d, "rep")
        out[f"boot_{unit}"] = {"replicates": len(x), "skipped": int(sk), "median_oob": float(d.groupby("rep").n_oob.first().median()),
                               **{k: {"mean": round(x[k].mean(), 4), "ci95": [round(v, 4) for v in np.percentile(x[k], [2.5, 97.5])],
                                      "share_positive": round(float((x[k] > 0).mean()), 3)} for k in x}}
        for a in ALG:
            p = d.pivot_table(index="rep", columns="design", values=a)
            v = p["Hc"] - p["R0"]
            out[f"boot_{unit}"][f"D1_{a}"] = {"mean": round(v.mean(), 4), "ci95": [round(q, 4) for q in np.percentile(v, [2.5, 97.5])]}
if (R / "leak_raw.csv").exists():
    d = pd.read_csv(R / "leak_raw.csv")
    x = diffs(d, "seed")
    out["leak_cv_10_seeds"] = {"auc_mean": d.assign(m=d[ALG].mean(axis=1)).groupby("design").m.mean().round(4).to_dict(),
                               **{k: {"mean": round(x[k].mean(), 4), "sd_seeds": round(x[k].std(ddof=1), 4), "positive": f"{int((x[k] > 0).sum())}/{len(x)}"} for k in x}}
if (R / "size_raw.csv").exists():
    d = pd.read_csv(R / "size_raw.csv")
    g = {s: diffs(q, "seed")["D3"] for s, q in d.groupby("set")}
    c = g["clean"].mean()
    out["size"] = {"clean_D3": round(c, 4), "all378_D3": round(g["all"].mean(), 4), "removed217_D3": round(g["removed"].mean(), 4),
                   "subset161_D3_mean": round(g["subset"].mean(), 4), "subset161_sd": round(g["subset"].std(ddof=1), 4), "clean_seed_sd": round(g["clean"].std(ddof=1), 4),
                   "share_of_subsets_reaching_clean": round(float((g["subset"] >= c).mean()), 3), "subset_p95": round(float(g["subset"].quantile(.95)), 4), "n_subsets": len(g["subset"])}
if (R / "block_raw.csv").exists():
    d = pd.read_csv(R / "block_raw.csv")
    x = diffs(d, ["left_out", "n_left_out", "seed"]).groupby(level=[0, 1]).mean().round(4).reset_index()
    out["leave_one_block_out"] = x[["n_left_out", "D1", "D3"]].sort_values("n_left_out", ascending=False).values.tolist()
if "leak_cv_10_seeds" in out and "boot_block" in out:
    d1, lo = out["leak_cv_10_seeds"]["D1"]["mean"], out["boot_block"]["D1"]["ci95"][0]
    out["verdict"] = "WITHDRAWN" if d1 < 0.020 else ("SUPPORTED" if lo > 0 else "FRAGILE")
(R / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
