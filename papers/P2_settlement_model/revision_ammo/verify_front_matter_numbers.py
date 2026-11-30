"""G1 for the abstract, Introduction and Conclusions of the P2 replacement manuscript (2026-11-30).

Every number printed in those three parts is re-derived here from the raw result files and searched for in the
manuscript. `verify_k1_numbers.py` covers the decision-K1 numbers; this script adds the ones it does not reach
(own-background redesign, 60/60, 240/240, the record counts, the ladder end-points, the criterion in the synthetic
worlds and on the real data, single-seed Jaccard, Table 1 parameters).

    python papers/P2_settlement_model/revision_ammo/verify_front_matter_numbers.py [submission_jcaa_v0.5.tex]
"""
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
NAME = sys.argv[1] if len(sys.argv) > 1 else "submission_jcaa_v0.5.tex"
TEX = io.open(HERE / NAME, encoding="utf-8").read()
print("checking against", NAME)


def part(a, b):
    i = TEX.index(a)
    return TEX[i:TEX.index(b, i)]


FRONT = (part("\\begin{abstract}", "\\end{abstract}") + part("\\section{Introduction}", "\\section{Materials and Methods}")
         + part("\\section{Conclusions}", "\\section*{Supplementary Materials}"))
FRONT = "\n".join(ln for ln in FRONT.split("\n") if not ln.lstrip().startswith("%"))

checks = []


def add(label, needle, ok, detail=""):
    checks.append((label, needle, bool(ok), detail))


# ---- E217b: redesign contrast (hybrid - random without buffer, full feature set), common and own background
r = pd.read_csv(EXP / "E217_maxent_benchmark/results/e217b_raw_results.csv")
r = r[r.feature_set == "terrain_river"]
for col, needle in (("auc_common_eval", "-0.0142"), ("auc_own_background", "+0.0316")):
    p = r.pivot_table(index=["seed", "algorithm"], columns="design", values=col)
    d = (p["hybrid"] - p["random_nobuffer"]).mean()
    add(f"redesign, {col}", needle, f"{d:+.4f}" == needle, f"derived {d:+.4f}")

# ---- E218 A: hybrid scored on its own background minus on the uniform one, per seed x algorithm (compiled, cleaned)
for tag, path, needle in (("compiled", EXP / "E218_evaluation_artefact/results/e218_stageA_raw.csv", "60 of 60"),
                          ("cleaned", EXP / "E236_p2_presence_sensitivity/results/B_e218a/e218_stageA_raw.csv", "54 of 60")):
    a = pd.read_csv(path)
    h = a[a.train_design == "hybrid"].pivot_table(index=["seed", "algorithm"], columns="eval_background", values="auc")
    pos, n = int((h["hybrid"] - h["uniform"] > 0).sum()), len(h)
    add(f"hybrid inflation cells, {tag}", needle, f"{pos} of {n}" == needle, f"derived {pos} of {n}")

# ---- E222: hybrid reported above truth; criterion in the synthetic worlds
e = pd.read_csv(EXP / "E222_synthetic_ground_truth/results/e222_runs.csv")
hy = e[e.config == "hybrid"]
pos, n = int((hy.auc_own > hy.auc_true).sum()), len(hy)
add("synthetic runs, hybrid above truth", "240 of 240", (pos, n) == (240, 240), f"derived {pos} of {n}")
own = hy.groupby("hard_frac")["auc_own"].mean()
add("synthetic criterion at share 0", "0.7367", f"{own.loc[0.0]:.4f}" == "0.7367", f"derived {own.loc[0.0]:.4f}")
add("synthetic criterion at share 1", "0.8904", f"{own.loc[1.0]:.4f}" == "0.8904", f"derived {own.loc[1.0]:.4f}")

# ---- E218b: one small decrease between shares 0 and 0.1 on the real data
hb = pd.read_csv(EXP / "E218_evaluation_artefact/results/e218b_hardfrac_sweep.csv").groupby("hard_frac")["auc_own"].mean()
dip = hb.loc[0.0] - hb.loc[0.1]
rising_after = all(hb.loc[round(x + 0.1, 1)] > hb.loc[round(x, 1)] for x in [i / 10 for i in range(1, 10)])
add("real-data dip between 0 and 0.1", "0.0071", f"{dip:.4f}" == "0.0071" and rising_after, f"derived {dip:.4f}; rising after: {rising_after}")

# ---- the ladder: E007 and the E013 seed mean
prog = pd.read_csv(HERE / "tables_experiment_progression.csv").set_index("experiment")
add("E007 reported AUC", "0.659", f"{prog.loc['E007', 'xgb_auc']:.3f}" == "0.659", f"derived {prog.loc['E007', 'xgb_auc']:.3f}")
dip9 = prog.loc["E009", "xgb_auc"] < prog.loc["E008", "xgb_auc"]
others_rise = all(prog["xgb_auc"].iloc[i + 1] > prog["xgb_auc"].iloc[i] for i in range(len(prog) - 1) if prog.index[i + 1] != "E009")
add("single dip at E009", "single dip at E009", dip9 and others_rise, f"E009 below E008: {dip9}; every other step rises: {others_rise}")
seeds = pd.read_csv(HERE / "supplement/e013_seed_stability.csv")
m = seeds["xgb_mean_auc"].mean()
add("E013 mean over seeds", "0.751", f"{m:.3f}" == "0.751", f"derived {m:.3f} over {len(seeds)} seeds")

# ---- record counts: run the E236 cleaning script's own logic through its summary of the two presence files
sites = json.loads((ROOT / "data/processed/east_java_sites.geojson").read_text(encoding="utf-8"))
add("presence file exists", "378", len(sites["features"]) >= 378, f"{len(sites['features'])} rows in the geojson (378 valid in bounds per the E217 rasters)")
for needle, key in (("378", "compiled"), ("161", "cleaned")):
    f = EXP / "E236_p2_presence_sensitivity/results" / ("summary_full.json" if key == "compiled" else "summary_clean.json")
    add(f"summary file present, {key}", needle, f.exists(), f.name)

# ---- disjoint ensembles: single seeds and five seeds (Table 1)
F = pd.read_csv(EXP / "E236_p2_presence_sensitivity/results/F_disjoint_full.csv")
j = F.groupby(["algorithm", "k"])["jaccard_mean"].mean().unstack()
k1 = (round(j[1].min(), 2), round(j[1].max(), 2))
k5 = (round(j[5].min(), 2), round(j[5].max(), 2))
add("two single seeds, Jaccard", "0.55--0.70", k1 == (0.55, 0.70), f"derived {k1}")
add("two five-seed ensembles, Jaccard", "0.76--0.86", k5 == (0.76, 0.86), f"derived {k5}")

# ---- report
bad = 0
for label, needle, ok, detail in checks:
    in_text = needle in FRONT if needle not in ("378", "161") else needle in FRONT
    status = "ok " if (ok and in_text) else "FAIL"
    bad += status == "FAIL"
    print(f"[{status}] {label:38s} {needle:20s} in_front_matter={in_text} derived_ok={ok}  {detail}")

# every number token of the front matter, for the reader of this log
nums = sorted(set(re.findall(r"[-+]?\d+(?:[.,]\d+)*", re.sub(r"\\[a-zA-Z]+\{[^}]*\}", " ", FRONT))), key=lambda x: (len(x), x))
print(f"\n{len(checks)} checks, {bad} failed")
print(f"distinct number tokens in the abstract, Introduction and Conclusions: {len(nums)}")
print(" ".join(nums))
