#!/usr/bin/env python
"""
Build the supplementary tables (S1-S6) promised in submission_jcaa_v0.2.tex.

Why this exists: the manuscript's Supplementary Materials section listed six
tables, of which only S1 and S2 had a source file and none had a deliverable.
Promising a reviewer -- one who explicitly asked for reproducibility -- tables
that do not exist is the kind of gap this revision is about. Every table here is
generated from a raw result file, never retyped, so the numbers cannot drift
away from the experiments.

Run from the paper directory:
    python build_supplement.py
then:  pdflatex supplementary_tables_v0.2.tex  (x2)

Round 2 (2026-10-21):  python build_supplement.py v0.3
writes supplementary_tables_v0.3.tex. It adds Tables S7-S8 (E235, from supplement/e235_tables_v03.tex, built by
build_e235_tables.py) and numbers the tables S1-S8 through LaTeX. The v0.2 output printed "Table 1: Table S1."
because the caption text carried its own number. The v0.2 build stays as it was: it is the uploaded record.
"""

import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
REPO = HERE.parent.parent
EXP = REPO / "experiments"
SUP = HERE / "supplement"

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v0.2"
assert VERSION in ("v0.2", "v0.3", "v0.4"), VERSION
OUT = HERE / f"supplementary_tables_{VERSION}.tex"


def fmt(x, nd=3):
    """Fixed-width numeric formatting; blank for missing rather than 'nan'."""
    if pd.isna(x):
        return "---"
    return f"{x:.{nd}f}"


def sgn(x, nd=4):
    """Signed number in math mode, so LaTeX renders a real minus, not a hyphen."""
    if pd.isna(x):
        return "---"
    return f"${x:+.{nd}f}$"


def tx(s):
    """Escape LaTeX specials in data-derived text (design names carry underscores)."""
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_")
            .replace("&", r"\&").replace("%", r"\%").replace("#", r"\#"))


def latex_table(df, caption, label, colfmt=None, note=None, small=True):
    """Emit one booktabs table. df columns are used verbatim as headers."""
    ncol = len(df.columns)
    colfmt = colfmt or ("l" + "c" * (ncol - 1))
    head = " & ".join(str(c) for c in df.columns) + r" \\"
    body = "\n".join(" & ".join(str(v) for v in row) + r" \\" for row in df.values)
    size = r"\small" + "\n" if small else ""
    if VERSION != "v0.2":
        # LaTeX numbers the tables as S1, S2, ... (preamble); the caption text must not repeat the number.
        caption = re.sub(r"^Table S\d+\.\s*", "", caption)
        # v0.3 manuscript gained Table 1 (key terms, 2026-10-22), so every round-1 table number moves up by one;
        # the supplement is a separate PDF and cannot \ref the manuscript, hence the explicit shift.
        # R1 asked for "Section", not the section sign, in table notes too (missed on 2026-10-21).
        shift = lambda s: re.sub(r"Table (\d+) of the manuscript", lambda m: f"Table {int(m.group(1)) + 1} of the manuscript", s)
        caption = shift(caption)
        if note:
            note = shift(note).replace(r"\S", "Section~")
        # Round-2 wording (2026-10-26, ledger C086): no talk of the review or of a "published" result, no idioms.
        for old, new in V03_WORDING:
            caption = caption.replace(old, new)
            note = note.replace(old, new) if note else note
            body = body.replace(old, new)
    notetex = f"\n\\vspace{{2pt}}\n\\footnotesize\\emph{{{note}}}\n" if note else ""
    return f"""
\\begin{{table}}[htbp]
\\centering
{size}\\begin{{tabular}}{{{colfmt}}}
\\toprule
{head}
\\midrule
{body}
\\bottomrule
\\end{{tabular}}{notetex}
\\caption{{{caption}}}
\\label{{{label}}}
\\end{{table}}
"""


# ---------------------------------------------------------------- S1
def table_s1():
    d = pd.read_csv(SUP / "e013_seed_stability.csv").sort_values("seed")
    out = pd.DataFrame({
        "Seed": d["seed"].astype(int),
        "hard\\_frac (realised)": d["hard_frac_actual"].map(lambda v: fmt(v, 3)),
        "XGB AUC": d["xgb_mean_auc"].map(lambda v: fmt(v, 3)),
        "XGB TSS": d["xgb_mean_tss"].map(lambda v: fmt(v, 3)),
        "RF AUC": d["rf_mean_auc"].map(lambda v: fmt(v, 3)),
        "RF TSS": d["rf_mean_tss"].map(lambda v: fmt(v, 3)),
    })
    note = (f"XGBoost AUC across the 20 seeds: min {d.xgb_mean_auc.min():.3f}, "
            f"max {d.xgb_mean_auc.max():.3f}, mean {d.xgb_mean_auc.mean():.3f}. "
            f"Realised hard-negative fraction is consistently near "
            f"{d.hard_frac_actual.mean():.2f}, well above the 0.30 target -- see manuscript "
            r"\S2.3.")
    return latex_table(
        out,
        "Table S1. Seed stability of E013 (the top rung of the reported ladder). "
        "Each row is one background-generation seed; AUC and TSS are means over the "
        "five deterministic spatial-CV folds. Source: "
        r"\texttt{supplement/e013\_seed\_stability.csv}.",
        "tab:s1", note=note)


# ---------------------------------------------------------------- S2
def table_s2():
    d = pd.read_csv(SUP / "e013_blocksize_summary.csv")
    out = pd.DataFrame({
        "Block size": d["block_label"].map(lambda v: tx(str(v).replace("_", " "))),
        "deg": d["block_size_deg"].map(lambda v: fmt(v, 3)),
        "km": d["block_size_km"].map(lambda v: fmt(v, 1)),
        "Runs": d["n_runs"].astype(int),
        "XGB AUC": d["xgb_auc_mean"].map(lambda v: fmt(v, 3)),
        "XGB 95\\% CI": [f"[{fmt(a)}, {fmt(b)}]" for a, b in
                         zip(d.xgb_auc_ci_low, d.xgb_auc_ci_high)],
        "RF AUC": d["rf_auc_mean"].map(lambda v: fmt(v, 3)),
        r"$\Delta$ XGB vs 50 km": d["delta_xgb_auc_vs_50km"].map(lambda v: sgn(v, 3)),
    })
    return latex_table(
        out,
        "Table S2. Block-size sensitivity of E013 under spatial block cross-validation. "
        "The reported result uses the 50 km baseline; performance falls at both 40 km "
        "and 60 km, so the baseline is not a conservative choice. Source: "
        r"\texttt{supplement/e013\_blocksize\_summary.csv}.",
        "tab:s2")


# ---------------------------------------------------------------- S3
def table_s3():
    d = pd.read_csv(EXP / "E217_maxent_benchmark/results/e217b_summary.csv")
    d = d.sort_values(["feature_set", "design", "algorithm"])
    out = pd.DataFrame({
        "Feature set": d["feature_set"].map(tx),
        "Background design": d["design"].map(tx),
        "Algorithm": d["algorithm"].map(tx),
        "AUC (own bg)": d["auc_own"].map(lambda v: fmt(v, 4)),
        "AUC (common bg)": d["auc_common"].map(lambda v: fmt(v, 4)),
        "Own $-$ common": (d["auc_own"] - d["auc_common"]).map(sgn),
    })
    diff = d["auc_own"] - d["auc_common"]
    note = (f"Own-background evaluation exceeds common-background evaluation in "
            f"{int((diff > 0).sum())}/{len(diff)} cells (mean {diff.mean():+.4f}). "
            r"Backgrounds are drawn from a decimated ($\sim$300 m) lattice, so absolute "
            r"levels are not comparable to Table 3 of the manuscript; the interpretable "
            r"quantities are the within-table contrasts (manuscript \S2.6).")
    return latex_table(
        out,
        "Table S3. E217 common-background benchmark: every background design and "
        "feature set scored both on its own background and on a shared evaluation "
        "background, under identical spatial-block folds. This is the comparison the "
        "reviewer's Maximum Entropy request made possible. Source: "
        r"\texttt{E217\_maxent\_benchmark/results/e217b\_summary.csv}.",
        "tab:s3", note=note)


# ---------------------------------------------------------------- S4
def table_s4():
    d = pd.read_csv(EXP / "E218_evaluation_artefact/results/e218_stageA_auc_matrix.csv")
    d = d.sort_values(["algorithm", "train_design"])
    out = pd.DataFrame({
        "Algorithm": d["algorithm"].map(tx),
        "Trained on": d["train_design"].map(tx),
        "Eval: uniform": d["uniform"].map(lambda v: fmt(v, 4)),
        "Eval: tgb": d["tgb"].map(lambda v: fmt(v, 4)),
        "Eval: hybrid": d["hybrid"].map(lambda v: fmt(v, 4)),
        "Eval: stratified": d["stratified"].map(lambda v: fmt(v, 4)),
    })
    note = ("Read down the columns, not across the rows. Within any single evaluation "
            "background, the hybrid-trained model does not lead; it leads only in the "
            "column that is its own background (hybrid). That column-versus-row "
            "asymmetry is the evaluation artefact.")
    return latex_table(
        out,
        "Table S4. E218 own- versus common-background matrix: three training designs "
        "(rows) each scored against four evaluation backgrounds (columns), mean over "
        "20 seeds, identical folds throughout. Source: "
        r"\texttt{E218\_evaluation\_artefact/results/e218\_stageA\_auc\_matrix.csv}.",
        "tab:s4", note=note)


# ---------------------------------------------------------------- S5
def table_s5():
    d = pd.read_csv(EXP / "E222_synthetic_ground_truth/results/e222_runs.csv")
    g = (d.groupby(["config", "algorithm"])
           .agg(n=("auc_own", "size"),
                auc_own=("auc_own", "mean"),
                auc_true=("auc_true", "mean"),
                jaccard=("map_jaccard", "mean"))
           .reset_index())
    g["gap"] = g["auc_own"] - g["auc_true"]
    out = pd.DataFrame({
        "Background config": g["config"].map(tx),
        "Algorithm": g["algorithm"].map(tx),
        "$n$ runs": g["n"].astype(int),
        "Reported AUC": g["auc_own"].map(lambda v: fmt(v, 4)),
        "True AUC": g["auc_true"].map(lambda v: fmt(v, 4)),
        "Reported $-$ true": g["gap"].map(sgn),
        "Map Jaccard": g["jaccard"].map(lambda v: fmt(v, 4)),
    })
    gap_all = d["auc_own"] - d["auc_true"]
    note = (f"Across all {len(d)} synthetic runs the reported value exceeds the truth in "
            f"{int((gap_all > 0).sum())}/{len(gap_all)} cases "
            f"({100 * (gap_all > 0).mean():.1f}\\%), median {gap_all.median():+.3f}, "
            f"minimum {gap_all.min():+.3f}. The published ladder gain under examination "
            r"was $+0.092$.")
    return latex_table(
        out,
        "Table S5. E222 synthetic worlds of known ground truth: reported AUC (scored on "
        "the design's own background) against true AUC (scored against the known "
        "intensity surface), averaged within background configuration and algorithm. "
        r"Source: \texttt{E222\_synthetic\_ground\_truth/results/e222\_runs.csv}.",
        "tab:s5", note=note)


# ---------------------------------------------------------------- S6
def table_s6():
    """Design matrix of the refutation suite, extending the covariate-inclusion table of the main text.

    Ledger C096 (2026-11-13; rebuilt 2026-11-30): the rows used to be typed by hand and four contradicted the result
    files. Seeds or worlds, algorithms, designs and evaluation backgrounds are now READ FROM THE CSVs. Two columns
    cannot be read from them and are set from the scripts, checked on 2026-11-30:
      - feature set: E218, E218b, E220, E221, E222 and E223 use base.FULL_COLS = the terrain+river set
        (E218 01_artefact_robustness.py l. 52; E222 01_synthetic_truth.py l. 45); E217/E217b run both sets
        (01_maxent_benchmark.py l. 83, column feature_set);
      - evaluation background where the file has a single AUC column: E217 own; E218 B uniform (stage_b, l. 250);
        E218 D own and common on the ~150 m lattice, XGBoost only (stage_d, l. 300-315).
    E222 uses the real covariate grid with synthetic presences (not "synthetic covariates", as the old row said);
    its "quota" design is hybrid with a hard-negative share of 0.0 (02_world_c_regional_bias.py l. 14).
    """
    R = lambda rel: pd.read_csv(EXP / rel)
    ALG = {"maxent": "MaxEnt", "xgboost": "XGB", "randomforest": "RF"}

    def algs(df):
        return ", ".join(ALG[a] for a in ("maxent", "xgboost", "randomforest") if a in set(df["algorithm"]))

    def shares(df):
        v = sorted(df.loc[df["hard_frac"] >= 0, "hard_frac"].unique())
        return v

    e217 = R("E217_maxent_benchmark/results/e217_raw_results.csv")
    e217b = R("E217_maxent_benchmark/results/e217b_raw_results.csv")
    a = R("E218_evaluation_artefact/results/e218_stageA_raw.csv")
    b = R("E218_evaluation_artefact/results/e218_stageB_blocksize.csv")
    c = R("E218_evaluation_artefact/results/e218_stageC_dissimilarity.csv")
    d = R("E218_evaluation_artefact/results/e218_stageD_decimation.csv")
    hb = R("E218_evaluation_artefact/results/e218b_hardfrac_sweep.csv")
    e220 = R("E220_wrong_direction_selection/results/e220_sweep.csv")
    e221 = R("E221_seed_ensemble_stability/results/e221_turnover_pairs.csv")
    e222 = R("E222_synthetic_ground_truth/results/e222_runs.csv")
    e222c = R("E222_synthetic_ground_truth/results/e222c_runs.csv")
    e222d = R("E222_synthetic_ground_truth/results/e222d_runs.csv")
    e223a = R("E223_statistical_robustness/results/e223a_equivalence_ci.csv")
    e223b = R("E223_statistical_robustness/results/e223b_block_bootstrap.csv")
    e223c = R("E223_statistical_robustness/results/e223c_maxent_beta.csv")
    e224 = R("E224_road_feature_tgb/results/e224_runs.csv")

    assert set(e217["feature_set"]) == {"terrain", "terrain_river"} == set(e217b["feature_set"])
    assert set(e217["background"]) == {"random", "tgb", "hybrid"}
    assert set(e217b["design"]) == {"random_buffered", "random_nobuffer", "tgb", "hybrid"}
    assert set(a["eval_background"]) == {"uniform", "tgb", "hybrid", "stratified"}
    assert "algorithm" not in d.columns and len(d) == d["seed"].nunique() * d["train_design"].nunique()
    n221 = len(set(e221["seed_i"]) | set(e221["seed_j"]))
    for df in (e222, e222c, e222d):
        assert set(df["config"]) == {"random", "tgb", "hybrid"} and shares(df) == [0.0, 0.3, 0.7, 1.0]
    assert set(e224["arm"]) == {"no_road", "with_road"} and set(e224["config"]) == {"random", "tgb"}
    assert set(e223a["n"]) == {20}
    hf = lambda df: (f"hybrid, hard-negative share {df['hard_frac'].min():.1f}--{df['hard_frac'].max():.1f} "
                     f"({df['hard_frac'].nunique()} values)")
    syn = "random, tgb, hybrid at shares 0.0 (quota only), 0.3, 0.7, 1.0"
    both = "terrain; terrain+river"
    full = "terrain+river"
    rows = [
        ("E217", both, "no", "random, tgb, hybrid", "own", f"{e217['seed'].nunique()} seeds", algs(e217)),
        ("E217b", both, "no", "random (buffered), random (no buffer), tgb, hybrid", "own + common",
         f"{e217b['seed'].nunique()} seeds", algs(e217b)),
        ("E218 A", full, "no", "random, tgb, hybrid", "uniform, tgb, hybrid, stratified",
         f"{a['seed'].nunique()} seeds", algs(a)),
        ("E218 B", full, "no", "random, tgb, hybrid",
         f"uniform; block sizes {', '.join(sorted(b['block'].unique()))}".replace("~", r"$\sim$"),
         f"{b['seed'].nunique()} seeds", algs(b)),
        ("E218 C", full, "no",
         f"{c['zdist_target'].nunique()} bands of environmental distance from the sites "
         f"(target $z$ {c['zdist_target'].min():.2f}--{c['zdist_target'].max():.2f})",
         "own + common", f"{c['seed'].nunique()} seeds", algs(c)),
        ("E218 D", full, "no", "random, tgb, hybrid", r"own + common ($\sim$150 m lattice)",
         f"{d['seed'].nunique()} seeds", "XGB"),
        ("E218b", full, "no", hf(hb), "own + common", f"{hb['seed'].nunique()} seeds", algs(hb)),
        ("E220", full, "no", hf(e220), "own + common", f"{e220['seed'].nunique()} seeds", algs(e220)),
        ("E221", full, "no", "random, tgb, hybrid", "none: maps trained on all presences; top-decile agreement",
         f"{n221} seeds", algs(e221)),
        ("E222 (worlds A, B)", full + "; synthetic presences on the real grid", "no", syn, "own + known truth",
         f"{e222['world'].nunique()} worlds $\\times$ {e222['surface'].nunique()} surfaces", algs(e222)),
        ("E222c, E222d (worlds C, D)", full + "; synthetic presences on the real grid", "no", syn, "own + known truth",
         f"{e222c['world'].nunique()} worlds each", algs(e222c)),
        ("E223 A", full, "no", "random, tgb, hybrid (the E218 A runs)", "uniform, tgb, hybrid, stratified",
         f"{int(e223a['n'].iloc[0])} seeds (paired)", algs(e223a)),
        ("E223 B", full, "no", "random, tgb, hybrid", "out-of-bag sites of a presence-block bootstrap",
         f"{e223b['replicate'].nunique()} usable replicates", algs(e223b)),
        ("E223 C", full, "no", "random, tgb, hybrid",
         "uniform; MaxEnt $\\beta$ " + ", ".join(f"{x:g}" for x in sorted(e223c['beta'].unique())),
         f"{e223c['seed'].nunique()} seeds", "MaxEnt"),
        ("E224", full + r" $\pm$ \texttt{road\_dist}; synthetic presences", r"\textbf{yes}, in one of the two groups",
         "random, tgb", "own + known truth", f"{e224['world'].nunique()} worlds $\\times$ {e224['arm'].nunique()} groups",
         algs(e224)),
    ]
    out = pd.DataFrame(rows, columns=[
        "Exp.", "Feature set", r"\texttt{road\_dist} a feature?",
        "Background designs", "Evaluation background", "Seeds or worlds", "Algorithms"])
    note = (r"\texttt{road\_dist} is a training feature in E224 only, in one of its two groups, because withholding "
            "it was the explanation under test; the test failed (main text, Section 3.6). Everywhere else it builds "
            "the background and is not a predictor, as in E007--E013. Seeds or worlds, algorithms, designs and "
            "evaluation backgrounds are read from the result files; feature sets are those set in the analysis scripts.")
    tex = latex_table(
        out,
        "Table S6. Per-experiment design matrix for the refutation suite E217--E224, "
        "extending Table 2 of the manuscript.",
        "tab:s6", colfmt="p{2.5cm}p{3.4cm}p{2.1cm}p{5.3cm}p{4.6cm}p{2.6cm}p{2.6cm}", note=note)
    # Fifteen rows of wrapped cells: smaller type and tighter columns keep the table on one landscape page, and the
    # note starts its own paragraph (otherwise its first word is set beside the table).
    tex = tex.replace("\\small\n\\begin{tabular}", "\\footnotesize\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}", 1)
    tex = tex.replace("\\end{tabular}\n\\vspace{2pt}", "\\end{tabular}\n\n\\vspace{2pt}", 1)
    return tex


V03_WORDING = [
    ("(the top rung of the reported ladder)", "(the last of the seven experiments E007--E013)"),
    (" This is the comparison the reviewer's Maximum Entropy request made possible.", ""),
    ("The published ladder gain under examination was $+0.092$.",
     "The reported gain from E007 to E013 (seed mean) was $+0.092$."),
    (r"\texttt{hard\_frac} dial", r"\texttt{hard\_frac} 0.0--1.0"),
    ("of the manuscript", "of the main text"),
    ("see manuscript Section", "see the main text, Section"),
    ("(manuscript Section", "(main text, Section"),
]


def main_v03():
    """v0.3: S1-S6 as in v0.2 (numbers unchanged), S7-S8 from E235, LaTeX numbering, R1's "Section" rule."""
    parts = [table_s1(), table_s2(), table_s3(), table_s4(), table_s5(), table_s6()]
    e235 = SUP / "e235_tables_v03.tex"
    assert e235.exists(), "run build_e235_tables.py first"
    e236 = SUP / "e236_table_v03.tex"
    assert e236.exists(), "run build_e236_table.py first"  # Table S9, decision K1 (2026-11-02)
    doc = r"""% Supplementary tables for JCAA #280, round-2 revision (v0.3).
% GENERATED by build_supplement.py v0.3 -- do not edit by hand; edit the script and re-run.
% Changed from v0.2 (mechanical, 2026-10-21): tables numbered S1-S8 by LaTeX; "\S2.6" -> "Section 2.6";
% "published" -> "original" (P2 was never published); S7-S8 added. The PI kept the factual S7-S8 captions and
% this intro as they stand (2026-10-22, writing session 4, part 1).
\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[a4paper, margin=2.2cm, landscape]{geometry}
\usepackage{booktabs}
\usepackage{array}
\usepackage{amsmath}
\usepackage{longtable}
\renewcommand{\thetable}{S\arabic{table}}

\title{Supplementary Tables\\
\large An Evaluation Artefact in Presence--Background Archaeological Modelling:\\
Evidence from East Java and a Corrected Comparison Protocol}
\author{}
\date{}

\begin{document}
\maketitle
\vspace{-2.2cm}

\noindent
Every table below is generated directly from the raw result files by
\texttt{build\_supplement.py} (Tables S1--S6), \texttt{build\_e235\_tables.py} (Tables S7--S8) and
\texttt{build\_e236\_table.py} (Table S9), which are included in the code repository cited in the Data
Availability statement of the main text. No value is retyped.
Tables S3--S6 describe the refutation suite (E217--E224); backgrounds there are drawn from a decimated raster
lattice rather than by continuous rejection sampling, so absolute AUC levels are not directly comparable with the
original E007--E013 pipeline; the interpretable quantities are the within-experiment contrasts (main text,
Section~2.6). Tables S7--S8 give the elevation control of Section~3.10 (E235). Table S9 gives the same real-data
quantities on the cleaned presence set as on the compiled records (Section~3.3, E236).

""" + "\n".join(parts) + "\n\\clearpage\n" + e235.read_text(encoding="utf-8") + "\n\\clearpage\n" + e236.read_text(encoding="utf-8") + r"""
\end{document}
"""
    OUT.write_text(doc, encoding="utf-8")
    print(f"wrote {OUT}  ({len(doc.splitlines())} lines, 9 tables)")


def main():
    if VERSION in ("v0.3", "v0.4"):  # v0.4 (2026-11-30): Table S6 read from the CSVs (C096); Table S9 row (C099)
        return main_v03()
    parts = [table_s1(), table_s2(), table_s3(), table_s4(), table_s5(), table_s6()]

    doc = r"""% Supplementary tables for JCAA #280 revision v0.2.
% GENERATED by build_supplement.py -- do not edit by hand; edit the script and re-run.
\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[a4paper, margin=2.2cm, landscape]{geometry}
\usepackage{booktabs}
\usepackage{array}
\usepackage{amsmath}
\usepackage{longtable}

\title{Supplementary Tables\\
\large An Evaluation Artefact in Presence--Background Archaeological Modelling:\\
Evidence from East Java and a Corrected Comparison Protocol}
\author{}
\date{}

\begin{document}
\maketitle
\vspace{-2.2cm}

\noindent
Every table below is generated directly from the raw result files by
\texttt{build\_supplement.py}, which is included in the code repository cited in the
manuscript's Data Availability statement. No value is retyped. Tables S3--S6 describe the
refutation suite (E217--E224); backgrounds there are drawn from a decimated raster lattice
rather than by continuous rejection sampling, so absolute AUC levels are not directly
comparable with the published E007--E013 pipeline --- the interpretable quantities are the
within-experiment contrasts. This is stated in the manuscript at \S2.6.

""" + "\n".join(parts) + r"""
\end{document}
"""
    OUT.write_text(doc, encoding="utf-8")
    print(f"wrote {OUT}  ({len(doc.splitlines())} lines, 6 tables)")


if __name__ == "__main__":
    main()
