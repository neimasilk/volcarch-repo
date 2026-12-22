# E239 — Is P2's gain on the cleaned sites (+0.051) a property of the sites?

**Status:** SUCCESS (the test ran as designed) · **Verdict by the fixed rule: FRAGILE**; a check made afterwards weakens the gain further
(§2) · **Date:** 2026-12-22 · **Line:** 01_spatial · **Serves:** P2 (JCAA #280), next round · **Design:** `DESIGN.md`, pushed before the run (3c649a2;
note 1 in d9309de) · Critiques: C110, C111

**Hypothesis.** The redesign contrast on the 161 cleaned sites (hybrid minus random background, +0.0510 [+0.039, +0.063] over seeds, E236) holds
for the sites, is not produced by the design seeing the test sites, and reflects the quality of the records rather than their number.
**Data.** `data/processed/east_java_sites.geojson` through E236's `clean_sites.py`; E217's rasters, folds and models. No new data.

## 1. As designed (AUC on a common uniform background, mean of three algorithms)

| Question | Result | Reading |
|---|---|---|
| 1. Does it hold for other sites? (primary) | bootstrap over 0.45° blocks: **+0.030 [−0.051, +0.117]**, 77 % of 373 replicates positive; 127 of 500 skipped (85 with too few held-out sites, 42 with too few training sites) | not established |
| … over single sites | −0.006 [−0.040, +0.029] | no gain where test sites lie near training sites |
| 2. Does the design's knowledge of the test sites produce it? | cross-validation, ten seeds: published design +0.0495; design built from training sites only +0.0528 (9 of 10 positive) | no |
| 3. Is it only the smaller sample? | 200 random subsets of 161 from the 378: mean −0.010, highest +0.045; cleaned set +0.054; 0 of 200 reach it | looked like "no"; **withdrawn in §2** |
| 4. Does one block carry it? | without the block that holds 89 of the 161 sites: −0.067 (published design −0.061), negative in all five seeds; without any other block +0.005 to +0.075 | yes |

The block (112.36–112.79° E, 7.40–7.70° S) is the Trowulan and Mount Penanggungan area.

## 2. Found afterwards: the average over folds (post hoc, not in the design)

E217b's cross-validation, used throughout P2, cuts the sorted list of blocks into five folds and averages the five AUCs with **equal weight**. On the
cleaned set the folds hold about **9, 30, 117, 4 and 1** sites. The gain per fold is −0.003, +0.020, +0.008, **+0.109** and **+0.137**: the two
folds with five sites together produce most of the average (`04_posthoc_folds.py`, ten seeds).

| Hybrid minus random, common background | every fold equal (as published) | every **site** equal |
|---|---|---|
| Cleaned set, 161 | +0.054 (10/10 seeds positive) | **+0.013** (7/10) |
| Compiled set, 378 | −0.012 (0/10) | +0.004 (8/10) |
| 60 random subsets of 161 from the 378 | −0.010 | +0.007; **18 of 60 reach the cleaned set's value** |
| Cleaned set without the 89-site block (72 left) | −0.051 (1/10) | −0.033 (0/10) |
| 30 random subsets of 72 cleaned sites | +0.035 (26/30) | +0.013 (20/30) |
| **P2's main result:** hybrid score on its own background minus on the common one, 378 records | +0.037 (10/10) | **+0.041 (10/10)** |
| … cleaned set | +0.034 (9/10) | **+0.055 (10/10)** |

## 3. Conclusion

- The gain on the cleaned sites is **not established**: the site interval includes zero, it depends on one area, and most of it comes from two
  test folds with five sites. With equal weight per site it is +0.013, below the 0.020 that E236 set for calling a contrast present, and no larger
  than what random subsets of the same size often give.
- "The hybrid advantage therefore depends on the quality of the presence data" is **not supported**.
- **P2's main result stands:** the score on the design's own background is inflated on both sets under both weightings. Here it was checked for the
  hybrid design only.

**Limits.** §2 was done after seeing §1 and is labelled so. Even with site weights one fold (113–121 of 161 sites) dominates; a fold scheme balanced by
number of sites was not run. 13 blocks is few for a block bootstrap.

## 4. For P2's next round (the PI writes the sentences; nothing goes to the editor now — PI, 22 Dec)

| Place in v0.5 | What must change |
|---|---|
| Abstract, §1.2, §3.3, conclusion: "+0.0510 [+0.039, +0.063]" as a gain | withdraw as a finding; report the site interval, the fold weights and the one-area dependence |
| §3.3: "depends on the quality of the presence data" | withdraw |
| Abstract and §3.3: "Every analysis was therefore repeated on a cleaned subset" | only the main real-data contrasts were repeated (the E007–E013 ladder, the bootstrap and the beta sweep were not) |
| Methods | say that folds were averaged with equal weight, give the number of sites per fold, and add site-weighted values |
| Limitations, item 4 | give the site interval instead of saying that it is missing |

**Files:** `01_site_uncertainty.py` (five parts), `02_summarise.py`, `03_posthoc_size72.py`, `04_posthoc_folds.py`, `05_posthoc_weighted.py`, `results/`.
**AI use:** design, code and text by Claude; the PI approved the run and decides what P2 says.
