# E239 — Is P2's gain on the cleaned sites (+0.051) a property of the sites?

**Status:** SUCCESS (the test ran as designed) · **Verdict: FRAGILE** · **Date:** 2026-12-22 · **Line:** 01_spatial · **Serves:** P2 (JCAA #280),
next round · **Design:** `DESIGN.md`, pushed before the run (3c649a2; note 1 in d9309de) · Critique: C110

**Hypothesis.** The redesign contrast on the 161 cleaned sites (hybrid minus random background, +0.0510 [+0.039, +0.063] over seeds, E236) holds
for the sites, is not produced by the design seeing the test sites, and reflects the quality of the records rather than their number.
**Data.** `data/processed/east_java_sites.geojson` through E236's `clean_sites.py`; E217's rasters, folds and models. No new data.

## Result (AUC on a common uniform background, mean of three algorithms)

| Question | Result | Answer |
|---|---|---|
| Does the design's knowledge of the test sites produce it? | cross-validation, ten seeds: published design +0.0495, design built from training sites only **+0.0528** (9 of 10 positive) | no |
| Does it hold for other sites? (primary) | bootstrap over 0.45° blocks: **+0.030 [−0.051, +0.117]**, 77 % of 373 replicates positive (127 of 500 skipped by the size rule) | not established |
| … over single sites | −0.006 [−0.040, +0.029] | no gain when sites near the training sites are predicted |
| Is it only the smaller sample? | 200 random subsets of 161 from the 378: mean −0.010, highest +0.045; the cleaned set gives +0.054; **0 of 200** reach it | no: it depends on which records are kept |
| Does one area carry it? | without the block that holds **89 of the 161 sites**: **−0.067** (published design −0.061), negative in all five seeds. Without any other block: +0.005 to +0.075 | **yes** |

The block (112.36–112.79° E, 7.40–7.70° S) is the Trowulan and Mount Penanggungan area.
**Post hoc, not in the design** (`03_posthoc_size72.py`): 40 random subsets of 72 cleaned sites give +0.044 on average (34 of 40 positive); 1 of
40 is as low as −0.061 (published design: 0 of 40). So the sign change comes from the area, not from having 72 sites left.
The 217 removed records alone give −0.094: on them the random design does better.

## Conclusion

By the fixed rule the gain is "positive across seeds, not established for the sites". It is a property of a site list in which one area holds 55 %
of the sites. "The hybrid advantage therefore depends on the quality of the presence data" is not supported in that form: it depends on
**which** records are kept, and above all on one area.
**Not affected:** P2's main result, the inflation of the score on the design's own background (54 of 60 cells on the cleaned sites, 240 of 240
synthetic runs), was not tested here and does not rest on this contrast. v0.5 already says that the interval is over seeds, not sites (Limitations).

**Limits.** The common background is uniform; skipped replicates are those that drew the large block's complement badly, so the block interval
describes the replicates that could be scored. One fold scheme (E217b's). 13 blocks is a small number for a block bootstrap.

## For P2's next round (the PI writes the sentences; nothing goes to the editor now — PI, 22 Dec)

| Place in v0.5 | What must change |
|---|---|
| Abstract; §1.2; conclusion: the +0.0510 sentence | leave the abstract, or stand with the site interval and the one-area dependence |
| §3.3 (`sec:presence`): "becomes positive …", "depends on the quality of the presence data" | report the table above; withdraw "quality" as the reason |
| Abstract and §3.3: "Every analysis was therefore repeated on a cleaned subset" | only the main real-data contrasts were repeated (the E007–E013 ladder, the bootstrap and the beta sweep were not) |
| Limitations, item 4 | give the site interval instead of saying that it is missing |

**Files:** `01_site_uncertainty.py` (five parts), `02_summarise.py`, `03_posthoc_size72.py`, `results/*_raw.csv`, `results/summary.json`.
**AI use:** design, code and text by Claude; the PI approved the run and decides what P2 says.
