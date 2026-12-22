# E239 — Is P2's gain on the cleaned sites (+0.051) a property of the sites? Design, fixed before any run

**Date:** 2026-12-22 · **Line:** 01_spatial · **Serves:** P2 (JCAA #280, under review; for the next round) · **PI approval:** 22 Dec
("ya semua"), as an exception to "no new experiment before E237 step 3 is finished".
**Why:** P2 v0.5 calls the cleaned-set redesign contrast (+0.0510 [+0.039, +0.063], E236) a gain. That interval covers seeds, not
sites. An independent read (22 Dec) also asked whether the hybrid design sees the held-out sites. The code says yes: the
environmental distance, the regional quota and the 2-km site buffer are computed from **all** sites, test folds included.

**Known before writing this:** E236's numbers; that the 161 sites fall in 13 blocks of 0.45°, one of which holds 89; fit times. No
contrast below has been computed.

## Quantities (AUC on one common uniform background; mean of MaxEnt, XGBoost, Random Forest; six features)

- **R0** random background, no buffer · **R1** random with the site buffer · **Hc** hybrid, clean: distance, quota and buffer from
  training sites only · **Hl** hybrid as published: from all sites.
- **D1 = Hc − R0** (primary) · D2 = Hc − R1 · D3 = Hl − R0 (the published contrast).

## Parts

1. **Site bootstrap (primary).** 500 replicates: draw the 0.45° blocks with replacement (as E223 B), fit on in-bag sites with
   multiplicity, score out-of-bag sites against a uniform background. A replicate needs ≥ 15 out-of-bag and ≥ 40 distinct in-bag
   sites; skipped ones are counted. 95 % percentile interval. Secondary: the same with single sites as the unit (ignores clustering,
   so it is the optimistic bound).
2. **Leakage.** E217b's cross-validation, ten seeds, all four designs; for Hc and R1 the background is redrawn per fold from
   training-fold sites.
3. **Quality or size?** 200 random subsets of 161 from the 378 compiled records, D3 as published, one seed each; and the same
   one-seed D3 on the cleaned set for ten seeds. Descriptive: D3 on the 217 removed records alone.
4. **One block.** D1 and D3 with each of the 13 blocks left out, five seeds.

## Decision rule

| Verdict | Definition | Consequence for P2 |
|---|---|---|
| **SUPPORTED** | Part 2 D1 ≥ +0.020 and the block interval of D1 excludes 0 | the gain may be stated, with the site interval beside it |
| **FRAGILE** | Part 2 D1 ≥ +0.020, block interval includes 0 | "positive across seeds, not established for the sites"; out of the abstract's main claim |
| **WITHDRAWN** | Part 2 D1 < +0.020 (E236's own threshold) | the gain is reported as largely due to the design seeing the test sites |

Part 3: if ≥ 5 % of the random subsets reach the cleaned set's D3, "depends on the quality of the presence data" is withdrawn as a
statement about quality. Part 4: a sign change when one block is left out is reported in the text.

**Not tested:** own-background inflation (its +0.04 does not rest on this contrast); Table S9's other rows.

## Notes before the full run

1. A smoke run (3 replicates or seeds of Parts 1 and 2, 22 Dec) showed that the fold partition differed between designs, because
   E217b derives it from each design's own background. All designs of a seed now share one partition (presences, evaluation points
   and R0). Whether D3 still reproduces E236's +0.051 is reported. The smoke numbers were seen; no rule was changed.
