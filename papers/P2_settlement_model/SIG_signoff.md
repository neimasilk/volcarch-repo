# SIG sign-off — P2 / JCAA #280 revision v0.2

# ROUND 2 (revision v0.3) — 2026-11-02 — run by Claude; PI signs G16 and the decision

**✅ UPLOADED 2026-11-02 ~10:35 WIB** (PI: "Unggah sekarang", before the editor's answer). **Decision at upload: 🟢 GO** (was CONDITIONAL GO) — upload once A1–A5 of `UPLOAD_R2_CHECKLIST.md` are ✅ (PI approves the letter; PI
reads the three line-156 papers; Go Frendi approves; editor's answer or 9 Nov; commit + push). No gate is RED.

| Gate | State | Evidence |
|---|---|---|
| **G1** re-derivation | 🟢 | `verify_k1_numbers.py` 39/39; `verify_headline_numbers.py` 64 checks, the same 4 known mismatches (all withdrawn claims K5/K6/K7/INT-1, none printed); independent reads 26 Oct (adversarial, whole text) and 2 Nov (changed passages): no numeric mismatch |
| **G1-bis** units / direction / uploaded file | 🟢 (file check at upload) | Units: 378 rows = 335 coordinates; sources 279 OSM / 71 id-Wikipedia / 14 en-Wikipedia / 14 Wikidata; ~⅓ not sites (C081) → E236 cleaned set (161) reported beside the compiled set (K1). C091: source text, licences, Figures 1 and 5 now match the data. Direction: redesign −0.014 compiled vs +0.051 cleaned stated with signs. Uploaded-file check = G12 after upload |
| **G2** domain sanity | 🟢 | (1) Borobudur/Prambanan/Mendut/Sewu/Kalasan/Plaosan are Central Javanese, Besakih Balinese → removed by the cleaning rule. (2) Southern Mountains = Eocene–Miocene arc (Smyth 2008) → stated, "not non-volcanic". (3) East Java's record is dominated by the 8th–15th c. Hindu–Buddhist period (Singhasari, Majapahit, Brantas valley) → standard. (4) Heritage office: BPCB became Balai Pelestarian Kebudayaan Wilayah XI in 2022 (Permendikbudristek 33/2022) → **fixed 2 Nov** (P6). (5) Penanggungan, Arjuno-Welirang, Kelud etc. are Quaternary centres in the canonical 30-volcano file → yes |
| **G3** canonical data | 🟢 | `volcanoes_java_full.csv` (30; 13 in bounds); presences `east_java_sites.geojson` through E217's loader; cleaned set through E236's frozen `clean_sites.py` |
| **G4** circularity | 🟢 | Robust-core density uses the training sites → stated as "spatial consistency, not independent validation" (§3.8) |
| **G5** equifinality | 🟢 | TGB null reported as unexplained (E224 failed); elevation vs volcanic not separable above ~1,000 m (E235) and no direction claimed below |
| **G6** counter-evidence | 🟢 | E236's failed claim A (+0.051 on cleaned sites) is in the abstract, §3.3 and the Conclusions |
| **G7** reproducibility | 🟡 → 🟢 after push | Figures `build_v03_figures.py`, `build_v03_figures_r2.py`; supplement `build_supplement.py v0.3` + `build_e236_table.py`; checks `verify_k1_numbers.py`, `verify_headline_numbers.py`. E236's ten-seed extension and today's edits are **not yet pushed** (A5) |
| **G8** overstatement | 🟢 | Grep of always/never/none/all-N/prove: every hit carries a count or a scope (lines 61, 208–209, 272, 441–448, 542, 610, 619); §4.4 density ratio scoped to both sets 2 Nov (P7); "pre-registered" scoped (§2.6, §3.5 fixed 2 Nov, P5) |
| **G9** cross-model review | 🟢 | Adversarial read 26 Oct (C081–C089, all closed); independent read of the K1 passages 2 Nov; independent check of the response letter 2 Nov (see the line below when it returns) |
| **G10** domain review | 🟢 PI 2 Nov: "sesuai rekomendasi" (method venue) | JCAA is treated as a **method** venue (line 01 contract: "computational archaeology"), where G10 is recommended, not required; two rounds of JCAA peer review have read the domain content. Route S step 1 done for the five domain claims under G2. Steps 2–3 (a venue-specialist AI read; a sentence in the manuscript saying no domain specialist read it) **not done**. If the PI classes JCAA as an archaeology venue, add that sentence before the freeze |
| **G11** non-numeric claims | 🟢 | Causal wording on the artefact mechanism rests on E218/E222; the volcano/elevation reading downgraded to "cannot be separated" / "no direction" |
| **G12** re-download | 🟢 2 Nov | Server copies (10667–10669) rewritten to mPDF 8.3.1; pages, normalised text (SHA1) and renders identical (max pixel diff 1/255 at 200 dpi on figure pages) |
| **G13** WIP | 🟢 | A revision of a manuscript already counted (P2 + P8 in review); no new submission |
| **G14** rest | 🟢 (D2 option b) | PI chose (20 Oct) an independent adversarial read + G1 instead of a 14-day rest; done 26 Oct and 2 Nov. Freeze ≤ 9 Nov |
| **G15** venue + zero cost | 🟡 PI exception | `VENUE.md` (G15 template); live rules re-checked 2 Nov (11,500 words incl. refs, abstract ≤ 300, APC £651, waiver via Comments to the Editor). Cost: **PI exception 2026-10-21** (waiver applied for on acceptance; otherwise funded by the PI) |
| **G16** authorial voice | 🟢 PI-signed exception 2 Nov ("ok, silahkan sesuai rekomendasi"); editor asked | New passages of sessions 1–3 written by the PI in Indonesian and translated; the abstract, conclusions and K1 restatements drafted by Claude **at the PI's request** ("kamu saja yg menuliskan … karena saya tidak paham bahasa aslinya", 2 Nov). Declared in the AI statement; the editor was asked on 2 Nov whether the authors must rewrite Methods/Results/Discussion. **PI signs:** ✅ 2026-11-02 (in the session: approved the letter, read the three papers, "ok, silahkan sesuai rekomendasi") |

Length: 11,234 words after C092 (whole PDF, line numbers removed; v0.2 by the same method 8,422); abstract 282; 6 keywords; 37 pp.
Letter check (G9, 2 Nov): independent reader, ~40 of 50 statements TRUE; two errors in the letter (E217/E219 designs; "in line with the journal's policy"), overstatements, and four manuscript inconsistencies → all verified and fixed the same day (ledger **C092**, log P8–P14); letter rewritten (6 pp.). After the fixes: 39/39, 4 known; length **11,234**. **Re-trace the letter once more if the manuscript changes again.**

---

# ROUND 1 (revision v0.2)

## ⚠ 2026-08-10 ADDENDUM — what this sign-off missed, and the gate that should exist

**Decision unchanged: 🟢 GO.** But the comprehensive pre-submission review of 2026-08-10 found
**13 problems that this 9/9 GREEN sign-off did not catch, four of them blocking.** They are recorded
here rather than quietly fixed, because the pattern is the point.

**All four blockers were non-numerical claims:**

| Blocker | Why G1–G10 could not see it |
|---|---|
| AI Disclosure asserted the AI did not contribute to research design — contradicted by the archived pre-registrations in the **public** repo the paper's own Data Availability statement points to | G1 verifies numbers against raw files. It has no notion of a claim about process. |
| Supplementary Tables S3–S6 were promised in the manuscript and did not exist in any form | No gate checks that a promised deliverable exists. |
| The Response to Reviewers still carried "DRAFT prepared by Claude Code / NOT SENT / sign-off pending" | No gate reads the covering documents as an editor would. |
| Data Availability claimed an MIT licence with no `LICENSE` file in the repo | No gate checks external-facing factual claims. |

Three further findings were substantive and are worth recording: R1's "not entirely novel" objection
applied **more** strongly to the replacement claim and the bibliography engaged none of the closest
prior art (fixed: six Crossref-verified ENM references, §1.3 rewritten); two miscitations sat in the
two most load-bearing prior-work sentences (`georganos2021`, `jimenez2020`); and **Table 4 mixed
best-run with seed-average estimators inside the very paragraph that corrects mixing evaluation
backgrounds** (fixed: gaps recomputed to +0.251/+0.170/+0.105, disclosed to the editor).

> **Proposed G11 for `docs/SUBMISSION_INTEGRITY_GATE.md` — the non-numerical claim gate.**
> Before submission, verify every *non-numerical* external claim the manuscript makes: AI/authorship
> disclosure against the actual record, licence claims against the licence file, data/code
> availability against what is actually published, and every promised supplementary item against a
> file that exists. A numbers-only gate reports GREEN on a package that would embarrass the authors.

**Post-review state (2026-08-10):** manuscript 29 pp, 0 errors, 0 undefined citations, 0 overfull;
supplement 5 pp / 6 tables; G1 re-run = 64 checks, 4 mismatches (exactly the withdrawn K5/K6/K7/G1c);
G8 clean. Remaining before submission: `git push`, portal upload — both PI.

---

# Original sign-off — 2026-08-05 — run by Claude

**DECISION: 🟢 GO on the manuscript's integrity.** All 9 gates GREEN — G9 (adversarial cross-model
review, completed 2026-08-05) refuted **no** claim; every headline number reproduced from raw CSVs;
its 3 phrasing risks were tightened and re-verified (A8/A9 added). **B1 (co-author sign-off) was
resolved by the PI on 2026-08-05** — the submission is no longer held by authorship approval.

This sign-off **replaces** `SIG_signoff.md` (3 Aug NO-GO). The 3 Aug NO-GO's dominant blocker was
"the manuscript does not exist"; that blocker is gone. The 5 Aug knowledge-base review's blockers
(figures, ENM citations, Table 4 hole, tautology definitions, abstract) were all closed in this
session (see JOURNAL 2026-08-05).

---

## Gate readout

| Gate | 3 Aug | 5 Aug (this run) | Basis |
|---|---|---|---|
| **G1** re-derivation | 🟡 unproven | 🟢 **GREEN** | `verify_headline_numbers.py` re-run 2026-08-05: **64 checks, 60 OK, 4 mismatch** — all four are the *withdrawn* claims the manuscript explicitly corrects (K5, K6, K7, G1c). A7/A8/A9 added (S1 patch + G9 tightening) and passing. |
| **G2** domain-sanity | 🔴 not run | 🟢 **GREEN** | 5 new domain questions for the reframed methods paper, answered against the final prose: `revision_ammo/SIG_G2_DOMAIN_20260805.md`. All pass on the manuscript's own disclosures (Q1 fixed-background robustness via the E218 matrix; Q2 "always" scoped to both sweeps; Q3 selection-criterion framing disclosed; Q4 synthetic-transfer limits in Limitations 1/3/4; Q5 K4 discipline intact). |
| **G3** canonical data | 🟡 unproven | 🟢 **GREEN** | Text carries the 13-centre list and ρ = −0.281 (§3.8); the study-area map (Figure 1) now labels all 13 canonical centres inside 111–115°E (INT-1 visible, not just asserted). |
| **G4** circularity | 🟢 | 🟢 **GREEN** | Unchanged — the paper's subject *is* a circularity; it is named, measured (60/60 own-background inflation) and placed in the title position. |
| **G5** equifinality | 🟡 prose-conditional | 🟢 **GREEN** | The TGB null is reported as **unexplained** (§3.5); E224 (the failed manipulation) is disclosed; the road_dist–river_dist (+0.49) test limitation is disclosed; the secondary-metric reinterpretation is explicitly refused. The one gate that could flip RED on editing stayed intact. |
| **G6** counter-evidence foregrounded | 🟢 | 🟢 **GREEN** | The paper is the disconfirmation of its own published claim; E224 disconfirms our own replacement explanation; INT-1, INT-4, the non-reproducing ρ and K1–K7 are all disclosed in the body or response letter. |
| **G7** reproducibility | 🔴 | 🟢 **GREEN** | `build_v02_figures.py` regenerates all 6 figures from raw per-run files (`e218_stageA_raw.csv`, `e218b_hardfrac_sweep.csv`, `e222_runs.csv`, `e221_stabilisation_curve.csv`, `e221_priority_sets_xgboost.npz`, `east_java_sites.geojson`, `volcanoes_java_full.csv`); `verify_headline_numbers.py` regenerates every headline number. Compiles clean: 27 pages, 0 error, 0 undefined, 0 overfull. Known caveat (G9): the E219 volcano-correlation ρ has no per-run file — it is recorded in `e219_outcome.json` (flagged in the verify script, and the paper's claim that the published −0.163 does not reproduce holds either way). |
| **G8** overstatement scan | 🔴 unrunnable | 🟢 **GREEN** | Formal grep over the final tex for the banned-phrase list (K5/K6/K7/G1c family): **CLEAN**. Remaining "always"/"never" uses all carry a fraction or explicit scope (e.g. "never the truth-worst (0/60)", "always sits at the edge, in both the synthetic and real sweeps"). |
| **G9** cross-model review | 🔴 not done | 🟢 **GREEN** | Adversarial subagent (prompted to REFUTE) re-derived every headline number from the raw CSVs: **no claim refuted, no numerical mismatch, no reviewer-gap blocking**. 3 phrasing risks tightened (see §G9 follow-up) and re-verified via A8/A9. Verdict: *ready for the hostile reviewer.* |
| **G10** human review | ⚪ N/A | ⚪ N/A | Required for P0/masterpiece only. |

**Score: 9 GREEN · 1 N/A.**

---

## What the 5 Aug review required, and where it landed

| 5 Aug blocker / finding | Status this run |
|---|---|
| B1 — Authors' Contributions asserts co-author approval that does not exist | ✅ **RESOLVED 2026-08-05.** PI confirmed Go Frendi is OK with the reversed claim set; `submission_jcaa_v0.2.tex:573` is now factually true. |
| B2 — hinge sentence read backwards (`It is not.`) | ✅ Fixed: "The rise is not real." |
| B3 — 2 real figures of 9; G7 red | ✅ 6 figures, all from raw data. See G7. |
| B4 — `[NEEDS CITATION]` rendered in body; R1-A half-answered | ✅ 5 ENM citations verified against publisher records; marker removed. |
| S1 — Table 4 level claim vs own-background inflation | ✅ Patched: level claim survives (0.706 vs DKNS 0.646, margin ~+0.06), Table 4 reframed as upper bound. Doc 10 A7. |
| S2 — "tautology" undefined | ✅ Test 1/Test 3 defined at first use (§2.4); §3.8 renamed. |
| S3 — study area two sentences | ✅ East Java archaeological background expanded (§1.4). |
| S4 — abstract 328 words, dense | ✅ 216 words, one headline number (+0.042), per-iteration AUC dropped. |

---

## G9 follow-up — adversarial review findings and what changed

The G9 cross-model review (a fresh model prompted to **refute** the manuscript, given the raw CSVs)
found **no refuted claim and no numerical mismatch**: all 12 claim groups reproduced exactly from the
per-run files, including the new A7 (0.706 common-background AUC). It flagged three phrasing risks,
all tightened and re-verified:

| G9 finding | Action |
|---|---|
| Limitation 3 "no design beat uniform on truth" reads absolute; per-run TGB beats random on truth in 27/60 runs (45%), so it holds only as an aggregate (Δ ≈ −0.0004 AUC) | Rephrased: "no background design exceeded uniform on truth recovery by a meaningful margin (aggregate difference ≈ −0.0004 AUC; TGB scored above random in 27/60 runs)". New doc-10 row **A9**, verify check passing. |
| "Every value in this revision is seed-ensembled" overreaches (the E007–E012 ladder is the original single-seed pipeline under examination) | Scoped: "The corrected values reported here are seed-ensembled; the E007–E013 ladder… is the original published pipeline, reproduced as the object under examination." |
| AI disclosure "every headline number re-derived blind from raw per-run outputs" overstated (E219 ρ has no per-run file; ladder from stored results) | Scoped: "re-derived from the raw per-run outputs… or from the stored experiment results where no per-run file exists." |
| The abstract's mechanism ("each design was scored against the negatives it had selected for itself") read as if the whole ladder inflated; actually the 60/60 own-background inflation is **hybrid-specific** (TGB scored *higher* on uniform than own: −0.0054, 22/60) | Added an explicit sentence in §3.2: home-court inflation is specific to the hybrid design; the TGB rungs (E010–E012) are invalidated by the common-background comparison (≈0), not by inflation. New doc-10 row **A8**, verify check passing. |

Non-blocking G9 notes recorded: (a) E219 volcano-correlation ρ lives in `e219_outcome.json` with no
per-run file (flagged in verify script; paper's "published −0.163 does not reproduce" holds regardless);
(b) E224 could not re-run in the original environment — the numexpr/bottleneck incompatibility was
repaired 2026-08-05 (pip upgrade), so it is re-runnable now; (c) the E013 20-seed stability source is
Table S1 (`supplement/e013_seed_stability.csv`), which the manuscript cites.

---

## Non-SIG blockers that still gate submission

1. ~~**Go Frendi's sign-off on the reversed conclusion (B1).**~~ ✅ **RESOLVED 2026-08-05** — PI
   confirmed he is OK with the reversed claim set; the Authors' Contributions sentence is now true.
2. **Title.** Candidate 3 in use; PI confirm or swap to candidate 1 (both vetted safe by claim-set §4).
3. **APC waiver** (£593) still unresolved since 2026-04-07.
4. **Push** the local commits to GitHub (PI).

---

*Replaces the 3 Aug sign-off. Re-run G1 and this sign-off once more immediately before upload, and
again if the manuscript changes in response to G9.*

---

## 2026-11-30 — replacement files for round 2 (author rewrite): gate readout before the upload

**Files:** `upload_r3_20261130/` — `P2_revised_manuscript.pdf` (= `submission_jcaa_v0.5`, 33 pp.),
`P2_supplementary_tables.pdf` (= v0.4, 8 pp.), `P2_response_to_reviewers.pdf` (= r3, 3 pp.), `abstract_plain.txt`
(299 words); checksums in `MANIFEST.txt`.

| Gate | Status | Evidence / note |
|---|---|---|
| G1 re-derivation | 🟢 | `verify_headline_numbers.py`: 4 known (withdrawn claims); `verify_k1_numbers.py` 39/39 on v0.5; `verify_front_matter_numbers.py` 16/16 (abstract, Introduction, Conclusions); 150 m lattice values re-read from the CSV. Not re-derived today: record counts (12 Nov), Table 1 parameters (22 Oct), the two applied studies' AUCs (20 Oct) |
| G1-bis data/unit/direction, uploaded file | 🟡 | C099 fixed (turnover = share of one top decile replaced); Table S6 rebuilt from CSVs (C096); the public repository does **not** yet hold today's scripts — push before or right after the upload |
| G2 domain | 🟡 | unchanged since round 2; the regional paragraph of the old §1.4 is gone (C101) |
| G3 canonical data | 🟢 | 30-centre inventory; 378 / 161 presence sets as in round 2 |
| G6 counter-evidence | 🟢 | the cleaned-set result (+0.051) and the corrections found while rewriting are stated in the paper and the letter |
| G8 overstatement | 🟢 | scan: no absolute quantifier without its fraction except "always lies at the end of the range tested" (K6 wording) |
| G9 independent critical read | 🔴 not done | only Claude's own full read of 30 Nov (no numeric or cross-reference error found). **PI decision 30 Nov: upload today** |
| G10 domain reader | 🟡 | route S as in round 2; nothing new |
| G11 non-numeric claims | 🟢 | every statement of the response letter checked on the compiled files; Figures 1–6 viewed |
| G12 re-download | 🟢 | uploaded ~10:00 WIB 30 Nov; three files fetched back: same page counts, identical text, renders equal within anti-aliasing (`PI_PROSE_LOG_R3.md`) |
| G13 WIP | 🟢 | P2 and P8 only |
| G14 rest ≥ 14 days | 🔴 not met | text completed 30 Nov. **PI decision 30 Nov: "tetap unggah hari ini"** |
| G15 venue / cost | 🟡 | journal pages re-read 30 Nov: 11,500 words incl. references (ours 10,267), abstract ≤ 300 (299), ≤ 6 keywords (6), alt text ≤ 10 words (7 of 7), Harvard list with DOIs; APC £651, waiver on acceptance (PI decision 21 Oct) |
| G16 authorial voice | 🟡 PI's statement | Methods, Results, Discussion: sessions 1–8. Introduction pieces A2–A4 received 30 Nov as a pasted block; provenance asked; PI: "iya saya ketik sendiri" (traces on record in `PI_PROSE_LOG_R3.md`). Abstract, Conclusions and one Introduction paragraph are assembled from the PI's sentences (declared). PI read and approved abstract, Introduction, Conclusions (30 Nov). **The PI signs this line himself.** |
| AI declaration | 🟢 | rebuilt from the PI's answers of 30 Nov; lists Claude and ChatGPT uses, the translation, the assembling, captions, tables, back matter |

**Open before the upload (state at the readout; all three closed the same day, see the prose log):** (1) the co-author — the manuscript says both authors read and approved the final text;
G.F.G. has not seen this version; (2) push (Data Availability names the repository); (3) the PI's login.
**Verdict:** CONDITIONAL GO on the PI's decisions for G9 and G14, once (1) is true.
