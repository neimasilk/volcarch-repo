# P23 — Appendix table: validation of the machine-read village frame against the DHARMA editors' translations (E233)

Built 2026-11-30 from `experiments/E233_p23_validation_editor_translations/results/e233_metrics.json` (numbers copied,
not recomputed) and the README's sensitivity section. This is a data table for the appendix; the prose around it is the
PI's (G16).

**Table A1. Frame (two LLM coders + LLM adjudicator, E226) vs the editors' reading (30 inscriptions, 216 occurrences).**

| Measure | Value |
|---|---|
| Reference: two blind LLM readers of the editors' translations, agreement (Y/N/U) | κ 0.977; 161 of 161 shared names identical |
| Reference classes | Y 163 · N 36 · U 17 (passages not translated; excluded) |
| M1 agreement, village named (Y) vs not, n = 199 | κ 0.839; 95.5 % agreement |
| — frame Y / editors Y · frame Y / editors N · frame not-Y / editors Y · both not-Y | 161 · 7 · 2 · 29 |
| M1 on the rows of the random-100 validation sample in scope, n = 37 | κ 1.00 |
| M2 names where both read Y (161): identical key · boundary · other (spelling) | 122 · 3 · 36 |
| M3 the 48 disagreements: spelling (not errors) · generic noun read as a village · name boundary · missed village | 37 · 7 · 2 · 2 |
| **M4 strict name error among frame-Y rows, n = 168** | **9 = 5.4 % (Wilson 95 % 2.8–9.9 %)** |
| M4 lenient (boundary not counted) | 7 = 4.2 % (2.0–8.4 %) |
| Sensitivity: two reclassified rows counted wrong · plus the sandhi form *vuatan nəmmas* | 6.5 % (3.7–11.3 %) · 7.1 % (4.1–12.1 %) |
| Worst case: every frame-Y row in an untranslated passage counted wrong, n = 181 | 22 = 12.2 % (8.2–17.7 %) |
| Representativeness proxy: coder A–B agreement inside vs outside the 30 inscriptions | 94.9 % vs 97.6 %, Fisher p = 0.097 |
| Pre-registered decision (FAIL if κ < 0.70 or strict M4 > 15 %) | **PASS** |

**Table A2. What the dataset release changed after validation (v2026-11-30, `data/occurrences_v20261130.csv`).**

| Change | Rows | Rule |
|---|---|---|
| Generic noun read as a village → N | 5 (Dalinan#003, Humanding#001, Sangsang#003, TajiGunung#010, HujungGaluh-Sangsang#002) | editors' reading; the last found by re-checking the formula *kinon sumusuka ikanaṁ vanua: vuAra kuṭi i X* across all 595 rows |
| *hulu vanua* "the upstream village" → ? (contested) | 2 (TajiGunung#018, #027); #019 → N (noun inside #018's phrase) | this translator reads a description; other DHARMA translators read a name |
| Name boundary corrected | 2 (Lintakan#003 → *kinaliṁ kabini-hajyan*; TulangEr#010 → *tasikk*) | editors' reading |
| Missed village → Y | 2 (Lintakan#012 *siddhakāryya*; WanuaTengahIII#004 *vanua tṅaḥ*) | editors' reading |
| Net effect | Y occurrences 475 → 469; distinct names 266 → 265 | E226 aggregation rules unchanged |
| Normalised-name column added | all names | ṁ → ṅ, ṅṅ → ṅ, sandhi gemination folded, ḥ → h, words capitalised; equals the editors' spelling in 21 of 37 spelling rows, the rest being translator-specific habits (Stutterheim's Dutch *ng*/*w*, ṅ written *ng*, ī → i) |

AI use: every coding, reading and adjudication step is by LLMs or by Claude, as listed in the E233 README; the human
judgement in the reference is the translators' (Griffiths, Kusumo Dewanti, Sastrawan, Bastiawan, Gomes, Nastiti,
Stutterheim).
