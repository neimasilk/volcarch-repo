# STATE — Line 05 ARCHIVAL NLP

> **2026-12-22 — roadmap of Mata Elang #21; E237 is this line's work, one step at a time.**
> (`docs/research_notes/MATA_ELANG_21_2026_12_22.md` §4; the 30 Nov narrative is in `docs/JOURNAL.md`.)
> - **Step 1, preparation — ✅ done 22 Dec.** 1,546 of 1,676 records have a PDF; 1,366 readable (386 by OCR), 0 errors. The
>   180 unreadable ones are covers and front matter; every article with a PDF is readable. `results/text_log.csv` is final.
> - **Written before any extraction (E237 README, 22 Dec):** amendment **A1** (60 more recall documents from a text-only
>   stratum; C108) · corpus facts (393 records are not articles; 105 of 125 *Kalpataru* articles have no galley, login page
>   on all 17 checked; C109) · model name now `deepseek-flash` · smoke outputs moved to `results/smoke_20261130/`.
> - **Step 2, extraction — ✅ done 22 Dec** (DeepSeek without reasoning, as pre-registered: A2). 1,284 chunks, 1,009 raw records.
>   **Second pass (A4):** the same chunks read by GLM (PI's subscription, through Claude Code), done 22 Dec, 14:21. Rules fixed before
>   the run: register = union; recall reported for pass 1 alone and for the union; the verdict uses the union.
> - **Step 3, checks — ✅ done 22 Dec: SUCCESS by the rule, narrowly (C112).** Recall of the union 0.81 [0.66, 0.95] (133 of 148; pass 1 alone 0.74);
>   precision 95 of 100 (date and site); **169 distinct pre-400 dates**, 153 from a human context, 81 site names (`results/register_pre400.csv`);
>   R2: 0 of 34 own dates in C1–C4; R3: nine dates from four landlocked sites. Never call it "complete"; read "Hasil akhir" in the README first.
> - **Release ready, not published** (`release/`, built by `15_release.py`; the PI approved the preparation 22 Dec). The check before release corrected one
>   date (Gua Selabe 4520±290).
> - **Next:** the PI publishes on Zenodo; offer to XRONOS (roadmap step 5); then the register paper (venue first, G15; prose by the PI, G16).
> - **Related work to cite:** "Tegiszhol" (LLM mining of Russian/Kazakh journals for ¹⁴C dates; no recall measured).
> - **E238** done 30 Nov, **NEGATIVE** (4 % of charter names match in their own region vs 7 % in far controls); E226 parked.
> - **P23** parked (PI, 30 Nov); data v2026-11-30 in its folder; ME#21 proposes it as a second case in the register paper.
>   Nastiti: silent since 22 Oct → G10 by route S (PI, 9 Nov).

> **2026-10-20 — NEW: D4 NusaTemu (register of chance finds), I-155. Workflow written, not started.** PI: "ide nomer satu silahkan di bikinkan workflow, kasih nama, dll.. untuk pelan2 kita eksekusi".
> - Start at `papers/D4_nusatemu/README.md` → `WORKFLOW.md`. Also `CODEBOOK.md`, `ETHICS.md`, `SOURCES.md`.
> - Next: Phase 0 step 0.5, a literature check (does a register or discovery-process study exist?); then the pilot pre-registration.
> - Pace: no PI time before P2 is uploaded (≤ 16 Nov). Drafting slot stays with P23 (G13).
> - Sister ideas I-156 (coin hoards), I-157 (VOC hazards) and I-158 (babad stemmatology) are PARKED, with unpark conditions in the registry.

**Updated:** 2026-12-22 · **Temperature:** ▶ E237 (register of dates) · P23 parked, validation ✅ PASS (E233) · E226 parked

> **2026-10-19 — P23 validated without an epigrapher (E233, PASS).** PI 19 Oct: "kalau perlu ahli, pivot atau lakukan
> yg bisa dilakukan tanpa ahli" → the reference is the DHARMA editors' published translations of the same editions.
> - Scope: 30 inscriptions, 216 occurrences.
> - Pre-registered and pushed before any comparison (`a5d8956`).
> - Two blind LLM readers transcribed the translators' renderings: κ 0.977 between them; 161 of 161 names the same.
> - **Frame vs editors:** κ 0.84; strict name error 5.4 % (95 % CI 2.8–9.9 %; worst case 12.2 %). Thresholds:
>   κ ≥ 0.70 and ≤ 15 %.
> - Errors are formula-level:
>   - a place attached to a generic or forward-pointing noun (7);
>   - boundary (2);
>   - missed (2).
> - 37 spelling differences are the editors' normalisation (*ṁ* → *ṅ*).
> - **Next (Claude, no PI needed):**
>   - a normalised-name column;
>   - correct the 9 rows and re-check the three error formulas across the frame;
>   - the appendix table.
> - **Next (PI):**
>   - the prose (G16);
>   - send the DHQ pre-submission inquiry (Claude drafts).
> - G10 now has route S (sources) if no reader answers within 14 days of the 23 Oct follow-up.
> - Details: `experiments/E233_p23_validation_editor_translations/README.md`.

> **2026-10-15 (≈13:30) — [BRIDGE ← orbit, I-153] the OV corpus held a primary record of Jatim-type beads in East Java.**
> OV 1921 (Q1 §6 and the plate facing p. 5; Q2 pp. 56–58): stone-capped graves at Garahan–Mrawan, Jember; 79 beads;
> photo OD 8644. E091 had extracted only the plate caption. Lesson for this line: OV paragraphs about finds are data that
> no one has read as data. Details: `docs/research_notes/JATIM_BEADS_LEAD_2026_06_08.md` (addendum).
>
> **2026-10-15 (≈10:50–12:10) — E225 pilot (phase 1) run: verdict LANJUT, confirmed by hand.** PI 15 Oct: "kasih pandangan,
> dan kemudian lakukan yg bisa dilakukan". Run under the pre-run amendment (DESIGN §7, committed `ea4124c`, scripts +
> frozen OAI frame `56d905d`, both before any extraction; both pushed on 2026-10-15 with the pilot result).
> - **Frame:** 1,676 records from five BRIN journals.
> - **Sample:** arm A 150 random + arm B 81 targeted; 196 of 231 PDFs readable. DeepSeek cost ≈ $0.47.
> - **Frozen rule:** arm A 15.8 tier-A records per 100 documents (threshold 1); O2 = 314 distinct.
> - **Controller check** (`results/controller_judgments.csv`):
>   - The extraction does not invent text (10 of 10 match the PDF).
>   - Classification errors: Saka/Hijri years read as BCE/CE; ranges scored by their old end; sites outside Indonesia.
>   - Valid Indonesian tier-A records in arm A: **12, in 4 of 120 documents (10 per 100) → LANJUT holds.**
>   - Of 30 random counted records, 17 hold (57%) → **O2 is an upper bound, not a register.**
> - Excavators' own dates in the 800 BCE–600 CE window: Gorua (Halmahera), Kuta Bataguh (Kapuas), Gua Cililin 1
>   (Kotabaru, iron smelting, 230–390 CE), Loyang Ujung Karang (Aceh), Leang Jarie (Maros). None from the volcanic interior
>   of Java.
> - **Phase 2** needs its own pre-registration (schema fixes, de-duplication, OCR, coverage vs international compilations).
>   **Recommended: decide it together with K6** (program direction, PI by 15 Nov), not before.
> - Details: `experiments/E225_gray_literature_mining/README.md`.

> **2026-10-15 — orbit agenda 2026-10-15, PI "setuju default, K6 nanti saya putuskan"; `docs/research_notes/ORBIT_REVIEW_20261015.md` §5.** P23 is the only manuscript in drafting (G13; DHQ, deadline 2027-01-15); **G16 applies — the PI
> writes the prose** (K5). Nastiti follow-up **23 Oct** if silent; **6 Nov** fallback → Griffiths/DHARMA or a UGM epigrapher (K8).
>
> Older blocks (1–2 Oct 2026: P23 opened, E226 opened and parked, the T7 and T2 proposals) are in
> `docs/archive/line_states/05_archival_nlp_STATE_20261130.md`. E226's unpark conditions: Kusen 1990/91 or Resiyani
> 2010 toponym lists, or identifications for ≥ 30 villages (`experiments/E226_t7_detection_calibration/README.md`).

---

## Current position

The pipeline exists and is registered as an HKI product. **Corrected 2026-10-01:** it *has* been pointed
at the corpus once — the E211 **Phase 1 keyword run finished on 2026-04-23** (500 GLOBALISE files →
33,930 candidate mentions → 14,626 Java-filtered → 871 high-precision; 0 hits for oudheden/prasasti/stupa;
outputs in repo-root `results/E211_voc_mentions/`, findings in
`experiments/E211_voc_dagregister_nlp/FINDINGS_v1_20260423.md`). What is pending is the **pre-registered
evaluated run** (`EVAL_PROTOCOL_20260813.md`), **authorised by the PI on 2026-08-13 (D2)**: 10-file smoke
test first, then annotation of the 300+200 held-out sentences.

This is the cheapest large result available anywhere in the project: the instrument is built, the data
is on disk, and no external human is required.

---

## Blocked on PI

| # | Item | Since |
|---|---|---|
| ~~1~~ | ~~**Approve the E211 run** on the 500 downloaded files.~~ ✅ **AUTHORISED 2026-08-13** (decision hour D2, after 112 days). Sequence: pre-write eval protocol → 10-file smoke test → full run. | 2026-04-23 |
| 2 | **DJKI HKI submission** — 4 registration documents are ready in `docs/HKI/`. Filing is a PI action. | 2026-04-23 |
| ~~3~~ | ~~**D1 → JOAD** submission~~ — **MOOT 2026-08-11**: D1 published directly on Zenodo (`10.5281/zenodo.21882007`). JOAD waiver question = career-line decision, not a blocker here. | — |

---

## Next actions for Claude

- [x] **E211 evaluation protocol pre-written** ✅ 2026-08-13 → `experiments/E211_voc_dagregister_nlp/EVAL_PROTOCOL_20260813.md`
      (7 tipe entitas, 300+200 kalimat held-out berstrata, κ≥0.6, F1≥0.70 = publikasi, kill <0.40,
      seleksi publikasi dibekukan). Run diotorisasi PI 13 Aug (D2).
- [ ] Dry-run VOC-ArchNLP end-to-end on a **10-file sample** (protokol §6: file pertama urutan nama,
      cek 4 modul + skema + waktu per file) — ini gerbang sebelum full run 500 file.
- [x] ~~Prepare D1's Zenodo fallback package~~ — **MOOT 2026-08-11**: D1 published directly on Zenodo
      (`10.5281/zenodo.21882007`), DOI already live, no JOAD dependency. The separate JOAD
      submission question (waiver fund) is a career-line decision, not a blocking prerequisite.
- [ ] Check whether the SCC/GDPR question actually blocks anything in the planned E211 output. If the
      output is entities + counts only, it does not — write that down so it stops being a vague
      worry.

## Do NOT do

- ❌ Run E211 on all 500 files without approval.
- ❌ Commit or publish extracted Delpher/KB full text.
- ❌ Add a fifth module to VOC-ArchNLP. It is registered at v1.0.0 with four; scope growth here is how
  the corpus run keeps getting postponed.

## Inbox

- `E128` (OV depth) is cited as independent depth evidence by
  [02_taphonomy](../02_taphonomy/) — if WS-E touches it, that line owns the re-derivation.
- This line is the technical basis of all four PhD approaches (Verberne, Cohen, Vossen, UvA). A
  completed E211 run would materially strengthen every one of them — which is an argument for
  unblocking it, tracked in [07_career](../07_career/).
