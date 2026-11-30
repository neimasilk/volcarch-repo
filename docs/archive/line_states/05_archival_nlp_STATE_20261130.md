# STATE — Line 05 ARCHIVAL NLP

> **2026-11-30 — program direction decided (K6, PI; Mata Elang #20): records taphonomy. This line now carries the
> program.** Order of work:
> 1. **Claude (no PI needed):** P23 dataset follow-ups of 19 Oct (normalised-name column; the 9 known rows; re-check of
>    the three error formulas; appendix table). **DHQ pre-submission inquiry:** frame drafted 30 Nov
>    (`docs/correspondence/EMAIL_DHQ_P23_INQUIRY_DRAFT_20261130.md`); the paragraph describing the article is the
>    PI's to write (DHQ's AI policy; G16), then he sends.
> 2. **PI:** P23 prose (G16), budgeted at ≤ 8 sittings. If DHQ answers no, or not at all within 14 days, the venue is
>    re-opened (survey to include hybrid journals with a free subscription route) and Naskah B moves ahead.
> 3. **E225 phase 2** — its own pre-registration (schema fixes, de-duplication, OCR, coverage check) — is now
>    unblocked: it is the program's register instrument and the manifesto's channel 2a. After item 1.
> 4. **D4 NusaTemu** stays the slow track. E226 (T7) stays parked for want of toponym lists.
>
> Decided 9 Nov (PI): P23's G10 goes by route S, no new email to a reader; T5/VEGAN parked.

> **2026-10-22 — Nastiti follow-up SENT 09:16 WIB** (orbit; PI "Kirim sekarang"): reply in the 2 Oct thread, text of
> `docs/correspondence/FOLLOWUP_DRAFTS_20261023.md` §1 unchanged, the same village list re-attached (`papers/P23_sima_village_toponyms/data/daftar_desa_prasasti_abad8-10_v20261002.xlsx`).
> No answer before it (mailbox incl. spam checked 09:06). **Clock:** G10 route S for P23 opens **5 Nov** (14 days) if she
> stays silent; 6 Nov fallback → Griffiths/DHARMA or a UGM epigrapher (K8).

> **2026-10-20 — NEW: D4 NusaTemu (register of chance finds), I-155. Workflow written, not started.** PI: "ide nomer satu silahkan di bikinkan workflow, kasih nama, dll.. untuk pelan2 kita eksekusi".
> - Start at `papers/D4_nusatemu/README.md` → `WORKFLOW.md`. Also `CODEBOOK.md`, `ETHICS.md`, `SOURCES.md`.
> - Next: Phase 0 step 0.5, a literature check (does a register or discovery-process study exist?); then the pilot pre-registration.
> - Pace: no PI time before P2 is uploaded (≤ 16 Nov). Drafting slot stays with P23 (G13).
> - Sister ideas I-156 (coin hoards), I-157 (VOC hazards) and I-158 (babad stemmatology) are PARKED, with unpark conditions in the registry.

**Updated:** 2026-10-22 · **Temperature:** 📝 P23 drafting — validation ✅ PASS (E233) · E226 T7 parked REVISIT · E225 pilot LANJUT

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
> **2026-10-02 (afternoon) — P23 opened** (`papers/P23_sima_village_toponyms/`): resource/method paper on the
> 266-village frame, target **DHQ**. Core missing piece: an epigrapher validates a random sample (the two coders
> were LLM agents). Reader asked: Dr Titi Surti Nastiti (BRIN), 13:55, with the list attached; also asked for the
> Kusen/Resiyani toponym lists (= E226 unpark). Follow up ≈ 23 Oct. Submission blocked by SIG G13 for now.

> **2026-10-02 (late morning) — E226 PARKED (REVISIT).** Frame done (266 villages, 170 Kedu/Prambanan, κ 0.90).
> Register frozen: 1 qualifying settlement (Liyangan) + 9 unclear within web reach. **I2 = 0, I1 = 11/170** → |G| far
> below the pre-registered 30; step 4 not run (would manufacture an "uninformative" verdict from small n). Unpark:
> Kusen 1990/91 or Resiyani 2010 toponym lists (Nastiti / Griffiths / UGM), or a domain expert coding I1 for ≥30
> villages. Reusable now: `results/t7_village_frame.csv`.

> **2026-10-02 — E226 (T7) opened** (`experiments/E226_t7_detection_calibration/`). Pre-registration
> `DESIGN.md` frozen and pushed before any register or matching. Step 1a done: 595 village-noun occurrences in
> 73 of 111 inscriptions (the desk scan's 440 missed the *banuA/banva* spellings). Two blind coders + a blind
> settlement-register agent running. Desa gazetteer (Kepmendagri 2025, 3,802 desa) in
> `data/processed/gazetteer/`. **PI: fill N_ref and m in DESIGN §5 before step 4.**

> **2026-10-01 (16:57, not evening) — downstream audit (`docs/research_notes/DOWNSTREAM_AUDIT_C023_C032_20261001.md`; ledger C039–C043):** this line's E098 carry correction notes; headline statuses changed in the index. Do not cite their old headline numbers.

> **2026-10-01 afternoon:** **T7** (detection calibration from DHARMA village names) is now proposed as this
> line's next experiment, ahead of T2.
> - Design draft: `docs/drafts/T7_DETECTION_CALIBRATION_DESIGN_DRAFT_20261001.md`.
> - Denominator in hand: 111 dated 8th–10th c. inscriptions, about 150–200 village names, mostly Kedu and
>   Prambanan.
> - Numerator: no dated settlement register exists. E129 is not one (C036).
> - It gets an E-number (E226) after PI approval. Desk scan: `docs/research_notes/DESK_TESTS_T0_T4_T7_20261001.md`.

> **2026-10-01 inbox (orbit re-entry):** (a) E225 added to `LINE_MAP` (it was unmapped). (b) The re-entry
> synthesis recommends **T2 — a register of chance archaeological finds at depth** (sand mining, wells,
> foundations; Liangan, Kedulan, Kimpulan and Wonoboyo were all found this way) as the next experiment:
> a natural extension of E225's gray-literature corpus plus Indonesian news archives, and the PI's NLP
> strength. It needs a pre-registered design with a written kill criterion before any mining (`docs/research_notes/OBJECTIVE_ANSWER_20261001.md` §5).
> (c) `.env` now holds a `DEEPSEEK_API` key, so E225's ≤$10 extraction budget is unblocked. (d) E211 smoke
> test still pending (not run this session). (e) ✅ Reconciled 2026-10-01: the Phase-1 keyword outputs exist
> (`results/E211_voc_mentions/`, 33,930 mentions); "Current position" below now says so.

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
