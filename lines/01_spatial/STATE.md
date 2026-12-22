# STATE — Line 01 SPATIAL

**Updated:** 2026-12-22 · **Temperature:** 🟢 P2 ACCEPTED by JCAA 22 Dec, in copyediting; corrections (C110) and waiver open

> The session-by-session record of the P2 revisions (Aug–Nov 2026, 529 lines) is in
> `docs/archive/line_states/01_spatial_STATE_20261130.md`. This file holds only what the next session needs.

---

## P2 / JCAA #280 — where it stands

- **ACCEPTED 2026-12-22** (editor's mail, 17:45 WIB); copyediting next, with a last chance to edit before typesetting. There is
  no next round, so the C110 corrections must be agreed with the editor before typesetting.
- **Working file: `submission_jcaa_v0.6.tex`** (v0.5 = accepted file, unchanged; no PDF yet). Done on the PI's word, 22 Dec: "depends
  on the quality of the presence data" removed (§3.3, conclusions), "So the design gain depends on the presence data" removed in
  §1 and §4.1, Kruntelan group thanked. **Open:** the "+0.0510" and "Every analysis" sentences (PI writes);
  C111 before the letter to the editor; Go Frendi's agreement.
- **Waiver:** reply to the editor drafted in the PI's Gmail 22 Dec, not sent.

- **Round 2, author-rewritten replacement uploaded 2026-11-30 ~10:00 WIB**, as revisions of the 2 Nov files:
  **10667** manuscript (`submission_jcaa_v0.5.tex`, 33 pp., 10,267 words, 22 references) · **10668** supplement v0.4
  (Tables S1–S9) · **10669** response r3. Frozen copies and checksums: `papers/P2_settlement_model/upload_r3_20261130/`.
  G12 passed (files fetched back, identical text). Plain abstract posted to the editor 10:02 WIB.
- **Sent out for a new round of review 2026-11-30, 22:36 WIB** (editor's notice by mail; read 22 Dec).
- **Why a replacement:** on 2 Nov the editor ruled that authors must write the text themselves (ledger C093). The PI
  rewrote Methods, Results and Discussion in Indonesian over sessions 1–8 (3–20 Nov); Claude translated and checked.
  The Introduction is the PI's passages of 22 Oct, three pieces received 30 Nov, and sentences copied from his Results
  and Discussion; abstract and conclusions are assembled from his sentences (declared in the manuscript).
- **Open risk — ledger C102 (accepted by the PI):** G14 (14-day rest) and G9 (independent read) were not met; the
  provenance of the three 30 Nov pieces rests on the PI's statement; the Introduction is leaner than in round 2.
- **Claim set (K1, 2 Nov):** both presence sets are reported; the claim is what holds in both. On the 378 compiled
  records the design gain on a common background is −0.014; on the 161 cleaned sites it is +0.051 (E236, ten-seed
  extension). Own-background scoring inflates the apparent gain in both.
- **E239 (22 Dec): do not repeat the +0.051 as a finding.** Site interval +0.030 [−0.051, +0.117]; reversed without the Trowulan–Penanggungan
  block (89 of 161 sites); +0.013 when every site counts equally, because two of the five test folds hold five sites together (C110).
  The inflation result holds under site weights (+0.041 and +0.055; 10 of 10 seeds). Sentences to change next round: E239 README §4.
- **Fee:** £651; no waiver can be reserved before acceptance. PI, 21 Oct: apply on acceptance; if refused he funds it
  himself (the only exception to zero-APC).

## Next

| When | What | Who |
|---|---|---|
| each session | Mailbox and the portal's Review Discussion: the editor's answer or a decision | Claude |
| while waiting (roadmap step 4, ME#21) | ✅ Independent critical read of v0.5 done 22 Dec (the G9 that was skipped); notes kept local until the journal decides: `papers/P2_settlement_model/private/G9_READ_20261222.md` (git-ignored). Next: the PI writes a new abstract and conclusion (± 350 words, Indonesian), kept for the next round; internal codes E0xx/E2xx get descriptive names (C107) | Claude, then PI |
| 23 Dec, office PC | (needs `data/processed/dem/`, which is not in git and exists only on the office PC; also copy it to the Mac for the holiday, and compile the v0.6 PDF) **C111:** recompute P2's other contrasts with site weights (TGB, beta sweep E220, synthetic worlds E222, E224, Table S9) and the sites per fold | Claude |
| if another round | The PI writes the full Introduction himself first (facts: `rewrite_r3/LEMBAR_TULIS_S9_20261130.docx`, part D) → independent read (G9) → rest period (G14) → G1 → upload → G12 | PI, then Claude |
| if accepted | Waiver application the same day; final-file checks against the JCAA template | PI + Claude |
| if rejected | Record the decision the same day (WORKSTATE, here, JOURNAL, ledger); choose the next venue first (G15) before touching the text | PI |
| at next contact | Ask the editor whether the portal's stored title and abstract now match the manuscript | PI |

## Working rules for P2 (all still in force)

1. **Claude does not draft or disguise P2 prose, even on request.** The PI types manuscript sentences (or dictates with
   `/voice`); Claude translates faithfully, flags every extra change first, and logs it (`PI_PROSE_LOG_R3.md`).
2. **Provenance (C098):** text that shows traces of another AI assistant is not inserted until the PI states its origin.
3. **Every number is re-derived from raw files before it enters the text.** Verifiers in `papers/P2_settlement_model/`:
   `revision_ammo/verify_k1_numbers.py [file.tex]` (39 checks), `revision_ammo/verify_front_matter_numbers.py` (16),
   `rewrite_r3/scan_reviewer_points.py`, `rewrite_r3/count_jcaa_regions.py` (journal-style word count; compile without
   line numbers first).
4. **Nothing goes to the editor without the PI** (line contract rule 5).
5. After any upload: fetch the file back and compare (G12). After any md → PDF conversion: check the glyphs.

## Other papers in this line

- **P17** — ⛔ withdrawn 2026-10-02 (geocoding artefact, C032). Never quote its segregation result.
- **P11** — 🅿 parked 2026-10-15; unpark paths in `papers/P11_volcanic_informedness/PARKED.md`.
- **E209** (satellite classifier) — not reportable: one seed, random CV. Needs spatial CV and ≥ 7 seeds first.

## Deliberately not doing

Additional synthetic regimes and a second-region replication (declared future work in the manuscript) · any new
real-data experiment on the compiled 378 records · anything on P17 or P11.

## Inbox

- [BRIDGE ← orbit, 2026-11-30, ME#20] Program direction K6 decided: records taphonomy. P2 fits it as written (an
  evaluation artefact is a defect of the record of model performance); nothing changes in the manuscript.
- The compiled site file is unvetted (C029: 662 of its 666 features carry no period; C081: 124 of P2's 378 presences
  are modern monuments, 13 are misplaced or not sites). Any future use starts from the cleaned 161-site set of E236,
  not from the geojson.
