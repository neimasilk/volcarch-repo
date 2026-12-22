# WORKSTATE — Orbit Dashboard

**Updated:** 2026-12-22 · **Short by design: ≤ 120 lines.** Dated narrative belongs in `docs/JOURNAL.md`. The long
version this replaces (Oct–Nov 2026, 691 lines) is `docs/archive/WORKSTATE_snapshot_20261130.md`.

> **In FOCUS MODE (cwd inside `lines/<nn>_*/`) you should not be reading this.** Read that line's `CLAUDE.md` +
> `STATE.md`. Per-line `STATE.md` files are authoritative for their line; if they disagree with this file, the line wins.

---

## 0. Where things stand

- **P2 (JCAA #280) was accepted on 22 Dec** and is in copyediting; due from us: waiver request, C110 corrections before
  typesetting (`lines/01_spatial/STATE.md`). P8 (*Oceanic Linguistics*): R1 in its second round since 15 Oct, no mail since.
- **Full review and roadmap, 22 Dec (Mata Elang #21):** `docs/research_notes/MATA_ELANG_21_2026_12_22.md`. **Decided
  the same day:** the register of dates (E237) is the program's main work. Seven steps, one at a time.
- **Program direction decided (K6, PI 2026-11-30, Mata Elang #20):** the program is **records taphonomy** — measuring how
  records (inscriptions, excavation reports, databases, colonial archives, find reports) filter the past. This is the
  manifesto's second mechanism. The burial question (H1b: was the buried pre-400 surface inhabited?) is **parked** with
  written unpark triggers (`docs/TRIGGER_MAP.md`, top). L1 carries the amendment; manifesto is v5.1 (§3 replaced).
- **The binding constraint is the PI's writing hours** (ME#20 §3). Plan in sittings, not in dates.
- **Documents cleaned 30 Nov:** 17 superseded files moved to `docs/archive/` (nothing deleted); this file, the public
  `README.md` and the state files of lines 01 and 04 rewritten short. List: `docs/archive/README.md`.

## 1. Exposure ledger — what waits on a person

| # | Action | Owner | State |
|---|---|---|---|
| 1 | ~~P23: pre-submission inquiry to DHQ~~ — **on hold (PI, 30 Nov: "ga dulu … penelitiannya saja diperdalam")**. P23 has no venue for now and no prose is asked of the PI; the frame of the inquiry is kept in `docs/correspondence/EMAIL_DHQ_P23_INQUIRY_DRAFT_20261130.md` | — | parked |
| 2 | Read the **L1 amendment block** and the rewritten public `README.md` (both pushed 30 Nov on the PI's word; wording by Claude) | PI | 10 minutes; say what to change |

🅿 Parked by the PI (unchanged): PhD correspondence (Verberne, Lamqaddam, Cohen, Vossen) · P7 preprint notice.

**Scorecard: 1 final acceptance (P2, JCAA, 22 Dec) · 1 conditional (P8) · 7 rejections · 1 withdrawn (P17) · 231 experiments**
(E001–E239; next free **E240**). Data DOIs: D1 `10.5281/zenodo.21882007`, D2 `10.5281/zenodo.21882247`, P8 release
`10.5281/zenodo.23202245`. The experiment count is a cost figure, not an achievement: 201 of them date from Feb–Apr.

## 2. Clock

| When | Item |
|---|---|
| any day | Editor's answer or decision on P2 (JCAA); second-round decision on P8 (OL). Check the mailbox and both portals first in every orbit session |
| 15 Jan 2027 | DHQ, realistic deadline for P23 — only if the inquiry (ledger 2) is positive |
| Dec 2026 | Edinburgh PhD window — subject to the PI's own plan (PI-owned) |
| each quarter | One experiment designed to hurt the thesis. Q4 2026 = **E234** (line 03), done 30 Nov. Q1 2027 candidate: read the open Java Sea counts and the Rawa Danau diagram against the model (not started) |

## 3. Line status

| # | Line | State | Next action | Owner |
|---|---|---|---|---|
| 01 | [spatial](../lines/01_spatial/STATE.md) | 🟢 waiting | P2 with reviewers since 30 Nov. **E239 (22 Dec): the +0.051 gain on the cleaned sites is not established (C110); the main result, inflation on the own background, stands.** Next: site-weighted check of P2's other contrasts (C111, Claude), then a new abstract and conclusion by the PI, kept for the next round | Claude, PI |
| 02 | [taphonomy](../lines/02_taphonomy/STATE.md) | 🅿 H1b parked | C024 audit of the burial-rate anchors is owed before any P1 submission; P1 stays held | Claude, when warm |
| 03 | [paleoenv](../lines/03_paleoenv/STATE.md) | 🅿 E216 parked | E234 (30 Nov) withdrew E216's headline: the "0.000" came from an uncited 1/100 factor; only two of seven cores have an established 0–500 CE section, and every terrestrial record that covers the window is in West Java (`experiments/E234_e216_source_route/results/headline_status.md`). E216 parked by the PI. Owed: re-read E214's Dieng leg (C106) | Claude, when warm |
| 04 | [language_text](../lines/04_language_text/STATE.md) | 🟢 waiting | P8 R1 in second review. E232 designed, runs only after round 2 and the PI's read of the design | journal |
| 05 | [archival_nlp](../lines/05_archival_nlp/STATE.md) | ▶ research | **E237 (roadmap steps 1–3):** step 1 ✅ 22 Dec (1,546 PDFs, 1,366 readable); amendment A1 (recall sample + 60 documents) written before extraction; step 2 ✅; step 3 ✅ **22 Dec: SUCCESS by the rule, narrowly** (recall 0.81, 90 % interval 0.66–0.95; precision 95/100; **169 distinct pre-400 dates**; 0 of 34 own dates in four compilations; C112). Release files ready in `release/` (PI approved 22 Dec). Next: publish (roadmap step 5). E238 NEGATIVE; P23 parked | Claude |
| 06 | [thesis](../lines/06_thesis/STATE.md) | 🛑 fallow | Manifesto §1–§2 in the PI's words, whenever he has time. Nothing else | PI |
| 07 | [career](../lines/07_career/STATE.md) | ✅ clear | Waiting on journals. After P23: **Naskah B** (Indonesian synthesis, national zero-APC journal) | — |

## 4. Decisions waiting on the PI (at most three per sitting)

1. Ledger item 2 above (a reading).
2. **E237 register, publishing:** files and form text are ready (`experiments/E237_register_dated_contexts/release/`). The PI logs in to Zenodo,
   Claude fills the form, the PI presses Publish (as for P8).

**Decided 2026-12-22, later the same day ("ya semua"):** second extraction pass for E237 · site-level test of P2 (E239, an exception to
the queue rule) · P2's "every analysis" sentence waits for the next round, no letter to the editor · **LLM work runs on the PI's GLM
subscription; DeepSeek only when its quota is used up.**

**Decided 2026-12-22 (ME#21 §6):** N1 DeepSeek extracts E237 · N2 the register (E237) is the program's main work · N3
**default rule:** a decision that costs ≤ USD 5, is reversible and is pre-registered runs on its default after three days
without an answer (the run is logged; the PI can stop it at any time).

Carried over, not urgent: DJKI HKI filing (4 documents in `docs/HKI/`) · ratify SIG G1-bis · dashboard model on the
30-volcano inventory · courtesy closing notes to Verberne and Lamqaddam (PI's call).

**Decided 2026-11-30 (ME#20 §5):** M1 K6 = records taphonomy, H1b parked · M2 manifesto §3 replaced · M3 E234 runs ·
M4 this file trimmed · after E234: **E216 parked**, line 03 rule 2 = "route H or route S" · C103 answered (work began
before the repository; the start date was not recorded). Earlier decisions (K1–K9, D1–D10, publication strategy G13–G16) are in the snapshot and in
`docs/research_notes/ORBIT_REVIEW_20261015.md`, `STRATEGI_PUBLIKASI_20261002.md`.

## 5. Portfolio

| Paper | Line | Status |
|---|---|---|
| **P2** Settlement model | 01 | JCAA #280, round 2. Author-rewritten replacement uploaded 2026-11-30, sent to reviewers the same evening. Open risks C102, C107. Fee: apply for a waiver on acceptance (PI, 21 Oct) |
| **P8** Linguistic fossils | 04 | *Oceanic Linguistics* OL-03-2026-11R1. Conditionally accepted 5 Oct; R1 submitted 15 Oct; second round |
| **P23** sīma village toponyms | 05 | Drafting slot (G13). Validation PASS (E233). Target DHQ "Case Study"; prose by the PI |
| **Naskah B** Indonesian synthesis | 07/06 | Next after P23. Outline `docs/drafts/SINTESIS_400M_OUTLINE_DRAFT_20261001.md` |
| **D4** NusaTemu | 05 | Slow track; workflow written, not started |
| **P1** Taphonomic framework | 02 | Held until the C024 audit. Preprint carries a correction notice |
| **D1, D2** | 05, 02 | Published on Zenodo 2026-08-11 |
| P5, P11, P16 | 04, 01, 04 | 🅿 Parked — each folder has `PARKED.md` with unpark conditions |
| P17 | 01 | ⛔ Withdrawn 2026-10-02 (geocoding artefact, C032). Never quote its segregation result |
| P7, P3, P14, P15 | — | Dead, discontinued or dissolved. P9, P18, P0/MASTERPIECE on hold |

## 6. Rules of the road

- **Session start (orbit):** this file → `python tools/check_doc_sync.py` (RED ⇒ fix drift first) → latest
  `docs/HANDOFF_*.md` → empty `inBox/` → mailbox and portals.
- **Session end:** update the `STATE.md` of every line touched, this file if a headline changed, append to JOURNAL.
  This file stays ≤ 120 lines: replace lines, do not stack dated blocks.
- **Gates:** `docs/SUBMISSION_INTEGRITY_GATE.md` (G1–G16). G13: at most 2 in review, 1 in drafting. G16: the PI writes
  manuscript prose; Claude never drafts or disguises it. **F9** do not count channels · **F10** do not cite the manifesto.
- **Critiques:** `docs/CRITIQUE_LEDGER.md` (next **C113**). No new letter families for codes (C012).
- **Mata Elang:** only on a journal decision, a new submission, or 14 days. Records in `docs/research_notes/`.
- **Stop list (K9, as amended 30 Nov):** no new computational experiment for the burial thesis without partner data ·
  P20–P22, AutoResearch, MASTERPIECE and WS-B stay closed · the experiment queue is **E237** (E234, E238, E239 done; step 3 verdict given 22 Dec); E232
  waits for P8's second round · no date is promised to anyone outside that needs more than the measured writing rate
  (November: eight sittings in four weeks).
- **Ideas are kept, not chased:** `docs/IDEA_REGISTRY.md` · `docs/TRIGGER_MAP.md` · `papers/*/PARKED.md` · `docs/drafts/`.

## 7. Housekeeping

- **2026-11-30 cleanup:** L2, L3, EVAL, AutoResearch concept, old briefs and timelines → `docs/archive/superseded/`;
  roadmaps → `docs/dissemination/`, `docs/funding/`; SLR files → `docs/bibliography/`; February handoffs and Codex
  prompts out of `.claude/`; 35 browser snapshots of April untracked (still ignored on disk); `docs/plans/` archived.
- `AGENTS.md` mirrors `CLAUDE.md` (Codex); keep them in sync.
- Not touched on purpose: `papers/P2_settlement_model/` and `papers/P8_linguistic_fossils/` (under review), `docs/JOURNAL.md`
  (append-only; grep it), `docs/research_notes/`, `docs/drafts/`.
