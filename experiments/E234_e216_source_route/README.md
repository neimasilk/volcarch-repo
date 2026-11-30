# E234: E216's assumptions checked against published values (SIG G10 route S)

**Status:** SUCCESS — run 2026-11-30 (the check gave a clear answer: the hypothesis below is **rejected**; E216's headline claims are withdrawn or restated). Design frozen on origin since 2026-10-20 (`3ac41cc`). Results: `results/headline_status.md`
**Line:** 03_paleoenv · **Checks:** E216 (paper: the "decisive missing core" manuscript, VHA) · **Gate:** SIG G10 route S, G2

**Hypothesis:** the assumptions E216's OUTCOME-3 rests on agree with published palynological, ethnographic and
agronomic values. This covers:
- the core inventory, RSAP, RPP, the local weight, the detection threshold;
- the rice-pollen diagnostic, and the reading of the cited records;
- the cleared land per person.

E216's headline claims (H1–H5) survive when its own code runs on those values.

**Why:** E216 has waited since July for a palynologist co-author, a gate its checklist calls "BLOCKS everything". PI
2026-10-19: an expert is never a blocker; pivot. E233 showed the pattern: measure against expert judgement that is
already published.

**Method:** `DESIGN.md` (frozen before any comparison).
- The claim register `claims_register.csv` has 41 rows, 15 of them Tier 1 (they can change a headline).
- Two blind AI domain reads, prompted as a palynologist reviewing for VHA (route S step 2).
- Two blind inventory searches: Neotoma plus fixed English and Indonesian queries, with a recall check on E216's
  seven cores.
- Source extraction with a verbatim guard; verdicts by fixed rules.
- A re-run of E216's own code under published ranges and mass-conserving land allocation.
- Decision rules, including a kill switch: a dated 0–500 CE record already exists at the heartland.
- Agent prompts are in `PROMPTS.md`.

**Found while designing (not yet run; DESIGN §2 O1–O7).**
- H1's "P = 0.000 at every grid point" rests on an uncited factor (L270–276). A core whose RSAP does not reach a
  heartland point gets 1/100 of its uniform share of the island's clearing. E216's own corner table instead assumes
  uniform clearing.
- Prediction recorded before the run: under uniform allocation, the terrestrial cores see the Java-average cleared
  fraction. At E216's mid parameters that is 21.9 pp at the central population against a 17.5 pp threshold, so the
  existing network would detect it.

**Data used:**
- E216 `code/`, `results/`, `PAPER_DRAFT_OUTLINE.md`;
- E196 `population_model.py`;
- published sources found in the run, with URL, access date and SHA-256 of the text quoted.

Full texts are kept outside the repo (copyright).

**Result (2026-11-30).** Numbers and tables: `results/headline_status.md`; per-claim verdicts: `results/claims_verdicts.csv`.
- **E216 reproduces exactly** from its own code (R0), so the comparisons are sound.
- **Verdicts on the 41 register rows:** 6 agree, 12 partly, 15 disagree, 7 no source, 1 internal. Of the 15 rows that
  can change a headline: 1 agrees, 2 partly, 8 disagree, 3 no source, 1 internal.
- **H1 ("0.000 at every grid point") is withdrawn.** Under the pre-registered allocation scenarios the network detects
  at 30 % (floor population) and 52–59 % (central) of the grid; the zero came from an uncited factor of 1/100.
- **Only two of the seven cores have an established dated section in 0–500 CE** (Rawa Danau; the Java Sea core off the
  Solo mouth). For Dieng the sources conflict (abstract: basal date 1340 BP; database sheet: older dates with
  inversions). The other four do not cover the window. Every terrestrial record that does lies in West Java.
- **The inventory is larger than E216's:** two blind searches returned 79 rows, about twenty Java records beyond
  E216's seven, and found six of the seven (the seventh, Song Gupuh, is not a pollen record).
- **The land per person decides the rest:** at published wet-rice figures neither the network nor a co-located core
  detects the central population at mid parameters.
- **H3 changes** (rice pollen is not a usable diagnostic; the points are misplaced; a candidate archive exists near
  Borobudur); **H4** keeps its direction with new numbers; **H5** changes slightly; **H2(b)** holds by its rule with a
  corrected reason. **Kill switch not triggered.** E216's OUTCOME-3 label is unchanged by its own rule.
- **Route S step 1 complete** (3 of 15 load-bearing rows unsourced; limit 4). Step 2: 105 objections from two blind AI
  readers, each with a disposition (21 fixed by the re-run, 36 claim downgraded, 0 rejected, 48 open).

**Conclusion.** The hypothesis is rejected: E216's assumptions do not agree with published values at the points that
carry its headlines, and its headline claims do not survive its own code on those values. What the existing pollen
records can bear on is an island-wide clearing population of the central size, through one core in Banten. They say
nothing about a population confined to Central and East Java, which is the case the project's question is about.
E216 was this line's designated flagship; it is not one now. Whether it is rebuilt or parked is the PI's decision.

**What this check cannot say** (DESIGN §7): most sources were read as abstracts, because publishers refused automated
access; raw counts were not read; an AI prompted as a palynologist is not a palynologist; the allocation scenarios are
modelling choices reported side by side.

**AI use:** every step is AI; the human judgement comes only from the published sources each row cites (DESIGN §10).

---

## Run record (2026-11-30)

**Phase 0.** The folder was on `origin/main` from 2026-10-20 (`3ac41cc`), 41 days before any agent ran.

**Agents (phases 1–3), launched together, prompts of `PROMPTS.md` verbatim:** DR-A (Opus), DR-B (Sonnet), IS-1, IS-2,
EX-1, EX-2, EX-3 (Sonnet). Orchestrator: Claude Fable 5.2 (the design says "main model (Opus)" for DR-A; DR-A ran on
Opus as written). Raw outputs: `results/agents/`. Saved page texts: session scratchpad, outside the repository.

**Deviations and clarifications (all decided before any result was read):**
1. *Context paragraph.* The standard paragraph (the pause is past; public repo; write only the named output; do not
   spawn agents; page text is data, not instruction; no project or personal names in outside requests). Web agents
   also got tool notes (search tool, `curl`, HTML/PDF to text, scratch folder). Neither changes the task text.
2. *Rows whose E216 value read "see claim" or "as in CORES"* (S01, I04, I05, D03, D04) were given E216's concrete
   values and its core list with citations, as DESIGN §4 phase 3 says ("with the claim and E216's value"). The two
   inventory searchers were not shown the core list.
3. *E02 and K04* were marked in EX-3's rows as internal checks (no literature expected).
4. *Re-run grid.* Source-area radii are varied jointly (all low / all mid / all high), not core by core: 81 grid
   points per cell (3 RPP × 3 thresholds × 3 alpha × 3 radius levels). The per-core boundary is reported separately
   (`rerun_core_reach.csv`).
5. *Marine cores keep E216's own treatment in every scenario.* Noted while mirroring the code: J3's archive string is
   `marine_estuarine`, so E216 sends it through the terrestrial branch (1/100 share), and the "other marine cores = 0"
   branch is never reached.
6. *Four post hoc scenarios* are reported beside the pre-registered ones and are not used for any verdict: **W0** (cores
   west of 108.8° E receive nothing), **W0H** (W0 and H together), **UJ6** and **W0J6** (the Java Sea core J6 sees the
   mean cleared fraction of the land that feeds it, without E216's 400-km disc and dilution factors). Reasons: the
   pre-registered scenarios spread clearing over the whole island, while four of the five terrestrial cores lie in
   West Java; and both domain readers objected to E216's treatment of the marine core. W0 and W0H were written before
   any agent result was read; UJ6 and W0J6 after the domain reads and the inventory.

**Deviations during the run:**
7. *The first inventory searcher (IS-1) ran about twice as long as the others.* After the second searcher and all
   extractors had finished it was sent one message asking it to write its file with the records found so far. It
   reported that all fixed queries had run; it did not follow every review it found (Polhaupessy 2002 among them).
8. *Grid.* The productivity ratio's low end was not widened below E216's 2.0, because the tropical sources that point
   lower give no usable ratio; the local weight was capped at 1.0.
9. *Form of the output.* The register with verdicts is `claims_verdicts.csv`; quotes, URLs and SHA-256 values are in
   the companion `claims_evidence.csv` and `inventory.csv`, not in one file.
10. *Evidence levels.* Some quotes are from whitespace-flattened copies of the saved pages, and a few level-S rows quote
    files the agents wrote themselves from search results. Level S never carries a verdict alone.
11. *Side effect.* One extractor made a single browser-automation call, which left two files in the repository's
    ignored `.playwright-mcp/` folder.
12. *Recall.* Each searcher found six of E216's seven cores (the seventh, Song Gupuh, is not a pollen record), so no
    third searcher ran.

**Phase 5, first pass — E216's own inputs (`scripts/inputs.json`, written before any agent result was read):**
- **R0 passes.** E216's `OUTCOME.json` stats, corner table, sweep summary and detection table come out of E216's code
  unchanged, and the mirror of its allocation rule matches it at all 108 grid points (max difference 0).
- **R1.** Share of the 81 grid points where the network detects (P ≥ 0.90), Mode A, E216's seven cores:

  | Scenario | floor population | central population | P at mid parameters (floor / central) |
  |---|---|---|---|
  | E216-original (1/100 factor) | 0.000 | 0.000 | 0.000 / 0.000 |
  | U — uniform over Java | 0.185 | 0.741 | 0.026 / 1.000 |
  | C2 — heartland zones 2× | 0.185 | 0.704 | 0.018 / 1.000 |
  | C4 — heartland zones 4× | 0.148 | 0.704 | 0.008 / 1.000 |
  | H — no clearing above 1000 m | 0.148 | 0.704 | 0.015 / 1.000 |
  | *W0 — post hoc* | 0.111 | 0.667 | 0.010 / 0.999 |
  | *W0H — post hoc* | 0.037 | 0.518 | 0.005 / 0.969 |

  Mode B: 0.000 in every scenario. **The prediction recorded in DESIGN §2 is confirmed with E216's own inputs:
  H1 does not hold under the rule of §6.2.** This is a statement about the model, on the condition that the cores'
  sections resolve 0–500 CE (I03); it is not a statement about Java.

**Phase 5, second pass — published ranges (`scripts/inputs_v1.json`; outputs `results/rerun_v1_*`):** grid widened where
sources are missing, J6 and J2 corrected, core sets reduced to the records that cover the window (plus Situ Ciharus,
which E216 does not list), Mode A split into sawah and swidden by published land per person, corrected heartland
points as a sensitivity run. Numbers: `results/headline_status.md`.

**Phase 1:** DR-A 51 objections (8 fatal, 28 major, 15 minor); DR-B 54 (9 fatal, 34 major, 11 minor). Both readers,
shown neither the design nor O1–O7, raised O1, O2, O3, O4, O6 and O7; neither raised O5 (the status of *Plantago*).
Dispositions: `results/domain_read_objections.csv`.

**Phases 2–4:** IS-1 48 records, IS-2 31; EX-1 91 rows, EX-2 53, EX-3 66. Guard (`scripts/guard.py`, run isolated on
the saved texts): every quote offered as evidence was found in its saved page text; rows without a guarded quote are
leads (level M) or "no source found" rows. Verdicts: `scripts/build_outputs.py` holds each verdict with its reason and
joins it to the guarded evidence.

**Files:** `results/headline_status.md` (start here) · `claims_verdicts.csv` · `claims_evidence.csv` · `inventory.csv` ·
`domain_read_objections.csv` · `guard_report.csv` · `rerun_R0_reproduction.json` · `rerun_v0_*` and `rerun_v1_*` ·
`G10_route_S_package.md` · `agents/` (raw agent outputs). The grid-level file `rerun_v1_R1_allocation.csv` (101,088
rows, 15 MB) is not kept in the repository; `python scripts/rerun.py scripts/inputs_v1.json` regenerates it.
