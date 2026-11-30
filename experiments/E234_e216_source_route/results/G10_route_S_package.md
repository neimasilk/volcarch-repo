# E234 — SIG G10 route S package for E216 (2026-11-30)

For the `SIG_signoff.md` of any manuscript built on E216. Route S = the claims checked against published sources
(step 1), an AI domain read (step 2), and a statement in the manuscript (step 3). Rules: `DESIGN.md` §5–§6.

## Step 1 — claims against sources

Full table: `claims_verdicts.csv` (41 rows; one verdict and reason each). Evidence behind it: `claims_evidence.csv`
(210 extractor rows: finding, value, guarded quote, citation, URL, name and SHA-256 of the saved page text) and
`inventory.csv`. The guard (`guard_report.csv`) checked every quote against the saved page text: no quote that is
used as evidence failed; the rows without a guarded quote are leads (level M) or "no source found" rows.

| Verdict | All 41 rows | Tier 1 (15 rows that can change a headline) |
|---|---|---|
| AGREES | 6 | 1 (I02) |
| PARTLY | 12 | 2 (M01, P01) |
| DISAGREES | 15 | 8 (I01, I03, S01, S02, S03, M03, X01, E01) |
| NO SOURCE | 7 | 3 (M02, D01, D02) |
| INTERNAL | 1 | 1 (K04) |

**Route S status (§6.4): step 1 COMPLETE.** Three of the fifteen Tier-1 rows have no source, below the limit of four.
They are the local weight, the detection threshold and the natural-variance band: the three numbers that turn a
cleared fraction into "detected". A manuscript must name them as assumptions.

**Limits of the evidence.** Most publisher pages refused automated access, so many rows rest on abstracts (level A),
not full texts. Not reached: Sugita 2007a,b in full (the "Fig. 3" attribution stays unverified), the Dieng and
Teluk Banten articles in full, Stuijts 1993, the Poliakova thesis. Values for per-person land are indirect.

## Step 2 — AI domain read

Two readers prompted as a palynologist reviewing for *Vegetation History and Archaeobotany*, blind to each other, to
the design and to the register: DR-A (Opus) 51 objections, DR-B (Sonnet) 54. Both recommended rejection of the plan as
it stands. Table with dispositions: `domain_read_objections.csv`.

| Disposition | Objections |
|---|---|
| fixed by the re-run | 21 |
| claim downgraded or withdrawn | 36 |
| rejected with a source | 0 |
| open, to be stated in the manuscript | 48 |

Of the seven observations made while designing E234 (O1–O7), both readers raised six unprompted: the 1/100 factor
(O1), the land per person (O2), the constants never swept (O3), the misplaced points (O4), the Brantas outside the
Solo basin (O6) and the undocumented inventory (O7). Neither raised the status of *Plantago* (O5).

The largest open group, which no re-run can close: the model has never been compared with an observed record; the
threshold is a convention, not a detection limit; a rise in total non-arboreal pollen is not a specific sign of
farming in volcanic Java, where eruptions produce the same pattern; one core cannot settle a population question.

**An AI prompted as a palynologist is not a palynologist.** It finds what a careful reader of the files can find; it
does not carry field knowledge of these basins.

## Step 3 — facts for the statement in a manuscript (the PI writes the sentence, G16)

- The assumptions of the detection model were checked against published sources by AI agents (Claude models),
  with every quotation verified against the saved source text by script; the table of claims and verdicts is deposited.
- Two AI readers prompted as specialist reviewers read the plan; their objections and what was done about each are
  deposited.
- No palynologist has read the work. A reading was not requested for E216 after July 2026.
- Three model parameters have no published source and are stated as assumptions.

## What the PI decides (DESIGN §9; nothing applied)

- Whether line 03 rule 2 becomes "route H or route S". E234 shows what route S finds; it also shows that E216 in its
  present form would not pass either route.
- Whether E216 is rebuilt along `headline_status.md` ("What E216 would need"), or parked with these results as its
  closing record. The second costs no writing hours.
