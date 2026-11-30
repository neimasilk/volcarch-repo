# E234 — status of E216's headline claims (2026-11-30)

Rules: `DESIGN.md` §6.2. Numbers: `rerun_v1_*.csv` (published ranges, `scripts/inputs_v1.json`); `rerun_v0_*.csv` holds
the same run on E216's own inputs. A "share" is the share of the 81 grid points (3 productivity ratios × 3 thresholds ×
3 local weights × 3 source-area levels) at which the network detects with P ≥ 0.90. It is not a probability.
**Sentences for a manuscript are the PI's to write (G16); this file gives the content as numbers.**

| | E216 said | Status | What the numbers are now |
|---|---|---|---|
| **H1** | Zero of seven cores can resolve heartland clearing; P = 0.000 at all 27 grid points, "at any parameter setting" | **CHANGES — withdrawn as stated** | See below |
| **H2 (a)** | OUTCOME-3 rests on the resolution gap | **restated as H1** | — |
| **H2 (b)** | …and on the calibration that cannot be extracted | **HOLDS by its rule, reason corrected** | No open raw counts for J1 or J2. But the J2 article is open access (percentages in a figure), and J6 and J4 counts are open (PANGAEA, Neotoma). "Paywalled" is not the reason |
| **H3** | The decisive missing core: lowland lake or swamp within 20 km of the points; Oryza-type + Poaceae + Trema + charcoal; ~20 AMS dates; USD 8–15k | **CHANGES** | See below |
| **H4** | At floor population + uniform clearing even a co-located core fails (12.6 pp < 17.5 pp; 85 % of the grid) | **HOLDS in direction; numbers change; depends on land per person** | See below |
| **H5** | The dispersed mode (B) is invisible to pollen at every core | **CHANGES slightly** | Below threshold at mid parameters in every scenario. The network detects it at 0–4 % of the grid (only where the threshold is 7.5 pp); a co-located core at 0–30 % |

E216's outcome label stays **OUTCOME-3**: its pre-registered rule sends a NO-GO at step S2 there whatever the re-run
gives (DESIGN §6.3). E234 changes the claims, not the label.

## H1 — what replaces "0.000 at every grid point"

Mode A, E216's population-to-land coupling (1.84 ha per person):

| Cores | Scenario | floor (631,059) | central (1,270,000) |
|---|---|---|---|
| E216's seven | E216-original (1/100 factor) | 0.00 | 0.00 |
| E216's seven | U — uniform over Java | 0.30 | 0.59 |
| E216's seven | C4 — heartland zones 4× | 0.30 | 0.52 |
| E216's seven | H — nothing above 1000 m | 0.30 | 0.52 |
| **Records with a dated 0–500 CE section: J2, J6 and Situ Ciharus (not in E216)** | U | 0.30 | 0.48 |
| the same three | *W0, post hoc — nothing west of 108.8° E* | 0.00 | 0.00 |
| the same three | *W0J6, post hoc — W0, J6 as integrator of its river basin* | 0.26 | 0.44 |
| the same three plus J1 (sources conflict) | *W0, post hoc* | 0.26 | 0.44 |

At mid parameters, network P for the central population is 0.97–1.00 in every scenario except E216-original (and W0
for the three-record set, where it is 0); for the floor population it is 0.03 or less everywhere.

What this says, and what it does not:
- **The zero came from the 1/100 factor, not from source-area geometry.** With clearing spread over the island, E216's
  own formula predicts a detectable rise at any terrestrial core for the central population.
- **Which of the seven cores can test 0–500 CE:** two have a dated section in the window (J2 Rawa Danau, J6 Java Sea).
  For J1 Dieng the sources conflict: the paper's abstract gives a basal date of 1340 BP, the database sheet lists ten
  dates with inversions, 1450, 1600 and 3700 BP among them. Four do not: J3 covers a few centuries, the published J4
  record ends at 5,006 cal BP, J5's youngest date is 3265 BP with the section above undated, J7 is not a pollen record.
- **Every terrestrial record with an established section in the window lies in West Java** (Rawa Danau; Situ Ciharus
  and other highland cores of Stuijts). If the population lived only in Central and East Java, they say nothing
  (W0 = 0.00). The witnesses would then be Dieng, if its record reaches the window, and the Java Sea core off the Solo
  mouth, if it is read as an integrator of its river basin, which E216 did not do.
- **So the existing records bear on an island-wide Mode A population of the central size, not on a regional one.**
- **The inventory is larger than E216's.** Two blind searches found about twenty Java records E216 does not list,
  most through the Indo-Pacific Pollen Database sheet (`inventory.csv`, 79 rows from the two searchers).

## The land per person decides almost everything (E01)

| Land model | cleared share of Java, central population | network share (three records with coverage, U) floor / central | co-located core, 4× clustering: rise at mid, central |
|---|---|---|---|
| E216 coupling (1.84 ha/person) | 18.1 % | 0.30 / 0.48 | 48.8 pp |
| Sawah, published 0.05–0.30 ha/person | 0.5–3.0 % | 0.00 / 0.00–0.07 | 3.1–15.8 pp (below 17.5) |
| Swidden with fallow, published 1.8–5.0 ha/person | 17.7–49.2 % | 0.30–0.59 / 0.48–0.70 | 48.4–55.0 pp |

With published wet-rice land needs, neither the existing network nor a core placed at the heartland detects a
central-sized population at mid parameters. The swidden figures include fallow, which is regrowth and not open land;
they are an upper bound.

## H3 — what changes in "the decisive missing core"

- **Diagnostic taxa (X01, X02):** rice pollen cannot be told from wild grass pollen with confidence, and cultigen
  pollen appears very late even where clearance is documented. Target becomes: large Poaceae as a weak indicator,
  rice phytoliths, microcharcoal; Trema and Macaranga as regrowth taxa, not human indicators.
- **Where (K03, I06, I07):** the E216 "Kedu" point lies in uplands 25 km from Borobudur; the "Brantas headwaters" point
  is Kediri city. A candidate archive exists near Borobudur (palaeolake clays, dated down to 1,700 ± 160 BP, pollen so
  far presence-only in undated samples). None was found within 20 km of Kediri.
- **"Would settle the question" (K04, E01):** only under E216's land coupling. See the table above.
- **Dates and cost (K01, K02):** "about 20 dates" has no source; 20 AMS dates cost from about USD 5,800 to about
  GBP 7,800 or EUR 9,800 at published list prices; no source for the coring cost.
- **Kill switch (§6.1): not triggered.** No dated pollen or charcoal sequence covering 0–500 CE lies within 20 km of
  either E216 point, Borobudur, Prambanan or Kediri.

## H4 — the co-located core, E216 coupling

| Population | clustering | local cleared | rise at mid | share of grid detecting |
|---|---|---|---|---|
| floor | uniform | 9.0 % | 12.6 pp | 0.30 (E216: 0.15 on its narrower grid) |
| floor | 4× | 36.0 % | 34.5 pp | 0.67 |
| central | uniform | 18.1 % | 21.9 pp | 0.52 |
| central | 4× | 72.5 % | 48.8 pp | 0.85 |

The conservative corner still fails in 70 % of the grid. The shares fell for the other corners because the grid now
includes thresholds up to 40 pp and local weights down to 0.2, which have no published source (M02, D01).

## What E216 would need before a manuscript

1. Withdraw H1 as stated; replace it with the table above and the list of which records cover the window.
2. Stop calling the model REVEALS (M03); state the threshold, the local weight and the noise band as assumptions
   (D01, M02, D02 — the three load-bearing rows with no source).
3. Replace the single land coupling by sawah and swidden cases (E01).
4. Correct the citations (P01, P06, P07) and the geography (I04, I06, I07, I08, S04).
5. A natural next experiment, not run here: read the open Java Sea counts (J6) and the open Rawa Danau diagram (J2)
   against the model's prediction. That is the comparison of prediction with observation both domain readers asked for.
