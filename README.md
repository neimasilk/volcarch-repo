# VOLCARCH

**A computational research repository on Java's early record: what volcanoes bury, and what records leave out.**
Original project title: *Volcanic Taphonomic Bias in Indonesian Archaeological Records*.

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Docs-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

> **Read this first (rewritten 2026-11-30).** Earlier versions of this page presented results that the project has
> since withdrawn after auditing its own work: the multi-factor "visibility cascade", a Java-wide burial rate of
> 4.4 mm/yr, a temple–inscription spatial segregation, a "West Java control", and site-count and population estimates
> built on them. None of these should be cited from this repository. What was withdrawn, and why, is listed in
> [`docs/CRITIQUE_LEDGER.md`](docs/CRITIQUE_LEDGER.md) and summarised below.

---

## The question

This repository began in February 2026 with one question: *was there a society in Java before about 400 CE, the date of
the first inscriptions, and did volcanism erase its record?*

## Where the question stands

This is the project's own working assessment (a research note, not a peer-reviewed result):
[`docs/research_notes/OBJECTIVE_ANSWER_20261001.md`](docs/research_notes/OBJECTIVE_ANSWER_20261001.md), in Indonesian.

- **What begins around 400 CE is the habit of carving Sanskrit royal inscriptions in stone**, which arrived across
  Southeast Asia in stages. It is not the beginning of society, and volcanism is not needed to explain it. Complex
  societies before 400 CE are documented by archaeology on Java's and Bali's coasts and by foreign texts.
- **Burial by volcanic deposits is real in specific zones.** In the lahar corridors of the Merapi ring plain, temple
  floors of the 9th century now lie about 2–7 m below the surface, so earlier surfaces there are at least as deep.
- **Whether those buried earlier surfaces were inhabited has not been tested**, and it cannot be settled from a desk.
  It needs dated sections or excavation data. The project has parked this question until such data or a field partner
  exists.

## What the project works on now

Since November 2026 the programme is **records taphonomy**: measuring how the records themselves — inscriptions,
excavation reports, databases, colonial archives, model evaluations — filter and distort what we think we know. The
results that survived the project's audits are all of this kind:

| Output | What it shows | Status |
|---|---|---|
| **P2** Settlement model (JCAA) | A reported gain in presence–background site modelling was largely an artefact of scoring each design on its own background; a corrected protocol | In review, round 2 |
| **P8** Linguistic fossils (*Oceanic Linguistics*) | What "uncoded" forms in a cognate database do and do not tell about substrate vocabulary in Sulawesi languages | Accepted pending revisions (Oct 2026); revision in second review. Preprint arXiv:2604.00023 |
| **P23** Village names in 8th–10th c. Old Javanese charters | Extracting the names is cheap and checkable; locating the villages is the bottleneck | In preparation |
| **D1** Colonial archaeological register | 52 entries | Published: [10.5281/zenodo.21882007](https://doi.org/10.5281/zenodo.21882007) |
| **D2** Mini-NusaRC radiocarbon table | 80 sites | Published: [10.5281/zenodo.21882247](https://doi.org/10.5281/zenodo.21882247) |
| P8 data release | Word lists, labels, scripts | Published: [10.5281/zenodo.23202245](https://doi.org/10.5281/zenodo.23202245) |

## Withdrawn or corrected by the project itself

| Claim once made here | What the audit found |
|---|---|
| Temples and inscriptions occupy separate landscapes ("Two Javas") | A geocoding artefact: 175 inscriptions sat on 42 coordinates. Paper withdrawn from the journal, October 2026 |
| A Java-wide burial rate of 4.4 mm/yr and a general "detection horizon" | Rates came from assumed monument ages and vary by about an order of magnitude; the horizon holds only in specific lahar corridors |
| A site deficit near volcanoes that survives survey control | The coefficient had been read with the wrong sign |
| A five-factor "visibility cascade" matching the observed record | Over-parameterised; most random parameter draws match equally well. Kept only as illustration |
| A "West Java control" for volcanic burial | Three of its four arms were factually wrong, and coast versus interior confounds it |
| Deep-time sites lie 90–170 km from volcanoes | An inventory with 7 of Java's 30 volcanoes; the real figure is 33–53 km. Rejected in peer review, June 2026 |

The preprint at [10.5281/zenodo.19081502](https://doi.org/10.5281/zenodo.19081502) carries a correction notice
(2 October 2026) for the passages affected.

## Repository layout

```
lines/          entry layer: one folder per line of inquiry (contract + current state, pointers only)
experiments/    228 numbered experiments (E001–E236), each with a README: hypothesis, method, data, result, status
papers/         manuscripts and their revision records; parked papers keep a PARKED.md with unpark conditions
data/           raw (never modified) and processed data; sources and licences in data/sources.md
tools/          shared scripts (document-sync check, experiment index, text pipelines)
docs/           WORKSTATE.md (dashboard) · JOURNAL.md (append-only log) · CRITIQUE_LEDGER.md ·
                SUBMISSION_INTEGRITY_GATE.md · L1_CONSTITUTION.md · research_notes/ · archive/
```

Failed and refuted experiments are kept and labelled, not deleted. Most of the 228 experiments date from the first
ten weeks; a large share were later downgraded, and each README states its current status. Setup: [`SETUP.md`](SETUP.md).

## Use of AI

This project is AI-assisted throughout: experiment code, analyses, audits and most internal documents were produced
with large language models (mainly Claude) under the author's direction. Each manuscript carries its own statement of
what AI did. Where a journal requires author-written text, the text is written by the author.

## Contact and collaboration

Mukhlis Amien, Universitas Bhinneka Nusantara, Malang, Indonesia — **amien@ubhinus.ac.id**.
Archaeologists, palynologists and geoarchaeologists working on Java are especially welcome: the open question above
can only be settled with field data.

## How to cite

Cite the specific paper or dataset (DOIs above). For the repository as a whole:

```bibtex
@misc{amien2026volcarch,
  author    = {Amien, Mukhlis},
  title     = {{VOLCARCH}: research repository},
  year      = {2026},
  url       = {https://doi.org/10.5281/zenodo.19081502},
  note      = {See the correction notice on the record}
}
```

## License

Code: MIT · Papers and documents: CC BY 4.0 · Data: see the source licences in `data/sources.md`.
