# E237 recall: the independent reading. Rules fixed on 2026-12-22, before any reader opened a document

**Sample:** `results/recall_sample_docs.csv` (60 random, DESIGN §3) and `results/recall_sample_strong.csv` (60 strong-sign, A1): 116 documents,
1,747 pages. **Readers:** separate Claude agents that get the page texts and page images only. They may not open the experiment folder and
are not told what the pipeline found. The controller (Claude) checks their list against the page images.

**What a reader lists:** every age or date in the document that is presented as the result of a laboratory dating method, for any site, own or
cited, in text, table, figure or note. One row per dated sample or result; the uncalibrated and calibrated values of one sample are one row.

| Class | Meaning | In the recall denominator |
|---|---|---|
| **A** | C14/AMS, TL, OSL or U-series result: the article names the method for it, or prints ± error, a laboratory code or cal BP | yes, if the site is in Indonesia and the context archaeological |
| **B** | an age for a site with no method, error or code ("sekitar 3.500 tahun yang lalu") | no; the number found is reported |
| **C** | another method (ESR, Ar-Ar …), or a natural layer without human traces | no |

**Found by the pipeline** = a verified radiometric record of the same document with the same age, or the same calibrated range end, or the
same laboratory code. A record found with another wrong field counts as found; such records are counted apart.
**Denominator** = the readers' class A rows that the controller confirms on the page. Dates that the pipeline has and the readers missed are
**not** added; their number is reported as the readers' own miss rate.
**Estimate:** as in A1 (weighted by stratum, 90 % bootstrap over documents), for the three versions of A4. The pre-400 part is reported beside it.
