# Radiometric dates printed in five Indonesian archaeology journals, with a page-checked register of dates before 400 CE

Version 1.0, December 2026. Mukhlis Amien, Universitas Bhinneka Nusantara, Indonesia (ORCID 0000-0002-1848-167X).

## What this is

Many laboratory dates from Indonesian archaeology were printed in national journals and are hard to find from outside. This dataset
lists the radiometric dates (radiocarbon, luminescence, uranium-series) that two language models found in the readable articles of
*Berkala Arkeologi*, *Amerta*, *Naditira Widya*, *Kalpataru* and *Purbawidya* (journal portal of the Indonesian research agency BRIN,
article list of 15 October 2026).

**It is not complete.** Estimated completeness is 0.81 (90 % interval 0.66 to 0.95) for Indonesian archaeological dates in the readable
articles. The absence of a date or a site here means nothing.

## Files (UTF-8, comma-separated)

| File | Rows | Content | Checked against the page? |
|---|---|---|---|
| `register_pre400.csv` | 169 | distinct dates before 400 CE, one row per date | yes, every row |
| `radiometric_records.csv` | 1,403 | all extracted records, one row per mention in an article | 409 of them; see `page_check` |
| `articles.csv` | 1,676 | every item in the five journals' article lists, with its reading status | – |
| `completeness_check.csv` | 148 | dates listed by an independent reading of 116 articles, and whether the extraction found them | – |

**Which file to use.** For early dates use `register_pre400.csv`. Use `radiometric_records.csv` to find where a date is printed; it holds
errors, repeats the same date for every article and for both models, and must be checked before it is analysed.

## How it was made

1. The article lists hold 1,676 items. 1,546 had a PDF, and 1,366 had usable text (text layer or OCR). By their titles, most of the 180
   others are covers and prefaces. *Kalpataru* is the largest gap: 105 of its 125 items had no PDF on the portal.
2. Two language models each read the whole text: DeepSeek (`deepseek-flash`) and GLM (`glm-5.3-flash`). A record was kept only if its
   quotation occurs in the article and contains the number.
3. A date counts as before 400 CE if the printed calibrated range ends before 400 CE or, without such a range, if the age minus twice its
   error is at least 1750 BP (more than 1550 for cal BP). Dates printed with neither an error nor a range are only in
   `radiometric_records.csv`.
4. Every candidate before 400 CE was compared with an image of the PDF page. Repeats were merged by hand; occupation spans, estimates from
   style and misread centuries were removed.

**Who checked.** The page comparisons were done by language-model readers (Claude Sonnet) and reviewed by a second model (Claude Opus). Rows
with deliberately altered ages were mixed in to test the readers. The author looked through the register. **No archaeologist or dating
specialist has checked it.** Cite the original article, and look at its page before you rely on a date.

## Quality

| Measure | Result |
|---|---|
| Completeness, all Indonesian archaeological dates | 0.81 (90 % interval 0.66–0.95); 133 of 148 dates found |
| Completeness, uncalibrated or calibrated BP ages before 400 CE | 0.75 (0.51–1.00); 65 of 71 |
| Accuracy of 100 random records outside the pre-400 candidates | date and site right in 95 (95 % interval 89–98); every field right in 86 |

The completeness figures are weighted for the sampling design (60 random articles, and 60 more from articles with a clear textual sign of a
laboratory date; four articles are in both). The weighted estimate and the raw count therefore differ. What was missed is mostly printed in
figures, given only as a century, or lacks an error. The most frequent wrong field is `lab_code` (10 of the 14 records with an error): the
name of the laboratory, a sample number or a trench stands in its place.

The experiment had set 0.80 as its threshold for success before the measurement. The result passes narrowly, the interval includes values
below the threshold, and the first model alone reached 0.74.

## Columns of `register_pre400.csv`

| Column | Meaning |
|---|---|
| `date_id` | E237-001 to E237-169 |
| `site`, `province`, `regency` | Indonesian names; some provinces and regencies were supplied by the reader (see `note`); empty = not known |
| `age`, `age_error`, `unit` | the date as printed, rounded to whole years. BP = as printed, normally uncalibrated. `years ago` = printed "tahun" or "tahun lalu" |
| `range_older`, `range_younger` | used only when the article prints a range and no age (17 dates) |
| `method` | C14, AMS, TL, U-series |
| `context` | `human` (153), `doubtful` (9), `soil` (4), `fossil` (3) |
| `lab_code_as_printed` | what the page gives. 38 dates have a sample-specific number; "P3G" and "P3G 1997" name a laboratory, perhaps with a year |
| `measured_by_article_team` | 1 = the article presents the date as its own team's (35 dates) |
| `n_articles`, `articles` | articles in which the date was found; identifiers as in `articles.csv` |
| `readings_as_printed` | the date on each page that was compared, with the PDF page number. Articles sometimes disagree |
| `in_compilations` | found, by laboratory code or by age, error and site, in one of four compilations (below) |
| `note` | sample, conflicts between articles, doubts expressed by the authors |

**Before you calibrate or count.** Shell, bone and soil dates need their own treatment. Two rows can be one sample where articles disagree
(for example Song Gentong). One date is known to be missing: 2770±120 BP at Telling, Minahasa (see row E237-151).

Of the 153 dates from a human context, 27 are also in one of these compilations: Cochrane, Rieth and Filimoehala 2021
(doi:10.1371/journal.pone.0251407, S1 File); Kaharudin, Alifah, Ramadhan and Kealy 2020 (*JIPA* 44, Table 1); Bronson and Glover 1984
(*SPAFA Digest* 5(2)); Mini-NusaRC v3 (doi:10.5281/zenodo.21882247). Their scope is limited, so an empty cell does not mean that a date is new
to science.

## Columns of `radiometric_records.csv`

`record_id`; `article`; `pdf_page`; `site`; `country`; `in_indonesia` (yes, no, unclear: 80 records are from other countries);
`archaeological_context`; `location_as_stated`; `method`; `lab_code`; `age_value`, `age_error`, `age_unit`; `range_start` to
`range_end_unit`; `calibrated_range_as_stated`; `material`; `sample_context`; `own_or_cited`; `cited_from`: all **as extracted by the model**,
with the article's own number format (6.065 can mean 6065). Added afterwards:

| Column | Meaning |
|---|---|
| `model` | DeepSeek or GLM. The same mention can appear once for each |
| `text_match` | the quotation was found in the text letter by letter (`verbatim`), or after removing spaces and signs |
| `pre400_rule` | yes, no, near (up to 300 years too young for the rule), or no error printed; computed from the extracted fields |
| `same_date_key` | equal for records with the same laboratory code, or the same site, age, error and range. Spellings vary, so it splits some dates |
| `date_id` | the matching row of `register_pre400.csv` |
| `page_check` | `correct`, `wrong_field` or `not checked` |
| `wrong_fields`, `page_reading` | which field is wrong, and what the page prints. The extracted value was left as it was |
| `not_in_register_because` | reason why a page-checked record is not in the register |

## Columns of the other files

`articles.csv`: `article` (identifier), `journal`, `authors`, `title`, `issue`, `year`, `url`, `status` (`read`, `PDF without usable text`,
`no PDF available`), `completeness_sample` (1 = read independently), `n_records`, `n_pre400_dates`.

`completeness_check.csv`: the date as the independent reader (Claude Sonnet, without access to the extraction) listed it; `stratum`
(strong or weak textual sign of a laboratory date); `in_random_60`; `age_rests_on_several_methods`; `found_by_extraction`; `comment`.

## Left out

- The quotations used for checking, because the texts belong to the authors and journals. Article and page number are given instead.
- Site coordinates printed in some articles, to protect the sites.

## Licence and citation

CC BY 4.0 for this compilation. The dates are the work of the excavators, laboratories and authors named in the articles: please cite the
article as well as this dataset. The DOI is on the Zenodo record.

Code, design and all intermediate results: https://github.com/neimasilk/volcarch-repo, folder `experiments/E237_register_dated_contexts`.
Corrections are welcome there as issues.
