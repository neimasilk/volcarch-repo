"""E237 step 5: draw the two hand-check samples fixed in DESIGN §3 (seed 20261130), after the run, before any checking.

usage: python -X utf8 05_samples.py recall       needs only text_log.csv; may be drawn while the second pass (A4) is running
       python -X utf8 05_samples.py precision    needs the final e237_records.csv (union of both passes)
in:    results/text_log.csv (final, full run), results/e237_records.csv
out:   results/recall_sample_docs.csv  60 readable documents drawn from the frame; the second, independent reading
                                       lists every radiometric date in them (the reader never sees pipeline output)
       results/recall_sample_strong.csv 60 more, drawn only from documents with a strong textual sign of a laboratory date
                                       (amendment A1, 2026-12-22, README; the sign is a regex on the text, no model output)
       results/recall_strata.csv       the stratum of every readable document, for the weighted estimate
       results/precision_sample.csv    100 verified radiometric records outside the pre-400 candidate list
                                       ("younger or much older"), each to be judged against its PDF page
The two pre-registered draws use their own random.Random(20261130), the A1 draw random.Random(20261222); the frame order
(download_log) fixes the population order.
"""
import csv, json, random, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
SEED, N_RECALL, N_PREC = 20261130, 60, 100
SEED_A1, N_STRONG = 20261222, 60
TXT_DIR = HERE.parents[1] / "data/raw/e225_corpus/text_e237"
# A1: something that normally only a laboratory date prints. On the E225 random arm it marks 18 of 135 readable documents,
# which hold 38 of the 40 radiometric records found there.
LAB = (r"(?:Wk|Beta|ANU|ANUA|OZ[A-Z]?|NZA|SANU|GrN|GrA|Poz|UGa|BGS|IAEA|SUA|KIA|UCIAMS|D-AMS|PLD|SNU|TKa|CAMS|Ua|OxA|IAAA"
       r"|UBA|GX|NTU|P3G|ARP)\s*[-–]?\s*\d{3,6}")
STRONG = re.compile(r"\d[\d.,]*\s*(?:±|\+/-|\+-|\+\s?-)\s*\d+\s*(?:cal\.?\s*)?(?:B\.?\s?P|BP|tahun|years|yrs|ka|SM|BC|AD)|\b" + LAB
                    + r"|radio\s*karbon|radiocarbon|\bC-?\s?14\b|\b14\s?C\b|karbon\s*14|\bcal\.?\s?BP\b|termoluminesen|thermolumin"
                    r"|\bOSL\b|luminescence", re.I)

if len(sys.argv) != 2 or sys.argv[1] not in ("recall", "precision"):
    sys.exit(__doc__)
if sys.argv[1] == "precision":
    recs = list(csv.DictReader((HERE / "results/e237_records.csv").open(encoding="utf-8")))
    other = [r for r in recs if r["verified"] == "1" and r["radiometric"] == "yes" and r["candidate"] == "0"]
    pick = random.Random(SEED).sample(other, min(N_PREC, len(other)))
    fields = ["draw", "doc", "page", "site", "country", "method", "lab_code", "age_value", "age_error", "age_unit",
              "range_start", "range_start_unit", "range_end", "range_end_unit", "pre400", "reason", "own_or_cited", "quote",
              "judged_correct", "judge_note"]
    with (HERE / "results/precision_sample.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(pick, 1):
            w.writerow({**{k: r.get(k, "") for k in fields}, "draw": i, "judged_correct": "", "judge_note": ""})
    print(f"precision sample: {len(pick)} of {len(other)} other radiometric records")
    sys.exit()

order = [r["file"] for r in csv.DictReader((HERE / "results/download_log.csv").open(encoding="utf-8")) if r["file"]]
readable = {r["file"] for r in csv.DictReader((HERE / "results/text_log.csv").open(encoding="utf-8")) if r["readable"] == "1"}
pop = [f for f in order if f in readable]
assert len(pop) > 1000, "text_log.csv must be the full run, not a shard or a smoke test"
docs = random.Random(SEED).sample(pop, N_RECALL)
with (HERE / "results/recall_sample_docs.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["draw", "file"])
    for i, d in enumerate(docs, 1):
        w.writerow([i, d])

def is_strong(name):
    pages = json.loads((TXT_DIR / (Path(name).stem + ".json")).read_text(encoding="utf-8"))["pages"]
    return any(STRONG.search(p) for p in pages)


strong = {f: is_strong(f) for f in pop}
with (HERE / "results/recall_strata.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["file", "strong"])
    w.writerows([f_, int(s)] for f_, s in strong.items())
pop_strong = [f for f in pop if strong[f]]
extra = random.Random(SEED_A1).sample(pop_strong, min(N_STRONG, len(pop_strong)))
with (HERE / "results/recall_sample_strong.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["draw", "file", "also_in_random_60"])
    for i, d in enumerate(extra, 1):
        w.writerow([i, d, int(d in set(docs))])
print(f"A1: {len(pop_strong)} strong of {len(pop)} readable; {len(extra)} drawn; "
      f"{sum(strong[d] for d in docs)} strong in the random 60")
print(f"recall sample: {len(docs)} of {len(pop)} readable")
