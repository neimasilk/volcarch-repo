"""E237 step 5: draw the two hand-check samples fixed in DESIGN §3 (seed 20261130), after the run, before any checking.

usage: python -X utf8 05_samples.py
in:    results/text_log.csv (final, full run), results/e237_records.csv
out:   results/recall_sample_docs.csv  60 readable documents drawn from the frame; the second, independent reading
                                       lists every radiometric date in them (the reader never sees pipeline output)
       results/precision_sample.csv    100 verified radiometric records outside the pre-400 candidate list
                                       ("younger or much older"), each to be judged against its PDF page
Both draws use their own random.Random(20261130); the frame order (download_log) fixes the population order.
"""
import csv, random, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
SEED, N_RECALL, N_PREC = 20261130, 60, 100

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
print(f"recall sample: {len(docs)} of {len(pop)} readable; precision sample: {len(pick)} of {len(other)} other radiometric records")
