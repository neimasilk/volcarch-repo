"""E237 step 14: precision of the 100 sampled records (rule fixed in 12_audit_packs.py before the reading).
usage: python -X utf8 14_precision.py DIR     (DIR holds judged_1..3.csv)    out: results/precision_judged.csv, results/precision_summary.json"""
import collections, csv, json, math, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
rd = lambda p: list(csv.DictReader(Path(p).open(encoding="utf-8-sig")))
key = {r["id"]: r for r in rd(HERE / "results/precision_key.csv")}
J = {r["id"]: r for k in (1, 2, 3) for r in rd(f"{sys.argv[1]}/judged_{k}.csv")}
assert set(J) == set(key)
DATE = {"site", "age_value", "age_error", "age_unit", "calibrated_range_as_stated", "range"}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


dec = [i for i in key if key[i]["kind"] == "decoy"]
print("decoys noticed", sum(J[i]["verdict"] != "correct" for i in dec), "of", len(dec), [(i, key[i]["age_value"], key[i]["true_age"], J[i]["printed_age"]) for i in dec])
S = [i for i in key if key[i]["kind"] == "sample"]
wrong = lambda i: {w.strip() for w in J[i]["wrong_fields"].split(";") if w.strip()}
full = [i for i in S if J[i]["verdict"] == "correct"]
date_ok = [i for i in S if J[i]["verdict"] == "correct" or (J[i]["verdict"] == "wrong_field" and not wrong(i) & DATE)]
out = {"records": len(S), "verdicts": dict(collections.Counter(J[i]["verdict"] for i in S)), "wrong_fields": dict(collections.Counter(w for i in S for w in wrong(i))),
       "date_and_site_correct": [len(date_ok), wilson(len(date_ok), len(S))], "all_fields_correct": [len(full), wilson(len(full), len(S))],
       "radiometric_on_page": dict(collections.Counter(J[i]["radiometric"].lower().split()[0] for i in S)), "in_indonesia": dict(collections.Counter(J[i]["in_indonesia"] for i in S))}
(HERE / "results/precision_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
for i in S:
    if J[i]["verdict"] != "correct":
        print(i, key[i]["doc"], "p" + key[i]["pdf_page"], key[i]["site"][:30], key[i]["age_value"], "|", J[i]["wrong_fields"], "| printed", J[i]["printed_age"], J[i]["printed_range"], "|", J[i]["note"][:130])
with (HERE / "results/precision_judged.csv").open("w", newline="", encoding="utf-8") as f:
    rows = [{**key[i], **{f"j_{k}": v for k, v in J[i].items() if k != "id"}} for i in sorted(key)]
    w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
