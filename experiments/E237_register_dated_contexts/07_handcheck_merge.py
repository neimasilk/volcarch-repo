"""E237 step 7: merge the readers' judgements with the key; report decoy detection first, then the verdicts.

usage: python -X utf8 07_handcheck_merge.py DIR [2]      (DIR holds judged_<k>.csv; packs not yet judged are listed)
out:   results/handcheck_judged.csv   (only when all packs are in)
"""
import collections, csv, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE, D = Path(__file__).resolve().parent, Path(sys.argv[1])
N = "2" if len(sys.argv) > 2 else ""  # 2 = the second check (A4)
rd = lambda p: list(csv.DictReader(p.open(encoding="utf-8-sig")))
key = {r["id"]: r for r in rd(HERE / f"results/handcheck{N}_key.csv")}
packs = {p.stem[-1]: [r["id"] for r in rd(p)] for p in sorted(D.glob("pack_*.csv"))}
got, missing = {}, []
for k, ids in packs.items():
    f = D / f"judged_{k}.csv"
    if not f.exists():
        missing.append(k)
        continue
    rows = rd(f)
    if sorted(r["id"] for r in rows) != sorted(ids):
        print("pack", k, "INCOMPLETE:", len(rows), "of", len(ids), "missing", sorted(set(ids) - {r["id"] for r in rows})[:10])
        missing.append(k)
        continue
    got.update({r["id"]: {**r, "pack": k} for r in rows})
dec = [i for i in got if key[i]["kind"] == "decoy"]
hit = [i for i in dec if got[i]["verdict"] in ("wrong_field", "not_on_page")]
print("packs still open:", missing or "none")
print(f"decoys noticed: {len(hit)} of {len(dec)}")
for i in dec:
    print("  ", i, "shown", key[i]["age_value"], "true", key[i]["true_age"], "->", got[i]["verdict"], got[i]["printed_age"])
real = [i for i in got if key[i]["kind"] != "decoy"]
print("real records:", len(real), dict(collections.Counter((key[i]["kind"], got[i]["verdict"]) for i in real)))
for i in real:
    if got[i]["verdict"] != "correct":
        print("  ", i, key[i]["kind"], key[i]["doc"], "p", key[i]["pdf_page"], "|", key[i]["site"], key[i]["age_value"], key[i]["age_error"], key[i]["age_unit"], "|", got[i]["verdict"], got[i]["wrong_fields"], "| printed", got[i]["printed_age"], got[i]["printed_error"], got[i]["printed_unit"], "|", got[i]["note"][:140])
print("in Indonesia:", dict(collections.Counter(got[i]["in_indonesia"] for i in real)), "| human activity:", dict(collections.Counter(got[i]["dates_human_activity"] for i in real)))
if not missing:
    out = [{**{k: key[i][k] for k in key[i]}, **{f"j_{k}": v for k, v in got[i].items() if k != "id"}} for i in sorted(got)]
    with (HERE / f"results/handcheck{N}_judged.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"written: results/handcheck{N}_judged.csv", len(out))
