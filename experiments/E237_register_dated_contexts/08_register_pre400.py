"""E237 step 8: the register of distinct pre-400 CE dates, from the page-checked records and the hand-written grouping.

usage: python -X utf8 08_register_pre400.py
in:    results/handcheck_judged.csv, results/candidates_pre400.csv, handcheck_groups.txt, handcheck_excluded.txt,
       results/step0_landlocked_kabupaten.csv
out:   results/register_pre400.csv, results/r1_r3_summary.json
Every page-checked record (decoys apart) must be in exactly one group or in the excluded list.
"""
import collections, csv, json, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
rd = lambda p: list(csv.DictReader((HERE / p).open(encoding="utf-8")))
# ids: a bare number is H### (first check), K### is the second check (amendment A4)
I = lambda s: s if s.startswith("K") else f"H{int(s):03d}"
J = {r["id"]: r for n in ("handcheck_judged", "handcheck2_judged") for r in rd(f"results/{n}.csv") if r["kind"] != "decoy"}
docs = {r["dedup_key"]: r["docs"].split() for r in rd("results/candidates_pre400.csv")}
strict = {(r["doc"], r["quote"]): r["quote_match"] for r in rd("results/candidates_pre400.csv")}
lines = lambda n: [[c.strip() for c in l.split(" ; ")] for l in (HERE / n).read_text(encoding="utf-8").splitlines() if l.strip() and l[0] != "#"]
G, X = lines("handcheck_groups.txt"), {I(a): b for a, b in lines("handcheck_excluded.txt")}
seen = collections.Counter([I(i) for g in G for i in g[4].split()] + list(X))
assert set(seen) == set(J), (sorted(set(J) - set(seen)), sorted(set(seen) - set(J)))
assert max(seen.values()) == 1, [i for i, n in seen.items() if n > 1]
LAND = {r["nama_kemendagri"].replace("Kabupaten ", "") for r in rd("results/step0_landlocked_kabupaten.csv") if r["landlocked"] == "True"}
R3P = ("Jawa Tengah", "DI Yogyakarta", "Jawa Timur")
rows = []
for site, prov, reg, date, ids, flag in G:
    m = [J[I(i)] for i in ids.split()]
    d = sorted({x for r in m for x in docs.get(r["dedup_key"], [r["doc"]])} | {r["doc"] for r in m})
    rows.append({"site": site, "province": prov, "regency": reg, "date": date, "flag": flag,
                 "lab_codes": " / ".join(sorted({r["j_printed_lab_code"] for r in m} - {""})),
                 "own_in_register": int(any(r["j_own_or_cited_correct"] == "own" for r in m)), "n_articles": len(d), "articles": " ".join(d),
                 "pages": " ".join(f"{r['doc']}:{r['pdf_page']}" for r in m),
                 "strict_guard": int(any(strict.get((r["doc"], r["quote"])) == "verbatim" for r in m)),
                 "ids": " ".join(map(I, ids.split())), "checked_in": "+".join(p for p, k in (("first check", "H"), ("second check", "K")) if any(I(i)[0] == k for i in ids.split())), "notes": " | ".join(r["j_note"] for r in m if r["j_note"])[:400]})
with (HERE / "results/register_pre400.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
c = collections.Counter
isl = lambda p: ("Jawa" if "Jawa" in p or "Yogya" in p else "Sumatra" if p in ("Aceh", "Jambi") or "Sumatera" in p else "Kalimantan" if "Kalimantan" in p
                 else "Sulawesi" if "Sulawesi" in p else "Papua" if "Papua" in p else "Maluku" if "Maluku" in p else "Bali-Nusa Tenggara")
S = {"records_page_checked": len(J), "excluded": len(X), "distinct_dates": len(rows), "by_flag": dict(c(r["flag"] for r in rows)),
     "distinct_sites_ok": len({r["site"] for r in rows if r["flag"] == "ok"}), "strict_guard_only": sum(r["strict_guard"] for r in rows),
     "own": sum(r["own_in_register"] for r in rows), "with_lab_code": sum(bool(r["lab_codes"]) for r in rows),
     "by_island": dict(c(isl(r["province"]) for r in rows)), "by_island_ok": dict(c(isl(r["province"]) for r in rows if r["flag"] == "ok")),
     "r3_landlocked": [f"{r['site']} ({r['regency']}): {r['date']} [{r['flag']}]" for r in rows if r["province"] in R3P and r["regency"] in LAND],
     "gunung_sewu_control": sum(r["regency"] in ("Pacitan", "Gunungkidul", "Wonogiri") for r in rows)}
(HERE / "results/r1_r3_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(S, indent=2, ensure_ascii=False))
