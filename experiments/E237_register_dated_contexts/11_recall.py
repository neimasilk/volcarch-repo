"""E237 step 11: recall of the pipeline against the independent reading (rules: RECALL_READING.md, fixed before the reading).

usage: python -X utf8 11_recall.py NAME=RECORDS_CSV[:strict] ...      e.g. union=results/e237_records.csv p1=.../e237_records.csv
       ":strict" = the old quote guard (verbatim only)
out:   results/recall_matches.csv, results/recall_summary.json
Matching: found() below misses pairs that share only one- or two-digit numbers ("abad 1 SM - 3 M"). All 148 rows were therefore matched again by
reading (results/recall_audit.csv; the auditor saw neither the script's result nor any total or threshold). For the union the audit decides
("union*" = audited); for the single passes a pair counts when the script or the audited record of that pass has it.
"""
import csv, importlib.util, json, random, re, sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
rd = lambda p: list(csv.DictReader(Path(p).open(encoding="utf-8")))
code = lambda c: re.sub(r"[^A-Z0-9]", "", (c or "").upper())
soft = set(next(l for l in (HERE / "recall_controller_check.txt").read_text(encoding="utf-8").splitlines() if l.startswith("soft:")).split()[1:])
strong = {Path(r["file"]).stem: r["strong"] == "1" for r in rd(HERE / "results/recall_strata.csv")}
rand60 = {Path(r["file"]).stem for r in rd(HERE / "results/recall_sample_docs.csv")}
extra = {Path(r["file"]).stem for r in rd(HERE / "results/recall_sample_strong.csv")}
A = [r for r in rd(HERE / "results/recall_listed.csv") if r["class"] == "A" and r["country"] == "Indonesia"]


def numbers(s):
    """Numbers in a printed string, thousands separators removed; two-digit and longer (centuries are handled apart)."""
    return {re.sub(r"[.,]", "", n) if re.fullmatch(r"\d{1,3}([.,]\d{3})+", n) else n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)*", s or "")}


ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}


def found(r, recs):
    """Same document (caller), and same age, or same calibrated range end, or same laboratory code with no contradicting age."""
    age, rng = numbers(r["age"]), numbers(r["range_as_printed"])
    for m in recs:
        a = numbers(m["age_value"])
        if age and a and age & a:
            return m
        ends = numbers(m["range_start"]) | numbers(m["range_end"])
        big = lambda s: {n for n in s if len(n.split(".")[0]) >= 3}
        if big(rng) & big(ends | numbers(m["calibrated_range_as_stated"])):
            return m
        if code(r["lab_code"]) and code(r["lab_code"]) == code(m["lab_code"]) and not (age and a):
            return m
    if not age and not {n for n in rng if len(n) >= 3}:  # only centuries or a two-digit year: compare the small numbers of the range
        want = {n for n in rng} | {str(ROMAN[w]) for w in re.findall(r"\b[ivx]+\b", r["range_as_printed"].lower()) if w in ROMAN}
        for m in recs:
            have = numbers(m["range_start"]) | numbers(m["range_end"]) | numbers(m["calibrated_range_as_stated"]) | numbers(m["age_value"])
            have |= {str(ROMAN[w]) for w in re.findall(r"\b[ivx]+\b", (m["calibrated_range_as_stated"] or "").lower()) if w in ROMAN}
            if want and want <= have:
                return m
    return None


def estimate(rows, hit):
    """A1: strong stratum from all sampled strong documents, weak stratum from the random 60; strata weighted by their size."""
    N = {s: sum(v == s for v in strong.values()) for s in (True, False)}
    D = {True: sorted(d for d in rand60 | extra if strong[d]), False: sorted(d for d in rand60 if not strong[d])}
    per = defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["doc"]][0] += 1
        per[r["doc"]][1] += r["id"] in hit

    def ratio(S):
        t = [sum(N[s] / len(S[s]) * per[d][k] for s in S for d in S[s] if d in per) for k in (0, 1)]
        return t[1] / t[0] if t[0] else float("nan")

    rng = random.Random(20261222)
    boot = sorted(ratio({s: rng.choices(D[s], k=len(D[s])) for s in D}) for _ in range(5000))
    return {"dates": len(rows), "found": sum(r["id"] in hit for r in rows), "recall_weighted": round(ratio(D), 3), "ci90": [round(boot[250], 3), round(boot[4749], 3)]}


def pre400(r):
    e = re.sub(r"\D", "", r["error"])
    n = [float(x) for x in numbers(r["age"]) if re.fullmatch(r"\d+(\.\d+)?", x)]
    return bool(n and "bp" in r["unit"].lower() and max(n) - 2 * float(e or 0) >= 1750)


out, S = [], {}
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    strict = path.endswith(":strict")
    recs = defaultdict(list)
    for m in rd(path.removesuffix(":strict")):
        if m["verified"] == "1" and m["radiometric"] == "yes" and (not strict or m["quote_match"] == "verbatim"):
            recs[m["doc"]].append(m)
    hit = {r["id"]: found(r, recs[r["doc"]]) for r in A}
    hit = {k: v for k, v in hit.items() if v}
    S[name + "_script_only"] = estimate(A, hit)
    AU = {u["id"]: u for u in rd(HERE / "results/recall_audit.csv")}
    if name.startswith("union"):
        hit = {i: hit.get(i) or {"site": u["record"], "age_value": "", "age_error": "", "age_unit": "", "calibrated_range_as_stated": "audit"} for i, u in AU.items() if u["found"] == "yes"}
    else:
        p = "2" if name.startswith("glm") else "1"
        for i, u in AU.items():
            if i not in hit and u["found"] == "yes" and p in u["record_pass"] and (not strict or "verbatim" in u["record_quote_match"]):
                hit[i] = {"site": u["record"], "age_value": "", "age_error": "", "age_unit": "", "calibrated_range_as_stated": "audit"}
    S[name] = {"primary": estimate(A, hit), "without_soft": estimate([r for r in A if r["id"] not in soft], hit),
               "random_60_only_unweighted": [sum(r["id"] in hit for r in A if r["doc"] in rand60), sum(r["doc"] in rand60 for r in A)],
               "pre400_bp_rows": estimate([r for r in A if pre400(r)], hit)}
    out += [{"version": name, "id": r["id"], "doc": r["doc"], "page": r["page"], "site": r["site"], "age": r["age"], "error": r["error"], "unit": r["unit"],
             "range": r["range_as_printed"], "soft": int(r["id"] in soft), "found": int(r["id"] in hit),
             "record": "" if r["id"] not in hit else f"{hit[r['id']]['site']} {hit[r['id']]['age_value']}±{hit[r['id']]['age_error']} {hit[r['id']]['age_unit']} | {hit[r['id']]['calibrated_range_as_stated']}"} for r in A]
with (HERE / "results/recall_matches.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
(HERE / "results/recall_summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
print(json.dumps(S, indent=1))
