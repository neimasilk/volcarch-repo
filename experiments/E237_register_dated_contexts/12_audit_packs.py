"""E237 step 12: (a) material for a blind audit of the recall matching; (b) packs for the precision sample against the page images.

usage: python -X utf8 12_audit_packs.py match OUTDIR       all 148 reader rows with every verified pipeline record of the same document;
                                                           no script result, no totals, no threshold is shown to the auditor
       python -X utf8 12_audit_packs.py precision OUTDIR   results/precision_sample.csv + 6 decoys (one digit altered), 3 packs
Fixed before the precision reading: a record is CORRECT when the page prints that date for that site (age, error, unit and range agree);
errors in other fields (lab code, own/cited, method) are counted apart. Precision is given for both readings with a Wilson 95 % interval.
"""
import csv, json, random, re, sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data/raw/e225_corpus"
mode, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rd = lambda p: list(csv.DictReader((HERE / p).open(encoding="utf-8")))
recs = rd("results/e237_records.csv")


def write(p, rows):
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if mode == "match":
    by = defaultdict(list)
    for r in recs:
        if r["verified"] == "1" and r["radiometric"] == "yes":
            by[r["doc"]].append(r)
    A = [r for r in rd("results/recall_listed.csv") if r["class"] == "A" and r["country"] == "Indonesia"]
    write(out / "list_A.csv", [{k: r[k] for k in ("id", "doc", "page", "site", "method", "lab_code", "age", "error", "unit", "range_as_printed", "quote")} for r in A])
    B, n = [], 0
    for d in sorted({r["doc"] for r in A}):
        for r in by[d]:
            n += 1
            B.append({"rec": f"M{n:03d}", "doc": d, **{k: r[k] for k in ("page", "site", "method", "lab_code", "age_value", "age_error", "age_unit", "range_start",
                      "range_start_unit", "range_end", "range_end_unit", "calibrated_range_as_stated", "quote")}})
    write(out / "list_B.csv", B)
    print(len(A), "rows in A;", len(B), "records in B")
else:
    import fitz
    an = lambda s: re.sub(r"[\W_]+", "", (s or "").replace("­", "")).lower()
    F = ["site", "country", "admin_location", "method", "lab_code", "age_value", "age_error", "age_unit", "calibrated_range_as_stated", "own_or_cited", "cited_from", "quote"]
    pick = []
    for s in rd("results/precision_sample.csv"):
        m = next(r for r in recs if r["doc"] == s["doc"] and r["quote"] == s["quote"] and r["age_value"] == s["age_value"] and r["lab_code"] == s["lab_code"] and r["range_end"] == s["range_end"])
        pick.append({**m, "kind": "sample", "draw": s["draw"], "true_age": ""})
    rng = random.Random(20261224)
    for r in rng.sample([r for r in pick if re.fullmatch(r"[\d.,]{3,}", r["age_value"] or "")], 6):
        v = r["age_value"]
        k = rng.choice([i for i, c in enumerate(v) if c.isdigit() and i > 0])
        pick.append({**r, "kind": "decoy", "true_age": v, "age_value": v[:k] + str((int(v[k]) + rng.choice([2, 3, 4, 5, 6])) % 10) + v[k + 1:]})
    (out / "img").mkdir(exist_ok=True)
    for r in pick:
        pages = [an(p) for p in json.loads((RAW / f"text_e237/{r['doc']}.json").read_text(encoding="utf-8"))["pages"]]
        q = an(r["quote"])
        hit = next((i for probe in (q, q[:40], q[-40:]) for i, p in enumerate(pages) if len(probe) >= 12 and probe in p), None)
        r["pdf_page"] = hit + 1 if hit is not None else int(re.sub(r"\D", "", r["page"]) or 1)
    rng.shuffle(pick)
    pick.sort(key=lambda r: (r["doc"], r["pdf_page"]))
    for i, r in enumerate(pick, 1):
        r["id"] = f"P{i:03d}"
    docs = sorted({r["doc"] for r in pick}, key=lambda d: -sum(r["doc"] == d for r in pick))
    load, where = [0] * 3, {}
    for d in docs:
        k = load.index(min(load))
        where[d], load[k] = k, load[k] + 1 + sum(r["doc"] == d for r in pick)
    for k in range(3):
        write(out / f"pack_{k + 1}.csv", [{"id": r["id"], "image": f"{r['doc']}_p{r['pdf_page']:03d}.png", "quote_uncertain": 0, **{c: r[c] for c in F}} for r in pick if (where[r["doc"]] + (r["kind"] == "decoy")) % 3 == k])
    # a decoy goes to another reader than its original: in the hand checks they lay side by side and could be spotted as a pair
    for d, p in sorted({(r["doc"], r["pdf_page"]) for r in pick}):
        doc = fitz.open(RAW / f"pdf/{d}.pdf")
        for q in (p, p + 1):
            o = out / "img" / f"{d}_p{q:03d}.png"
            if q <= len(doc) and not o.exists():
                doc[q - 1].get_pixmap(dpi=140).save(o)
    write(HERE / "results/precision_key.csv", [{k: r[k] for k in ["id", "kind", "draw", "doc", "pdf_page", "true_age"] + F} for r in pick])
    print(len(pick), "records;", sum(r["kind"] == "decoy" for r in pick), "decoys; packs", load)
