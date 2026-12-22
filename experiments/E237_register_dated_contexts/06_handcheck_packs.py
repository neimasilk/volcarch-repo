"""E237 step 6: packs for the 100 % hand check of the pre-400 candidates against the PDF page image (DESIGN §3).

usage: python -X utf8 06_handcheck_packs.py OUTDIR [N_PACKS] [--new]
       --new (A4): only candidates of the union that the first check has not seen; ids K001..., results/handcheck2_key.csv.
       Seen = same dedup_key, or same document with the same printed number (age or range), a wrong site being caught there.
in:    results/candidates_pre400.csv, results/candidates_unmatched.csv, data/raw/e225_corpus/{pdf,text_e237}/
out:   OUTDIR/pack_<k>.csv + OUTDIR/img/<doc>_p<NNN>.png (not in git: page images are copyrighted)
       results/handcheck_key.csv   id -> record, and which ids are decoys (never shown to the readers)
Decoys: 12 copies of real candidates with one number altered (seed 20261222), to measure whether the reader notices.
"""
import csv, json, random, re, sys
from pathlib import Path

import fitz

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data/raw/e225_corpus"
out, n_packs = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 5
(out / "img").mkdir(parents=True, exist_ok=True)
an = lambda s: re.sub(r"[\W_]+", "", (s or "").replace("­", "")).lower()
rd = lambda n: list(csv.DictReader((HERE / "results" / n).open(encoding="utf-8")))
FIELDS = ["site", "country", "admin_location", "method", "lab_code", "age_value", "age_error", "age_unit",
          "calibrated_range_as_stated", "own_or_cited", "cited_from", "quote"]


def pdf_page(r):
    pages = [an(p) for p in json.loads((RAW / f"text_e237/{r['doc']}.json").read_text(encoding="utf-8"))["pages"]]
    q = an(r["quote"])
    for probe in (q, q[:40], q[-40:], q[len(q) // 3:len(q) // 3 + 25]):
        hit = [i for i, p in enumerate(pages) if len(probe) >= 12 and probe in p]
        if hit:
            return hit[0] + 1, "text"
    p = str(r["page"])
    return (int(p), "model") if p.isdigit() and 1 <= int(p) <= len(pages) else (1, "unknown")


NEW = "--new" in sys.argv
items = [("candidate", r) for r in rd("candidates_pre400.csv")] + [("unmatched", r) for r in rd("candidates_unmatched.csv")]
if NEW:
    num = lambda s: re.sub(r"\D", "", s or "")
    nums = lambda r, *c: {v for v in (num(r[k]) for k in c) if len(v) >= 3}
    old = [r for r in rd("handcheck_judged.csv") if r["kind"] != "decoy"]
    keys = {r["dedup_key"] for r in old if r["dedup_key"]}
    seen = lambda r: r.get("dedup_key") in keys or any(o["doc"] == r["doc"] and nums(r, "age_value", "calibrated_range_as_stated")
                                                       & nums(o, "age_value", "calibrated_range_as_stated", "j_printed_age") for o in old)
    items = [(k, r) for k, r in items if not seen(r)]
rng = random.Random(20261223 if NEW else 20261222)
for _, r in rng.sample([i for i in items if i[0] == "candidate" and re.fullmatch(r"[\d.,]{3,}", i[1]["age_value"] or "")], 8 if NEW else 12):
    v = r["age_value"]
    k = rng.choice([i for i, c in enumerate(v) if c.isdigit() and i > 0])
    items.append(("decoy", {**r, "age_value": v[:k] + str((int(v[k]) + rng.choice([2, 3, 4, 5, 6])) % 10) + v[k + 1:], "true_age": v}))
rows = []
for kind, r in items:
    page, how = pdf_page(r)
    rows.append({"kind": kind, "doc": r["doc"], "pdf_page": page, "page_from": how, "true_age": r.get("true_age", ""),
                 "dedup_key": r.get("dedup_key", ""), **{f: r[f] for f in FIELDS}})
rng.shuffle(rows)
rows.sort(key=lambda r: (r["doc"], r["pdf_page"]))
for i, r in enumerate(rows, 1):
    r["id"] = f"{'K' if NEW else 'H'}{i:03d}"
docs, load = sorted({r["doc"] for r in rows}, key=lambda d: -len({x["pdf_page"] for x in rows if x["doc"] == d})), [0] * n_packs
where = {}
for d in docs:  # whole articles, spread evenly by number of pages plus records
    k = load.index(min(load))
    where[d] = k
    load[k] += 2 * len({x["pdf_page"] for x in rows if x["doc"] == d}) + sum(x["doc"] == d for x in rows)
for k in range(n_packs):
    pack = [r for r in rows if where[r["doc"]] == k]
    with (out / f"pack_{k + 1}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "image", "quote_uncertain"] + FIELDS)
        for r in pack:
            w.writerow([r["id"], f"{r['doc']}_p{r['pdf_page']:03d}.png", int(r["kind"] == "unmatched")] + [r[c] for c in FIELDS])
    print("pack", k + 1, len(pack), "records", len({(r["doc"], r["pdf_page"]) for r in pack}), "pages")
for d, p in sorted({(r["doc"], r["pdf_page"]) for r in rows}):
    doc = fitz.open(RAW / f"pdf/{d}.pdf")
    for q in (p, p + 1):  # the next page too, for tables and sentences that run on
        o = out / "img" / f"{d}_p{q:03d}.png"
        if q <= len(doc) and not o.exists():
            doc[q - 1].get_pixmap(dpi=140).save(o)
with (HERE / f"results/handcheck{'2' if NEW else ''}_key.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "kind", "doc", "pdf_page", "page_from", "true_age", "dedup_key"] + FIELDS)
    w.writeheader()
    w.writerows(rows)
print(len(rows), "records;", sum(r["kind"] == "decoy" for r in rows), "decoys;", {h: sum(r["page_from"] == h for r in rows) for h in ("text", "model", "unknown")})
