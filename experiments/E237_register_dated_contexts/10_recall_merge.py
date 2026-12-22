"""E237 step 10: collect the independent readers' lists and check every class A row against the page text (RECALL_READING.md).

usage: python -X utf8 10_recall_merge.py DIR
out:   results/recall_listed.csv   (id R001...; text_check: page / other_page / image_only)
Rows whose number is not in the page text are confirmed by the controller on the page image, by hand.
"""
import csv, json, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
TXT = HERE.parents[1] / "data/raw/e225_corpus/text_e237"
dg = lambda s: re.sub(r"[.,\s]", "", s or "")
strong = {Path(r["file"]).stem: r["strong"] for r in csv.DictReader((HERE / "results/recall_strata.csv").open(encoding="utf-8"))}
rand = {Path(r["file"]).stem for r in csv.DictReader((HERE / "results/recall_sample_docs.csv").open(encoding="utf-8"))}
rows = []
for k in range(1, 11):
    rows += [{**r, "pack": k} for r in csv.DictReader((Path(sys.argv[1]) / f"pack_{k}/listed.csv").open(encoding="utf-8-sig"))]
rows.sort(key=lambda r: (r["doc"], int(re.sub(r"\D.*", "", r["page"]) or 0)))
for i, r in enumerate(rows, 1):
    r["id"] = f"R{i:03d}"
    r["strong"], r["random_60"] = strong[r["doc"]], int(r["doc"] in rand)
    pages = [dg(p) for p in json.loads((TXT / f"{r['doc']}.json").read_text(encoding="utf-8"))["pages"]]
    nums = [dg(n) for n in re.findall(r"\d[\d.,]*", r["age"] or r["range_as_printed"] or "")]
    pg = int(re.sub(r"\D.*", "", r["page"]) or 0)
    ok = lambda p: bool(nums) and all(n in p for n in nums)
    r["text_check"] = "" if r["class"] == "none" else ("page" if 0 < pg <= len(pages) and ok(pages[pg - 1]) else "other_page" if any(map(ok, pages)) else "image_only")
with (HERE / "results/recall_listed.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "strong", "random_60", "text_check"] + [c for c in rows[0] if c not in ("id", "strong", "random_60", "text_check")])
    w.writeheader()
    w.writerows(rows)
A = [r for r in rows if r["class"] == "A"]
print(len(rows), "rows;", len({r["doc"] for r in rows}), "documents; class A", len(A), "in", len({r["doc"] for r in A}), "documents; text check", {t: sum(r["text_check"] == t for r in A) for t in ("page", "other_page", "image_only")})
for r in A:
    print(r["id"], r["doc"], "p" + r["page"], r["text_check"], "|", r["site"][:34], "|", r["country"][:4], r["method"][:14], "|", r["lab_code"], "|", r["age"], "±", r["error"], r["unit"], "|", r["range_as_printed"][:34], "|", r["own_or_cited"])
