"""E237 step 9: material for the independent recall reading (RECALL_READING.md): page texts and page images, no pipeline output.

usage: python -X utf8 09_recall_packs.py OUTDIR N_PACKS [SHARD N_SHARDS]
out:   OUTDIR/pack_<k>/<doc>.txt and OUTDIR/pack_<k>/img/<doc>_p<NNN>.png   (not in git: the articles are copyrighted)
"""
import csv, json, sys
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data/raw/e225_corpus"
out, n = Path(sys.argv[1]), int(sys.argv[2])
sh, ns = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
rd = lambda f: [Path(r["file"]).stem for r in csv.DictReader((HERE / "results" / f).open(encoding="utf-8"))]
docs = sorted(set(rd("recall_sample_docs.csv")) | set(rd("recall_sample_strong.csv")))
pages = {d: json.loads((RAW / f"text_e237/{d}.json").read_text(encoding="utf-8"))["pages"] for d in docs}
load, where = [0] * n, {}
for d in sorted(docs, key=lambda d: -sum(map(len, pages[d]))):  # even packs by amount of text; strata mixed
    k = load.index(min(load))
    where[d], load[k] = k, load[k] + sum(map(len, pages[d]))
for i, d in enumerate(docs):
    if i % ns != sh:
        continue
    p = out / f"pack_{where[d] + 1}"
    (p / "img").mkdir(parents=True, exist_ok=True)
    (p / f"{d}.txt").write_text("".join(f"\n[[PAGE {j}]]\n{t}\n" for j, t in enumerate(pages[d], 1)), encoding="utf-8")
    doc = fitz.open(RAW / f"pdf/{d}.pdf")
    for j in range(len(doc)):
        o = p / "img" / f"{d}_p{j + 1:03d}.png"
        if not o.exists():
            doc[j].get_pixmap(dpi=110).save(o)
if sh == 0:
    print("documents", len(docs), "k characters per pack", [x // 1000 for x in load], "documents per pack", [list(where.values()).count(k) for k in range(n)])
