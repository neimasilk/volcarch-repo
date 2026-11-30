"""E237 step 2: text of every downloaded PDF, page by page; OCR for scanned documents (DESIGN §3, step 0(c)).

usage: python -X utf8 02_text_ocr.py [--no-ocr] [--limit N]
in:    results/download_log.csv, data/raw/e225_corpus/pdf/
out:   data/raw/e225_corpus/text_e237/<stem>.json  {"file", "source": "layer"|"ocr", "pages": [...]}  (git-ignored)
       results/text_log.csv  (file, pages, chars_layer, source, chars_used, readable, ocr_seconds, error)
A document whose text layer has fewer than 1,000 characters (the E225 readability rule) is a scan: every page is rendered
at 200 dpi and read with rapidocr. A document is readable when the text it ends with has at least 1,000 characters.
Re-runnable: a document whose JSON already exists is not read again.
"""
import csv, json, sys, time
from pathlib import Path

import fitz

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PDF_DIR = REPO / "data/raw/e225_corpus/pdf"
TXT_DIR = REPO / "data/raw/e225_corpus/text_e237"
TXT_DIR.mkdir(parents=True, exist_ok=True)
MIN_CHARS, DPI = 1000, 200

no_ocr = "--no-ocr" in sys.argv
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
# --shard i/n: process only every n-th file (OCR in parallel processes); a shard writes text_log_shard_i.csv, and a
# final run without --shard (everything then cached) writes the real text_log.csv.
shard = sys.argv[sys.argv.index("--shard") + 1] if "--shard" in sys.argv else None
THREADS = 4 if shard else -1
_ocr = None


def ocr_page(page):
    global _ocr
    if _ocr is None:
        from rapidocr import RapidOCR  # loaded only when a scan is met
        # Several shards run side by side (--shard), so each engine gets a few threads instead of all 32.
        _ocr = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": THREADS,
                                "EngineConfig.onnxruntime.inter_op_num_threads": 1})
    pix = page.get_pixmap(dpi=DPI)
    res = _ocr(pix.tobytes("png"))
    if not res.txts:
        return ""
    # rapidocr orders boxes row by row across the page, which interleaves the two columns of a journal page (seen on
    # amerta_15019, 30 Nov) and breaks verbatim quotes. Read the left column top to bottom, then the right one; a box
    # wider than 60 % of the page (title, wide caption) stays in the left-column sequence at its height.
    w = pix.width
    items = []
    for box, txt in zip(res.boxes, res.txts):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        wide = (max(xs) - min(xs)) > 0.6 * w
        col = 0 if wide or (min(xs) + max(xs)) / 2 < w / 2 else 1
        items.append((col, min(ys), min(xs), txt))
    return "\n".join(t for *_, t in sorted(items))


if "--probe" in sys.argv:  # --probe FILE.pdf PAGE(0-based): print the OCR text of one page, to check the column order
    a = sys.argv[sys.argv.index("--probe") + 1:]
    print(ocr_page(fitz.open(PDF_DIR / a[0])[int(a[1])]))
    sys.exit(0)

files = [r["file"] for r in csv.DictReader((HERE / "results" / "download_log.csv").open(encoding="utf-8")) if r["file"]]
if "--files" in sys.argv:  # named files (or @list.txt); the full run rewrites text_log.csv afterwards
    arg = sys.argv[sys.argv.index("--files") + 1]
    files = Path(arg[1:]).read_text(encoding="utf-8").split() if arg.startswith("@") else arg.split(",")
if "--on-disk" in sys.argv:  # every PDF already downloaded, while the download is still running
    files = sorted(p.name for p in PDF_DIR.glob("*.pdf"))
log_name = "text_log.csv"
if shard:
    i, n = map(int, shard.split("/"))
    files = [f for j, f in enumerate(files) if j % n == i]
    log_name = f"text_log_shard_{i}.csv"
rows = []
for n, name in enumerate(files[:limit]):
    out = TXT_DIR / (Path(name).stem + ".json")
    row = {"file": name, "pages": 0, "chars_layer": 0, "source": "", "chars_used": 0, "readable": 0, "ocr_seconds": 0, "error": ""}
    try:
        doc = fitz.open(PDF_DIR / name)
        layer = [p.get_text("text") for p in doc]
        row["pages"], row["chars_layer"] = len(layer), sum(len(p) for p in layer)
        if out.exists():
            cached = json.loads(out.read_text(encoding="utf-8"))
            pages, row["source"] = cached["pages"], cached["source"]
        elif row["chars_layer"] >= MIN_CHARS:
            pages, row["source"] = layer, "layer"
        elif no_ocr:
            pages, row["source"] = layer, "layer (scan, OCR skipped)"
        else:
            t = time.time()
            pages = [ocr_page(p) for p in doc]
            row["source"], row["ocr_seconds"] = "ocr", round(time.time() - t, 1)
        if not out.exists() and not row["source"].startswith("layer (scan"):
            out.write_text(json.dumps({"file": name, "source": row["source"], "pages": pages}, ensure_ascii=False), encoding="utf-8")
        row["chars_used"] = sum(len(p) for p in pages)
        row["readable"] = int(row["chars_used"] >= MIN_CHARS)
    except Exception as e:  # a broken PDF is logged, not skipped silently
        row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    rows.append(row)
    if (n + 1) % 100 == 0:
        print(n + 1, "docs;", sum(r["readable"] for r in rows), "readable;", sum(1 for r in rows if r["source"] == "ocr"), "OCR", flush=True)

with (HERE / "results" / log_name).open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "PDFs;", sum(r["readable"] for r in rows), "readable;", sum(1 for r in rows if r["source"] == "ocr"), "OCR;",
      sum(1 for r in rows if r["error"]), "errors")
