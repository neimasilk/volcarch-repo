"""E237 step 1: download the PDF galley of every record in the frozen E225 frame (DESIGN §2: all 1,676, pilot included).

usage: python -X utf8 01_download.py [--limit N]
in:    ../E225_gray_literature_mining/results/frame_oai_20261015.csv (checked against its .sha256 first)
out:   data/raw/e225_corpus/pdf/<journal>_<article_id>.pdf  (git-ignored; the 231 pilot files are reused as they are)
       results/download_log.csv  (frame_row, journal, article_id, status, bytes, galleys_tried, file)
Re-runnable: a file already on disk that starts with %PDF- is logged as cached and not fetched again.
The User-Agent names the project only (no personal contact): this repo's rule for outside services.
"""
import csv, hashlib, re, shutil, sys, time, urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FRAME = REPO / "experiments/E225_gray_literature_mining/results/frame_oai_20261015.csv"
PDF_DIR = REPO / "data/raw/e225_corpus/pdf"
UA = {"User-Agent": "Mozilla/5.0 (research script; open-access journal galleys; one request per second)"}
OUT = HERE / "results" / "download_log.csv"

want = FRAME.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
assert hashlib.sha256(FRAME.read_bytes()).hexdigest() == want, "frame changed since it was frozen"
frame = list(csv.DictReader(FRAME.open(encoding="utf-8")))
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
free_gb = shutil.disk_usage(PDF_DIR).free / 1e9
print(f"frame {len(frame)} records; free disk {free_gb:.1f} GB")
assert free_gb > 6, "need ~4 GB for the PDFs plus headroom"


def get(url, binary=False):
    for attempt in range(3):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120)
            data = r.read()
            return r.headers.get("Content-Type", ""), (data if binary else data.decode("utf-8", "replace"))
        except Exception as e:
            if attempt == 2:
                return "ERR " + type(e).__name__ + " " + str(e)[:80], b"" if binary else ""
            time.sleep(5 * (attempt + 1))


PDF_DIR.mkdir(parents=True, exist_ok=True)
rows = []
for i, r in enumerate(frame[:limit]):
    m = re.search(r"/([^/]+)/article/view/(\d+)", r["article_url"])
    art_id = m.group(2) if m else ""
    local = PDF_DIR / f"{r['journal']}_{art_id}.pdf"
    status, nbytes, tried = "", 0, []
    if local.exists() and local.read_bytes()[:5] == b"%PDF-":
        status, nbytes = "cached", local.stat().st_size
    elif not art_id:
        status = "no article id"
    else:
        ctype, page = get(r["article_url"])
        galleys = list(dict.fromkeys(re.findall(rf"/article/view/{art_id}/(\d+)", page)))
        if not galleys:
            status = "no galley" if not ctype.startswith("ERR") else ctype
        for g in galleys:
            tried.append(g)
            ctype, data = get(f"https://ejournal.brin.go.id/{r['journal']}/article/download/{art_id}/{g}", binary=True)
            # Amerta and Kalpataru put a short hidden HTML div before %PDF- (E225 deviation 2); the PDF itself is intact.
            start = data.find(b"%PDF-", 0, 2048) if isinstance(data, bytes) else -1
            if start >= 0:
                local.write_bytes(data[start:])
                status, nbytes = ("ok" if start == 0 else f"ok (dropped {start}-byte prefix)"), len(data) - start
                break
            status = f"not pdf ({ctype[:40]})"
            time.sleep(1)
        time.sleep(1)
    rows.append({"frame_row": i, "journal": r["journal"], "article_id": art_id, "status": status, "bytes": nbytes,
                 "galleys_tried": " ".join(tried), "file": local.name if status.startswith(("ok", "cached")) else ""})
    if (i + 1) % 50 == 0:
        print(i + 1, "done;", sum(1 for x in rows if x["file"]), "PDFs", flush=True)

with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("statuses:", {s: sum(1 for x in rows if x["status"] == s) for s in sorted({x["status"] for x in rows})})
