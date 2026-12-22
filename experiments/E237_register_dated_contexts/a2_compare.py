"""Amendment A2: union of the distinct dates found by the four test runs, and which run found each one."""
import collections, glob, json, os, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RUNS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["none_1", "none_2", "low", "high"]
num = lambda s: re.sub(r"[.,\s]", "", str(s or ""))
found, info, tot = collections.defaultdict(set), {}, collections.Counter()
page_ok, quote_ok = collections.Counter(), collections.Counter()
norm = lambda s: re.sub(r"\W+", "", s or "").lower()
for run in RUNS:
    for p in sorted(glob.glob(str(HERE / f"results/smoke_20261222/{run}/llm_raw/*.json"))):
        stem, ch = os.path.basename(p)[:-5].split("__")
        pages = json.loads((HERE.parents[1] / f"data/raw/e225_corpus/text_e237/{stem}.json").read_text(encoding="utf-8"))["pages"]
        for d in json.loads(Path(p).read_text(encoding="utf-8")).get("dates", []):
            tot[run] += 1
            rng = re.findall(r"\d[\d.,]*", str(d.get("calibrated_range_as_stated") or "")) or [d.get("range_start"), d.get("range_end")]
            age = num(d.get("age_value"))
            r = "-".join(num(x) for x in rng[:2] if x)
            # a range written into age_value by one run and into the range fields by another is the same date
            key = (stem, ch[:6], age if d.get("age_error") else (r or age))
            found[key].add(run)
            info.setdefault(key, (d.get("site"), d.get("method"), d.get("lab_code"), (d.get("quote") or "")[:120].replace("\n", " ")))
            q, pg = norm(d.get("quote")), d.get("page")
            quote_ok[run] += bool(q) and any(q in norm(a + b) for a, b in zip(pages, pages[1:] + [""]))
            page_ok[run] += bool(q) and str(pg).isdigit() and 1 <= int(pg) <= len(pages) and q in norm(pages[int(pg) - 1] + (pages[int(pg)] if int(pg) < len(pages) else ""))
print("records", dict(tot), "| quote in text", dict(quote_ok), "| on the stated page", dict(page_ok))
print("distinct dates", len(found), {r: sum(r in v for v in found.values()) for r in RUNS})
for k, v in sorted(found.items()):
    print("".join("x" if r in v else "." for r in RUNS), *k, "|", *info[k][:3], "|", info[k][3])
