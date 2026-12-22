"""E237 step 13 (R2, DESIGN §4): which pre-400 dates measured by the articles' own teams are missing from the frozen compilations?

usage: python -X utf8 13_r2_coverage.py
Match: laboratory code (letters and digits only) in the compilation's text; without a code on the page: age and error next to each other, then the
site name is compared by eye. Every hit and every code-less date is printed for reading.
out:   results/coverage_vs_compilations.csv
"""
import csv, re, sys, zipfile
from pathlib import Path

import fitz

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
C = REPO / "data/raw/e237_compilations"
an = lambda s: re.sub(r"[^A-Z0-9]", "", (s or "").upper())
docx = re.sub(r"<[^>]+>", " ", re.sub(r"</w:(p|tc)>", " ", zipfile.ZipFile(C / "cochrane2021/pone.0251407.s001.docx").read("word/document.xml").decode("utf-8")))
pdf = lambda p: " ".join(pg.get_text() for pg in fitz.open(p))
T = {"C1": docx, "C2": pdf(C / "kaharudin2020/jipa_15659.pdf"), "C3": pdf(C / "bronson_glover1984/spafa_digest_5-2_451.pdf"),
     "C4": (REPO / "papers/D2_mini_nusarc/zenodo_upload/mini_nusarc_v3.csv").read_text(encoding="utf-8")}
N = {k: an(v) for k, v in T.items()}
print({k: len(v) for k, v in T.items()})
R = list(csv.DictReader((HERE / "results/register_pre400.csv").open(encoding="utf-8")))
out = []
for r in R:
    m = re.match(r"([\d.,]+)\s*±\s*([\d.,]+)", r["date"])
    codes = [c for c in map(an, re.split(r" / ", r["lab_codes"])) if re.search(r"[A-Z]{1,}\d{3,}", c)]
    row = {"site": r["site"], "province": r["province"], "date": r["date"], "flag": r["flag"], "own": r["own_in_register"], "lab_codes": r["lab_codes"], "articles": r["articles"]}
    for k in T:
        by_code = any(c in N[k] for c in codes)
        by_age = False
        if m:
            a, e = (re.sub(r"\D", "", x) for x in m.groups())
            pat = rf"(?<!\d){a[:-3] + '[., ]?' + a[-3:] if len(a) > 3 else a}\s*(?:±|\+/?-|\+|,|;|\||\s)\s*{e}(?!\d)"
            hit = re.search(pat, T[k])
            by_age = bool(hit)
            if hit:
                row[f"{k}_context"] = re.sub(r"\s+", " ", T[k][max(0, hit.start() - 90):hit.end() + 30])
        row[k] = "code" if by_code else "age" if by_age else ""
    if r["site"] == "Gua Braholo" and r["date"].startswith("6620"):
        row["C2"] = ""  # read by hand: C2 prints 6620 ± 110 for Gua Babi (Kalimantan), not for Gua Braholo
    row["in_any"] = int(any(row[k] for k in T))
    out.append(row)
F = ["site", "province", "date", "flag", "own", "lab_codes", "C1", "C2", "C3", "C4", "in_any", "articles"] + [f"{k}_context" for k in T]
with (HERE / "results/coverage_vs_compilations.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=F)
    w.writeheader()
    w.writerows(out)
own = [r for r in out if r["own"] == "1" and r["flag"] == "ok"]
print("own, ok:", len(own), "| in any compilation:", sum(r["in_any"] for r in own), "| all ok dates:", sum(r["flag"] == "ok" for r in out), "in any:", sum(r["in_any"] for r in out if r["flag"] == "ok"))
print("per compilation (all ok):", {k: sum(bool(r[k]) for r in out if r["flag"] == "ok") for k in T})
for r in own:
    print(("IN " if r["in_any"] else "-- "), r["site"][:32], "|", r["date"], "|", r["lab_codes"], "|", {k: r[k] for k in T if r[k]}, "|", r["articles"][:60])
print("hits outside own:")
for r in out:
    if r["in_any"] and r["own"] != "1":
        print("  ", r["site"][:30], r["date"], {k: (r[k], r.get(f"{k}_context", "")[:130]) for k in T if r[k]})
