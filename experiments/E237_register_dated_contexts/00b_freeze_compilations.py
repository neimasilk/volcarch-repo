"""E237 step 0(a): freeze the comparison compilations (DESIGN §3).

Hashes every file obtained on 2026-11-30 and writes results/step0_compilations.csv, one row per compilation that was
looked for, including those that were not reachable or hold no Indonesian record, so the list of what R2 was compared
against is fixed before any extraction. The files stay local (data/raw/e237_compilations/, git-ignored); the repo
keeps URL, licence and SHA-256.

Run: python experiments/E237_register_dated_contexts/00b_freeze_compilations.py
"""
import csv, hashlib, re, sys, zipfile
from pathlib import Path

import fitz
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/e237_compilations"
OUT = Path(__file__).parent / "results" / "step0_compilations.csv"
LAB = re.compile(r"\b([A-Za-z]{1,6})-\s?(\d{2,6})\b")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def docx_text(p):
    x = zipfile.ZipFile(p).read("word/document.xml").decode("utf-8")
    return re.sub(r"<[^>]+>", " ", x)


def pdf_text(p, first=0):
    d = fitz.open(p)
    return " ".join(d[i].get_text() for i in range(first, len(d)))


def n_codes(text):
    # A rough count of lab-code-like tokens, only to show the comparator is lab-coded; matching normalises later.
    return len({f"{a.upper()}{b}" for a, b in LAB.findall(text)})


rows = []

p = RAW / "cochrane2021/pone.0251407.s001.docx"
rows.append(dict(
    id="C1", compilation="Cochrane, Rieth & Filimoehala 2021, PLoS ONE 16(6): e0251407, S1 File (collated determinations)",
    url="https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0251407.s001",
    licence="CC BY 4.0", local_path=str(p.relative_to(ROOT)), sha256=sha(p), lab_codes_approx=n_codes(docx_text(p)),
    status="FROZEN", note="Initial-pottery sites of ISEA and western Near Oceania; Indonesian sites among them"))

p = RAW / "kaharudin2020/jipa_15659.pdf"
rows.append(dict(
    id="C2", compilation="Kaharudin, Alifah, Ramadhan & Kealy 2020, JIPA 44: 80-112, Table 1 (cave/rockshelter dates)",
    url="https://journals.lib.washington.edu/index.php/JIPA/article/download/15659/13087",
    licence="CC BY 3.0", local_path=str(p.relative_to(ROOT)), sha256=sha(p),
    lab_codes_approx=n_codes(pdf_text(p, first=14)),
    status="FROZEN", note="99 dated cave and rockshelter sites; Table 1 prints a lab code for some dates only"))

p = RAW / "bronson_glover1984/spafa_digest_5-2_451.pdf"
rows.append(dict(
    id="C3", compilation="Bronson & Glover 1984, 'A List of Southeast Asian Radiocarbon Dates, Part 1: Indonesia', SPAFA Digest 5(2)",
    url="https://spafajournal.org/index.php/spafadigest/article/download/451/443",
    licence="none stated on the landing page; kept local, facts only", local_path=str(p.relative_to(ROOT)), sha256=sha(p),
    lab_codes_approx=n_codes(pdf_text(p)),
    status="FROZEN", note="Same authors and year as C3b; its own note calls it the first of a series. Not checked whether it equals C3b (65 records per C2). Text layer has OCR slips (1-9891 for I-9891)"))

rows.append(dict(
    id="C3b", compilation="Bronson & Glover 1984, 'Archaeological radiocarbon dates from Indonesia: a first list', Indonesia Circle 12(34): 37-44",
    url="", licence="", local_path="", sha256="", lab_codes_approx="",
    status="NOT REACHABLE", note="Publisher paywall. C2 cites this version (65 radiocarbon records); C3 is the authors' SPAFA list of the same year"))

p = ROOT / "papers/D2_mini_nusarc/zenodo_upload/mini_nusarc_v3.csv"
rows.append(dict(
    id="C4", compilation="D2 Mini-NusaRC v3 (this project), Zenodo 10.5281/zenodo.21882247",
    url="https://doi.org/10.5281/zenodo.21882247", licence="CC BY 4.0", local_path=str(p.relative_to(ROOT)), sha256=sha(p),
    lab_codes_approx=0, status="FROZEN", note="80 sites, no lab-code column: matched by site + age + error only"))

p = RAW / "xronos/xronos_data_20261130.csv"
x = pd.read_csv(p, usecols=["country", "lat", "lng"], dtype=str)
lat, lng = pd.to_numeric(x.lat, errors="coerce"), pd.to_numeric(x.lng, errors="coerce")
n_id = int(x.country.isin(["ID", "IDN", "Indonesia"]).sum())
n_box = int((lat.between(-11, 6) & lng.between(95, 141)).sum())
rows.append(dict(
    id="C5", compilation="XRONOS full export (data.csv), retrieved 2026-11-30",
    url="https://xronos.ch/data.csv", licence="CC BY 4.0 (site footer)", local_path=str(p.relative_to(ROOT)), sha256=sha(p),
    lab_codes_approx="", status="NO INDONESIAN RECORD",
    note=f"{len(x)} rows; country ID: {n_id}; inside 11S-6N, 95-141E: {n_box}"))

rows.append(dict(
    id="C6", compilation="p3k14c (Bird et al. 2022, Scientific Data 9: 27)", url="https://doi.org/10.1038/s41597-022-01118-7",
    licence="", local_path="", sha256="", lab_codes_approx="", status="NOT APPLICABLE",
    note="Its authors state that Southeast Asia is lacking; JOURNAL 2026 notes it excludes Island SE Asia. Not downloaded"))

rows.append(dict(
    id="C7", compilation="Pacific Archaeology Radiocarbon Database (Bickler et al. 2025, Archaeology in Oceania)",
    url="https://researchonline.jcu.edu.au/90202/", licence="article CC BY", local_path="", sha256="",
    lab_codes_approx="", status="NOT FROZEN",
    note="Near and Remote Oceania; says most of Southeast Asia is not included; online ArcGIS viewer only, no bulk export found"))

OUT.parent.mkdir(exist_ok=True)
with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r["id"], r["status"], r["lab_codes_approx"], (r["sha256"] or "")[:16], "|", r["note"][:90])
print("lab-coded comparators frozen:", sum(1 for r in rows if r["status"] == "FROZEN" and r["lab_codes_approx"]))
