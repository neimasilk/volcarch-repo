"""Word count of P2 v0.4 by region, from compiled PDFs (so in-text citations are counted as rendered).

Builds three scratch variants of the manuscript (no line numbers in any of them):
  FULL      - everything
  CAPONLY   - table bodies (tabular) and graphics removed, captions kept
  NOFLOATS  - figure and table environments removed entirely
Region markers (unique tokens) are inserted at section boundaries and removed before counting.
Words = whitespace tokens that contain at least one letter or digit (pdftotext output); the strictest
count (every token, incl. checkmarks, bullets, isolated dashes and signs) is printed as well.
Why this script (2026-11-20): the 19 Nov rough count (~12,056) was taken from the review PDF, whose line
numbers inflate any token count; here the variants are compiled without \\linenumbers.
JCAA rule (VENUE.md A2): "normally under 11,500 words ... include referencing and citation"; how tables
and captions are counted is not stated, so every region is reported and the total includes all of them.
    python rewrite_r3/count_jcaa_regions.py [BUILD_DIR]     (default: a folder in the system temp dir)
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

P2 = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir()) / "p2_wc_build"
OUT.mkdir(exist_ok=True)
# 2026-11-30: the manuscript and its reference list can be named (argv[2], argv[3]); default is still v0.4.
#   python count_jcaa_regions.py OUTDIR submission_jcaa_v0.5.tex references_jcaa_v05.tex
TEX_NAME = sys.argv[2] if len(sys.argv) > 2 else "submission_jcaa_v0.4.tex"
REF_NAME = sys.argv[3] if len(sys.argv) > 3 else "references_jcaa.tex"
print("counting", TEX_NAME, "with", REF_NAME)
src = (P2 / TEX_NAME).read_text(encoding="utf-8")
(OUT / REF_NAME).write_text((P2 / REF_NAME).read_text(encoding="utf-8"), encoding="utf-8")

MARKS = [
    (r"\section{Introduction}", "QQINTRO"),
    (r"\section{Materials and Methods}", "QQMETHODS"),
    (r"\section{Results}", "QQRESULTS"),
    (r"\section{Discussion}", "QQDISCUSSION"),
    (r"\section{Conclusions}", "QQCONCLUSIONS"),
    (r"\section*{Supplementary Materials}", "QQSUPPL"),
    (r"\section*{Acknowledgements}", "QQENDMATTER"),
    ("\\input{" + REF_NAME + "}", "QQREFERENCES"),
    (r"\section*{Figure Alt Text}", "QQALTTEXT"),
]
ORDER = ["QQFRONT"] + [m for _, m in MARKS]


def variant(kind):
    t = src.replace(r"\linenumbers", "")
    t = t.replace(r"\graphicspath{ {./figures/} }", r"\graphicspath{ {" + (P2 / "figures").as_posix() + "/} }")
    t = t.replace(r"\begin{document}", r"\begin{document}" + "\nQQFRONT\n", 1)
    for cmd, m in MARKS:
        assert src.count(cmd) == 1, cmd
        t = t.replace(cmd, "\n\\par\\noindent " + m + "\\par\n" + cmd)
    # strip comments first so commented-out floats do not confuse the regexes
    t = re.sub(r"(?m)(?<!\\)%.*$", "", t)
    if kind == "NOFLOATS":
        t = re.sub(r"\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}", " ", t, flags=re.S)
    elif kind == "CAPONLY":
        t = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", " ", t, flags=re.S)
        t = re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}", " ", t)
    return t


def build(kind):
    tex = OUT / f"wc_{kind}.tex"
    tex.write_text(variant(kind), encoding="utf-8")
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                           cwd=OUT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit(f"compile failed: {kind}")
    txt = OUT / f"wc_{kind}.txt"
    subprocess.run(["pdftotext", "-enc", "UTF-8", str(tex.with_suffix(".pdf")), str(txt)], check=True)
    return txt.read_text(encoding="utf-8")


def regions(text):
    # page numbers: only the number line directly before a form feed (table cells with a bare number stay)
    n_before = len(re.findall(r"\n\s*\d{1,3}\s*\n*\f", text))
    text = re.sub(r"\n\s*\d{1,3}\s*\n*\f", "\n ", text)
    print(f"  page numbers stripped: {n_before}")
    text = text.replace("\f", " ")
    pos = {m: text.find(m) for m in ORDER}
    for m, p in pos.items():
        assert p >= 0, m
    seq = sorted(ORDER, key=lambda m: pos[m])
    assert seq == ORDER, seq
    out = {}
    for i, m in enumerate(ORDER):
        end = pos[ORDER[i + 1]] if i + 1 < len(ORDER) else len(text)
        chunk = text[pos[m] + len(m):end]
        out[m] = sum(1 for w in chunk.split() if re.search(r"[A-Za-z0-9]", w))
    stripped = text
    for m in ORDER:
        stripped = stripped.replace(m, " ")
    out["ALLTOKENS"] = len(stripped.split())
    return out


res = {k: regions(build(k)) for k in ["FULL", "CAPONLY", "NOFLOATS"]}
names = {"QQFRONT": "Title, abstract, keywords", "QQINTRO": "1 Introduction", "QQMETHODS": "2 Methods",
         "QQRESULTS": "3 Results", "QQDISCUSSION": "4 Discussion", "QQCONCLUSIONS": "5 Conclusions",
         "QQSUPPL": "Supplementary list", "QQENDMATTER": "Ack./funding/CI/contrib./data/AI decl.",
         "QQREFERENCES": "References", "QQALTTEXT": "Figure alt text"}
print(f"{'Region':40s} {'running text':>12s} {'captions':>9s} {'tab.bodies':>10s} {'FULL':>7s}")
tot = [0, 0, 0, 0]
for m in ORDER:
    nf, co, fu = res["NOFLOATS"][m], res["CAPONLY"][m], res["FULL"][m]
    row = [nf, co - nf, fu - co, fu]
    tot = [a + b for a, b in zip(tot, row)]
    print(f"{names[m]:40s} {row[0]:12,d} {row[1]:9,d} {row[2]:10,d} {row[3]:7,d}")
print(f"{'TOTAL':40s} {tot[0]:12,d} {tot[1]:9,d} {tot[2]:10,d} {tot[3]:7,d}")
print(f"Strictest (every token in FULL, symbols included): {res['FULL']['ALLTOKENS']:,}   limit 11,500")
print("Floats drift to later pages, so their split between regions is approximate; the totals are not.")
