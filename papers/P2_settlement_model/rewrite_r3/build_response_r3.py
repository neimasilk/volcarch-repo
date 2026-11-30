# Builds response_to_reviewers_r3.tex for JCAA #280 (replacement of the response uploaded on 2 Nov 2026).
#
# Rule (editor's ruling of 2 Nov; the PI's reply of 3 Nov: the response is written by the authors): Claude does not
# compose replies. Each reviewer point (paraphrased; the originals stay in the PI's mailbox) is followed by
#   - WHERE it is answered in the manuscript (numbers read from the .aux of the compiled file), and
#   - the TEXT that stands there, QUOTED from the manuscript source (the PI's sentences), or, for points that are
#     about layout, figures or references, a list of WHAT WAS DONE (facts only, each checked on the compiled file).
# The PI approves the letter or replaces any line with his own. 2026-11-30.
#
#   python papers/P2_settlement_model/rewrite_r3/build_response_r3.py
import io
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
TEX = io.open(HERE / "submission_jcaa_v0.5.tex", encoding="utf-8").read()
AUX = io.open(HERE / "submission_jcaa_v0.5_build.aux", encoding="utf-8", errors="replace").read()
BIB = io.open(HERE / "references_jcaa_v05.tex", encoding="utf-8").read()
OUT = HERE / "response_to_reviewers_r3.tex"
BS = chr(92)

labels = dict(re.findall(BS + BS + r"newlabel\{([^}]+)\}\{\{([^}]*)\}", AUX))


def q(start):
    """One sentence of the manuscript source, found by its first words; cross-references become numbers."""
    hits = [ln for ln in TEX.split("\n") if ln.startswith(start)]
    if not hits:
        sys.exit("ABORT: no manuscript line starts with %r" % start[:70])
    s = hits[0]

    def num(m):
        if m.group(1) not in labels:
            sys.exit("ABORT: label %s not in the aux file" % m.group(1))
        return labels[m.group(1)]

    s = re.sub(BS + BS + r"ref\{([^}]+)\}", num, s)
    s = re.sub(BS + BS + r"cite[a-z]*\{[^}]*\}", "[reference]", s)
    return s


def bibentry(key):
    m = re.search(BS + BS + r"bibitem\[[^\]]*\]\{" + key + r"\}\n(.*)", BIB)
    if not m:
        sys.exit("ABORT: %s not in the reference list" % key)
    return m.group(1).strip()


n_refs = len(re.findall(BS + BS + "bibitem", BIB))

POINTS = [
    ("Reviewer 2", [
        ("R2-1", "It is still not clear whether the model picks out volcanic settings or simply high ground; a "
                 "comparison with high-elevation terrain that is not volcanic would show which.",
         "Section " + labels["sec:elevation"] + " (a new analysis, E235), Figure " + labels["fig:elevation"] +
         ", Tables S7 and S8; repeated on the cleaned sites in Section " + labels["sec:presence"] + " and Table S9.",
         [q("Above 1,000~m the study area contains about 3,435~km$^2$ of land"),
          q("Land far from Quaternary volcanic centres covers only about 15~km$^2$"),
          q("In this study area, the effects of elevation and of proximity to a Quaternary volcanic centre"),
          q("This study therefore does not attribute the pattern there specifically"),
          q("Below 1,000~m, the difference in suitability between land near and far"),
          q("Under the pre-registered rule, the hybrid result meets the criterion for SPECIFIC")],
         []),
        ("R2-2", "Figure 1 shows no topography, so the relation between the model and elevation cannot be judged.",
         "Figure " + labels["fig:studyarea"] + " (Section " + labels["sec:covariates"] + ").",
         [],
         ["Figure 1 is redrawn on the elevation model used in the analysis (Copernicus GLO-30), with coastline, "
          "latitude and longitude, a scale bar and an inset.",
          "It shows the 378 compiled records (the 161 cleaned sites filled), the 13 volcanic centres inside the "
          "bounds, and the 20 km and 40 km lines used in Section " + labels["sec:elevation"] + "."]),
    ]),
    ("Reviewer 1", [
        ("R1-1", "The paper must stand on its own, without mention of reviewers, requests, revisions or the earlier "
                 "version.",
         "Whole text.",
         [],
         ["The text does not refer to reviewers, requests, earlier versions or the revision.",
          "The acknowledgements keep one sentence of thanks to the editor and the reviewers."]),
        ("R1-2", "The research question should be stated earlier and more plainly.",
         "First paragraph of the Introduction.",
         [q("Changing how background points are selected can raise the cross-validated AUC, but such"),
          q("The AUC can rise because the change in background design makes the evaluation task easier"),
          q("This study aims to distinguish between these two possibilities")],
         []),
        ("R1-3", "The statistics need more explanation for readers who are not specialists.",
         "Table " + labels["tab:keyterms"] + " (twelve key terms); Section " + labels["sec:taxonomy"] +
         "; explanations at first use, for example:",
         [q("A site can go unrecorded because the environment of its location"),
          q("This paper models only the first of these reasons"),
          q("The selection criterion, AUC computed on a design's own background, does not produce an optimum")],
         []),
        ("R1-4", "Three expressions were confusing.",
         "Whole text and Figures 2 to 4.",
         [q("An initial analysis showed a `ladder'")],
         ["The three expressions and the idioms related to them are not used in the text or in the figures; the "
          "text speaks of the share of hard negatives, of a design's own background and of a common background.",
          "The word `ladder' is kept and is defined where it first appears (quoted above)."]),
        ("R1-5", "The section sign is unusual for section references.",
         "Whole text.", [], ["References to sections are written `Section n'."]),
        ("R1-6", "The reference list is inconsistent, and the Comer et al. entry is wrong.",
         "References (%d entries)." % n_refs,
         [],
         ["Every cited entry with a DOI was compared with its Crossref record (last on 30 November 2026).",
          "Comer et al. now reads: " + bibentry("comer2023"),
          "Castiello and Tonini (2021) and Wang, Shi and Oguchi (2023) were corrected in the same way.",
          "The list follows the journal's author--year form and holds only works cited in the text."]),
        ("R1-7", "Figure 1 should show the study area.", "Figure " + labels["fig:studyarea"] + ".", [],
         ["See R2-2."]),
        ("R1-8", "The legend of Figure 5 lies on the map.", "Figure " + labels["fig:priority"] + ".", [],
         ["The legend stands below the map frame."]),
    ]),
]

CORRECTIONS = [
    "Seed turnover of the top decile (Sections " + labels["sec:presence"] + " and " + labels["sec:prioritymaps"] +
    ", Discussion, Table S9) is now the share of one map's top decile that is replaced under another seed: "
    "16.4--31.1\\% on the compiled records and 26.4--37.8\\% on the cleaned sites. The file of 2 November gave "
    "28.1--47.4\\% and 41.6--54.8\\%, which is one minus the Jaccard overlap, a different quantity from the one the "
    "sentences describe.",
    "Table S6 is now read from the result files. The earlier table was typed by hand and several rows were wrong: "
    "E218 B, E218 C, E218b and E220 ran three algorithms, not one; E218 B used 5 seeds, not 20; E220 used 20 seeds "
    "and both evaluation backgrounds; the synthetic experiments use the real covariate grid with synthetic presences.",
    "Test 1: the three verdict levels of the original code and its original verdict (GREY\\_ZONE, correlation with "
    "road distance 0.307) are now stated (Section " + labels["sec:fourroles"] + ").",
    "Figure " + labels["fig:progression"] + " is now cited in the text.",
]

L = []
A = L.append
A(BS + "documentclass[11pt]{article}")
A(BS + "usepackage[utf8]{inputenc}")
A(BS + "usepackage[T1]{fontenc}")
A(BS + "usepackage[a4paper, margin=2.4cm]{geometry}")
A(BS + "usepackage{amsmath}")
A(BS + "usepackage{enumitem}")
A(BS + "usepackage{textcomp}")
A(BS + "setlength{" + BS + "parindent}{0pt}")
A(BS + "setlength{" + BS + "parskip}{5pt}")
A(BS + "begin{document}")
A("{" + BS + "large" + BS + "bfseries Submission \\#280 --- response to the reviewers, round 2}")
A("")
A("Replaces the response uploaded on 2 November 2026. Section, figure and table numbers are those of the "
  "replacement manuscript.")
A("")
A("% PI, 30 Nov 2026: no separate note to the editor in this letter (\"tidak ada\"); the 17 statements of what was")
A("% done were read and approved by the PI (\"iya dan ok\").")
A("")
A("Each point is given in paraphrase, followed by the place where it is answered and by the text that now stands "
  "there, quoted from the manuscript.")
for who, pts in POINTS:
    A("")
    A(BS + "section*{" + who + "}")
    for pid, point, where, quotes, done in pts:
        A("")
        A(BS + "textbf{" + pid + ".} " + point)
        A("")
        A(BS + "textit{Where:} " + where)
        if quotes:
            A(BS + "begin{quote}" + BS + "small")
            for s in quotes:
                A(s)
            A(BS + "end{quote}")
        if done:
            A(BS + "begin{itemize}[nosep, leftmargin=1.4em]")
            for d in done:
                A("  " + BS + "item " + d)
            A(BS + "end{itemize}")
A("")
A(BS + "section*{Corrections found while rewriting (not asked for)}")
A(BS + "begin{itemize}[nosep, leftmargin=1.4em]")
for c in CORRECTIONS:
    A("  " + BS + "item " + c)
A(BS + "end{itemize}")
A("")
A(BS + "end{document}")
io.open(OUT, "w", encoding="utf-8", newline="").write("\n".join(L) + "\n")
print("wrote", OUT.name, "| quotes:", sum(len(p[3]) for _, pts in POINTS for p in pts),
      "| statements of what was done:", sum(len(p[4]) for _, pts in POINTS for p in pts) + len(CORRECTIONS))
