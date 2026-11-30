# Builds submission_jcaa_v0.5.tex from submission_jcaa_v0.4.tex: the "author's words only" candidate (30 Nov 2026).
#
# Why: on 30 Nov the PI said there would be no dictation that day and that his voice is already in the manuscript
# ("di situ sudah ada suara saya ... lanjutkan"). Claude does not draft P2 prose (editor's ruling of 2 Nov, C093), so
# every sentence that is still Claude's in v0.4 is either DELETED here or REPLACED BY A SENTENCE THE PI ALREADY WROTE
# elsewhere in v0.4 (copied verbatim; only cross-references in brackets are dropped). Nothing is composed.
# v0.4 is not touched. Every step is asserted to match exactly once; the script stops otherwise.
#
#   python papers/P2_settlement_model/rewrite_r3/build_v05_authors_words.py
#
# What v0.5 loses against v0.4 (the cost, to be decided by the PI): the Introduction's account of presence-background
# models (1.1), the four reasons a site may be absent (1.2), the literature paragraph and the three applied studies,
# the list of three contributions, and the regional description of the study area (1.4) -- about 990 words and the
# citations that occur only there. Captions keep labels and keys; interpretive caption sentences are cut.
import io
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SRC = HERE / "submission_jcaa_v0.4.tex"
DST = HERE / "submission_jcaa_v0.5.tex"
s = io.open(SRC, encoding="utf-8").read()


def once(text, needle):
    n = text.count(needle)
    if n != 1:
        sys.exit(f"ABORT: {n} matches for: {needle[:90]!r}")
    return text.index(needle)


def between(text, a, b):
    """Text strictly between marker a and the first b after it (both must exist)."""
    i = once(text, a) + len(a)
    j = text.index(b, i)
    return text[i:j]


def line_starting(text, start):
    """The single source line that starts with `start` (without the newline)."""
    hits = [ln for ln in text.split("\n") if ln.startswith(start)]
    if len(hits) != 1:
        sys.exit(f"ABORT: {len(hits)} lines start with: {start[:80]!r}")
    return hits[0]


def strip_ref(sentence, ref):
    """Drop one bracketed cross-reference from a sentence copied into a place where it cannot stand."""
    if sentence.count(ref) != 1:
        sys.exit(f"ABORT: cross-reference not found once: {ref!r}")
    return sentence.replace(ref, "")


# ------------------------------------------------------------------ the PI's sentences, read from v0.4 itself
P4_1 = line_starting(s, "Changing how background points are selected can raise the cross-validated AUC, but such")
P4_2 = line_starting(s, "The AUC can rise because the change in background design makes the evaluation task easier")
P4_3 = line_starting(s, "This study aims to distinguish between these two possibilities")
A8_1 = line_starting(s, "Every background design is benchmarked against Maximum Entropy (MaxEnt)")
A8_2 = line_starting(s, "An initial analysis showed a `ladder'")
A8_4_full = line_starting(s, "Thus the same empirical material now supports a more limited conclusion")
P6 = line_starting(s, "The selection criterion, AUC computed on a design's own background, does not produce an optimum")
R32_a = line_starting(s, "To test whether the AUC rise in the preceding experiments reflects a real gain in model skill")
R32_c = line_starting(s, "On the 378 compiled records with the full feature set, the decomposition gives")
R33_a = line_starting(s, "The presence data consist of 378 records at 335 distinct coordinates")
R33_d = line_starting(s, "Every analysis was therefore repeated on a cleaned subset (E236)")
R33_e = line_starting(s, "On the cleaned sites the contrast that is null on the compiled records becomes positive")
R33_f = line_starting(s, "Scored on its own background the same contrast reaches")
R33_g = line_starting(s, "The hybrid advantage therefore depends on the quality of the presence data")
R34_a = line_starting(s, "The selection criterion is the AUC computed on a design's own background.")
R34_b = line_starting(s, "In both kinds of data, then, the maximum lies at the end of the range tested")
R38_b = line_starting(s, "We therefore recommend at least seven seeds as a floor")
R38_c = line_starting(s, "Seven seeds do not guarantee that a map is stable.")
R310_a = line_starting(s, "In this study area, the effects of elevation and of proximity to a Quaternary volcanic centre")
R311_a = line_starting(s, "A suitability surface cannot distinguish the mechanisms that cause a site to go unobserved")
R311_b = line_starting(s, "Low predicted suitability near a volcano, on its own, cannot be taken as evidence")
D41_1 = line_starting(s, "In E007--E013, the AUC rise of $+0.092$ cannot be taken as an effect of background design alone.")
D41_4 = line_starting(s, "On the compiled records the redesign gives $-0.0142$ on the common background")
D41_5 = line_starting(s, "On the cleaned sites the gain on the common background is $+0.0510$")
D41_6 = line_starting(s, "So the design gain depends on the presence data.")
D41_7 = line_starting(s, "By contrast, the inflation of the hybrid score when it is evaluated on its own background")
D41_9 = line_starting(s, "The literature has discussed how the availability area, the background points and sampling bias")
D41_10 = line_starting(s, "Therefore, state the availability domain of every metric")
D43_8 = line_starting(s, "Low suitability does not mean that a site is buried or destroyed")

# Trims: bracketed cross-references and bracketed asides only.
D41_5_noref = strip_ref(D41_5, "; Section~\\ref{sec:presence}")
R34_b_noref = strip_ref(R34_b, " (Figure~\\ref{fig:dial})")
R33_d_trim = strip_ref(strip_ref(R33_d, " (E236)"), " (155 from OpenStreetMap, 6 from Wikidata)")
R33_e_trim = strip_ref(R33_e, " (XGBoost $+0.038$, Random Forest $+0.044$, MaxEnt $+0.072$)")
R311_a_noref = strip_ref(R311_a, " (Section~\\ref{sec:taxonomy})")
D43_8_noref = strip_ref(D43_8, " (Section~\\ref{sec:taxonomy})")
# Passage 8A, fourth sentence: the PI's sentence of 22 Oct ended at "evaluate it"; the italic proposition after the
# semicolon was v0.2 text appended to it. Cut back to the PI's sentence.
cut = "; \\emph{background designs in presence--background modelling cannot be compared unless"
A8_4 = A8_4_full[:once(A8_4_full, cut)] + "."

# ------------------------------------------------------------------ 1. abstract
abstract_new = "\n".join([
    "% v0.5 (30 Nov 2026): ASSEMBLED FROM THE PI'S OWN SENTENCES, copied verbatim from the body of this manuscript",
    "% (passage 4 of 22 Oct; Results 3.3 and 3.4, sessions 1-2 and 8; Discussion 4.1, session 7). Selected and ordered",
    "% by Claude; bracketed cross-references dropped; nothing composed. Replaces the Claude-drafted abstract of v0.3",
    "% (deleted). NEEDS THE PI'S APPROVAL. Sources per sentence: PI_PROSE_LOG_R3.md, 30 Nov.",
    # The elevation sentence (R2-1, the gate reviewer's point) stands in for "So the design gain ..." (300-word limit).
    P4_1, P4_2, P4_3, R33_a, R33_d_trim, D41_4, D41_5_noref, D41_7, R310_a, R34_a, R34_b_noref, D41_10,
]) + "\n"
a0 = once(s, "\\begin{abstract}\n\\noindent\n") + len("\\begin{abstract}\n\\noindent\n")
a1 = once(s, "\\end{abstract}")
s = s[:a0] + abstract_new + s[a1:]

# ------------------------------------------------------------------ 2. introduction
table1 = between(s, "% PI prose 2026-10-22 (written in Indonesian, translated by Claude; log: PI_PROSE_LOG_R2.md, passage 5).\n",
                 "\\subsection{Four reasons a site may be absent, and which one we model}")
# The clause Claude added to the PI's "Seed ensemble" row on 2 Nov (V4) is removed again.
v4 = "; on the cleaned sites the five-seed figure is 0.70--0.77"
once(table1, v4)
table1 = table1.replace(v4, "")
pointer = line_starting(s, "Table~\\ref{tab:keyterms} defines the key terms used throughout the paper.")
# The PI's passages of 30 Nov (session 9), which stand in v0.4 under these comment lines.
a2_block = between(s, "% deleted under rule 6). Answers round 1, R2-A.\n",
                   "\\subsection{Contribution and relation to prior work}")
a34_block = between(s, "% under rule 6). Answers round 1, R1-A. Sources named by the PI by first author and year; keys set by Claude.\n",
                    "This study makes three contributions.")

intro_new = "\n".join([
    "\\section{Introduction}",
    "% ============================================================================",
    "",
    "% v0.5 (30 Nov 2026): this Introduction holds only text the PI wrote. Kept: passage 4 (research question),",
    "% Table 1 (passage 5), passage 8A sentences 1-2 and 4, passage 6. Brought in verbatim from the PI's own Results and",
    "% Discussion: the re-scoring sentence (3.2), three sentences of 4.1 on the two presence sets, the literature",
    "% sentence of 4.1. DELETED (Claude text of v0.2/v0.3, about 990 words): the two opening context sentences, 1.1,",
    "% 1.2, the changed third sentence of 8A and the italic proposition, the literature paragraph, the three applied",
    "% studies, the three contributions, 1.4. Figure 1 moves to Section 2.1. NEEDS THE PI'S APPROVAL.",
    P4_1, P4_2, P4_3,
    pointer,
    "",
    "% PI prose 2026-10-22 (written in Indonesian, translated by Claude; log: PI_PROSE_LOG_R2.md, passage 5).",
    table1.rstrip("\n"),
    "",
    "\\subsection{Four reasons a site may be absent, and which one we model}",
    "\\label{sec:taxonomy}",
    "",
    "% PI prose 2026-11-30 (session 9, A2; PI's statement \"iya saya ketik sendiri\"; translated by Claude). Round 1, R2-A.",
    a2_block.strip("\n"),
    "",
    "\\subsection{Contribution and relation to prior work}",
    "",
    "% PI prose 2026-10-22 (passage 8A, sentences 1, 2 and 4; passage 6) and 2026-11-03/19 (sentences from 3.2 and 4.1).",
    # R33_a and R33_d_trim (the PI's two sentences on the records, as in the abstract) were added on 30 Nov after the
    # PI's reading, so that "compiled records" and "cleaned sites" are introduced before they are used. Told to the PI.
    A8_1, A8_2, R32_a, R33_a, R33_d_trim, D41_4, D41_5, D41_6, A8_4, P6,
    "",
    "% PI prose 2026-11-30 (session 9, A3 and A4; PI's statement \"iya saya ketik sendiri\"; translated by Claude). Round 1, R1-A.",
    a34_block.strip("\n"),
    "",
    "",
])
i0 = once(s, "\\section{Introduction}\n")
i1 = once(s, "% ============================================================================\n\\section{Materials and Methods}")
figure1 = between(s, "\\begin{figure}[h]\n\\centering\n\\includegraphics[width=\\textwidth]{fig01_study_area_v03.png}\n",
                  "\\end{figure}\n")
once(figure1, "\\label{fig:studyarea}")
s = s[:i0] + intro_new + s[i1:]

# Figure 1 goes to Section 2.1, after the PI's sentence that names the records and the bounds. Caption: label only;
# the figure carries its own legend (cleaned sites, other records, volcanic centres, 20 and 40 km lines).
data_sentence = ("The analysis uses 378 presence records within 111--115$^\\circ$E, compiled from OpenStreetMap, "
                 "the Indonesian and English Wikipedia, and Wikidata.")
once(s, data_sentence)
s = s.replace(data_sentence, data_sentence[:-1] + " (Figure~\\ref{fig:studyarea}).")
anchor = "Under these exclusive rules, 217 records are removed and 161 sites remain: 155 from OpenStreetMap and six from Wikidata.\n"
once(s, anchor)
fig_block = ("\n\\begin{figure}[h]\n\\centering\n\\includegraphics[width=\\textwidth]{fig01_study_area_v03.png}\n"
             "\\caption{Study area.}\n\\label{fig:studyarea}\n\\end{figure}\n\n")
para_end = "are reported on both the full and the cleaned set.\n"
once(s, para_end)
s = s.replace(para_end, para_end + fig_block)

# Section 1.2 is back (the PI's paragraph of 30 Nov), so the two cross-references to sec:taxonomy stay as they are.
if s.count("Section~\\ref{sec:taxonomy}") != 2:
    sys.exit("ABORT: expected two references to sec:taxonomy")

# ------------------------------------------------------------------ 3. conclusions
concl_new = "\n".join([
    "\\section{Conclusions}",
    "% ============================================================================",
    "",
    "% v0.5 (30 Nov 2026): ASSEMBLED FROM THE PI'S OWN SENTENCES, copied verbatim from Results 3.2-3.4, 3.8, 3.10, 3.11",
    "% and Discussion 4.1 of this manuscript. Selected and ordered by Claude; bracketed cross-references and one",
    "% bracketed list of per-algorithm values dropped; nothing composed. Replaces the Claude-drafted conclusions",
    "% (deleted). NEEDS THE PI'S APPROVAL.",
    D41_1, R32_c, R33_e_trim, R33_f, R33_g, R34_a, R34_b_noref, R311_a_noref, R311_b, R310_a,
    "",
    D41_10, R38_b, R38_c,
    "",
    "",
])
c0 = once(s, "\\section{Conclusions}\n")
c1 = once(s, "% ============================================================================\n\\section*{Supplementary Materials}")
s = s[:c0] + concl_new + s[c1:]

# ------------------------------------------------------------------ 4. captions: labels and keys stay, interpretation goes
caption_edits = [
    # Table 2
    (" Roles are exclusive by construction: a suitability variable answers \\emph{would people have settled here?}; "
     "an accessibility variable answers \\emph{would we have found it?}; a preservation variable answers "
     "\\emph{would it still be there to find?}.", ""),
    # Figure 2
    (" This is the ladder under examination; Section~\\ref{sec:artefact} asks whether the rise \\emph{between} E007 "
     "and E013 is real.", ""),
    # Table 5 (null models): the reason and the diagnosis are in the PI's Section 3.2
    (", not the best run, because a single run is not a reportable quantity (Section~\\ref{sec:prioritymaps})", ""),
    (" --- so the margins shown still mix evaluation backgrounds, a defect corrected in Section~\\ref{sec:artefact}, "
     "where the consequence for this level comparison is stated", ""),
    # Figure 3
    ("\\caption{The evaluation artefact. Left: reported AUC", "\\caption{Left: reported AUC"),
    (" Only the hybrid design scores higher on its own background. Right: reported minus true AUC",
     " Right: reported minus true AUC"),
    # Figure 4: key only
    ("\\caption{The selection criterion on a design's own background (solid) keeps rising to the end of the "
     "hard-negative range; the comparison series (dashed) falls on real data and rises only about half as fast on "
     "synthetic data, so the criterion has no interior optimum. Left: real data, scored on a common background; the "
     "two series move in opposite directions. Right: synthetic ground truth; reported performance moves about twice "
     "as fast as true performance. The dotted vertical line",
     "\\caption{Solid: the selection criterion (AUC on a design's own background); dashed: the comparison series. "
     "Left: real data, scored on a common background. Right: synthetic ground truth. The dotted vertical line"),
    # Figure 5
    (" The core concentrates on the accessible lowlands that hold most of the known records; the contingent fringe, "
     "where the background designs disagree, lies higher (median elevation 491~m for XGBoost and 1,107~m for MaxEnt).",
     ""),
    # Figure 6
    (" The thick lines are the fair measure of stability.", ""),
]
for old, new in caption_edits:
    once(s, old)
    s = s.replace(old, new)

# ------------------------------------------------------------------ 5. bibliography file of its own
once(s, "\\input{references_jcaa.tex}")
s = s.replace("\\input{references_jcaa.tex}", "\\input{references_jcaa_v05.tex}")

io.open(DST, "w", encoding="utf-8", newline="").write(s)
cited = sorted(set(k.strip() for m in re.finditer(r"\\cite[a-z]*\{([^}]*)\}", re.sub(r"(?m)^%.*$", "", s))
                   for k in m.group(1).split(",")))
print(f"wrote {DST.name}; {len(cited)} cited keys: {', '.join(cited)}")
