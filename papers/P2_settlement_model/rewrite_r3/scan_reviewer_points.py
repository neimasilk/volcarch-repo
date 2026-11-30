# Mechanical scan of a manuscript file against the round-2 reviewer points that can be checked by pattern
# (R1-1 review history, R1-4 idioms, R1-5 section sign), plus line rule 4 (absolute quantifiers), the abstract length
# and whether every figure and table is cited in the text. 2026-11-30.
#   python papers/P2_settlement_model/rewrite_r3/scan_reviewer_points.py submission_jcaa_v0.4.tex [more.tex]
import io
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BS = chr(92)  # a backslash, written this way so that no shell layer can eat it

PATTERNS = {
    "R1-1 review/revision talk": r"reviewer|referee|revision|revised|resubmi|earlier version|previous version|withdraw|round[- ][12]\b|response to",
    "R1-4 idioms": r"\bdial\b|judging at home|judged at home|home-court|said no|\brung\b",
    "R1-4 'ladder' (kept; must be defined at first use)": r"ladder",
    "R1-5 section sign": BS + BS + "S" + BS + BS + "ref|" + BS + BS + r"S\s?\d|§",
    "line rule 4: absolute quantifiers": r"\balways\b|\bnever\b",
    "display equations": BS + BS + r"begin\{equation|" + BS + BS + r"\[|\$\$",
}

for name in sys.argv[1:]:
    raw = io.open(HERE / name, encoding="utf-8").read()
    lines = [ln for ln in raw.split("\n") if not ln.lstrip().startswith("%")]
    body = "\n".join(lines)
    body = re.sub("(?<!" + BS + BS + ")%.*", "", body)
    print("=====", name)
    for label, pat in PATTERNS.items():
        hits = [body[max(0, m.start() - 50):m.end() + 50].replace("\n", " ") for m in re.finditer(pat, body, flags=re.I)]
        print(f"-- {label}: {len(hits)}")
        for ctx in hits[:8]:
            print("     ...", ctx)
    a = body.split(BS + "begin{abstract}")[1].split(BS + "end{abstract}")[0]
    a = re.sub(BS + BS + r"[a-zA-Z]+\*?(\[[^\]]*\])?", " ", a)
    a = re.sub(r"[${}]", "", a).replace("~", " ").replace("--", "-")
    print("-- abstract words:", len(a.split()), "(JCAA limit 300)")
    figs = re.findall(BS + BS + r"includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body)
    print("-- figures included:", len(figs), figs)
    for lab in re.findall(BS + BS + r"label\{((?:fig|tab):[^}]*)\}", body):
        n = len(re.findall(BS + BS + r"ref\{" + re.escape(lab) + r"\}", body))
        if n == 0:
            print("   NOT CITED IN THE TEXT:", lab)
    cites = sorted(set(k.strip() for m in re.finditer(BS + BS + r"cite[a-z]*\{([^}]*)\}", body) for k in m.group(1).split(",")))
    print("-- cited keys:", len(cites))
