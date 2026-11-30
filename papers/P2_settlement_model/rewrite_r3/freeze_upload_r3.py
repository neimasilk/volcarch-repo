# Freezes the three files of the JCAA #280 replacement upload and writes the abstract as plain text (the editor asked
# for it on 2 Nov). Run after the last compile of submission_jcaa_v0.5 (jobname submission_jcaa_v0.5_build), the
# supplement v0.4 and the response r3. 2026-11-30.
#   python papers/P2_settlement_model/rewrite_r3/freeze_upload_r3.py
import hashlib
import io
import re
import shutil
from pathlib import Path

P2 = Path(__file__).resolve().parents[1]
OUT = P2 / "upload_r3_20261130"
OUT.mkdir(exist_ok=True)
BS = chr(92)

FILES = [
    ("submission_jcaa_v0.5_build.pdf", "P2_revised_manuscript.pdf"),
    ("supplementary_tables_v0.4.pdf", "P2_supplementary_tables.pdf"),
    ("response_to_reviewers_r3.pdf", "P2_response_to_reviewers.pdf"),
]
lines = []
for src, dst in FILES:
    shutil.copyfile(P2 / src, OUT / dst)
    b = (OUT / dst).read_bytes()
    lines.append(f"{dst}  <-  {src}  {len(b)} bytes  sha1 {hashlib.sha1(b).hexdigest()}")

tex = io.open(P2 / "submission_jcaa_v0.5.tex", encoding="utf-8").read()
a = tex.split(BS + "begin{abstract}")[1].split(BS + "end{abstract}")[0]
a = "\n".join(ln for ln in a.split("\n") if not ln.lstrip().startswith("%"))
a = a.replace(BS + "noindent", "")
a = re.sub(r"\$([^$]*)\$", lambda m: m.group(1).replace("-", "−"), a)   # math minus signs
a = a.replace("--", "–").replace("~", " ")
a = re.sub(BS + BS + r"[a-zA-Z]+\{([^}]*)\}", r"\1", a)
a = " ".join(a.split())
assert BS not in a and "$" not in a, a
(OUT / "abstract_plain.txt").write_text(a + "\n", encoding="utf-8")
lines.append(f"abstract_plain.txt  {len(a.split())} words")
(OUT / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print()
print(a)
