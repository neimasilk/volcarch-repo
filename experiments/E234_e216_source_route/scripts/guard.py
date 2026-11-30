#!/usr/bin/env python3
"""
E234 phase 4 - verbatim guard (DESIGN.md section 4).

Every quote an agent reported must be found in the page text that agent saved, after whitespace and
Unicode NFC normalisation. A quote that is not found is dropped and its row loses that evidence.
The saved texts stay outside the repository (many are copyrighted); the repository keeps the file
name, its SHA-256 and the result.

Usage (the saved texts are untrusted data: run isolated, paths as arguments):
    python -I guard.py <agents_csv_dir> <scratch_dir> <out_csv>
"""
import csv
import hashlib
import re
import sys
import unicodedata
from pathlib import Path


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def squeeze(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", s))


def read_text(p):
    raw = p.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), hashlib.sha256(raw).hexdigest()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace"), hashlib.sha256(raw).hexdigest()


def main():
    agents_dir, scratch, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    csv.field_size_limit(10 ** 9)
    report = []
    for f in sorted(agents_dir.glob("*.csv")):
        agent = f.stem
        if agent.startswith("DR-"):
            continue
        folder = scratch / agent
        files = {p.name: p for p in folder.rglob("*") if p.is_file()} if folder.exists() else {}
        cache = {}
        with open(f, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for i, row in enumerate(rows, 1):
            quote = (row.get("quote") or row.get("coverage_quote") or "").strip()
            rid = row.get("claim_id") or row.get("record") or str(i)
            level = (row.get("evidence_level") or "").strip()
            note = row.get("note") or ""
            if not quote:
                report.append([agent, i, rid, level, "NO_QUOTE", "", "", 0, ""])
                continue
            named = [n for n in files if n in note]
            order = named + [n for n in files if n not in named]
            qn, qs = norm(quote), squeeze(quote)
            hit, near = None, None
            for name in order:
                if name not in cache:
                    text, sha = read_text(files[name])
                    cache[name] = (norm(text), squeeze(text), sha)
                tn, ts, sha = cache[name]
                if qn in tn:
                    hit = (name, sha)
                    break
                if near is None and qs and qs in ts:
                    near = (name, sha)
            if hit:
                status = "PASS" if hit[0] in named or not named else "PASS_OTHER_FILE"
                report.append([agent, i, rid, level, status, hit[0], hit[1], len(quote), ""])
            elif near:
                report.append([agent, i, rid, level, "FAIL_SPACING_ONLY", near[0], near[1], len(quote),
                               "found only when all whitespace is removed (hyphenation or line breaks)"])
            else:
                why = "no saved file for this agent" if not files else (
                    "file named in note not saved" if not named and "." in note else "quote not in any saved text")
                report.append([agent, i, rid, level, "FAIL", ";".join(named), "", len(quote), why])
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["agent", "row", "id", "evidence_level", "guard", "file", "sha256", "quote_chars", "reason"])
        w.writerows(report)
    tally = {}
    for r in report:
        tally[(r[0], r[4])] = tally.get((r[0], r[4]), 0) + 1
    for k in sorted(tally):
        print(f"{k[0]:6s} {k[1]:18s} {tally[k]}")


if __name__ == "__main__":
    main()
