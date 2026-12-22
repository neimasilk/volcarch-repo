"""Amendment A3 (README, 2026-12-22): why records fail the verbatim guard, and what a letters-and-digits comparison does.

The guard of 04 compares the quote with the text after collapsing spaces. PDF text layers and OCR lose spaces, split words at
line ends and drop the ± sign, so a true quote can fail. Here the same comparison is made on letters and digits only, in
order. A negative control shuffles the documents: a quote must not be found in another article.
"""
import collections, csv, difflib, json, random, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
TXT = HERE.parents[1] / "data/raw/e225_corpus/text_e237"
an = lambda s: re.sub(r"[\W_]+", "", (s or "").replace("­", "")).lower()
rows = list(csv.DictReader((HERE / "results/e237_records.csv").open(encoding="utf-8")))
text = {d: an(" ".join(json.loads((TXT / f"{d}.json").read_text(encoding="utf-8"))["pages"])) for d in {r["doc"] for r in rows}}
raw = {}
for p in (HERE / "results/llm_raw").glob("*.json"):  # full quotes (the CSV keeps 300 characters)
    raw[p.stem] = json.loads(p.read_text(encoding="utf-8")).get("dates") or []
idx = collections.Counter()
for r in rows:
    k = f"{r['doc']}__{r['chunk']}"
    r["full"] = raw[k][idx[k]].get("quote") or ""
    idx[k] += 1
fail = [r for r in rows if r.get("quote_match", "verbatim" if r["quote_in_text"] == "1" else "no") != "verbatim"]
res = [r for r in fail if an(r["full"]) and an(r["full"]) in text[r["doc"]]]
print("verbatim fails", len(fail), "| found on letters and digits", len(res), "| of these number in quote", sum(r["number_in_quote"] == "1" for r in res))
print("rescued: radiometric", collections.Counter(r["radiometric"] for r in res), "pre400", collections.Counter(r["pre400"] for r in res if r["radiometric"] == "yes"))
rng, docs = random.Random(20261222), sorted(text)
hits = sum(an(r["full"]) in text[rng.choice([d for d in docs if d != r["doc"]])] for r in rows if an(r["full"]))
print("negative control: quotes found in a random other article", hits, "of", len(rows))
print("\nstill not found, with the longest matching stretch as a share of the quote:")
for r in fail:
    if r not in res:
        q, t = an(r["full"]), text[r["doc"]]
        m = difflib.SequenceMatcher(None, q, t, autojunk=False).find_longest_match(0, len(q), 0, len(t))
        print(f"{m.size / max(len(q), 1):.2f}", r["doc"], "p", r["page"], "|", r["site"], "|", r["age_value"], r["age_error"], r["age_unit"], "|", r["radiometric"], r["pre400"], "|", r["full"][:110].replace("\n", " "))
