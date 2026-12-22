"""E237 step 15: the public data release (release/), built from the results; nothing is typed by hand except release_notes_pre400.py.

usage: python -X utf8 15_release.py
out:   release/register_pre400.csv, release/radiometric_records.csv, release/articles.csv, release/completeness_check.csv
Left out on purpose: the verbatim quotations (copyright of the journals and authors) and the coordinates (site protection, L1 constitution §8).
"""
import collections, csv, importlib.util, json, re, sys
from pathlib import Path

from release_notes_pre400 import N as NOTES

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
OUT = HERE / "release"
OUT.mkdir(exist_ok=True)
rd = lambda p: list(csv.DictReader((HERE / p).open(encoding="utf-8-sig")))
spec = importlib.util.spec_from_file_location("v", HERE / "04_verify_classify.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), "rows,", (OUT / name).stat().st_size, "bytes")


J = {r["id"]: r for n in ("handcheck_judged", "handcheck2_judged") for r in rd(f"results/{n}.csv") if r["kind"] != "decoy"}
REG = rd("results/register_pre400.csv")
COV = {(r["site"], r["date"]): r for r in rd("results/coverage_vs_compilations.csv")}
CN = {"C1": "Cochrane 2021", "C2": "Kaharudin 2020", "C3": "Bronson & Glover 1984", "C4": "Mini-NusaRC v3"}
FLAG = {"ok": "human", "doubt": "doubtful", "soil": "soil", "fossil": "fossil"}


def parse(d):
    """'7525±70 BP' -> age, error, unit; '6012-5895 cal BP' and '90 BC-80 AD' -> older, younger, unit."""
    d = re.sub(r"\s*\(.*\)$", "", d).replace("tahun lalu", "years ago").replace("tahun", "years ago")
    if m := re.fullmatch(r"(\d+)±(\d+) (cal BP|BP|BC|AD|ka|years ago)", d):
        return {"age": m[1], "age_error": m[2], "unit": m[3], "range_older": "", "range_younger": ""}
    if m := re.fullmatch(r"(\d+) (\+\d+/-\d+) (ka)", d):
        return {"age": m[1], "age_error": m[2], "unit": m[3], "range_older": "", "range_younger": ""}
    if m := re.fullmatch(r"(\d+)-(\d+) (cal BP|BC)", d):
        a, b = sorted((int(m[1]), int(m[2])), reverse=True)
        return {"age": "", "age_error": "", "unit": m[3], "range_older": a, "range_younger": b}
    m = re.fullmatch(r"(\d+) BC-(\d+) AD", d)
    assert m, d
    return {"age": "", "age_error": "", "unit": "BC-AD", "range_older": f"{m[1]} BC", "range_younger": f"{m[2]} AD"}


def reading(j):
    a = j["j_printed_age"]
    s = (a + (f" ± {j['j_printed_error']}" if j["j_printed_error"] else "")).strip()
    if j["j_printed_range"] and j["j_printed_range"] != a:
        s = (s + f" {j['j_printed_unit']}; " if s else "") + "range " + j["j_printed_range"]
    elif j["j_printed_unit"]:
        s += " " + j["j_printed_unit"]
    return f"{j['doc']} p.{j['pdf_page']}: {s}"


T1, key2date, id2date = [], {}, {}
for n, r in enumerate(REG, 1):
    did, m, c = f"E237-{n:03d}", [J[i] for i in r["ids"].split()], COV[(r["site"], r["date"])]
    for i in r["ids"].split():
        key2date[J[i]["dedup_key"]], id2date[i] = did, did
    site = {"? (sekam padi, Bali)": "not named (rice husk, Bali)", "? (ANU-391)": "not named", "? (ANU-390)": "not named"}.get(r["site"], r["site"])
    codes = r["lab_codes"]
    T1.append({"date_id": did, "site": site, "province": r["province"], "regency": "" if r["regency"] == "?" else r["regency"], **parse(r["date"]),
               "method": "/".join(sorted({x["method"] for x in m})), "context": FLAG[r["flag"]], "lab_code_as_printed": codes,
               "measured_by_article_team": r["own_in_register"], "n_articles": r["n_articles"], "articles": r["articles"].replace(" ", "; "),
               "readings_as_printed": " | ".join(dict.fromkeys(reading(x) for x in m)),
               "in_compilations": "; ".join(CN[k] for k in CN if c[k]), "note": NOTES.get((r["site"], r["date"]), "")})
write("register_pre400.csv", T1)

excl = {}
for l in (HERE / "handcheck_excluded.txt").read_text(encoding="utf-8").splitlines():
    if l.strip() and l[0] != "#":
        i, why = l.split(" ; ", 1)
        excl[i if i[0] == "K" else f"H{int(i):03d}"] = why
P = [r for r in rd("results/precision_judged.csv") if r["kind"] == "sample"]
sig = lambda r: (r["doc"], r["quote"], r["age_value"], r["age_error"], r["site"], r["calibrated_range_as_stated"])
check = {sig(j): (i, j) for i, j in J.items()} | {sig(p): (p["id"], p) for p in P}
used, T2 = set(), []


def dkey(r):
    if r["lab_code_norm"]:
        return "code|" + r["lab_code_norm"]
    f = lambda x: str(V.num(x, r["age_unit"]))
    rng = [r["range_start"] or "None", r["range_end"] or "None"]
    return "|".join(["site", re.sub(r"[^a-z0-9]", "", r["site"].lower()), f(r["age_value"]), f(r["age_error"]), *rng])


recs = [r for r in rd("results/e237_records.csv") if r["verified"] == "1" and r["radiometric"] == "yes"]
for n, r in enumerate(recs, 1):
    i, j = check.get(sig(r), ("", None))
    if j:
        used.add(i)
    k = dkey(r)
    T2.append({"record_id": f"R{n:04d}", "article": r["doc"], "pdf_page": j["pdf_page"] if j else r["page"], "site": r["site"], "country": r["country"], "in_indonesia": r["indonesia"],
               "archaeological_context": {"1": "yes", "0": "no"}[r["archaeological"]], "location_as_stated": r["admin_location"], "method": r["method"], "lab_code": r["lab_code"],
               **{x: r[x] for x in ("age_value", "age_error", "age_unit", "range_start", "range_start_unit", "range_end", "range_end_unit", "calibrated_range_as_stated", "material")},
               "sample_context": r["context"], "own_or_cited": r["own_or_cited"], "cited_from": r["cited_from"], "model": {"1": "DeepSeek", "2": "GLM"}[r["llm_pass"]],
               "text_match": {"verbatim": "verbatim", "letters_digits": "letters and digits"}[r["quote_match"]], "pre400_rule": {"no_error": "no error printed"}.get(r["pre400"], r["pre400"]),
               "same_date_key": k, "date_id": id2date.get(i) or (key2date.get(k, "") if r["candidate"] == "1" else ""),
               "page_check": (j["verdict"] if "verdict" in j else j["j_verdict"]) if j else "not checked", "wrong_fields": j["j_wrong_fields"] if j else "",
               "page_reading": reading(j).split(": ", 1)[1] if j else "", "not_in_register_because": excl.get(i, "")})
write("radiometric_records.csv", T2)

frame, log, txt = rd("../E225_gray_literature_mining/results/frame_oai_20261015.csv"), {}, {r["file"]: r for r in rd("results/text_log.csv")}
for r in rd("results/download_log.csv"):
    log[r["frame_row"]] = r
r60, r60s = ({x["file"] for x in rd(f"results/{f}.csv")} for f in ("recall_sample_docs", "recall_sample_strong"))
nrec, nreg = collections.Counter(r["article"] for r in T2), collections.Counter(a for r in T1 for a in r["articles"].split("; "))
JN = {"berkalaarkeologi": "Berkala Arkeologi", "amerta": "Amerta", "nw": "Naditira Widya", "kalpataru": "Kalpataru", "purbawidya": "Purbawidya"}
T3 = []
for n, a in enumerate(frame):
    d = log[str(n)]
    doc, src = f"{d['journal']}_{d['article_id']}", a["source"].split(" | ")
    y = re.search(r"\((\d{4})\)", src[0])
    state = "read" if d["file"] and txt[d["file"]]["readable"] == "1" else "PDF without usable text" if d["file"] else "no PDF available"
    T3.append({"article": doc, "journal": JN[d["journal"]], "authors": a["creators"], "title": a["title"], "issue": src[0], "year": y[1] if y else "", "url": a["article_url"],
               "status": state, "completeness_sample": int(d["file"] in r60 | r60s), "n_records": nrec[doc], "n_pre400_dates": nreg[doc]})
write("articles.csv", T3)

L, strata = {r["id"]: r for r in rd("results/recall_listed.csv")}, {Path(r["file"]).stem: r["strong"] for r in rd("results/recall_strata.csv")}
r60d = {Path(f).stem for f in r60}
soft = next(l for l in (HERE / "recall_controller_check.txt").read_text(encoding="utf-8").splitlines() if l.startswith("soft:")).split()[1:]
EXTRA = {"R106": "Extracted, but the quotation failed the automatic text match; accepted after the page check and present in register_pre400.csv."}
T4 = [{"id": a["id"], "article": L[a["id"]]["doc"], "pdf_page": L[a["id"]]["page"], "site": L[a["id"]]["site"], "method": L[a["id"]]["method"], "lab_code": L[a["id"]]["lab_code"],
       "age": L[a["id"]]["age"], "error": L[a["id"]]["error"], "unit": L[a["id"]]["unit"], "range_as_printed": L[a["id"]]["range_as_printed"],
       "stratum": "strong" if strata[L[a["id"]]["doc"]] == "1" else "weak", "in_random_60": int(L[a["id"]]["doc"] in r60d), "age_rests_on_several_methods": int(a["id"] in soft),
       "found_by_extraction": int(a["found"] == "yes"), "comment": EXTRA.get(a["id"], "")} for a in rd("results/recall_audit.csv")]
write("completeness_check.csv", T4)

# checks: a release that fails one of these is not written about
docs = {r["article"] for r in T3}
assert len(docs) == len(T3) == 1676 and {r["article"] for r in T2} <= docs and {r["article"] for r in T4} <= docs
assert len({r["date_id"] for r in T1}) == len(T1) == 169 and all(a in docs for r in T1 for a in r["articles"].split("; "))
assert not any("coord" in c or "quote" in c for t in (T1, T2, T3, T4) for c in t[0])
assert not any(re.search(r"\d+\s*°|\b\d{1,3}[.,]\d{4,}\b", " ".join(map(str, r.values()))) for t in (T1, T4) for r in t)
assert not any(re.search(r"\d\s*°\s*\d", str(v)) for r in T2 for v in r.values()), "coordinates in a free-text field"
assert sum(r["found_by_extraction"] for r in T4) == 133 and len(T4) == 148
have = {sig(r) for r in recs}  # by content: two sampled records can be identical (P027 and P028 are)
assert all(sig(p) in have for p in P)
C = collections.Counter
code_ok = lambda c: bool(re.search(r"\d{3,}", re.sub(r"P3G\s*(19|20)\d\d\b", "", c)))
S = {"dates": len(T1), "context": C(r["context"] for r in T1), "sites_human": len({r["site"] for r in T1 if r["context"] == "human"}), "own": sum(r["measured_by_article_team"] == "1" for r in T1),
     "lab_text": sum(bool(r["lab_code_as_printed"]) for r in T1), "lab_code_of_sample": sum(code_ok(r["lab_code_as_printed"]) for r in T1), "human_in_compilations": sum(bool(r["in_compilations"]) for r in T1 if r["context"] == "human"),
     "records": len(T2), "records_indonesia": sum(r["in_indonesia"] == "yes" for r in T2), "indonesia_archaeological": sum(r["in_indonesia"] == "yes" and r["archaeological_context"] == "yes" for r in T2),
     "distinct_keys_indonesia_archaeological": len({r["same_date_key"] for r in T2 if r["in_indonesia"] == "yes" and r["archaeological_context"] == "yes"}), "articles_with_records": len({r["article"] for r in T2}),
     "page_check": C(r["page_check"] for r in T2), "records_linked_to_date": sum(bool(r["date_id"]) for r in T2), "page_checked_not_in_table2": len(set(J) - used),
     "pages_missing": sum(not r["pdf_page"] for r in T2), "status": C(r["status"] for r in T3), "status_by_journal": {j: C(r["status"] for r in T3 if r["journal"] == j) for j in JN.values()},
     "journal_of_dates": C(a.split("_")[0] for r in T1 for a in r["articles"].split("; "))}
print(json.dumps(S, indent=1, ensure_ascii=False))
