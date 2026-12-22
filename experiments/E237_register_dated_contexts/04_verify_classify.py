"""E237 step 4: quote guard, the fixed rules of DESIGN §3, de-duplication; writes the candidate lists for the hand check.

usage: python -X utf8 04_verify_classify.py [--passes 1|2|12] [--out DIR]
       A4: pass 1 = DeepSeek (results/llm_raw), pass 2 = GLM (results/llm_raw_glm); the register uses 12 (the default)
in:    results/llm_raw/*.json (not *.truncated), data/raw/e225_corpus/text_e237/*.json, results/text_log.csv
out:   results/e237_records.csv        every extracted record with its flags and the reason for its class
       results/candidates_pre400.csv   distinct radiometric dates, Indonesian (or country unclear), young end before
                                       400 CE: the list that gets a 100 % hand check against the PDF page (DESIGN §3)
       results/near_duplicate_codes.csv lab codes one edit apart, to be read by hand
       results/e237_summary_auto.json  counts before the hand check (not results: the hand check decides)
Rules, fixed in DESIGN §3 before any extraction:
  register = radiometric only (C14 / AMS / TL / OSL / U-series); Saka and Hijri years never enter.
  pre-400  = the authors' stated calibrated range ends before 400 CE; or, with no such range, an uncalibrated age with
             age - 2*error >= 1750 BP (cal BP point age: age - 2*error > 1550). No error and no stated range: not
             counted, listed apart. Near the threshold (1450-1750 BP; 1350-1550 cal BP): "near", not counted.
  guard    = the quote occurs verbatim in the document text and the age (or, with no age, the range end) is in the quote.
             Amendment A3 (README, 2026-12-22): "verbatim" is compared on letters and digits, because PDF text layers and OCR
             lose spaces and the ± sign; column quote_match says which comparison passed (verbatim / letters_digits / no).
             Pre-400 candidates whose quote fails even that go to candidates_unmatched.csv: the hand check looks at the PDF
             page, and they enter the register only if the date is printed there.
  de-dup   = lab code upper-cased without spaces, hyphens and dots; without a lab code: site + age + error.
"""
import csv, json, re, sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TXT_DIR = REPO / "data/raw/e225_corpus/text_e237"
PASSES = sys.argv[sys.argv.index("--passes") + 1] if "--passes" in sys.argv else "12"
RAWS = [(p, HERE / "results" / d) for p, d in (("1", "llm_raw"), ("2", "llm_raw_glm")) if p in PASSES]
RADIOMETRIC = re.compile(r"c\s*-?\s*14|14\s*c|radio|karbon|carbon|\bams\b|\btl\b|thermo|termo|osl|lumin|u-?series|uranium|u-th|th/u", re.I)
OTHER_LAB = re.compile(r"\besr\b|ar\s*-?\s*/?\s*ar|k\s*-?\s*/?\s*ar|fission|paleomag|amino", re.I)
INDONESIA = re.compile(r"indonesia", re.I)
UNITS_BP = {"bp", "cal bp", "years ago"}


def ws(s):
    s = (s or "").replace("­", "").replace("-\n", "").replace("‑", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def an(s):
    return re.sub(r"[\W_]+", "", (s or "").replace("­", "")).lower()


def num(x, unit=""):
    """A number as the authors meant it. Indonesian texts write 6.065 for 6065; a radiocarbon or calendar age never has
    three decimals, so a value below 1000 with exactly three decimals is read as thousands unless the unit is ka/kya."""
    if x is None or x == "":
        return None
    u = (unit or "").lower()
    if isinstance(x, (int, float)):
        v = float(x)
        if u not in ("ka", "kya") and not v.is_integer() and v < 1000 and re.fullmatch(r"\d+\.\d{3}", repr(v)):
            return v * 1000
        return v
    s = str(x).strip().replace(" ", "")
    m = re.match(r"-?\d[\d.,]*", s)
    if not m:
        return None
    s = m.group(0)
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", s) and u not in ("ka", "kya"):
        s = re.sub(r"[.,]", "", s)
    s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def digits_in(value, raw, quote):
    """The number appears in the quote, in any of the ways it may be printed (6065, 6.065, 6,065)."""
    if value is None:
        return False
    q = re.sub(r"[.,\s]", "", quote)
    cands = {str(int(value)) if float(value).is_integer() else str(value).replace(".", "")}
    if raw is not None:
        cands.add(re.sub(r"[.,\s]", "", str(raw)))
    return any(c and c in q for c in cands)


def to_ce(v, unit):
    """One endpoint in CE (BCE negative); BP-type units are counted from 1950."""
    u = (unit or "").lower().strip()
    if v is None:
        return None
    if u in ("bc", "sm", "bce"):
        return -v
    if u in ("ad", "m", "ce"):
        return v
    if u in ("cal bp", "bp", "years ago"):
        return 1950 - v
    if u in ("ka", "kya"):
        return 1950 - v * 1000
    return None


def norm_code(c):
    c = re.sub(r"[\s\-.–—_/]", "", str(c or "")).upper()
    return c if re.search(r"\d", c) and re.search(r"[A-Z]", c) else ""


def classify(rec):
    """Returns (radiometric, pre400, why, young_end_ce, interval_ce)."""
    method = str(rec.get("method") or "")
    era = str(rec.get("era") or "").lower()
    unit = str(rec.get("age_unit") or "").strip().lower()
    age, err = num(rec.get("age_value"), unit), num(rec.get("age_error"), unit)
    su, eu = str(rec.get("range_start_unit") or "").lower(), str(rec.get("range_end_unit") or "").lower()
    rs, re_ = num(rec.get("range_start"), su), num(rec.get("range_end"), eu)
    if era in ("saka", "hijriah", "hijri"):
        return "no", "no", f"calendar era {era}: not radiometric", None, None
    if OTHER_LAB.search(method) and not RADIOMETRIC.search(method):
        return "no", "no", f"method {method}: outside the five register methods", None, None
    radiometric = bool(RADIOMETRIC.search(method)) or bool(norm_code(rec.get("lab_code")))
    if not radiometric:
        return "no", "no", f"method {method or '?'} not radiometric", None, None
    ends = [to_ce(rs, su), to_ce(re_, eu)]
    calibrated_range = None not in ends and su not in ("bp", "years ago") and eu not in ("bp", "years ago")
    if calibrated_range:
        young = max(ends)
        return "yes", ("yes" if young < 400 else "no"), f"stated calibrated range, young end {young:.0f} CE", young, sorted(ends)
    if age is not None and err is not None and unit in ("bp", "ka", "kya", "years ago"):
        scale = 1000 if unit in ("ka", "kya") else 1
        y = (age - 2 * err) * scale
        pre = "yes" if y >= 1750 else ("near" if y >= 1450 else "no")
        return "yes", pre, f"uncalibrated {age:g}±{err:g} {unit}; age-2err = {y:.0f} BP", 1950 - y, [1950 - (age + 2 * err) * scale, 1950 - y]
    if age is not None and err is not None and unit == "cal bp":
        y = age - 2 * err
        pre = "yes" if y > 1550 else ("near" if y > 1350 else "no")
        return "yes", pre, f"{age:g}±{err:g} cal BP; age-2err = {y:.0f}", 1950 - y, [1950 - (age + 2 * err), 1950 - y]
    if age is not None and err is not None and unit in ("bc", "sm", "ad", "m"):
        ce = to_ce(age, unit)
        young = ce + 2 * err
        return "yes", ("yes" if young < 400 else "no"), f"calendar-scale {age:g}±{err:g} {unit}; young end {young:.0f} CE", young, [ce - 2 * err, young]
    return "yes", "no_error", "radiometric without error and without a stated calibrated range: listed apart", None, None


def main():
    readable = {Path(r["file"]).stem for r in csv.DictReader((HERE / "results" / "text_log.csv").open(encoding="utf-8")) if r["readable"] == "1"}
    texts, texts_an = {}, {}
    rows, unparsed = [], []
    for llm_pass, raw in [(p, x) for p, d in RAWS for x in sorted(d.glob("*.json"))]:
        stem, chunk = raw.stem.split("__")
        try:
            data = json.loads(raw.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            unparsed.append(raw.name)
            continue
        if "error" in data:
            unparsed.append(raw.name)
            continue
        if stem not in texts:
            texts[stem] = ws(" ".join(json.loads((TXT_DIR / (stem + ".json")).read_text(encoding="utf-8"))["pages"]))
            texts_an[stem] = an(texts[stem])
        text = texts[stem]
        for rec in data.get("dates", []) or []:
            quote = ws(rec.get("quote"))
            unit = str(rec.get("age_unit") or "")
            age = num(rec.get("age_value"), unit)
            strict = bool(quote) and quote in text
            in_text = strict or (len(an(quote)) >= 12 and an(quote) in texts_an[stem])
            if age is not None:
                num_ok = digits_in(age, rec.get("age_value"), quote)
            else:
                ru = str(rec.get("range_end_unit") or "")
                num_ok = digits_in(num(rec.get("range_end"), ru), rec.get("range_end"), quote)
            # A range counts only if the authors printed it: its young-end number is in the quote, or the range string
            # the model copied is found in the text. Otherwise it may be the model's own calibration (E225's loophole).
            ru_e = str(rec.get("range_end_unit") or "")
            stated = ws(rec.get("calibrated_range_as_stated"))
            rng_ok = digits_in(num(rec.get("range_end"), ru_e), rec.get("range_end"), quote) or (bool(stated) and stated in text)
            rec_c = dict(rec) if rng_ok else {**rec, "range_start": None, "range_end": None}
            radiometric, pre, why, young, interval = classify(rec_c)
            if not rng_ok and rec.get("range_end") is not None:
                why += "; range not found in quote or text, ignored"
            country = str(rec.get("country") or "")
            indo = "yes" if INDONESIA.search(country) else ("unclear" if not country.strip() or country.lower() in ("null", "unknown") else "no")
            arch = rec.get("context_is_archaeological") in (True, "true", "True")
            window = "" if interval is None else ("yes" if interval[1] >= -800 and interval[0] <= 600 else "no")
            rows.append({
                "doc": stem, "chunk": chunk, "llm_pass": llm_pass, "site": rec.get("site"), "country": country, "indonesia": indo,
                "admin_location": rec.get("admin_location"), "coordinates_as_stated": rec.get("coordinates_as_stated"),
                "method": rec.get("method"), "lab_code": rec.get("lab_code"), "lab_code_norm": norm_code(rec.get("lab_code")),
                "age_value": rec.get("age_value"), "age_error": rec.get("age_error"), "age_unit": rec.get("age_unit"),
                "era": rec.get("era"), "range_start": rec.get("range_start"), "range_start_unit": rec.get("range_start_unit"),
                "range_end": rec.get("range_end"), "range_end_unit": rec.get("range_end_unit"),
                "calibrated_range_as_stated": rec.get("calibrated_range_as_stated"), "material": rec.get("material"),
                "context": rec.get("context"), "archaeological": int(arch), "own_or_cited": rec.get("own_or_cited"),
                "cited_from": rec.get("cited_from"), "page": rec.get("page"), "quote": (rec.get("quote") or "")[:300],
                "quote_match": "verbatim" if strict else ("letters_digits" if in_text else "no"),
                "quote_in_text": int(in_text), "number_in_quote": int(num_ok), "verified": int(in_text and num_ok),
                "radiometric": radiometric, "pre400": pre, "reason": why,
                "young_end_ce": None if young is None else round(young), "in_window_800bce_600ce": window,
                "candidate": int(in_text and num_ok and arch and radiometric == "yes" and pre == "yes" and indo != "no"),
            })

    # De-duplication keys: lab code when printed, else site + age + error. Same-document repeats (abstract and results)
    # and the same date cited by several articles both collapse here; the hand check reads every survivor.
    def key(r):
        if r["lab_code_norm"]:
            return ("code", r["lab_code_norm"])
        site = re.sub(r"[^a-z0-9]", "", str(r["site"] or "").lower())
        return ("site", site, str(num(r["age_value"], r["age_unit"])), str(num(r["age_error"], r["age_unit"])),
                str(r["range_start"]), str(r["range_end"]))

    groups = defaultdict(list)
    for r in rows:
        if r["candidate"]:
            groups[key(r)].append(r)
    cand = []
    for k, rs in groups.items():
        own = [r for r in rs if str(r["own_or_cited"]).lower() == "own"]
        first = (own or rs)[0]
        cand.append({**first, "dedup_key": "|".join(k), "n_mentions": len(rs), "docs": " ".join(sorted({r["doc"] for r in rs})),
                     "any_own": int(bool(own)), "passes": "".join(sorted({r["llm_pass"] for r in rs}))})
    cand.sort(key=lambda r: (str(r["site"]).lower(), str(r["lab_code_norm"])))

    def lev1(a, b):  # edit distance exactly 1 (one substitution, insertion or deletion)
        if a == b or abs(len(a) - len(b)) > 1:
            return False
        if len(a) == len(b):
            return sum(x != y for x, y in zip(a, b)) == 1
        s, t = (a, b) if len(a) < len(b) else (b, a)
        return any(t[:i] + t[i + 1:] == s for i in range(len(t)))

    # Codes of one batch are consecutive (TKa-15813, TKa-15814) and differ by one digit legitimately, so each pair carries
    # its sites and ages: the hand reading (DESIGN §3) looks first at pairs with the same age or an inserted digit.
    by_code = defaultdict(list)
    for r in rows:
        if r["lab_code_norm"] and r["radiometric"] == "yes":
            by_code[r["lab_code_norm"]].append(r)
    codes = sorted(by_code)

    def info(c):
        rs = by_code[c]
        return "; ".join(sorted({f"{r['site']} {r['age_value']}±{r['age_error']} {r['age_unit']}" for r in rs}))[:200]

    def ages(c):
        return {str(num(r["age_value"], r["age_unit"])) for r in by_code[c]} - {"None"}

    near = [{"code_a": a, "code_b": b, "inserted_digit": int(len(a) != len(b)), "same_age": int(bool(ages(a) & ages(b))),
             "a": info(a), "b": info(b)}
            for i, a in enumerate(codes) for b in codes[i + 1:] if lev1(a, b)]
    near.sort(key=lambda x: (-x["same_age"], -x["inserted_digit"], x["code_a"]))

    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else HERE / "results"
    out.mkdir(parents=True, exist_ok=True)
    unmatched = [r for r in rows if not r["verified"] and r["radiometric"] == "yes" and r["pre400"] == "yes"
                 and r["archaeological"] and r["indonesia"] != "no"]
    for name, data in (("e237_records.csv", rows), ("candidates_pre400.csv", cand), ("near_duplicate_codes.csv", near),
                       ("candidates_unmatched.csv", unmatched)):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]) if data else ["empty"])
            w.writeheader()
            w.writerows(data)
    radio = [r for r in rows if r["verified"] and r["radiometric"] == "yes"]
    summary = {
        "passes": PASSES, "documents_readable": len(readable), "documents_with_output": len(texts), "llm_files_unparsed": unparsed,
        "records_extracted": len(rows), "records_failing_guard": sum(1 for r in rows if not r["verified"]),
        "verified_radiometric": len(radio),
        "verified_radiometric_indonesia_or_unclear": sum(1 for r in radio if r["indonesia"] != "no"),
        "pre400_class_counts": {p: sum(1 for r in radio if r["pre400"] == p) for p in ("yes", "near", "no", "no_error")},
        "quote_match": {m: sum(1 for r in rows if r["quote_match"] == m) for m in ("verbatim", "letters_digits", "no")},
        "candidates_unmatched_for_hand_check": len(unmatched),
        "candidate_records": sum(r["candidate"] for r in rows), "candidate_distinct": len(cand),
        "candidate_distinct_with_own": sum(r["any_own"] for r in cand),
        "candidate_distinct_country_unclear": sum(1 for r in cand if r["indonesia"] == "unclear"),
        "near_duplicate_code_pairs": len(near),
        "note": "Automatic counts before the hand check; R1-R3 are reported only after it (DESIGN §3-§4).",
    }
    (out / "e237_summary_auto.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
