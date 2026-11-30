"""E238 step 1: match charter village names to modern desa/kelurahan names with the fixed rules of DESIGN §3.

usage: python -X utf8 02_match.py
in:    ../../E226_t7_detection_calibration/results/t7_village_frame.csv (266 names; 170 primary)
       data/processed/gazetteer/desa_kedu_mataram_buffer_2025.csv (own region = zone frame), results/controls_K1/K2.csv
out:   results/matches.csv   one row per name x tier x region x matched desa
       results/decoys.csv    per name: syllables, decoys drawn, mean T1|T2 decoy matches in the own region (O2)
Rules (DESIGN §3), applied as written. Implementation notes, none of which tunes a rule to a case:
  - rule 1 "diacritics removed" also covers ə -> e and ṇ -> n, which the list does not name; aspirates of the charter
    spelling (bh, dh) are left as they are, since rule 6 applies dh -> d, th -> t to modern names only.
  - a name with several spellings in the frame matches if any spelling matches.
  - T3 compares keys after the T2 rules, with e -> i and o -> u, at edit distance <= 1, for charter keys >= 6 letters.
  - decoys: the charter key is cut into syllables (C*V C* with the last consonants of a medial cluster opening the next
    syllable); the syllables are shuffled 100 times (seed 20261130); each decoy is matched at T1|T2 in the own region.
"""
import csv, json, random, re, sys, unicodedata
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
FRAME = ROOT / "experiments/E226_t7_detection_calibration/results/t7_village_frame.csv"
OWN = ROOT / "data/processed/gazetteer/desa_kedu_mataram_buffer_2025.csv"
RES = HERE / "results"
SEED, N_DECOY = 20261130, 100
QUALIFIERS = {"lor", "kidul", "wetan", "kulon", "tengah", "gede", "cilik", "besar", "kecil",
              "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}
DIAC = [("r̥", "re"), ("ṁ", "ng"), ("ṅ", "ng"), ("ñ", "ny"), ("ā", "a"), ("ī", "i"), ("ū", "u"), ("ś", "s"),
        ("ṣ", "s"), ("ṭ", "t"), ("ḍ", "d"), ("ḥ", ""), ("ə", "e"), ("ṇ", "n")]
VOW = "aeiou"


def base(s):
    """Rules 1-3 and 5, common to both sides: lower case, diacritics, v -> w, b ~ w, no spaces/hyphens, final o ~ a."""
    s = s.lower()
    for a, b in DIAC:
        s = s.replace(a, b)
    s = "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))
    s = s.replace("v", "w")
    return s


def finish(s):
    s = re.sub(r"[^a-z]", "", s).replace("b", "w")   # b and w one class
    if s.endswith("o"):
        s = s[:-1] + "a"                              # rule 5
    return s


def key_charter(s):
    s = re.sub(r"[\s\-]", "", base(s))
    if s.startswith("h"):                             # rule 4, charter side
        s = s[1:]
    return finish(s)


def modern_words(s):
    s = base(s).replace("dh", "d").replace("th", "t")  # rule 6
    return [w for w in re.split(r"[\s\-]+", s) if w]


def key_modern_words(words):
    s = "".join(words)
    if re.match(r"ng[aeiou]", s):                     # rule 4, modern side
        s = s[2:]
    return finish(s)


def keys_modern(name):
    """T1 key and the set of T2 keys of a modern desa name."""
    words = modern_words(name)
    t1 = key_modern_words(words)
    core = [w for w in words if w not in QUALIFIERS] or words
    k = key_modern_words(core)
    t2 = {t1, k}
    for x in list(t2):
        if x.endswith("an") and len(x) > 4:
            t2.add(x[:-2])
        if (x.startswith("ka") or x.startswith("pa")) and x.endswith("an") and len(x) > 6:
            t2.add(x[2:-2])
    return t1, t2


def t3norm(s):
    return s.replace("e", "i").replace("o", "u")


def lev_le1(a, b):
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, t = (a, b) if len(a) < len(b) else (b, a)
    return any(t[:i] + t[i + 1:] == s for i in range(len(t)))


def syllables(k):
    """C*V(C*) syllables; in a medial consonant cluster the last consonant (or ng/ny) opens the next syllable."""
    parts = re.findall(r"[^aeiou]*[aeiou]+", k)
    tail = k[len("".join(parts)):]
    if not parts:
        return [k]
    res = []
    for i, p in enumerate(parts):
        m = re.match(r"([^aeiou]*)([aeiou]+)", p)
        onset, vow = m.group(1), m.group(2)
        if i > 0 and len(onset) > 1:
            keep = 2 if onset[-2:] in ("ng", "ny") else 1
            res[-1] += onset[:-keep]
            onset = onset[-keep:]
        res.append(onset + vow)
    res[-1] += tail
    return res


def load_gaz():
    own = [r for r in csv.DictReader(OWN.open(encoding="utf-8")) if r["zone"] == "frame"]
    regions = {"own": own}
    for k in ("K1", "K2"):
        regions[k] = list(csv.DictReader((RES / f"controls_{k}.csv").open(encoding="utf-8")))
    idx = {}
    for reg, rows in regions.items():
        lst = []
        for r in rows:
            t1, t2 = keys_modern(r["desa"])
            lst.append({"kode": r["kode"], "desa": r["desa"], "kecamatan": r["kecamatan"], "kabupaten": r["kabupaten"],
                        "t1": t1, "t2": t2, "t3": {t3norm(x) for x in t2}})
        idx[reg] = lst
    return idx


def match(ckey, entries):
    """Matches of one charter key against one region: list of (tier, entry); each desa at its best tier."""
    out = []
    c3 = t3norm(ckey)
    for e in entries:
        if ckey == e["t1"]:
            out.append(("T1", e))
        elif ckey in e["t2"]:
            out.append(("T2", e))
        elif len(ckey) >= 6 and any(lev_le1(c3, x) for x in e["t3"]):
            out.append(("T3", e))
    return out


def main():
    idx = load_gaz()
    names = list(csv.DictReader(FRAME.open(encoding="utf-8")))
    rows, decoy_rows = [], []
    rng = random.Random(SEED)
    for n in names:
        spellings = [s.strip() for s in n["spellings"].split(";") if s.strip()] or [n["name"]]
        ckeys = sorted({key_charter(s) for s in spellings})
        for reg, entries in idx.items():
            best = {}
            for ck in ckeys:
                for tier, e in match(ck, entries):
                    if e["kode"] not in best or tier < best[e["kode"]][0]:
                        best[e["kode"]] = (tier, e, ck)
            for kode, (tier, e, ck) in sorted(best.items()):
                rows.append({"key": n["key"], "name": n["name"], "primary": n["primary"], "charter_key": ck,
                             "region": reg, "tier": tier, "kode": kode, "desa": e["desa"], "kecamatan": e["kecamatan"],
                             "kabupaten": e["kabupaten"]})
        # O2 decoys (own region only), from the first charter key
        ck = ckeys[0]
        syl = syllables(ck)
        hits = []
        for _ in range(N_DECOY):
            s = syl[:]
            rng.shuffle(s)
            d = "".join(s)
            hits.append(sum(1 for e in idx["own"] if d == e["t1"] or d in e["t2"]))
        decoy_rows.append({"key": n["key"], "primary": n["primary"], "charter_key": ck, "syllables": "-".join(syl),
                           "n_syllables": len(syl), "mean_decoy_matches_T12_own": sum(hits) / N_DECOY,
                           "share_decoys_with_match": sum(1 for h in hits if h) / N_DECOY})
    for name, data in (("matches.csv", rows), ("decoys.csv", decoy_rows)):
        with (RES / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(len(names), "names;", len(rows), "match rows;", "regions", {r: sum(1 for x in rows if x["region"] == r) for r in idx})


if __name__ == "__main__":
    main()
