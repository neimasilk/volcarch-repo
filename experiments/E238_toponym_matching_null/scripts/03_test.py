"""E238 step 2: outcomes O1-O4 and the decision rule (DESIGN §4-§5).

usage: python -X utf8 03_test.py
in:    results/matches.csv, results/decoys.csv, ../../E226_t7_detection_calibration/frame/identifications_I1.csv
out:   results/candidates_G.csv, results/o4_identifications.csv, results/summary.json
Test (DESIGN §5): on T1|T2, per primary name, "matches in own region" vs "matches in control"; discordant pairs
(own only vs control only) get a one-sided exact sign test, against K1 and against K2 separately.
"""
import csv, json, math, random, re, sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
RES = HERE / "results"
IDS = ROOT / "experiments/E226_t7_detection_calibration/frame/identifications_I1.csv"
FRAME = ROOT / "experiments/E226_t7_detection_calibration/results/t7_village_frame.csv"
SEED, NBOOT = 20261130, 10000


def sign_test_one_sided(k, n):
    """P(X >= k) for X ~ Bin(n, 0.5)."""
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


names = [r for r in csv.DictReader(FRAME.open(encoding="utf-8"))]
primary = [r["key"] for r in names if r["primary"] == "True"]
other = [r["key"] for r in names if r["primary"] != "True"]
m = list(csv.DictReader((RES / "matches.csv").open(encoding="utf-8")))
hits = defaultdict(lambda: defaultdict(list))   # hits[key][(region, tier)] -> desa rows
for r in m:
    hits[r["key"]][(r["region"], r["tier"])].append(r)

LEVELS = {"T1": {"T1"}, "T1+T2": {"T1", "T2"}, "T1+T2+T3": {"T1", "T2", "T3"}}


def has(key, region, tiers):
    return any(hits[key][(region, t)] for t in tiers)


def n_match(key, region, tiers):
    return sum(len(hits[key][(region, t)]) for t in tiers)


rng = random.Random(SEED)
o1 = {}
for lvl, tiers in LEVELS.items():
    o1[lvl] = {}
    for reg in ("own", "K1", "K2"):
        flags = [int(has(k, reg, tiers)) for k in primary]
        boots = sorted(sum(flags[rng.randrange(len(flags))] for _ in flags) / len(flags) for _ in range(NBOOT))
        o1[lvl][reg] = {"names_with_match": sum(flags), "share": round(sum(flags) / len(flags), 4),
                        "ci95": [round(boots[int(0.025 * NBOOT)], 4), round(boots[int(0.975 * NBOOT) - 1], 4)],
                        "total_desa_matches": sum(n_match(k, reg, tiers) for k in primary)}

tests = {}
t12 = LEVELS["T1+T2"]
for ctl in ("K1", "K2"):
    own_only = sum(1 for k in primary if has(k, "own", t12) and not has(k, ctl, t12))
    ctl_only = sum(1 for k in primary if has(k, ctl, t12) and not has(k, "own", t12))
    both = sum(1 for k in primary if has(k, ctl, t12) and has(k, "own", t12))
    tests[ctl] = {"own_only": own_only, "control_only": ctl_only, "both": both,
                  "neither": len(primary) - own_only - ctl_only - both,
                  "p_one_sided": sign_test_one_sided(own_only, own_only + ctl_only)}

decoys = {r["key"]: r for r in csv.DictReader((RES / "decoys.csv").open(encoding="utf-8"))}
o2 = {"mean_decoy_matches_T12_own_per_name": round(sum(float(decoys[k]["mean_decoy_matches_T12_own"]) for k in primary) / len(primary), 4),
      "mean_actual_matches_T12_own_per_name": round(sum(n_match(k, "own", t12) for k in primary) / len(primary), 4),
      "mean_share_decoys_with_match": round(sum(float(decoys[k]["share_decoys_with_match"]) for k in primary) / len(primary), 4),
      "share_names_with_actual_match": o1["T1+T2"]["own"]["share"]}

G = []
for k in primary:
    own_rows = [r for t in ("T1", "T2") for r in hits[k][("own", t)]]
    ck = (own_rows[0]["charter_key"] if own_rows else "")
    if len(own_rows) == 1 and not has(k, "K1", t12) and not has(k, "K2", t12) and len(ck) >= 5:
        r = own_rows[0]
        G.append({"key": k, "name": r["name"], "charter_key": ck, "tier": r["tier"], "kode": r["kode"], "desa": r["desa"],
                  "kecamatan": r["kecamatan"], "kabupaten": r["kabupaten"],
                  "mean_decoy_matches_own": decoys[k]["mean_decoy_matches_T12_own"]})

# O4: published identifications, a check only (never used to set a rule)
ids = list(csv.DictReader(IDS.open(encoding="utf-8")))
o4_rows = []
for key in sorted({r["key"] for r in ids}):
    lit = [r for r in ids if r["key"] == key]
    own_rows = [r for t in ("T1", "T2", "T3") for r in hits[key][("own", t)]]
    lit_text = " | ".join(f"{r['modern_place']} / {r['desa']} / {r['kabupaten']}" for r in lit)
    agree = [r for r in own_rows if re.search(r"\b" + re.escape(r["desa"].lower()) + r"\b", lit_text.lower())]
    o4_rows.append({"key": key, "primary": key in primary, "in_G": any(g["key"] == key for g in G),
                    "own_matches": "; ".join(f"{r['tier']} {r['desa']} ({r['kecamatan']}, {r['kabupaten']})" for r in own_rows),
                    "literature": lit_text[:400], "candidate_equals_literature": int(bool(agree))})

p1, p2 = tests["K1"]["p_one_sided"], tests["K2"]["p_one_sided"]
own_more = all(tests[c]["own_only"] > tests[c]["control_only"] for c in ("K1", "K2"))
if p1 <= 0.01 and p2 <= 0.01 and len(G) >= 30:
    verdict = "SUCCESS"
elif p1 <= 0.01 and p2 <= 0.01:
    verdict = "PARTIAL"
else:
    verdict = "NEGATIVE"

other_T12 = sum(1 for k in other if has(k, "own", t12))
summary = {"n_primary": len(primary), "n_other": len(other), "O1": o1, "sign_tests_T1T2": tests, "O2": o2,
           "O3_G_size": len(G), "O4_identified_keys": len(o4_rows),
           "O4_candidate_equals_literature": sum(r["candidate_equals_literature"] for r in o4_rows),
           "other_96_names_with_T12_own_match": other_T12, "verdict": verdict,
           "note": "Desa level only (step 0: hamlet sources not comparable). Deviation Dev-1 in README."}
for name, data in (("candidates_G.csv", G), ("o4_identifications.csv", o4_rows)):
    with (RES / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]) if data else ["empty"])
        w.writeheader()
        w.writerows(data)
(RES / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
