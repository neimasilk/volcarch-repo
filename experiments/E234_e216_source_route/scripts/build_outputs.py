#!/usr/bin/env python3
"""
E234 phases 4 and 6 - verdicts, inventory, domain-read dispositions (DESIGN.md sections 4-6, 8a).

The verdicts and dispositions below were assigned by the orchestrator, one row at a time, under the rules
of DESIGN section 5. This script only joins them to the guarded evidence and writes the tables, so that
every verdict can be audited against the quotes it rests on.

Usage: python -I build_outputs.py   (reads results/agents/*.csv, results/guard_report.csv, claims_register.csv)
"""
import csv
import math
import re
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
RES = EXP / "results"
AG = RES / "agents"
csv.field_size_limit(10 ** 9)

# id: (verdict, weak, reason, consequence)
V = {
 "I01": ("DISAGREES", "", "Of J1-J7 only J2 and J6 have an established dated section in 0-500 CE. The searches found about twenty Java records E216 does not list, most from the Indo-Pacific Pollen Database sheet: Situ Ciharus (a date of 1720 BP), three more West Java highland cores whose dates bracket the window, three further Dieng cores, the East Java ranu lakes, marine core GeoB10053-7, Ujung Genteng, the Borobudur palaeolake sediments.",
         "Core list restated from results/inventory.csv; re-run core sets."),
 "I02": ("AGREES", "", "No dated pollen or charcoal sequence covering 0-500 CE was found within 20 km of either E216 point, Borobudur, Prambanan or Kediri. Near miss: Borobudur palaeolake clays dated 31,430-1,700 BP with presence-only pollen from three undated samples.",
         "Kill switch not triggered. The Borobudur sediments are named as the first place to look."),
 "I03": ("DISAGREES", "", "J2 (nine AMS dates) and J6 cover the window. J1: sources conflict - the paper's abstract gives a basal date of 1340 BP, the database sheet lists ten dates with inversions (among them 1450, 1600 and 3700 BP). J3: dated section is the last few centuries. J4: published record ends 5,006 cal BP. J5: youngest date 3265 BP, the section above undated. J7: a faunal cave record, no pollen.",
         "Re-run on the records that cover the window, with and without J1; E216's 'YES for all seven' withdrawn."),
 "I04": ("DISAGREES", "", "J6 lies at 112.475 E, not 112.00; J2 at 192 m, not 0 m; J5 and J4 positions differ between sources; J1's coordinates are the gazetteer centre of the Dieng plateau; no coordinates found for J7.",
         "J6 position and J2 elevation corrected in the re-run; the others stated as uncertain."),
 "I05": ("DISAGREES", "", "Telaga Balekambang about 7 ha (radius-equivalent 0.15 km, not 1.0); Rawa Danau reserve 3,543 ha (3.4 km, not 5.0); Bandung basin about 60 x 40 km; Situ Bayongbong is called a swamp; Song Gupuh is a cave, 'alluvial' unsupported.",
         "Text only: lake radius enters no result in E216."),
 "I06": ("DISAGREES", "", "The point (-7.50, 110.00) is about 25.5 km from Borobudur and 61 km from Prambanan, at about 561 m, and coincides with the gazetteer coordinate given for Java as a whole.",
         "Sensitivity run with Borobudur and Prambanan as points."),
 "I07": ("DISAGREES", "", "The point (-7.80, 112.00) is Kediri city on the middle Brantas; the river's source is about 58 km east and Singosari about 74 km east.",
         "Label corrected; sensitivity run with Kediri."),
 "I08": ("DISAGREES", "", "INTERNAL: by E216's own coordinates J1 is 35.1 km from the Kedu point and J7 78.3 km, not 60; and J7 is not a pollen record.",
         "Statement withdrawn."),
 "S01": ("DISAGREES", "", "No source gives source-area radii by archive type. Published values for small basins are 0.5-0.9 km (subtropical) and 2 km or less (temperate simulation), against E216's 5-12 km; large basins stand for an area over 25 x 25 km. No radius exists for cave or marine archives. 'Sugita 2007 Fig. 3' could not be read.",
         "Grid takes the union; the attribution to Sugita 2007 is removed unless the figure is read."),
 "S02": ("DISAGREES", "", "INTERNAL and sources: the 1/100 share has no basis. In the LOVE/REVEALS framework pollen from beyond the source area reflects regional vegetation and can exceed half of the loading; E216's own corner table assumes uniform clearing instead.",
         "Allocation scenarios U, C2, C4, H in the re-run; H1 restated."),
 "S03": ("DISAGREES", "", "Background is constant between sites of similar size, not through time; it follows regional vegetation, and the Java Sea record shows regional forest opening from about 2950 cal BP.",
         "Stated as a limitation; no constant background claimed."),
 "S04": ("PARTLY", "", "Solo basin about 16,000 km2: agrees. The Brantas and the Solo are separate basins: the 35 % share disagrees. No source for the 0.3 marine dilution.",
         "J6 treated two ways in the re-run (E216's, and catchment-integrated as a post hoc scenario)."),
 "S05": ("AGREES", "", "The Teluk Banten record describes the Banten area over the last few centuries. INTERNAL: in the code J3 receives the 1/100 share, not zero.",
         "Text aligned with the code."),
 "M01": ("PARTLY", "", "No tropical compilation exists; relative productivity studies in the tropics are largely lacking. A savanna study gives a herb-to-tree ratio of about 2.0-4.1; tropical forest studies report tree taxa both above and below Poaceae.",
         "Grid 2.0-4.1; 'tropical range, Sugita 2007' removed; the direction of the uncertainty (lower ratio, weaker signal) stated."),
 "M02": ("NO SOURCE", "", "No published local weight. Nearest statement: background from beyond the source area can exceed 50-60 % of the loading (temperate).",
         "Stated as an assumption; grid 0.2-1.0."),
 "M03": ("DISAGREES", "", "The formula is a two-class mixing ratio without distance weighting or taxon-specific dispersal; REVEALS is a distance-weighted dispersal-deposition model.",
         "The model is not called REVEALS or REVEALS-type."),
 "M04": ("PARTLY", "", "Poaceae 0.1-4.2 % in closed tropical forest traps; herb shares depend on forest type.",
         "Text only (the parameter enters no result)."),
 "M05": ("NO SOURCE", "", "No productivity estimate for Oryza or Cerealia-type pollen in tropical or subtropical studies.",
         "Text only; the parameter is removed."),
 "D01": ("NO SOURCE", "", "No source states a percentage-point threshold for anthropogenic change in Southeast Asian records; the cited records describe clearance qualitatively.",
         "Stated as an assumption; grid 7.5-40 pp."),
 "D02": ("NO SOURCE", "", "No source gives +/-5-8 pp. Only an agent computation on the open J6 counts (SD 1.8-3.3 pp of a herb sum).",
         "Stated as an assumption."),
 "D03": ("PARTLY", "", "J6 counts are 200 per sample; J2 counted all grains; the J4 record varies from 3 to 9,260.",
         "Count-noise term stated as illustrative."),
 "D04": ("PARTLY", "", "No open raw counts for J1 (article closed; database lists a contact) or J2 (percentages in a figure). But the J2 article is open access, and J6 and J4 counts are open.",
         "H2(b) holds by its rule; its stated reason ('paywalled') is corrected."),
 "X01": ("DISAGREES", "", "Rice pollen cannot be readily told from other grass pollen (Maloney); cultivated plants are not recognisable in the regional pollen records (Gremmen 1987); size thresholds flag 'potential cereal' only.",
         "H3 target taxa change: large Poaceae as a weak indicator, rice phytoliths, charcoal."),
 "X02": ("DISAGREES", "", "Fire in the region tracks climate as well as people, and cultigen pollen appears very late even where clearance is documented (Dieng: clearance since about 1350 BP, cultigen pollen by the 1920s).",
         "The co-occurrence rule is not used as a human/climate separator."),
 "X03": ("PARTLY", "", "Trema and Macaranga are disturbance and regrowth taxa, but also follow natural disturbance.",
         "Kept as secondary taxa, not as human indicators."),
 "P01": ("PARTLY", "", "Clearance since about 1350 BP and a Plantago major zone during the religious centre's occupation: agree. By the abstract the core's base is 1340 BP, so it shows no state before clearance and no 'rise' (the database sheet lists older dates with inversions; the paper itself was not read). Plantago is treated as a non-native weed in the regional flora. The paper is in Palaeogeography, Palaeoclimatology, Palaeoecology 171, not as cited.",
         "Dieng is not a positive control of a detectable rise; citation corrected."),
 "P02": ("PARTLY", "", "Human disturbance intensified over the last about 200 years: agrees in substance ('AD 1770' is not in the paper). The paper also infers human disturbance at 3800-2300 BP while attributing the charcoal peak to a dry climate.",
         "'Only from AD 1770' reworded to what the paper says."),
 "P03": ("AGREES", "", "Four stages of disturbance over the last few centuries.", "None."),
 "P04": ("PARTLY", "", "The glacial grass-sedge signal is read as climatic: agrees. The abstracts say nothing about a late human signal.",
         "'Human signal only late' is not attributed to this paper."),
 "P05": ("NO SOURCE", "weak", "Stuijts's monograph could not be reached; only a compilation entry and citations.",
         "'No anthropogenic signal at any depth' is unverified and not cited."),
 "P06": ("AGREES", "", "Forest opening from about 2950 cal BP, hedged by the authors. The volume is 238, not 244.",
         "Citation corrected."),
 "P07": ("DISAGREES", "", "The cited article number belongs to a paper on Gua Mandung. The Neolithic date of about 2.6 ka is from Morwood et al. 2008, a faunal study.",
         "J7 leaves the core list; citation corrected."),
 "P08": ("AGREES", "", "Fire markers rise about 3,500 years ago in core GeoB10053-7; the authors note that the earliest secure Neolithic date in Java is far later.",
         "None."),
 "P09": ("PARTLY", "", "The review says clear clearance appears only late in the Holocene, with intensive impact about 1500 years ago. It cites five of the seven records, not Yulianto 2005 or van der Kaars & van den Bergh 2004.",
         "Cited for what it says."),
 "E01": ("DISAGREES", "", "One value for wet rice and swidden is not supported. Sawah per person in 19th-century Java is about 0.05-0.3 ha (indirect); swidden including fallow is 1.8-5 ha per person. E216's 1.84 ha lies an order of magnitude above the sawah figures.",
         "Mode A split into sawah and swidden in the re-run."),
 "E02": ("AGREES", "", "INTERNAL: the three numbers are read correctly (E196 lines 34, 99, 120), and Java's area lies between published values with and without Madura. But the land share comes from E196's carrying-capacity method and the population from its island-scaling method; combining them is E216's own step.",
         "The coupling is described as E216's construction."),
 "E03": ("NO SOURCE", "", "No source for a cultivated fraction of 0.01-0.05 in forest-garden systems.", "Stated as an assumption."),
 "K01": ("NO SOURCE", "", "The literature gives a minimum of two dates per millennium; nothing supports 'about 20' for 50-year resolution.", "Stated as a planning figure."),
 "K02": ("PARTLY", "", "Twenty AMS dates cost from about USD 5,800 to about GBP 7,800 or EUR 9,800 at published list prices; no source for the coring cost.", "Cost stated as dating cost plus an unsourced coring cost."),
 "K03": ("PARTLY", "", "Kedu: Borobudur palaeolake sediments begin about 9 km from the E216 point and are dated down to 1,700 BP; whether a lake existed in the first centuries CE is disputed. Brantas point: nothing found within 20 km.",
         "H3 names the Borobudur sediments and says that none is known near Kediri."),
 "K04": ("INTERNAL", "", "Re-run: the corner table reproduces with E216's coupling, and changes by an order of magnitude with the land per person (results/rerun_v1_corner_grid.csv).",
         "H4 restated with the new numbers."),
}

# domain-read dispositions: R = fixed by the re-run, D = claim downgraded or withdrawn,
# S = rejected with a source, O = open, to be stated in the manuscript
DISP = {
 "R": "A01 A03 A11 A12 A14 A15 A16 A21 A27 A39 A51 DRB-01 DRB-02 DRB-04 DRB-09 DRB-13 DRB-15 DRB-17 DRB-28 DRB-41 DRB-48",
 "D": "A02 A04 A05 A06 A08 A09 A13 A19 A20 A23 A24 A25 A26 A28 A31 A33 A40 A44 DRB-03 DRB-05 DRB-06 DRB-10 DRB-18 "
      "DRB-20 DRB-23 DRB-24 DRB-25 DRB-26 DRB-29 DRB-30 DRB-31 DRB-32 DRB-38 DRB-45 DRB-46 DRB-49",
 "S": "",
}
DISP_TEXT = {"R": "fixed by the re-run", "D": "claim downgraded or withdrawn", "S": "rejected with a source",
             "O": "open, to be stated in the manuscript"}
O_PATTERNS = {
 "O1": r"(\* ?100|/ ?100|1/100|one hundredth|line 275)",
 "O2": r"(per.?capita|per person|ha of cultivated|1\.84)",
 "O3": r"(never varied|not var|unswept|does not vary|left out of the sweep)",
 "O4": r"(Kediri|misplaced and mislabelled|Sumbing)",
 "O5": r"Plantago[^.]{0,80}(introduc|native|alien|weed status)",
 "O6": r"(Neither heartland drains to the Solo|Brantas[^.]{0,80}Solo|Solo[^.]{0,80}Brantas)",
 "O7": r"(not shown to be exhaustive|not a documented search)",
}

POINTS = {"E216 Kedu point": (-7.50, 110.00), "E216 Brantas point": (-7.80, 112.00),
          "Borobudur": (-7.608, 110.204), "Prambanan": (-7.752, 110.492), "Kediri": (-7.8111, 112.0047)}
JMAP = [("J1", r"balekambang"), ("J2", r"rawa danau"), ("J3", r"teluk banten|banten bay|anthropogenic landscape change"),
        ("J4", r"dpdr"), ("J5", r"bayongbong"),
        ("J6", r"java1609|solo river"), ("J7", r"gupuh")]


def hav(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    guard = {(g["agent"], int(g["row"])): g for g in read(RES / "guard_report.csv")}
    register = read(EXP / "claims_register.csv")

    # ---- evidence (long) and verdicts
    ev = []
    for agent in ("EX-1", "EX-2", "EX-3"):
        for i, r in enumerate(read(AG / f"{agent}.csv"), 1):
            g = guard.get((agent, i), {})
            ev.append({"claim_id": r["claim_id"].strip(), "agent": agent, "row": i,
                       "evidence_level": r["evidence_level"].strip(), "biome": r["biome"].strip(),
                       "guard": g.get("guard", ""), "finding": r["finding"], "value_or_range": r["value_or_range"],
                       "quote": r["quote"] if g.get("guard", "").startswith("PASS") else "",
                       "citation": r["citation"], "url": r["url"], "saved_text_file": g.get("file", ""),
                       "sha256": g.get("sha256", ""), "note": r["note"]})
    with open(RES / "claims_evidence.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ev[0].keys()))
        w.writeheader()
        w.writerows(ev)

    order = {"F": 0, "A": 1, "S": 2, "2": 3}
    rows = []
    for c in register:
        cid = c["id"]
        verdict, weak, reason, consequence = V[cid]
        mine = [e for e in ev if e["claim_id"] == cid and e["guard"].startswith("PASS") and e["evidence_level"] in order]
        if cid in ("I01", "I02", "I03", "I08", "K03") and not mine:
            lvl, n, biomes = "see inventory.csv", "", "T"
        else:
            lvl = min((e["evidence_level"] for e in mine), key=lambda x: order[x]) if mine else "-"
            n, biomes = len(mine), "/".join(sorted({e["biome"] for e in mine if e["biome"] not in ("", "-")}))
        if verdict in ("INTERNAL",) or "INTERNAL" in reason[:9]:
            lvl = "internal" if not mine else lvl + " + internal"
        rows.append({"id": cid, "group": c["group"], "tier": c["tier"], "claim": c["claim"],
                     "e216_value": c["e216_value"], "verdict": verdict, "weak": weak, "best_evidence_level": lvl,
                     "n_guarded_rows": n, "biomes": biomes, "reason": reason, "consequence": consequence,
                     "evidence": "results/claims_evidence.csv" if mine else ("results/inventory.csv" if cid[0] in "IK" else "")})
    with open(RES / "claims_verdicts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- inventory (merged)
    inv = []
    for agent in ("IS-1", "IS-2", "IS-3"):
        p = AG / f"{agent}.csv"
        if not p.exists():
            continue
        for i, r in enumerate(read(p), 1):
            g = guard.get((agent, i), {})
            name = (r["record"] + " " + r["site"]).lower()
            jcore = next((j for j, pat in JMAP if re.search(pat, name)), "")
            try:
                pos = (float(r["lat"]), float(r["lon"]))
                d = {k: round(hav(pos, v), 1) for k, v in POINTS.items()}
            except ValueError:
                d = {k: "" for k in POINTS}
            near = min((v for v in d.values() if v != ""), default="")
            proxy = r["proxies"].lower()
            kill = (r["covers_0_500ce"].strip().lower() == "yes" and near != "" and near <= 20
                    and r["evidence_level"].strip() in ("F", "A") and ("pollen" in proxy or "charcoal" in proxy)
                    and g.get("guard", "").startswith("PASS"))
            inv.append({"searcher": agent, "row": i, "e216_core": jcore, "record": r["record"], "site": r["site"],
                        "lat": r["lat"], "lon": r["lon"], "archive": r["archive"], "proxies": r["proxies"],
                        "dated_span": r["dated_span"], "covers_0_500ce": r["covers_0_500ce"], "n_dates": r["n_dates"],
                        "raw_data_open": r["raw_data_open"], "evidence_level": r["evidence_level"],
                        "guard": g.get("guard", ""), "km_to_nearest_of_5_points": near,
                        **{f"km_{k}": v for k, v in d.items()}, "kill_switch_candidate": kill,
                        "coverage_quote": r["coverage_quote"] if g.get("guard", "").startswith("PASS") else "",
                        "citation": r["citation"], "url": r["url"], "saved_text_file": g.get("file", ""),
                        "sha256": g.get("sha256", ""), "note": r["note"]})
    with open(RES / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inv[0].keys()))
        w.writeheader()
        w.writerows(inv)
    found = {}
    for r in inv:
        if r["e216_core"]:
            found.setdefault(r["e216_core"], set()).add(r["searcher"])

    # ---- domain-read objections
    disp = {}
    for code, ids in DISP.items():
        for oid in ids.split():
            disp[oid] = code
    obj, overlap = [], {}
    for agent in ("DR-A", "DR-B"):
        for r in read(AG / f"{agent}.csv"):
            text = " ".join(r.values())
            hits = [o for o, pat in O_PATTERNS.items() if re.search(pat, text, re.I)]
            for o in hits:
                overlap.setdefault(o, set()).add(agent)
            code = disp.get(r["obj_id"], "O")
            obj.append({"reader": agent, **r, "matches_design_observation": " ".join(hits),
                        "disposition": DISP_TEXT[code]})
    with open(RES / "domain_read_objections.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(obj[0].keys()))
        w.writeheader()
        w.writerows(obj)

    # ---- console summary
    t1 = [r for r in rows if r["tier"] == "1"]
    print("verdicts, all rows :", {v: sum(r["verdict"] == v for r in rows) for v in sorted({r["verdict"] for r in rows})})
    print("verdicts, tier 1   :", {v: sum(r["verdict"] == v for r in t1) for v in sorted({r["verdict"] for r in t1})})
    print("tier-1 NO SOURCE   :", [r["id"] for r in t1 if r["verdict"] == "NO SOURCE"])
    print("inventory rows     :", len(inv), "| covers yes:", sum(r["covers_0_500ce"].strip().lower() == "yes" for r in inv))
    print("recall of J1-J7    :", {j: sorted(found.get(j, [])) for j, _ in JMAP})
    print("kill-switch rows   :", [(r["searcher"], r["record"][:50]) for r in inv if r["kill_switch_candidate"]])
    print("within 50 km       :", [(r["searcher"], r["record"][:38], r["km_to_nearest_of_5_points"], r["covers_0_500ce"])
                                   for r in inv if r["km_to_nearest_of_5_points"] != "" and r["km_to_nearest_of_5_points"] <= 50])
    print("objections         :", len(obj), {DISP_TEXT[c]: sum(o["disposition"] == DISP_TEXT[c] for o in obj) for c in "RDSO"})
    print("O1-O7 overlap      :", {o: sorted(overlap.get(o, [])) for o in O_PATTERNS})


if __name__ == "__main__":
    main()
