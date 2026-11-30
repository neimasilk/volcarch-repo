#!/usr/bin/env python3
"""
E234 phase 5 — re-run of E216's own code under other inputs (DESIGN.md section 4, R0-R4).

E216's files are imported and never written: they are the pre-registered run of record.
Everything that differs from E216 comes from scripts/inputs.json, so that the published ranges
found in phases 2-3 enter in one place and each run states which inputs it used.

Usage:  python rerun.py [inputs.json]
Writes: results/rerun_R0_reproduction.json, rerun_R1_allocation.csv, rerun_R1_summary.csv,
        rerun_core_reach.csv, rerun_corner_grid.csv, rerun_summary.json
"""
import contextlib
import csv
import io
import itertools
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
E216 = EXP.parent / "E216_paleoecological_interferometer"
OUT = EXP / "results"
OUT.mkdir(exist_ok=True)

sys.path.insert(0, str(E216 / "code"))
# E216's modules reconfigure sys.stdout at import (Windows), so they are imported on the real stream;
# they print nothing and write nothing until a function is called.
import e216_detection_function as m  # noqa: E402
import e216_sensitivity_sweep as sw  # noqa: E402

JAVA = m.JAVA_AREA_KM2
TERRESTRIAL = {"crater_lake", "lowland_swamp", "lacustrine", "highland_lake", "cave_alluvial"}
E216_POINTS = {"Kedu": (m.KEDU_LAT, m.KEDU_LON), "Brantas": (m.BRANTAS_LAT, m.BRANTAS_LON)}


# ---------------------------------------------------------------- R0: reproduce E216
def r0_reproduce():
    """Mini-G1: E216's stored results must come out of E216's code unchanged."""
    checks = []
    res = E216 / "results"

    with contextlib.redirect_stdout(io.StringIO()):
        outcome, _, stats = m.apply_prereg_rule(m.E196_FLOOR, m.E196_CENTRAL, threshold=0.90)
    stored = json.loads((res / "OUTCOME.json").read_text(encoding="utf-8"))
    checks.append(("OUTCOME label", outcome == stored["outcome"]))
    for k, v in stored["stats"].items():
        if isinstance(v, (int, float, list)):
            checks.append((f"OUTCOME stats.{k}", stats[k] == v))

    corners = m.compute_missing_core_corner_table(m.E196_FLOOR, m.E196_CENTRAL, mode="A")
    with open(res / "missing_core_corner_table.csv", encoding="utf-8", newline="") as f:
        stored_c = list(csv.DictReader(f))
    ok = len(corners) == len(stored_c) and all(
        all(str(a[k]) == b[k] for k in b) for a, b in zip(corners, stored_c))
    checks.append(("corner table (4 rows, all columns)", ok))

    net = sw.summarize_network_sweep(sw.sweep_network_detection())
    cor = sw.summarize_corner_sweep(sw.sweep_missing_core_corners())
    stored_s = json.loads((res / "sensitivity_summary.json").read_text(encoding="utf-8"))
    checks.append(("sweep: network summary", net == stored_s["network_detection_sensitivity"]))
    checks.append(("sweep: corner summary", cor == stored_s["missing_core_corner_sensitivity"]))

    rows = []
    for n, mode in [(m.E196_FLOOR, "A"), (m.E196_FLOOR, "B"), (m.E196_CENTRAL, "A"), (m.E196_CENTRAL, "B")]:
        rows += m.run_detection_analysis(n, mode)[0]
    with open(res / "detection_probability_table.csv", encoding="utf-8", newline="") as f:
        stored_d = list(csv.DictReader(f))
    ok = len(rows) == len(stored_d) and all(
        all(str(a[k]) == b[k] for k in b) for a, b in zip(rows, stored_d))
    checks.append(("detection probability table (28 rows, all columns)", ok))

    # our mirror of E216's allocation must give E216's own numbers at E216's inputs
    cores = e216_cores()
    worst = 0.0
    for n in (m.E196_FLOOR, m.E196_CENTRAL):
        for mode in ("A", "B"):
            for rpp, thr, alpha in itertools.product(sw.RPP_NAP_GRID, sw.THRESHOLD_GRID, sw.ALPHA_GRID):
                _, p_ref = m.run_detection_analysis(n, mode, rpp_nap=rpp, threshold=thr, alpha=alpha)
                total = m.pop_to_cleared_km2(n, mode)[1]
                p_mine, _ = network(cores, "mid", total, "E216", E216_POINTS, rpp, thr, alpha)
                worst = max(worst, abs(p_ref - p_mine))
    checks.append((f"mirror of E216 allocation (108 grid points, max |diff| = {worst:.2e})", worst < 1e-12))
    return checks


# ---------------------------------------------------------------- geometry and allocation
def lens_area(r, z, d):
    """Area shared by two discs of radius r and z whose centres are d apart."""
    if d >= r + z:
        return 0.0
    if d <= abs(r - z):
        return math.pi * min(r, z) ** 2
    a = r * r * math.acos((d * d + r * r - z * z) / (2 * d * r))
    b = z * z * math.acos((d * d + z * z - r * r) / (2 * d * z))
    c = 0.5 * math.sqrt((-d + r + z) * (d + r - z) * (d - r + z) * (d + r + z))
    return a + b - c


def e216_cores():
    return [dict(id=c["id"], name=c["name"], archive=c["archive"], lat=c["lat"], lon=c["lon"],
                 elevation_m=c["elevation_m"], rsap={"lo": c["rsap_lo"], "mid": c["rsap_mid"], "hi": c["rsap_hi"]})
            for c in m.CORES]


def cleared_km2_in_rsap(core, rsap_km, total, scenario, points, zone_km=20.0):
    """Cleared area inside one core's source area under an allocation scenario.

    E216 : E216's own rule (mirror of e216_detection_function.py L251-282).
    U    : uniform density over Java.
    C2/C4: zones of zone_km around the heartland points hold 2x / 4x the Java average; the rest of the
           island holds what remains, uniformly (area is conserved).
    H    : cores above 1000 m receive nothing; the others the uniform density (density not raised).
    W0   : POST HOC, not pre-registered - cores west of 108.8 E (West Java and Banten) receive nothing;
           the others the uniform density (density not raised).
    W0H  : POST HOC - W0 and H together.
    UJ6  : POST HOC - U, and the river-mouth core J6 sees the mean cleared fraction of the land that feeds
           it instead of E216's 400-km disc with dilution factors.
    W0J6 : POST HOC - W0, with J6 treated as in UJ6.
    Marine cores (archive 'marine' or 'marine_estuarine') keep E216's own treatment in every other scenario.
    The source-area disc is treated as land throughout, as in E216.
    """
    rs = math.pi * rsap_km ** 2
    dbar = total / JAVA
    min_dist = min(m.haversine_km(core["lat"], core["lon"], la, lo) for la, lo in points.values())

    if scenario in ("UJ6", "W0J6"):
        if core["id"] == "J6":
            return min(dbar, 1.0) * rs
        scenario = "U" if scenario == "UJ6" else "W0"

    if scenario == "E216" or core["archive"] not in TERRESTRIAL:
        if core["archive"] == "marine":
            if core["id"] == "J6":
                return total * (16_000 / JAVA) * 0.35 * 0.3
            return 0.0
        if min_dist > rsap_km:
            return total * rs / (JAVA * 100)
        return total * min(rs / JAVA, 0.5)

    if scenario == "U":
        return min(dbar, 1.0) * rs
    if scenario in ("C2", "C4"):
        k = 2.0 if scenario == "C2" else 4.0
        a_z = len(points) * math.pi * zone_km ** 2
        d_zone = min(k * dbar, 1.0)
        d_rest = max(total - d_zone * a_z, 0.0) / (JAVA - a_z)
        ov = sum(lens_area(rsap_km, zone_km, m.haversine_km(core["lat"], core["lon"], la, lo))
                 for la, lo in points.values())
        ov = min(ov, rs)
        return ov * d_zone + (rs - ov) * d_rest
    high = core["elevation_m"] is not None and core["elevation_m"] > 1000
    west = core["lon"] < 108.8
    if scenario == "H":
        return 0.0 if high else min(dbar, 1.0) * rs
    if scenario == "W0":
        return 0.0 if west else min(dbar, 1.0) * rs
    if scenario == "W0H":
        return 0.0 if (west or high) else min(dbar, 1.0) * rs
    raise ValueError(scenario)


def network(cores, rsap_level, total, scenario, points, rpp, thr, alpha, zone_km=20.0):
    p_miss, per_core = 1.0, {}
    for c in cores:
        rsap_km = c["rsap"][rsap_level]
        rs = math.pi * rsap_km ** 2
        cleared = cleared_km2_in_rsap(c, rsap_km, total, scenario, points, zone_km)
        p = m.detect_prob(cleared, rs, rpp, m.NAP_BACKGROUND_MID, thr, alpha)
        per_core[c["id"]] = (round(m.nap_rise(cleared, rs, rpp, m.NAP_BACKGROUND_MID, alpha) * 100, 2), round(p, 4))
        p_miss *= (1 - p)
    return 1 - p_miss, per_core


def land_models(inp):
    """Cleared km2 for a population under each land model: E216's coupling, and per-person areas (R3)."""
    def e216(mode):
        return lambda n: m.pop_to_cleared_km2(n, mode)[1]
    models = {"A (E216 coupling)": e216("A"), "B (E216 coupling)": e216("B")}
    for name, ha in inp.get("per_person_ha", {}).items():
        for lvl in ("lo", "mid", "hi"):
            if ha.get(lvl) is not None:
                models[f"{name} [{lvl}: {ha[lvl]} ha/person]"] = (lambda n, a=ha[lvl]: n * a / 100.0)
    return models


# ---------------------------------------------------------------- main
def main():
    inp_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "inputs.json"
    inp = json.loads(inp_path.read_text(encoding="utf-8"))
    tag = "v0" if inp_path.stem == "inputs" else inp_path.stem.replace("inputs_", "")

    print("R0 - reproduce E216")
    checks = r0_reproduce()
    for name, ok in checks:
        print(f"  {'OK  ' if ok else 'FAIL'} {name}")
    r0_pass = all(ok for _, ok in checks)
    (OUT / "rerun_R0_reproduction.json").write_text(
        json.dumps({"pass": r0_pass, "checks": [{"check": n, "ok": ok} for n, ok in checks]}, indent=2),
        encoding="utf-8")
    if not r0_pass:
        print("R0 FAILED - stopping; E216 does not reproduce from its own code.")
        sys.exit(1)

    # cores: E216's, with ranges and membership replaced from inputs.json (R2, R4)
    cores = e216_cores()
    for c in cores:
        ov = inp["rsap_km"].get(c["id"])
        if ov:
            c["rsap"] = {k: ov[k] for k in ("lo", "mid", "hi")}
        geo = inp.get("core_overrides", {}).get(c["id"], {})
        c.update({k: geo[k] for k in ("lat", "lon", "elevation_m") if k in geo})
    core_sets = {"E216 cores (7)": cores}
    for label, drop in inp.get("core_sets", {}).items():
        core_sets[label] = [c for c in cores if c["id"] not in drop]
    for extra in inp.get("added_cores", []):
        for label in list(core_sets):
            if label != "E216 cores (7)":
                core_sets[label] = core_sets[label] + [extra]

    point_sets = {"E216 points": E216_POINTS}
    if inp.get("corrected_points"):
        point_sets["corrected points"] = {k: tuple(v) for k, v in inp["corrected_points"].items()}

    grid = list(itertools.product(inp["grid"]["rpp_nap"], inp["grid"]["threshold"], inp["grid"]["alpha"],
                                  ("lo", "mid", "hi")))
    pops = {"floor": m.E196_FLOOR, "central": m.E196_CENTRAL}
    lands = land_models(inp)
    prereg = ["E216", "U", "C2", "C4", "H"]
    posthoc = ["W0", "W0H", "UJ6", "W0J6"]

    rows, summary = [], []
    for (cs_label, cs), (pt_label, pts) in itertools.product(core_sets.items(), point_sets.items()):
        for scen in prereg + posthoc:
            for zone in ((20.0, 10.0, 40.0) if scen in ("C2", "C4") else (20.0,)):
                for pop_label, n in pops.items():
                    for land_label, land in lands.items():
                        total = land(n)
                        ps = []
                        for rpp, thr, alpha, lvl in grid:
                            p, _ = network(cs, lvl, total, scen, pts, rpp, thr, alpha, zone)
                            ps.append(p)
                            rows.append([cs_label, pt_label, scen, zone, pop_label, land_label, rpp, thr, alpha, lvl,
                                         round(p, 6)])
                        mid_p, mid_cores = network(cs, "mid", total, scen, pts, inp["mid"]["rpp_nap"],
                                                   inp["mid"]["threshold"], inp["mid"]["alpha"], zone)
                        summary.append({
                            "core_set": cs_label, "points": pt_label, "scenario": scen,
                            "preregistered": scen in prereg, "zone_km": zone, "population": pop_label,
                            "land_model": land_label, "cleared_km2": round(total, 0),
                            "java_mean_cleared_pct": round(100 * total / JAVA, 2),
                            "n_grid": len(ps), "share_grid_p_ge_0.90": round(sum(p >= 0.90 for p in ps) / len(ps), 4),
                            "p_network_min": round(min(ps), 4), "p_network_max": round(max(ps), 4),
                            "p_network_at_mid": round(mid_p, 4),
                            "per_core_at_mid(rise_pp,p)": json.dumps(mid_cores),
                        })

    with open(OUT / f"rerun_{tag}_R1_allocation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["core_set", "points", "scenario", "zone_km", "population", "land_model", "rpp_nap", "threshold",
                    "alpha", "rsap_level", "p_network"])
        w.writerows(rows)
    with open(OUT / f"rerun_{tag}_R1_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # per core: the smallest source-area radius that reaches a heartland point (K4-style boundary)
    reach = []
    for pt_label, pts in point_sets.items():
        for c in cores:
            d = {k: m.haversine_km(c["lat"], c["lon"], la, lo) for k, (la, lo) in pts.items()}
            nearest = min(d, key=d.get)
            pub = inp.get("published_rsap_max_km", {}).get(c["archive"])
            reach.append({"points": pt_label, "core": c["id"], "name": c["name"], "archive": c["archive"],
                          "nearest_point": nearest, "min_rsap_to_reach_km": round(d[nearest], 1),
                          "rsap_hi_used_km": c["rsap"]["hi"], "largest_published_rsap_km": pub,
                          "reaches_at_hi": d[nearest] <= c["rsap"]["hi"],
                          "reaches_within_20km_zone_at_hi": d[nearest] <= c["rsap"]["hi"] + 20})
    with open(OUT / f"rerun_{tag}_core_reach.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(reach[0].keys()))
        w.writeheader()
        w.writerows(reach)

    # the co-located core (H3/H4): rise at a given local density, over the grid
    corner = []
    for pop_label, n in pops.items():
        for land_label, land in lands.items():
            dbar = land(n) / JAVA
            for cf in (1.0, 2.0, 4.0):
                dens = min(dbar * cf, 1.0)
                hits, rises = 0, []
                g3 = list(itertools.product(inp["grid"]["rpp_nap"], inp["grid"]["threshold"], inp["grid"]["alpha"]))
                for rpp, thr, alpha in g3:
                    rise = alpha * rpp * dens / (rpp * dens + (1 - dens))
                    rises.append(rise)
                    hits += rise >= thr
                mid = inp["mid"]
                rise_mid = mid["alpha"] * mid["rpp_nap"] * dens / (mid["rpp_nap"] * dens + (1 - dens))
                corner.append({"population": pop_label, "land_model": land_label, "concentration": cf,
                               "local_cleared_pct": round(100 * dens, 1), "rise_at_mid_pp": round(100 * rise_mid, 1),
                               "detects_at_mid": rise_mid >= mid["threshold"], "n_grid": len(g3),
                               "share_grid_detecting": round(hits / len(g3), 4),
                               "rise_min_pp": round(100 * min(rises), 1), "rise_max_pp": round(100 * max(rises), 1)})
    with open(OUT / f"rerun_{tag}_corner_grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(corner[0].keys()))
        w.writeheader()
        w.writerows(corner)

    # E216's PREREG rule, unchanged: OUTCOME-1 needs P >= 0.90 for Mode A at the floor population
    with contextlib.redirect_stdout(io.StringIO()):
        outcome, _, _ = m.apply_prereg_rule(m.E196_FLOOR, m.E196_CENTRAL, threshold=0.90)

    def pick(scen, pop, land="A (E216 coupling)", cs="E216 cores (7)", pt="E216 points", zone=20.0):
        return next(s for s in summary if s["scenario"] == scen and s["population"] == pop and
                    s["land_model"] == land and s["core_set"] == cs and s["points"] == pt and s["zone_km"] == zone)

    head = {}
    for pop in pops:
        for land in ("A (E216 coupling)", "B (E216 coupling)"):
            for scen in prereg + posthoc:
                s = pick(scen, pop, land)
                head[f"{scen} | {pop} | {land}"] = {
                    "share_grid_p_ge_0.90": s["share_grid_p_ge_0.90"], "p_at_mid": s["p_network_at_mid"],
                    "p_min": s["p_network_min"], "p_max": s["p_network_max"]}
    h1_holds = all(pick(sc, pop)["p_network_max"] < 0.90 for sc in ("U", "C4") for pop in pops)

    # one readable table: rows = core set x land model x population; columns = scenarios (zone 20 km, E216 points)
    scen_cols = prereg + posthoc
    with open(OUT / f"rerun_{tag}_headline_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["core_set", "land_model", "population", "java_mean_cleared_pct"] +
                   [f"{s} share>=0.90" for s in scen_cols] + [f"{s} P_mid" for s in scen_cols])
        for cs_label in core_sets:
            for land_label in lands:
                for pop in pops:
                    cells = [pick(s, pop, land_label, cs_label) for s in scen_cols]
                    w.writerow([cs_label, land_label, pop, cells[0]["java_mean_cleared_pct"]] +
                               [c["share_grid_p_ge_0.90"] for c in cells] + [c["p_network_at_mid"] for c in cells])
    (OUT / f"rerun_{tag}_summary.json").write_text(json.dumps({
        "inputs_file": inp_path.name, "inputs_version": inp.get("version"),
        "R0_pass": r0_pass, "grid_points_per_cell": len(grid),
        "E216_prereg_outcome_unchanged": outcome,
        "H1_rule": "HOLDS when network P < 0.90 at every grid point under both U and C4 (DESIGN 6.2)",
        "H1_holds": h1_holds,
        "headline_cells (E216 cores, E216 points, zone 20 km)": head,
        "note": "W0 and W0H are post hoc scenarios, reported beside the pre-registered ones and not used for H1.",
    }, indent=2), encoding="utf-8")

    print(f"\nGrid: {len(grid)} points per cell; rows written: {len(rows)}")
    print(f"H1 holds under the pre-registered rule: {h1_holds}")
    print("\nscenario | population | land model -> share of grid with P>=0.90 (P at mid)")
    for k, v in head.items():
        print(f"  {k:48s} {v['share_grid_p_ge_0.90']:.3f}  ({v['p_at_mid']:.3f})")


if __name__ == "__main__":
    main()
