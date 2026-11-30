"""E238 step 0, part 2: can hamlet (dusun/kampung) names be had from open sources at comparable density in the own
region and in both controls? (DESIGN §2, "Langkah 0".)

Sources: OpenStreetMap place nodes via the Overpass API (place = hamlet / isolated_dwelling / neighbourhood), and the
GeoNames country dump for Indonesia (feature class P). Each region's area = union of its kabupaten polygons
(geoBoundaries ADM2); for K1 and K2 the whole pool of kabupaten, since hamlets are not tied to the drawn desa.

Comparability rule, written before any count was seen (2026-11-30): for a source, density = hamlet names per
desa/kelurahan of the region's kabupaten. The source is usable for a hamlet-level test only if the density of K1 and
of K2 each lies between 0.67 and 1.5 times the own region's. Otherwise the test stays at desa level and this is stated.

Run: python -I experiments/E238_toponym_matching_null/scripts/00_hamlet_probe.py
Downloads go to data/raw/gazetteer/ (OSM extract JSON, GeoNames ID.zip); they are read as data only.
"""
import csv, hashlib, io, json, re, sys, time, urllib.parse, urllib.request, zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
GAZ = ROOT / "data/raw/gazetteer"
RES = Path(__file__).resolve().parents[1] / "results"
UA = {"User-Agent": "research-script/1.0 (gazetteer density check; three queries)"}
REGIONS = {
    "own": ["Magelang", "Kota Magelang", "Temanggung", "Wonosobo", "Purworejo", "Sleman", "Bantul", "Kota Yogyakarta",
            "Klaten", "Gunung Kidul", "Kulon Progo"],
    "K1": ["Ngawi", "Magetan", "Madiun", "Ponorogo", "Nganjuk", "Kediri", "Tulungagung", "Blitar", "Trenggalek", "Bojonegoro"],
    "K2": ["Pati", "Rembang", "Blora", "Jepara", "Kudus", "Grobogan", "Demak", "Tuban", "Lamongan"],
}
# Desa/kelurahan counts of the same kabupaten (Kepmendagri 2025): own = zone frame; K1/K2 = the pools of 01_build_controls.
N_DESA = {"own": 2276, "K1": 2699, "K2": 2653}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


g = gpd.read_file(GAZ / "geoBoundaries-IDN-ADM2_simplified.geojson")
rp = g.geometry.representative_point()
g = g[(rp.x > 105) & (rp.x < 115) & (rp.y < -5.5) & (rp.y > -9)]
area = {}
for k, names in REGIONS.items():
    sub = g[g.shapeName.isin(names)]
    assert len(sub) == len(names), (k, set(names) - set(sub.shapeName))
    area[k] = sub.geometry.union_all()

# --- OpenStreetMap via Overpass: one query per region bbox, then point-in-polygon ---
osm_counts = {}
for k, geom in area.items():
    out = GAZ / f"osm_place_hamlet_{k}_20261130.json"
    if not out.exists():
        minx, miny, maxx, maxy = geom.bounds
        q = (f'[out:json][timeout:180];node["place"~"^(hamlet|isolated_dwelling|neighbourhood)$"]'
             f"({miny},{minx},{maxy},{maxx});out body;")
        req = urllib.request.Request("https://overpass-api.de/api/interpreter",
                                     data=urllib.parse.urlencode({"data": q}).encode(), headers=UA)
        out.write_bytes(urllib.request.urlopen(req, timeout=300).read())
        time.sleep(5)
    els = json.loads(out.read_text(encoding="utf-8")).get("elements", [])
    pts = [(e["lon"], e["lat"], e.get("tags", {}).get("place"), e.get("tags", {}).get("name")) for e in els]
    inside = [p for p in pts if p[3] and geom.contains(Point(p[0], p[1]))]
    osm_counts[k] = {"file": out.name, "sha256": sha(out), "nodes_in_bbox": len(pts), "named_in_region": len(inside),
                     "hamlet": sum(1 for p in inside if p[2] == "hamlet"),
                     "distinct_names": len({p[3].strip().lower() for p in inside})}

# --- GeoNames dump (feature class P) ---
gz = GAZ / "geonames_ID_20261130.zip"
if not gz.exists():
    gz.write_bytes(urllib.request.urlopen(urllib.request.Request("https://download.geonames.org/export/dump/ID.zip",
                                                                  headers=UA), timeout=600).read())
cols = ["geonameid", "name", "asciiname", "alternatenames", "lat", "lon", "fclass", "fcode", "cc", "cc2", "a1", "a2", "a3",
        "a4", "pop", "elev", "dem", "tz", "mod"]
with zipfile.ZipFile(gz) as z:
    gn = pd.read_csv(io.BytesIO(z.read("ID.txt")), sep="\t", names=cols, dtype=str, quoting=3, keep_default_na=False)
gn = gn[gn.fclass == "P"].copy()
gn["lat"], gn["lon"] = gn.lat.astype(float), gn.lon.astype(float)
gn_counts = {}
for k, geom in area.items():
    minx, miny, maxx, maxy = geom.bounds
    box = gn[(gn.lon.between(minx, maxx)) & (gn.lat.between(miny, maxy))]
    inside = box[[geom.contains(Point(x, y)) for x, y in zip(box.lon, box.lat)]]
    gn_counts[k] = {"file": gz.name, "sha256": sha(gz), "P_in_region": len(inside),
                    "distinct_names": inside.name.str.lower().nunique(),
                    "fcodes": inside.fcode.value_counts().head(4).to_dict()}

rows = []
for src, counts, field in (("OSM hamlet+isolated+neighbourhood", osm_counts, "named_in_region"),
                           ("GeoNames class P", gn_counts, "P_in_region")):
    own_d = counts["own"][field] / N_DESA["own"]
    for k in REGIONS:
        d = counts[k][field] / N_DESA[k]
        rows.append({"source": src, "region": k, "names": counts[k][field], "desa": N_DESA[k],
                     "names_per_desa": round(d, 3), "ratio_to_own": round(d / own_d, 3) if own_d else None,
                     "detail": json.dumps({x: y for x, y in counts[k].items() if x != field}, ensure_ascii=False)})
    ok = all(0.67 <= r["ratio_to_own"] <= 1.5 for r in rows if r["source"] == src and r["region"] != "own" and r["ratio_to_own"])
    for r in rows:
        if r["source"] == src:
            r["usable_for_hamlet_test"] = ok
with (RES / "step0_hamlet_density.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r["source"], r["region"], r["names"], r["names_per_desa"], r["ratio_to_own"], r["usable_for_hamlet_test"])
