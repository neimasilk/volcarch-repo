"""E237 step 0(b): freeze the list of landlocked kabupaten/kota in Jawa Tengah, DIY and Jawa Timur.

Why two methods: the geoBoundaries polygons are simplified, so slivers between neighbours could leak the "sea" inland.
Method 1 = shared length with the outer ring of the union of all ADM2 polygons (the coast of the administrative map).
Method 2 = distance to the Natural Earth 1:50m coastline, a source that has nothing to do with the admin polygons.
The administrative map decides (DESIGN §3 0(b)); a disagreement with NE is printed and explained in the README.

Run: python experiments/E237_register_dated_contexts/00_landlocked_kabupaten.py
"""
import hashlib, re, sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import MultiLineString, LineString
from shapely.ops import unary_union

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
GB = ROOT / "data/raw/gazetteer/geoBoundaries-IDN-ADM2_simplified.geojson"
KEMENDAGRI = ROOT / "data/raw/gazetteer/kemendagri_wilayah_2025_cahyadsn.sql"
NE = ROOT / "data/raw/naturalearth/ne_50m_land.zip"
OUT = Path(__file__).parent / "results" / "step0_landlocked_kabupaten.csv"
METRIC = "EPSG:32749"  # UTM 49S: covers central Java; the distortion at 105-115 E is small for a 100 m tolerance

PROV = {"33": "Jawa Tengah", "34": "DI Yogyakarta", "35": "Jawa Timur"}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm(name):
    n = re.sub(r"^(kabupaten|kab\.)\s+", "", name.strip(), flags=re.I)
    return re.sub(r"[^a-z]", "", n.lower())


def kemendagri_units():
    sql = KEMENDAGRI.read_text(encoding="utf-8")
    rows = re.findall(r"\('(3[345])\.(\d\d)','([^']*)'\)", sql)
    return pd.DataFrame([{"kode": f"{p}.{k}", "prov": PROV[p], "nama": n} for p, k, n in rows])


def outer_rings(geom):
    polys = getattr(geom, "geoms", [geom])
    return MultiLineString([LineString(p.exterior.coords) for p in polys])


def main():
    units = kemendagri_units()
    print("Kemendagri units (33/34/35):", len(units))
    gb = gpd.read_file(GB)
    rp = gb.geometry.representative_point()
    java = gb[(rp.x > 104.5) & (rp.x < 116.5) & (rp.y < -5.0) & (rp.y > -9.5)].to_crs(METRIC).copy()
    # The coast of the administrative map: outer rings only, so internal gaps (holes) never count as sea.
    coast_admin = outer_rings(unary_union(java.geometry.buffer(0)))
    coast_buf = coast_admin.buffer(100)

    ne = gpd.read_file(f"zip://{NE}").to_crs(METRIC)
    ne = ne[ne.intersects(java.geometry.union_all().envelope.buffer(50000))]
    coast_ne = unary_union([outer_rings(g) for g in ne.geometry])

    java["key"] = java.shapeName.map(lambda s: ("kota" if s.startswith("Kota ") else "kab") + norm(s.replace("Kota ", "")))
    units["key"] = units.nama.map(lambda s: ("kota" if s.startswith("Kota ") else "kab") + norm(s.replace("Kota ", "")))
    m = units.merge(java[["key", "shapeName", "geometry"]], on="key", how="left")
    missing = m[m.shapeName.isna()]
    if len(missing):
        print("UNMATCHED:", missing.nama.tolist())
        sys.exit(1)
    rows = []
    for r in m.itertuples():
        geom = r.geometry
        shared = geom.boundary.intersection(coast_buf).length / 1000
        dist_ne = geom.distance(coast_ne) / 1000
        by_admin = shared < 0.5     # under 500 m of shared coast = sliver noise, not a coastline
        by_ne = dist_ne > 1.0       # NE 1:50m is coarse; 1 km is about its positional error
        rows.append({"kode": r.kode, "provinsi": r.prov, "nama_kemendagri": r.nama, "shapeName_geoBoundaries": r.shapeName,
                     "coast_shared_km_admin": round(shared, 2), "dist_to_ne50m_coast_km": round(dist_ne, 2),
                     "landlocked_admin": by_admin, "landlocked_ne": by_ne,
                     "agree": by_admin == by_ne})
    df = pd.DataFrame(rows)
    # DESIGN §3 0(b) names the official administrative map as the source, so it decides; NE only flags units to read.
    # The one disagreement on the first run (Kota Probolinggo, 17.7 km of shared coast, 1.27 km from the NE line) is a
    # port town on the Madura Strait: the coarse NE line, not the admin map, is wrong there.
    df["landlocked"] = df.landlocked_admin
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(df.to_string(index=False))
    print("\nDisagreements:", df[~df.agree].nama_kemendagri.tolist())
    print("Landlocked (admin map):", int(df.landlocked.sum()), "of", len(df), "| both methods agree on",
          int(df.agree.sum()))
    print("\nInputs: geoBoundaries", sha256(GB)[:16], "| Kemendagri", sha256(KEMENDAGRI)[:16], "| NE", sha256(NE)[:16])
    print("Output:", OUT.relative_to(ROOT), sha256(OUT))


if __name__ == "__main__":
    main()
