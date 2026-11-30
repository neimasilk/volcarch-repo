"""E238 step 0, part 1: build and freeze the two control gazetteers K1 and K2 (DESIGN §2).

Source: Kepmendagri 300.2.2-2430/2025 via cahyadsn/wilayah, the same file the own region came from
(data/raw/gazetteer/kemendagri_wilayah_2025_cahyadsn.sql; data/sources.md).
Rule (DESIGN §2): take the kabupaten in the listed order until the desa/kelurahan count reaches 2,276 (the size of the
own region, zone = frame) or more; then draw exactly 2,276 at random (seed 20261130).
Only "Kabupaten X" units are taken (DESIGN names kabupaten); desa and kelurahan both enter, as in the own region.

DEVIATION Dev-1 (found at step 0, 2026-11-30, before any matching): the DESIGN lists hold too few villages: K1 2,112 and
K2 1,851, both under 2,276. Each list is extended, in the order given, by kabupaten that border the block, lie at least
60 km from the own region and the E226 buffer (distances from the geoBoundaries polygons), and are not used by the
other control: K1 + Trenggalek (61.5 km), Bojonegoro (63.3 km); K2 + Tuban (83.9 km), Lamongan (134.7 km), i.e. the
north-coast band continued into East Java. Excluded on the way: Pacitan (7.1 km), Kendal (E226 buffer), Sragen,
Karanganyar and Wonogiri (touching the own region or its buffer). README §Dev-1 records this.

Run: python experiments/E238_toponym_matching_null/scripts/01_build_controls.py
"""
import csv, hashlib, random, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data/raw/gazetteer/kemendagri_wilayah_2025_cahyadsn.sql"
OWN = ROOT / "data/processed/gazetteer/desa_kedu_mataram_buffer_2025.csv"
OUT = Path(__file__).resolve().parents[1] / "results"
SEED = 20261130
ORDER = {
    "K1": ["Ngawi", "Magetan", "Madiun", "Ponorogo", "Nganjuk", "Kediri", "Tulungagung", "Blitar",
           "Trenggalek", "Bojonegoro"],                                     # last two: deviation Dev-1
    "K2": ["Pati", "Rembang", "Blora", "Jepara", "Kudus", "Grobogan", "Demak",
           "Tuban", "Lamongan"],                                            # last two: deviation Dev-1 (East Java)
}
PROV = {"Tuban": "35", "Lamongan": "35"}  # province of each kabupaten; default by control below
DEFAULT_PROV = {"K1": "35", "K2": "33"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


rows = re.findall(r"\('(\d{2}(?:\.\d{2}){0,2}(?:\.\d{4})?)','([^']*(?:''[^']*)*)'\)", SRC.read_text(encoding="utf-8"))
name = {c: n.replace("''", "'") for c, n in rows}
own = [r for r in csv.DictReader(OWN.open(encoding="utf-8")) if r["zone"] == "frame"]
N = len(own)
print("own region (zone = frame):", N, "desa/kelurahan")
assert N == 2276, "DESIGN §2 states 2,276"

OUT.mkdir(exist_ok=True)
for k, kabs in ORDER.items():
    pool, used = [], []
    for kab in kabs:
        prov = PROV.get(kab, DEFAULT_PROV[k])
        code = next(c for c, n in name.items() if c.count(".") == 1 and c[:2] == prov and n == "Kabupaten " + kab)
        for c, n in name.items():
            if c.count(".") == 3 and c.startswith(code + "."):
                pool.append(dict(kode=c, desa=n, kecamatan=name.get(c[:8], ""), kabupaten="Kabupaten " + kab,
                                 kel_or_desa="kelurahan" if c[9] == "1" else "desa"))
        used.append(f"{kab} ({code})")
        if len(pool) >= N:
            break
    pool.sort(key=lambda r: r["kode"])
    pick = sorted(random.Random(SEED).sample(pool, N), key=lambda r: r["kode"])
    p = OUT / f"controls_{k}.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pick[0]))
        w.writeheader()
        w.writerows(pick)
    print(f"{k}: kabupaten used {', '.join(used)}; pool {len(pool)}; drawn {len(pick)}; sha256 {sha(p)}")
print("source sha256", sha(SRC), "| own region sha256", sha(OWN))
