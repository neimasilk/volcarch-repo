"""E233 follow-up (P23 dataset, line 05 STATE item 1): corrected occurrences, a normalised-name column, the village list v2.

usage: python -X utf8 04_dataset_v2.py
in:    ../../E226_t7_detection_calibration/frame/final_occurrences.csv (E226 frame, unchanged)
       ../results/error_taxonomy.csv, ../results/disagreements_todo.csv (E233)
out:   papers/P23_sima_village_toponyms/data/occurrences_v20261130.csv   all 595 occurrences, E226 code/name beside v2
       papers/P23_sima_village_toponyms/data/daftar_desa_v20261130.csv / .xlsx   village list rebuilt with E226's rules
       ../results/normalisation_check.csv   the normalisation rule against the editors' 37 spelling rows
What changes, and why (each row carries its reason in the output):
  - the 11 E233 disagreements that are not spelling: the editors' reading is taken, except the contested *hulu vanua*
    of TajiGunung#018 and #027, which become '?' (this translator reads a description; other DHARMA translators read a
    name); TajiGunung#019 is the noun inside #018's phrase and becomes N.
  - formula re-check over all 595 rows (2026-11-30): *kinon sumusuka ikanaṁ vanua: vuAra kuṭi i X* occurs once more
    outside the E233 subset, HujungGaluh-Sangsang#002 (parallel edition of Sangsang#003) -> N. The other two formulas
    (*vanua i tpi siriṁ* before a list; *saṁ vanua X*) gave no new case.
Normalised name = the DHARMA editors' conventions read off the 37 spelling rows of E233: anusvāra ṁ -> ṅ, ṅṅ -> ṅ,
sandhi gemination folded (tt -> t), visarga ḥ -> h, each word capitalised; v is kept (the editors write Vuatan, Vugaṅ).
The edition form stays the primary name; the normalised form is for reading and matching.
"""
import collections, csv, importlib.util, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
E226 = ROOT / "experiments/E226_t7_detection_calibration"
OUT = ROOT / "papers/P23_sima_village_toponyms/data"
spec = importlib.util.spec_from_file_location("rec", E226 / "scripts/02_reconcile.py")
rec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rec)  # for nkey, ALIAS and PRIMARY, so v2 keys are built exactly as in E226

CHANGES = {  # occ_id: (code_v2, name_v2 in edition form, reason)
    "INSIDENKDalinan#003": ("N", "", "E233 generic_as_village: kinon sumusuka ikanaṁ vanua: vuAra kuṭi i Dalinan (the kuṭī's place, not the village demarcated)"),
    "INSIDENKHumanding#001": ("N", "", "E233 generic_as_village: vanuA i tpi siriṁ = 'the neighbouring villages', Guntur is the first item of the list"),
    "INSIDENKSangsang#003": ("N", "", "E233 generic_as_village: same formula as Dalinan#003; Hujuṅ Galuh is the kuṭī's place"),
    "INSIDENKTajiGunung#010": ("N", "", "E233 generic_as_village: 'the village upstream of the monastery of Taṅkilan' (described, not named)"),
    "INSIDENKTajiGunung#018": ("?", "hulu vanua", "E233 contested: this translator reads 'the upstream village'; other DHARMA translators (WanuaTengahIII, Sindoro) read Hulu Vanua as a name"),
    "INSIDENKTajiGunung#019": ("N", "", "E233: the second vanuA is the noun inside the phrase hulu vanuA of #018, not a further mention"),
    "INSIDENKTajiGunung#027": ("?", "hulu vanua", "E233 contested, as #018"),
    "INSIDENKLintakan#003": ("Y", "kinaliṁ kabini-hajyan", "E233 boundary: the translator reads two words as the name (Kinaliṅ Kabini-hajyan)"),
    "INSIDENKTulangEr#010": ("Y", "tasikk", "E233 boundary: 'anak' is the next word (native of); translator: Tasik"),
    "INSIDENKLintakan#012": ("Y", "siddhakāryya", "E233 missed_village: translator 'the monastery called Siddhakārya' gives the place a name"),
    "INSIDENKWanuaTengahIII#004": ("Y", "vanua tṅaḥ", "E233 missed_village: saṁ vanuA tṅaḥ = 'from Vanua Tṅah' (place name, not a title)"),
    "INSIDENKHujungGaluh-Sangsang#002": ("N", "", "formula re-check 2026-11-30: same kinon sumusuka ... vuAra kuṭī i Hujuṅ Galuh formula as Sangsang#003 (parallel edition)"),
}


def normalise(name):
    s = (name or "").strip()
    if not s:
        return ""
    s = s.replace("ṁ", "ṅ").replace("Ṁ", "Ṅ")
    s = re.sub(r"ṅṅ+", "ṅ", s)
    s = re.sub(r"([bcdghjklmnprstvyṭḍṇśṣ])\1", r"\1", s)   # sandhi gemination: vuattan -> vuatan
    s = s.replace("ḥ", "h")
    return " ".join(w[:1].upper() + w[1:] for w in s.split())


def main():
    occ = list(csv.DictReader((E226 / "frame/final_occurrences.csv").open(encoding="utf-8")))
    assert len(occ) == 595 and set(CHANGES) <= {r["occ_id"] for r in occ}
    rows = []
    for r in occ:
        code2, name2, why = r["code"], r["name"], ""
        if r["occ_id"] in CHANGES:
            code2, name2, why = CHANGES[r["occ_id"]]
        key2 = rec.ALIAS.get(rec.nkey(name2), rec.nkey(name2)) if name2 else ""
        rows.append({**{k: r[k] for k in ("occ_id", "inscription", "date", "date_src", "region", "watak", "role")},
                     "code_e226": r["code"], "name_e226": r["name"], "code_v2": code2, "name_v2": name2,
                     "name_v2_normalised": normalise(name2), "key_v2": key2, "change_reason": why})
    OUT.mkdir(exist_ok=True)
    with (OUT / "occurrences_v20261130.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Village list, aggregated exactly as E226 02_reconcile.py does, plus the normalised name.
    vil = collections.defaultdict(lambda: dict(sp=collections.Counter(), insc=set(), regions=set(), dates=set(),
                                               wataks=collections.Counter(), roles=collections.Counter(), tdo=True))
    for r in rows:
        if r["code_v2"] != "Y" or not r["key_v2"]:
            continue
        v = vil[r["key_v2"]]
        v["sp"][r["name_v2"]] += 1
        v["insc"].add(r["inscription"])
        v["regions"].add(r["region"])
        v["dates"].add(r["date"])
        if r["watak"]:
            v["wataks"][r["watak"].lower()] += 1
        v["roles"][r["role"]] += 1
        if r["date_src"] != "title":
            v["tdo"] = False
    out = []
    for k, v in sorted(vil.items()):
        name = v["sp"].most_common(1)[0][0]
        out.append({"key": k, "name": name, "name_normalised": normalise(name),
                    "spellings": "; ".join(s for s, _ in v["sp"].most_common()),
                    "n_mentions": sum(v["sp"].values()), "n_inscriptions": len(v["insc"]),
                    "inscriptions": "; ".join(sorted(v["insc"])), "dates": "; ".join(sorted(v["dates"])),
                    "regions": "; ".join(sorted(v["regions"])), "primary": bool(v["regions"] & rec.PRIMARY),
                    "title_dated_only": v["tdo"], "wataks": "; ".join(x for x, _ in v["wataks"].most_common()),
                    "roles": "; ".join(f"{a}:{n}" for a, n in v["roles"].most_common())})
    with (OUT / "daftar_desa_v20261130.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    try:
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "daftar_desa"
        ws.append(list(out[0]))
        for o in out:
            ws.append(list(o.values()))
        ws2 = wb.create_sheet("keterangan")
        for line in __doc__.strip().splitlines():
            ws2.append([line])
        wb.save(OUT / "daftar_desa_v20261130.xlsx")
    except ImportError:
        pass

    # The normalisation rule against the editors' own spellings (E233's 37 spelling rows).
    tax = {r["occ_id"]: r for r in csv.DictReader((HERE / "results/error_taxonomy.csv").open(encoding="utf-8"))}
    dis = {r["occ_id"]: r for r in csv.DictReader((HERE / "results/disagreements_todo.csv").open(encoding="utf-8"))}
    chk = []
    for oid, t in tax.items():
        if t["category"] != "spelling":
            continue
        fn, ref = dis[oid]["frame_name"], dis[oid]["ref_name"]
        chk.append({"occ_id": oid, "edition": fn, "normalised": normalise(fn), "editors": ref,
                    "same": int(normalise(fn).lower() == ref.lower())})
    with (HERE / "results/normalisation_check.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(chk[0]))
        w.writeheader()
        w.writerows(chk)
    v1 = list(csv.DictReader((E226 / "results/t7_village_frame.csv").open(encoding="utf-8")))
    print(f"occurrences changed: {sum(1 for r in rows if r['change_reason'])}; Y v1 {sum(r['code_e226'] == 'Y' for r in rows)}"
          f" -> v2 {sum(r['code_v2'] == 'Y' for r in rows)}")
    print(f"villages v1 {len(v1)} (primary {sum(r['primary'] == 'True' for r in v1)}) -> v2 {len(out)} "
          f"(primary {sum(o['primary'] for o in out)})")
    gone = sorted({r['key'] for r in v1} - {o['key'] for o in out})
    new = sorted({o['key'] for o in out} - {r['key'] for r in v1})
    print("keys gone:", gone, "| keys new:", new)
    print(f"normalisation = editors' spelling in {sum(c['same'] for c in chk)} of {len(chk)} spelling rows")
    for c in chk:
        if not c["same"]:
            print("  differs:", c["edition"], "->", c["normalised"], "| editors:", c["editors"])


if __name__ == "__main__":
    main()
