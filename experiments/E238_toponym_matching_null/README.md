# E238: Mencocokkan nama desa prasasti dengan nama desa sekarang, dengan uji pembanding

**Status:** PRE-REGISTERED (DESIGN.md, 2026-11-30) — **langkah 0 selesai 2026-11-30**, dengan satu penyimpangan (D1);
pencocokan belum dijalankan.
**Line:** 05_archival_nlp (utama), 04_language_text · **Memperdalam:** P23 · **Bila berhasil membuka:** E226

**Hypothesis:** nama desa dalam prasasti abad ke-8–10 dari Kedu dan Prambanan–Mataram lebih sering cocok (dengan
aturan ejaan dan bunyi yang ditetapkan lebih dulu) dengan nama desa di wilayah temuannya sendiri daripada di dua
wilayah Jawa pembanding yang sama besar; dan untuk ≥ 30 nama ada satu calon lokasi yang tidak muncul di pembanding.

**Method:** `DESIGN.md` — 170 nama; wilayah sendiri 2.276 desa; dua wilayah pembanding berukuran sama; umpan dengan
suku kata diacak; tiga tingkat kecocokan deterministik; uji tanda eksak; 11 identifikasi terbit hanya sebagai cek.

**Data used:** kerangka nama E226; gazetir Kepmendagri 2025 (di repo). Nama tingkat dusun: dicoba, tidak dipakai
(langkah 0 di bawah).

## Langkah 0 (DESIGN §2), 2026-11-30 — dicatat sebelum pencocokan apa pun

### Pembanding K1 dan K2 — `scripts/01_build_controls.py`

| | Kabupaten | Pool desa/kel. | Diambil (seed 20261130) | SHA-256 |
|---|---|---|---|---|
| K1 | Ngawi, Magetan, Madiun, Ponorogo, Nganjuk, Kediri, Tulungagung, Blitar, **Trenggalek, Bojonegoro** | 2.699 | 2.276 | `17bb37fda699128a677b6f7eb1a7bb240bbc994924a1ad1a6d722d5acf3e9ae7` |
| K2 | Pati, Rembang, Blora, Jepara, Kudus, Grobogan, Demak, **Tuban, Lamongan** | 2.653 | 2.276 | `f8fc3e9660370c34de6be72b1dd128840b37d20960e78a338cb38852a430c8db` |

Wilayah sendiri (zone = frame): 2.276, SHA-256 berkas `924b881c…` (keluaran E226). Sumber: SHA-256 `c4c3396d…`.

### D1 — penyimpangan: daftar kabupaten di DESIGN terlalu pendek

Daftar di DESIGN §2 hanya memuat 2.112 desa (K1) dan 1.851 desa (K2), keduanya di bawah 2.276, jadi aturan "ambil
sampai ≥ 2.276" tidak bisa dipenuhi. Ini salah hitung saat desain, ketahuan di langkah 0 sebelum pencocokan apa pun.
Tambalan (ditetapkan sebelum pencocokan; tercatat di kepala skrip): tiap daftar diperpanjang dengan kabupaten yang
berbatasan dengan bloknya, berjarak ≥ 60 km dari wilayah sendiri dan zona penyangga E226 (jarak dari poligon
geoBoundaries), dan tidak dipakai pembanding lain:
- K1 + Trenggalek (61,5 km), Bojonegoro (63,3 km).
- K2 + Tuban (83,9 km), Lamongan (134,7 km): pita pantai utara diteruskan ke Jawa Timur, sebab di Jawa Tengah
  tidak ada lagi kabupaten tetangga yang jauh (Kendal masuk zona penyangga; Sragen, Karanganyar, Wonogiri bersentuhan
  dengan wilayah sendiri atau penyangganya; Pacitan hanya 7,1 km).
Akibatnya K2 bukan lagi murni "pantai utara Jawa Tengah". Aturan keputusan (§5) dan ukuran (2.276) tidak berubah.

### Nama tingkat dusun — `scripts/00_hamlet_probe.py` → `results/step0_hamlet_density.csv`

Aturan sebanding, ditulis di skrip sebelum hitungan dilihat: kerapatan (nama per desa/kelurahan kabupaten wilayahnya)
K1 dan K2 masing-masing harus 0,67–1,5 kali wilayah sendiri.

| Sumber | Sendiri (nama/desa) | K1 (rasio) | K2 (rasio) | Sebanding? |
|---|---|---|---|---|
| OpenStreetMap, place = hamlet / isolated_dwelling / neighbourhood | 3.249 (1,43) | 1.299 (0,34) | 2.045 (0,54) | tidak |
| GeoNames, kelas P | 19.024 (8,36) | 13.152 (0,58) | 10.393 (0,47) | tidak |

Kedua sumber jauh lebih rapat di wilayah sendiri (Yogyakarta dan sekitarnya dipetakan lebih rinci). Uji pada sumber
itu akan memberi wilayah sendiri lebih banyak kecocokan kebetulan. **Jadi uji hanya dijalankan di tingkat desa**, dan
ini dinyatakan dalam hasil. Catatan untuk nanti (tidak dijalankan): uji tingkat dusun dengan nama wilayah sendiri
di-subsampel sampai kerapatannya sama.

## Berikutnya

`scripts/02_match.py` (kunci banding T1–T3, umpan) dan `scripts/03_test.py` (O1–O4, uji tanda), lalu hasil.

**Result:** — (belum dijalankan)

**Conclusion:** —

**AI use:** desain dan skrip oleh Claude; pencocokan deterministik; tanpa pemeriksa manusia (DESIGN §8).
