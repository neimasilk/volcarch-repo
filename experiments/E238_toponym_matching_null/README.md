# E238: Mencocokkan nama desa prasasti dengan nama desa sekarang, dengan uji pembanding

**Status:** **FAILED (NEGATIVE menurut aturan §5)** — 2026-11-30. Langkah 0 dengan satu penyimpangan (Dev-1); uji tingkat
desa saja. Hasil informatif negatif: lihat Result.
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

### Dev-1 — penyimpangan: daftar kabupaten di DESIGN terlalu pendek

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

## Run (2026-11-30, sesudah langkah 0 di-push `3be943f`)

`scripts/02_match.py` → `results/matches.csv`, `results/decoys.csv`; `scripts/03_test.py` → `results/summary.json`,
`results/candidates_G.csv`, `results/o4_identifications.csv`.

Catatan pelaksanaan (bukan penyetelan; tertulis di kepala `02_match.py`): "diakritik dilepas" juga mencakup ə→e dan
ṇ→n yang tidak disebut di daftar; aspirat ejaan prasasti (*bh*) dibiarkan karena aturan 6 hanya untuk nama sekarang;
nama dengan beberapa ejaan cocok bila salah satu ejaannya cocok; suku kata untuk umpan dipotong secara mekanis.

**Result:**

| Ukuran (170 nama primary) | Wilayah sendiri | K1 | K2 |
|---|---|---|---|
| O1, ≥ 1 kecocokan T1 | 4 (2,4 %) | 9 (5,3 %) | 8 (4,7 %) |
| O1, ≥ 1 kecocokan T1∪T2 | **7 (4,1 %; CI 1,2–7,1 %)** | **12 (7,1 %; CI 3,5–11,2 %)** | **12 (7,1 %)** |
| O1, ≥ 1 kecocokan T1∪T2∪T3 | 25 (14,7 %) | 29 (17,1 %) | 26 (15,3 %) |

- **Uji tanda (T1∪T2):** terhadap K1, hanya-sendiri 3 vs hanya-pembanding 8 (keduanya 4), p satu sisi = 0,97; terhadap
  K2 sama persis, p = 0,97. Nama prasasti **tidak** lebih sering cocok di wilayah temuannya sendiri.
- **O2:** rata-rata kecocokan umpan di wilayah sendiri 0,021 per nama; kecocokan nama asli 0,053. Nama asli lebih
  sering cocok daripada susunan bunyi acak, tetapi sama seringnya di mana saja di Jawa: itu tanda kata Jawa yang
  lazim dipakai sebagai nama tempat (Kandangan, Binangun, Guntur, Parang, Bungur), bukan tanda kesinambungan lokasi.
- **O3:** |G| = 1 (*rasuk* → Desa Rasukan, Kec. Ngombol, Purworejo; rata-rata umpan 0,59, jadi lemah pun).
- **O4 (cek):** dari 13 kunci yang punya identifikasi terbit (11 nama primary), tak satu pun punya calon tingkat desa
  yang sama dengan tempat di literatur. Sebagian besar identifikasi itu menunjuk dusun/kampung (Meteseh, Dumpoh, Ijo,
  Cepit) atau memerlukan perubahan bunyi besar, persis seperti diperkirakan DESIGN §6.
- 96 nama non-primary: 3 punya kecocokan T1∪T2 di wilayah sendiri (dilaporkan, tanpa uji).

**Verdict (aturan §5): NEGATIVE.** Pencocokan nama tingkat desa dengan aturan ejaan dan bunyi ini tidak lebih baik
dari kebetulan; arahnya bahkan terbalik (lebih banyak kecocokan di pembanding, meski tidak bermakna). E226 tetap
terparkir. Untuk P23: "lokasi adalah leher botol" kini punya ukuran — 4 % nama punya padanan nama desa di wilayahnya
sendiri, lebih rendah dari 7 % di wilayah Jawa yang jauh.

**Conclusion:** Nama desa prasasti abad ke-8–10 tidak bertahan sebagai nama desa sekarang di wilayah temuannya dalam
kadar yang bisa dibedakan dari kebetulan, pada tingkat desa dan dengan aturan sederhana ini. Hasil ini tidak berkata
apa-apa tentang tingkat dusun (sumbernya tidak sebanding, langkah 0) atau tentang perubahan bunyi besar. Langkah
berikut yang masuk akal (tidak dijalankan, tidak dijanjikan): uji tingkat dusun dengan GeoNames yang di-subsampel
sampai kerapatannya sama di tiga wilayah. Bagi program "tafonomi catatan" ini satu ukuran lagi tentang penyaringan:
catatan administratif modern (daftar desa Kemendagri) tidak membawa jejak nama sīma pada tingkat yang terdeteksi.

**AI use:** desain dan skrip oleh Claude; pencocokan deterministik; tanpa pemeriksa manusia (DESIGN §8).
