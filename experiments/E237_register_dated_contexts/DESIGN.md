# E237 — Register pertanggalan radiometrik dari lima jurnal arkeologi Indonesia (fase 2 dari E225) — PRA-REGISTRASI

**Ditulis:** 2026-11-30, sebelum satu dokumen pun diekstraksi dengan skema baru. **Beku saat:** folder ini di-push.
Sesudah itu §2–§7 tidak berubah; penyimpangan dicatat di README dan `docs/JOURNAL.md`.
**Jalur:** 05_archival_nlp (jembatan ke 02 dan 06). **Meneruskan:** E225 (uji coba 15 Okt 2026, vonis LANJUT).
**Keputusan PI:** 2026-11-30, "lakukan rekomendasi 1 dan 2, buat pre riset dulu".

## Ringkasan untuk PI (satu paragraf)

Uji coba E225 membaca 231 dari 1.676 artikel dan menunjukkan bahwa jurnal arkeologi berbahasa Indonesia memuat
pertanggalan radiometrik pra-400 M (±10 catatan sah per 100 artikel acak), tetapi hitungan otomatisnya belum bisa
dipercaya (17 dari 30 benar). E237 menambang **seluruh** 1.676 artikel dengan skema yang diperbaiki, lalu **setiap catatan
yang dihitung dicek tangan ke halaman PDF-nya**. Hasilnya: register terbuka, tiga angka (berapa banyak, berapa yang tak
ada di kompilasi internasional, berapa dari pedalaman vulkanik Jawa), dan ukuran seberapa lengkap registernya. Biaya
≤ USD 10 seluruhnya; tidak ada prosa yang diminta dari PI.

## 1. Pertanyaan

1. **Register.** Berapa pertanggalan radiometrik berbeda dari situs di Indonesia yang tercatat di lima jurnal itu, dan
   berapa di antaranya berujung muda sebelum 400 M?
2. **Cakupan.** Dari yang diukur sendiri oleh tim penulis artikelnya, berapa bagian yang **tidak** ada di kompilasi
   pertanggalan internasional yang bisa diperoleh?
3. **Pedalaman Jawa.** Adakah pertanggalan pra-400 M dari kabupaten/kota tak berpantai di Jawa Tengah, DIY dan Jawa
   Timur yang sudah terbit tetapi terlewat?

Ketiganya pengukuran atas *catatan*, bukan atas tanah. Hasil nol untuk butir 3 hanya berkata tentang apa yang dimuat
lima jurnal ini.

## 2. Korpus (tidak berubah dari E225)

Kerangka OAI-PMH yang dibekukan 2026-10-15 (`../E225_gray_literature_mining/results/frame_oai_20261015.csv`, SHA-256 di
README E225): 1.676 rekaman — *Berkala Arkeologi* 828, *Amerta* 467, *Naditira Widya* 153, *Kalpataru* 125,
*Purbawidya* 103. **Semua** rekaman diproses, termasuk 231 artikel uji coba (diekstraksi ulang dengan skema baru; hasil
uji coba tidak dipakai ulang). Artikel yang terbit sesudah 15 Okt 2026 di luar kerangka.

## 3. Cara kerja

**Langkah 0 — sebelum ekstraksi apa pun (hasilnya dicatat di README, lalu di-push):**
- (a) **Kompilasi pembanding dibekukan.** Dicari dan disimpan dengan SHA-256: basis data radiokarbon arkeologi terbuka
  yang memuat Indonesia; suplemen Cochrane dkk. 2021; ulasan tanggal gua/ceruk di *JIPA*; daftar Bronson & Glover; D2
  Mini-NusaRC milik proyek. Yang tidak terjangkau dicatat sebagai tidak terjangkau. Bila tak satu pun pembanding
  berkode lab diperoleh, pertanyaan 2 dinyatakan **TIDAK DIJALANKAN**.
- (b) **Daftar kabupaten/kota tak berpantai** di Jawa Tengah, DIY dan Jawa Timur disusun dari peta administrasi resmi
  dan dibekukan sebagai berkas.
- (c) **OCR.** Tesseract tidak terpasang di mesin ini (dicek 30 Nov). Bila pada langkah 0 tidak ada alat OCR yang bisa
  dipasang tanpa biaya, dokumen pindaian dicatat sebagai tak terbaca dan dilaporkan (uji coba: 15 %).

**Skema ekstraksi per tanggal** (perbaikan atas E225, dari daftar di README-nya):
`site, country, admin_location, coordinates_as_stated, method, lab_code, age_value, age_error, age_unit` (BP / cal BP /
BC / AD / SM / M / ka / kya), `era` (Masehi / Saka / Hijriah / tak disebut), `range_start, range_end` (bila rentang),
`calibrated_range_as_stated, material, context, own_or_cited` (diukur tim penulis artikel ini, atau dikutip; bila
dikutip: dari siapa), `page, quote`.

**Aturan tetap:**
- Hanya **metode radiometrik** (¹⁴C, AMS, TL, OSL, U-series) yang masuk register. Tahun Saka dan Hijriah bukan
  radiometrik dan tidak masuk.
- **Ujung muda yang dihitung.** Sebuah tanggal "pra-400 M" bila rentang kalibrasi yang dinyatakan penulis berakhir
  sebelum 400 M; bila hanya umur tak terkalibrasi: `age − 2×error ≥ 1750 BP`. Tanpa galat dan tanpa rentang: tidak
  dihitung, dicatat terpisah. Di sekitar ambang: "dekat batas", tidak dihitung. (Sama dengan E225 versi ketat.)
- **Hanya situs di Indonesia.** `country` selain Indonesia disaring; yang tak jelas dicek tangan.
- **Penjaga kutipan** seperti E225: `quote` harus ditemukan verbatim di teks dokumen dan angka umur ada di dalamnya.
- **De-duplikasi:** kode lab dinormalkan (huruf besar, tanpa spasi dan tanda hubung); kode yang berbeda satu digit
  dibaca tangan; tanpa kode lab: situs + umur + galat.
- **Model:** DeepSeek seperti E225, suhu 0; model yang benar-benar melayani dicatat per panggilan; batas keluaran
  dinaikkan dan dokumen panjang dipotong per halaman supaya tidak terpotong.

**Pemeriksaan tangan (pengendali = Claude; terhadap halaman PDF, bukan terhadap teks ekstraksi):**
- **100 %** catatan yang masuk hitungan utama (pra-400 M, situs Indonesia).
- Catatan radiometrik lain (lebih muda atau jauh lebih tua): sampel acak **100** (seed 20261130) untuk presisi.
- **Kelengkapan (recall):** **60** dokumen terbaca diambil acak dari kerangka (seed 20261130). Semua tanggal
  radiometrik di dalamnya didaftar oleh pembacaan kedua yang terpisah dari pipeline (agen pembaca lain yang tidak
  melihat keluaran pipeline, lalu dicek pengendali). Recall = bagian dari daftar itu yang ditemukan pipeline.

## 4. Yang dilaporkan

- R1: jumlah tanggal radiometrik berbeda yang terverifikasi, situs Indonesia, ujung muda sebelum 400 M; per pulau/
  provinsi; diukur sendiri vs dikutip. Juga jumlah di jendela 800 SM–600 M (deskriptif).
- R2: dari R1 yang diukur sendiri, bagian yang tidak ditemukan di kompilasi pembanding (cocok kode lab; bila tanpa kode:
  situs + umur + galat). Dilaporkan per kompilasi, dengan daftar kompilasi yang benar-benar diperoleh.
- R3: catatan R1 dari Jawa Tengah, DIY, Jawa Timur, satu per satu, dengan kabupatennya; hitungan di kabupaten/kota
  tak berpantai menurut berkas langkah 0(b).
- Presisi sampel 100; recall sampel 60; jumlah dokumen tak terbaca; biaya; penyimpangan.

## 5. Aturan keputusan (ditetapkan sekarang)

| Hasil | Definisi | Akibat |
|---|---|---|
| **SUCCESS** | recall ≥ 0,80 **dan** semua catatan R1 lolos cek tangan | register dinyatakan lengkap untuk lima jurnal ini; PI memutuskan deposit Zenodo |
| **PARTIAL** | recall 0,50–0,79 | register diterbitkan sebagai tidak lengkap, dengan recall-nya; R2 dan R3 dilaporkan dengan peringatan |
| **FAILED** | recall < 0,50 | pipeline tidak layak sebagai register; dilaporkan sebagai kegagalan metode |

**Aturan untuk R3 (pedalaman Jawa).** Hasil "0" hanya **informatif** bila kanal pelaporannya terbukti bekerja:
pipeline harus menemukan **≥ 5 tanggal radiometrik berbeda dari gua-gua Gunung Sewu** (Pacitan, Gunungkidul,
Wonogiri), wilayah yang diketahui punya banyak situs bertanggal. Bila kontrol positif ini gagal, R3 dicatat **TIDAK
INFORMATIF**, apa pun hitungannya. Bila R3 > 0, setiap catatan dibaca penuh dan dilaporkan apa adanya; itu calon kasus
pertama untuk pertanyaan yang diparkir (H1b), bukan bukti.

## 6. Yang tidak bisa dikatakan eksperimen ini

- Lima jurnal bukan seluruh literatur abu-abu: laporan Balai, tesis dan prosiding tidak termasuk.
- "Tidak ada di kompilasi internasional" hanya sejauh kompilasi yang diperoleh; itu bukan klaim "baru bagi ilmu".
- Tanggal yang dikutip ulang antar-artikel bisa lolos de-duplikasi bila kode labnya tak dicetak.
- Pemeriksa tangannya AI. Halaman PDF tiap catatan dirujuk supaya manusia bisa mengulang pemeriksaannya.

## 7. Biaya, hak, keluaran

- **Biaya:** DeepSeek ≤ USD 10 total untuk E237 (uji coba: USD 0,47 untuk 231 artikel). Berhenti bila batas tercapai.
- **Hak:** PDF dan teks disimpan lokal (`data/raw/e225_corpus/`, di-gitignore). Repo memuat fakta, rujukan dan kutipan
  pendek (≤ 300 karakter) per catatan.
- **Keluaran:** `results/register_radiometric.csv` (semua catatan terverifikasi) · `results/register_pre400.csv` ·
  `results/coverage_vs_compilations.csv` · `results/precision_sample.csv` · `results/recall_sample.csv` ·
  `results/unread_documents.csv` · `results/llm_usage.csv` · README dengan hasil.
- **Deposit Zenodo** adalah keputusan PI sesudah hasil; bukan bagian eksperimen.

## 8. Penggunaan AI

Ekstraksi oleh model bahasa (DeepSeek); pemeriksaan, pembacaan kedua untuk recall dan penulisan oleh Claude. Tidak ada
manusia ahli yang memeriksa. Dinyatakan di setiap keluaran.
