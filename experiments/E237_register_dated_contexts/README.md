# E237: Register pertanggalan radiometrik dari lima jurnal arkeologi Indonesia (fase 2 dari E225)

**Status:** PRE-REGISTERED (DESIGN.md, 2026-11-30) — **langkah 0 selesai 2026-11-30**; ekstraksi belum dijalankan.
**Line:** 05_archival_nlp (jembatan ke 02_taphonomy, 06_thesis) · **Meneruskan:** E225 (uji coba, LANJUT)

**Hypothesis:** lima jurnal arkeologi BRIN memuat register pertanggalan radiometrik awal yang bisa diekstraksi dengan
kelengkapan (recall) ≥ 0,80, dan sebagian dari tanggal yang diukur sendiri oleh penulisnya tidak ada di kompilasi
internasional.

**Method:** `DESIGN.md` — seluruh kerangka 1.676 artikel; skema ekstraksi yang diperbaiki; penjaga kutipan verbatim;
de-duplikasi kode lab; cek tangan 100 % untuk catatan pra-400 M; sampel presisi 100 dan sampel recall 60 yang
ditetapkan lebih dulu; kontrol positif Gunung Sewu untuk hasil "pedalaman Jawa".

**Data used:** kerangka OAI E225 (2026-10-15); PDF jurnal (lokal, tidak di repo); kompilasi pembanding yang dibekukan
pada langkah 0 (di bawah).

## Langkah 0 (DESIGN §3), 2026-11-30 — dicatat sebelum ekstraksi apa pun

### (a) Kompilasi pembanding — `00b_freeze_compilations.py` → `results/step0_compilations.csv`

Berkas disimpan lokal di `data/raw/e237_compilations/` (di-gitignore); repo memuat URL, lisensi dan SHA-256.

| ID | Kompilasi | Status | Kode lab (kira-kira) |
|---|---|---|---|
| C1 | Cochrane, Rieth & Filimoehala 2021, *PLoS ONE* 16(6): e0251407, berkas S1 (CC BY 4.0) | BEKU | ±168 |
| C2 | Kaharudin, Alifah, Ramadhan & Kealy 2020, *JIPA* 44: 80–112, Tabel 1, 99 situs gua/ceruk (CC BY 3.0) | BEKU | ±57 (tidak semua tanggal berkode) |
| C3 | Bronson & Glover 1984, "A List of Southeast Asian Radiocarbon Dates, Part 1: Indonesia", *SPAFA Digest* 5(2) | BEKU | ±70 |
| C3b | Bronson & Glover 1984, *Indonesia Circle* 12(34): 37–44 (versi yang dikutip C2: 65 catatan) | TIDAK TERJANGKAU (paywall) | — |
| C4 | D2 Mini-NusaRC v3 (proyek ini), 80 situs | BEKU | 0 — dicocokkan lewat situs + umur + galat |
| C5 | XRONOS, ekspor penuh `data.csv` (314.832 tanggal) | **tidak ada satu pun catatan Indonesia** (kode negara maupun kotak koordinat) | — |
| C6 | p3k14c (Bird dkk. 2022) | TIDAK BERLAKU: penyusunnya menyatakan Asia Tenggara kosong | — |
| C7 | Pacific Archaeology Radiocarbon Database (Bickler dkk. 2025) | TIDAK DIBEKUKAN: Oseania; menyatakan sebagian besar Asia Tenggara tidak termasuk; hanya penampil ArcGIS daring | — |

Tiga pembanding berkode lab diperoleh (C1–C3), jadi **pertanyaan 2 dijalankan**. Hasil sampingan yang sudah merupakan
temuan tentang catatan: basis data kronometrik global terbuka XRONOS (314.832 tanggal) tidak memuat satu pun tanggal
dari Indonesia, dan p3k14c tidak mencakup Asia Tenggara. Kompilasi yang ada untuk Indonesia adalah tabel di
dalam artikel.

Catatan: tidak diperiksa apakah C3 sama isinya dengan C3b. Lapisan teks C3 memuat salah baca OCR (`1-9891` untuk
`I-9891`); normalisasi kode lab saat pencocokan harus menanganinya.

### (b) Kabupaten/kota tak berpantai — `00_landlocked_kabupaten.py` → `results/step0_landlocked_kabupaten.csv`

Sumber: batas ADM2 geoBoundaries (sumber BPS/WFP/OCHA, sudah di `data/sources.md`) dan kode/nama Kepmendagri 2025.
Metode utama: panjang batas bersama dengan cincin luar gabungan semua poligon ADM2 (garis pantai peta administrasi);
berpantai bila ≥ 0,5 km. Pengecekan: jarak ke garis pantai Natural Earth 1:50m.

- **36 dari 78** kabupaten/kota tak berpantai: Jawa Tengah 18, DIY 2, Jawa Timur 16.
- Dua metode sepakat pada 77 unit. Satu beda: Kota Probolinggo (17,7 km pantai di peta administrasi; 1,27 km dari garis
  Natural Earth). Itu kota pelabuhan di Selat Madura; garis Natural Earth yang kasar yang salah. Peta administrasi yang
  menentukan, sesuai DESIGN.
- SHA-256 berkas keluaran: `008e48889ac274c1ec8e6a9e96a1fb329c2fa848fc3230a147e71e078c4675d1`.
- Kontrol positif Gunung Sewu (Pacitan, Gunungkidul, Wonogiri) ketiganya berpantai; itu tidak mengubah apa pun, karena
  kontrol positif dihitung terpisah dari R3.

### (c) OCR

`rapidocr` 3.4.2 (onnxruntime, model PP-OCR) ternyata sudah terpasang; gratis, tanpa unduhan biner. Diuji pada
`amerta_15029.pdf` (salah satu dari 35 pindaian uji coba), halaman 2 pada 200 dpi: teks Indonesia terbaca bersih (situs
Limbasari, Purbalingga), ±10–14 detik per halaman di CPU. **Keputusan (sesuai DESIGN 0(c)): dokumen pindaian di-OCR,
tidak dicatat sebagai tak terbaca.** Penjaga kutipan berjalan pada teks OCR; cek tangan tetap terhadap gambar halaman PDF.
Perkiraan beban: bila 15 % dari 1.676 dokumen adalah pindaian (laju uji coba), ±250 dokumen, beberapa ribu halaman,
beberapa jam CPU; dijalankan di latar belakang.

## Pipeline (2026-11-30)

Skrip `01_download.py` → `02_text_ocr.py` → `03_llm_extract.py` → `04_verify_classify.py` → `05_samples.py`. Uji asap
pada 4 dokumen uji coba: 42 catatan, 0 gagal penjaga kutipan, model yang melayani `deepseek-flash`, USD 0,023.
Prefilter dikalibrasi pada korpus uji coba: mengirim 37 % teks, kehilangan 3 dari 296 halaman tanggal radiometrik.

## ⏸ Ekstraksi DITAHAN (PI, 2026-11-30)

PI: "jangan jalankan deepseek sekarang, untuk pembacaan ntar kita pikirkan mana yg murah, pakai haiku atau pakai
deepseek". Unduhan dan OCR (tanpa model bahasa) tetap jalan. `03_llm_extract.py` menolak berjalan tanpa `--go`.

Bahan untuk keputusan (perkiraan dari korpus uji coba, belum dari korpus penuh): ±1.800 potongan teks, ±7–8 juta token
masukan dan ±1–1,5 juta token keluaran. DeepSeek V4.1-Flash dengan tarif Oktober: ±USD 3–4; saldo 30 Nov USD 5,79.
Tarif Haiku belum dicek; dicek dari dokumentasi resmi saat keputusan diambil, bukan dari ingatan.

**Bila Haiku yang dipilih**, itu penyimpangan dari DESIGN §3 ("Model: DeepSeek seperti E225") dan dicatat di sini
sebelum run. Akibat yang harus dinyatakan: (1) model pengekstraksi dan pemeriksa (Claude) berasal dari keluarga yang
sama, jadi keterpisahan pemeriksaan melemah. Penjaga kutipan dan aturan klasifikasi di skrip tidak berubah. (2) Pembaca
kedua untuk sampel recall juga harus berbeda dari pengekstraksi: bila ekstraksi oleh Haiku, pembaca recall bukan Haiku.

## Berikutnya

1. Unduhan dan OCR selesai → `02_text_ocr.py` tanpa `--shard` untuk `text_log.csv` penuh.
2. Keputusan PI: DeepSeek atau Haiku → dicatat di atas → `03_llm_extract.py --go`.
3. `04`, `05`, lalu cek tangan, sampel presisi, pembacaan recall, R2 dan R3.

**Result:** — (belum dijalankan)

**Conclusion:** —

**AI use:** ekstraksi oleh DeepSeek; pemeriksaan dan penulisan oleh Claude; tanpa pemeriksa manusia (DESIGN §8).
Langkah 0 seluruhnya oleh Claude (pencarian sumber, skrip, keputusan yang tercatat di atas).
