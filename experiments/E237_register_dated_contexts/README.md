# E237: Register pertanggalan radiometrik dari lima jurnal arkeologi Indonesia (fase 2 dari E225)

**Status:** SUCCESS (tipis; 2026-12-22): recall 0,81 [0,66; 0,95], presisi 95 %, 169 tanggal pra-400 M. Baca "Hasil akhir" sebelum mengutip.
Pra-registrasi 2026-11-30 (DESIGN.md), amandemen A1–A4 2026-12-22.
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

## Amandemen dan catatan korpus, 2026-12-22 — ditulis sebelum ekstraksi apa pun

**A1. Sampel recall ditambah 60 dokumen dari strata "tanda kuat".** Ditemukan saat tinjauan ME#21.
- **Masalah.** Pada lengan acak uji coba E225, 40 catatan radiometrik ada di 11 dari 120 dokumen. Jadi 60 dokumen acak
  (DESIGN §3) hanya memuat ±19 tanggal (90 %: 5–37). Simulasi (gagal-temu mengelompok per dokumen): bila recall
  sebenarnya 0,65, peluang hasil ≥ 0,80, yaitu SUCCESS palsu, ±21 %; bila sebenarnya 0,90, peluang gagal ±14 %.
- **Perbaikan.** Dokumen terbaca dibagi dua strata dengan regex pada teks, tanpa keluaran model (`05_samples.py`,
  `STRONG`: angka ± galat dengan satuan umur, kode lab, atau nama metode). Diambil **60 lagi** dari strata kuat (seed
  20261222). Simulasi: SUCCESS palsu turun ke ±1 %, gagal pada recall 0,90 ke ±1 %. Di sekitar 0,80 vonisnya tetap
  untung-untungan (±50 %), berapa pun ukuran sampelnya; karena itu selang 90 % selalu dilaporkan.
- **Penduga.** Recall = (D_k·r_k + D_l·r_l)/(D_k + D_l). r_k dari 60 dokumen strata kuat; r_l dari dokumen strata lemah di
  dalam 60 dokumen acak yang asli; D = perkiraan jumlah tanggal tiap strata (rata-rata per dokumen sampel × jumlah
  dokumen strata). Selang 90 % dari bootstrap per dokumen. Bila strata lemah dalam sampel tak memuat tanggal, recall =
  r_k, dan itu dinyatakan.
- **Yang tidak berubah:** ambang DESIGN §5 (0,80 dan 0,50), sampel acak 60 yang asli (angkanya tetap dilaporkan
  sendiri), pembaca kedua yang terpisah dari pipeline, dan pembacaan dokumen utuh tanpa prefilter.
- **Batas:** jumlah tanggal per dokumen dalam simulasi berasal dari keluaran pipeline E225, bukan dari pembacaan manusia.

**Korpus.** Hitungan memakai pola judul (cover, preface, appendix dan sejenisnya), jadi perkiraan.

| Jurnal | Rekaman | Artikel | Artikel dengan PDF |
|---|---|---|---|
| *Berkala Arkeologi* | 828 | 645 | 641 |
| *Amerta* | 467 | 307 | 301 |
| *Naditira Widya* | 153 | 105 | 104 |
| *Kalpataru* | 125 | 125 | **20** |
| *Purbawidya* | 103 | 101 | 101 |
| **Jumlah** | **1.676** | **1.283** | **1.167** |

- "1.676 artikel" di DESIGN berarti 1.676 **rekaman**; 393 di antaranya bukan artikel. Kerangkanya tidak diubah.
- **Lubang *Kalpataru*.** 105 artikelnya tidak punya galley; 17 halaman yang diperiksa (15 di antaranya acak)
  semuanya dialihkan ke laman login. Statusnya di
  `download_log.csv` ("no galley") menyesatkan. Login tidak ditembus. Register berlaku untuk empat jurnal plus sebagian
  kecil *Kalpataru*, dan recall hanya berlaku untuk dokumen yang terbaca. Pengisian dari salinan terbuka yang sah =
  langkah terpisah sesudah hasil.
- Tanpa PDF di portal juga: *Situs Liangan: ragam data, kronologi, dan aspek keruangan* (Berkala Arkeologi, DOI
  10.30883/jba.v35i1.37) dan artikel Gua Lawa, Ponorogo (*Amerta*). Keduanya relevan untuk R3; dicari terpisah.
- **Teks penuh selesai 22 Des, 12.02 WIB (`results/text_log.csv`):** 1.546 dokumen, 0 galat; 1.160 dari lapisan teks, 386
  lewat OCR; **1.366 terbaca**. Ke-180 yang tak terbaca hanya 1–3 halaman. Menurut judulnya 172 sampul, prakata atau
  sejenisnya; delapan sisanya dilihat teksnya satu per satu dan juga sampul atau halaman judul. Jadi 1.167 di tabel atas
  masih memuat delapan sampul, dan **semua 1.159 artikel ber-PDF yang tersisa terbaca**.
- Dalam artikel OCR, 27 halaman (22 artikel) nyaris tanpa teks; tidak diperiksa apakah itu foto atau gagal baca. Urutan
  baca OCR per kolom dapat memecah tabel selebar halaman; kerugiannya terukur di uji recall.
- Log disusun dari enam pecahan paralel (`--shard i/6`) yang digabung menurut urutan `download_log.csv`; isinya sama dengan
  satu run tanpa `--shard`. Log lintasan OCR disimpan: `text_log_firstpass_20261130.csv`, `text_log_secondpass_20261222.csv`.
- **XRONOS** dicek ulang dengan kotak koordinat lebih lebar: dua baris yang jatuh di dalamnya adalah Port Essington,
  Australia. Tidak ada baris berkode ID; 41 baris tanpa negara maupun koordinat, 15 yang dilihat bukan Indonesia.

**Model.** Nama `deepseek-chat` tidak ada lagi di halaman model DeepSeek; skrip kini memakai `deepseek-flash` (dilayani
V4.1-Flash-1214). Keluaran uji asap 30 Nov dipindah ke `results/smoke_20261130/` supaya tidak bercampur versi: keempat
dokumennya diekstraksi ulang.

**Karya sejenis.** Proyek "Tegiszhol" (calgacus.srht.site/tegiszhol, dibaca 22 Des) menambang tanggal radiokarbon dari
jurnal berbahasa Rusia dan Kazakh dengan LLM. Menurut halamannya ia belum mengukur recall, dan tumpang tindih dengan basis
data global "not yet tested". Rujukan wajib untuk naskah apa pun dari E237; metodenya sendiri bukan kebaruan kita.

## ▶ Keputusan model: DeepSeek (PI, 2026-12-22)

PI: "silahkan, ya deepseek". Ekstraksi memakai `deepseek-flash`, sesuai DESIGN §3; tidak ada penyimpangan model. Dijalankan
sesudah amandemen A1 di-push. Bagian di bawah ini adalah catatan penahanan sampai keputusan itu.

**Percobaan pertama, 22 Des 11.45 WIB: 0 panggilan.** Akun DeepSeek menjawab 402, saldo USD 0,00 (30 Nov: USD 5,79; E237
sendiri memakai USD 0,023). Menunggu isi ulang oleh PI.

**Saldo diisi PI 22 Des siang (USD 9,99).** Uji empat dokumen lalu dijalankan; temuannya di bawah.

## Setelan model: tanpa mode berpikir (A2, 2026-12-22, sebelum ekstraksi korpus)

**Masalah.** Pergantian nama `deepseek-chat` → `deepseek-flash` pagi harinya mengubah setelan tanpa disadari:
`deepseek-flash` berpikir secara bawaan, dan dalam mode itu `temperature` diabaikan (dokumentasi DeepSeek, dibaca 22 Des).
Uji asap 30 Nov tidak memuat token berpikir. DESIGN §3 menetapkan "DeepSeek seperti E225, suhu 0".

**Uji** (`a2_effort_test.py`, `a2_compare.py`; 13 potongan dari empat dokumen uji asap; gabungan semua run: 60 tanggal berbeda):

| Setelan | Tanggal berbeda | Kutipan ada di teks | Halaman benar | Biaya 13 potongan, tarif sibuk |
|---|---|---|---|---|
| tanpa berpikir, run 1 / run 2 | 46 / 47 | 47/47 · 48/48 | 47/47 · 48/48 | USD 0,024 / 0,026 |
| berpikir "low" | 52 | 53/53 | 46/53 | USD 0,090 |
| berpikir "high" (bawaan) | 56 | 57/57 | 45/57 | USD 0,090 |

- Ke-25 tanggal ber-galat (±) di tabel laboratorium ditemukan oleh semua setelan.
- Selisihnya terutama satu potongan (pendahuluan `purbawidya_78`): enam tanggal kutipan tanpa nama metode, yang dijawab
  kosong oleh kedua run tanpa berpikir. Sebagian tambahan mode berpikir di luar lingkup ("abad 2 M").
- Mode berpikir menukar nomor halaman cetak dengan penanda halaman PDF pada sebagian rekaman.

**Keputusan:** setelan pra-registrasi dipakai (`reasoning_effort: none`, suhu 0). **Akibat yang dinyatakan:** tanggal yang
dikutip di pendahuluan tanpa nama metode bisa terlewat; uji recall mengukurnya. Lintasan kedua dengan mode berpikir (perkiraan
± USD 4,4 di jam murah) hanya boleh ditambahkan sebagai amandemen **sebelum** pembacaan recall, bukan sesudah melihat hasilnya.
Empat dokumen uji ini ditandai bila terpilih dalam sampel recall. Keluaran uji: `results/smoke_20261222/`.

## Ekstraksi korpus dan penjaga kutipan (A3, 2026-12-22)

**Ekstraksi selesai 22 Des, ± 12.33 WIB:** 1.284 potongan, semua terjawab utuh (0 terpotong, 0 rusak, 0 token berpikir);
1.009 rekaman mentah. Biaya menurut tarif sibuk USD 1,33; dijalankan di jam murah, jadi kira-kira separuhnya.

**Masalah.** Penjaga kutipan `04` membandingkan kutipan dengan teks sesudah merapikan spasi saja. Lapisan teks PDF dan OCR
sering kehilangan spasi dan tanda ±, sehingga kutipan yang benar ikut gugur: 120 dari 1.009.

**Uji** (`a3_guard_check.py`): dibandingkan pada huruf dan angka saja, berurutan, **87 dari 120 ada di teksnya**. Kontrol
negatif: 0 dari 1.009 kutipan cocok dengan artikel lain yang diacak.

**Amandemen, ditulis sesudah ekstraksi, sebelum pemeriksaan tangan dan sebelum sampel recall diundi:**
- Penjaga memakai perbandingan huruf dan angka; kolom `quote_match` mencatat mana yang lolos. Syarat angka tetap.
- Kandidat pra-400 yang masih gugur (14, umumnya baris tabel yang dirapikan model) dilihat di halaman PDF; hanya masuk bila
  tanggalnya memang tercetak.
- Arahnya menaikkan recall, jadi **recall dilaporkan menurut kedua penjaga** (lama dan A3).

| Hitungan otomatis (belum hasil) | Penjaga lama | A3 |
|---|---|---|
| Rekaman gugur | 139 | 53 |
| Radiometrik terverifikasi | 687 | 762 |
| Kandidat pra-400 berbeda, Indonesia | 203 | 215 |

**Pemeriksaan tangan** (`06_handcheck_packs.py`): 215 + 14 kandidat dibaca terhadap gambar halaman PDF oleh agen pembaca
(Claude), dengan 12 rekaman pengecoh yang satu angkanya diubah, untuk mengukur ketelitian pembaca. Pengendali memeriksa ulang.

## Ekstraksi ditahan 30 Nov – 22 Des (riwayat)

PI: "jangan jalankan deepseek sekarang, untuk pembacaan ntar kita pikirkan mana yg murah, pakai haiku atau pakai
deepseek". Unduhan dan OCR (tanpa model bahasa) tetap jalan. `03_llm_extract.py` menolak berjalan tanpa `--go`.

Bahan untuk keputusan (perkiraan dari korpus uji coba, belum dari korpus penuh): ±1.800 potongan teks, ±7–8 juta token
masukan dan ±1–1,5 juta token keluaran. DeepSeek V4.1-Flash dengan tarif Oktober: ±USD 3–4; saldo 30 Nov USD 5,79.
Tarif Haiku belum dicek; dicek dari dokumentasi resmi saat keputusan diambil, bukan dari ingatan.

**Diperbarui 2026-12-22 (beban diukur dari teks, tarif dari halaman resmi):** 1.231 potongan, ±3,9 juta token masukan, dari
1.280 dokumen terbaca. Keluaran diperkirakan 0,5–0,9 juta token. **Akhir, sesudah OCR selesai:** 1.284 potongan dari 715
dokumen yang memuat pola tanggal, ±4,1 juta token masukan; perkiraan biaya di bawah tetap. Strata A1: 176 dari 1.366
dokumen terbaca bertanda kuat.

| Pilihan | Tarif per juta token (masuk / keluar) | Perkiraan seluruhnya |
|---|---|---|
| DeepSeek Flash, di luar jam sibuk | USD 0,15 / 0,60 | ± USD 1 |
| DeepSeek Flash, jam sibuk (Senin–Jumat 08–11 dan 13–17 WIB) | USD 0,30 / 1,20 | ± USD 2,5 |
| Claude Haiku 5.5 (prompt ≤ 100 ribu token; Batch −50 %) | USD 0,10 / 0,50 | ± USD 1–2 (token berpikir ikut dihitung) |

Haiku memerlukan kunci API Anthropic, yang tidak ada di `.env`. **Saran Claude: DeepSeek**, di luar jam sibuk.

**Bila Haiku yang dipilih**, itu penyimpangan dari DESIGN §3 ("Model: DeepSeek seperti E225") dan dicatat di sini
sebelum run. Akibat yang harus dinyatakan: (1) model pengekstraksi dan pemeriksa (Claude) berasal dari keluarga yang
sama, jadi keterpisahan pemeriksaan melemah. Penjaga kutipan dan aturan klasifikasi di skrip tidak berubah. (2) Pembaca
kedua untuk sampel recall juga harus berbeda dari pengekstraksi: bila ekstraksi oleh Haiku, pembaca recall bukan Haiku.

## Berikutnya

1. ✅ Unduhan, OCR dan `text_log.csv` penuh (22 Des).
2. ✅ Keputusan PI: DeepSeek. ⏸ `03_llm_extract.py --go` menunggu isi ulang saldo.
3. `04`, `05`, lalu cek tangan, sampel presisi, pembacaan recall, R2 dan R3.

## A4. Lintasan kedua dengan GLM (2026-12-22), ditulis sebelum dijalankan dan sebelum sampel recall diundi

**Keputusan PI:** lintasan kedua dengan mode berpikir disetujui ("ya semua"), lalu dialihkan dari DeepSeek ke langganan GLM (z.ai);
DeepSeek hanya cadangan bila kuota GLM habis. Lintasan kedua DeepSeek belum sempat berjalan.

**Cara** (`03b_glm_extract.py`): 1.284 potongan dan perintah yang sama; satu kalimat ditambahkan ("Return the JSON object only"). Model
`glm-5.3-flash` pada setelan bawaannya. Ketentuan z.ai membatasi kuota langganan pada alat yang didukung, tidak untuk skrip yang memanggil API.
Jadi tiap potongan dibaca lewat Claude Code dengan peluncur milik PI, tanpa alat apa pun. Dokumentasinya tidak menyebut mode `-p`.

**Uji 13 potongan** (dibandingkan dengan tabel A2; `results/smoke_20261222/`): GLM bawaan 54 tanggal berbeda, semua kutipan ada di teks,
keenam tanggal pendahuluan `purbawidya_78` ditemukan. GLM "low" 46 dan melewatkan satu potongan. `glm-5.4` tidak selesai dalam batas
waktu uji (sampai 261 detik per potongan) dan tidak dinilai.

**Aturan yang ditetapkan sekarang:**
- Register = **gabungan** kedua lintasan. Penjaga kutipan A3, aturan kelas dan penggabungan berlaku sama untuk keduanya.
- Kandidat pra-400 yang baru diperiksa ke gambar halaman seperti yang pertama, dengan pengecoh baru.
- Sampel presisi 100 diambil dari gabungan. Sampel recall tetap menurut benih yang sudah ditetapkan.
- **Recall dilaporkan tiga kali:** lintasan 1 dengan penjaga lama · lintasan 1 dengan A3 · gabungan dengan A3. **Vonis memakai yang
  ketiga**; dua yang lain menunjukkan apa jadinya tanpa amandemen.

## Hasil sementara cek tangan (2026-12-22) — recall dan presisi BELUM ada, jadi belum ada vonis

**Ketelitian pembaca.** Lima agen (Claude Sonnet) membaca 241 rekaman terhadap gambar halaman: **12 dari 12 pengecoh tertangkap**,
semuanya dengan angka aslinya. Pengendali memeriksa ulang 24 rekaman acak yang dinyatakan benar: umur dan galat 24/24 cocok. (24 itu
diambil dari halaman yang teksnya bisa dicari; lima pindaian yang terundi dilewati, jadi pindaian belum terwakili.)

**229 kandidat sungguhan:** 207 cocok di semua kolom, 22 salah di salah satu kolom (nama situs, ujung rentang, rentang hunian
dibaca sebagai rentang kalibrasi), 0 tidak ada di halamannya.

**R1 sementara: 162 tanggal berbeda** (`results/register_pre400.csv`; pengelompokan tangan di `handcheck_groups.txt`, 12
rekaman dikeluarkan dengan alasan di `handcheck_excluded.txt`):

| Tanda | Jumlah | Arti |
|---|---|---|
| ok | 147 | tanggal laboratorium dari konteks manusia atau arkeologi |
| doubt | 8 | halamannya tidak menjelaskan apa yang ditanggali |
| soil | 4 | sampel tanah Liangan; tidak menanggali hunian |
| fossil | 3 | teras fosil Ngandong |

- Ke-147 tanggal "ok" berasal dari 78 nama situs. 146 dari 162 juga lolos penjaga kutipan lama.
- Hanya 46 dari 162 tercetak dengan kode laboratorium **di halaman yang dibaca** (bagian lain artikelnya tidak dicari).
- 34 tanggal berasal dari penelitian artikel itu sendiri menurut pembaca; sisanya dikutip atau tidak jelas.

**R3 sementara (pedalaman Jawa Tengah, DIY, Jawa Timur).** Kontrol positif lulus: 22 tanggal dari Gunung Sewu (syarat ≥ 5).
Di kabupaten tak berpantai ada delapan tanggal "ok" dari empat situs: Gua Kidang, Blora (4) · Gua Lawa, Ponorogo (2) · Ponjen,
Purbalingga (3570 ± 210 BP) · Liangan, Temanggung (234 ± 50 M).
- **Liangan bukan temuan baru dan belum membuktikan hunian** (ledger C037). Arang kayu, kotak U15T35, tanpa kode lab dan tanpa
  uraian konteks; sumbernya laporan 2016 yang tak terbit, dikutip Riyanto 2017 (hlm. 145). Empat tanggal pra-400 lainnya dari situs itu
  sampel tanah. Untuk 2231 ± 25 BP, Noerwidi 2016 (hlm. 94–95) sendiri menduga rangka abad ke-9–10 dikubur ulang di tanah yang
  lebih tua; gambar di halaman yang sama mencetak 2251 ± 25.
- Gua Kidang dan Gua Lawa adalah gua, bukan permukaan yang tertimbun endapan gunung api.

**Batas.** Provinsi dan kabupaten sebagian berasal dari pengetahuan pembaca, bukan dari halaman. Tanggal yang sama dengan
cetakan berbeda digabung, jadi 162 cenderung hitungan bawah. Angka ini bisa bertambah dari lintasan kedua (A4).

## Pembacaan recall (2026-12-22): daftar acuan terkunci, angka sementara

Sampel diundi dengan benih yang sudah ditetapkan: 60 acak dan 60 tanda kuat, 116 dokumen berbeda, 1.747 halaman. Sepuluh pembaca Sonnet yang
terpisah membaca teks lengkap, dengan gambar halaman untuk tanggal dan tabel, tanpa akses ke folder ini (`RECALL_READING.md`). Hasilnya
156 baris kelas A, 158 B, 35 C. Delapan baris kelas A di luar Indonesia, jadi penyebutnya **148**. Pengendali memeriksanya tanpa melihat keluaran
pipeline (`recall_controller_check.txt`), lalu daftar itu di-push (572060c) sebelum dibandingkan.

| Lintasan 1 saja (DeepSeek) | ditemukan | recall tertimbang | selang 90 % |
|---|---|---|---|
| penjaga lama | 110 dari 148 | 0,67 | 0,53–0,82 |
| penjaga A3 | 118 dari 148 | 0,72 | 0,57–0,87 |

**Sementara:** vonis memakai gabungan dengan lintasan GLM (A4). Yang terlewat terutama tanggal tanpa ±, rentang abad, dan lima tanggal yang hanya ada
di gambar (tidak mungkin terbaca dari teks).

## Hasil akhir (2026-12-22): vonis

**Lintasan kedua (GLM, A4).** 1.284 dari 1.284 potongan terbaca, tanpa biaya tambahan di luar langganan (setara ± USD 1,75 menurut harga daftar). Tiga
potongan ditolak karena batas permintaan dan terbaca oleh proses kedua, yang membaca dari ujung lain daftar dengan model dan perintah yang sama.
Dari gabungan muncul 49 rekaman yang belum pernah diperiksa. Dua pembaca memeriksanya terhadap gambar halaman: 8 dari 8 pengecoh tertangkap, tidak
ada tanggal karangan. Hasil penggabungan tangan: **7 tanggal baru**; sisanya duplikat, rentang hunian, abad yang terbaca sebagai tahun, atau 12 sampel tanah alami.

| Yang diukur | Hasil |
|---|---|
| **Recall gabungan** (menentukan vonis) | **0,81** tertimbang, selang 90 % **0,66–0,95**; 133 dari 148 tanggal |
| … tanpa sepuluh baris yang umurnya bertumpu pada beberapa metode | 0,83 (0,67–0,97); 127 dari 138 |
| … hanya 60 dokumen acak, tanpa bobot | 31 dari 34 |
| … hanya umur BP pra-400 | 0,75 (0,51–1,00); 65 dari 71 |
| Recall DeepSeek saja, penjaga lama / A3 | 0,69 / 0,74 |
| Recall GLM saja | 0,75 |
| **Presisi** (100 rekaman di luar daftar pra-400) | tanggal dan situs benar **95 dari 100** (selang 95 %: 89–98); semua kolom benar 86 (78–92); pengecoh 6 dari 6 |
| **R1** | **169** tanggal pra-400 M berbeda, semuanya dicek ke halaman; **153** dari konteks manusia, 81 nama situs; 9 ragu, 4 tanah, 3 fosil |
| **R2** | dari 34 tanggal konteks manusia yang diukur tim artikelnya sendiri, **0** ditemukan di empat kompilasi pembanding |
| **R3** | sembilan tanggal di kabupaten tak berpantai, dari empat situs: Gua Kidang (5), Gua Lawa (2), Ponjen, Liangan; kontrol Gunung Sewu 23 |

**Vonis menurut aturan DESIGN §5: SUCCESS, tetapi tipis.** Tiga hal harus selalu disebut bersamanya:
1. Selangnya memuat 0,80. A1 sudah mencatat sebelumnya bahwa di sekitar ambang vonisnya untung-untungan.
2. Ambang terlampaui hanya berkat amandemen: lintasan 1 saja 0,69–0,74 (PARTIAL).
3. Skrip pencocokan semula memberi 0,793 (PARTIAL). Skrip itu tidak bisa membaca angka satu atau dua digit ("abad 1 SM – 3 M"). Karena itu
   ke-148 baris dicocokkan ulang dengan membaca, oleh agen yang tidak tahu hasil skrip, jumlah, maupun ambang (`recall_audit.csv`). Selisihnya tiga
   pasangan yang sama persis (Segaran II, Batujaya, Punjulharjo), dan tidak ada pasangan yang dibatalkan.

**Akibatnya untuk kata-kata:** register ini **tidak disebut lengkap**. Rumusannya: "perkiraan kelengkapan 0,81 (selang 90 % 0,66–0,95)".

**Yang terlewat** (15): lima tanggal yang hanya ada di gambar; tanggal tanpa ± atau hanya berupa abad; dan kutipan yang gagal di penjaga. Pada strata lemah
seluruh perkiraan bertumpu pada satu dokumen dengan dua tanggal di gambar (`amerta_3166`), yang keduanya terlewat.
**Pembaca independen** tidak melewatkan satu pun dari 146 tanggal pipeline di dokumen sampel (dicocokkan menurut angka).

**Batas R2.** "Tidak ada di empat kompilasi" bukan "baru bagi ilmu". C1 hanya memuat situs tembikar awal, C2 hanya sebagian tanggal per gua, C3 terbit
1984, C4 milik proyek ini dan tanpa kode lab. Dari semua 153 tanggal, 27 ada di sana. Tanggal tanpa kode dicocokkan menurut umur, galat dan situs.
**Rilis (2026-12-22, disetujui PI; belum terbit).** Folder `release/`: empat tabel dan README berbahasa Inggris, dibangun oleh `15_release.py`;
isian formulir di `release/ZENODO_METADATA.md`. Pemeriksaan sebelum rilis menemukan **satu tanggal salah**: Gua Selabe tertulis 4620±290, bacaan
satu artikel; dua artikel lain dan C2 mencetak 4520±290. Sudah diperbaiki (jumlah tetap 169; yang ada di kompilasi menjadi 27, semula 26). Variasi cetak
antarartikel kini tampil di kolom `readings_as_printed`. Diketahui belum masuk: 2770±120 BP, Telling. Panningnge ditemukan pipeline tetapi
kutipannya gagal di penjaga, jadi tetap dihitung "terlewat" dalam recall. Kutipan dan koordinat sengaja tidak dirilis.

**Jendela 800 SM–600 M** (deskriptif): ± 180 tanggal menurut hitungan otomatis, belum digabung tangan.

**Result:** SUCCESS yang tipis: recall 0,81 (0,66–0,95), presisi 95 %, 169 tanggal pra-400 M.

**Conclusion:** dua model bahasa yang murah, dengan penjaga kutipan dan cek halaman, bisa membuat register pertanggalan yang dapat ditelusuri dari jurnal
Indonesia. Kelengkapannya tidak cukup pasti untuk menyimpulkan apa pun dari ketiadaan tanggal. **H1b tetap parkir:** register ini tidak menguji penimbunan.

**AI use:** ekstraksi oleh DeepSeek dan GLM; pemeriksaan, pembacaan recall dan penulisan oleh Claude (pembaca: Sonnet); tanpa pemeriksa manusia (DESIGN §8).
Langkah 0 seluruhnya oleh Claude (pencarian sumber, skrip, keputusan yang tercatat di atas).
