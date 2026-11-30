# E238 — Mencocokkan nama desa prasasti dengan nama desa sekarang, dengan uji pembanding — PRA-REGISTRASI

**Ditulis:** 2026-11-30, sebelum pencocokan apa pun dengan aturan di bawah. **Beku saat:** folder ini di-push. Sesudah
itu §2–§6 tidak berubah; penyimpangan dicatat di README dan `docs/JOURNAL.md`.
**Jalur:** 05_archival_nlp (utama), 04_language_text. **Memperdalam:** P23 (nama desa dalam prasasti sīma abad ke-8–10).
**Bila berhasil membuka:** E226 (uji "seberapa sering desa prasasti juga tercatat secara arkeologis"), yang terparkir
sejak 2 Okt karena baru 11 nama yang lokasinya pernah diidentifikasi.
**Keputusan PI:** 2026-11-30, "lakukan rekomendasi 1 dan 2, buat pre riset dulu".

## Ringkasan untuk PI (satu paragraf)

P23 menemukan bahwa membaca nama desa dari prasasti itu mudah, tetapi menentukan lokasinya macet: dari 266 nama,
tidak satu pun sama persis dengan nama desa di kabupaten temuannya. E238 mencoba pencocokan yang sadar ejaan dan bunyi
(v→w, ṁ→ng, hilangnya h, awalan ng-, dan seterusnya). Bahayanya jelas: nama desa Jawa berulang di mana-mana, jadi
kecocokan bisa kebetulan. Karena itu ukurannya bukan "berapa yang cocok", melainkan **berapa lebih sering nama-nama itu
cocok di wilayah temuannya sendiri daripada di wilayah Jawa lain yang jauh**. Bila tidak lebih sering, pencocokan nama
tidak lebih baik dari kebetulan, dan itu pun hasil yang berguna bagi P23. Biaya nol; tanpa model bahasa; tanpa prosa PI.

## 1. Pertanyaan

Apakah nama desa dalam prasasti abad ke-8–10 dari Kedu dan Prambanan–Mataram lebih sering cocok dengan nama desa di
wilayah temuannya sendiri daripada dengan nama desa di wilayah pembanding yang sama besar? Dan untuk berapa nama bisa
diajukan satu calon lokasi yang kecocokannya tidak bisa dijelaskan oleh kebetulan?

## 2. Data (semuanya sudah ada di repo)

- **Nama prasasti:** `../E226_t7_detection_calibration/results/t7_village_frame.csv`, 266 nama. Uji dijalankan pada
  **170 nama "primary"** (dari prasasti berwilayah temuan Kedu atau Prambanan–Mataram). 96 lainnya dilaporkan terpisah,
  tanpa uji.
- **Wilayah sendiri:** 2.276 desa/kelurahan ber-`zone = frame` di
  `data/processed/gazetteer/desa_kedu_mataram_buffer_2025.csv` (Bantul, Gunungkidul, Klaten, Kulon Progo, Magelang,
  Purworejo, Sleman, Temanggung, Wonosobo, Kota Magelang, Kota Yogyakarta).
- **Wilayah pembanding**, dibangun dari sumber yang sama (`data/raw/gazetteer/kemendagri_wilayah_2025_cahyadsn.sql`):
  - **K1 (Jawa Timur bagian barat):** kabupaten diambil berurutan — Ngawi, Magetan, Madiun, Ponorogo, Nganjuk, Kediri,
    Tulungagung, Blitar — sampai jumlah desa/kelurahannya mencapai 2.276 atau lebih; lalu diambil acak tepat 2.276
    (seed 20261130).
  - **K2 (pantai utara Jawa Tengah):** dengan aturan yang sama — Pati, Rembang, Blora, Jepara, Kudus, Grobogan, Demak.
  Ukuran dibuat sama karena peluang cocok naik bersama jumlah nama.
- **Umpan (decoy):** tiap nama prasasti diacak urutan suku katanya, 100 kali (seed 20261130), lalu dicocokkan ke
  wilayah sendiri. Ini mengukur kecocokan yang lahir dari bentuk bunyi saja.
- **11 identifikasi terbit** (`../E226_t7_detection_calibration/frame/identifications_I1.csv`) hanya dipakai sebagai
  **cek**, bukan untuk menyetel aturan. Perancang sudah melihat daftar itu (antara lain mantyāsiḥ → Meteseh,
  hijo → Ijo); aturan di §3 diambil dari padanan ejaan dan bunyi yang umum, tidak disetel agar kasus itu lolos, dan
  kasus seperti Meteseh memang tidak akan lolos.

**Langkah 0 (sebelum pencocokan; dicatat lalu di-push):** K1 dan K2 dibangun dan dibekukan (SHA-256). Dicoba pula
memperoleh nama tingkat **dusun/kampung** dari sumber terbuka yang sama untuk ketiga wilayah (data tempat OpenStreetMap;
GeoNames). Bila diperoleh dengan kerapatan yang sebanding di ketiga wilayah, uji diulang di tingkat dusun dan dilaporkan
terpisah. Bila tidak, uji hanya di tingkat desa, dan itu dinyatakan.

## 3. Aturan pencocokan (deterministik; ditetapkan sekarang)

Kedua sisi diubah menjadi **kunci banding**:
1. huruf kecil; diakritik dilepas: ā→a, ī→i, ū→u, ṅ→ng, ṁ→ng, ñ→ny, ś/ṣ→s, ṭ→t, ḍ→d, r̥→re; ḥ dibuang;
2. v→w; b dan w dianggap satu kelas;
3. spasi dan tanda hubung dibuang; bentuk ulang digabung (kavuṁ-kavuṁ → kawungkawung);
4. *h* awal pada nama prasasti dibuang; *ng* awal sebelum vokal pada nama sekarang dibuang (hijo ↔ Ngijo/Ijo);
5. *a* dan *o* di akhir kata dianggap sama;
6. pada nama sekarang, ejaan lama disamakan: dh→d, th→t.

**Tingkat kecocokan:**
- **T1** — kunci sama sesudah aturan 1–6.
- **T2** — kunci sama sesudah juga (a) membuang kata penunjuk pada nama sekarang: Lor, Kidul, Wetan, Kulon, Tengah, Gede,
  Cilik, Besar, Kecil dan angka romawi; (b) membuang akhiran *-an* dan imbuhan *ka-…-an*, *pa-…-an* pada nama sekarang.
- **T3** — sesudah aturan T2, jarak sunting 1 pada kunci sepanjang ≥ 6 huruf, dengan i~e dan u~o dianggap sama.

Tidak ada pembuangan kata kepala (Karang-, Sumber-, Kali-, Wono- …): itu membuka terlalu banyak kecocokan semu.

## 4. Yang diukur

- **O1:** bagian dari 170 nama yang punya ≥ 1 kecocokan di wilayah sendiri, di K1 dan di K2, per tingkat (T1; T1∪T2;
  T1∪T2∪T3), dengan selang kepercayaan bootstrap atas nama.
- **O2:** untuk tiap nama, rata-rata jumlah kecocokan umpannya di wilayah sendiri (harapan kebetulan dari bentuk bunyi).
- **O3 — calon yang bisa dipertahankan:** nama dengan **tepat satu** kecocokan T1 atau T2 di wilayah sendiri, **tanpa**
  kecocokan T1/T2 di K1 maupun K2, dan kunci sepanjang ≥ 5 huruf. Jumlahnya disebut |G|.
- **O4 (cek):** dari 11 nama beridentifikasi terbit, berapa yang calonnya sama dengan tempat yang disebut literatur.

## 5. Aturan keputusan (ditetapkan sekarang)

Uji utama pada T1∪T2: tiap nama diberi tanda "cocok di wilayah sendiri" dan "cocok di pembanding". Pasangan yang
berbeda (hanya-sendiri vs hanya-pembanding) diuji dengan uji tanda eksak satu sisi, terhadap K1 dan terhadap K2.

| Hasil | Definisi | Akibat |
|---|---|---|
| **SUCCESS** | lebih sering cocok di wilayah sendiri daripada di K1 **dan** K2 (p ≤ 0,01 masing-masing) **dan** \|G\| ≥ 30 | daftar calon diserahkan ke E226; PI memutuskan amandemen E226 (tingkat identifikasi baru "cocok aturan, dengan laju kebetulan terukur") dan mengisi N_ref serta m |
| **PARTIAL** | lebih sering cocok di wilayah sendiri (p ≤ 0,01 terhadap keduanya), tetapi \|G\| < 30 | sinyal nyata tetapi terlalu sedikit untuk E226; dilaporkan; tingkat dusun menjadi langkah berikut |
| **NEGATIVE** | tidak lebih sering cocok di wilayah sendiri terhadap salah satu pembanding | pencocokan nama tingkat desa tidak lebih baik dari kebetulan; temuan P23 ("lokasi adalah leher botol") kini punya ukuran |

T3 dilaporkan, tidak dipakai untuk keputusan.

## 6. Yang tidak bisa dikatakan eksperimen ini

- **Calon bukan identifikasi.** Nama yang bertahan belum tentu tempat yang sama: desa berpindah, nama dipakai ulang.
- Wilayah sebuah nama adalah wilayah **temuan prasastinya**, bukan letak desa yang disebut; sebagian desa mungkin jauh
  dari batunya.
- Sebagian besar identifikasi terbit menunjuk **dusun atau kampung**, yang tidak ada di daftar desa. Uji tingkat desa
  bisa meleset justru di situ.
- Aturan bunyi di §3 sengaja sederhana. Perubahan besar (mantyāsiḥ → Meteseh) tidak tertangkap. Hasil negatif berkata
  tentang aturan ini, bukan tentang semua cara pencocokan.
- Tidak ada ahli epigrafi yang memeriksa; dinyatakan di setiap keluaran.

## 7. Keluaran dan biaya

`scripts/01_build_controls.py`, `02_match.py`, `03_test.py` · `results/controls_K1.csv`, `controls_K2.csv` (dengan
SHA-256) · `results/matches.csv` (nama × tingkat × wilayah × calon) · `results/candidates_G.csv` ·
`results/summary.json` · README dengan hasil. Biaya: USD 0 (tanpa model bahasa). Waktu: satu sampai dua sesi.

## 8. Penggunaan AI

Desain, skrip dan penulisan oleh Claude. Pencocokan sendiri deterministik dan bisa diulang siapa pun dari skripnya.
