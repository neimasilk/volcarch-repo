# Sesi 9 — Introduction, Conclusions, abstrak — lembar fakta untuk PI (30 Nov 2026)

**Aturan (C093, C098, tidak berubah):** butir, angka dan pertanyaan saja — tidak ada kalimat siap pakai. Bapak
**mengucapkan (`/voice`) atau mengetik mentah** langsung ke Claude Code, tanpa AI lain di tengah. Bahasa lisan, salah
ucap, tanpa tanda baca, "[isi angkanya]" — semua tidak masalah; kerapian bahasa Inggris datang dari terjemahan.
Yang harus milik Bapak: **isi tiap kalimat dan urutannya**. Jangan membuka teks Inggris yang sekarang saat mendikte.

Angka di lembar ini: `revision_ammo/verify_k1_numbers.py` dijalankan ulang 30 Nov — **39 cek, 0 gagal**.

**Panjang:** naskah 11.410 dari 11.500. Tiap potongan **tidak boleh lebih panjang** dari batas di kolom "≤".
Lebih pendek selalu boleh.

---

## 0. Peta kepengarangan (apa yang sudah tulisan Bapak, apa yang belum)

| # | Tempat (tex v0.4) | Sekarang tulisan siapa | Yang diminta dari Bapak | ≤ kata |
|---|---|---|---|---|
| I1 | §1 pembuka, 2 kalimat pertama (l. 75–76) | Claude (v0.2) | tulis | 66 |
| — | §1 pembuka, 3 kalimat berikutnya (l. 77–79) | **Bapak** (passage 4, 22 Okt) | baca ulang → "terima" / ubah | — |
| I2 | §1.1 paragraf 1 (l. 83–86) | Claude (v0.2) | tulis | 112 |
| I3 | §1.1 paragraf 2 + kalimat penunjuk ke Tabel 1 (l. 88–94) | Claude (v0.2) | tulis | 140 |
| I4 | Tabel 1 "Key terms" (l. 104–115) | **Bapak** (passage 5, 22 Okt) — **kecuali** anak kalimat angka situs bersih di baris "Seed ensemble" (Claude, 2 Nov, V4) | baca ulang; baris "Seed ensemble" → ucapkan ulang bagian angkanya | — |
| I5 | §1.2 empat alasan situs tidak tercatat (l. 126–137) | Claude (v0.2) | tulis | 121 |
| I6 | §1.3 paragraf 1, kalimat 1–2 (l. 142–143) | **Bapak** (passage 8A) | baca ulang | — |
| I6 | §1.3 paragraf 1, kalimat 3–4 (l. 144–145) | **campuran**: kalimat Bapak 22 Okt yang diubah Claude untuk K1 (2 Nov) + proposisi miring dari v0.2 | tulis ulang dua kalimat ini | 110 |
| — | §1.3 kalimat "no interior optimum" (l. 147) | **Bapak** (passage 6) | baca ulang → "terima" / ubah | — |
| I7 | §1.3 paragraf literatur (l. 149–154) | Claude (v0.2) | tulis | 186 |
| I8 | §1.3 kalimat tiga studi terapan (l. 156) | Claude (22 Okt, C076) | tulis | 42 |
| I9 | §1.3 "tiga kontribusi" (l. 158–161) | Claude (v0.2) | tulis | 146 |
| I10 | §1.4 wilayah studi (l. 165–168) | Claude (v0.2) | tulis | 119 |
| I11 | Caption Gambar 1 (l. 173) | Claude (2 Nov, C091) | tulis | 46 |
| C1 | Conclusions paragraf 1 (l. 772–777) | Claude (22 Okt + K1 2 Nov) | tulis | 234 |
| C2 | Conclusions paragraf 2 (l. 779–781) | Claude | tulis | 83 |
| A | Abstrak (l. 55–66) | Claude | tulis | 300 (batas jurnal; sekarang 281) |

Total yang ditulis: Introduction ≈ 990 kata, Conclusions ≈ 320, abstrak ≈ 280.

---

## I1 — Pembuka (2 kalimat sebelum pertanyaan penelitian Bapak)

- Fungsi: konteks sebelum kalimat Bapak "Changing how background points are selected …".
- Butir yang sekarang ada di sana (pilih, buang, atau ganti):
  - catatan arkeologi Jawa dibentuk oleh pelestarian dan penemuan, bukan hanya oleh perilaku bermukim;
  - peta situs tidak lengkap, mengikuti riwayat survei;
  - vulkanisme aktif / endapan tefra dapat mengubur permukaan lama;
  - akibat untuk komputasi: label pseudo-absence berisik; validasi menggelembung kalau ketergantungan spasial salah ditangani.
- Pertanyaan: mengapa pemodelan permukiman di Jawa Timur sulit **menurut Bapak**? Apa yang perlu diketahui pembaca
  JCAA sebelum sampai ke pertanyaan penelitian?
- ⚠ Jangan menjanjikan temuan soal penguburan vulkanik — naskah ini tidak mengklaimnya (§3.9–§3.10).

## I2 — §1.1 paragraf 1: apa itu model presence–background

| Fakta | Sitasi yang sekarang dipakai |
|---|---|
| Model belajar dari presensi yang diketahui + titik latar yang mewakili lingkungan yang tersedia; hasilnya permukaan kesesuaian | — |
| Dipakai luas di ENM/SDM | Elith et al. 2006; Phillips et al. 2006 |
| Dipakai di pemodelan prediktif arkeologi | Verhagen & Whitley 2012; Kvamme 2006 |
| Peka terhadap bias pemilihan sampel, terutama bila latar tidak melalui proses pengamatan yang sama dengan presensi | Phillips et al. 2009; Araújo & Guisan 2006; Wisz & Guisan 2009; Lobo et al. 2010 |
| Koreksi baku untuk data bias survei = target-group background (TGB): titik latar diambil dari area yang mungkin terjangkau survei | Phillips et al. 2009 |

- Pertanyaan: bagaimana Bapak menjelaskan model ini dan TGB kepada arkeolog yang bukan pemodel?
- Sebut sitasi dengan nama saja ("Elith 2006"); kuncinya saya pasang.

## I3 — §1.1 paragraf 2: mengapa evaluasinya sulit

| Fakta | Sitasi |
|---|---|
| Model dinilai dengan validasi silang; titik negatif uji diambil dari distribusi latar yang sama dengan latihan | — |
| Dua desain latar yang masing-masing dinilai pada latarnya sendiri → perbandingannya tidak sah: desain yang latarnya lebih mudah dipisahkan dari presensi tampak lebih baik | — (ini inti makalah) |
| Pembagian acak latih/uji melebih-lebihkan kinerja bila pengamatan mengelompok secara spasial | Hijmans 2012; Roberts et al. 2017 |
| Validasi silang berblok spasial adalah koreksi yang dianjurkan | Valavi et al. 2019 |
| Blok spasial menentukan **di mana** lipatan berada, bukan **dari latar mana** titik negatif uji diambil — yang kedua inilah pokok makalah | — |
| Tabel 1 mendefinisikan istilah kunci | Tabel 1 |

- Pertanyaan: di titik mana tepatnya perbandingan dua desain menjadi tidak adil, dengan kata-kata Bapak?

## I4 — Tabel 1 (tulisan Bapak 22 Okt): baca ulang

- Dua belas baris; semuanya terjemahan teks Bapak, **kecuali** di baris "Seed ensemble": angka situs bersih
  ditambahkan Claude pada 2 Nov.
- Fakta baris itu: dua ensembel lima-seed tanpa seed bersama → Jaccard **0,76–0,86** (378 catatan), **0,70–0,77**
  (161 situs bersih); dua seed tunggal **0,55–0,70** (378 catatan). Sumber: E236 `summary_full.json` /
  `summary_clean.json` bagian F; E221 `e221_turnover_pairs.csv`.
- Yang diminta: ucapkan ulang definisi "seed ensemble" dengan ketiga angka itu (atau tanpa angka — angkanya ada di §3.3 dan §3.8).

## I5 — §1.2: empat alasan sebuah situs tidak ada di catatan

- Empat mekanisme (isi daftar sekarang): (1) lingkungannya tidak cocok — tidak pernah dihuni; (2) belum disurvei;
  (3) terkubur; (4) hancur.
- Makalah ini hanya memodelkan (1). Tiga lainnya kerangka tafsir, bukan keluaran model.
- Akibat: skor rendah tidak membedakan "tidak pernah dihuni" dari "terkubur/hancur"; skor tinggi tidak menyatakan ada situs.
- Bagian ini dirujuk dari Diskusi Bapak (§4.3, "Low suitability does not mean …") — jadi isinya harus tetap ada.
- Pertanyaan: Bapak mau tetap daftar bernomor, atau satu paragraf?

## I6 — §1.3 paragraf 1, kalimat 3–4 (versi 22 Okt Bapak sudah tidak cocok dengan K1)

- Kalimat Bapak 22 Okt berbunyi: kenaikan itu artefak evaluasi. Sejak E236 (K1) itu hanya benar untuk 378 catatan.
- Fakta yang harus termuat:
  - pada **378 catatan terkompilasi**, bagian kenaikan yang dikaitkan dengan desain latar tidak bertahan pada latar
    evaluasi bersama: redesain **−0,014** (§3.2);
  - langkah terakhir (hybrid) lebih tinggi **hanya** pada latarnya sendiri;
  - langkah-langkah TGB sebelumnya **tidak tereproduksi** (jangan sebut "artefak" untuk TGB — C084);
  - pada **161 situs bersih** redesain yang sama memberi **+0,051** — dibahas di §3.3;
  - kesimpulan terbatas: penilaian kinerja bergantung pada latar evaluasi; desain latar tidak dapat dibandingkan
    kecuali latar evaluasinya tetap; kriteria pada latar sendiri tidak punya optimum di dalam rentang.
- Kalimat 1–2 (MaxEnt sebagai pembanding; "ladder" 0,659 → 0,751, satu penurunan di E009) tetap tulisan Bapak.

## I7 — §1.3 paragraf literatur: apa yang sudah diketahui

| Sumber | Apa yang ditunjukkannya (butir) |
|---|---|
| Lobo, Jiménez-Valverde & Real 2008 | AUC tidak sebanding antar model yang luas/latar evaluasinya berbeda |
| Barve et al. 2011 | area yang dapat diakses spesies (M); cara menentukannya memengaruhi model dan evaluasinya |
| Hijmans 2012 | susunan spasial latar terhadap presensi menggelembungkan AUC validasi silang; kalibrasi dengan model nol |
| Warren & Seifert 2011; Radosavljevic & Anderson 2014 | kriteria pemilihan model yang dihitung dalam satu latar bukan penunjuk andal untuk kemampuan transfer |
| Guillera-Arroita et al. 2015; Lobo et al. 2010 | metrik diskriminasi menjawab pertanyaan yang lebih sempit daripada yang dituntut penerapan |
| Phillips et al. 2009 | koreksi target-group itu baku |
| Barbet-Massin et al. 2012; Senay et al. 2013 | pilihan pseudo-absence mengubah kinerja yang dilaporkan |
| Banks et al. 2006 | eco-cultural niche modelling (SDM masuk ke arkeologi) |
| Yaworsky et al. 2020; Howey et al. 2016; Noviello et al. 2018 | prediksi sebaran situs arkeologi dengan MaxEnt |
| Franklin 2009 | buku rujukan metodologi |

- Pesan paragraf sekarang: masalah keluarga ini **sudah mapan** di bidang tetangga; kontribusi kita ada **di dalam**
  literatur ENM, bukan di sampingnya.
- Pertanyaan: mana dari sumber ini yang menurut Bapak paling dekat dengan temuan kita, dan apa bedanya dengan kita?
- Sumber yang tidak Bapak sebut akan saya tanyakan: dibuang dari daftar pustaka, atau tetap?

## I8 — §1.3: tiga studi terapan (C076; paket bacaan `READING_PACK_LINE156_20261102.md`)

| Sumber | Fakta (dicek di teks 20 Okt, `REFERENCE_FIX_20261020.md` §2) |
|---|---|
| Castiello & Tonini 2021 (JCAA) | Random Forest, permukiman Romawi, Kanton Zürich; 227 presensi; CV spasial 5 lipatan; AUC 0,71 (semua variabel) dan 0,72 (enam terpenting); penulisnya menyebut "acceptable" / "fair" |
| Wang, Shi & Oguchi 2023 | Jepang (1.367 makam) dan Shaanxi (200 situs); AUC uji rata-rata 0,82–0,90 (model mereka), MaxEnt 0,79–0,87 |
| Comer et al. 2023 | cara mengambil sampel untuk latih/uji mengubah kinerja terukur (sel acak > leave-one-site-out; autokorelasi spasial) — hanya klaim sempit ini yang terverifikasi |

- Comer et al. paling dekat dengan argumen kita (desain evaluasi mengubah angka).

## I9 — §1.3: kontribusi makalah

- Tiga butir yang sekarang diklaim (pertahankan, kurangi, atau urutkan ulang):
  1. perbandingan dijalankan utuh pada satu dataset: desain sama, lipatan sama, dinilai pada latar sendiri **dan**
     latar bersama → artefaknya **diukur**, bukan diperdebatkan (§3.2);
  2. kriteria yang dioptimalkan pemodel (AUC pada latar sendiri) **tidak punya optimum di dalam rentang** (§3.4);
     klaim "kami tidak mengetahui pengukuran serupa" — Bapak mau mempertahankannya?
  3. besarnya: inflasi (≈ +0,04 sampai +0,05 AUC; +0,037 pada 378 catatan, +0,041 pada 161 situs, +0,047 pada
     kontras sepuluh seed) setingkat dengan kenaikan yang biasa dilaporkan sebagai hasil.
- ⚠ Sejak K1, butir 1 harus menyebut dua set data: pada 378 catatan kenaikannya hilang, pada 161 situs sebagian nyata.

## I10 — §1.4 wilayah studi

| Fakta | Sumber |
|---|---|
| Jawa Timur skala provinsi; ±111–115° BT, 9–6,5° LS; diproses di EPSG:32749 | §2.1 / kode |
| 378 catatan presensi dengan kovariat sahih di dalam batas | `east_java_sites.geojson`; §2.1 |
| 13 pusat vulkanik kanonik di dalam batas (hanya untuk diagnostik) | `volcanoes_java_full.csv` |
| Gambar 1 menunjukkan sebaran catatan yang tidak merata | Gambar 1 |

- **F83 (baru, 30 Nov):** teks sekarang menyebut 378 presensi sebagai bagian dari catatan Hindu–Buddha abad 8–15
  (Singhasari, Majapahit, lembah Brantas; contoh Penataran, Singhasari, Jago, Kidal). Tetapi §2.1 dan §3.3 (tulisan
  Bapak) menyatakan **124 dari 378 adalah monumen modern dan 13 salah tempat / bukan situs**. Kedua pernyataan itu
  bertabrakan. Versi Bapak perlu konsisten dengan §2.1.
- Kalimat periode/kerajaan/candi contoh **tidak punya sitasi**. Kalau dipertahankan: Bapak yang menyatakannya dari
  pengetahuan sendiri, atau beri sumber; kalau ragu, cukup batas wilayah + ketimpangan survei.
- Butir lain yang sekarang ada: dataran rendah lebih rapat tersurvei daripada dataran tinggi vulkanik (Kelud,
  Semeru, Bromo–Tengger) dan pegunungan karst selatan; penemuan mengikuti akses jalan.

## I11 — Caption Gambar 1

- Isi gambar: relief Jawa Timur; 378 catatan presensi — **161 terisi** (set bersih), **217 kosong** (sisanya);
  13 pusat vulkanik (hanya diagnostik pasca-model); zona 20/40 km; inset.

---

## C1–C2 — Conclusions (≤ 320 kata, dua paragraf)

| Fakta | Nilai | Sumber |
|---|---|---|
| "Ladder" E007 → E013 | AUC 0,659 → 0,751 (rata-rata antar-seed), tujuh eksperimen | Tabel 3; G1 |
| 378 catatan, latar bersama: redesain | **−0,014** [−0,021; −0,005] | `verify_k1` 3.2 |
| 378 catatan: menambah `river_dist` | **+0,042** | `verify_k1` 3.2 |
| Hybrid lebih tinggi hanya pada latarnya sendiri | 60/60 sel (378), 54/60 (161), 240/240 sintetis | §4.1 (tulisan Bapak) |
| 161 situs bersih, latar bersama: redesain | **+0,051** [+0,039; +0,063], sepuluh seed, 29 dari 30 sel positif | `verify_k1` 3.3 |
| Dua paruh lima-seed terpisah | +0,0505 dan +0,0516 | `verify_k1` 3.3 |
| Inflasi latar sendiri pada situs bersih | ≈ +0,05 (0,098 − 0,051 = +0,047) | `verify_k1` 3.3 |
| Langkah TGB | tidak tereproduksi di kedua set | §3.2, §3.6 |
| Kriteria latar sendiri | tidak ada optimum di dalam rentang; maksimum di ujung | §3.4 |
| Permukaan kesesuaian | tidak membedakan alasan situs tak teramati → kesesuaian rendah dekat gunung api bukan bukti permukiman terkubur | §3.9, §3.11 |
| Di atas ±1.000 m | elevasi dan kedekatan pusat vulkanik Kuarter tak terpisahkan di Jawa Timur (97,5 % lahan vulkanik) | §3.10, E235 |
| Protokol (Diskusi Bapak, empat langkah) | latar evaluasi sama; nyatakan domain ketersediaan; ensembel ≥ 7 seed **sebagai minimum** + cek dua ensembel tanpa seed bersama; kriteria bukan aturan berhenti | §4.4 |

- Pertanyaan: apa tiga hal yang harus diingat pembaca? Apa yang **tidak** diklaim makalah ini?
- Pemeriksaan ini diterapkan pada analisis kita sendiri dan mengubah kesimpulannya; tidak butuh data baru.
- ⚠ Jangan tulis "seven seeds are stable" (C083) — Diskusi Bapak menyebutnya "minimum, bukan jaminan".

## A — Abstrak (≤ 300 kata; satu paragraf; tanpa sitasi)

Urutan yang diminta JCAA tidak baku; editor (31 Agt) minta abstrak tentang **pekerjaannya**, bukan tentang prosesnya.

- Masalah: mengubah cara memilih titik latar dapat menaikkan AUC tanpa model menjadi lebih baik.
- Bahan: catatan presensi Jawa Timur; tiga algoritma (XGBoost, Random Forest, MaxEnt); CV berblok spasial.
- Data: ±sepertiga catatan terkompilasi adalah monumen modern atau salah tempat → semua kontras data nyata
  dilaporkan pada **378 catatan** dan pada **161 situs bersih**.
- Ladder: tujuh eksperimen, AUC 0,659 → 0,751.
- Latar bersama: 378 catatan **−0,014**; 161 situs **+0,051** [+0,039; +0,063], sepuluh seed.
- Yang berlaku di keduanya: inflasi latar sendiri ≈ **+0,04 sampai +0,05** AUC.
- Sintetis: hybrid pada latar sendiri dilaporkan di atas kinerja sebenarnya pada **240 dari 240** run.
- Kriteria: maksimum di ujung rentang yang diuji → tidak memberi tanda kapan berhenti.
- Peta prioritas: satu seed tidak stabil; dua rata-rata lima-seed terpisah → Jaccard **0,70–0,86** (tergantung set presensi).
- Di atas ±1.000 m elevasi dan kedekatan vulkanik tak terpisahkan.
- Protokol: latar evaluasi tetap; domain ketersediaan dinyatakan; rata-rata antar seed.
- Kontribusi: diagnosis + protokol, bukan prediksi lokasi situs baru.

- Pertanyaan: kalau hanya boleh lima kalimat, mana yang Bapak pilih?
- Abstrak juga dikirim sebagai teks polos di Review Discussion (permintaan editor 2 Nov).
