# Builds the P2 author-rewrite writing sheet for session 6 (Methods 2.3-2.6, the parts still in Claude's words,
# plus the compaction budget) as a .docx.
# Content rule (C093): bullets, numbers and questions only -- no prose the PI could copy.
# Facts and sources: FACTS_S6_METHODS_2R.md (all numbers re-checked 2026-11-13 from the raw result files).
#   python papers/P2_settlement_model/rewrite_r3/build_writing_sheet_s6.py

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sheet_lib import Sheet  # noqa: E402

OUT = Path(__file__).resolve().parent / "LEMBAR_TULIS_S6_20261113.docx"

s = Sheet()

# ================================================================ 1. COVER + TASKS
s.cover("LEMBAR TULIS — SESI 6",
        "P2 / JCAA #280 — naskah pengganti, penulisan oleh penulis\n"
        "Metode §2.3–2.6 (sisa teks Claude) + pemadatan ke ≤ 1.420 kata · 13–14 November 2026")

s.h("Sesi terberat: ± 460 kata baru, dan Metode harus kembali ke ≤ 1.420", level=1)
s.para("F12, C094, §2.1 dan §2.2 sudah selesai — tidak disentuh lagi. Yang tersisa di bawah ini semuanya teks Claude, "
       "kecuali dua kalimat passage 7 dan §2.5 (baca ulang).", italic=True)

s.task_card(
    "1", "§2.3  The experiment progression", "± 100 kata (di luar passage 7)",
    [
        "Apa E007–E013 bagi makalah ini: objek yang diperiksa atau hasil?",
        "Bentuk tangganya: apa yang terjadi saat fitur ditambah, lalu saat latar diganti?",
        "Grid hybrid E013: apa yang disapu, dengan nilai berapa?",
        "Passage 7 (hard negative): cukup baca ulang. Kalimat ketiganya ternyata teks Claude — buang atau tulis sendiri?",
    ],
    "halaman 2",
)
s.task_card(
    "2", "§2.4  Empat peran road_dist + §2.5 E014", "± 40 kata + baca ulang",
    [
        "Kenapa road_dist tidak pernah jadi fitur, dan empat hal apa yang tetap dikerjakannya?",
        "Kalimat Test 1 dan kalimat passage 8B Bapak tetap. Penutup lama dibuang (mengulang judul §4.2).",
        "§2.5: kalimat Bapak tetap; satu anak kalimat di dalamnya teks Claude — tulis ulang atau buang?",
    ],
    "halaman 3",
)
s.task_card(
    "3", "§2.6  Pembuka + deviasi kisi", "± 30 + ± 105 kata",
    [
        "Delapan eksperimen: punya desain tertulis apa, dan mana yang tercatat sebelum run? (C095: E217 dan E219 PUNYA desain tertulis)",
        "Kenapa benchmark menarik latar dari kisi, apa harganya, dan apa yang karena itu ditafsirkan?",
        "Uji kisi 150 m: model apa, berapa seed, apa hasilnya?",
    ],
    "halaman 4",
)
s.task_card(
    "4", "§2.6  Paragraf eksperimen E217, E218, dial, E221, E223, E224", "± 190 kata total",
    [
        "Untuk tiap eksperimen: apa yang dibandingkan, berapa seed dan algoritma, dinilai terhadap latar apa?",
        "Dial hard_frac: sumber angka Hasil adalah E218b (5 seed), bukan E220 (20 seed) — keputusan F62.",
        "Label run-in (mis. \"E217 — …\"): tulis sendiri 2–5 kata.",
    ],
    "halaman 5–6",
)

s.table(
    [
        ["Cara pakai", ""],
        ["1", "Buka halaman bagian yang mau ditulis. Baca tabel angka dan butir \"yang perlu tersampaikan\"."],
        ["2", "Tulis di kotak abu-abu, bahasa Indonesia, kata-kata sendiri. Tidak perlu kalimat jadi."],
        ["3", "Kalau ada angka atau metode yang belum jelas, tanya di chat — saya jelaskan, bukan untuk disalin."],
        ["4", "Kirim satu bagian per pesan. Jawab daftar keputusan (halaman 7) di akhir saja."],
        ["5", "Saya terjemahkan, tunjukkan hasilnya, baru masukkan ke naskah. Setiap perubahan di luar terjemahan minta izin dulu."],
    ],
    widths=[1.2, 16.0],
)

# ================================================================ 2. Section 2.3
s.page_break()
s.h("§2.3  The experiment progression  ·  ± 100 kata + passage 7 Bapak", level=1)
s.para("Fungsi: menyatakan bahwa tangga E007–E013 adalah objek pemeriksaan, menunjukkan bentuknya, dan mencatat grid "
       "hybrid E013. Tabel 3 tetap.", italic=True)
s.table(
    [
        ["Fakta", "Nilai", "Sumber"],
        ["Tangga (Tabel 4, \"Best AUC\")", "0,659 · 0,695 · 0,664 · 0,711 · 0,725 · 0,730 · 0,768", "E0xx model_results.txt"],
        ["\"Best AUC\" artinya", "nilai tertinggi dari XGBoost dan RandomForest per eksperimen; E008 0,695 = RF (XGBoost 0,685)", "E008 skrip l. 347"],
        ["Sungai E007 → E008", "+0,036 (best vs best); XGBoost saja +0,026", "idem"],
        ["Tanah E008 → E009", "−0,031 (best vs best); XGBoost saja −0,021", "E009"],
        ["E010 → E013", "naik terus: 0,711 → 0,725 → 0,730 → 0,768", "idem"],
        ["Rata-rata 20 seed E013", "XGBoost 0,751 ± 0,013", "e013_robustness_summary.txt"],
        ["Grid hybrid E013", "region_blend {0,0; 0,3; 0,5; 0,7} × hard_frac {0,0; 0,15; 0,30} = 12 konfigurasi", "E013 skrip l. 64–65"],
        ["Desain hybrid", "kolam kandidat TGB + kuota regional + sebagian hard negatives", "E013 skrip"],
        ["Terbaik", "blend 0,00, hard_frac 0,30 (terealisasi 0,62), seed 375 → 0,768", "E013"],
        ["Suplemen", "hanya S1 (20 seed E013) dan S2 (ukuran blok) — tidak ada rincian per-iterasi E007–E013", "suplemen v0.3"],
    ],
    widths=[3.8, 9.6, 3.0],
)
s.bullets(
    "Yang perlu tersampaikan: objek, bukan hasil · bentuk tangga (fitur dulu, lalu latar) · grid E013 dengan angkanya.",
    "Kalimat lama \"move the per-iteration detail to the supplement\" tidak didukung suplemen (F47) — jangan dipakai.",
    "Kalau memakai +0,036 / −0,031, sebut bahwa itu best AUC (F48).",
    "Passage 7 Bapak (hard negative, 0,62, TGB 0,485 vs acak 0,503) tetap. Kalimat ketiganya (\"This pool-composition "
    "effect bears on…\") teks Claude: default dibuang (F49).",
)
s.writebox(lines=12, label="TULIS §2.3 DI SINI — ± 100 kata")

# ================================================================ 3. Sections 2.4 + 2.5
s.page_break()
s.h("§2.4  Empat peran road_dist  ·  ± 40 kata  —  §2.5 E014  ·  baca ulang", level=1)
s.table(
    [
        ["Peran", "Fakta", "Sumber"],
        ["Bukan fitur", "tidak pernah fitur latihan di E007–E013 dan E217–E223; hanya di lengan uji E224 (dunia sintetis)", "Tabel 3; S6"],
        ["(i)", "peluang penerimaan TGB menurun dengan jarak ke jalan (E013: decay 12 km, batas 20 km, minimum 0,03)", "E013"],
        ["(ii)", "membentuk kolam latar hybrid (kolam kandidat TGB)", "E013"],
        ["(iii)", "membentuk pemisahan uji-tahan E014 (≤ 1 km vs > 1 km)", "§2.5"],
        ["(iv)", "proksi visibilitas di rangkaian diagnostik — poin Bapak sendiri dari passage 8B", "log R2, B1"],
    ],
    widths=[2.4, 11.0, 3.0],
)
s.bullets(
    "Setelah kalimat Bapak ini menyusul: kalimat Test 1/Test 3 (sesi 5) dan kalimat passage 8B — keduanya tetap.",
    "Penutup lama \"This is also what makes the approach specifically archaeological…\" (40 kata) mengulang judul §4.2 "
    "dan §1.3 → default dibuang (F51).",
)
s.writebox(lines=7, label="TULIS PEMBUKA §2.4 DI SINI — ± 40 kata")

s.h("§2.5 E014 — baca ulang (58 kata, tulisan Bapak)", level=2)
s.table(
    [
        ["Fakta", "Nilai"],
        ["Latih / uji", "situs ≤ 1 km dari jalan / situs > 1 km"],
        ["AUC", "0,755 (HANDOFF_E014.md, dicek 12 Nov)"],
        ["Anak kalimat Claude di dalam kalimat Bapak (18 kata)", "aksesibilitas jalan sebagai pengganti urutan penemuan; situs jauh dari jalan mewakili situs yang ditemukan belakangan"],
    ],
    widths=[6.0, 11.2],
)
s.writebox(lines=4, label="F52 — tulis ulang alasan itu (≤ 10 kata), atau tulis \"buang\"")

# ================================================================ 4. Section 2.6 opening + lattice
s.page_break()
s.h("§2.6  Pembuka (± 30 kata) dan deviasi kisi (± 105 kata)", level=1)
s.h("A. Status desain kedelapan eksperimen (C082 + C095)", level=2)
s.table(
    [
        ["Eksperimen", "Desain tertulis", "Masuk git"],
        ["E217", "ya — aturan keputusan di README", "bersama hasil (a433ab3, 30 Jul)"],
        ["E218", "ya — DESIGN.md", "bersama hasil"],
        ["E219", "ya — di DESIGN.md E218, bagian \"E219 — What survives?\"", "bersama hasil"],
        ["E220–E223", "ya — DESIGN.md masing-masing", "bersama hasil"],
        ["E224", "ya — DESIGN.md", "desain dulu (d4f44af), hasil kemudian (c826b40)"],
    ],
    widths=[2.6, 8.6, 6.0],
)
s.bullets(
    "Kalimat sekarang \"E217 and E219 have no written design\" salah (C095).",
    "Yang bisa dibuktikan: kedelapannya punya desain tertulis dengan aturan keputusan; hanya desain E224 yang tercatat "
    "sebelum run. \"Pre-registered\" hanya untuk E224.",
    "E219 tidak punya paragraf sendiri; satu-satunya hasilnya yang dipakai (−0,243, lima seed) sudah dijelaskan di §3.9 (F54).",
)
s.writebox(lines=5, label="TULIS PEMBUKA §2.6 DI SINI — ± 30 kata")

s.h("B. Deviasi kisi", level=2)
s.table(
    [
        ["Fakta", "Nilai", "Sumber"],
        ["E007–E013", "latar pada koordinat kontinu, rejection sampling", "E013 skrip l. 180–224"],
        ["E217–E224", "latar dari kisi raster diperkecil 10× (≈ 300 m), satu kisi untuk semua desain", "E217 skrip l. 69"],
        ["Kenapa", "satu bingkai sampling bersama = syarat perbandingan latar bersama; benchmark faktorial tetap terjangkau", "E217 README"],
        ["Harganya", "AUC absolut tidak langsung sebanding dengan E007–E013", "idem"],
        ["Yang ditafsirkan", "kontras di dalam benchmark: desain vs desain, latar sendiri vs latar bersama, fold identik", "idem"],
        ["Uji kisi 150 m (E218 D)", "XGBoost saja, 5 seed", "E218 skrip l. 300–315"],
        ["  latar sendiri", "random 0,711 → hybrid 0,757", "e218_stageD_decimation.csv"],
        ["  latar bersama", "random 0,705 → hybrid 0,704", "idem"],
        ["Cek reproduksi (opsional, F55)", "rata-rata seed E013: 0,750 (asli 0,751); hard negative terealisasi 0,623 (asli 0,62)", "E217 README Step 0"],
    ],
    widths=[3.8, 9.6, 3.0],
)
s.writebox(lines=10, label="TULIS ¶ KISI DI SINI — ± 105 kata")

# ================================================================ 5. Experiment paragraphs (1)
s.page_break()
s.h("§2.6  Paragraf eksperimen (1): E217, E218, dial hard_frac", level=1)
s.para("Untuk tiap paragraf: apa yang dibandingkan · berapa seed dan algoritma · dinilai terhadap latar apa. "
       "Tulis juga label run-in 2–5 kata (F60).", italic=True)

s.h("E217 — ± 40 kata", level=2)
s.table(
    [
        ["Fakta", "Nilai"],
        ["Faktor", "3 desain (random = E007/E008, TGB = E010–E012, hybrid = E013) × 2 set fitur (terrain 5; terrain_river 6) × 3 algoritma × 5 seed"],
        ["Fold", "satu set fold blok spasial, 5 fold, 0,45° — identik dengan E013; hiperparameter dari E013; rasio 1:5"],
        ["Desain ditarik", "pada kisi (bukan \"identik\" dengan E007–E013 — F56)"],
        ["Latar evaluasi bersama", "satu per seed, seragam di seluruh bingkai, 5 × jumlah presensi, ditarik sebelum latar desain"],
        ["Dekomposisi", "buffer situs 2 km saja → TGB atas random ber-buffer → hybrid atas TGB"],
        ["Kontras fitur", "terrain vs terrain_river pada fold yang sama → efek fitur vs efek latar"],
    ],
    widths=[3.6, 13.6],
)
s.writebox(lines=5, label="E217 — label + paragraf")

s.h("E218 — ± 35 kata", level=2)
s.table(
    [
        ["Fakta", "Nilai"],
        ["Tahap A", "3 desain latih × 4 latar evaluasi tetap (seragam, TGB, hybrid, bertingkat spasial) × 3 algoritma × 20 seed"],
        ["Metrik", "AUC, TSS, indeks Boyce kontinu (terhadap sampel ketersediaan seragam tetap)"],
        ["Prediksi tertulis", "kalau artefak nyata, hybrid hanya menang di latar evaluasi hybrid"],
        ["Tahap D", "kisi 150 m — sudah di ¶ kisi"],
    ],
    widths=[3.6, 13.6],
)
s.writebox(lines=5, label="E218 — label + paragraf")

s.h("Dial hard_frac di data nyata — ± 35 kata — putuskan F62 dulu", level=2)
s.table(
    [
        ["", "E218b (dipakai Hasil §3.4–3.5 + Gambar 4)", "E220"],
        ["Seed × algoritma", "5 × 3", "20 × 3"],
        ["Titik", "hard_frac 0,0–1,0 per 0,1 (11)", "sama"],
        ["Own AUC 0,0 → 1,0", "0,7208 → 0,8435; ada dip 0,0 → 0,1 (−0,0071)", "0,7071 → 0,8422; tanpa dip"],
        ["Common AUC 0,0 → 1,0", "0,6991 → 0,6018", "0,6945 → 0,6010"],
        ["Biaya grid ≤ 0,30 / dial penuh", "+0,0044 / +0,0973", "+0,0043 / +0,0944"],
        ["Aturan line 01 #3 (≥ 7 seed)", "tidak memenuhi", "memenuhi"],
    ],
    widths=[4.4, 6.8, 6.0],
)
s.bullets(
    "A (default): paragraf ini menyebut E218b sebagai sumber dial di Hasil dan E220 sebagai ulangan 20 seed (bentuk sama, "
    "tanpa dip). Hasil dan Gambar 4 tidak disentuh.",
    "B: Hasil §3.4–3.5 dan Gambar 4 pindah ke E220; kalimat dip Bapak hilang; Bapak menyetujui angka barunya.",
    "Pasangan sintetis di §3.4 (dunia A/B E222, 60 kasus) tidak berubah.",
)
s.writebox(lines=5, label="Dial — label + paragraf")

# ================================================================ 6. Experiment paragraphs (2)
s.page_break()
s.h("§2.6  Paragraf eksperimen (2): E221, E223, E224", level=1)

s.h("E221 — ± 30 kata", level=2)
s.table(
    [
        ["Fakta", "Nilai"],
        ["Ukuran", "10 seed × 3 desain × 3 algoritma = 90 permukaan seluruh bingkai, dilatih pada semua presensi"],
        ["Kesepakatan", "Jaccard desil teratas; ensembel k seed vs ensembel 10 seed (50 subset per k)"],
        ["Pergantian", "45 pasangan per kombinasi → 405 perbandingan (§3.8)"],
        ["Ensembel tanpa seed bersama", "dari E236 (≤ 5 seed tiap sisi)"],
        ["Inti kokoh / pinggiran", "definisinya sudah di §3.8 (passage 1 Bapak) — tidak perlu diulang"],
    ],
    widths=[4.4, 12.8],
)
s.writebox(lines=4, label="E221 — label + paragraf")

s.h("E223 — ± 35 kata", level=2)
s.table(
    [
        ["Fakta", "Nilai"],
        ["A", "interval 95 % t berpasangan (hybrid − random), 20 seed tahap A E218, 12 sel algoritma × latar evaluasi, dibandingkan dengan +0,092 — bukan uji ekuivalensi formal (F57)"],
        ["B", "bootstrap blok presensi 0,45°, 30 replikasi (n = 29) — sudah di §3.2"],
        ["C", "MaxEnt β ∈ {0,5; 1,0; 1,5; 2,5; 4,0} × 3 desain × 10 seed, latar bersama"],
        ["Jangan", "\"overfit of an unregularised model\" — β dasar 1,5 sudah teregularisasi (F58)"],
    ],
    widths=[2.4, 14.8],
)
s.writebox(lines=5, label="E223 — label + paragraf")

s.h("E224 — ± 13 kata", level=2)
s.bullets(
    "Desain lengkapnya sudah di §3.6 (dunia A, road_dist sebagai fitur di lengan uji, 120 run, 30 pasangan, cabang "
    "keputusan ditetapkan sebelum run). Di sini cukup apa yang diuji + rujukan ke §3.6 (F59).",
    "Satu-satunya eksperimen di suite ini yang desainnya tercatat sebelum run.",
)
s.writebox(lines=3, label="E224 — label + kalimat")

# ================================================================ 7. Decisions + budget + rules
s.page_break()
s.h("Daftar keputusan (jawab di akhir; default dipakai bila tidak dijawab)", level=1)
s.table(
    [
        ["#", "Soal", "Default"],
        ["F47", "§2.3: anak kalimat suplemen + \"Two paragraphs of interpretation.\"", "buang"],
        ["F48", "+0,036 / −0,031 adalah best AUC", "tetap, sebut best AUC"],
        ["F49", "passage 7 kalimat ketiga = teks Claude", "buang (−21)"],
        ["F51", "penutup §2.4", "buang (−40)"],
        ["F52", "anak kalimat Claude di §2.5", "Bapak tulis ≤ 10 kata, atau buang"],
        ["F53", "pembuka §2.6 (C095)", "Bapak tulis ulang"],
        ["F54", "E219 tanpa paragraf", "tanpa paragraf"],
        ["F55", "uji 150 m = XGBoost; cek reproduksi", "sebut XGBoost; cek reproduksi masuk"],
        ["F56", "E217 \"identical designs\"", "\"tiga desain E007–E013, ditarik pada kisi\""],
        ["F38", "E222 kalimat satu-baris lama", "buang (−22)"],
        ["F57", "\"equivalence CIs\" (Metode + §3.2 l. 441)", "sebut prosedurnya; §3.2 → \"Paired 95% confidence intervals\""],
        ["F58", "E223 \"unregularised\"", "sebut lima β dan 10 seed"],
        ["F59", "E224", "± 13 kata + rujukan §3.6"],
        ["F60", "label run-in", "Bapak tulis 2–5 kata"],
        ["F61", "anggaran ≤ 463 kata untuk sesi ini", "pembagian di bawah"],
        ["F62", "dial: E218b (Hasil) vs E220 (Metode)", "A — Metode menyebut keduanya"],
        ["F63", "Tabel S6 suplemen: 4 baris salah", "saya bangun dari CSV"],
    ],
    widths=[1.4, 10.2, 5.6],
)

s.h("Anggaran kata (target Metode ≤ 1.420)", level=1)
s.table(
    [
        ["Bagian", "Sekarang", "Usulan"],
        ["Bagian Bapak yang sudah jadi (§2.1, §2.2, Test 1, 8B, F12, passage 7, §2.5)", "957", "957"],
        ["§2.3 pembuka + tangga + grid E013 (+ kalimat 282)", "153", "100"],
        ["§2.4 pembuka + penutup", "86", "40"],
        ["§2.6 pembuka", "50", "30"],
        ["§2.6 ¶ kisi", "166", "105"],
        ["§2.6 E217 / E218 / dial / E221 / E223 / E224", "187", "188"],
        ["§2.6 E222 satu-baris", "22", "0"],
        ["Metode (log 1.623; hitungan ini ±2)", "1.621", "1.420"],
    ],
    widths=[10.6, 3.0, 3.6],
)

s.h("Aturan main", level=1)
s.bullets(
    "**Bapak menulis dalam bahasa Indonesia**, dengan kata-kata Bapak sendiri — tanpa alat AI lain (aturan editor JCAA).",
    "**Pemadatan (aturan Bapak 12 Nov):** buang pengulangan dulu; prosedur, angka, definisi dan batasan metode tidak boleh hilang; setiap potongan dicatat.",
    "**Angka di lembar ini sudah dicek ulang** dari berkas hasil (13 Nov). Pakai seperti tertulis.",
    "**Naskah berdiri sendiri:** tanpa \"reviewer\", \"revisi\", \"versi sebelumnya\". Tulis \"Section\", bukan \"§\".",
)
s.h("Jangan ditulis", level=1)
s.bullets(
    "\"pre-registered\" untuk E217–E223 (hanya E224) — tetapi juga jangan \"E217/E219 tanpa desain tertulis\" (C095).",
    "\"E217–E224 memakai sampling yang sama dengan E007–E013\" — tidak; kisi ≈ 300 m.",
    "Grid E013 {0,0; 0,15; 0,30} disamakan dengan dial E218b/E220 (0,0–1,0 per 0,1) atau E222 {0,0; 0,3; 0,7; 1,0}.",
    "\"equivalence test\" untuk E223 — itu interval t berpasangan.",
    "\"E224 menjelaskan null TGB\" — gagal; null tetap tak terjelaskan.",
    "\"TGB memilih titik sulit\" — TGB 0,485 < acak 0,503 (C080).",
)

s.save(OUT)
print("wrote", OUT)
