# Builds the P2 author-rewrite writing sheet for session 7 (Discussion 4.1-4.5 + Limitations) as a .docx.
# Content rule (C093, C098): bullets, numbers and questions only -- no prose the PI could copy. The PI types the
# manuscript sentences himself and marks them TEKS NASKAH; this sheet must not be fed to another AI to be turned into
# paragraphs.
# Facts and sources: FACTS_S7_DISCUSSION.md (all numbers re-checked 2026-11-16 from the raw result files).
#   python papers/P2_settlement_model/rewrite_r3/build_writing_sheet_s7.py

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sheet_lib import Sheet  # noqa: E402

OUT = Path(__file__).resolve().parent / "LEMBAR_TULIS_S7_20261117.docx"

s = Sheet()

# ================================================================ 1. COVER + RULES + TASKS
s.cover("LEMBAR TULIS — SESI 7",
        "P2 / JCAA #280 — naskah pengganti, penulisan oleh penulis\n"
        "Diskusi §4.1–4.5 + Limitations · 17–18 November 2026")

s.h("Aturan baru sejak 16 November (C098)", level=1)
s.bullets(
    "**Kalimat naskah Bapak ketik sendiri**, dengan kata-kata sendiri, dalam bahasa Indonesia. Tidak perlu kalimat jadi.",
    "**Tandai dengan judul TEKS NASKAH** di pesan. Hanya bagian bertanda itu yang saya terjemahkan.",
    "**Berdiskusi dengan ChatGPT atau AI lain boleh** — memahami metode, brainstorming, menguji keputusan. Keputusan boleh ditempel apa adanya.",
    "**Lembar ini jangan diberikan ke AI lain untuk dijadikan paragraf.** Itu yang terjadi pada lima bagian sesi 6.",
)

s.h("Sesi 7: seluruh Diskusi masih teks Claude, kecuali Limitations butir 6", level=1)
s.para("Diskusi v0.4 sama persis dengan v0.3 (881 kata dengan cara hitung kita; 1.023 kata yang dibaca). "
       "Yang Bapak tulis ulang: ± 840 / ± 970 kata. Butir 6 (passage 3b Bapak, elevasi vs vulkanik) tidak disentuh.",
       italic=True)

s.task_card(
    "1", "§4.1  (judul sekarang: Hold the evaluation background fixed)", "≤ 207 kata",
    [
        "Apa temuan metodologis pokok makalah ini, dalam satu kalimat Bapak sendiri?",
        "Bagian mana yang bergantung pada data presensi (keuntungan nyata), dan bagian mana yang tidak (inflasi)?",
        "Apa yang sudah diketahui sebelumnya di literatur, dan apa yang baru dari makalah ini?",
        "Apa rekomendasi praktisnya bagi peneliti lain?",
    ],
    "halaman 2",
)
s.task_card(
    "2", "§4.2 + §4.3  (judul sekarang: The archaeological content is in the background · A suitability surface is not a discovery map)", "≤ 102 + ≤ 35 kata",
    [
        "Apa yang membuat model presence–background menjadi model arkeologis? (F51 — gagasan ini wajib bertahan)",
        "Kenapa hal yang sama itu yang mencemari evaluasinya?",
        "§4.3: perlu subbagian sendiri, digabung ke §4.4, atau dibuang? (F75)",
    ],
    "halaman 3",
)
s.task_card(
    "3", "§4.4  (judul sekarang: Implications for heritage management in East Java)", "≤ 149 kata",
    [
        "Siapa pemakai peta seperti ini di Jawa Timur, dan untuk keputusan apa?",
        "Dua syarat apa yang harus dipenuhi sebelum peta dipakai untuk izin atau penyelamatan?",
        "Apa arti inti kokoh bagi pemakai: alat prioritas atau prediksi?",
    ],
    "halaman 4",
)
s.task_card(
    "4", "§4.5 + §4.6  (judul sekarang: The corrected protocol · Limitations)", "≤ 85 + ≤ 259 kata (tanpa butir 6)",
    [
        "Empat langkah protokol: masih empat? kata-kata Bapak untuk tiap langkah?",
        "Untuk setiap butir Limitations: batasan apa, seberapa besar, dan apa akibatnya bagi kesimpulan?",
        "Butir baru (F73): null TGB, manipulasi E224 yang tidak bersih, dan uji yang dibutuhkan (F15)?",
    ],
    "halaman 5–6",
)

s.table(
    [
        ["Cara pakai", ""],
        ["1", "Buka halaman bagian yang mau ditulis. Baca tabel angka dan pertanyaannya."],
        ["2", "Ketik di kotak abu-abu, bahasa Indonesia, kata-kata sendiri. Kirim dengan judul TEKS NASKAH."],
        ["3", "Kalau ada angka atau metode yang belum jelas, tanya di chat — saya jelaskan, bukan untuk disalin."],
        ["4", "Kirim satu bagian per pesan. Jawab daftar keputusan (halaman 7) di akhir saja."],
        ["5", "Saya terjemahkan, cek angkanya, tunjukkan hasilnya, baru masukkan. Perubahan di luar terjemahan minta izin dulu."],
    ],
    widths=[1.2, 16.0],
)

# ================================================================ 2. Section 4.1
s.page_break()
s.h("§4.1  ·  ≤ 207 kata  ·  judul sekarang: Hold the evaluation background fixed", level=1)
s.table(
    [
        ["Fakta", "Nilai", "Sumber"],
        ["Kenaikan tangga yang dulu dilaporkan", "+0,092 (E007 → E013, latar sendiri)", "§3.1"],
        ["Desain ulang, latar bersama, set lengkap (378)", "−0,0142", "E217b; E236"],
        ["Sama, latar sendiri, set lengkap", "+0,0316", "E217b"],
        ["Desain ulang, latar bersama, set bersih (161)", "+0,0510 [+0,039; +0,063], 10 seed; 29/30 sel positif", "E236; §3.3"],
        ["Sama, latar sendiri, set bersih", "+0,098 (selisih +0,047)", "E236; §3.3"],
        ["Inflasi hybrid, set lengkap", "rata-rata +0,037; 60/60 sel", "E218 A"],
        ["Inflasi hybrid, set bersih", "rata-rata +0,041; 54/60 sel", "E236"],
        ["Inflasi hybrid, sintetis", "240/240 run (median +0,238)", "E222"],
        ["Hybrid unggul atas acak", "set lengkap: hanya di latar sendiri · set bersih: di keempat latar (F70)", "E218 A; E236"],
        ["Mekanisme", "kriteria latar sendiri tanpa optimum di dalam rentang", "§3.4"],
        ["Rujukan sekarang", "Phillips et al. 2009 · Lobo et al. 2008 · Hijmans 2012 · Barve et al. 2011", "bib"],
    ],
    widths=[5.0, 8.4, 3.0],
)
s.bullets(
    "Yang perlu tersampaikan: temuan pokok · pemisahan keuntungan (bergantung data) dari inflasi (tidak) · yang baru dibanding literatur · rekomendasi.",
    "Temuan set bersih \"kriteria mengarah ke skor latar bersama terendah\" (§3.3) belum ada di Diskusi — Bapak putuskan (F71).",
    "Naskah berdiri sendiri: tanpa \"reviewer\", \"revisi\", \"versi sebelumnya\" (R1-1).",
)
s.writebox(lines=3, label="JUDUL §4.1 — tulis sendiri, atau tulis \"judul tetap\" (F76)")
s.writebox(lines=14, label="TEKS NASKAH §4.1 — ≤ 207 kata")

# ================================================================ 3. Sections 4.2 + 4.3
s.page_break()
s.h("§4.2  ·  ≤ 102 kata  ·  judul sekarang: The archaeological content is in the background", level=1)
s.bullets(
    "**F51 — wajib bertahan:** gagasan ini hanya tersisa di sini (penutup §2.4 sudah dibuang 13 Nov).",
    "Bahan: label set (situs) vs desain latar (di mana survei bisa mendeteksi situs) · TGB dan hybrid sebagai pilihan arkeologis · model dinilai terhadap latar yang sama.",
    "Tidak ada angka di subbagian ini.",
)
s.writebox(lines=9, label="TEKS NASKAH §4.2 — ≤ 102 kata")

s.h("§4.3  ·  ≤ 35 kata  ·  judul sekarang: A suitability surface is not a discovery map", level=2)
s.bullets(
    "Bahan: keluaran = kesesuaian dengan batas yang dinyatakan · kesesuaian rendah ≠ terkubur/hancur · tinggi ≠ ada situs · rujukan §1.2.",
    "F75: tumpang tindih dengan judul §3.11 dan §1.2 — tulis, gabung ke §4.4, atau tulis \"buang\".",
)
s.writebox(lines=4, label="TEKS NASKAH §4.3 — ≤ 35 kata (atau keputusan F75)")

# ================================================================ 4. Section 4.4
s.page_break()
s.h("§4.4  ·  ≤ 149 kata  ·  judul sekarang: Implications for heritage management in East Java", level=1)
s.table(
    [
        ["Fakta", "Nilai", "Sumber"],
        ["Dasar hukum", "UU No. 11/2010 tentang Cagar Budaya", "—"],
        ["Lembaga", "BPK Wilayah XI (Jawa Timur); sampai 2022 BPCB Jawa Timur", "dicek 2 Nov"],
        ["Pergantian desil teratas antar-seed", "set lengkap 28,1–47,4 % · set bersih 41,6–54,8 % (F68)", "E221; E236"],
        ["Dua ensembel 5 seed saling lepas", "set lengkap J 0,76–0,86 · set bersih J 0,70–0,77", "E236"],
        ["Lantai seed", "≥ 7 seed — sebagai lantai, bukan bukti stabil (F69, C083)", "line 01 #3"],
        ["Inti kokoh : pinggiran, set lengkap", "1,93 (RF) · 4,34 (XGB) · 5,62 (MaxEnt)", "E221"],
        ["Inti kokoh : pinggiran, set bersih", "2,54 (RF) · 8,51 (XGB) · 5,30 (MaxEnt)", "E236"],
        ["Situs di pinggiran, set bersih", "5 (XGB) · 15 (RF) · 5 (MaxEnt)", "E236"],
    ],
    widths=[5.0, 8.4, 3.0],
)
s.writebox(lines=12, label="TEKS NASKAH §4.4 — ≤ 149 kata")

# ================================================================ 5. Section 4.5
s.page_break()
s.h("§4.5  ·  ≤ 85 kata  ·  judul sekarang: The corrected protocol", level=1)
s.table(
    [
        ["Langkah sekarang (poin)", "Dasar di Hasil"],
        ["latar evaluasi tetap; angka latar sendiri hanya berdampingan dengan angka latar bersama", "§3.2, §3.3"],
        ["nyatakan domain ketersediaan setiap metrik (desain latar, benchmark, aturan pemilihan)", "§2.2"],
        ["ensembel ≥ 7 seed + persetujuan ensembel saling lepas; inti kokoh + pinggiran", "§3.8, §3.3"],
        ["kriteria tidak menentukan kapan berhenti; alasan berhenti dari luar kriteria", "§3.4, §3.3"],
    ],
    widths=[12.4, 4.0],
)
s.writebox(lines=8, label="TEKS NASKAH §4.5 — ≤ 85 kata (pengantar + langkah-langkah)")

# ================================================================ 6. Limitations
s.page_break()
s.h("§4.6 Limitations  ·  ≤ 259 kata tanpa butir 6", level=1)
s.table(
    [
        ["#", "Batasan (poin)", "Fakta terverifikasi", "Flag"],
        ["1", "celah kalibrasi sintetis–nyata di 0,30", "nyata: hybrid(0,30), biaya +0,0044 · sintetis: acak 50/60, TGB 10/60, hybrid 0/60", "F66"],
        ["2", "tanda kemiringan bergantung rezim", "sintetis AUC sejati +0,0764 · nyata lengkap AUC latar bersama −0,0973 · nyata bersih 0,680 / 0,713 / 0,656 (tidak monoton)", "F67"],
        ["3", "empat rezim bukan hasil universal", "dunia A + B: AUC sejati −0,0004, TGB > acak 27/60 · Jaccard −0,010, 28/60 · C −0,0010 (17/30) · D +0,0022 (22/30)", "F65"],
        ["4", "lantai deteksi ± +0,03 (n = 378)", "29 replikasi; batas atas +0,008 / +0,025 / +0,026; set bersih lebih besar; interval atas seed", "—"],
        ["5", "Boyce = cek arah", "median per run +0,50 (Jaccard), +0,54 (AUC sejati); 60 run", "—"],
        ["6", "(Bapak) elevasi vs vulkanik > ± 1.000 m", "tidak disentuh", "—"],
        ["7", "dekomposisi \"cocok tetapi kosong\" = pekerjaan lanjut", "butuh prediksi tingkat situs + data kedalaman timbunan", "—"],
        ["8", "transfer ke luar Jawa Timur belum diuji", "—", "—"],
        ["9", "set bersih = aturan kita sendiri", "378 → 161 (85 · 124 · 8)", "—"],
        ["10", "pinggiran set bersih kecil", "5 / 15 / 5 situs", "—"],
        ["baru", "null TGB + E224 + uji yang dibutuhkan", "road_dist–river_dist +0,49 (Pearson) → FAILED, bukan REFUTED · F15: permukaan upaya survei ortogonal terhadap medan", "F73"],
    ],
    widths=[1.0, 4.6, 9.4, 1.4],
)
s.writebox(lines=18, label="TEKS NASKAH Limitations — butir demi butir (nomor + kata-kata Bapak)")

# ================================================================ 7. DECISIONS + BUDGET + DON'T-WRITE
s.page_break()
s.h("Keputusan untuk Bapak — jawab di akhir (\"default\" = setuju semua)", level=1)
s.table(
    [
        ["#", "Soal", "Default"],
        ["F65", "Lim. 3: −0,0004 dan 27/60 = AUC sejati, dunia A + B saja; teks sekarang \"empat dunia\"", "sebut lingkup dan metrik, atau rujuk §3.6"],
        ["F66", "Lim. 1: \"acak di sintetis\" tanpa pecahan", "acak 50/60, TGB 10/60"],
        ["F67", "Lim. 2: data nyata tidak punya \"truth\"; set bersih tidak monoton", "sebut besaran di tiap sisi"],
        ["F68", "§4.4: 28–47 % hanya set lengkap", "dua set"],
        ["F69", "\"≥ 7 seed\": lantai, bukan bukti stabil", "seperti sekarang"],
        ["F70", "set bersih: hybrid unggul di keempat latar", "pisahkan keuntungan dari inflasi"],
        ["F71", "set bersih: kriteria mengarah ke skor terendah", "Bapak putuskan"],
        ["F72", "F51 hanya hidup di §4.2", "wajib bertahan"],
        ["F73", "butir Limitations baru: null TGB, E224, F15", "satu butir ± 40 kata, dibayar dari butir lain"],
        ["F74", "kuota (§3.11), diagnostik vulkanik (§3.9) belum dibahas", "tidak ditambah"],
        ["F75", "§4.3 tumpang tindih", "Bapak pilih"],
        ["F76", "judul subbagian + kepala tebal butir = teks Claude", "Bapak tulis sendiri, atau \"judul tetap\""],
    ],
    widths=[1.4, 10.2, 5.6],
)

s.h("Anggaran kata (default: Diskusi ≤ 881, cara hitung kita)", level=1)
s.table(
    [
        ["Bagian", "Sekarang (hitung kita / dibaca)", "Batas usulan"],
        ["§4.1", "207 / 228", "207"],
        ["§4.2", "102 / 102", "102"],
        ["§4.3", "35 / 36", "35 (atau 0)"],
        ["§4.4", "149 / 150", "149"],
        ["§4.5", "85 / 109", "85"],
        ["Limitations (butir 6 Bapak = 44)", "303 / 398", "303 termasuk butir baru"],
        ["Total", "881 / 1.023", "881"],
    ],
    widths=[7.0, 6.0, 4.2],
)

s.h("Jangan ditulis", level=1)
s.bullets(
    "\"selalu terinflasi\" → 343/360 sintetis; hybrid 240/240; nyata 60/60 dan 54/60 (K3).",
    "\"memilih desain terburuk\" → memilih hybrid(1,0), bukan yang terburuk; biaya median +0,194 (K5).",
    "\"naik monoton\" untuk data nyata → ada satu dip; maksimum di ujung rentang (K6).",
    "\"2–5,6×\" → 1,9–5,6× (K7).  ·  \"Test 1 lulus\" → GREY_ZONE (C094).",
    "\"null TGB dijelaskan\" → E224 gagal (K4).  ·  \"pre-registered\" untuk E217–E223 → hanya E224 dan E235 (C082).",
    "\"AUC sejati\" untuk data nyata → hanya AUC latar bersama.  ·  \"k* = 7 stabil\" (C083).",
    "\"reviewer\", \"revisi\", \"versi sebelumnya\" (R1-1); \"§\" (R1-5); idiom tanpa penjelasan: dial, ladder, home court (R1-4).",
    "\"selalu\" / \"tidak pernah\" / \"semua\" tanpa pecahan di sebelahnya.",
)

s.save(OUT)
