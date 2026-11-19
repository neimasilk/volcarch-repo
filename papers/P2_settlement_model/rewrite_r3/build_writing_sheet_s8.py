# Builds the P2 author-rewrite writing sheet for session 8 (the five C098 pieces + the dial-paragraph check) as a .docx.
# Content rule (C093, C098): bullets, numbers and questions only -- no prose the PI could copy. The PI sends raw typing or
# Claude Code /voice dictation, with no other AI in between; the ChatGPT versions of 16 Nov and Claude's translations of
# them must not be open while writing (19 Nov lesson: a reworded AI draft is still an AI draft).
# Facts and sources: FACTS_S8_C098.md (all numbers re-checked 2026-11-19 from the raw result files).
#   python papers/P2_settlement_model/rewrite_r3/build_writing_sheet_s8.py

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sheet_lib import Sheet  # noqa: E402

OUT = Path(__file__).resolve().parent / "LEMBAR_TULIS_S8_20261120.docx"

s = Sheet()

s.cover("LEMBAR TULIS — SESI 8",
        "P2 / JCAA #280 — naskah pengganti, penulisan oleh penulis\n"
        "Lima bagian C098 + cek paragraf dial · 20 November 2026")

s.h("Aturan (16 dan 19 November, C098)", level=1)
s.bullets(
    "**Kirim ketikan mentah atau dikte /voice langsung ke Claude Code.** Tanpa ChatGPT di tengah, termasuk untuk sekadar dibetulkan.",
    "**Salah ketik, singkatan, tanpa tanda baca, tempat kosong \"[isi …]\" tidak masalah.** Bahasanya dirapikan di terjemahan.",
    "**Jangan membuka versi ChatGPT 16 Nov atau terjemahan Inggris Claude saat menulis.** Draf AI yang diganti kata-katanya tetap draf AI.",
    "**Berdiskusi isi dengan AI lain boleh**; keputusan boleh ditempel apa adanya. Lembar ini jangan dijadikan paragraf oleh AI lain.",
)

s.h("Sesi 8: lima bagian disusun ChatGPT (16 Nov) + satu paragraf dicek asalnya", level=1)
s.para("Fakta di semua bagian sudah benar; hanya rumusannya yang harus jadi milik Bapak. Metode sekarang 1.419 kata "
       "(batas 1.420), jadi versi baru tidak boleh lebih panjang dari yang sekarang. Naskah kemungkinan sudah ±500 kata "
       "di atas batas jurnal — lebih pendek lebih baik.", italic=True)

s.task_card(
    "1", "Paragraf dial (Metode §2.6, l. 320–323)", "≤ 53 kata + judul",
    [
        "Teks Indonesia 13 Nov untuk paragraf ini: kata-kata Bapak sendiri, atau disusun AI? Kalau asli: cukup bilang \"dial asli saya\".",
        "Kalau ditulis ulang: E218b sumber angka apa, dan E220 mengulang apa (seed, latar, fold)?",
        "Judul memakai kata \"dial\" (idiom, R1-4) — judul Bapak sendiri?",
    ],
    "lembar fakta §1",
)
s.task_card(
    "2", "E221 — stabilitas peta prioritas (Metode §2.6, l. 325–328)", "≤ 43 kata + judul",
    [
        "Berapa permukaan prediksi, dari apa (seed × desain × algoritma), dilatih dengan data apa?",
        "Apa yang dibandingkan di bagian A (ensembel k vs 10, berapa subset per k)?",
        "F64: 405 itu pasangan seed tunggal untuk mengukur pergantian desil teratas — bagaimana Bapak menyebutnya?",
    ],
    "lembar fakta §2",
)
s.task_card(
    "3", "Label E222 (judul paragraf saja, l. 330–331)", "judul",
    ["Judul untuk paragraf empat dunia sintetis A–D (isi paragrafnya sudah tulisan Bapak, sesi 5)."],
    "lembar fakta §3",
)
s.task_card(
    "4", "E223 — interval dan regularisasi MaxEnt (Metode §2.6, l. 344–347)", "≤ 47 kata + judul",
    [
        "Bagian A: interval apa, untuk selisih apa, berapa sel dan seed? (bukan uji ekuivalensi formal)",
        "Bagian C: nilai β berapa saja, berapa desain dan seed, latar apa?",
    ],
    "lembar fakta §4",
)
s.task_card(
    "5", "E224 — menguji satu penjelasan null TGB (Metode §2.6, l. 349–351)", "≤ 21 kata + judul",
    [
        "Apa yang berbeda antara kedua lengan? Di mana rancangan dan aturan keputusannya dijelaskan (§3.6)?",
    ],
    "lembar fakta §5",
)
s.task_card(
    "6", "FS7 — dip di data nyata (Hasil §3.4, l. 515–517)", "≤ 46 kata (≤ 28 dengan FS8)",
    [
        "FS8: kalimat pertama mengulang kalimat tepat sebelumnya (l. 514) — dibuang? (usul: ya)",
        "Apa bedanya E218b dan E220 pada langkah pertama, dan apa yang terjadi sesudahnya di E220?",
    ],
    "lembar fakta §6",
)

s.table(
    [
        ["Cara pakai", ""],
        ["1", "Baca pertanyaan dan tabel fakta (FACTS_S8_C098.md). Tutup versi ChatGPT dan terjemahan Claude."],
        ["2", "Ketik atau dikte (/voice) dalam bahasa Indonesia, kata-kata sendiri. Kirim mentah, satu atau beberapa bagian per pesan."],
        ["3", "Kalau ada angka atau metode yang belum jelas, tanya di chat — dijelaskan, bukan untuk disalin."],
        ["4", "Saya terjemahkan, cocokkan setiap angka dengan berkas mentah, kirim daftar flag dengan default, lalu masukkan setelah Bapak setuju."],
    ],
    widths=[1.4, 15.8],
)

s.h("Fakta pokok (semua dihitung ulang 19 Nov)", level=1)
s.table(
    [
        ["Bagian", "Fakta", "Sumber"],
        ["Dial", "11 nilai hard_frac (0–1, langkah 0,1); E218b 5 seed × 3 algoritma = sumber §3.4–§3.5 dan Gambar 4; E220 20 seed × 3 algoritma, latar sendiri + latar seragam bersama pada fold yang sama", "e220_sweep.csv; E236 summary_full C"],
        ["E221", "10 × 3 × 3 = 90 permukaan, semua presensi; k vs 10, 50 subset per k; 405 = 45 pasangan seed × 3 desain × 3 algoritma (pergantian desil teratas)", "E221 README; e221_turnover_pairs.csv"],
        ["E223", "A: interval-t berpasangan 95 %, hybrid − acak, 12 sel (3 algoritma × 4 latar), 20 seed, bukan uji ekuivalensi formal; C: β 0,5 · 1,0 · 1,5 · 2,5 · 4,0 × 3 desain × 10 seed, latar bersama", "e223a_equivalence_ci.csv; e223c_maxent_beta.csv"],
        ["E224", "dunia A; satu lengan + road_dist sebagai fitur; 120 run, 30 pasangan per lengan; aturan keputusan ditetapkan sebelum eksperimen", "e224_runs.csv; e224_outcome.json"],
        ["FS7", "E218b 0,7208 → 0,7137 (dip −0,0071); E220 0,7071 → 0,7113, lalu naik di setiap langkah (10/10) sampai 0,8422", "summary_full C; e220_sweep.csv"],
    ],
    widths=[1.8, 10.6, 4.8],
)

s.h("Jangan ditulis", level=1)
s.bullets(
    "\"pre-registered\" untuk E217–E223 → hanya E224 (dan E235) (C082).",
    "\"equivalence test\" untuk E223 → interval-t berpasangan, bukan uji formal (F57, F58).  ·  \"k* = 7 stabil\" (C083).",
    "\"naik monoton\" untuk E218b → ada satu dip; untuk E220 boleh \"naik di setiap langkah\" (10/10).",
    "\"dial\", \"ladder\", \"home court\" tanpa penjelasan (R1-4)  ·  \"reviewer\", \"revisi\", \"versi sebelumnya\" (R1-1)  ·  \"§\" (R1-5).",
    "\"selalu\" / \"tidak pernah\" / \"semua\" tanpa pecahan di sebelahnya.",
)

s.save(OUT)
