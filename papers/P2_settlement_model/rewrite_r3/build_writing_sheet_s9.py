# Builds the P2 author-rewrite sheet for session 9 (30 Nov 2026) as a .docx: what the PI has to prepare, with the facts.
# Content rule (C093, C098): bullets, numbers and questions only -- no prose the PI could copy. The PI sends raw typing
# or Claude Code /voice dictation, with no other AI in between.
# Facts and sources: FACTS_S9_INTRO_CONCL_ABSTRACT.md (numbers re-verified 2026-11-30: verify_k1_numbers.py 39/39 on
# v0.4; references re-checked against Crossref the same day).
#   python papers/P2_settlement_model/rewrite_r3/build_writing_sheet_s9.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sheet_lib import Sheet  # noqa: E402

OUT = Path(__file__).resolve().parent / "LEMBAR_TULIS_S9_20261130.docx"

s = Sheet()
s.cover("LEMBAR TULIS — SESI 9",
        "P2 / JCAA #280 — yang perlu Bapak siapkan, beserta faktanya\n"
        "Introduction (bagian yang diminta reviewer) · persetujuan · 30 November 2026")

s.h("Aturan (tidak berubah)", level=1)
s.bullets(
    "**Kata-kata Bapak sendiri**: ketik kasar atau dikte /voice langsung ke Claude Code. Tanpa AI lain di tengah.",
    "**Tidak perlu rapi.** Bahasa lisan, salah ketik, tanpa tanda baca, \"[isi angkanya]\" — semua boleh. Bahasa Inggrisnya dirapikan saat diterjemahkan.",
    "**Sebut sumber cukup dengan nama dan tahun** (\"Lobo 2008\"). Kunci sitasinya saya pasang.",
    "**Lembar ini hanya berisi butir, angka dan pertanyaan.** Jangan dijadikan paragraf oleh AI lain.",
    "Tulis hanya yang Bapak pahami dan setujui. Butir yang tidak Bapak pakai boleh dilewati — saya tanyakan apakah sumbernya dibuang.",
)

s.h("Ringkasan: empat hal", level=1)
s.table([
    ["#", "Apa", "Perkiraan", "Kapan"],
    ["A1", "Satu kalimat: asal teks Indonesia sesi 1–6", "1 menit", "sekarang"],
    ["A2", "Empat alasan sebuah situs tidak tercatat (diminta Reviewer 2, ronde 1)", "≤ 120 kata", "sekarang"],
    ["A3", "Literatur: apa yang sudah diketahui, siapa di arkeologi (diminta Reviewer 1, ronde 1)", "≤ 190 kata", "sekarang"],
    ["A4", "Tiga studi terapan", "≤ 45 kata", "sekarang"],
    ["B", "Baca dan setujui: abstrak, Introduction, Conclusions, deklarasi AI, surat jawaban", "±2 halaman + surat", "setelah PDF beku"],
    ["C", "Login portal JCAA (tombol akhir Bapak yang tekan)", "5 menit", "saat unggah"],
    ["D", "Opsional: sisa Introduction, abstrak dan Conclusions baru", "±600–1.200 kata", "kalau ada tenaga"],
], widths=[1.0, 9.5, 3.0, 3.0])

s.para("Keadaan naskah: Methods, Results dan Discussion sudah tulisan Bapak (sesi 1–8). Kandidat v0.5 "
       "(submission_jcaa_v0.5.pdf, 31 hlm.) memuat abstrak, Introduction dan Conclusions yang dirakit hanya dari "
       "kalimat Bapak yang sudah ada. Yang tidak punya kalimat Bapak sama sekali adalah A2–A4 di bawah.", italic=True)

s.page_break()
s.h("BAGIAN A — wajib", level=1)

s.h("A1. Asal teks Indonesia sesi 1–6 (ledger C098)", level=2)
s.bullets(
    "Sesi 1–6 = Results §3.1–3.11 dan Methods §2.1–2.6, dikirim 3–16 November.",
    "Sudah dipastikan: lima potongan 16 Nov disusun ChatGPT dan sudah Bapak tulis ulang pada 20 Nov.",
    "**Pertanyaan:** selain lima potongan itu, apakah ada teks Indonesia sesi 1–6 yang disusun AI lain (bukan sekadar dibetulkan ejaannya)? Kalau ada: bagian mana?",
)
s.writebox(lines=3)

s.h("A2. Empat alasan sebuah situs tidak tercatat (tempat: Introduction; ≤ 120 kata)", level=2)
s.para("Mengapa wajib: di ronde 1 Reviewer 2 menilai pertanyaan penelitian \"Poor\" dan meminta pembedaan ini "
       "dinyatakan terang. Teks yang sekarang ada di sana tulisan Claude (v0.2).", italic=True)
s.table([
    ["Fakta", "Isi"],
    ["Empat mekanisme", "(1) lingkungannya tidak cocok — tidak pernah dihuni; (2) belum disurvei; (3) terkubur; (4) hancur"],
    ["Yang dimodelkan makalah ini", "hanya (1), kesesuaian lingkungan"],
    ["Tiga lainnya", "kerangka tafsir, bukan keluaran model"],
    ["Akibat untuk membaca peta", "skor rendah tidak membedakan \"tidak pernah dihuni\" dari \"terkubur\" atau \"hancur\"; skor tinggi tidak menyatakan ada situs"],
    ["Kaitan dengan teks Bapak", "§2.1 (tiga arti skor rendah), §3.11 dan §4.3 sudah memakai gagasan ini"],
], widths=[4.5, 12.0])
s.bullets(
    "**Pertanyaan 1:** apa saja alasan sebuah situs bisa tidak ada di catatan arkeologi?",
    "**Pertanyaan 2:** yang mana yang dimodelkan makalah ini, dan yang mana tidak?",
    "**Pertanyaan 3:** jadi skor rendah dan skor tinggi itu berarti apa, dan tidak berarti apa?",
    "Bentuk: daftar bernomor atau satu paragraf — pilihan Bapak.",
)
s.writebox(lines=9)

s.page_break()
s.h("A3. Literatur (tempat: Introduction; ≤ 190 kata)", level=2)
s.para("Mengapa wajib: di ronde 1 Reviewer 1 meminta temuan ini ditempatkan terhadap literatur pemodelan relung "
       "(ENM/SDM) dan meminta contoh arkeologi dikutip. Tanpa bagian ini daftar pustaka turun dari 30 ke 11.", italic=True)
s.table([
    ["Sumber", "Apa yang ditunjukkannya (butir, dari judul dan isi makalahnya)"],
    ["Lobo, Jiménez-Valverde & Real 2008", "AUC menyesatkan sebagai ukuran kinerja; nilainya bergantung pada luas wilayah/latar, jadi tidak sebanding antar model yang latarnya berbeda"],
    ["Barve dkk. 2011", "peran area yang dapat diakses (M); cara menetapkannya memengaruhi model dan evaluasinya"],
    ["Hijmans 2012", "bias penyortiran spasial menggelembungkan AUC validasi silang; kalibrasi dengan model nol"],
    ["Phillips dkk. 2009", "bias pemilihan sampel pada model presence-only; koreksi target-group background"],
    ["Barbet-Massin dkk. 2012; Senay dkk. 2013", "cara memilih pseudo-absence (bagaimana, di mana, berapa) mengubah kinerja yang dilaporkan"],
    ["Warren & Seifert 2011; Radosavljevic & Anderson 2014", "kompleksitas model, overfitting, dan kinerja kriteria pemilihan model pada MaxEnt"],
    ["Guillera-Arroita dkk. 2015; Lobo dkk. 2010", "model harus cocok dengan tujuan penerapan; sifat tak pasti dari \"absence\""],
    ["Banks dkk. 2006", "eco-cultural niche modelling: alat SDM untuk populasi manusia masa lalu"],
    ["Verhagen & Whitley 2012; Kvamme 2006", "pemodelan prediktif lokasi situs dalam arkeologi (teori dan tinjauan)"],
    ["Howey dkk. 2016; Noviello dkk. 2018; Yaworsky dkk. 2020", "penerapan pada data arkeologi: Michigan (monumen, 1000–1600 M); perbandingan model multiparametrik dan probabilistik; regresi dan machine learning di Grand Staircase-Escalante"],
    ["Franklin 2009", "buku rujukan pemetaan sebaran spesies"],
], widths=[5.5, 11.0])
s.bullets(
    "**Pertanyaan 1:** apa yang sudah diketahui tentang AUC dan titik latar?",
    "**Pertanyaan 2:** siapa yang sudah memakai pendekatan ini di arkeologi?",
    "**Pertanyaan 3:** di mana posisi makalah kita — apa yang kita ukur yang belum diukur di sana?",
    "Fakta posisi kita: desain sama, lipatan sama, dinilai pada latar sendiri **dan** latar bersama, pada dua set presensi (378 catatan dan 161 situs bersih); inflasi latar sendiri ≈ +0,04 sampai +0,05 AUC.",
    "Kalimat Bapak di §4.1 sudah mengutip Lobo 2008, Barve 2011, Phillips 2009, Hijmans 2012 — boleh selaras dengan itu.",
)
s.writebox(lines=12)

s.h("A4. Tiga studi terapan (tempat: Introduction; ≤ 45 kata)", level=2)
s.table([
    ["Sumber", "Fakta (dicek di teks makalahnya, 20 Okt)"],
    ["Castiello & Tonini 2021 (JCAA)", "Random Forest; permukiman Romawi, Kanton Zürich; 227 presensi; CV spasial 5 lipatan; AUC 0,71 dan 0,72; penulisnya menyebut \"acceptable\" / \"fair\""],
    ["Wang, Shi & Oguchi 2023", "Jepang (1.367 makam) dan Shaanxi (200 situs); AUC uji 0,82–0,90 untuk model mereka, MaxEnt 0,79–0,87"],
    ["Comer dkk. 2023", "cara mengambil sampel latih/uji mengubah kinerja terukur (sel acak lebih tinggi daripada leave-one-site-out; autokorelasi spasial). Paling dekat dengan argumen kita."],
], widths=[5.5, 11.0])
s.bullets("**Pertanyaan:** apa yang ditunjukkan studi terapan belakangan ini, dan mana yang paling dekat dengan temuan kita?",
          "Paket bacaan: READING_PACK_LINE156_20261102.md.")
s.writebox(lines=4)

s.page_break()
s.h("BAGIAN B — baca dan setujui (setelah PDF beku saya kirim)", level=1)
s.table([
    ["Bagian", "Yang Bapak periksa", "Jawaban"],
    ["Abstrak (299 kata)", "12 kalimat Bapak dari passage 4, §3.3, §3.4, §3.10, §4.1 — urutannya wajar? ada yang kurang?", "ok / ubah"],
    ["Introduction", "pertanyaan penelitian → Tabel 1 → paragraf \"ladder\" → A2–A4 dari Bapak", "ok / ubah"],
    ["Conclusions", "13 kalimat Bapak dari §3.2–3.4, §3.8, §3.10, §3.11, §4.1", "ok / ubah"],
    ["Caption", "tinggal label dan keterangan simbol; kalimat tafsir dibuang", "ok / ubah"],
    ["Judul subbagian", "ada yang masih dari versi lama — Bapak terima atau ganti?", "terima / ganti"],
    ["Deklarasi AI", "fakta di bawah — benar dan lengkap?", "ok / koreksi"],
    ["Surat jawaban", "tiap butir reviewer → tempat di naskah → kutipan teks Bapak", "ok / ubah"],
    ["Bawaan 30 Nov", "F79 \"at most 50\"; F82 \"(E218b)\"; FS7 28 kata; C099 angka 16,4–31,1 % dan 26,4–37,8 %", "ok / batalkan"],
], widths=[3.5, 10.0, 3.0])

s.h("Fakta untuk deklarasi AI (harus sama dengan yang terjadi)", level=2)
s.bullets(
    "**Claude (Anthropic):** menulis dan memperbaiki kode analisis, membuat gambar; menyusun draf desain eksperimen di §2.6 (begitu bunyi deklarasi yang sekarang — benar?); pengecekan referensi (Crossref, isi makalah); penghitungan ulang semua angka dari berkas mentah; **menerjemahkan teks Indonesia penulis ke bahasa Inggris dan memeriksa bahasanya**.",
    "**Kalau kandidat v0.5 dipakai:** abstrak, Conclusions dan sebagian Introduction dirakit dari kalimat penulis sendiri; pemilihan dan urutan kalimat dibantu Claude. Label dan keterangan simbol pada caption disiapkan dengan Claude.",
    "**ChatGPT (OpenAI):** diskusi, curah gagasan, penjelasan metode, menguji keputusan; pembetulan ejaan/tata bahasa pada sebagian draf Indonesia (pernyataan Bapak 19–20 Nov).",
    "**Tidak dilakukan AI:** menyusun kalimat Methods, Results, Discussion (sesi 1–8) — dengan catatan jawaban A1.",
    "Pertanyaan penelitian, keputusan apa yang diuji dan diklaim, dan tafsir: penulis.",
)

s.h("BAGIAN C — login portal", level=1)
s.bullets("account.journal.caa-international.org → Bapak login di browser yang saya buka; saya unggah naskah, suplemen, surat; Bapak tekan tombol akhir; saya unduh balik dan bandingkan (G12); abstrak polos dikirim di Review Discussion.")

s.page_break()
s.h("BAGIAN D — opsional (kalau ada tenaga): sisa Introduction", level=1)
s.para("Tanpa bagian ini naskah tetap menjawab reviewer. Dengan bagian ini Introduction kembali selengkap versi ronde 2.", italic=True)
s.task_card(
    "D1", "Pembuka: dua kalimat konteks sebelum pertanyaan penelitian", "≤ 66 kata",
    [
        "Mengapa pemodelan permukiman di Jawa Timur sulit menurut Bapak?",
        "Butir yang sekarang ada: catatan dibentuk oleh pelestarian dan penemuan; peta situs mengikuti riwayat survei; tefra dapat mengubur permukaan lama; label pseudo-absence berisik; validasi menggelembung bila ketergantungan spasial salah ditangani.",
        "Jangan menjanjikan temuan soal penguburan vulkanik — naskah tidak mengklaimnya.",
    ],
    "lembar fakta I1",
)
s.task_card(
    "D2", "Apa itu model presence–background, dan mengapa evaluasinya sulit", "≤ 250 kata",
    [
        "Model belajar dari presensi + titik latar yang mewakili lingkungan tersedia (Elith 2006; Phillips 2006); dipakai di arkeologi (Verhagen & Whitley 2012; Kvamme 2006).",
        "Peka terhadap bias pemilihan sampel (Phillips 2009; Araújo & Guisan 2006; Wisz & Guisan 2009; Lobo 2010); TGB = latar dari area yang mungkin terjangkau survei.",
        "Titik negatif uji diambil dari latar yang sama dengan latihan → dua desain yang dinilai pada latar masing-masing tidak sebanding.",
        "Pembagian acak melebih-lebihkan kinerja bila data mengelompok (Hijmans 2012; Roberts 2017); CV berblok spasial dianjurkan (Valavi 2019) — tetapi blok menentukan di mana lipatan berada, bukan dari latar mana negatif uji diambil.",
    ],
    "lembar fakta I2–I3",
)
s.task_card(
    "D3", "Kontribusi makalah", "≤ 146 kata",
    [
        "Perbandingan dijalankan utuh pada satu dataset (desain sama, lipatan sama, latar sendiri dan latar bersama) → artefaknya diukur (§3.2).",
        "Kriteria latar sendiri tidak punya optimum di dalam rentang (§3.4). Klaim \"kami tidak mengetahui pengukuran serupa\" — dipertahankan?",
        "Besarnya: inflasi +0,037 (378 catatan), +0,041 (161 situs), +0,047 (kontras sepuluh seed) — setingkat dengan kenaikan yang dilaporkan sebagai hasil (+0,092).",
        "Sejak K1: pada 378 catatan kenaikan desain hilang (−0,014); pada 161 situs sebagian nyata (+0,051).",
    ],
    "lembar fakta I9",
)
s.task_card(
    "D4", "Wilayah studi + caption Gambar 1", "≤ 119 + 46 kata",
    [
        "Jawa Timur, ±111–115° BT, 9–6,5° LS, EPSG:32749; 378 catatan presensi; 13 pusat vulkanik di dalam batas (hanya diagnostik).",
        "F83: teks lama menyebut 378 presensi bagian dari catatan Hindu–Buddha abad 8–15, padahal §2.1 Bapak menyatakan 124 monumen modern dan 13 salah tempat/bukan situs → harus konsisten dengan §2.1.",
        "Kalimat periode/kerajaan/candi contoh tidak bersitasi: nyatakan dari pengetahuan Bapak dengan sumber, atau tinggalkan.",
        "Gambar 1: 161 terisi (bersih), 217 kosong (lainnya), garis 20 km dan 40 km, inset.",
    ],
    "lembar fakta I10–I11",
)
s.task_card(
    "D5", "Abstrak dan Conclusions baru (pengganti versi rakitan)", "≤ 300 dan ≤ 320 kata",
    [
        "Ladder 0,659 → 0,751; 378 catatan −0,014 [−0,021; −0,005]; river_dist +0,042; 161 situs +0,051 [+0,039; +0,063], 29/30 sel; paruh terpisah +0,0505 / +0,0516.",
        "Inflasi hybrid: 60/60 sel (378), 54/60 (161), 240/240 run sintetis; kriteria: maksimum di ujung rentang.",
        "Peta prioritas: dua ensembel lima-seed terpisah → Jaccard 0,76–0,86 (378) dan 0,70–0,77 (161); tujuh seed = minimum, bukan jaminan.",
        "Di atas ±1.000 m elevasi dan kedekatan vulkanik tak terpisahkan (97,5 % lahan di sana vulkanik).",
        "Protokol empat langkah (§4.4, tulisan Bapak).",
    ],
    "lembar fakta C1–C2, A",
)

s.save(OUT)
print("wrote", OUT)
