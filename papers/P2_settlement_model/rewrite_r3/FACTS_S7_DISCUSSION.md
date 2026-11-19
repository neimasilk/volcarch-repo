# Sesi 7 — Diskusi §4.1–4.5 + Limitations — lembar fakta untuk PI (17–18 Nov 2026)

**Aturan (16 Nov, C098):** butir dan angka saja, tanpa kalimat siap pakai. Kalimat naskah **diketik Bapak sendiri** dan
ditandai **TEKS NASKAH**; hanya itu yang saya terjemahkan. Lembar ini bahan, bukan teks. **Jangan diberikan ke AI lain
untuk dijadikan paragraf.** Berdiskusi tentang isinya dengan AI lain boleh (dinyatakan di deklarasi).
Semua angka di bawah **dihitung ulang 16 Nov** dari berkas hasil (sumber di kolom kanan; §10).

---

## 0. Peta authorship

- Diskusi v0.4 = v0.3, **identik** (diff 0 baris).
- **Seluruhnya teks Claude** (v0.2–v0.3, plus suntingan K1 2 Nov: §4.1 dua suntingan, §4.4 P6/P7, Limitations butir 4
  kalimat kedua, butir 9, butir 10 — `PI_PROSE_LOG_R2.md` sesi 6), **kecuali Limitations butir 6** = passage 3b Bapak
  (21 Okt; E235, elevasi vs vulkanik).
- Judul keenam subbagian, kalimat pengantar §4.5, dan kepala tebal setiap butir (protokol, Limitations) juga teks Claude.
- Passage 8 A–E Bapak (22 Okt) masuk ke §1, §2.4, §2.5 dan §3 — **tidak ada** yang di Diskusi.

## 1. Anggaran kata

| Bagian | Cara hitung kita* | Kata yang dibaca** |
|---|---|---|
| §4.1 Hold the evaluation background fixed | 207 | 228 |
| §4.2 The archaeological content is in the background | 102 | 102 |
| §4.3 A suitability surface is not a discovery map | 35 | 36 |
| §4.4 Implications for heritage management in East Java | 149 | 150 |
| §4.5 The corrected protocol | 85 | 109 |
| §4.6 Limitations (10 butir; butir 6 Bapak = 44) | 303 | 398 |
| **Total** | **881** | **1.023** |

\* sama dengan cara hitung Metode (membuang teks di dalam `\textbf{…}`, `\emph{…}`, `\texttt{…}`) — dipakai untuk
membandingkan dengan v0.3. \** teks tebal/miring ikut dihitung.

- Yang Bapak tulis ulang: **± 840 (cara hitung kita) / ± 970 kata yang dibaca**.
- **Usulan default:** Diskusi **≤ 881** dengan cara hitung kita (tidak lebih panjang dari v0.3), sama dengan aturan
  Metode. Butir Limitations baru (F73) harus dibayar dengan pemendekan di tempat lain.
- Batas jurnal: 11.500 kata **termasuk** referensi, tabel dan caption. Prosa §1–§5 sekarang (cara hitung kita): Intro
  1.239 · Metode 1.419 · Hasil 3.690 · Diskusi 881 · Kesimpulan 324 = **7.553**. Total menurut cara jurnal belum diukur
  di sesi ini — cek sebelum freeze.

---

## 2. §4.1 Hold the evaluation background fixed (207)

**Isi sekarang (poin, bukan kalimat):** temuan metodologis pokok (perbandingan desain latar tidak teridentifikasi tanpa
latar evaluasi tetap) · keuntungan nyata bergantung pada data presensi · inflasi tidak bergantung pada data · posisi
terhadap literatur + yang baru (mekanisme + kuantifikasi) · rekomendasi praktis · kaitan ke Barve et al. (2011) ·
penutup tentang model sendiri.

| Fakta | Nilai | Sumber |
|---|---|---|
| Kenaikan tangga yang dulu dilaporkan | +0,092 (E007 → E013, latar sendiri) | §3.1; E223 A |
| Desain ulang latar, **latar bersama**, set lengkap (378) | **−0,0142** (5 seed × 3 algoritma) | E217b `e217b_raw_results.csv`; E236 `summary_full.json` |
| Sama, dinilai pada **latar sendiri**, set lengkap | +0,0316 (MaxEnt +0,0145 · XGBoost +0,0431 · RF +0,0373) | idem |
| Desain ulang, latar bersama, **set bersih (161)** | **+0,0507** (5 seed); **+0,0510** [+0,039; +0,063] (10 seed; dihitung dari 30 sel mentah `A_seeds10/e217b_raw_results.csv`, fitur terrain_river = 0,05104, sama dengan `ci_check.py` dan README E236. "0,0511" di `e217b_outcome.json` adalah rata-rata tiga angka per algoritma yang sudah dibulatkan — jangan dipakai; koreksi 19 Nov ditarik); 29/30 sel positif | E236 `A_e217b`, `A_seeds10`; §3.3 |
| Sama, latar sendiri, set bersih (10 seed) | +0,0977 → di §3.3 "+0,098"; selisih +0,047 | E236 `A_seeds10/e217b_outcome.json` |
| Inflasi latar sendiri hybrid, set lengkap | rata-rata **+0,037**; **60/60** sel seed × algoritma positif (rentang +0,005 … +0,084) | E218 `e218_stageA_raw.csv`; E236 `summary_full` B |
| Sama, set bersih | rata-rata **+0,041**; **54/60** (rentang −0,035 … +0,125) | E236 `summary_clean` B |
| Inflasi hybrid, sintetis | **240/240** run (median +0,238); semua desain 343/360 (95,3 %) | E222 `e222_runs.csv` |
| Hybrid unggul atas acak — set lengkap | **hanya** pada latar hybrid sendiri (3/3 algoritma); 0 pada seragam, TGB, berstrata | E218 A |
| Hybrid unggul atas acak — **set bersih** | pada **keempat** latar (3/3 algoritma di tiap latar) → verdict MIXED | E236 `summary_clean` B |
| Mekanisme | kriteria latar sendiri tanpa optimum di dalam rentang (§3.4) | §3.4 |
| Rujukan yang sekarang dipakai | Phillips et al. 2009 · Lobo et al. 2008 · Hijmans 2012 · Barve et al. 2011 (semua ada di `references.bib`) | bib |

## 3. §4.2 The archaeological content is in the background (102)

- **F51 — wajib bertahan:** gagasan bahwa yang membuat model presence–background "arkeologis" adalah **desain latarnya**
  (pernyataan tentang di mana survei bisa mendeteksi situs), bukan label set; dan bahwa hal yang sama itulah yang
  mencemari evaluasinya (model dinilai terhadap latar yang sama). Penutup §2.4 yang memuat gagasan ini sudah dibuang
  13 Nov, jadi **sekarang hanya di sini**.
- TGB dan hybrid = pilihan arkeologis, bukan kemudahan sampling.
- Tidak ada angka di subbagian ini.

## 4. §4.3 A suitability surface is not a discovery map (35)

- Keluaran = permukaan kesesuaian dengan batas yang dinyatakan, bukan peta letak situs.
- Kesesuaian rendah ≠ "terkubur"/"hancur"; tinggi ≠ "ada situs" → rujuk §1.2 (empat alasan situs tidak tercatat).
- **F75:** tumpang tindih dengan judul §3.11 ("What a suitability surface cannot show…") dan §1.2.

## 5. §4.4 Implications for heritage management in East Java (149)

| Fakta | Nilai | Sumber |
|---|---|---|
| Dasar hukum | UU No. 11 Tahun 2010 tentang Cagar Budaya | — |
| Lembaga | Balai Pelestarian Kebudayaan (BPK) Wilayah XI (Jawa Timur); sampai 2022 BPCB Jawa Timur | dicek 2 Nov (web; Permendikbudristek No. 33/2022; klausul pencabutan belum dibaca) |
| Pergantian desil teratas antar-seed, set lengkap | **28,1–47,4 %** (405 pasangan) | E221 `e221_turnover_pairs.csv`; §3.8 |
| Sama, set bersih | **41,6–54,8 %** | E236 `summary_clean` D; §3.3 |
| Persetujuan dua ensembel 5 seed saling lepas | lengkap **J 0,76–0,86** · bersih **J 0,70–0,77** | E236 `F_disjoint_*`; §3.3, caption Gambar 6 |
| Satu run vs ensembel 10 seed (lengkap) | J 0,65–0,68 (XGB), 0,77–0,80 (RF), 0,78–0,79 (MaxEnt) | E221 README |
| Lantai seed (aturan line 01 #3) | ≥ 7 seed untuk peta/AUC yang dipublikasi — **sebagai lantai** | `lines/01_spatial/CLAUDE.md`; C083 |
| Rasio kepadatan inti kokoh : pinggiran, set lengkap | **1,93 (RF) · 4,34 (XGB) · 5,62 (MaxEnt)** → "1,9–5,6×" | E221 `e221_priority_sets.csv` |
| Sama, set bersih | **2,54 (RF) · 8,51 (XGB) · 5,30 (MaxEnt)** → "2,5–8,5×" | E236 `summary_clean` D |
| Situs di pinggiran, set bersih | 5 (XGB) · 15 (RF) · 5 (MaxEnt) | E236 `D_e221/e221_priority_sets.csv` |

- Isi sekarang (poin): kerangka Cagar Budaya + peran BPK · dua syarat pemakaian operasional (ensembel seed; kesesuaian ≠
  kehadiran) · inti kokoh = alat prioritas, bukan prediksi.

## 6. §4.5 The corrected protocol (85; empat butir)

| Butir sekarang | Dasar di Hasil |
|---|---|
| Latar evaluasi tetap saat membandingkan desain; angka latar sendiri hanya berdampingan dengan angka latar bersama | §3.2, §3.3 |
| Nyatakan domain ketersediaan setiap metrik (desain latar, benchmark, aturan pemilihan) | §2.2; aturan line 01 #2 |
| Ensembel seed (≥ 7) + persetujuan antar-ensembel saling lepas; inti kokoh + pinggiran, bukan peta satu seed | §3.8, §3.3 |
| Kriteria tidak boleh menentukan kapan berhenti; alasan berhenti dari luar kriteria | §3.4, §3.3 (set bersih) |

## 7. §4.6 Limitations (303; sepuluh butir)

| # | Butir sekarang (poin) | Fakta terverifikasi | Flag |
|---|---|---|---|
| 1 | celah kalibrasi sintetis–nyata pada hard_frac 0,30 | grid E013 (≤ 0,30): data nyata → kriteria memilih hybrid(0,30), biaya +0,0044; sintetis → acak **50/60**, TGB **10/60**, hybrid 0/60 | **F66** |
| 2 | tanda kemiringan "truth" bergantung rezim | sintetis: AUC sejati +0,0764 (0,0 → 1,0); nyata lengkap: AUC **latar bersama** 0,6991 → 0,6018 (−0,0973); nyata bersih: 0,680 (0,0) · 0,713 (0,3) · 0,656 (1,0) — tidak monoton | **F67** |
| 3 | empat rezim sintetis bukan hasil universal | dunia A + B (60 pasangan): TGB − acak, AUC sejati **−0,0004**, TGB > acak **27/60**; Jaccard −0,010, **28/60** (§3.6); dunia C −0,0010 (17/30), D +0,0022 (22/30); n ≈ 300–500 presensi | **F65** |
| 4 | lantai deteksi ± +0,03 pada n = 378 | E223 B: 29 replikasi bootstrap blok; batas atas +0,008 / +0,025 / +0,026; efek < ± +0,03 tidak bisa disingkirkan; set bersih 161 → lantai lebih besar; interval set bersih atas seed, bukan atas situs | — |
| 5 | Boyce = cek arah, bukan pemilih | median korelasi peringkat per run: **+0,50** dengan Jaccard peta, **+0,54** dengan AUC sejati (60 run, dunia A + B) | — |
| 6 | **(Bapak, passage 3b)** elevasi vs vulkanik di atas ± 1.000 m (800–1.200 m) | tidak disentuh | — |
| 7 | dekomposisi dua tahap "cocok tetapi kosong" = pekerjaan lanjut | butuh prediksi tingkat situs + data kedalaman timbunan | — |
| 8 | transfer ke luar Jawa Timur belum diuji | — | — |
| 9 | set bersih ditentukan aturan kita sendiri | 378 → 161 (85 geokode nama, 124 monumen modern, 8 non-situs) | — |
| 10 | pinggiran set bersih hanya 5 / 15 / 5 situs | lihat §5 | — |

**Belum ada di Limitations (F73):** null TGB tetap tak terjelaskan (E224 gagal); manipulasi E224 **tidak bersih** —
korelasi `road_dist` dengan fitur yang ada: river_dist **+0,49**, elevation +0,31, tri +0,29, slope +0,28, twi −0,22,
aspect 0,00 (Pearson, sel bingkai; `E224/results/run_log.txt`) → dicatat FAILED, bukan REFUTED; **F15:** uji TGB yang
bersih butuh permukaan upaya survei yang ortogonal terhadap medan — pekerjaan lanjut.

---

## 8. Hasil yang belum dibawa ke Diskusi (Bapak putuskan — F71, F74)

- **Set bersih:** kriteria bukan hanya tidak berhenti, tetapi mengarah ke konfigurasi dengan skor latar bersama
  **terendah** (own 0,697 → 0,866; common 0,680 / 0,713 / 0,656 pada 0,0 / 0,3 / 1,0) — §3.3.
- **Desain kuota gagal** di dunia C (AUC sejati −0,2457; Jaccard −0,4688; 0/30) dan D (−0,2027; −0,2826; 0/30) — §3.11.
- **Diagnostik vulkanik dikoreksi:** Test 1 verdict GREY_ZONE (jalan 0,307); korelasi jarak gunung −0,243 (7 pusat) /
  −0,281 (13 pusat) — §3.9, §2.4.
- **E235:** hanya hybrid yang memenuhi kriteria SPECIFIC; ringkasan tiga desain INCONCLUSIVE — §3.10, Limitations 6.

## 9. Keputusan untuk Bapak — satu daftar, dengan default

| # | Tempat | Soal | Default |
|---|---|---|---|
| **F65** | Lim. 3 | −0,0004 dan 27/60 adalah TGB − acak pada **AUC sejati, dunia A + B saja**; teks sekarang menyebutnya "across the four worlds" dan "no background design exceeded uniform"; §3.6 memakai 28/60 pada **Jaccard** | sebut lingkup (A + B) dan metriknya; atau rujuk §3.6 saja |
| **F66** | Lim. 1 | "random on synthetic" tanpa pecahan (aturan line 01 #4) | acak 50/60, TGB 10/60 |
| **F67** | Lim. 2 | di data nyata tidak ada "truth"; yang ada AUC latar bersama; di set bersih tidak monoton | sebut besaran di tiap sisi; set bersih disebut atau dikecualikan |
| **F68** | §4.4 | 28–47 % hanya set lengkap; K1 meminta kedua set | dua-duanya (28–47 % / 42–55 %) |
| **F69** | §4.4, §4.5 | "≥ 7 seed" boleh sebagai lantai; jangan "k\* = 7 stabil" (C083) | lantai 7 seed + persetujuan ensembel saling lepas (seperti sekarang) |
| **F70** | §4.1 | di set bersih hybrid unggul di keempat latar — ada keuntungan nyata di sana | pisahkan "inflasi (tak bergantung data)" dari "keuntungan (bergantung data)" seperti §3.3 |
| **F71** | §4.1 atau §4.5 | temuan set bersih "kriteria mengarah ke skor terendah" belum ada di Diskusi | Bapak putuskan; tidak wajib |
| **F72** | §4.2 | F51 hanya hidup di sini | wajib dipertahankan |
| **F73** | Lim. (baru) | null TGB + manipulasi E224 tidak bersih (+0,49) + F15 | satu butir baru Bapak (± 40 kata), dibayar dari butir lain |
| **F74** | Diskusi | kuota gagal (§3.11), diagnostik vulkanik (§3.9) belum dibahas | tidak ditambah (panjang) |
| **F75** | §4.3 | tumpang tindih dengan §3.11 dan §1.2 | Bapak pilih: tetap pendek / gabung ke §4.4 / buang |
| **F76** | semua | judul subbagian + kepala tebal butir = teks Claude | Bapak menulis judulnya sendiri (atau menyatakan "judul tetap") |

## 10. Jangan ditulis

- "selalu terinflasi" → 343/360 (95,3 %) sintetis; hybrid 240/240; nyata 60/60 (lengkap), 54/60 (bersih). (K3)
- "memilih desain terburuk" → memilih hybrid(1,0), yang bukan terburuk; biaya median +0,194 terhadap desain terbaik. (K5)
- "naik monoton" untuk data nyata → satu dip di E218b; maksimum di ujung rentang yang diuji. (K6)
- "2–5,6×" → 1,9–5,6× (1,93 / 4,34 / 5,62). (K7)
- "Test 1 lulus" → GREY_ZONE. (C094)
- "null TGB dijelaskan / diprediksi" → E224 gagal; null tak terjelaskan. (K4)
- "pre-registered" untuk E217–E223 → hanya E224 (dan E235). (C082)
- "AUC sejati" untuk data nyata → hanya AUC latar bersama.
- "k\* = 7 stabil". (C083)
- "reviewer", "revisi", "versi sebelumnya" (R1-1); "§" (R1-5); idiom tanpa penjelasan — "dial", "ladder", "home court"
  (R1-4).
- "selalu" / "tidak pernah" / "semua" tanpa pecahan di sebelahnya. (aturan line 01 #4)

## 11. Sumber (dibaca / dihitung 16 Nov)

`revision_ammo/verify_headline_numbers.py` (dijalankan 16 Nov: 64 cek, 4 ketidakcocokan = klaim K5/K6/K7/G1c yang sudah
ditarik; laporan `SIG_G1_VERIFICATION_20260803.md` tidak berubah) · `experiments/E222_synthetic_ground_truth/results/`
`e222_runs.csv` (Boyce +0,5009 / +0,5429; hybrid 240/240, median +0,2382), `e222c_runs.csv`, `e222d_runs.csv` ·
`E236_p2_presence_sensitivity/results/summary_full.json`, `summary_clean.json`, `A_e217b/`, `A_seeds10/`,
`D_e221/e221_priority_sets.csv`, `F_disjoint_*.csv` · `E221_seed_ensemble_stability/results/e221_turnover_pairs.csv`,
`README.md` · `E223_statistical_robustness/README.md` · `E224_road_feature_tgb/README.md`, `results/run_log.txt` ·
`submission_jcaa_v0.4.tex` §3.2–§3.11, §4 · `PI_PROSE_LOG_R2.md` (passage 3b, sesi 6) · `PI_PROSE_LOG_R3.md` (F15, F51) ·
`REVISION_JCAA_R2_20261019.md` (R1-1 … R1-9, R2-1, R2-2) · ledger C082, C083, C094, C098.
