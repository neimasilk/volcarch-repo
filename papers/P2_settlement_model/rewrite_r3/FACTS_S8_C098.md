# Sesi 8 — lima bagian C098 + cek paragraf dial — lembar fakta untuk PI (20 Nov 2026)

**Aturan (16 + 19 Nov, C098):** butir dan angka saja, tanpa kalimat siap pakai. Kirim **ketikan mentah** atau **dikte
`/voice`** langsung ke Claude Code — tanpa AI lain di tengah, termasuk untuk sekadar dibetulkan. Salah ketik, singkatan,
tanpa tanda baca, dan tempat kosong "[isi …]" tidak masalah. **Jangan membuka versi ChatGPT 16 Nov atau terjemahan
Inggris Claude saat menulis** — draf AI yang diganti kata-katanya tetap draf AI (pelajaran 19 Nov).
Semua angka di bawah **dihitung ulang 19 Nov** dari berkas hasil mentah (sumber di kolom kanan).

---

## 0. Apa yang dikerjakan dan berapa panjangnya

| # | Bagian | Tempat di tex v0.4 | Kata sekarang (dibaca) | Batas |
|---|---|---|---|---|
| 1 | Paragraf dial (Metode §2.6) | l. 320–323, tanda `PROVENANCE-CHECK` | 53 + judul | ≤ 53 |
| 2 | E221 (Metode §2.6) | l. 325–328 | 43 + judul | ≤ 43 (+ F64 dibayar di tempat lain) |
| 3 | Label E222 (judul paragraf) | l. 330–331 | judul saja | judul |
| 4 | E223 (Metode §2.6) | l. 344–347 | 47 + judul | ≤ 47 |
| 5 | E224 (Metode §2.6) | l. 349–351 | 21 + judul | ≤ 21 |
| 6 | FS7 (Hasil §3.4) | l. 515–517 | 46 | ≤ 46 (FS8: −18 kalau kalimat pertama dibuang) |

- **Metode sekarang 1.419 kata (batas 1.420).** Versi baru tidak boleh lebih panjang dari yang sekarang.
- Naskah secara keseluruhan kemungkinan sudah **±500 kata di atas 11.500** (hitungan kasar 19 Nov) — lebih pendek lebih baik.
- Freeze baru boleh kalau `grep -c "AI-COMPOSED-REWRITE\|PROVENANCE-CHECK" submission_jcaa_v0.4.tex` = 0 (sekarang 6).

## 1. Paragraf dial — cek asal teks dulu

- **Pertanyaan untuk Bapak:** teks Indonesia 13 Nov untuk paragraf ini — kata-kata Bapak sendiri, atau disusun AI?
  - Kalau **kata-kata Bapak sendiri** → cukup bilang "dial asli saya"; tandanya saya hapus, teks tetap.
  - Kalau **disusun AI** → tulis ulang dari butir di bawah.
- **Judul paragraf memakai kata "dial"** — idiom yang diminta R1 untuk dijelaskan atau dihindari (R1-4); ini satu-satunya
  "dial" yang tampak di naskah. Kalau ditulis ulang, Bapak tulis judul sendiri.

| Fakta | Nilai | Sumber |
|---|---|---|
| Nilai `hard_frac` yang diuji pada desain hybrid | 11 nilai, 0 sampai 1, langkah 0,1 | E220 `e220_sweep.csv` |
| E218b | 5 seed × 3 algoritma; sumber angka §3.4–§3.5 dan Gambar 4 (C097 = A) | E236 `summary_full.json` C |
| E220 | 20 seed × 3 algoritma; menilai latar sendiri **dan** latar seragam bersama **pada fold yang sama** | `e220_sweep.csv` (kolom `auc_own`, `auc_common`) |

## 2. E221 — stabilitas peta prioritas terhadap seed

| Fakta | Nilai | Sumber |
|---|---|---|
| Permukaan prediksi | 10 seed × 3 desain × 3 algoritma = **90** permukaan, seluruh wilayah studi, dilatih dengan semua presensi | E221 README "Method" |
| Bagian A | Jaccard desil teratas antara ensembel k seed dan ensembel 10 seed; **50 subset per k** | E221 README; `e221_stabilisation_curve.csv` |
| **F64** — 405 itu apa | **405 = pasangan seed tunggal** (45 pasangan × 3 desain × 3 algoritma), untuk mengukur pergantian (turnover) desil teratas — **bukan** jumlah perbandingan k-vs-10 | `e221_turnover_pairs.csv` (405 baris, 45 per algoritma × desain) |
| Bagian B | inti kokoh (desil teratas di ketiga desain) vs pinggiran (hanya satu desain) — sudah dijelaskan di §3.8 | README; §3.8 |

- Teks sekarang ("in total, 405 pairwise comparisons are computed") bisa dibaca sebagai total perbandingan k-vs-10 → F64.

## 3. Label E222 (judul paragraf saja)

- Isi paragrafnya sudah tulisan Bapak (sesi 5, 12 Nov). Yang disusun ChatGPT hanya **judulnya**.
- Fakta: E222 = empat dunia sintetis A–D di kisi Jawa Timur yang nyata, kebenaran (intensitas) diketahui.

## 4. E223 — interval dan regularisasi MaxEnt

| Fakta | Nilai | Sumber |
|---|---|---|
| Bagian A | interval-t berpasangan 95 % untuk selisih AUC hybrid − acak; **12 sel** = 3 algoritma × 4 latar evaluasi (hybrid, stratified, TGB, uniform); **20 seed** per sel; sel E218 | `e223a_equivalence_ci.csv` (12 baris, n = 20) |
| Bukan apa | **bukan uji ekuivalensi formal** (F58) — jangan sebut "equivalence test" (F57) | — |
| Bagian C | MaxEnt, **β = 0,5 · 1,0 · 1,5 · 2,5 · 4,0**; 3 desain × 10 seed; latar bersama | `e223c_maxent_beta.csv` (seed 10, β 5, desain 3) |
| Hasil C (sudah di Hasil) | selisih hybrid − acak −0,020 … −0,022 di setiap β; positif 1/10 | `e223c_beta_summary.csv` |

## 5. E224 — menguji satu penjelasan untuk null TGB

| Fakta | Nilai | Sumber |
|---|---|---|
| Rancangan | dunia A; satu lengan menambahkan `road_dist` sebagai fitur model, lengan kontrol tanpa itu | `e224_runs.csv` (`arm`: no_road / with_road) |
| Ukuran | **120 run**; 30 pasangan per lengan; 10 dunia (realisasi) | `e224_runs.csv`, `e224_outcome.json` |
| Aturan keputusan | ditetapkan **sebelum** eksperimen dijalankan (satu-satunya yang pra-registrasi di E217–E224) | E224 DESIGN; §3.6 |
| Hasil dan catatan | sudah ditulis di §3.6 (Bapak) — paragraf Metode cukup menyebut rancangan dan merujuk §3.6 | §3.6 l. 555–563 |

## 6. FS7 — Hasil §3.4 (dip di data nyata)

| Fakta | Nilai | Sumber |
|---|---|---|
| E218b, latar sendiri | 0,7208 → **0,7137** ketika `hard_frac` 0,0 → 0,1 (satu dip, −0,0071) | E236 `summary_full.json` C |
| E220, latar sendiri | 0,7071 → 0,7113 pada langkah pertama, lalu **naik di setiap langkah** sampai **0,8422** (10/10 langkah naik) | `e220_sweep.csv` |
| E220, latar bersama (untuk konteks) | 0,6945 → 0,6010 | `e220_sweep.csv` |
| **FS8** | kalimat pertama FS7 ("In E218b, the own-background AUC falls from 0.7208 to 0.7137 …") **mengulang kalimat tepat sebelumnya** (l. 514: "one dip of 0.0071 between 0.0 and 0.1"). Usul: dibuang (−18 kata); "dip" di kalimat berikutnya tetap punya rujukan | l. 514–516 |

## 7. Jangan ditulis

- "pre-registered" untuk E217–E223 → hanya E224 (dan E235). (C082)
- "equivalence test" / "uji ekuivalensi" untuk E223 → interval-t berpasangan, bukan uji formal. (F57, F58)
- "k\* = 7 stabil". (C083)
- "naik monoton" untuk E218b → ada satu dip; untuk E220 boleh "naik di setiap langkah" (10/10).
- "dial", "ladder", "home court" tanpa penjelasan. (R1-4) · "reviewer", "revisi", "versi sebelumnya". (R1-1) · "§". (R1-5)
- "selalu" / "tidak pernah" / "semua" tanpa pecahan di sebelahnya. (aturan line 01 #4)

## 8. Sumber (dihitung ulang 19 Nov)

`experiments/E220_wrong_direction_selection/results/e220_sweep.csv` (20 seed, 11 nilai, own 0,7071 → 0,8422 naik
10/10 langkah; common 0,6945 → 0,6010) · `E221_seed_ensemble_stability/README.md`, `results/e221_turnover_pairs.csv`
(405 = 45 × 9), `results/e221_stabilisation_curve.csv` · `E223_statistical_robustness/results/e223a_equivalence_ci.csv`
(12 sel, n = 20), `e223c_maxent_beta.csv` (10 seed × 5 β × 3 desain), `e223c_beta_summary.csv` ·
`E224_road_feature_tgb/results/e224_runs.csv` (120 run), `e224_outcome.json` (30 pasangan per lengan; korelasi
road_dist–river_dist +0,4916) · `E236_p2_presence_sensitivity/results/summary_full.json` C (0,7208 → 0,7137 → 0,8435) ·
`submission_jcaa_v0.4.tex` l. 320–351, 512–519 · `PI_PROSE_LOG_R3.md` sesi 6 (asal kelima bagian), sesi 7.
