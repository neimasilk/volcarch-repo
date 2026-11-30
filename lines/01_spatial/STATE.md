# STATE — Line 01 SPATIAL

**Updated:** 2026-11-30 · **Temperature:** 🟢 WAITING — P2 replacement uploaded 30 Nov; nothing due from us — P2 round 2 uploaded 2 Nov; the editor does not accept AI-written text → **author rewrite, replacement ≤ 30 Nov**; P17 withdrawn; P11 parked

> ## ✅ 30 Nov ~10:00 WIB — **P2 replacement files UPLOADED (JCAA #280, round 2); G12 passed; nothing due from us**
> - Uploaded as revisions of the 2 Nov files: **10667** manuscript (`submission_jcaa_v0.5`, 33 pp., 10,267 words,
>   22 references), **10668** supplement v0.4 (Table S6 read from the CSVs, C096 closed), **10669** response r3
>   (quotations of the manuscript + 17 approved statements). Frozen copies: `papers/P2_settlement_model/upload_r3_20261130/`.
> - Text: Methods, Results, Discussion = sessions 1–8; Introduction = the PI's passages + A2–A4 of 30 Nov (the PI's
>   statement on provenance, traces on record) + sentences copied from his Results/Discussion; abstract and
>   conclusions assembled from his sentences (declared). AI declaration rebuilt from his answers.
> - Checks: G1 16 + 39 + headline (4 known); Crossref; journal rules; G12 (identical text). **G14 and G9 not met — PI
>   decision → ledger C102.** Plain abstract posted to the editor 10:02 WIB. Pushed `e09efe7` before the upload.
> - **Next:** wait for the editor; if another round comes, the full §1 in the PI's words (sheet S9, part D), an
>   independent read and the rest period come first. Rule 3 wording updated (C099).
>
> ## 🔴 30 Nov (morning, superseded) — P2: promised date reached, replacement not ready; candidate v0.5 built from the PI's own sentences; nothing uploaded or sent**
> - No sitting 21–29 Nov. The PI asked for Claude-written, "humanized" text and a same-day upload; **declined** (line
>   contract: Claude translates only). Log: `PI_PROSE_LOG_R3.md` "Session 9".
> - **v0.4:** defaults F79, F82, FS7 applied; **C099 = B** (16.4–31.1 % compiled, 26.4–37.8 % cleaned — rule 3's
>   "31–45 % … turn over" is the old 1 − J figure: the share of a top decile replaced is **16–31 %**); Figure 2 cited;
>   11,410 words; 37 pp.; G1 clean (4 known); K1 verifier now reads v0.4 (C100), 39/39.
> - **v0.5** (`rewrite_r3/build_v05_authors_words.py`): abstract (299 words), lean Introduction, Conclusions assembled
>   from the PI's existing sentences; Claude's ≈ 990 words of §1 deleted; captions = labels and keys; 31 pp.;
>   11 references. **Not ready:** R1-A and R2-A (round 1) are no longer answered; supplement (C096, S9), response
>   letter, AI declaration, C098 review, G16 signature all open.
> - **PI decisions waiting:** send the extension note (drafted, not sent) or upload lean; his words for I5, I7–I8
>   (≈ 350) or the full §1 (≈ 990); C098 sentence; approvals. Sheet: `rewrite_r3/FACTS_S9_INTRO_CONCL_ABSTRACT.md`.
> - **Open (Claude):** Table S6 + supplement v0.4; response-letter fact skeleton. Ledger C100 closed, **C101 open** (F83).
>
> ## 🟠 20 Nov — **P2 session 8 DONE: the five C098 pieces are the PI's text; freeze-blocker tags 0; the manuscript is NOT ~500 over**
> - **Length corrected:** the 19 Nov "≈ 12,056" counted the review PDF's line numbers (801 of 829 extra tokens are bare
>   integers). By the journal rule, everything included (title, abstract, text, tables, captions, statements,
>   references, alt text), compiled without line numbers: **11,444 at the start → 11,410 now**; strictest token count
>   (✓, ±, dashes counted) 11,588. Tool: `papers/P2_settlement_model/rewrite_r3/count_jcaa_regions.py`.
> - **Dial paragraph:** PI "dial asli saya" → tag removed. **Titles (PI decision):** every run-in title in §2.6 is now the
>   experiment code (E217. · E218. · E218b and E220. · E221. … E224.) → **F78 closed** (no printed "dial"); the PI's
>   pasted alternative titles (near-rewordings of the ChatGPT ones) not used; Claude did not draft titles.
> - **Inserted (translated, numbers re-derived from code/CSVs):** E221 (`/voice` dictation), E223, E224, FS7 (typed by
>   the PI — PI's statement "ketik sendiri" after Claude asked; FS8 applied). ChatGPT paragraphs deleted.
>   `grep -c "AI-COMPOSED-REWRITE\|PROVENANCE-CHECK"` = **0**. Compile ×2 clean, **37 pp.**
> - **New ledger C099:** turnover numbers (§3.8, §3.3, Discussion l. 713, Table S9) are 1 − Jaccard but the sentences
>   describe the share of a top decile that changes; that share is 16.4–31.1 % (compiled) / 26.4–37.8 % (cleaned).
> - **Open PI decisions (defaults in `docs/HANDOFF_20261121.md`):** F79, C099, F81, F82, FS7 → 28 words, Methods cap
>   (old counter 1,434 vs cap 1,420; journal-style Methods region 1,482).
> - **Not committed** (waits for the PI's word). **Next: 21–22 Nov Introduction** (session 9; prep not yet built).
>
> ## 🟠 19 Nov — **P2 session 7 DONE: the whole Discussion (§4.1–§4.5) is now the PI's text; no extension (PI)**
> - **PI decisions:** no extension request, 30 Nov stands, the PI works every day incl. weekends (calendar below).
>   F65–F76 default with F71 included (in §4.1), F75 = old §4.3 merged into the heritage subsection, F76 titles kept.
> - **In v0.4, by the PI (translated, every number re-derived from raw files):** §4.1 (third version), §4.2 (F51),
>   §4.3 heritage + the old §4.3 core, §4.4 protocol (four steps, prose), §4.5 Limitations (nine items: F73 = new item 4
>   on the TGB null + E224 caveat + F15; old 7+8 and 9+10 merged; the PI's elevation item unchanged). All Claude text in
>   §4 deleted under rule 6 and logged (`PI_PROSE_LOG_R3.md` "Session 7").
> - **Provenance:** two ChatGPT-composed drafts of §4.1 were caught before insertion (C098 recurrence, ledger updated).
>   Accepted texts: raw typing, `/voice` dictation, or typing/dictation with ChatGPT spelling correction checked against
>   the raw text. **Working rule now:** send raw typing or `/voice` dictation, no other AI in between.
> - **Also:** F77 fixed in §3.3 (fringe counts "15, 5 and 5" in the RF/XGB/MaxEnt order); fact-sheet "+0.0511"
>   withdrawn (+0.0510 from raw cells). Compile ×2 clean, **37 pp.**
> - **⚠ Length:** Discussion as read 995 (old 980). Rough PDF count of the whole manuscript ≈ 12,056 → probably ~500
>   over 11,500. **Owed by Claude before 25 Nov:** official count + repetition-only cut list (PI approves each cut).
> - **AI declaration must add:** ChatGPT spelling/grammar correction of some of the PI's Indonesian drafts
>   (speech-to-text: no mention, PI 19 Nov).
> - **Commits (not pushed):** session 7 `e386b9c`; session 8 prep + handoff `67eea6b`.
> - **Next, 20 Nov:** the five C098 pieces (FS7, E221, E222 label, E223, E224; FS8 + F64 folded in) + dial check
>   (its title's "dial" is the only visible R1-4 idiom). **Prepared 19 Nov:** `rewrite_r3/FACTS_S8_C098.md` +
>   `LEMBAR_TULIS_S8_20261120.docx` (numbers re-derived from raw files). Speech-to-text needs no mention in the AI
>   declaration (PI).
>   Calendar: 21–22 Introduction · 23 Conclusions + abstract · 24–25 response letter (25 checkpoint) · 26 captions, alt
>   text, review of sessions 1–6 · 27–28 G1, independent read, Table S6, AI declaration · 29 PI reads the frozen PDF ·
>   30 upload + G12. Handoff `docs/HANDOFF_20261120.md`.

> ## 🟠 16 Nov — **P2 session 6 DONE in structure, Methods 1,419 (≤ 1,420) — but five pieces are ChatGPT's and must be rewritten by the PI (C098)**
> - **Checkpoint `6ff7aa8`** = the 13 Nov state (PI's permission). The 16 Nov work is commit **`3edd070`** (PI's yes, 16 Nov),
>   with the provenance tags below.
> - **Inserted (translated; ⚠ the PI confirmed the same day that FS7, E221, E222 label, E223, E224 were composed by
>   ChatGPT — tagged `AI-COMPOSED-REWRITE`; the dial paragraph's provenance is under the PI's check, `PROVENANCE-CHECK`):** dial paragraph (FS6 version, 54 words; E218b = source of §3.4–3.5 and Figure 4,
>   E220 = 20-seed repetition) → **C097 closed**; FS7 in §3.4 (E220 shows no dip: 0.7071 → 0.7113, then higher at every
>   step to 0.8422); E221 (44); E222 label "synthetic worlds A–D"; E223 (50; paired t-intervals, not a formal
>   equivalence test; β grid, 10 seeds); E224 (21; one arm adds `road_dist`, see §3.6). F38 one-liner deleted, F54 no
>   E219 paragraph, F57 §3.2 "Paired 95% confidence intervals". No Claude-drafted text is left in Methods; the facts in
>   the five ChatGPT pieces are verified, only their wording must become the PI's.
> - **Compaction (PI's rule, delegated):** four whole repeated sentences deleted in §2.1 (−29) and §2.2 (−19), logged and
>   kept as tex comments → 1,467 → **1,419**. Compile ×2 clean, 38 pp., 0 undefined.
> - **Open for the PI:** rewrite the five pieces (± 170 words) in their own words; check the dial paragraph; review
>   sessions 1–6 for AI-composed or AI-polished text (all before the freeze; if many → ask the editor for time on 25 Nov).
>   FS8 and F64 fold into the rewrite. **Working rule agreed:** manuscript sentences typed by the PI, marked TEKS NASKAH.
>   AI declaration: ChatGPT (discussion) + Claude (translation, checks, code).
> - **Carry-over to the response letter:** the round-2 letter said "Equivalence confidence intervals"; don't repeat it.
> - **Next: Discussion + Limitations, 17–18 Nov** (keep F51's idea in §4.2; F15 in Limitations). K6 moved to after 30 Nov.
>   **Session 7 prepared 16 Nov:** `rewrite_r3/FACTS_S7_DISCUSSION.md` + `LEMBAR_TULIS_S7_20261117.docx`. The Discussion
>   (881 / 1,023 read) is all Claude's except Limitations 6. Defects in it: F65–F68; content decisions F69–F76.

> ## 🟠 13 Nov — **P2 session 6 PAUSED (PI), resumes Mon 16 Nov: Methods part 2 mostly done; Methods 1,424 (target ≤ 1,420)**
> - **In v0.4, by the PI (13 Nov):** §2.3 progression (+FS1 Table 3 sentence, title shortened, seven Best AUC values
>   cut as a repeat of Table 4); §2.4 opening "In the main series…" (F50), closing deleted (F51), passage 8B deleted;
>   §2.5 Claude clause deleted (F52); §2.6 opening (F53, **C095 closed**); lattice paragraph (+ "(E218)", FS3 dropped);
>   E217 (feature sets named, FS5); E218 Stage A. Every number checked against scripts/CSVs; compile clean ×2.
> - **New ledger:** C095 (closed), **C096** Table S6 typed by hand, four rows wrong (open, before freeze, F63 needs
>   permission), **C097** dial source E218b vs E220 → **decided A** (closes when the dial paragraph goes in).
> - **Left for Monday:** dial paragraph (English awaiting the PI's OK; FS6 drop the R-own/… clause → 56 words), FS7 dip
>   sentence in §3.4, E221 / E223 (F57, F58) / E224 (F59 + FS2) within **≤ 65 words together**, defaults F38/F54/F60,
>   length check ≤ 1,420. Claude's leftovers in §2.6 = 124 words. Not committed.
> - Handoff: **`docs/HANDOFF_20261116.md`** (calendar shifted one day; buffer before the 25 Nov checkpoint now zero).

> ## 🟠 12 Nov — **P2 session 5 DONE: Methods part 1 — F12, C094, §2.1, §2.2 by the PI in v0.4; 5 of ~15 sittings**
> - **F12:** the four synthetic worlds (A intensity fully observed + road survey bias; B + clay withheld → misspecified;
>   C + regional survey effort; D region-balanced truth + regional effort) now stand in §2.6 under the E222 label, with
>   `auc_true` defined on a fixed uniform availability domain (F35), "we" (F36) and "regime" (F37).
> - **C094:** Test 1's three levels in §2.4 — verdict on the **maximum |ρ|** over three proxies, **PASS ≤ 0.30 /
>   GREY_ZONE (0.30, 0.50] / FAIL > 0.50**, original verdict GREY_ZONE (road 0.307); Test 3 unused (own-background scoring).
> - **§2.1** rewritten (records → cleaning R1–R4 → one role per variable; Table 2 cited, F42). The 378/85/124/8/161
>   counts were **reproduced end-to-end today** from the geojson and the E217 rasters, not just read from the run log.
> - **§2.2** rewritten (1:5, three algorithms with settings, 5-fold 0.45° blocks, AUC/TSS, the metric-without-background
>   point). Citations restored at zero cost (F45); "of the full set" (F46) keeps 378/1,890 scoped correctly.
> - **Length:** §2.1 321 → 287 · §2.2 152 → 171 · §2.4 219 → 259 · §2.6 426 → 604 · **Methods 1,420 → 1,623 (+203)**.
>   Compile clean, 38 pp. The PI's compaction rules are recorded in the log (target ≤ 1,420; cut repetition, never
>   procedure, numbers or limits; log every cut) — the pass runs after session 6.
> - **Next (13–14 Nov): session 6** = §2.3 (244; the hard-negative paragraph is the PI's), the two Claude sentences left
>   in §2.4 (~103), §2.5 re-read (58, the PI's own), and §2.6's lattice paragraph + seven E217–E224 paragraphs (~426).
>   Then the compaction pass (−203). Handoff: `docs/HANDOFF_20261113.md`. Session 5 committed and pushed (see WORKSTATE).

> ## 🟠 11 Nov — **P2 session 4 DONE: §3.10–3.11 by the PI in v0.4; 4 of ~15 sittings done**
> - **Authorship separated first** (v0.4 l. 592–628 against R2 passages 2/3a/8E and the session-5/6 scripts): §3.10–3.11 were
>   **identical in v0.3 and v0.4** (diff 0 lines) — nothing from session 6 (K1) landed here; the clean-set E235 sentence is
>   in §3.3 (l. 469–470), re-verified today. Only **three sentences were Claude's**: l. 609 (sensitivity/post hoc, R6a/P12),
>   l. 627 (H20) and l. 628 (v0.2 quota text). Everything else is the PI's 21–22 Oct text, re-read.
> - **New text by the PI:** §3.10 ¶3 sensitivity sentence and both §3.11 sentences; flags **F24–F34** all decided (F31 name
>   the random design; F32 two lossless trims; F33 no CI; F34 "pairs" for consistency with §3.6).
> - **Length: §3.10 582 → 580, §3.11 86 → 83** — session 4 adds no words (saves 5). Compile clean, **38 pp.**, 0 undefined.
> - **Next: Methods §2.1–2.6, 12–14 Nov** (two sittings), with **F12** (synthetic worlds A–D described nowhere) and
>   **C094** (Methods l. 274 gives Test 1 one fail threshold; the code has PASS ≤ 0.30 / GREY_ZONE / FAIL > 0.50). Then
>   Discussion 16–17 Nov (+F15), Intro 18–19 Nov, Conclusions/abstract 20 Nov, checkpoint **25 Nov**. Handoff:
>   `docs/HANDOFF_20261112.md`. Commit: session 4 (see `docs/WORKSTATE.md`).

> ## 🟠 10 Nov (later) — **P2 session 3 DONE: §3.7–3.9 by the PI in v0.4; commit `301c661` pushed (sessions 1–2)**
> - §3.7 detection floor (one-sided, after F18), §3.8 ¶1 new + ¶2 = PI passage 1 with fringe counts 15/15/16, §3.9 ¶1 new +
>   ¶2 = PI passage 8D with a new PI closing (seed and lattice sampling cannot be separated). All PI decisions taken.
> - **New ledger C094:** Test 1 has three levels (PASS ≤ 0.30, GREY_ZONE, FAIL > 0.50); the original verdict was GREY_ZONE —
>   §3.9 now says "the verdict does not change"; **Methods l. 274 still owed** (Methods session).
> - Length: session 3 +111; Results §3.1–3.9 **+462** vs v0.3. Next: **session 4 = §3.10–3.11** (mostly PI passages 2, 3a,
>   8E — separate the Claude-inserted sentences of sessions 5–6, e.g. H20 in §3.11). 3 of ~15 sittings done.
>   **Session 4 on Wed 11 Nov** (PI: "lanjut besok"). Handoff `docs/HANDOFF_20261111.md`. Commit `669a65f` (session 3).

> ## 🟠 10 Nov — **P2 session 2 DONE: §3.4–3.6 written by the PI, translated, inserted in v0.4 (lines 474–527); 38 pp.**
> - All numbers re-verified from the raw files (E222, E222c/d, E218b, E224) — all match. Flags M1, F4–F15 raised before
>   insertion; **PI: "default untuk semua"** + two sentences of the PI's own (F4 definition of the selection cost; F13
>   "the TGB null result remains unexplained", K4). Headings of §3.5/§3.6 now the PI's (labels unchanged).
> - **Carried:** F12 worlds A–D are defined nowhere → Methods session; F15 orthogonal survey-effort test → Limitations;
>   Figure 2 uncited in the text (session 1); Figure 4 caption in v0.3 wording (captions session).
> - **Length:** §3.4–3.6 609 → 697 (+88); Results §3.1–3.6 +351 vs v0.3; PI accepts, savings sought in Methods/Discussion.
> - **Next: session 3 = §3.7–3.9** (CIs/detection floor E223; priority maps E221/E236; volcanic diagnostics). 2 of ~15
>   sittings done. Handoff `docs/HANDOFF_20261111.md`. Log `PI_PROSE_LOG_R3.md` "Session 2".

> ## 🟠 9–10 Nov — **P2 session 2 (§3.4–3.6) prepared; waiting for the PI's Indonesian text** *(done 10 Nov, above)*
> - **4–8 Nov:** no work (session 2 planned for 4 Nov did not happen). **9 Nov:** editor's 3 Nov 17:00 answer found
>   (paraphrase: files held until the new version arrives; no objection to "PI writes Indonesian, AI translates", no
>   explicit approval, no date of his own). Fact sheet `rewrite_r3/FACTS_S2_RESULTS_3_4-3_6.md` + writing sheet
>   `rewrite_r3/LEMBAR_TULIS_S2_20261109.docx`; numbers re-checked (60/64; E222/E224 recomputed). `gmail_check.py` fixed
>   for Google's "Verify it's you" page.
> - **PI decisions 9 Nov:** cap = v0.3 length per subsection (§3.4 ≤ 261, §3.5 ≤ 92, §3.6 ≤ 247); session 1's +263 stands.
>   6 Nov fallbacks: P23 route S without a new email, after P2 is sent; T5/VEGAN parked; no new outreach before 30 Nov.
> - **Open flags for the PI:** F2 (cite E220's 20-seed replication in §3.4? default: no, keep E218b), F3 (§3.5: the E222
>   prediction is one pooled Spearman "across all runs", not "in every regime").
> - **10 Nov:** mailbox since 1 Nov rechecked — nothing new from JCAA, OL, Nastiti, VEGAN, arXiv. The PI did not continue on
>   9 Nov; session 2 resumes 10 Nov. **Schedule:** 1 of ~15 sittings done; 13–14 left for 10–24 Nov → about one a day.

> ## 🟠 3 Nov (later) — **P2 session 1 of the rewrite DONE: §3.1–3.3 written by the PI, translated, inserted in v0.4; compiles 38 pp.**
> - **What the PI wrote:** §3.1 (111 words ID), §3.2 (989), §3.3 (949) — in Indonesian, from the bullet fact sheet,
>   over three messages the same morning.
> - **What Claude did:** translated faithfully; every number re-checked against `e223b_bootstrap_summary.csv`,
>   `e223c_beta_summary.csv`, `e222_runs.csv`, `E236/results/summary_clean.json` (**all match**, including the
>   MaxEnt/XGBoost/RF assignment of the bootstrap bounds); inserted in `submission_jcaa_v0.4.tex`; logged in
>   `PI_PROSE_LOG_R3.md` with the Indonesian verbatim, the English, and every flag.
> - **PI decisions taken ("lakukan"):** F1 = option A (seed-averaged TSS 0.465 with 0.751); **H1 = 8** (the "13
>   misplaced" is gone — 13 and 8 did not reconcile with the 85+124+8=217 accounting); G1 `\ref{sec:ci}`;
>   G2 dropped "previously reported"; four restatement sentences cut to save words.
> - **⚠ Word budget:** §3.1–3.3 went 1,379 → **1,642 words (+263)** after the PI's second instruction ("silahkan
>   sesuaikan", §3.3 compressed 834 → 614 with **no number or claim lost**). Manuscript now ≈ **11,497 of 11,500** —
>   three words of slack. Sessions 2–4 must therefore be written **shorter than v0.3** (session 2 target 510 against 600).
> - **Materials:** `rewrite_r3/LEMBAR_TULIS_S1_20261103_v2.docx` (writing sheet), `rewrite_r3/build_writing_sheet.py`,
>   `rewrite_r3/count_subsection_words.py`.
> - **Next (session 2, 4 Nov):** §3.4–3.6 — mailbox first, then the budget decision, then the fact sheet + writing sheet;
>   §3.7–3.9 after that. **Fifteen PI sittings planned, one done.** **Nothing committed yet.**
>   Handoff: `docs/archive/handoffs/HANDOFF_20261104.md` (the 3 Nov one is in `docs/archive/handoffs/`).

> ## 🟠 3 Nov — **P2: editor says the authors must write the text; PI chose to rewrite (≤ 30 Nov)** — ledger C093
> - **Editor (2 Nov 20:09 WIB, paraphrased):** send the abstract as plain text; JCAA does not allow AI to write substantial
>   parts (methods, results, discussion …), so the authors write everything. Our v0.3 is mostly Claude-drafted (declared).
> - **PI decisions:** **R — rewrite** (not withdraw, not argue); replacement **≤ 30 Nov**; abstract with the new files.
> - **Reply POSTED 08:20 WIB** (Review Discussion): hold the round-2 files; the PI writes in Indonesian, AI only translates.
> - **Method (stricter G16):** bullet-only fact sheets (no Indonesian prose to copy); Claude explains methods in chat on
>   request; the PI writes; Claude translates faithfully and flags every extra change first; log `PI_PROSE_LOG_R3.md`;
>   new text in `submission_jcaa_v0.4.tex`. **Claude does not draft manuscript prose for JCAA, even when asked.**
> - **Session 1 opened 3 Nov:** fact sheet `papers/P2_settlement_model/rewrite_r3/FACTS_S1_RESULTS_3_1-3_3.md` (numbers
>   re-checked: 39/39, 60/64 with the 4 known withdrawn); flag F1 (TSS pairing) for the PI; waiting for the PI's text.
> - **Next:** the PI writes §3.1–3.3 in Indonesian (paused 3 Nov, PI: "nanti kita kerjakan"). First check the mailbox for
>   the editor's answer to the 3 Nov reply. Handoff: `docs/HANDOFF_20261103.md`. Schedule (~15 sessions) and the **25 Nov checkpoint**:
>   `papers/P2_settlement_model/AGENDA_PI_20261103.md` §5.

> ## ✅ 2 Nov ~10:35 WIB — **P2 ROUND 2 RESUBMITTED to JCAA** (files 10667–10669; PI pressed Complete; G12 lossless)
> PI chose to upload before the editor's answer to the AI email. Review Discussion message (waiver + AI note + abstract
> update) **posted 10:41 WIB**. **Nothing due from us**; wait for the editor / reviewers.

> ## 2 Nov (later) — upload pack ready; waiting on the PI, Go Frendi and the editor (PI: "selesaikan sampai submit")
> - **PI decisions:** Claude drafts the response letter, the PI approves; wait for the editor's AI answer **until Mon
>   9 Nov**, then upload regardless (extension the same day if the editor wants author-rewritten sections); the PI reads
>   `READING_PACK_LINE156_20261102.md`; Claude emails Go Frendi from the PI's account after he reads the text.
> - **Built:** `response_to_reviewers_r2.pdf` (5 pp.); `EMAIL_GOFRENDI_APPROVAL_20261102.txt` (not sent);
>   `UPLOAD_R2_CHECKLIST.md` (A1–A9, three components, plain abstract, waiver sentence, G12); `SIG_signoff.md` round 2
>   = **CONDITIONAL GO**, no RED (G7 after push; G10/G15/G16 for the PI).
> - **Fixed (C091, log P1–P7):** Data Availability sources/licences (BPCB contributed 0 rows; Wikidata CC0); 14
>   en-Wikipedia rows named; Figures 1 and 5 now plot the 378 model presences (Fig. 1: 161 cleaned filled / 217 open);
>   §3.5 "pre-registered" (E222); §4.4 BPCB → BPK Wilayah XI (2022); §4.4 density ratio per set.
> - **Independent check of the letter (C092):** verified and fixed (P8–P14: §3.3 hybrid SPECIFIC, §1.3/§3.2 heading, cleaning counts, refs, supplement section numbers); letter rewritten, 6 pp.
> - **Checks:** 39/39; headline 4 known; compile clean 37 pp.; 11,234 words (whole-PDF method); abstract 282.
> - **Next:** PI approves letter + reads pack → send Go Frendi email → commit + push → upload (≤ 9 Nov unless the editor
>   answers earlier) → G12. **Nothing committed yet.**

> ## 2 Nov — PI chose **K1**; K1 pack + Table S9 built; 10-seed extension replicates the cleaned-set contrast
> - **PI decisions:** **K1** (report both sets); the **PI writes the K1 text directly in English**; **Claude sends
>   the editor email** once the PI has read it (draft ready, **not sent**).
> - **Built:** `K1_WRITING_PACK.md` (six places, all numbers sourced); **Table S9** (`build_e236_table.py`,
>   supplement 9 tables, clean compile); `EMAIL_EDITOR_AI_20261102.txt`; `tools_count_abstract.py` (303 words).
> - **CI (new):** compiled −0.014 [−0.021, −0.005]; cleaned +0.051 [+0.036, +0.067] (seed-cluster bootstrap).
> - **Ten-seed extension** (declared first, `EXTENSION_SEEDS_20261102.md`): **+0.051 [+0.039, +0.063]**, 29/30 cells,
>   disjoint halves +0.0505 / +0.0516 → seed-stable, and now satisfies rule 3 for the abstract number.
> - **Done the same session:** editor email **sent** (thread 2→3); **K1 text written by Claude at the PI's request**
>   and applied (`apply_session6_k1.py`, 15 edits; abstract 282 words; new §3.3; §3.2/§4.1/conclusions restated;
>   AI declaration amended). `verify_k1_numbers.py`: 39 checks, 0 failed. Compile clean, 37 pp.
> - **Open:** the response-letter replies (PI prose); PI's and Go Frendi's read of the frozen PDF.
>   Canary 228; ledger next **C091** (C090 closed 2 Nov). **Handoff: `docs/archive/handoffs/HANDOFF_20261102.md`.**

> ## 26 Oct (later) — PI "ok, perbaiki": fixes applied; **E236 run → the central claim must be reframed (agenda K)**
> - **Session 5** (`PI_PROSE_LOG_R2.md`): 66 + 9 corrections; Figures 2, 3, 4, 6 rebuilt; supplement cleaned; new AI
>   declaration; alt text; single quotes. The editor email (C) is drafted, **not sent**.
> - **E236** (pre-registered `f9d2eb9`, independent check matches), on 161 cleaned sites:
>   - **A FAILS:** redesign +0.051 on a common background (it was −0.014 on the 378);
>   - **B MIXED:** own-background inflation +0.04 is still there, but hybrid now wins on every background;
>   - **C, D, F hold:** no interior optimum (the common AUC peaks at 0.3, the criterion picks 1.0); densities;
>     averaging helps (disjoint J 0.70–0.86).
> - **Decision K for the PI** — K1 (recommended): report both sets. The claim becomes "own-background evaluation
>   doubles the apparent design gain; whether a real gain remains depends on the presence data".
> - Abstract 305 words (limit 300), to be fixed in the K rewrite. Canary 228; ledger next C090.

> ## 26 Oct — pre-freeze pass started; **PI decisions in `papers/P2_settlement_model/AGENDA_PI_20261026.md`**
> - **22 Oct, session 3 + session 4 (commits `c2d6343`, `9803f23`):** 41 language edits; PI blocks A–E; keywords
>   7 → 6; **abstract, conclusions, "strong gains" sentence and acknowledgements drafted by Claude at the PI's request**
>   (logged). v0.3 is complete in content.
> - **26 Oct (no manuscript change):**
>   - bibliography rebuilt (unchanged, 30 entries); compile clean (33 pp.);
>   - G1 script re-run (64 checks, the same 4 withdrawn claims);
>   - G1 on every new number: all match, two small notes (+0.005 printed as +0.01; 5.65 precision);
>   - template check: T1 double quotes, T2 competing-interests wording, **T3 alt text missing for six figures**,
>     T4 two headings ≥ 75 characters;
>   - style-swap list S1–S10;
>   - independent adversarial read.
> - **Decide first: the AI statement.** The JCAA ghost-writing rule was on the page by 13 May 2026 (Wayback). About
>   3,300 of the 4,400 words in Methods/Results/Discussion are v0.2 text drafted with Claude. Options A / **A + C
>   (recommended: precise statement + ask the editor this week)** / B (PI rewrites).
> - **🔴 Adversarial read (verified by Claude at every source): v0.3 cannot be uploaded as it is; the method holds.**
>   Ledger **C081–C089**:
>   - **C081 — presence data.** About 124 of the 378 presences are modern monuments (Tugu Pahlawan, Monumen Kapal
>     Selam…), plus 13 misplaced or non-sites (Borobudur and Prambanan at 111.09°E 8.20°S, Besakih near Surabaya, a
>     waterfall). C029 had flagged the file on 1 Oct, but P2 was never checked. **Recommended D1:** pre-register E236
>     (cleaned set, re-run of the real-data contrasts through a wrapper around E217's loader) and decide by ~29 Oct.
>     Otherwise downgrade.
>   - **C086** — Figures 2–4 and the supplement still print "judged at home", "dial", "published".
>   - **C083** — E221's "≥ 7 seeds → J ≥ 0.90" is partly true by construction; disjoint 5-seed ensembles agree at
>     0.75–0.87 (rule 3 annotated).
>   - **C084** — the TGB steps are "not reproduced", not "an artefact".
>   - **C085** — E235's pre-registered sensitivity runs (−0.002, +0.016) are not reported.
>   - **C082** — "pre-registered": only E224 and E235 are time-stamped design-first.
>   - **C087–C089** — 343/360 pooled across designs; seven precision items; AI statement, contributions, the three
>     summarised papers, Go Frendi's approval.
>   - All in `AGENDA_PI_20261026.md` §D and §R.

> ## 22 Oct — writing session 2: research question (passage 4) + Table 1 "Key terms" (passage 5); **C080** found
> 40.7 % of the sites lie in the "hard negative" band (2 ≤ z ≤ 5), and the Methods sentence at v0.3 line 250 explains the
> 0.62 share with a TGB property that E217's own numbers contradict (TGB 0.485 < random 0.503). **The PI rewrote it the
> same day (passage 7); C080 closed.** "No interior optimum" explained (passage 6). **Session 2 complete; next session 3.**
> Log: `papers/P2_settlement_model/PI_PROSE_LOG_R2.md`.

> ## 🟠 21 Oct 07:49 — waiver answer: no waiver can be reserved before acceptance → **PI decided (~08:00): apply on acceptance; if the queue is lost, the PI funds it himself (P2-only G15 exception); no withdrawal**
> JCAA (20 Oct 17:02): Publication Fund only for CAA members of ≥ 2 years; publisher waivers applied for after acceptance,
> first come first served. Options W1–W3: `papers/P2_settlement_model/AGENDA_PI_20261021.md` §W (recommended: ask the
> university for a written fallback, keep writing, choose before the 9 Nov freeze).
> Portal checked the same morning: no annotated copy; due 16 Nov; "last opportunity for major editing"; waiver already
> asked at submission (11 Mar). Defaults A3/A4/A10/A11/B1/B2 approved (agenda).
> **Writing session 1 (PI, 21 Oct):** §3.7 C078 fixed; new §3.9 E235 + Figure 7; Limitations item. Log in
> `papers/P2_settlement_model/PI_PROSE_LOG_R2.md`. Next: introduction and key terms → history passages → abstract and
> conclusion.
> Later the same day (Claude): worksheets `WRITING_SESSIONS_R2.md`; supplement v0.3 (S1–S8); 7 keywords → max 6.
>
> ## ▶ Wednesday 21 Oct — the PI's session: `papers/P2_settlement_model/AGENDA_PI_20261021.md`
> Evening of 20 Oct, without the PI:
> - Harvard reference list (`build_jcaa_bibliography.py` → `references_jcaa.tex`; v0.3 compiles clean);
> - E235 figure (`figures/fig_e235_elevation_control_v03.png`) and Tables S7–S8 (`supplement/e235_tables_v03.tex`);
> - `RESPONSE_R2_SKELETON.md`; alt-text candidates (pack §5a);
> - a guard in `make_v03_mechanical.py`.
>
> Open for the PI: A1–A11 (prose first). An adversarial audit of E235 was running (result in JOURNAL 20 Oct).
>
> ## 🟠 2026-10-20 (later) — defaults taken on the PI's "lakukan yg perlu dilakukan"; Claude's part done but references
> - Waiver email **sent** 08:07.
> - **E235 done:** E\* = 1,000 m (above it 97.5 % volcanic, 0.4 % non-volcanic); suitability INCONCLUSIVE (+0.05);
>   design disagreement: no claim possible (`experiments/E235_elevation_vs_volcanic_control/README.md`). *(audit 20 Oct: the M3 test had no power, so no claim; suitability verdict fragile, +0.01 to +0.07 post hoc)*
> - Figures 1 and 5 (`build_v03_figures.py`); `submission_jcaa_v0.3.tex` (mechanical; `make_v03_mechanical.py`);
>   `VENUE.md`.
> - **`REVISION_R2_WRITING_PACK.md`** = the PI's starting point.
> - C078 (§3.7 robust-core definition and caveat).
> - **JCAA forbids AI "ghost-writing"**, so the PI writes the substantive prose.
> - **References (C076) fixed** (`REFERENCE_FIX_20261020.md`); the PI rewrites the unsupported line-157 sentence.
> - **Next:**
>   - the PI's prose → freeze ≤ 9 Nov → G1 + adversarial read + letter traced against the final file →
>     upload ≤ 16 Nov.
>
> ## 🟠 2026-10-20 — P2 / JCAA #280: REVISIONS REQUESTED (decision 19 Oct; due 16 Nov)
> **Start here: `papers/P2_settlement_model/REVISION_JCAA_R2_20261019.md`** (paraphrased points, verified facts,
> what changes, gates, timeline, decisions D1–D7).
> - **R2 (methods fair):** volcanic setting or elevation?
>   - E219 part C cannot answer at high elevation: 868 non-volcanic vs 41,878 volcanic cells in the top quintile;
>     the site arm n = 2 (ledger C077).
>   - → **E235** pre-registered (`experiments/E235_elevation_vs_volcanic_control/DESIGN.md`; not run; D3).
>   - → new Figure 1 with topography.
> - **R1 (clarity fair):** no history of the review in the text (38 hits); a plain research question and terms;
>   idioms out ("dial" ×12, "ladder" ×22, "home-court", "Jaccard said no"); "§" → "Section"; Figure 1 a real map;
>   Figure 5 legend; references.
> - **C076:** 3 of 26 DOI-bearing cited references are wrong (comer2023, wang2023, castiello2021, all at tex line
>   157). Correct them, read the papers, check the sentence (`tools/check_bib_crossref.py`).
> - **G15:** APC 651, waived only in writing; our April request is undecided → waiver email draft, D4.
> - **Still owed from 10-02:** the replacement abstract into the .tex; the "true performance" wording (claim C2).
>   Both now fold into R1.
> - **Next for Claude after the PI's D3:** run E235 → Figures 1 and 5 → references → `VENUE.md` → fact sheet for the
>   PI's prose.

> **2026-10-15 — orbit agenda 2026-10-15, PI "setuju default, K6 nanti saya putuskan"; `docs/research_notes/ORBIT_REVIEW_20261015.md` §5.** **P11 PARKED** (K2 = option c; `papers/P11_volcanic_informedness/PARKED.md` lists the unpark paths
> a/b). **P2/JCAA:** if nothing has come by **9 Nov** (10 weeks of round 2), one polite status
> query (Claude drafts, PI sends; K8).
>
> **2026-10-02:** ✅ **P2/JCAA abstract reply SENT** 10:09 (Gmail, editor's thread). Next at the next revision: port
> the abstract into `submission_jcaa_v0.2.tex` and fix the "true performance" wording (claim C2). **P17: WITHDRAWN** (PI delegated; Option A):
> portal discussion 10:22 + email to redazioneac@ispc.cnr.it 10:24. Never quote P17's segregation result again.

> **2026-10-01 evening — downstream audit (`docs/research_notes/DOWNSTREAM_AUDIT_C023_C032_20261001.md`; ledger C039–C043):** this line's E080, E109, E120, E159 carry correction notes; headline statuses changed in the index. Do not cite their old headline numbers.

> ## 🔴 2026-10-01 (re-entry setelah jeda 7 minggu) — dua hal yang hanya PI bisa selesaikan
>
> 0. 🔴 **UPDATE SORE — P17 (ArchCalc #365, under review): inti temuannya artefak geocoding** (ledger C032,
>    terverifikasi). 50 dari 175 "prasasti" = label relief Borobudur di satu titik; 42 di titik pengganti
>    wilayah. Lokasi temuan sebenarnya saja: gap candi–prasasti 0,2–2,3 km (p 0,07–0,85), bukan 13,1 km.
>    Keputusan PI: tarik, atau beri tahu editor + tawarkan naskah artefak. Draf: `docs/correspondence/EMAIL_ARCHCALC_P17_INTEGRITY_NOTICE_DRAFT_20261001.md`.
>
> 1. **P2 / JCAA — balas editor soal abstrak.** 31 Agt editor memperbaiki judul tetapi **menolak
>    abstrak baru** (dinilai menceritakan proses review, bukan karyanya); paper masuk review ronde 2 hari
>    itu juga. Abstrak pengganti yang berfokus pada karya, diverifikasi 2 pemeriksa Opus:
>    `papers/P2_settlement_model/EDITOR_REPLY_ABSTRACT_20261001.md` — **sudah ada sebagai draf Gmail** di
>    utas editor (Drafts → "RE: Revised files uploaded …"). Baca → Send.
> 2. 🔴 **UPDATE SORE 2026-10-01: P11 NO-GO — jangan kirim v0.7 maupun v0.8.** Re-check SIG v0.8 (diverifikasi
     orkestrator): tanpa Penanggungan, 73 candi sisanya tidak mengelompok ke barat (Rayleigh p=0,26, inventori
     kanonik); 39 dari 142 baris candi berkoordinat ganda; docx tanpa abstrak. Rincian dan daftar perbaikan:
     `papers/P11_volcanic_informedness/SIG_signoff.md` §2026-10-01. P17 (daftar candi yang sama) bertahan terhadap de-duplikasi candi *saja* (gap 11,0 km, p=1,3×10⁻⁵).
     Teks di bawah adalah rencana pagi hari, disimpan untuk jejak. **(rencana lama) P11 → SPAFA: kirim v0.8, BUKAN v0.7.** v0.7 berbunyi "The deficit is real, not a survey artefact"
>    berdasar E069, yang **salah tanda** (ledger C023): koefisien pada *jarak*, jadi situs justru lebih
>    banyak di dekat gunung api. v0.8 membuang regresi itu dan menyatakan keberatan upaya-survei sebagai
>    terbuka; inti makalah (candi di lereng barat, dua geografi) tidak berubah. Berkas:
>    `draft_v0.8_spafa.tex/.pdf`, `spafa_assets/P11_submission_v0.8.docx`, skrip `make_v0.8_e069_fix.py`.
>    Re-check SIG: `papers/P11_volcanic_informedness/SIG_signoff.md` §2026-10-01. Paket v0.7 tidak pernah
>    terkirim (target ≤20 Agt lewat selama jeda) — untung.
>
> Status jurnal (cek Gmail 2026-10-01): P2 review ronde 2 sejak 31 Agt; P17 (ArchCalc #365) dan P8
> (OL) tanpa email sejak 10 Agt. Sintesis lintas-line: `docs/research_notes/OBJECTIVE_ANSWER_20261001.md`.

> ## ✅ P2 v0.2 DIKIRIM KE JCAA — 2026-08-11
>
> Status portal Round 1 kini: **"Submission has been resubmitted for another review round."**
> Tenggat 2026-08-20 terpenuhi dengan sisa 9 hari. **Tidak ada lagi item P2 yang menunggu PI.**
>
> **Yang masuk ke portal** (grid Revisions, submission #280):
>
> | ID | Nama di portal | Komponen | Berkas sumber |
> |---|---|---|---|
> | 9970 | Manuscript (revised) | Manuscript | `submission_jcaa_v0.2.pdf` (29 hal) |
> | 9971 | Supplementary Tables S1-S6 | Supplementary file (for review) | `supplementary_tables_v0.2.pdf` (5 hal) |
> | 9972 | Response to Reviewers | Response to reviewers | `revision_ammo/RESPONSE_TO_REVIEWERS_v0.2_UPLOAD.pdf` (8 hal; removed from the tree 2026-10-21 under A10 — the uploaded file is in the portal and in git history; the .md is the paraphrased public copy) |
>
> **Verifikasi pasca-unggah (bukan asumsi).** Salinan server diunduh kembali dan dibandingkan dengan
> berkas lokal: naskah **29 hal, teks identik, SHA1 sama**. Portal menulis ulang wadah PDF dua berkas
> (Producer `MiKTeX pdfTeX` → `mPDF 8.3.1`, ukuran byte berubah) tetapi **isi tidak tersentuh**;
> surat balasan (xelatex) lolos tanpa diubah sama sekali. Pola ini mengikuti komponen, bukan berkas.
>
> **Catatan Review Discussion terkirim** ke Verhagen + Gonzalez-Perez (2026-08-11 02:11 BST).
>
> **Temuan baru yang belum tertutup — metadata portal.** Judul dan abstrak di rekaman JCAA **masih
> versi lama** ("Tautology-Free…"; abstrak yang menyatakan *pseudo-absence realism is the dominant
> lever* dan *tautology suite conditional pass* — semuanya sudah ditarik v0.2). Penulis **tidak bisa
> memperbaikinya**: field menerima ketikan tetapi tombol Save mati, dan setelah reload suntingan
> hilang. Diuji langsung, bukan disimpulkan. Sudah diminta ke editor lewat catatan di atas.
> **Jika editor tidak merespons, ini perlu ditagih** — klaim yang ditarik jangan sampai hidup di basis
> data jurnal, apalagi terbawa ke produksi.

> 📄 **CATATAN SEJARAH — keadaan 2026-08-10, sehari sebelum kirim.** Disimpan karena isinya pelajaran,
> bukan instruksi. Kalimat penutupnya sudah tidak berlaku; lihat kotak di atas untuk keadaan live.
>
> **Review menyeluruh pra-submit SELESAI (2026-08-10).** Naskah v0.2 lulus. Review menemukan
> **13 masalah yang lolos dari SIG 9/9 GREEN**, 4 blocking — semuanya sudah diperbaiki. Rinciannya:
> `docs/archive/handoffs/HANDOFF_20260810.md`.
>
> **Empat blocker itu bukan angka**, dan itulah sebabnya G1 tidak menangkapnya: (1) AI Disclosure
> menyangkal kontribusi AI pada research design, dibantah oleh pra-registrasi di repo **publik** yang
> ditunjuk Data Availability sendiri; (2) Tabel suplemen S3–S6 dijanjikan tapi tidak ada; (3) surat
> balasan masih berkepala "DRAFT prepared by Claude Code / NOT SENT / sign-off pending"; (4) klaim
> lisensi MIT tanpa file `LICENSE`. **Usul G11 untuk SIG: gerbang klaim non-numerik.**
>
> Perbaikan substantif terpenting: **6 rujukan ENM diverifikasi Crossref lalu ditambahkan**
> (lobo2008, hijmans2012, barve2011, warren2011, radosavljevic2014, guillera2015) dan §1.3 ditulis
> ulang untuk mengakui prior art lebih dulu — ini menutup kritik R1 "not entirely novel" yang
> sebelumnya masih terbuka lebar terhadap klaim baru. Dua miscitation dibuang. **Tabel 4 dikoreksi**:
> gap dihitung terhadap seed-average (0.751), bukan best run (0.768) → +0.122 menjadi **+0.105**.
>
> ~~**Status: naskah + suplemen + surat balasan SIAP. Tersisa hanya `git push` + upload portal.**~~
> ✅ **Keduanya dikerjakan 2026-08-11.** Perhatikan bahwa paket sudah "SIAP" selama satu hari penuh
> tanpa terkirim — itu bentuk kecil dari pola yang sama yang menahan lima item di
> [07_career](../07_career/STATE.md) selama 8–110 hari.

---

## Hard deadline

**P2 resubmission to JCAA: 2026-08-20 — no extension will be requested.** PI decision 2026-08-03: every
`[RUN]` item is done, dissolved, or out of scope, so the remaining revision is **writing**, and asking
for more time on run-related grounds would have given the editor a reason that is not true. Asking the
scope question ("revision or new submission?") was also dropped — it risks inviting the answer "new
submission", which would discard the only non-reject this project has had in 14 months. Withdrawn draft
and full reasoning: `docs/correspondence/EMAIL_VERHAGEN_EXTENSION_REQUEST_20260803.md`.

**Consequence: v0.2 is a revision of #280, and the corrections go in the Response to Reviewers.**

---

## Blocked on PI (nothing downstream can move)

| # | Item | Since | Status |
|---|---|---|---|
| A | **Confirm authorship with the human Go Frendi.** The new manuscript reaches the *opposite* conclusion from the one he signed in March. `review_package_20260727/05_*` is Claude's analysis of his likely position, **not a signature.** | 2026-07-27 | ✅ **RESOLVED 2026-08-05.** PI confirmed Go Frendi is OK with the reversed claim set. The Authors' Contributions sentence (`submission_jcaa_v0.2.tex:573`) is now factually true. No further action. |
| B | ~~Send the Verhagen email~~ | 2026-07-27 | **CLOSED 2026-08-03 — withdrawn, no email will be sent.** |
| C | ~~Decide scope: revision vs new submission~~ | 2026-07-27 | **CLOSED — revision of #280.** |
| D | ~~Permission to commit~~ | 2026-07-27 | **CLOSED — committed.** |
| E | **v0.2 title** — candidates in `revision_ammo/JCAA_R1_RESPONSE_PLAN_20260727.md` §3. Candidates resting on "selection picks the worst design" are dead (K5); those resting on **evaluation incomparability** survive. | 2026-07-27 | ✅ **RESOLVED 2026-08-05 — kandidat 3 terkonfirmasi** ("An Evaluation Artefact in Presence–Background Archaeological Modelling…"). Naskah tidak berubah. |

---

## Next actions for Claude (in order)

- [x] **B′ — apply K1–K3 to the claim set.** ✅ 2026-08-03 → doc 10 (K5/K6/K7/G1c added same day).
- [x] Block H — **SIG G1 blind re-derivation.** ✅ 61 checks 2026-08-03; **re-run 2026-08-05: 62
      checks, 58 OK, 4 mismatch** (persis klaim lama yang ditarik K5/K6/K7/G1c) + **A7** baru
      (0.706 common-bg, lolos).
- [x] **E224 — K4 confirmation run.** ✅ 2026-08-03 — FAILED; TGB null dilaporkan **unexplained** (§3.5).
- [x] Block D — **R2 covariate table.** ✅ Table 1 (roles) + Table 2 (inclusion) di v0.2 (§2.1, §2.3).
- [x] Block G — **reviewer response letter.** ✅ diselaraskan 2026-08-05 ke naskah final: semua
      `[NEEDS v0.2]` diselesaikan, R2-H menyatakan 7 figur v0.1 yang dihapus, penomoran E218/E219
      disamakan (E219 part C kini di naskah §3.8).
- [x] Block F — **new figures.** ✅ 2026-08-05: fig14 artefact, fig15 dose-response, fig16 robust/
      contingent map, fig17 stabilisasi — semua dari file hasil mentah via `build_v02_figures.py`.
- [x] Block E — **old figures refresh.** ✅ fig10 di-redraw dengan 13 pusat kanonik (INT-1); fig3
      di-restate sebagai ladder under examination; prefix caption "Figure N."/“Table N.” manual dihapus.
- [x] **Manuscript v0.2 prose + perbaikan.** ✅ **26 pp, kompilasi bersih, nol overfull.** S1 (klaim
      level Tabel 4 ditambal, A7), S2 (Test 1/3 didefinisikan di §2.4), S3 (latar arkeologi East Java),
      S4 (abstrak 216 kata, satu angka headline +0.042), ENM lit (5 sitasi terverifikasi, `[NEEDS
      CITATION]` hilang).
- [x] Block I — **cross-model review (G9).** ✅ 2026-08-05 — subagent adversarial (diminta menolak):
      **tak ada klaim tertolak, tak ada mismatch angka**; 3 frasa dikencangkan (Limitation 3 agregat,
      scope "seed-ensembled", scope AI-disclosure) + inflasi home-court dinyatakan spesifik hybrid
      (A8/A9, check lolos).
- [x] **SIG re-sign-off final.** ✅ 2026-08-05 → `SIG_signoff.md` = **🟢 GO pada integritas naskah**
      (9/9 gerbang hijau).
- [x] **Review menyeluruh pra-submit (permintaan PI, handoff 5 Agt §2).** ✅ 2026-08-10 — 13 temuan,
      4 blocking, semuanya ditutup hari ini. Naskah 29 hal kompilasi bersih; suplemen S1–S6 dibuat
      (`build_supplement.py` → `supplementary_tables_v0.2.pdf`); 6 rujukan ENM diverifikasi Crossref;
      Tabel 4 dikoreksi ke seed-average; AI Disclosure ditulis ulang jujur; `LICENSE` dibuat; laporan
      reviewer rahasia berhenti dipublikasikan. **G1 final: 64 check, 4 mismatch** (= K5/K6/K7/G1c
      yang memang ditarik) → `SIG_G1_VERIFICATION_20260810.md`.

## Submit — SELESAI 2026-08-11

- [x] **`git push`** (19 commit). ✅ `origin/main` sinkron. Pernyataan Data Availability kini benar.
      Efek samping penting: tiga berkas rahasia (`02_LAPORAN_REVIEWER.md` + dua dok review
      beratas-nama Go Frendi) **berhenti dipublikasikan** — sebelum push, ketiganya masih terbuka di
      GitHub, di repo yang naskahnya sendiri tunjuk ke editor. Riwayat lama masih memuatnya; keputusan
      PI tetap **jangan** rewrite history.
- [x] **Upload portal JCAA** ✅ 3 berkas, komponen benar, terverifikasi byte-per-byte.
      Surat balasan siap-unggah dibuat sebagai `RESPONSE_TO_REVIEWERS_v0.2_UPLOAD.md/.pdf`: blok
      komentar internal dibuang, penanda "(PI decision…)" dihapus, tanda tangan ditambahkan.
      ⚠ Saat konversi, percobaan pertama **diam-diam menghilangkan** `≥ ≤ ≈ ≠ β ρ` (font tanpa
      glyph) — "k ≥ 7" jadi "k  7". Diperbaiki dengan Times New Roman + xelatex, lalu diverifikasi
      simbol per simbol. **Pelajaran: selalu cek glyph setelah md→PDF.**
- [x] **APC waiver £593** ✅ diangkat di surat balasan (keputusan PI 2026-08-11), bukan email terpisah.

## Tersisa — menunggu jurnal

- [ ] **Metadata portal**: minta editor mengganti judul + abstrak (lihat kotak di atas). Sudah diminta
      2026-08-11; **tagih jika belum berubah saat kontak berikutnya.**
- [ ] Balasan editor / ronde review kedua. Tidak ada aksi kita sampai itu datang.

## Deliberately NOT doing

Additional synthetic regimes · second-region replication → both declared **future work** in the
manuscript. E219 two-stage "suitable but absent" (R2-C) → dissolved when the taphonomic claim was
withdrawn.

---

## Other papers in this line

- **P17** (ArchCalc 365) — under review. Correction note **SENT to the editor 2026-08-11** (queryId
  162, verified landed). Do not touch the manuscript; it is live and double-blind.
- **P11** — SPAFA: **🟢 SIG GO — 5 syarat SELESAI 08-13.** `draft_v0.7_spafa.tex` (Harvard
  author-date, dual-language ID, 29 referensi semua-penulis) → PDF 14 hal + `spafa_assets/P11_submission_v0.7.docx`
  (template SPAFA) + draf Figure Form. **Aksi PI:** review DOCX + terjemahan ID → isi/tanda-tangani
  Figure Form → submit portal spafajournal.org. **Target ≤ 2026-08-20** (D1).
- **D1/D2** — both **published on Zenodo 2026-08-11**: D1 (CARJ) `10.5281/zenodo.21882007`, D2
  (Mini-NusaRC) `10.5281/zenodo.21882247`. No longer career-line items.

## Inbox (found while working, not yet triaged)

- ✅ **RESOLVED 2026-08-11:** `tools/scan_experiments.py` re-run — **214/214 local experiments mapped
  to a line** (this inbox note had flagged it as 84/214 stale). Index regenerated:
  `docs/EXPERIMENT_INDEX.md`.
