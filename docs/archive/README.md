# docs/archive/

Superseded tracking documents. **Nothing here is deleted and nothing here is authoritative.**
Kept for provenance — a rejection, a reversal, or a corrected number is part of the research record.

| Item | What it is |
|---|---|
| `WORKSTATE_snapshot_20261130.md` | The 691-line dashboard of Oct–Nov 2026, verbatim: the re-entry audit, P8's revision, P2's round 2 and the author rewrite, day by day. Replaced on 2026-11-30 by a ≤ 120-line `docs/WORKSTATE.md`. |
| `WORKSTATE_snapshot_20260813.md` | The dashboard of 11–13 Aug 2026 (P2 submitted). |
| `WORKSTATE_LOG_thru_20260727.md` | The 871-line append-log `docs/WORKSTATE.md` had become, up to 2026-07-27. |
| `line_states/` | Snapshots of line `STATE.md` files before they were rewritten or trimmed: `01_spatial_STATE_20261130.md` (529 lines, P2 revisions Aug–Nov), `04_language_text_STATE_20261130.md` (291 lines, P8 revision Oct), `05_archival_nlp_STATE_20261130.md` (before its October blocks were cut). |
| `handoffs/` | Superseded session handoffs (2026-02 → 2026-11), including the four February handoffs that used to sit in `.claude/`. |
| `superseded/` | Moved out of `docs/` on 2026-11-30: `L2_STRATEGY.md` and `L3_EXECUTION.md` (stale since March; replaced by WORKSTATE and the line state files), `EVAL.md` (a gate whose central claim was withdrawn; ledger C010), `AUTORESEARCH_CONCEPT.md` (never built; C008), `NEXT_SESSION_BRIEF.md`, `PAK_AMIEN_BRIEFING_2026_04_21.md`, `SUBMISSION_TIMELINE.md`, `preprint_decision_P1_P2.md`, `ZENODO_UPLOAD_GUIDE_20260610.md` (done 2026-08-11), `SUSTAINABILITY_ROADMAP.md`, `cloudflare_check.png`. |
| `plans/` | `framework_overhaul_v2.md`, `senter_v3_handoff.md` (March 2026). |
| `codex_prompts/` | Four Codex prompts of February 2026, formerly in `.claude/`. |
| `manifesto_v4.3_20260331.md` | The manifesto before v5.0. |
| `volcarch-genetics_README_20260730.md` | README of the companion repository that was re-merged on 2026-10-01. |

Also moved on 2026-11-30, to where they belong rather than here: the dissemination roadmaps → `docs/dissemination/`;
the grant roadmap → `docs/funding/`; the SLR protocol and progress files → `docs/bibliography/`;
`MASTERPIECE_NOTES.md` → `papers/MASTERPIECE/`.

**Archived handoffs that are still cited from live documents — archived ≠ irrelevant:**

- `handoffs/HANDOFF_20260727.md` — the P2/JCAA evidence chain (E217–E223 and the self-refutation). Its claim set was
  later corrected; the corrections (K1–K7) live in `lines/01_spatial/CLAUDE.md`.
- `handoffs/HANDOFF_20260707.md` — the Fable strategic plan (WS-A…WS-E) and the E216 hardening.

**Current, authoritative surfaces:**

- `docs/WORKSTATE.md` — orbit dashboard (≤ 120 lines)
- the one `docs/HANDOFF_*.md` — latest handoff
- `lines/*/STATE.md` — per-line work queues (authoritative for their line)
- `lines/*/CLAUDE.md` — per-line contracts (where durable per-line facts live)
- `docs/JOURNAL.md` — append-only research log
- `docs/CRITIQUE_LEDGER.md` — critiques and their dispositions

**Rules:** only the current handoff lives in `docs/`; when a new one is written, move the previous one here. When a
state file outgrows its limit (WORKSTATE 120 lines, a line state about 150), snapshot it here and rewrite it short.
