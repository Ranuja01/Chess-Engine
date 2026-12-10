---
paths:
  - "NN Engine/diagnostics/**"
---

# Diagnostics (loads with `NN Engine/diagnostics/`; moved from NN Engine/CLAUDE.md)

## 🚨 Diagnostic-harness contamination

Any diagnostic searching MANY positions in ONE process (`run_one` and everything on it — `wac`/`sts`/
`movematch`/the regret rulers) shares the engine's file-scope C++ learning tables ACROSS positions. A fresh
`ChessAI` per FEN does **not** reset them; `get_engine_move` clears only per-ply scratch, so
`historyHeuristics`/`counterMoveHeuristics`/`moveFrequency` bleed ordering from unrelated prior FENs and
silently change the chosen move. Worst at low material. This FAKED an entire "endgame KS hurt".

- `run_one` now calls `ai.clear_search_tables()` per position. Default ON; **`DIAG_NO_CLEAR=1`** opts out
  (pure-timing NPS benches, or to reproduce old numbers).
- **DIAGNOSTIC-ONLY** — the game path never clears, so the shipped engine is byte-unchanged.
- Cost of the bug (contaminated→clean): **STS 1670→1771**. ⇒ **any search-based POSITIONAL/REGRET number
  from before 2026-08-14 is confounded.** Games/SPRT, static-eval diagnostics and byte-id are unaffected —
  but "byte-id cancels" holds only for a LITERAL-identical eval, never for a real-change DELTA.

## The low-depth regret method (to tune or validate eval)

Not static corpus fit, which is anti-correlated with Elo. Score our fixed-**d7** search's move by
`winpct(SF18_best) − winpct(SF18_of_our_move)` on `diagnostics/ks_sets/game_regret_set.csv` (~15k FENs, SF18 multi-PV
@d14 cached). ⚠️ Read **win%**, not the mean, against a **measured** null band, and replicate on `_v2`. ⚠️ It is a d7
EVAL screen — **blind to anything gated at depth ≥6**. Full protocol: `dev_notes/current/INSTRUMENT-MAP.md` §B.
