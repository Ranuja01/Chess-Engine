---
paths:
  - "NN Engine/cpp_bitboard.{cpp,h}"
  - "NN Engine/eval_v2.{cpp,h}"
  - "NN Engine/pst_v2_fitted.h"
  - "NN Engine/ship_tables_v*.h"
---

# Eval sources (loads with the eval files; moved from NN Engine/CLAUDE.md)

## 🚨 Colour symmetry is a SHIP GATE, not a debugging tool

**Any new or modified EVAL term must pass the mirror test before it ships.** `eval(board.mirror())` must
equal `-eval(board)` — mirror flips ranks, swaps colours AND side-to-move, so a correctly implemented
side-to-move term still passes.

```
pyrun diagnostics/_eval_symmetry.py N=800 [TERMS=1] [<your knobs>]
```

Zero Stockfish, seconds, exact. A 2026-08-08 sweep found **eleven** defects and cut violations 74.5% → 1.4%;
**two rode in with game-validated ships**, so winning Elo is no protection, and every constant fitted
afterwards silently absorbs the breakage. Defect shapes and the mirrored-bench rule:
[`dev_notes/current/ENGINE-ORIENTATION.md`](../../NN%20Engine/dev_notes/current/ENGINE-ORIENTATION.md).
