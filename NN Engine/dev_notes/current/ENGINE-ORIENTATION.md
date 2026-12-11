# Engine orientation — file map, data flow, what already exists

Reference material split out of [`../CLAUDE.md`](../../CLAUDE.md) so it is read **when needed** rather than
loaded into every session. CLAUDE.md keeps the rules you must know *before* acting; this holds the facts
you can look up on demand.

⚠️ **Read this before adding anything to the engine** — the recurring failure is reinventing a helper that
already exists, or "adding" a technique the search already has.

---

## C++ engine file map

| File | Role | Key contents |
| --- | --- | --- |
| `ChessAI.pyx` | Cython entry point / Python↔C++ bridge (every diagnostic uses it; the UI's legacy `AlphaUX` route) | `ChessAI` class; `alphaBetaWrapper()` gets a move; opening-book lookup (python-chess polyglot, `M11.2.bin`); `ev_breakdown()` for diagnostics; `extern` declarations into the C++ headers; converts results back to `chess.Move` (UCI) |
| `setupAI.py` | Build script (the Cython module) | Compiles `cpp_bitboard.cpp`, `eval_v2.cpp`, `threadpool.cpp`, `search_engine.cpp` (which `#include`s `search_v2.cpp`), `ChessAI.pyx` into the `ChessAI` extension; OpenMP + C++20 + native-arch flags. `nnue.cpp` is not compiled |
| `search_engine.cpp` / `search_engine.h` | Search entry, the root, v1's interior, every knob | `get_engine_move()` (the C++ entry for Cython and UCI); iterative deepening with aspiration and the time manager; the root `alpha_beta()` (ply 0), the pre-search `pre_minimizer()`, the ply-1 `minimizer()`; v1's interior `maximizer()` and `qSearch()` (used only with `SEARCH_ARM=0`); `reduced_search_depth` and `lmr_frac_graded_target` (the LMR base both searches share); structs `BoardState`, `MoveData`, `SearchData`, `TTEntry`. **`namespace Config` holds every knob, and the `V2_PRESET=shipped` block (in the start-up reads) sets the production values, with a comment per gen saying what it changed and how to restore the previous one** |
| ★ `search_v2.cpp` / `search_v2.h` | **Search v2: the interior search in production** (`SEARCH_ARM 1` since gen 7.3, 11-14) | `sv2::negamax<RootSide>()` (every node from ply 2 down), `sv2::score_move<RootSide>()` (extensions, pruning, LMR and the re-search rules for one move), `sv2::qsearch()`. Negamax in the side-to-move frame; the shared tables stay in the root frame and every access converts. **Not a separate translation unit**: `search_engine.cpp` includes it at its end, so never add it to a build script. How it works: [`SEARCH-V2.md`](SEARCH-V2.md) |
| `sv2_probe.h` | Verification and probe counters for search v2 | compiled only under `-DSV2_PRUNE_VERIFY`, `-DSV2_RFP_VERIFY`, `-DSV2_MOVE_PROBE`, `-DSV2_NODE_EVAL_PROBE` and similar; each such build must still bench the production fingerprint with its sampling off. `bench` prints the summaries |
| `move_gen.h` | Legal move generation + ordering | `generateLegalMoves()`, `generatePseudoLegalMoves()`, `generateEvasions()`, castling / en-passant / pawn move gen; `generateLegalMovesReordered()` — scores captures by MVV-LVA + SEE and quiets by history / killer / counter-move / move-frequency heuristics; precomputed attack masks |
| `cache_management.h` | Hashing, caches, heuristics | Zobrist hashing (`generateZobristHash`, incremental update); transposition table (`searchEvalCache` + `TTEntry`, depth-preferred replacement); eval / quiescence / move-gen caches; killer / counter-move / history / move-frequency tables and their decay functions |
| `cpp_bitboard.cpp` / `cpp_bitboard.h` | **v1** evaluation (`EVAL_ARM=0`, the legacy CONTROL since 2026-10-19) + bitboard ops & move-gen impl | `placement_and_piece_eval()` — v1 static eval; per-piece midgame/endgame evaluators; placement / attacking layers; `advanced_endgame_eval()`, `get_latent_threat_score()`; `update_state()` (apply a move); attack tables (`initialize_attack_tables`) |
| ★ `eval_v2.cpp` / `eval_v2.h` | **v2 evaluation — THE ENGINE's eval** (official since 2026-10-19; `V2_PRESET=shipped` = gen 7.11, whose eval layer is gen 7's tables + gen 7.10's lone-minor cap) | the rebuilt eval: PST, mobility, pawn structure, passers (PX), KS / KS-B / KFL / KPROT, connected pawns, Kaufman cells, threats (on since gen 6.4), winnability scale (`win_scale_adjust` incl. the class cells and the lone-minor cap), POT race (parked at 0), draw classes, the bare-king technique value (`MOPUP_V2`, gen 7.2), lazy eval (gen 7.1). Config doc: `EVAL-V2-CURRENT-CONFIG.md`; history: `EVAL-V2-REBUILD-LOG.md` |
| `ship_tables_v2.h` … `_v5.h`, `pst_v2_fitted.h` | Compiled-in fitted v2 tables | selected by `V2_SHIP_GEN` (the `V2_PRESET=shipped` block in `search_engine.cpp`): `_v2.h` the 10-03 KS-B and Kaufman cells, `_v3.h` gen 2, `_v4.h` gens 3 to 6.7, `_v5.h` gen 7 on (the big retune's stage 1). No files needed at runtime |
| ★ `uci_main.cpp`, `position.h/.cpp`, `book.h/.cpp`, `book_keys.h` | **Native UCI binary = production** (2026-10-19; built by `selfplay/build_uci.sh`, NOT by setupAI.py) | UCI loop + worker-thread search + `info`/`bestmove` + `bench` (== WAC fingerprint; prints the probe summaries in a probe build) · FEN / UCI moves / perft over the search's generator · native polyglot book. Design: `UCI-BINARY-DESIGN-2026-10-19.md`; memory `uci-binary-and-fastchess` |
| `Cython_Chess.pyx` / `.cpp` (+ `setupChess.py`) | Legacy Cython helper | still imported by `ChessAI.pyx` for one start-up call (`inititalize()`, initialises its own copy of the tables — redundant for the search) |
| `nnue.cpp` / `nnue.h` | Old NNUE inference hooks | not compiled (removed from `setupAI.py`'s sources); kept for the owner's NN phase |
| `ThreadPool.cpp` / `ThreadPool.h` | Worker thread pool | `enqueue()` / `wait()` work-stealing pool. Compiled in (`setupAI.py` lists it as `threadpool.cpp`, which resolves on the case-insensitive `/mnt/c` mount), but **not currently wired into the active search** — treat as latent / future SMP. |
| `legacy/` | Inactive history (2026-10-19 tidy) | the owner's earlier Python / NN engine, trained models, old modules, old tests — see `legacy/README.md` |

⚠️ **Two score frames.** The root (`alpha_beta()`, ply 0) and its children (`minimizer()`, ply 1) are the old
**non-negamax** code: an **absolute Black-positive** eval flipped once at the root into the root side's frame. From ply 2
down, search v2 is **negamax** in the side-to-move frame. The TT, q-cache and corrections stay in the root frame, so v2
converts at every access (`search_v2.h`). Units are **millipawns** throughout.

## Data flow

```
pygame UI (ChessUI/chess_ui_v2.py)
  → ChessAI.alphaBetaWrapper()           [ChessAI.pyx — Cython bridge]
  → get_engine_move()                    [search_engine.cpp — C++ entry]
  → iterative deepening (aspiration, time manager)
  → alpha_beta()           ply 0, the root (pre_minimizer() = the pre-search that orders it)
  → minimizer()            ply 1, the root's children
  → sv2::negamax<…>()      ply 2 and below   [search_v2.cpp; v1's maximizer() only with SEARCH_ARM=0]
      → sv2::score_move()  per move: extensions, pruning, LMR, re-searches
      → sv2::qsearch()     at the horizon
  → v2 eval (eval_v2.cpp, V2_PRESET=shipped) / v1 placement_and_piece_eval() (cpp_bitboard.cpp, EVAL_ARM=0)
  → best MoveData  →  UCI  →  chess.Move back to Python

Native UCI binary (2026-10-19) — any UCI GUI / fastchess / ChessUI NNEngineUCI:
  stdin UCI → uci_main.cpp (position.cpp: FEN + moves → BoardState history; book.cpp: polyglot)
  → worker thread: get_engine_move()  → same search + eval as above (node-for-node: `bench` == WAC fingerprint)
  → g_iter_callback → `info …` lines → `bestmove`
```

Move ordering at each node comes from `generateLegalMovesReordered()` (`move_gen.h`), backed by the
heuristic tables in `cache_management.h`.

## Search techniques already present — reuse, don't reinvent

The full list, node by node with each part's knob, shipped value and status (shipped / built but off / not built), is in
[`SEARCH-V2.md`](SEARCH-V2.md). The short form:

- Alpha-beta (fail-soft) with Principal Variation Search (null-window scout + re-search)
- Iterative deepening with time control; a **root pre-search** that warms the TT and ordering
- Transposition table (depth-preferred replacement)
- Null-move pruning, Late Move Reduction (LMR), futility pruning, razoring, IIR (gated)
- Quiescence search (captures/checks at the horizon)
- Killer-move, history, and counter-move heuristics + move-frequency PV bonus; history gravity
- SEE-based capture ordering (MVV-LVA fallback)
- Zobrist hashing for position identity

🐛 **`LMP` keys REMAINING depth; `LMR` keys ITERATION depth.** They are not the same axis.

### The interior LMR as it stands at gen 7.11

`sv2::negamax` (`search_v2.cpp`, the `do_lmr` branch) builds a reduced scout's depth in this order; the base and the graded
target are `reduced_search_depth` and `lmr_frac_graded_target` in `search_engine.cpp`. Values are the shipped preset's
(the header defaults of `LMR_RED_CAP`, `LMR_FRAC` and `STATSCORE_OFFSET` are 0, of `VERIFY_MARGIN` 16000).

| step | what it does | knob (shipped) | since |
|---|---|---|---|
| base | `24.8 ln(rem) × 24.8 ln(max(i − 2, 1)) / 64` plies × `2.0 / phase_scale` (1.5 … 2.25 by material), clamped to `rem − 2`. Keyed on the node's own remaining depth `rem`, so the 🐛 line above holds only for the light-endgame path, which keeps the old depth table. Saturated: from the 4th move on it always hits the clamp. A relevant pin keeps the child at 2 plies or more | `LMR_SHAPE 1`, `LMR_PRODUCT_K 2480`, `LMR_PRODUCT_DIV 64` | — |
| history | `(main + cont1 + cont2) / 683` plies, rounded, clamped ±2; a negative delta takes another `−min(rem / 2, 2)`. The offset makes a quiet with no history record reduce more | `STATSCORE_DIVISOR 683`, `STATSCORE_OFFSET 422` | offset gen 7.11 |
| cap | no reduced scout loses more than 2 plies, after every adjustment | `LMR_RED_CAP 2` | gen 7.9 |
| graded minimum | a reduced move also loses at least the depth-graded amount: the same log product at SF11's scale (`/1024`, kept in 1/1024 ply) × the material scale − the history term, clamped so the child keeps a ply, rounded once. Near the horizon it is under 2 plies, so the cap decides there; deeper, a late move loses ~3 plies at 8 remaining and ~4 at 12 | `LMR_FRAC 2` (`LMR_FRAC_DIV 1024`, `LMR_FRAC_ROUND 0`) | gen 7.11 |
| fail low | a reduced move that fails low is trusted. The near-miss re-search (16 pawns, which re-searched ~82% of reduced scouts 2 plies short and carried ~40% of nodes) is off; the protection moved into the cap | `VERIFY_MARGIN 0` | gen 7.9 |

Improving, the capture chain, `LMR_MIN_REM` and `LMR_REM_FLOOR_PCT` are off. Evidence: gen 7.9 (cap + `VERIFY_MARGIN 0`)
+35.9 (95% +24.3 … +47.6) vs gen 7.8 over 2,000 g; `LMR_FRAC 2` alone +9.0 at 10+0.1 and +10.1 at 40+0.4 (#312), then
shipped with the block 1B tune as gen 7.11 (bench 252 / 23,695,629 / EBF 3.708). `LMR_FRAC=0,RFP_MARGIN=600,LMP_BASE=1,
STATSCORE_OFFSET=0,HISTORY_BONUS_SCALE=100` restores gen 7.10; `LMR_RED_CAP=0,VERIFY_MARGIN=16000` on top restores gen
7.8's reduction. (promoted 2026-12-10 from `archive/search/STACK-D-STAGE2-DESIGN-2026-11-30.md` §1 and §3b, OPTIMIZATION_LOG
2026-11-29 11:30 and 2026-12-09 01:08, and the code)

---

## Colour symmetry — the recurring defect shapes

The gate itself is in CLAUDE.md and is mandatory. These are the shapes, so they can be recognised while
writing rather than found months later. A 2026-08-08 sweep found **eleven** defects and cut violations from
**74.5% to 1.4%**; two rode in with *game-validated ships*, so winning Elo is no protection.

- **Wrong constant per colour** — one branch pays 10, its twin pays 15.
- **Swapped wrap guards** — `<<9` wraps onto file A, `<<7` onto file H; getting them backwards both admits
  the wrap AND deletes a legitimate neighbour.
- **Non-mirrored rank windows** — White `> 4` (ranks 5-7) must mirror to Black `< 3`, not `< 5`.
- **Two alternative fixes both shipped** — they are alternatives, not a bundle; shipping both recreates the
  defect inverted. Grep the sibling knob's default before flipping either.
- **`>>` on a SIGNED value** — an arithmetic shift rounds toward −∞, so `v>>8` and `(-v)>>8` are not
  negatives of each other. Use `/ 256`, which truncates toward zero. ⚠️ A one-unit rounding error is not
  automatically small: `KING_SAFETY_MAG=3000` amplified one unit into exactly 30 mp on 68 positions.
- **Unstable sort with no tie-break** — `std::sort` leaves ties in insertion order, which is usually square
  order, which reverses under a mirror. Tie-break on something colour-relative.
- **Asymmetry hides in constant TABLES too**, not only in branches.

⚠️ **Colour is the invariant axis; PHASE is not.** A white/black difference *inside one function* is
presumptively a bug. A midgame/endgame difference is a legitimate design choice — the two evaluators exist
so the phases can price things differently. Sweep white-branch vs black-branch, never midgame vs endgame.

⚠️ **Both benches are colour-skewed** (`sts300` 177w/123b, `wac` 190w/110b), so neither can judge a colour
change alone — the skewed STS once ranked two candidate fixes *backwards*. Use the mirrored twins and score
`orig + mirror`: `sts_suite sts300_mirror.epd <tag>` · `wac_suite wac_mirror.epd <tag>`.

★ When symmetry alone cannot choose (both repair directions are symmetric, e.g. 10-vs-15), it is a TUNING
question — decide it on balanced STS, and choose on the balanced TOTAL, never the colour gap.

---

## Eval diagnosis — the three-way triangulation (ours / SF11-static / SF18-search)

The standing method for hunting eval bugs. For a suspect position compare:

- **ours** — `ai.ev_breakdown(board)`, a clean partition (fields sum to `total`).
  ⚠️ `pieces` already contains `material`; `pt_*` and `material` are **SUB-VIEWS**, not additive extras, and
  `pt_*` is **material-inclusive** — never place it beside SF11's placement-only rows.
- **SF11-static** — classical HCE `eval` with a labeled per-term table: the hand-fixable ceiling.
- **SF18-search** — the truth, but includes tactics we cannot encode statically.

Act where **SF11-static agrees with SF18 but ours is wrong** (statically fixable → read SF11's classical
source). Skip where SF11 also misses (search's job). Leave alone where we already beat SF11.

Tools: `probe_fens.py` (explicit FEN list, `--table` for win% error), `sf11_collapse_gap.py` (corpus
per-term over-read), `ks_failure_hunt.py`. SF11 binary + full recipe: memory
`sf11-sf18-triangulation-method`. ⚠️ SF binaries and source live in the **sibling** `Programming/Chess
Engine/` directory, and SF11 **has** a linux build — never infer a path from one tool's mapping.

★ **Ask questions as a difference between two CANDIDATES, not against a null** — a candidate-vs-candidate
gap is null-independent, which is why the SF11-vs-SF15c comparison was readable when nothing else was.
