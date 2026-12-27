# Search v2 — the search as built

**Status: gen 7.15 (2026-12-24; speed build 12-27, the same search), bench 253 / 18,832,674.** This page describes the search that plays today: where
each part lives, its knob and shipped value, and what is built but switched off. It does not hold the plan (that is
[`../active/SEARCH-V2-PLAN-2026-11-10.md`](../active/SEARCH-V2-PLAN-2026-11-10.md) and
[`../active/SEARCH-TUNING-PLAN-2026-12-01.md`](../active/SEARCH-TUNING-PLAN-2026-12-01.md)) or the evidence (OPTIMIZATION_LOG).
**At a search ship, update §2-§4, the gen table in §6 and the picture, `SEARCH-MAP.html` in this folder (local only: the repo ignores HTML).** Cite knobs and functions, not line numbers.

Sources for this page (2026-12-10): `search_v2.cpp`, `search_v2.h`, the `V2_PRESET=shipped` block in `search_engine.cpp` (one
comment per gen, each saying how to restore the previous gen), the `Config` defaults in `search_engine.h`, BASELINE_PERF and
the fingerprint register.

## 1. The layers

| ply | function | file | form |
|---|---|---|---|
| — | `get_engine_move()`: iterative deepening, aspiration, the time manager | `search_engine.cpp` | — |
| 0 | `alpha_beta()`: the root, with the pre-search `pre_minimizer()` ordering it and root razoring | `search_engine.cpp` | the old min/max code, root-side frame |
| 1 | `minimizer()`: the root's children (`PLY1_V2 1` runs ply 1 through `sv2::negamax` instead; built and merged with gen 7.14, off, same nodes on every fixed-depth check, same time: RECONSTRUCTION-LEVERS-PLAN step R1). **Only the node's body is old: it scores its moves with `sv2::score_move`, so every per-move rule below (reductions, skips, extensions) acts at ply 1 too**, except child futility, which that function leaves out there | `search_engine.cpp` | the old min/max code, root-side frame |
| 2 and below | `sv2::negamax<RootSide>()` and, per move, `sv2::score_move<RootSide>()` | `search_v2.cpp` | negamax, side-to-move frame |
| horizon | `sv2::qsearch()` | `search_v2.cpp` | negamax, side-to-move frame |

- **Switch:** `SEARCH_ARM 1` (shipped in gen 7.3's build `g73spgo`, 11-14). `SEARCH_ARM=0` gives v1's `maximizer()` and
  `qSearch()`, which visit the same nodes at the gen 7.3 settings but not with any knob added since (most new knobs are v2 only).
- **Frames:** v2 scores from the side to move, `v = s × root_frame` with `s = +1` when the side to move is the root side. The
  shared tables (TT, q-cache, lazy-eval requests, corrections) stay in the root frame, so every access converts (`root_lo`,
  `root_hi`, `root_flag` in `search_v2.cpp`). `RootSide` is a template parameter, so the side test costs nothing per node.
- **Build:** `search_v2.cpp` is `#include`d at the end of `search_engine.cpp` and uses that file's helpers and tables. It is not
  a separate translation unit; never add it to `setupAI.py` or `selfplay/build_uci.sh`.
- **Root and time** have their own model docs: [`ROOT_SEARCH_MODEL.md`](ROOT_SEARCH_MODEL.md) (the root, the pre-search, root
  razoring, every root configuration tried) and [`TIME-MANAGER.md`](TIME-MANAGER.md). Aspiration: `ASPIRATION_DELTA 500` from
  depth 5, up to 3 widenings of 200%.

## 2. A node (`sv2::negamax`), in order

Values are the shipped preset's; "header" means the `Config` default applies. Status: ✅ on, ⏸️ built but off.

| step | what it does | knob (shipped) | status |
|---|---|---|---|
| mate distance | return the bound when mate-distance alone settles the window | `FIX_MDP` | ⏸️ (in gen 6.6's mate bundle, not kept) |
| TT probe | a usable entry cuts (`tt_entry_cuts`); the bound flag is set against the window actually searched | `ENABLE_TT_FLAG_FIX` | ✅ gen 6.7 |
| horizon | remaining depth 0 → qsearch; an endgame root's rare low-target horizon also goes to qsearch | `QPREC_FIX 3` | ✅ gen 7.8 |
| node-entry eval | the static eval for RFP and the null gate, computed at every node out of check; correction history (pawn, white non-pawn, black non-pawn tables) nudges it before reverse futility, not at the qsearch stand-pat. It learns from quiet cutoffs, every fail-low and the pruned-move bound, with a cutoff's lesson at 40% | `SV2_NODE_EVAL_ALL 1`, `CORR2 1`, `CORR2_QS 0`, `CORR2_WP 350`, `CORR2_WN 400`, `CORR2_LEARN 7`, `CORR2_CUT_PCT 40` | ✅ gen 7.12 (eval at every node + corrhist) |
| reverse futility | far enough above beta, return without searching: `eval ≥ beta + margin × rd`, rd 1-6 | `RFP_MARGIN 570`, `RFP_MAX_DEPTH 6` | ✅ (570 since gen 7.11; 600 since 6.4) |
| … by improving | a node better for the side to move than two plies ago cuts one margin step earlier | `RFP_IMPROVING_PCT 100` | ✅ gen 7.12 |
| … threat gate | no RFP while a piece is attacked by a cheaper one | `RFP_THREAT_GATE` | ⏸️ |
| interior razoring | at a null-window node with rd in [min, max] whose eval is below alpha − (margin + slope × rd²), run qsearch; form 1 (verify) returns only when qsearch also fails low. **Not the root razor**: the root razor (`RAZOR_BASE` / `_FLOOR` / `_DECAY_PCT` / `_BASE_FIRST` / `_FLOOR_FIRST`, [`ROOT_SEARCH_MODEL.md`](ROOT_SEARCH_MODEL.md)) stops walking the root move list early from the last iteration's scores; the two decide different things and coexist. The shared `RAZOR_` prefix is to be renamed (`INT_RAZOR_*`) before any ship | `RAZOR_MARGIN 0` (off), `RAZOR_SLOPE 0`, `RAZOR_MIN_RD 1`, `RAZOR_MAX_RD 3`, `RAZOR_VERIFY 1` | ⏸️ built 12-11; parked 12-12 (#343: rd 2 at 4,000 mp is 5-6% slower and −44 WAC; trigger in the S4 audit) |
| null move | depth `depth_reduction(depth_limit) − NULLMOVE_EXTRA`, one ply less again at depth ≥ 10; probes (beta − 1, beta); not for a side with only pawns, not against a losing-mate beta; ply gates per side | `NULLMOVE_EXTRA 2`, `NULLMOVE_CURDEPTH_MAXI 4` / `_MINI 3`, `FIX_MAX_NULL 1`, `NULL_NPM_GUARD 2` | ✅ (the ply gates stay, #324) |
| … eval gate | null move only when the eval is past beta | `ENABLE_NULL_EVAL_GATE` | ⏸️ |
| … mate threat | a null search that finds a mate against the side to move exempts every move from pruning | `SV2_NULL_THREAT` | ⏸️ (#4 of TACTICAL-EFFICIENCY-VS-SF1.1) |
| IIR | one ply less on a first visit with depth to spare | `ENABLE_IIR` | ⏸️ |
| ProbCut | a good capture that holds above beta + margin at reduced depth cuts | `ENABLE_PROBCUT`, `PROBCUT_MARGIN 2200` | ⏸️ |
| singular | the TT move is searched one ply deeper when no other move reaches the stored score − margin × depth in a half-depth search that leaves it out. That exclusion search is isolated: it leaves the caller's move list alone and runs no null move, IIR, ProbCut, history write or reverse futility. A test that does not extend is used: a second move at or above beta returns the node (multi-cut, from ply 3), and a stored score at or above beta searches the TT move two plies shallower (negative extension) | `ENABLE_SINGULAR 1`, `SINGULAR_MARGIN 12`, `SINGULAR_NEG_EXT 2` (header), `SINGULAR_ISO 15` (LIST 1 / GATES 2 / LEARN 4 / STATIC 8), `SINGULAR_REST 3` (multi-cut 1 / negative extension 2); the last three are read only with singular on | ✅ gen 7.14: [`../active/S5-SINGULAR-ISOLATION-DESIGN-2026-12-17.md`](../active/S5-SINGULAR-ISOLATION-DESIGN-2026-12-17.md) §11 |
| move list | the cached list with promote-to-front, or a fresh ordered list (§4); lazy generation would defer the quiets | `SV2_LAZY_GEN` | cache ✅; lazy generation ⏸️ (+3.6, neutral) |
| move loop | each move through `score_move` (§3); the PV is written on a move above alpha | `PV_FIX 3` | ✅ gen 7.8 |
| node exit | history and correction updates; a node that pruned moves and failed low returns a bound that includes what the pruned moves could be worth | `SV2_FUT_BOUND 1`, `HYG_FIX 31` | ✅ gen 7.8 |

## 3. One move (`sv2::score_move`), in order

| step | what it does | knob (shipped) | status |
|---|---|---|---|
| check extension | a checking move searches one ply deeper, capped per path; a checker that loses its exchange is not extended | `CHECK_EXTENSION 3`, `SEE_EXTEND_MARGIN 300`, `CHECK_EXT_FORM 0` | ✅ (forms 1-4 built, untested) |
| passed-pawn push | an advanced push of a true passer (and a killer) is searched one ply deeper, sharing the check extension's counter; a separate switch would keep such pushes from being reduced or pruned | `PE_PASSER_EXT 0`, `ENABLE_PASSER_PRUNE_EXEMPT` | ⏸️ (corrected 12-19: this row said on; neither the header nor the preset turns them on) |
| single reply | in check with one legal reply, search it deeper | `SV2_SINGLE_REPLY_EXT` | ⏸️ (null alone, 12-04) |
| no-pruning cases | no shallow pruning while the best line is already mated (on), with only pawns left (off), or under the null mate threat (off) | `FIX_MATE_GATE 1`; `PE_PRUNE_GATE`, `SV2_NULL_THREAT` | ✅ the mate case only |
| late-move pruning | a late quiet beyond `LMP_BASE + LMP_SCALE × rd²` at rd ≤ 5 is skipped | `LMP_BASE 2`, `LMP_SCALE 1`, `LMP_MAX_DEPTH 5` | ✅ (base 2 since gen 7.11) |
| … by improving | the threshold loses a percentage at a node known not to be improving | `LMP_NOTIMP_CUT` | ⏸️ built 12-10 (#333-#335) |
| history pruning | a late quiet with very negative history: the butterfly entry, or with `HIST_PRUNE_FORM 1` the summed history (butterfly + 1- and 2-ply continuation, the statScore's terms), below −coef × rd; `HIST_PRUNE_FORM` also keys the LMP history exemption | `ENABLE_HIST_PRUNE`, `HIST_PRUNE_COEF 512`, `HIST_PRUNE_MAX_DEPTH 4`, `HIST_PRUNE_FORM 0` | ⏸️ (inert until the malus; with the capture-history pair +5.5, 95% −2.5 … +13.5, over 4,001 games in #357: parked, triggers in S3-HISTORY-PROGRAM §14) |
| SEE pruning, quiets | a quiet whose moved piece the recapture wins | `ENABLE_SEE_PRUNE` | ⏸️ |
| SEE pruning, captures | a capture losing more than 0.7 pawn per ply left in the exchange (`capture_loss`), at any depth; past rd 3 one that gives check is never skipped (at rd ≤ 3 it is spared only while it is extended, and a losing one is not: S2-15). ⚠️ Newly misses some sacrifices (CAPTURE-REDUCTION-DESIGN §9); leaving it out is an open question. `SEE_PRUNE_CAPTURE_SLOPE 0` = the flat limit before gen 7.15 (more than 1000 at rd ≤ 3) | `SEE_PRUNE_CAPTURES`, `SEE_PRUNE_CAPTURE_SLOPE 700`, `SEE_PRUNE_CAPTURE_GUARD 1` (`SEE_PRUNE_CAPTURE_MARGIN 1000` with slope 0) | ✅ gen 7.15 |
| reduction of losing captures | a capture that loses its exchange is searched two plies shallower first, at rd ≥ 4 on a null window, unless it is the first move, gives check or answers one; searched again at full depth when it beats alpha | `CAPT_LOSING_LMR 2`, `CAPT_LMR_MIN_RD 4`, `CAPT_LMR_HIST_BAR 16384` (out of reach: no history bar) | ✅ gen 7.15 |
| futility of the child | at rd 2-4 (depth limit ≥ 5, no relevant pin), a reducible move whose child eval + margin cannot reach alpha; lazy eval may answer early | `ENABLE_FUTILITY`, `FUTILITY_MARGINS_EFF`, `LAZY_V2` bit 4 | ✅ |
| … on the parent's eval | the same test before the move is made | `FUTILITY_PARENT`, `SV2_PRUNE_EARLY` | ⏸️ (S4) |
| LMR | the reduced scout's depth: base, history, cap, depth-graded minimum. **Full table: [`ENGINE-ORIENTATION.md`](ENGINE-ORIENTATION.md) "The interior LMR as it stands"** | `LMR_SHAPE 1`, `STATSCORE_OFFSET 2952`, `STATSCORE_DIVISOR 4779`, `LMR_RED_CAP 2`, `LMR_FRAC 2` | ✅ (gens 7.9, 7.11, 7.13) |
| … by improving | a move the reduction already reduces loses more plies at a node known not to be improving (the node-entry eval two plies back; pin defenders exempt; the cap still bounds it). The v1 form `ENABLE_IMPROVING` (surrogate eval) stays as it was | `LMR_NOTIMP_RED` | ⏸️ built 12-12; parked 12-12 (#345: +2.25% nodes, time 1.005, WAC ±0; trigger in the S4 audit) |
| scout | a null window at the node's own bound on both sides | `FIX_MIN_SCOUT 1` | ✅ gen 7.5 |
| PVS re-search | a reduced move that beats the bound is searched again at full depth, on both sides; the minimizer's extra full window at rd 1 is gone | `FIX_RESEARCH 1`, `FIX_MIN_RD1 1` | ✅ gen 7.5 |
| near-miss re-search | a reduced move that fails low narrowly is searched again 2 plies short | `VERIFY_MARGIN 0` (16000 restores it) | off since gen 7.9 (the cap carries its protection) |
| … deeper / promote | a shallower re-search never replaces a deeper score; one that crosses the bound is settled at full depth | `SV2_VERIFY_DEEPER 1`, `SV2_VERIFY_PROMOTE 1` | ✅ gens 7.4, 7.6 (inert while `VERIFY_MARGIN 0`) |
| ± 1 re-search | re-search one ply deeper on a clear fail-high, shallower on a narrow one (SF17-18) | `SV2_RESEARCH_ADJ` | ⏸️ |
| OTV | a new best that overshoots the node's eval is searched again with reductions off | `ENABLE_OTV` | ⏸️ |

## 4. Quiescence and move ordering

**`sv2::qsearch`:** the best score is seeded with the stand-pat eval, so a node whose captures are all pruned returns the eval,
not a mate (`ENABLE_QSTANDPAT_SEED`, gen 7.7); lazy eval may answer the stand-pat cut (`LAZY_V2` bit 1); per-capture delta
pruning skips a capture that cannot reach alpha even winning the victim plus `QDELTA_PERMOVE_MARGIN 1500` (promotions and en
passant exempt); of the promotions only the queen and the knight are searched (`HYG_FIX`); a checkmate at the depth cap
(`MAX_QDEPTH 10`) scores as mate (`FIX_QS_CHECK`, gen 5); the q-cache holds root-frame scores. No quiet move enters qsearch at
the defaults (the `ENABLE_QCHECK_*` knobs are off).

**Ordering** (`generateLegalMovesReordered()` in `move_gen.h`, tables in `cache_management.h`): a move-list cache with
promote-to-front (the cutoff move goes to the front for the next visit); captures by their own exchange value (`SEE_PER_MOVE
3`, gen 7.3); quiets by history, killers, counter-move and move frequency, with threat-aware scoring (`THREAT_ORDER_W 100`, gen
6.3) and killers after the captures (`FIX_KILLER_SPLICE`); a keyed sort that reproduces the stable sort's order faster
(`SORT_KEYED 1`); the fast generator path (`MOVEGEN_FAST 1`). History bonus scale `HISTORY_BONUS_SCALE 109` (gen 7.11).
**History hygiene (gen 7.13, `HIST_H1 7`, one bit per part):** every history write is a gravity update, and a node credits
its quiet moves only when it raised its bound (bit 1); the cutoff bonus is a capped linear function of depth (bit 2,
`HIST_BONUS_C1` / `HIST_BONUS_C0` / `HIST_BONUS_CAP`); the butterfly and capture tables age once per search (bit 4,
`HIST_AGE` of 1024). Before it the tables sat near zero (the bonus was ~0.7% of the table's range); now they spread to
about ±7,000, so the quiet ordering and the reduction both read a signal. The statScore that steers the reduction is
re-centred and re-scaled to that spread (`STATSCORE_OFFSET 2952`, `STATSCORE_DIVISOR 4779`; both and `HIST_H1` are read
again after the preset). The
traditional staged picker with a TT move first (S3 option B) is designed, not built: `../active/S3-MOVE-SOURCE-DESIGN-2026-11-11.md`.

**Lazy eval** (gen 7.1, `LAZY_V2 7`, `LAZY_V2_KEEP 1`, `LAZY_V2_GATE 3`) answers the eval early at three sites: the stand-pat
cut, reverse futility and the futility of a child. Model: [`LAZY-EVAL.md`](LAZY-EVAL.md).

## 5. Work in progress on the search (12-12; S3 entry 12-16)

- **S3, the history tables** ([`../active/S3-HISTORY-PROGRAM-2026-12-12.md`](../active/S3-HISTORY-PROGRAM-2026-12-12.md)):
  **H1 shipped as gen 7.13** (12-16, #349 + #352; §4, §6). H2 (continuation history in the reference form, `CONT_FORM`,
  off) is **parked** by #351 (12-17; §11a): cf +7.3 (95% −4.2 … +18.8), cf1 (the 1-ply key alone) +1.2 (−9.8 … +12.2),
  2,000 g each at 10+0.1 vs gen 7.13, both on their registered centres, neither resolved. h1's per-part check and its
  mechanism profile follow in #353.

- **S4, the node-entry eval and its consumers** ([`../active/S4-NODE-EVAL-AUDIT-2026-11-13.md`](../active/S4-NODE-EVAL-AUDIT-2026-11-13.md)):
  **coie shipped as gen 7.12** (12-12, #341 + #344; §2, §6): the eval at every node, reverse futility by improving, and
  correction history at reverse futility only (#339 measured it to make a fifth MORE wrong stand-pat cuts, so `CORR2_QS 0`).
  What the gain comes from is not settled: on top of ie the correction's equal-cuts gain did not replicate (#342), so a
  leave-one-out (coie vs ie, i.e. `CORR2=0` on gen 7.12) follows. **12-15, #347 leg L: `CORR2=0` −13.2 (95% −24.8 … −1.6),
  2,000 g at 10+0.1: the correction carries about +13 of the stack's gain**, though how it acts (through improving or at the
  cut) is still not split. Earlier finalists: ie alone +8.3 (95% −3.1 … +19.8, #332);
  iel (ie + `LMP_NOTIMP_CUT`) +0.7 (95% −10.9 … +12.3, #335), neutral, off.
- **S4 option 2's LMR bit** (`LMR_NOTIMP_RED`, §3, off): built 12-12, **parked** by screen #345 (12-12): the probe separates
  well (not-improving reduced moves beat alpha at 0.20× the improving rate), but one more ply made the fixed-depth tree 2.25%
  larger and no faster (1.005). Re-test as a tune lever or in a fractional form.
- **S5 interior razoring** (§2, off): #342 measured wrong cuts per margin and depth; only rd 2 at 4,000 mp stays under 1%
  wrong on both sets. Screen #343 (12-12) **parked** it: +6% nodes, time 1.049 alone and 1.064 on coie, WAC −44 / −28.
- **The block 2 SPSA tune** (#326, five levers, [`../active/SEARCH-TUNING-PLAN-2026-12-01.md`](../active/SEARCH-TUNING-PLAN-2026-12-01.md) §5e).
- **Parked items and their triggers:** [`../active/SEARCH-DEFECT-REGISTER-2026-11-18.md`](../active/SEARCH-DEFECT-REGISTER-2026-11-18.md)
  (search defects and forms), ROOT_SEARCH_MODEL §5 (root), SEARCH-V2-PLAN §0b (phase H items C1-C9).
- **Not built yet:** S3's staged picker, the from-to-attacked history (the continuation keys at 1/2/4/6 plies are built as
  `CONT_FORM`, off, parked by #351), Stack F
  (TT move first, IIR, singular) and Stack G (ProbCut) in their reference forms; SEARCH-V2-PLAN §3.

## 6. How the search got here: ships since v2 became the engine

Self-play at 10+0.1 against the previous production; the judges are SF18 at equal nodes (and Mediocre until 11-19, SF1.1
since). Every gen is restored by setting its knobs back as the preset comment says.

| gen (date) | change | self-play | outside judges |
|---|---|---|---|
| 5 (10-21) | iterative deepening no longer quits on a 0 score with a repetition in view; a mate at the q-depth cap scores as mate | bundle −3 ± 31 (no harm) | — |
| 6 (10-24) | normal-engine table sizes (TT 2^22, eval / q / move-gen 2^20) | — | — |
| 6.1 (10-25) | the clock rule `TM_MODE 1` (clock games only) | — | — |
| 6.3 (10-28) | threat-aware quiet ordering `THREAT_ORDER_W 100` | +21 twice; 60+0.6 +41.9 | SF18 53.8% vs 50.4% |
| 6.4 (10-30) | threats in the eval, with `RFP_MARGIN` tightened 1000 → 600 | OPTIMIZATION_LOG | — |
| 6.5 (11-03) | seven correctness fixes (the maximizer's null window, no null move with only pawns, mate on the 100th half-move, pawn moves reset the clock, repetition keys with castling and ep, killers after captures, no pruning while every move is mated) | not harmful | — |
| 6.7 (11-05) | the TT flag of a PVS re-search set against the window searched | +23.3 ± 13.3 | SF18 +0.50 / +0.30 pp |
| 7.1 (11-09) | lazy eval at three sites (a speed ship) | +12.9 | Mediocre not negative |
| 7.3 (11-12 / 11-14) | a capture's own exchange value in ordering and the qsearch filter (`SEE_PER_MOVE 3`); `MOVEGEN_FAST`; **search v2's interior (`SEARCH_ARM 1`)** | +12.7; `SEARCH_ARM` +15.8 | SF18 +2.60 pp (z +1.56) |
| 7.4 (11-15) | a near-miss re-search shallower than the first search no longer replaces it (`SV2_VERIFY_DEEPER`) | +38.4 | SF18 +0.20 pp |
| 7.5 (11-16) | the two halves of the search made symmetric (`FIX_RESEARCH`, `FIX_MIN_SCOUT`, `FIX_MIN_RD1`); eval speed (result-identical) | **+76.4** | SF18 +9.63 pp (z +6.07) |
| 7.6 (11-17) | a shallower verify that crosses the bound is settled at full depth (`SV2_VERIFY_PROMOTE`) | +18.1 | SF18 +1.40 pp |
| 7.7 (11-19) | the qsearch stand-pat seed; `SORT_KEYED` | +21.9 | SF18 +3.50 pp (z +2.26) |
| 7.8 (11-26) | the phase H hygiene bundle (nine invariants restored) + the time manager's iteration cap | +0.9 (hygiene bar) | SF18 + SF1.1 +1.60 pp |
| 7.9 (11-29) | the reduction carries the guard: `LMR_RED_CAP 2`, `VERIFY_MARGIN 0` | +35.9 | SF18 + SF1.1 +4.73 pp (z +2.97) |
| 7.10 (11-30) | (eval) a lone minor against pawns scales to a draw | +4.9; lone-minor starts +9.6 | not harmful |
| 7.11 (12-09) | the depth-graded reduction `LMR_FRAC 2` + the block 1B tune (`RFP_MARGIN 570`, `LMP_BASE 2`, `STATSCORE_OFFSET 422`, `HISTORY_BONUS_SCALE 109`) | +33.5; 40+0.4 +32.8 | +0.07 pp (z +0.04) |
| 7.12 (12-12) | S4 "coie": the eval at every node, reverse futility by improving (`RFP_IMPROVING_PCT 100`, `SV2_NODE_EVAL_ALL 1`), correction history at reverse futility only (`CORR2 1`, `CORR2_QS 0`, `CORR2_LEARN 7`, `CORR2_CUT_PCT 40`) | +22.1; 40+0.4 +13.9 | +1.60 pp (z +1.03); SF1.1 +3.60 pp |
| 7.13 (12-16) | S3 H1, history hygiene (`HIST_H1 7`: gravity on every write and credit only when the bound improved, the capped linear bonus, aging per search) with the statScore re-fitted (`STATSCORE_OFFSET 2952`, `STATSCORE_DIVISOR 4779`) | +42.6; 40+0.4 +35.6 | +2.84 pp (z +1.73); SF18 +2.80, SF1.1 +2.90 |
| 7.14 (12-21) | S5, the singular package: the singular extension with its exclusion search isolated, multi-cut and the negative extension (`ENABLE_SINGULAR 1`, `SINGULAR_ISO 15`, `SINGULAR_MARGIN 12`, `SINGULAR_REST 3`) | +23.5; 40+0.4 +20.5 | +2.30 pp (z +1.58); SF18 +2.60, SF1.1 +2.00 |
| 7.15 (12-24) | losing captures: two plies shallower first, and a skip limit that grows with the plies left (`CAPT_LOSING_LMR 2`, `SEE_PRUNE_CAPTURE_SLOPE 700`, `SEE_PRUNE_CAPTURE_GUARD 1`) | +14.7; 40+0.4 +9.4 | +1.57 pp (z +1.08); SF18 +0.60, SF1.1 +2.53 |

Gen 6.6 (the mate-score bundle `FIX_TT_MATE`, `FIX_MDP`, `ENABLE_NULL_MATE_CLAMP`) was not kept: not harmful in self-play,
SF18 −3.60 pp. Absolute strength: gen 7.8 ≈ 2755 CCRL 40/15, gen 7.11 ≈ 2805 (`REFERENCE-BENCH-LADDER.md`); gen 7.13 is
estimated at ≈ 2835-2845 from the judges' gains since, gen 7.14 about +18 above it and gen 7.15 about +14 above that (≈ 8-9 Elo per judge pp;
not measured; the New Year read measures it).
