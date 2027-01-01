# Scaling audit: what changes in our search as iterations deepen, searches lengthen and tables fill

Written 2027-01-01 by reading only (no engine runs, no builds, no counts). Engine: gen 7.15, build `g715tt`. Question: which parts behave differently at
iteration 18 to 24, at millions of nodes a move, or with full tables, in a way no test has judged, and does each make more time worth less?

Words: **D** = the node's `depth_limit` (the iteration depth plus any extensions on the path); **rd** = remaining depth, `depth_limit - cur_depth`;
**SEEN** = read in the code; **INFERENCE** and **GUESS** are marked. Nothing here is shown to explain the fall against Berserk; section 6 says what would show it.

## Summary

1. **One part changes a great deal with the iteration: the null move (finding B of `INHERITED-RULES-AUDIT.md`), and it is stronger than stated there.**
   From iteration 14 on, the null search's target is the absolute ply 9. So at every deeper iteration: no null search anywhere in the tree is deeper than
   5 plies, every null move tried at ply 8 or below is a quiescence search after passing, and it cuts nodes with up to D - 8 plies left. In the references'
   terms our R is 6 at iterations 10 to 14, then 8 at 16, 12 at 20, 16 at 24; SF11, Ethereal, Weiss and Berserk stay at 3 to 8 (plus 0 to 3 by eval) for
   every rd up to 20, all behind an eval test. (SEEN; section 2.)
2. **It is not true that this was never played.** Mean depth at 10+0.1 is 14.1, so roughly half our moves there already finish iteration 15 or 16 (R 7
   and 8). What no test has judged is the range 17 to 24 (R 9 to 16), where the 60+0.6 games live (mean 17.7). (INFERENCE from the two mean depths.)
3. **Node-counted halving of the continuation tables** (finding C): confirmed as read, nothing to add except that it is the only node-counted rule that
   changes behaviour inside game-length searches. (SEEN; section 3.)
4. **A trap, not a live defect: light endings.** Their late-move reduction reads the same iteration table. It would remove D - 12 plies at iteration D;
   only `LMR_RED_CAP 2` holds it at two. Anyone who raises the cap (proposed in `research-2026-12-31/INVENT-4A`) gives light endings a reduction that
   grows with the iteration. (SEEN; section 3.)
5. **The transposition table** is one slot per index, always replaced by another position, with a stored generation that nothing reads. Mild at 60+0.6
   (at most half the slots written in one search), heavy only at rating-list controls. Known and planned (T4); the Berserk reading found no trace. (section 4.)
6. **Refuted or harmless:** `LMR_RED_CAP` as a limit on deep reductions (the graded reduction passes it), the root razor threshold (at its floor from
   iteration 8), aspiration windows, history bonus cap, `MAX_PLY`, the `int` node counter (games never reach it), the time manager (the one part fitted
   at 60+0.6). (section 5.)

Does it make more time worth less? For the null move: **likely yes in kind, size unknown**. Each iteration past 14 adds a ply at the root and removes a
ply from every null search, so the added depth is checked less and less. That is a statement about the code; whether it costs Elo needs the count and
the games of section 6.

## 1. What was read

`search_v2.cpp` (`negamax`, `score_move`, the pruning helpers), `search_engine.cpp` (`depth_reduction`, `increment_node_count_with_decay`,
`reduced_search_depth`, `lmr_frac_graded_target`, the iteration loop and root razor, the shipped preset block), `search_engine.h` (the preset tables and
knob defaults), `cache_management.h` (`TTEntry`, the store and replacement rule), `uci_main.cpp` (`go`, `Hash`), `TIME-MANAGER.md`, the two audit reports,
and the null-move code of SF11, Ethereal 12.50, Weiss 2.0 and Berserk 3.2.1. Not read: see section 7.

## 2. The null move in depth

### 2.1 Our rule (SEEN)

`search_v2.cpp`, `negamax`, the null block:

```cpp
if (Config::ENABLE_NULLMOVE && !iso_gates && null_here && depth_limit >= 5 && !last_move_was_capture && ... )
    int reduced_depth = depth_reduction(depth_limit);   // the preset table
    reduced_depth -= Config::NULLMOVE_EXTRA;            // 2
    if (depth_limit >= 10) reduced_depth -= 1;
    ... -negamax<!RootSide>(cur_depth + 1, reduced_depth, ...)
```

`search_engine.h`, `Configs::STANDARD` (the UCI default preset), `DEPTH_REDUCTION`: 8 at 9 and 10, 9 at 11, 10 at 12, 11 at 13, and
`for (int i = 14; i < 64; ++i) new_depths[i] = 12;`. `ENABLE_NULL_EVAL_GATE`, `ENABLE_NULLMOVE_EVAL_R` and `NULLMOVE_PROGRESSIVE` are false: no eval
test, no eval term, no verification. The ply gate is `cur_depth >= 3` (our side 4): `NULLMOVE_CURDEPTH_MINI / _MAXI`.

The target is an absolute ply, so the null child (at ply `cur_depth + 1`) gets `target - cur_depth - 1` plies:

| D | target | plies lost (D - target) | null child gets | same as the references' R = |
|---|---|---|---|---|
| 10, 11, 12, 13, 14 | 5, 6, 7, 8, 9 | 5 | rd - 6 | 6 |
| 16 | 9 | 7 | rd - 8 | 8 |
| 18 | 9 | 9 | rd - 10 | 10 |
| 20 | 9 | 11 | rd - 12 | 12 |
| 24 | 9 | 15 | rd - 16 | 16 |

Because the target is 9 for every D of 14 or more, three things hold at every iteration from 14 up, whatever the clock: the deepest null search in the
tree is 5 plies (tried at ply 3); a null move tried at ply 8 or deeper is a quiescence search; and D counts extensions, so an extended path at iteration
12 already reads the flat part.

### 2.2 Against the references (SEEN in their sources; the tables are arithmetic)

- SF11 `search.cpp` step 9: `R = (854 + 68 * depth) / 258 + min((eval - beta) / 192, 3)`; needs `!PvNode`, `eval >= beta`, `eval >= staticEval`,
  `staticEval >= beta - 32 * depth + 292 - improving * 30`; a verification search without null move follows a cut at high depth.
- Ethereal 12.50 `search.c`: `R = 4 + depth / 6 + MIN(3, (eval - beta) / 200)`; needs `!PvNode`, `eval >= beta`, depth of 2 or more, and no table bound
  that says the node fails low.
- Weiss 2.0 `search.c`: `nullDepth = depth - (3 + depth / 5 + MIN(3, (eval - beta) / 256))`; needs `eval >= beta`, `ss->eval >= beta`, depth of 3 or more.
- Berserk 3.2.1 `search.c`: `R = 3 + depth / 6 + min((eval - beta) / 200, 3)`; needs `eval >= beta`, depth of 3 or more.

Plies the null child gets, by the node's remaining depth. Reference columns are at `eval = beta` (their largest child; up to 3 plies fewer when the eval
is far above beta). A dash: the null move is not tried there (rd above D - 3). 0 = quiescence.

| rd | SF11 | Ethereal | Weiss | Berserk | ours D 12 | ours D 16 | ours D 20 | ours D 24 |
|---|---|---|---|---|---|---|---|---|
| 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| 5 | 1 | 1 | 1 | 2 | 0 | 0 | 0 | 0 |
| 6 | 2 | 1 | 2 | 2 | 0 | 0 | 0 | 0 |
| 7 | 2 | 2 | 3 | 3 | 1 | 0 | 0 | 0 |
| 8 | 3 | 3 | 4 | 4 | 2 | 0 | 0 | 0 |
| 9 | 4 | 4 | 5 | 5 | 3 | 1 | 0 | 0 |
| 10 | 5 | 5 | 5 | 6 | - | 2 | 0 | 0 |
| 12 | 6 | 6 | 7 | 7 | - | 4 | 0 | 0 |
| 13 | 7 | 7 | 8 | 8 | - | 5 | 1 | 0 |
| 14 | 7 | 8 | 9 | 9 | - | - | 2 | 0 |
| 16 | 9 | 10 | 10 | 11 | - | - | 4 | 0 |
| 17 | 10 | 11 | 11 | 12 | - | - | 5 | 1 |
| 18 | 10 | 11 | 12 | 12 | - | - | - | 2 |
| 20 | 12 | 13 | 13 | 14 | - | - | - | 4 |

Reading. At iteration 12 we are one to three plies more aggressive than the references at every rd and without their eval test; that is the form the
tunes and ships judged, and it was a measured gain (`NULLMOVE_EXTRA 2`). At iteration 20 a node with 12 plies left is cut by a quiescence search where
every reference searches 6 or 7 plies; at 24 the same holds for 16 plies left (references: 9 to 11).

### 2.3 What the record says

- S5 audit and the defect register counted the form at fixed depth 10 and 12: 91 to 96% of null children start at rd 0, judged "not a defect by itself".
  At those depths the table above agrees.
- `NULLMOVE_PROGRESSIVE` (one and two plies more from D 12 and 14) measured -18% nodes at depth 12 and was parked (`OPTIMIZATION_LOG.md`, the S5 row).
  That is the only measured figure for what a ply of null depth is worth in nodes.
- Longer controls: every ship from gen 7.11 had a 40+0.4 leg (depth about 15 to 17), all as whole-candidate A/Bs against the previous generation; none
  isolates the null move. At 60+0.6 the record holds rating legs against SF1.1, two time-manager behaviour runs and the Berserk leg; no A/B of a search
  part. The null target has no test at any control beyond its original 10+0.1 ship.

### 2.4 Attempt to refute

1. "Depth past 14 is rare in tuning games": false. Mean depth 14.1 at 10+0.1 puts iterations 15 and 16 inside the games that tuned everything. The
   unjudged part is 17 and up.
2. "Cheap deep iterations are the point": possibly. A null move that gets cheaper with each iteration is what lets us print depth 17.7. The 40+0.4 legs
   gained with it in place. The claim is only that the shape was inherited from a table that happens to end at 14, not chosen.
3. "Singular extensions and the graded reduction repair the hollow part": not checkable by reading.
4. The Berserk reading says that with 15 or more pieces we and Berserk gain equal depth from six times the time. That fits a null move that keeps
   iterations cheap; it says nothing about what those plies are worth.

### 2.5 Two changes

**P1, the smallest: keep the constant 5 plies.** One line after the existing adjustments: `reduced_depth = std::max(reduced_depth, depth_limit - 5);`.
No effect where D is 14 or less (the loss there is 3 or 5). The null child gets rd - 6 at every iteration (the "ours D 12" column extended downward).
Caveat (SEEN): D includes extensions, so a path at iteration 12 to 14 with one to three extension plies reads the flat part today and would change.
"Iterations up to 14 exactly as they are" therefore holds for unextended paths only; the fixed-depth bench at depth 10 should be identical unless a path
gathers five extension plies, and that must be checked, not assumed.

**P2, by remaining depth:** `R(rd) = 6 + max(0, rd - 12) / 3`, child = rd - R. The same as P1 for rd up to 14 (so the same as today wherever today's loss
is 5), then R 7 at rd 15, 8 at 18, 9 at 21: the references' slope (one ply per 5 or 6) started where our tuned range ends. Cheaper than P1 at deep
iterations. The full reference form (eval test, eval term, `R = 4 + rd / 6`) changes every iteration and is a tuning item, not a repair.

**Cost in nodes (reasoning, not measured).**
- Nodes with rd of 6 or less are untouched by both (child is quiescence either way), and they are most of the tree.
- Direct cost: a null at rd above 6 becomes a search of rd - 6 plies in place of a shorter one. Where it still cuts, that is what iterations 10 to 14
  already pay, a few percent of the subtree it saves.
- Indirect cost, the unknown: every cut that a real search of rd - 6 plies no longer confirms turns an almost free node into a full subtree. That rate
  is exactly what section 6 step 2 counts.
- Scale (GUESS, from the -18% per one to two plies above): iteration 18 gives back 4 plies, so 1.4 to 2 times its nodes; mean depth at 60+0.6 down by
  0.5 to 1.5 plies under P1, less under P2. At 10+0.1 only iterations 15 and 16 change (1 and 2 plies back): a few percent of nodes.

**Testing so that the answer is about long controls.** Depth-10 screens and bench cannot see either form (identical by construction): use that as the
wiring check, then judge at the budget where it acts: equal nodes at 2.2 million a move, then 60+0.6. A 10+0.1 leg is a control for harm only. Printed
depth will fall; the score decides, not the depth. Details in section 6.

## 3. Other parts that read the iteration or count nodes

| part | where | at iteration 10 / 14 / 18 / 24 | references | verdict |
|---|---|---|---|---|
| Light-ending late-move reduction | `reduced_search_depth`: `base = depth_reduction(depth_limit)`, returned as it is when `lmr_phase_scale` is 0; `lmr_frac_graded_target` returns `depth_limit` there; then `LMR_RED_CAP` in `score_move` | table asks 2 / 2 / 6 / 12 plies; the cap (2) makes it 2 / 2 / 2 / 2 | reduce by rd and move number | finding A's "flat two plies" is this table held by the cap. Live behaviour does not scale; raising the cap would make it scale. Trap |
| Continuation tables halved | `increment_node_count_with_decay`: every `16 * DECAY_INTERVAL` nodes (`DECAY_MG 150000`: 2.4 million; 2.0 to 3.2 million by phase) | by nodes, not iteration: never at 370k a move; about once in a 2.2 million search and in every longer think; many times at rating-list controls | never halved | finding C stands as read. `ENABLE_HISTORY_DECAY=0` is the existing switch |
| Butterfly and capture history | `ageHistoryPerSearch` (`HIST_H1` bit 4): once per search, times 729/1024 | same at every clock; a long search writes more between two ageings, bounded by the gravity update | not compared | no finding |
| History bonus | `hist_bonus`: `min(384 * rd - 128, 3584)` (header, `HIST_BONUS_*`) | flat from rd 10; more such nodes at deep iterations, still few | the references cap theirs too (from memory, not re-read today) | no finding |
| Iteration gates | null `depth_limit >= 5` and `>= 10`; futility `depth_limit < 5` off; static leaf `depth_limit < QPREC_MIN_TARGET` (6) | all settled before iteration 10; same at 10 to 24 | - | no finding |
| Node counter | `int num_iterations`; `uci_main.cpp`: `NODE_LIMIT = (int)min(nodes, INT_MAX)` | overflows at 2.1 billion nodes of one search, over 20 minutes | 64-bit | not in games; in long analysis the modulo tests (decay, time check) then act on a negative count. Release item |
| Time check | `TIME_CHECK_NODES = 2048` (UCI) | same | similar | no finding |
| Check extension | `score_move`: `g_check_extensions < Config::CHECK_EXTENSION` (3) per path, shared with the passer extension | at most 3 plies on a path: 30% of iteration 10, 12% of 24 | SF11 extends safe checks with no path limit (from memory) | smaller share at depth by design; untested at depth; direction unknown |
| Singular extension | `g_singular_extensions < Config::SINGULAR_MAX_EXT` (8), from rd 6 | limit rarely reached at 10 to 14 (GUESS); reachable on long lines at 24 | not compared | not checked further |

## 4. Tables

**Transposition table (SEEN).** `cache_management.h`: `TTEntry` is 16 bytes, depth in `int8_t` (`static_assert(MAX_PLY < 128)`), `gen : 5`. `Hash` 64 =
2^22 entries, kept between moves. `TT_WAYS` defaults to 1 and `TT_REPL_FIX` to 0; the shipped preset block sets neither (read of the block; no run).
The store (`if ((updatedKey != entry.key) || tt_same_position_replaces(...))`): another position always takes the slot, whatever the depths; the same
position yields only to an equal or deeper result (`e.depth <= depth_used`). The generation is written and, with `TT_REPL_FIX` 0, never read.
- Filling: if every node stored, one search would write 9% of the slots at 370k nodes, 52% at 2.2 million, and the whole table several times at 20
  million. Real stores are fewer (quiescence nodes: not checked).
- When full it degrades smoothly: nothing old can clog it. The cost is that a deep entry near the root is lost to any shallow store on its index.
- The same-position rule keeps a deep bound from an earlier search against a shallower fresh one; normally right.
- References: SF11 uses clusters of three with depth and age; Ethereal uses buckets with age (from memory, not re-read today).
- Record: `RECONSTRUCTION-LEVERS-PLAN` T4 (buckets and age, "40+0.4: short games barely fill the table") is planned; `BERSERK-MATCH-READING.md` item 5
  looked for table pressure at 60+0.6 and found no trace. Verdict: makes more time worth less at rating-list controls (LIKELY, small); not at 60+0.6.

**Correction tables.** `corr2_update`: bonus = residual times rd / `CORR2_BDIV`, clamped to a quarter of the limit; the same form as the references.
Whether the tables are aged or cleared between searches was not read.

**Evaluation and move-list caches.** Not read beyond their index form; see section 7.

## 5. Looked like a finding, refuted (do not repeat)

- **`LMR_RED_CAP 2` caps every reduction at two plies, so deep late moves are searched too fully.** Wrong under the shipped `LMR_FRAC 2`:
  `score_move` applies the cap, then `reduced_depth = std::min(reduced_depth, graded)`, and the graded log product (`lmr_frac_graded_target`, by rd and
  move number, tables 64 by 64 like Ethereal's) passes the cap where depth remains. The cap binds only near the horizon and in light endings. The older
  form-B result (40+0.4: +2.8 against +35.9 at 10+0.1) predates the graded reduction.
- **The root razor gets tighter with the iteration.** `razor_threshold = max(RAZOR_BASE * 0.75^(D - 4), RAZOR_FLOOR)` with 300 and 100: at the floor
  from iteration 8. Identical at 10 to 24. (The decaying part never acts in games; the floor is a fifth of the aspiration half-width. Note only.)
- **Aspiration windows widen or narrow with depth.** No: a fixed half-width of 500 from iteration 5, doubled up to three times, then the full window.
  Each failed pass runs the pre-search again, a fixed share of the pass at any depth.
- **`MAX_PLY 64` cuts deep searches.** The iteration cap is `min(MAX_ITERATIVE_DEPTH, MAX_PLY - 4)` = 60 and extensions test `depth_limit + 2 < MAX_PLY`.
  Our deepest printed iterations are in the twenties. References allow 100 to 246; irrelevant until we print 50.
- **The time manager was fitted at 10+0.1.** No: `TIME-MANAGER.md` section 6 item 4 says its factors were tuned at 60+0.6, mostly in self-play. It is the
  one part fitted at a long control. Open there: `TM_START 175` predicts the next iteration at 1.75 times the last, and that ratio may differ at
  iteration 18 and up (not measured; the logs of the 60+0.6 leg hold it).
- **Pruning limits by remaining depth** (`RFP_MAX_DEPTH 6`, `LMP_MAX_DEPTH 5`, `SEE_PRUNE_MAX_DEPTH 3`, razoring rd 1 to 3, futility rd 2 to 4,
  `MAX_QDEPTH 10`): each acts on the same bottom plies at every iteration, as in the references. Nothing scales.

## 6. Next steps, cheapest first

1. **Read the 60+0.6 logs we already have** (no box time): per move, the ratio of consecutive iteration times by iteration, ours and Berserk's. If our
   ratio falls after iteration 14 while Berserk's does not, the cheapening of the null move is visible in the data, and `TM_START` is checked by the same
   read.
2. **Count at fixed depth 18 and 22** on positions from the Berserk games with 15 or more pieces (counter build, when the box is free): null tries and
   cuts by rd of the cutting node, and for a sample of cuts at rd of 8 or more a search of rd - 6 plies: how often does it fall below beta? Register
   beforehand: under 3% wrong at every rd means the flat target is sound and this lane closes; a rate that rises with rd means P1 or P2 goes to games.
3. **Wiring check for P1 and P2** behind one new knob: bench at depth 10 identical to shipped (report any difference and its cause: extended paths),
   bench at depth 18 different, with nodes and time per iteration from 14 to 20. This gives the real node cost that section 2.5 only guesses.
4. **Games at equal nodes, 2.2 million a move**: P1 and P2 against shipped in self-play (500 games each), and the better one against Berserk with the
   shipped engine's leg at the same budget as its base (`BERSERK-MATCH-READING.md` already asks for that leg). Then 60+0.6 timed, 500 games. A 2,000-game
   leg at 10+0.1 only as a harm check. Predictions to register: printed depth down 0.5 to 1.5 plies; score at 2.2 million nodes up if step 2 found wrong
   cuts, level or down if not.
5. **`ENABLE_HISTORY_DECAY=0` against shipped at 60+0.6** (finding C's own test), in the same queue; bench at depth 10 must be identical first.
6. **Before anyone tests `LMR_RED_CAP 3`:** give light endings their own reduction by rd, or the test mixes a middlegame question with an
   iteration-indexed three to twelve plies in endings.

What would show that the null target is part of the fall against Berserk: step 4's Berserk leg at equal nodes moving toward the 10+0.1 result with P1
or P2, with the gain in games that turn with 15 or more pieces. Nothing read today shows it.

## 7. Not checked

- How often the null move cuts at rd of 8 or more, and how often wrongly: the figure everything in section 2 waits for.
- Whether quiescence nodes store in the transposition table; the shipped values of `TT_WAYS` and `TT_REPL_FIX` by a run (read by absence in the preset).
- The evaluation cache, the move-list cache and the correction tables when full or across searches.
- The pre-search's own depth by iteration, and root move ordering at high iterations.
- Check-extension rules of Ethereal, Weiss and Berserk; the singular path limit in the references beyond SF11.
- `IMPROVING_EVAL_WINDOW 6` and other stack-by-ply stores near `MAX_PLY`.
- All node and depth figures in sections 2.5 and 4 are arithmetic or guesses; none was run.
