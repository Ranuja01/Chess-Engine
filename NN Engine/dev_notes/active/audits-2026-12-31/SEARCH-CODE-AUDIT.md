# Search code audit: what was written after 2026-11-20 (read 2026-12-31)

## Summary

Read: all of `search_v2.cpp` as it stands (2,708 lines), the diff since `c19a1e6` (the last commit before 11-21) for
`cache_management.h` and `move_gen.h`, and the helpers the new code calls in `search_engine.cpp` (`corr2_*`, `capture_loss`,
`capture_beyond_slope`, `history_lmr_delta`, `reduced_search_depth`, `lmr_frac_graded_target`, `store_node_tt`, `use_tt_entry`,
the ply-1 body of `minimizer`, the shipped preset). Nothing was built or run, so every frequency below is a guess.

No sign error, frame error or packing error was found. Correction history, the improving flag, the fractional reduction, the
re-search rule, the 16-byte entry and the stop handling do what their designs say. What was found is about how the parts meet:

1. The singular test reads table entries that a **reverse-futility return** wrote at full depth: its bar is then a static eval,
   not a searched score (F1). The known item S2-26 has a new reader.
2. The table move exists since gen 7.14 but nothing **orders or protects** it: off index 0 it can be skipped or reduced by the
   gen 7.15 capture rules, by late-move pruning and by LMR (F2).
3. The singular gate leaves out **exact** entries, and the singular and check extensions **add** on one move (F3, F4).
4. The singular extension has **no ply limit**: from iteration depth 54 it can index per-ply arrays past their end (F5).
5. Smaller: the isolation restores the unused improving slot and not the used one (F6); the history step of two plies now sits
   one malus away (F7); the exit credit at a node that raised alpha is about 0.3% of a cutoff's (F8); three notes (F9).

Not one of these explains 200 Elo. F1 and F2 are the two with an open size.

## 0. What is shipped, as the code reads it

Header defaults that matter here and are **not** changed by the preset: `ENABLE_NODE_TT false`, `ENABLE_TT_MOVE false`,
`SV2_STATIC_CUT_STORE 0`, `TT_REPL_FIX 0`, `HYG2_FIX 0`, `SV2_HIST_ALLNODE_GATE 0`, `ENABLE_TT_STORE_DRAW false`, `FIX_TT_MATE 0`,
`LMR_FRAC_ROUND 0`, `HISTORY_LMR_SCALE 2` (cap 2), `STATSCORE_CLAMP 2`, `SINGULAR_MIN_DEPTH 6`, `SINGULAR_MAX_EXT 8`,
`SINGULAR_NEG_EXT 2`, `SINGULAR_MULTICUT_MIN_PLY 3`, `PLY1_V2 0`, `TT_WAYS 1`, `MAX_PLY 64`, iteration cap `MAX_PLY - 4 = 60`.

Three consequences used below:
- A node has **no table probe of its own**. The parent probes the child's entry in `score_move` and stores the child's result
  with depth = the parent's remaining depth, which is the child's remaining depth **+ 1**.
- The node's move reaches the entry only through `node_entry->move = move` at a cutoff, and only when the entry already exists
  (known: 93% of the tests remain, S5 design §11). A later store without a move keeps it (`addToSearchEvalCache`).
- A score of exactly 0 and every mate score are never stored.

## 1. Findings, in order of what they could be worth

### F1. The singular test's bar is often a static eval (LIKELY; known item S2-26 with a new reader)

`sv2::negamax`, reverse futility and the singular block; `sv2::score_move`, the three `tt_store` sites.

```cpp
return s * rfp_eval;                                   // reverse futility: the corrected static eval, fail-soft
...
if (cur_depth < depth_limit - 1 && static_cut_writes(static_cut))   // SV2_STATIC_CUT_STORE 0: always true
    tt_store<RootSide>(..., score, static_cut_depth(static_cut, depth_limit - cur_depth), ...);   // full depth
...
const int sb = tt_score - Config::SINGULAR_MARGIN * rem;            // the singular bar
const bool others_cut = plain_beta && v >= beta && ...;             // multi-cut
const bool tt_over_beta = plain_beta && tt_score >= beta;           // negative extension
```

What was known (S2-26, C3): a reverse-futility return is stored by the parent as a searched lower bound of the full depth. What
changed: since gen 7.12 the value is the eval plus the correction, and since gen 7.14 the singular package reads the **score
and the depth** of such entries as if a search had produced them.

A state in which it goes wrong. Node X, reached by a capture (so it tries no null move: `!last_move_was_capture`), static eval
3.2 pawns above beta.
- Iteration k: X has 6 plies left and is improving, 3,200 ≥ 570 × 6 − 570, reverse futility returns the eval. The parent stores
  {lower bound for X, score = eval, depth 7}. The entry keeps the move an earlier real cutoff wrote.
- Iteration k + 1: X has 7 plies left, past `RFP_MAX_DEPTH`. The parent's probe needs depth 8, no cut. The move loop reaches the
  stored move: `rem 7 >= 6`, `tt_depth 7 >= 4`, fail-high bound, so the gate passes with `sb = eval − 84`.
- The exclusion search (3 plies, reverse futility off by `SINGULAR_ISO` 8) asks whether another move reaches **the static eval**.
  If one does, `v >= sb >= beta` and the node returns by multi-cut: in effect reverse futility at 7 to 10 plies left, checked by
  a 3-ply search without the stored move. If none does, the stored move is extended one ply for being "singular" against a
  number no search produced. With `tt_score >= beta` and no extension, the stored move is searched 2 plies shallower.

Why it may be common: reverse futility is the most frequent exit at 1-6 plies left, and each such node is met again one ply
deeper in the next iteration. The check script's own numbers fit: 68% of the tests that do not extend end in multi-cut
(S5 design §9), which needs `sb` near or above beta.

Refutation tried. (a) The null move usually cuts such a node first: true unless the last move was a capture or a null, the ply
gate holds, or the side has only pawns; captures are a large share. (b) The entry may carry no move: then no test; the move
survives same-key stores, so it is often there. (c) `g_static_cut` protects: no, it is set only when `SV2_STATIC_CUT_STORE` is
not 0. The unchecked link is the share of gate passes that rest on a static entry.

Cheapest check: a counting build. At the gate, count tests with `|tt_score − s * rfp_eval| <= 64` (the entry is this node's own
static eval within the correction's drift), split by extend / multi-cut / negative. Or with no new code: bench with
`SV2_STATIC_CUT_STORE=1` and compare `g_sing_gatepass`, `g_sing_fire` and the saver counts against production.
Size: unknown sign, 0 to ±8 Elo (guess). It also says what the two node savers were measured as: partly a deep static cut.

### F2. The table move is neither ordered first nor protected (LIKELY)

`sv2::score_move` (all per-move rules key on `i == 0`); `buildMoveListFromReordered` (does not read the entry: `ENABLE_TT_MOVE`
off).

```cpp
if (i == 0 || ...) { score = child_search(... alpha, beta ...); ... return score; }    // the only protection
...
if (Config::SEE_PRUNE_CAPTURES && capture_move && !currently_in_check && !extend && !prune_gate && rd >= 1 &&
    capture_beyond_slope(move, current_state, rd, move_is_check, (beta - alpha) > 1))   return -MATE;
```

The best move of an earlier search is safe only while it stands at index 0, and it stands there only through the move-list
cache (promote-to-front). That cache has 2^20 slots, the table 2^22, both replace on any other key. A node whose list was
overwritten and whose entry survived gets a freshly ordered list, where a losing capture sorts last and a quiet by history.

A state in which it goes wrong. X was refuted earlier by a rook sacrifice on a pawn (exchange −4,000). Its entry holds that
move; its cached list is gone. On the new list the sacrifice is at index 9. With 5 plies left and no check, the allowed loss is
700 × 5 = 3,500: the move is skipped without a search. With 6 plies left (4,200 allowed) it is searched 2 plies shallower. If the
singular test ran on it first, the exclusion search was spent and the move is then skipped all the same. A quiet stored move at
index ≥ 2 + rd² is dropped by late-move pruning at 5 plies or fewer, or reduced by LMR.

Before gen 7.15 the capture rule stopped at 3 plies left; now it has no depth limit, so the exposure is new in size. Stockfish
11, Ethereal 12.50 and Weiss 2.0 search the table move first, so no move-loop prune or reduction reaches it.

Refutation tried. On a cache hit the stored move and the list's first move come from the same cutoff, so they agree (the
exclusion search does not promote: `iso_gates`). So the defect needs a cache miss beside a table hit. That share is not known to
me; it grows with nodes per search, so with the time control.

Cheapest check: two counters at the singular probe (the entry is already read there): nodes with a stored move and
`!moveGenCacheHasMoves(...)`; and stored moves that come back from `score_move` as the pruned sentinel or were reduced. If the
first is above about 2% of nodes with an entry, test "the stored move is searched as move 0" (swap it to the front of the list)
in games. Size: 0 to 10 Elo at 10+0.1, more at long time controls (guess).

### F3. The singular gate leaves out exact entries (IDEA; a hole between conditions)

`sv2::negamax`, the singular gate: `tt_flag == tt_fail_high`, with `tt_fail_high` = `LOWERBOUND` for the root side and
`UPPERBOUND` for the other.

Stockfish 11 (`tte->bound() & BOUND_LOWER`), Ethereal 12.50 (`ttBound & BOUND_LOWER`) and Weiss 2.0 accept an exact entry: an
exact score is a lower bound too. Ours refuses it. Exact entries sit on the principal line, which is where one more ply on the
only good move is worth most, and where the parent's probe did not cut because the entry is one to four plies too shallow.

State: a principal-line node with 9 plies left and an exact entry of depth 8 from the last iteration, holding the best move. No
test, no extension, whatever the other moves are worth.

Refutation tried: principal-line nodes are few, and aspiration re-searches turn many exact entries into bounds, so the loss is
bounded. Cheapest check: count gate failures by reason (the `SV2_SAVER_COUNT` build already has `drop_bound`; split it into
exact and wrong-side). Then the fixed-depth bench and games with `tt_flag != the fail-low flag`. Size: 0 to 4 Elo (guess).

### F4. Singular and check extension add on one move (IDEA; the open 2 × 2 of the S5 design §4, now concrete)

`sv2::negamax` passes `depth_limit + singular_extra + reply_extra`; `sv2::score_move` then runs `if (extend) depth_limit++`.

A stored move that is singular and gives check goes 2 plies deeper. One that takes the negative extension and gives check goes
1 ply shallower, not 2. Stockfish 11 and Ethereal 12.50 give one ply at most (`if singular … else if givesCheck`). The two
counters are separate (`g_singular_extensions` < 8, `g_check_extensions` < 3), so a forcing line can be 11 plies longer than the
iteration. The design doc lists this as a test to come; it was not run before the ship as far as the log shows.

Cheapest check: count stored moves with both; then the bench with `extend = extend && singular_extra <= 0` passed in, and games
only if nodes drop by more than about 2%. Size: −3 to +5 Elo (guess).

### F5. No ply limit on the singular extension (SEEN; latent, needs iteration depth 54 or more)

`sv2::negamax`, the singular block and node entry.

```cpp
g_captureChain[cur_depth] = ...;                                   // node entry, every node, no bound on cur_depth
... g_excluded_move[cur_depth].from_square != ...                  // node entry, every interior node
if (Config::CHECK_EXTENSION > 0 && ... && depth_limit + 2 < MAX_PLY)          // the check extension has the guard
const int reply_extra = (... && depth_limit + 2 < MAX_PLY) ? 1 : 0;           // the single reply has it
singular_extra = 1;                                                            // singular has none
```

The iteration loop stops at 60 and says in its comment that extensions are capped at `MAX_PLY − 2`. Singular adds up to 8
plies on a path above that. At iteration depth 56 with eight singular extensions (or 54 with two check extensions first), a
node is entered at ply 64 or deeper: `g_captureChain`, `g_excluded_move`, `killerMoves` (the killer guard) and `pv_table`
(`updatePV`) are arrays of `MAX_PLY` and are read or written past their end. `g_sing_spare`, `g_searchStack` and the eval slots
are guarded; these four are not.

When: only where the tree is tiny, so blocked or pawn-only endings at long thinks and analysis. Not in 10+0.1 games.
Refutation tried: looked for a cap on `depth_limit` between the iteration loop and `negamax`; there is none.
Cheapest check: reading is enough; add `depth_limit + 2 < MAX_PLY` to the singular gate (same nodes on every bench, since the
bench never reaches depth 54). Worth: no Elo, one crash class closed before long time controls.

### F6. The isolation puts back the unused improving slot, not the used one (SEEN; small)

`sv2::negamax`, the `iso_list` block.

```cpp
eval_keep = g_evalStack[cur_depth];      // ENABLE_IMPROVING's slot: off since before gen 7
lazy_keep = g_lazy_ply[g & 2047];
...                                      // g_sv2_node_eval[cur_depth] / g_sv2_node_imp[cur_depth]: not saved, not restored
```

`RFP_IMPROVING_PCT` (gen 7.12) reads `g_sv2_node_eval`. The exclusion search re-enters the node at the same ply and writes that
slot again. It also asks for a lazy eval although its own reverse futility is off (`lazy_rfp` does not test `iso_static`), so
when the estimate clears `sb + 570 × (rem / 2)` the slot is set to `NO_STATIC_EVAL`.

State: a node with 8 plies left, eval 2.5 pawns above the stored score. The exclusion search (4 plies) gets a lazy exit, the
slot becomes "none", and every grandchild of the node (under the stored move and under all later moves) reads "improving
unknown" and cuts with the full margin instead of one step less.

Refutation tried: when the lazy eval does not fire, the slot is rewritten with the same value, so nothing is lost; the lazy
gate also refuses after a capture or a null. So this needs rem ≤ 13 and a large eval surplus. Cheapest check: count exclusion
entries with `rfp_lazy`; fix by keeping the two slots with `eval_keep`, and skip the lazy request when `iso_static`. Size: under
1 Elo (guess); worth doing because it is the stated purpose of bit 1.

### F7. The fractional history term still carries a whole step of two plies (IDEA; known rule, moved by gen 7.13)

`sv2::score_move`, the `do_lmr` branch; `history_lmr_delta`.

```cpp
const int extra = (hist_delta < 0 && Config::HISTORY_LMR_SCALE > 0) ? std::min(rd / 2, 2) : 0;   // values filled in
h_frac1024 = hist_frac - 1024 * extra;                 // feeds lmr_frac_graded_target, which passes LMR_RED_CAP
```

`hist_delta` is the truncated `(statScore − 2952) / 4779`, so it turns negative at statScore ≤ −1,827. At that point the
history term jumps from −1.0 to −3.0 plies (4 or more plies left). Known since the S5 audit ("a negative delta takes another
−min(rem / 2, 2)"). What changed: before gen 7.13 the tables sat near zero and the step was far away for most moves; now one
malus at 3 plies or more (2 tables × (384 × 3 − 128) = 2,048) carries a quiet past it, and since gen 7.11 the graded target
applies it beyond the 2-ply cap. At 8 plies left, move 10: about 3.2 plies removed at statScore 0, about 5.6 just past the step.
`HISTORY_LMR_SCALE` is not a lever in the tuning plan, so the block tunes fitted offset and divisor around the step.

Not a mistake by itself: games may like it. Cheapest check: bench nodes and time with `HISTORY_LMR_SCALE=0`, then a short
re-tune of the divisor without it, or games. Size: −3 to +5 Elo (guess).

### F8. A node that raises alpha without a cutoff teaches history almost nothing (IDEA; parked knob whose trigger has fired)

`sv2::negamax`, node exit.

```cpp
if (!(Config::SV2_HIST_ALLNODE_GATE & 1) || best_score > alpha_orig)        // gate 0: every exit, fail-lows too
    ... exit_hist += (depth_limit - cur_depth);                             // a raw add of rd
```

At gen 7.13's scale a cutoff bonus is `384 × rd − 128` (2,944 at 8 plies); the exit credit is `rd` (8). `HIST_H1` bit 1 moved
only the root side's old writes to the new scale; `current/SEARCH-V2.md` §4 reads as if every node did. So in the interior a best
move that raised alpha gets 0.3% of a cutoff's credit and the quiets tried before it no malus, and a fail-low node still adds
`rd` to an arbitrary move. Stockfish 11 gives the full bonus and malus to any best move above alpha. The knob was parked
"until … a history-scale change" (header comment): that change is gen 7.13.

Cheapest check: `SV2_HIST_ALLNODE_GATE=1` removes the fail-low add (bench only); the real test is the exit through
`quiet_cutoff_history` when `best_score > alpha_orig`. Only nodes with an open window are touched. Size: 0 to 3 Elo (guess).

### F9. Three notes (IDEA, small)

- **The depth gate is one ply looser than its number.** `tt_depth >= rem − 3` compares the parent's unit with the node's, so it
  accepts an entry from a search 4 plies shallower than the node's own (the references: 3). Check: a count by `rem − tt_depth`.
- **After a check there is no improving.** The slot two plies back holds "none" when that node was in check, and plies 2-3
  never have one (plies 0-1 do not write). Stockfish 11 counts "none" as improving; later engines fall back to ply − 4. Check:
  how many reverse-futility tests read "unknown" (the `SV2_RFP_VERIFY` build's third class).
- **Stop safety rests on one rule.** `score_move` stores the child's result before `negamax` tests `time_up`. Nothing wrong gets
  in, because every aborted frame returns 0 and the table refuses 0. If `ENABLE_TT_STORE_DRAW` is ever turned on, aborted
  zeros enter with bounds. Put a `time_up` test beside it when that day comes.

## 2. What was checked and holds

**Correction history and improving** (`sv2::negamax` node entry and exit, `corr2_root`, `corr2_update`).
- Tables are relative to the side to move and indexed by its colour; `corr2_root` and `corr2_update` convert with the same
  `maxbit`. The refusal `(best >= beta && best <= eval) || (best <= alpha && best >= eval)` is written in the root frame and is
  right for both sides. The 40% applies to a cutoff of the side to move on both sides.
- Learns: a quiet cutoff out of check (not while excluding), every fail-low, an exact result with a quiet best move, with the
  pruned moves' bound. Does not learn: in check, mate scores, a capture cutoff, inside the exclusion node, after a stop (every
  learning site is behind the `time_up` return).
- The lazy request at reverse futility carries the correction with the right sign for both sides. A lazy estimate never reaches
  learning outside the exclusion node (F6), because a lazy node always cuts.
- Improving compares root-frame values with the side's own direction; the slot is the ancestor's on the current path, also
  through a null move. At 1 ply left an improving node cuts at margin 0, as Stockfish 11's formula does.

**The reduction** (`sv2::score_move`).
- The sum: base (whole plies) less the history term, rounded once; `LMR_FRAC_ROUND 0` keeps the whole-ply term for the capped
  part and the fraction for the graded part, as documented. The clamp's lower bound of 2 is an absolute depth, but the cap and
  the graded clamp keep the result at or above the horizon, and a child called with a depth below its ply goes to qsearch.
- The graded target keeps the same floor as the pin rule (child keeps one ply), so it does not undo the pin protection.
- Losing captures: reduced only on a null window, 4 plies or more left, not first, not a check, not answering one; searched
  again at full depth on both sides when the scout beats alpha; the table store after the re-search replaces the scout's.
- The re-search rule is the same in both frames (`rs <= ra` for the other side is "at or above beta" in its own frame).

**The 16-byte entry** (`TTEntry`, `PackedMove`, `addToSearchEvalCache`, `accessSearchEvalCache`).
- 8 (key) + 4 (score) + 1 (depth) + 1 (bound 2, valid 1, gen 5) + 2 (move 6 + 6 + 4) = 16. The full 64-bit key is compared, so
  a false match is a 2^-64 event per probe; the index only picks the slot. The score is a full `int`, nothing is rounded.
- Depth: every store is between 1 and about 70, inside `int8_t`. Promotion codes 0-5 fit in 4 bits. A move read back is used
  only by comparing it with moves of the generated list, so a wrong entry cannot play an illegal move.
- The search is one thread, so an entry cannot be torn. `gen` is written and never read at `TT_REPL_FIX 0`.
- A store for the same position keeps the deeper score and still takes a real move; a store for another position always takes
  the slot (known: S2-29).

**Stop handling.** Every `negamax` frame returns 0 after a child once `time_up` is set; the multi-cut return and the cutoff
path sit behind that test; the q-cache refuses a store while stopped; an aborted exclusion search can only produce a harmless
extension of a move that then returns 0.

**Ply 1.** With `PLY1_V2 0` the ply-1 body in `minimizer` has no singular code (that code is in the old non-root branch). It
calls `sv2::score_move`, which reads and clears `g_static_cut`. Multi-cut starts at ply 3. With `PLY1_V2 1` the `Ply1` template
excludes the probe, the extension and the node store.

## 3. Looked like a finding, refuted (do not repeat)

- The exclusion search overwrites the node's entry: no, `store_node_tt` is off (`ENABLE_NODE_TT`) and refuses while excluding;
  the move write is behind `!excluding`.
- The exclusion search teaches killers, history or the move cache: no, `iso_learn` / `iso_gates` cover all of them.
- `g_static_cut` leaks out of an exclusion search: no, each `score_move` clears it after its child; the null move clears it.
- The swap of the move list leaves `move` dangling: no, a swap moves no elements.
- The first move the exclusion search tries is treated as a late move and reduced: its base reduction is 0 up to index 3; only
  the history term acts. Small, same in kind as the references' move count.
- A singular move is dropped by late-move pruning or child futility: no, the test needs 6 plies left and those rules stop at 5
  and 4. (The capture rules have no such limit: F2.)
- The lazy bound at reverse futility ignores the improving step: it asks against the full margin, so it only fires less.
- The correction's bound test is wrong for the non-root side: no, it is written in the root frame.
- `hist_bonus` of a negative depth: clamped at 0. `hist_update` on `historyHeuristics[..][0][0]` for an empty best move: harmless.
- Aging per search runs per iteration: no, once in `get_engine_move` before the first iteration.
- The stored move after a fail-low is noise: `store_node_tt` is off, so a fail-low writes no move.
- Negative depth or overflow in `TTEntry::depth`: every store site is behind `cur_depth < depth − 1`.

## 4. Known already, seen again, not counted as new

The node's move missing on the first cutoff (S5 design §11); the exclusion search's PV row (S5 design §2); static cuts and null
cuts stored at full depth (S2-26, S2-27, C3); always-replace on another key (S2-29); no null move after a capture and the ply
gates (S5 audit, #324); the malus on pruned moves (`SV2_MALUS_SEARCHED_ONLY`); light endgames on the old depth table
(`FIX_LMR_EG`); the check extension's form 0 (S2-1); mates and zeros never stored; sacrifices lost to the capture slope
(CAPTURE-REDUCTION-DESIGN §9); inert while `VERIFY_MARGIN 0`: `SV2_VERIFY_DEEPER`, `SV2_VERIFY_PROMOTE`; out of reach by
choice: `CAPT_LMR_HIST_BAR`.

## 5. Not checked

- Every frequency and size: no build, no bench, no games. The counters named in F1-F3 and F6 are the first step.
- The root, the pre-search, aspiration and the time manager (`search_engine.cpp` outside the helpers named above), and the old
  v1 interior. `search_engine.h` was read only for the knobs named in §0.
- `qsearch` beyond a read-through (it changed little since 11-20), the lazy-eval internals, the move-list cache's own code.
- The parts that are off: `CONT_FORM`, razoring, ProbCut, IIR, `SV2_PRUNE_EARLY`, `FUTILITY_PARENT`, `SV2_RESEARCH_ADJ`.
- Whether the butterfly table (aged per search) and the continuation table (halved per node count) keep the fitted statScore
  centre at long time controls: the two age on different clocks, so the sum's spread may move with nodes per search.
- Whether the UCI `Hash` option also sizes the move-list cache; F2's share depends on it.

## 6. Checked afterwards (the coordinator, 2026-12-31)
- **F1: the path is real.** `SV2_STATIC_CUT_STORE` is 0 as shipped, so `static_cut_writes` is always true and a reverse-futility return is stored at full depth; the singular
  gate reads `tt_score` from any fail-high entry. C3 (not storing it) was judged on STS alone in November and never played; the register already says that verdict does not stand.
  The singular package is a new reader, so the test is open again. Count first, then games with the existing switch or with a gate that refuses such entries.
- **F2: the code is as described.** `score_move` protects index 0 only, and the capture rule has no depth limit. UCI `Hash` sets `TT_LOG2` and nothing else, so the move-list
  cache stays at 2^20 entries (S3-25). The share of stored moves without a cached list is the open number. It can be read beside F1 in one counting build.
- **F5 is rated too low.** The report says "not in 10+0.1 games". Our own PGNs say otherwise: our engine finished iteration 60 in 7 of 200 games at 10+0.1 (`N_s365101`) and in
  1 and 8 of 100 games at 60+0.6 (`a1.5.1_s36655`, `_s36654`), in blocked pawn endings and dead draws. Whether a path then really passes ply 63 is not shown, and there has been no crash,
  but writes past four arrays would be silent. The one-line guard (`depth_limit + 2 < MAX_PLY` in the singular gate) belongs in the next build.
- F3, F4, F7 and F8 are single-knob ideas of a few Elo each: into the next search block, not games of their own. F6 and F9 with the next hygiene build.

**2027-01-01: F1 and F2 counted, both closed without a match** (bar written before: above a few percent). A counting copy of the engine with the same bench (18,832,674); each table entry written by a reverse-futility return is
marked when the write is taken. Patch: `E:\chess_data\q373\counting.patch`.
| | WAC, depth 10 | game100, depth 10 | 8 self-play games, 250k nodes | 4 games against SF 1.1, 1.25M nodes |
|---|---|---|---|---|
| F1: singular tests resting on a static entry | 2.8% | 0.7% | **1.9%** | **3.4%** |
| … share of all multi-cuts | 4.7% | 1.0% | 2.4% | 4.8% |
| F2: stored move met but not first in the list | 0.02% | 0.02% | **0.7%** | **0.5%** |
| … and then pruned or reduced | 0.000% | 0.001% | 0.25% | 0.13% |

- F1: static entries are half of all writes, as suspected, but they rarely hold a move, and the test asks for one. It grows with the nodes (1.9 to 3.4%); look again if the time control of our tests goes up a lot.
- F2: where the stored move is not first it cuts less than half as often as where it is (27 to 42% against 72 to 77%), so these are mostly stale moves, and protecting them would protect little.
- F5 (the ply limit) is written: branch `r50-fade`, same bench.
