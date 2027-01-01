# What a node costs outside the evaluation (reading, 2027-01-01)

Read only: no build, no run, no counter. Every size below is a guess from the code and is marked so. Gen 7.15 at the
shipped preset (`search_engine.cpp`, the v2 preset block near lines 2970 to 3130). Line numbers are a help, not a promise.

## Summary
1. **The node count is not a count of positions.** `increment_node_count_with_decay` runs once in `negamax`, once in `qsearch`
   **and once more inside every `get_board_evaluation` call**, cache hit or not. The 250,000 limit compares that same counter.
   So "equal nodes" against Berserk (one count per position) flatters us: the gap per position is larger than 7% and 30%.
2. **Five savings that change no result**, in order: the three correction keys rebuilt from the bitboards at every interior
   node (and again at its end); the check test run up to three times for one position; the piece-type lookup as a branch
   chain with no board array; `BoardState` by value into `score_move` for every made move; a division per count.
   Together a guess of 3 to 6% in the middlegame, less in endings.
3. **Why we fall behind as pieces come off:** none of the five is the reason. The reason is a fixed floor that does not
   shrink: about 670 bytes of board copied per made move, four tables and a heap list touched per position where Berserk
   touches one 8-byte slot, more than half of all made moves made and then pruned, and the count in point 1. Those are
   structural and are already on the table in `INVENT-4B` ideas 1 and 4; this reading adds the board copies and the counting.
4. The profile in section 4 settles the top three with one probe build and two position sets.
5. Least sure: how much of the compiler's work already removes the double check test and the copies (section 2 says how to look).

---

## 1. One interior node and one quiescence node, step by step

Files: `search_v2.cpp` (`negamax` 773, `score_move` 1897, `qsearch` 2504), `search_engine.cpp` (`make_move` 4501,
`corr2_slots` 605, `increment_node_count_with_decay` 10823, `buildMoveListFromReordered` 11201, `buildNoisyMoveList` 11590,
`get_board_evaluation` 11820), `cache_management.h` (`piece_type_at` 250, `updateZobristHashForMove` 560, `generatePawnKey`
696, `fillMoveGenCache` 985, `probeQCache` 1086, `accessSearchEvalCache` 1174), `cpp_bitboard.h` (`is_check` 1243).
Berserk: `search.c` `negamax` / `quiesce`, `board.c` `makeMove`. Ethereal: `search.c` `search` / `qsearch`, `move.c` `apply`.
"Pieces" = does the cost fall as pieces come off.

### 1a. The parent's work for one child (runs per **made move**, not per node)

| step | code | touches | how often | pieces | Berserk / Ethereal |
|---|---|---|---|---|---|
| capture and en-passant flags | `negamax` loop | two bit tests | every move | no | a bit in the move word |
| new hash | `updateZobristHashForMove` | 8 stores to file-scope bitboards, then `piece_type_at` as a chain of up to 6 data-dependent branches for the mover, again for a victim; 2 to 4 key loads | every made move | no | `squares[from]`: one load (both) |
| make | `make_move` | reads 15 fields (112 B, 2 lines), `update_state`, key for repetition (`hash_castling`: 4 masked loads), push on the repetition path, `emplace_back` of 112 B, then **four prefetches** with the key computed again | every made move | no | Berserk changes one board in place and pushes 4 ints; Ethereal fills a 48-byte `Undo` |
| enter `score_move` | signature: `BoardState current_state` **by value** | 112 B copied | every made move | no | pointer |
| child state | `BoardState updated_state = state_history.back()` | 112 B copied | every made move | no | none |
| repetition, fifty moves | `is_repetition` | key again, one bit test in a 512-byte filter, then the path walked back to the last capture or pawn move | every made move | no (longer walks in endings: fewer captures) | Berserk walks `zobristHistory` back; Ethereal the same with a step of 2 |
| does it give check | `is_check(updated_state)` for the extension | king square, knight / pawn / king masks, 2 slider lookups | every made move while fewer than 3 check extensions are on the path | slightly | `board->checkers` / `kingAttackers`, set once in make |
| table probe | `accessSearchEvalCache` | key again; 1 line of the 64 MB table, requested a few dozen instructions earlier by the prefetch | every made move | no | Berserk probes in the child; Ethereal prefetches in the parent and probes in the child |
| first move | `child_search` | | move 0 | | |
| late move: check again | `const bool move_is_check = is_check(updated_state...)` | **the same test on the same state** | every late move the table did not answer | slightly | reads the stored field |
| late move: pruning | move-count rule, history rule, SEE rules | 2 to 3 history loads (one in the 134 MB table), `relevant_pin`, `reduced_search_depth` with the board by value | late quiet moves; **56 to 63% of made moves end here** (S3 design §6b) | no | Berserk prunes by count and SEE **before** `makeMove`; Ethereal before `apply` |
| late move: probe again | second `accessSearchEvalCache` of the same key | same line, now in L1 | late moves searched | no | one probe |
| unmake | `unmake_move` | `pop_back`, path length | every made move | no | Berserk restores by hand; Ethereal copies the `Undo` back |

### 1b. The interior node itself

| step | code | touches | how often | pieces | Berserk / Ethereal |
|---|---|---|---|---|---|
| stop tests | `time_up`, node limit, countdown to the clock | 3 loads, 1 store | always | no | `(nodes & 2047) == 0` |
| own copy of the board | `BoardState current_state = state_history.back()` | 112 B | always | no | none |
| piece of the incoming move | `cf_push_incoming` → `piece_type_at` | the branch chain a third time for the same piece | always | no | `pieceStack[height]` written in `apply` |
| count | `increment_node_count_with_decay` | `num_iterations % DECAY_INTERVAL`: a division by a run-time value | always, **and again in the evaluation call** | no | `nodes++` |
| in check | `is_check(current_state)` | **third run for this position** (the parent ran it once or twice) | always | slightly | stored field |
| correction | `corr2_root` → `corr2_slots` | **three keys rebuilt from nothing**: one key load and XOR per pawn and per piece, twelve loops whose length depends on the position; then 3 table loads, 5 statistics writes | every node not in check (`SV2_NODE_EVAL_ALL 1`, `CORR2 1`) | **yes** | Ethereal keeps `pkhash` in `apply`; Berserk 3.2.1 has no such table |
| node evaluation | `eval_by_mode` → `get_board_evaluation` | board copied again (112 B), second count with its division, 1 line of the evaluation cache, then the evaluation on a miss | every node not in check | the evaluation yes, the rest no | static eval is **in the table slot** already read (both) |
| reverse futility, razoring, null move | `negamax` | registers; null move: one more probe, `isUnsafeForNullMovePruning` with the board by value | before the list | no | same tests |
| move list | `buildMoveListFromReordered` | board copied again; 1 line of the 48 MB move cache **plus the heap block behind it** (not prefetched), list copied out; on a hit three `std::find` passes for the killers and the counter move and sometimes a re-score of the quiet moves; on a miss full legal generation, scoring, sort, write-back | every node that reaches its moves; all of it before move 0, which cuts in 83 to 95% of cutting nodes | generation yes, the rest no | Berserk generates and scores all, then picks by selection; Ethereal is staged: table move with no generation at all |
| stored move for the singular test | `accessSearchEvalCache` at the node | key again, same line as the parent's probe | always | no | same slot |
| at a cut | `node_entry->move = move` (a probe), history updates, `corr2_update` (**the three keys rebuilt again**), `store_node_tt` (a probe) | 2 more key builds, 5 to 10 history lines | after a cut | corr: yes | one `ttPut` |
| at the end without a cut | history, `learn_correction` → `corr2_update` (keys again), store | as above | after all moves | corr: yes | one `ttPut` |

### 1c. One quiescence node (not in check)

| step | code | touches | how often | pieces | Berserk / Ethereal |
|---|---|---|---|---|---|
| repetition, fifty moves | `is_repetition(state_history.back())` | key, filter bit, short path walk | always, first | no | same |
| stop tests | as above | | always | no | same |
| copy | `BoardState current_state` | 112 B | always | no | none |
| incoming piece | `cf_push_incoming` | branch chain | always | no | stored |
| count | `increment_node_count_with_decay` | division | always | no | `nodes++` |
| q-cache | `probeQCache` | key again; 1 line of 16 MB | always | no | the one table slot |
| in check | `is_check` | as above | always | slightly | stored field |
| stand pat | `lazy_request`, `eval_by_mode` → `get_board_evaluation` | copy, second count, evaluation-cache line, evaluation or its lazy exit (`CORR2_QS` is 0 at the shipped setting, so no keys here) | always | evaluation yes | eval from the slot, else computed |
| list | `buildNoisyMoveList` | copy; move-cache line + heap block; on a miss noisy-only generation; SEE for **every** capture before the first is tried | when stand pat does not cut | yes | Berserk: generate, score, select; Ethereal: staged, SEE when a move is picked |
| per move | delta test, hash, make, recurse, unmake | as 1a without `score_move` | per capture kept | no | same shape |
| store | in `qsearch_entry` only (depth 0 of the quiescence) | 1 line | once per quiescence tree | no | none at this depth in either |

**Counted per position (SEEN, sizes are arithmetic, not measurement):** five or six copies of the 112-byte board for one
made-and-searched move (make, `score_move` argument, `updated_state`, the child's own copy, the list builder, the
evaluation): about 670 bytes, against none in Berserk and 48 in Ethereal. Four random table lines plus one heap block
(table of the search, q-cache or move cache, evaluation cache) against one 8-byte slot in Berserk (`TTValue` holds score,
depth, bound, move and static eval) and one bucket in Ethereal. The full cache key (`make_move_cache_key`) is built 6 to 10
times for the same position; that one is known and was closed as under 1% (`OPTIMIZATION_LOG` batch 9 (a)).

---

## 2. The savings, ranked by time saved per hour of work

All five are result-identical. Proof for each: the bench must read **253 / 18,832,674**, the old-search bench and game12
unchanged, then time per node on the pinned bench (eight rounds, one core) and in a short smoke match.

### 2.1 Correction keys: build them once, then keep them (SEEN)
`search_engine.cpp` `corr2_slots`:
```cpp
return {(int)(generatePawnKey(st.pawns, st.occupied_colour[true], st.occupied_colour[false]) & mask),
        (int)(generateNonPawnKey(st.knights, ..., st.occupied_colour[true], true) & mask),
        (int)(generateNonPawnKey(st.knights, ..., st.occupied_colour[false], false) & mask)};
```
`generatePawnKey` and `corr_xor_mask` (`cache_management.h` 696, 720) loop over every set bit with a key load each. Called
from `corr2_root` at every interior node that is not in check, and a second time from `corr2_update` when that node learns
(a quiet cut, or the end of the node). With 32 men that is 32 loads and 12 loop exits whose count changes from node to node.
- **Step A (an hour):** compute the slots once in `negamax`, hand them to `learn_correction`. Identical: the position
  between the two calls is the same `current_state`. Also put the five statistics writes in `corr2_root`
  (`g_corr2_reads`, `_reads_set`, `_abs_sum`, `_size_hist` with its five-way compare) behind the counters switch.
- **Step B (half a day):** keep the three keys beside the repetition path, one entry per ply, changed in `make_move` by the
  same XORs the main hash already does (mover out, mover in, victim out, rook of a castle, promotion). Identical because
  XOR does not care about order and the table is the same `zobristTable`. Verify mode: recompute from the board and compare,
  as `PIN_FAST 2` does.
- **Risk:** low for A. For B the special moves (en passant, castling, promotion); the verify mode catches them.
- **Size (guess):** A 0.5 to 1%, B another 1 to 2% in the middlegame, about a third of that in light endings.
- **Compiler:** it cannot do either; the loops depend on data.

### 2.2 One check test per position instead of up to three (SEEN as code, LIKELY as cost)
`score_move`:
```cpp
extend = is_check(updated_state.turn, updated_state.occupied, ...);          // for the extension
...
const bool move_is_check = is_check(updated_state.turn, updated_state.occupied, ...);   // late moves, same state
```
and the child then opens with `const bool currently_in_check = is_check(current_state...)` on the same position
(`negamax`, and `qsearch` for a horizon child). Nothing changes `updated_state` between the first two.
- **Change:** one local `gives_check` in `score_move` feeding both uses; then a per-ply slot that `score_move` writes and
  the child reads (the null-move child and the root compute their own).
- **Identical:** same function, same arguments. The one trap: the extension test is skipped when the path already holds
  three check extensions, so the shared value must be computed where either user needs it, never assumed present.
- **Risk:** low for the first half; the per-ply slot needs care at the singular search (same ply, same position: still valid)
  and at `qsearch_entry` called from razoring.
- **Size (guess):** 0.5 to 1.5%. Each test is a king-square scan, three mask loads and two slider lookups.
- **Compiler:** may already merge the first two if it can prove the tables untouched by the counter writes in between.
  Look at the probe build's `score_move`: count the slider lookups before the first `child_search` call. It cannot merge
  the child's test.

### 2.3 Piece type without a branch chain (SEEN as code, LIKELY as cost)
`cache_management.h` `piece_type_at`: six `if (mask & b) return n;` in a row, and a global twin used by
`updateZobristHashForMove`. There is no board array, so every "what stands here" is this chain: the mover and the victim
in the hash update (every made move), the incoming piece in `cf_push_incoming` (every node, for a piece the hash update
just identified), and the continuation keys when quiet moves are scored. Which branch leaves depends on the piece, so it
mispredicts often.
- **Change:** a sum of six bit extractions (`((pawns >> sq) & 1) + 2 * ((knights >> sq) & 1) + ...`), and let the hash
  update hand the mover's type to the stack that `cf_push_incoming` fills. Do **not** add a 64-byte board array to
  `BoardState`: it would be copied six times per move.
- **Identical:** at most one mask holds the bit, so the sum equals the chain's answer, 0 included. Leave the eight global
  stores in the hash update alone: other code may read those globals (the project's record says such side effects have
  carried results before).
- **Risk:** low. **Size (guess):** 0.5 to 1.5%, the same in endings.
- **Compiler:** GCC seldom turns a six-way return chain into conditional moves. Check `perf annotate` of the hash update
  for `jne` runs, and branch misses by symbol.

### 2.4 The board by reference where no private copy is needed (SEEN)
`score_move(..., BoardState current_state, ...)` takes 112 bytes by value for every made move, pruned or not; so do
`isUnsafeForNullMovePruning` and `reduced_search_depth` (the last two are item S2 of `ENDINGS-READING.md`; `score_move`
is the new one and the most frequent).
- **Change:** `const BoardState &` for these parameters only. The caller's object is a local of `negamax` and outlives the call.
- **Identical:** yes, if the callee never writes it (it does not).
- **Do not** turn the local copies (`current_state` in `negamax`, `updated_state`) into references to `state_history.back()`:
  the null move flips `turn` and clears the en-passant square of that element in place, and `emplace_back` in a child may
  move the whole vector. Those two copies are load-bearing unless the vector is reserved once and the null move is reworked.
- **Risk:** low. **Size (guess):** 0.3 to 0.8%.
- **Compiler:** if `score_move` is inlined into `negamax` the copy may already be gone; with both instantiated twice and
  about 600 lines long, probably not. Look for four 32-byte moves before the call.

### 2.5 The count without a division (SEEN)
`increment_node_count_with_decay`: `if (num_iterations % Config::DECAY_INTERVAL != 0) return;`, twice per position that
takes an evaluation.
- **Change:** a "next multiple" threshold kept beside the counter, reset wherever the counter is reset.
- **Identical:** only if every place that resets or swaps the counter (per search, per root move, the probe counters) also
  resets the threshold. That is the risk: medium for a small gain. A verify mode that also runs the `%` and compares costs nothing to add.
- **Size (guess):** 0.3 to 0.6%.

### Not identical, listed apart
- **Count positions, not evaluation calls.** Dropping the increment in `get_board_evaluation` changes what a node limit
  means, when the histories age and every node-limited test on record. It is a definition, not a speed-up; see section 3.

---

## 3. Why we fall behind as pieces come off

Berserk's cost per node falls from 716 ns to 304 ns between the first and last bucket (a factor 2.36), ours from 772 ns to
384 ns per **count** (2.01). Its evaluation and move generation shrink to almost nothing around a cheap core; ours shrink
around a core that stays. In order of my confidence:

1. **The fixed memory work per position.** Four tables and a heap list against one slot. These do not depend on the
   pieces at all, and with three games on the machine they compete for the same L3. Known; the remedy (one line per
   position, static eval stored with the score) is `INVENT-4B` idea 4 and changes the search slightly.
2. **Made, then pruned.** More than half of all made moves are thrown away by the move-count rule after the hash update,
   the make, four prefetches, two board copies, the repetition test, one or two check tests and a table probe. Berserk and
   Ethereal prune before the make. Our own attempt (`SV2_PRUNE_EARLY`) saved 3.16% of instructions and no time; the open
   explanation and its test are `INVENT-4B` idea 1. In endings a larger share of a node's time is this, because the part
   it sits beside (the evaluation) got smaller.
3. **The board copies** (about 670 bytes per made move) and the repeated keys: constant, so their share doubles when a
   node's time halves. New in this reading; 2.4 removes only a sixth of it without a redesign.
4. **The counter (SEEN in code, size not measured).** If an interior node and a quiescence node each add a second count
   for their evaluation, a 250,000 limit is well under 250,000 positions, and the share of counts that are cheap evaluation
   calls (cache hits, lazy exits) need not be the same in every phase. Before reading the buckets as "time per node",
   count positions and evaluation calls separately per bucket. If evaluation counts are a smaller share in endings (more
   table cuts before the evaluation), part of the widening gap is the ruler.
5. **The run-time switches.** Several hundred `Config::` loads and branches per node, predicted but not free, and constant.
   Known as F11 (a frozen build) in `owner-cpp-ideas.md`; not re-proposed.

What does **not** explain it: the correction keys (2.1) and the check tests (2.2) get cheaper with fewer pieces. They are
worth doing for the middlegame.

---

## 4. The profile to run when the machine is free

One probe build (same flags, profile guidance as production, plus `noinline` on `corr2_slots`, `is_check`,
`piece_type_at` and its global twin, `updateZobristHashForMove`, `make_move`, `score_move`, `fillMoveGenCache`,
`increment_node_count_with_decay`) and two sets of positions: 40 middlegames and 40 endings with 8 men or fewer, each at a
fixed node limit, one process, pinned. `noinline` moves the totals a little; it is for shares, not for speed.

| question | what to read | confirms | refutes |
|---|---|---|---|
| 2.1 correction keys | `perf report` share of `corr2_slots`; calls per position from a counter | 2% or more in the middlegame set, and about 1.3 to 1.5 calls per interior node | under 0.7% |
| 2.2 check tests | calls of `is_check` per position (counter), share of the symbol | about 2 or more calls per position and 1.5% or more | about 1 call per position: the compiler already merges them |
| 2.3 piece type | `perf stat -e branch-misses` by symbol (`perf record -e branch-misses`), the two `piece_type_at` and the hash update | they hold 5% or more of all branch misses | under 2% |
| 2.4 copies | `perf annotate` of `negamax` at the call to `score_move`: four 32-byte loads and stores | present in the production binary too (`objdump -d`, no probe needed) | absent |
| the ruler (section 3, point 4) | three counters per bucket: `negamax` bodies, `qsearch` bodies, `get_board_evaluation` calls | evaluation calls are 35% or more of the count and the share differs by bucket | the share is the same in both sets |
| the floor (section 3, points 1 to 3) | `perf stat -e cycles,instructions,cache-misses,dTLB-load-misses` on both sets; cycles per position, not per count | cycles per instruction rise in the ending set: the floor is memory | they fall: the floor is instructions (copies, switches, keys) |
| large pages | `grep AnonHugePages /proc/<pid>/smaps` for the tables; `dTLB-load-misses` per position | misses near the number of table probes: the 144 MB of tables sit on 4 KB pages | near zero |

The last row is a question, not a finding: the tables are `HugeVector`, and I did not read how it asks for its memory or
what the Linux side under WSL grants.

---

## 5. Looked at and dismissed

- **The full key built once per node:** known (F14), closed as under 1% after the branch-free `hash_castling`. Still 6 to 10 builds per position; only worth it inside a larger rework.
- **Deferring the killer splice and the quiet re-score until move 0 has failed to cut:** not identical. The singular search runs at the same ply and writes the same killers, and deeper nodes write the counter move and the histories the re-score reads.
- **Staged or lazy generation:** known, not identical with the history read later (`owner-cpp-ideas.md` §12 rank 4); `SV2_LAZY_GEN` exists and is off.
- **Pruning before the make:** tried (`SV2_PRUNE_EARLY`), no time gained; `INVENT-4B` idea 1 owns the follow-up.
- **The repetition test:** already a path stack with a 512-byte filter; no hash map on the search path at the shipped setting (`REP_STACK 1`, `REP_FILTER 1`). `position_count` is still passed through every call as a reference: one register, no cost worth a change.
- **The time and node-limit tests:** three predictable loads; the atomic is read relaxed, which is a plain load.
- **Heap allocation per node:** none found on the shipped path. The malus lists are pooled (`SCRATCH_REUSE`), the quiescence sort vectors sit behind `ENABLE_QSEE_RESORT` (off), the move buffers are per ply.
- **The move-cache list copy (`out = entry.moves`):** known (batch 9 (b)), measured small.
- **The second and third table probe of one key in `score_move`:** the line is in L1 by then; what remains is the key build above.
- **A board array (64 bytes) in `BoardState`:** would cost more in copies than the branch chain costs; 2.3 is the form that fits this design.
- **The eight global stores in `updateZobristHashForMove`:** cheap, and possibly read elsewhere. Not touched.
- **Statistics counters in general** (`tt_visits`, `qsearchVisits`, `move_gen_visits`, `eval_visits`, `g_cutoff_histogram`): plain increments of plain integers since F3; a handful per node, all on lines that are hot anyway. Only the group in `corr2_root` sits beside real work (2.1).
- **Floating point:** none on the path read, apart from `lmr_phase_scale` (S2 of `ENDINGS-READING.md`).

## 6. Not read, so not claimed
`update_state` and the move generator in `cpp_bitboard.cpp` beyond their call sites; `see` and `see_move`; the history
update functions line by line; `use_tt_entry`; `HugeVector`; the root. Ethereal was read only at the call sites named in
section 1 (`search.c`, `move.c`, the `Undo` struct); Berserk's `negamax`, `quiesce` and board struct in full, its
`makeMove` by signature and the fields it keeps.
