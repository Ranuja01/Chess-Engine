# Ordering, move-list cache, quiescence and root: reading (2027-01-01)

## Summary

Read at the shipped settings (gen 7.15): `generateLegalMovesReordered` and `score_quiet` (`move_gen.h`), the move-list cache
(`cache_management.h`, `buildMoveListFromReordered` / `buildNoisyMoveList` in `search_engine.cpp`), `sv2::qsearch`
(`search_v2.cpp`), and the root (`get_engine_move`'s aspiration loop, `alpha_beta`, `reorder_legal_moves`,
`descending_sort_wrapper`, the head of `pre_minimizer`). Reading only: no count, no bench, no game.

1. **F1 (SEEN, new).** A move-list cache slot keeps `last_cutoff_index` of the position that held it before. The only live
   re-ranking of a cached list (the best two quiets by current history) is switched by that field, so at a node that has not
   cut yet it runs or not according to another position.
2. **F2 (SEEN as code, size unknown).** A cached list is ordered once and then only patched: cutoff move to the front, today's
   killers and counter-move behind the leading captures, at most two quiets re-ranked. Everything else (history, continuation
   history of the first visit's predecessor, capture history, frequency bonus) is frozen until the slot is overwritten, across
   searches too: the cache is emptied only on `ucinewgame` or a change of side. A fresh list and a cached list of one position
   follow two different rules for killers against threat escapes.
3. **F3 (IDEA).** A losing capture is sorted by its raw exchange value plus capture history among the quiets, so it sits in the
   middle of the list (with a good capture history ahead of the killers). All four references put every losing
   capture after every quiet.
4. **F4 (IDEA, small).** A quiet queen promotion scores 20,000: behind every good or equal capture and behind every threat escape.
5. **Quiescence: sound.** No rule in `sv2::qsearch` reads the iteration, the root phase or the side except for the sign. Notes in §3.
6. **Root: as `ROOT_SEARCH_MODEL.md` says.** The previous best move cannot be searched late after a normal pass. What is thrown
   away is listed in §4; none of it is new, and nothing here proposes removing the pre-search.
7. Nothing plainly wrong in sign, side or index was found in these parts beyond F1. What looked wrong and is not: §6.

Least sure: the size of F1 and F2 (no hit rate was counted). Of the references, Stockfish 11 and Ethereal 12.50 were read for the
lines cited; Weiss 2.0 and Berserk 3.2.1 only for their move stages and capture scores, and not at all for quiescence.

## 0. Shipped settings that decide which code runs

| switch | value | effect here |
|---|---|---|
| `SORT_KEYED` 1, `SCRATCH_REUSE` 1 | preset | the keyed sort path in `generateLegalMovesReordered`; stable by build order |
| `SEE_PER_MOVE` 3 | preset | the exchange value of the move itself in ordering and in the quiescence filter |
| `THREAT_ORDER_W` 100 | preset | threat escape bonus and the penalty for stepping onto an attacked square |
| `ENABLE_CAPTURE_HIST` true | header | capture history added to every capture score |
| `MOVE_FREQ_PCT` 100 | header | the frequency bonus is added raw (`mf_get`) |
| `ENABLE_LAZY_RESORT` true, `PROMOTE_TOP_K` 2, `LAZY_RESORT_MIN_CUTOFF_IDX` 2, `RESORT_AFTER_REUSES` 1,000,000 | header | top-two re-rank on a hit when the stored cutoff index is above 2; the full re-sort never runs |
| `FIX_KILLER_SPLICE` 1 | preset | killers and counter-move are inserted (rotated) behind the leading captures of a cached list |
| off: `ENABLE_CHECK_ORDER`, `ENABLE_CONT_HIST_2PLY`, `CONT_FORM`, `ENABLE_PIECE_CONTHIST`, `ENABLE_THREAT_HIST`, `ENABLE_STATIC_ORDER`, `ENABLE_TT_MOVE`, `SV2_LAZY_GEN`, `UNDERPROMO_QUIET` | header | those terms are zero; the stored move is not put first by this code |
| `ENABLE_QSTANDPAT_SEED` true, `ENABLE_QDELTA` + `ENABLE_QDELTA_PERMOVE` true, margins 1500, `MAX_QDEPTH` 10, `QGEN_NOISY_ONLY` 1, `FIX_QS_CHECK` 1, `HYG_FIX` 31, `ENABLE_QSEE_RESORT` off | mixed | the quiescence described in §3 |
| `ENABLE_ROOT_PRESEARCH` true, `ROOT_PRESEARCH_REDUCTION` 1, `ENABLE_ROOT_RAZOR` true (break form), `ROOT_M0_CUT` 1, `ASPIRATION_DELTA` 500, `ASPIRATION_RECENTER` 0; off: `ENABLE_ROOT_TABLE`, `ENABLE_ROOT_LMR`, `ENABLE_PRESEARCH_SUBSET`, `ENABLE_ROOT_SORT_SPLIT`, `PRESEARCH_TAIL_MODE` | mixed | the root described in §4 |

## 1. The order as computed (`generateLegalMovesReordered`, the `score_move` lambda)

One score per move, one stable sort, ties by build order (captures in twelve attacker/victim passes; quiets minors, pawns,
queens, rooks and king in the middlegame, king first from `phase_score` 63 up).

| kind | score | lands |
|---|---|---|
| capture, victim ≥ attacker | 200,000 + victim − attacker + promotion bonus + frequency + capture history | top tier |
| capture, victim < attacker, exchange ≥ 0 | 200,000 + exchange value + the same additions | top tier |
| capture, exchange < 0 | exchange value + promotion bonus + frequency + capture history (no tier) | among the quiets (F3) |
| quiet escape from a cheaper attacker | + value × 10: 32,500 knight, 34,500 bishop, 50,000 rook, 100,000 queen | first among quiets |
| quiet promotion | + 5,000 / 10,000 / 15,000 / 20,000 (N, B, R, Q) | behind escapes (F4; under-promotions are S3-20) |
| killer 1 / killer 2 / counter-move | + 10,000 / 9,000 / 8,000 | additive, not a stage |
| every quiet | butterfly history + 1-ply continuation history + frequency | |
| quiet onto a square a cheaper piece attacks | − value × 9.5 (knight −30,875 … queen −95,000) | last |

Against the references (Stockfish 11 `movepick.cpp`: stages `GOOD_CAPTURE, REFUTATION, QUIET, BAD_CAPTURE`, captures scored
victim × 6 + capture history; Ethereal 12.50 `movepicker.c`: table move, good noisy by MVV-LVA with the queen promotion added
at line 69, killers, counter, quiets, bad noisy):

- **Sound and the same in effect:** good captures first, losing steps last, killers and counter before ordinary quiets in
  nearly all lists (a quiet needs more than 10,000 of history sum to pass a killer).
- **Ours alone, known:** the frequency bonus (S2-28), victim − attacker instead of victim first, so an equal trade scores 0
  inside the tier (S3-24), the threat escape tier (gen 6.3, tested).
- **Placed differently from all four references:** losing captures (F3), the quiet queen promotion (F4). Weiss 2.0
  (`movepicker.c`: `NOISY_GOOD, KILLER1, KILLER2, QUIET, NOISY_BAD`) and Berserk 3.2.1 (`movegen.c`: `BAD_CAPTURE + see` at the
  bottom of the scale, a queen promotion at `GOOD_CAPTURE` + queen value) agree on the losing captures; Berserk also on the
  promotion (for Weiss the stage of a quiet promotion was not followed).
- **No check bonus:** the references have none in the main order either.
- The build-order rule "king first from `phase_score` 63" is marked in the code itself as an old accident kept for identity
  ("to be tested on its own"). It decides ties only, so it acts where histories are empty. Not counted as a finding.

## 2. The move-list cache

`moveGenCache`: 2^20 slots (the normal-engine size), key = position + castling + en passant, always replaced on a different key,
written on every first generation in the main search (`addToMoveGenCache`) and at every cutoff
(`updateMoveCacheForBetaCutoff`: the cutoff move is moved to the front of the stored list). Emptied only by `clearAllCaches`
(`ucinewgame`, or the searched side changes, `uci_main.cpp`). Killers and counter-moves are cleared at every search; the
histories are aged (× 729 / 1024), the frequency table is quartered.

### F1. A new position inherits the slot's cutoff index (SEEN)

`cache_management.h`, `accessMutableMoveGenCache` (used by `addToMoveGenCache`), overwrite branch:

```cpp
entry.key = updatedKey;
entry.valid = true;
entry.quiets_pending = false;
entry.moves.clear();          // last_cutoff_index and reuse_count are left as the previous position wrote them
```

`last_cutoff_index` is written only at a cutoff (`updateMoveCacheForBetaCutoff`, both branches) and by the whole-table clear.
It is read on every cache hit, `buildMoveListFromReordered`:

```cpp
int lci = entry.last_cutoff_index;
bool do_topk = (lci > Config::LAZY_RESORT_MIN_CUTOFF_IDX);      // 2
```

State: position A cut on its seventh move (index 6 stored). Position B maps to the same slot, is generated, searched, and no
move cuts (an all-node, or a node that fails low). B is reached again. Its entry still says 6, so B's two best quiets by
current history are moved up. Had the slot last held a position that cut on its first move, or none, B's list would be left
as generated. The rule meant "this node was badly ordered last time"; what runs is "the previous tenant of this slot was".
The nodes affected are exactly the ones that have not cut since they were generated, which is where the order of the quiets
decides reductions and late-move pruning (both go by list index).

Refutation tried: searched every write of the field (`git grep last_cutoff_index`): two cutoff sites, the struct default, no
reset on overwrite. `reuse_count` is inherited the same way and is inert (`RESORT_AFTER_REUSES` is never reached).
Related and known: the July note (`archive/search/search-soundness-fable-q3-2026-07-06.md`) says never-cut nodes carry −1 and
get no re-rank; that is true only in a slot nobody used before. S3-21 (the re-rank swaps instead of inserting) is separate.
Runs at the shipped settings: yes, every cache hit with more than one move.
Cheapest check: set both fields in the overwrite branch (−1 and 0) and compare fixed-depth bench nodes; a counter on hits
where the entry was generated after the index was written gives the share. Switch: none for the reset;
`LAZY_RESORT_MIN_CUTOFF_IDX` −2 makes every hit re-rank and 1,000,000 none, which brackets it with no code.
Size: 0 to 3 Elo, guess; it is also a reason node counts move with the table size.

### F2. What a cached list freezes, and for how long (SEEN as code; size not known)

On a hit the list is the stored one with three patches: (1) the last cutoff move is at the front (done at store time);
(2) `insert_killers_after_captures` rotates today's killer 1, killer 2 and counter-move to directly behind the leading run of
captures; (3) the top-two re-rank of F1, when its switch says so. Not refreshed:

- butterfly history and capture history as they were at generation;
- the continuation history of the **predecessor of the first visit**: a transposition reached by another move keeps the order
  made for the first one (only the counter-move is re-read);
- the frequency bonus of the iteration in which the list was made (the bonus grows with the fourth power of depth, §5);
- the old killer bonuses baked into the sort (harmless: patch 2 overrides them).

How stale: inside one search, as old as the slot's last miss; the only ageing of the list is the cutoff promotion. Between
searches nothing is cleared, so the subtree under the move played and the reply is met again with lists ordered one or more
searches ago, by histories that have since been aged once per search and by killers that no longer exist. The bound is the
game (or the slot being overwritten; at about 350,000 nodes a move at 10+0.1 against 2^20 slots, entries live several moves).

Two rules for one position. Fresh list: threat escapes (32,500 and more) come before killers (10,000 + history). Cached list:
killers and counter-move are rotated in front of everything that is not a leading capture, so before the escapes. State: our
knight is attacked by a pawn, killer 1 of this ply is an unrelated quiet. First visit: the knight's escapes are tried before
the killer. Every later visit: killer 1, killer 2, counter-move, then the escapes, each pushed three places later. The
threat-escape weight was tuned in games (gen 6.3, 100 beat 50 and 200) with this mixture in place, so neither rule is shown
to be the better one; they are simply not the same.

What is lost by using the cached list: the current history order of all quiets but two, at revisited nodes without a cutoff.
What is gained: the generation and the sort, and the node's own cutoff move in front (which is why the stored move is first in
over 99% of nodes, `SEARCH-CODE-AUDIT.md` §6). The in-code note that closed the full re-sort rests on WAC node counts at
fixed depth (4 reuses: +7.3% nodes), taken before the history tables were rebuilt (gen 7.13) and on a corpus whose node counts
are known to reverse on quiet positions. That verdict is unread for today's engine rather than settled.

Refutation tried: looked for a per-search or per-iteration clear of the cache, or a generation stamp in `MoveEntry`: none.
Cheapest check: the hit share is already counted (`move_gen_cache_hits` / `move_gen_visits`); then fixed-depth nodes on the
quiet bench, not WAC, for `ENABLE_LAZY_RESORT=0`, `LAZY_RESORT_MIN_CUTOFF_IDX=-2` and `RESORT_AFTER_REUSES=1` (all read from
the environment at start-up); games only for an arm that moves nodes by more than a few percent. Size: −5 to +8 Elo, guess,
sign open.

### F3. Losing captures sit among the quiets (IDEA)

`score_move`, capture branch:

```cpp
return see_score < 0 ? see_score + promo_bonus + move_freq_bonus + cap_hist
                     : capture_base_value + see_score + promo_bonus + move_freq_bonus + cap_hist;
```

A knight takes a pawn that a pawn defends: exchange −2,250. With a capture history of +3,000 the move scores +750 and is
sorted ahead of every quiet whose history sum is below 750, which in a node with young histories is most of them; with a
capture history above 12,250 it is ahead of killer 1. With no history it still precedes every quiet with a score under
−2,250 (quiets that have taken a few maluses, and every step onto an attacked square). Stockfish 11 tries such a capture after
the last quiet (`BAD_CAPTURE`), Ethereal 12.50 the same (`STAGE_BAD_NOISY`). Here the list index counts it, so every quiet
behind it is one place later for the reduction and the late-move count.

Refutation tried: gen 7.15 reduces losing captures and the capture slope prunes them, so the capture itself is cheap; that
does not undo the shift of the quiets behind it. A sacrifice that works gains capture history and should come early; that
speaks for keeping the history term and against a blunt "all losing captures last". Runs at the shipped settings: yes.
Cheapest check: count, per node, quiets searched behind at least one losing capture, and how many of those were reduced one
step more because of it. No switch exists (`CAPTURE_KEY` was only sketched for S3-24); the form to try is a fixed offset below
zero (say −20,000 + exchange + capture history), tested once. Size: 0 to 4 Elo, guess.

### F4. The quiet queen promotion (IDEA, small)

`promo_bonus = (promotion − 1) × 5000`, so 20,000 for a queen on an empty square, plus history. Every capture of the top tier
(200,000 and more, equal pawn trades included) and every threat escape is tried first. Stockfish 11 generates queen promotions
with the captures; Ethereal adds the queen's MVV value. State: pawn on the seventh with a free promotion square, a rook of ours
attacked by a bishop: the rook's escapes (50,000) are searched before the promotion on the first visit. After the first cutoff
the cache puts the promotion in front, so only first visits pay. Runs: yes. Check: count nodes where a quiet queen promotion
was the cutoff move and was not at index 0 or 1. Size: 0 to 2 Elo in endings, guess.

## 3. Quiescence (`sv2::qsearch`, `buildNoisyMoveList`)

What it does at the shipped settings:

- **Entry:** repetition and fifty-move return 0; clock; at `q_depth` 10 the static eval (mate if in check with no move).
- **Cache:** probed at every quiescence ply with the root-frame window, written only by `qsearch_entry` at the first ply. So an
  entry always stands for a full ten-ply budget; an inner node can only read a result at least as deep as its own. Sound.
- **In check:** every evasion, full list from the move-list cache in its normal order, no stand-pat, no pruning.
- **Not in check:** stand-pat (fail-hard return at beta), `best` seeded with the stand-pat, then: every promotion to queen or
  knight (rook and bishop skipped), en passant, and captures whose own exchange value is ≥ 0. No quiet checks at any ply.
  Per-capture delta: skipped when eval + 1500 + victim ≤ alpha, promotions and en passant exempt.
- **Order:** the noisy moves in the order of the full list (victim − attacker, or exchange value, plus capture history and
  frequency); on a cache miss a noisy-only list is generated and **not** stored in the cache, so a capture-only list can never
  be served to the main search. Checked because it would be a serious fault; it holds.

Against the references: Stockfish 11 has no ply cap, tries quiet checks at the first ply, uses a futility base of eval + 154
centipawns and drops captures with a negative exchange (`search.cpp` 1445-1489); Ethereal 12.50 drops the whole node by a delta
test and gives the picker a threshold of `max(1, alpha − eval − QSSeeMargin)` (`search.c` 653-659), so it searches only
captures that can reach alpha. Ours is between the two. The one structural difference left is Ethereal's threshold: with the
eval two pawns under alpha we still search an equal trade of knights (exchange 0, victim 3,250 passes the delta test), which
cannot raise alpha by itself. IDEA only; it is a margin item for the tuning pass, not a defect.

Dependence on things it should not depend on: none inside the function. `root_side` sets the sign, the correction table index
and the cache frame, each consistently. The iteration enters only through the caller's old gate (`use_q_precautions`, S2-2,
repaired) and the depth cap is a constant. There is no material guard and none is needed here: the evaluation's own draw and
scale rules are what stand-pat returns.

Known, seen again: the static eval returned at the cap while in check and not mated (inherited rule 14); lazy stand-pat
estimates stored by `qsearch_entry` (S2-9); the cache flag rewritten on a hit (S3-23).

## 4. The root

The code matches `ROOT_SEARCH_MODEL.md` §1 line for line at the shipped settings; the answers asked for:

- **Fail high.** With `ROOT_M0_CUT` 1 the pass ends as soon as move 0 reaches beta. The returned bound is not used for the next
  window: `beta_win = prev_score + hi` with `hi` doubling (500, 1000, 2000, then the full window). If the fail-soft bound is
  already above the next beta, the next pass is known to fail before it starts. Re-centring exists (`ASPIRATION_RECENTER`) and
  was read at fixed depth as no gain (model table, C2 / C3); not played. Each retry runs `reorder_legal_moves` again, so the
  whole root is pre-searched again at D − 1 with the new window (counter `g_r1_asp_fail_presearch`).
- **Fail low.** Same widening from the old score; the front move of the next pass is the largest upper bound (PS-3, known).
- **Can the previous best be searched late?** Not after a completed pass. `descending_sort_wrapper` swaps the largest
  `top_score` of the searched prefix to the front; scout values are fail-soft bounds at or under the alpha of their moment, so
  none can exceed the final best score, and on a tie the earlier index wins in both the sort and the root loop's strict `>`.
  The exception is the all-fail-low pass (PS-3). Sound otherwise.
- **A new best move in the middle of a pass:** scout above alpha, full-window re-search, stored with its real depth, PV
  updated, the iteration cap lifted; alpha rises, which makes the razor break come sooner for the moves behind it.
- **Work thrown away.** (a) The pre-search values of every move the previous main pass reached are discarded by the merge
  (stated in the model; `ENABLE_PRESEARCH_SUBSET` skips them, off). (b) The pre-search of move 0 at D − 1 with an open window
  repeats the previous iteration's main search of the same move at the same depth, differing only in the window centre; how much
  the table returns of it was not counted here. (c) Each aspiration retry repeats the pre-search.
- **Cost at high iterations.** The pre-search depth is D − 1 at every D (`ROOT_PRESEARCH_REDUCTION` 1) for every root move, and
  the razor then stops the main loop at the first move more than 100 (from iteration 8; 300 × 0.75^(D−4) before) below alpha.
  Seen as one system, each late root move gets a null-window search exactly one ply short, at any depth, where the references
  take three to five plies off a late root move at depth 20 and grow that with depth. The rule does not scale with depth, which
  is the same shape as the null move's depth table in `INHERITED-RULES-AUDIT.md` B. The arm that moves it
  (`ROOT_PRESEARCH_REDUCTION=2`) was read in December as 4.5% faster with a tactical loss and was not played (model table, A5).
  Said as an observation, not as a proposal.

Rules at the root that read the iteration number: the razor threshold (above), and the frequency table's quartering at
iterations 13, 18, 23, … (`(depth_limit − 3) % 5 == 0`, `get_engine_move`).

## 5. Known, seen again, with one number added

- **Frequency bonus against the capture tier (S2-28, S3-27).** The bonus per iteration is (D−1)² × (L−i)². With a full-length
  PV the first PV move gets 33k, 44k, 58k, 74k at iterations 14 to 17, and the table is not reduced between 13 and 18, so from
  about iteration 17 (or a single iteration from 22: 21² × 22² = 213k) a quiet PV move carries more than 200,000 and is sorted
  above every winning capture at every node where that side has that from-to move. Below that depth it is only the largest
  quiet term. This is the depth range of long time controls, not of 10+0.1 middlegames.
- Equal trades at 0 inside the tier (S3-24); killers ahead of remaining captures after two cutoff moves (S3-22); the swap form
  of the re-rank (S3-21); under-promotions near the front (S3-20); PS-3; S2-6 (now closed by `ROOT_M0_CUT` 1).

## 6. Looked like a finding, refuted (do not repeat)

- The frequency bonus is credited to one side for the whole PV: no, `side = !side` at the end of the loop body.
- A noisy-only list from quiescence is stored in the move-list cache and later served as a full list: no, `buildNoisyMoveList`
  never stores.
- The keyed sort truncates large scores: no, the key holds the full 32-bit score.
- Killers are cleared for 64 plies but the table is longer: no, `MAX_PLY` is 64. The unguarded `storeKillerMove` above ply 63 is
  `SEARCH-CODE-AUDIT.md` F5.
- The previous best can fall behind a scout value in the merge: no (§4).
- `reorder_legal_moves` tests `score > alpha` for move 0 while `score` still holds its start value, so the pre-search never
  records move 0 in the PV: true and harmless, the root clears the PV table right after the pre-search.
- The quiescence cache serves a shallow result to a deeper need: no, it is written at the first quiescence ply only.
- Capture history can lift a losing capture into the good tier: it would need a capture history near 200,000; the saturating update keeps histories in the tens of thousands (S2-28 gives 16,384; the cap itself was not re-read, §7).

## 7. Not checked

- Any frequency: hit share of the cache, share of hits with an inherited index, how often a losing capture precedes quiets.
- Weiss 2.0 and Berserk 3.2.1 beyond their move stages and capture scores (their quiescence and root were not opened).
- `see_move` and `see` themselves, `opponent_threats`, `promoteMoveToFront`, `hist_update` and the history caps.
- Whether the previous move passed below a null move is the empty move: if so, `counterMoves[0][0]` is one shared "reply to a
  pass" slot, read as a counter-move (and so protected from pruning) at every node after a null move and at ply 0.
- `pre_minimizer` beyond its first hundred lines, `minimizer` at ply 1, `sortSearchDataByScore`, the time-up paths' callers.
- The old `qSearch` in `search_engine.cpp` (`get_q_search_eval` calls it for the pre-search's leaves; whether it hands over to the v2 form was not followed); only the
  v2 form was read line by line.
