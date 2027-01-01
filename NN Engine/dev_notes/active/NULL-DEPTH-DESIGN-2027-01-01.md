# How deep the null search goes, and where a null move is allowed (2027-01-01)

Two inherited rules of the null move, found by reading (`audits-2026-12-31/INHERITED-RULES-AUDIT.md` B, `SCALING-AUDIT.md` 2, `ENDINGS-READING.md` 2) and checked
in the code the same day. Both are older than the rebuilt search. Nothing is built or played yet.

## 1. The depth
`search_v2.cpp`, null block: target = `depth_reduction(depth_limit) - 2`, one less from 10 on. The table `DEPTH_REDUCTION` (`search_engine.h`, in the tree since
mid-2025) ends: `new_depths[i] = 12` for every `i >= 14`. So the target is ply 9 at every iteration from 14 on.

| iteration | 10 to 14 | 16 | 18 | 20 | 24 |
|---|---|---|---|---|---|
| plies the null search loses | 5 | 7 | 9 | 11 | 15 |

A null move tried at ply 8 or deeper is then a quiescence search, whatever depth is left. Stockfish 11, Ethereal 12.50, Weiss 2.0 and Berserk 3.2.1 lose 3 to 8 plies plus up
to 3 by the evaluation, and try it only when the evaluation is at beta or above.

**What speaks for it mattering:** mean depth is 14.1 at 10+0.1 and 17.7 at 60+0.6, and the lead over Berserk (+50 at 10+0.1) is gone at 60+0.6. From the fast to the slow
clock Berserk's games lost by a one-move error fall from 17 to 11 in 100, ours stay at 10 and 9 (`MIDDLEGAME-LOSSES-READING.md`).
**What speaks against it:** iterations 15 and 16 are already in the games that tuned everything; the longer legs at 40+0.4 gained with this form in place; the cheap null move
is a real source of our depth, so a deeper one costs plies. The link to the Berserk result is a guess until measured.
**A second reader's objections** (`audits-2026-12-31/SKEPTIC-2027-01-01.md` section 1), accepted: the losses that grow at the slow clock are the slow ones (10 to 15 in 100), not
the one-move errors; about two thirds of the fall is games we no longer win because Berserk errs less, for which no fault of ours is needed; our lead on the test sets shrinks already
between 25,000 and 249,000 nodes, where our form is still the usual one. So: about one chance in six that this is the main cause of the fall, a little over one in three that
the switch gains at 60+0.6. Worth a count and perhaps games; not a premise to plan on.

**Switch** (branch `null-depth`, 561d2e8, off by default): `NULL_DEEP=1` never more than 5 plies; `=2` 5 plies and one more for every 3 plies of remaining depth above 12.
Both equal today's search where `depth_limit` is 14 or less (it counts the extensions of the path).

## 2. Where a null move is allowed
`isUnsafeForNullMovePruning` (`search_engine.cpp`), shipped `NULL_NPM_GUARD 2`: refused with fewer than seven men besides the king and no queen, pawns counted; fewer than four with a
queen. Counted over 250 rating games against Stockfish 1.5.1, positions our engine searched (not nodes inside the tree):

| phase (minor 1, rook 2, queen 4) | 17-24 | 9-16 | 5-8 | 3-4 | 1-2 |
|---|---|---|---|---|---|
| refused now | 0% | 10% | 71% | 96% | 92% |
| refused under `NULL_NPM_GUARD=3` (less than a rook) | 0% | 0% | 0.3% | 13% | 99% |

The forecast before the count was under 10% at phase 9 and more and over 80% at phase 3 to 4: met. Seven reference engines allow it with one piece. The switch (`=3`) was built in
October and never played. Its looser sister (`=1`, any piece) read -1.4 +- 17.9 in October on the old search from ordinary openings, and -0.014 +- 0.012 in a move test on endings:
no gain shown, slightly against. The two rules belong together: endings have the deepest iterations, so a null move allowed there with today's target is mostly "pass, then quiescence".

## 3. Screens (queue #374, no games)
At the top of `selfplay/_queue_374.sh`, with forecasts and rules, written before any run: the deep null cuts searched again with 5 plies less, and where that no
longer cuts, the node in full without a null move (only if that fails low was the cut wrong; the first version counted mere changes as wrong); nodes to a depth;
WAC and STS at 1M and 2.2M nodes a move (the slow clock's budget) for both forms, the endings rule, both together, and Berserk; five positions from lost games.

## 4. Then, games
Short games cannot answer this: at 10+0.1 only the iterations from 15 up differ. So: self-play at a slow clock for the depth, from light-ending starts and then ordinary openings for
the endings rule, a 10+0.1 leg against harm, and the judges. Decided after the screens, with the forecast written first.

In the same family, one switch and the same kind of match: the continuation table is halved every 16 x `DECAY_INTERVAL` nodes of one search (2.0 to 3.2 million), almost never at
10+0.1 and repeatedly at slow clocks (`ENABLE_HISTORY_DECAY=0`; no reference engine does it).
