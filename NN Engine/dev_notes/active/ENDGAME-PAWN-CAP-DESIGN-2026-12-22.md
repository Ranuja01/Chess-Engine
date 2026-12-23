# The endgame scale by the leader's pawn count (2026-12-22)

**In one line:** in our own finished games, the same claimed lead wins less often the fewer pawns the leader has. Our eval stops scaling at two
pawns; every reference engine goes on to four or more. A cap by pawn count is written, off by default, and waits for games.

## 1. Where it comes from

A search for a missing repetition rule (`SEARCH-DEFECT-REGISTER-2026-11-18.md` 6e) needed positions we wrongly call won. Half of the 134 were
drawn by quiet or mixed play, and 30 of those are not cured by eight times more search. Those positions were picked because we failed to win them, so any discount would look
good on them. The question was asked again on all endings.

## 2. The evidence

`E:\chess_data\uprep_check\calib.py` and `fit.py`: self-play of #358-#361, up to 160 games a file, 13,606 positions; per game and claim band the
first ending (at most 9 points of pieces a side) with a claim of +0.7 to +4.0.

The claiming side's score by its pawns, same claim across each row (± is 95%):

| claim | 0-1 | 2 | 3 | 4 | 5+ |
|---|---|---|---|---|---|
| +0.7 ... +1.2 | 56% ± 2 | 59% ± 2 | 64% ± 2 | 67% ± 2 | 68% ± 2 |
| +1.2 ... +1.8 | 65% ± 3 | 72% ± 3 | 75% ± 2 | 77% ± 2 | 81% ± 1 |
| +1.8 ... +2.6 | 84% ± 3 | 83% ± 2 | 87% ± 2 | 90% ± 1 | 92% ± 1 |
| +2.6 ... +4.0 | 94% ± 2 | 93% ± 1 | 96% ± 1 | 97% ± 1 | 97% ± 1 |

What a claim is worth against the average of 5+ pawns (one slope per pawn count; ranges from resampling files; pawn endings left out):

| leader's pawns | worth | 95% | scale we use | scale the games ask for (use x worth) | SF11 |
|---|---|---|---|---|---|
| 1 | 0.67 | 0.61 - 0.74 | 0.95 | 0.64 | 0.67 |
| 2 | 0.74 | 0.69 - 0.78 | 1.00 | 0.74 | 0.78 |
| 3 | 0.86 | 0.81 - 0.90 | 1.00 | 0.86 | 0.89 |
| 4 | 0.96 | 0.92 - 0.99 | 1.00 | 0.96 | 1.00 |

By type of ending: one minor each is the worst (0.38 / 0.56 / 0.73 / 0.84 for 1-4 pawns, and it carries a +16 confidence cell on top today);
rooks 0.77 / 0.87 / 0.82 / 0.91; rooks and minors 0.63 / 0.76 / 0.95 / 1.06; queens 0.68 / 0.52 / 0.72 / 0.60 (few). Pawn endings: 77 positions,
too few to say, and they have their own cell.

**Limits.** The claims are search scores from both sides of one family of engines, so this is calibration, not Elo. No pawn count of the other side,
no split by wing. The October re-fit of this scale on depth-10 scores kept the present values; it could only move a straight line (base and slope).
Two earlier scale changes gained static accuracy and no Elo (the class caps, the damp-only threshold).

## 3. The change

`POT_V2_WIN_CAP_P1 ... _P4` (branch `pawn-ramp`, worktree `E:\chess_data\wt_ramp`; syntax-checked, not built): f = min(f, 64 + knob) by the leader's
pawns, through the existing class caps, which act last (`POT_V2_CAP_LAST 1`), so the one-minor cell cannot lift it again. Pawn endings are left
out; five pawns and more, and a leader without pawns, stay as they are.

**The arm: `POT_V2_WIN_CAP_P1=-23,POT_V2_WIN_CAP_P2=-16,POT_V2_WIN_CAP_P3=-8,POT_V2_WIN_CAP_P4=-2`** (41, 48, 56, 62 of 64).

A first look with existing knobs in SF11's shape (`POT_V2_WIN_BASE=-28,POT_V2_WIN_SP=7`; it also zeroes pure opposite-bishop endings, so it is not
the arm): bench 251 / 20,655,578, STS300 167 against 166, endgame set nodes +17%, and 69 of the 134 drawn positions seen against 67. **It does not cure
those positions**; the case rests on section 2.

## 4. Registered before the first build

| | expected | bar |
|---|---|---|
| all knobs 0 | the production bench | exact |
| colour mirror (`_eval_symmetry.py`) | 0 failures | 0 |
| WAC300 solved | 250 | 246 |
| nodes, WAC300 / STS300 | -1% (-4 ... +3%) | none |
| endgame set nodes | +8% (0 ... +20%) | none |
| time per node | level | +1% |
| 4,000 games at 10+0.1 | +4 (-5 ... +13) | the ship rule |
| after the games: section 2's table on them | the rows flatten | none; it tells whether the cap did what it was built for |

A null in the games ends it as a separate item; the values then go into the final retune as a form, not a constant.

## 5. First build (12-22) and the games

Off is exact (250 / 20,978,963). The arm: WAC300 **246** / 21,153,711 (on the bar), nodes WAC +0.8%, STS300 +1.8%, game100 +3.5%, endgame set
+10.4%; solved STS300 171 against 166, game100 60 against 56 (both within noise). Still open: time per node (read by the queue) and the colour
mirror (it needs the Python module, so it is a condition before any ship, not before the games).

**Against it:** of the 134 drawn positions the arm sees **58 as drawn, the default 67** (2 gained, 11 lost at 250,000 nodes). Not a bar, and not
expected. The likely reason, untested: a scaled-down lead sits closer to the pruning margins, less is pruned, and seeing a draw takes depth. So the
centre registered for the games is +2, not +4.

**Queue #363** (`selfplay/_queue_363.sh`, log `E:\chess_data\q363.log`): 4,000 games at 10+0.1 against gen 7.14, seeds 363001+, behind #362;
judges on a gain. If the games are level, the pruning margins under a scaled lead are the first thing to look at, before the idea is dropped.
