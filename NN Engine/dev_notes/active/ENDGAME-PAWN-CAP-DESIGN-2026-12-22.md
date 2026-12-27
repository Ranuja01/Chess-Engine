# The endgame scale by the leader's pawn count (2026-12-22)

**In one line:** in our own finished games, the same claimed lead wins less often the fewer pawns the leader has. Our eval stops scaling at two
pawns; every reference engine goes on to four or more. A cap by pawn count corrects that and is level in games (§6), so it is parked, off by default.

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

## 6. Result (#363, 12-24): the calibration is fixed, the games are level

**4,000 games at 10+0.1 against gen 7.14: -1.3 Elo (95% -8.8 ... +6.2, z -0.34)**, +1113 -1128 =1759. Registered centre +2, band -7 ... +11:
inside. Not a gain, so no judges. Time per bench 1.006 of the default (faster in 2 of 8), depth 13.9 against 14.0 plies. A 200-game batch ran
from 43% to 59%, so nothing read from a part of this match meant much.

**The cap did what it was built for.** Section 2's table on these games, split by the engine that makes the claim (`uprep_check/calib363.py`, 5,354
positions, pawn endings left out). Worth of a claim against the same engine's own average with 5+ pawns, 95% from resampling the 20 files:

| leader's pawns | gen 7.14's claims | the cap's claims | change |
|---|---|---|---|
| 1 | 0.51 (0.44 - 0.61) | 1.11 (0.91 - 1.49) | +0.60 (+0.36 ... +0.98) |
| 2 | 0.67 (0.58 - 0.76) | 0.86 (0.70 - 1.03) | +0.19 (+0.03 ... +0.37) |
| 3 | 0.82 (0.73 - 0.94) | 1.03 (0.87 - 1.25) | +0.21 (+0.03 ... +0.43) |
| 4 | 0.86 (0.73 - 0.99) | 0.98 (0.79 - 1.15) | +0.12 (-0.10 ... +0.37) |

Gen 7.14's column repeats section 2 on fresh games, so the overstated claims are real. The cap's rows are flat within their error.

**Why a truer score did not win games: not known.** Two candidates, neither tested:
1. *It costs search.* The endgame set takes +10.4% nodes at the same depth and fewer drawn positions are seen (§5): scaled-down leads sit closer to
   pruning margins that were tuned on the unscaled ones.
2. *It rarely changes the move.* A scale by the leader's pawns shifts all moves alike, except trades of the leader's own pawns.

**Decision, as registered in §4: closed as a separate item; the form goes into the final retune.** Before that, one partner is worth a cheap
look (§5's last line): the reverse-futility and futility margins multiplied by the same factor when the cap acts. It should bring the endgame set back
to within 3% of the default's nodes without losing solved positions; if it does, cap + margins play together. If it does not, only the retune is left.

## 7. The partner: the pruning margins shrink with the lead (written 12-24, not built)

**Why it should matter.** The cap multiplies a lead by 41-62 of 64, and so every difference between two leads of the same pawn count. The reverse
futility step (570 a ply) and the futility margins stay in full pawns, so in such an ending they ask for up to 1.56 times the difference they
were tuned for: fewer cuts, and the +10% nodes of §5. The same holds for any engine that damps its eval in endings and keeps fixed margins; §6's games
do not show that this is what cost the Elo.

**The switch:** `CAP_MARGIN_PCT` (branch `pawn-ramp`, merged with gen 7.15; 0 = off, 100 = the margin shrinks as the lead does). It acts on the reverse
futility step and both futility tests, with the cap's own pawn count, phase share and pawn-ending exception. The leader is the side that is ahead at
the score where the test would fire. Null move, late-move pruning and the reductions read no margin and stay.

**The screen** (fixed work, about 10 minutes; the endgame set, WAC300, STS300, game100 at depth 10, and the 134 drawn positions at 250,000 nodes):

| arm | knobs | asks |
|---|---|---|
| off | | the production bench, exact |
| cap | the four caps | §5's numbers on gen 7.15 |
| capm | cap + `CAP_MARGIN_PCT=100` | does the endgame set come back to the default's nodes? |
| ctl | no cap, `RFP_MARGIN` and `FUTILITY_MARGIN_SCALE` lowered until the endgame set saves what `capm` saves on `cap` | smaller margins save nodes with any eval: is `capm` more than that? |

Registered (before the build), against off: endgame set nodes `cap` +10% (+6 ... +15), `capm` +2% (-3 ... +6); drawn positions seen `cap` -9 (-14 ... -3), `capm`
-4 (-10 ... +3); WAC300 of `capm` at least 246.

**It plays 4,000 games against production only when** `capm`'s endgame set is within +3% of off's nodes, it sees at least as many drawn positions as `cap`, and
WAC300 is at least 246. Registered for the games: +1 (-9 ... +11). Otherwise the retune is all that is left for the cap. Slot: after the root tests (#365).

### 7a. The screen (#365b, 2026-12-27): the margins help, but not enough. It does not play

| against off | endgame set, nodes | WAC300 | STS300 | game100 | drawn positions seen (off 62 of 134) |
|---|---|---|---|---|---|
| cap | +8.7% ✓ | 251, +1.5% | 158, −1.3% | 60, +7.5% | 59 (−3 ✓) |
| **capm** | **+4.3%** ✓ | 253, −1.8% | 160, −1.9% | 52, +3.3% | **65 (+3 ✓)** |
| margins at 95% | −3.6% | 247, −0.5% | 171, −2.0% | 57, +4.4% | 62 |
| margins at 90% | −5.0% | 247, −2.5% | 164, −3.0% | 56, +1.6% | 65 |
| margins at 85% | −12.0% | 250, −2.3% | 174, −4.9% | 62, −1.4% | 62 |

(✓ = inside the registered range.) The scaled margins do what they were built for: they take back half of the cap's extra nodes and see six more drawn positions than the cap
alone. But the endgame set stays 4.3% above off, over the +3% bar, so by the rule of §7 it plays no games. The controls show that smaller margins save
as much without any cap. **The cap and `CAP_MARGIN_PCT` wait for the final retune, together.** `CAP_MARGIN_PCT` stays on branch `pawn-ramp`.
