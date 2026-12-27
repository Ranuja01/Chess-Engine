# Losing captures: reduce the deep ones, search more of the shallow ones (2026-12-19)

Status: **`pkg` meets the ship rule (12-23, §7: +14.7 in self-play, judges +1.57 pp) and plays #362; `red` alone read +11.4, its judges were not played. The owner said yes
(12-23) to installing whichever form does better, unless #362's longer games contradict it: gen 7.15, prepared in §8.** Written, built and counted 12-21 (branch `capt-losing`, 29dc101), off by default. The careful
reduction (part B) is approved by the owner, to run after the singular
package. Part A came out of the research; the owner agreed on 12-19 to check it out as B's partner. Found while drawing the search map (`current/SEARCH-MAP.html`):
from 4 plies left a losing capture gets the same depth as the best move, because `lmr_eligible` in `sv2::score_move` excludes
every capture.

## 1. What we do with a losing capture today

| plies left | what happens | knob |
|---|---|---|
| 1-3 | skipped if the exchange loses more than 1 pawn, ~~unless it gives check~~ (12-21: checks too, see below) | `SEE_PRUNE_CAPTURES`, `SEE_PRUNE_CAPTURE_MARGIN 1000`, `SEE_PRUNE_MAX_DEPTH 3` |
| 4 and up | searched at full depth, however much it loses | none |

- The margin and the depth limit were tuned on 08-18, on the old search, by fixed-time depth and the suites. The limit of 3 was
  a peak there, the margin was flat.
- ⚠️ That note calls the margin "structurally unable to prune a real sacrifice". The reverse is true: a real sacrifice loses
  more than a pawn, so it is exactly what the rule skips, unless it gives check.
- **Checking captures are not exempt** (corrected 12-21). The skip spares only a check that was *extended*, and a check that loses
  the exchange isn't extended (`SEE_EXTEND_MARGIN`). So Bxh7+ and Nxf7+ are skipped at 1-3 plies left when they lose material.
  This was already on record as S2-15 in the defect register: Stockfish skips them too, only our comments were wrong.
- **The skip itself has read close to neutral** each time: off, it moved the ladder by +5 / −1 / −3 WAC on 10% more nodes
  (12-03, `seep0`), and reading the move's own exchange value in place of the square's (`SEE_PER_MOVE` bit 4) gave −0.7 Elo
  (95% −14.2 … +12.8) over 2,010 games. So part A is probably small, whatever the other engines' numbers say.
- **No trial of reducing captures exists** in `dev_notes` (searched by name and by description, 12-19). The old
  `ENABLE_LMR_CAPCHAIN` is something else: it protects quiet moves after captures.

## 2. What other engines do

Read in source on 12-19: Stockfish 11 and 19 and Reckless and Triumviratus on disk; Ethereal, Berserk and Weiss from their
GitHub master / main branches.

| engine | how a capture is reduced | what it skips by exchange value |
|---|---|---|
| Stockfish 11 (hand-written eval) | only at a cut node, when late, when eval + victim is still below alpha, or when the TT hit rate is low; one ply more when late with under 8 left | loses more than 194 × depth, at any depth |
| Stockfish 19 | same formula as quiets; less for a bigger victim and a good capture history | 177 × depth + a history part, at any depth |
| Reckless | same formula, smaller constant (1687 against 2432, in 1/1024 ply), capture history | 7 × depth² + 36 × depth + a history part |
| Triumviratus | same formula with its own capture history; a separate capture offset (`LmrCaptOfs`) was tried and removed as negative | not read |
| Ethereal | 3 plies less capture history; one less if the move gives check | 20 × depth² + a history part, up to depth 10 |
| Berserk | own table; less if it gives check; **never a capture at a PV node** | linear in depth, no limit |
| Weiss | own, smaller table; starts one move later than for quiets | 73 × depth, while the reduced depth is under 7 |

**What they agree on**
1. All seven reduce captures. We are the exception.
2. None of them singles out losing captures **in the reduction**. The move number and the capture history do that work, since
   losing captures are ordered late. Ours are too: their score is the (negative) exchange value plus history.
3. Every skip limit we read **grows with depth**. Ours is flat and stops at 3.
4. Three (Ethereal, Berserk, Triumviratus) reduce a checking move less.

**How much it is worth, by their own comments:** Ethereal gives its capture reduction about **3 Elo**, against about 249 for
the quiet one and about 42 for its exchange skipping. Stockfish 11 gives its exchange skip of captures and checks about 25.
Those are their engines at the time they measured, not ours. They say where the larger half probably is: **the skip rule, not
the reduction.**

**The growing limit, on two typical sacrifices** (each engine's own piece values, history at zero):

| | ours | Stockfish 11 | Stockfish 19 |
|---|---|---|---|
| rook for a knight | skipped at 1-3 plies left | skipped at 1-2 | skipped at 1-2 |
| knight for a pawn (6.Nxf7 in the Alien Gambit) | skipped at 1-3 | skipped at 1-3 | skipped at 1-3 |
| rook for a pawn | skipped at 1-3 | skipped at 1-5 | skipped at 1-6 |

So with 3 plies left we drop exchange sacrifices that both Stockfish versions still look at, and from 4 plies we spend full
depth on hopeless captures that they skip.

Triumviratus also holds an idea of its own, off by default: a side that is behind gets its checks and losing captures reduced
**less**, since a sacrifice is the counterplay a defender has to find.

## 3. Design

Every knob defaults to 0 and leaves production byte-identical.

**B. The careful reduction (approved).** `CAPT_LOSING_LMR 1`: a capture is searched one ply shallower when all of these hold:
- its own exchange value is negative (`see_move`, already computed for ordering), so wins and even trades keep full depth;
- it gives no check and the node is not in check;
- it isn't the first move, and the window is null (Berserk's rule: no capture is reduced at a PV node);
- at least 4 plies are left;
- its capture history is below a bar: a capture that has been working elsewhere is not reduced.

A reduced capture that beats alpha is searched again at full depth, by the rule quiets already use.

**A. The growing skip limit (owner 12-19: check it out, as B's partner).** `SEE_PRUNE_CAPTURE_SLOPE`: the margin becomes slope × plies left in place of the flat
1000, and the depth limit rises with it. ~~At a slope near 850 (Stockfish 19's ratio to its own pawn)~~ **At 700** (12-21) the skips
land where Stockfish's do in the table above: a rook for a knight at 1-2 plies left, a knight for a pawn at 1-3, a rook for a
pawn at 1-5. 850 matched the ratio to a pawn, but our knight is worth 3.25 pawns against Stockfish 19's 3.75, so it would let
through sacrifices that Stockfish skips.

**A and B are a pair** by the rule we use for singular: one question ("does this capture win the exchange?") with a half that
spends nodes (small sacrifices near the leaves) and a half that saves them (big losers with depth left). Test the package
first, then leave parts out only if it wins.

## 4. Steps, after the singular package

1. **Count** (fixed depth, a counting build): losing captures searched with 4+ plies left, the nodes below them, and how often
   one beats alpha. If they hold under 2% of the nodes, B can save almost nothing: stop B and keep A.
2. **Check the bet:** re-search a sample of the reduced captures at full depth, and count those that would have beaten alpha.
   The bar is our reduced quiet moves, where 0.1-0.6% beat alpha (#353). Well above that, B stops before any games.
3. **Screen** A, B and A + B: bench nodes, pinned time, the equal-work ladder. The tactical suite matters most here, because
   reducing losing checks cost 8-10 of 300 solved.
4. **Games** for the package: 4,000 at 10+0.1 against production, then the usual path.

**Registered now, before any code:** B alone saves 1 … 4% of nodes; A alone moves nodes by −2 … +2%; solved −5 … +2 for B and
−1 … +4 for A; games for the package centre +4, band −6 … +14.

## 5. As written (2026-12-21), and what the count is expected to say

**Switches** (search v2 only, all off by default):

| knob | value to test | meaning |
|---|---|---|
| `CAPT_LOSING_LMR` | 1 | plies a losing capture is searched shallower at first |
| `CAPT_LMR_MIN_RD` | 4 | plies left from which it applies |
| `CAPT_LMR_HIST_BAR` | 0 | reduced only if its capture history is at or below this: a capture that has been cutting elsewhere keeps its depth |
| `SEE_PRUNE_CAPTURE_SLOPE` | 700 | the loss allowed per ply left, in place of the flat 1000 and the limit of 3 plies |

- Both parts read one helper, `capture_loss`: the move's own exchange value, 0 when it does not lose. A pawn never counts as
  losing. That matters for en passant, whose victim is not on the target square: read plainly it looks like a pawn lost for
  nothing, and any slope under 1000 would have skipped it at 1 ply left.
- A reduced capture that beats alpha is searched again at full depth by the re-search rule quiet moves use (`FIX_RESEARCH`).

**The count** (`E:\chess_data\capt_check\count.sh`, about 10 minutes, fixed depth): the bench (WAC), STS300, 100 positions from 100 of
#360's games, and eg60. It counts losing captures and the nodes below them by plies left and size of the loss, tests the reduction on
one in four reduced captures by searching them again at full depth, and reads the trees of B, A at 700 and 850, and A + B.

**Registered before it runs:**

| | expected | range |
|---|---|---|
| nodes below losing captures with 4+ plies left, null window | 5% | 2 … 12% |
| of those captures, how many beat alpha | 1.5% | 0.5 … 4% |
| slope 700: nodes below what it would newly skip | 1% | 0.3 … 3% |
| of those, how many beat alpha | 1% | 0.2 … 3% |
| B: reduced captures that failed low and would have beaten alpha at full depth | 0.3% | 0.1 … 1% |
| nodes: B alone / A alone | −2% / 0% | −1 … −4% / −2 … +2% (as in §4) |

**Rules:** under 2% of nodes on both game100 and STS300 stops B. A bet above 1% on either stops B in this form (the reduced quiets
read 0.1-0.6%); with the history bar clearly better than without it, the bar moves before B is dropped. A's slope is 700 unless its new
skips beat alpha above 1%.

## 6. The counts, and what goes to games (2026-12-21)

Every build plays gen 7.14 with the switches off (250 / 20,978,963; `ENABLE_SINGULAR=0` 254 / 20,379,868). Logs: `E:\chess_data\capt_check\run.log`
(first count) and `run2.log` (second look).

**Against §5's predictions:**

| | expected (range) | WAC300 | STS300 | game100 | eg60 |
|---|---|---|---|---|---|
| nodes below losing captures, 4+ plies left | 5% (2 … 12) | 13.3% | 17.3% | 12.5% | 4.9% |
| of them, beat alpha | 1.5% (0.5 … 4) | 0.55% | 0.48% | 0.47% | 0.44% |
| slope 700: nodes below its new skips | 1% (0.3 … 3) | 11.4% | 10.0% | 7.1% | 3.1% |
| of them, beat alpha | 1% (0.2 … 3) | 0.71% | 0.30% | 0.46% | 0.37% |
| B's bet, one ply, history bar 0 | 0.3% (0.1 … 1) | 0.02% | 0.02% | 0.00% | 0.00% |
| B's bet, one ply, no history bar | none registered | 0.09% | 0.08% | 0.08% | 0.12% |

- **Losing captures hold two to three times the nodes I expected**, and they almost never matter. No stop rule fired.
- **The history bar of 0 was too strict.** It keeps more than half of the losing captures at full depth (53% on WAC, 67% on STS300
  and on game100), and without it the bet is still at the bottom of what reduced quiets show (0.1-0.6%).
- **Two plies are as safe:** without the bar, 0.17% of the reduced captures would have beaten alpha (122 of 73,570 on STS300, 61 of
  35,470 on WAC).
- Captures that lose up to a pawn beat alpha far more often (2.2-3.1%) than bigger losers (mostly 0.1-0.4%; a rook for a minor
  0.9-1.9%). A bar on the size of the loss is the next form to try if the reduction wins.

**The arms' trees, nodes / solved against the default** (depth 10):

| arm | WAC300 | STS300 | game100 |
|---|---|---|---|
| B, 1 ply, bar 0 | −0.9% / +6 | −0.7% / +5 | +2.0% / +4 |
| B, 1 ply, no bar | −3.7% / +1 | −5.5% / +3 | −6.5% / +3 |
| B, 2 plies, bar 0 | −2.7% / +5 | +1.1% / +8 | −2.8% / +5 |
| **B, 2 plies, no bar (`red`)** | −10.4% / +7 | −7.9% / −2 | −5.3% / 0 |
| A 700 | −7.9% / −11 | −7.7% / +1 | −5.9% / −2 |
| A 850 | −2.4% / −6 | −5.7% / −10 | −3.2% / +4 |
| A 700 + B (1 ply, bar 0) | −6.0% / −16 | −10.1% / −6 | −6.7% / −2 |
| A 700, guard 1: spare checks | −5.0% / +2 | −6.8% / +9 | −6.6% / −4 |
| A 700, guard 2: spare full-window nodes | −8.2% / −11 | −7.2% / +2 | −3.9% / −3 |
| A 700, guard 4: never under one pawn | −7.6% / −10 | −8.9% / +6 | −5.6% / −2 |
| A 700, all three guards | −4.8% / +1 | −5.7% / −1 | −3.1% / +2 |
| A 700, all guards + B 2 plies, no bar | −9.5% / +2 | −12.7% / +4 | −6.8% / +1 |

- **Slope 700 lost its WAC solves by skipping checks.** From 4 plies left nothing is skipped today; the slope starts skipping
  checking captures there. Sparing them (`SEE_PRUNE_CAPTURE_GUARD` 1) turns −11 into +2; the other two guards change nothing.

**To games, queue #361, both against gen 7.14 at 10+0.1:**
1. `pkg` = slope 700 with guard 1, plus the 2-ply reduction without the bar (centre +5, band −6 … +15);
2. `red` = the reduction alone (centre +4, band −6 … +13).

⚠️ The second set of variants was chosen after seeing the first count, and solved counts move by several from noise alone. These tables
say what is safe enough to play, not what is stronger. `pkg` in exactly this form gets its first fixed-depth read in #361's gates.

## 7. The games (queue #361, 2026-12-22)

**Before the games** (PGO build, all within the registered ranges): `pkg` 253 / 18,832,674 and `red` 257 / 18,792,845 on the default
bench (gen 7.14: 250 / 20,978,963). Time for the same bench against the switches-off build: `pkg` 0.895, `red` 0.894. So nearly all of
the saving is the reduction's, and the two legs may read much alike.

**Leg A, `pkg` against gen 7.14, 10+0.1, 4,000 games: +1185 -1016 =1799, 52.1%, Elo +14.7 (95% +7.1 ... +22.3), z 3.79.**
Registered: centre +5, band -6 ... +15, so it lands at the top of the band. Same speed (1.535M against 1.538M nodes a second), a little
deeper (14.1 against 13.9 plies on average). It passes the self-play part of the ship rule. The outside judges (three seeds each of
SF18 and SF1.1) decide the rest: a3 read +11.2 in self-play and then failed there.

**Its outside judges: passed.** 250 games per seed and side at fixed nodes, control = gen 7.14 on the same binary, 0 warnings.

| judge | `pkg` | gen 7.14 | difference | z | by seed |
|---|---|---|---|---|---|
| SF18 (750 / 750 games) | 78.1% | 77.5% | +0.60 pp +- 3.70 | +0.32 | +0.6 / +1.2 / 0.0 |
| SF1.1 (750 / 750) | 66.3% | 63.8% | +2.53 pp +- 4.22 | +1.18 | +6.2 / +1.6 / -0.2 |
| **pooled** (1,500 / 1,500) | **72.2%** | **70.7%** | **+1.57 pp +- 2.84** | **+1.08** | |

So `pkg` meets the ship rule: self-play lower bound above 0, pooled z above -1, SF18 above -1 sigma, SF1.1 not negative. The judges show
no harm; by themselves they do not prove a gain (their interval includes 0), and SF1.1's lead comes mostly from its first seed. It is
**not installed**: leg B (`red` alone) and #362 come first, and the ship is the owner's decision.

**Leg B, `red` against gen 7.14, 10+0.1, 4,000 games: +1179 -1047 =1774, 51.6%, Elo +11.4 (95% +3.5 ... +19.3), z 2.83.**
Registered: centre +4, band -6 ... +13, so it lands inside the band. Speed level (1.578M against 1.579M nodes a second), 14.1 against 14.0
plies. Also a gain, so most of the package's worth is the reduction's, as the time for the bench said. The two forms differ by 3.3 Elo with an
error of about +-11: the games do not separate them. The package plays on because the rule written before the games picks the higher score.

**The judges for `red` were not played** (stopped 2026-12-23 13:11, 77 seconds into the first leg). `pkg` has passed its judges and has the higher
self-play score, so #362's rule picks `pkg` whatever they say; they would have cost about 6 hours. `red` has therefore no outside read, and
must not be proposed without one. Trigger to play them: #362 contradicts `pkg`. Relaunching `_queue_361.sh` resumes exactly there.

**Next, queue #362:** the form that gains in self-play and passes its judges plays 1,000 games at 40+0.4 against gen 7.14 (the higher
self-play score if both do; nothing plays if neither does), as gen 7.14's package did. Registered: centre +10, band -7 ... +27. It
confirms, it does not decide alone.

**#362 (2026-12-24 03:28): `pkg`, 1,001 games at 40+0.4, +270 -242 =489, 51.4%, Elo +9.4 (95% -5.1 ... +23.9), z 1.27.** On its registered
centre. Depth 17.0 against 16.8, speed level (-0.5%), 0 warnings. It agrees with the short games and met the install conditions.

## 8. Gen 7.15 prepared, and the first half of its profile (2026-12-23)

**The install** is `selfplay/_queue_362_ship.sh` (log `q362s.log`). It runs by itself after #362 and holds #363 back until it is done. It
installs the form #362 played when all 1,000 games are in, their 95% upper bound is not below 0 and their point estimate is not below -5;
otherwise gen 7.14 stays and the result goes back to the owner. Both forms are ready: branches `gen715-red` (the reduction alone) and
`gen715-pkg` (the same, plus the skip limit), each frozen in `q362s/src_<form>`. The switches-off code is merged into NN-ENgine.

**One defect found and fixed before it could matter.** The five switches were read before the preset runs, so once the preset set them, the
environment could no longer turn them off: with both off, the new build still gave the new bench. They are now read after the preset, like
the singular switches. Both builds then gave every bench asked of them: 257 / 18,792,845 (`red`), 253 / 18,832,674 (`pkg`), and with
`CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0` gen 7.14 exactly (250 / 20,978,963).

**Mechanism, cold tables** (default bench, one probe build, the three arms by knobs). Losing captures here are those at null-window nodes that
give no check, after the first move:

| | gen 7.14 | `red` | `pkg` |
|---|---|---|---|
| bench nodes | 20,978,963 | 18,792,845 | 18,832,674 |
| losing captures searched | 211,361 | 190,828 | 117,673 |
| nodes under them (share of the bench) | 2,745,986 (13.1%) | 1,046,521 (5.6%) | 738,879 (3.9%) |
| searched shallower first | - | 143,942 | 81,062 |
| of those, searched again at full depth | - | 591 (0.4%) | 394 (0.5%) |
| first move cuts, share of cut nodes | 90.2% | 90.1% | 89.7% |
| first move is best at exact nodes with 6+ plies left | 74.6% | 76.2% | 77.6% |
| late quiets reduced | 2,454,550 | 2,167,875 | 2,197,693 |
| reduced late quiets that raise alpha, improving / not | 0.8 / 0.1% | 0.7 / 0.1% | 0.7 / 0.1% |

So the saving comes from where the count said it was (12-17% of the nodes under captures that almost never work), and the rest of the
search is left as it was: the same moves cut, the late quiets behave the same. The reduction is close to free of mistakes by its own
measure, one re-search in 200-250. `pkg` searches 38% fewer of those captures than `red` and spends what that saves elsewhere: its
total is level with `red`'s.

**Installed 2026-12-24 03:49 as gen 7.15 (`pkg`).** Every gate passed; time for the bench 0.923 of gen 7.14's (registered 0.88 ... 0.92, just
missed), nps 0.968. **The warm half** (100 games at 250,000 nodes a move, gen 7.15 against gen 7.14): the first move cuts 87.5 / 87.7%, late quiets
reduced per node 1.06 / 1.07 and raising alpha as often, history's spread unchanged. The better first move at deep exact nodes above (77.6 against
74.6%) is a cold-table effect: in games it reads 72.8 / 73.4%. Full table: OPTIMIZATION_LOG 12-24.

## 9. Does it newly miss sacrifices? (2026-12-23)

**First answer, from the ladder runs of #361** (WAC, 300 positions, the same position before and after; summed over 25k / 100k / 249k nodes,
so one position can count three times). Classed by the right move:

| right move | positions | `red` newly wrong / newly right | `pkg` newly wrong / newly right |
|---|---|---|---|
| a capture that loses the exchange | 94 | 4 / 7 | 4 / 8 |
| a quiet move that leaves a piece to be taken | 123 | 3 / 3 | 8 / 5 |
| no sacrifice | 83 | 5 / 8 | 6 / 10 |

At 249k nodes `pkg` newly misses four sacrifices (WAC.116, .174, .194, .226) and newly finds four. `red` shares only WAC.116. a3, a change
that has nothing to do with captures, flips about as many (3 / 11 and 6 / 4 on the two sacrifice classes). So nothing stands out, but the
set is too small to see less than a few percent, and in it the sacrifice is the first move, on which neither rule acts. WAC can only show
harm further down the line.

~~The root and ply 1 still run the older code (`PLY1_V2 0`), so the skip and the reduction start at ply 2.~~ **Wrong, corrected
from the code:** ply 1 has its own node body in `minimizer`, but scores its moves with `sv2::score_move`, where both rules live. Only
the root's own moves are exempt. So the rules also act on the opponent's immediate replies, the closest place to the root a miss can happen.

**The sharper test** is `selfplay/_queue_362_sac.sh` (about 15 minutes, by itself after the install stage, before #363), on Lichess puzzles,
with the sacrifice at ply 1 (`near`: does the engine avoid the move that allows it at once?), ply 2 (`deep`: does it play the move that
prepares it?) and ply 3 (`see`). Sacrifices the rules leave alone (quiet ones, checks) are the control. Predictions and the rule are in
its header, written before the run. The first version had a ply-1 group; it was dropped on the wrong claim above and put back with 1,200
positions.

**The result (2026-12-23, `q362c.log`, parts in `E:\chess_data\sac_ab\`).** Run before the install stage, not after it, because a trial of 86
positions read 9 newly wrong against 1 newly right. 250,000 nodes a position; gen 7.14 is the base; `null` (5% more nodes) flips at most 0.3%.

| the sacrifice loses the exchange (the rules act) | positions | base right | `red` newly wrong / right, net | `pkg` newly wrong / right, net |
|---|---|---|---|---|
| `near`: allowed at once (ply 1) | 1,200 | 89.9% | 31 / 39, +0.7 pp (z +1.0) | 40 / 33, -0.6 pp (z -0.8) |
| `deep`: our own, prepared by the move (ply 2) | 1,200 | 82.3% | 84 / 35, **-4.1 pp (z -4.5)** | 133 / 43, **-7.5 pp (z -6.8)** |
| `see`: allowed two moves later (ply 3) | 1,165 | 90.3% | 44 / 42, -0.2 pp (z -0.2) | 73 / 41, **-2.7 pp (z -3.0)** |
| `play`: the move itself (the rules exempt it) | 400 | 79.2% | 8 / 19, +2.8 pp (z +2.1) | 9 / 13, +1.0 pp (z +0.9) |

- The controls (`spared`: quiet sacrifices and checks, 1,171 positions) move by -1.5 ... +1.3 pp, none past z 1.4. The loss is where the rules act.
- The skip half by itself (`pkg` against `red`, the same positions): near -1.2 pp (z -1.8), deep -3.4 (z -3.4), see -2.6 (z -3.1).
- At 1,000,000 nodes `pkg` is right again on 77% of its new `deep` misses, 68% of `near`, 67% of `see`; `red` on 87 / 68 / 70%. Mostly late, not
  blind. The base itself is right on 95% of `pkg`'s there.
- Against the predictions: `near` inside its bands for both. `deep` outside for both (11.1% and 7.0% newly wrong; bands to 6% and 5%), `see` outside for
  `pkg` (6.3%; band to 5%). "null flips about as many as the arms" was wrong: it flips almost nothing, so read the net, not the flips.
- **The rule fires, on `see`:** `pkg` loses more than 1.5 pp net at z < -2 and `red` does not. On `deep` both lose, `pkg` more. So **the skip half goes back
  to the owner as a candidate to leave out** (`SEE_PRUNE_CAPTURE_SLOPE=0` on gen 7.15 = `red`).

**What it does not say.** Every position here was picked because a sacrifice wins; in ordinary games both forms gain (+14.7 `pkg`, +11.4 `red`). The 3.3 Elo
between them is not resolved (95% about +-11), so the games neither ask for the skip nor speak against it. Resolving 3 Elo takes about
20,000 games. ~~A narrower skip (a steeper slope, or none at the first plies) is the form to try if the skip is worth keeping; not built.~~
§10: the misses point at a different narrowing.

## 10. Narrower forms: what the misses have in common, and five forms to try (2026-12-24)

The owner agreed to test the two forms further and to look for one that improves on both. The saved results of §9 were joined with the
sacrificing move itself: what it loses by the engine's own values, and how far from the enemy king it lands. Net change against gen 7.14
on `near` + `deep` + `see`, `losing`:

| the sacrifice | positions | `red` | `pkg` | `pkg` against `red` |
|---|---|---|---|---|
| loses up to a pawn | 145 | +3.4 pp (z +1.5) | 0.0 | -3.4 (z -1.5) |
| a rook for a minor (up to 2.0) | 1,459 | -1.3 (z -1.7) | -2.1 (z -2.6) | -0.8 (z -1.1) |
| a minor for a pawn (up to 3.0) | 859 | -0.7 (z -0.6) | -0.6 (z -0.5) | +0.1 (z +0.1) |
| a rook for a pawn (up to 4.5) | 522 | -1.9 (z -1.6) | -4.2 (z -3.3) | -2.3 (z -1.9) |
| **more: the queen** | 580 | -2.2 (z -3.0) | **-12.4 (z -7.8)** | **-10.2 (z -6.6)** |
| lands within 2 squares of the enemy king | 1,768 | **-2.5 (z -3.6)** | -3.5 (z -4.6) | -0.9 (z -1.3) |
| lands further away | 1,797 | +0.1 (z +0.2) | -3.8 (z -5.0) | -3.9 (z -5.6) |

- **What the skip newly loses is mostly the queen sacrifice.** At 0.7 pawn per ply left a queen for a minor is skipped up to 9 plies from the leaves
  and a queen for a pawn up to 12, which at these depths is nearly every node below the root's replies. On the kinds that lose less, the
  two forms read alike, except perhaps the rook for a pawn (skipped at 4 and 5 plies left).
- **What the reduction newly loses lands near the enemy king.** Further away its net is zero.
- Sparing the queen should be cheap: at full depth, captures that lose more than 4.5 pawns held 3.4-4.1% of the nodes (§6's count), and
  the reduction still acts on them.
- ⚠️ These groups were cut after seeing the results, so the forms are judged on a new sample that shares no puzzle with the first.

**How the reference engines keep the balance** (re-read in source 12-24: Stockfish 11 and 19, Reckless):
- **Their skip limit reaches as far as ours.** On Stockfish's own piece values a queen for a knight is skipped up to 9 plies from the leaves in
  both versions, a queen for a pawn up to 12 (11) and 13 (19). Ours: 9 and 12. They also skip losing checks, which we spare past 3 plies left.
- So the protection is not a kinder limit but **depth**: the zone is a fixed number of plies above the leaves, and the more plies are searched
  above it, the less it hides. We average 14 plies at 10+0.1 and 17 at 40+0.4, so for a queen the zone is most of our tree. Trigger: as play depth
  rises, a longer reach costs less, so re-test the full slope then.
- **A capture's own history moves the limit** in Stockfish 19 (by up to 355, two plies' worth) and in Reckless. Ours ignores it, although in §6's count
  losing captures with a history above 0 beat alpha in 0.66-0.90% of cases against 0.09-0.16% for the rest. That is form `h`.
- Stockfish 19 never skips the sacrifice of the last piece when the score is below a draw, to keep stalemate tricks. We have no such rule: a
  small endgame item, parked with this trigger: a stalemate missed in a game or a suite.

**The forms** (branch `capt-narrow`, c77b5d0 and the commit after it, all switches off by default):

| form | switches on gen 7.15 | what changes |
|---|---|---|
| `q` | `SEE_PRUNE_CAPTURE_GUARD=9` | a losing capture by a queen is never skipped with more than 3 plies left |
| `s` | `SEE_PRUNE_CAPTURE_MAX_RD=3` | nothing is skipped with more than 3 plies left; the growing limit stays at 1-3, where it searches the small sacrifices again that gen 7.14 and `red` skip |
| `sk` | `s` + `CAPT_LMR_KING_DIST=2` | also: 1 ply of reduction instead of 2 within 2 squares of the enemy king |
| `sg` | `sk` + `CAPT_LMR_SMALL_LOSS=1000` | also: 1 ply for a capture that loses at most a pawn (they beat alpha in 2.3-2.5% of cases, larger losses mostly in 0.1-0.4%, §6) |
| `h` | `SEE_PRUNE_CAPTURE_HIST=1400` | the skip limit moves with the capture's own history, by up to 2 plies' worth either way |

`s`, `sk` and `sg` are the attempt at a form better than both. §2's reading noted no engine whose reduction depends on the enemy king.

**The screen** is `selfplay/_queue_363b.sh` (fixed work, about 40 minutes, between #363 and #364); its predictions are in its header.

**The rule for games, written before the screen runs.** A form qualifies when it is right on at least 1.5 pp more of `near` + `deep` + `see`,
`losing`, than `pkg` at z > 2, searches at most 3% more nodes than `pkg` at depth 10 over the three sets together, and solves at least 247 on
the default bench. The qualifier with the best net plays; within 0.7 pp of it, the one with the fewest nodes on game100. It plays 4,000
games at 10+0.1 against gen 7.15, between #364 and #365 (registered: centre +2, band -8 ... +12). It replaces `pkg` as a strength gain when it
meets the ship rule. As a repair (fewer missed sacrifices, no proven gain) it may replace it on self-play z > -1 and pooled judges z > -1.
Either way with the owner's yes. If none qualifies, or the games say no, `red`'s outside judges are played next.

## 11. The screen (#363b, 12-24): `q` goes to games

A new sample (seed 2), 250,000 nodes a position; net change on `near` + `deep` + `see`, `losing` (5,912 positions). Nodes are the three depth-10
sets together against `pkg`.

| form | against gen 7.14 | by a queen (1,070) | by another piece (4,842) | against `pkg` | nodes | default bench | qualifies |
|---|---|---|---|---|---|---|---|
| `pkg` (gen 7.15) | -4.0 pp (z -9.7) | **-13.7** (z -11.0) | -1.9 (z -4.4) | | | 253 | |
| `red` | -1.5 (z -4.2) | -1.0 | -1.5 (z -3.9) | +2.6 (z +6.5) | +3.9% | 257 | |
| **`q`** | **-1.2 (z -3.3)** | -0.6 | -1.3 (z -3.2) | **+2.8 (z +8.5)** | **+0.5%** | 253 | **yes, plays** |
| `s` | -1.4 (z -3.8) | -0.8 | -1.5 (z -3.5) | +2.7 (z +7.4) | +1.7% | 252 | yes |
| `sk` | -0.9 (z -2.6) | -0.5 | -1.0 (z -2.5) | +3.1 (z +7.9) | +4.6% | 252 | no, nodes |
| `sg` | -0.7 (z -2.0) | -0.6 | -0.7 (z -1.7) | +3.3 (z +8.4) | +4.1% | 253 | no, nodes |
| `h` | -2.8 (z -7.2) | -7.5 (z -7.8) | -1.7 (z -4.1) | +1.3 (z +3.7) | +1.9% | 250 | no, under 1.5 pp |

- **Every registered prediction held** (nets, the queen's share and nodes). The queen reading of §10, cut after the fact there, repeats on new puzzles:
  what the skip newly loses is the queen sacrifice (`pkg` 12.7 pp below `red` there, 0.3 pp below it elsewhere).
- **`q` keeps nearly all of the skip's saving and drops nearly all of its harm.** It has `red`'s record on sacrifices with 3.3% fewer nodes.
  By the rule it plays: best net of the two qualifiers and 4.7% fewer nodes than `s` on game100.
- `h` takes back about half of the queen's losses. Moving the limit by history does not replace sparing the queen.
- The smaller reduction near the king helps where it should (`sk` -0.6 pp near the king, `red` -1.5) but costs 4-5% nodes. If `q` ships, the same two switches
  on top of `q` are a possible next form; not planned now.
- Not seen elsewhere: `play`, `losing` (300 positions) moves by at most 2.7 pp either way, z under 2 for every form.

**Next: #364b** (`selfplay/_queue_364b.sh`): `q` against gen 7.15, 4,000 games at 10+0.1, after #364 and before #365. The two differ only in queen
captures that lose material with more than 3 plies left, so a small Elo difference is expected (centre +2, band -8 ... +12). Its judges run when self-play z > -1,
because as a repair it may replace `pkg` without a proven gain.

## 12. The games (#364b, 2026-12-26): level in self-play, weaker against Stockfish 18

`q` against gen 7.15, one profile build told apart by the knob. Before the games: time 0.968 of the switches-off build on the pinned bench
(registered 0.99 ... 1.03, a little below it; 6 of 8 rounds), WAC sum +1 at equal work, so it played.

**Leg A, 10+0.1, 4,000 games: +1153 -1123 =1724, 50.4%, Elo +2.6 (95% -5.2 ... +10.4), z 0.65.** Registered: centre +2, band -8 ... +12. Same depth
(13.7) and speed. No proven gain, so it can only replace the form as a repair, and its judges ran.

| judge | `q` | gen 7.15 | difference | z | by seed |
|---|---|---|---|---|---|
| SF18 (750 / 750 games) | 73.1% | 77.4% | **-4.27 pp +- 3.87** | **-2.16** | -4.4 / -6.6 / -1.8 |
| SF1.1 (750 / 750) | 66.5% | 64.1% | +2.40 pp +- 4.18 | +1.12 | -3.0 / +4.6 / +5.6 |
| **pooled** (1,500 / 1,500) | 69.8% | 70.8% | -0.93 pp +- 2.87 | -0.64 | |

(One crash of SF1.1 in seed 364812, `q`'s side; the guard restarted it and the game counts.)

- **As a gain: no.** The self-play lower bound is under 0 and SF18 is past its bar of -1 sigma.
- **As a repair: the rule of section 10 is met** (self-play z > -1, pooled z > -1). That rule has no bar for one judge alone, and this result shows the
  gap: SF18 is down in all three seeds. Gen 7.15's own score is not the odd one out (77.4% here, 78.1% in #361), `q`'s is.
- No mechanism is known. Searching queen sacrifices again costs 0.3% more nodes at the bench, and `q` found more of them on the puzzles, which does not explain
  a loss against SF18 alone. The two judges disagree with each other at z 2.3. Chance is possible; it is not shown.

**So `q` is not proposed yet. #365c** (`selfplay/_queue_365c.sh`, after #365b, ~1.6 h) plays SF18 again on four fresh seeds, 2,000 games. Registered:
centre -1.5 pp, band -5 ... +2. The fresh seeds decide alone: at z > -1 `q` goes to the owner as the repair; otherwise it is parked, gen 7.15 keeps its form
and `red`'s outside judges are next, as section 10 says. This check can only make the rule stricter, and no further seeds follow it.

## 13. SF18 again on fresh seeds (#365c, 2026-12-27): `q` is parked

| seed | `q` | gen 7.15 | difference |
|---|---|---|---|
| 365901 | 78.0% | 82.2% | -4.2 pp |
| 365902 | 77.6% | 80.6% | -3.0 |
| 365903 | 75.0% | 79.6% | -4.6 |
| 365904 | 79.4% | 76.4% | +3.0 |
| **fresh, decides** (1,000 / 1,000 games) | 77.5% | 79.7% | **-2.20 pp +- 3.15, z -1.37** |

Registered: centre -1.5, band -5 ... +2, so it lands inside the band and past the bar of -1. **`q` is parked and gen 7.15 keeps its form.** No further seeds follow.

- With #364b's three seeds (shown only, they are the reason for this check): -3.1 pp over 1,750 games a side, z -2.5, and lower in 6 of 7 seeds. So the first
  result was probably not chance alone, although its size was inflated.
- What it means: finding more queen sacrifices on puzzles did not become points. Self-play is level and SF18 scores better against it. No mechanism is known.
- **Trigger to re-test:** play depth rises by 2 plies or more (section 10: the skip's zone then hides less, and sparing the queen costs relatively less), or the final
  retune, where the slope and the guard are tuned together. The switch stays in branch `capt-narrow`, off by default there.
- Suggested to the owner, not decided: the repair rule should also ask for SF18 > -1 sigma, as the rule for gains does.

**Next: `red`'s outside judges** (relaunch of `_queue_361.sh`, about 4 hours, behind #365e), as section 10 says. Written before they play:

- `red` against gen 7.14, three seeds each of SF18 and SF1.1. Registered: pooled centre +1 pp, band -2 ... +4.
- **It goes to the owner as the alternative form only when** it meets the outside half of the ship rule against gen 7.14 (pooled z > -1, SF18 > -1 sigma, SF1.1 not
  negative) **and** it is not worse than `pkg` by the same measure: the difference between the two forms' pooled leads over their own controls at z > -1.
  In self-play that comparison is already in: 3.3 Elo lower with an error of about +-11, z -0.6.
- Otherwise the question of narrower forms closes with gen 7.15 as it is.

## 14. `red`'s outside judges (#361, 2026-12-27): passed

| judge | `red` | gen 7.14 | difference | z | by seed |
|---|---|---|---|---|---|
| SF18 (750 / 750 games) | 79.9% | 75.9% | **+4.00 pp +- 3.64** | +2.15 | +4.6 / -0.2 / +7.6 |
| SF1.1 (500 / 500) | 66.4% | 64.6% | +1.80 pp +- 5.12 | +0.69 | +3.8 / left out / -0.2 |
| **pooled** (1,250 / 1,250) | 74.5% | 71.4% | **+3.12 pp +- 3.03** | **+2.02** | |

Registered: pooled centre +1, band -2 ... +4. SF1.1's second seed is left out by the queue's rule: one of `red`'s 250 games never finished and the watchdog cut the leg
(the other 249: 65.7% against 67.2%). It is the third stall of this kind, always in a leg with SF1.1, and it was not the game of that leg's caught crash. Cause open.

**Both conditions of section 13 hold.** `red` meets the outside half of the ship rule against gen 7.14, and it is not worse than `pkg` by the same measure
(+3.12 against +1.57 pp, difference +1.55 +- 4.15, z +0.73). So it is a valid alternative form, and the choice is the owner's:

| | gen 7.15 (`pkg`: reduction and longer skip) | `red` (reduction alone) |
|---|---|---|
| self-play against gen 7.14, 4,000 games | +14.7 (+7.1 ... +22.3) | +11.4 (+3.5 ... +19.3) |
| 40+0.4, 1,000 games | +9.4 (-5.1 ... +23.9) | not played |
| outside judges, pooled | +1.57 pp +- 2.84 | +3.12 pp +- 3.03 |
| sacrifices found, against gen 7.14 (section 11) | -4.0 pp | -1.5 pp |
| nodes to depth 10, three sets | base | +3.9% |

- **The games do not separate the two**, in self-play or outside. A direct match resolves about +-8 Elo in 4,000 games, and the gap is likely smaller.
- **Suggested: gen 7.15 stays.** A change of form needs a reason in games, and there is none yet. #365c is a warning as well: `q` found the sacrifices again and lost ground
  against SF18.
- **What would bring `red` back:** `SEE_PRUNE_CAPTURE_SLOPE` is a lever of tune block 3 (#367). It is the loss allowed per ply left, so a higher value skips less. If both
  runs push it up clearly, `red` plays gen 7.15 directly, 4,000 games and then the judges.
