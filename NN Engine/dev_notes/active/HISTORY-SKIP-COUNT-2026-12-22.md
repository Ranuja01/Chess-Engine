# Skipping late quiets deeper, on history: the count (2026-12-22)

Status: **CLOSED 12-25: harmful in games, -15.5 Elo (95% -23.2 … -7.8) over 4,000 (§6), although the count with warm tables had passed
both rules (§4: 0.24 against a bar of 0.50, 12.7% of the nodes against 3%). The switch stays off.** Branch `hist-depth`,
`-DSV2_HIST_COUNT`. Step 3b's history half in `RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md` (§5, §8).

## 1. The question

History pruning (`ENABLE_HIST_PRUNE`, off) skips a late quiet whose summed history is below −3000 × the plies left, up to 4 plies. With the
capture-history pair it read +5.5 (95% −2.5 … +13.5) over 4,001 games. SF11 and SF15 key such skips on the depth the move would get after
its reduction, which reaches further up the tree. Does history tell the moves worth skipping there apart, and is there anything to save?

**First look, on the 12-02 reduction log (gen 7.10): unreadable.** Of 42,747 logged moves, 7,832 have a child that does not cut on entry,
and 2,995 of those have 5+ plies left. Only 11 of them beat alpha when plies were restored: summed history ranks them at AUC 0.59, which
11 events cannot tell from 0.5. The log also leaves out moves that beat alpha on the scout. Script:
`E:\chess_data\shadow_check\hist_split.py`.

## 2. The count

Every quiet the reduction reduced at a null-window node, as today's search scores it, by plies left at the node, plies left after the
reduction, and summed history: how many, how many beat alpha (what a skip would lose), and the nodes below them. Counting only, so the
build must bench 250 / 20,978,963. The same run benches the existing form reaching 4, 6 and 8 plies (−3000) and 8 plies at −1500.
`E:\chess_data\hist_check\count.sh`, about 5 minutes, on WAC300, STS300 and game100 at depth 10.

**Registered before it runs:**

| 5+ plies left | expected | range |
|---|---|---|
| share of reduced quiets below −3000 × the reduced depth | 8% | 2 … 20% |
| their rate of beating alpha, over the kept moves' rate | 0.4 | 0.2 … 0.9 |
| nodes below them, share of the tree | 3% | 1 … 8% |
| nodes, reach 8 against reach 4 | −0.5% | −2 … +0.5% |

**Rules:**
- The skipped moves have to beat alpha at most half as often as the kept ones on both STS300 and game100. Otherwise history does not
  separate at depth, and the item stops.
- The nodes below them have to be at least 3% of the tree on two of the three sets. Otherwise it is right but worthless, like the eval
  half, and it stops.
- Both hold: write the reduced-depth key as a switch, and test it on top of whatever #361 leaves.

**Limit:** benches start with empty tables, so history is weaker here than in a game. A failure on the first rule by a small margin
earns one repeat with warm tables (the order profile's 100 games at 250k nodes) before the item stops.

## 3. The count (12-22), and the repeat

The build passed both gates (250 / 20,978,963; `ENABLE_SINGULAR=0` 254 / 20,379,868). Log: `E:\chess_data\hist_check\run.log`.

| 5+ plies left, key = -3000 x the reduced depth | expected (range) | WAC300 | STS300 | game100 |
|---|---|---|---|---|
| share of the reduced quiets | 8% (2 ... 20) | 12.8% | 20.6% | 19.8% |
| beat alpha, skipped / kept moves | | 0.039 / 0.054% | 0.060 / 0.112% | 0.079 / 0.140% |
| ... as a ratio | 0.4 (0.2 ... 0.9) | 0.72 | **0.54** | **0.56** |
| nodes below them, share of the tree | 3% (1 ... 8) | 2.6% | 3.8% | 3.4% |
| nodes, reach 8 against reach 4 | -0.5% (-2 ... +0.5) | -0.1% | +0.2% | +0.9% |

- **Rule 1 (at most half as often) is missed narrowly**, 0.54 and 0.56 against 0.50; with 354 and 94 such moves beating alpha, neither can
  be told from 0.50. **Rule 2 holds** on two of the three sets. That is the case the repeat was kept for.
- History does rank them (STS300, 5+ left: 0.06-0.07% below -4000, 0.10% just under 0, 0.12% above it, 0.72% above +4000), but every one
  of these rates is small. The strong signal is at the top, not the bottom.
- The key on the node's own depth reaches nothing: 0.0% of the moves at 5+ plies left. So raising the existing form's reach does nothing
  either, and its trees differ only by noise. At -1500 with reach 8 the tree shrinks 3% on STS300 and game100 with no solves lost.

**The repeat, registered before it runs.** 100 games of gen 7.14 against itself at 250,000 nodes a move on the same counting build, the
tables carried from move to move; `E:\chess_data\hist_check\warm.sh`, between #361's judges and its next leg. Expected: ratio 0.45
(0.30 ... 0.65), nodes below 5% (2 ... 9), more moves under the bar than from empty tables. **Rule: the ratio at most 0.50 and the nodes at
least 3%. Both hold: the reduced-depth key is written as a switch and goes to games. Either fails: the item stops, with no third look.**

## 4. The repeat with warm tables (12-23): both rules hold

100 games, gen 7.14 against itself (30-30-40), 2.25 billion nodes, 404.6 million reduced quiets at null-window nodes. The first start stopped
at its gate because the script ran the bench outside the engine folder; `warm2.sh` is the corrected copy. Log:
`E:\chess_data\hist_check\warm2.log`.

| 5+ plies left, key = -3000 x the reduced depth | expected (range) | warm | from empty tables (§3) |
|---|---|---|---|
| share of the reduced quiets | more than from empty tables | 39.7% | 13 ... 21% |
| beat alpha, skipped / kept moves | | 0.054 / 0.223% | 0.060 / 0.112% (STS300) |
| ... as a ratio | 0.45 (0.30 ... 0.65) | **0.24** | 0.54 ... 0.72 |
| nodes below them, share of the tree | 5% (2 ... 9) | **12.7%** | 2.6 ... 3.8% |

- **Rule 1 (at most 0.50) and rule 2 (at least 3%) both hold.** Both numbers fall outside the registered ranges on the good side: a game
  fills the tables far more than a bench does, so the two earlier counts undersold the signal. The same holds for any bench of the switch.
- The rate falls steadily with the history, from 1.10% above +4000 to 0.06% below -4000. Below about -6000 it is flat, so a stricter bar would
  buy no safety; it would only skip less.
- The key on the node's own depth still reaches nothing (0.1% of the moves).
- **The 12.7% is an upper bound on the saving:** a skipped move that sits below another skipped move is counted in both.

## 5. The switch and its games

`HIST_PRUNE_RED_COEF` (0 = off): at a null-window node with at least `HIST_PRUNE_RED_MIN_RD` (5) plies left, a quiet the reduction would
reduce is skipped when its summed history is below -COEF x the plies it would have left. It obeys the gates of the other shallow skips. The
arm is the counted one, 3000 and 5, with no limit on the reduced depth.

**The risk the count cannot see:** a skipped move is never searched, so nothing can repair its history except the decay between moves, while
the penalty at a later cutoff still reaches it. A move that history has wronged once can stay skipped for the rest of the search.

**Registered before its build:** nodes on the default bench -2% (-6 ... +1), WAC at least 246; in self-play at 10+0.1 against its own base
over 4,000 games, centre +4, band -7 ... +15 (the node-depth form with its capture-history pair read +5.5, 95% -2.5 ... +13.5).

**The first build (12-23, branch `prune-pack`, every gate passed): as registered.** With the switch the default bench reads 252 / 20,184,376. Nodes /
solves against the base, at fixed depth and from empty tables:

| arm | WAC300 | STS300 | game100 |
|---|---|---|---|
| 3000, from 5 plies left (the arm) | -3.8% / +2 | -4.3% / +2 | -2.5% / +6 |
| 2000 | -5.0% / 0 | -7.1% / +2 | -5.1% / +4 |
| 5000 | -3.2% / +2 | -2.2% / -1 | -1.0% / -1 |
| 3000, from 3 plies left | -2.5% / -2 | -4.3% / -5 | -2.9% / +2 |
| the arm on `red` | -0.3% / -5 | -5.5% / +6 | -6.0% / +4 |
| the arm on `pkg` | -2.2% / +1 | -4.4% / -1 | -1.6% / +1 |

The saving holds on top of the losing-captures forms. **It plays as queue #364's first leg**, on the base #361 and #362 leave. 2000 looks as safe
here and saves more, but the counted constant plays first; the others are for the tuning pass.

## 6. The games (12-25, queue #364 leg H): harmful

`HIST_PRUNE_RED_COEF=3000` on gen 7.15's base, 4,000 games at 10+0.1, no forfeits or stalls.

| | registered | read |
|---|---|---|
| Elo | centre +4, band -7 … +15 | **-15.5 (95% -23.2 … -7.8, z -3.95)**, +1021 -1200 =1779 |
| default bench | -2% nodes (-6 … +1) | -2.2%, 254 solves against 253 |
| pinned time | 0.96 … 1.00 | 0.994 |
| ladder at equal work, WAC sum | -8 … +8 | +11 |
| in the games: depth, nodes a move, nodes a second | | 14.1 against 14.0, -5.5%, -5.7% |

- **The result is outside the registered band, so the expectation was wrong, not just unlucky.** Every check before the games was level or
  good: the count, the bench, the time, and the best WAC ladder of the three arms.
- **There was little to win.** At equal time the skip bought 0.1 ply. The tree lost nodes, and the ones left cost more each.
- **What it cost is not measured.** The likeliest cause is the risk §5 named: the count read the moves in a search that still searched them, so
  their history was still being repaired. Once skipped, they stop correcting it. This is a guess until something separates it from the plain
  misses the count did see (0.054% of the skipped moves, which are many).
- **Closed, and not for the tuning pass:** 2000 skips more of the same, and 5000 or a start at 3 plies has no reason to change the sign. The
  older form near the leaves (`ENABLE_HIST_PRUNE`, up to 4 plies, +5.5 unresolved) is a different rule and stays in block 3.
- **Re-test only if** the skip can no longer hide its own mistakes, for example when a skipped move is searched again on some visits, and a
  count made **with the skip switched on** shows that the moves it hides stay rarely right through a game.
