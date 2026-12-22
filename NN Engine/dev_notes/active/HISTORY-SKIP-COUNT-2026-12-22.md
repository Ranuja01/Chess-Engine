# Skipping late quiets deeper, on history: the count (2026-12-22)

Status: **counted 12-22: a narrow miss on the first rule, so the one repeat with warm tables runs next (§3).** Branch `hist-depth`,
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
