# The root replacement, steps R2 and R3: the arms, the screen and the rules (2026-12-23)

Steps R2 and R3 of [`RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md`](RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md) §1, as queue #365
(`selfplay/_queue_365.sh`, behind #364). Background: [`../current/ROOT_SEARCH_MODEL.md`](../current/ROOT_SEARCH_MODEL.md).
**Written before any run. No new code: every arm is a set of switches that #364's binary already carries.**

## 1. The question

The pre-search takes 25-28% of the nodes on ordinary positions (gen 7.13). It exists to bring back the root moves the razor skips. Other
engines skip no root move: they dismiss a bad one at its reply node, with a null move or reverse futility. The best root of ours built
that way (H2, gen 7.3) read −6.3 (95% −19.5 … +7.0), untuned. Two things changed since: the interior is ten generations better, and ply 1
now runs through `sv2::negamax` (R1), so its cuts read the corrected eval and the improving margin like the rest of the tree.

- **R2:** do those cuts at ply 1 pay **with** the pre-search and the razor still there?
- **R3:** does the root **without** both now stand level or ahead?

## 2. The arms

Every arm sits on #364's base (the losing-captures form #362 leaves).

| arm | switches on top of the base | what it asks |
|---|---|---|
| `port` | `PLY1_V2=1` | nothing: it must give the base's bench exactly (a gate) |
| `p3` | `PLY1_V2=1, PLY1_NODE_PRUNE=3` | R2: null move and reverse futility at ply 1, today's root |
| `n3` | `p3` + pre-search off, razor off, root table on, provenance sort (mode 2), reply scores carried | R3: H2's successor |
| `n5` | `n3` with sort mode 5 | the tail ordered by the last *proven* score instead of bounds taken against different alphas (never tried on search v2) |
| `nd` | `n3` + `ENABLE_ROOT_ALPHA_DECAY=1` | after a root move raises alpha, the rest are searched 2 plies shallower (below depth 14), Stockfish's rule. Built in September, never measured |

`ROOT_TABLE_REPLY_SCORES=1` is in every `n` arm: without it a root move the pass did not reach loses its refutation's place (defect D1 of
`S3-ROOT-WITHOUT-PRESEARCH-2026-11-13.md`; no material effect in November, and there is no reason to keep the defect).

**Checked in the code first:** ply 1 already scores its moves with `sv2::score_move`, in the old node body and in the port. So the port
still visits the same nodes with the losing-captures rules on, and those rules act at ply 1 in every arm, the base included.

**Left out on purpose:** root reductions by move number (three forms failed on WAC in November), and the interior's other parts at ply 1
(singular, correction lessons at a cutoff, child futility). Those need code and come after this answers whether the root is worth it.

## 3. The screen, and what plays

1. Gates: the base and `port` give the base's bench; every other arm changes it.
2. Nodes at depth 10 on WAC300, STS300 and game100.
3. Time on game100 at depth 10, pinned, 8 rounds, arms rotating. **Not on WAC:** its trees are not like a game's at the root (pre-search
   43% there against 25-28%).
4. The equal-work ladder (WAC and STS300 at 25k / 100k / 249k nodes).

**Registered:**

| | `p3` | `n3` | `n5` | `nd` |
|---|---|---|---|---|
| nodes, game100, against the base | −8 … −1% | −12 … +3% | within 4% of `n3` | 10 … 35% below `n3` |
| nodes, WAC, against the base | −8 … −2% | −25 … −3% | within 5% of `n3` | 10 … 35% below `n3` |
| time, game100, against the base | 0.92 … 1.00 | 0.88 … 1.04 | — | — |
| WAC ladder sum | −6 … +8 | −8 … +12 | −8 … +12 | −20 … +4 |
| games at 10+0.1, 4,000 | centre +3, band −8 … +13 | centre 0, band −13 … +13 | as `n3` | centre 0, band −18 … +15 |

**What plays:**
- Leg P: `p3`, when its WAC sum is at least −10 and its time at most 1.02 of the base.
- Leg N: **one** pre-search-free form. `n3`, unless `n5` or `nd` takes at most 0.97 of its time; among those the fastest. Any form whose
  WAC sum is below −10 is out. STS is reported, not used (it resolves only to about ±150).

## 4. Reading the games

- **A gain** (95% lower bound above 0) goes to the outside judges, then to the owner. Nothing installs from this queue.
- **Leg N inside ±2σ is a finalist, not a loss.** The incumbent was tuned with the pre-search present and the challenger was not
  (`JUDGING-SEARCH-IDEAS.md` §2.9), so R4 gives it a short tune before the two are compared again.
- **Leg N clearly behind:** its counters say which part is missing; the row goes into the root register with a trigger.
- **The clock:** without the pre-search the time manager's node share counts every root move, and H2 used 1.7% more time per move. 1% of
  time is worth about 1.4 Elo, well under what 4,000 games resolve, so there is no calibration run. The report prints the mean time per move of both
  sides, and a difference above 1% is stated beside the Elo.
- If both legs gain, `n` contains `p3`'s cuts: the pre-search-free form goes forward only if it beats `p3` head to head.

The pre-search and the razor stay in the code behind their switches whatever wins.

## 5. The screen (#365, 2026-12-26): `p3` is out, `nd` plays

| against the base (gen 7.15) | `p3` | `n3` | `n5` | `nd` |
|---|---|---|---|---|
| nodes, game100 | **+4.7%** ✗ | −7.1% ✓ | −6.9% (+0.2% on `n3` ✓) | −12.4% (−5.7% on `n3` ✗) |
| nodes, WAC | −1.0% ✗ | −17.7% ✓ | −19.7% (−2.5% on `n3` ✓) | −19.2% (−1.9% on `n3` ✗) |
| time, game100, pinned x8 | **1.053** (0 of 8) ✗ | 0.970 (7 of 8) ✓ | 1.005 of `n3` | **0.934** (8 of 8); 0.960 of `n3` |
| WAC ladder sum | −6 ✓ | +18 ✗ above | +26 ✗ above | +18 ✗ above |
| solved at depth 10: WAC / STS300 / game100 (base 253 / 171 / 58) | 251 / 157 / 57 | 261 / 171 / 56 | 259 / 172 / 55 | 258 / 164 / 58 |

(✓ / ✗ = inside / outside the registered range. Pinned rounds 1-3 were marked disturbed by the load average; all eight are in the medians.)

- **R2 answered: no.** Cutting at ply 1 while the pre-search and the razor stay costs time on ordinary positions, so leg P does not play (its bar was 1.02).
- **Without the pre-search the engine reaches depth 10 sooner and solves a little more** in all three forms, against the registered expectation of about level.
- The shallower tail saves much less than registered (6% on `n3`, not 10-35%), but clears the 0.97 bar, so `nd` is the form in leg N.

**Leg N** (`nd` against gen 7.15, 4,000 games at 10+0.1) runs now. **#365d** (`selfplay/_queue_365d.sh`, behind #365c) plays 1,000 games at 40+0.4 only when leg N is a gain
and passes its judges; registered with 1,800 of leg N's games seen (+16 ± 12): centre +8, band −9 … +25. The shallower tail stops at depth 14 and games at
40+0.4 average 17 plies, so a smaller effect than at 10+0.1 is likely. Without a gain, §4's finalist rule applies.

## 6. The games (#365, 2026-12-26 / 27): `nd` gains in self-play and misses the Stockfish 18 rule

| `nd` against gen 7.15 | games | result |
|---|---|---|
| leg N, 10+0.1 | 4,000 | +1224 −1026 =1750, **+17.2 Elo (95% +9.1 … +25.3)**, z 4.16; registered centre 0, band −18 … +15, so just above the band |
| SF18 | 750 / 750 | 76.3% vs 78.6%, **−2.33 pp ± 3.62, z −1.26** (seeds −0.8, −4.2, −2.0): below the −1 the ship rule allows |
| SF1.1 | 750 / 750 | 69.2% vs 68.7%, +0.47 pp ± 4.03, z +0.23 |
| pooled | 1,500 / 1,500 | 72.7% vs 73.7%, −0.93 pp ± 2.73, z −0.67 |

Per move in leg N: depth 14.0 vs 13.8, nodes 301k vs 305k, nps −2.0%, time 0.224 vs 0.222 s (+0.9%). No forfeits, stalls or warnings.

- **Not proposed as it stands.** It passes three of the four checks and misses SF18 by about half a point. The miss is not proof of harm (the interval reaches +1.3).
- **It is not replayed on fresh seeds.** Repeating one form until it passes would let luck through; a changed form gets a new full set of tests.
- **A finalist** (§4), so R4 stands. #365d plays nothing, by its own rule.

**What to settle before R4.** Leg N runs on the clock and the judges run on a fixed 250,000 nodes a move. The time manager's node share and iteration
cap read the root's node counts, and those change when the pre-search goes (H2 already showed it: every root move counts). So part of the +17 may be time
spent better, which no node-limited judge can see. **#365e** (`selfplay/_queue_365e.sh`, behind #365d) plays the same two sides at 250,000 nodes a move,
4,000 games. Registered before any game: centre +10, band −3 … +21.
- Lower bound above 0: the gain does not need the clock, and R4 follows with the judges unchanged.
- Point estimate below +5: the clock carries a good part. The next root candidate is then also judged on the clock, and today's root gets a time-manager
  arm of its own.
- In between: not separated (the difference of the two matches resolves to about ±12).

## 7. At equal nodes (#365e, 2026-12-27): the gain does not need the clock

`nd` against gen 7.15 at 250,000 nodes a move, 4,000 games: +1263 −1029 =1708, 52.9%, **+20.3 Elo (95% +12.1 … +28.6)**. Registered centre +10, band −3 … +21,
so near its top. All 20 chunks of 200 games stand above 50%. Depth 13.8 against 13.5 at the same node count. 0 warnings, stalls or unfinished games.

- **Reading a of §6 holds:** the gain is there without a clock, so the time manager is not where it comes from. No time-manager arm for today's root, and the judges
  stay as they are.
- `nd` now stands ahead in two separate self-play matches of 4,000 games (+17.2 and +20.3). The SF18 miss is therefore not explained by the judges' node limit. It
  is either chance (±3.6 pp) or a gain that shows against our own engine and less against a stronger one. The next full set of tests decides, on the tuned form.

**R4 as first planned, not launched (see the end of this section): block 3 of the tuning plan, on this root** (`selfplay/_queue_367.sh`, `SEARCH-TUNING-PLAN-2026-12-01.md` §5h). One tune does both jobs: its margins
and thresholds were fitted with the pre-search present, and at ply 1 the new root reads the same reverse futility margin as the interior. One lever is the root's own:
`ROOT_ALPHA_DECAY_MAX_DEPTH`, the depth from which the shallower tail stops (14, Stockfish's value; games at 10+0.1 average 14 plies, so it sits where it matters).
`ROOT_ALPHA_DECAY_PLIES` stays at 2, since one unit of it is a large step.

- Checked before launch: the production binary with `nd`'s switches benches 258 / 15,209,171, the form both matches played. The new lever is live (256 / 15,765,431 at 8).
- **After the two runs:** the tuned vector on `nd` against gen 7.15 as a new candidate, 4,000 games at 10+0.1 on fresh seeds, then the judges on fresh seeds, by the ship
  rule. Registered: centre +22, band +8 … +36. When no lever agrees between the runs there is no changed form. Then `n3` (the same root without the shallower tail) is
  the next form to play, not `nd` again.

**Set aside the same day (the owner's call): a half success after several months on this question, so it waits and comes back later from another angle.** Block 3 goes to
today's root instead, where its values can ship on their own. The new root stays a finalist, complete behind its switches on the production binary. Nothing is lost by waiting.

- **What stands:** +17.2 and +20.3 in self-play, −2.33 pp against SF18 (z −1.26), +0.47 pp against SF1.1.
- **Angles for its return**, none started: its own tune, as above; `n3`, without the shallower tail; the interior's other parts at ply 1 (singular, correction lessons,
  child futility), which need code; and what it plays differently in the games lost to SF18, which costs reading and no games.
- **Trigger:** block 3's result is in production or closed, or the root is opened for another reason. It then plays a full new set of tests on the base of that day.
