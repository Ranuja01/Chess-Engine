# The stored score as a better node eval (T3, S4 option 7) — design, 2026-12-30

**Status: written on branch `tt-eval` (worktree `E:\chess_data\wt_tteval`), compiles, not built, nothing measured.** Knob `TT_EVAL`, 0 = off.

## 1. The idea
A position the table knows, but not deeply enough to end its search, still has a searched score with a bound. Where that bound says the static eval is
off in one direction, the score is the better estimate: a lower bound above the eval, an upper bound below it, or an exact score.

**The reference** (`research-2026-12-31/STOCKFISH-SEARCH-HISTORY.md`): in Stockfish since 2010-01-01 (807844ea, +14 Elo from 908 games, no error bar) in the same
form ever since; their own count with the network is about 4 Elo in the main search and 7 at the quiescence stand-pat (sf_15). It came with a full eval at every node
four days later (+12), which gen 7.12 has, and a retune of the null-move and razoring margins (+12).

**What is different here:**
- Our null-move gate, razoring and the null move's eval term are off, so in the main search only **reverse futility** reads the value. Stockfish's gain included null move.
- Quiescence has a cache of its own and never reads the main table. So the stand-pat has two possible sources, one free (the slot just probed), one a second probe.
- Child futility tests the child's eval from the parent, and the parent has just read the child's entry. The references test at the node itself, so this place is ours.
- Lazy eval answers "is it above the bar" early. Where the stored score alone keeps the value below the bar, the full eval is asked for instead (`holds_below`);
  `lazy_nocut` must stay 0.

## 2. The switch: `TT_EVAL`, bits
| bit | place | source |
|---|---|---|
| 1 | reverse futility at the node's entry (null gate, razoring, null eval term when on) | the node's own entry in the main table |
| 2 | quiescence stand-pat | the quiescence cache's entry |
| 4 | quiescence stand-pat | the main table's entry first |
| 8 | child futility | the child's entry, already read |

The improving comparison, the corrections' learning and delta pruning keep the static eval. Not used in an exclusion search, for mate scores, or near the fifty-move limit.

**A risk to watch:** reverse futility returns the refined value and the parent stores it with the depth it asked for, so a shallow score can come back as a deeper entry. The same
happens today with the static eval; `SV2_STATIC_CUT_STORE` (built, off) is the control if the numbers look wrong.

## 3. Order of tests
1. Gates: `TT_EVAL=0` = gen 7.15 (253 / 18,832,674) and equal node counts on every set; each bit changes the search; `lazy_nocut` = 0; counters show how often each place
   has a score, changes the eval, and makes or undoes a cut.
2. Screens, each bit alone and 3, 11, 15: nodes to depth 10 on three sets, the equal-node ladder, pinned time.
3. Games at 10+0.1, 4,000 for the best form by the screens (one form, not a pick among results), then the judges by the ship rule.

## 4. Registered (before any build)
| | nodes at d10 | Elo at 10+0.1 |
|---|---|---|
| bit 1 | -1% (-4 ... +2) | +2 (-5 ... +9) |
| bit 2 | -1% (-3 ... +1) | +2 (-5 ... +9) |
| bit 4 | -2% (-5 ... +1), 1-3% more time a node | +2 (-7 ... +11) |
| bit 8 | -1% (-3 ... +1) | +1 (-6 ... +8) |
| the best form | -3% (-7 ... +1) | **+5 (-4 ... +14)** |

A miss does not close it: the margins of reverse futility and child futility were tuned on the static eval, and Stockfish retuned right after. A level result is parked with
that partner (both margins, two levers), not rejected.

## 5. On the same branch: a guard for the improving step (`RFP_IMPROVING_GUARD`, 0 = off)
**The owner's rule of pairs:** a cut can look weak only because its guard is missing. Reverse futility lets an improving node cut one margin step sooner (gen 7.12). Koivisto brought the step in together with "the opponent has no
threat" (#150, +10.4 and +6.0, tested twice against **no step at all**, so it shows that step and guard work, not that the step alone fails; v9.0 `search.cpp`: `depth - (isImproving && !enemyThreats)`), and Berserk has the same form. Koivisto's plain threat guard, which forbids the cut, was removed for a gain later; that is the form we
played (`RFP_THREAT_GATE`, -5.8 / -30.0). In tune block 3 both runs moved the step down a little (94.2 and 93.6 from 100), as one would expect of a step that is wrong in some positions; below the rule's bar, so only a hint.
- **Here:** at a node where the step alone decides the cut, it is dropped if a piece of the side to move is attacked by a cheaper one (2: any piece; 1: the queen only). Asked nowhere else, so the attack maps are rarely built.
- **The pair:** guard 2 with today's step, and guard 2 with a **bolder** step (`RFP_IMPROVING_PCT 150`): the guard should be what makes the bolder cut affordable. The bolder step without the guard is the control.
- **Registered (before any build):** guard 2 alone: nodes +1% (0 ... +3), Elo +1 (-6 ... +8). Step 150 alone: nodes -4% (-8 ... -1), -2 (-10 ... +6). Both: nodes -3% (-6 ... 0), **+4 (-5 ... +12)**.
- **Before games:** the counters say how often the step decides a cut and how often a threat stands there. Under 3% held, the guard cannot matter and is closed without games.

## 6. Results (2027-01-01, queue #369, log `E:\chess_data\q369.log`): no form reaches the games
Gates passed (switches off = gen 7.15 on three sets; no lazy estimate settled nothing). The rule written before the build: a form that solves more than 10 fewer WAC positions, summed over 25k / 100k / 249k nodes, is out.

| arm | nodes at depth 10: WAC / STS300 / game100 | WAC at equal nodes (sum) | STS300 at equal nodes (sum, resolves ±150) | time on game100 |
|---|---|---|---|---|
| bit 1, reverse futility | −2.6 / −9.3 / +3.0% | −5 −8 −3 (**−16**) | −43 | |
| bit 2, stand-pat from the q-cache | +0.7 / −1.5 / +0.4% | −2 | +61 | |
| bit 4, stand-pat from the main table | +4.1 / −0.4 / +0.6% | −2 | −44 | |
| bit 8, child futility | +3.6 / +0.5 / +2.2% | −2 | −16 | |
| bits 1+2+8 (11) | −1.5 / −8.7 / −1.3% | −3 −6 −7 (**−16**) | −57 | 1.003 |
| all four (15) | −1.3 / −5.8 / −1.0% | −2 −11 −7 (**−20**) | −94 | 1.019 |
| step 150 alone | +4.8 / +3.3 / +0.8% | −3 | +39 | |
| guard 2 with today's step | +1.6 / +1.6 / +9.8% | +4 | +85 | 1.125 |
| step 150 with the guard | +4.7 / +5.9 / +3.3% | −10 −2 −1 (**−13**) | −93 | 1.035 |

- **The stored score: the loss is all in bit 1.** At reverse futility the stored score made 22,880 cuts on 100 positions and undid 242: it almost only adds cuts, on a margin that was tuned on the plain eval. In the other three places it is harmless and does
  little. Nodes were expected at −1 to −3% for each bit; only STS300 shows more than that.
- **Parked with its partner, as section 4 says:** the margins of reverse futility (and child futility), in a 2×2, when the margins are opened next (retune plan, step 9). Bits 2 and 8 alone are clean but too small for 4,000 games to see (+2 and +1 expected); they go into that test.
- **The guard:** it refuses 5.8% of the cuts that the improving step alone decides, so it is not idle. The pair (bolder step + guard) is out by the same rule, and its tree is larger, not smaller: a bolder step does not save nodes here (+4.8 / +3.3 / +0.8%
  alone, where −4% was expected). The guard with today's step solves a little more at equal nodes and costs 12% more time on game100. Nothing there for games: **closed** for the bolder step, and the guard waits with the margins.
- ⚠️ The first start stopped at its own gate: the counter run lacked `Debug=true`, without which the engine prints no counters. Repaired and repeated.
