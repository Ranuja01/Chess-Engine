# Panel 3: what only one engine did (2026-12-30)

Reader 3 of the synthesis panel (`SYNTHESIS-BRIEF.md`). The other two readers look for what the eight histories share; this report looks for what one
engine did alone, or in a form of its own, and asks which of it suits an engine that means to be unorthodox.

**Method.** Section 8 of each `*-HISTORY.md` first, then sections 3 to 6; `WEAK-SPOT-POSITIONS.md` and `WEAK-SPOTS-ACROSS-ENGINES.md` (sections 0, B, C);
our side from `SEARCH-V2.md`, `EVAL-V2-CURRENT-CONFIG.md` §0 and §1a, `ROOT_SEARCH_MODEL.md` and the headlines of `OPTIMIZATION_LOG.md`. Nothing was
built or run. **Code opened for this report** (marked "code read" below): Koivisto v9.0 and v2.0 `search.cpp` (`pvSearch`), `transpositiontable.h`,
`timemanager.cpp`; Texel 1.07 `endGameEval.cpp`, `evaluate.cpp`, 1.12 `search.cpp` (`defenseMove`, the reduction block), `searchTreeSampler.hpp`; the
head of the Reckless clone (db67fb9, 2026-12-28) `search.rs`; the head of the Weiss clone `search.c`, `time.c`; Berserk 14 `search.c` (`Negamax`);
the Stockfish log entry ba06c480. Everything else is taken from the history reports and carries their source. Our own code was not opened: fit is
judged from our documents. "(reading)" marks my interpretation, "(idea)" marks a proposal that no engine has in that form.

Gains are quoted as the commits give them; a passed SPRT is a bound, not a size. "Single" below means: found in one of the eight engines read.
Two warnings apply to the whole report: the logs hold what was kept, so "only one engine has it" may mean "the others tried it and it failed
silently"; and every gain was measured in an engine built around its other parts.

---

## A. The catalogue

Columns: idea · engine · form in the code · measured, as given · stayed or left · why it may not have spread.

| # | idea | engine | form in the code | measured | stayed? | why it may not have spread |
|---|---|---|---|---|---|---|
| 1 | Threat counts guard the node cuts: the improving step of reverse futility only without an enemy threat; no null move below depth 5 under a threat; ProbCut only with an own threat | Koivisto | v9.0 `search.cpp` `pvSearch`: `staticEval >= beta + (depth - (isImproving && !enemyThreats)) * 68` (code read) | #70 +6.32 ± 4.61, #91 +3.48, #71 +4.46, #150 +10.44 / +6.02 | stayed; the stricter guard "fewer than 2 threats" left (+2.11 for removal) | it did spread, partly: Berserk took the whole set [c6881cd, no number], Reckless one line (60a4ce9, +1.8 / +2.0). Needs a threat count per node, which most engines do not keep |
| 2 | Depth-1 cut: eval above beta (plus 30 unless improving) and no enemy threat returns beta | Koivisto | same function: `depth == 1 && staticEval > beta + (isImproving ? 0 : 30) && !enemyThreats` (code read) | #101 +6.69 ± 4.69; #125 +10.11 ± 5.45 | stayed | nobody noticed (it sits beside reverse futility and looks like a duplicate) |
| 3 | A table of the eval change a move caused, read as a futility test before the move is made | Koivisto | `MAX_IMPROVEMENT(from, to)`, written at the child, read in the move loop (code read; it holds the **last** value, not the maximum) | #121 +8.99 ± 5.21, #123 +2.54, #130 +3.84 | stayed | Stockfish's "gain table" (2010 to 2015) was called "practically useless" and removed; engines with a network make the move cheaply |
| 4 | One ply less reduction per piece the move newly attacks with a cheaper piece | Koivisto | `getNewThreats(b, m)` (code read) | #193 +2.60 ± 2.01, +1.32 ± 0.98 (238,440 games) | stayed | too small |
| 5 | No reduction for a quiet move that takes a piece out of a cheaper piece's attack to a square no cheaper piece attacks | Texel | 1.12 `search.cpp` `Search::defenseMove` (code read) | extension to rooks and queens +4.4 (`758f531`); the first form has no number | stayed 2016 to 2025 | Stockfish had it as a reduction rule 2014 to 2018 and again 2022 to 2023, both removed; it survives elsewhere as an ordering bonus |
| 6 | A singular extension without a search: below depth 8, the stored cut move is extended when the node's raw eval is more than 25 below alpha | Koivisto | `pvSearch`: `depth < 8 && EVAL_HISTORY < alpha - 25 && en.type == CUT_NODE` (code read) | #192 +2.77 ± 2.10, +8.29 ± 4.22 | stayed | needs the raw eval kept beside the stored score; nobody noticed |
| 7 | Reverse futility only when there is no hash move, or the hash move's history is high | Berserk, Weiss | Berserk 14 `Negamax`: `(!hashMove \|\| GetHistory(...) > 10790)` (code read); Weiss `1d719e7` | Weiss +3.5 / +2.6; Berserk: none (came in a bundle [48d42e4]) | stayed in both | two engines, no shared credit line; needs filled history tables |
| 8 | The history of the opponent's last move as a sign of how forcing it was: shifts the reverse-futility margin, blocks the null move | Weiss | `ab49753`, `d7e9324` | +4.5 / +4.8; +2.7 / +9.3 | stayed | Stockfish's cousin (statScore added to the eval, 2018 to 2020) left with the network |
| 9 | A fail-low node where one move took more than half the node's work is stored with a mark; at the next visit that move gets one ply | Koivisto | `FORCED_ALL_NODE`, end of `pvSearch` and `en.type > ALL_NODE` in the loop (code read) | #153 +3.01 ± 2.36, +2.19 ± 1.76; #154 +4.34, +2.85 | stayed | needs node counts per move in every node; it came as a by-product of the root time rule |
| 10 | Quiescence does not skip quiet moves when the stored move is quiet and its bound is not an upper bound | Reckless | `ae47783` (back into the main search at depth 1), reduced to this core in `9895457` | LTC +1.13 ± 0.88 (138,604 games); the core passed non-regression | stayed as the core | newest of all (2026); too small to copy yet |
| 11 | A stored cut is taken at low depth only if it agrees with the predicted node type | Reckless, Stockfish 19 | v0.8.0 `search` (`5f2f162`, `fd152d7`) | +3.7; +1.9 | stays | needs a cut-node flag in the search signature |
| 12 | Root moves ordered by their accumulated node counts | Texel | `e2f931d` | +4 | stayed | an old idea the others dropped for "previous best first, rest by score" |
| 13 | Plies since the line last took a non-first or reduced move lower the reduction (up to one ply at 8) | Reckless | head `search.rs`: `reduction -= 128 * (ply - last_critical_ply).min(8)` (code read) | `3de3973` +2.0 / +1.8 | stays | 2026; small |
| 14 | "Laterality": the sum along the path of log2 of the move numbers taken, read at non-PV nodes | Reckless | head: `laterality += max(0, ilog2(move_count) - 1)` in `make_move`; `reduction -= 96 - 32 * laterality` (code read) | `6463dd3` +6.1 ± 3.2 / +2.2 ± 1.7 | stays | 2026 |
| 15 | No move number in the reduction: the base is `269 * ilog2(depth)` | Reckless | head `search.rs` (code read; the move number still enters at 1/32 ply per step through row 14) | removal +3.2 ± 2.3 (`c67b117`, `146f651`) | current | needs strong histories to carry "late"; 2026 |
| 16 | A singular child cancels the reduction its parent applied | Koivisto | `Depth* lmrFactor`: `depth += *lmrFactor; *lmrFactor = 0` (code read) | passed only together with row 18: #48 +2.41 ± 1.69 (74,094 games), +6.92 | stayed | needs the reduction handed down by pointer; it failed alone |
| 17 | The next aspiration window and the time for the move from how often the last iteration had to widen | Berserk | [85a4595], [b43863b] | +2.15 ± 1.42 (99,060 games); +4.01 | both replaced | replaced by score-variance windows and the node-share time rule |
| 18 | One colour's late moves get a ply more reduction in a whole subtree, set at PV nodes and at the root | Koivisto | `sd->reduce`, `sd->sideToReduce` (code read, v2.0 and v9.0) | a3a412c8 +49.85 ± 25.36 (400 games); #35 +4.84 ± 3.76 | stayed | global state in the search data; first test was 400 games; nobody outside explained why it works |
| 19 | Behind a null move the null-mover's late moves get a ply more, and a stored fail high of any depth cuts the node right after the null move | Koivisto; Weiss had the first half | `behindNMP` argument (code read); Weiss 2021-05 | Koivisto #56 +7.92 ± 5.42, #79 +5.53; Weiss +1.6 / +5.3 | Koivisto stayed; Weiss removed it 2023-11 (+1.8 ± 2.9 for removal) | it needs an argument handed down the whole subtree; in Weiss it did not outlive a tune |
| 20 | Behind any reduced move the replier's late moves get a ply more | Koivisto | `lmr != 0 ? b->getActivePlayer() : behindNMP` passed to the child (code read) | #136 +2.02 ± 1.56 (57,768 games) | stayed | too small |
| 21 | No pruning and no reductions until 1/64 to 1/32 of the planned time is used | Weiss | head `search.c` and `time.c`: `thread->doPruning` (code read; always on under a node limit) | first −5.8 / +4.0; time-scaled +8.2 / +1.1; widened at a small measured loss | stays | the author kept it as "a fairly unique feature" |
| 22 | One ply **more** reduction while less than a tenth of the move's time is used | Koivisto | `sd->targetReached` (code read) | #142 +4.44 ± 3.27 | stays | the opposite of row 21; Stockfish's 2010 version gave nothing at 5 minutes |
| 23 | One interpolation axis per group of terms, with fitted end points | Texel | 1.07 `parameters.hpp`, `computeMaterialScore` (eight factors in the material hash) | never isolated; caching them +4 (`5dd6daf`) | stayed to the network | needs a tuner that fits thresholds; gradient tuners want one phase |
| 24 | Rook endings multiplied by a table indexed by pawn asymmetry, below **and above** 1 | Texel | 1.07 `endGameEval.cpp`: `score * rookEGDrawFactor[min(asymmetry, 6)] / 128` (code read) | −0.6 overall; +10 at 99.9% on the 7,944 games with rook endings (`236d933`) | stayed ten years | no gain in ordinary tests; only a subset test shows it |
| 25 | Stale pawns: the leader's score times a factor by the number of files holding its immobile pawns | Texel | 1.07 `evaluate.cpp` `evalPos`: `stalePawnFactor[nStale]` (code read) | −0.2 (`66a7e2a`) | stayed to the network | no Elo; meant for fortresses |
| 26 | A small penalty per own pawn that is neither passed nor stale ("active pawn") | Texel | 1.07 `evaluate.cpp` `computePawnHashData` (code read) | +1.8 at 98.6% (121,525 games) | stayed | too small |
| 27 | Threat score grows faster than the sum of attacked values: `(sum + sum² / c2) / c1` | Texel | 1.07 `threatBonus` | none (in 1.00) | stayed | Stockfish tried non-linear threats three times; the plain sum stayed |
| 28 | Shelter and storm counted twice on purpose: added, and again inside the squared king danger | Ethereal | v12.75 `evaluateKings` (b169008) | +6.4 / +5.3 | stayed | needs a tuner with the true gradient of the squared term |
| 29 | A scale above 1 for a conversion class: one piece each and three or more pawns up = 144 of 128 | Ethereal | e9f0095, `evaluateScaleFactor` | none given | stayed | the others only scale down |
| 30 | A small network inside the hand-written evaluation, trained by the evaluation tuner itself, cached with the pawns | Berserk, Ethereal | Berserk [12fa501], [ed677f5]; Ethereal 513a93c | Berserk +12.33 / +15.43, then +20.74 / +8.40 | replaced by the full network within weeks | it was a step on the way, not a goal |
| 31 | The network only when the material imbalance is small, the hand-written evaluation outside | Ethereal | v13.00 `evaluateBoard` (within 400 cp, later 2000) | none | eight months | the networks learned lopsided positions |
| 32 | The tuner optimises through the engine's own quiescence search, one integer step at a time, so thresholds and tables that are not linear can be fitted | Texel | 1.04 `localOptimize`, `qEval` | first fit +24.6; +87 in three weeks | stayed to 2016 | slow; everyone else took the gradient version on quiet positions |
| 33 | Parameters tied in the table's definition (same number = same parameter, negative = mirrored sign, 0 = fixed) | Texel | 1.07 `parameters.cpp` `registerParamsN` | — | stayed | tooling |
| 34 | `simplify`: set some parameters to zero and refit the rest so the old evaluation is reproduced as closely as possible | Texel | 1.07 `simplify` (`07108af`) | use not reported | — | tooling nobody else wrote |
| 35 | A simulator of game results to choose SPSA settings before spending games | Texel | `6a28530` | — | — | tooling |
| 36 | Training positions drawn from inside the search tree: one in 65,536 quiescence entries | Texel | 1.12 `searchTreeSampler.hpp`: `(hashU64(seed) & 0xffff) == 0`, called in `quiesce` (code read) | not isolated (net steps +13 to +33) | current | needs own game archive and a sampler in the engine |
| 37 | King-safety constants tuned by games, in the same SPSA run as the search constants | Weiss | `17fe2e5` (2023-10-31) | not isolated | current | the others pushed king safety into the gradient tuner or left it by hand |
| 38 | SPSA over pairs of boolean conditions to find reduction rules | Stockfish | ba06c480 (log read): two sign parameters per pair of conditions, the strongest pair became a patch | that patch passed <0, 2> and <0.5, 2.5> | one known use | needs a fishtest-sized budget |
| 39 | Results reported on the games where the term's material occurred, beside the total | Texel | `61c9d8d`, `79cf6d3`, `236d933`, `a259c17` | e.g. +40 on 728 KRKP games, +0 overall | the terms stayed on their subsets | **we do this** (the narrow-item rule) |
| 40 | The hash entry fetched for the key predicted before the move is made | Berserk; Texel | Berserk 14 `TTPrefetch(KeyAfter(board, move))`; Texel 1.12 `tt.prefetch(pos.hashAfterMove(m)); eval.prefetch(...)` (code read) | Berserk +11.83 ± 5.49 with lazy accumulator updates, which had lost about 1 alone | stays | needs a cheap key-after-move |
| 41 | Work at a split point ranked by an estimated probability of being useful, from fail-high statistics by move number and node type | Texel | 2013 parallel search (`92cab5c` to `7800790`) | — | removed with that design (2017) | parallel only; the statistic itself was never used on one thread |
| 42 | Both a lower and an upper bound in one hash entry | Stockfish | a2f46446 (2012) | +2 for 70 lines | reverted | measured once, at one minute a game |

Not in the table because they spread to most engines and belong to the other readers: node share as a time factor (Koivisto, taken by all),
threat-keyed history (Seer through Koivisto), the absolute size of the correction as an uncertainty signal, fail-high returns blended toward
beta, the draw score from the node counter (Koivisto, Berserk, Weiss), the halfmove-clock factor (Texel 2014, then Stockfish, Weiss, Reckless).

---

## B. The ten best for us

### B1. Bolder cuts where nothing of ours is attacked (Koivisto; rows 1 and 2)
**What.** The side to move may cut by standing on its eval more easily when no piece of its own is attacked by a cheaper one.
**How (code read).** `enemyThreats` = number of the mover's pieces attacked by cheaper enemy pieces (pawn on anything, minor on rook or queen,
rook on queen), counted at every node out of check. Three readers survive in v9.0: the improving step of reverse futility counts only when
`enemyThreats == 0`; `depth == 1 && eval > beta + (improving ? 0 : 30) && !enemyThreats` returns beta; no null move below depth 5 under a threat.
**Observation that matters to us:** the form that left was the one that blocks the cut (`enemyThreats < 2`, removed at +2.11); what stayed is
"a threat cancels the *bonus*". Our `RFP_THREAT_GATE` is the blocking form ("no RFP while a piece is attacked by a cheaper one": −5.8 and −30.0,
`SEARCH-DEFECT-REGISTER`, node cost). So the half we played is the half Koivisto dropped.
**Why it worked there.** The log's clearest pair: improving in reverse futility passed only with the threat condition (#150).
**We have / lack.** Have: the improving step (`RFP_IMPROVING_PCT 100`, ungated), threats in the eval and in ordering, wrong-cut counting at equal
cuts (#342). Lack: nothing.
**Partner (cut + guard).** Guard = "improving counts only without a threat" (spends a little). Cut = the depth-1 rule, or a second margin step
when improving and unthreatened (saves). Our record has only a guard, in its harshest form. Evidence of dependence: Koivisto #150; Berserk's
`148 * (improving && !opponentHasEasyCapture)` (14 `Negamax`, code read). Test them as a 2×2, not one by one.
**Character.** A search part that reads a concept of the board. It is the first step toward the brief's point that no part of our search reads
the evaluation; kept honest, the count should come from what the eval's threat part already computes (inference: I did not check that it is exposed).
**Cheapest check.** Wrong reverse-futility cuts at equal cuts, split four ways by improving and by enemy threat.
**Closes it:** if the wrong-cut rate with a threat is less than 1.5 times the rate without, at rd 1 to 3, on two sets.

### B2. One colour's late moves reduced more (Koivisto; rows 18 to 20)
**What.** A flag carried through a subtree says which colour's late moves get one more ply of reduction.
**How (code read; the commit titles do not say this).** The reduction adds a ply when `sd->reduce` is set and the mover is not `sideToReduce`.
Every PV node (`pv = beta - alpha != 1`) rewrites the two flags for each of its moves, so they act only in the null-window subtrees that hang off
PV nodes: (a) under a later **root** move searched reduced, the **opponent's** late moves get the extra ply; (b) in the null-window re-search
of a later move that beat alpha in its scout, at any PV node, the side that **made** that move gets it; (c) the scouts of later moves at PV
nodes below the root, and unreduced root scouts, carry no flag; the flag set for a PV node's first move is overwritten by the PV child before
anything reads it. (d) `behindNMP`: under a null move the null-mover, and under any reduced move the **replier**, gets `lmr++`, applied
before the `if (lmr)` test, so it also turns an unreduced move (second move, winning capture) into a reduced one.
**Why it worked (reading).** (a) and (d) reduce the side that needs only one refutation: the move above was reduced or was a null move because
it is expected to fail, and the refuter's later alternatives rarely matter. It is the cut-node rule keyed by *what created the expectation*
instead of by alternating node type. (b) is the mirror: once a move has beaten alpha, its own side's later alternatives in the confirmation
search are the ones trusted less. Whether (b) and (c) are meant or fell out of the global flags, I cannot tell.
**We have / lack.** Have: `RootSide` as a template parameter (the side test is free), a root that already treats its first move apart, per-side
null-move gates (`NULLMOVE_CURDEPTH_MAXI` / `_MINI`), fractional reductions (`LMR_FRAC 2`). Lack: nothing but the flag.
**Partner.** Koivisto's own statement: the PV-wide form and B5 "both seem to lose, while together they gain" (#48). For us the cap
`LMR_RED_CAP 2` is the guard already in place; the flag is a bolder cut inside it.
**Character.** Asymmetric by construction, which the old min/max search was; a rule nobody else explains.
**Cheapest check.** A counter like #345's: for reduced scouts, the rate of beating alpha split by (mover is root side or not) × (under the first
root move / under a later one / behind a reduced move as replier). #345 found 0.20× for not-improving and still gained nothing from a whole ply,
so the test after the count is a fractional step, at equal time.
**Closes it:** rates within a factor 1.3 of each other in every split.

### B3. The share of work inside the tree as a second value of a node (Koivisto; row 9)
**What.** A fail-low node remembers that one move cost more than half of its nodes; next time that move is searched a ply deeper.
**How (code read).** At node exit with alpha not raised, `depth > 7`, `(nodes spent in this node) / 2 < nodes under the best-scoring move`:
store type `FORCED_ALL_NODE` (still an upper bound) with that move. On a later visit at a non-PV node: `if (hashMove == m && en.type > ALL_NODE)
extension = 1`. Two oddities: when the old entry was a cut node, the stored move is the old cut move while the share was measured on another
move; and `> ALL_NODE` also matches `FORMER_CUT_NODE`, which v9.0 never writes.
**Why it worked (reading).** In a node where every move fails, the scores are bounds and say little; the effort says which move came nearest to
holding. It is a singular test measured in nodes, paid for by work already done.
**We have / lack.** Have: node share at the root (time manager), a move list kept between visits with promote-to-front. Lack (not checked in
code): node counts per move inside a node, a spare state in the 16-byte entry.
**Partner.** The singular extension is the near neighbour, but they fire on different entries (singular on lower-bound and exact entries,
this on upper bounds), so they should add, not overlap (reading). No engine shows a dependence; no partner found.
**(idea) A cheaper first form for us:** no extension and no hash bit: at a fail-low node, move the costliest move to the front of the cached
list, as the cutoff move already is. Search results change only through order.
**Character.** Uses our own distinctive part (the kept list) and adds knowledge about a node besides its score.
**Cheapest check.** At fail-low nodes with rd > 7: how often one move holds more than half the nodes; and at the next visit where some move beats
alpha, how often it is that move, against the rate for the list's first move.
**Closes it:** the costliest move is the later best less than twice as often as the first move in the list, or the event is under 1% of such nodes.

### B4. A learned swing per move as the futility test before the move is made (Koivisto; row 3)
**What.** A 64×64 table holds the eval change last seen for a from-to move; a quiet move is skipped when even that swing cannot reach alpha.
**How (code read).** Written at the child: `MAX_IMPROVEMENT(from, to) = -staticEval - parent's eval` (overwritten each time; no side, no piece
in the key). Read in the parent: skip a quiet if `table + moveDepth * 68 + 100 + raw eval < alpha` at `moveDepth <= 7`. It reads the raw eval,
not the stored score.
**Why it worked.** A futility test with a margin per move instead of one margin for all, at no cost per move.
**We have / lack.** Have: an eval at every node (so the write is free), child futility that makes the move and evaluates, and the parked
parent form (`FUTILITY_PARENT`, S4). Lack: the table.
**Partner (cut + guard).** `FUTILITY_PARENT` is the cut with one blunt margin; the table is what lets its margin be small for dull moves and
large for moves that have swung before. Our eval is dear (about a quarter of the profile), so the saved make-and-evaluate is worth more here
than in a network engine (reading).
**Character.** The search learning something about what the evaluation does with a move; close to the brief's "signal + readers".
**Cheapest check.** Offline, at nodes where child futility is eligible: does the table rule agree with the real child test, and how many makes
would it save.
**Closes it:** agreement under 90% at the setting that saves 30% of the makes. Stockfish's gain table died in 2015: read that as a prior, not a verdict
(its use was ordering first, futility second; `e1404651`).

### B5. A reduced search repaired from inside (Koivisto; rows 16 and 6)
**What.** When the reply to a reduced move turns out to be singular, the child takes the parent's reduction back in place, and the parent skips its re-search.
**How (code read).** The parent passes `&lmr`; in the child, after its exclusion search fails low: `depth += *lmrFactor; *lmrFactor = 0`, then
the normal extension. The parent's `if (lmr && score > alpha)` then sees zero. The node cuts before the move loop were taken at the reduced depth.
Beside it, row 6: below depth 8 a stored cut move is extended without any test when the raw eval is 25 under alpha.
**Why (reading).** A forced reply marks the line as critical; a full-depth answer now is cheaper than a reduced one plus a re-search.
**We have / lack.** Have: the singular package with its isolated exclusion search (gen 7.14), `LMR_RED_CAP 2`. Lack: the channel upward.
**Partner (cut + guard).** Our cap is a blunt guard on every reduced move (it replaced the near-miss re-search at gen 7.9). This is a sharp
guard on few. The pair to test is "cap 3 with the repair" against "cap 2": the brief's point that a guard lets the cut go bolder. Koivisto: failed
alone, passed with B2's PV-wide form.
**Character.** Children informing parents; fits "the reduction carries the guard".
**Cheapest check.** How many reduced scouts reach a child deep enough for our singular test, how many of those are singular, and how often the
parent then re-searches anyway.
**Closes it:** under 0.5% of reduced scouts.

### B6. A conversion factor indexed by structure, above and below 1 (Texel; rows 24, 25; Ethereal row 29)
**What.** In rook endings the whole score is multiplied by a table indexed by how unbalanced the pawns are.
**How (code read).** One rook each, no other pieces, more than one pawn: `asymmetry` = files where only one side has a pawn + passed pawns of
both sides; `score * {71, 75, 110, 139, 136, 154, 158}[min(asym, 6)] / 128`. Stale pawns: the leader's score times `{114, 124, 129, 129, 132,
126, 106, 73, 41} / 128` by the number of files with its immobile pawns.
**Why it worked there.** It did not, in total (−0.6); on the 7,944 rook-ending games it was +10 at 99.9%, and it stayed ten years.
**We have / lack.** Have: winnability as a multiplier on the endgame share (`win_scale_adjust`), the calibration method of
`ENDGAME-PAWN-CAP-DESIGN-2026-12-22.md`, start sets by ending class. `WEAK-SPOTS-ACROSS-ENGINES.md` C.B.3 lists exactly this as missing ("any
rule that enlarges an unbalanced queenless ending ... the direction game 61 needs"). Our flat rook cap (`POT_V2_WIN_ROOKE −28`) was parked on
unreadable games (+13.9 ± 18.9, −2.8 ± 20.1).
**Partner.** The pawn cap (level in 4,000 ordinary games, never played where it fires): a scale-down and a scale-up on the same class, fitted
as one table, which is how Texel has it. Stockfish's space term shows the same shape: raising it and removing its cap each failed, together
they passed (`06175c60`).
**Character.** Ours already: the evaluation says how convertible an advantage is, not only how big.
**Cheapest check.** On labelled rook-ending rows: the realised worth of a claim by asymmetry bucket (0-1, 2-3, 4+), as the pawn-cap note did by pawn count.
**Closes it:** buckets within 0.15 of each other. If they differ: games only from rook-ending starts.

### B7. One interpolation axis per group of terms (Texel; row 23)
**What.** Pawns, minors, castling, queen, passed pawns, king safety, opposite bishops and outposts each fade between their own two material
limits, and the limits are fitted.
**How.** 1.07 `parameters.hpp`: pawns 1007 to 6415, passed pawns 776 to 2512, king safety 917 to 3564, and so on; the passed-pawn factor reads
the **opponent's** non-pawn material less half a knight per knight (`d910d15`). Eight factors live in the material hash entry.
**Why it worked.** Not measured alone. It is the part of Texel's evaluation that never changed until the network.
**We have / lack.** Have: a per-material cache (`EVAL_MAT_CACHE`), a threat term with its own two halves. Lack: a middlegame and endgame pair for
most terms (memory: it blocks a cluster of parked items).
**Partner.** The final retune; the hybrid fit would have to carry thresholds, which a gradient on a linear trace cannot (Texel fitted them by
search, row 32).
**Character.** A way to get what the missing pair would give without adopting the standard single phase.
**Cheapest check.** Residual of the fitted eval per term group in four material bands (Texel's own residual method, `93833ef`).
**Closes it:** slopes within ±20% across bands for every group: one phase would do.

### B8. A corpus drawn from the tree the search really evaluates (Texel; rows 36 and 32)
**What.** Positions are written out from inside searches, at random, instead of taken from the games played.
**How (code read).** One in 65,536 calls at the first ply of quiescence; each sample is later scored by a 100,000-node search; game positions
with the game result are mixed in at about 10%.
**Why it worked.** Not isolated. The stated aim: train on "the kind of position the search actually evaluates".
**We have / lack.** Have: a fit corpus from games with stress slices, SF18 labels, a rule that fit depth follows play depth. Lack: the sampler
(a few lines behind the existing diagnostic flag).
**Partner.** The final retune and its "giant diverse corpus". It also speaks to the finding that corpus fit is anti-correlated with Elo:
a game corpus holds what was played, the leaves hold what was *considered* (reading).
**Character.** Neutral; a method.
**Cheapest check.** Sample 100,000 tree positions at play settings, compare their make-up (imbalance, pending captures, king exposure, phase)
and the current eval's error by class with the fit corpus.
**Closes it:** same error profile by class on both: the tree holds nothing the corpus lacks.

### B9. Unpruned first iterations as what the pre-search supplies (Weiss; row 21, against Koivisto's row 22)
**What.** Weiss searches with no pruning and no reductions until 1/64 to 1/32 of the planned time is gone, "to find short tricks".
**How (code read).** `thread->doPruning` set at each aspiration loop: true when `elapsed >= optimalUsage / 64`, or `depth > 2 + optimalUsage /
270`, or in node-time mode; forced on at `optimalUsage / 32`. Every node cut, per-move pruning and LMR reads it.
**Why it worked there.** +8.2 / +1.1 in its time-scaled form; widened later at a small measured loss, on purpose.
**For us (reading).** Our pre-search is the same service paid every iteration: a full look at every root move one ply shallower, 23% to 40% of
the nodes. The root without it (R3) gains +17.2 in self-play and misses the SF18 rule (−2.33 pp); `ROOT_SEARCH_MODEL` A1 says the pre-search's
values matter on tactics. **(idea)** R3 plus a wide start: no pruning in iterations up to a small depth, or until a small share of the node
budget, as the "other angle" the root is waiting for.
**We have / lack.** Have: every knob. Lack: a gate that is not the clock, because our judges are node-limited and Weiss's gate is always on there.
**Partner (add + save).** R3 is the saver (−19% nodes), the wide start is the spender. Koivisto did the opposite (more reduction early, +4.44)
and Stockfish's 2010 form gave nothing at 5 minutes: the sign is not settled anywhere.
**Character.** Keeps the owner's idea (look at every root move properly) in a cheaper place.
**Cheapest check.** Equal-work WAC and STS at play budgets: R3 against R3 with the wide start.
**Closes it:** less than half of R3's tactical gap to today's root recovered, or more than 3% of the budget spent.

### B10. King safety tuned by games with the search, after a dry run of the tuner (Weiss row 37; Texel row 35)
**What.** Weiss put its three king-safety arrays into the same game-based SPSA as its search constants; Texel wrote a simulator of game results
to choose SPSA settings before spending games.
**How.** Weiss `17fe2e5`: attack power N/B/R/Q 35/20/40/80 and check power 100/35/65/65 became 36/22/23/78 and 68/44/88/92 by the last commit.
The game tuner moved weight from a rook's *attacks* to its *checks*.
**Why it matters to us.** In Berserk, Ethereal (until 2020) and Weiss the non-linear king danger stayed outside the eval fit. Ours was fitted
on a win-percentage target that is flat beyond about 4 pawns (`WEAK-SPOTS` C.A.1), and safe checks are small against the attacker count
(C.A.3). Games are the one target that prices a lost king. Block 3 found no lever that agreed between two runs of 12,800 games, so the
instrument's power must be known first.
**We have / lack.** Have: the SPSA pipeline, the levers (`KS_V2_ONSET`, `KS_V2_MAX`, `KS_V2_HALF`, `KS_V2_CHK_*`). Lack: the simulator.
**Partner (signal + readers).** King safety and the cut margins: a king term that grows changes which nodes reverse futility and futility cut,
so tuning it with the margins is the pair (our gen 6.4: threats in the eval turned `RFP_MARGIN 600` from −27 into +35).
**Character.** The king-safety weights are on the list of what is really ours.
**Cheapest check.** The simulator: with slopes of the size block 1B found, how many games until two runs agree on a lever's sign.
**Closes it:** more than the budget of a block; then king safety goes by single-lever matches from exposed-king starts.

---

## C. Families

Each family lists what was observed, then my reading of the general form. The readings are not findings.

**C1. "Can the static eval be trusted here?"** *Observed:* Koivisto's threat count (rows 1, 2), Berserk's easy-capture test, Texel's
`defenseMove` (5), the hash move's history as a gate on reverse futility (7), the last move's history (8), Koivisto's no-search singular (6: eval
far under alpha while a stored move once cut), and the size of the correction (shared). Each is one boolean or one number that widens or narrows
one cut. *Reading:* they are all estimates of one hidden quantity, the expected gap between the eval and the search at this node. No engine
builds that quantity once and lets every cut read it; each cut has its own private guard, added when it failed alone. General form: a per-node
**trust** value from several cheap sources (attacked pieces, a forcing last move, a quiet or missing hash move, the correction's size), and
margins written as `margin × f(trust)`. Our evaluation knows more than a threat count (pending exchanges, king danger, latent pressure); those are
candidate sources none of the eight has.

**C2. "Effort is a second score."** *Observed:* node share at the root for time (Koivisto, now everywhere), node share inside the tree for an
extension (9), root order by node counts (12), cutoff counts of the child (Stockfish, Reckless), Texel's usefulness probability for split
points (41). *Reading:* alpha-beta returns bounds for most moves, and a bound says "not good enough", never "how nearly". Nodes spent is the one
graded measurement the tree makes of every move, and it is thrown away except at the root. General form: each searched move returns (bound,
effort); effort orders the moves that only have bounds, marks the near-refutation at fail-low nodes, and could replace the move number as "how late".

**C3. "Who has to show only one move?"** *Observed:* Koivisto's side flags (18 to 20), its any-depth stored cut right after a null move
("the standard of proof required is different", #56), more reduction at expected cut nodes (all engines), Weiss's removed null-mover reduction,
our per-side null-move ply gates. *Reading:* expected node type alternates by ply and is lost at the first surprise; Koivisto instead remembers
the *event* (a null move, a reduction, leaving the PV) and which colour it put under the burden of proof, for the whole subtree. General form: a
"prover" colour handed down from the event that created the expectation; every reduction and move-count rule reads `mover == prover`. With
`RootSide` in the template this costs us nothing to carry.

**C4. "The reduction belongs to the line, not to the node."** *Observed:* Reckless's critical-chain length, laterality and parent's
reduction (13, 14), Koivisto's repair from the child (16), the depth change at node entry from the previous reduction and the two evals (Berserk
[fd4cc59, 17e2cfe], Reckless, Stockfish). *Reading:* a small state runs down the path (how much has been cut on this line, how long since it left
the first move) and, in one engine only, a channel runs back up. Reckless's removal of the move number (15) is the end of that road: "late"
is read from history and path, not from the index. General form: a per-line budget of reduction with deposits and withdrawals, instead of a
per-node formula with twenty terms.

**C5. "Scale, do not add."** *Observed:* Texel's factors on the whole score (24, 25, halfmove, opposite bishops as a share of the score so far),
the `(8 − pawns)²` scale (Stockfish, Weiss, Berserk, Koivisto), Ethereal's 144 (29), Stockfish's initiative that may only take away,
Ethereal's shelter inside the squared danger (28), Koivisto's phase scale on a network output (+7.57, #143). Stockfish's tropism passed squared
only after its linear form left (`6e66e7aa`, `bb58bc21`). *Reading:* two different things are scaled: **convertibility** (how much of the lead can
be cashed: structure, material class, the clock) and **context** (a weakness counts by what the opponent has to use it). Almost every engine has
convertibility only downward. General form: `eval = lead × convert(structure)`, with `convert` allowed above 1, and context terms living inside
the non-linear sums they modify. Nobody lets the *search* read `convert`; the one instance is Texel switching late-move pruning off in PV
nodes together with its queen-against-rook fortress rule (`e504885`, +11.8 together).

**C6. "Where the clock is, inside one search."** *Observed:* Weiss prunes nothing early (21); Koivisto reduces more early (22); Stockfish's 2010
reduction by thinking time lasted a week. Opposite signs, each passed at home. *Reading:* the early iterations do two jobs, ordering for
later ones (cheap is enough) and a safety net against what pruning will hide (wide is needed). Which pays depends on who else does the other job.
Ours has a third supplier, the pre-search, every iteration (B9).

**C7. "What a move will do, known before it is made."** *Observed:* the learned swing table (3), Stockfish's gain table and Reckless's
eval-swing history, new threats of the move (4), `defenseMove` (5), Koivisto's picker that after late-move pruning still hands out quiets
landing on a square from which the king can be checked (#89, +4.94), Reckless's "might give check" test. *Reading:* cheap predictors of the child's eval or
status, used so the move need not be made. They matter in proportion to the cost of make plus eval; that cost is high for us.

**C8. "Judge it where it fires, fit it where it lives."** *Observed:* Texel's subset results (39) and ten years of terms that never gained in
total; Reckless's special books and event-rate counts in commit messages; Ethereal's threats tunable only on unquiet positions (7ec4325);
Texel's fit through quiescence (32) and tree sampling (36); Weiss's king safety by games (37). *Reading:* one statement in three forms: a term
has to be measured on the distribution where it acts, whether that is a game subset, a kind of position, or the leaves of the search. We hold
the first form as a rule; the second and third are B8 and B10.

---

## D. Where the shared path looks like habit

1. **The reduction base `log(depth) × log(move number)`.** Entered Stockfish in 2010 as part of a series measured "+33" on 740 games (e2e360fc),
   no error bar. Ethereal, Berserk, Koivisto (`1.25 + ln d · ln m · 100/267`) and Weiss carry it. I found no test of the move-number factor alone
   until Reckless removed it in 2026 and **gained** (+3.2 ± 2.3). Texel never had it (steps of 1, 2, 3 plies by count, unchanged
   from 2013 to 1.12). Our own form already departs from it (`LMR_SHAPE 1`, `LMR_FRAC 2`, cap 2), and our index-keyed root schedule collapsed tactically (C4 in
   the root register). With a list that keeps its order between visits, our "move number" is not the quantity theirs is.
2. **The stored score as the node's eval, in its one form.** Stockfish: "+14" on 908 games in 2010, unchanged for 16 years; its own ablation
   says about 4 in the main search and 7 in quiescence. Weiss +10.8 / +12.1; Berserk and Koivisto no test. Reckless ran it for a year with no
   bound test at all, then rebuilt it with one for +6.1, and split it into two numbers with different readers that **no commit tests against one
   number**. So the idea is well supported and its form is not. For us it is about to be played (`TT-EVAL-DESIGN`); its partner question is
   whether correction history already covers the same nodes.
3. **"Improving" as a bare flag against two plies back.** Koivisto: passed in reverse futility only with the threat condition. Weiss: removed at
   −0.1 / −0.2, back after a tune at +1.7. Berserk: +12.48 at first, later gated on "no easy capture", the grandparent fallback dropped. Reckless:
   the flag replaced by a continuous value. Ours: alone +8.3 (95% −3.1 to +19.8), unresolved; in late-move pruning +0.7; in the reduction, more nodes.
4. **The singular test's geometry** (half depth, margin about 2 × depth, depth 8): Stockfish 2009, "no number", copied by every engine here.
   All measured gains since are on conditions around the test, never on the geometry.
5. **Check extension.** Everyone began with it. Stockfish "~2 Elo", out 2024; Reckless +2.3, out in a month; Berserk out inside a bundle taken at
   a loss; Texel five restrictions. Koivisto found the opposite of our form: removing the SEE guard gained +25.5 ± 10.2. Ours is on, with the guard,
   and four other forms are built and untested.
6. **Null-move verification.** Stockfish: neutral, kept for a zugzwang suite. Berserk: −0.68 / −0.24, merged. Koivisto and Weiss never had one.
7. **Killers and the counter move.** Reckless +2.1, then removed; Stockfish removed both in 2024; Weiss went from two killers to one. They were
   never measured alone in an engine with continuation history, except as removals that passed.
8. **One score and one bound per entry.** Two bounds were tried once (2012, +2, reverted for size). Nothing else was ever stored except the PV
   flag (2019) and Koivisto's forced mark.
9. **Reduce one ply when there is no hash move.** +6.7 to +9.4 in three engines (Berserk, Weiss, Koivisto) when it replaced the real search; Texel's author in 2025: it helps
   "when the hash pressure is low enough", and the real search "avoids bad move ordering"; Stockfish marks it as scaling poorly.

---

## E. The list

### Do next (checks before any games; each is a count or a calibration)
| # | idea, two sentences | who, gain, source | they had / we have | our record | group | size, retune, test | closes it |
|---|---|---|---|---|---|---|---|
| 1 | **B1.** Let the improving step of reverse futility count only when nothing of ours is attacked, and cut closer when that holds. The guard that survives elsewhere cancels a bonus; it does not block the cut. | Koivisto #150 +10.44 / +6.02, #101 +6.69, #125 +10.11; Berserk [c6881cd] | a threat count per node; we have threats in eval and ordering | blocking gate −5.8 / −30.0 (resolved for that form only); saving half untried | guard + cut, 2×2 | small; margin re-read after; wrong cuts at equal cuts, then games | wrong-cut ratio under 1.5 |
| 2 | **B2.** Carry which colour needs only one move, from the event that says so, and reduce that colour's late moves a fraction more. | Koivisto a3a412c8 (400 games), #35 +4.84, #79 +5.53, #136 +2.02 | global flags; we have `RootSide` and fractional reductions | untried | with B5 (Koivisto: only together) | small; no retune for the count | rates within 1.3× |
| 3 | **B6.** Rook endings scaled by pawn asymmetry, up and down, as one table with the pawn cap. | Texel `236d933`: +10 on 7,944 rook-ending games, −0.6 overall; Ethereal e9f0095 | a tuner through search; we have winnability and the calibration method | flat cap unreadable (±19); pawn cap level, never played where it fires | scale-down + scale-up, together | a table of 7; fit with it; subset starts | buckets within 0.15 |
| 4 | **B10, first half.** A dry run of the SPSA on simulated results before the next block. | Texel `6a28530` | — | block 3: no lever agreed between two runs | precedes every tune block | a script | — (it sizes the blocks) |
| 5 | **B8.** Sample the tree and compare it with the fit corpus. | Texel 1.12 sampler | own game archive; we have the corpus and labels | untried | before the final retune | a guarded sampler; no games | same error profile |

### Backlog (one line each, with what brings it back)
- **B3** node share inside the tree: when the hash entry gets a spare state, or as the list-order form at the next ordering stage.
- **B4** learned swing table: when `FUTILITY_PARENT` is reopened (S4).
- **B5** repair from the child: when `LMR_RED_CAP` is next questioned, together with B2.
- **B7** axes per term group: at the final retune, if the band check shows unequal slopes.
- **B9** wide start for the pre-search-free root: when the root returns (after block 3 closes).
- **B10, second half** (king safety by games): after the simulator says a block can resolve its levers.
- Row 6, the no-search singular extension: with the next singular retune (needs the raw eval beside the stored score, i.e. after tt-eval).
- Row 7 and 8, history of the hash move and of the last move as gates: after continuation history (`CONT_FORM`) is in production.
- Row 10, quiets in quiescence after a quiet stored move: when quiescence reads a stored move.
- Rows 13 and 14, path terms: at the next reshaping of the reduction; they are small and belong to family C4.
- Row 12, root order by node counts: with B9, as the tail order of a root without the pre-search.
- Row 34, `simplify`: before any de-duplication of the evaluation.
- Row 38, sign search over condition pairs: once the reduction has six or more conditions; our budget allows three or four pairs at most.
- Row 31, the hand-written evaluation kept for lopsided material: when our own network arrives.
- Row 30, a small learned pawn term inside the hand-written evaluation: owner's call; it bends "hand-written".
- Row 4, less reduction for a move that makes a new threat: with B1, as the same signal read by the reduction.

### Not for us
- **A reduction made of twenty additive terms** (Reckless head, Stockfish 19): each term is +1 to +3 at 100,000 games and a third are removed
  within a year. It needs their test budget and makes us more alike. Take the two ideas behind it (C3, C4), not the formula.
- **The dither on the reduction** (Reckless `0bf14a3`): a thread patch; −0.1 ± 1.0 on one thread.
- **Koivisto's "more reduction early"** (row 22): the opposite of B9, inert under node limits, and nothing at long control in Stockfish.
- **Merging near-misses into one patch** (Koivisto three times, Berserk, Stockfish "combo"): it selects lucky halves; our 2×2 rule is the better form.
- **Tuning the evaluation against the engine's own shallow search** (Ethereal 2017 to 2019): dropped by its author; our record says the same.
- **A 10-byte hash entry** (Berserk): it cost the endgame scores and clamped evals; our 16 bytes already took the memory gain.
- **Contempt by the opponent's name, the "materialistic" output, MultiPV** (Texel, Koivisto): not strength.
- **Koivisto's side flag in its re-search half** (B2, part b): it looks like a by-product of global flags and the first test was 400 games; test only
  the halves with a mechanism (a and d).

---

## F. What I could not settle

- **B2:** whether the re-search half and the missing flag in the scouts of later moves at PV nodes below the root are intended. The history
  report describes v2.0 ("under the first root move the root side's own late moves are reduced more"); in v9.0 that flag is overwritten before
  use, by my reading of the code, which nobody has run. The root form alone was never tested beyond 400 games.
- **B3:** whether storing the old cut move with a share measured on another move is intended; what the later widening (#154) really added.
  Whether our 16-byte entry has room, and whether our nodes store a best move today (the root document said no on 11-13; singular has shipped since).
- **B4:** the table keeps the last swing, not the largest. Whether a true maximum, or a key with the piece, was tried is not in the log.
- **B1:** whether our gain from improving in reverse futility depends on threats; whether the eval's threat part can hand a count to the search
  without new work. Both need the code.
- **B6, B7:** Texel's axes and factors were never measured alone in ordinary games; all evidence is subset results and survival.
- **B9:** Weiss's rule has never run under a node limit, and our outside judges are node-limited. That R3's miss against SF18 is tactical is my reading.
- **B10:** Weiss's king-safety move from attacks to checks came out of a tune of all constants; its own worth is not in the log.
- **Reckless:** the commit for the parent's-reduction term was not identified; laterality is reset at a null move (code read) and I did not
  trace other resets.
- **"Single":** rows 7, 11, 19, 30 and 40 turned out to have a second engine; others may too. The log cannot show who tried and failed.
- **Not read for this report:** Ethereal and Stockfish source (their rows rest on the history reports), `KING_SAFETY_MODEL.md`,
  `JUDGING-SEARCH-IDEAS.md`, the parked registers beyond three greps, our C++; PANEL-1 and PANEL-2 by instruction.
