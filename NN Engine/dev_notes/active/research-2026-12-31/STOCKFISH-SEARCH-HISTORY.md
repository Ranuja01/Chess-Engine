# Stockfish: how the search grew, sf_1.4 (2009) to sf_19 (2026)

Reading of 2026-12-30 for the brief in `README.md` (this folder). Scope: the search only. Sources: `E:\chess_data\engines\histories\stockfish\filtered\search_sf_*.txt`
(1.5 to 16 read completely; 17 to 19 skimmed: every subject line, about 30 commit bodies) and `src\<release>\src\search.cpp` of sf_1.4, 2.3, dd, 5, 8, 10, 11, 15, 19
(the node function's pruning, evaluation, extension and reduction parts; not the whole files). An eight-character hash is a commit; "sf_N search.cpp" is the code of
that release. Elo figures are quoted as the commit gives them. Until late 2010 a test was about 1,000 games at 1 minute a game with no error bar stated (a 1,000-game
match resolves about +-18 Elo at 95%, my arithmetic); from 2013 a test is an SPRT, quoted here as "passed [bounds]". **Selection:** the log holds what was committed.
A failed idea shows only when a commit message mentions it.

## 1. The short version

- **The hash score as node evaluation came in on 2010-01-01** (`refine_eval()`, 807844ea: +14 Elo, 908 games, no error bar) and its form has not changed since: take
  the stored score in place of the static evaluation when its bound points the right way (lower bound above the eval, or upper bound below it). sf_2.3, sf_5, sf_11,
  sf_15 and sf_19 search.cpp all carry the same test. Their own ablation in sf_15 puts it at "~4 Elo" in the main search and "~7 Elo" in quiescence (comments in
  sf_15 search.cpp, from 88f17a81, 20,000 games each, +-1.8). It arrived in the same four weeks as "evaluate fully at every node" (+12, dba072c4) and a retune of the
  null-move and razoring margins that the better evaluation allowed (+12, e817a55b).
- **By their own ablations the search is carried by three blocks**: pruning of late moves at shallow depth ("~170 Elo" in 2018, "~200" in 2020), late move reductions
  ("~200" in 2020) and singular extensions ("~60" then "~70"). Child futility pruning is "~30" then "~50", null move "~40", ProbCut "~10", razoring "~2" then "~1",
  internal iterative deepening "~2" then "~1" (comments in sf_10 and sf_11 search.cpp; e408fd7b, 114ddb78).
- **The worth of a part moves when its neighbours move.** Child futility pruning went from ~30 to ~50 between 2018 and 2020 with identical code: "the value of early
  futility pruning increased significantly due to changes elsewhere in search" (114ddb78).
- **Extensions shrank to one, then grew inside that one.** sf_1.4 had six kinds (check, single reply, pawn to 7th, passed pawn, pawn endgame, mate threat). By
  2013-09 only the check extension and the singular extension were left, each removal at about +0 to +2 (56774fff, bc6faf63). From 2019 everything new was attached
  to the singular test: multi-cut (2019-01), negative extension (2021-09), double (2021-04), triple (2024-02) extension. The check extension, "~2 Elo" since 2018,
  went in 2024-02 (96837bc4).
- **They did pair adding and saving nodes, but only late and in one place.** The singular test spends one half-depth search and returns one of three things: extend
  the hash move, cut the node (multi-cut), or search the hash move shallower. The same pairing appears after a reduced search: deeper re-search after a big fail
  high, shallower after a narrow one (c228f319, 219fa2f0). Before 2019 additions and savings were separate patches.
- **Old parts were removed when a newer one covered them**, usually at "no measurable loss": follow-up moves, the second counter move and the gain table within
  months of counter-move history (2015); internal iterative deepening by a one-ply reduction (2020, after the network); razoring after 11 years (2020, back in 2022);
  killers and the counter move after continuation history had grown for nine years (2024).
- **The network changed the search at once**: within three weeks of 2020-08-05 futility pruning was widened three times, null move retuned, IID and the "history
  bonus on the eval" removed, one extension brought back (910f779e and neighbours). The last search tuned for a hand-written evaluation is the tag SF_Classical of
  2020-07-31 (named in ed436a36); sf_11 (2020-01) is the last release of that line.
- **Tuning of constants brought little per run and only at long time controls.** Hand tweaks until 2018; SPSA runs over many constants from 2019, 200,000 to
  1,000,000 games each. The first one passed at 60+0.6 and failed at 10+0.1 (8152a74a); from 2022 the tunes are run and tested at 120+1.2 or longer and routinely fail
  the short test (5eeb96d0, 472e726b, f030a1c5). Where a number is given it is +0.6 to +3.4 Elo at the long control (84b1940f, eaf2c820, 06186b78).
- **Things that passed their tests were taken out again for reasons no game test showed**: a search that hung at fixed depth (5928cb2b), half the mates found
  (dabaf222), search explosions (955edf1d), zugzwang positions (b534176d), a failed test at 180+1.8 (bb56779c), five patches at once after a regression test (6ccb1cac).
- **The root has had no machinery of its own since 2011**: the same move picker and node function as everywhere else (ce24a229, 79b1a741), a small aspiration window
  re-searched at the same depth (c83fd08f, 2010), and time decided by best-move stability, a falling score and, from 2024, the share of nodes on the best move.
- **Early numbers are not reliable.** Of the gains reported from 1,000-game tests in 2009 and 2010 several were reversed by longer tests: IID with a shallow hash
  move "+15 !!!!!!!" then "very bad at 5s, 30s and 1 minute" (2ea323ae, d9a8dd0f); LMR by thinking time +16 then nothing at 5 minutes (7618ee2d, 2a141235).

## 2. Timeline

Dates are the last search commit before the tag, to the month. "Gain" quotes the commit. No release states its own rating jump in the search log; the few
master-against-old-release figures that appear are in the last column.

| release | date | added | removed | measured gain of the biggest items | rating statement in the log |
|---|---|---|---|---|---|
| 1.5 | 2009-10 | LMR at the root; LMR from depth 3; null move with dynamic R | "last seconds noise" option | root LMR +18 (2,000 g, dad632ce); LMR in PV +17 (601 g) | none |
| 1.6 | 2009-12 | singular extension by exclusion search (16acf577); IID at non-PV nodes; formula futility margins | history counters | evasion ordering +19; insert_pv off for singular +28 (d0b8bc5f) | none |
| 1.7 | 2010-04 | refine_eval (hash score as eval); full eval at every node; logarithmic LMR; new aspiration loop; negative history; gain table | quick_evaluate | LMR series +33 (740 g, e2e360fc); aspiration 1149-953 (c83fd08f); refine_eval +14 | none |
| 1.8 | 2010-07 | LMR re-search at intermediate depth; one search() for PV and non-PV | null value stored in TT (in and out) | "push the LMR pedal" +12 (3,000 g), +10 at 10 minutes (8e269d78) | none |
| 1.9 / 2.0 | 2010-10 / 2011-01 | new time manager; SEE pruning of all losing moves at low depth; selective checks in qsearch | NullMoveMargin; LMR intermediate re-search | SEE pruning +17 +-6.2 (55297064) | none |
| 2.1 | 2011-05 | ProbCut (2e8998ea); TT cutoffs in PV nodes; killers at root | recapture extension; mate threat extension; singleEvasion; gain ordering | TT in PV +8 +-3.6; ProbCut +6 +-5.4 | vs 2.0.1 "+10 after 4K games ... +21 after 14K" (6a19f583, with permanent PV entries) |
| 2.2 / 2.3 | 2012-01 / 2012-09 | extended ProbCut; root through the normal move picker; split at root | all non-PV extensions but checks; mateKiller; update_gains in qsearch | ProbCut +7 +-4.2 (fca0a2dd); split at root +13 +-5.2 | none |
| 3 | 2013-04 | deeper SEE pruning; null verification from 12 plies; fishtest and SPRT | threat extension; "further push singular"; eval cache; upper+lower TT bounds | SEE prune depth +9.6 +-6.8 (10429dd6) | vs 2.3.1 +16.6 +-4.8 at 60+0.05 (d2eeef89, 2013-03) |
| 4 | 2013-08 | counter moves; cut-node reduction; "improving" in move-count pruning and LMR | - | all "passed" without bounds printed | none |
| dd | 2013-11 | history < 0 reduces half a ply more; hash score for stand pat; singular in PV at 8 plies | every extension but check and singular; eval margin | PV-stable time +5.2 +-2.8 at 120+0.05 (e6482b7d) | none |
| 5 | 2014-05 | follow-up moves; history update on TT hit; razoring drops to qsearch | threat move; easy move; asymmThreshold | passed [-1.5,4.5] / [0,6] | none |
| 6 | 2015-01 | escape-capture reduction; quiet ttMove in qsearch; accurate PV; futility in PV nodes | half plies; TT cutoffs in PV nodes | half-ply removal +3.8 +-3.1 STC | master vs DD +54.7 +-2.1 at LTC (adeded29, 2014-06) |
| 7 | 2016-01 | counter-move history; history gravity; history pruning; Lazy SMP; new easy move | follow-up moves; 2nd counter move; gain stats; LMR intermediate re-search; killer and countermove LMR conditions | cmh +7.3 +-3.3 at 7 threads (13c11f40); easy move +8.2 +-3.0; Lazy SMP +44.8 +-7.6 at 20 threads | none |
| 8 | 2016-11 | LMR graded by history sum; follow-up histories; from-to history; LMR on captures; SEE pruning to depth 7-8 | PV re-insert into TT | passed [0,5] twice each | none |
| 9 | 2018-01 | capture history; verification with null move disabled for part of the subtree; moves skipped in the picker; in-tree repetition as draw | HistoryStats (piece-to); easy move | contempt 40 vs SF7 +30 (be382bb0) | none |
| 10 | 2018-11 | Elo figures in code comments; ProbCut with qsearch pre-test; cycle detection; statScore mixed into the eval; depth cut after root fail high | razoring above depth 1; skipEarlyPruning | combo of yellow tunes +3.0 [0.3, 5.7] LTC (b5581b77) | none |
| 11 | 2020-01 | multi-cut; ttPv flag; 6-ply continuation history; SPSA and Bayesian tunes; small extensions (castling, last capture, passed push, shuffle) | ONE_PLY; shuffle extension; NMP material threshold; explicit move-count pruning | passed [0.5,4.5] / [0,3.5] | none |
| 12 | 2020-09 | the network (+92.8 +-2.1 STC, 84f3e867); IIR; low-ply history; capture-history pruning; futility for captures; qsearch pruning | IID; passed pawn extension; history bonus on the eval | network +92.8 | none |
| 13 | 2021-02 | static-eval-difference history; reductions by best-move changes | razoring; castling extension; capture futility; killer bonus | passed {-0.25,1.25} / {0.25,1.25} | none |
| 14 | 2021-07 | double extension; LMR may extend; ProbCut in check | check extension (back at once, narrower); Tempo; Contempt; breadcrumbs; many LMR rules | "double extensions are worth about 10 Elo" (559942d6) | none |
| 15 | 2022-04 | negative extension; post-LMR deeper search; delta/rootDelta reductions; history in futility; razoring back; 1M-game tune | ttHitAverage; low-ply history; capture extension; capture-history pruning | VLTC tune +3.4 +-1.8 at LTC (84b1940f) | none |
| 16 | 2023-06 | cutoffCnt; deeper/shallower re-search; IIR by 2-4; VLTC tunes | trend; complexity terms; nmpColor; threatened-piece reduction | "do more singular" -2.5 +-1.7 STC, passed 180+1.8 (78532af9) | none |
| 17 | 2024-09 | correction history (pawn key, 2023-12-31); pawn history; triple extension; node-effort time; BAD_QUIET stage | check extension; killers; counter move; refutation stage; QS checks stage | passed <0,2> / <0.5,2.5> | none |
| 18 | 2026-01 | non-pawn, minor and continuation correction histories; fractional LMR; root/low-ply history | material and major correction histories; move-count pruning in search.cpp | passed <0,2> / <0.5,2.5> | none |
| 19 | 2026-09 | followPV flag (no IIR, no quiet shallow pruning on the old PV); multi-cut correction update; seekMate | completedDepth condition; second razoring number | passed <0,2> / <0.5,2.5> | none |

## 3. What came in, by subsystem

**Late move reductions.** sf_1.4: one ply, for quiet non-killer moves after a fixed move count, re-search on fail high (sf_1.4 search.cpp, `search()`). 2009-07:
horizon 3 plies (+8, +17 in PV); 2009-08 at the root (+18). 2010-01: table `log(depth) * log(moveCount)` (series +33, 740 games, e2e360fc); 2010-04 bolder
(+12 / +10, 8e269d78); 2010-07 "find balance between 1.7 and 1.8 reductions" -2 and kept "because it is a pruning reduction patch" (05c54426). 2013-06: one ply more
at expected cut nodes (4bebb15e); 2013-08: more when not improving (fff6b9f0); 2013-09: half a ply more when the move's history is negative (d7f5f15d; sf_dd
search.cpp). 2016-01: graded by the history sum (74e2fa97; sf_8 search.cpp: `r - history / 20000`, history = butterfly + three continuation tables + from-to
- 8000), comment "~30 Elo" in sf_10, sf_11 and sf_15. 2016-08: captures reduced (8493c8c6). 2017 to 2019: statScore of the previous ply, ttPv, singular result,
TT-move-is-capture, cut-node terms, each "~0 to ~10 Elo" in the comments. 2021: negative reductions allowed, so the reduced search can be deeper than the
normal one (3dfda1b2). 2021-12: by `delta / rootDelta` (0a318cdd). 2022: cutoffCnt of the child (a32d2086). 2024-10: fractional (cc5c67c5). sf_19:
`reduction()` = table - delta * 577 / rootDelta + not-improving term, then about twenty additive terms in 1/1024 ply (sf_19 search.cpp, `Worker::reduction`).

**Pruning of late moves at shallow depth** (their largest block). sf_1.4: a quiet move past `2 + depth` moves is dropped if its history says so
(`ok_to_prune`), below 7 plies. 2010-07: move-count limits made much milder (4,5,5,5,7,7,11.. -> 4,5,7,9,12,15,19..) for +3 +-3.8 (3fd00798). 2010-11: all moves
losing material by SEE pruned at low depth, +17 +-6.2, "one of the biggest increases ever" (55297064); depth raised twice in 2013 (+9.6, +2.9). 2013-07: fewer
moves allowed when not improving (5ee16a18). 2015-10: pruning by negative history and counter-move history (4eca981e). 2016: SEE threshold growing with depth
squared (95ad2b51), also for captures and checks at very low depth (38428ada). 2017-03: quiets skipped inside the move picker once the count is reached
(352bd6f5). 2020-04: capture history pruning, capture futility (both later out, back, simplified). sf_15 comment: the block "~98 Elo" (with the network; "depth
conditions are important for mate finding").

**Child futility pruning (static null move, reverse futility).** Present by sf_3 (15663574 calls it "static null pruning"); in sf_2.3 search.cpp as Step 7 with
`refinedValue - futility_margin(depth, 0) >= beta` below 4 plies. 2013-11 unified with parent futility at depth < 7, linear margin (eed508b4). 2016-07: own margin
(85924db4). 2018-03: margin by improving (65c3bb85). 2019 to 2020: tuned (18279b24, 443787b0, 4901218d). After the network: deeper and wider at once (dc5af66e,
910f779e). sf_19: depth < 19, margin from depth, improving, opponentWorsening and the size of the correction; returns a blend of beta and eval; not at ttPv nodes;
only without a quiet hash move (sf_19 search.cpp Step 9).

**Razoring.** In sf_1.4 below 4 plies with two margin tables. 2010-01 raised and extended to depth 1 after the full eval (e817a55b, d4575941). 2014: drop to qsearch
at depth 1. 2018: cut to depth 1 (5d57bb46), depth 2 back with a second margin (94abc2a0), depth 1 for all node types (348cd5ed); "~2 Elo" then "~1 Elo". Removed
2020-12 "has become ineffective" (8ec97d16). Back 2022-02 (4d3950c6). sf_19: `eval < alpha - 482 * depth * depth` -> qsearch.

**Null move and its verification.** sf_1.4: R = 3 or 4, margin gate, verification search at depth >= 6, and a "threat move" read from a failed null search.
2009-11 / 2010-01: R by value and by depth (+5, +9). 2010-04: storing null results in the TT and the zugzwang fixes around it all reverted (+5 for the revert,
65c2715d). 2013-04: verification only from 12 plies (+2.6 +-2.0). 2014-02: verification removed, passed [-4,0] twice, reverted four days later "as verification is
useful in many zugzwang positions" (399968f1, b534176d). 2016: static-eval gates (ade3bb9a, 76971d8a). 2017-12: verification = the same search with null move
switched off for the side to move down to a ply limit (b53239d6; zugzwang suite 33/37 against 31/37, 1b645919). 2018: gated by the previous move's statScore.
2023: the colour condition removed "no benefit, neither in game play nor for zugzwang test positions" (f66c3627). 2024-07: only at expected cut nodes (c8d8e362).
"~40 Elo" (2018, 2020), "~22" (sf_15).

**ProbCut.** 2011-04 for bad captures (+6 +-5.4), 2011-05 for any move that leaves a good capture, placed after null move (+7 +-4.2). 2018: a qsearch pre-test before
the reduced search (71cc01c2, b2961ade, "from Ethereal"), margin by improving. 2020: skipped when the hash entry already says it will fail (0e51ff10), reads and
writes the TT (5e91c5dc). 2021: a form for check evasions (7c30091a). "~10 Elo" (2018, 2020), "~4" (sf_15).

**Singular extension and what grew around it.** 2009-11-21: "only move extension based on exclusion search" (16acf577, no number). First months: margin 0x64 -> 0x20
(+6), IID at non-PV nodes enabled "to increase the opportunities of doing an exclusion search" (+2, 0b9b3465), PV re-insertion into the TT stopped so the entries
it needs survive (+28, 893 games, d0b8bc5f). sf_2.3 form: depth >= 8 (PV) / 6, lower-bound entry within 3 plies, `rBeta = ttValue - depth`, search depth/2, extend
one ply. A further half ply (+8 at 60"+0.05, 4c91dbc2) was reverted in the 2013 regression hunt. 2017: no check extension if the singular test ran and failed
(30c58320). 2019-01: multi-cut (f69106f7); 2019-05: less LMR for the other moves after a singular hash move (7df832fe). 2020: margins and depth differ at former
PV nodes. 2021-04: double extension when far below the margin (33a858ea), limited after a search explosion (559942d6, 73018a03, 9083050b). 2021-09: reduce the hash
move by two in place of the multi-cut return (919da65d); 2022-04 and 2023-03: more negative extensions (e1f12aa4, 39da50ed, a48573e1). 2022-02 onward the long
time control tunes keep lowering its margins ("much more singular/double extensions", 84b1940f; 78532af9). 2024: triple (f2b6b5cf), quadruple in and out three
times. sf_19: depth >= 6 (+1 at ttPv), `singularBeta = ttValue - (59 + 66*(ttPv && !PvNode)) * depth / 63`, extension 1 to 3 by two margins built from
PvNode, capture, hash-move history and the correction size; multi-cut returns the value and feeds the correction history; else -3 when the hash score is at or above
beta or at a cut node (sf_19 search.cpp Step 16, with the comment "(*Scaler) higher singularBeta and lower extension margins scale well"). Worth: "~60" (2018), "~70"
(2020), "~58" (sf_15). Its gain did not depend on time control where child futility's did (114ddb78).

**Other extensions.** sf_1.4: six, each with PV and non-PV UCI values. Checks only if SEE >= 0 (+4, 10k games, 221f41c2). Removed: recapture and mate threat
(2011, +1, +2), all non-PV ones but checks (2011-12, +0 +-4), all but check in PV too (2013-09, +1.2 +-2.0 / +1.1 +-1.8). 2018 to 2020 a second generation of small
ones: castling, passed push that is a killer, shuffle, last capture, late irreversible move; all gone by 2021-04. Third generation 2021 to 2024: captures at PV and
cut nodes (3 months), quiet hash move (c115e517 removed), recapture (863a1f2b), pre-qsearch hash move at PV (836154ac).

**Internal iterative deepening -> reduction.** sf_1.4: PV nodes only. Non-PV in 2009-12 for the singular test. Depth formula `depth - 2 - depth/4` +4.1 +-3.1
(7d42d02e). Margin 256 -> 128 (62937d10), then for every deep node without a hash move (d6252ef2). "~2 Elo" then "~1 Elo". 2020-08-21: replaced by "reduce depth
if the position is not in the TT" (e64b9572); taken out at PV (95b8f3f8), back for all nodes a week later (d90d893b); cut nodes 2021-09 (30fdbf43); by 2 to 4 in
2023; less aggressive again in 2025 (8b32e482, 40e0486d); sf_19: one ply at depth >= 6 for non-all nodes without a hash move, never on the previous PV, comment
"(*Scaler) making IIR more aggressive scales poorly".

**Move ordering and history.** sf_1.4: hash move, captures (MVV/LVA then SEE for losers), killers, quiets by history + piece-square term. 2009-12 to 2010-02:
history decremented on failure (+11), allowed negative (+12), quiets by history only (+4). 2013-05: counter moves (passed in 2,803 and 2,862 games). 2014-01:
follow-up moves. 2015-03: counter-move history (13c11f40), then stat updates at PV nodes, in check, on TT hits; penalties for a refuted hash move; "history
gravity" (7f300a76). 2016: follow-up histories at 2 plies (a273b6ef) and another level (ec6aab01), from-to history (b3525fa9). 2017-11: capture history (4bc11984).
By sf_11 the keys are plies 1, 2, 4, 6 (sf_11 search.cpp `contHist[]`; the 6-ply one is c2fb0ff7, 2019-02), separate tables for in-check and capture (2e96c513, 80d59eea). 2020: low-ply history
(out 2021, back 2024 as root history), static-eval-difference bonus (be7a03a9). 2022: bonus for moving an attacked piece to safety, "a mix of Koivisto's threat
history and the LMR rule that was simplified away" (08e0f52b). 2023-10: pawn-structure history (b0658f09). 2024: BAD_QUIET stage; killers and counter move out.
Stat bonus: `d*d + d - 1` (2015), capped at 2000 from depth 8 (2021; the old formula fell to 73 at depth >= 15, 54a98993).

**Correction history.** 2023-12-31, pawn-structure key, from Caissa: learns the difference between search result and static eval, skips fail highs by captures,
weight linear in depth, at most 32 internal units of correction (b4d995d0). 2024-08 to 2025-01: material (out in 7 weeks), major (out in 4 months), minor,
non-pawn per side, continuation (2 plies, later 4). Then used beyond the eval: in LMR (e7e78aa0), in extension margins and futility margin (sf_19 search.cpp),
updated on a successful null move (0c797367, removed 4151c06b) and on multi-cut (218c74ec). The TT keeps the uncorrected eval and the correction is applied on read
(sf_19 search.cpp Step 5; 0fbad56c).

**Use of the hash table.** Static eval stored in the entry before sf_1.5 (342c8c88 removes an assert about it, 2009-07). Hash score as eval: 2010-01 (above);
"use TT refined value to stand pat" in qsearch 2013-10 (984ee9d0); qsearch futility base = min(hash score, static eval) in 2023 (5c2111cc). A separate eval cache
measured -9 against keeping the eval in the TT and was reverted (3cf64717). Storing both an upper and a lower bound: +2 for 70 lines, reverted (a2f46446). TT
cutoffs in PV nodes: in 2011 (+8 +-3.6, b366c7dc), out 2014 for an exact PV (4739037f). Entry refreshed after a cutoff (+4). Replacement value = depth - 8 * age
(9dbb3ae8). 50-move guard on cutoffs (bae019b5). 2018: the static eval used for pruning shifted by the previous move's statScore (96c3a1f2, f3b8a699; in sf_11
search.cpp as `evaluate(pos) + bonus`, only when the position is not in the TT), removed two weeks after the network (1c0b7bdf). 2023 side note: reading static
evals from the TT while "optimism" changes them over time "did lose about 13 Elo" (8d3457a9). sf_19: no cutoff unless the position after the hash move agrees
(6e9b5af0), cutoff at depth <= 4 only at the expected node type.

**Quiescence.** Checks at the first ply; hash move never SEE-pruned (+17); evasions with negative SEE pruned (+10); equal-SEE captures pruned (+8, 91a27663);
recaptures only below a depth (72760c05); quiet hash move allowed (2014); move-count and continuation-history pruning (2020); checks stage removed 2024.

**Root and aspiration.** sf_1.4: window from depth 6, delta from the last two score changes, a separate root function, "Problem" flags, easy move by a 0x200
margin at depth 1. 2010-01: small window, fail highs and lows re-searched at the same depth (1149-953 and 656-545, c83fd08f); slower widening (+~5). 2011: the root
loses its special cases one by one (a44f7914, 79b1a741, ce24a229); max delta 24; fixed delta 16 by 2011-12 (852d45a6). 2013-06: centred on the last score. 2014:
depth-dependent delta passed and was removed in 12 days as "TC dependent"; the unviolated bound moved to half window (3d2aab11). 2018-10: after a root fail high
the next try is one ply shallower (081af908). 2019-10: delta grows with |score|. 2021-11: centre = running average of the root move's score (a0259d8a). sf_19:
`delta = 5 + threadIdx % 8 + |meanSquaredScore| / 10193`, widening by 47/128, depth cut by the fail-high count (sf_19 search.cpp, `iterative_deepening`). Root LMR:
in 2009; "no LMR for the first four root moves" 2019-05, by a best-move counter, more unless a fail low threatens, all simplified by 2020-08 (a8bbaa17).
No release has a pre-search at the root; the nearest things are IID (PV nodes, 2009 to 2020) and the depth-1 full scoring of root moves (retired bc6a6e04, restored
for a crash 25b4d0c1).

**Time.** 2010-07 new manager (c0616d77). 2013: move faster when the PV is stable, more when the best move changes (+5.2 +-2.8 at 120+0.05); emergency time +24 at
5 seconds a game. 2014: easy move retired, "stop if the iteration takes too long" (+4.3 at 40/30). 2015: easy move from PV stability across moves (+8.2 +-3.0),
"would not work without accurate PV". 2016: less time when the score did not fall (+5.4 +-2.9 STC, +2.4 +-1.4 LTC). 2017: easy move replaced by a stable-best-move
factor. 2018: SPSA tune of the time constants; "extra thinking before accepting draw PVs" removed with the note that time management drifts as search gets more
stable (d71adc5b). 2020: two plain equations (c6ce612f); same depth again when 60% of the time is used (69204f07). 2024-02: scale by the share of nodes on the best
move, "idea from Koivisto" (bf2c7306). sf_19: `optimum * fallingEval * reduction * bestMoveInstability * highBestMoveEffort`.

## 4. Taken out, undone or simplified

| what | in | out | stated reason | came back? |
|---|---|---|---|---|
| null move inside the move picker | 2009-08 | 2009-08 (days) | -2 against the standard (e9de96f0) | no |
| "evaluation drift" (+15, +14, +19 in ~900-game tests) | 2009-09 | 2009-09 (5 days) | "not clear if it helps and, especially, how" (e145c0d3) | no |
| null value stored in TT + zugzwang fixes | 2010-04 | 2010-04 | +5 for the revert, "we can remove a lot of code" | no |
| LMR by thinking time | 2010-03 | 2010-03 (7 days) | nothing at 5 minutes a game | no |
| LMR re-search at intermediate depth | 2010-05 | 2010-12; again 2013-12 to 2015-05 | "does not seem to improve anything" | 2021 on as deeper / shallower re-search |
| gain table (ordering, then futility) | 2010-01 | ordering 2010-06 and 2011-04; all 2015-05 | "practically useless"; "a die hard idea" | 2020 as static-eval-difference history |
| recapture, mate threat, single evasion extensions | Glaurung | 2011-01 to 2011-04 | "a lot of totally useless code" (+0 to +2) | recapture 2023 |
| non-PV extensions but checks | Glaurung | 2011-12 | +0 +-4 | passed-pawn push 2019 to 2020 |
| threat extension | 2012-12 | 2013-01 (8 days), restored, removed 2013-02 | re-test +0; regression hunt | no |
| eval cache apart from the TT | 2012-12 | 2012-12 | -9; the +18 seen first was a test-framework bug | no |
| threat move / connected moves | Glaurung | 2013-12 | +0.6 STC, +3.0 +-2.0 LTC without it | 2022 threat-aware ordering |
| null verification | Glaurung | 2014-02 for 4 days | Elo-neutral, but zugzwang positions | kept; new form 2017 |
| easy move (four forms) | Glaurung | 2014-01; 2015-03 form out 2017-11 | simpler rule as good | as stability factor |
| half plies | Glaurung | 2014-09 | +3.8 +-3.1 without | fractional LMR 2024-10 |
| TT cutoffs in PV nodes | 2011-01 | 2014-11 | exact PV wanted; neutral | no |
| follow-up moves, 2nd counter move | 2014-01, 2013-05 | 2015-03, 2015-04 | passed [-3,1] after counter-move history | follow-up as history 2016 |
| HistoryStats (piece-to) | Glaurung | 2017-01 | passed [-3,1] with from-to and continuation tables in | no |
| depth-dependent aspiration delta | 2014-03 | 2014-03 (12 days) | "TC dependent ... ugly and ad-hoc" | by score 2019, by variance later |
| reductions "0.88*depth+0.12" | 2018-07 | next day | failed 180+1.8; -1.8 +-2.1 at LTC | no |
| shuffle extension | 2019-03 | 2019-11 | hang at fixed depth; later "SF solves these without it" | no |
| five patches (three in search) | 2020-01 | 2020-01-30 | regression test negative; bounds tightened | no |
| IID | Glaurung | 2020-08 | replaced by a reduction, after the network | no |
| statScore bonus on the eval | 2018-08 | 2020-08 | passed [-1.5,0.5] after the network | history inside futility 2021 |
| razoring | Glaurung | 2020-12 | "has become ineffective now" | 2022-02 |
| castling extension | 2018-11 | 2020-09 | simplification | no |
| capture futility pruning | 2020-04 | 2020-10 | simplification | 2021-12 |
| breadcrumbs (thread coordination) | 2019-07 | 2021-05 | "not to bring any strength anymore" | no |
| Tempo; Contempt | 2011; 2017 | 2021-05; 2021-06 | the network knows the side to move; "nothing really worked" | optimism 2021-11 |
| check extension | Glaurung | 2021-05, back 2021-05, out 2024-02 | "seems not to bring any strength" | no |
| futility depth limits | - | removed 2021-07, restored 2021-08 | mates found at 1M nodes 2427 -> 1246 | - |
| ttHitAverage ("exploration rate") | 2019-11 | 2021-10 | tweaks to keep it all failed | no |
| low-ply history | 2020-02 | 2021-12 | "after capping stat bonus no longer useful" | 2024-10 |
| "mix alpha and statScore" | 2022-10 | 2 days | mate finding | no |
| doEvenDeeperSearch | 2022-12 | 10 days, back with a guard, out 2023-11 | search explosions with tablebases | no |
| killers, counter move, refutation stage | Glaurung, 2013 | 2024-07 | passed <-1.75,0.25>; a negative history fill compensates | no |
| material, major correction history | 2024-08, 2024-09 | 2024-10, 2025-01 | simplification | no |

## 5. Worked only after something else

Evidence is the commit text unless marked.

1. **Better node eval, then margins.** Full evaluation at every node (+12, dba072c4, 2010-01-05) was followed five days later by "now that we use a more accurate
   static evaluation try to avoid useless null searches when we are well below beta, and for the same reason increase a bit the razoring" (+12, e817a55b), and by
   razoring at depth 1 "based on exact evaluation" (d4575941). refine_eval went in four days before the full eval; its stated purpose was "the null search conditions
   and chosen reductions to be more accurate".
2. **Singular extension needed a hash move and a surviving entry.** Non-PV IID was switched on only to feed it (+2, 0b9b3465); stopping the PV re-insert that
   overwrote its entries gave +28 (d0b8bc5f); "past SE information" tricks to cut its cost were found harmless and reverted (cf4c28ff).
3. **Hash table before singular before multi-cut before negative extension**: each uses the previous one's search. Multi-cut is the excluded search failing high
   on beta (f69106f7); the negative extension is the case in between (919da65d); "now that the multi-cut condition is safer, we can avoid the cost of the
   sub-search" (67384130).
4. **Double extensions needed a brake.** In 2021-04 (33a858ea); two months later a position that never finished; a per-line limit, then a running-average detector,
   then a simpler limit (559942d6, 73018a03, 9083050b). The same for the deeper re-search after LMR (955edf1d, 39af98c8).
5. **Counter-move history made its predecessors removable**: follow-up moves 16 days later, the second counter move after 3 weeks, gain stats after 2 months,
   killer conditions in LMR after 9 months, each as a passed simplification (1d5eaba5, 6661a315, e1404651, ed72a1e9). The follow-up idea then worked as a history
   table a year later (a273b6ef).
6. **History pruning needs filled tables.** "History pruning is quite TC sensitive ... CMH/FMH is a very large table that takes time to fill" (7396c08b); a
   per-thread table lost 2 Elo at 7 threads for the same reason (5c58d1f5); the depth limit 4 -> 5 was -2.6 +-2.0 at STC and passed LTC and VLTC (d37de3cb).
7. **New easy move needed accurate PVs** (062ca91d: "this would not work without accurate PV"), which had cost the TT cutoffs in PV nodes four months earlier.
8. **A removal that failed, then passed after an unrelated change.** Null-move material threshold: "barely failed LTC"; two weeks later "performs much better ...
   the reason appears to be a recent change in master (e8ffca3) near this code" (4f3804f3).
9. **The same code worth more later**: child futility ~30 -> ~50 (114ddb78). And less later: low-ply history after the stat bonus cap (dc5d9bdf); the capture
   extension after post-LMR extensions (2c30956a); best-move-count logic "true with >99% probability" (e41f727f).
10. **Parts that depended on the evaluation.** Eval reuse after a null move failed (-13, edce2a84: "fails to take in account the king safety asymmetry") and became
    possible only with symmetric king safety (adeded29). Late irreversible move extension: removed as needless with the hand-written eval (62d3106c), "useful
    again" with the network (f4c27cda), needless again four months later (8985c210). Time constants doubled their weight on best-move changes because "NNUE
    provides a more stable eval" (5f426d86).
11. **Compensation in the same patch.** Skipping quiets in the picker "reduction formula tweaked to compensate" (352bd6f5); gain stats out, futility margin
    raised (e1404651); explicit move-count pruning out, the count formula shifted (44b6697f); killers out, a negative history fill (2343f71f); R = 4 with an LMR
    horizon of 3, "the two tweaks are related and should compensate" (2a203d8d).
12. **Unions.** Twice in 2013 two patches that each failed the long test passed as one (0915f858, c86eee39); three that "individually failed but scored around
    50%" passed together (d4a02b13). From 2018 "combo" commits of yellow tunes (b5581b77, 4bef7aa5, 489357d7, 6c1af710). Whether the parts interact or the union
    only adds up small gains is not shown.
13. **Test conditions decide too.** Reductions by thread count were simplified away "with drawish book" and regained Elo "with less drawish book" (135caee6).
    Dynamic draw value and contempt passed self-play twice and failed against weaker engines (bbd69c02, 5413fda7).

Against the pattern: the singular extension's gain was the same at all time controls (114ddb78); "Remove threat move stuff" gained more at long control than
short (f5727dee); and the SEE pruning of 2010 (+17) needed no partner.

## 6. Tried more than once

| idea | attempts | what differed in the one that stayed |
|---|---|---|
| IID when the hash move is shallow | 2009-11 (-2), 2010-05 (+15 at 1+0, reverted) | none stayed |
| re-search depth after a reduced search | 2010 (out), 2013 (out 2015), 2021-22 | decided by how far the reduced result beat the best value, both ways; needed an explosion guard |
| null verification | removal 2014 (reverted), "enhanced" 2017, colour condition out 2023 | null move disabled in the subtree instead of a separate shallow search; only at depth >= 13 to 16 |
| razoring | margins and depths 2010 to 2018; removed 2020; back 2022 | one line: far below alpha -> qsearch, quadratic in depth |
| easy move | margin at depth 1; exclusion search at root (2011, +0); "only move or far better after 20% time" (2013); PV stability (2015) | a continuous factor in the time formula |
| threats | threat move from null search (to 2013), threat extension (2012), escape-capture LMR (2014 to 2018), threatened-piece LMR (2022 to 2023) | as a move-ordering bonus (2022), not as a search rule |
| gain / eval difference of a move | gain table 2010 to 2015 | as a bonus written into the main history (2020), clamped |
| contempt | dynamic draw value 2014, contempt when ahead 2014, 2017 rework, 2018 dynamic | "optimism" inside the eval scaling, tested as an Elo gainer against master (a5a89b27) |
| futility for captures | 2010 (retired), 2020 (5 months), 2021-12 | non-PV only, with capture history |
| aspiration by something | by depth 2014 (12 days), by score 2019, by averaged score 2021, by variance | the centre and width come from the root move's own running statistics |
| time manager rewrite | 2017-08 (reverted 2018-01 after user reports) | 2020-05 form: two equations, tested at seven time controls |
| eval shortcut after a null move | 2012-11 three forms, all out | 2014 once king safety was symmetric |
| extending / reducing by PV membership | distanceFromPv 2021 (6 weeks), ttPv 2019, followPV 2026 | a flag stored in the hash entry |
| fractional depth | half plies to 2014, ONE_PLY kept "for experiments" to 2019 | fractional reduction terms only, summed then rounded (2024) |
| TT entries with more data | upper+lower bounds 2012 (out) | only the PV flag (2019) was added |

## 7. How they worked

- **2009 to 2010.** One or two machines, about 1,000 games at one minute a game, win/draw/loss and an Elo point estimate, no interval. A +2 "committed for
  documentation", a -3 committed because it is "the correct thing". Verification against Rybka now and then (3f336522, 9a46ac6b). Joona's quad gave second opinions
  and reversed several results.
- **Late 2010 to 2012.** 5,000 to 15,000 games at 5 to 30 seconds on a cluster, error bars from 2010-11, LOS quoted. Removals with "+0 +-4" accepted. A stated
  preference: when equal, commit the patch that prunes less (1b69ef8e, 9ab0e1bb).
- **2013-02 on: fishtest.** SPRT at 15+0.05 then 60+0.05, bounds [-1.5,4.5] and [0,6]; "simplification mode" [-4,0] then [-3,1] from 2014-02. Regression tests
  against the last release found a net loss during the sf_3 cycle and five features were reverted one by one (edce2a84 to 9f94d228).
- **Bounds tighten as gains shrink**: [0,5] (2015), [0,4] for parameter tweaks, [0.5,4.5] / [0,3.5] (2019), {-1,3} / {0,2} (2020-01), {-0.5,1.5} / {0.25,1.75}
  after "Revert 5 recent patches" (6ccb1cac), <0,2> / <0.5,2.5> with simplification <-1.75,0.25> (2022 on). A patch that fails the short test "yellow" may go to
  the long one ("speculative LTC"), and from 2018 VLTC (180+1.8) is the referee for anything that changes depth.
- **Ablation tables.** 2018-04, 2020-01, 2021-12, 2022-12, 2023-03: each search part switched off, 20,000 to 60,000 games each, result written as a comment in
  the code, "to pick suitable targets" for improvement and simplification (e408fd7b). "These estimates should be recomputed at most once a year."
- **Tuning.** Hand tweaks and one-parameter SPRTs to 2018 (9246e4a6 tried six razor margins; one passed). SPSA: time manager 2018-02; search constants 2019-07
  (200k games at LTC), 2019-12 (failed STC and LTC, passed VLTC); Bayesian optimisation for two small groups (443787b0, 44f79bdf); two tunes in two days around an
  eval quantisation (42b7dbcb, 995ee4b3); three within three weeks of the network. 2022-02: 1M games at 20+0.1 "with hand polishing" and then 400k more. From
  2022-08 "VLTC tune", from 2024-02 "VVLTC tune" (60+0.6 at 8 threads), 18 such commits in sf_17 to sf_19, about one every 4 to 8 weeks. Results are sometimes
  edited by hand: doubled (6294db75), halved (44b1ba89), a sign reversal rejected (b0b31558). In 2025 a note that tunes at short and long control "have repeatedly
  been shown to become anti-scaling" (adfddd2c). A tune of three parameters still took 200k games (fd5e7795).
- **What tuning brought against mechanisms.** Tunes pass the same bounds as any patch, so most carry no number; those that do: +3.0 [0.3,5.7] (2018 combo),
  +3.4 +-1.8 (2022), +1.35 +-1.2 at 180+1.8, +0.8 +-1.2 and -0.5 +-1.2 at LTC for tunes that passed at VLTC. The ablation tables give the mechanisms 10 to 200.
  (Inference: tuning was a steady 1 to 3 Elo per run at the control it was tuned for, and it paid after structural changes, not on a settled search.)
- **Quiet stretches** are filled with simplifications: 236 of the 721 search commits of sf_17 to sf_19 have "simplif" in the subject line, 316 with "remove" and "revert" (counted from the
  filtered files). Many state the hope that the removal "opens" a later gain (69067e19, 4d647428).
- **Guards outside game results**: mate suites (Chest, matetrack; dabaf222, 55a3e0af, 598ae2c4), a zugzwang suite, `go depth N` must terminate, hash pressure tests
  for TT patches (2 MB, 8 MB, 16 MB), separate tests at 4 to 7 time-control styles for time patches.

## 8. Unusual

- Removal is a tested patch type with its own bounds, from 2014, and outnumbers additions in the late log.
- Elo estimates and scaling warnings live in the code next to the rule ("~58 Elo"; "(*Scaler) ... scales poorly"; "The depth condition is important for mate
  finding. It should NOT be tuned", sf_19 search.cpp).
- One evaluation-refinement rule kept for 16 years unchanged while everything around it was rewritten.
- The whole add-and-save balance concentrated in one excluded search per node.
- `ttPv`: PV membership remembered in the hash entry and used by a dozen rules (reductions, null move, singular margins, futility).
- `statScore`: one summed history number per ply, read by the reduction of the same ply, of the next ply, by null move and by futility.
- No root-specific search code since 2011; root-only rules were added several times and all simplified away except "no LMR for the second root move".
- Commits that say where the idea came from: Critter, Gull, DiscoCheck, Ethereal, Koivisto, Seer, Caissa, Sirius, Starzix, Motor, Alexandria, PlentyChess.
- SPSA over pairs of boolean conditions to discover reduction rules (ba06c480).

## 9. Against our engine

Our side is from `current/SEARCH-V2.md` (gen 7.15) unless marked.

| # | they had | we have | status |
|---|---|---|---|
| 1 | hash score replaces the static eval when its bound points the right way, main search (2010) and stand pat (2013) | §2 "node-entry eval": static eval + correction history; no hash-score step listed | we do not have it |
| 2 | static eval kept in the hash entry, uncorrected; correction applied on read | §2 does not say what the 16-byte entry holds; lazy eval and the q-cache answer evals (§4) | not established (the document does not say) |
| 3 | correction history: pawn (2023), non-pawn per side, minor, continuation; used in eval, LMR, extension margins | §2: pawn + white and black non-pawn tables, at reverse futility only, not at stand pat (`CORR2`, gen 7.12) | we have it in another form |
| 4 | singular extension with multi-cut and negative extension; double and triple extension | §2 "singular": one ply, multi-cut from ply 3, negative extension 2 (gen 7.14); no double | we have it (double / triple: we do not) |
| 5 | null move with a verification search at depth >= 13 to 16, null move off in the subtree | §2 "null move": ply gates per side, pawn-only guard; no verification listed | we do not have it (inference from §2) |
| 6 | ProbCut with a qsearch pre-test (~10 Elo classical) | §2 "ProbCut", built, off | we tried it (built, off; §2 gives no result) |
| 7 | IID (to 2020), then a one-ply reduction without hash move | §2 "IIR", built, off | we tried it (built, off; §2 gives no result) |
| 8 | razoring: ~1 to 2 Elo, removed 2020, back 2022 | §2 "interior razoring", parked by #343 | we tried it (parked: slower, -44 WAC) |
| 9 | child futility by depth and improving (~30 to ~50 classical) | §2 "reverse futility" `RFP_MARGIN 570` to depth 6, by improving; threat gate off | we have it |
| 10 | shallow-depth pruning block: move count by improving, history, SEE for quiets and captures, parent futility | §3: LMP to rd 5 on; SEE pruning of captures on; history pruning, quiet SEE pruning, parent futility, LMP by improving built and off | we have it in another form (part on, part built and off) |
| 11 | LMR graded by a summed history score; fractional since 2024 | §3 "LMR": statScore offset and divisor, cap 2, `LMR_FRAC 2`; "by improving" parked (#345) | we have it |
| 12 | continuation history at plies 1, 2, 4, 6 (2015 to 2019); capture history (2017) | §5: `CONT_FORM` built, parked by #351; capture table exists (§4 hygiene), its pruning pair parked (#357) | we tried it (unresolved, parked) |
| 13 | root: no pre-search, same picker as every node, aspiration of a few centipawns around an averaged score, depth cut after fail high | §1: pre-search `pre_minimizer()` orders the root, root razor; `ASPIRATION_DELTA 500` from depth 5, 3 widenings of 200% | we have it in another form |
| 14 | check extension only with SEE >= 0 (2010), ~2 Elo, removed 2024; killers and counter move removed 2024 | §3 check extension on, not for a losing checker; §4 killers and counter move in the ordering | we have it |
| 15 | time by best-move stability, falling score and node share of the best move | `current/TIME-MANAGER.md` (not read) | not compared (our time document not read) |

## 10. What I could not settle, and what I did not read

Not settled:
- What the hash-score refinement is worth to an engine with a hand-written evaluation today. The only figures are +14 from 908 games in 2010 and ~4 / ~7 with the
  network in 2021; no ablation of it appears in the sf_10 or sf_11 comment sets.
- Whether sf_1.4 already stored a static eval in the hash entry in the form later used (342c8c88 implies it for 2009-07; I did not read sf_1.4 tt.cpp).
- When the 4-ply continuation key arrived (between sf_8 and sf_11; not in the filtered log under a name I recognised).
- The individual worth of most post-2013 additions: an SPRT pass gives bounds, not a value. The ablation comments are the only magnitudes, and the drop from sf_11
  to sf_15 (LMR ~200 -> ~98, shallow pruning ~200 -> ~98) mixes the network, a different book and four years of changes.
- Whether "unions" of failed patches show interaction or only summed small gains.
- How much of any removal's "no loss" is real: simplification bounds accept a loss of about 1 Elo each.
- Release dates are taken from commit dates near the tags, to the month.

Not read:
- `logs\<release>.txt` (the full logs) for any release; `zz_after_last_tag.txt`.
- The filtered files of sf_17, sf_18, sf_19 beyond subject lines and about 30 bodies (about 450 KB skimmed).
- movepick.cpp, history.h, timeman.cpp, tt.cpp of any release (only what search.cpp shows of them); search.cpp of releases other than 1.4, 2.3, dd, 5, 8, 10, 11,
  15, 19, and of those only the main node function's steps, the reduction table, the singular block and, in 1.4 and 19, the iterative deepening loop.
- `../../reference/` beyond the headings of the SF fact sheet; our `ROOT_SEARCH_MODEL.md`, `TIME-MANAGER.md`, `EVAL-V2-CURRENT-CONFIG.md`, `OPTIMIZATION_LOG.md`.
- No `git show` was run; every diff-level claim rests on the release source trees.

## Appendix: notes per release (written during the reading; the sections above are the digest)
### sf_1.5 (2009-10-04)
- LMR horizon 2 -> 3 plies, null reduction stays dynamic: +8 Elo (998 games, 620cfbb6); also in PV +17 (601 games, 15eb5968). A fixed R=4 with horizon 3 was tried first (2a203d8d +9 / -1.4 on a second machine).
- LMR at the root: +18 (2000 games, dad632ce).
- mateThreat set correctly +8 (1cc44bca). Null-move mate handling removed +16 (2f7723fd).
- TT: 32-bit key, cluster of 5 (6f1475b6, e6863f46, 166c09a7: no gain measured).
- Null move inside the move picker (after TT move, before captures): tried and reverted (b088f0ae..e9de96f0, -2 Elo vs standard).
- "Evaluation drift" (add ply to the eval): +15, +14, +19 in ~900-game tests, then reverted as unexplained (c81010a8 .. e145c0d3).
### sf_1.6 (2009-12)
- SINGULAR EXTENSION arrives as "Only move extension based on exclusion search" (16acf577, 2009-11-21, no number). SingleReplyMargin 0x64 -> 0x20 (+6, bd618941). IID at non-PV nodes enabled only "to increase the opportunities of doing an exclusion search" (+2, 0b9b3465). TT.insert_pv disabled so singular info is not overwritten: +28 (d0b8bc5f).
- Futility: incremental / logarithmic margins, formula (0eedf476 .. c7a77dd3), +7, +9. "Try to prune also when approximateEval < beta" +8 (3f336522).
- History: counters removed, decrement on failure +11 (2161d8b0). History pruning exponential +2.
- Evasion ordering +19 (70b7404a). TT move in qsearch never SEE-pruned +17 (a72c5528). Null reduction by value +5 (314faa90). Razor qsearch with corrected beta +10.
- Hash not cleared between games +8 (403db5a6).
- Reverted: IID in PV when TT depth too small (-2, 5e112f16; back in 1.8 as +15 and reverted again), "no extensions at low depth outside PV" (776c7df3).
### sf_1.7 (2010-04-07)
- refine_eval(): "get a position evaluation better than the quick one with the help of the TT": +14 (908 games, 807844ea, 2010-01-01). THE FIRST USE OF THE TT SCORE AS NODE EVALUATION.
- Full evaluation in every node (no quick eval) +12 (dba072c4, "a 2.0 type change"); then NullMoveMargin lowered and razoring raised "now that we use a more accurate static evaluation" +12 (e817a55b); razor at depth 1 (d4575941).
- Logarithmic LMR table (c99d963f, e2e360fc): whole series +33 (740 games).
- Aspiration window rewrite (Joona): research at the same ply, much smaller window: 1149-953 and 656-545 (c83fd08f). Separate fail-high / fail-low counters +6 (c835ee88). Slower widening 890-850 (49dfc50b).
- History may go negative +12 (942c18ef); HistoryMax doubled +15 (78246035); non-captures scored by history only +4 (337ec0f3); gain table for ordering +1 / +13 (2e70a287).
- MaxGain table, futility by gain ("post futility pruning") series +12 / +15 (cfe59de2..ea53006a); captures futility retired (e84488ed).
- Null: more reduction at high depth +9 (860260c3); fail soft +6; zero null margin below depth 4 +5.
- qsearch: checks ordered +6, checks at -1 ply when near beta +6, negative-SEE evasions pruned +10, tree explosion guard (252844e8).
- Reverted: LMR aggressiveness by thinking time (+16 at 1+0, nothing at 5+0: 7618ee2d / 2a141235).
### sf_1.8 (2010-07)
- "Further push the LMR pedal": +12 (3000 games 1+0), +10 at 10+0 (8e269d78).
- search_pv() and search() united (b075d8ca, -182 lines).
- LMR fail high: research at intermediate depth +7 (ec0f0eba); retired in 2.0 as useless (3346ccc9, +2 for removal).
- Checks extended only if SEE >= 0 (+4, 10k games, 221f41c2).
- Null value stored in TT and the zugzwang fixes around it: all reverted, +5 for the revert (65c2715d).
- TT entry refreshed after a cutoff +4 (8425b2b4).
- Reverted: IID when the TT move is shallow (+15 at 1+0 "!!!!!!!", then "very bad at 5s, 30s and 1 min", 2ea323ae / d9a8dd0f); strong YBWC.
### sf_1.9 / 2.0 (2010-10 / 2011-01)
- Singular extension depth 7 for non-PV; skip singular search using past information (+8, 9645e8e4; cbcc581a). Reverted as "harmless" in cf4c28ff.
- New time management system (c0616d77, 2010-07-11).
- "Prune all negative SEE moves at low depths": +17 +-6.2 (2036 games, 55297064): "one of the biggest increases ever".
- Less aggressive move-count pruning: +3 +-3.8 (3fd00798).
- Selective checks in qsearch +8 (6596dc95). Razoring after a null move +2. NullMoveMargin retired +3 (9ab0e1bb). Eval margins in main search +1.
- LMR intermediate research retired (3346ccc9).
### sf_2.1 (2011-05)
- ProbCut arrives: "Use prob cut search to prune bad captures" +6 +-5.4 (2e8998ea, 2011-04-02).
- TT cutoffs also in PV nodes +8 +-3.6 (b366c7dc).
- Aspiration: fail loops moved to id_loop (+3), max delta 64 then 24 (+4, +3), update rule simplified (+3).
- Retired: recapture extension (8402b403, +1), mate threat extension (8e71ee7e, +2), singleEvasion (9ba7f701), gain table for ordering (67b0d0b1), root special cases (79b1a741).
- Depth dependent singular margin +3; equal-SEE moves pruned in qsearch +8; killers at root +9; history range +-2000 +4.
### sf_2.2 / 2.3 (2012-01 / 2012-09)
- Extended ProbCut (any bad move; after null search) +7 +-4.2 (fca0a2dd).
- Root uses the standard MovePicker (ce24a229); TT not probed at root; split at root +13.
- "Retire all extensions (but checks) for non-PV nodes": +0 +-4 (56774fff, 2011-12-07).
- Easy move by exclusion search at the root (idea from Critter) +0 (35fa4fc7).
- Aspiration simplified to a fixed delta of 16 (96213689, 852d45a6).
- mateKiller retired (cff8877a). update_gains retired from qsearch.
- LMR not allowed to drop into qsearch, limit raised, then limit restored (1b69ef8e, eeef654c).
### sf_3 (2013-04-30) (first release under fishtest; SPRT appears 2013-04)
- A regression hunt against 2.3.1: threat extension (+7, 894c43a1) removed (8737b26a), "further push singular extension" (+8 at 60"+0.05, 4c91dbc2) reverted (166cc029), eval cache reverted (-9, 3cf64717), "fromNull" eval shortcut reverted (-13, edce2a84), separate upper/lower TT bounds reverted (+2 for 70 lines, a2f46446).
- SEE pruning depth raised +9.6 +-6.8 (10429dd6), again +2.9 (0586b51f). SEE prune in PV nodes +5 then disabled at long TC.
- Null verification threshold to 12 plies +2.6 +-2.0 (88992204). Always check repetition (75221fcf).
- Easy move simplified (45dba12c); more time when in trouble +4.9 (3698d9aa).
- IID depth between d/2 and d-4: +4.1 +-3.1 (7d42d02e).
- Asymmetric SEE pruning +3.5 (d2345485). Static null move pruning present (15663574 mentions it).
### sf_4 (2013-08-20)
- Counter moves ("refutation table") SPRT passed in 2803 and 2862 games (8a61b030); two counter moves (f7c013ed); "reduce countermoves less in LMR" (77547a4e).
- "Reduce more CUT nodes" (4bebb15e, idea from Don Dailey).
- "improving": more move-count pruning when the static eval is not improving (5ee16a18, Eelco), then LMR (fff6b9f0).
- Aspiration centred on the last score (a55fb76d).
- Bundle of 3 small patches that each failed alone passed together (d4a02b13).
### sf_dd (2013-11) (all SPRT, STC [-1.5,4.5] then LTC [0,6])
- Null move from depth 2 (f39cf1b0). LMR for "dangerous" moves (5d90c149). Singular extension at 8 plies also in PV (59702aca). Checks extended more when losing / below alpha (738c5595, 4803d577), then "Simplify extensions: remove all but check extensions" at +1.2 +-2.0 / +1.1 +-1.8 fixed games (bc6faf63).
- "Use TT refined value to stand pat" in qsearch passed both (984ee9d0, 2013-10-07).
- Time: move faster if PV stable, more time when best move changes: +5.2 +-2.8 at 120+0.05 (e6482b7d). Emergency time for blitz +24 / +13 / +5 at 5s / 15s / 60s (77b5ee01).
- Futility simplification: eval margin and gain table removed, linear margin, pre and post futility unified to depth < 7: +0.8 / +0.6 (eed508b4); gains reintroduced two days later and passed (b9768b8b, "a die hard idea").
- Unions: two patches that failed LTC alone passed together (0915f858, c86eee39).
### sf_5 (2014-05)
- Follow-up moves table (53ab32ef). History and counter move updated on TT hit (86347100).
- Threat move machinery removed: +0.6 / +3.0 +-2.0 (f5727dee, 2013-12-14).
- Null: value-based reduction can grow (074c7a3c). Null verification retired [-4,0] passed both (399968f1), reverted 4 days later because of zugzwang reports "although does not change ELO level" (b534176d).
- Easy move retired (f14cd1bb, +0.2 +-1.9). "Stop earlier if iteration is taking too long" (a5869d8d, +4.3 at 40/30).
- LMR: research at intermediate depth if reduction is very high (8e9d4081) (second life of the 1.8 idea).
- Razoring: drop to qsearch at low depth (5ec63eb6).
- Aspiration: depth-dependent delta passed (36c38115) and was removed 12 days later as "TC dependent ... an ugly and ad-hoc rule" (f811a569).
- Dynamic draw value / contempt when ahead: passed self-play, failed against weaker engines, reverted (b917cd27/bbd69c02; ef43e6b0/5413fda7).
- Simplification mode SPRT [-4,0] then [-3,1] appears (2014-02).
### sf_6 (2015-01)
- Half-ply reductions removed everywhere, ONE_PLY = 1 (ea9c424b, +3.8 +-3.1 STC).
- Less reduction for moves that escape a capture (83a574ff). History reduction in LMR a full ply (d6613b75).
- ttMove pruned like any other (7ebb8724). Quiet ttMove used in qsearch (23434450).
- Accurate PV: no TT cutoffs in PV nodes any more (4739037f): STC 1 thread +1.4, 3 threads 128 MB -3.6, LTC 3 threads +2.3.
- Aspiration: widen slower (6b82a234, failed STC, LLR 3.51 at LTC); unviolated bound set to half window (3d2aab11).
- Futility pruning enabled in PV nodes, main search and qsearch (4abe333e, ab276357; simplification bounds).
- TT: 3 entries in a 32-byte cluster (ccd823a4). Null reduction tuned (b73ae56e).
- Symmetric king safety, take 2 (adeded29): lets the search reuse the eval after a null move.
### sf_7 (2016-01)
- COUNTER MOVE HISTORY table (piece+to of the previous move x piece+to): passed [-1.5,4.5] and [0,6]; +7.3 +-3.3 at 7 threads (13c11f40, 2015-03-12). Then around it within 4 months: extra penalty for a refuted TT move (e51965aa), cmh in the LMR cut-node rule (ac8e6ff0), ordering 3*cmh+hist (36f2133d), stats updated in check and at PV nodes, PV refutation penalty (a2410227), bonus to the prior cmh on fail low (8fd34d77), history pruning by negative history+cmh at low depth (4eca981e), "history gravity" replacing hard min/max (7f300a76).
- Retired once cmh was in: follow-up move heuristic (1d5eaba5, 16 days after cmh), second counter move (6661a315), gain stats (e1404651, with a raised futility margin), intermediate re-search in LMR for the second time (7b8ffe0f), killer conditions in LMR (ed72a1e9), countermove condition in LMR (1d977aa7).
- New easy move from PV stability carried from the previous search: +8.2 +-3.0 (062ca91d); "would not work without accurate PV".
- Lazy SMP replaces YBWC (ecc5ff66): no regression at 3 / 7 threads, +44.8 +-7.6 at 20 threads.
- TT replace value = depth - 8 * relative age (9dbb3ae8) after one revert (1aae35b8). "Never clear stats" (946fa476).
- "Almost passed tuning attempts" collected in one patch, passed [0,4] twice (328d314f).
### sf_8 (2016-11)
- LMR by history value: "Adjust reductions based on history and cmh tables" (74e2fa97, 2016-01-13, [0,5] both); reduction formula with one coefficient (45a309d9); follow-up histories (a273b6ef, ec6aab01) and their use in LMR (e082112c); history comparison with the opponent's previous move (e77f38c4).
- LMR on captures (8493c8c6). More reduction for cut nodes / less for escaping moves (e48c7547).
- Null move: not at depth < 12 if staticEval < beta (ade3bb9a), relaxed gradually with tuned values (76971d8a), allowed at depth 1 (f2f3a06a).
- SEE pruning to higher depth with a depth-growing threshold (714329db); see margin 35*d^2 (95ad2b51); negative-SEE captures / checks pruned at very low depth (38428ada); pruning when in check (ab26c619).
- Futility: separate margin for child nodes (85924db4). Color-from-to history added to ordering (b3525fa9).
- Check extension limited by move count (7c5d7247), simplified a week later (1c0c4db6).
- Time: less time when the score is not worse than at the previous move: +5.4 +-2.9 STC, +2.4 +-1.4 LTC (9eceb894); time by size of score change (71bfbb22).
- PV no longer re-inserted into TT (8e45e70e). Singular extension allowed with mate scores (35184406).
### sf_9 (2018-01)
- CAPTURE HISTORY (moved piece, to, captured type) for capture ordering: [0,5] both (4bc11984, 2017-11-03).
- HistoryStats (piece-to) removed; from-to history stays (e0504ab8). History values int16 (ae6a4ebf).
- Skip quiets in the move picker once move-count pruning is on (352bd6f5). Partial insertion sort with a depth-dependent limit (6b9a22b4).
- LMR: more reduction if the TT move is a capture (77342126); statScore of the previous ply used (0e949ac2); less reduction at exact PV nodes (07b5a28a); moveCount history (5ef94eb9 ... 3ac47c84).
- Singular fail => no check extension (30c58320). No TT write at the excluded-move ply (ebe021f6).
- "Enhanced verify search": null move disabled for the side to move in the first part of the verification subtree (b53239d6, [-3,1]); simplified (1b645919; zugzwang suite 33/37 vs 31/37).
- Three-fold: a repetition inside the search tree counts as a draw at once (881a9dfb, "0.5-1 Elo").
- Easy move replaced by a simple "best move stable => less time" rule (486c8175). A new time manager (01d97521) was reverted after user reports (aa88261a).
- Contempt reworked (be382bb0): +30 against SF7 with contempt 40, no change by default.
- Razor margin made depth independent (5451687e). Pawn endings skip all early pruning (d1934822).
### sf_10 (2018-11)
- The search.cpp comments get measured Elo values (e408fd7b, 2018-04-01; 60,000 games STC each, error ~1.8): "razoring (2 Elo) and singular extensions (60 Elo)"; f2681232 quotes ~18 for capture SEE pruning. Read the values in sf_10 / sf_11 search.cpp.
- ProbCut: shallow verification search first (71cc01c2, "something from Ethereal"), then qsearch as the pre-search (b2961ade), move-count limit (b8730869), margin by improving (c5f6bd51).
- statScore shared between siblings / grandchildren (14638811, cccbecb6); reset on fail high (b88374b1).
- "Mix search stats with evaluation": the static eval used for pruning decisions is lowered when the opponent's last move had a good history (96c3a1f2), affine form (f3b8a699), only the unchanged eval stored in TT (28543cdd). Still in sf_11 search.cpp (`evaluate(pos) + bonus`); removed 2020-08 after the network (1c0b7bdf).
- Cycle detection: an upcoming repetition bounds the value at draw without move generation (91a76331).
- Aspiration: after a fail high the main thread searches at reduced depth (081af908).
- Null move: allowed only if the last statScore < 30000 then 22500 (de088961, 76d4a800). skipEarlyPruning argument removed (8d1625d6); razoring, futility and ProbCut allowed after a null move (4d647428).
- Razoring cut down to depth 1 (5d57bb46), depth 2 came back with a second margin (94abc2a0), then depth 1 only for all node types (348cd5ed).
- IID margin 256 -> 128 (62937d10); IID for all deep nodes without TT move (d6252ef2).
- Reductions "0.88*depth+0.12" passed STC+LTC, failed VLTC 180+1.8 and measured -1.8 +-2.1 at LTC: reverted the next day (50287a55 / bb56779c).
- Time manager retuned by SPSA (ad5d86c7); "extra thinking before accepting draw PVs" retired with the remark that time management drifts out of tune as the search gets more stable (d71adc5b).
- Combos of yellow tuning patches committed three times (b5581b77 +3.0 [0.3,5.7] LTC, 4bef7aa5, 489357d7, 4a0db9ea).
- Castling extension (9315ba60), simplified twice within 3 weeks.
### sf_11 (2020-01)
- MULTI-CUT inside the singular search: if the excluded search fails high on beta, prune (f69106f7, 2019-01-06, [0.5,4.5] / [0,3.5]); condition changed from cutNode to eval >= beta (8bf21a72).
- ttPv: "flag critical search tree in hash table", PV membership stored in the TT and used to reduce less (70880b8e).
- Continuation history 5 (c2fb0ff7, plies 1, 2, 4, then 6); separate tables for captures and for in-check (2e96c513, 80d59eea).
- LMR: none for the first four root moves (368f976f), then by root best-move counter (8fec8834), "more LMR at root unless a fail low might happen" (baf184e8); less reduction after a singular extension (7df832fe, simplified 7e89a716); captures reduced at cut nodes (10d2ebc6) and when they cannot reach alpha (b6d11028); "exploration rate" = running average of TT hits changes reductions (fe124896), all captures reduced at low hit rate (3f419139); continuation history updated after an LMR re-search (389e6074).
- Extensions come back in small pieces: discovered checks regardless of SEE (9050eac5), passed pawn push that is also the killer (5b5687d7), shuffle extension (in, reverted for a hang, back, limited, removed after 7 months: 76f1807b .. ef38046e), castling independent of singular (3a3ca6af), last non-pawn capture (53125902, d00b2ec6).
- Reductions grow with the number of threads (005ad170). ONE_PLY removed for good (ca7d4e9a) "despite many experiments over 5 years".
- Tuning: "Tune search constants", 200k-game SPSA at LTC, passed LTC [0.5,4.5] fast, failed STC (8152a74a); a second one failed STC red, LTC yellow, passed VLTC (13f70d03); Bayesian optimisation for razor/futility margins (443787b0) and null move (44f79bdf).
- Elo estimates updated (114ddb78): futility pruning ~30 -> ~50 with identical code ("the value of early futility pruning increased significantly due to changes elsewhere in search"), shallow-depth pruning ~170 -> ~200; futility gain is TC sensitive, singular extension gain is not.
- Aspiration delta grows with |previous score| (0150da5c). Time: same depth searched again when > 60% of optimum time is used (69204f07).
- Removed: NMP material threshold (4f3804f3, "performs much better" after an unrelated change e8ffca3), pureStaticEval (0f63b351), failedLow in time management, the skipping scheme for helper threads at LTC (66818f2e), explicit move-count pruning (duplicate of the move picker, 44b6697f), advanced pawn push exemptions (e0f42aa9).
### sf_12 (2020-09) (the network arrives 2020-08-05, 84f3e867: +92.8 +-2.1 STC, +89.5 +-2.0 at 8 threads)
- Before the network (2020-01 to 2020-07): "Revert 5 recent patches" after a regression test, three of them search patches that had passed (6ccb1cac); "as a result the SPRT testing bounds will be made more strict" ({-0.5,1.5} / {0.25,1.75} from 2020-02).
- ttPv work spreads: less null move in former PV positions (d878bc8c), singular beta / depth / LMR differ for ttPv && !PvNode (4e898648, ff271093, 6ecab03d).
- Low-ply history, a history table for plies 0-3 (b8c00efa), kept across moves shifted by 2 (d940e59d).
- Capture history pruning (195a4fec), futility pruning for captures (4776dc0e). Multi-cut applied more often (221893bf). ProbCut skipped when the TT entry says the TT move will not get there (0e51ff10); ProbCut reads and writes the TT (5e91c5dc).
- Search constants tuned twice in two days, the second time because an eval quantisation patch "changed the search characteristics" (42b7dbcb, 995ee4b3).
- Time manager replaced by two simple equations (c6ce612f).
- After the network, within 3 weeks: more futility pruning for parent nodes ("with radical change to evaluation approach it seems that search is really far from optimal state, especially in parts that use static evaluation", 910f779e), more futility for captures (e663bc53, LLR 3.87 / 4.97), null move parameters (3368d032), assorted tune (220ef1d2), singular depth (1949eb86).
- Removed after the network: "history bonus from eval" = the 2018 mix of statScore into the static eval (1c0b7bdf), passed pawn extension (0e17a89e), INTERNAL ITERATIVE DEEPENING replaced by a depth reduction when the position is not in the TT (e64b9572; removed at PV 95b8f3f8; back for all nodes d90d893b).
- Removed then back: last-captures extension (581b92e4 out, 2deb08a5 back the next day); late irreversible move extension (62d3106c out before the network, f4c27cda back after it: "now that we have the NNUE net it seems useful again").
- qsearch gets move-count pruning and countermove-history pruning (d5f86b63, 843a961a).
### sf_13 (2021-02)
- Removed: razoring ("has become ineffective now", 8ec97d16, 2020-12-26; it had been in since before sf_1.4), castling extension (0ca93c5b, 22 months), futility pruning for captures (17fb3a8c, 5 months), late irreversible move extension again (8985c210), killer bonus (66da1e80).
- Static-eval-difference history: bonus to a quiet move by how the static eval changed across it (be7a03a9), merged into main history a week later (16adcb53, 1f3b5b8b).
- Reductions by number of best-move changes at the root (b5781150, 285bf704, a88a38c3). "PV nodes likely to fail low" reduce more (76daa88c).
- Time: "NNUE provides a more stable eval than the classic eval, so the time use dependencies on bestMoveChanges, fallingEval may need to change": 2 * bestMoveChanges (5f426d86). PV re-searches above the original depth cut (f5dfad5d).
- Tunes committed: 9fb6383e (search + eval), c57c71bf, 6617ad6e (move ordering weights, SPSA), 29ed22de (SPSA).
### sf_14 (2021-07)
- Singular extension grows a second step: "more extensions if SE search is very low" = double extension (33a858ea, 2021-04-24); two months later "double extensions are worth about 10 Elo and cannot be removed", limited to 3 per line because of a search explosion (559942d6); LMR extensions blocked after a double extension (e1f181ee).
- DistanceFromPV (0f3f5d85) replaced after 6 weeks by "if the reduction of a low-movecount move is really negative, search it deeper than the first move" (3dfda1b2) = LMR may extend.
- ProbCut for check evasions with a capture TT move (7c30091a).
- A wave of removals in May 2021 "as it seems not to bring any strength anymore": check extension (b1c8840f; back in a narrower form 4 weeks later, e8418bb1), thread coordination / breadcrumbs (a0e2debe, 22 months old), several LMR rules (60268780, 594e2ac9, c82f6f56), ProbCut early return (24b8b309), countermove pruning conditions "introduced via speculative LTCs" (61e1c66b), last capture extension (14d162d9), formerPv (95f73ff3), consecutive-fail-high root reduction (49c79aa1), Tempo (754fc8a8, "introduced 10 years ago"), Contempt (ed436a36: "nothing really worked" with the network; the tag SF_Classical of 2020-07-31 is named as "the last version where our search algorithm was tuned for the classical eval").
- Continuation-history pruning depth 4 -> 5: -2.6 +-2.0 at STC, passed LTC and VLTC; "this part was known to be really TC sensitive ... part of a tuning that was negative at STC but +12 at 180+1.8" (d37de3cb).
- Tunes: 6294db75 (SPSA result "multiplied x2 by hand"), ff4c2223.
### sf_15 (2022-04)
- Extensions and "negative extensions" inside the singular block: multi-cut cutoff replaced by "search the ttMove with a depth reduced by two" (919da65d, 2021-09-25) = the first negative extension; then "now that the multi-cut condition is safer, we can avoid the cost of the sub-search" (67384130). Doubly singular margin lowered, up to 6 per line (ff3fa0c6); explosion detector by running average of double extensions (73018a03) replaced by a much simpler limit (9083050b). Singular depth threshold 6 (8 on PV) (8e823459). VLTC tune "allows much more singular/double extensions, both at lower depths and with lesser margins": failed STC, +3.4 +-1.8 LTC fixed games, passed VLTC (84b1940f).
- LMR can extend: deeper search for early moves (939ffe45, 6847be2c, 8a8640a7, 8557f35a, a8330d5c), "post-LMR extensions": if the reduced search beat alpha by a big margin, the re-search goes deeper (c228f319), smoothed (061f98a9).
- Reductions by delta / rootDelta (c2b9134c, 0a318cdd, e4b7403f): PV nodes whose window has shrunk are reduced and pruned more.
- Depth reduction at cut nodes without TT move (30fdbf43).
- Futility pruning uses a fraction of the history sum (0ac8aca8, 8bb5a436, af050e5e); child futility scaled by the previous move's history (8b4afcf8). Removing the futility depth limits passed [-2.5,0.5] twice and halved mates found at 1M nodes (2427 -> 1246): reverted (09b6d283, dbd7f602 / dabaf222).
- Aspiration centred on a running average score per root move (a0259d8a); wider for large evals (717d6c5e).
- Razoring removed in sf_13 comes back after 13 months "in a slightly different form" (4d3950c6). Futility for captures comes back after 14 months (fb7d3ab3).
- Removed: ttHitAverage "exploration rate" after 23 months ("a few tweaks to keep the code all failed", 0bddd942), reverse-move penalty (c4a1390f), low-ply history after 22 months ("after capping the stat bonus at 2000 no longer useful", dc5d9bdf), capture extension after 3 months (2c30956a), capture history pruning (22e92d23), range reduction after 3 months (0b418875), singularQuietLMR, probCutCount, bestMoveChanges in LMR.
- Stat bonus capped at 2000 (54a98993): the old formula dropped to 73 for depth >= 15.
- Complexity (|network - material part|) used in null move pruning and time (7678d63c, 08ac4e9d, 2b037231). Optimism replaces contempt (a5a89b27).
- "Big search tuning": 1M games at 20+0.1 "with some hand polishing" (b0b31558), version 2, 400k games (3ec6e1d2). Elo estimates in comments refreshed (88f17a81).
- Threat-aware ordering: moves that take an attacked piece to a safe square get a bonus in the move picker ("mix of Koivisto's threat history and the LMR rule that was simplified away", 08e0f52b).
### sf_16 (2023-06)
- Negative extensions multiply: for a ttMove below alpha and value (e1f12aa4, 2022-04-22), "do more negative extensions" (39da50ed), on non-singular non-PV nodes (a48573e1); the ttValue <= alpha condition simplified away in between (98dafda6).
- Singular: depth condition scales with the completed depth of the previous search (5372f81c, VLTC +2.4 +-1.5); "do more singular extensions" -2.5 +-1.7 at STC, passed 180+1.8 (78532af9); all moves extended at low depth if the ttMove is doubly extended (9d3fd011).
- LMR results steer the re-search depth: doDeeperSearch / doShallowerSearch / doEvenDeeperSearch (219fa2f0, 98965c13 reverted for search explosions with tablebases 955edf1d, back with a guard 39af98c8), full-depth re-search skipped if newDepth does not exceed the reduced depth (85ae65db). The older "deeper" LMR extension removed ("apparently it wasn't doing much anymore", 5304b561).
- cutoffCnt: more reduction if the child has many fail highs (a32d2086, 2429e162). "Reduce depth after score improvement at PV nodes" (9eb7b607).
- IIR: bigger depth cut without TT entry and drop into qsearch at depth <= 0 (00297cfe); decrease by 2 or 4 (6a6e32df); moved before ProbCut (8dea0705).
- More TT cutoffs for exact bounds (582c88ee). "Mix alpha and statScore for reduction" passed and was reverted in 2 days: hurt mate finding (8bab0974 / da937e21).
- Tunes at very long time control, each FAILING STC and passing VLTC 180+1.8: 5eeb96d0, eaf2c820 (+1.35 +-1.2 at 180+1.8), 472e726b (~100k games at 120+1.2; "biggest changes are in extensions, stat bonus and depth reduction for nodes without a tt move"), f030a1c5 (~300k games), 06186b78 (singularBeta formula).
- Excluded-move search no longer changes the hash key; TT cutoffs forbidden with an excluded move (8d3457a9); side note there: "we cannot use static evals from TT since they slightly differ over time due to changing optimism. Attempts to use static evals from TT did lose about 13 Elo".
- Removed: best-move-count logic (">99% true"), trend, complexity in LMR / evaluation / time average, nmpColor ("no benefit, neither in game play nor for zugzwang test positions", f66c3627), good-killer reduction rule (2 months), threatened-piece reduction (6 months; "called 0.12% of the time"), SEE verification (out 5930c0de, back a week later e1dd0055).
- Condition-pair tuning: SPSA over pairs of conditions for more / less reduction, strongest signal turned into a patch (ba06c480).
### sf_17 / sf_18 / sf_19 (2024-09 / 2026-01 / 2026-09) (SKIMMED: all subject lines read, bodies of about 30 commits read)
- CORRECTION HISTORY: "static evaluation correction history", indexed by pawn structure, idea from Caissa (b4d995d0, 2023-12-31, [0,2] / [0.5,2.5]); material correction history (ddc9f48b, removed 7 weeks later 7f386d10); major / minor / non-pawn correction histories from Sirius and Starzix (60351b9d, 2024-09; major removed 831cb01c 2025-01); continuation correction history from Motor (6592b13d), 4-ply version (e18ed795); used in LMR (e7e78aa0) and in extension margins (e2612f9a); shared between threads (1a67ccc7); multi-cut correction history from PlentyChess (218c74ec, 2026-08).
- Pawn-structure history for quiet ordering, from Seer (b0658f09, 2023-10).
- Extensions escalate then retreat: triple extensions (f2b6b5cf, 2024-02; VVLTC tune moves its margin 200 -> 78, ededadcd), double extensions at PV (6136d094), quadruple (741aaf8a, out 4edd1a38, back 2d325816, out 4a2291ed; again via correction history e2612f9a, out 344e8927). Check extension removed (96837bc4, 2024-02), quiet ttMove extension removed (c115e517), one negative extension simplified away (c43425b0). Recapture extension (863a1f2b). Pre-qsearch ttMove extension at PV nodes (836154ac).
- Killers, countermove and the refutation stage removed (a45c2bc3 2024-07-01, 8d1e4145, 3df09c04, 985b9fd7, 2343f71f): killers had been in since Glaurung; "the removal resulted in a substantial decrease in pre-LMR history average, so a negative history fill is applied".
- BAD_QUIET stage in the move picker (a5a76a63). Root history table (240a5b1c) folded into low-ply history, which thereby came back (7ac745a7) after its 2021 removal.
- Null move only at cut nodes ("master already does so in 99.02% of cases", c8d8e362). QS_CHECKS stage removed (703f1797), qsearch recapture stage removed (15d47a2b).
- Fractional LMR (cc5c67c5, 2024-10) (half-ply reductions had been removed in 2014 and ONE_PLY in 2019).
- TT cutoff value mixed with beta on fail high (f388e418), simplified away 5 months later (5e98a4e4); TT cutoff at low depth only at expected cut nodes (43e100ae); "check evaluation after ttMove before doing a tt cut" (6e9b5af0).
- PV-following flag: no IIR and no quiet shallow pruning on the previous iteration's PV (e20ef7ed, 2026-03).
- Tuning: "VVLTC search tune" about every 4-8 weeks (18 commits with that title in sf_17 to sf_19), each tuned at 60+0.6 8 threads and passed there; a note added to STC/LTC tunes that they "have repeatedly been shown to become anti-scaling" (adfddd2c); VLTC regression reverts (54cf2266, b73c8982).
