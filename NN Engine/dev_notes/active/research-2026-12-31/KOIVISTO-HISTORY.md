# Koivisto: how it grew (2020-05 to 2023-02)

Written 2026-12-30 from `E:\chess_data\engines\histories\koivisto\` (all ten log files, 1,163 commits, about 380 result lines) and the
source of v2.0, v4.0, v5.0, v7.0 and v9.0, plus the last hand-written evaluation (commit 069f1158, 2021-07-01, "prepare for final HCE
version") taken with `git show`. Authors: Finn Eggers (Luecx: evaluation, tuner, network, board code) and Kim Kåhre (altarchess: almost
all of the search); guests with merged work: Jay Honnold (Berserk), Eugenio Bruno, kz04px, dsekercioglu, mhouppin, disservin.

How to read the sources below: a hash is a commit; "#N" is the pull request number in the merge message; "v9.0 `search.cpp` `pvSearch`"
is release + file + function. Gains are quoted as the commit gives them. Test bounds were [0, 5] until 2022-03 and [0, 2.5] after, so a
"passed" result with a point estimate of +3 is a pass, not a measured +3. "(inference)" marks my reading, not a stated fact.

Selection warning, valid for the whole report: Kim Kåhre's commits are almost all titled "test" with only a bench number; the idea is
named only in the merge message, and often not even there. About 25 merged search changes carry a result and no description at all. I
opened the diffs of the ones that mattered (listed in section 10); the rest are named by their branch name only.

## 1. The short version

- **The search read the evaluation's threat terms from 2021-05 on, and nearly every cut got a threat guard.** The hand-written eval kept
  "pawn attacks minor/rook/queen, minor attacks rook/queen, rook attacks queen" in a separate per-side sum (`evalData.threats`), and the
  search used it to gate reverse futility, null move, a depth-1 cut and ProbCut (#70 passed [0, 5] at +6.32 ± 4.61; #91 +3.48 ± 2.80;
  #101 +6.69 ± 4.69; #71 ProbCut only when the mover has threats, +4.46 ± 3.52). When the network replaced the eval the threats had to
  be recomputed in the search and were worth re-adding (#106, +4.81 ± 3.66, "this now has to be calculated separately from eval so its
  somewhat of a slowdown"). Re-tuning those gates after the network gave the largest search gains of 2021 (+10.43, +8.56, +10.11).
- **"Improving" in reverse futility passed only together with the threat condition** (#150: "Introduce Improving condition to static
  null move pruning but with additional enemy threat condition", tested twice: +10.44 ± 5.33 and +6.02 ± 4.00). This is the clearest
  "cut with a guard" pair in the log.
- **The share of nodes spent on the best root move came in on 2021-07-12** (#115, branch `nctm5`, so about the fifth attempt:
  +9.89 ± 5.60 at one thread, +10.07 ± 5.53 at four). Three follow-up hand tunes of the time manager added +2.78, +7.22 and +8.34 in the
  next two days. Stockfish later took it with the note "idea from Koivisto" (bf2c7306, from our Stockfish report).
- **The same node share is used inside the tree, which I have not seen elsewhere.** A fail-low node deeper than 7 where more than half
  of the node's work went into one move is stored as `FORCED_ALL_NODE`; when that entry is met again at a non-PV node its move is
  searched one ply deeper (#153, tested twice: +3.01 ± 2.36, +2.19 ± 1.76; widened by #154, +4.34 and +2.85).
- **The threat history is not Koivisto's own idea by its own account.** The commit says "a brilliant idea by Connor, the author of Seer,
  using Koivisto type threats for history" (2bce0753, 2021-11-24, tested twice: +4.63 ± 3.17, +4.06 ± 2.92). It did not add a table: it
  **replaced** the plain from-to history with `th[side][square of the first threat against the mover, or 64][from-to]`.
- **The hand-written evaluation lasted 13 months and ended as a table engine.** Its strongest single items were king-relative piece
  tables ("kingp psqt" +15.16 ± 7.85, #36; pawn table relative to the enemy king "+18" by the author's note, d60d26e8), endgame scaling
  by the stronger side's pawn count (#77, +13.76 ± 7.42), and passed pawns near the edge (#82, +13.97 ± 7.48). King safety was rewritten
  three times and its last form (quadratic danger, #90) was worth +9.02 ± 5.71.
- **The network came on 2021-07-07 (v5.0) with no measured number in the commit**; the second net two weeks later "gains about 100 elo"
  (5847145c). Later nets: +35.74 ± 3.92 (king-side-relative inputs, 387f94c5), +16.37 ± 4.48, +30.25 ± 3.05 (10 billion positions),
  +19.41 / +20.02 (data shared with Berserk). The search bench fell from 7.8 M nodes at v5.0 to 3.9 M at v7.0: the pruning was
  re-tuned much tighter once the eval was a network (inference from the bench lines).
- **Scaling the network's output by game phase was worth more than most search ideas**: "scale down eg eval & scale up middle game eval"
  +7.57 ± 4.60 (#143); tuned again with a game-based tuner +9.28 ± 4.50 and +9.98 ± 4.68 (6f6eecab); a flat 1.25× +2.68 and +5.65 (#208).
- **"Both individual ideas seem to lose, while together they gain"** (#48, 2021-02-19, tested twice: +2.41 ± 1.69 over 74,094 games and
  +6.92 ± 4.86). The two parts: the per-side reduction asymmetry extended from the root to every PV node, and a singular move cancelling
  the reduction its parent applied. The team also merged pairs of failed ("yellow") patches as one test three times and passed each time.
- **Things that were taken out and passed**: the real internal iterative deepening for a one-ply depth cut (+9.44 ± 5.74 at 60+0.6,
  #16), the SEE guard on the check extension ("always extend", +25.50 ± 10.20 at 60+0.6, #10), the tempo bonus (#188), the
  `enemyThreats < 2` guard of reverse futility (babb6197), bishop checks in king safety (625d3ce6, "tuned negative and gained when
  removed").
- **Method changed three times**: fixed-game cutechess runs with wide error bars (to 2020-09), SPRT on OpenBench with [0, 5] (from
  2020-09-15), every patch "tested twice as usual" (from 2021-10-25), bounds [0, 2.5] (from 2022-03-08).
- **Never present up to the last commit (2023-02-08)**: correction history, continuation history beyond plies 1 and 2, a history-based
  extension, double extensions, cut-node flags in the search signature. "Not in the code" is all I can say; the log cannot show failed tests.

## 2. Timeline

Dates are the last commit of each log file. "No number" means the commit carries no test.

| release | date | added | removed / changed back | biggest measured items | rating jump stated |
|---|---|---|---|---|---|
| v1.0 | 2020-09-02 | Bitboards, PVS, qsearch, SEE, LMR, check extension, IID, null move, razoring, SEE pruning, singular extensions (62fdc98e), one killer, late-move pruning, history + counter-move history, TT-score-as-eval (ef1bdb07), time manager, Syzygy; float eval with own gradient-descent tuner (93bb7cf0), CLOP for search margins (127fe412) | recapture ordering tried, −8.50 ± 9.69 (1543f07b), kept anyway in the capture score | "hash table usage improvements" +62.67 ± 14.37 (0d70750f); root-side LMR asymmetry +49.85 ± 25.36 (a3a412c8); knight/queen distance to enemy king +37.49 ± 24.02 (06a3240c); eval changes +29.3 ± 18.6 (a4212552); move ordering speed "+25" | none |
| v2.0 | 2020-09-08 | Lazy SMP (e055ca1a; "scales up to 32 threads", ff026bd3), SEE cache, speedups, knight table tune | — | retuned tables +44.2 ± 26.3 over 387 games (07cd6cf5); knight table +11.3 ± 8.2 | none |
| v3.0 | 2020-10-17 | OpenBench SPRT; aspiration windows (c529d73f), tempo, counter-move history in LMR (#6), blocked pawns (#8), passer by rank (#9), endgame material (#11), integer "linear" eval (3f876080), null-move depth by eval margin (ef631b81) | SEE guard on check extension removed (#10); SEE cache switched off for development | always extend checks +25.50 ± 10.20 at 60+0.6; blocked pawn +17.67 ± 8.85; passer rank +15.91 ± 8.41; counter-move LMR +13.95 ± 7.69 | none |
| v4.0 | 2020-11-09 | TT replacement (#14), tuned pawn tables (#15), eval reuse after a null move (#17), fewer clock calls (1279c251), early stop after an iteration (#18), cyclic time control (#23), singular extension also from PV entries, pruning at PV nodes, bishop/pawn colour tables (#24) | real IID replaced by `depth--` without a hash move (#16) | cyclic TC +84.12 ± 20.83 at 40/15; tuned pawns +22.83 ± 10.79; TT replacement +16.60 ± 8.35; eval reuse +15.94 ± 8.35 | none |
| v5.0 | 2021-07-07 | Capture history (#28), history pruning (#29), multi-cut (#30), counter-move heuristic (#39), king-relative piece tables (#36), Adam tuner (9f8ccd73), draw scores from the node counter (#54), null-move asymmetry in the TT (#56), threats in the eval (#61, #62) and in the search (#70, #91, #101), ProbCut (#71), incremental material (9b4b482b), lazy eval (371cfb43), new king safety (#90), passers reworked, endgame pawn scaling (#77), root LMR re-search step by step (#99); **then the network** (2b88a9d5) | whole hand-written eval, lazy eval, tuner removed at v5.0; under-promotions out of qsearch (#88); bishop checks out of king safety (#92) | kingp psqt +15.16 ± 7.85; passed pawn edge distance +13.97 ± 7.48; endgame pawn scale +13.76 ± 7.42; pawn threats +12.35 ± 7.04; root LMR +11.82 ± 6.61; fail-soft +11.51 ± 6.82 | none (network: no number) |
| v6.0 | 2021-07-21 | Node-share time manager (#115) and three tunes; threat gates re-tuned (#109, #110); fail-high depth reduction in aspiration (#111, credited to Houdini); improving in history pruning (#114) | — | new net "about 100 elo" (5847145c); qsearch fail-soft +12.89 ± 6.65 (#112); threat pruning tune +10.43 ± 6.04; node share +9.89 ± 5.60 | "about 100 elo" for the net |
| v7.0 | 2021-10-31 | `maxImprovement` table and futility on it (#121, #130), LMR on equal captures (#122), no reduction for very high history (#126), "behind null move" extended to LMR (#136), early-time extra reduction (#142), eval phase scaling (#143), quiet king moves in qsearch when in check (#145, #146), follow-up history (#149), improving + threats in RFP (#150), `FORCED_ALL_NODE` (#153, #154), 1024-neuron net on 1.8 billion depth-10 positions (3cb15a3e) | evasion extension in (#128, +5.54 ± 3.75) and out a week later (#134, passed [−5, 0]) | net +29.69 ± 6.63 (060ec76d, bounds [0, 2.5] at wider confidence); improving RFP +10.44 ± 5.33; threat + improving +10.11 ± 5.45; eval scaling +7.57 ± 4.60 | none |
| v8.0 | 2022-03-15 | Staged move generation (#162), threat history (2bce0753), eval stored in the TT with a 32-bit key (#171), king-side-relative net with two 512 accumulators (387f94c5), ARM NEON, time manager rework with a score term (#180), speedups (#183, #184, #185) | plain butterfly history (replaced by threat history); step-by-step root LMR re-search (97ba9e23); tempo (#188); knight under-promotion back (#175, "likely loses 1 or 2 elo ... we decided to literally not care") | net +35.74 ± 3.92 at 30+0.3; net +16.37 ± 4.48; cyclic TC fix +15.81 ± 8.24; memcpy out of eval +11.71 ± 5.36 | none |
| v9.0 | 2023-01-15 | Low-depth singular extension from static eval (#192), less LMR for moves that make new threats (#193), accumulator reset table (9db067ed), game-tuned eval scale and phase weights (6f6eecab, ae6f1aaf), razor margin linear in depth, ProbCut beta bound (babb6197), 1.25× eval scale (#208), capture ordering by SEE + history (#210), LMR by distance of eval from alpha (#227), 10-billion-position net, net on shared Koivisto + Berserk data (2809ac58) | RFP's `enemyThreats < 2` guard; MultiPV added (#216) and reverted (#226); fail-high from razoring at depth 1 (#223); own phase formula simplified (#205, merged with LLR 0.47 of 2.94) | net +30.25 ± 3.05; shared-data net +19.41 ± 6.65 and +20.02 ± 6.80; eval scale +9.28 ± 4.50 and +9.98 ± 4.68; "texel tuned a few scalars" +9.26 ± 4.43 (5e20e4f5) | none |
| after | 2023-02-08 | Move generator rewritten (#230), clean-ups | — | "a crucial bug which resulted in invalid TT entries, especially at short TC (~20 Elo)", accumulator updates "~8", memcpy handling "~7", king history "~5" (bf40b1b7, the author's own estimates) | none |

No commit states a rating-list number.

## 3. What came in, by subsystem

### 3.1 Node-level cuts

- **Reverse futility ("static null move pruning").** v2.0: `depth <= 6 && staticEval >= beta + depth * FUTILITY_MARGIN`, returns the eval
  (v2.0 `search.cpp` `pvSearch`). 2021-06-10: not when the opponent's threat sum is 43 or more in middlegame units (#91, +3.48 ± 2.80).
  After the network: threat count below 2 (#106), margins re-tuned (#108, +3.91 ± 3.07). 2021-10-25: one margin step less when improving
  **and** the opponent has no threat (#150, +10.44 / +6.02). 2022-05: the `< 2` guard removed as a simplification (babb6197, passed
  [0, 2.5] at +2.11 ± 1.68). v9.0: `depth <= 7 && staticEval >= beta + (depth - (isImproving && !enemyThreats)) * 68`.
- **Depth-1 threat cut.** `depth == 1 && staticEval > beta && ownThreats && !enemyThreats → return beta` (#101, aba7819f, +6.69 ± 4.69,
  message "Do some funny pruning thingies"). After the network the own-threat condition went and a margin came: `staticEval > beta + 30
  && !enemyThreats` (#109), then `+ (isImproving ? 0 : 30)` (#125, 0b2b6bc1, +10.11 ± 5.45). Still in v9.0.
- **Null move.** v1.0 basics; "no null moves with only pawn material" (52ceacc2). Depth: `depth/4 + 3`, plus up to 3 more from
  `(staticEval − beta) / FUTILITY_MARGIN` (ef631b81, +10.0 ± 7.8 over 3,688 games). Not at depth below 5 when the opponent has a
  threat, and at depth below 5 only when eval is 30 above beta (hce `search.cpp`, the #70 family). Returns the score, not beta (#96,
  +4.51 ± 3.46). No verification search at any time.
- **Null-move asymmetry (own idea, 2021-04).** A TT entry of any depth cuts a node directly after a null move if its score is at or
  above beta: `en.depth + (!previousMove && ttScore >= beta) * 100 >= depth` (#56, +7.92 ± 5.42). Stated reason: "if the nullmove
  search fails high for our opponent, we don't cut anything, we still do a normal search. Thus the standard of proof required is
  different." Extended in #79 (+5.53 ± 4.15): the whole subtree under a null move carries `behindNMP` (the side that made the null
  move), and that side's late moves get one more ply of reduction. #136 (+2.02 ± 1.56) set the same flag, for the other side, under
  any reduced move. Both are in v9.0 (`lmr++` when `activePlayer == behindNMP`); details in 8.3.
- **Razoring.** qsearch when eval + margin is under beta at depth ≤ 3 (ec7d9b98, 2020-06). Margin made linear in depth in 2022
  (babb6197, +5.10 ± 3.14). The depth-1 fail-high return removed (#223, no number).
- **ProbCut.** 2021-05-18 (#71, +4.46 ± 3.52): captures only, qsearch first and a `depth − 4` search only if qsearch passes, margin
  `beta + 100` (130 in v9.0), **only when the mover has a threat**, and not when the TT says the hash move will not reach it. "Limit
  probcut" (#104) took 81,784 games to pass at +2.25 ± 1.56.
- **No-hash-move depth cut.** Real IID until 2020-10 (v2.0: `depth >= 6 && pv && !hashMove`, search at depth − 2). Replaced by
  `if (depth >= 4 && !hashMove) depth--` on Ed Schröder's forum post (#16, +9.44 ± 5.74 at 60+0.6). Unchanged to v9.0.

### 3.2 Move-level pruning and reductions

- **Late-move pruning.** e694cfa8 (2020-06, "modest elo gain, maybe better move ordering would help"). A table by improving and depth;
  v9.0 `lmp[2][8] = {{0,2,3,5,8,12,17,23},{0,3,6,9,12,18,28,40}}`. Once it fires, the picker only returns captures and quiets that land
  on a square from which the enemy king can be checked (#89, +4.94 ± 3.82; v9.0 `newmovegen.cpp` `nextQuiet`).
- **History pruning.** 2020-11 (#29, +8.59 ± 5.70). "Don't history prune moves with positive history" (#72, +4.66 ± 3.67). Scaled by
  improving (#114, +2.84 ± 2.27). v9.0: skip when the summed history is below `min(140 − 30·depth·(depth + improving), 0)`.
- **SEE pruning.** Captures from 2020-06 (7271addf), quiets from 2020-11 (#27, +6.31 ± 4.64). From 2021 it uses the depth after the
  expected reduction ("moveDepth"), `−40·moveDepth` for quiets up to moveDepth 8 and `−100·moveDepth` for captures up to 5 (hce and v9.0).
- **Futility on a learned table (own idea, 2021-07).** `maxImprovement[from][to]` holds the last observed change in static eval caused
  by a move with that from-to (written at the child: `−staticEval − parent eval`). A quiet move is skipped when
  `maxImprovement + moveDepth·68 + 100 + eval < alpha` at moveDepth ≤ 7 (#121 at moveDepth 1: +8.99 ± 5.21; #123 at 2: +2.54 ± 2.03;
  #130 general form: +3.84 ± 2.93). In v9.0 unchanged. It is a futility test that knows something about the move without making it.
- **LMR.** Formula `1.25 + ln(d)·ln(m)·100/267` (v9.0 `initLMR`). Adjustments in v9.0 `pvSearch`, with the commit that brought each:
  history / 150 (from 2020-06; divisor tunes #42 +5.05, #43 +3.17); +1 not improving (v4.0); −1 at PV; −1 or −2 killer; +1 behind a
  null or reduced move (#79, #136); +1 for one side in the subtree of a PV node's moves (a3a412c8, #35, #48; see 8.3); +1 while less than a tenth
  of the move's time is used (#142, +4.44 ± 3.27); `+min(2, |eval − alpha| / 350)` (#227); −1 per new threat the move makes (#193,
  +2.60 ± 2.01 and +1.32 ± 0.98 over 238,440 games); no reduction at all when history is above 256 for a capture or 512 for a quiet
  (#126, +4.01 ± 3.00). Captures with SEE ≤ 0 are reduced (#122, +2.74 ± 2.21). The second move is reduced when there is a hash move
  (#133, +3.57 ± 2.76).
- **Singular extensions.** 2020-06-25 (62fdc98e), depth ≥ 8, half-depth exclusion search, margin `depth·2` under the TT score. Multi-cut
  on 2020-11-15 (#30, with history scores on the skipped move: +7.63 ± 5.19). A singular move cancels its parent's reduction (#48). Not
  after a check extension (#87, +2.64 ± 2.02 over 50,476 games). `betaCut` capped at beta, "make sure we don't singularly extend just
  because the best move is super winning" (#157, +6.58 ± 3.93 and +7.84 ± 4.45). No double extension, no negative extension by v9.0.
- **Low-depth singular extension (own idea, 2022-03).** Below depth 8, at a non-PV node, the hash move from a cut-node entry is extended
  one ply when the node's static eval is more than 25 below alpha: the stored move beat beta while everything quiet looks bad (#192,
  +2.77 ± 2.10 and +8.29 ± 4.22). No search is spent on the test.
- **Check extension.** With an SEE > 0 guard in v2.0; guard removed (#10, +25.50 ± 10.20); limited to depth > 4 (#152, +5.18 / +7.57).

### 3.3 Move ordering and history

- v2.0 (`MoveOrderer.cpp`): everything scored up front; hash move, good captures by MVV-LVA with a recapture point, promotions, one
  killer, then `history[side][from][to] + cmh[prevPiece][prevTo][side][piece][to]`. Gravity update `±(d² + 5d)` scaled by the distance
  to the maximum from the first version (History.cpp `addHistoryScore`); every quiet in the list before the cutoff move got the malus.
- Fixes that were worth as much as new tables: no quiet-history update when a capture cut (#55, +5.44 ± 4.15); history was being
  updated for moves never searched (#73, +5.06 ± 3.88); killers of the grandchild ply reset (#45, +5.14 ± 3.91).
- Capture history `[side][from-to]` (#28, +5.18 ± 3.88). Counter-move heuristic (#39, +8.48 ± 5.54). Follow-up history, the same table
  shape keyed by the mover's own previous move (#149, STC +2.68 ± 2.15, LTC +3.55 ± 2.42; a fix to it in #161 passed twice).
- **Threat history** (2bce0753): see section 8.1. v9.0 `getHistories`: `(2·fmh + 2·cmh + 2·th) / 3` for quiets, capture history alone
  for captures. There is no plain butterfly table and no pawn-structure or eval-keyed table at the end.
- Staged generation only in 2021-11 (#162, +5.42 ± 3.49, and +5.16 ± 2.40 over 20,000 fixed games): hash move, good captures (SEE ≥ 0,
  by SEE + capture history + recapture bonus), two killers, quiets, bad captures. Before that 18 months of full generation and scoring.
- History bonus `min(d² + 5d, 384)`, malus capped at 128 after #214 ("reduced max history penalty & increased max history bonus",
  +2.08 ± 1.66 and +3.50 ± 2.48). The depth passed in is one higher when the node's eval was below alpha (v9.0 `updateHistory(depth +
  (staticEval < alpha))`, came with #153's neighbourhood; the commit is not described).

### 3.4 Transposition table and static eval

- **The TT score replaces the static eval when its bound allows** (ef1bdb07, 2020-07-07, "better eval from tt", no number; in v2.0
  `pvSearch`: exact entry, or lower bound above the eval, or upper bound below it). It has steered every eval-based cut since the first
  release. In v9.0 the improving flag is computed from the raw eval **before** the replacement and the cuts use the replaced value.
- Replacement scheme with a depth margin that depends on the entry (#86, Jay Honnold, +6.34 ± 4.55 then +2.83 ± 2.84 for the variable
  margin). Qsearch stores a capture that beats beta at depth 1 instead of 0 when it does not give check, "in case the same capture
  would improve on beta in ordinary pvSearch too" (v9.0 `qSearch`; came with #37, +6.77 ± 4.80).
- The eval is stored in the entry and the stored key cut to 32 bits (#171, 2021-12: +1.41 ± 0.94 over 128,544 games, then
  +6.14 ± 3.76). Prefetch (#32; earlier prefetch #185, +3.29 / +7.04).
- After a null move the child's eval is the negated parent eval plus twice the tempo, no evaluation call (#17, +15.94 ± 8.35; v4.0
  `pvSearch`). This went away with the network's incremental accumulator (inference: not in v7.0 `pvSearch`).
- Hash-move bookkeeping at fail-low nodes: keep the old cut-node move (#154), store no move when the best score only equals alpha
  (#156, +5.40 ± 3.57 and +5.83 ± 3.69; refined in e8875580, "really just a fix to something that already somehow gained before").

### 3.5 Quiescence

- Captures with SEE < 0 skipped; TT probe and store from the start. "If we have a really good capture in qsearch, just return beta"
  (#63, +6.94 ± 5.05): in v9.0 `if (see + stand_pat > beta + 200) return beta`, tested on SEE instead of piece values since #148
  (+3.51 ± 2.69). Fail-soft (#112, +12.89 ± 6.65). No under-promotions (#88, +5.26 ± 3.99). In check: quiet king moves are generated
  too (#145, +3.53 ± 2.73), limited (#146, +2.46 ± 1.97). No checks otherwise, no delta pruning by margin beyond the +200 rule.
- "We know we'd get a qsearch cutoff anyway, so no need to drop in qs" (#65, +4.13 ± 3.25): a depth-0 shortcut on the tempo-corrected eval.

### 3.6 Time management

- v2.0: `time/40 + inc`, hard bound three times that, and "not safe to stop" when the best move changed within the iteration or the
  score fell by 60 (v2.0 `TimeManager.cpp` `computeSafetyToStop`).
- 2020-10/11: stop after a finished iteration when little time is left (#18, +3.44 ± 2.76 over 29,896 games), a different divisor
  (#19, +10.36 ± 6.26 at 30+0.3), fewer clock calls (1279c251, +13.42 ± 7.44), cyclic controls (#23, +84 at 40/15; fixed again in
  #46 +13.12 and #181 +15.81: the cyclic case broke three times).
- 2021-07-12: node share (#115), section 8.2. Then: a larger share of the increment (#160: +2.61 STC, +3.46 LTC; #173: +4.76, +4.48).
- 2022-03: rework in two patches, each tested twice (#180: +6.00, +3.78; +3.92, +4.23). v9.0 `setMatchTimeLimit`: target
  `2·inc + 2·time/movesToGo`, hard bound `time/2`; `rootTimeLeft`: stop when `elapsed > target · (110 − min(share, 90))/100 ·
  clamp(50 + scoreDrop, 50, 80)/65`. In v9.0 `bestMove` the "previous score" in that drop is only written while depth < 6, so from
  depth 6 on the drop is measured against the depth-5 score, not the last iteration (I cannot tell whether that is meant).

### 3.7 The hand-written evaluation (2020-05 to 2021-07-07)

- **Start**: float weights, tapered by a phase, mobility through a square-root table, a 100-entry king safety table indexed by attack
  units (v2.0 `eval.cpp`). Tuned from the second week by the author's own gradient descent on game results (93bb7cf0, 2020-06-10).
- **2020-10**: rewritten as integers with packed mg/eg pairs ("made eval linear", "rewrote eval", "got rid of all float": 3f876080,
  5e12d2a0, f2b40ea7), so the tuner could take exact gradients. v4.0 `eval.cpp` has piece tables in two versions, kings on the same
  wing and on opposite wings, mirrored so the own king is always on one side (`psqt_*_same_side_castle`, `_opposite_side_castle`).
- **2020-12 to 2021-01**: tables relative to the kings. Final form (069f1158 `psqt.h`): `piece_our_king_square_table[5][15×15]` and
  `piece_opp_king_square_table[5][15×15]`, indexed by the rank and file distance between the piece and the king, for all five piece
  types, added to the wing tables and material and folded into one precomputed `piece_kk_square_tables[wK][bK][piece][square]`. The
  search updated that sum incrementally in the board ("incremental material updates", 9b4b482b, +6.10 ± 4.52). Steps with numbers:
  "kingp psqt" +15.16 ± 7.85 (#36); "tuned pawn_opp_king_table (local: +12 elo)", "+18 elo" in the version commit (3b77ead0, d60d26e8).
- **Tuner**: Adam with threads (9f8ccd73, 2021-01), "IMPORTANT TUNER FIX ... fixed attacks for king safety" (a9d2ab70), re-tuned on 50
  million positions instead of 30 million (5340c2ec). The king safety commit credits "Andrew Grant's concepts found in his texel tuning
  paper" (069f1158 `eval.cpp` comment above `computeKingSafety`).
- **Terms in the last version** (069f1158 `eval.cpp`): mobility tables per piece with x-ray through own queen/rooks; hanging pieces by
  type (unattacked at all); pinned pieces in a 15-entry table by pinned and pinning type; passers by rank plus doubled, blocked,
  defended, helper, covered promotion square, rule of the square, edge distance, king tropism; candidates by rank; isolated, doubled,
  backward, open, blocked, connected pawns; knight outpost; knight and queen Manhattan distance to the enemy king (from 2020-07, kept
  to the end); rook on open / half-open file and on the enemy king's line; bishop pair, fianchetto, "stunted" bishop, bishop versus
  own and enemy pawns on its colour (two 9-entry tables) and enemy pieces on its colour; king pawn shield and enemy pieces next to the
  king; castling rights; minor behind pawn; the six threat terms; side to move.
- **King safety, three forms.** (1) Table by attack units (v2.0 to 2021-06; "retuned safety table" 48fb9971). (2) "Safe checks" added
  2021-03 (77358b85, no number). (3) Quadratic (#90, 2021-06-10, Jay Honnold, +9.02 ± 5.71): `danger = attackWeight·attackCount +
  58·weak squares in the zone + 76·safe queen checks + 62·safe rook checks + 116·safe knight checks − 182 if the enemy has no queen +
  file status of the king's file`, scored `−danger²/1024` in the middlegame and `−danger/32` in the endgame. File status added a day
  later (#95, +2.76 ± 2.13 over 46,640 games).
- **Endings.** `egScore·(120 − (8 − pawns of the side ahead)²)/100` (#77, +13.76 ± 7.42); a side without mating material has its
  score divided by 10 (`hasMatingMaterial`); endgame material values (#11, +11.85 ± 6.87). No specialised endgame functions, no
  opposite-bishop rule, no king-and-pawn knowledge beyond the passer terms. Tablebases did the rest.
- **Lazy eval** existed for ten weeks: material + tables only when that is 803 below alpha or 392 above beta, bounds tuned (371cfb43,
  2021-04-28, +5.12 ± 3.93). It needed the incremental material sum first (9b4b482b, one day earlier).
- **How far it got**: no rating in the log. Its last commit is 069f1158 (v4.83 by the engine's own counter); 83 version steps in the
  eight months after v4.0, roughly half of them eval.

### 3.8 The network (from 2021-07-07)

- v5.0: 2 × 6 × 64 = 768 inputs, 512 hidden, one output, 16-bit weights, incremental (v5.0 `eval.h`). No test in the commit. The first
  net files appear on 2021-06-29/30 while eval terms were still being merged ("added new net", "efficient updates").
- 2021-07-21: new net with a quantisation change, "gains about 100 elo" (5847145c). 2021-08: read weights directly, more epochs "gaining
  10 elo" (3f0d7ee5); newer data (650 million) and better input updates +29.69 ± 6.63 (060ec76d).
- v7.0: 1024 hidden; "1.8 b depth 10 fens, Adam(0.01, 0.99, 0.999, 1e-8), MSEMix(0.5)" (3cb15a3e).
- 2021-11 to 2022-01: "half-kingside-relative" inputs with two 512-neuron accumulators (eb35a722), then +35.74 ± 3.92 (387f94c5). v9.0
  `eval.h`: 16 king buckets, 2 × 512 → 1; an accumulator table per bucket and mirror so a king move refreshes by difference instead of
  from scratch (9db067ed, +3.93 ± 2.69 and +7.67 ± 4.03).
- 2022-06: 10 billion positions, 7.5 new + 2.5 old, +30.25 ± 3.05. 2023-01: Koivisto + Berserk data and a shared trainer, +19.41 ± 6.65
  and +20.02 ± 6.80 (2809ac58).
- The data generator and the trainer are not in this repository; the log only names sizes and depth.

## 4. Taken out, undone or simplified

| what | in | out | how long | stated reason | came back? |
|---|---|---|---|---|---|
| Recapture-first ordering as its own rule | 2020-08-17 (b514f64c) | — | — | tested −8.50 ± 9.69 over 2,534 games and committed anyway | stayed as a small bonus in the capture score to v9.0 |
| SEE cache | 2020-09 | off in dev 2020-09-23 (e6d3676f) | 2 weeks | "should be disabled in development versions so tuning etc. is easier" | no |
| "higher perft speed" | 2020-09-18 (741385ea) | same day (036b4154) | hours | "due to regression": the revert passed at +9.83 ± 6.25 | no |
| SEE guard on check extension | 2020-06 | 2020-10-09 (#10) | 4 months | none; +25.50 ± 10.20 at 60+0.6 | no; a depth > 4 limit came a year later (#152) |
| Real IID | 2020-06-08 (9ae617d2) | 2020-10-27 (#16) | 4.5 months | Ed Schröder's idea; +9.44 ± 5.74 | no |
| Float eval with square-root mobility | 2020-06 | 2020-10-13/17 | 4 months | exact gradients for the tuner (inference from "made eval linear") | no |
| Fianchetto as an exact pattern | 2020 | 2021-05-26 (#80) | about 8 months | "VERY SPECIFIC. It tuned terribly as a result and needed a rework" | yes, as "bishop sees two centre squares through pawns", +6.10 ± 4.84 on [−1, 4] |
| "Open pawn" penalty on defended pawns | 2020 | 2021-05-27 (#84) | — | "tuned negative making Koivisto think pawns on semi-open files are weak. This is not the case for pawns that are defended by other pawns" | the term stayed, narrowed; +7.02 ± 4.86 |
| King safety table by attack units | 2020-06 | 2021-06-10 (#90) | 12 months | "allows more granularity between certain scenarios that weren't possible in the array indexing method" | no |
| Bishop checks in king safety | 2021-06-10 | 2021-06-11 (#92) | 1 day | "tuned negative and gained when removed" (code comment) | no |
| Under-promotions in qsearch | start | 2021-06-07 (#88) | 12 months | "should essentially be a speedup"; +5.26 ± 3.99 | no |
| Knight under-promotion in the main search | removed with staged movegen (inference) | back 2022-02-24 (#175) | about 3 months | "likely loses 1 or 2 elo at stc but we decided to literally not care" | yes |
| The whole hand-written eval, lazy eval, tuner, eval threats | 2020-05 | 2021-07-07 | 13 months | network | threats came back the same day as a search-side count (#106) |
| Eval reuse after a null move | 2020-10-30 (#17) | with the network | 8 months | not stated | no |
| Evasion extension | 2021-07-26 (#128, +5.54 ± 3.75) | 2021-08-02 (#134) | 1 week | "simplify away incorrect extension", passed [−5, 0] at +1.26 ± 2.85 | no |
| A pruning condition | — | 2021-10-10 (#141) | — | "simplify away pruning condition"; +3.22 ± 2.56 on gain bounds | — |
| Step-by-step re-search of reduced root moves | 2021-06-27 (#99, +11.82 ± 6.61) | 2021-11-19 (97ba9e23, in #161) | 5 months | none; #161 passed twice | no |
| Plain from-to history | 2020-06 | 2021-11-24 (2bce0753) | 17 months | replaced by threat history | no |
| Tempo: eval bonus | 2020-09-15 (#3); as +10 on the net output 2021-11-06 (#159, +6.25 / +4.67) | 2022-03-13 (#188) | 4 months in the last form | none; removal passed [0, 2.5] twice (+1.86 ± 1.50 over 101,000 games; +1.20 ± 0.80 over 351,856) | no |
| RFP guard "opponent has fewer than 2 threats" | 2021-06-10 (#91) | 2022-05-22 (babb6197) | 11 months | "a simplification for static null move pruning"; +2.11 ± 1.68 | the improving-and-no-threat form stayed |
| MultiPV | 2022-06-17 (#216) | 2022-09-13 (#226) | 3 months | none | no |
| Razoring's fail-high return at depth 1 | 2021 | 2022-09-09 (#223) | about a year | none, no number | no |
| Own phase formula in eval scaling | 2021-10 | 2022-05-18 (#205) | 7 months | "simplify out phase calculation"; merged at LLR 0.47 of 2.94, +0.97 ± 0.93 over 253,040 games | — |

Reverts for bugs, not ideas: search class wrap undone for SMP (5433074a) and redone the same day; "Undid last patch".

## 5. Worked only after something else

1. **Improving in reverse futility needed the threat condition** (#150, 2021-10-25). The message says the improving condition was
   introduced "but with additional enemy threat condition". The engine had had `isImproving` since 2020-09 (LMP), and reverse futility
   since 2020-06, without combining them for 16 months. The log does not show the failed plain version, but the wording and the gap say
   it was tried (inference). The form: the margin is one depth step smaller only when improving and the opponent attacks nothing.
2. **Threat gates needed threat terms in the eval first.** Pawn threats entered the eval on 2021-04-13 (#61, +12.35 ± 7.04; #62,
   +10.31 ± 6.33). Five weeks later the search began to read them (#70, 2021-05-17), then #71, #91, #101. The author calls it "reuse
   evaluation information in search". Order: eval term → separate accumulator in the eval → search gate.
3. **The threat gates had to be re-tuned when the eval changed, and that paid twice.** At v5.0 the threat sum (in eval units, threshold
   43) became a count. #106 re-added the gates (+4.81 ± 3.66), then hand tunes: #109 +10.43 ± 6.04, #110 +3.29 ± 2.64, #124
   +8.56 ± 4.99, #125 +10.11 ± 5.45. The same gates had been worth +3 to +7 when first added under the hand-written eval.
4. **Lazy eval needed incremental material** (9b4b482b on 2021-04-27, 371cfb43 on 2021-04-28). The material + table sum was already in
   the board, so the lazy exit cost nothing to compute.
5. **Two search ideas that each lost alone and gained together** (#48, section 1). The singular-cancels-reduction part needs the
   reduction to be passed down by pointer; the PV-wide side asymmetry changes which moves are reduced. No explanation is offered; the
   test was run twice "to make sure".
6. **Multi-cut passed only merged with a second failed patch** (#30: "combine 2 yellows", "multicut & history scores on skipMove",
   +7.63 ± 5.19). Again in #31 ("combine yellow search tweaks", +7.35 ± 4.85 at 60+0.6) and #227 (2022, +1.61 ± 1.28 and +1.31 ± 0.97).
   A warning as much as a method: three small non-passing effects were accepted this way.
7. **The node-share time manager came five days after the network** (#115, branch number 5). Whether the earlier four attempts were
   on the hand-written eval is not in the log. What the log does show: the three tunes right after it (#116 to #118) passed quickly
   and together are worth more than the idea itself. The scale was first `50/(20 + share)`, then `50/max(share, 50)` (ecc54092, 76d0c096).
8. **`FORCED_ALL_NODE` needed per-move node counts in every node**, which came in for the root time manager three months earlier
   (`nodeCount` in #115, reused as `bestNodeCount` in #153).
9. **Threat history needed the search-side threat bitboards**, which exist only because the network removed the eval's threat sum
   (#106 → `getThreats` returning bitboards in 2bce0753). Under the hand-written eval the threats were a score, not squares.
10. **History pruning and "no reduction above a history bar" followed history repairs.** #55 and #73 (wrong updates) are 2021-04/05;
    #72 (positive history exempt from pruning) is the day before #73; #126 (no reduction for very high history) is 2021-07. Before
    the repairs, pruned moves were being given a malus (#55's own note).
11. **Staged move generation came after the picker already skipped quiets.** #89 (2021-06) made the old picker return only captures
    and possible checks once LMP fired; #162 (2021-11) then generated quiets only when needed. The gain of #162 (+5.4) is the speed part.
12. **Eval stored in the TT made later use of the raw eval possible** (#171). In v9.0 the low-depth singular rule (#192) and the
    `maxImprovement` futility read the raw eval of the node (`EVAL_HISTORY`), not the TT-replaced one.

Contradiction to the "guards first" pattern: the SEE guard on the check extension and the `< 2 threats` guard on reverse futility were
both removed with a gain. Guards were kept only while they tested positive.

## 6. Tried more than once

- **Candidate passers**: Jay Honnold's branch is "candidate-passers-10" and the commit "Candidate Passers Take 10" (dc113034); the one
  that stayed scores them by relative rank only (+4.95 ± 3.81).
- **King safety**: three forms (section 3.7); the branch that passed is "newKingSafety3".
- **Time manager**: at least eight merged changes (#18, #19, #23, #46, #115 to #118, #160, #173, #180, #181, 6c505f95). The ones that
  stayed changed how much of the increment is used and the stop rule at the end of an iteration; the cyclic case was repaired three times.
- **Threat pruning thresholds**: #91, #109, #110, #124, #125, each a hand tune of the same two or three lines.
- **Quiet moves in qsearch**: #145 then #146 a day later to limit them.
- **Draw score**: the standard ±1 version and the "Beal effect" version were both committed as "StandardWay" and "CrazyWay"
  (5457fcb3, e32daf2c); the second was merged (#54, +9.48 ± 5.98). A later comment in the code says it "has not shown to be better in
  other engines" (v9.0 `pvSearch`).
- **Branch numbers as a count of attempts** (inference): `nctm5`, `forcedmove3`, `hashMoveUpdate4`, `dontlook4`, `extendevasion5`,
  `qschecks3`, `ht_threats2`, `threatprune2`, `tuneimp2`, `evalimp2`, `mob2`, `bounds22`, `crazy2`, `fm2`, `limitpc2`.
- **Recapture ordering**: failed as a rule (−8.5), survived as a 150-point term in the capture score (v9.0 `addNoisy`).
- **Search tuning by machine**: CLOP in 2020-07 (127fe412, 95c253c3), an own tuner in 2021-08 (#138, +2.03 ± 1.53 over 61,960 games),
  again in 2022-02 (#174, +4.19 and +1.82). Between them the constants were moved by hand, one or two at a time.

## 7. How they worked

- **Testing.** To 2020-09: cutechess runs stopped by eye ("1124 of 5000 games finished"), error bars of ±15 to ±26. From 2020-09-15:
  OpenBench SPRT, bounds [0, 5], 15+0.15 or 10+0.1 or 8+0.08, hash 16 MB then 8 MB; long control (60+0.6) for a few items. Non-functional
  changes on [−5, 0] (later [−2.5, 0]). From 2021-10-25 nearly every search patch says "tested twice as usual": two independent SPRT
  runs, both must pass. From 2022-03-08 gain bounds [0, 2.5], and the runs get long (100,000 to 350,000 games for +1 to +2).
- **Bench in every commit** from 2020-11-22, checked by a GitHub action against the binary (9bfa9d3b).
- **Version counter per merged gain** (v4.1 … v4.83, v6.1 …): the release notes are the merge log.
- **Eval tuning.** Own gradient descent on results from week 3; "blackbox tuning" of single terms by games (3ea4f609); Adam on 30 then
  50 million positions; a re-tune after most structural eval changes ("retuned", "tuned the shit"). New terms were usually added with
  tuned values in the same commit.
- **Search tuning.** Mostly by hand ("handtune", "random lmr stuff"). The stated logic is short and concrete, e.g. #142: "we need to
  consider cost vs benefit for early iterations. Cost = time spent while benefit is mostly in move ordering."
- **Network scaling by games**, not by loss: "used CTT to tune the scaling factors ... the tuner has estimated about +2 Elo which was
  debunked by both testing runs" (+9.28, +9.98). The author notes the tuning book and time control differed from the test's.
- **Quiet stretches.** 2021-02 to 2021-03 (search), 2021-08 to 2021-10, 2022-06 to 2022-09, and after 2023-02: Finn Eggers cleaned and
  rewrote (move generator twice, attack tables, time manager, UCI), each as a non-regression test. Releases follow bursts: 83 gains
  between v4.0 and v5.0 came mostly in April to July 2021.
- **Credit.** Messages name the source: Ed Schröder (IID replacement), Houdini (fail-high depth), Stockfish and Gary Linscott
  (ProbCut), Cheng's author (TT margin), Andrew Grant (tuning), Connor McMonigle of Seer (threat history), Ethereal (fianchetto).
- **What followed each change of method.** After SPRT: the rate of merged gains rose from a few per month to several per day in
  2020-11 and 2021-05. After "tested twice": no reverts of search ideas appear in the log again except MultiPV. After [0, 2.5]: gains
  of +1.3 to +2 are merged that would not have been tested before; the rate of merges falls sharply after 2022-06.

## 8. Unusual

### 8.1 Threats and attacked pieces inside the search

- **Definition** (v9.0 `search.cpp` `getThreatsOfSide`): a threat is a piece attacked by a cheaper one: pawn attacks on any piece,
  minor attacks on rooks and queens, rook attacks on queens. Both sides are counted at every node not in check. Nothing about
  defended or hanging.
- **Uses in v9.0 `pvSearch`**: (a) reverse futility margin one step smaller only with no enemy threat; (b) depth-1 cut only with no
  enemy threat; (c) no null move at depth < 5 under an enemy threat; (d) ProbCut only with an own threat; (e) the first threatened
  square keys the history table; (f) `getNewThreats(move)`: each newly attacked more valuable piece takes one ply off the reduction.
- **Worth**: #70 +6.32, #71 +4.46, #91 +3.48, #101 +6.69 (hand-written eval); #106 +4.81, #109 +10.43, #110 +3.29, #124 +8.56, #125
  +10.11, #150 +10.44 / +6.02 (network); threat history +4.63 / +4.06; new-threat LMR +2.60 / +1.32. All passed [0, 5] or [0, 2.5].
- **Stayed**: all except the `< 2` guard in (a).
- **Threat history in detail** (2bce0753; v9.0 `history.h`): `th[colour][threat square 0..64][from·64 + to]`, where the square is the
  lowest-indexed square holding a piece of the side to move that is attacked by a cheaper piece, 64 if none. Only one square is used
  even when several pieces are attacked. It replaced the butterfly table at the same weight (2/3 in the sum). Koivisto credits Seer's
  author for the idea of keying history by it; Stockfish's later commits credit Koivisto ("a mix of Koivisto's threat history and
  ...", 08e0f52b in our Stockfish report) and use from-square and to-square attacked flags instead of one square.

### 8.2 Share of nodes

- **Root** (#115; v9.0 `bestMove`, `rootTimeLeft`): `spentEffort[from][to]` sums the nodes under each root move over all iterations of
  this search (reset at depth 1); the best move's share in percent scales the soft time: at 90% or more the target is multiplied by
  0.2, at 10% by 1.0 (`110 − min(share, 90)`), before the score-drop factor (0.77 to 1.23). Taken over by Stockfish (bf2c7306) and since then by most
  engines.
- **Inside the tree** (#153, #154; v9.0 `pvSearch` end): at a fail-low node with depth > 7, if one move took more than half of the
  node's nodes, the entry type is `FORCED_ALL_NODE` with that move; at a later visit of that entry in a non-PV node the move gets +1
  ply (`en.type > ALL_NODE`). The same block keeps a previous cut-node's move at a fail-low. Worth +3.0 / +2.2 and +4.3 / +2.9. I know
  no other engine with a node-share extension; it is a singular extension measured in effort instead of score (inference).

### 8.3 Reductions with a side

- **"Worst move observation"** (a3a412c8, 2020-07-23, +49.85 ± 25.36 over 400 games). The code (v2.0 `pvSearch`): at the root a
  variable holds the root side while a later root move is searched, and the other side while the first root move is searched; in the
  subtree a late move gets one ply more reduction when its mover is **not** that side. So under the later root moves the
  **opponent's** late moves are reduced more, and under the first root move the root side's own late moves are reduced more. Why it
  helps is not stated beyond the title; my reading: under a move expected to fail, one refutation is enough and the refuter's other
  moves matter little (inference). Extended to every PV node in #48. In v9.0 it is `sd->reduce` / `sd->sideToReduce`. The first test
  was 400 games; later changes to it passed SPRT (#35 +4.84 ± 3.76, #48).
- **Behind a null move** (#56, #79; v9.0: `behindNMP` is the side that made the null move, `lmr++` when the mover is that side): in
  the whole subtree of a null-move search the null-mover's own late moves get one ply more reduction, and a stored fail-high cuts
  the node right after the null move at any depth. The comment in the code: "this is a sound reduction in theory".
- **Behind a reduced move** (#136, +2.02 ± 1.56 over 57,768 games): the same flag is set to the **opponent** of a move that was
  searched reduced, so in that subtree the replies' late moves get one ply more.
- **A singular child cancels its parent's reduction** (#48; v9.0: `depth += *lmrFactor; *lmrFactor = 0`): the reduced search of a move
  is deepened from inside when the reply turns out to be singular; the parent then sees `lmr == 0` and skips its re-search.
- **More reduction in the first tenth of the allotted time** (#142; v9.0 `isTimeLeft` sets `targetReached`).
- **Reduction by distance of the eval from alpha**, both directions (#227): `min(2, |eval − alpha| / 350)`.

### 8.4 How the evaluation feeds the search

- TT score as eval from 2020-07 (3.4). The eval's threat sum as a search input (8.1). Eval change per move as a from-to table (3.2,
  `maxImprovement`). Low-depth singular extension from eval versus alpha (3.2). History bonus one depth step larger when the node's
  eval was below alpha (3.3). Eval reuse across a null move (3.4). Network output scaled by phase after the fact (section 1). Each is
  a place where a static number replaces a search.

### 8.5 Other

- **Draw score from the node counter**: `8 − (nodes & 15)`, so −7 to +8, argued from the Beal effect (#54).
- **King-relative hand-written tables** (3.7) a year before its own king-bucket network: the hand-written eval already had the shape
  of the later network input (piece-square given both kings).
- **Qsearch stores a beta-cutting capture at depth 1.**
- **Two authors with a clean split**: one wrote nearly all search patches, the other eval, tuner, network and infrastructure. The
  third author's five weeks (Jay Honnold, 2021-05/06) produced ten eval gains in a row, most of them standard terms the eval lacked.

## 9. Against our engine

Our documents: `current/SEARCH-V2.md` (S), `current/TIME-MANAGER.md` (T), `current/EVAL-V2-CURRENT-CONFIG.md` (E). I read S §1 to §4
in full and grepped T and E; where I only grepped I say so.

| # | they had | we have | status |
|---|---|---|---|
| 1 | TT score replaces the static eval at the node when the bound allows (2020-07 on) | S §2 "node-entry eval" uses the static eval with correction history; the stored-score idea is designed on branch `tt-eval` (commit af623b1's message) | we do not have it (designed) |
| 2 | Threat count gates reverse futility, the depth-1 cut and shallow null move | S §2 `RFP_THREAT_GATE`: built, off | we have it in another form, off |
| 3 | Improving in RFP only together with "no enemy threat" | S §2 `RFP_IMPROVING_PCT 100` on since gen 7.12, without the threat condition | we have it in another form |
| 4 | ProbCut only when the mover has a threat, qsearch first | S §2 `ENABLE_PROBCUT`, margin 2200: built, off | we have it in another form, off |
| 5 | History table keyed by the first threatened square, replacing the butterfly table | S §4: butterfly + continuation histories; threat-aware scoring in the ordering (`THREAT_ORDER_W 100`, gen 6.3) | we have it in another form (ordering term, not a table key) |
| 6 | Less LMR for a move that newly attacks a more valuable piece | S §3 LMR row: base, history, cap, minimum; no such term listed | we do not have it |
| 7 | Node share of the best root move scales the time | T, the "node share" factor (`TM_SCALE` bit 1) | we have it |
| 8 | Node share inside the tree marks a "forced" fail-low move and extends it | nothing in S §2 / §3 | we do not have it |
| 9 | Futility from a from-to table of the last eval change a move caused | S §3 "futility of the child" evaluates the real child (with lazy eval); `FUTILITY_PARENT` is built, off | we have it in another form |
| 10 | Singular extension with multi-cut; a singular child cancels the parent's reduction; low-depth form from static eval | S §2 singular: isolated exclusion search, multi-cut and negative extension (gen 7.14); no cancel of the parent's reduction, no low-depth form | we have it in another form |
| 11 | Per-side reductions: root-side asymmetry, behind a null move, behind a reduced move; any-depth TT cut after a null move | S §1: our root has its own asymmetry (pre-search, root razor); nothing per side inside `sv2::negamax` | we do not have it |
| 12 | Check extension without an SEE guard, only at depth > 4 | S §3: `CHECK_EXTENSION 3` with `SEE_EXTEND_MARGIN 300` (a losing checker is not extended), capped per path | we have it in another form (their guard was removed for a gain; ours is on) |
| 13 | Lazy eval: material + tables only, far outside the window (10 weeks, then gone with the eval) | S §4 `LAZY_V2 7` at three sites, gen 7.1 | we have it |
| 14 | Tempo: added twice, removed with the network at [0, 2.5] | E §1 and the parked table: `TEMPO_V2_MG/EG 0 / 0`, parked with triggers (grep) | we tried it (parked) |
| 15 | Endgame score scaled by the stronger side's pawn count; score / 10 without mating material; king-relative piece tables | E: draw classifier shipped, `endgame_convertibility_scale` built (grep of E §2 / §6); I did not find king-relative tables in the lines I read | another form for the first two; not settled for the tables |

Also the other way round: we have correction history (S §2, gen 7.12) and reduction of losing captures (S §3, gen 7.15); Koivisto never
had the first, and reduced captures with SEE ≤ 0 through the normal table (#122).

## 10. What I could not settle, and what I did not read

Could not settle:
- **What the network was worth at v5.0.** No test in the commit. The only number is "about 100 elo" for the second net.
- **What the hand-written eval's rating was** at its end; nothing in the log.
- **The four failed forms of the node-share time manager**, of `FORCED_ALL_NODE`, and of improving-in-RFP without threats. The log
  holds only what passed.
- **Whether the threat history's single-square key was compared with other keys.** One commit, one form.
- **The "previous score" in the time manager's score-drop term** (3.6): meant or a slip.
- **About 25 search merges with a result and no description**, among them #113 `tweaklmp2`, #135 `pvlmr`, #147 `historytweak`, #151
  `checklmp2`, #44 `islegaltest`, #165, #170. I did not open their diffs.
- **Why the step-by-step root re-search left** (97ba9e23): the commit is a "test" inside a follow-up-history fix.
- **Which search constants were re-tuned because of the network** beyond the ones named (#108 to #110, #124, #125). The bench halved;
  the individual commits are mostly undescribed.
- **Who first had the threat-keyed history**, Seer or Koivisto: Koivisto's commit credits Seer's author for the idea and itself for
  the threat definition; I did not read Seer.

Did not read:
- v1.0, v3.0, v6.0, v8.0 source trees (only grep counts on v5.0 to v8.0 `search.cpp`); `Board.cpp`, move generation, SMP code, TT
  code, `gradient.h` (the tuner) in any release; the network inference code beyond the constants in `eval.h`.
- The v5.0 and v7.0 time managers (taken from commits and from v2.0 and v9.0 code).
- The `networks` sub-repository, the trainer and the data generator (not in the material).
- `STOCKFISH-SEARCH-HISTORY.md` beyond a grep for "Koivisto" (four lines, quoted above); the `reference/` files.
- Our `ENGINE-ORIENTATION.md` LMR table, `OPTIMIZATION_LOG.md`, and E beyond grep hits, so rows 6, 14 and 15 of section 9 rest on
  S §3's summary and on single lines of E.

Diffs opened with `git show` (single commits): a3a412c8, 2e1974e0, 906f48cb, aba7819f, ecc54092, b223a304, 76d0c096, 7f88de9d,
3c70d002, 132a77f1, f1099594, 93510760, 1b71ea6c, 2bce0753, 63526f07, 7f12f017, 0b2b6bc1, 4fda9944, 1f3f7193, fe601de0, c602414c,
1585cde7, 5fb8045e, 565f8090, 2cbff95c, c6330ac3, daff1773; files of 069f1158 (`eval.cpp`, `eval.h`, `search.cpp`, `psqt.h`,
`psqt.cpp` by grep). Two narrow `git log -S` calls on `src_files/search.cpp` alone located 97ba9e23 and #180.
