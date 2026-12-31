# How Texel grew: evaluation and search, 2012 to 2026

**Written 2026-12-30** from the prepared history in `E:\chess_data\engines\histories\texel\` (logs of all 13 releases and of the commits after the last
tag, the source trees of 1.00, 1.04, 1.07 and 1.12, the tuning tool, `ChangeLog.txt` of 1.12 and the two documentation commits on network training).
Texel is one author's engine (Peter Österlund), the C++ successor of his Java engine CuckooChess. Brief: `README.md` in this folder.

**How to read the numbers.** Texel's commits state a result as "+X elo after N games at time control". Until 2013-11 there is no error bar; from
2013-12 a percentage in brackets is the likelihood that the change is an improvement; from 2016-07 "c=" is the measured score's distance from 50%
in standard deviations (checked on commit `0efb6f0`: m 0.61615, sDev 0.00384932, c 30.17). At 30,000 to 37,000 games of self-play one standard
deviation is about 1.2 to 1.6 Elo (derived from the c values, for example +7.9 Elo at c=6.27 in `6241fe6`). All results are self-play against the
previous test version unless said otherwise. Commits before 2013-04 carry almost no numbers.

## 1. The short version

- **The tuning method fits the quiescence search score, not the static evaluation, to the game result.** Every position of the author's own test
  games that has a search score (so every non-book move) is used; nothing is filtered for quietness, the quiescence search run inside the tuner
  makes each position quiet (1.04 `texelutil/src/chesstool.cpp`, `pgnToFen`, `qEval`, `computeAvgError`). The one experiment that is stated
  about filtering went the other way: the fit of 2014-01-18 kept tactical positions and removed only those where the search found a mate, and it
  is the largest single evaluation gain in the log, **+39.4 Elo** (`2610fc3`, 32,000 games).
- **Tuning brought more than new terms, at first, and then stopped paying.** The five fits of 2014-01-01 to 2014-01-18 add up to +86.6 Elo
  (`b4213c8` +24.6, `d9cf284` +4.0, `f995176` +5.8, `1929b87` +12.8, `2610fc3` +39.4), in a release whose stated total is +112. The later fits
  are small: +3.6 (`422bb94`, 2014-03), +1.4 (`aeb33fa`, 2014-12, with a new term), +8.0 (`7f5b71a`, 2015-12, new kind of data), +2.2 and +2.2
  (`9015602`, `4a410f8`, 2016-03, 148,000 games each to measure). After 2016-03 the log holds no further fit of the hand-written evaluation.
- **A new term was normally worth 2 to 5 Elo; a new table was worth more.** The largest new evaluation parts are tables fitted by the tuner:
  pawns in front of the king, 9 squares for own and 9 for enemy pawns, +15.0 (`246d865`); left/right asymmetric middlegame piece-square tables,
  +11.6 (`67fdfde`); separate queen tables for middlegame and endgame, +10.2 (`86a3888`); knight mobility refit, +9.8 (`fcb95c7`).
- **Narrow endgame and imbalance knowledge was judged on the games where it fired, and accepted with a flat or slightly negative total.** Queen
  against two rooks and rook against minors: -2.8 overall, +19.6 and +17.2 on the games that held the imbalance (`79cf6d3`); rook endgame draw
  factor: -0.6 overall, +10 on the 7,944 games with rook endgames (`236d933`); KRKP: -1.0 overall, +40 on 728 games (`a259c17`).
- **Search constants were barely tuned by machine.** CLOP set the razor and delta margins once (+3.8, `27b2913`) and some evaluation weights
  (+7.4, `02829f7`; +3.0, `5a63e21`); SPSA was built in 2015 and its only reported use is the piece values (+2.4, `08b6b32`). The futility,
  late-move-pruning and razor constants of the last release are the same numbers as in 1.04 of 2014; only the reverse futility margins were
  halved by hand in 2017 (+7.1, `6f67fa4`) and the aspiration window changed (15 to 9 in 2024). They were not retuned when the network replaced
  the evaluation (1.04, 1.07, 1.12 `parameters.hpp`).
- **The search stayed small.** In 1.12 static pruning works only below depth 5 with four fixed margins per rule, late move reduction is 1, 2 or 3
  plies by move count plus three one-ply adjustments, and the history table is a success ratio per piece and target square (1.12 `search.cpp`,
  `history.hpp`). Counter moves arrived in 2024, internal iterative reduction in 2025. The author's own additions are elsewhere: a static rule that
  takes the reduction off a piece that moves away from an attack by a cheaper piece (`defenseMove`), tablebase swindling, and parallel search
  (three designs).
- **Removing things gained as often as adding them.** Removed with a measured gain: the Botvinnik-Markoff extension +3.8 (`7e213a8`), a broken
  guarded-passed-pawn term +2.0 (`19e516d`), killers from two plies up +3.0 (`05ba15b`), fractional depth +7.9 (`6241fe6`), the piece trade bonus
  +2.2 (`a0e6a7a`), history and killers for captures +1.4 (`b48d084`), search logging code +1.3 (`811354a`).
- **A dependency that was assumed and was false:** singular extensions came in with a transposition table that stored two entries per position,
  believed necessary; the table change alone cost -5.2, and reverting it while keeping the extension gained +9.2 (`d35faf7`, `92b902f`).
- **The network replaced the whole hand-written evaluation in one step (2023-07, release 1.09, stated +252 Elo).** The first version already won
  +82.2 at 6+0.06 and +122.6 at 24+0.24 over 1.08 while searching two plies less (depth 10.03 against 12.12; `0efb6f0`); speed work then added
  more than any evaluation idea ever had: evaluation cache +25 (`4df4b8e`), AVX2 +118 (`de690a4`), aligned weights +17.5 (`81e951a`).
- **Training data is not game positions.** Game positions from the author's test games are searched again, and positions are sampled at random
  from inside those search trees (one in 65,536 calls), then scored by a 100,000-node search; about 10% extra positions from the games carry the
  game result instead (`doc/training.md` in `004d0f2` and `11f896c`; 1.12 `debug/searchTreeSampler.hpp`). The loss uses the same score-to-result
  curve constant (113) as the 2013 tuner (1.07 `chesstool.hpp` `ScoreToProb`; 1.12 `torchutil.cpp` `toProb`).
- **What survived of the hand-written evaluation after the network:** the endgame file, a correction for many knights against queens, the
  halfmove-clock scaling (dropped, then put back for behaviour, not Elo: `de32d17`), contempt, and the tablebase swindle score. In 2025 most of the
  endgame corrections were removed as well, because the network had learned them and one of them gave a bad score (`2e9e163`, `a836e71`, `3f34584`).
- **For exposed kings and for endgames without queens the log gives small, specific numbers, no large one.** King safety was built from six
  additions of +2.6 to +15.0, one of which was later removed at no loss; drawish material is handled by division of the score (by 8, by 50) and by
  per-class factors in a table. Details in sections 3 and 8.

## 2. Timeline

Ratings in the last column are the "ELO" figures the author wrote into `ChangeLog.txt` of 1.12 for each release (his own measurement, method not
stated in the file). The history starts with Texel 1.00; the CuckooChess releases before it are in the same change log and are summarised in the
first row.

| Release | Date | Added | Removed | Largest measured items | Stated gain |
|---|---|---|---|---|---|
| CuckooChess 1.05 to 1.12 (Java) | 2010-07 to 2011-10 | pawn hash, magic bitboards, null move, late move reduction, futility, razoring, internal iterative deepening, tree dump tool; CLOP for piece values, bishop pair, futility margins | mate threat extension (1.06) | no per-item numbers | 1.10: 13, 1.11: 47, 1.12: 61 |
| 1.00, 1.01 | 2012-03-24 | port to C++ ("about twice as fast"), reverse futility pruning, late move pruning, pawn race evaluation | cuckoo hashing (`cb27c47`) | passed pawn bonus on ranks 6 and 7: +13 in self-play (`b512b0d`, games not stated) | none |
| 1.02 | 2013-06-08 | knight mobility, KRPKR from tablebase statistics, bad bishop, major piece redundancy, knight outposts, material hash table, history kept and rescaled between searches | second check in quiescence | one check in quiescence +19 (`c7a178a`, games not stated); popcount +16 (10,000 games, `b5cf541`); history rescale +10 (30,000, `992e9d6`); CLOP on weights +7.4 (`02829f7`) | m=99 s=4.7 |
| 1.03 | 2014-01-19 | parallel search, null move verification, candidate passed pawns, pawn storm, MultiPV, **the tuner (`texelutil`) and all parameters as options** | Botvinnik-Markoff extension | tuner fits +24.6, +12.8, +39.4 (see section 3.1); more aggressive reduction +6.0 at 1+0.08 and +7.8 at 2+0.16 (`49c7c40`) | +112 |
| 1.04 | 2014-05-29 | king pawn shelter and storm tables, imbalance corrections, king helping passed pawns, connected passed pawns, rook endgame draw factor, halfmove-clock scaling, non-linear king safety | nothing stated | shelter tables +15.0 (`246d865`); queen tables +10.2 (`86a3888`); knight mobility refit +9.8 (`fcb95c7`); king and passed pawn +8.6 (`9f2d084`); pawn protect/attack tables +8.0 (45,990 games, `ba15de7`) | +72 |
| 1.05 | 2015-01-24 | Gaviota and Syzygy tablebases, swindle mode, singular extensions, fortress detection, asymmetric piece-square tables, 2-way pawn and king hash | guarded passed pawn term; two-entry transposition table (same day) | KQKRP fortress + no late move pruning in PV nodes +11.8 (`e504885`); asymmetric tables +11.6 (`67fdfde`); time use +11.0 at 30+0.05 (19,098 games, `57940f3`); singular extension +7.0 then +9.2 from the revert (`d35faf7`, `92b902f`) | +57 |
| 1.06 | 2016-07-10 | SPSA tool, pawn breaks term, latent pawn attacks, queen contact checks, evaluation hash, book builder, 4-way table | fractional depth, killers from two plies up, some scale factors | fractional depth removed +7.9 (`6241fe6`); refit on mates and tablebase data +8.0 (`7f5b71a`); evaluation hash +5.8 (`464ce9a`); split depth 10 to 7: +9.6 to +110 depending on cores and time (`4a9e8e7`) | +56 |
| 1.07 | 2017-09-30 | lazy SMP, then approximate ABDADA, cluster (MPI), reduction by eval trend and by history, PEXT | old parallel search, piece trade bonus, search logging code, history for captures | reverse futility margins +7.1 (31,100 games, `6f67fa4`); reduction by history +7.0 (`7ef1a57`); reduction by eval trend +6.1 (`8e7208c`); ABDADA +18.4 on 16 cores (2,000 games), -1.7 on one (`943a864`) | +35 |
| 1.08 | 2023-06-10 | dynamic time management, contempt, tempo bonus, 7-man Syzygy, proof-game tools | minor pieces protecting the king (`d0fc0f1`) | time management +11.7 at 24+0.24 (16,044 games, `607fb47`); singular threshold by depth +6.3 (25,200, `1ae65ad`); `defenseMove` +4.4 (`758f531`); tempo +4.1 (`6d24d67`) | none stated |
| 1.09 | 2023-07-30 | network evaluation with incremental update | the whole hand-written evaluation except endgame corrections | first net +82.2 / +122.6 (10,000 games each); AVX2 +118.1; cache +24.8 | +252 |
| 1.10 | 2023-09-25 | sparse second layer, net permutation, net trained on data scored by 1.09 plus game results | nothing | aligned weights +17.5 (10,000 games); block size 4: about +3.6 (70,000 games, `8719c31`) | +173 |
| 1.11 | 2024-01-12 | quantization-aware training, stack of first-layer states, AVX-512, two new nets | storing null move results in the table (`08fac4d`) | new data +32.6, slower learning-rate decay +15.2 / +14.0, more game results +13.6 (`70fd7dc`); state stack +5.2 (30,000, `44e9869`) | +63 |
| 1.12 | 2025-01-05 | four network heads by piece count, first layer 256 to 384, counter move, multi-cut from the singular search, extension and reduction together, sequential test (GSPRT) | recapture extension, pawn-endgame extension, stale pawn code | no numbers in the commits of this release | +85 |
| after 1.12 | to 2026-12 | internal iterative reduction beside deepening (`0f24373`), materialistic evaluation option (`1ec1374`) | most endgame corrections (`2e9e163`, `a836e71`, `3f34584`) | no numbers | none |

The six years between 1.07 and 1.08 hold little engine work: the log of 1.08 is mostly tablebase support, build upkeep and a tool that proves
whether a chess position is reachable from the start position. The network work was done in a separate program from 2021-01 to 2022-07 (the
dates of the commits later merged in the 1.09 log, `2d83cbf` to `9b0d840`) and entered the engine in 2023-07.

## 3. What came in, by subsystem

### 3.1 The tuning method (`texelutil`)

**What existed before.** CuckooChess used CLOP (tuning by games) for piece values, the bishop pair and futility margins (`ChangeLog.txt`, version
1.12 of 2011). Texel 1.02 used CLOP once more for pawn structure, major piece redundancy and knight outpost weights: +7.4 (`02829f7`, 2013-06-05).

**How it was built, in order (all 2013-12-22 to 2014-01-01, log of 1.03):**
1. A PGN reader ported from the author's Java code (`eb91da5`).
2. A function that computes the average prediction error as a function of the scaling constant in the logistic formula (`3ad4de1`). The constant
   that came out is 113: probability = 1 / (1 + 10^(-score * 113 / 40000)) with the score in centipawns (1.04 `chesstool.hpp`, `computeProb`;
   the default 113 is in 1.07 `chesstool.hpp`, `ScoreToProb`).
3. A filter that drops positions where search score and quiescence score differ too much (`ae45a3a`; 1.04 `filterScore`, two limits: a score
   difference and a probability difference). It exists as a command; whether a production fit used it is not stated, except for `2610fc3`, which
   says tactical positions were **not** removed.
4. A function that recomputes the quiescence score of all positions in parallel (`64a2c49`).
5. A change to the engine so that any constant or table can be a compile-time constant or a UCI option by one switch (`a489d65`, `ab0490e`,
   `aad937b`). Tables carry a second array that numbers their free parameters: entries with the same number share one parameter, a negative
   number means the same parameter with the sign turned, 0 means fixed (1.07 `parameters.cpp`, for example `majorPieceRedundancy`,
   `halfMoveFactor`, and `ParamTableBase::registerParamsN`). Symmetry and tying of parameters are therefore part of the table's definition.
6. A local search (`975f45a`): take each parameter in turn, change it by +1 or -1, recompute all quiescence scores, keep the change if the error
   fell, and continue in that direction; parameters sit in a priority queue ordered by how much they improved last time (1.04 `localOptimize`).

**The data (1.04 `pgnToFen`).** For each game with a known result, each position before a move that has an engine score in its PGN comment (book
moves have none and are skipped) is written with: the game result (1, 0.5, 0), the search score from the comment, the quiescence score, the game
number. The games are the author's own test matches between successive development versions, named in the commits: "103a26Vs103a25 and
103a27Vs103a26" (`1929b87`), "103a28 and 103a29" (`2610fc3`), "(103)a2829 and (104)a1415" (`422bb94`), "a1517clcl2" (`aeb33fa`), "106s8a32" (`7f5b71a`),
"all 106alpha matches" (`9015602`), "1628000 games" (`4a410f8`). Time control of those matches: 1+0.08 (the test time control of the period).

**What is fitted.** Root mean square of (probability from the quiescence score, minus game result) over all positions; cross entropy is an
option from 2014-02 (`6b15924`; 1.04 `computeAvgError`). The quiescence search is the engine's own, called with a full window from each position
(1.04 `qEval`), so every trial value of a parameter costs one quiescence search per position.

**What it brought each time:**

| Date | Commit | What was fitted, on what | Result |
|---|---|---|---|
| 2014-01-01 | `b4213c8` | first fit of the exposed constants | +24.6 (32,000 games) |
| 2014-01-02 | `d9cf284` | more constants exposed and fitted | +4.0 (99.4%) |
| 2014-01-03 | `f995176` | castling factors, threat bonus, opposite bishops scaling | +5.8 (99.9%) |
| 2014-01-05 | `1929b87` | all weights on games of the two newest versions; "The kt1b PST looks strange though" | +12.8 (99.9%) |
| 2014-01-18 | `2610fc3` | all weights on newer games; tactical positions kept, only mate positions removed | +39.4 (100.0%) |
| 2014-02-25 | `fcb95c7` | knight mobility table | +9.8 (99.9%) |
| 2014-03-09 | `422bb94` | all, on games of 1.03 and 1.04 versions | +3.6 (98.9%) |
| 2014-12-02 | `aeb33fa` | all, with the new "protected by pawn" term | +1.4 (91.4%, 74,132 games) |
| 2015-12-01 | `7f5b71a` | all, on games with tablebases and with positions that have a mate score | +8.0 (99.9%, 37,100 games) |
| 2016-03-13 | `9015602` | all, on 1/7 of the positions of all 1.06 test matches | +2.2 (99.8%, 148,000 games) |
| 2016-03-21 | `4a410f8` | all, on about every 12th position of 1,628,000 games | +2.2 (99.8%, 148,000 games) |

**What the author changed about the method over the years:**
- **Which positions.** 2014-01-18: stop removing tactical positions. 2015-12: include positions where the search found a mate (`eb97e7f`), and
  games played with tablebases. 2016-03: sample positions at random, one in N, instead of all (`44003a5`), which made much larger game sets usable.
- **The optimizer.** A second local search with large jumps to leave local minima (`a9ab805`, 2014-01-11); a Gauss-Newton method (`2c4a7ec`,
  2014-02-11, "May need more tuning"; not reported as used for a fit); the local search stayed the tool named in commits ("texelutil localopt").
- **Diagnostics around the fit.** How often a parameter changes the score at all (`2cc32bb`, `73e1457`); the residual (result minus predicted) as
  a function of material, material difference, pawn count or score (`93833ef`, `dd44165`): this is what the imbalance corrections of 1.04 were
  found with (inference from the dates: the residual tool is 2014-01-24, the corrections are `79cf6d3` 2014-01-26 and `b8f732b` 2014-01-28);
  positions with a high score and an unexpected result (`25d5294`); the accuracy change when a set of parameters changes (`5d4b0e5`).
- **Simplification by fit.** A function that sets some parameters to zero and refits others so that the old evaluation is reproduced as closely
  as possible (`07108af`, 2015-11; 1.07 `simplify`). Whether it led to a removal is not stated.
- **Search scores as target.** 2017-10: an option to fit to search scores from an external engine instead of game results (`bf6cfe3`, `a775991`).
  No commit reports an engine change from it; it is the first step toward the later network data (inference).
- **Move ordering.** 2016-04: an objective for fitting a static move ordering heuristic, "Not used in the engine yet" (`814c0fd`). It does not
  appear again.

**When they stopped.** No fit of the hand-written evaluation after 2016-03. From then until the network (2023) the evaluation changes are single
terms, each tested by games.

### 3.2 Evaluation terms

**Starting point (1.00 `evaluate.cpp`).** Material; two piece-square tables per piece (middlegame, endgame) where each piece type interpolates on
its **own** material axis (the king and pawns by the opponent's non-pawn material between a rook and Q+2R+2B, knights by the opponent's total
material, rook tables scaled by the number of enemy pawns; `pieceSquareEval`); a trade bonus; a castling bonus from a 256-entry table of what
stands between king and rook; passed pawns with king distance and an "unstoppable" test; rook on open file and two rooks on the 7th; bishop
mobility, pair and opposite-bishop scaling; a threat term; king safety; special endgames. Mobility is a table indexed by the count of reachable
squares, squares attacked by enemy pawns left out.

**Interpolation by term, not one game phase.** This is the part that never changed until the network: each group of terms has its own low and
high material limit, and the limits are tunable parameters. In 1.07: pawns 1007 to 6415, minors 2228 to 7492, castling 713 to 7884, queen 4593 to
6596, passed pawns 776 to 2512, king safety 917 to 3564, opposite bishops 753 to 3387, knight outposts 296 to 1082 (by pawn material)
(1.07 `parameters.hpp`; `computeMaterialScore` stores the eight factors in the material hash entry, added in `5dd6daf`, +4 Elo). The passed pawn
factor is computed per side from the **opponent's** non-pawn material less half a knight per knight (`d910d15`: knights defend badly against
passed pawns, +1.0).

**Material and imbalance (1.07 `computeMaterialScore`).**
- Major piece redundancy: a 4x4 table by own and enemy count of queens plus rooks (`48d18cf`, +4.8, 2013-05).
- Bishop pair value by the number of enemy minor pieces, less a penalty per own pawn (`b8f732b`).
- Queen against two rooks by the number of minors on the board; rook against one minor and rook against two minors by the pawn difference -3 to
  +3; queen against rook and minor in two cases (`79cf6d3`, `b8f732b`; values in 1.07 `parameters.cpp`: `RvsMBonus` 27, 47, 57, 52, 45, -12, -64).
- Many knights against queens (`23ff85a`, "No elo change in normal positions").
- Trade bonus: when ahead, trade pieces and keep pawns. The piece part was removed in 2017 (+2.2, `a0e6a7a`); the pawn part stayed
  (1.07 `tradeBonus`).

**Pawns (1.07 `pawnBonus`, `computePawnHashData`).** Isolated and doubled by file (`4219294`, +1.8); backward only on ranks 2 and 3 (`f63839d`,
+2.4); "semi-backward" (`2e43377`, +2.8); pawn islands; 64-square tables for a pawn that protects and for a pawn that attacks another pawn
(`ba15de7`, +8.0); candidate passed pawns (`8328a35` +2.6, then CLOP +3.0); passed pawns by rank and by file (`c87751c`, +3.2), connected passed
pawns as a table (`d4a1caf`, +3.4), blocked passed pawns with separate values for a piece directly in front and a piece further along the path
(`bac6f1d` +4.2, `d2a5a9a` +2.8), king supporting or stopping a passed pawn (`9f2d084`, +8.6 together with a 32-parameter king endgame table), rook
behind a passed pawn (`ebb70d1`, +5.0), pawn race in pawn endings (`f686fe1`). Two terms of its own:
- **"Active pawn" penalty** (`e42d8f1`, +1.8 at 98.6% after 121,525 games): a small penalty for every own pawn that is neither passed nor "stale",
  which pushes the engine toward pawn breaks.
- **Stale pawns** (`66a7e2a`, -0.2): pawns that can never move or capture usefully; the score of the side ahead is multiplied by a factor indexed
  by the number of files with its stale pawns (`stalePawnFactor` 114, 124, 129, 129, 132, 126, 106, 73, 41 of 128 in 1.07). Purpose: pawn fortresses.

**Pieces.** Knight mobility (`a1faa5a` +2.7 at 60,000 games; refit +9.8), knight outposts as a 64-square table scaled by pawn material
(`cc23580`, +7), bad bishop (`1b073f3`, +2.6), semi-trapped rook (`c254cbb`, +2.2), pieces protected by pawns (`aeb33fa`), threats.
- **Threat term (in 1.00 already; 1.07 `threatBonus`):** sum the values of all enemy pieces attacked (by pawns, or minor, rook, queen attacked by
  anything), then score = (sum + sum² / `threatBonus2`) / `threatBonus1`. Two attacked pieces count more than twice one.
- **Latent pawn attacks** (`0ee0072`, +4.6): squares a pawn can reach in one push (or two from its start rank) that are defended by an own pawn and
  from which the pawn would attack an enemy piece.

**King safety, step by step.**

| Date | Commit | Step | Result |
|---|---|---|---|
| 1.00 | `evaluate.cpp` `kingSafety` | pawn shelter count on three ranks, half-open files, trapped rook, attack count on a king zone (king ring plus one rank forward; queen attacks count double) times 4, all scaled by material | none |
| 2013-11-17 | `61c9d8d` | pawn storm bonus with opposite castling | "+0 elo after 96000 games", +10.4 on the 7,973 games with O-O-O |
| 2014-02-19 | `246d865` | table for own pawns and table for enemy pawns on the 9 squares in front of the castled king | +15.0 (100.0%) |
| 2014-03-03 | `c0d664d` | attack count through a 14-entry table (non-linear), other king safety constants tunable | +2.6 (94.4%) |
| 2014-04-19, 04-21 | `6948c1d`, `1d8e30e` | minor pieces next to the king | +4.4, then +6.0 |
| 2015-05-06 | `ae73e4c` | safe queen contact checks | +2.8 (97.5%) |
| 2015-07-23 | `8019673` | more own queens, rooks, knights than the opponent on the half of the board where both kings are | +2.6 (95.7%) |
| 2017-12-31 | `d0fc0f1` | minor pieces next to the king **removed** | -0.2 (34,700 games) |
| 2018-01-20 | `b37a926` | penalty for a pawn minority on the side of the opponent's king | +1.0 and +1.5 (two runs of 34,700) |

The attack table in 1.07 is `kingAttackWeight` = 0, 3, 0, 6, 6, 13, 25, 47, 62, 97, 104, 147, 207, 321 for 0 to 13 attack units. There is no
safe-check term for knights, bishops or rooks, no attacker count by piece weight, and no king danger that is squared: the non-linearity is the
table, and the tuner set it.

**Tempo.** 2018-01 (`6d24d67`, +4.1): a bonus for the side to move, smaller in endgames. The 1.00 source carried it as a FIXME for six years
("FIXME! Test tempo value", 1.00 `evalPos`).

**Halfmove clock.** 2014-05 (`ce2fe60`, +2.2 at 91.0%): the score is multiplied by a factor by tens of the halfmove clock (128, 128, 128, 128,
31, 19, 12, 9, 5, 3 of 128 in 1.07), only if pawns are on the board. Kept in 1.12 (`evaluate.cpp`, `evalPos`).

**Form in the last release (1.12 `evaluate.cpp`):** network score, plus the knights-against-queens correction, then the endgame function, then
contempt, then the halfmove factor. 197 lines.

### 3.3 Endgame knowledge (`endGameEval.cpp`)

**Mechanism.** An incrementally updated material identifier (`096a70f`, -1.4, "below error margin, but change makes sense") and a flag in the
material hash entry that says whether any endgame rule can apply (`e991b65`, +2.4). The endgame function receives the normal score and returns a
replaced or scaled score. It was split into its own class in 2014-12 (`b46820b`).

**What was written by hand (1.07 `endGameEval`, in the order of the code):**
- Draws by material: king and at most one minor each, two knights: 0.
- KQKP: draw patterns with a pawn on the 7th on rook and bishop files (stalemate tricks, `ecd8956`). KQK with the stalemate trap in the corner.
- KRKP and KRPKR: **bit tables computed from tablebases** (win or not, by king squares and pawn square; 1.00 `krkpTable.cpp`, `kpkTable.cpp`;
  KRPKR in `a91502a`, +3 after 30,000 games; KRKP improved in `a259c17`). Not a win: score divided by 50 (KRKP) or by 2 or 4 (KRPKR, by whether the
  defending king is near the winning zone). KRPKRP: clamp to 14/16 of the KRPKR values of both sides.
- KRKB: score / 8 plus a term that drives the defending king away from the corner of the bishop's colour.
- KBNK: 640 plus a table for the corner of the bishop's colour (`92ac4e1`).
- KPK from a bit table; KPKP with a rule.
- KBPKB, KBPKN, KNPKB, KNPK: blockade rules, score 0, /4 or /32 (`dc85131`: "No significant elo change (+0.6 after 32000 games), but helps quite
  a bit when analyzing those particular endgames").
- Queen against rook and pawn(s), and queen against rook, minor and pawns: fortress patterns, score / 8 or a reduced score (`e504885`, `c576af6`,
  `5ea5d72`). The KQKRP commit is the one endgame rule with a clear total: +11.8 after 37,100 games, together with switching late move pruning off
  in PV nodes "to prevent search from trying only rook moves that would destroy the fortress".
- Bishop and pawns against pawns: a long list of fortress shapes (`isBishopPawnDraw`, about 200 lines: wrong rook pawn, blocked pawn chains on
  the bishop's colour; `c03fda0` +2.6, extended in `1fdd226`, `8914a3c`, `c12c886`, `73fafcc`, each "no effect on playing strength").
- Pawnless with a small material edge: if the side ahead has no pawns and at most a bishop more: with less than a rook in total, return a small
  **negative** value; else score / 8, except rook pairs with one minor ("Often a win") and cases marked "May or may not be a win, TBs required"
  where the score is left alone. KRKBNN-type: / 8 (`7cccab5`).
- Enough material and the opponent has no pawns: +300. Mating tables for KQK, KRK, KQK+minor, two bishops against a knight (`ad8d387`: "-2.6 elo
  (4.7%) ... but the new evaluation is more logical than the old").
- KRPKB, KRPKN bonuses; KRPKB with a rook pawn and the bishop of the right colour: a penalty factor (`12123aa`, -0.2, "does improve evaluation
  scores when analyzing such positions").
- **Rook endgames (one rook each, no other pieces, more than one pawn):** score multiplied by `rookEGDrawFactor` indexed by "pawn asymmetry" = the
  number of files where only one side has a pawn, plus the number of passed pawns of both sides. Values in 1.07: 71, 75, 110, 139, 136, 154, 158
  of 128 for asymmetry 0 to 6. So a symmetric rook ending keeps 55% of its score and an unbalanced one is scaled **up** (`236d933`: -0.6 overall,
  +10 at 99.9% on the 7,944 games with rook endgames).
- **Rook against bishop with one pawn less:** the same idea with its own table (`226c986`, +2.4).
- Opposite bishops (in `bishopEval`, not in the endgame file): if both sides have one bishop on opposite colours and equal non-pawn material,
  subtract a share of the **whole score so far** (81/128 in 1.07), faded by total material.

**What it was worth.** In total Elo, close to nothing each (the commits above say so), with one exception (KQKRP). On the games where the material
occurred: +40 (KRKP, 728 games), +10 (rook endgames), +19.6 (Q against RR), +17.2 (R against two minors), +18.4 (Q against R and minor, 970 games).
The author's stated reason several times is analysis quality, not strength.

**Endgames without queens in general.** There is no single queenless rule. What the hand-written evaluation had for them: the per-term material
interpolation (king table, passed pawns, king-and-passed-pawn distance all grow as the opponent's pieces go), the trade bonus, the rook endgame
factor, the opposite-bishop subtraction, the "no pawns and a small edge" division, stale pawns, and the halfmove factor. Early king
centralisation was one explicit change: +3.4 (`162760d`).

**Tablebases in place of knowledge.** Gaviota and Syzygy probing in the search (1.05), an on-demand generator for 4-piece pawnless endings
(`d2f851f`), and a **swindle mode** for tablebase draws (`a30ce54`): among drawn moves the search prefers those where the evaluation says the
opponent can still go wrong (1.07 `Evaluate::swindleScore`). For "cursed" wins and losses the search optimises the distance to a real win
(`b961aed`).

**After the network.** 1.09: the endgame corrections and the knight-against-queen correction were switched back on over the network: "No
significant elo change, but gives nicer engine analysis" (-0.3 after 10,000 games, `bd51a00`). 2025-03: "Remove endgame correction when one side
does not have pawns ... This is no longer useful because the NN can learn these endgames on its own. This correction was causing bad evaluation
score" in a given position (`2e9e163`), followed by two more removals (`a836e71`, `3f34584`).

### 3.4 Search

**Starting point (CuckooChess, per `ChangeLog.txt`; 1.00 `search.cpp`).** Principal variation search with aspiration windows, null move,
razoring, futility pruning to depth 4, reverse futility pruning and late move pruning (both new in 1.01), late move reduction, internal iterative
deepening, check, recapture, pawn-endgame and Botvinnik-Markoff extensions with fractional plies, static exchange evaluation, killers, history.
Two ideas marked "Idea from Stockfish" in 2010 and 2011: null move threat detection to undo an unsafe reduction, and undoing the reduction if the
threat move passes through the square the reduced move left (1.00 `search.cpp`, the block around `relatedMoves`).

**Two changes that no commit message names, found by comparing releases.** `relatedMoves` (the null move threat detection) is in the search of
1.00, 1.01 and 1.02 and absent from 1.03 on. `defenseMove` (no reduction for a quiet move of a minor piece away from a pawn's attack to a square
no pawn attacks; from 2019 also a rook or queen away from a pawn, knight or bishop) is absent up to 1.06 and present in 1.07. The first probably
went with the "More aggressive LMR" commit of 2013-12 (`49c7c40`) and the second came with one of the reduction commits of 2016 to 2017
(inference; the diffs were not read).

**Changes with a number, by part:**

| Part | Steps (commit, result) |
|---|---|
| Aspiration | 20 to 15 cp +4.6 (`279aa17`); widen gradually +4 (`41b8698`); do not move alpha/beta after a fail +2.6 (`7684a7d`); a fail high is not trusted until confirmed inside the window +3.6 (`d85dcaa`); smaller first retry step +4.2 (`3537547`); 15 to 9 in 2024, no number (`bac6553`) |
| Razoring | smaller margin at depth 1: +7 (`a04adf3`); CLOP on razor and delta margins +3.8 (`27b2913`); not when in check +3.0 (`2d091cd`) |
| Reverse futility | margins halved, 204/420/533/788 to 102/210/267/394: +7.1 (`6f67fa4`) |
| Null move | verification search at depth 10 and more: +6 (`620f878`); "more reasonable rules" (none in PV nodes, halfmove clock zeroed): -0.5, kept (`5c08652`); more aggressive, with lower tablebase overhead: +2.6 (`a19a3b5`); results no longer stored in the table (`08fac4d`, no number, a verification problem) |
| Late move pruning | off in late endgames +0.2 (`ccda3b9`); skip move ordering once the limit is passed +3.0 (`176454b`); off in PV nodes (with KQKRP); lower limits when the eval is worse than two plies ago +3.9 (`587d84d`, "Idea from stockfish") |
| Late move reduction | more aggressive +6.0 / +7.8 (`49c7c40`); minimum depth 2: +3.2 (`0cc7608`); not for the first 2 moves +4.6 (`2a557df`); more aggressive +3.8 at 148,000 games (`93383e8`); more in expected cut nodes +2.9 (`683648b`); allowed for checks that lose material +2.6 (`5dad813`); more when the eval is worse than two plies ago +6.1 (`8e7208c`); by history score +7.0 (`7ef1a57`); extension and reduction on the same move, no number (`4378b14`) |
| Extensions | Botvinnik-Markoff removed +3.8; check extension for losing checks only at low depth +6.0 (`b48a5f3`), stricter +2.0 (`0cbb9c1`), not for reduced moves +3.5 (`a2ab7e5`), not at depth 3 +1.6 (`bb711f0`); recapture and pawn-endgame extensions removed in 2024, no number (`10b7b43`) |
| Singular extension | first version +7.0 (`d35faf7`); only at depth > 6: +3.8 (`ca1d7dd`); threshold by depth +6.3 (`1ae65ad`); not on mate scores +0.8; 2024: multi-cut from its result, new margin, lower depth, no numbers (`7f4add7`, `daef386`, `2796f3d`) |
| History | kept between searches (`0131789`); rescaled at search start +10 (`992e9d6`); symmetric aging +3.2 (`029201e`); new update formula +6.2 (`a951cb7`); a third of the memory +1.4; not for captures +1.4 at 148,000 games (`b48d084`); counter move 2024, no number (`57cbdbc`) |
| Killers | those from two plies up removed +3.0 (`05ba15b`) |
| Root | order root moves by accumulated node counts +4 (`e2f931d`) |
| Internal iterative deepening | not in check +2.5 (`ecc09e3`); reduction added beside it in 2025 (`0f24373`: "IIR improves playing strength when the hash pressure is low enough. IID avoids bad move ordering for example in tactical test positions") |
| Quiescence | one check instead of two +19 (`c7a178a`); explosion guard +2.3 (`7aacc77`) |
| Table | 32-bit key bug fixed (`9ca5e70`, no number); earlier prefetch +6.0 (`1cd3b6c`); cutoffs in PV nodes if depth <= ply, 0 Elo, "improves search stability in pawnless end games" (`04be65d`), formula adjusted +3.3 / +1.9 / +1.7 (`97c5a8a`); 4-way: -3.6 without hash pressure, +3.5 with (`69aa153`); prefer deep bound over shallow exact +1.6 at 1 MB (`670e783`) |
| Depth | fractional depth removed +7.9 (`6241fe6`) |
| Other | `defenseMove` extended to major pieces fleeing a minor's threat +4.4 (`758f531`); repetition history cut at the last irreversible move +6.4 (`5766d04`) |
| Time | more time early in sudden death +11.0 at 30+0.05 (`57940f3`); no new iteration that cannot finish +4.8 at 15+0.08 (`e4ac49d`); adjusted +2.8 (`b52096b`); "how hard is the move" estimate +11.7 at 24+0.24 (`607fb47`); max time 4x +2.9 (`e9752cb`) |

**Form in the last release (1.12 `search.cpp`, `Search::search`).**
- Razoring below depth 4 at non-PV nodes with margins 86 (depth 1) and 353; reverse futility below depth 5 with 102, 210, 267, 394, only if the
  side to move has a piece and a pawn; futility below depth 5 with 61, 144, 268, 334; late move pruning limits 3, 6, 12, 24 by depth (2, 4, 7, 15
  if the eval is worse than two plies ago).
- Null move from depth 3 with R = min(depth, 4), only at non-PV nodes, only if the eval is at least beta and the side has a piece and a pawn;
  skipped if the table says a reduced search would fail low; verification search from depth 10.
- Internal iterative deepening above depth 4 without a table move (to depth - 2 in PV nodes, 3/8 of depth elsewhere above depth 8).
- Singular extension above depth 5: search at half depth with beta = table score minus depth; if that fails low, extend; if not and the new beta
  is at least beta, cut (multi-cut).
- Reduction, from depth 2, for moves with a history score below 30 that are not promotions or good captures: 1 ply from the third move, 2 plies
  after 3 reducible moves at depth 3 and more, 3 plies after 12 at depth 5 and more (quiet moves only for 2 and 3); taken off if `defenseMove`
  holds; then at non-PV nodes one more ply for exactly one of: expected cut node, eval worse than two plies ago, history score below 20. No
  logarithm table.
- History: per piece and target square, a count and a scaled success ratio with a depth weight; the score is 0 to 49 (1.12 `history.hpp`).
- The names say what is tunable: about 20 search options and 5 time options (1.12 `parameters.hpp`).

### 3.5 Parallel search

Three designs. (1) 2013: split points in a priority queue, where the priority is an estimated **probability that the work will be useful**, built
from fail-high statistics by move number and node type (`92cab5c` to `7800790`; "Require 2% probability increase to replace the current search
with a better one", `316d19f`). (2) 2017-02: lazy SMP, half the helpers one ply deeper (`eff9305`), merged at -9.3 Elo on one core on NUMA hardware
(`a399dc4`). (3) 2017-08: "approximate ABDADA": small loss on one core (-1.7, 10,000 games), +18.4 on 16 cores (2,000 games) (`943a864`). The same
code runs on a cluster over MPI with table updates sent between nodes (`85cce8d`). Not relevant to a single-thread engine beyond one note: the old
design was removed whole when the simpler one was ready (`2042009`).

### 3.6 The network (2021 to 2025)

**When.** Sampling of search-tree positions: 2021-01 (`2d83cbf`). Training program: 2022-07 (`0230c21` to `9b0d840`, written elsewhere and moved
in). In the engine: 2023-07-22 (`0b20ca3`: "XXX Causes many test failures. Endgame evaluation should perhaps still be done without the NN").
The hand-written evaluation was deleted the next day (`478686a`).

**Input and shape.** 32 king squares (left/right mirrored) x 10 piece types x 64 squares = 20,480 inputs per side (1.12 `nn/nntypes.hpp`);
first layer 256 outputs per side (384 from 1.12), then 32, 32, 1, clipped ReLU; from 1.12 four copies of layers 2 to 4 chosen by the number of
pieces (`c5913f2`). Decisions on the way: the same weights for the white and the black king's view (`7e110c7`); "factorized" extra inputs that
are sums over king squares, to help the optimizer (`40d1089`, `ffaa0c2`); left/right mirroring "not strictly correct when castling rights are
present, but works well in practice ... less over-fitting" (`6415b60`); castling rights as inputs tried and switched off: "Does not seem to help.
Possibly because some features become very rare" (`f219cd1`); weights clamped during training for later quantization (`58a0c4f`); weight decay
(`76e3750`).

**Training data (`doc/training.md`, `004d0f2`, `11f896c`).**
1. Source games: the author's own test matches between Texel versions, saved for years ("Most of these games are played during development ...
   to test if proposed code changes improve the engine strength").
2. Every game position is searched by Texel; during those searches a position from the tree is written out with probability 2^-16 per call
   (1.12 `debug/searchTreeSampler.hpp`; the call is at the first ply of `Search::quiesce`, 1.12 `search.cpp`). So the net is trained on the kind
   of position the search actually evaluates, not on positions that were played.
3. Each sampled position gets a score from a search of 100,000 nodes with the current release (`doc/evalfens.sh`; "Training data generated and
   scored by texel 1.09", `7cedb4b`; "by texel 1.11", `2ede95c`). Bounds are ignored, mates are set to 10000.
4. From 1.10: positions from the games themselves are added with the **game result** as the target, "around 10%" (`7cedb4b`); 1.11 "more game
   result data" (+13.6, `70fd7dc`). Options exist to leave out positions in check and positions where static evaluation and search differ by more
   than a threshold (`6141077`, `5f7667f`).
5. Size: "The network used in Texel 1.12 was trained on 871 million positions."
6. Loss: mean square of the difference of the two win probabilities, both from the 113 curve (1.12 `torchutil.cpp`, `toProb`, training loop).
   Adam, batch 16,384, weight decay 2.5e-7, 40 epochs then 10 epochs of quantization-aware training at a low rate (`doc/training.md`).

**What each net step brought (`70fd7dc`, 10,000 or 30,000 games at 6+0.06):** slower learning-rate decay +15.2 / +14.0; new data scored by the
newer engine +32.6; more game results +13.6. Release totals as stated: 1.10 +173, 1.11 +63, 1.12 +85.

**What broke or had to be redone.**
- Tests: "Causes many test failures", evaluation tests removed and partly re-enabled 18 months later (`63deb97`, `73c1601`).
- 32-bit builds dropped (`6328f1c`).
- The evaluation cache had to be switched back on (+25, `4df4b8e`), contempt re-implemented (`fff3e68`), the reduced-strength table recalibrated to
  play like 1.08 (`0a1c5f9`), the halfmove-clock scaling put back (`de32d17`).
- The tempo bonus and every hand-written term went (1.12 `evaluate.cpp`).
- **Not redone: the search constants.** See section 1. The network's scores are in the same units because its targets are the engine's own
  search scores and the curve constant was kept (inference from the code; no commit discusses it).
- The search changes of 2024 (counter move, multi-cut, lower singular depth, extension with reduction, removal of two old extensions, smaller
  aspiration window) all came after the network and carry no numbers.

## 4. Taken out, undone or simplified

| What | In | Out | Time in | Stated reason | Came back? |
|---|---|---|---|---|---|
| Mate threat extension | CuckooChess | 2010-12 (1.06) | under a year | none stated; earlier it had exploded a search tree | no |
| Cuckoo hashing | CuckooChess | 2012-03 (`cb27c47`) | 2 years | cache behaviour | no |
| Second check ply in quiescence | CuckooChess | 2012-04 (`c7a178a`) | n/a | +19 | no |
| Botvinnik-Markoff extension | CuckooChess | 2013-12 (`7e213a8`) | about 3 years | +3.8 (99.9%, 64,000 games) | no |
| Guarded passed pawn term | before 1.00 | 2014-09 (`19e516d`) | years | "The implementation was broken because non-pawn material was used when computing PawnHashData": +2.0 | no |
| Two trapped-bishop terms | before 1.00 | 2014-04, merged into one (`5d19620`) | years | -0.8 (24.7%), kept as a simplification | n/a |
| Two table entries per position | 2015-01-04 | the same day (`92b902f`) | hours | cost -5.2, not needed for singular extension | no |
| Some evaluation scale factors | n/a | 2015-03 (`cda6fc4`) | n/a | "unnecessary", +0.4 | no |
| Killers from two plies up | before 1.00 | 2015-05 (`05ba15b`) | years | +3.0 | no |
| Fractional depth | 2011-06 | 2016-07 (`6241fe6`) | 5 years | +7.9 | no |
| Old parallel search | 2013 | 2017-02 (`2042009`) | 3.5 years | replaced | as lazy SMP, then ABDADA |
| Piece trade bonus | before 1.00 | 2017-07 (`a0e6a7a`) | over 5 years | +2.2 | no (pawn part stayed) |
| History and killers for captures | before 1.00 | 2017-05 (`b48d084`) | over 5 years | +1.4 at 148,000 games | no |
| Verbose search logging code | not stated | 2017-07 (`811354a`) | not stated | +1.3 | no (the tree logger itself stayed) |
| Null move threat detection (`relatedMoves`) | 2010-12 | between 1.02 and 1.03 (2013), no message | about 3 years | not stated | as the static `defenseMove`, by 1.07 |
| Not probing the table at depth 0 on NUMA | 2013-09 | 2017-08 (`a4d8896`) | 4 years | +12.5 on 16 cores (6,000 games) | no |
| Minor pieces protecting the king | 2014-04 (+4.4, +6.0) | 2017-12 (`d0fc0f1`) | 3.7 years | removal measured -0.4 and -0.2: no longer worth anything | no |
| Lazy SMP | 2017-02 | 2017-08 (`943a864`) | 6 months | ABDADA better on many cores | no |
| Whole hand-written evaluation | 2010 on | 2023-07 (`478686a`, `f7f012d`, `770edcb`) | 13 years | network | endgame corrections and halfmove factor kept |
| Castling rights as network input | 2022-07-17 | the same day (`f219cd1`) | hours | "Does not seem to help" | no |
| Null move results in the table | 2011 | 2023-11 (`08fac4d`) | 12 years | makes verification less efficient | no |
| Stale pawn code | 2014-11 | 2024-07 (`0eeae45`) | unused since the network | unused | no |
| Recapture and pawn-endgame extensions | 2010 and 2011-01 | 2024-10 (`10b7b43`) | 13 years | "no longer useful" | no |
| Endgame corrections for pawnless sides and others | 2012 to 2017 | 2025-03 (`2e9e163`, `a836e71`, `3f34584`) | up to 13 years | the network learns them; one caused a bad score | no |

Two things were kept although they measured flat or negative, with the reason given: mate distance pruning (-0.4, "helps a lot in multipv mode",
`66181c0`) and the "more logical" pawnless endgame scores (-2.6, `ad8d387`). The 4-way table was kept at -3.6 in the normal test because it gained
+3.5 with a 1 MB table (`69aa153`).

## 5. Worked only after something else

1. **The tuner needed the parameter layer first.** Four commits in five days turned constants and tables into switchable options
   (`a489d65`, `ab0490e`, `aad937b`, `52b854f`); the first fit followed three days later (+24.6, `b4213c8`). Each later table (queen tables,
   shelter tables, asymmetric tables, pawn protect/attack tables) could only be added because the tuner would fill it: none of them carries
   hand-set values in its commit, and their gains (+10.2, +15.0, +11.6, +8.0) are larger than any hand-shaped term of the same period. The
   evidence is the order and the sizes; the commits do not say it in words.
2. **Fresh games from the newer version were needed for the next fit to pay.** The same parameters fitted on games of versions a25 to a27 gave
   +12.8, and two weeks later on games of a28 and a29 gave +39.4, with one other stated difference (tactical positions kept) (`1929b87`,
   `2610fc3`). The two causes cannot be separated from the log.
3. **The diagnosis tool came before the imbalance terms.** Residual by material (2014-01-24, `93833ef`) then the corrections two and four days
   later (`79cf6d3`, `b8f732b`). Inference from dates.
4. **Fits on mate and tablebase positions needed the data path changed.** Until 2015-12 the converter dropped positions with mate scores; after
   `eb97e7f` and games played with tablebases, the fit gave +8.0 (`7f5b71a`), the only fit after 2014-03 above +4.
5. **Larger data needed sampling.** One position in N at random (`44003a5`, `9a7e61b`) before the fit on 1,628,000 games (`4a410f8`). The gain
   from 10 times more data was +2.2.
6. **Singular extension did not need what it was shipped with.** The assumed partner (two table entries per position) was the costly part; see
   section 1. The +12.2 the commit expected "if the TT regression can be fixed somehow" came out as +7.0 then +9.2 from the revert, measured
   against different baselines.
7. **KQKRP fortress knowledge needed a search change to work.** The same commit switched late move pruning off in PV nodes, because otherwise the
   search tried only the rook moves that leave the fortress (`e504885`, +11.8 together). The two parts were not measured apart.
8. **The endgame flag needed the material identifier, which measured -1.4 by itself.** `096a70f` (2013-05) then `5dd6daf` (material hash, +4) and
   `e991b65` (flag, +2.4), and all later endgame classes are `case` labels on that identifier (1.07 `endGameEval`).
9. **Reduction by history came after the history table had been reformed.** The update formula (2014-11, +6.2), no captures in it (2017-05), no
   atomic operations (2017-09-04, `7b3a825`), then reduction by history score (2017-09-17, +7.0). Inference from the order; no commit ties them.
10. **Removing fractional depth came before the last extension clean-ups** (not for reduced moves, not at depth 3, handled in the parent node):
    `a2ab7e5` and `6241fe6` are two days apart and both gained. Weak evidence of dependence; they may be independent.
11. **The network needed speed before it showed its size, and it was strong before it was fast.** First version without vector code: +82 / +123 at
    two plies less depth. Then cache +25, AVX2 +118, alignment +17.5, state stack +5.2 (section 1). The order of gains in 1.09 and 1.10 is speed,
    then data, then training method.
12. **The network could replace the endgame rules only later.** 2023: corrections kept, flat (-0.3). 2024-07: four heads by piece count. 2024-10 to
    2025-01: larger first layer and a net on new data. 2025-03: corrections removed "because the NN can learn these endgames on its own". The
    commits do not say which of the three made it possible.
13. **Internal iterative reduction depended on table pressure.** It was added beside deepening, not in place of it, with the condition stated in
    the commit (`0f24373`).
14. **A case against the pattern:** the pawn storm bonus (0 after 96,000 games overall) and the imbalance and rook-ending corrections (flat or
    negative overall) never became positive in total, and stayed for ten years on the strength of their subsets.

## 6. Tried more than once

- **How aggressive the reduction is:** eight commits from 2013 to 2017, each +3 to +8 (table in 3.4). What differed each time was the condition
  (move count, node type, eval trend, history), never a new formula; the 1/2/3-ply steps of 2013 are still in 1.12.
- **Check extensions:** five restrictions from 2014 to 2017 (table in 3.4), each a small gain. None was a removal; the extension for safe checks
  stayed.
- **Table layout:** cuckoo (2010), cache-line buckets (2012), two entries per position (2015, reverted), 4-way (2016, kept on mixed evidence),
  replacement rule (2017).
- **Parallel search:** three designs (3.5). The one that stayed was the one that gained on many cores and lost least on one.
- **Aspiration windows:** six changes, all gains of about 4 (3.4).
- **King safety pieces near the king:** minor pieces as defenders (2014, in; 2017, out), then a count of attackers and defenders on the kings'
  half of the board (2015, stayed to the end of the hand-written evaluation).
- **Bishop and pawn fortresses:** five commits from 2014-01 to 2015-09, each adding shapes, each without an Elo effect.
- **Halfmove clock scaling:** 2014 (+2.2), lost with the network, back in 2023 for behaviour ("avoids shuffling moves in some cases", `de32d17`).
- **Castling in the network inputs:** tried and removed twice in the tools (`f219cd1`, later code removals `27af182`, `ae8e42e`).
- **Evaluation fits on more data:** see 3.1; the returns fell from +39 to +2.
- **Nets:** five nets in 18 months; the differences that are named are data scored by the newer engine, the share of game results, the
  learning-rate schedule, then size and heads.

**Selection:** the log holds what was committed. Texel's commits include several flat and negative results, which is unusual, but an idea that
was tested and dropped without a commit is not visible. "No retune after 2016" means no retune was committed.

## 7. How they worked

- **Tests.** A fixed number of self-play games against the previous development version, one core. 2013-04 to 2016-06: 30,000 to 37,100 games at
  1+0.08. From 2016-07: 34,000 to 37,000 games at 6+0.06, some at 24+0.24. Small effects were run to 60,000, 121,525 or 148,000 games. No
  sequential test until 2024, when the author wrote his own (GSPRT with a pentanomial model for game pairs, `04716bd`); from then the commits
  carry version labels ("112a7") and no numbers.
- **Each tested version has a name** (1.03a26, 1.08a14, 112a9). A new compiler gets a new version name before further tests (`90cc626`).
- **Subset results.** For narrow terms the commit reports the result on the games in which the term's material or structure occurred, beside
  the total (`61c9d8d`, `79cf6d3`, `b8f732b`, `a259c17`, `236d933`).
- **Acceptance was not a fixed bar.** Kept at 87% to 95% likelihood: several (+1.8 at 87.3%, `4219294`; +2.2 at 91.0%, `ce2fe60`). Kept when
  negative with a reason: see section 4. "Below error margin, but change makes sense" appears from the first tests (`cd652a1`, `096a70f`).
- **Tools built before use.** The search tree dump and browser (2011, kept until the network era), the tuner, the residual tools, SPSA with a
  simulator of game results to study its settings before spending games (`6a28530`), an opening book builder, a results-statistics command.
- **Tuning by games.** CLOP four times (2011, 2013-06, 2013-11, 2014-02); SPSA once that is reported (2015-03, piece values, +2.4 at 95.7%). The
  SPSA code perturbs all parameters with random signs, plays game pairs, and uses the standard gain sequences with alpha 0.602 and gamma 0.101
  (1.07 `spsa.cpp`, `Spsa::spsa`).
- **Quiet stretches.** 2016 to 2017: book builder and its window program, cluster search. 2018 to 2022: tablebases with 7 pieces, a proof-game
  solver and an estimate of the number of legal chess positions. The network work ran beside this for two years before it was merged.
- **Changes of method and what followed.** Tuner (2013-12): +87 in three weeks. Longer test time control (2016-07): no visible change in the rate
  of accepted patches. Network (2023): +252 in a week of commits, then three releases driven by data and speed. Sequential test (2024): numbers
  disappear from the log.

## 8. Unusual

- **The tuner optimises through the quiescence search.** Other engines' later versions of "Texel tuning" compute a gradient on the static
  evaluation of pre-selected quiet positions. The original changes one integer parameter by one, re-searches every position, and compares the
  error; it is slow and needs no linear evaluation, so tables, scale factors, thresholds and material limits of the interpolation were all fitted
  the same way (the `...LoMtrl` / `...HiMtrl` pairs, `halfMoveFactor`, `rookEGDrawFactor`, `kingAttackWeight`).
- **Parameter tying in the table definition** (section 3.1, step 5).
- **One interpolation axis per term group**, with fitted end points, where others use a single game phase.
- **Scores that multiply the whole evaluation:** opposite bishops, rook endgames by pawn asymmetry (above and below 1), stale pawns, halfmove
  clock, drawish material. The rook endgame factor above 128 is a scale-**up**, which is rare.
- **Subset Elo** as the acceptance measure for narrow knowledge.
- **Residual analysis by material class** to find what the evaluation gets wrong, before writing the term.
- **Knowledge tables computed from tablebases** inside the evaluation (KPK, KRKP, KRPKR as bit masks) and a tool that prints the tablebase win
  rate by the position of a subset of pieces (`e15a9c5`), used to design rules.
- **Swindle mode** for tablebase draws and for wins that the 50-move rule spoils.
- **`defenseMove`**: no reduction for a quiet move that takes a piece out of an attack by a cheaper piece to a square that no cheaper piece
  attacks; computed from the position alone, in place of the earlier threat detection through the null move (1.12 `search.cpp`,
  `Search::defenseMove`). Also: a move whose history score is 30 or more of 50 is never reduced (`mayReduce`, same file).
- **A history table that is a success ratio**, not a bonus sum, and that is rescaled, not cleared, between searches.
- **Contempt chosen by the opponent's name** from a file of regular expressions (`7da0130`); "+40 elo observed against stockfish 8 with contempt =
  -75" (`fb11d20`).
- **Training positions sampled from inside the search tree** and game results mixed in as a second kind of target.
- **A "materialistic" output mode** (2026, `1ec1374`): score = 100 x material count (1, 3, 3, 5, 9) plus a correction between -49 and 49 derived from
  the real score. No reason stated; it reads as an analysis aid.
- **The author kept the same search for 13 years** and put the effort into data, tools and correctness. The Stockfish ideas that were taken are
  marked as such (four in all: two in the change log of 2010 and 2011, two in commits of 2017).

## 9. Against our engine

Our side is taken from `current/SEARCH-V2.md` (§2 to §4), `current/EVAL-V2-CURRENT-CONFIG.md` (§0, §1, §1a, §2) and the headlines of
`current/OPTIMIZATION_LOG.md`. Where those sections do not settle a point, the row says so. Texel's scores are in centipawns, ours in
thousandths of a pawn.

| # | Texel had | We have (document, section) | Status |
|---|---|---|---|
| 1 | Evaluation fit to game results **through the quiescence search**, on every searched position of its own test games, tactical positions kept (3.1) | One hybrid fit of all v2 tables and piece values on 1.19M rows with stress slices at half weight (EVAL-V2-CURRENT-CONFIG §1a, gen 7) | we have it in another form (whether our fit runs a quiescence search per trial is not stated in §1a) |
| 2 | Refits on games of the newest version; returns +39, +13, +8, then +2 (3.1) | One big retune so far (gen 7, +16.0 over 4,000 games); the next waits for a higher play depth (§1a, "What comes next") | we have it, one round |
| 3 | A separate material axis per term group with fitted end points (3.2) | One continuous phase, `MG_LIMIT` / `EG_LIMIT`, locked; each term blends at its own site (§2 "phase", §1 `EVAL_V2_PAIR`) | we have it in another form |
| 4 | Whole-score multipliers for classes: rook endgames by pawn asymmetry (55% to 123%), opposite bishops, stale pawns (3.3) | Winnability as a multiplicative endgame scale with class cells (`POT_V2_WIN_BASE`, `_SP`, `_OCB`, `_WIN_PAWNEND`, `_WIN_ONEMINOR`, `_WIN_LONEMINOR`; §0, §1, §1a gen 7.10) | we have it in another form; a rook-endgame cell by pawn asymmetry and a scale above 100% are not in the sections read |
| 5 | Draw by material and "small edge without pawns" divided by 8 or 50 (3.3) | Binary draw classifier, 8 cases; lone minor against pawns scaled to 0 (§2 "draw classifier", §1a gen 7.10) | we have it |
| 6 | KPK, KRKP, KRPKR as bit tables from tablebases (3.3) | Exact KPK bitbase (§2) | we have it for KPK; KRKP and KRPKR tables: we do not have it |
| 7 | Mating tables, KBNK corner table (3.3) | `MOPUP_V2 100` (§1a gen 7.2) | we have it |
| 8 | Imbalance tables by material class: Q against RR by minors, R against minor(s) by pawn difference, bishop pair by enemy minors, major piece redundancy (3.2) | "Kaufman cells" inside the gen 7 fit (§1a gen 7); bishop pair as its own term parked as already owned (§2 parked) | we have it in another form |
| 9 | King safety: fitted 9-square tables for own and enemy pawns before the king, attack count through a fitted 14-entry table, queen contact checks, piece majority on the kings' wing (3.2) | SF-shaped zone and x-ray with a Hill curve; fitted tables KS-B, KFL, KPROT (§2 "king safety", §1a gen 7) | we have it in another form |
| 10 | Minor pieces next to the king as defenders: +4.4 and +6.0 in 2014, removed at -0.2 in 2017 (3.2) | KPROT table in the gen 7 fit (§1a) | we have it (its content was not compared) |
| 11 | Threat term: sum of attacked piece values plus its square; latent pawn attacks one push ahead, +4.6 (3.2) | Threats in the eval with hanging, king and pawn-target parts (§1a gen 6.4); v1's `latent_threat` not ported, "measured 0 of 5,000" (§2 "deliberately not ported") | we have it in another form; the one-push pawn attack: we tried a term of that name in v1 (result as quoted; whether it was the same idea was not checked) |
| 12 | Tempo bonus, +4.1, added 2018 (3.2) | Tempo parked with a re-test trigger that has fired (§2 parked, "tempo") | we tried it (not shipped in the sections read) |
| 13 | Score scaled down as the halfmove clock grows, +2.2; restored after the network for behaviour (3.2) | Not found in the sections read | we do not have it (as far as those sections go) |
| 14 | Static pruning with fixed per-depth margins below depth 5; singular extension with multi-cut; null move with verification from depth 10; razoring; reductions of 1 to 3 plies (3.4) | Reverse futility `RFP_MARGIN 570` x depth to 6 with improving, child futility, late move pruning, singular package with multi-cut and negative extension, null move without a verification search, interior razoring built and parked (#343), history-steered reduction (SEARCH-V2 §2, §3) | we have it, except null move verification (not in §2) and razoring (we tried it: parked) |
| 15 | Search constants set by hand one at a time, machine tuning used three times in 13 years (7) | Search block tunes (OPTIMIZATION_LOG: gen 7.11 "the first search block tune"; block 3 closed with no lever agreeing between its two runs, commit `af623b1`) | we have it, used more than Texel did |

## 10. What I could not settle, and what I did not read

**Not settled**
- **How much of the +39.4 of `2610fc3` is "tactical positions kept" and how much is newer games.** The commit changes both.
- **Whether production fits used the score filter (`filterScore`) before 2014-01-18,** and with which limits. Only the commit of 01-18 speaks of it.
- **Why the evaluation was not refitted after 2016-03.** Nothing is stated. The falling returns (+2.2 at 148,000 games, twice) are a possible
  reason, not a stated one.
- **How search constants got their present values.** The futility margins 61, 144, 268, 334 look machine-set and are already in 1.04; the change
  log credits CLOP in CuckooChess 1.12 (2011) for futility margins and `27b2913` for razor and delta. No record of a later tune, and none after
  the network. Whether the author tried and found nothing is not visible.
- **Which commits removed the null move threat detection and added `defenseMove`.** Found by comparing release sources only (section 3.4).
- **What scored the positions of the first network (1.09).** The log names the scoring engine for the later nets (1.09 for 1.10, 1.10 for 1.11,
  1.11 for 1.12) but not for the first; the hand-written 1.08 is the likely scorer (inference).
- **The worth of the 2024 search changes** (counter move, multi-cut, extension with reduction, removal of two extensions, aspiration 9) and of
  the four network heads: tested with the author's sequential test, results not in the commits. The release total is +85.
- **The "ELO" figures per release in `ChangeLog.txt`:** opponents and conditions are not stated.
- **Whether the simplification tool (`simplify`) or the fit to search scores (2017) ever changed the engine.**
- **Section 9, rows 1, 4, 10, 11, 13:** our side is taken from summary sections; the code of our engine was not opened.

**Not read**
- Sources of 1.01, 1.02, 1.03, 1.05, 1.06, 1.08, 1.09, 1.10 and 1.11, except single `grep` checks (search margins and piece values in 1.04 to
  1.07; `relatedMoves` / `defenseMove` counts in 1.01 to 1.06).
- In the releases that were read: move generation, tablebase probing, parallel and cluster code, book code, the proof-game code, the test
  programs, `nneval.cpp` and `vectorop.hpp` beyond the layer sizes, `material.cpp`, `kingSafetyKPPart` and most of `pawnBonus` in 1.07 (read
  through the parameter list and single lines), `evaluate.cpp` of 1.04 beyond its outline, `evalPos` and the king safety table lines (the attack table has 10 entries there, 14 in 1.07), `isBishopPawnDraw` beyond
  its first 30 lines, `kqkrpEval`, `gnOptimize`, `localOptimize2`, the SPSA simulator.
- No diffs: every commit is quoted from its message; `git show` was used once, for the two documentation commits (`004d0f2`, `11f896c`).
- The second half of the 1.08 log (2021-12 to 2023-06, about 150 commits) was read as subject lines only; it is proof-game and build work.
- The Texel web page, forum posts and the Chess Programming Wiki text on "Texel's tuning method" were not consulted; everything here is from the
  repository.
- In `../../reference/` nothing was opened: no Texel file is listed there. Of our own documents: `SEARCH-V2.md` §1 to §4,
  `EVAL-V2-CURRENT-CONFIG.md` §0, §1a and the tables of §2, and the headings of `OPTIMIZATION_LOG.md`.

