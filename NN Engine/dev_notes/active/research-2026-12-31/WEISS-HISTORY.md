# How Weiss grew: evaluation and search, 2019-07 to 2026-08

Written 2026-12-30 for the AlphaUX authors, to the brief in `README.md` of this folder.

**Material read.** All twelve log files in `E:\chess_data\engines\histories\weiss\logs\` (783 commits, 2019-07-26 to 2026-08-13; 763 of them by
the main author Terje Kirstihagen, 11 by justNo4b, 9 by seven others). Code: `evaluate.c` and `search.c` of v0.6, v1.0, v1.4 and v2.0 in full, parts
of v0.7, v1.2 and v1.3, `history.h`, the tuner header of v1.1 to v2.0, and from the last commit (`c735b8f`, read with `git show HEAD:<file>`)
`search.c`, `history.h`, `evaluate.c`, `movepicker.c`, `time.c`, `endgame.c`. Section 10 lists what was not read.

**How gains are quoted.** Weiss tested on OpenBench from 2020-01-10 on. "+10.8 / +12.1" means the short test and the long test of the same commit, in
Elo as the commit prints them; the 95% bars are mostly ±3 to ±8 and are given where a claim rests on one number. Short = 10+0.1 (later 8+0.08),
long = 60+0.6 (later 40+0.4), one thread. Nearly all are sequential tests stopped at a bound, so each number is inflated (the test stops when it
is ahead); sums of them are upper limits, not measurements. "passed [-1, 4]" names the test bounds. Before 2020-01-10 no commit carries a number.

---

## 1. The short version

- **Weiss is hand-written to its last commit** (2026-08-13): `src/` holds no network file, `evaluate.c` is 460 non-blank lines (licence header included), the whole engine without the tablebase and tuner folders is 4,402, and the tuner fits
  554 terms (`HEAD:src/tuner/tuner.h`, `NTERMS`). The last evaluation commit, `6c1de95` (2026-08-12), adds backward pawns.
- **The first 250 Elo of evaluation came from fitting, not from terms.** At v1.0 the whole evaluation was material, piece-square tables, mobility,
  bishop pair, doubled, isolated, passed by rank, open files, one king line term and tempo (v1.0 `evaluate.c`). Between v0.9 and v0.10 nineteen
  tuning commits and no new term but tempo brought a summed +170 short-test Elo (the pawn table alone +34.1 ±13.1, `5b9e593`); the first gradient
  tune of everything (`3f3573a`, 2020-08-31) brought +32.3 / +52.3. Apart from king safety no single new term in the whole history is worth more than +13 on its short test.
- **The largest single search gains were about move ordering, all of them late and cheap:** counter-move history +44.7 ±14.0 / +34.0 ±10.8
  (`1405ec8`, 19 lines, 2021-07), a penalty for quiet moves that failed to cut +37.5 ±12.2 (`c5d4921`, 12 lines), SEE with losing captures last
  +18.1 / +22.4 (`18cf2ae`), SEE pruning in quiescence +35.7 / +24.9 (`2568fb7`), a new history bonus formula +23.2 / +14.7 (`2f7cb2e`, 3 lines).
- **The stored search score used as the node's evaluation came in at v1.2 (2020-09-08, `cca90ea`), six lines, +10.8 / +12.1, and +21.4 with 8
  threads.** Eight days after the first full tune, eighteen days before singular extensions. It never left. Its form: replace `eval` when the
  stored bound points the right way; the raw static value stays on the stack. Details in section 3.6.
- **Singular extensions failed at the first attempt and passed after the tune** (`e668878`, 2020-09-26: "I tried adding this concept before, but it
  didn't work out, possibly due to poor eval"): +11.5 / +24.2. The author's own guess at the cause; the log holds no test of it.
- **Correction history came last (2024-10-30 to 2025-01-09), in nine steps that sum to about +45 on the long test**: pawn structure +4.9 / +11.7
  (`8591001`), material +3.0 / +7.9, then six continuation tables and non-pawn keys at +2 to +7 each. A search tune directly after the first two
  added +14.8 / +10.4 (`4b62f42`), the largest of the nine search tunes.
- **King safety arrived only at v1.3 (2021-01-25), written by a second author (justNo4b), and was the largest evaluation term: +20.7 / +30.6**
  (`40fffd1`, together with x-ray mobility). Before that the engine was at +500 self-play Elo over v0.7 with one line-of-sight term for the king.
  Its constants were never in the gradient tuner; they were set by hand and, from 2023, by game-based tuning with the search constants.
- **Search constants were tuned by games only from 2023-10-31 on (SPSA, nine rounds to 2025-01).** Until then every constant was a hand-made
  one-change test. The nine rounds sum to roughly +70 on the long test; they were run after each batch of new parts, and one of them failed its
  short test (−2.8) while passing the long one (+3.4, `5baabfd`).
- **Drawish endgames were handled by three small scale rules on the endgame half of the score only**: opposite bishops (2020-09, +4.8 / +4.0),
  fewer pawns for the stronger side (+7.6, `b56e648`), pawns on one wing only (+5.3, `b65b91e`), and from 2024 a fade toward the 50-move limit
  (+2.0 / +5.0). Applying the scale to the endgame half instead of the whole score was itself worth +9.4 / +3.0 (`9b2ebb0`).
- **Many standard parts were removed as others covered them**: razoring, delta pruning, internal iterative deepening, queen open file, the second
  killer, late-move pruning of captures, the null-mover reduction, the extreme-score aspiration rule, material-draw code (twice in, twice out).
- **A fix that is right can cost 25 Elo and be kept**: the aspiration window accepted scores on its edge; fixing it lost −25.1 ±9.6 and was
  committed with "everything in the search is tuned to the old behavior" (`7f00c0a`). The next commit recovered +6.8 / +8.2 by reshaping the window.
- **Missing to the end** (code of the last commit): no outposts, no bishop or rook trapped terms, no space, no king tropism, no pawn storm, no
  weak-square or hanging-piece terms beyond pawn/minor/rook threats, no lazy evaluation, no futility pruning of quiet moves by static margin, no
  razoring, no check generation in quiescence, no material imbalance table. Whether these were tried is mostly not in the log (section 4, last part).

---

## 2. Timeline

Self-play jumps are the release commits' own numbers. No commit states a rating-list figure.

| release | date | commits | added | removed | biggest measured items | jump stated |
| --- | --- | --- | --- | --- | --- | --- |
| v0.6 | 2019-11-18 (start 2019-07-26) | 86 | From a VICE base: bitboards, magic then PEXT, 64-square board, Syzygy probing, fail-soft, PVS, aspiration from depth 7, delta pruning, tapered score, PV on the stack, staged move picker, LMR (Ethereal's log formula, `138a005`), mobility in a mobility area, a "simple king safety" line term | opening book, xboard, 120-square board | no number | none |
| v0.7 | 2019-12-06 | 25 | delta margin by position, razoring, reverse futility (`depth < 7`, 175 per ply), late move pruning, history on beta cutoff, two eval tunes by CLOP | history for promotions | no number | "over 100" implied by the v0.8 message |
| v0.8 | 2020-01-07 | 24 | all scores scaled up 28%, internal iterative deepening, quadratic history bonus, null move from depth 3 with reduction by depth and by eval, time manager rewritten | search statistics code | no number | +131.5 ±8.8 over v0.7 (`f29ae86`) |
| v0.9 | 2020-02-14 | 48 | first tested commits. Table replacement rule, static eval kept per ply (free eval after a null move), "improving" for late move pruning, prefetch, faster table index | piece lists, the developer's game mode | replacement +17.0 / +6.6; time manager +18.5 / +22.1 / +5.0; prefetch +10.5 / +7.4; eval per ply +8.6 / +7.9 | +43.8 ±3.2 (`75cdd12`) |
| v0.10 | 2020-04-25 | 79 | improving in reverse futility, LMR of captures, per-move futility in quiescence, eval parameters as UCI options and a Python tuner, 19 tuning commits, tempo, time manager after Stockfish | dynamic aspiration width, mate test | time manager +57.2 / +36.0 / +27.9 (`e707cf2`); pawn table tune +34.1 / +30.7; quiescence futility +33.8 / +6.1; "tune eval" +25.8 / +27.6; PV fix −25.1 | +250.7 ±6.8 (`5a22d0b`) |
| v1.0 | 2020-06-02 | 46 | killers tried before quiets are generated, lazy SMP, DTZ at the root, doubled pawns, ProbCut, null move skipped when the table says it fails, penalty for quiets that did not cut, more time when the best move changes | none | history penalty +37.5 ±12.2; ProbCut +6.4 / +6.7; doubled +4.4 / +3.6 | +68.9 ±4.5 at 60+0.6 (`f44a4c6`) |
| v1.1 | 2020-09-02 | 32 | pawn support, internal iterative reduction, the gradient tuner (AdaGrad, traces), fixes for moves-in-time controls | internal iterative deepening, the UCI-option tuner, Fathom (replaced by Pyrrhic) | first gradient tune +32.3 / +52.3; larger data set +4.1 / +5.6; reduction instead of deepening +8.0 / +5.6 / +3.8 | none |
| v1.2 | 2020-10-17 | 42 | stored score as eval, opposite-bishop halving, SEE and losing captures last, SEE pruning in quiescence, singular extensions, no pruning in the first iterations, repetition look-ahead, separate LMR table for captures, butterfly history, history bonus only on cutoff, search stack | piece-to history, bonus for alpha improvements | quiescence SEE +35.7 / +24.9; SEE ordering +18.1 / +22.4; singular +11.5 / +24.2; stored score +10.8 / +12.1 / +21.4; quiescence margin tuned +12.7 / +12.0 | none |
| v1.3 | 2021-02-10 | 32 | pawn cache, history with decay, king safety (attack units and checks), sliders see through own sliders, king line table, two full retunes | mirror test | king safety +20.7 / +30.6; king lines +12.7 / +13.0; history decay +11.1 / +10.4 on [-5, 0]; pawn cache +10.1 | +79.3 / +96.7 (`7626aa5`) |
| v1.4 | 2021-07-02 | 74 | capture history, quiet-only late move pruning, SEE pruning, history pruning, LMR by history, history kept between moves, pawn threats, push threats, king attacks pawn, undefended unopposed pawn, minor behind pawn, rook forward file, phalanx, scale by pawn count, scale on endgame half only, draw score with noise, Adam | material-draw code, delta pruning, queen open file, MVV-LVA | quiet LMP +8.9 / +22.8; LMR by history +14.1 / +13.9; pawn threats +13.1 / +8.2; phalanx +12.5 / +9.1; minor behind pawn +12.2 / +8.8; SEE pruning tuned +16.3 | +164.3 / +157.7 (`d1ea873`) |
| v2.0 | 2021-08-04 | 65 | counter-move and follow-up history, lazy sorting, trend, passed pawn details (king distance, blocked, defended, rook behind, rank 4), MultiPV, Chess960, online 7-man tables | razoring | counter-move history +44.7 / +34.0; follow-up +14.3 / +4.1; lazy sort +12.3 / +4.5; trend +11.0; blocked passer +11.2 / +7.0 | +110.1 ±3.2 at 40+0.4 (`0db49c7`) |
| after v2.0 | to 2026-08-13 | 230 | see section 3 and the list in 3.10 | second killer, null-mover LMR, LMP of captures, open king lines in attack power, extreme-score window rule | history bonus formula +23.2 / +14.7; table probe in quiescence +6.5 / +16.4; double singular +11.5 / +11.2; root-effort time +11.4 / +11.8; threats +10.0; correction history sum about +45 long; nine search tunes sum about +70 long | none; no release was tagged |

The stated jumps from v0.7 to v2.0 sum to about +850 self-play Elo, with v1.0 to v1.2 unmeasured. Self-play Elo overstates rating-list Elo; the
log gives no way to convert.

---

## 3. What came in, by subsystem

### 3.1 Evaluation: the term list at each release (from the code)

| release | terms in `evaluate.c` | non-blank lines of `evaluate.c` (17 of them licence) |
| --- | --- | --- |
| v0.6 | material + tables (same value for both phases in most entries), bishop pair, isolated, passed by rank, rook and queen on open / half-open file, mobility (4 tables, squares not attacked by enemy pawns and not own blocked or home pawns), `KingLineVulnerability` −5 per square a queen on the king's square would see | 237 incl. sjeng's material-draw rules behind an `#ifdef` |
| v1.0 | the same plus doubled (directly in front only), tempo 20. All values now fitted and split by phase. | 192 |
| v1.4 | plus pawn support, pawn threat, push threat, undefended unopposed pawn, king attacks pawn, rook forward file open / half-open (replaces the file bonus), minor behind pawn, phalanx by rank, king line table of 28, king safety by attack units, scale factor. Pawn cache. | 298 |
| v2.0 | plus passer defended by pawn, blocked, distance of both kings to the square in front, rook behind passer, `trend` | 353 |
| last commit | plus doubled with a gap, backward (two forms), bishop's own pawns in the centre, king shelter, passer free to advance, square rule in pawn endings, threats by minor and by rook, endgame table of 11 trivial draws | 460 |

That is the answer to "how little code": 192 lines of evaluation and 436 of search at +495 self-play Elo over v0.7 (v1.0; the engine's own
files 3,456 lines in all), 353 and 499 at more than +860 (v2.0; 3,798 in all). `search.c` at the last commit: 622.

### 3.2 Material, tables, mobility

- First version: VICE's tables, one value per square; tapered from `81e8998` (2019-10-25) with equal middle and endgame values at first.
- v0.8: every score multiplied by 1.28 "piece values, eval terms, search margins and aspi window follow" (`2e6af5f`), no number.
- v0.10: the tables were tuned one piece at a time, each as its own test: queen +11.0 / +7.4, king +4.0 / +5.2 and again +5.2 / +10.3, knight
  +14.8 / +10.1, bishop +5.5 / +7.2, rook +5.2 / fail (+1.7, still committed, `15f6e71`), pawn +34.1 / +30.7, then second passes of +3 to +10.
  Piece values +3.8 / +6.8 "pawn value significantly down early and up late, and queen up overall" (`a4e423a`).
- Mobility: plain count of attacked squares inside the mobility area, a table per piece. `b36b2d6` tuned +7.7 / +13.9. v1.3: sliders look
  through own sliders of the same direction (in `40fffd1`); v2.0: and through enemy queens, +3.3 / +6.9 (`9a2b8c2`). Never by safe squares, never
  by forward squares.
- Last form: 5 piece values, 6 × 64 tables, 4 mobility tables, all in the tuner.

### 3.3 Pawns and passed pawns

- v0.6: isolated, passed by rank. v1.0: doubled +4.4 / +3.6 (`4632641`). v1.1: support +3.2 / +2.3 (`e287ed6`, "value not tuned").
- v1.4: undefended and unopposed −10.4 / +5.8 (`c2239db`); phalanx by rank +12.5 / +9.1 (`d6afab6`); support counts defenders, not defended,
  +3.1 (`0457b94`). Pawn cache +10.1 ±6.1 (`ff59b27`, "80-90% hitrate").
- v2.0 (five days, 2021-07-22 to 24): king distances +2.3 / +6.2 (`39c7dbe`); blocked +11.2 / +7.0 (`d238335`); distance measured to the square in
  front +2.2; defended by pawn +1.9 / +2.9; from rank 4 instead of rank 5 +3.1 / fail (+1.2, committed); rook behind +2.8 / +2.2.
- After v2.0: square rule in pawn endings +5.3 / +3.6 (`3e95de9`), constant `S(-26, 422)` at the last commit; free to advance +3.9 / +3.3
  (`980d616`); doubled with one square between +3.6 / +1.6; bishop's own-colour pawns +1.7 / +3.5 (`cdc3b65`), narrowed to centre pawns
  +2.4 / +2.7 (2024-09); backward pawns +2.9 / +1.3 (2026-08, 153,080 games on the long test).
- A bug in the passed-pawn code (it read a bitboard the loop had already emptied) lived from 2021-07 to 2022-02; fixing it measured −0.4 ±1.6 over
  71,600 games (`dabc1db`).

### 3.4 King safety and exposed kings

- **2019-10-30 to 2021-01: one term.** `SimpleKingSafety` (`018348a`): count the squares a queen standing on the king's square would reach, own
  pieces and all pawns as blockers; −5 per square in the middlegame. At v1.0 fitted to `S(-12, 4)`.
- **v1.3, `40fffd1` (justNo4b, 2021-01-25): +20.7 ±10.1 / +30.6 ±11.6**, with the x-ray mobility. Form (v1.3 `evaluate.c`, `EvalPiece` and
  `EvalSafety`): for each piece, `attacks` = mobility squares inside the enemy king zone, `checks` = mobility squares from which that piece type
  would check; if either is positive the piece counts as an attacker and adds `attacks × AttackPower[pt] + checks × CheckPower[pt]`
  (35/20/40/80 and 100/35/65/65 for N/B/R/Q). Danger = power × `CountModifier[attackers]` / 100 with `{0, 0, 50, 75, 80, 88, 95, 100}`: one
  attacker counts for nothing. Middlegame half only.
- `3ecb72b`: a piece that can only check also counts as an attacker, +9.2 / +7.2. `d305c81`: the line count excludes the back rank and becomes a
  table of 28, +12.7 / +13.0. `984affa`: attack power increased by open lines, +2.7 / +4.3. `88cf7e9`: power per possible check +4.8 / +11.7.
  `2514c87`: power starts at −30, +2.3 / +2.7. `c9eb383`: count modifier reshaped for 4 to 6 attackers, +6.7 on [-4, 1].
- `c1bf9c3` (2021-07): "a mistake led to king zone being extended backwards", removed, no test. The zone is the king's eight neighbours.
- **2023-10-31: the three king-safety arrays join the search constants in game-based tuning** (`17fe2e5`, diff read: `AttackPower`
  35/20/40/80 → 35/18/31/81, `CheckPower` 100/35/65/65 → 85/39/72/68). At the last commit 36/22/23/78 and 68/44/88/92.
- **2023-11-22: the open-line input to attack power removed**, "simplify away influence of open lines to the king on king safety", +1.2 / +1.2 on
  non-regression bounds (`da66464`). It had been in for 33 months.
- **2023-02-20: pawn shelter**, the first shelter term, +3.5 / +2.5 (`6227d69`): own pawns in the three files in front of the king that enemy
  pawns do not attack, `S(31, -12)` each. No storm term ever.
- Selection note: the king-safety constants were outside the gradient tuner from v1.3 to the end (`TraceDanger` records the danger so that the
  other terms fit around it; `tuner.h` of v2.0 and of the last commit).

### 3.5 Endgames, scaling, draws

- **Material-draw rules** (from sjeng, inherited through VICE) sat behind `#ifdef CHECK_MAT_DRAW`; switched off 2019-09 ("redundant with TBs"),
  still in the code at v1.0 (whether compiled in then: not checked), **retired 2021-05-30** (`a3569a9`: "OpenBench now supports use of Syzygy during testing, and all tournaments use it too").
  **Back 2022-09-14** as an endgame table of eleven material signatures that return 0 (`107a0b3`: "We no longer have tablebases on our test machines
  ... will have zero impact on real playing conditions"). So the engine's endgame knowledge was shaped by whether the test machines had tables.
- **Opposite bishops**: halve the score when each side has one bishop and nothing else but pawns (justNo4b, `398d009`, +4.8 / +4.0). Extended to
  one more piece each at 96/128 (`11a154c`, +3.5).
- **Pawn-count scale** (`b56e648`, +7.6 ±4.9): `128 − (8 − strong side's pawns)²`, so 0 pawns → 64/128, 4 pawns → 112/128. `9b2ebb0`: applied to
  the endgame half only, +9.4 / +3.0. `6c81351`: the two rules do not combine (minimum, not product). `b65b91e`: −20 when the stronger side's
  pawns are all on one wing, tested as two steps of −10, each +5.2 and +5.3.
- **50-move fade** (`a7d7783`, 2024-11, +2.0 / +5.0): the corrected evaluation is multiplied by `(256 − rule50) / 256` once `rule50 > 12` (7 at
  the last commit, after tuning). It sits in the search (`CorrectEval`), not in `evaluate.c`.
- **Draw score with noise** (`e9021fb`, +3.1 / +5.3): repetitions and 50-move draws return `8 − (nodes & 7)`, 1 to 8 units, positive for the side
  to move.
- **Trend** (`5f8a7dc`, +11.0 ±5.8): the previous iteration's score, halved and clamped to ±35, is added to every evaluation in favour of the
  side it favours (full in the middlegame, half in the endgame). "Inspired by SF" (Stockfish's dynamic contempt). Still in at the last commit.
- **Upcoming repetition**: a hand-made rule in 2020-09 (taking back the last move scores 0 when alpha > 0, +3.6 / +5.4), replaced 2023-02 by the
  cuckoo-table method, +6.1 ±4.8 (`fe8e513`).
- No specialised winning endgames (KBNK, KPK and so on) at any time. Queenless endgames have no term of their own beyond the scale factor, the
  passer king distances and the square rule.

### 3.6 Static evaluation in the search, the stored score, the stored evaluation

- **Static evaluation at every node not in check from the first release** (v0.6 `AlphaBeta`: `score = EvalPosition(pos)` before null move).
  There was never a lazy evaluation or an evaluation cache; the pawn cache (v1.3) is the only cache.
- **Evaluation kept per ply** (`abdefb7`, 2020-01-14, +8.6 / +7.9): after a null move the value is the negated parent value plus twice tempo.
  Extended to quiescence in 2022 (+2.4).
- **Improving** (`34f7a45`, 2020-02): eval higher than two plies ago; first for late move pruning +7.2 / +9.8, then reverse futility +5.4 / +3.1,
  then LMR. Removed from the reverse futility formula in 2023-10 (−0.1 / −0.2, non-regression) and put back four weeks later after a tune
  (+1.7 / +1.7, `95562bb`).
- **Stored score as evaluation** (`cca90ea`, 2020-09-08). Code at v1.2: `if (ttScore != NOSCORE && (tte->bound & (ttScore > eval ? BOUND_LOWER :
  BOUND_UPPER))) eval = ttScore;`. No depth condition. `ss->eval` keeps the raw static value; `eval` feeds razoring, reverse futility, null move
  and improving. +10.8 ±6.9 on [-1, 4], +12.1 ±6.8, and +21.4 ±9.5 with 8 threads on [-2, 3]. The message: "A score gotten from the TT will almost
  certainly be a better evaluation of the position than the static eval."
  - Follow-ups: null move requires the raw static value above beta too (v1.4 `search.c`: `eval >= beta && ss->eval >= beta`); loosened in 2022
    to raw ≥ `beta + 120 − 15·depth` and then tuned (`ac11d26` +3.4 / +4.4, `c6ec34b` +4.2 / +0.9); the bare `eval >= beta` condition came back
    as a non-regression in 2023 (`eca8628`).
  - Mate and tablebase scores excluded only in 2024-11 (`b715713`, −0.4 ±1.2 over 134,820 games: no effect).
  - In quiescence only in 2024-12 (`84213b4`, +2.4 / +2.8), four years after the main search.
- **Table probe in quiescence** came 28 months after the stored-score eval: probe +6.5 / +16.4 (`089c4e2`, 2023-01), store +5.4 / +6.9, table
  move first +2.6 / +3.0.
- **Static evaluation stored in the table** (`0ce05a9`, 2023-02-21, +5.9 / +4.3). Before that every table hit recomputed the evaluation.
- **Correction history** (2024-10-30 on). First form (`8591001`, diff read): one table `[side][pawn key & mask]` of 16-bit values, update
  `clamp((bestScore − staticEval) · depth / 8, ±256)` with the same decay rule as the move histories (divisor 1024), applied as `eval += entry /
  32`. Update only when not in check, best move not a capture, and the score is not a bound that the static value already satisfies. The table
  keeps storing the **uncorrected** value. +4.9 ±3.1 / +11.7 ±4.8.
  - `5d9ce65` material key +3.0 / +7.9; `3fc8367` to `938d494` continuation tables indexed by the moves 2 to 7 plies back, +1.4 to +4.6 each;
    `54e8064` non-pawn keys per colour +2.8 / +6.8; `8048bb9` material key replaced by minor and major keys +1.8 / +2.3; `2a3f84c` weighted sum.
  - Last form (`HEAD:src/history.h`, `GetCorrectionHistory`): eleven entries, each with a tuned weight, divided by 131072. Order of weight:
    minor key, non-pawn keys, pawn key, major key, then the six continuation entries.
  - All of it on a hand-written evaluation: about +45 summed on the long test over nine commits.

### 3.7 Search: pruning and reductions

| part | in | first form | changes and worth | last form |
| --- | --- | --- | --- | --- |
| null move | v0.6 | depth ≥ 4, reduction 3 | v0.8 reduction by depth and eval, from depth 3 (no number); skip when the table bound says fail +4.0 / +7.6; not with one piece left at depth > 8 after a lost game (`4f9883b`, non-regression); not if the opponent's last move has high history +2.7 / +9.3 (`d7e9324`); depth condition removed; deeper reduction +3.9 / +1.5 | `4 + depth/4 + min(3, (eval−beta)/227)`; no verification search in any release read |
| reverse futility | v0.7 | depth < 7, 175 per ply | improving +5.4 / +3.1; margin 225 → 175 +8.4 / +5.1 (`6c4aa66`); only without a table move or when that move has good history +3.5 / +2.6 (`1d719e7`); margin shifted by the previous move's history +4.5 / +4.8 (`ab49753`) | `eval − 77·(depth − improving) − prevHist/131 ≥ beta` |
| razoring | v0.7 | depth < 2, 500 | margin lowered +3.3 / long test unfinished at +1.0 | removed 2021-07-18, "provides no value anymore", no test shown |
| late move pruning | v0.7 | quiets, depth ≤ 3 | improving +7.2 / +9.8; no depth limit +5.6 / +4.9; in check too +2.8 / +2.5; all moves counted +4.2 / +4.5; quiet-only rule added +8.9 / +22.8 (`749a464`); the all-moves rule removed 2023 (+6.2 on [-4, 1]) | quiets only, `depth²/2` or `2 + depth²` when improving |
| LMR | v0.6 | log table, quiets | captures too +5.8 / +15.0, then a separate flatter table +11.6 / +5.1 and three more flattenings (+7, +6, +4); by history ±2 +14.1 / +13.9 (`4bab6db`); more for late quiets once continuation histories were in +7.4 / +4.9; cut nodes +2.3 / +5.9 (2022-12) and again +1.1 / +6.2; few enemy pieces +2.9 / +4.8; deeper re-search when the reduced search scores far above +2.4 / +3.7 | table + history/8870 − pv − improving + capture table move + few pieces + 2·cutnode |
| ProbCut | v1.0 | depth ≥ 5, beta + 200, quiescence first then depth − 4 | +6.4 / +6.7; only winning captures +3.3 / +5.3; SEE threshold from the gap to the static eval +5.4 / +2.1; returned score lowered +1.7 / +1.5 | the same shape |
| singular | v1.2 | depth > 8, table depth > depth − 3, margin 2·depth, search depth/2, extend 1 | see 3.8 | depth > 4, margin `depth·(2 − pv)`, +1 / +2 / multi-cut / −1 |
| SEE pruning | v1.4 | `lmrDepth < 7`, −50·depth | +8.7 / +6.1, tuned next day +16.3 short only; separate values for quiets and captures, later merged again (+1.4 / +0.5 non-regression) | −73·depth for all moves |
| history pruning | v1.4 | `lmrDepth < 3`, history < −2024·depth | +9.1 / +10.5; margin halved +6.3 / +3.5; quiets only +1.5 / +1.6 (2025) | −1024·depth |
| internal iterative deepening → reduction | v0.8 → v1.1 | search at depth−4 | replaced by "reduce by 1 when no table move" +8.0 / +5.6 / +3.8; before pruning +2.9 / +2.4; PV nodes only (+3.5 / +4.3 then +1.7 / fail); cut nodes without a move at depth ≥ 7 +4.8 / +6.2 | PV: depth ≥ 3; cut: depth ≥ 8 |
| quiescence | v0.6 | captures and queen promotions, delta pruning | per-move futility +33.8 / +6.1; margin tuned +12.7 / +12.0; SEE < 0 skipped +35.7 / +24.9; delta pruning removed; all evasions in check (−0.6 / +0.6 on [-5, 0], wanted for correctness) | no quiet checks at any time |
| aspiration | v0.6 | from depth 7, width by score² | rebuilt several times; shrink depth on fail high, pull beta in on fail low +6.8 / +8.2; width by previous score +1.6 / +1.7 (198,752 games) | `9 + score²/16384` |

No futility pruning of single quiet moves by a static margin was ever committed; history, SEE and move-count pruning carry the per-move work.
Pruning in PV nodes: the node-level rules (reverse futility, null move, ProbCut) stay off in PV nodes to the end; the per-move rules were opened
to PV nodes in 2021-06 (+2.8 / +6.3, `e0d3bdd`).

### 3.8 Singular extensions, step by step

- 2020-09-26 `e668878`: depth > 8, entry depth > depth − 3, entry not an upper bound, exclude the table move, search `depth/2` with window at
  `ttScore − 2·depth`; extend by 1. +11.5 ±6.8 / +24.2 ±9.8. An earlier attempt had failed (message quoted in section 1).
- 2022-07-24 multi-cut, two lines: if the exclusion search stays above a margin that is itself ≥ beta, return it. +4.8 / +3.2 (`728775e`).
- 2023-01-31 lower depth limit, +11.5 / +3.2; 2023-02-01 lower again, +2.3 / +2.4 (depth > 4 at the last commit). A cap on total extension (`ply < 2·root depth`) passed as non-regression.
- 2023-03-02 negative extension when not singular and the stored score beats beta, +2.7 / +3.1.
- 2023-03-04 double extension in non-PV nodes, +11.5 ±7.2 / +11.2 ±6.8 (`a15b415`), with a counter (at most 5 on a path at the last commit).
- 2024-12 margin halved in PV nodes (inside `3fc8367`); 2026-08-02 negative extension also for any cut node, +3.3 / +3.6 (`60c5137`).
- Total of the stated numbers on the long test: about +50 over six years, half of it in the first commit.

### 3.9 Move ordering and history

- v0.6: table move, MVV-LVA captures, two killers, history `[piece][to] += depth`. Movepicker stages from `4f5b417`.
- v0.8 quadratic bonus (no number). v1.0 killers before generating quiets +7.4; **penalty for tried quiets on a cutoff +37.5 ±12.2** (`c5d4921`).
- v1.1 no bonus when a quiet cuts at depth 1 +9.0 / +2.3 (idea credited to Ethereal); later depth ≤ 2, and the same for captures.
- v1.2 SEE: losing captures after the quiets +18.1 / +22.4; butterfly `[side][from][to]` instead of piece-to +4.7 / +12.8; bonus only on cutoff.
- v1.3 **decay ("gravity") formula from Ethereal, +11.1 / +10.4 tested on [-5, 0]** (`7a05d2f`, "fix history scores overflowing"). Only after this
  did keeping history between moves work: `7f09f6a` (+11.5 / +7.5) says "the history won't overflow anymore ... so keeping it from turn to turn
  finally works out".
- v1.4 capture history `[piece][to][captured]`: −4.2 short, +3.7 long, kept (`721ceaf`, "the slowdown hurts STC"). Captures with very good history
  count as good whatever SEE says +2.8 / +4.2; with very bad history as bad +3.5 / +5.7. MVV-LVA replaced by the victim's value.
- v2.0 **counter-move history +44.7 / +34.0**, follow-up (own previous move) +14.3 / +4.1, lazy sorting (do not sort moves whose history is below
  −750·depth) +12.3 / +4.5.
- After v2.0: moving piece encoded in the move (fixes a wrong-table bug in the follow-up history, no test); **bonus formula linear in depth with
  a cap instead of depth² +23.2 ±10.5 / +14.7 ±8.1** (`2f7cb2e`); a third continuation table (4 plies back) +6.1 / +14.5 (`514cbe8`); continuation
  tables split by capture / quiet (+2.2 / +2.5) and by in-check (+3.0); continuation update after an LMR re-search +2.6 / +8.9; pawn-structure
  history +4.3 / +1.9 (`20c95ce`, 2023-12); separate bonus and penalty formulas (+0.6 / +5.8); one killer instead of two (+1.6 / +2.3 as a
  simplification); killer of the child cleared +1.3 / +2.2 (194,686 games).
- Last form (`HEAD:src/history.h`): quiet score = butterfly + pawn-structure + continuation at 1, 2 and 4 plies; all 16-bit with decay; every
  divisor, bonus and cap tuned by games.

### 3.10 Table, time, threads

- Table: always-replace until 2020-01 (+17.0 / +6.6 for a depth-or-exact rule); a rule with `depth × 2` in 2021 (+9.5, credited to Berserk's author;
  "depth + 4 ... failed in weiss a long time ago"); back to a flat offset two months later (+2.9 / +2.1); two-entry buckets and aging only in
  2022-09, +6.5 / +2.2 measured with a smaller table than usual ("otherwise seems to be a wash", `df0d853`).
- Time: six commits with large numbers, all at short controls: `988a317` +18.5 / +22.1, `e707cf2` +57.2 / +36.0, `89c5f1f` +7.6 / +34.7, a
  moves-in-time fix "+500" on 160 games, more time when the best move changed +7.4 / +2.9, and in 2024-12 time by the share of nodes spent on the
  best root move, +11.4 ±4.9 / +11.8 ±4.9 (`1401211`, diff read: `timeRatio = 0.5 + 2.5 · (1 − bestMoveNodes / nodes)`).
- Threads: plain shared-table SMP (`f9361f5`), 8 threads vs 1 +172 ±33. No further SMP work beyond bug fixes.

---

## 4. Taken out, undone or simplified

| what | in | out | lived | reason given | came back? |
| --- | --- | --- | --- | --- | --- |
| dynamic aspiration width (score²) | 2019-10 | 2020-04-06 `81addd4` | 6 months | "might make a return ... for now I'll keep it simple"; removal +5.3 / +9.1 | yes, 2023-04 as `score²/16384`, +1.6 / +1.7 |
| internal iterative deepening | 2019-12 | 2020-08-15 `1d51b23` | 8 months | replaced by a one-ply reduction, +8.0 / +5.6 / +3.8 | no |
| phase clamp | 2020-09-05 | same day `c03b15b` | hours | "may have been an improvement purely because of the additional tuning"; undone, the tune alone gave +4.6 / +5.2 | no |
| piece-to history | start | 2020-09-29 | 14 months | butterfly +4.7 / +12.8 | pawn-structure history uses piece-to again (2023) |
| history bonus when a move raises alpha | start | 2020-10-05 | 12 months | +3.1 / +4.6 for removal | no |
| material-draw rules | start | 2021-05-30 | 22 months | tablebases cover it | yes, 2022-09, when test machines lost their tablebases |
| queen on open file | start | 2021-06-07 `ce792a3` | 19 months | "these terms aren't helping anymore", +0.2 on [-4, 1] | no |
| rook on open file (by file) | start | 2021-06-16 | 19 months | replaced by "forward of the rook is open", +4.3 / +5.6 | in that form |
| delta pruning | 2019-10 | 2021-06-25 `be79421` | 20 months | "no longer useful, likely its intended effect is better achieved by the per-move futility prunings", +1.9 / +6.7 | no |
| MVV-LVA | start | 2021-06-05 | 22 months | capture history + victim value, non-regression | no |
| razoring | 2019-12 | 2021-07-18 `ad8f487` | 19 months | "provides no value anymore" (no test in the message) | no |
| backward-extended king zone | 2021-01 | 2021-07-10 | 6 months | "a mistake" | no |
| `depth·2` table replacement | 2021-06 | 2021-08-29 | 3 months | "after recent changes it seems the flat offset is doing better again", +2.9 / +2.1 | n/a |
| 3-fold instead of 2-fold in PV nodes | 2023-01 | 2023-09-10 | 8 months | non-regression −0.2 ±1.6 | no |
| reduction for killers | 2021-02 (+3.7 / +4.7) | 2023-04-21 | 26 months | +0.7 / +4.0 on [-3, 0] | no |
| LMP of captures | 2020-09 by accident (`749a464`: "a mistake ... when I added SEE"), 2021-02 on purpose | 2023-01-17 | 28 months | +6.2 on [-4, 1] | no |
| null-mover extra reduction | 2021-05 (+1.6 / +5.3) | 2023-11-02 | 29 months | +1.8 ±2.9, simplification | no |
| open king lines in attack power | 2021-02 (+2.7 / +4.3) | 2023-11-22 | 33 months | +1.2 / +1.2, simplification | no |
| improving in reverse futility | 2020-02 | 2023-10-18 | 44 months | −0.1 / −0.2, simplification | yes, 4 weeks later, +1.7 / +1.7 |
| wide window at extreme scores | 2020-09 | 2023-04-23 | 31 months | −0.7 ±1.1 over 186,496 games | no |
| second killer | start | 2024-11-15 | 5 years | +1.6 / +2.3, simplification | no |
| advanced-pawn exemption in quiescence futility | 2020-02 (+8.2 / +5.4) | 2024-12-13 | 58 months | −0.3 / +1.9; promotions only | no |
| depth term in the good-capture history threshold | 2023-11 (+1.6 / +2.5) | 2024-12-17 | 13 months | +0.9 / +0.2 | no |
| material correction table | 2024-11-01 | 2025-01-09 | 2 months | replaced by minor and major keys +1.8 / +2.3 | in that form |

**Pattern, stated as the removals show it:** a part that passed at +3 to +8 was often worth nothing two or three years later, after other parts
covered its cases. The removals cluster in 2021-06/07 (right after the big pruning additions) and 2023-04 to 11 (right before and after the first
SPSA tune).

**Not in the log, so not settled:** outposts, space, trapped pieces, pawn storm, tropism, imbalance, check generation in quiescence, futility of
single quiets, a verified null move. The log holds only what was committed. Two messages show that failed ideas existed and left no commit:
singular extensions (failed once before 2020-09) and `34acf47` ("was meant to tune a new term, but just the tune alone did better than adding the
term"). "Weiss never tried X" does not follow.

---

## 5. Worked only after something else

1. **Singular extensions after the evaluation was fitted.** First attempt failed at an unknown date; passed 2020-09-26 at +11.5 / +24.2, 26 days
   after the gradient tune (+32 / +52) and 18 days after the stored score became the evaluation. The author: "possibly due to poor eval" (`e668878`).
   Evidence: his statement only. Two things changed in between that both feed the singular test (a better-ordered tree and SEE ordering, nine days
   before); the log cannot separate them.
2. **"Now that evaluation is much better, many parts of search can be retuned"** (`4e236c7`, 2020-04-06). Directly after the v0.10 table tunes:
   aspiration window halved +14.1 / +8.1, dynamic width removed +5.3 / +9.1. The same window settings had been moved the other way in 2019-12
   (five commits "smaller / lower / widen", no numbers).
3. **Keeping history between moves needed the decay formula.** `7f09f6a` (2021-05, +11.5 / +7.5): "since the change to history updates, the
   history won't overflow anymore and is quicker to adapt ... so keeping it from turn to turn finally works out." The decay came in 2021-01.
   "Finally" says earlier attempts failed; they are not in the log.
4. **Table replacement by depth offset failed early and passed later.** `ce4ed26` (2021-06): "most engines use something like depth + 4 >
   tte->depth, this failed in weiss a long time ago. Now it seems to work." Between the two lie singular extensions and the stored-score eval,
   both of which read the entry's depth and bound. (That this is the cause is inference.)
5. **Late-move reductions grew each time move ordering improved.** `aed4818` (2021-07-04), the day after both continuation histories: "with the
   additional history heuristics, quiet move ordering is much better than before, and late moves are thus less likely to be good", +7.4 / +4.9;
   the same day LMR-by-history retuned +2.6 / +4.8, history pruning margin halved +6.3 / +3.5, quiet LMP earlier +4.2 / +4.2. The quiet LMR base
   went 0.75 (v0.6) → 1.75 (v1.4) → 1.50 with a steeper slope (v2.0) → 2.01 (last commit).
6. **Delta pruning and razoring became worthless once per-move pruning existed.** Delta pruning was removed 2021-06-25, within three weeks of
   the wider quiescence futility (06-03), SEE pruning (06-08) and history pruning (06-15) in the main search; razoring on 07-18. The delta
   message names the cause (section 4). Razoring's message does not.
7. **Capture history made the capture exceptions possible.** `721ceaf` itself was −4.2 short / +3.7 long; the two follow-ups that need it
   (good history overrides a losing SEE +2.8 / +4.2; bad history demotes a winning capture +3.5 / +5.7) and the removal of MVV-LVA came within
   four weeks.
8. **Reverse futility and null move conditions on move history came only after continuation histories were mature** (2022-07 to 2023-01:
   `d7e9324`, `1d719e7`, `ab49753`; +3 to +9 each). They read the history score of the opponent's previous move as a sign of how forcing it was.
   No such attempt appears before the continuation tables; whether one failed is not in the log.
9. **The search tune after correction history was the biggest of nine.** `4b62f42` (2024-11-13): +14.8 ±5.8 / +10.4 ±4.6, two weeks after the
   first two correction tables. The tunes before it gave +7.3, +2.1, +15.5 and +3.4 on the long test. One data point; the tune also covered a
   year of untuned additions.
10. **A fix into a tuned search costs until the retune.** `7f00c0a` (PV fix, −25.1) and `78ce229` (2025-01, legality check moved to the top of
    the move loop: −3.0 ±2.1 / −7.7 ±1.8 over 40,000 games each, "losing elo for now, but hopefully will recover most of it with tuning"). The
    next tune, 26 days later, gave +7.0 / +4.3 and two further steps. `3adc2e2` (fix of root node counts, −0.6): "tuning will surely fix it".
11. **A new term measured against a plain retune lost to the retune.** `34acf47`: "was meant to tune a new term, but just the tune alone did
    better than adding the term", +4.2 / +3.7. And `c03b15b`: the phase clamp's gain was the retune that came with it. After these the author
    tested new terms with their value fitted inside the full tune, and committed a plain "tune eval" after each group of terms (+4.6, +7.0, +9.7
    in the last week before v1.4).
12. **The stored score in quiescence needed the table in quiescence.** Main search 2020-09; table probe in quiescence 2023-01; stored score as
    quiescence eval 2024-12 (+2.4 / +2.8).
13. **Scaling the endgame half only** (+9.4 / +3.0) came two days after the pawn-count scale (+7.6): the scale was first written on the whole
    score and gained more once it stopped damping middlegame terms.

A case against the pattern "evaluation first, then search": the largest search gains of all (history penalty at v1.0, counter-move history at
v2.0) show no dependence on the evaluation, and the king-safety term (+20 / +30) came after singular extensions, SEE and the stored score were in
and was still the largest term. Order mattered for some parts, not for all.

---

## 6. Tried more than once

| idea | attempts | what differed in the one that stayed |
| --- | --- | --- |
| singular extensions | failed (before 2020-09, not in log); passed `e668878` | fitted evaluation, stored-score eval and SEE ordering were in |
| table replacement by depth | flat offset failed "a long time ago"; `depth·2` +9.5 (2021-06); flat offset +2.9 / +2.1 (2021-08) | each won against the other in its own surroundings; the author says so |
| aspiration window | 2019-11 to 12: five width changes without numbers; 2020-02 fix −25 then reshape +6.8 / +8.2; 2020-04 narrower +14.1 / +8.1; 2021-07 smaller beta pull +3.3; 2023-04 three changes, two of them 100,000+ games for +1.6 to +1.9 | never settled; cheap to change, retuned after each evaluation step |
| late move pruning | quiets at depth ≤ 3 (2019); all depths; in check; all moves (2021-02); quiets only added (2021-06, +8.9 / +22.8); the all-moves rule removed (2023) | the quiet-only form with captures left to SEE |
| internal iterative reduction | all nodes depth ≥ 4 (2020-08); before pruning (2021-06); PV only by 2 then by 1 (2022-07, second step failed its long test); plus cut nodes (2023-01) | split by node type |
| improving in reverse futility | in 2020-02; out 2023-10 (neutral); in 2023-11 (+1.7 / +1.7) | a search tune ran between removal and return (`6ffe42b`, 2023-11-12) |
| material draws | sjeng rules behind a switch; off; on; removed 2021; table of eleven trivial draws 2022 | followed the test machines' tablebases |
| capture LMR | captures in the quiet table (2020-02, +5.8 / +15.0); own table (+11.6 / +5.1); three flattenings | each step reduced captures less |
| phase / tapering | clamp tried and undone in a day | none stayed; the linear taper of 2019 is still there |
| killers | two; "no double killers"; tried before quiet generation; less reduction for killers (in, bug fixed, out); one killer (2024); child killer cleared (2025) | shrinking role as histories grew |
| repetition look-ahead | hand rule 2020-09 (+3.6 / +5.4); cuckoo tables 2023-02 (+6.1) | general method |
| doubled pawns | adjacent only (2020-05, +4.4 / +3.6); with one square between (2022-09, +3.6 / +1.6) | both stayed, as two terms |
| eval tuner | CLOP on a few values (2019-11); Python tuner through UCI options, group by group (2020-03); AdaGrad on traces (2020-08); Adam (2021-06, +3.6) | all terms at once, linear traces |
| history bonus shape | `depth`; `depth²` (2019-12); decay rule (2021-01); linear with cap (2022-07, +23.2 / +14.7); separate bonus and penalty (2023-11) | bounded update that cannot saturate |

---

## 7. How they worked

**Testing.** No tests before OpenBench (2020-01-10): about 136 commits, including LMR, null move tuning, razoring, reverse futility, LMP and IID, went in
on the author's judgement. From then on every functional commit carries a sequential test, usually short then long. Bounds: [0, 5] in 2020,
[-1, 4] from 2020-09, [0, 3] for small parameter changes from 2023, [-4, 1] / [-3, 0] / [-5, 0] for cleanups and simplifications. Pentanomial
statistics from 2023-10. Release strength is a fixed-length match against the previous release (10,000 to 20,000 games).

**What was committed against its test.** Ten or so commits went in on a failed, unfinished or split result: a short-test pass with the long test
failed (`01e7793`, `5a24b49`, called "yellow") or left unfinished (`15f6e71`, `3dadbde`, `be060b6`); capture history on a short-test loss because
the long test passed; `bb5b256` at −0.9 ±2.6 "it's a fairly unique feature so I'll take the slight loss"; `b0f67a0` (no pruning directly after a
null move) on a failed long test, "I like it and it would pass non-regression"; `a57a55a` (all evasions in quiescence) "I want this change even if
it doesn't gain elo".

**"No functional change" tests measure the test's own noise.** Many such commits in v0.9 were tested and several "gained": cleanup +18.0 ±10.3
and +9.6 ±6.8 (`8e876ad`, "for some reason this gains a lot of strength"), +14.8 ±8.2 (`e4a9e0f`, "could just be small sample size"), +12.1 ±7.2
(`9112966`, "I have doubts about the results"). These are tests on [-3, 1] or [-4, 1] that stop early when ahead; they show how far a stopped test
can sit from zero when the true change is a few percent of speed or nothing.

**Evaluation tuning.**
- 2019-11: CLOP (games) on a few values, two commits.
- 2020-03-28 to 04-19: parameters exposed as UCI options (code credited to Demolito), driven by "a new tuner I've made with python". The method
  inside the Python tool is not in this repository (unsettled, section 10). Tuned **group by group** (mobility, each piece's table, piece values,
  passed and misc), each group its own test, several groups twice. Sum of the short tests about +170.
- 2020-08-31: AdaGrad after Andrew Grant's paper, on evaluation traces (each position stored as term counts, so an epoch is a dot product).
  Results from games, not engine scores (`tuner.c`: `[1.0]`, `[0.5]`, `[0.0]` labels). **All terms at once**, both phases. First run +32.3 / +52.3.
- Data (`tuner.h` at each release): v1.1 19,996,623 positions; v1.2 22,494,809 ("Andrew/BIG.book"); v1.3 42,484,641; v1.4 7,153,652
  ("lichess-big3-resolved.book"); v2.0 14,669,229 ("Andrew/COMBO.book"); last commit back to the 7.15 million lichess set. Other people's data
  throughout; no commit generates data from Weiss's own games. Growing the set 20 → 42 million brought no stated gain; "bigger dataset" at the
  start gave +4.1 / +5.6 and adding Chess960 positions +3.9 / +5.1.
- Terms: 518 (v1.1), 472, 499, 510, 528 (v2.0), 554 (last). Learning rate 1.0 with AdaGrad, 0.01 with Adam.
- How often: twelve plain "tune" commits after the first one, each +2 to +10, clustered at the end of each burst of new terms (2021-02 twice,
  2021-05, 2021-06-27, 2021-07-01 twice, 2022-08 twice). In 2022 "tuned all params, but only kept the changes to these" (`a5a7ecd`): partial
  adoption of a full tune, +3.3 / +5.7, and the rest of the same tune as a second commit failed its long test (+0.4 ±1.8) and was kept.
- **Tuning against new terms, in the author's numbers:** v0.10's tunes about +170 short-test Elo against +13 for the one new term; v1.1's tunes
  +32 to +52 and two more of +4 to +5 against +3 for the one new term. From v1.3 on the balance turns: king safety and its follow-ups about +50
  on the long test, the ten v1.4 terms +5 to +12 each, plain retunes +4 to +10 each.
- King-safety arrays, tempo and the scale factor's constants were not gradient-tuned (the scale factor was added to the tuner in `088be8f` as a
  traced multiplier, not as a tuned value). A tuner bug that printed the tables with the wrong sign (`8fb15c2`) and a trace bug (`b6755f1`, which
  added a check that traced and real evaluation agree within 1) were found a year in.

**Search tuning.**
- 2020-09: one constant (quiescence futility margin) with kiudee's chess-tuning-tools (Bayesian, by games), +12.7 / +12.0 (`25a92bc`). One day
  later SEE pruning "tuned", +16.3 short. Otherwise by hand until 2023.
- 2023-10-31: first SPSA run through OpenBench over search constants, king-safety arrays and history divisors together (about 25 values, diff of
  `17fe2e5`). Then 2023-11-12 (+ tempo), 2023-12-03, 2023-12-30, 2024-11-13, 2024-11-25, 2024-12-05, 2024-12-21, 2025-01-29. Messages name the
  run length ("80k", "38k", "5k", "25k": tuning games, by the usual OpenBench convention; the unit is not stated) and test intermediate values
  against each other: "LTC 15k vs 5k +5.5", "25k vs 15k +1.5" (`693b322`): longer tuning kept paying, with shrinking steps.
- Tunes at the long control from 2023-12 on; one such tune lost at the short control (−2.8 ±3.6) and won at the long one (+3.4 ±3.0).
- Simplifications were tested mostly right before or after a tune.

**Rhythm.** Bursts and gaps: nothing functional for five months in 2020-12 to 2021-05 except the second author's king safety; 2021-05-25 to
2021-08-04 about 120 functional commits (v1.4 and v2.0, +270 self-play); then gaps of 5 to 11 months between bursts (2022-07/09, 2023-01/04,
2023-10/12, 2024-10 to 2025-02, 2026-08). Quiet stretches hold cleanups, bug fixes, interface work (MultiPV, Chess960, online tables) and
non-regression simplifications. Several strength changes came from watching games: null move with one piece after a loss at TCEC, the
moves-in-time fix after "watching Weiss play", forced-move time after an issue report.

---

## 8. Unusual

- **No pruning and no reductions in the first iterations** (`11bf2cb`, `32a5687`, 2020-09; widened in `bb5b256` at a measured small loss because
  "it's a fairly unique feature"). `thread->doPruning` is off until the search has used 1/32 of its planned time (last commit, `OutOfTime`); every
  node-level and per-move pruning rule and LMR read the flag. Intent: "widens the search and finds short tricks". First version −5.8 short /
  +4.0 long; the time-scaled version +8.2 / +1.1.
- **Draw scores are small, positive and noisy** (1 to 8 units from the node counter) instead of 0 or a contempt value.
- **The whole evaluation fits in one 460-line file with 554 numbers, eight years in**, and king safety is 15 lines: zone attacks and possible
  checks per piece, times a count modifier. No attack tables per square are kept (no "attacked by" bitboards at all): threats and king safety read
  each piece's mobility bitboard as it is computed.
- **King safety written by a contributor, tuned by games with the search**, not by the evaluation tuner.
- **A second author for exactly the parts the main author did not build**: justNo4b's 11 commits are the opposite-bishop rule, the quiescence draw
  simplification, all of the first king safety, two full retunes and the killer reduction.
- **Tablebase policy shaped the evaluation**: endgame code was deleted when the test framework had tablebases and partly restored when it lost
  them, with the message that it changes nothing in real play.
- **An online opening database and online 7-man tables** as engine options (`bd5aaf0`, `9a6b529`).
- **Correctness kept at a measured loss**, more than once and openly (section 5, item 10).
- **Rook "forward file"** instead of open file: the bonus looks only at the squares in front of the rook, so a rook lifted in front of its own
  pawns counts as on an open file (`8d24097`, "Rover", +4.3 / +5.6).
- **The 50-move fade is applied in the search after the correction**, so it also damps the learned correction, and it starts at move 7 of the
  count (tuned down from 12).

**Set beside the two finished reports** (read after sections 1 to 8 were written; `ETHEREAL-HISTORY.md` and `STOCKFISH-SEARCH-HISTORY.md`, their
section 1 only):
- The stored score as evaluation has the same one-test form in all three (Stockfish 2010 "+14", Weiss 2020 +10.8 / +12.1). Stockfish's own
  later ablation puts it higher in quiescence than in the main search; Weiss used it in quiescence only from 2024, at +2.4 / +2.8.
- Counter-move history is the largest single search item in Weiss (+44.7 / +34.0) and among the largest in Ethereal (+23.7 / +34.5).
- Fewer pawns for the stronger side and opposite bishops as scale rules, each from a second contributor, in both Weiss and Ethereal.
- King safety outside the gradient tuner for years in both; Ethereal ended by tuning it with a true gradient, Weiss by games.
- Weiss differs in what it never had: no outposts, no copied king-safety table, no complexity / initiative term, no network stage.
- Search-constant tunes paid more in Weiss (+2 to +15 on the long test per round) than the Stockfish report gives (+0.6 to +3.4); Weiss's
  constants had never been tuned before 2023, Stockfish's had (inference for the cause).

---

## 9. Against our engine

Our side is from `dev_notes/current/SEARCH-V2.md` (gen 7.15) and `EVAL-V2-CURRENT-CONFIG.md` §0 and §1a, and the headlines of `OPTIMIZATION_LOG.md`.
Where those pages do not say, the entry says "not found in the pages read", which is not the same as absent.

| # | Weiss | AlphaUX | status |
| --- | --- | --- | --- |
| 1 | Stored score replaces the node's evaluation when its bound points the right way; no depth test; raw static value kept beside it and required by the null-move gate (3.6) | SEARCH-V2 §2 "node-entry eval": static evaluation plus correction; the stored entry is used for cuts and for the singular test only. The last commit message names the design as the next search idea (branch `tt-eval`) | we do not have it |
| 2 | Correction history: 11 entries (pawn, minor, major, two non-pawn keys, six continuation entries), applied at every node incl. the quiescence stand-pat; table stores the uncorrected value | SEARCH-V2 §2: pawn, white non-pawn, black non-pawn tables, at reverse futility only (`CORR2_QS 0`), learning from quiet cutoffs, fail-lows and the pruned-move bound (gen 7.12; leave-one-out −13.2) | we have it in another form (3 keys, no continuation keys, not at stand-pat) |
| 3 | Static evaluation at every node from the first release; stored in the table only from 2023 (+5.9 / +4.3); no lazy evaluation | SEARCH-V2 §2 `SV2_NODE_EVAL_ALL 1` (gen 7.12), with lazy evaluation at three sites (§4, gen 7.1) and an eval cache (EVAL §1a gen 6) | we have it, with a lazy path Weiss never had |
| 4 | Singular: +1, +2 in non-PV nodes, multi-cut, −1 when not singular and (stored score ≥ beta or cut node); depth > 4; margin `depth·(2 − pv)` | SEARCH-V2 §2 "singular", gen 7.14: +1, multi-cut from ply 3, negative extension of 2; exclusion search isolated from null move, IIR, ProbCut, history, reverse futility | we have it in another form (no double extension; Weiss does not isolate the exclusion search beyond skipping node-level pruning) |
| 5 | Continuation history at 1, 2 and 4 plies (+44.7 / +34.0, +14.3 / +4.1, +6.1 / +14.5), split by capture and by in-check; pawn-structure history | SEARCH-V2 §5 S3: `CONT_FORM` built, off, parked by #351 (+7.3, 95% −4.2 … +18.8, 2,000 games); §4: butterfly, killers, counter-move, move frequency | we tried it (unresolved, parked) |
| 6 | Penalty for tried quiets on a cutoff (+37.5), decay on every write (+11.1 / +10.4), bonus linear in depth with a cap (+23.2 / +14.7), no bonus at depth ≤ 2 | SEARCH-V2 §4 history hygiene `HIST_H1 7` (gen 7.13, +42.6): gravity on every write, credit only when the bound improved, capped linear bonus, aging per search; §3 says history pruning is "inert until the malus" | we have it in another form; whether a penalty for tried quiets is on is not stated on the page (§3 calls history pruning "inert until the malus") |
| 7 | Staged picker: table move, captures by victim value + capture history with SEE, one killer, quiets by summed history with a lazy sort, losing captures last | SEARCH-V2 §4: move-list cache with promote-to-front, captures by own exchange value, threat-aware quiet ordering; the staged picker "designed, not built" | we have it in another form |
| 8 | History pruning (+9.1 / +10.5), SEE pruning of quiets and captures at `lmrDepth < 7` with −73·depth | SEARCH-V2 §3: history pruning built, off (parked, #357 +5.5, 95% −2.5 … +13.5); SEE pruning of quiets off; of captures on (gen 7.15) with a slope of 0.7 pawn per ply | captures: we have it; quiets and history: we tried it (parked) |
| 9 | Internal iterative reduction (PV depth ≥ 3, cut nodes depth ≥ 8), ProbCut (beta + 200, quiescence first), null move with an evaluation gate | SEARCH-V2 §2: `ENABLE_IIR` off, `ENABLE_PROBCUT` off, `ENABLE_NULL_EVAL_GATE` off; null move on with ply gates | built, off |
| 10 | Razoring removed 2021 ("no value"); no futility of single quiets by static margin | SEARCH-V2 §2 interior razoring built, parked (#343); §3 child futility on at depth 2 to 4 | razoring: we tried it (parked); child futility: we have it, Weiss does not |
| 11 | No pruning or reductions until 1/32 of the planned time is used | SEARCH-V2 §1: the root has a pre-search and root razoring of its own; nothing switches interior pruning off early | we do not have it |
| 12 | King safety: zone attacks and possible checks per piece × count modifier, middlegame only, constants tuned by games with the search; line-of-sight table for the king; shelter count added 2023 (+3.5 / +2.5); no storm | `KING_SAFETY_MODEL.md` §V (not read for this report); EVAL §1a names KS-B, KFL, KPROT tables fitted in the gen 7 retune and the attacking-layer heat map in `NN Engine/CLAUDE.md` | we have it in another form (not compared term by term) |
| 13 | Scale rules on the endgame half: opposite bishops 64 / 96, `128 − (8 − pawns)²`, −20 for one-wing pawns, 50-move fade; eleven trivial-draw signatures | EVAL §0 and §1a: winnability cells (`POT_V2_WIN_PAWNEND`, `_ONEMINOR`, `_LONEMINOR`), caps after confidence cells, `MOPUP_V2`; `FIX_TT_R50` parked (OPTIMIZATION_LOG 11-04) | we have it in another form; the pawn-count curve, the one-wing rule and the 50-move fade: not found in the pages read |
| 14 | Evaluation tuner: game results, 7 to 42 million positions from other engines' data, all 554 terms at once, Adam on traces; twelve retunes after groups of terms | EVAL §1a gen 7: one hybrid fit of every v2 table and the piece values on 1.19M rows with stress slices (+16.0); `NN Engine/CLAUDE.md`: low-depth regret method, corpus fit anti-correlated with Elo | we have it in another form (smaller data, different target) |
| 15 | Search constants by SPSA in OpenBench, nine rounds 2023-10 to 2025-01, about 25 values incl. king safety, history divisors and tempo, tuned at the long control | SEARCH-V2 §5 and §6: block tunes (gen 7.11 from block 1B; block 2; the last commit says block 3 found no lever agreeing between two runs of 12,800 games) | we have it in another form (blocks of about five levers) |

---

## 10. What I could not settle, and what I did not read

**Not settled**
- **Rating-list strength at any release.** No commit states one. The release messages give self-play gains only (section 2). From memory, not
  from the material: Weiss 2.0 sits a little above 3100 on CCRL 40/15. Unverified; do not build on it.
- **Why the first singular attempt failed** and when it was made. Only the author's one-line guess exists (`e668878`).
- **What the 2020 Python tuner did** (games or positions, which data). The engine side is the UCI options and an `eval` command; the tool is
  not in this repository. The gains are stated; the method is not.
- **The unit of "80k / 38k / 5k / 25k" in the SPSA messages** (tuning games or iterations) and the SPSA settings (step sizes, which values in
  which round beyond the diff of `17fe2e5`).
- **Whether king-safety constants were ever tried in the gradient tuner.** The tuner records the danger term but does not fit it in any release
  read; no message says why.
- **Which standard parts were tried and failed** (outposts, space, trapped pieces, storm, check generation in quiescence, verified null move,
  futility of single quiets). The log has almost no failed attempts; two messages prove they existed.
- **How much of the stored-score gain is the null-move gate and how much reverse futility or improving.** One commit, one number.
- **Whether the +170 of the v0.10 tuning series is real size.** Nineteen stopped tests summed; the release match (+250.7 for everything in v0.10,
  with time management at +28 to +57 and quiescence futility at +6 to +34 in the same release) is the only fixed-length check.
- **The exact depth limits of the 2023 singular steps** (only the last value, depth > 4, was read from code).
- **Whether the material-draw rules were compiled in between 2019-09 and 2021-05.**

**Not read**
- Code of v0.8, v0.9, v0.10, v1.1; of v0.7, v1.2 and v1.3 only the parts quoted. `psqt.c`, `transposition.c`, `time.c` and `movepicker.c` were
  read at the last commit only (`movepicker.c`, `time.c`) or not at all (`psqt.c`, `transposition.c` at any release): the table rows in 3.10 rest
  on commit messages.
- `tuner.c` beyond its data loading, labels and gradient step (v2.0); the tuner headers of every release were read.
- Diffs: only `8591001`, `17fe2e5`, `1401211`, `a7d7783` were opened with `git show`; every other commit is quoted from its message and checked,
  where a form is given, against the release code named beside it.
- OpenBench test pages (the links in the log); the Weiss issue tracker and pull-request discussions; rating lists.
- Of our own documents: `SEARCH-V2.md` in full, `EVAL-V2-CURRENT-CONFIG.md` §0 and §1a, the headings of `OPTIMIZATION_LOG.md`. Not read:
  `KING_SAFETY_MODEL.md`, `PAWN_MODEL.md`, `TIME-MANAGER.md`, the parked registers, and the `../../reference/` files the brief lists as already
  known (so this report may repeat points made there about Weiss).
- Of the other reports in this folder: section 1 of `ETHEREAL-HISTORY.md` and of `STOCKFISH-SEARCH-HISTORY.md` only, after sections 1 to 8 were
  written. `STOCKFISH-EVAL-HISTORY.md`, `TEXEL-HISTORY.md`, `SYNTHESIS-BRIEF.md` and `WEAK-SPOT-POSITIONS.md` were not opened.
