# How Ethereal grew: evaluation and search, 2015 to 2024

Reader's report for the brief in `README.md` (this folder), written 2026-12-30. Engine: Ethereal (Andrew Grant; later with
Laldon / Jeffrey An's Laser as a source of ideas, and Alayan as a second eval author from late 2019).

**Sources.** `E:\chess_data\engines\histories\ethereal\logs\*.txt` (every commit message, read in full; the first 220 commits of
2015 only skimmed, see section 10) and `src\<release>\src\` (code read for V7.53, V8.37, V9.00, V10.55, V11.50, V12.50, v12.75,
v13.00, v14.00; which functions is stated at each claim). A claim carries a commit hash, or release + file + function. "(inference)"
marks my own reading. Gains are quoted as the commit gives them.

**How to read the numbers.** Ethereal's version number goes up by 0.01 per commit, so a release is a commit count, not a
milestone (V11.25, V11.50, ... are 25 commits each). Three test formats appear in the log:
- 2016: gauntlets against other engines, "~N Elo", small samples.
- 2017-01 to 2017-10: own framework, `Delta = x +- y`, then gauntlet tables that give an absolute Elo for test and base.
- 2017-11 on: SPRT. I write `STC [0,5] 4925 g` for "passed bounds [0, 5] at short time control after 4925 games". From
  2018-06 (OpenBench) the commit also prints a point estimate; I write `+4.3 ±4.0 STC / +5.1 ±4.4 LTC`. STC is 5+0.05 to
  12+0.12 s, LTC is 20+0.2 until mid 2018 and 60+0.6 after. **Every point estimate of a passed SPRT is inflated** (the test
  stops when it is ahead), and failed tests are almost never in the log.

---

## 1. The short version

1. **The 2850 zone was reached with a small evaluation and a fresh tuner, not with many terms.** On the author's own gauntlet
   scale the engine went 2683 (V8.16, 2017-07) → 2838 / 2849 (2017-10-24, commit 5503c90). At that point the evaluation
   was material, piece-square tables, four pawn terms, outposts, mobility tables, bishop pair, rook file / 7th rank, a
   passed-pawn table and a copied Stockfish king-safety table (V8.37 `evaluate.c`). The last +65 of that climb were two
   tuner commits (508d9c5, 5503c90): gradient descent on 2M positions over 338 terms.
2. **From there to the 3300 zone took ten months (2017-11 to 2018-09, V8.37 → V11.00; the 3300 is from my memory of the rating lists, the log has no rating after 2017-10) and about 260 commits, nearly all
   SPRT-passed, and most of the gain was search.** In the two releases where the log gives point estimates for every commit
   (V10.55, V11.00), my tally of the quoted LTC estimates is: search 117 + 64, new eval terms 16 + 18, tuning runs 11 + 30
   (inflated sums; the split is what matters). The biggest single search items: counter-move history +23.7 / +34.5
   (23b841e), singular extensions (three stacked patches, aa36bc0), skip-all-quiets after LMP "STC +30" (0c919b9), SEE and
   SEE pruning (f3fadea, eed0294), the LMR rewrite (0d5fe31).
3. **The tuner was run on everything at once, many times, and almost every change of tuner method or data passed a test of
   its own.** 2M positions / 338 terms (2017-10) → 7.4M / 484 (2018-02) → 7.5M / 588 with mini-batches (2019-01, 005944c)
   → 10M to 42M self-play positions / 904 terms with AdaGrad (2020-08, 6771685 ... 959edfb). The largest tuning gains came
   from **new data**, not new maths: +10.5 ±5.4 / +12.8 ±5.3 for the first self-play dataset (6771685), +6.6 / +7.3 for
   doubling it (d400771).
4. **King safety resisted the tuner for three years.** It was a copied table (2016-09), then a 6th-degree polynomial
   (da9a627, passed only [-5, 0]), then a quadratic `count² / 720` with hand-set weights (bd96fb9, 2018-05), hand-tuned
   twice (d52a13a, c832b97). Only in 2020-08 (fecb9d8) did a tuner with the true gradient of the quadratic tune it, and that
   commit **removed two standard parts** to make it stable: the friendly-pawns term and "weight × number of attackers".
5. **Drawish-ending knowledge came late, in small pieces each tested alone, and mostly from a second contributor (Alayan):** opposite bishops scale 2018-07 (b4b24f4,
   STC failed, LTC +2.5 ±2.0), "complexity" (a Stockfish-initiative port, +6.7 / +12.0, 05c2457, 2019-10), lone minor = draw
   (725308a, +2.5 / +1.7), lone queen vs pieces (3ef5891), fewer pawns for the stronger side scales down (d62b000, 2021-04).
   All but the opposite-bishop case came after V11.25 (2019-01), i.e. after the steep part of the climb. The three mildest of the six opposite-bishop cases first written (factors 118, 108, 120 of 128) were removed within seven weeks.
6. **What was taken out was mostly small eval terms and search conditions, by non-regression test; almost nothing big was
   ever removed.** The exceptions are instructive: razoring (in 2016, out 2016-08, back 2017-07, cut to depth 1 2018-07, out
   2020-01), IID (out 2019-01 in favour of more singular tests), history extensions (halved 2020-04 for −2.3 ±3.1 to stop a
   depth explosion, gone 2021-06 once the network was in), the eval cache (in 2020-09, out 2022-06).
7. **Several things passed only on a later attempt after something else changed**: minors scored by pawn mobility (many
   failed forms, passed once "rammed pawns" was the factor, 1116f1e), "improving" (first gain only in
   2018-03), LMR-depth futility ("tried long before, not successful", passed after in-check evaluation was dropped, 433d9bc),
   ProbCut's preliminary search (in, replaced by SEE, back, back again as qsearch).
8. **Eval accuracy and search margins were retuned against each other at least twice**: "tune down the search margins
   following the trend of evaluation tuning" (c495be4, +4.7 / +2.5) right after the 2020-08 eval tunes; beta-pruning margin
   85 → 75 two weeks after the network arrived (f6496c3).
9. **The move to a network was staged over nine months**: a 224×32×1 pawn-king net added to the hand-written eval
   (513a93c, 2020-09, +25.8 ±10.4 / +23.4 ±8.7), a rook-endgame net (3112e84), then full HalfKP NNUE (b9b8463, 2021-05,
   +121.5 ±5.4 STC) used only when material was near balance, and the hand-written eval switched off only in 2022-01
   (5e25d42, +11.1 / +8.5). The first re-tunes after NNUE were: output scale ×1.1 (e3976a8), beta margin, history extension
   removed, in-check evaluation dropped.
10. **Each search part was measured by removing it** (e755a81, 2020-01, at V12.0x, by the contributor Alayan): LMR −249, quiet
    move pruning as a whole −175, null move −93, late move pruning −77, extensions −60, SEE pruning −42, beta pruning −32,
    ProbCut −9, counter-move pruning −8, futility −3, follow-up pruning −1.6. Razoring was removed the day before for ±0.
11. **Unusual for its class**: the tuner tuned against the engine's own search output for two years (depth-1 search, then
    depth-n, then "50% static + 50% depth 10") before returning to plain static evaluation; passed-pawn king distances and
    shelter are full tables by file and rank, not formulas; a small network was bolted onto a hand-written eval before any
    NNUE.
12. **A warning that fits us**: correctness fixes cost Elo more than once and the author shipped them anyway (zobrist fix
    1be979c, −0.7 ±4.8 after 19,850 games; history-extension fix e78fe5e, −2.3 ±3.1), and in 2016 a rook-file fix exposed
    values that had only worked because the term was dead (4f3a807).

---

## 2. Timeline

Dates are the last commit in the release's log. "Own Elo" is the author's gauntlet figure where the log prints one; after
2017-10 the log has no absolute rating. I did not check a rating list (not in the material).

| release (date) | added | removed | biggest measured items | rating in the log |
|---|---|---|---|---|
| pre-V7 (2015-03 → 2016-04) | Java GUI + C engine, three rewrites (mailbox, 0x88-style, bitboards 2016-01); alpha-beta, TT, qsearch, killers, PVS, LMR, null move, IID, razoring, futility; PSQT copied from Stockfish 7, then Crafty, then Toga | verification search (5f2c76e), capture extensions (b9f37c7), random move among equals (d4fc30d) | no number; "1.5/2 vs TSCP 1.81 (1703)" (97b14c3) | ~1700 by that one match |
| V7.53 (2016-06-19) | pawn hash (+16% speed, 1d1276a), UCI + time allocation, aspiration window, static null move (reverse futility), null-move R formula | LMR conditions churned 10+ times in 2016-04/05 | aspiration "+30" (668844f); static null "~17 after 12,000 games", retuned "~7" (e7ffefc); null R "~10 after ~2000" (7b58b38) | — |
| V7.58 / 7.60 (2016-06-26) | futility to depth 8, history-gated LMR, in-loop delta pruning; TT cutoff bug fixes; cache-bloat and eval bug fixes | null-R formula removed again (3d1a331) | "~37" (d57817b), "~30" (19435fb), **"Added 175 ELO ... Estimated Elo = 2450"** (41ff44f) | 2450 (estimate) |
| V7.74 (2016-08-23) | passed-pawn values by phase, rook on 7th, mobility for B/R (popcount of attack tables) | — | "~30" each (cc56496 corrected by a26b953; 405fb2b) | — |
| V7.78 (2016-09-04) | eval rewrite: mobility area and king-safety table **taken from Stockfish**, knight mobility, outposts as [phase][defended] | razoring disabled ("zero impact over 4k games", 9ac301e); outpost tables | +22 / +24 / +42 at 1 s / 5 s / 10 s (fb346d6) | — |
| V8.00 (2017-01-08) | queen mobility, LMR in PV nodes, pawns count as king attackers, passed pawns scaled by can-advance / safe-advance | — | +13.4 ±10.2 (534776a), +11.8 ±9.2 (0112aa4), +16.1 ±11.2 (198c378), +5.8 ±5.7 (b676adc); zobrist fix −0.7 ±4.8 (1be979c) | — |
| V8.16 (2017-06-03) | fifty-move rule, history as [colour][from][to], **staged move picker** | eval-in-TT / TT-in-qsearch patch reverted wholesale (a223c23 → 3e38191) | picker +33.7 ±17.3 STC, +57 ±34 LTC self-play (5244912); fifty-move +5.3 ±5.8 | 2683 STC / 2644 LTC (base in b7f142a) |
| V8.19 (2017-07-03) | LMR overhaul (history in R, tactical TT move) | — | 2700 → 2721 STC, 2657 → 2705 LTC (1ea2529) | ~2705-2720 |
| V8.28 (2017-09-13) | quiet-only history, late move pruning, razoring back (Stockfish form), root search merged into search | history component of LMP | LMP +8 / +11; razoring 2738 → 2771 STC; root merge 2737 → 2774 LTC (f6ae07c) | 2774 LTC / 2787 STC |
| V8.37 (2017-11-10) | **first tuner** (PSQT + passed pawns, then every term but castling and safety), lower futility margins | — | 2772 → 2795 LTC (508d9c5); 2797 → 2838 LTC, 2811 → 2849 STC (5503c90); futility +9 / +8 (519cfbe) | **2838 LTC / 2849 STC** |
| V8.60 (2017-12-10) | SPRT from here; time by PV change / score drop, depth-scaled LMR, dynamic null R, backward pawns, queen-attacked penalty, Stockfish mobility area, tuner on depth-1 search, **Lazy SMP** | castling evaluation (0399f07, passed [0,5]) | all "passed [0,5]"; fastest: backward pawns 2500 / 1575 g, mobility area 2100 / 1850 g | — |
| V9.00 (2018-02-15) | ProbCut, weak-capture pruning, king defenders, **king shelter table**, minors attacked by pawns, butterfly history in Stockfish form, time manager rewrite, whole-eval tune on 7.4M positions | cap on null R | shelter: passed with and without a retune of the rest, and "with vs without retune" passed [-2,2] in 3425 / 1675 g (9e7cc59) | — |
| V9.30 (2018-03-19) | three more tunes (1.5M, depth 9, 725k quiet at depth 10), king safety as a polynomial, queen counts double, no king safety in the endgame, TT probe before qsearch | BishopWings (ba7ba70), score-stability time factor | ProbCut margin 200+ → ~140 (1f85742); tuner label bug: 5-10% of lost games read as draws (f3cd1fe) | — |
| V9.65 (2018-04-29) | **singular extensions**, improving flag, skip quiets after LMP, MG/EG packed in one int, threats function + weak pawns, minors by rammed pawns, Syzygy | — | singular: "+6.23", "+3.46", "+12.68" for the three stages (aa36bc0); skip quiets "STC +30, LTC/VLTC trending +18" (0c919b9) | — |
| V10.00 (2018-05-30) | **SEE** and SEE pruning in qsearch, main search, ProbCut; static eval in TT; overloaded pieces; **king-safety rewrite** (quadratic, safe checks, weak squares) | weak-capture pruning (replaced by SEE), threats on rooks, queen threat from minor, the polynomial, bestWasQuiet LMR condition | KS rewrite passed [0,5] at STC, LTC and 60+0.6 (bd96fb9); SEE prune STC 2750 g / LTC 3250 g (eed0294) | — |
| V10.55 (2018-07-15) | LMR rewritten from zero (log formula), counter moves, **counter-move history**, bad captures after quiets, OCB scale factor, pawn-push threats | KnightRammedPawns, SEE margin by improving, estimated-usage time rule, dynamic aspiration | CMH +23.7 ±10.0 / +34.5 ±11.5 (23b841e); razor depth 1 only +9.2 / +9.6 (09245e0); time rule removal +11.9 / +6.5 (083c728) | — |
| V11.00 (2018-09-06) | follow-up history (+ pruning), ProbCut in check, passed-pawn king distance, safe promotion path, king storm, pondering, NUMA | SCALE_OCB_TWO_KNIGHTS, OCB + 2 rooks, SCALE_OCB_GENERAL, separate pawn-king zobrist | follow-up +7.0 / +8.9 (4d20c35); king storm +5.7 / +8.9 (e744121); passer king distance +6.1 / +7.2 (214ec81); tunes +6.9 / +2.4, +4.7 / +6.6 (10508b0, 5566e49) | — |
| V11.25 (2019-01-20) | candidate passers, history extensions, safe-check counts, **tuner back to static eval with mini-batches**, TT cutoffs in qsearch | IID (51a7e04) | history extension +9.1 / +6.2 (8eb2815); candidate passers +5.0 / +6.7 (8fded6e); new tuner +5.9 / +2.8 (005944c) | — |
| V11.50 (2019-06-28) | killers reset per node, limit on singular quiets, FRC, eval shortcut after a null move | ProbCut verification search (SEE instead), qsearch futility | singular quiet limit +10.8 / +6.5 (464fa33); null-move eval shortcut +6.2 / +7.3 (d6a2ca3) | — |
| V11.75 (2019-11-10) | queen x-ray mobility fix, tuner 50% static + 50% depth-10 score, **complexity**, king-pawn file proximity, unstackable pawns, lone-minor draw scale, MultiPV | passed-pawn part of complexity (a82851e) | complexity +6.7 / +12.0 (05c2457) and its tune +10.0 / +11.7 (b7e2956); queen x-ray +10.8 / +7.8 (4c3f296) | — |
| V12.00 (2020-02-29) | closedness (knights / rooks), multi-cut, stacked passers, mobility restriction, long diagonal, knight far from kings, centre control, contempt, lone-queen scale, large-pawn-advantage scale, shallower fail-high re-search | **razoring** (6985032) | fail-high re-search +10.6 / +4.8 (710f64e); per-step ablation table (e755a81) | — |
| V12.25 (2020-06-14) | always test singularity, re-tune of the whole eval on a re-labelled book, history updates off at depth 1-3 when the first quiet cuts | history extensions outside the PV (−2.3 ±3.1, e78fe5e), depth skipping in SMP, contempt default 0 | eval re-tune +3.3 / +4.8 (33f276e); history series +5.2 ±2.2 LTC cumulative over 23,563 g (aef4e6c) | — |
| V12.50 (2020-09-08) | search margins tuned by a tool (skopt), queen relative pin, **new self-play dataset + AdaGrad tuner, king safety tuned for the first time**, eval cache, asymmetric PSQT | root LMR by fail-high / fail-low state (in at 993abdc, out two days later, 93a3bb1), KSFriendlyPawns, attackers-count multiplier | dataset +10.5 / +12.8 (6771685); asymmetric PSQT +11.8 / +6.4 (d42329f); eval cache +11.9 / +4.0 (16b9796) | — |
| v12.75 (2020-10-09) | stacked / isolated by file, capture history (+ LMR of bad captures), **pawn-king network**, safety shelter / storm arrays, rook-endgame network | incremental update of the small net ("we can fully compute faster", 7184d49) | PK net +25.8 ±10.4 / +23.4 ±8.7 (513a93c) | — |
| v13.00 (2021-06-03) | alpha pruning, LMP counts all moves, fewer-pawns scale, **HalfKP NNUE** (private trainer), output ×1.1 | history extensions (all), phase calculation simplified | NNUE +121.5 ±5.4 STC, +97.0 ±3.5 FRC (b9b8463) | — |
| v14.00 (2023-02-01) | TT store in qsearch, no eval in check, LMR-depth futility, 17 network updates, HCE off almost always, double extensions, singular as an excluded-move search, threat-indexed histories, node-count time manager | contempt options, eval cache, legacy endgame nets, singular move picker | net [FAE87EF0] +35.6 ±2.3 LTC (ed9173d); regression 13.00 → mid-13.x +57.5 ±1.8 (962c75e); 13.50 → 13.75 +46.7 ±1.6 (c07787a) | — |
| after v14.00 (→ 2024-06) | 2×768 → 8 → 32 → 1 net, Finny tables, IIR on cut nodes and PV nodes, negative singular extension, SPSA on the search, 100% WDL training | — | 100% WDL fine-tune +42.7 ±11.5 STC / +35.6 ±8.1 LTC (8ab733e) | — |

---

## 3. What came in, by subsystem

### 3.1 Material, piece-square tables, phase
- **First version:** PSQT in make/unmake from 2016-01 (e33b005), values copied in turn from Stockfish 7 (2ee39d3), Crafty
  (b9ba181), "my own" (2f972cb) and Toga within hours (44c39d8), all without a test. Material doubled, halved and "normalized"
  by hand several times in 2016-05 (a658282, db5a7d9, 5dd4ca4 "not going to change material value anymore").
- **Phase:** the Fruit formula 24 − 4Q − 2R − 1(N+B), fixed from V7.53 `evaluateBoard` to v12.75 `evaluateBoard` unchanged.
  Never tuned in the log.
- **Tuned:** PSQT + passed pawns were the only part of the first tune that "was any good" (508d9c5). Averages forced to zero
  and all eval values scaled up 2018-03 (50028ba; passed STC and LTC, failed 60+0.6 at −0.57 LLR).
- **Asymmetric PSQT** (64 squares instead of 32 mirrored): d42329f, 2020-09, +11.8 ±6.5 / +6.4 ±4.0, only after the
  dataset had grown to 20M positions (inference on the "only after"; the log gives no earlier attempt).
- **Last hand-written form (v12.75 `evaluate.c`):** piece values + six 64-entry tables, S(mg, eg) packed in one int (85f5210,
  "3.6% speedup").

### 3.2 Pawn structure
- V7.53 `evaluatePawns`: passed by rank, isolated, stacked, connected (by square). That function adds the endgame sum to the
  middlegame (`*mid += eg`), a bug presumably among "Fixed an issue with evaluatePawns()" in 41ff44f (inference).
- Backward pawns: eaf9f67 (2017-11), passed [0,5] in 2500 / 1575 g, one of the fastest passes in the log. Then: no connected
  bonus for backward pawns (84009a5), isolated never backward (923864a, +4.0 / +2.5), backward by rank (7afbeb6, +3.8 / +2.3),
  isolated only when no pawn capture is available (7c9cf64, +10.7 / +4.0), stacked split by "can be unstacked" (320b7e9),
  stacked and isolated by file (c2d2d03, +6.6 / +5.6).
- Candidate passers: 8fded6e + 6871906 (2018-09), +5.0 / +6.7 and +2.5 / +4.2.
- Pawn-king hash: king added to the pawn key so shelter can be cached (97af7ea).
- Last form: `PawnCandidatePasser[2][8]`, `PawnIsolated[8]`, `PawnStacked[2][8]`, `PawnBackwards[2][8]`, `PawnConnected32[32]`,
  plus the 224-input network's output added to the same cached value (v12.75 `evaluateBoard`, `computePKNetwork`).

### 3.3 Passed pawns
- 2016: by rank. 2017-01: scaled by can-advance / safe-to-advance (198c378, +16.1 ±11.2), then a table
  `[canAdvance][safeAdvance][rank]` (b676adc, +5.8 ±5.7). **That table is still the core in v12.75** (`PassedPawn[2][2][RANK_NB]`).
- Added: distance to both kings (214ec81, +6.1 / +7.2), by rank (01d1f6f) and re-tuned (98ee8a9, +1.7 ±1.2 over 139,130 g),
  uncontested promotion path (59a437e, +4.3 / +4.5; redefined to "empty path" a6b0048), stacked passers (29afad9 → f8585f1
  → e15f833: three forms in seven weeks, the last one simply stops scoring the rear passer).
- The tuner needed an option for this term: resolving positions with qsearch removes 7th-rank passers that can promote, so
  "quiet resolution" was made switchable (214ec81).

### 3.4 Mobility, outposts, piece terms
- Mobility as popcount of attack tables, B/R (405fb2b, "~30", 2016-07); knights and the Stockfish mobility area (fb346d6);
  queen (534776a); the newer Stockfish area (5dee986, passed in 2100 / 1850 g); queens stop x-raying through own rooks /
  bishops (4c3f296, +10.8 / +7.8, 2019-07, a correctness-style fix that paid well).
- Outposts: per-square tables (2016-05, hand-set, "a knight outpost could be worth 36 centipawns, which is absurd", 54c6f3f)
  → `[phase][defended]` (fb346d6) → hand-tuned (d52a13a, +4.2 / +2.6) → half bonus on the A/H files (9050afb).
- Minors and pawns: bishops by rammed pawns (1116f1e), minors behind pawns (8d3c09e, STC failed at +1.4 ±1.2 over 145,930 g,
  LTC passed +2.8 ±2.3), long diagonal (df2d953), knight far from both kings (93ac6d3, +8.0 / +4.6).
- Closedness (207e43e, 2019-11, +2.1 ±1.4 over 100,060 g STC / +5.0 LTC): one index 0-8 from pawn count, rammed pawns and
  open files; a table for knights and one for rooks (v12.75 `evaluateClosedness`).
- Space: mobility restriction (22c3880, "idea from Stockfish"), centre control with a piece-count threshold (a8b230c; "tests
  without this method failed").

### 3.5 Threats
- Began as single penalties: queen attacked (437bff9), pawn attacked by queen (d1a0796), minors attacked by pawns (eb898f3).
- Own function 2018-04 (7ec4325) with weak pawns. The commit states the trick: tune threats on a depth-0 search **without**
  resolving the position to quiet, "as that defeats the purpose of most of the threat terms". A "special depth 5 tuning for
  threats" later gained +5.2 / +5.8 (14af9c5).
- Grew by one case at a time: overloaded pieces (ac16267), pawn-push threat (806c7df, committed with a known bug), rooks
  attacked by lesser (b3581ba), undefended definition widened (ee4d008, c4b89ad), minor on minor (353337f, +10.8 / +5.4),
  hanging to a king (34779eb), queen relative pin (75ee93e, where "the tuner suggested only very mild values (−1, −2)" and
  hand-guessed larger ones passed).
- Last form: ten `Threat*` constants (v12.75 `evaluate.c`).

### 3.6 King safety (see also section 5)
| step | commit | what | result |
|---|---|---|---|
| castled / can castle flags | 2016-05 (940b23c) | hand values | none; removed 2017-11 (0399f07, passed [0,5]: removing it **gained**) |
| attack table | fb346d6, 2016-09 | Stockfish's 100-entry table, attacker weights, king area | part of +22 / +24 / +42 |
| pawns as attackers, open at 2 | 0112aa4 | | +11.8 ±9.2 |
| no rook scale-down, more for no queen | caf052a | | passed [0,5] |
| defenders in king area | 906f38b | pawns / minors count table | passed |
| shelter | 9e7cc59, 2018-01 | `[kingFile?][file][distance]`, tunable | passed; fixed for "king ahead of its pawns" after a TCEC game (68b4918, LTC LLR 10.03 over 21,350 g) |
| queen = 2 attackers, pawn scalar down, none in EG | a1b76f5 | | passed |
| polynomial | da9a627 | to extend the table past 64 | passed only [-5, 0] |
| pawns no longer trigger it | 91a111c | | passed |
| **rewrite** | bd96fb9, 2018-05 | attackers × weight + attack count scaled by area size + weak squares + friendly pawns + no-queen; `count²/720` MG, `count/20` EG | passed at three time controls |
| safe checks | edf6e2c, 3b36f16 | per piece type; later counted per square (5c3787f, +2.9 / +8.7) | passed |
| storm | e744121, 427d72d | `[blocked][file][distance]` | +5.7 / +8.9, tune +3.5 / +5.6 |
| A/H-file king area | 42d8800 | | +8.0 / +2.2 |
| double-pawn-protected squares excluded | 7d3abca | "inspired by Vizvezdenec's patch for Stockfish" | +3.1 / +2.4 |
| **tuned at last** | fecb9d8, 2020-08 | AdaGrad, true gradient; friendly pawns and attackers-count multiplier removed | +3.9 ±2.9 / +3.4 ±2.4 |
| shelter / storm inside the quadratic | b169008 | `SafetyShelter[2][8]`, `SafetyStorm[2][8]` beside the additive tables | +6.4 / +5.3 |

Last form (v12.75 `evaluateKings`): active when attackers > 1 − (enemy queens); `safety = Σ piece weights + 45·scaled attack
count + 42·weak squares − 237·(no enemy queen) + 93 / 90 / 59 / 112 per safe queen / rook / bishop / knight check square +
shelter + storm − 74`; score `−mg·max(0,mg)/720` and `−max(0,eg)/20`. `SafetyNoEnemyQueens` is the largest single constant
in the evaluation.

### 3.7 Endgame scaling and conversion
- Draw recognition by material only (V7.53 `evaluateBoard`: K v K, lone minor, KNN). KBN v K was wrongly a draw until a user
  wrote in (4e57bbe). K+R+minor v K+R hand rule in 2016 (eb55520) after throwing two games.
- **Scale factor on the endgame half only**: `eval = (mg·(256−phase) + eg·phase·factor/128)/256` (V10.55 `evaluateBoard`,
  same in v12.75). Cases in order of arrival: opposite bishops alone 64, + one knight each 106, + one rook each 96 (b4b24f4
  and its removals 8db27ad, 874e509, b314d7a: of the six OCB cases first written, three were removed within seven weeks);
  lone minor + king vs pawns = 0 (725308a); lone queen vs several pieces 88 (3ef5891, +3.5 / +3.3); one piece each and 3+
  pawns up = 144 (e9f0095, scaling **up**); `min(128, 96 + 8 × strong side's pawns)` (d62b000).
- **Complexity** (v12.75 `evaluateComplexity`): `8·pawns + 82·(pawns on both flanks) + 76·(pawn ending) − 157`, endgame half
  only, cannot flip the sign. Ported from Stockfish's initiative (05c2457), tuned EG-only by a tuner modified for it
  (b7e2956), passed-pawn count removed again as a simplification (a82851e).
- King to nearest pawn by file (0f4a4e2, +8.3 / +7.6): "kings too far away from any pawns are weaker".
- Rook endings: a second small network on kings, pawns and rooks (3112e84, +5.5 STC, +3.4 LTC), trained on 1.5M to 3M games
  started from rook-ending positions taken out of Fishtest's archive.
- Tablebases: Syzygy via Fathom 2018-04 (855c9c4; "4083 − 3751 − 11870" on a hard disk), Pyrrhic 2020-08.

### 3.8 Search (only what the earlier brief does not have; the current forms are in `ethereal-search-brief-2026-07-14.md`)
- **Order of arrival.** 2016: PVS, null move, LMR, IID, razoring, futility d1, delta pruning, aspiration, static null move
  (V7.53 `alphaBetaSearch`). 2017: staged picker, LMP, Stockfish razoring, history-driven LMR. 2017-11/12: dynamic null R,
  LMR by depth, ProbCut, capture pruning. 2018: singular, improving, SEE, log-formula LMR, counter-move and follow-up
  history, pruning by those histories. 2019: IID out, history extensions, multi-cut. 2020: capture history, tool-tuned
  margins. 2021-22: alpha pruning, no eval in check, double extensions, threat-indexed history, cut-node IIR.
- **Margins over time** (`search.h` of each release): beta pruning per depth 85 (V10.55, V11.50, v12.75) → 75 (v14.00);
  futility 100 → 90 → 65 → 92 + 59·lmrDepth; ProbCut 150 (V9.00) → 100 → 80 → 100; razoring depth 4 with margins 450-580
  (V9.00) → depth 1, margin 350 / 325 → gone; SEE quiet −80 → −64 per depth. Depth limits (8 for futility / LMP / beta) did
  not move in four years.
- **History:** hit / total counters (2016, Fruit style) → `[colour][from][to]` (9944b65, passed [0,5] after 31,460 g) → quiet
  only, kept across moves, quartered before each search (613aca3) → Stockfish update rule (013ca36) → counter-move history
  (23b841e) → follow-up (4d20c35) → only moves actually played get updated (d45da97, +4.8 / +4.9) → no update at depth 1-3
  when the first quiet cut (dcb650d, 536fbd2, aef4e6c) → capture history (907e891, +2.8 / +2.3).
- **Time management** was a steady earner: 18e3db2 (LLR 5.89 in 4700 g), 9354a5a, 62b2275, 27b93e3, 083c728 (+11.9 / +6.5
  for *removing* a rule), 2b02a83, and the node-count rule from Koivisto (60f4d5c, +9.9 / +9.7, +20.9 at 40/10).
- **Size of the evaluation over time** (named term groups in `evaluate.c` / parameters in the tuner header): V8.37 about 17
  groups / 338 tuned; V10.55 38 groups / (V9.00: 484); V11.50 48 / 588; V12.50 66 / 904 (856 "normal", 44 safety, 4
  complexity; v12.75 `tuner.h`). So the parameter count less than tripled while the engine went from the 2850 zone to its
  last hand-written release.

---

## 4. Taken out, undone or simplified

| what | in | out | time in | stated reason | came back? |
|---|---|---|---|---|---|
| capture extension at the horizon | 243e4fb, 2015-06-12 | b9f37c7, next day | 1 day | "fails to pay off in most cases ... in favor of deeper searches via saved time" | check extension only |
| null-move verification search | 3051880, 2016-05-17 | 5f2c76e | 3 days | "appeared to actually worsen play ... Robert Hyatt had the same issue" | no |
| null-move R formula | 7b58b38 ("~10 after ~2000 games") | 3d1a331 | 3 days | none given | yes: dynamic R 59bb5c1 (2017-11, passed at three time controls), cap removed 039dea6, eval part capped 89ed7eb |
| razoring | a768ed0, 2016-04 | 9ac301e, 2016-08 | 4 months | "zero impact on ELO" over 4k games | yes, Stockfish's form caa85c8 (2017-07); cut to depth 1 with a larger margin for +9.2 / +9.6 (09245e0); removed for good 6985032 (2020-01, −0.9 ±1.8 STC, +0.5 LTC). A far-margin relative, "alpha pruning", passed in 2021 (70690cf, +6.4 / +2.8) |
| static eval in TT + TT probe in qsearch | a223c23, 2017-02 (+11.1 ±9.2, +14.6 ±11.6) | 3e38191 / d9fa1dc | 3 weeks | none in the log ("reverted EVERYTHING to an exact copy of 8.04") | yes, in pieces: a5aa462 (2018-03), 6e0a109 (2018-05), 25e56fe (2019-01), 8c473f7 (2021-06) |
| castling status / rights in the eval | 940b23c, 2016-05 | 0399f07, 2017-11 | 18 months | none; removing it passed [0,5] (+163 wins net in 6425 g) | no (shelter replaced the purpose two months later, inference) |
| BishopWings | 2016-04 | ba7ba70, 2018-03 | 2 years | "somewhat rare term"; passed [-1, 3] in 25,350 g. The tuner had already moved it from (−2, +14) in V8.37 to (−3, −5) in V9.00 `evaluate.c` | no |
| king-safety polynomial | da9a627, 2018-03-15 | bd96fb9, 2018-05-27 | 10 weeks | "remove once and for all the awful 6-degree KS Polynomial" | replaced by the quadratic |
| weak-capture pruning by attack maps | de2d07b, 2017-12 | 6e0a109, 2018-05 | 5 months | "useless since adding SEE()" | as SEE pruning |
| KnightRammedPawns | 1116f1e, 2018-03 | 717b41b, 2018-06 | 3 months | simplification, +1.8 ±3.0 / +1.3 ±2.5 on [-3,1] | closedness tables, 2019-11 (another form) |
| threats on rooks; queen threat from a minor | 7ec4325 | 33c35e2, 225e87a | 3-6 weeks | "really made no sense with QueenAttackedByOne" | rooks attacked by lesser pieces came back in two months (b3581ba, +3.2 / +4.7) |
| SEE margin by improving | ec380a0 | c70d174 | 5 weeks | "new definition of improving, no longer worth having" | history-adjusted SEE margin in 2024 (a7a7a8e) |
| "best was quiet" LMR condition | ca4fdcc, 2018-02 | afd11c3 | 3 months | "the awful bestWasQuiet condition (+4.67)" | no |
| dynamic aspiration window from the last two iterations | 90faf96, 54f6c8e (2017-11) | 73f3b78, 2018-07 | 8 months | not thread-safe; simplification passed at 8 threads | no; fixed base window, 14 then 10 cp (0ad3477) |
| time rules: score-stability factor, estimated-usage stop, time drop on a score jump | 2017-11 to 2018-01 | 27b93e3, 083c728, 9b29aaa | 2-6 months | removal **gained** at four time controls (27b93e3; 083c728 +11.9 / +6.5 / +6.8 / +5.7) | PV-stability rule stayed; node-count rule 2022 |
| three of six opposite-bishop scale cases | b4b24f4, 2018-07-10 | 8db27ad, 874e509, b314d7a | 1-7 weeks | simplifications on [-3,1] | no |
| IID | 2016-04 | 51a7e04, 2019-01 | 2.7 years | "remove IID and apply singular extensions more often": STC **failed** (+1.4 ±1.0 over 194,620 g), passed at 8 threads | as IIR on cut nodes (3071b40, 2023), on stale TT depth (0850fdd), in PV nodes (9243eae) |
| ProbCut's verification search | 744f902 (2017-12), e56eda0 | df97626, 2019-02 (SEE instead) | 14 months | simplification, +0.1 ±1.3 LTC | yes: f4439e5 (2020-05, +2.6 / +6.1), d01aa26 (qsearch first), 45851f3 dropped its eval conditions |
| passed-pawn count in complexity | 05c2457 | a82851e | 4 days | simplification | no |
| stacked-passer penalty | 29afad9, 2020-01 | e15f833, 2020-03 | 7 weeks | replaced: only the front passer gets the full passer evaluation (+7.4 / +2.3) | — |
| history extensions | 8eb2815, 2018-09 (+9.1 / +6.2) | PV-only e78fe5e (2020-04, −2.3 ±3.1 accepted); all ff9a165 (2021-06, −0.3 / −0.0) | 2.7 years | seldepth explosion in low-entropy endings, "may or may not have caused a blundered TB win during a TCEC event"; "NNUE appears to make this extension obsolete" | double extensions on singular moves, 2022 (363f100) |
| SMP depth skipping (from Laser) | 46fcdbc, 2018-09 | bd3d639, 2020-05 | 20 months | "returns to a pure form of Lazy SMP" | no |
| contempt (draw + complexity) | 828edf4, 2020-02 | default 0: 0ba5702 (2 months); options deleted dcc63a0 | — | none given | no |
| root LMR by fail-high / fail-low state | 993abdc (+3.0 / +3.1) | 93a3bb1 | 2 days | "testing has shown that removing part or all of the latest change gains elo" (+5.9 / +3.3 for removing all) | no |
| KSFriendlyPawns; attackers-count multiplier | bd96fb9 | fecb9d8, 2020-08 | 27 months | the term swung "from −30 to 30 and back" in tuning | not under that name in v12.75 `evaluate.c`; shelter / storm inside the safety sum (b169008) covers the role (inference) |
| incremental update of the pawn-king net | 513a93c | 7184d49 | 11 days | "we can fully compute faster", and no accumulated float error | — |
| evaluation cache | 16b9796, 2020-09 (+11.9 / +4.0) | df3fa74, 2022-06 | 21 months | storing into the TT in qsearch made its hit rate drop "by orders of magnitude" | — |
| the hand-written evaluation | — | 5e25d42, 2022-01 | — | NNUE alone +11.1 ±6.7 / +8.5 ±5.6; kept only beyond 2000 cp of material | — |

**Reversals that both passed** (the same knob moved back later): tempo up "drastically" (aaf4b07, 2017-11) and down "in all
game phases" (1e21f54, 2018-03), with whole-eval tunes in between; fail-hard returns for early pruning (8898641) and TT probes
(8d35b12), then fail-soft (a0d84b6, +2.6 / +5.1) and unbounded TT returns (88e93e2); no LMP for checking moves (caa85c8) and
then LMP for them too (aac8a69); more LMR for singular candidates (98cc658) and then not (e058efc); "no two nulls in a row for
one side" (46908a4, LTC +1.7 ±1.1 over 125,170 g) and its removal (90daf70). The log gives no explanation for any of these
beyond the test; "the surroundings changed" is my inference.

---

## 5. Worked only after something else

1. **Tuner first, then eval terms passed quickly.** Before 2017-10 eval additions were hand-valued and judged on 100-game
   matches; the clearest failure is 4f3a807 / 7e2699f (2016-05): fixing the dead rook-file term dropped the score against
   MicroMax from 64% to 55%, and the author set the fixed term to zero. After the tuner (8db2a36 → 508d9c5 → 5503c90) and
   SPRT, new terms passed in a few thousand games: backward pawns 2500 g, Stockfish mobility area 2100 g, shelter, threats.
   The same author, same ideas, different instrument.
2. **A new term plus a retune of everything else beat the new term alone, measurably.** 9e7cc59 (king shelter) ran five
   tests: shelter alone passed; shelter with all other parameters retuned passed; and "with vs without" the retune passed
   [-2, 2] in 3425 g (W 976, L 833) and 1675 g (W 411, L 301). This is the only place in the log where the retune's own
   contribution to a new term was isolated.
3. **King-safety terms waited for per-piece attack maps and "attacked twice".** Weak squares (e707ace, passed in 1625 /
   2350 g) and safe checks (edf6e2c) need `attackedBy[piece]` and `attackedBy2`; those arrived with the threats function
   (7ec4325) and SEE work in 2018-04/05 (inference from the order of commits; I did not diff them). The polynomial (da9a627) was itself only a step "so that we can add additional
   evaluation terms". Order in the log: threats maps → missing pawns under threat (d35eed1) → weak squares → rewrite → safe
   checks, all within eleven weeks.
4. **King safety was tunable only after the tuner knew its real gradient and had the big dataset** (fecb9d8, 2020-08; the
   three earlier "tune everything" commits left safety out, e.g. 5503c90 "all evaluation features except Castling / Safety").
   Complexity had the same problem a year earlier and was tuned with a hack (MG updates skipped, b7e2956), then properly.
5. **Threat terms were tunable only on positions that are not quiet** (7ec4325: "the trick ... was to use a depth 0 search
   as the eval, and then to not resolve positions to a quiet evaluation, as that defeats the purpose of most of the threat
   terms"). Passed pawns had the mirror problem (214ec81).
6. **SEE opened a family.** f3fadea (SEE in qsearch) → eed0294 (SEE pruning of captures and quiets in the main search) →
   ec380a0 → da443c8 (ProbCut) → 3cba6d0 (bad captures after quiets, +10.0 / +3.0) → bd8e0fd (SEE on normal piece values,
   +9.9 / +4.7) → 00a3a57 (qsearch picker). The earlier attack-map capture pruning had needed seven commits of patching
   (de2d07b ... 5445f94, "by far the worst piece of code in Ethereal") and vanished once SEE existed.
7. **Staged picker → skip quiets → history tables → pruning by them.** Picker 5244912; LMP 85bbcd3; "after LMP skip all
   remaining quiets" 0c919b9 (also stops skipped moves from getting a history penalty); counter moves ca70581 (+4.3 / +5.1)
   and ten days later counter-move history with pruning (+23.7 / +34.5); follow-up history and its pruning; extension by both
   (8eb2815). Each later step uses the table the earlier one built.
8. **"Improving" needed an evaluation at every node, and then fed four other parts.** 1706ef6 (2018-03): "first time
   getting this idea of improving through nodes to gain elo ... strong enough to outweigh the elo loss of computing an
   evaluation in the PvNodes, which was not done before". After it: check extension by improving (01227d2), LMP by improving
   (6e329c7, 826d562), counter-move history limits by improving (4496199, 8aacd5d), LMR (0d5fe31).
9. **Capture history → reductions of bad captures → looser SEE pruning.** 907e891 (+2.8 / +2.3 alone) → dcb8560 (+7.2 /
   +2.4) → 1b2726a (+4.2 / +4.5), which states the link: "as Ethereal will waste less time searching poor captures, we can
   prune them less and have reduced searches achieve a better balance of tactical awareness and branching factor than either
   full pruning or full search".
10. **Eval change → search margins.** (a) cd8b5a4: tuning the eval towards depth-9 search results "allow[s] for more
    aggressive aspiration windows" (STC failed, LTC and 60+0.6 passed). (b) c495be4: margins tuned down "following the trend
    of evaluation tuning" two weeks after the 2020-08 tunes; futility margin 90 → 65, ProbCut 100 → 80 between V11.50 and
    v12.75 `search.h`. (c) After NNUE: beta margin 85 → 75 (f6496c3), history extensions no longer worth anything (ff9a165).
11. **Dropping the evaluation when in check unlocked LMR-depth futility** (6b905eb then 433d9bc: "this had been tried long
    before, and was not successful. After the removal of FMP when InCheck, the idea was revisited").
12. **More parameters only after more data** (sequence, not a stated cause): 10M positions (6771685) → 20M (d400771) → 64-square
    PSQT (d42329f) → + FRC positions → stacked / isolated by file (c2d2d03) → 42M (v12.75 `tuner.h`).
13. **TT in qsearch made the eval cache useless** (df3fa74), and static evals were then stored earlier (7bf8ee0, +2.6 STC,
    +9.9 / +6.1 at 8 threads).
14. **Singular extensions grew by conditions on the test, not on the extension**: depth 8 → 10 was the largest of the three
    first stages ("+12.68", aa36bc0); limiting the quiets tried in the test +10.8 / +6.5 (464fa33); multi-cut from the same
    test (d397a7b); "always try to prove singularity" stalled at STC (LLR −0.63 after 107,625 g) and passed at 8 threads (939c483).

**Against the pattern.** Mobility with hand values was worth "~30" in 2016 with no tuner (405fb2b), and the 2016-09 rewrite
with a copied king-safety table gained more at longer time controls (+22 / +24 / +42; "Ethereal has historically played much
worse on longer time controls, as a result of a strong search and weak evaluation", fb346d6). So the first copy of a standard
term did not need the tuner; the tenth refinement did. Also against "diverse data helps": the FRC-position tune gained +27.6
±9.6 at FRC and failed STC at standard chess (−1.4 ±2.8; LTC passed only [-3, 1]) (524cc26).

---

## 6. Tried more than once

| idea | attempts | what differed in the one that stayed |
|---|---|---|
| what the tuner fits against | static eval (2017-10) → depth-1 search (6d84932) → depth 2 on 7.4M (ee26688) → depth 9 (cd8b5a4) → depth-n value with qsearch-resolved features (4b0a690) → "without qsearch this time" (b542f4b) → by depth, NDEPTHS=10 (829285e, 10508b0) → static eval, mini-batches (005944c) → 50% static + 50% stored depth-10 score (da2182e) → 100% stored depth-12 score, no qsearch (33f276e) → the end of the depth-12 PV as the position, game result as the label (6771685) | every stage passed its own SPRT. The last form is the plain one (static eval of a quiet position, game result); what changed was how the quiet position was obtained |
| minors scored by pawn structure | "rammed, blocked, all pawns, all defended pawns, our pawns, our defended pawns, to no avail" (1116f1e) | rammed pawns as the factor, and a missing multiplication found by Laldon; "something has changed since then, allowing this to pass now" |
| razoring | four states, section 4 | none stayed |
| ProbCut's pre-check | search → depth-2 search → SEE → search → qsearch | qsearch first, then the reduced search (d01aa26) |
| check extensions | 3c54090, 79a7b9e, 01227d2, 16672e1 ("simplify, apply to all node types"), 641e221 (the previous patch had extended the wrong moves and still gained), 1890c02, 3f4ef53 | plain check extension or singular result, nothing else (v14.00) |
| TT in qsearch | 2017-02 (reverted), 2018-03 (probe before entering), 2019-01 (cutoffs, +11.0 / +3.1), 2021-06 (store) | — |
| TT ageing | own ageing left un-updated for a time ("adding that back was worth 4.5 elo STC"); Stockfish's scheme with ×2, ×4, ×12 tested, "all not good enough to pass an additional SPRT" (aa3bc68) | Stockfish's ×8 |
| history update at shallow depth | depth 1 (dcb650d, passed), depth 2 (STC failed, LTC passed), depth 3 (failed both, committed on a 110,356-game LTC at +0.8 ±1.0), depth 4 "clear regression" | depth ≤ 3; the cumulative check was +5.2 ±2.2 LTC |
| fixing the history-extension blow-up | "many many attempts ... none of them worked" (e78fe5e) | restrict to the PV at a known loss; remove entirely a year later |
| hand values vs the tuner's | outposts (d52a13a, +4.2 / +2.6), safe checks (c832b97, +1.8 ±1.2 over 139,700 g STC, +5.9 LTC), queen relative pin (75ee93e: tuner said −1 / −2, hand values passed) | hand values, until the 2020 tuner |
| automatic search tuning | skopt (0b605f2, +3.6 / +3.3; again in 433d9bc, "the tool is questionable in my view"); two long SPSA sessions whose "only valuable discovery" was ProbCut margin 80 → 100 (a8c9baf, LTC not passed); SPSA 2023-10 (73e12e2 +2.7 / +2.9; 68ab36b "121k LTC iterations", STC LLR 0.91, LTC +3.1 ±3.1) | small, repeated, each about +3 |
| wider networks | 2×512 failed STC (−2.9 ±4.9), passed LTC (8ccc0a8); 2×1024 failed STC (−9.4 ±5.6), passed LTC +3.9 (300d06a); then back to 2×768 for +14.6 / +9.5 (3ba8007) | the middle size, with Finny tables in the same week |
| training a network from scratch after 2023 | "unable to reproduce a network from scratch which rivaled master ... leading theory right now is dead neurons" (8ab733e, 14abc70) | fine-tuning the old net on 100% game results: +42.7 ±11.5 / +35.6 ±8.1 |

---

## 7. How they worked

**Test method, in order.** (1) 2016-04/05: 100 games at 40 moves / 4 min against MicroMax; the author misread noise twice and
says so (75717f5: "the tests used for C636 were only 100 games ... the perceived drop in play is a result of the low sample
size"). (2) 2016-06: six engines rated 2050-2350, 250 games each at 40 moves / 10 s (668844f), later "12,000+ games" (e7ffefc)
and a stronger pool (a9edd02). (3) 2017-01: self-play, fixed length, `Delta ± 1.96σ`. (4) 2017-07: a gauntlet of eight
engines with pass / fail at 5+0.05 and 30+0.3, absolute Elo for both sides. (5) **2017-11-20: SPRT in self-play at two time
controls**, bounds [0, 5] for gains, [-3, 1] (sometimes [-5, 0]) for simplifications and refactors, [0, 4] for tunes and
constant changes; LLR limits ±2.94 (±2.20 for ten weeks in 2018). (6) 2018-06: the later OpenBench format, 10+0.1 and 60+0.6, the point
estimate in every commit. (7) 2022-23: [0, 3], Pohl book, pentanomial statistics. The commit rate changed with the method: 36
commits of any kind between 2017-01-09 and 2017-11-10, then 23 in the next thirty days.

**Rules visible in what was committed.**
- STC failed or stalled, LTC passed → committed, at least eleven times: b4b24f4, 8d3c09e, 46908a4, 51a7e04 (SMP instead), 37ccbfe,
  939c483, 536fbd2, 433d9bc, 8ccc0a8, 300d06a, 311d110. The reverse (STC passed, LTC failed) I found committed once, with the
  failure at a third, longer control only (50028ba).
- Speed-only and no-functional-change patches were also played (e1f5fbf, +2.5 ±2.0 over 53,550 g; cleanups in 2019-06 each
  on [-3, 1] or [-5, 0]).
- Known losses accepted for correctness, with the number written down: 1be979c, e78fe5e. Unexplained gains from refactors are
  recorded as luck (ddf5293, 56e408f, 5747fed).
- A bench node count in every commit from 2017-11 (f3ffba1 made it reproducible).
- Removal tests of whole search steps, written into the source as comments (V12.50 `search.c`, "Step 8 (~93 elo). Null Move
  Pruning"; e755a81).
- Release regression tests against the previous release at LTC (c07787a: +46.7 ±1.6 from 13.50 to 13.75).

**Tuning method, in order.**
| date | commit | positions / terms | method | scope | result |
|---|---|---|---|---|---|
| 2017-10-04 | 508d9c5 | 2M / 338 (V8.37 `texel.h`) | full-batch gradient descent on a linear trace of the eval, per-term learning rate by how often the term occurs (V8.37 `texel.c` `calculateLearningRates`) | PSQT + passed pawns ("texel tuning semi worked. Only the PSQT and Passed values were any good") | LTC 2772 → 2795 |
| 2017-10-24 | 5503c90 | same | same | all but castling and safety | LTC 2797 → 2838 |
| 2017-12 to 2018-04 | 6d84932, ee26688, 1d9a88d, cd8b5a4, 1717f6b, 4b0a690, b542f4b | 7.4M, 1.5M, "Jeffery's position set", 725k quiet | targets from the engine's own search at depth 1 to 10 | everything, each time | each passed [0,5]; a label bug that turned 5-10% of losses into draws was found after three of them (f3cd1fe) |
| 2018-05 to 2018-09 | 3930b86, 14af9c5, 829285e, 427d72d, 10508b0, 5566e49 | 1.35M to 1.5M | by depth; per group (threats, minors, king storm) | one group at a time, then all | +2.4 to +6.6 LTC each |
| 2019-01 | 005944c, bba42d1 | 7.5M / 588 | static eval again, mini-batches of 8192, shuffled | all linear terms | +5.9 / +2.8, then +1.8 / +1.6 |
| 2019-07 | da2182e | + stored depth-10 score | 50 / 50 blend | all | +3.6 / +5.1 |
| 2019-10 | b7e2956 | — | complexity added to the tuner, MG frozen | complexity only | +10.0 / +11.7 |
| 2020-04 | 33f276e | 5.8M, |eval| < 400 cp, duplicates removed, 430k re-labelled by Stockfish self-play with tablebase adjudication | sigmoid base e; depth-12 score only | all | +3.3 / +4.8 |
| 2020-08-21 | 6771685 | 10M: 10 random positions from each of 1M own games at 1+0.01, each replaced by the end of its depth-12 PV, labelled with the game result | as before | all | **+10.5 / +12.8** |
| 2020-08-23 | fecb9d8, 8b0c77f | same / 904 | AdaGrad, true gradients for safety and complexity | safety alone, then all (STC failed, LTC +2.3) | +3.9 / +3.4 |
| 2020-08-27 → 09-24 | d400771, b299898, 524cc26, d42329f, d5b229e, c2d2d03, 5b28d32, 959edfb, b552e36 | 20M → 42.5M incl. 12.5M FRC | same; "normal", "safety", "complexity" tuned as separate groups | by group | nine commits in four weeks; at standard chess from a bare non-regression pass (524cc26, d5b229e) to +11.8 / +6.4 (d42329f) |

Summary of use: **all terms together was the normal case**, group tunes were used right after adding a group (threats,
king storm, passer distances, complexity, safety), and a full retune followed every structural step (after the network:
b552e36, +6.8 / +7.1). The data was always game positions with game results; from 2020 only the engine's own games.

**Quiet stretches** (2016-09 to 12, 2018-10 to 2019-01, 2019-03 to 05, 2019-07 to 10, 2020-10 to 12, most of 2021-09 to
2022-01): the log shows refactors each put through a non-regression test (issue 84, eight commits in 2019-06), FRC, MultiPV,
pondering, NUMA, the tuner rewrites, dataset generation, and after 2020 the private trainer. Two of the stretches ended with a
second author's eval patches (Alayan: 2019-10/11, PRs 89-101; 2020-01/02, PRs 112-135; 29 commits in all by the log's author field).

---

## 8. Unusual

- **Tuning the eval against the engine's own shallow search** for two years, with stated reasoning (the eval should predict
  the search so that aspiration windows can be narrow, cd8b5a4; a tactic should not be forced into positional weights,
  da2182e), then dropping it.
- **Tables where others use formulas**: `KingShelter[own file?][file][distance]`, `KingStorm[blocked][file/2][distance]`,
  passed-pawn distance to each king by distance, closedness by a 0-8 index, backward / stacked / isolated by rank or file.
  All were left to the tuner; none has a hand-shaped curve.
- **Shelter and storm are counted twice on purpose**: once additively and once inside the quadratic safety sum (b169008:
  "the quality of the king's pawn cover ... is not a fixed advantage or disadvantage. It oftentimes depends on what else the
  other side has to threaten the king").
- **A single tempo value applied after interpolation**, so that the eval after a null move is `−previous + 2·Tempo` and
  need not be computed (d6a2ca3, +6.2 / +7.3): an eval design choice made for a search speed gain.
- **A small network inside a hand-written eval** (pawns and kings only, cached in the pawn-king hash, 513a93c) and a second
  one for a single endgame class (3112e84), before any NNUE.
- **A hybrid by material**: NNUE only when the material imbalance was within 400 cp, hand-written eval outside (v13.00
  `evaluateBoard`), widened to 2000 cp (v14.00), i.e. the old eval was kept for lopsided positions for eight months.
- **One set of weights tuned on FRC and standard positions together** (524cc26, d5b229e) to avoid a second parameter set.
- **Removal Elo of each search step kept in the source.**
- **Training data against a stronger engine at node odds** (29003c7, 2023: 40k vs 14k nodes "to approach 50% results"),
  using only game results and own evaluations.
- Version number = commit count; the network files of v13 / v14 are not in the repository (commercial releases, b9b8463,
  57cfc7f).

---

## 9. Against our engine

Our side is from `current/SEARCH-V2.md` §2-§5 and `current/EVAL-V2-CURRENT-CONFIG.md` §0, §1a, §2 "SHIPPED" (read
2026-12-30). Where I write "not found in the sections read" it may exist elsewhere in our documents.

| # | Ethereal had | we have | status |
|---|---|---|---|
| 1 | a gradient tuner on game results over every eval term, run about 30 times in three years, on 2M → 42M positions | one hybrid fit of every v2 table on 1.19M rows (EVAL config §1a, gen 7); the final retune is planned for after search v2 | we have it in another form |
| 2 | king safety as a quadratic of summed units: attacker weights, attack count scaled by zone size, weak squares, safe checks per square, no-queen term (v12.75 `evaluateKings`) | "SF-shaped zone + x-ray, Hill curve MAX·u²/(u²+HALF²), onset subtracted", no phase gate (§2 SHIPPED, king safety) | we have it in another form |
| 3 | shelter and storm as tuned tables by file and distance, also fed into the safety sum | tables named KS-B, KFL, KPROT in the gen 7 fit (§1a); their shape is not in the sections read | we have it in another form (shape not checked) |
| 4 | passed pawns: `[can advance][safe advance][rank]`, king distances as tables, empty promotion path, candidate passers | `PassedRank[]` unconditional and additive, rank-gated at the 4th, king distance about 2.4 : 1, candidate ×50% (§2 SHIPPED, passers) | we have it in another form; the can-advance / safe-advance split is not found in the sections read |
| 5 | lone minor against pawns scaled to a draw (725308a, +2.5 / +1.7) | `POT_V2_WIN_LONEMINOR -64`, gen 7.10 (§1a) | we have it |
| 6 | opposite-bishop scale factors 64 / 106 / 96 of 128 on the endgame half (three more cases removed) | not found in the sections read | not found |
| 7 | complexity: pawns, both flanks, pawn ending, constant; endgame half, cannot flip the sign | winnability class cells `POT_V2_WIN_PAWNEND 64`, `POT_V2_WIN_ONEMINOR 16` (§0, gen 4) | we have it in another form |
| 8 | lone queen vs several pieces 88 / 128; one piece each with 3+ extra pawns 144 / 128; `min(128, 96 + 8 × pawns of the stronger side)` | not found in the sections read | not found |
| 9 | threats: ten cases, tuned on non-quiet positions | threats in the eval, MG half at 50%, with hanging, king and pawn-target parts (§1a, gen 6.4; parked as a null before that) | we have it |
| 10 | mobility tables with an area; queens not x-raying through own sliders; closedness tables for knights and rooks | mobility with SF11 tables, area with pin lines and low-rank pawns (§2 SHIPPED); closedness not found in the sections read | we have it (mobility) / not found (closedness) |
| 11 | singular extension from depth 8-10, multi-cut, limit on moves tried in the test; later double and negative extensions | singular with an isolated exclusion search, multi-cut from ply 3, negative extension (SEARCH-V2 §2, gen 7.14) | we have it |
| 12 | counter-move and follow-up history in ordering, in LMR, and as pruning rules; update only for moves actually searched | continuation keys built as `CONT_FORM`, off (#351: +7.3, 95% −4.2 … +18.8, not resolved); history pruning built, off (#357) (SEARCH-V2 §3, §5) | we tried it (not resolved, parked) |
| 13 | SEE pruning of quiets and captures by depth, bad captures ordered after quiets, capture history, reduction of captures with poor capture history, then looser SEE pruning | SEE pruning of captures on, of quiets off; losing captures reduced by exchange value, gen 7.15 (SEARCH-V2 §3); staged picker designed, not built (§4) | we have it in another form |
| 14 | "improving" used in beta pruning (late, 2024), futility, LMP counts, LMR, continuation-history limits | reverse futility by improving on (gen 7.12); LMP and LMR by improving built, off (SEARCH-V2 §2, §3, §5) | we have it in part; the rest we tried (parked) |
| 15 | razoring removed for ±0 (6985032); ProbCut worth about 9 by removal; IID removed, IIR added in 2023 | interior razoring parked (#343); ProbCut built, off; IIR built, off (SEARCH-V2 §2) | we tried it (razoring, parked) / we do not have it on (ProbCut, IIR) |

---

## 10. What I could not settle, and what I did not read

**Could not settle.**
- **Ratings.** The log has an absolute rating only for 2016-06 (an estimate of 2450) and 2017-07 to 2017-10 (the author's
  gauntlet, 2683 → 2849). Whether that scale matches the CCRL 40/15 list is not shown. "About 3300 at V11.00 / V11.25" in
  section 1 is my memory of the lists, not checked, and I cannot place 2900, 3000 or 3200 on a release from this material.
- **The split between eval and search gain from V8.60 to V10.00** (2017-11 to 2018-05): commits there give only pass / fail.
  My split in section 1 item 2 rests on V10.55 and V11.00 alone, sorts commits by keywords in the message, and sums inflated
  point estimates.
- **What made 41ff44f "+175".** It touches 25 files (cache bloat from static tables in headers, an `evaluatePawns` fix, a
  promotion fix in qsearch delta pruning); the log does not split it. That V7.53 `evaluatePawns` adds the endgame sum to the
  middlegame is in the code; that this was the fixed "issue" is my inference.
- **Why the 2017-02 TT patch was reverted** after passing at two time controls (no reason in 3e38191 / d9fa1dc).
- **Whether the friendly-pawns safety term returned** as the author planned in fecb9d8: it is not in v12.75 `evaluate.c`;
  whether it was tried and failed is not in the log.
- **Failed ideas in general.** The log holds what was committed. The few failures it mentions are quoted in section 6;
  "nobody tried X" does not follow anywhere in this report.
- **Why the paired reversals in section 4 both passed.**

**Did not read.**
- The 2015 commits before the bitboard rewrite beyond their messages for the first 30 KB; about 200 one-line messages
  between 2015-04 and 2015-09 were skimmed, and commits whose message is only "." were dropped.
- The per-opponent result tables inside the 2017 gauntlet commits (only the pass lines and Elo totals).
- Code: `movepicker.c` and `history.c` bodies in any release (stages and table types only); `texel.c` / `tuner.c` beyond the
  run loop of V9.00 and the headers of V8.37, V9.00, V10.55, V11.50, v12.75; `search.c` bodies of V9.00, V10.55, V11.50 and
  v12.75 (constants in `search.h` and step comments only; the V7.53 search and the V12.50 step list were read); the
  evaluation of V11.50 and V12.50 beyond term lists, scale factor and king safety; `nnue/` in v13.00 and v14.00; `network.c`
  beyond its entry point; `Tuning.pdf` in v13.00 (the author's tuning paper, added by 493e83c).
- No `git log -S`, no blame; two `git show` calls (d62b000, 41ff44f --stat).
- Our side: `OPTIMIZATION_LOG.md` only by its ship headlines; `EVAL-V2-CURRENT-CONFIG.md` only §0, §1a and the SHIPPED table
  of §2; nothing of the parked registers. Section 9 is limited by that.
