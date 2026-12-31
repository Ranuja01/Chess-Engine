# The two weak spots against six hand-written evaluations (2026-12-30)

Question: AlphaUX is too optimistic (A) when its own king is exposed with queens on and (B) in endings and late middlegames without queens
(`WEAK-SPOT-POSITIONS.md`). How do other hand-written evaluations deal with these, and where does ours differ in what it computes?

Method: sources read, nothing run. The king terms of Stockfish 11, Ethereal v12.75 and ours were worked **by hand** on the positions. One check
of the hand method exists: for game 58 after 19...Bd7 my hand count of Stockfish 11's king term is -12.15 pawns (middlegame half) and the trace
in our records says -12.08; my hand count of ours is -2.2 before the phase blend and the record says -1.99. Game 70 has no such check.
"(inference)" marks what no source states. Units: Stockfish 11's trace divides by its endgame pawn (213); ours are pawns of 1000 mp.

Sources, short names used below: **SF11** = `stockfish/src/sf_11/src/` (`evaluate.cpp` `initialize`, `pieces`, `king`, `initiative`,
`scale_factor`; `pawns.cpp` `evaluate_shelter`, `do_king_safety`; `material.cpp` `probe`). **Eth** = `ethereal/src/v12.75/src/evaluate.c`
(`evaluateKingsPawns`, `evaluateKings`, `evaluateComplexity`, `evaluateScaleFactor`), `masks.c` (`KingAreaMasks`). **Weiss** =
`weiss/src/v2.0/src/evaluate.c` (`EvalPiece` loop, `EvalKings`, `ScaleFactor`). **Texel** = `texel/src/1.07/texellib/src/evaluate.cpp`
(`kingSafety`, `kingSafetyKPPart`) and `TEXEL-HISTORY.md` 3.2-3.3. **Koi** = `koivisto/src/v4.0/src_files/eval.cpp` (`evaluate`,
`addToKingSafety`, `kingSafetyTable`). **Ber** = `berserk/src/4.0.0/src/eval.c` (`KingSafety`, `Scale`). **Ours** = `eval_v2.cpp`
(`ks_zone`, `ks_channels`, `ks_units`, `ks_danger_mp`, `ksb_cells`, `win_scale_adjust`), shipped values from the `V2_PRESET=shipped` block of
`search_engine.cpp`, cells from `ship_tables_v5.h`. Stockfish 8 was not read in code; its form is taken from `STOCKFISH-EVAL-HISTORY.md` 3.1.

## 0. The short version

1. **A, main explanation (fairly sure for game 58, about 75%): the inputs fire, the output is compressed.** After 19...Bd7 our channels find
   the same things Stockfish 11 finds (4 weak ring squares, a safe rook check, a safe queen check, 5 attacked ring squares). Stockfish 11 turns
   them into 14.4 pawns of danger for White's king, Ethereal into 12.8, we into 3.6. Two parts: `KS_V2_ONSET` 450 removes 29% to 61% of the
   raw units, and `ks_danger_mp` saturates (limit 5.3 pawns, half at 772 units) where SF11, Ethereal and Berserk use an uncapped square.
2. **Why that loses games:** a capped king term can be outbid by material. White is a piece up in game 58; our net king term of -2.0 does
   not outweigh the piece, and our static total is -0.43 (the record). With SF11's -12.1 in its place the total is about -7.5, which is
   SF11's own -7.43. A limit of 5.3 pawns, less what the other king is charged, means a piece given for a mating attack reads as level.
3. **The middle of our curve is low too, not only the top.** After 18.Kxc2 (one safe queen check, one weak square) SF11 charges White's king
   3.0 pawns, we 0.63: a ratio of 0.21. `KING_SAFETY_MODEL.md` §0 measured 0.22 for v1 in the band of 1 to 2 pawns. v2 has the same hole.
4. **After 18.Kxc2 our king term has the wrong sign**: we charge Black's king (f8, attacked by the queen on h7) 1.40 and White's 0.63.
   SF11 by hand also has more danger units on Black's king (1776 against 1617); it gets White's king worse only through the shelter and storm
   score paid directly (-286 against -24 units). Ours pays -0.03 against +0.15 there.
5. **Game 70 is not the same defect, and the fix for game 58 would make it worse.** By hand, SF11 reads White's king on b2 as almost safe
   (danger 168 and 621 units, 0.03 and 0.44 pawn) and Black's king as the one in danger (1556 and 1430 units, 2.8 and 2.3 pawns). Ethereal
   agrees in sign. Ours agrees too, smaller (1.0 and 0.4 against 0 and 0.1). Stockfish 18's -1.1 to -2.0 is about the material (Black has a
   pawn more and the two bishops). So in game 70 we over-read our attack on a king that has no weak square and no safe check against it;
   the classical engines over-read it more. No check of the hand count exists here: about 60% sure.
6. **What separates 58 from 70 in our own units:** in 58, 77% of the raw units on the attacked king come from safe checks, weak squares
   and attacked ring squares; in 70, 78% come from the attacker count, flank attacks and unsafe checks, and safe checks are 0.
7. **B, main explanation (not sure, about 40%): no rule of the six engines explains the four positions.** At the root they have 4 to 6
   pawns for the leader with rooks and minors on. SF11's scale factor is 64 of 64 on all four, its initiative term moves the endgame half by
   0.05 to 0.12 pawn, Ethereal's complexity by -0.03 to +0.2 (twice the wrong way). The gaps are 0.6 to 1.6 pawns.
8. **What ours does differently without queens is the direction of the scale as material comes off.** Every reference lowers the score with
   fewer pawns for the leader (SF11 from 4 pawns, Berserk from 3, Weiss from 7). Ours is full from 2 pawns and then **raises** it: x1.25 on
   the endgame share with at most one minor each, x2 in pawn endings (`win_scale_adjust`, `POT_V2_WIN_ONEMINOR` 16, `POT_V2_WIN_PAWNEND` 64).
   Our own games say a claim with 1, 2, 3 pawns is worth 0.67, 0.74, 0.86 of the same claim with 5 (`ENDGAME-PAWN-CAP-DESIGN-2026-12-22.md` §2).
   A search picks the best-looking leaf, so lines that trade down inherit the inflated leaf (inference; section F gives the check).
9. **Tried and fair:** the pawn cap fixed the calibration and was level in 4,000 ordinary games (-1.3, 95% -8.8 to +6.2). It was never played
   from starts where it fires. The lone-minor cap, judged both ways, read +9.6 where it fires and +4.9 ± 10.7 overall.
10. **Not every strong engine has an uncapped king curve.** Texel's attack table ends at 321 centipawns and Koivisto's at 500. Both lack
    typed safe checks, so their cap is not evidence about a cap on top of a check ladder, but it is a warning against "uncapped is required".

## A. Exposed king: what each engine computes

| | zone | no shelter at all | checks | attacker count | curve | no queen | other scaling |
|---|---|---|---|---|---|---|---|
| SF11 | king's square + 8 neighbours, centre clamped to files b-g and ranks 2-7, so 9 squares anywhere on the board; squares held by two own pawns leave (`initialize`) | `ShelterStrength[d][0]` is negative on every file class (-6, -43, -10, -39), so three empty files cost about -92 before the storm; paid directly **and** fed into danger as `-6 x mg / 8` (`king`) | once per type, rook before queen before bishop; 1080 / 780 / 635 / 790 for R / Q / B / N; safe = undefended, or weak and attacked twice; unsafe checks 148 each | count x summed weight (N 81, B 52, R 44, Q 10); enemy pawns hitting the ring count as attackers | above 100: mg `d² / 4096`, eg `d / 16`; no cap (caps removed 2017, `b258b4fe`, `b948b037`, per the history report) | -873 | mobility difference added; knight defender -100; flank defence -4 each; no phase gate, no term for material balance |
| SF8 | per the history report: sum squared / 4096 already, attacker product capped at 807, penalty capped at two bishops, computed only with a queen's worth of attacking material, -717 without a queen | | separate safe-check score outside the sum until 2017 | | capped | -717 | |
| Eth | ring + own square + the ring shifted one rank forward: 9 squares on the back rank, 12 off it; wider at the edge files (`KingAreaMasks`) | additive tables `KingShelter`, `KingStorm` by file and distance (distance 7 = no pawn); a second small table pair inside the sum (`SafetyShelter`, values 0 to 8) | per square, per type: Q 93, R 90, B 59, N 112 | summed weights (N 48, B 24, R 36, Q 30), no product; attack count x 45 scaled by `9 / zone size` | mg `s² / 720`, eg `s / 20`, no cap; constant -74 | -237; gate: 2 attackers, or 1 with a queen | king defenders table (pawns and minors in the zone) |
| Weiss | 8 neighbours | `KingLineDanger[28]`: squares a queen on the king's square would see, own pieces and all pawns blocking, back rank left out: 0 to -157 mg; `(lines - 3) x 8` also feeds attack power. Shelter count only after v2.0 (history report) | every square of the piece's mobility that would check, per square: N 100, B 35, R 65, Q 65; no safety test | power x `CountModifier` {0, 0, 64, 96, 113, 120, 124, 128} / 128: one attacker is worth nothing | linear in power, mg only, no cap; power starts at -30 | none (the queen's own weight, 80 a square, is what falls away) | none |
| Texel | ring + one rank forward (history report) | shelter weights and the 9-square tables apply only to a king on its back two ranks; a king that walked out gets neither bonus nor penalty beyond losing them and the half-open file terms | queen contact checks only (`qContactCheckBonus`) | attack units through `kingAttackWeight[14]`, ends at 321 | the table; capped at 13 units | none as such: the whole term x `kingSafetyIPF` (interpolated on non-pawn material), 0 when material is at most 2 x (R + B) | piece majority on the kings' wing; trade correction lowers it |
| Koi | 8 neighbours | `KING_PAWN_SHIELD` M(27, 5) per adjacent own pawn; nothing else | none | not used (the count is computed and not read); squares hit x 2 (minor), 3 (rook), 4 (queen) index `kingSafetyTable[100]` | fitted table, 68 at index 10, 320 at 22, capped at 500 from about index 30 | none | castling rights bonus; separate piece tables for opposite castling |
| Ber | 8 neighbours | `PAWN_SHELTER[4][8]`, `PAWN_STORM`, `KS_KING_FILE` (open file on the king); half of the shelter's mg also enters the sum | per square: safe 200, unsafe 51 | weight x count (N 28, B 18, R 15, Q 4) + 24 per attacked zone square | above 0: mg `d² / 1000`, eg `d / 30`, no cap | -300 | knight defender -20 |
| Ours | SF11's (`ks_zone`, `KS_V2_ZONE_SF` 1) | "no pawn" is the reference state with no cell (`ksb_cells`); best shelter is about +0.82 pawn mg (cells 176 + 344 + 302), so a bare king loses that much against a castled one; nothing enters the danger units (`KS_V2_SHELTER_K` 0) | once per type: Q 247, R 249, B 155, N 165; SF11's safe test; unsafe 30 each | weights N 37, B 40, R 31, Q 61 x (1 + 0.95 per extra attacker); pawns do not count (`KS_V2_PAWN_ATT` 0) | `ks_danger_mp`: 5315 x u² / (u² + 772²) after `KS_V2_ONSET` 450 is taken off; endgame leg 66% | -252 | flank attacks 21 each (with a negative square term), contest channels, knight defender -24, blockers -20 |

**Size of the term** (one king; centipawns, or our pawns x 100):

| | mild | bad | lost |
|---|---|---|---|
| SF11 (trace pawns x 100) | 1000 units: 115 | 1617 units (58 after 18.Kxc2): 300 | 3548 units (58 after 19...Bd7): 1443 |
| Ethereal | 268: 100 | 400 (Black's king in 58): 222 | 960 (White's king, 19...Bd7): 1280 |
| Berserk | 300: 90 | 600: 360 | 1000: 1000 |
| Weiss (two attackers) | power 200: 100 | power 400: 200 | three attackers, power 700: 525 (inference from the constants) |
| Texel | 8 units: 62 | 11 units: 147 | 13 and more: 321 (before the material factor) |
| Koivisto | index 10: 68 | index 17: 180 | index 30 and more: 500 |
| Ours | raw 733 (18.Kxc2): 63 | raw 911 (Black's king in 58): 140 | raw 1573 (19...Bd7): 361; limit 531 |

**Open centre king.** Nobody has a term named for it. SF11 gets it from three places at once: negative no-pawn shelter cells, the storm table
for an enemy pawn 0 to 2 ranks away (`UnblockedStorm[2][2]` = 168 for the c3 pawn in game 58), and weak ring squares, which are many when no
pawn or minor covers the ring. Weiss has the only direct measure of openness (`KingLineDanger`). Texel has nothing once the king has left
its back two ranks. **Both kings open at once.** No engine has an interaction term: each king is scored alone and the two are subtracted, and
no king term reads the side to move. The square law does the work: SF11's two kings after 19...Bd7 hold 3548 and 1667 units, a ratio of 2.1,
and the penalties are 14.4 and 3.2 pawns, a ratio of 4.5. Ours for the same two kings: 3.61 and 1.40, a ratio of 2.6. **Ahead in
material.** No engine scales king danger by the material balance. Texel scales by total material; SF8 gated on the attacker's material.

### A.1 The four positions by hand

Game 58 after 19...Bd7, `r4kr1/pp1b1p1Q/8/3pPp2/q4P1P/P1pK4/6P1/R1B2B1R w`, White's king on d3 (the attacked one):

| input | SF11 | units | Ethereal | units | ours | units |
|---|---|---|---|---|---|---|
| attackers | queen + 3 ring squares hit by pawns: 4 x 10 | 40 | queen | 30 | queen only | 61 |
| weak ring squares | c2, c4, d4, e4 | 740 | the same 4 | 168 | the same 4 | 312 |
| attacked squares next to the king | 4 by the queen | 276 | 7 in a zone of 12, scaled to 5 | 225 | 5 squares, less 4 instances | 245 - 56 |
| safe rook check (Rg3+) | once | 1080 | 1 square | 90 | once | 249 |
| safe queen check (c4, e4, d1, b5) | once | 780 | 5 squares | 465 | once | 247 |
| bishop check on b5 | goes to "unsafe" with f5: 2 | 296 | 1 safe square | 59 | safe, once | 155 |
| shelter into danger | -6 x (-256) / 8 | 192 | | -3 | none | 0 |
| mobility difference | Black 121, White -9 | 130 | | | none | 0 |
| flank attack, flank defence | 10 and 15 | 37 - 60 | | | 10 | 210 - 37 |
| contest channels | | | | | excess 7, 2 squares | 187 |
| constant / onset | | +37 | | -74 | | -450 |
| **sum** | | **3548** | | **960** | 1573 raw | **1123** |
| **penalty in pawns** | | **14.4** | | **12.8** | | **3.61** |

Black's king on f8 in the same position: SF11 1667 units, 3.2 pawns (safe queen check on h6, 3 weak squares); Ethereal 400, 2.2 pawns; ours
911 raw, 461 after the onset, 1.40. Shelter and storm paid directly: SF11 -256 units (-1.2 pawns) for White and -24 for Black; ours -0.03
and +0.15 (cells of `ship_tables_v5.h` read through `ksb_cells`: the c3 pawn beside the king is worth -14 mp in the middlegame).
Net king term for White: SF11 -12.15 (trace: -12.08), ours about -2.4 (trace: -1.99 for KS-A alone).

Game 58 after 18.Kxc2, `r1b2kr1/pp3p1Q/8/q2pPp2/5P1P/P1p5/2K3P1/R1B2B1R b`, king on c2: SF11 1617 units = 3.0 pawns (safe queen check on
a4 780, shelter 214, unsafe checks 296, weak square c3 185); Black's king 1776 units = 3.6 pawns. With shelter and flank paid directly the
two king terms are -1004 and -914 units: **a net of only -0.4 pawn for White.** Ours: White 733 raw, 283 after the onset, 0.63; Black 1.40;
net **+0.77 for White**. So one move before the collapse neither static term sees much; what Stockfish 18's -4.1 sees there is the check
sequence. One move later SF11's static term has it and ours does not.

Game 70 after 19.Bd4, `rk2qb1r/2p2ppp/p3bn2/P3N3/2NB4/1P6/1K4PP/R2Q3R b`:

| | White's king b2 | Black's king b8 |
|---|---|---|
| SF11 | one attacker (the f8 bishop on a3), no weak square, shelter +37, one unsafe check: 168 units, **0.03 pawn** | 4 attackers (pawn, bishop, two knights) x 214 = 856, weak c6 185, three unsafe checks 444, no safe check: 1556 units, **2.8 pawns** |
| Ethereal | zone reaches rank 4, so the queen (a4) and the e6 bishop (c4) count too: 3 attackers, 181, **0.45 pawn** | 313, **1.36 pawns** |
| ours | 240 raw, under the onset: **0** | 820 raw (attackers 330, flank 221, unsafe 90, weak 78, contest 66), 370 after the onset: **0.99** |

After 22.Qf4, `r4b1r/1kp2ppp/p4n2/Pq1bN3/2NB1Q2/1P6/1K4PP/R3R3 b`: SF11 White's king 621 units (0.44 pawn: queen and bishop touch b3 and
a3, b3 is weak, the b3 pawn is pinned to the king's file), Black's king 1430 units (2.3 pawns: attackers 856, ring attacks 276, two unsafe
knight checks, no weak square, no safe check). Ours 0.09 and 0.41. Ethereal not worked.

**Which input makes the difference.** Game 58: none is missing; the same squares are found. The difference is (1) the curve, (2) the onset,
(3) the weight of a safe check inside the sum (SF11: two safe checks are 52% of 3548; ours: three are 41% of 1573), then small ones: shelter
into danger (5%), mobility difference (4%), pawns as attackers (1%). Shelter paid directly is a second, separate gap of about 1.2 pawns.
Game 70: the danger to our king is small in every engine read; the reading that is too high is our attack on b8, and it rests on attacker
count and flank attacks.

## B. Without queens: what each engine changes

| | king danger | scale by the leader's pawns | opposite bishops | complexity / initiative | other |
|---|---|---|---|---|---|
| SF11 | -873 in the sum; survives only with safe checks; eg leg `d / 16` | `36 + 7 x pawns` of 64 on the endgame half: 43 / 50 / 57 / 64 for 1 to 4 pawns (`scale_factor`); no pawns and at most a bishop ahead: 0, 4 or 14 of 64 (`material.cpp` `probe`) | alone 22 of 64; with other pieces `36 + 2 x pawns` | `9 x passed + 11 x pawns + 9 x outflanking + 12 x infiltration + 21 x both flanks + 51 x pawn ending - 43 x almost unwinnable - 100`, added to the endgame half with the leader's sign; the middlegame half can only shrink (`initiative`) | minus `(rule50 - 12) / 4`; king to nearest own pawn -16 a step (eg); `PawnlessFlank` S(17, 95); phase from non-pawn material, 15258 down to 3915 |
| Eth | -237; with one attacker the block is skipped | none in general; 144 of 128 (a scale **up**) for at most one piece each and more than two pawns ahead; lone minor 0 | 64, 106 with a knight each, 96 with a rook each (of 128) | `8 x pawns + 82 x both flanks + 76 x pawn ending - 157`, endgame half | lone queen against pieces 88; `KingPawnFileProximity` |
| Weiss | no term; the queen's attack weight is gone | `128 - (8 - pawns)²` on the endgame half: 79 / 92 / 103 / 112 / 119 / 124 for 1 to 6 pawns | 64 | none | 50-move fade and one-wing -20 came after v2.0 (history report) |
| Texel | term x material factor, 0 at low material | none in general | subtracts 81 / 128 of the score so far, faded by material | none | rook endings x 71 to 158 of 128 by pawn asymmetry (up **and** down); no pawns and a small edge: / 8; halfmove factor; stale pawns; blockade rules for KBPKB, KBPKN, KNPKB (history report 3.3) |
| Koi | no change | none | none | none | score / 10 without mating material; king close to enemy pieces M(-9, 49) |
| Ber | -300 | 73 / 88 / 97 / 100 % for 1 / 2 / 3 / 4 pawns, 52 % for none, on the **whole** score | 50 % | none | lone minor 0 |
| Ours | -252 in the units; eg leg 66% | `64 - 37 + 34 x pawns`, capped at 64: 61 for one pawn, 64 from two; 27 for none; applied as `total x (1 + eg share x (f - 64) / 64)` (`win_scale_adjust`) | alone: -80, so 0 to 15 of 64 | none live (`win_adjust` is off; its additive form lost 23 to 25 Elo twice, per the code comment) | **raises** the scale: +16 (x1.25) with no rooks or queens and at most one minor each, +64 (x2) in pawn endings; lone minor without pawns 0; fitted cells for king-to-pawn distance (`kfl_cells`) and for a passer blocked by a rook or queen (`px_counts`) |

Blocked passed pawns: SF11 pays the rank bonus in full for a passer whose stop square is held by a rook (rank 7: S(276, 260)) and withholds
only the free-path part (`passed`, read in the history report and in our own records, not re-read here). Minor-piece endings: only Texel has
blockade rules by hand; SF11 has them as exact material signatures (`endgame.cpp`, not read).

### B.1 The four positions

| position | leader, pawns, pieces | SF11 scale | SF11 initiative (eg, pawns) | Ethereal complexity | Weiss | Berserk | toward SF18? |
|---|---|---|---|---|---|---|---|
| 61 after 35...Rxh2 (ours -0.6, SF18 -2.2) | Black, 5, R + 2B + N each | 64 | -25 units: -0.12 on Black's lead | -3 | 119 of 128 | 100 | all push the **wrong way**: they shrink Black's lead, and we already under-read it |
| 64 after 23...Rfe8 (ours +1.19, SF18 +0.19) | Black, 6, 2R + 2B + 2N each, material equal | 64 | -10 units: -0.05 | **+21** (larger lead) | 124 | 100 | at most 0.05 of a gap of 1.0 |
| 64 after 47...Nd7 (ours +0.47 to +1.10, SF18 0.00) | Black, 4, R + B + N against R + 2B | 64 | passed 2, pawns 8, outflanking 4 - 5: about -3 units | -11 | 112: -12% of the endgame half | 100 | Weiss alone: about 0.1 |
| 68 after 20.Bxc6+ (ours +1.25, SF18 +0.68) | White, 5, 2R + 2 minors each | 64 | about -5 units | +13 | 119 | 100 | at most 0.05, Ethereal the wrong way |

So the rules of these engines do not account for the four gaps. In 61 the missing value is on the opponent's side (an outside passed pawn
on its second rank, a rook on our second rank): the only reference rules that scale an unbalanced ending **up** are Texel's rook-ending
factor and Ethereal's 144 of 128, and neither fires with this material. In 64 and 68 the material is level and the lead we claim is about
1.2 pawns of positional terms; which terms is not visible without a term dump (section F). In 64 after 47...Nd7 SF11's own static term
would also pay Black's a2 pawn about 1.2 pawns on the endgame half (inference from `PassedRank`); the 0.00 is Stockfish 18's network.

## C. What ours lacks, in order of how much of the gap it explains

**A (exposed king).**

1. *There, and compressed at the top.* `ks_danger_mp`: `KS_V2_MAX` 5315, `KS_V2_HALF` 772. For the d3 king this is 3.6 pawns against 14.4
   and 12.8. Explains about 9 of the 10 pawns missing in game 58 after 19...Bd7. The limit was set by a fit on a win-percentage target
   (preset comment: "fitted jointly on the depth target"); beyond about 4 pawns that target is flat, so the fit could not price a lost king
   higher (inference).
2. *There, and switched off below a threshold.* `ks_units`: `u -= KS_V2_ONSET` (450). SF11's threshold is 100 of typically 1500 to 3500 and
   takes nothing off above it; Ethereal's -74 is of 300 to 1000; ours is of 700 to 1600. After 18.Kxc2 it removes 61% of the raw units
   (0.63 pawn left against SF11's 3.0). The preset comment calls the value an owner rule kept through both fits.
3. *There, too small against its partner.* Safe checks in `ks_units` (`KS_V2_CHK_*`) are 155 to 249 where three attackers are 330 and ten
   flank attacks 173. In SF11 one safe rook check (1080) outweighs four attackers of the strongest kind (4 x 214 = 856 needs N + N + B + pawn).
   This is the input that separates game 58 from game 70.
4. *Missing as a direct score.* `ksb_cells` gives a bare king 0 and the enemy pawn beside it -14 mp; SF11 gives -256 units (1.2 pawns) for
   the same three files. The cells exist (shelter per file by rank gap, storm by rank gap); a king off its back rank simply lands in cells
   the fit priced near 0, probably because such kings are rare in the fit data (inference).
5. *There, switched off.* Shelter into the danger units (`KS_V2_SHELTER_K` 0), pawns as attackers (`KS_V2_PAWN_ATT` 0), the 2-attacker gate
   (`KS_V2_GATE` 0). Together 5% to 13% of SF11's units in the positions worked.
6. *Missing.* The mobility difference in the units (SF11: 130 of 3548 here). We tried it in v1 (`KS_MOB_EDGE`).
7. *Missing in every engine.* The side to move, and any link between the two kings.

**B (no queens).**

1. *There, with the opposite sign of the references' rule as material comes off.* `win_scale_adjust`: `fmax = 64 + POT_V2_WIN_ONEMINOR`
   and `64 + POT_V2_WIN_PAWNEND`. Our own table says one minor each is the worst-calibrated class (a claim worth 0.38 / 0.56 / 0.73 / 0.84
   with 1 to 4 pawns) and it carries the +16.
2. *There, but ends at two pawns.* `f = 64 + POT_V2_WIN_BASE + POT_V2_WIN_SP x sp` with -37 and 34. The references ramp to 4 pawns (SF11),
   3 (Berserk) or 7 (Weiss). Built as `POT_V2_WIN_CAP_P1..P4` on branch `pawn-ramp`, off.
3. *Missing.* Any rule that enlarges an unbalanced queenless ending (Texel's rook-ending factor above 128, Ethereal's 144, SF11's and
   Ethereal's positive complexity with pawns on both wings). This is the direction game 61 needs.
4. *Missing as a live term.* An additive complexity term. Ours exists (`win_inputs`, `win_adjust`) and is off after two losses.
5. *Not found by reading:* what makes +1.2 at level material in games 64 and 68.

## D. What we already tried, and whether the test was fair

| attempt | result on record | fair? |
|---|---|---|
| Raising the limit: `KS_V2_MAX` 8000 with threats at 100 (EVAL-V2-CURRENT-CONFIG §2, threats row) | static accuracy only: the tax on the king-safety corpus fell from +3.90 to +2.13, the limit alone read +0.54 | **never played**; a static read on a general corpus where a king worth more than 5 pawns is rare |
| The limit in the fit (4000 → 5315, 10-03) | shipped with the joint fit, +11.7 ± 6.3 combined | the fit moved it **up**; its target cannot see beyond a lost position (inference) |
| Onset: v1's floor below the knee (KING_SAFETY_MODEL §4a) | every lowered floor 70 to 190 STS points worse at depth 8 | v1, STS only, an instrument the same document calls weak; v2's `KS_V2_ONSET` has no test of its own in the sections read |
| v1 onset form `KS_ONSET_MODE=1 KS_FLOOR=6` (§0 there) | best low-depth regret of the lane (critical band -0.70); a 1,200-game test was started | its result is not in the sections read: **unknown** |
| Shelter into danger `KS_V2_SHELTER_K=12` (parked register) | -6.3 ± 19.9, one seed of ordinary openings | level within its error bar; judged on the total; fires fully only for a broken shelter |
| Pinned defenders `KS_V2_PIN_DEF` | +2.8 ± 19.0 | level within its error bar, total only |
| Endgame leg `KS_V2_EG_PCT` 70 / 40 / 20 (09-21) | rejected on 9 lost tactical solves and +6.4% nodes | resolved for those values then; 66 later shipped inside the joint fit |
| Mobility difference in the units, v1 `KS_MOB_EDGE` | 49.9% and 50.6% of changed moves | a fair null on v1 at a general corpus; 27 critical positions, so nothing about decisive ones |
| Coordination product, v1 `KS_ATT_PRODUCT` | over-fired on the controls | resolved negative on v1; v2 ships `KS_V2_COORD` 243, nearly a product, so it is in |
| Additive king-safety changes in general | 0 for 9 to 11 in games (v1) | the 09-06 audit in CLAUDE.md: about 4 resolved negatives, about 7 unresolved nulls |
| King stranded in the centre (parked register row) | three positions collected, nothing built | no test yet; this report is the "term-by-term case study" that row asks for, for game 58 |
| Pawn cap `POT_V2_WIN_CAP_P1..P4` (#363) | claims with 1 to 4 pawns become calibrated; -1.3 Elo (95% -8.8 to +6.2) over 4,000 ordinary games | level within its error bar; **judged on the total only**, with +10% nodes in endings as a known cost |
| Pawn cap + margins scaled with it (`CAP_MARGIN_PCT`, #365b) | took back half of the extra nodes; missed its own bar; no games | not a games test |
| Four class caps at SF15.1's values (10-31) | transition starts +9.0 ± 10.0 pooled, capped-ending starts +4.3 ± 9.7 | level to mildly positive where they fire; parked on the owner's call |
| Damp-only threshold (SF11's middlegame initiative leg) | -5.9 ± 19.9 alone; -20.9 ± 17.9 against its own control | resolved negative enough |
| Confidence cells C64 (`PAWNEND` 64, `ONEMINOR` 16), shipped gen 4 | games by start type z about +2.9 each; `ONEMINOR` worsens static calibration by 14% where it fires | fair and positive in games; it is the one shipped item that contradicts the calibration table |
| Lone minor = draw (gen 7.10) | +9.6 (95% +3.2 to +16.0) from 434 lone-minor starts; +4.9 ± 10.7 from ordinary openings | the model of a fair test for a narrow item |
| Additive winnability `WIN_V2` | -23 to -25 twice | resolved negative in that form |

## E. What would have to change together

1. **A higher top of the curve only for danger that has a way in.** Alone, a higher limit pays every king more, and game 70 shows the cost:
   SF11's own uncapped term reads that position 2 pawns further from Stockfish 18 than we do. The partner is the composition of the
   units: let safe checks and weak ring squares carry the steep part, and keep attacker count and flank attacks on the flat part. In the
   two games worked, that split separates the right alarm (77% from checks, weak and attacked ring squares) from the false one (78% from
   attackers, flank and unsafe checks). Two games are not a rule: section F says how to count it.
2. **Onset with the curve.** Lowering the onset alone is the additive direction our record warns about, and it raises small readings on
   both kings. Paired with a curve whose low end is flatter (SF11's square is nearly flat at the bottom: 500 units cost 0.29 pawn), the
   middle can rise without quiet positions paying.
3. **A larger king term with the pruning and lazy-eval margins.** Reverse futility, futility and the lazy exit assume how far the full
   evaluation can swing; a term that can reach 10 pawns changes that bound. `LAZY-EVAL.md` was not read: the size of this is unknown.
   Our own record has the pattern twice (threats +38 alone, +73 with `RFP_MARGIN` 600; the pawn cap's +10% nodes).
4. **The pawn ramp with the cells that raise the scale.** The cap and the +16 cell sit in one function and pull against each other for
   one-minor endings; the cap test left the cell on (it capped after it). Ramp, cells and margins are one object for the retune.
5. **Where Texel's test is the right one.** Texel judged the opposite-castling storm on the 7,973 games with queenside castling (+10.4;
   +0 overall in 96,000) and the rook-ending factor on the 7,944 games with rook endings (+10; -0.6 overall) (`TEXEL-HISTORY.md` 3.2, 3.3).
   Here: (a) the pawn cap, on games from starts with 1 to 3 pawns for the leader, or on the subset of ordinary games that reach such an
   ending, as was done for the lone minor; (b) any king-curve change, on games in which a king leaves its back two ranks with queens on
   before move 30, and on the three collected positions' openings; (c) a one-minor-each start set for the +16 cell. The total stays the
   harm check, as in the hygiene rule.

## F. What would disprove the main explanations, cheaply

**A.**
1. *Does the limit bind outside game 58?* On the corpus that carries Stockfish's per-term king score (`ks_sets/diverse_corpus_wide.csv`,
   used by `_ks_calibration.py`), the ratio of our v2 king term to Stockfish's by band of Stockfish's size. Prediction: the ratio falls with
   the band, below 0.35 above 8 pawns and near 0.2 between 1 and 2 pawns. If v2 holds 0.6 or more in the top band, the curve is not the
   explanation and game 58 is a single case. (§V of the model document says this has not been measured on v2.)
2. *Does the split of section E hold?* On the same corpus, among positions where Stockfish 18's score is far below material for the side
   with the exposed king, the share of our raw units that comes from safe checks and weak squares, against the share in positions where
   Stockfish 18 does not care. Prediction: clearly higher in the first group. If the shares are equal, the "way in" idea is wrong and a
   higher curve would only add noise.
3. *One process per setting on the collected positions:* a much higher limit with the half point moved so that 400 units cost the same.
   Prediction: 58 after 19...Bd7 goes to -3 or below at depth 10, 18.Kxc2 stays near 0 (the static term cannot see it), game 70 moves the
   wrong way by 0.3 to 1.0. If 58 does not move, the search never reaches the lost king and the explanation fails.
4. *A trace of Stockfish 11 on the two game-70 positions.* It settles whether my hand count there (White's king nearly safe, Black's
   2.3 to 2.8 pawns) is right. If Stockfish 11 shows a large term against b2, game 70 goes back under A.

**B.**
1. *Where do the leaves sit?* For the four positions, the material class and the leader's pawn count at the end of our principal
   variation, and the factor `win_scale_adjust` applies there. Prediction: fewer pawns than at the root and, for 61 and 64, a class with one
   minor each or with 3 pawns or fewer. If the leaves are in the root's class, the scale explains nothing here.
2. *A term dump of ours beside Stockfish 11's trace* (`fen_term_dump.py`, as for game 58) on 64 after 23...Rfe8 and 68 after 20.Bxc6+,
   both at level material. If our static score is already +1, one or two terms will carry it and B is a term question, not a scale question.
3. *The calibration table of the pawn-cap note, restricted to games against Stockfish 18* instead of self-play. Its present form says our
   claims with rooks and minors and 4 or more pawns are fair (1.06, 0.95), which speaks **against** a general queenless optimism at the
   root's material. If the same holds against Stockfish 18, table B's cases are a search matter.

## G. Not settled, and not read

- Not settled: the cause of table B's gaps (C, item 5); whether Stockfish 11's term in game 70 is as I counted it; how much of game 58's
  gap is the limit and how much the onset (they were not separated); whether the 1,200-game test of v1's onset form ever finished.
- The hand counts take mobility from Stockfish 11's tables by counting squares; an error of one or two squares moves a king by 20 to 40
  units, which does not change any conclusion above.
- Not read: Stockfish 8's code (form from the history report); Stockfish 11 `endgame.cpp` and `passed`; Ethereal's piece loops beyond the
  king-safety lines, its `evaluatePassed`; Weiss's `git show HEAD` (only v2.0); Texel's `endGameEval.cpp` and `parameters.cpp` values
  (taken from the history report); Koivisto's and Berserk's logs (code only, one release each); Berserk's `endgame.c`; our `LAZY-EVAL.md`,
  `threats_mp`, `mobility_mp`, `px_counts` values, `kfl` and `kprot` values beyond the shelter cells; the v1 king-safety code.
- Ethereal was worked by hand only for game 58 after 19...Bd7 and game 70 after 19.Bd4.
