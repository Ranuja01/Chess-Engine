# Who saw it first: our score and the opponent's score in the same games (2026-12-31)

## Summary
- **Overall we are not late.** Over 831 decided games (309 lost, 522 won) we see the result +0.2 plies after the opponent [-0.4, +0.9] once forced-move scores
  are set aside (+0.5 [-0.1, +1.1] with them). What both engines share is larger: the winner sees it about 4 plies before the loser, whoever it is.
- **Where we are late: positions with few pieces.** +3.6 plies [+2.3, +5.0], against both opponents (+2.5 and +5.3), under both rules; rook endings, minor piece
  endings and pawns on one flank are the same finding in smaller samples. With queens off +2.5 [+1.4, +3.5] under the main rule only.
- **Where we are first: most pieces on** (-2.2 [-3.3, -1.2], both opponents, both rules) and queens on (-1.1). In locked and cramped middlegames our score leads
  Stockfish 1.1 by 20 to 30 moves (five games read).
- **It is not depth.** The gap does not follow the depth difference (correlation -0.05 and +0.07), and inside the few-piece positions we are just as late when we
  are deeper than usual. But our depth lead itself is gone there: 3 to 4 plies deeper than Stockfish with pieces on, level with few pieces.
- **The reading says why.** In 9 of the 15 lost games with the largest gap the opinions parted only in the last phase: our score sat at -1.6 to -2.9 in an ending a
  piece, an exchange or three pawns down that the opponent scored +4 to +8. That is the evaluation's scaling for few pieces and few pawns, not the search.
  In 4 games our search held 0.00 (a repetition it hoped for) against +2 to +6.
- **Not confirmed:** exposed kings (21 lost games with the label, late -0.3 [-2.4, +2.0]; two of the read games fit), opposite bishops (33 games in all).
- **Next:** evaluation first, and the low-material scaling first of all; cheapest check in section 7.
- A side finding about the tool chain: a forced move is played at depth 3 in 0.000 s and prints a score that can be pawns away from the search before it.


## 1. The rules, written before any result was read

**Data.** `E:\chess_data\r366\a1.1_s*.pgn` (gen 7.15 against Stockfish 1.1) and `a1.5.1_s*.pgn` (against Stockfish 1.5.1), 60+0.6. Every searched move
carries the mover's own score, depth, time and nodes. Games without a result are left out. Tool: `diagnostics/who_saw_it_first.py`.

**One scale.** For each match and each engine a curve is fitted from that engine's own score to OUR result of the game (0, 1/2, 1): per stage of the game
(the four stages of `score_vs_result.py`) a level and two slopes (below and above 1.5 pawns; scores cut at 8 pawns, a mate counts as 8), plus the colour.
Because the level is fitted per match, a score of 0.00 against Stockfish 1.1 means "about 70% for us" for both engines. From here on an engine's opinion is
this **expected result for us**, called E; centipawns are not compared. An engine's opinion stands until its next move.

**The turn.** Let `base` be our result over the whole match, in log odds. A lost game is **seen** by an engine from the first of its moves after which its E
stays at or below `base - 1.5` (log odds) until the game ends. A won game likewise with `base + 1.5`, staying at or above. (Against 1.5.1 that is about 19%
and 81%; against 1.1 about 34% and 91%.) An engine whose last opinion is not past the line never saw it; those games are counted and left out of the gaps.

**Who saw it first.** `gap` = the ply at which we saw it minus the ply at which they saw it. Plus = they were first. The two engines never speak on the same
ply, so a gap is odd and ±1 means "together". Means are taken of gaps cut at ±24 plies; "clearly first" means 6 plies (three moves) or more.
**The moment** of a game is the ply at which the first of the two saw it; stage, depths and kinds are read there.

**The control.** The engine that is winning may simply see it first, whoever it is. So:
- `late` = (mean gap in lost games + mean gap in won games) / 2: how many plies WE are behind, whichever way the game goes. This is the number that counts.
- `winner first` = (mean gap in lost games − mean gap in won games) / 2: what both engines share. It says nothing about us.
A kind of position counts as "we are late there" only if `late` is above zero with its range (95%, opening pairs drawn again as whole units) in at least the
main rule and one alternative, and has the same sign against both opponents.

**Alternatives, to show the answer does not hang on the rule.** (a) lines at 1.0 and 2.0 log odds instead of 1.5; (b) "first time past the line" instead of
"past it for good"; (c) no events at all: over every position of every game, whose E was nearer the result (mean squared error of E, ours minus theirs;
plus = we were further off). (c) uses draws too and needs no definition of a turn.

**Draws.** A draw that an engine "believed won" (or lost): its E past the won (lost) line on three of its moves in a row. Own table, not mixed with the gaps.

**Depth.** Depths of two engines are not the same thing, so the depth difference (ours − theirs at the moment) is read against its middle value for that
match and stage: "we were 2 or more shallower than usual", "usual", "2 or more deeper than usual".

**Labels tried.** 4 stages, queens on/off, 3 depth classes, and the kinds of `score_vs_result.py`: 10 that one side has (read twice: we have it, they have
it) and 14 shared ones, "queens off" being one of these. 42 in all (the first draft of this line said 41: a miscount, the list is unchanged). With 42 labels about two will pass a 95% range by chance.

**Which games are read by eye.** The 15 lost games with the largest gap under the main rule (we latest), and the 5 won games with the most negative gap
(the other side latest). No other picking.

**What I expect** (from the two audits and the owner's games; written before the run):

| where | expected | why |
|---|---|---|
| all games | `late` between 0 and +3 plies; Stockfish 1.5.1 more than 1.1 | we search about as deep; our eval is the younger one |
| our king exposed (in the centre without castling, or off its home ranks) | we are late | eval audit F1, F2: the king pays little, danger starts late |
| queens on, most pieces on | we are late | the same |
| queens off, endings | we are late in losses AND believe draws won more often than they do | eval audit: nothing lowers the sum in queenless endings; games 61, 64 |
| opposite bishops only | we believe drawn games won | eval audit F3: scaled up by 25% with four pawns |
| passed pawns for the other side | no expectation | the blockade term is blind both ways |
| we are deeper than usual | not late | if depth explains it, the gap should follow the depth difference |

## 2. The fit
1,191 games were read (600 against Stockfish 1.1, all 591 finished games against 1.5.1), 160,587 searched moves, none left out.
Result for us: 69.6% (337 won, 161 drawn, 102 lost) and 48.1% (185, 199, 207).

Expected result for us (%) at a score seen from OUR side, colours averaged. `slope` = log odds per pawn below and above 1.5 pawns.

| match | stage | engine | -3.0 | -1.5 | -0.5 | 0.0 | +0.5 | +1.5 | +3.0 | slope below | slope above | middle depth, ours / theirs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.1 | few pieces | we | 14 | 38 | 44 | 47 | 50 | 56 | 83 | 0.23 | 0.89 | 19 / 19 |
| 1.1 | few pieces | they | 16 | 38 | 48 | 53 | 58 | 67 | 87 | 0.40 | 0.78 | |
| 1.1 | ending | we | 8 | 27 | 41 | 49 | 57 | 72 | 91 | 0.64 | 0.95 | 17 / 15 |
| 1.1 | ending | they | 16 | 40 | 54 | 61 | 68 | 79 | 93 | 0.57 | 0.85 | |
| 1.1 | middlegame | we | 2 | 17 | 39 | 53 | 66 | 86 | 98 | 1.13 | 1.54 | 18 / 14 |
| 1.1 | middlegame | they | 13 | 42 | 62 | 72 | 79 | 90 | 98 | 0.83 | 1.04 | |
| 1.1 | most pieces on | we | 1 | 19 | 46 | 62 | 76 | 92 | 100 | 1.31 | 2.16 | 17 / 14 |
| 1.1 | most pieces on | they | 29 | 36 | 65 | 77 | 86 | 95 | 97 | 1.21 | 0.20 | |
| 1.5.1 | few pieces | we | 15 | 36 | 42 | 45 | 48 | 54 | 79 | 0.25 | 0.78 | 19 / 19 |
| 1.5.1 | few pieces | they | 15 | 42 | 48 | 51 | 54 | 60 | 86 | 0.24 | 0.94 | |
| 1.5.1 | ending | we | 5 | 14 | 29 | 39 | 50 | 71 | 88 | 0.91 | 0.75 | 17 / 15 |
| 1.5.1 | ending | they | 8 | 24 | 41 | 51 | 60 | 77 | 93 | 0.78 | 0.88 | |
| 1.5.1 | middlegame | we | 3 | 15 | 32 | 43 | 55 | 76 | 95 | 0.96 | 1.15 | 17 / 14 |
| 1.5.1 | middlegame | they | 9 | 29 | 48 | 58 | 67 | 82 | 95 | 0.81 | 0.96 | |
| 1.5.1 | most pieces on | we | 3 | 12 | 30 | 44 | 58 | 82 | 95 | 1.16 | 0.97 | 16 / 13 |
| 1.5.1 | most pieces on | they | 5 | 26 | 45 | 56 | 66 | 81 | 97 | 0.84 | 1.26 | |

What it shows.
- With pieces on, a pawn of ours is worth 1.2 to 1.4 pawns of Stockfish's (slopes 1.13 against 0.83, 0.96 against 0.81). Centipawns could not have been compared.
- **With few pieces a score inside 1.5 pawns says almost nothing, for either engine:** from -1.5 to +1.5 the expected result moves from about 37% to about 56%.
  Above 1.5 it counts again. The endgame score is the weakest instrument both engines have.
- At 0.00 the two engines do not mean the same thing: in the middlegame against 1.1 we score 72% when Stockfish says 0.00 and 53% when we say 0.00. Our
  score already knows that we are the stronger side; theirs does not. The fit takes this out, which is what it is for.
- Does the fit hold? Positions grouped by fitted expectation, fitted % / real %: against 1.1 we 2/1, 18/16, 34/36, 51/51, 67/67, 82/83, 97/97 and they
  2/1, 18/24, 33/35, 53/52, 68/68, 82/81, 97/98; against 1.5.1 we 3/1, 18/13, 35/36, 49/52, 67/64, 82/78, 97/95 and they 2/2, 18/19, 33/35, 51/51, 66/66,
  82/83, 98/97. Within 6 points everywhere. The largest misses are ours against 1.5.1 (18/13 and 82/78): there our score is a little less sure than it should
  be on the losing side and a little too sure on the winning side.
- The lines for "seen" came out at 34% and 91% against 1.1, and 17% and 81% against 1.5.1.

## 3. Who saw it first
gap = our ply minus theirs; `they +6` = share of games in which they were first by 6 plies or more. Every decided game was seen by both engines under every rule.

| rule | match | lost | mean gap | middle | they +6 | we +6 | won | mean gap | middle | they +6 | we +6 | **late** | range | winner first |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| for good, 1.5 (main) | 1.1 | 102 | +4.4 | +1 | 31% | 11% | 337 | -4.7 | -3 | 8% | 35% | **-0.2** | [-1.2, +0.8] | +4.5 |
| | 1.5.1 | 207 | +5.4 | +3 | 31% | 4% | 185 | -2.7 | -3 | 16% | 30% | **+1.4** | [+0.4, +2.3] | +4.0 |
| | both | 309 | +5.1 | +3 | 31% | 6% | 522 | -4.0 | -3 | 11% | 33% | **+0.5** | [-0.1, +1.1] | +4.5 |
| for good, 1.0 | both | 309 | +3.1 | +1 | 27% | 13% | 522 | -4.3 | -3 | 10% | 34% | -0.6 | [-1.3, +0.1] | +3.7 |
| for good, 2.0 | 1.1 | 102 | +3.3 | +1 | 33% | 17% | 337 | -3.9 | -3 | 8% | 31% | -0.3 | [-1.4, +0.9] | +3.6 |
| | 1.5.1 | 207 | +6.9 | +5 | 39% | 7% | 185 | +0.3 | -1 | 22% | 17% | +3.6 | [+2.6, +4.5] | +3.3 |
| | both | 309 | +5.7 | +3 | 37% | 10% | 522 | -2.4 | -1 | 13% | 26% | +1.7 | [+1.0, +2.4] | +4.1 |
| first time, 1.5 | 1.1 | 102 | -1.1 | -1 | 17% | 22% | 337 | -3.8 | -3 | 9% | 32% | -2.4 | [-3.5, -1.4] | +1.3 |
| | 1.5.1 | 207 | +1.5 | +1 | 21% | 13% | 185 | -4.1 | -3 | 11% | 34% | -1.3 | [-2.3, -0.4] | +2.8 |
| | both | 309 | +0.7 | +1 | 19% | 16% | 522 | -3.9 | -3 | 10% | 33% | -1.6 | [-2.2, -1.1] | +2.3 |
| first time, 1.0 | both | 309 | -2.1 | -1 | 16% | 29% | 522 | -3.0 | -3 | 16% | 34% | -2.6 | [-3.3, -1.8] | +0.4 |
| first time, 2.0 | both | 309 | +2.2 | +1 | 21% | 15% | 522 | -3.9 | -3 | 9% | 31% | -0.8 | [-1.6, -0.2] | +3.0 |
| for good, 1.5, no forced-move scores (added, section 5) | both | 309 | +4.6 | | | | 522 | -4.1 | | | | **+0.2** | [-0.4, +0.9] | +4.4 |

Reading.
- In lost games the opponent is first by 5 plies and is clearly first in 31% of them. Taken alone that looks like "they see it before us". The won games
  say the same of them: we are first by 4 plies and clearly first in 33%. **The winner sees it first, by about four plies, and that is nearly all there is.**
- What is left for us is between -2.6 and +1.7 plies depending on the rule, and changes sign with the rule. "For good" counts an engine as late when its score
  comes back over the line once; "first time" counts it as early when it dips once. We dip first and we come back more often. So: **no general lateness, and
  a score that wobbles more than theirs near the line.**
- The one cell that stands out is Stockfish 1.5.1 at the strict line (+3.6 [+2.6, +4.5]): in the games we lose to it, our score takes longer to go from "bad" to
  "lost for certain". Section 5 shows where that comes from.
- Both opinions around the moment (mean expected result for us, %; plies from the moment), main rule:

| | -16 | -12 | -8 | -4 | -2 | 0 | +2 | +4 | +8 | +12 |
|---|---|---|---|---|---|---|---|---|---|---|
| lost games, we | 42 | 41 | 38 | 35 | 33 | 28 | 22 | 18 | 13 | 11 |
| lost games, they | 43 | 41 | 37 | 33 | 31 | 20 | 17 | 14 | 11 | 9 |
| won games, we | 70 | 73 | 76 | 80 | 81 | 88 | 91 | 93 | 95 | 96 |
| won games, they | 68 | 69 | 71 | 74 | 75 | 81 | 84 | 88 | 92 | 94 |

  Sixteen plies before the moment the two engines agree within 2 points in both directions. In lost games they run 2 points ahead of us from ply -4 and 2 to 8
  points ahead after the moment; in won games we run 4 to 7 points ahead of them from ply -12. The won side of this picture is larger than the lost side.
- By the third measure (c), which needs no turn: over all positions our expectation is nearer the result than theirs, squared error x1000 **-2.0 [-3.9, -0.1]**
  (against 1.1 -4.3 [-6.7, -2.2], against 1.5.1 +0.3 [-2.8, +3.6]). By result against 1.5.1: lost -1.0 [-5.4, +3.9], **drawn +5.4 [+2.3, +8.6]**, won -6.9
  [-16.6, +0.5]. Against 1.5.1 we are the worse judge of the games that end drawn.

## 4. By stage, depth and kind
42 labels. `late` under the main rule with its range, per opponent, under "first time", and the squared error over all positions of the kind (x1000, plus = we
further from the result). A label is marked only if it passes the rule of section 1. Labels with fewer than 10 lost or 10 won games are left out of this table
(they are in the tool's output): pawn ending (2 / 2), opposite bishops only (0 / 2), queen ending (9 / 3), queen against pieces, king off its home ranks,
they: king in the centre (9 / 20), they: a piece against pawns (10 / 9), fifty-move count (9 / 8).

| kind at the moment | lost | gap | won | gap | late | range | vs 1.1 | vs 1.5.1 | first time | range | error | range | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | 309 | +5.1 | 522 | -4.0 | +0.5 | [-0.1, +1.2] | -0.2 | +1.4 | -1.6 | [-2.3, -0.9] | -2.0 | [-3.9, -0.1] | |
| **few pieces** | 37 | +7.1 | 86 | +1.0 | **+4.1** | [+2.6, +5.6] | +2.5 | +5.9 | +4.0 | [+2.3, +6.2] | +3.8 | [+0.4, +7.5] | late |
| ending | 111 | +6.4 | 136 | -4.2 | +1.1 | [-0.1, +2.3] | +1.1 | +1.4 | -0.8 | [-2.1, +0.5] | +0.1 | [-1.9, +2.2] | |
| middlegame | 80 | +5.8 | 116 | -4.4 | +0.7 | [-0.7, +2.1] | -0.7 | +2.1 | -2.7 | [-3.8, -1.3] | -6.3 | [-13.3, -0.6] | |
| **most pieces on** | 81 | +1.6 | 184 | -5.9 | **-2.1** | [-3.2, -1.1] | -2.2 | -1.9 | -2.1 | [-3.2, -1.0] | -6.3 | [-10.0, -3.3] | early |
| **queens on** | 189 | +3.2 | 334 | -5.0 | **-0.9** | [-1.7, -0.1] | -1.2 | -0.3 | -2.0 | [-2.8, -1.2] | -3.7 | [-7.2, -0.7] | early |
| queens off | 120 | +8.1 | 188 | -2.2 | +2.9 | [+1.9, +3.9] | +1.9 | +3.8 | -0.4 | [-1.6, +0.7] | +0.1 | [-2.0, +2.3] | main rule only |
| we 2+ shallower than usual | 45 | +7.1 | 91 | -5.6 | +0.7 | [-1.1, +2.8] | +3.9 | -0.5 | -0.9 | [-2.5, +0.6] | +1.5 | [-1.2, +4.2] | |
| depth as usual | 170 | +4.7 | 291 | -3.7 | +0.5 | [-0.5, +1.4] | -1.2 | +2.5 | -2.0 | [-3.0, -1.1] | -3.4 | [-5.2, -1.6] | |
| we 2+ deeper than usual | 94 | +4.9 | 139 | -3.5 | +0.7 | [-0.5, +1.9] | +0.3 | +0.9 | -1.1 | [-2.4, -0.0] | -2.1 | [-5.2, +0.6] | |
| **rook ending** | 15 | +5.1 | 33 | +2.6 | **+3.9** | [+2.1, +5.8] | +4.4 | +4.6 | +3.3 | [+1.4, +5.9] | +2.7 | [-0.1, +5.9] | late |
| **minor piece ending** | 16 | +8.5 | 35 | -0.1 | **+4.2** | [+1.6, +6.7] | +1.3 | +6.6 | +4.3 | [+0.7, +7.6] | +5.1 | [-3.7, +14.7] | late |
| **pawns on one flank** | 10 | +9.0 | 30 | +2.1 | **+5.6** | [+1.7, +9.4] | +3.9 | +8.6 | +2.7 | [+0.7, +4.9] | +3.9 | [-0.7, +9.1] | late |
| rook and minor ending | 74 | +8.6 | 101 | -4.0 | +2.3 | [+0.9, +3.9] | +2.7 | +2.2 | -1.5 | [-3.1, -0.0] | -0.6 | [-2.6, +1.4] | main rule only |
| centre cleared | 70 | +7.0 | 91 | -1.8 | +2.6 | [+1.2, +4.1] | +1.4 | +2.9 | -0.3 | [-1.6, +1.2] | +3.7 | [+1.5, +6.5] | main rule only |
| centre open | 120 | +6.3 | 178 | -2.7 | +1.8 | [+0.7, +2.8] | +1.8 | +2.8 | +0.5 | [-0.5, +1.5] | -0.9 | [-3.2, +1.3] | main rule only |
| centre in tension | 11 | -0.4 | 37 | -5.3 | -2.8 | [-6.3, +0.9] | +0.2 | -5.2 | -1.3 | [-3.6, +1.1] | -5.0 | [-10.5, +0.2] | |
| centre locked | 10 | +4.6 | 36 | -7.9 | -1.7 | [-5.2, +2.5] | -3.1 | +3.8 | -3.8 | [-6.3, -0.9] | -19.1 | [-46.0, -4.1] | |
| kings on opposite wings | 18 | +3.4 | 28 | -4.0 | -0.3 | [-2.9, +2.9] | +1.0 | -0.9 | -0.8 | [-3.2, +1.5] | -0.8 | [-8.6, +5.6] | |
| we: bishop pair | 35 | +3.8 | 57 | -7.2 | -1.7 | [-3.7, +0.6] | -1.6 | -1.5 | -2.2 | [-4.1, -0.6] | -0.9 | [-8.4, +6.2] | |
| they: bishop pair | 26 | +4.2 | 31 | -6.8 | -1.3 | [-3.7, +1.2] | -3.4 | +1.0 | -2.4 | [-5.5, +0.8] | -9.4 | [-16.7, -2.7] | |
| we: more passed pawns | 31 | +7.1 | 92 | -3.7 | +1.7 | [-0.1, +3.6] | -0.2 | +3.6 | -0.8 | [-2.5, +1.0] | +0.1 | [-2.5, +2.8] | |
| they: more passed pawns | 136 | +5.9 | 147 | -3.5 | +1.2 | [+0.1, +2.3] | +1.3 | +1.4 | -0.6 | [-1.8, +0.6] | -0.8 | [-3.9, +2.1] | main rule only |
| we: a passed pawn on the 6th or 7th | 22 | +10.1 | 74 | -3.4 | +3.3 | [+0.9, +6.2] | +1.6 | +4.3 | +1.2 | [-0.5, +3.3] | +0.3 | [-2.2, +2.9] | main rule only |
| they: a passed pawn on the 6th or 7th | 45 | +4.4 | 28 | -1.0 | +1.7 | [-0.5, +4.4] | +1.6 | +1.5 | +0.2 | [-2.5, +2.8] | +1.9 | [-4.4, +7.5] | |
| they: rook against a minor | 48 | +7.3 | 47 | -4.3 | +1.5 | [-0.5, +3.5] | +1.0 | +2.2 | -0.1 | [-1.7, +1.8] | -3.7 | [-22.0, +8.9] | |
| we: a piece against pawns | 11 | +2.5 | 41 | -3.0 | -0.3 | [-2.6, +2.0] | +0.3 | +0.7 | -0.1 | [-2.7, +2.7] | -0.9 | [-9.7, +6.0] | |
| we: ahead in material | 36 | +4.9 | 154 | -1.3 | +1.8 | [+0.4, +3.3] | +0.8 | +4.1 | +0.4 | [-1.1, +1.8] | +1.3 | [-1.7, +4.4] | main rule only |
| they: ahead in material | 184 | +6.0 | 150 | -5.8 | +0.1 | [-1.0, +1.1] | -0.6 | +0.7 | -1.7 | [-2.8, -0.6] | -3.0 | [-7.4, +0.7] | |
| we: more isolated pawns | 74 | +5.1 | 192 | -5.3 | -0.1 | [-1.4, +1.2] | -1.6 | +1.7 | -2.4 | [-3.6, -1.3] | -3.8 | [-6.3, -1.1] | |
| they: more isolated pawns | 128 | +4.5 | 143 | -2.7 | +0.9 | [-0.1, +1.9] | +0.5 | +1.2 | -0.0 | [-1.1, +1.2] | -1.1 | [-6.1, +2.7] | |
| we: king in the centre, cannot castle | 21 | +3.1 | 10 | -3.8 | -0.3 | [-2.4, +2.0] | -1.7 | +0.9 | -4.9 | [-8.3, -1.5] | -3.6 | [-12.1, +5.0] | |

Reading.
- Six labels pass the rule, four late and two early; by chance fewer than one would (each must pass two rules and agree across two opponents). The four late
  ones are one finding, not four: rook endings, minor piece endings and one-flank pawns are mostly inside "few pieces".
- The sign turns with the amount of material, in order: most pieces on -2.1, middlegame +0.7, ending +1.1, few pieces +4.1. In few-piece positions even the
  won games have a plus gap (+1.0): there the loser sees our win before we do. Nowhere else is that so.
- **Depth.** Three classes of depth difference give +0.7, +0.5, +0.7: no slope. The correlation of the gap with the depth difference is -0.05 in lost games
  (309) and +0.07 in won games (521). In lost games where they were clearly first we were +0.7 plies deeper than usual, not shallower. Inside few-piece
  positions: as usual +5.4 (7 lost / 41 won), we deeper +3.9 (29 / 35). Inside queens off: shallower +2.3, usual +3.8, deeper +2.5.
  What does change with material is the depth itself (section 2): we are 3 to 4 plies deeper than Stockfish with pieces on, 2 deeper in endings and **level
  with few pieces** (19 / 19). Whether their search gains more from few pieces or ours gains less, this data cannot say; it is a search fact to look into, but
  the lateness does not follow it game by game.
- The exposed-king labels show nothing (our king in the centre: 21 lost games, -0.3 [-2.4, +2.0]; under "first time" we are even early, -4.9). The labels are
  read at one ply per game, which is a thin net for a king that is exposed for ten moves; see the reading below.
- Locked centre: the largest error in our favour (-19.1 [-46.0, -4.1]); the gap agrees in sign but not clearly. Matches the won games read in section 5.

**Draws that an engine believed decided** (three of its moves in a row past the line):

| match | draws | believed won for us: we | they | both | believed lost for us: we | they | both |
|---|---|---|---|---|---|---|---|
| 1.1 | 161 | 18 | 14 | 11 | 44 | 39 | 34 |
| 1.5.1 | 199 | 29 | 23 | 15 | 22 | 25 | 18 |

We believed 47 drawn games won; the opponents believed 37 of their drawn games lost. Counting only the games where one engine believed it alone: 21 we, 11
they (a coin would give a split this uneven about one time in nine). Of our 47, 15 began with queens off and 21 in an ending or with few pieces; one with
opposite bishops. On the losing side the two engines are level (66 and 64). So the expectation "we believe draws won more often" has the right sign and is not
shown; it agrees with the drawn-game error against 1.5.1 in section 3.

## 5. The games read
Picked by the rule of section 1. "we" and "they" give score / depth, each from its own side. I had no engine: every chess reason below is my reading of the
position and of the two score lines, and where it says *unsure* I could be wrong about who was right.

**What the picking rule did.** It ranks by the gap, and the largest gaps come from the END of games: in 9 of the 15 the two engines agreed at the moment (both
under 25%), and our "seeing it" was put off 40 to 110 plies because our score stayed just short of the line, or came back to it once. Three things did that:
1. **A stuck score in a lost ending**, -1.6 to -2.9 from us against +4 to +8 from them (#1, #8, #9, #10, #11, #12, #13, #14).
2. **A 0.00 late in a lost game** at full depth (#2 at depth 27, #4 and #7 at depth 17), taken back one or two moves later.
3. **A forced move.** With one legal move our engine answers in 0.000 s from a depth-3 search and prints that score: +0.06 a move after -2.98 and a move
   before -10.80 (#6), -1.68, -2.62, -2.41, -1.44 in #3, #5, #12, #15. Of our 80,248 searched moves 335 come from a search under depth 6; Stockfish 1.1 has none, 1.5.1 has 48. The move itself is forced, so no
   strength is lost; the score is wrong, and it can delay an adjudication and it misleads tools like this one. Taking these opinions out (the last line of the
   table in section 3, added after the reading) changes little: few pieces +3.6 [+2.3, +5.0], most pieces on -2.2 [-3.3, -1.2], queens off +2.5 [+1.4, +3.5].

**Lost games, we latest** (FEN at the position named in the line):

| # | game | FEN | we | they | the chess reason in one line |
|---|---|---|---|---|---|
| 1 | 1.5.1 s36654 r45 | `8/8/R7/4k1B1/8/1K6/5n2/8 b - - 2 87` | -2.78/15 | +8.36/16 | Rook and bishop against knight, no pawns: a win in general. We score it under three pawns, and had been exchange-down at -1.3 to -1.9 since move 29. |
| 2 | 1.1 s30403 r20 | `8/5bpk/1R6/6P1/3K4/8/8/8 w - - 4 93` | 0.00/27 | +3.22/23 | Rook and pawn against bishop and pawn on one file: we call it a fortress at depth 27 and lose it. Parted at move 45 (`8/6pk/2B3b1/RP6/3R2Pr/8/1r6/6K1 w`, -0.88 against +2.05), a pawn down with their passed b-pawn. *Unsure* whether the ending was lost before our play. |
| 3 | 1.1 s30402 r17 | `4rrk1/2Q2ppp/p4n2/P2p1q2/8/1R3BP1/5P2/1R4K1 b - - 7 50` | -1.18/16 | +2.80/13 | Two pawns down, we count the doubled rooks on the b-file and bishop against knight as worth most of one. |
| 4 | 1.1 s30405 r14 | `q2r2k1/4br1p/2R1Q1p1/1p1nP2P/5P2/1N1p2P1/3N1B2/6K1 b - - 0 50` | 0.00/13 | +2.66/12 | Exchange down with their passed pawn on d3; our queen pins the rook on f7 and the search holds a repetition for three moves that is not there. Again 0.00/17 at move 87 against +6.05. |
| 5 | 1.5.1 s36656 r28 | `q5r1/4kp2/4p3/1p1n1Q2/p1pP4/2P5/5PPP/2R1R1K1 w - - 7 32` | -0.07/14 | +1.37/11 | **Our king on e7** in front of queen and two rooks, exchange down; we trust the pawn mass a4, b5, c4. Two moves later -1.58. |
| 6 | 1.5.1 s36654 r19 | `5rk1/2B2pp1/4p2p/P1pb4/3b1PP1/3Br2P/2P4K/1R1R4 w - - 1 31` | +0.00/17 | +0.52/14 | Their a-pawn: 32. c4 pulls our bishop off the long diagonal and a7 follows. They saw it one move before us (+1.33 against 0.00); a tactic, two plies. The 59-ply gap is the forced-move score at the end. |
| 7 | 1.1 s30401 r7 | `r2r1bk1/pp3pp1/q3pP1p/2p1P3/4N1Pn/1PNn3P/P3Q2K/2BR1R2 b - - 2 26` | -0.88/16 | +2.47/13 | **Our king on h2** behind pawns pushed to g4 and f6, a pawn down, their knight on d3: we pay ourselves for the attack. 0.00/17 at move 54 against +6.54. |
| 8 | 1.5.1 s36655 r5 | `8/8/8/3kP3/3P2R1/8/3K2P1/r7 b - - 6 66` | -2.79/20 | +4.16/19 | **Rook ending three pawns down, scored -2.8.** Earlier (`6k1/2P2p1p/6p1/8/3P2QP/4PKR1/r4rPq/4R3 w`) our attack on their king against their pawn on c7: -1.1 against +2.2. |
| 9 | 1.5.1 s36655 r20 | `1r4B1/8/4nk2/8/8/4K1P1/8/8 w - - 4 87` | -2.83/14 | +7.91/16 | Rook and knight against bishop and pawn. No parting before: at move 59 both said lost. |
| 10 | 1.5.1 s36655 r23 | `3QK3/6p1/8/6k1/6p1/8/7r/8 b - - 0 58` | -1.61/17 | +3.79/14 | **Queen against rook and two pawns, scored -1.6.** Parted at move 31 (`2nR4/p4ppk/8/B5p1/2P5/8/5PPP/1r3K2 w`, -1.0 against +2.3): our knight tied to c8, their passed c-pawn. |
| 11 | 1.5.1 s36654 r18 | `8/6p1/6k1/3N2R1/5P1p/1K6/7P/2r5 b - - 3 73` | -2.77/14 | +4.88/15 | **A clean knight down with rooks on, pawns on one flank, scored -2.8.** |
| 12 | 1.5.1 s36656 r42 | `3k4/3b2b1/8/2p5/1pP1N3/1K6/8/3B4 b - - 1 50` | -1.44/17 | +2.90/18 | Bishop and knight against two bishops and a protected passed pawn, a pawn down: we 36%, they 17%, for 25 moves. They needed the 50th move of the count to make progress. |
| 13 | 1.1 s30403 r25 | `8/7k/5qp1/7p/7P/PP2B1P1/2r2P2/K2Q4 w - - 11 65` | 0.00/21 | +2.00/15 | Rook against bishop and three pawns; we count on checks against the king on a1, 65. Bd4 ends them and two connected passed pawns remain. 0.00 from us on four moves. |
| 14 | 1.5.1 s36652 r2 | `8/6k1/8/5K1P/1p5P/1P1N4/n7/8 b - - 0 84` | -2.92/25 | +3.75/24 | Knight ending two pawns down. No parting before. |
| 15 | 1.5.1 s36654 r3 | `5k2/pp6/6p1/2p1n3/2Pr2P1/1P1p1KNP/P4P2/4R3 w - - 3 33` | -2.01/18 | +2.10/16 | No parting: both lost at move 33. Our passed pawn on d3 was blockaded and fell. The gap is a forced-move score. |

**Won games, the other side latest:**

| # | game | FEN | we | they | the chess reason in one line |
|---|---|---|---|---|---|
| 16 | 1.5.1 s36655 r35 | `8/1b2qk1p/2p3p1/1pP2p1P/3Q4/2P3P1/5PBK/8 w - - 1 38` | +2.22/18 | 0.00/16 | Queen and bishop each: their king on f7 is open and our h-pawn is a lever. They say 0.00 and stay short of the line for 30 moves. |
| 17 | 1.1 s30402 r35 | `1rq2nk1/2r1bppp/2p1p3/p1PpP1PP/1P1N1P2/P1Q1N3/6K1/R6R w - - 3 34` | +1.42/15 | +0.49/12 | Locked chain, our space on both wings, their pieces on the back two ranks. They call it better for themselves for 25 more moves. |
| 18 | 1.1 s30403 r19 | `2r3k1/1Q3p1p/3P1p2/4n3/4B3/4P1Pb/qP2PK2/7R b - - 1 25` | +2.49/17 | -1.68/13 | Their king on f2 in the open. Both see it; they stay just short of the line for 25 moves. Little to learn. |
| 19 | 1.1 s30403 r38 | `2r1r1k1/p1qn1pb1/bpn1p1p1/3pP2p/3P1BNP/P4NP1/1P3PB1/R2QR1K1 w - - 0 19` | +1.75/20 | -0.90/14 | 19. Nf6+ and a pawn lands on f6 beside their king; they score the resulting position +0.19 for themselves. |
| 20 | 1.1 s30405 r11 | `4r3/4q1bk/1nb1n1p1/1p1p1p2/1PpPp2p/r1P1P2P/2QNBPPB/RR3NK1 b - - 0 29` | +1.62/19 | 0.00/14 | Locked centre, our a-file and queenside space, their pieces on the first two ranks. |

Against the two audits:

| the audits predict | in the numbers | in the games read |
|---|---|---|
| a king in the centre pays little; king danger starts late (eval F1, F2) | not shown: 21 lost games with the label, late -0.3 [-2.4, +2.0] | #5 and #7 fit exactly (our king on e7 and on h2, we 1.4 to 3 pawns more hopeful). In #16, #18, #19 it is THEIR exposed king that we read first. So we read the other king well and our own too kindly: two games, a lead and no more. |
| queenless endings read too hopeful; class cells and scales at trades (eval F3 and the ending section) | few pieces +3.6 to +4.1, queens off +2.5 to +2.9 (main rule), drawn games against 1.5.1 +5.4 | 9 of 15. But the form is not "too hopeful by half a pawn": it is **too flat**. A lost ending reads -2.8 and a won one reads late too (won games, few pieces: gap +1.0). |
| a blockaded passer is not seen (eval, passer term) | "we: a passed pawn on the 6th or 7th" +3.3 [+0.9, +6.2], main rule only | #15 (our d3 pawn) and #5 (pawn mass trusted). Weak support. |
| opposite bishops scaled up | cannot be shown: 33 games, no decided game turned in one | none |
| trades into pawn endings | cannot be shown: 2 lost, 2 won | none |
| the singular test and the table move (search F1, F2) | nothing here can see them | the four 0.00 scores are a different search matter: a draw by repetition believed and taken back |

## 6. The tool
`diagnostics/who_saw_it_first.py`: `read` (20 s a match, cached in `E:\chess_data\svr\who_a1.1.npz` and `who_a1.5.1.npz`), `report` (5 s), `show`, `selftest`.
Self-test: made-up games with a known turn, the opponent's pawn 1.5 of ours, and a lag of 8 plies planted in one kind of position. Read: +8.8 there
[+8.6, +8.9], +0.7 elsewhere, winner first +0.1, under both rules; the two engines' expectations at the same truth agree within 5 points. So the tool's own
zero is about +0.7 plies, and differences under one ply mean nothing. Runs made on the real games: two reads, three reports, one show.
Added after the first look, and marked as such in the output: the run without forced-move scores, the depth lines, and a count of the other engine's score
when one engine is sure. That last table compares raw pawns across engines and is only good for its two columns "is 0.00" and "depth under 6": where the
winner is sure, our last score was exactly 0.00 in 0.3 to 1.1% of positions (theirs 0.0 to 0.4%) and came from a search under depth 6 in 1 to 4% (theirs 0 to 0.9%).

## 7. Conclusion
**Evaluation or search?** Evaluation, and a narrow part of it. Against these two opponents we are not behind in seeing a game turn; with most pieces on we are
ahead, which is where the search and the middlegame evaluation both work. We are behind where few pieces are left, and there the score lines of the games show
a number that does not move: a piece, an exchange or three pawns down reads -1.6 to -2.9. Depth does not explain it game by game.

In order:
1. **Low-material scaling (evaluation).** The score is too flat once few pieces and few pawns are left, in both directions. Candidates in the code are the ones
   the evaluation audit names: the win-chance scale (`POT_V2_WIN`: base, one-minor and lone-minor cells, the cap) and the endgame class cells.
   *Cheapest check:* no games needed at first. Take from these PGNs every position with few pieces where the opponent's score is +4 or more, ours is above -3,
   and we lost (about 180 positions by the table in section 6), plus the mirror from won games. Print the static evaluation with the scale on and off and the
   cell that fired. If one or two cells account for most of them (my guess from the reading: the leader without pawns, and rook endings), loosen those and play
   one self-play test and the two judges. For the pawnless ones a tablebase count settles who is right without games.
   Size: a guess, 5 to 15 Elo. The lost games were lost before the flat score; the gain is in the moves before, where we trade into such an ending thinking it
   half as bad, or decline to trade into one thinking it half as good.
2. **The 0.00 that is taken back (search).** Four of fifteen read games. *Cheapest check:* run the four positions (#2, #4, #7, #13) at the game's depth and log
   where the root's 0.00 comes from: a repetition inside the line, a stored draw score, or the evaluation. Then count over all our games how often a 0.00 at
   depth 12 or more is followed within three of our moves by -1.5 or worse, against the same count for the opponent. Size unknown.
3. **Our own king (evaluation).** Two read games, no support in the numbers. It stays where the evaluation audit put it; this report adds the two positions
   (#5, #7) as test cases and the observation that we read the opponent's open king well.
4. **Depth with few pieces (search).** Our lead of 3 to 4 plies is gone there. *Cheapest check:* a fixed-time bench on twenty few-piece positions from these
   games against the same on twenty middlegames, depth reached and nodes per second, ours and Stockfish 1.5.1's. It may be only that their search gains more.
5. **The forced-move score (tool chain).** Print the score of the last full search, or search a forced move to a fixed small time. No strength; cleaner
   adjudication and cleaner tools.

**What this data cannot show.**
- Who was right at the moment two scores parted, other than by the final result. No engine was run.
- Whether a late score cost anything. Seeing a loss late costs nothing once it is lost; the cost, if any, is in earlier choices, which this tool does not see.
- Anything about positions that did not occur: opposite bishops (33 games), pawn endings (4 decided), kings off their home ranks (16).
- Anything the two Stockfish versions share with us. They are one family, eighteen years old; a blind spot common to all three is invisible, and a strong
  modern engine might lead us where these two do not.
- The fit is made on the games it is used on, per stage. A bias that covers a whole stage (for example "half a pawn too hopeful in every queenless ending") is
  taken out by the fit and does not appear as lateness. That half pawn is the subject of `SCORE-VS-RESULT-2026-12-31.md`, not of this report.
- 37 lost games turned in few-piece positions. The range says the finding is real; the size (+2.3 to +5.0 plies) is loose.

## Checked afterwards (the coordinator, 2026-12-31)
**The lost depth lead is real, and it goes step by step.** A separate count over 400 games (`a1.1_s30405/6`, `a1.5.1_s36654/5`, moves longer than 0.2 s; phase = 4 per queen, 2 per rook, 1 per minor):

| material | our median depth | theirs | lead | our nodes/s | theirs |
|---|---|---|---|---|---|
| phase 17-24 | 17 | 14 | +3 | 1.32M | 1.41M |
| phase 9-16 | 18 | 14 | +4 | 1.59M | 1.78M |
| phase 5-8 | 17 | 15 | +2 | 1.64M | 2.22M |
| phase 3-4 (a rook each) | 19 | 19 | 0 | 2.00M | 3.17M |
| phase 1-2 | 21 | 23 | -2 | 2.18M | 3.31M |
| pawns only (141 moves) | 25 | 26 | -1 | 2.63M | 3.05M |

- **Speed is one part.** Stockfish searches 2.3 times as many nodes a second with few pieces as with many, we 1.65 times as many. Something in our node does not get cheaper when the pieces go. That is worth
  about half a ply to a ply, not five.
- **The tree is the other part.** Phase 1-2 and pawn endings skip the move-number reductions altogether (`lmr_phase_scale` returns 0, `FIX_LMR_EG 0`: one fixed target from the iteration depth).
  Giving them the common rule lost 19.8 (+-12.5) in October, on the old search and its old evaluation; the register calls that verdict open. But phase 3-8 already has the common rule and loses the lead too, so
  this switch cannot be the whole reason.
- Depth numbers of two engines are not the same unit (the old Stockfish extends passed-pawn pushes and pawn endings). The change along the table says more than any single row.
- **"Late with few pieces" and "no deeper with few pieces" are two separate findings.** The report shows lateness does not follow depth inside a stage. The score side fits F5 of the evaluation audit:
  a leader without pawns keeps only 42% of the lead (rook and bishop against knight: 5.3 pawns of material, we print about -2.8).

**Next checks, in order of cost:** the static evaluation of the few-piece positions with the scale on and off (no games); a speed profile of a rook ending against a middlegame position; nodes per
iteration by phase at a fixed depth, with `FIX_LMR_EG` 0 and 250, on a quiet machine. Games from endgame starts only after that.
