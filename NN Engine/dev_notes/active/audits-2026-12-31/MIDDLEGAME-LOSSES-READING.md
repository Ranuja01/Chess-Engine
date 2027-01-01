# The middlegame losses against Berserk at the slow clock, read game by game (2027-01-01)

## Summary
- **No single cause.** Of 15 lost slow-clock games drawn at random from the 73 that turned with 15 to 26 pieces: 5 slides both engines saw, 4 slides our
  score did not see, 4 missed tactics, 1 trade (a piece given for an attack), 1 bad position out of the book. The forecast "8 or more unseen slides" was wrong.
- **What separates losses from wins is the theme, not the mechanism.** In the 8 control wins the king decides in 5 (main or second label) and pawns in 3;
  in the 15 losses pawns decide in 8 (passed pawns, a weak pawn, a break) and the king in 3. We win by attack and tactics, we lose quiet positions.
  With 15 against 8 games this is a lead, not a result (about 1 in 17 by chance for the king count alone, one-sided).
- **Our score is about 0.45 pawn more hopeful than Berserk's in every game**, won or lost, fast or slow (mechanical count, section 5). It was more hopeful by
  0.3 or more before the turn in 10 of 15 losses and in 8 of 8 wins. So the hopeful score is a constant of the engine and does not mark the losses.
- **The mechanical count over all games says where the fall is.** Per 100 games played, middlegame losses in which our own score jumps by a pawn stay
  the same from 10+0.1 to 60+0.6 (10.0 and 9.3); losses in which it does not jump rise from 9.9 to 15.0. Wins in which Berserk's score jumps fall from
  16.9 to 11.3; wins without fall from 9.2 to 6.7. So at the slow clock Berserk makes fewer one-move errors and we lose more games slowly; our own
  one-move errors are as frequent as before. Each difference is 2.2 to 2.6 standard errors.
- **Not the cause:** the book (1 of 73 and 1 of 199 lost games start 0.7 down), depth (we are no shallower than usual near the turn of lost games).
- **Found after looking, so to be confirmed on new games:** when we are a pawn or more UP at move 24 we score 69.4% at the fast clock (175 games) and 46.7%
  at the slow clock (45 games), and Berserk's own score there says it stands well (our side: +0.49 fast, -0.19 slow). The material we win at the fast clock
  Berserk loses; at the slow clock it gives it. None of the 15 games read is of this kind. Section 6.
- **For the next work:** about two thirds of the losses are matters of judgement in quiet positions (evaluation), one third are moves a search of depth 16
  to 20 should have refused (search). Both stay on the list; the readings do not justify moving all effort to either. Section 8.

## 1. Question, data, rule and expectations (written before any game was opened)

**Question.** `BERSERK-MATCH-READING.md` located the fall from 10+0.1 (T) to 60+0.6 (R) in games that turn with 15 or more pieces on the board. When we
lose such a game at the slow clock, what decides it: a missed tactic, a slow slide our score did not see, a wrong plan or exchange, a pawn-structure or
king-safety decision, or a position already bad out of the book?

**Data.** `E:\chess_data\r370\R_s370201.pgn` to `R_s370203.pgn` (300 games, 60+0.6) and `T_s370101.pgn` to `T_s370104.pgn` (1,000 games, 10+0.1). The fourth R
file was still being written and is not read. Two small scripts in a scratch folder: a walk over the PGN text (no board) for the counts, and python-chess
for the boards of the games that were read. No engine was run, so **no variation in this report was checked by a search**; every line quoted is the line
played in the game.

**Turn.** As in the match reading: the first ply from which the mean of both engines' latest scores (from our side, cut at 8 pawns) stays at least one pawn
on the winner's side until the end. Phase = pieces and pawns on the board at that ply. "Middlegame" = 15 to 26.

**Rule for choosing games (fixed first).** A random draw with a fixed seed (370): 15 of the lost R games that turned with 15 to 26 pieces, 8 of the won R
games of the same kind as the control, and 8 lost T games of the same kind if time allows. A draw, and not "the largest falls", because choosing by the
size of the fall would choose tactics by construction, and the question is what a typical loss looks like.

**Labels (fixed first).** One main label a game, a second if needed.
| label | meaning |
|---|---|
| BOOK | both engines already see 0.7 or more against the later loser in the first four searched moves |
| TACTIC | material is lost by force within a few moves; the loser's score drops by a pawn or more within two of its moves |
| SLIDE-UNSEEN | no forced loss; the winner's score climbs for ten plies or more while the loser's stays near level |
| SLIDE-SEEN | no forced loss; both scores move together, the loser knows and cannot hold |
| KING | the deciding factor is an attack on the king or an exposed king |
| PAWNS | the deciding factor is a passed pawn or a damaged pawn structure |
| TRADE | a voluntary exchange or an imbalance taken on (exchange, piece for pawns, queen for pieces) decides |
| UNCLEAR | none of these can be named with any confidence |

**Expected beforehand.**
| | expectation |
|---|---|
| E1 | of 15 losses, 8 or more are slides that our score did not see (SLIDE-UNSEEN), at most 3 are tactics, at most 2 come from the book |
| E2 | the 8 wins show more tactics than the losses (our lead at short searches is tactical), so SLIDE-UNSEEN is a mark of the losses, not of all games |
| E3 | mechanically, the share of lost middlegame games with a jump (1 pawn within two of our moves) falls from T to R, by about 10 points |
| E4 | in lost games Berserk's score passes the line some plies before ours in both legs, by more in R |

**How sure the readings are.** They are one reader's, from the board, the material count and both engines' scores and depths, without an engine. "Saw" and
"missed" always mean what the printed scores show. The labels TACTIC and BOOK rest on numbers and are firm; the line between SLIDE-SEEN and SLIDE-UNSEEN
is a judgement about a gap of 0.3 to 0.8 pawn between two scores that differ by 0.45 on average anyway, and two or three games could move across it.

**Notation.** Scores are from OUR side for both engines, in pawns, as `ours / theirs`. "bal" is material from our side (pawn 1, minor 3, rook 5, queen 9).
L = lost R game, W = won R game, T = lost T game, in the order of the draw. File and round are given so that a game can be found again.

## 2. The 15 lost slow-clock games

**L1** · s370201 round 26 · White · Nimzo-Indian · turn at ply 50, 24 pieces · **TACTIC, second KING** (firm)
`2br2k1/p3qp1p/1ppr2p1/8/Q2PpN2/P3P1PP/1P3P1K/2RR4 w - - 5 25`. Level material. Our score had stood at +0.5 for twenty plies against Berserk's 0.0 to +0.2.
Here we played 25.g4 (+0.05, depth 17, 3.8 s); Berserk answered 25...Qh4 at -1.28 and after 26.Rd2 Bxg4 was a pawn up with the attack; our score the move
after g4 was -1.23. A one-move error that loosens our own king with the queen away on a4.

**L2** · s370202 round 20 · Black · King's Indian · turn at ply 80, 15 pieces · **SLIDE-SEEN, second PAWNS** (fair)
`3r1r2/pb4k1/1pp1n1p1/3NP3/2P3pP/2P5/P1B5/2KR2R1 w - - 0 35`. No queens, level material, our g-pawns doubled and isolated. Scores -0.6 / -1.1 here and
-0.2 / -0.5 for thirty plies before. The g4 pawn falls (38.Nxg4), then rook and bishop with the e- and h-pawns beat rook and knight. No single bad move found.

**L3** · s370203 round 43 · White · King's Indian, Fianchetto · turn at ply 61, 22 pieces · **SLIDE-SEEN, second PAWNS** (fair)
`6k1/3bppbp/3p1np1/p1rP2B1/1pP1P2N/6PP/P4PBK/2R5 b - - 1 25`. No queens. Black's a- and b-pawns are already on a5 and b4; scores -0.5 / -0.7. We gave a
pawn with 26.e5 dxe5 (-0.49) and got nothing; 31...Nxd6, then 32...a3, 33...b3 and 34...a2 broke through. Both scores fall together from ply 32 on.

**L4** · s370202 round 18 · Black · Sicilian Kan · turn at ply 36, 26 pieces · **BOOK, second PAWNS** (firm)
`rbb1k2r/2qn1ppp/p1p1p3/8/8/N2B4/PPP1QPPP/R1BR2K1 w kq - 4 13`. The first four searched moves read -0.67, -0.78, -1.26, -1.23 (both engines). Split queenside
pawns, bishop on b8, king in the centre. Never better than -0.5 afterwards.

**L5** · s370201 round 17 · White · Sicilian Sveshnikov · turn at ply 104, 15 pieces · **TACTIC, second PAWNS** (fair)
`3R4/1p4k1/4B1p1/P3p2p/4p2P/4BpP1/1rr2P1K/8 w - - 24 51`. Rook and two bishops against two rooks and two pawns more. We read this as +1.0 to +1.6 from
ply 72 to 90; Berserk read +0.5 to +1.0 until ply 81 and 0.00 from ply 89. Here we played 51.Rg8+ at 0.00 (depth 20); after 51...Kh7 Berserk showed
-1.98, we -0.50, and after 52.Kh3 Rxf2 53.Bxf2 Rxf2 we have rook and bishop against a rook on our second rank and three pawns more, two of them on
e4 and f3 (Berserk -3.28, we -2.13). A check played as a draw that lost; whether the draw was still there a move earlier was not checked.

**L6** · s370203 round 46 · Black · English · turn at ply 83, 19 pieces · **SLIDE-UNSEEN, second KING** (fair)
`3r2rk/4q3/7p/p4Bb1/P1b1Pp2/2N4Q/1P4RP/6RK b - - 1 40`. A pawn down, our king on h8 on the open g- and h-files with queens on. From ply 40 to 82 Berserk
reads -1.2 to -2.2 and we read -0.1 to -1.0 (at 41...Qc6: -0.07 against -2.22). Then 43.Qf3 and 44.Nb5 and our score drops to -2.50 in one move.

**L7** · s370201 round 30 · Black · Nimzo-Indian · turn at ply 42, 24 pieces · **TACTIC, second TRADE** (fair)
`2rqr1k1/5pp1/1pb1pn1p/3p4/2PP1B2/pP5P/P3BPP1/Q1R1R1K1 b - - 0 19`. Level. We played 19...Ne4 (-0.02, depth 17); after 20.cxd5 exd5 21.Ba6 the rook on c8
is hit, we answered 21...Qh4 (-0.70) and gave the exchange (22.Bg3 Qf6 23.Bxc8). Berserk -0.99 at 21.Ba6 and -1.83 a move later; we reached -1.9 eight plies on.

**L8** · s370201 round 3 · White · King's Indian · turn at ply 76, 20 pieces · **TACTIC, second PAWNS** (firm)
`4r1k1/q3r2p/PR1p2p1/2pPb1P1/1pP5/4BR1Q/6P1/6K1 w - - 1 39`. Level material, our own a-pawn on a6, Black's passed pawn on b4. We played 39.Rc6 (-0.48,
depth 19), 39...b3, and then `4r1k1/q3r2p/P1Rp2p1/2pPb1P1/2P5/1p2BR1Q/6P1/6K1 w - - 0 40`: 40.Bf2 at **-0.56, depth 20, 6.8 s**; 40...b2 and Berserk shows
**-10.66 at depth 19**. We show -1.61 one move later, -3.25 after that, and the game ends at ply 89. The most telling position of the set: a passed pawn two
squares from queening that our search at depth 20 does not count.

**L9** · s370203 round 20 · White · Bogo-Indian · turn at ply 103, 17 pieces · **SLIDE-UNSEEN, second PAWNS** (weak)
`r5k1/5p1p/1p1N2p1/2nPp3/4P3/5QP1/3R2KP/q7 b - - 3 46`. Queen, rook and knight each; we are a pawn down with a knight on d6 in front of our passed pawn on d5. From ply
64 to 89 both engines read about -0.4; in the twelve plies before the turn Berserk goes to -0.7 and -1.2 while we stay at -0.3 to -0.6 (once -0.78),
so this label is the weakest of the set and could be SLIDE-SEEN. Black regroups (46...f6, 47...Rf8, 52...Qb4, 54...Nd7) and the extra pawn wins.

**L10** · s370201 round 12 · Black · English · turn at ply 80, 16 pieces · **SLIDE-SEEN, second PAWNS** (fair)
`5b2/2p2pkp/pp2p1p1/2P1P3/1P1P1PP1/4BK2/2R4P/r7 w - - 1 35`. Rook, bishop and seven pawns each; an ending in all but the piece count. Level for fifty plies
(+0.2 / -0.2). White walks 35.Ke4, breaks with 37.f5, recaptures with the king on f5 and pushes 42.e6; our rook goes a3, h3, e3, d3 and attacks nothing.
Both scores fall in step (-0.84 / -0.81 at the break).

**L11** · s370202 round 30 · White · Torre Attack · turn at ply 44, 23 pieces · **SLIDE-UNSEEN, second KING** (fair)
`r3r1k1/1bq3p1/pp1b1pNp/3p1R1Q/P2P4/2P5/1P1N2PP/R5K1 w - - 1 21`. Two knights against the bishop pair; we had thrown f4, f5, Rxf5, Qh5, Ng6 at the king
and read 0.0 to +0.2 throughout, Berserk -0.2 to -0.9. Here 21.a5 bxa5 (0.00) gives a pawn, 22.Kh1 a4, 23...a3 and 24...Qxc3. An attack of ours that was not one.

**L12** · s370201 round 35 · Black · Levitsky Attack · turn at ply 70, 18 pieces · **TRADE, second TACTIC** (fair)
`r4rk1/pp4p1/2p1b2p/3p3n/2PPp2q/2N2P1P/PP1NB2Q/R5RK b - - 4 27`. We are a piece down for a pawn, with queen and knight near White's king. We read +0.2 to
+0.6 from ply 49 to 57, Berserk -0.6 to -1.1. Later `5rk1/pp4p1/4b2p/3p3n/3P3q/5r1P/PP2B1NQ/2R2NRK b - - 1 33`: 33...Qf2 at 0.00 (depth 19), 0.00 again on
the next two moves (depths 18 and 20) while Berserk reads -1.9 to -2.5; then -1.79. A draw that was not there, believed for three moves.

**L13** · s370202 round 22 · White · Trompowsky · turn at ply 53, 24 pieces · **SLIDE-UNSEEN** (fair)
`r2qk2r/1ppb1ppp/p3p3/3nP1N1/3P4/1P3PP1/1P1QNK2/R6R b kq - 0 21`. A pawn down from the opening, king on f2, doubled b-pawns. For thirty plies we read
-0.5 to -0.9 and Berserk -1.2 to -1.8, both steady. Nothing happens; the pawn wins in the end.

**L14** · s370203 round 45 · Black · Semi-Slav · turn at ply 45, 23 pieces · **SLIDE-SEEN** (fair)
`r3r1k1/1p3ppp/p1nb1q2/5b2/8/1P2PN2/P2BBPPP/R2RQ1K1 b - - 1 17`. A pawn down (5 against 6), both bishop pairs on. -0.3 / -0.5, then both to -1.1 / -1.3
within ten plies as White doubles on the d-file; we trade queens a pawn down (25...Qxd1+) at -1.43.

**L15** · s370203 round 38 · Black · Leningrad Dutch · turn at ply 45, 23 pieces · **SLIDE-SEEN, second PAWNS** (fair)
`2r2rk1/pppbq1bp/3p2p1/3P1p2/8/P3B1P1/1P1QPPBP/1R3RK1 b - - 6 17`. Level material, -0.4 / -0.3. We open the position ourselves: 20...c5 21.dxc6 bxc6
22.b4 d5 23.Bxa7 and a pawn is gone with our score hardly moving (-0.76 to -0.97); 26.Qxd5 and 27.Qxa8 follow. The two scores never differ by more than 0.4.

## 3. The 8 won slow-clock games (control)
Labels say what decided the game for us; "unseen" here means unseen by Berserk.

| game | file, round | pieces | what happened | main, second |
|---|---|---|---|---|
| W1 | s370203 r2, Black | 20 | we give the exchange on b2 (27...Rxb2) against a king on the queenside; Berserk's own score fell first | KING, TRADE |
| W2 | s370202 r36, White | 22 | pressure on the b-file; we read +1.0 to +1.4 for twenty plies, Berserk +0.3 to +0.9, then +2.2 | SLIDE-UNSEEN, PAWNS |
| W3 | s370201 r40, White | 20 | two pawns down with a rook on the seventh; Berserk reads 0.00 four times, plays 29...Kd8 and is +4.7 for us a move later | TACTIC, KING |
| W4 | s370202 r2, White | 23 | 26.c4 dxc4 27.Bxe4 fxe4 28.Ng5; Berserk 0.00 until the move before | TACTIC, PAWNS |
| W5 | s370202 r14, White | 24 | king caught in the centre: 18.Ne4 Qxa1 19.Nxc5; Berserk 0.00 until then | TACTIC, KING |
| W6 | s370203 r16, White | 26 | knights to e5, g4, h6 at the king; ours +0.9 to +2.0 while Berserk reads 0.0 to +0.5 | KING, SLIDE-UNSEEN |
| W7 | s370201 r10, Black | 23 | queenside pawns won with 27...Rxb3 and 28...Rxa3; both scores rise together | SLIDE-SEEN, PAWNS |
| W8 | s370202 r31, Black | 25 | a pawn down with the initiative, then 22...f5 and 23...f4; ours +1.1 to +1.6, Berserk +0.3 to +0.6 | KING, SLIDE-UNSEEN |

FEN of the two most telling: W3 `1r2k2r/1p4Rp/pBn1pp2/6p1/8/2nRPN2/5PPP/5K2 b k - 3 23` (we are two pawns down and right);
W5 `1rbqkb1r/5pp1/p3p3/2ppP2p/5Pn1/1PNB3P/P1P3P1/R1B1QRK1 b k - 0 13`.

## 4. Eight lost fast-clock games (same rule, same seed)
| game | file, round | pieces | what happened | main, second |
|---|---|---|---|---|
| T1 | s370102 r123, White | 19 | no queens; 18.Nf6 allows 19...Bxf2 and 20...Nxg2; ours -0.04, Berserk -1.53 | TACTIC |
| T2 | s370102 r87, Black | 17 | a pawn down against passed pawns on b5 and d5, read +0.4 to +1.2; then 0.00, -1.75 and -5.05 within four moves | TACTIC, PAWNS |
| T3 | s370104 r4, White | 18 | rook and bishop each, Black pawn on a3; ours +0.2 for eight plies while Berserk goes -0.6 to -1.9 | SLIDE-UNSEEN, PAWNS |
| T4 | s370104 r61, White | 22 | a pawn down, read -0.1 to -0.5 against -0.5 to -0.7; 26.a5 gives a second | SLIDE-UNSEEN |
| T5 | s370104 r50, White | 24 | our king still on e1; 18.Ng5 g6 19.Qc3 Bc4: ours -0.27, Berserk -1.67 | TACTIC, KING |
| T6 | s370102 r4, Black | 22 | both at -2 by ply 48, back to -1, lost slowly; scores together | SLIDE-SEEN, KING |
| T7 | s370101 r68, White | 16 | rook ending with six pawns each: ours 0.00 four times while Berserk reads -0.5 to -1.7 | SLIDE-UNSEEN, PAWNS |
| T8 | s370102 r34, White | 16 | 31.Ne2 Bxe2 trades into a lost pawn ending; here our score fell first (-1.35 against -0.43) | TRADE |

## 5. The counts

**Readings, main label** (second label in brackets where it adds to a theme):
| | R lost (15) | R won (8) | T lost (8) |
|---|---|---|---|
| TACTIC | 4 | 3 | 3 |
| SLIDE-UNSEEN | 4 | 1 | 3 |
| SLIDE-SEEN | 5 | 1 | 1 |
| KING | 0 | 3 | 0 |
| TRADE | 1 | 0 | 1 |
| BOOK | 1 | 0 | 0 |
| king as main or second | 3 | 5 | 2 |
| pawns as main or second | 8 | 3 | 3 |
| queens off at the turn | 4 | 1 | 4 |
| we are a pawn or more down 12 plies before the turn | 6 | 1 | 2 |
| our score 0.3 or more above Berserk's before the turn | 10 | 8 | 7 |

**Against the expectations.**
| | expected | came |
|---|---|---|
| E1 | 8 or more unseen slides, at most 3 tactics, at most 2 from the book | 4, 4 and 1: wrong on the first, one off on the second. Slides of both kinds together are 9 |
| E2 | wins show more tactics than losses | 3 of 8 against 4 of 15: the right way, far too few games to say. The clear difference is the king, which was not forecast |
| E3 | jumps in our score in lost middlegame games fall by about 10 points from T to R | 50% to 38%: held in size, 1.7 standard errors |
| E4 | in lost games Berserk is first in both legs, by more in R | held, but it says little: the winner is first in won games by the same amount (below) |

**Mechanical, all decided games that turned with 15 to 26 pieces.** Window: 20 plies before the turn to 4 after. Jump = an engine's own score (cut at 4
pawns) moves one pawn or more towards the final result between two of its moves at most two apart. "Seen" = the ply from which an engine's own score
stays one pawn (or 1.5) on the winner's side; gap = our ply minus theirs, cut at 24.
| | R lost (73) | R won (54) | T lost (199) | T won (261) |
|---|---|---|---|---|
| jump in our score | 28 | 28 | 100 | 154 |
| jump in Berserk's score | 36 | 34 | 111 | 169 |
| jump in both | 24 | 25 | 82 | 129 |
| in neither (a slide) | 33 (45%) | 17 (31%) | 70 (35%) | 67 (26%) |
| mean gap, line 1.0 (median) | +10.1 (+7) | -8.0 (-5) | +8.3 (+7) | -8.7 (-7) |
| mean gap, line 1.5 (median) | +10.4 (+9) | -4.6 (-3) | +7.8 (+7) | -6.9 (-5) |
| our depth minus Berserk's near the turn (leg average -1.06 and -1.08) | -0.88 | -0.99 | -0.69 | -0.95 |
| both scores at the first two searched moves, mean (games at 0.7 or worse for the loser) | -0.01 (1) | +0.07 (1) | -0.05 (1) | +0.04 (2) |
| 20 plies before the turn: our score / Berserk's | +0.04 / -0.41 | +0.49 / +0.08 | +0.01 / -0.43 | +0.44 / 0.00 |

- **Slides rise from T to R**: games with a jump in neither score are 137 of 460 (30%) and 50 of 127 (39%), about two standard errors; among lost
  games 35% and 45%, 1.5.
- **The same per 100 games played, which is the clearer view** (T from 1,000 games, R from 300):
  | per 100 games | T | R | difference |
  |---|---|---|---|
  | lost, our score jumps | 10.0 | 9.3 | -0.7 ± 1.9 |
  | lost, our score does not jump | 9.9 | 15.0 | +5.1 ± 2.3 |
  | won, Berserk's score jumps | 16.9 | 11.3 | -5.6 ± 2.2 |
  | won, Berserk's score does not jump | 9.2 | 6.7 | -2.5 ± 1.7 |

  The extra losses of the slow clock are all of the kind in which our score never drops by a pawn at once, and most of the missing wins are of the
  kind in which Berserk's did. Our own one-move errors are as frequent at 1.3 s a move as at 0.2 s. The ± is one standard error from game counts, not
  from redrawn opening pairs, so it is a little too narrow.
- **Who saw it first.** The winner always does, by 5 to 10 plies. Half the sum of the lost and the won gap says how late we are whichever way the game goes:
  T -0.2 (line 1.0) and +0.5 (line 1.5); R +1.1 and +2.9. So we are one to three plies later at the slow clock than at the fast one. No range was
  computed; the R figures rest on 127 games. One line is used for two engines whose pawns differ, so only the difference between legs is read.
- **Depth.** Near the turn of lost games we are, if anything, a little deeper against Berserk than usual. Not a depth matter.
- **The book.** One lost game in each leg starts 0.7 down. Not the book.
- **The offset.** Twenty plies before the turn our score stands 0.41 to 0.45 above Berserk's in all four columns. In games we go on to lose we read level
  (+0.04, +0.01) where Berserk already reads -0.4. In games we go on to win we read +0.5 where Berserk reads level. The offset is the same won or lost,
  fast or slow, so it describes our scale and cannot by itself explain either the losses or the fall from T to R.

## 6. Material at move 24 (counted after the readings; a lead, not a result)

Reading the losses, six of fifteen had us a pawn or more down long before the turn, with a score near level. So the balance was counted for every game at
ply 48, with both engines' latest scores and the final result:
| at ply 48 we are | R games | our result | ours / theirs | T games | our result | ours / theirs |
|---|---|---|---|---|---|---|
| down by a pawn or more | 102 | 43.1% | -0.11 / -0.65 | 302 | 47.8% | -0.02 / -0.63 |
| level | 151 | 52.0% | +0.32 / -0.12 | 515 | 58.5% | +0.34 / -0.17 |
| up by a pawn or more | 45 | 46.7% | +0.36 / -0.19 | 175 | 69.4% | +0.89 / +0.49 |

- **We are behind in material at move 24 in a third of all games and ahead in a sixth**, at both clocks. This engine gives material readily and reads the
  result as level; Berserk reads the same positions as -0.65. At the fast clock the results side with us (47.8% is 9 points under our average there, far
  less than -0.65 on Berserk's scale would cost). At the slow clock 43.1% is 5 points under our average. **So the pawn-down games are not where the
  fall is**, although they are where six of the fifteen read losses came from. The reading misled here and the count corrected it.
- **The fall is largest where we are ahead in material**: 69.4% to 46.7%. On 45 games the slow figure has a standard error of about 6 points, so the
  difference is about three standard errors, but it is one of three classes looked at afterwards, and ply 48 was picked without a reason.
  What makes it more than a number: Berserk's own score in those games. At the fast clock it agrees it is worse (+0.49 for us). At the slow clock it
  reads itself slightly better (-0.19 for us) while a pawn or more down. At 10+0.1 the material we hold was lost by Berserk; at 60+0.6 it was mostly given.
- Among middlegame-turned games, by the balance 12 plies before the turn: R down 19 won and 22 lost, level 29 and 41, up 6 and 10; T down 59 and 65,
  level 165 and 105, up 37 and 29. The draw of 15 losses held none of the 10 "up" losses (2 were to be expected), so this kind has not been read.

## 7. Known or new?

| pattern here | games | earlier record | verdict |
|---|---|---|---|
| our score is more hopeful than the opponent's by about half a pawn | all | `BERSERK-MATCH-READING.md` section 6; the same against Stockfish 1.1 and 1.5.1 | known. New: it is the same size in games we win, so it is a scale, not a mark of losses |
| late middlegames without queens slide away | L2, L3, L10, T3, T7 | weak spot B of `WEAK-SPOTS-ACROSS-ENGINES.md`; `SCORE-VS-RESULT` section 3 ("ending, queens off" worth 91%, light endings 42 to 76%); `EVAL-CODE-AUDIT.md` summary on queenless endings | known. New: "15 or more pieces" in the match reading contains such games, 4 of 15 lost ones; they are endings with many pawns |
| own king exposed with queens on, read too calmly | L1, L6, T5 | weak spot A; `EVAL-CODE-AUDIT.md` findings 1 and 2 (450 units taken off king danger; castling right nearly free); `TRUST-LOG` section 5 point 2 | known |
| an attack of ours that is worth less than we read | L11, L12 | `TRUST-LOG` section 5: "other king, a safe check exists" is underpaid, not overpaid, so that record points the other way | not in the records read; two games |
| a passed pawn near queening not counted by the search | L8, and T2 in part | `EVAL-CODE-AUDIT.md` names the passer's king-distance term, which is about the evaluation; nothing read here covers the search side | new as a search item; one clear game |
| 0.00 shown one to three moves before a collapse | L5, L8 (at 33.a5 and 35.g5), L11, L12, T2, T7 | `SCORE-VS-RESULT` section 3: the score does not fade with the fifty-move count; not the same thing | new as an observation, found afterwards, not counted against a control (Berserk prints 0.00 as often, see W3 to W5) |
| an imbalance scored too high (a piece for a pawn and an attack; two bishops for rook and pawns in part) | L12, L5 in part | memory of the project: queen against minor pieces is overvalued; the bishop pair itself reads right (`SCORE-VS-RESULT`) | partly known |
| up in material at move 24 and not winning at the slow clock | section 6 | none found | new, unread, to be confirmed |

## 8. What it suggests

1. **Keep both lines of work, the evaluation first.** Nine of fifteen losses are slides and eight turn on pawns, and the count over all games says the
   extra losses of the slow clock are slow ones (section 5). That is evaluation, and it agrees with the retune's targets (queenless positions, the
   value of a pawn deficit, passed pawns). Four of fifteen are single moves at depth 16 to 20 that Berserk refuted at the same depth; that is search,
   and that kind of loss is as frequent at the fast clock, so it is a standing cost and not the cause of the fall.
2. **The cheapest next check is a fixed-depth run of four positions** (L1 before 25.g4, L5 before 51.Rg8+, L7 before 19...Ne4, L8 before 40.Bf2; FENs in
   section 2): at which depth does our search first leave the game move, and does the static evaluation or a reduction hold it back? L8 first: depth 20
   and 6.8 s against a pawn on b3 that queens. Minutes of engine time; it says whether the tactic third is one defect or four accidents.
3. **Read the games where we are ahead in material at move 24 and do not win** (R: 45 games, 46.7%). Rule to fix first: all lost and drawn ones of the
   fourth R file, which this report has not touched, so the count there is a clean test of section 6. Forecast: that class scores under 55% in the new
   games and Berserk's score there is at or below level from our side. If it scores 65% or more, section 6 was noise.
4. **For the retune:** the 0.45 offset is a scale and a retune towards results will move it; do not expect that alone to win games, since it is just
   as large in the games we win. What the losses share more narrowly is a deficit of one pawn read as -0.1 to -0.5 for tens of plies (L6, L9, L13, L14,
   T4). Yet section 6 says those positions cost us less than Berserk's score claims. A fit on results will settle the size; a fit on Berserk's scores
   would overcorrect.
5. **What would make this sure.** The king-against-pawns split (5 of 8 wins, 3 of 15 losses) needs about 40 games a side under the same labels, better
   by a second reader or with an engine's verdict on each turn. The slide share needs the other 300 R games: at 600 the standard error falls from 6 to 4 points.

## 9. Set aside, one line each
- "Most slow-clock middlegame losses are slides our score did not see": 4 of 15; nine if slides both engines saw are added.
- "We lose out of the book": 1 game of 73, and 1 of 199 at the fast clock.
- "We are shallower where we lose": the depth difference near the turn is a little smaller than the leg's average, in both legs.
- "The hopeful score marks the losses": it is as large in the wins.
- "Pawn-down games are where the fall from T to R is": they fall by 4.7 points, the level ones by 6.5, the pawn-up ones by 22.7.
- "The losses at the slow clock are of another kind than at the fast clock": 4 / 4 / 5 of 15 against 3 / 3 / 1 of 8 for tactic, unseen slide, seen slide; no difference that 8 games can show.

## 10. Limits
- No engine checked any move. "Missed" means the score of the engine that played it did not show what the other's showed; whether a better move existed
  was not established for any game.
- The turn is defined by the two scores, so a game that both engines judged early counts as turning early (L4, L13).
- The counts of sections 5 and 6 come from a walk over the PGN text and from python-chess; piece counts are taken from captures in the move text.
- The draws are reproducible: seed 370, pools sorted by file and game order, 15 of 73, then 8 of 54, then 8 of 199 from one generator.
- Scripts were kept out of the repository; the rules above are complete enough to write them again.
