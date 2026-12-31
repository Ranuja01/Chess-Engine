# Positions our evaluation gets wrong (from the UI games; collected 2026-12-30)

Numbers are pawns, from the side named. "Ours" is what AlphaUX said after its own search in the game (depth 16 to 21), SF18 is Stockfish 18 at depth 17 to 24.
A positive gap means we were too optimistic about our own position. The full games are in `ui_games/ui_games.pgn` (round = game number).

## A. An exposed king of ours, queens on
| game, after | FEN | ours | SF18 | note |
|---|---|---|---|---|
| 58, 16.Nxf5 (White) | `r1b2kr1/pp3p1Q/4p3/q2pPN2/1n3P1P/P1p5/2P3P1/R1B1KB1R b KQ - 0 16` | 0.0 | -1.8 | missed 16...Nxc2+, the king comes out |
| 58, 18.Kxc2 (White) | `r1b2kr1/pp3p1Q/8/q2pPp2/5P1P/P1p5/2K3P1/R1B2B1R b - - 0 18` | 0.0 | -4.1 | a piece up, king on c2 in the open |
| 58, 19...Bd7 (White) | `r4kr1/pp1b1p1Q/8/3pPp2/q4P1P/P1pK4/6P1/R1B2B1R w - - 3 20` | -0.1 at depth 10, -2.5 at 14 | -4.75 | static: our king safety -1.99, Stockfish 11's -12.08, 15's classical -8.85; the other terms agree |
| 60, 27.Qxd5 (White) | `5rk1/4bppp/p7/1p1Qp1P1/6B1/2R1BP2/4K2P/1q6 b - - 0 27` | king safety -0.03 | SF11 term -1.42, SF15 -0.89 | king on e2, a smaller case |
| 66, 33...Bb7 (Black) | `6k1/1bp2pp1/4n2p/2p1P3/p3N3/rqPP2Q1/3R2PP/4R1K1 w - - 1 34` | +0.39 | -0.22 | a castled king against queen and e5 pawn; too optimistic at every depth |
| 66, 36...Qxa2 (Black) | `6k1/2p2pp1/4n2p/2p1P3/p3P3/2P3Q1/q5PP/2R3K1 w - - 0 37` | 0.0 | -0.72 | the same, later |
| 70, 18.Ndxc4 (White) | `rkb1qb1r/2p2ppp/p3Pn2/P3N3/2N5/1P2B3/1K4PP/R2Q3R b - - 0 18` | +0.79 | -0.54 | king on b2 behind one pawn on b3; Black's king on b8 is open too |
| 70, 19.Bd4 (White) | `rk2qb1r/2p2ppp/p3bn2/P3N3/2NB4/1P6/1K4PP/R2Q3R b - - 1 19` | +0.53 | -1.12 | |
| 70, 21.Qf3+ (White) | `r4b1r/1kp2ppp/p3bn2/Pq2N3/2NB4/1P3Q2/1K4PP/R3R3 b - - 5 21` | +0.20 | -1.50 | |
| 70, 22.Qf4 (White) | `r4b1r/1kp2ppp/p4n2/Pq1bN3/2NB1Q2/1P6/1K4PP/R3R3 b - - 7 22` | 0.0 | -1.98 | |

## B. Endings and late middlegames without queens
| game, after | FEN | ours | SF18 | note |
|---|---|---|---|---|
| 61, 20.f4 (White) | `2kb3r/ppp4p/2n1bp2/2B1p3/4NP2/P5P1/1PP3BP/2K1R3 b - - 0 20` | 0.3 to 0.65 above the reference from move 15 to 29 | lichess's analysis | no single mistake, a slow drift |
| 61, 35.Rd4 (White) | `2k5/1pp1n2p/3bb3/5p2/p2R1P1r/P3BBN1/1PP4P/1K6 b - - 7 35` | -0.5 | -2.1 | drops the h-pawn; static evals agree at the root, so the error sits deeper in the tree |
| 61, 35...Rxh2 (White) | `2k5/1pp1n2p/3bb3/5p2/p2R1P2/P3BBN1/1PP4r/1K6 w - - 0 36` | -0.6 | -2.2 | an extra passed h-pawn for Black in a minor-piece ending |
| 64, 23...Rfe8 (Black) | `3rr1k1/1b1n2pp/pb2pp2/1p2n3/4P3/2N1PN1P/PP2BBP1/2RR2K1 w - - 3 24` | +1.19 | +0.19, 98.5% draw | right after the queen trade |
| 64, 36...e5 (Black) | `1r4k1/6pp/2b2pn1/2P1p3/p3PP2/4PBBP/3K4/2R5 w - - 0 37` | +1.15 | +0.28 | |
| 64, 47...Nd7 (Black) | `6k1/r2n4/4bpp1/2P1p3/1B2P2P/2K1P3/p3B3/R7 w - - 6 48` | +0.47 to +1.10 | 0.00, 99% draw | our pawn on a2, blockaded by a rook |
| 68, 15.Rad1 (White) | `r1b1k2r/p2pqppp/2nQp1n1/2p5/2P2P2/4BN2/PP2B1PP/3R1RK1 b kq - 2 15` | +1.02 | +1.07 | queens still on: agreement |
| 68, 18.cxd5 (White) | `r3k2r/pb2nppp/4p1n1/2pP4/5P2/4BN2/PP2B1PP/3R1RK1 b kq - 0 18` | +1.19 | +0.71 | queens off at move 17 |
| 68, 20.Bxc6+ (White) | `r3k2r/p3nppp/2B1p1n1/2p5/5P2/4BN2/PP4PP/3R1RK1 b kq - 0 20` | +1.25 | +0.68 | |
| 68, 21.Bxc5 (White) | `r3k2r/p4ppp/2n1p1n1/2B5/5P2/5N2/PP4PP/3R1RK1 b kq - 0 21` | +1.25 | +0.62 | |

## What we already know (do not repeat)
- `../../current/KING_SAFETY_MODEL.md` (§V = what is built, §4a = what was tried), `../../current/EVAL-V2-CURRENT-CONFIG.md`, `../../current/EVAL-V2-PARKED-REGISTER.md` (the row
  "King stranded in the centre against a piece"). Additive king-safety changes have not won games so far; subtractive ones have.
- In game 58, search with all pruning off reads the same: it is the evaluation, not pruning.
