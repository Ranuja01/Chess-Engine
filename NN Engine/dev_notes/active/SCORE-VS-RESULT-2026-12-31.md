# Our score against the real result, per kind of position (2026-12-31)

**Question.** When our engine says +1.00, does it win as often as +1.00 usually wins, whatever kind of position it is? Where it does not,
the evaluation retune (work list, item 7) has a target that comes from results, not from another engine's opinion.

**Tool.** `diagnostics/score_vs_result.py` (`read`, `report`, `selftest`). No engine and no labels: it reads match games we already have.
Its self-test finds two planted errors (a 40-centipawn blind spot and scores 30% too sure) and reads level when nothing is planted
(288 readings, spread 1.06 where 1 is right).

**What it cannot tell.** Whether the evaluation or the search is at fault, and why. In self-play both sides share a blind spot, so an
advantage that neither can use looks like no advantage; the games against other engines are the check on that.

## 1. The run
Three sets, one in 8 of the searched positions, scores within 6 pawns:

| set | games | what |
|---|---|---|
| `selfA` | r360, r361, r363 | our engine against a close relative, 10+0.1 |
| `selfB` | r364, r364b, r365, r365e | the same, other opening seeds and other relatives |
| `sf` | r366 | gen 7.15 against Stockfish 1.1, 1.5.1 and 1.4 at 60+0.6; only our scores are read |

The evaluation is the same in all of them (the relatives differ in the search).

## 2. Written down before the run
| kind | expected | why |
|---|---|---|
| queens off | promises 15% too much (0 to 30%) | games 61 and 64: about half a pawn too hopeful in queenless endings |
| opposite bishops only | 25% too much (5 to 45%) | known to be drawish |
| rook endings | 15% too much (−5 to 30%) | the same |
| fifty-move count over 20 | 30% too much (10 to 50%) | no progress is being made |
| pawn endings | 20% too little (0 to 50%) | small edges decide there |
| king in the centre, cannot castle | too high for that side by 20 cp (0 to 40) | games 58 and 70 |
| king off its two home ranks | too high for that side by 25 cp (−10 to 60) | game 58 |
| bishop pair | right within 10 cp | fitted twice |
| all others | no expectation | |

**What counts.** A label is followed only if it is clear pooled (|z| at least 3), has the same sign in all three sets, and still shows
(|z| at least 2) beside the other labels. The tool marks these `<- follow`.
**What happens then.** A followed label is freed or added in the retune, and the same table is read again on new games afterwards.
Nothing is changed in the engine from this table alone. If nothing is marked, the retune is planned without targets by kind.

## 3. Results (2027-01-01)
483,620 positions from 37,790 games. Output: `E:\chess_data\svr\report2.txt`. All three sets agree closely.

**In one sentence:** with pieces on the board our score is worth what it says; with few pieces it promises too much, and it goes on promising while the
moves run out without a capture or a pawn move. Nothing stands out for a king in the centre, a wandering king or the bishop pair.

**Against what was written down** (the registered measure compares a kind with the usual score *at the same stage of the game*):
| kind | expected | read | |
|---|---|---|---|
| fifty-move count over 20 | 30% too much (10 to 50%) | **85% too much** ± 2 | right way, far stronger |
| opposite bishops only | 25% too much (5 to 45%) | **60% too much** ± 7 (31% beside the other kinds) | right way, stronger |
| queens off | 15% too much (0 to 30%) | 29% too **little** ± 5 | **wrong way**, see below |
| rook endings | 15% too much (−5 to 30%) | 20% too little ± 5 (level beside the other kinds) | wrong way, see below |
| pawn endings | 20% too little (0 to 50%) | 0% ± 21, and the two self-play sets disagree | not readable |
| king in the centre, cannot castle | 20 cp too high (0 to 40) | 4 cp too high ± 4 | inside the band, not clear of zero |
| king off its two home ranks | 25 cp too high (−10 to 60) | 1 cp too high ± 8 | inside the band, nothing there |
| bishop pair | right within 10 cp | right within 1 cp ± 3 | as expected |

**The two that went the wrong way are a matter of what they are compared with.** "The usual at its stage" is already low when few pieces are left, and with the same amount
of wood a queen on the board means fewer pieces. So a second table was added **after** seeing the first: each kind against a middlegame score (there +1.00 = 74%).
| kind | worth, all | with the clock at 20 or less |
|---|---|---|
| middlegame · most pieces on | 100% · 97% | 101% · 98% |
| ending, queens off · queens on | 91% · 66% | 94% · 74% |
| few pieces | 53% | 67% |
| rook and minor endings · rook endings | 76% · 64% | 88% · 73% |
| queen endings · pawn endings | 49% · 52% | 55% · 61% |
| minor piece endings | 42% | 57% |
| pawns on one flank | 44% | 57% |
| opposite bishops only | 24% | 36% |

So +1.00 with queens off and some pieces left is nearly honest; a light ending is not. Trading a middlegame +1.00 into a minor piece ending at +1.00 looks level to us and costs about 10% of the point.

**By the clock: the cleanest result of the whole reading.** What a score is worth, as a share of the same score just after a capture or a pawn move:
| half-moves since | 0-4 | 5-9 | 10-14 | 15-20 | 21-30 | 31-40 | 41-60 | 61+ |
|---|---|---|---|---|---|---|---|---|
| few pieces and endings | 100% | 86% | 70% | 56% | 43% | 32% | 23% | 14% |
| middlegame and up | 100% | 96% | 94% | 89% ± 11 | 76% ± 15 | 69% ± 21 | | |

The same in all three sets and for small and large leads. **Our evaluation has no input for this count**; Stockfish (since 2019), Weiss, Texel and Reckless all let the score fade with it.
⚠️ This is what a *stalled* score is worth, not what a reset clock gives back: the positions that stall are those where nothing can be done. Other engines fade far more mildly (80 to 87% left at 40), and so should we.

**Followed labels for the side that has something** are real and small: ahead in material −9 cp, rook against a minor −8 cp. A passed pawn on the 6th or 7th reads −10 in self-play and +2 against the
outside engines, so it is not followed.

**Stalled leads** (`score_vs_result.py stalled`, drawn games in which we read +2.00 or more with the clock at 30 or more): 2.7 per 100 games against the old Stockfish versions, 2.4 in self-play.
- **The largest single group, 8 of 49 against Stockfish: bishop and rook pawn where the bishop cannot cover the queening corner, and the defender still has a pawn.** We read it at 4.4 to 6.4; it is a dead draw.
  `draw_class` knows the ending only when nothing else is on the board; Stockfish 11's rule (`KBPsK`) allows the defender's pawns. In 9,401 games it came up 18 times, 17 of them drawn.
- In self-play also rook and two pawns against rook (13 in 7,601 games, read at +2.95) and rook and pawn against rook (14, +2.77): partly draws, partly technique. Not sorted.

**What it says about the audits:** opposite bishops (`EVAL-CODE-AUDIT.md` F3, we scale a pawn-up ending *up* by a quarter) is confirmed by the results. The king's middlegame table (F1) gets no support:
where the king stands off its home ranks with queens on, our score is right on average.

**What it cannot say:** how much of this is Elo. Most of these positions are drawn whatever we think of them; the gain is in choosing differently before. Others measured +2 to +5 for the fade.
**What happens next** is in `WORK-LIST-2026-12-31.md` ("Added by the two readings of 1 January").
