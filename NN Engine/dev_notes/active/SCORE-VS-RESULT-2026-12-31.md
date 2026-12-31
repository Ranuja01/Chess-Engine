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

## 3. Results
*(to be filled)*
