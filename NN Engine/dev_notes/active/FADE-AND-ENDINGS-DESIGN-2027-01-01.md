# The fifty-move fade and two drawn endings (2027-01-01)

Branch `r50-fade` (8731442, worktree `E:\chess_data\wt_fade`): **queue #372**, waits for #370. All switches are off by default; with them off the build is gen 7.15 (checked). From `SCORE-VS-RESULT-2026-12-31.md` §3.

## 1. What and why
| switch | what it does | why |
|---|---|---|
| `R50_FADE_DIV`, `R50_FADE_START` (7) | the static eval shrinks with the half-moves since the last capture or pawn move: × (DIV − (clock − START)) / DIV. Applied before the corrections, at reverse futility, child futility, the stand-pat and the horizon | our score stays as large as ever while nothing happens, and the results say it is worth less and less. With the fade the search prefers, among equal leads, the line that gets on with it |
| `POT_V2_WIN_WRONGB` (−64) | bishop and rook pawns of the wrong corner: a draw for the bishop's side also when the defender has pawns | read at +4 to +6, 17 of 18 drawn |
| `POT_V2_ONEMINOR_NO_OCB` (1) | the one-minor cell leaves out opposite bishops | such a score is worth a third of a middlegame one, and the cell raises it by a quarter |
| (no switch) | the singular extension stops near the last ply, as the other extensions do | closes a write past four arrays; the bench must not move |

**☠️ The fade must stay mild.** In our games an endgame score is worth 43% after 20 half-moves and 23% after 40. That is what a *stalled* score is worth: the positions that stall are the ones where nothing can be done. It is not what
resetting the clock gives back. An engine with that curve would give up a piece to push a pawn: +5.0 at clock 40 would read 1.15, and a knight down with a fresh clock +2. So only the forms of other engines are tried:
| arm | form | left at clock 20 / 40 / 80 | who |
|---|---|---|---|
| `w` | `R50_FADE_DIV=256` from 7 | 95 / 87 / 71% | Weiss (+2 / +5) |
| `s` | `R50_FADE_DIV=200,R50_FADE_START=0` | 90 / 80 / 60% | about Stockfish's and Reckless's |

**The wrong bishop is one-sided and has one condition more than Stockfish 11's.** It limits the side with the bishop only, since the defender's pawns may win. And it stays silent when a defender's pawn stands on the next file ahead of the rook pawn,
because capturing it takes the pawn off the rook file. Checked against the public tablebase (`_draw_oracle.py ARM=wrong_bishop`, 400 random positions): 300 where the rule says draw, **0 won by the bishop's side** (64 won by the pawns);
100 that the extra condition leaves out, 14 of them won by the bishop's side, which Stockfish 11's rule would have called draws.

## 2. How it will be judged, written before any build
1. **Gates.** Switches off = 253 / 18,832,674. Each switch changes a search that reaches its case. No lazy estimate may settle nothing (`failed to cut 0`). Mirror test of the eval with both ending switches on.
2. **The fade is played where it acts**, since it does nothing in most games: 2,000 games an arm from positions of our own match games with the clock at 10 to 40 and a score between 0.7 and 3.0, both colours, one position a game, none from the
   seeds of the score reading's outside set. fastchess 1.8.2 keeps the clock of an opening position (checked). The starts: `diagnostics/starts_from_games.py`, 1,000 with a mean clock of 15 and a mean lead of 1.56; 43% of their source games were drawn.
   - Expected: `w` +6 (−6 … +18), `s` +8 (−6 … +22). The better one goes on if its 95% lower bound is above zero.
   - Then 4,000 ordinary games: +3 (−5 … +11), to show that it does no harm (z > −1). Pooled outside judges as always, and the owner's yes.
3. **The two endings** go together by the hygiene rule: 1,756 games from 878 light endings (bishops only, at most one each), then z > −1 in self-play and outside. Expected +2 (−6 … +10) on those starts and nothing in ordinary games.
4. The speed profile must show the fade as free (an integer multiply and a divide at each static eval).

**If the fade is level where it acts** it is closed: our search then already finds the progress by itself, and the reading was about drawn positions. **Order with the retune:** the fade is settled first, since it changes what the scores of the rows mean.
