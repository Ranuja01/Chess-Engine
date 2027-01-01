# The trust log: does our evaluation know when it is wrong? (2026-12-31)

Idea 4a-1 of `research-2026-12-31/INVENT-4A-CHESS-AND-SEARCH.md`, "check first" in `SKEPTIC-5B-INVENTIONS.md` and item 3 of `WORK-LIST-2026-12-31.md`.

**The question.** The search trusts the static evaluation equally everywhere. The evaluation itself knows what a score is made of: how endangered each king is, whether a safe check exists, which kind of ending it is, how
many pawns the leader has. Is it wrong in a way that depends on that? If so the search can correct it per class (reader A) or ask for a wider margin where it is unreliable and a narrower one where it is not (reader B).

## 1. What was built (31 December; measuring only, nothing in the playing engine changes)
- The measuring build `-DSV2_CORR_PROBE` already samples the nodes where reverse futility is tested and searches each at its own depth on a wide window. With `SV2_TRUST_LOG=<file>` it now also writes each sample: the
  full static eval, the correction history's change, the margin asked, beta, the search's value, 44 king-safety counts and the FEN (`trust_log_line`, `search_v2.cpp`).
- `diagnostics/trust_log.py`: `record` replays real games through that build, `report` does the analysis, `selftest` runs the report on made-up logs. A planted class error is found (wrong cuts -80%); a log without one reads level.

**Better than the log the inventor proposed:** that one would have used the search's own results, which are mostly one-sided bounds. These are open-window values at the nodes where the readers would act.

## 2. How it is judged
- **At equal cuts** (`INSTRUMENT-MAP.md`, "Is a static cut more accurate?"): keep the number of reverse-futility cuts of today, choose them by the changed score, count those the search contradicts.
- Class values are always fitted on other games. Ranges come from resampling whole games. Two sets: games against Stockfish 1.1 at 60+0.6 from balanced openings, and self-play at 10+0.1 from unbalanced ones; 100 games each.
- Controls: `random` (as many classes, no meaning) and `material` (stage, the leader's pawns, queens, who leads). A label that does not beat `material` is a table for the evaluation fit, not a new part of the search.
- A node whose eval came from the lazy exit has no label (the exit comes before king safety), so a label changes nothing there. `--lazy-too` shows what is lost by that.

## 3. Registered before any run
- Expected: the full label explains 2 to 5% of the error's variance on unseen games, `material` 1 to 3%. Wrong cuts at equal cuts: A -5% (-15 ... +3), B -8% (-18 ... +2).
- **Goes on** if one of `kings`, `ending class`, `signature` in A, B or both has at least 8% fewer wrong cuts on both sets, with the range below zero on both, and is at least 4 points better than `material` in the same column.
  Then: A as fixed offsets first (cheap, no table), B as a knob on the margin; both screened at equal cuts and equal time before any games.
- **Only `material` passes:** the class means go to the evaluation retune; no new search part.
- **Nothing passes:** ideas 4a-1, 4a-2 and 4a-3 close together, and the two weak spots stay an evaluation matter.
- Whatever the verdict, the printed classes (where the eval is too high or low, and where unreliable) are the first such table on positions the search really evaluates, and go into the retune's plan.

## 4. What it cannot say
- The truth here is our own search at the node's own depth (1 to 7 plies), not a game result. An error that our search shares with the evaluation stays invisible: the quiet, slow misjudgements of queenless endings may be of that kind.
- Fewer wrong cuts is not Elo. Three signals passed their counts in December and lost in games.

## 5. Results (2027-01-01, queue #371, log `E:\chess_data\q371.log`)
1,937,613 samples from 200 games. Today 53% of them are cut, and the search contradicts 1.20% of the cuts.

**Verdict by the rule of §3: nothing passes. Ideas 4a-1, 4a-2 and 4a-3 close together as parts of the search.** The best label reaches 6% fewer wrong cuts on one set and 10% on the other (8% on both was
asked), and beats `material` by 2 points (4 were asked).

| label | explains, unseen games | B: wrong cuts, against Stockfish 1.1 | B: self-play | A and B together |
|---|---|---|---|---|
| `random` | −0.1% | −0.1% | −0.2% | +0.1 / +0.2% |
| **`material`** | 7.8 / 9.2% | −4.5% (−5.2 … −3.7) | −7.7% (−10.4 … −5.8) | −3.5 / −6.4% |
| `kings` | 3.9 / 2.9% | −3.3% (−3.9 … −2.6) | −3.7% (−4.8 … −2.8) | +1.2 / +0.2% |
| `ending class` | 2.7 / 5.4% | −2.0% (−2.4 … −1.5) | −6.2% (−7.9 … −4.8) | −3.3 / −8.2% |
| `signature` (kings + ending class) | 9.2 / 10.2% | −6.4% (−7.2 … −5.3) | −9.9% (−12.9 … −7.7) | −5.5 / −11.7% |

- **Registered against read:** the full label was to explain 2 to 5% and explains 9 to 10%; `material` 1 to 3% and explains 8 to 9%. So the evaluation does know something about its own error, far more than expected, but
  nearly all of it is the plain count of pieces and pawns. A (correcting the mean) was to give −5% and gives nothing readable; B (the margin) −8% and gives −6 and −10.
- The gain of B is real on both sets, and small: 6 to 10% of 1.2% of the cuts. It stays closed; a margin that reads the material (pieces and the leader's pawns) is the cheap form, if the margins are ever tuned again.

**What the classes say, for the retune** (pawns; minus = the evaluation is too hopeful for the side to move, compared with the average position; both sets agree in sign on every value except the 0.00; the opposite-bishop rows rest on 15 to 25 games):
| class | error | | class | error |
|---|---|---|---|---|
| opposite bishops, leader 0-1 / 2 / 3 / 4+ pawns | −0.82 / −0.64 / −0.50 / −0.33 | | own king in danger, **no** safe check: some / high | +0.18 / +0.35 |
| lone minor, no pawns | −0.88 | | own king, a safe check exists: calm / some / high / very high | −0.20 / −0.13 / +0.11 / 0.00 |
| pawn ending, leader 0-1 / 2 / 3 / 4+ | −0.58 / −0.33 / −0.24 / −0.22 | | other king, **no** safe check: calm / some / high / very high | −0.10 / +0.05 / +0.06 / +0.26 |
| one minor each, 0-1 / 2 / 3 / 4+ | −0.42 / −0.31 / −0.22 / −0.20 | | other king, a safe check exists: the same four | +0.03 / +0.14 / +0.25 / +0.59 |
| pieces on, 0-1 / 2 / 3 / 4+ | −0.27 / −0.09 / +0.05 / +0.13 | | | |

1. **Few pawns and light endings: too hopeful, and more so the fewer pawns the leader has.** The score-against-result reading says the same from real results (`SCORE-VS-RESULT-2026-12-31.md` §3). Two tools with different truths agree.
2. **A safe check is worth 0.1 to 0.3 pawn more than we pay for it, at every level of danger, for both sides; danger without one is overpaid.** That is the pair noted for game 58 (a steeper curve only when the danger has a
   way in). It also shows at the calm level, where the first 450 units count for nothing (`EVAL-CODE-AUDIT.md` F2). ⚠️ The truth here is a search of 1 to 7 plies, which finds checks by itself: part of this is what the
   search adds anyway.
3. The least reliable evaluation we have is a king in very high danger with a safe check: spread 1.24 pawns against 0.95, and the worst tenth is off by 2.0 or more.
