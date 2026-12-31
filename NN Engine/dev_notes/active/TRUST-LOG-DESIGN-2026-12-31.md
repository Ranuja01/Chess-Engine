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

## 5. Results
Queue #371, between the rating run (#366) and #369.
