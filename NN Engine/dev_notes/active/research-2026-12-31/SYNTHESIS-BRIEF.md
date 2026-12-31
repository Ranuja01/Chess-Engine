# Putting the reads together: the brief for the last round (2026-12-30)

Input: every `*-HISTORY.md` in this folder and `WEAK-SPOTS-ACROSS-ENGINES.md`. Three readers work apart and do not read each other's output; a fourth then
tries to knock their claims down. The result is a **short, ordered list of work**, a backlog, and the groups that belong together.

**Who does what.** 1: from the histories to us. 2: from our record to the histories. 3: what only one engine did. 4a and 4b, after these: two inventors, one for chess and search, one for code,
memory and caching (section "New mechanisms"). 5, last: the skeptic.
For a finding the skeptic asks "does the source say that, and does it carry over to us"; for an invention "is it really new, would it do what it says, what does it cost, and is the killing test a real one". For "new", the skeptic also searches the web
(chessprogramming.org, talkchess.com, papers) with general chess-programming terms only, nothing about this project, and gives the nearest thing found. Being old does not kill an idea; it tells us how it went.

## Our side (read what your task needs)
- Now: `../../current/SEARCH-V2.md`, `../../current/EVAL-V2-CURRENT-CONFIG.md` (§0, §1a), `../../current/ROOT_SEARCH_MODEL.md`, `../../current/KING_SAFETY_MODEL.md` (§V, §4a).
- What was tried and how it went: `../../current/OPTIMIZATION_LOG.md`, `../SEARCH-DEFECT-REGISTER-2026-11-18.md`, `../../current/EVAL-V2-PARKED-REGISTER.md`,
  `../../current/JUDGING-SEARCH-IDEAS.md`.
- Plans: `../RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md`, `../ROOT-REPLACEMENT-DESIGN-2026-12-23.md`, `../SEARCH-TUNING-PLAN-2026-12-01.md` (§5h: what block 3 found),
  `../TT-EVAL-DESIGN-2026-12-30.md` (written, waits for its games), `../CAPTURE-REDUCTION-DESIGN-2026-12-19.md`.
- **Resolved or only unreadable?** Many of our rejections were level results with an error bar of ±8 to ±20 Elo. Say which kind each one is before you call an idea dead.

## The question of pairs (the owner's; answer it for every idea)
A cut can look weak only because its guard is missing, and a guard can look costly only because nothing cuts bolder behind it. Tested alone, each half may fail; together they may gain.
- **Cut + guard:** a rule that skips or reduces work, and the condition that protects the moves it would wrongly lose. With the guard in, the cut can be made bolder. Neither half alone
  shows the value of the pair.
- **Add + save:** a rule that spends nodes (an extension, a fuller search) and one that wins them back in the same place.
- **Signal + readers:** a value nobody reads yet (improving, a correction's size, cutoff counts) and the rules that become better once they read it.
- **Known cases of ours.** The singular package: the extension with its two savers gave +23.5 (gen 7.14). Reverse futility with a threat guard: only the spending half was ever played
  (-5.8 and -30.0); the saving half, cutting closer or deeper where nothing of ours is attacked, never was. The skip of losing captures (gen 7.15) gained, and newly misses some sacrifices.
- **The other side, equally possible:** two rules that cover the same nodes add less than their sum, and then one of them can go. Say which case you see and why.

For each idea give its **partner** (from our code, our parked items, or another engine), which half we already have, and the evidence that they depend on each other.
"No partner found" is a fine answer; do not invent one.

## What each entry of the final list holds
1. The idea in two sentences. 2. Which engines did it, when, measured gain, source (commit or our document). 3. What they had in place that we have or lack.
4. Our own record on it: tried / untried, the numbers, resolved or unreadable. 5. **Group:** its partner and whether they are tested together or apart.
6. Size of the change, whether it needs a retune afterwards, and how it would be tested (a bundle needs its parts readable: a leave-one-out plan, or two parts that act on different nodes).
7. What result would close it.

## Ordering
- **Do next** (5 to 8 at most): evidence from more than one engine or from our own numbers, a clear mechanism, and a test we can afford. Games cost about half a day of the machine per
  serious idea, so the list is short on purpose.
- **Backlog:** everything else worth keeping, one line each, with the condition that brings it back ("after X ships", "when Y is retuned"). An idea without such a condition gets lost.
- **Not for us:** what the others gained from that we should leave out, and why. We do not want a copy of Stockfish; say so when an idea would only make us more alike.

## New mechanisms (the two inventors' part; the owner's wish)
**The aim is concepts that are new, to us and as far as you can tell to the engines read here.** The list of our own old ideas below is background and raw material, not the target: bringing one of them back unchanged is a
backlog entry, not an invention. Combining one with something it never met is fine.

Not what others did, but what follows from putting their patterns next to what is ours. The engine is meant to be unorthodox: strength while staying distinctive.

**What is really ours, checked in the code on 2026-12-30.** The current evaluation (v2) is close to a standard one in its structure; much that made the first version unusual was left
out when it was rebuilt, on purpose and with conditions for coming back:
- **The heat map of attacks** (`attackingLayer`): retired, not refuted. It was worth about 1.3 points of win rate in the old evaluation, its three uses were not redundant (r at most 0.42), and it was to be
  tried again as an addition once king safety and mobility had their own parts. **That condition has been met for a while and the test was never made** (`EVAL-V2-PARKED-REGISTER.md`, row "heat map as an ADDITION"). The same register warns that as an evaluation term it would count again what the dedicated parts now count; as a signal for something else it would not.
- **Long-term pressure** (OvD, now POT): the slow build-up that makes a king's side bad before any piece attacks it. Partly rebuilt as winnability, otherwise parked.
- **Capture gains**: a static booking of pending exchanges, left out of v2 to see whether quiescence covers it.
- Still in: latent pressure of bishops and rooks on pawns behind their own blockers, safe squares judged by piece value, the king-safety weights, winnability, lazy evaluation that answers a bound.
- In the search: a pre-search and razor at the root, the ordered move list kept between visits. **No part of the search reads any of the evaluation's own concepts** (`search_v2.cpp` names none of them).

**In the owner's words:** "new, never before seen ideas, or just adjustments that maybe take into account all the ideas its seen, or just something more interesting than just the status quo of the 'optimal' path that is known so far."
So three kinds are welcome, and say which one each is: **new** (you know of no engine that does it), **a new combination** (known parts, never together, and the whole does something neither part does), **a different road** (it may not be the shortest
way to Elo, but it leads somewhere the known path does not).

**About the known path.** It is the best of what was tried from one starting point: every part in these engines was accepted because it gained *in an engine already built around the others*. That makes it a very good path and says little about
others. It also means a new idea put into a finished engine usually loses at first. So add to each idea **how it would get a fair test**: what must be changed or tuned with it before a comparison means anything (`../../current/JUDGING-SEARCH-IDEAS.md`).

**4a, chess and search.** What a position's value is, what a search should remember, when to stop, what one branch can tell another. Every engine here inherited the same skeleton (one score, one bound, one table, ordered
moves, reductions by a formula): ask which part of it is there because of a 1990s machine or because everyone copied it.

**4b, code, memory and caching.** Mechanisms that change what is computed, when, or where it lives, down to the machine code. Facts: 8 cores with 32 KB L1 and 512 KB L2 each and 96 MB of shared L3 (AMD Zen 3), AVX2 and
BMI2, no AVX-512; about 1.1 to 1.5 million nodes a second on one thread, so roughly 3,000 cycles a node, which is a lot. Shares of the last full profile (gen 7.5, instructions): move list and ordering 14%, king safety and attack maps 13%,
other evaluation 12%, search bodies 10%, make and unmake 8%. Read `../RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md` (sections 2 and 3: the tables with their sizes, what speed work gained and what gained nothing),
`../../reference/cpp-speed-techniques-2026-07-15.md`, `../../current/LAZY-EVAL.md`, and the code itself (`search_v2.cpp`, `eval_v2.cpp`, `cache_management.h`, `move_gen.h`, `position.cpp`), as much as you need. What we learned: fewer instructions often gave no time at all, less
memory traffic did (halving the hash entry gave 1% alone and 6% with three copies running); rewriting the generator's inner loops gave nothing three times; work that need not happen at all is the best target. A mechanism may depend on
the hardware only if its results are identical everywhere, and it must build on other machines. Say for each whether the search stays the same move for move (then only time decides) or changes (then games decide).

**What to produce, each of you:** 5 to 8 mechanisms that none of the engines read here has in that form. Good places to look: a value the evaluation already computes that could be the *guard* or the *signal* of a cut; two ideas from
different engines that were never in one engine; something from ours that failed for a reason that no longer holds; the search learning which kind of position its evaluation misjudges.
For each: 1. The mechanism in plain words, then precisely enough to write (where it reads, what it changes). 2. Why it could work, step by step, naming the step you trust least. 3. The nearest thing any engine did, and what
is different. 4. **The cheapest observation that would kill it before any games** (a count, an agreement rate, nodes at equal results). 5. Its cost per node, honestly. 6. What it would do to the engine's character.
Include one or two you think are probably wrong but would matter a great deal if they were right, and say so. Mark everything as an idea, not a finding. A strange idea with a cheap test is worth more here than a safe one with none. Do not check them against the record yourself beyond the documents named above.

## Rules
- As in `README.md`: sources for every claim, "(inference)" where there is none, read only, no builds or runs, no wide searches; do not start other agents.
- An SPRT pass gives bounds, not a size, and published gains of passed tests are inflated. A gain measured with a network does not carry over to a hand-written evaluation by itself.
- The logs hold what was kept. Silence about an idea is not evidence against it.
