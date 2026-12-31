# Inventor 4a: chess and search (2026-12-30)

Role 4a of `SYNTHESIS-BRIEF.md`, section "New mechanisms". **Everything below is an idea, not a finding.** Nothing was built or run.

**Read for this:** the brief and `README.md`; `PANEL-3` (whole), `PANEL-1` (B, C, D, G), `PANEL-2` (A, C, D), `PANEL-NOTES.md`, `WEAK-SPOTS-ACROSS-ENGINES.md`;
`SEARCH-V2.md`, `ROOT_SEARCH_MODEL.md`, `EVAL-V2-CURRENT-CONFIG.md` §0 and §1a, `LAZY-EVAL.md` §0 to §5, `JUDGING-SEARCH-IDEAS.md`; in `search_v2.cpp` the
functions `negamax` (node entry, reverse futility, null move, the singular block, the move loop, node exit), the reduction block of `score_move`, the head of
`qsearch`, `threatened_by_cheaper` and the `RescueProfile` counters. **Not read:** `eval_v2.cpp` beyond a list of where `ks_units`, `ks_danger_mp` and
`win_scale_adjust` are called, `cache_management.h`, `search_engine.cpp`, the parked registers, `INVENT-4B`. So every statement about what the evaluation
can hand out, and about room in a cache entry, is "(not checked)". "Nearest known thing" is from memory and the panel reports; the skeptic searches.

**The skeleton, and which part each idea drops.**

| inherited | dropped by |
|---|---|
| the evaluation is one number, trusted equally everywhere | 1, 2 |
| a score travels up alone; the search forgets how it was made | 3 |
| a failed move returns a bound and nothing else | 4 |
| moves are reduced by a formula of depth and move number | 5 |
| the opponent is a perfect player | 6 |
| one branch tells another only "this move cut here once" | 7 |

Ideas 6 and 7 are the two I think are probably wrong. They are marked.

---

## 1. Books kept per explanation: a correction keyed by what the evaluation says the score is made of

**Kind:** new combination (correction history + the evaluation's own concepts as the key; the second moment as a reader is, as far as I know, new).

**In plain words.** Correction history learns "in positions with this pawn structure the eval was 0.2 too high". The key is a hash: it remembers
positions, it does not learn *kinds* of position. Our two known weak spots are kinds: a king whose danger comes from safe checks and weak squares is
under-charged (game 58), an attack made of attacker count and flank pressure is over-read (game 70), a lead in a class with few pawns is inflated
(`WEAK-SPOTS` §0.6, §0.8). The evaluation knows at every full call which of these it is looking at. Let it say so in a few bits, and let the search keep,
per such signature, **how wrong** the eval has been (mean) and **how unreliable** (spread). The mean corrects; the spread sets the margins.

**Precisely.**
- *Signature* (12 bits, written by the full eval next to its value; a lazy exit has none): for each king 2 bits of raw danger units (under the onset /
  to 900 / to 1300 / above; the `ks_w`, `ks_b` locals of the main eval function) and 1 bit "more than half of the units come from safe checks and weak
  ring squares" (the split of `WEAK-SPOTS` §0.6; the channels come from `ks_channels`); 3 bits for the winnability cell (full / one-pawn / raising cell
  `ONEMINOR` / `PAWNEND` / opposite bishops / the rest, from `win_scale_adjust`); 2 bits for the leader's pawn count (1, 2, 3, 4+); 1 bit queens on.
  It must travel with the cached value (the eval cache entry already carries the lazy positional part in its padding, `LAZY-EVAL.md` §2; room for 12 more
  bits not checked). Memory `eval-global-side-effects-are-skipped-by-a-cache-hit` is the trap here: a global would be stale on every cache hit.
- *Table:* `sig_mean[2][4096]` and `sig_dev[2][4096]` (side to move × signature), 16 KB each. Updated where `learn_correction` runs at node exit in
  `negamax`, with the same value, bound logic and depth weight as `corr2_update`: `err = search value − raw eval` (root frame), mean by the gravity
  update, `dev` by the same update on `|err − mean|`. **Not cleared between moves or games of one process**, unlike a position memory, because the lesson is
  about the evaluation, not about the game.
- *Reader A (bias):* a fourth term beside `corr_ch` and `corr_c2` where `rfp_eval` is formed. *Reader B (spread):* `rfp_margin` becomes
  `RFP_MARGIN × rd × (100 + k × (dev − dev_median)) / 100`, clamped to 70..160%; the same factor on the child-futility margin and on `LAZY_V2_M` for that
  node. *Reader C (direction):* `err` is signed, so keep `dev` separately for `err < 0` and `err > 0`; the cut above beta reads the downward spread, the
  futility test below alpha reads the upward one. That is an evaluation that answers with an interval, not a point.

**Why it could work, step by step.** (1) The eval's error depends on what the score is made of: supported for two classes by hand counts on four
positions and by the calibration table of the pawn-cap note (0.67 / 0.74 / 0.86 of a claim with 1 / 2 / 3 pawns), nothing wider. (2) The search can see
that error: correction history already gains about +13 here from three hash keys, so `search − eval` carries signal at the depths where it is learned.
(3) A 4,096-cell table fills in one search, where a pawn-hash table needs revisits; so it should help on the *first* visit to a structure, which the hash
keys cannot. (4) Margins sized by spread cut closer in dull classes and wider in doubted ones at the same total number of cuts.
**The step I trust least is (2) for the cases that matter:** a search of 2 to 6 plies sees a compressed king danger no better than the eval that
feeds its leaves. The table can only learn an error that a shallow search of ours exposes. Game 58's own record says the static term misses 18.Kxc2 and
"what Stockfish 18 sees there is the check sequence"; a check sequence is something a search finds, so there is hope, not evidence.

**Nearest known thing.** Correction history with pawn, non-pawn, minor, major, material and continuation keys (Stockfish, Reckless, Weiss, Berserk); the
absolute size of the correction as an uncertainty signal (Reckless, `PANEL-1` C37); panel family C1 ("a per-node trust value"). Different here: the key is
semantic and comes from the evaluation, the table outlives the game, the spread is stored per class and read with a direction. B* (Berliner, 1979)
searched with optimistic and pessimistic values; it had no learned source for them.

**Killing observation (no games).** One fixed-depth run with the correction log on (`ENABLE_CORRHIST_LOG` → `corrhist_log`, which already receives the
state, the raw eval, the search value, the depth and the window) and the signature added to each line. Offline: the share of the variance of
`search − eval` that the signature cells explain, against (a) the pawn key, (b) a random 12-bit key. **It dies if** the signature explains less than twice
the random key, or if no cell with at least 1,000 samples has a mean beyond ±150 mp or a spread 1.5 times the median. A second, separate kill for reader
B: wrong reverse-futility cuts at equal cuts (the `SV2_RFP_VERIFY` machinery, #339's method) in the top against the bottom quarter of `dev`; under 1.5
times closes B and leaves A.

**Cost per node.** Two table reads at nodes that already read three; one update at node exit. The real cost is hidden: the signature exists only after
a full eval, and reverse futility is where the lazy exit fires before king safety is computed. So a lazy node has no signature and reads the median. The
counters `g_rfp_lazy_ret` / `g_rfp_ret` give that share; if most cuts are lazy, reader B mostly idles (which is also safe).

**Character.** The first part of the search that reads the evaluation's concepts, and it turns our eval's known faults into something the engine
measures about itself. The table after a game is a report for the owner: "flank-type attacks read 0.5 too high today".

**Fair test.** Reader A alone first (it competes with `CORR2` on the same nodes: run it as A, `CORR2`, both, neither is already measured). Reader B only
at equal cuts: choose `k` and lower `RFP_MARGIN` together so that the number of cuts at fixed depth is unchanged; otherwise the test measures "more
pruning" or "less". Venue: ordinary openings for harm, and the starts of `WEAK-SPOTS` E.5 (kings off the back ranks with queens on; 1 to 3 leader pawns),
where it fires.

**Partner.** Signal + readers, and cut + guard: the spread is the guard, a tighter base margin the cut. We have the bias half in another key
(`CORR2`) and the evidence that a better signal is cashed in the margin (the 2×2 of 10-29, `RFP_MARGIN` 600: −27 without threats, +35 with). Other
side: `|correction|` "narrowly missed" as a reduction signal with three tables (`PANEL-2` row 31); this is the same idea with a key that might carry it,
or the same miss.

---

## 2. The evaluation nominates squares, the horizon looks there

**Kind:** new combination. **In plain words.** When the king-safety term finds safe checks against a king it writes down a number. It could also hand
the search the squares. At the horizon, where our quiescence tries captures only, the side to move then also tries the checks the evaluation itself
called safe, and only when the evaluation says the danger is real. The eval's doubt becomes a short list of moves.

**Precisely.** The full eval exports, for the side to move, a bitboard per piece type of safe checking squares against the enemy king, and that king's raw
units (from `ks_channels`; whether the squares survive there as bitboards is not checked). In `qsearch` at `q_depth == 0`, out of check, after the
stand-pat test has **not** cut and before the captures: if the enemy king's units are above `KS_V2_ONSET + T` and the stand-pat is within one minor of
alpha, generate the quiet moves of those piece types to those squares (a mask on the existing generator: the two `~0ULL` arguments of `generateLegalMovesReordered`
look like from and to masks, not checked) and search each as a check evasion node, one level only. Nothing at deeper q-plies. A lazy stand-pat has no list and tries nothing.

**Why it could work.** (1) The curve compresses danger made of safe checks (3.6 pawns where two references have 12.8 and 14.4); (2) the eval still
*finds* the checks, "none is missing" (`WEAK-SPOTS` A.1); (3) so the knowledge is there and only its price is wrong, and a search of the check costs a few
nodes where repricing costs a retune and risks game 70; (4) checks elsewhere in quiescence were dropped by the leaders for cost, but those were *all*
checks at every q-root; here the gate is the eval's verdict. **Least trusted: (4).** One level of checks may see nothing a 14-pawn king needs; the gain
may be exactly what the check extension already gives one ply higher.

**Nearest known thing.** Checks in the first ply of quiescence (most engines until about 2020; our `ENABLE_QCHECK_*`, off); Koivisto's picker that still
hands out quiets landing on a checking square after late-move pruning (#89, +4.94, `PANEL-3` C7). Different: the list and the gate come from the
evaluation's king term, so it fires where our eval is known to be wrong and costs nothing elsewhere.

**Killing observation.** The stand-pat probe already built (`SV2_CORR_PROBE`: two plies searched at beta against the raw eval): the rate at which two
plies beat the stand-pat by more than 500 mp, split by "nominated checks exist and units above the gate" against the rest. **Dies if** the ratio is under
3, or if the qualifying share of q-roots is above 5% (then it is ordinary quiescence checks and costs what those cost).

**Cost.** At qualifying q-roots one masked generation and one to three child nodes; elsewhere one compare. **Character:** the search acting on a named
concept of the eval; an attacking engine that looks at its own attack before trusting it. **Fair test:** equal-work tactical sets first (it should win
WAC at equal nodes or it is not doing its job), then games from exposed-king starts, with the total as harm check. **Partner:** add + save; the saver is
idea 1's tighter margin where nothing is nominated. Other side: a repaired king curve (`WEAK-SPOTS` E.1) covers the same nodes; if that ships, re-read
this one, one of them may go.

---

## 3. A score that carries the kind of leaf it came from

**Kind:** new, as far as I can tell. **In plain words.** A value of +1.2 at the root is the evaluation of one leaf, passed up unchanged. The root does
not know whether that leaf was a quiet middlegame or a pawn ending in a cell that doubles the score. `WEAK-SPOTS` §0.8 suspects exactly this: "lines that
trade down inherit the inflated leaf". Let every returned score carry a small tag saying what kind of leaf made it, and let the few places where a
decision is taken read the tag.

**Precisely.** A 3-bit tag in a global beside `g_static_cut`, set where a leaf value is produced (stand-pat return in `qsearch`, a static horizon, a
reverse-futility return): bit 1 = the value is a lazy estimate or a static cut; bit 2 = the leaf is in a raising winnability cell, or the leader there has
three pawns or fewer while the root's leader had more (material only, a few compares; the root's class is fixed per search); bit 3 = the side the score
favours has a king with raw units above the onset and queens on (from idea 1's signature when the eval was full, else 0). In `negamax`, where `score >
best_score` is taken, copy the child's tag; return the tag of the best move; a table cut returns the tag stored with the entry (the 16-byte entry has an
unread 5-bit generation, `PANEL-NOTES`). Tags are directional: "may be too high for White". **Readers, all rare events:** (a) at the root, when a move
becomes best with a tag that says "too high for us", search that move once more one ply deeper before the iteration is accepted, at most once per
iteration; (b) the time manager treats a tagged best move as an unstable one; (c) at PV nodes, the built and parked `ENABLE_OTV` (search a new best again
with reductions off) triggered by the tag instead of by overshoot.

**Why it could work.** (1) The misjudged classes are identifiable from material and king units; (2) a PV that ends in one is wrong more often than one
that does not; (3) one more ply on one root move per iteration is a few percent of the nodes; (4) depth helps because the inflated class, searched a ply
further, meets its own refutation or trades back out. **Least trusted: (4).** If the leaf class is wrong by scale and not by tactics, one ply deeper
ends in the same class with the same inflation. Then only reader (b) and a damping of the tagged score remain, and damping is an eval change by another
name.

**Nearest known thing.** The PV flag in the table (Stockfish 2019); our own `g_static_cut`; Koivisto's `FORCED_ALL_NODE`; Texel switching pruning off
together with a fortress rule (`PANEL-3` C5: "nobody lets the search read convert"). None passes the leaf's kind upward.

**Killing observation.** Fixed depth, the root line only: for each iteration, the tag of the best move's leaf (computed from the PV's end position, no
engine change beyond a print behind the existing flag), and whether that move is still best and within 300 mp two iterations later. **Dies if** tagged
bests are overturned less than 1.3 times as often as untagged ones, or tagged bests are under 2% of iterations. This is check F-B1 of `WEAK-SPOTS`
("where do the leaves sit") run on a corpus instead of four positions, so it is worth running even if this idea is never built.

**Cost.** One byte written per return; the readers fire a few times per search. **Character:** the search no longer forgets why; fits the
winnability idea that is already ours (how convertible, not only how big). **Fair test:** it spends nodes, so equal time only; judge on the queenless
starts and on SF18, the judge that punishes thin roots here (`PANEL-2` A, view 5). **Partner:** signal + readers; `ENABLE_OTV` is a reader we have, off. Other
side: the pawn ramp (branch `pawn-ramp`) removes the inflation bit 2 points at; with the ramp in, re-count before building.

---

## 4. Effort as the guard: how hard a refutation was to find

**Kind:** new combination. **In plain words.** A reduced move that fails low returns a bound, and our record says the bound does not tell near
misses from clear failures (`ROOT_SEARCH_MODEL` rows V1 to V4: the verify rescued 0.3 to 0.8%, and "the fail-low bound does not discriminate"). But the
tree under the move was either small (the first reply refuted it) or large (several replies had to be tried, or the refuting line was long). The node
count is a graded measurement that we already pay for and throw away. Use it to choose which reduced fail lows get a full-depth second look, and with
that guard in place reduce more.

**Precisely.** In `score_move`, around the reduced scout's `child_search`: `spent = num_iterations after − before`. Per ply keep a running mean of `spent`
over this node's earlier reduced fail lows at the same scout depth (two ints in a per-ply array, reset at node entry; when fewer than three exist, a
per-depth mean for the search). `ratio = spent / mean`. If the scout failed low and `ratio > E` (start at 4), search the move again at full depth, as the
`VERIFY_MARGIN` path does now, with `SV2_VERIFY_DEEPER` / `_PROMOTE` unchanged. Then, as the bolder cut, `LMR_RED_CAP 3`. The same signal at the root for
the reductions that failed there (L1 to L3 and the V arms asked for "a near-miss signal that discriminates").

**Why it could work.** (1) Under alpha-beta a refuted move costs the least when the first reply cuts and several times more when replies fail first;
(2) so `ratio` counts, roughly, how many attempts to refute the move did not work, which is closeness in a currency that does not depend on the
evaluation's scale; (3) effort predicts changes elsewhere: node share at the root is the time rule of every engine read, and Koivisto's in-tree form
passed twice (+3.0, +4.3, `PANEL-3` B3); (4) our cap of 2 replaced a verify that re-searched 86 to 97% of reduced fail lows; a guard that re-searches
5% could let the cap rise. **Least trusted: (2) at low depth,** where subtrees are tens of nodes and the ratio is noise; and a large subtree can also
mean a move-ordering accident below, not a near miss.

**Nearest known thing.** Koivisto `FORCED_ALL_NODE` (extension on a later visit, by node share); Texel's root order by node counts; node-share time
rules; panel family C2 states the general form. Different: used inside the same visit as the near-miss test that decides a re-search, and paired with a
bolder cap. I know of no engine that re-searches by effort.

**Killing observation.** The rescue profile exists (`RescueProfile`: verified and rescued per bucket of miss, reduction, index, depth, history). Add a
bucket for `ratio`, run with `VERIFY_MARGIN 16000` so every reduced fail low is verified, and read the rescue rate per bucket. **Dies if** the top tenth
of `ratio` holds less than five times the average rescue rate, or less than 40% of all rescues. The same run compares it with the buckets already
there, so it also says whether any existing signal does as well.

**Cost.** Two subtractions and a compare per reduced scout. **Character:** a second quantity travelling up beside the score; ours in spirit
(the reduction carries its guard, gen 7.9). **Fair test:** three arms: cap 2 (today), cap 3 alone, cap 3 with the guard, at equal time; the guard alone
on cap 2 is the spending half and is expected to lose a little, which must not be read as the verdict. **Partner:** cut + guard, and both halves
exist as knobs except the signal. Evidence of dependence: gen 7.9 itself (+35.9 when the cap took over the verify's job). Other side: singular's
negative extension and multi-cut already trim some of the same late moves (`PANEL-2` D).

---

## 5. Reductions from the engine's own measured odds, at equal total reduction

**Kind:** a different road. **In plain words.** A reduction is a bet that the move will not beat alpha. Every engine sets the size of the bet by a
formula of depth and move number with corrections bolted on, tuned by games. The engine could instead count, while it searches, how often moves of each
kind do beat alpha, and reduce by those odds. Tune block 3 found no lever in 25,600 games; a table that fills itself needs no lever.

**Precisely.** Cells: remaining depth (3 bands) × place in the list (4) × statScore (4) × improving state (`g_sv2_node_imp`, 3) × `RootSide` (2) = 288.
Per cell `tried` and `raised`, incremented where the scout returns in `score_move` (the `SV2_RFP_VERIFY` counters `g_sv2_lr.searched` / `.raised` are this
table in a coarser form); halved at each new search; started from an offline table as 64 pseudo-counts so a cold table reproduces the fit.
`p = raised / tried`. Reduction in 1/1024 ply (`LMR_FRAC` exists): `R = K × log2(p_ref / p)`, floored at 0, capped by `LMR_RED_CAP`. `K` and `p_ref` are
set once so that the **mean reduction over a logged run equals today's**; the comparison is then the same amount of reduction placed differently.

**Why it could work.** (1) What matters for a reduction is the chance of beating alpha; the formula is a proxy fitted once for all positions; (2) the
chance varies between positions (a melee against a blocked centre) more than the formula's inputs do; (3) a table measured in this search follows it.
**Least trusted: (2), and a loop.** The table sees only scouts at their reduced depth: a cell reduced more shows fewer successes and is reduced more.
The pseudo-counts damp that and do not remove it. And our own #345 is a warning: not-improving moves beat alpha at 0.20 times the rate, and one ply more
gave nothing.

**Nearest known thing.** History (success per move, not per kind); Buro's ProbCut (a cut from a measured relation between shallow and deep results);
Stockfish's sign search over pairs of conditions (`PANEL-3` row 38); Reckless removing the move number. A reduction table re-measured during the game I
have not seen.

**Killing observation.** Log (cell, raised) for every scout of a fixed-depth run on game positions. Offline log-loss of three predictors on the second
half of each search: today's formula mapped to a rate, one global table, the table of that search's first half. **Dies as an adaptive idea if** the
per-search table does not beat the global one; **dies entirely if** the global table does not beat the formula. In the first case what is left is a
reduction table fitted from counts, which is a tune item and not an invention.

**Cost.** One increment and one read per scout. **Character:** an engine that keeps books on itself and has fewer constants. **Fair test:** equal mean
reduction as above; `STATSCORE_OFFSET` / `_DIVISOR` act on the same nodes and must be off inside the arm, or the statScore is counted twice.
**Partner:** none found. It overlaps the statScore term (same nodes); if it works, that term goes into the cell index.

---

## 6. (Probably wrong.) Between two equal moves, the one the opponent is more likely to get wrong

**Kind:** a different road. **In plain words.** The search assumes a perfect opponent. Ours are not: Stockfish 1.1 at a node limit, people at a board,
and often a search like ours. When two root moves are equal by our numbers, prefer the one where the opponent has exactly one good reply and that reply
is hard to find.

**Precisely.** After the last complete iteration, among root moves whose value is within `ε` (100 mp) of the best *and is a real score, not a bound*
(so only moves that were best at some point of this or the previous iteration): for each, one exclusion search at its ply-1 node, the singular test we
have, at half depth: how far does the opponent fall without its best reply (`gap`)? And from the reply lists kept per root move (`second_moves`,
`second_scores`): the iteration at which that best reply first led its list (`late`). Trap score `gap × late / depth`; play the move with the higher trap
score if it exceeds the best move's by a threshold.

**Why it could work.** An opponent searching less deep than we do finds a reply that only shows at depth `d − 2` less often than one that shows at
depth 3; when it misses, we gain `gap`. **Least trusted, and why I think it is wrong:** two moves within 100 mp with real scores are rare (the
non-best moves hold bounds); `ε` is inside our eval's noise, so we give up a little expected value every time for a gain that needs the opponent to err;
against Stockfish 18 the gain is zero. Self-play would flatter it, since the opponent shares our blind spots.

**Nearest known thing.** "Trappy minimax" (Gordon and Reda, 2006); contempt and optimism; swindle modes in lost positions. Different: it uses the
singular test and our kept reply lists, only in equal choices.

**Killing observation.** From existing game logs, no engine change: how often the last iteration had a second move within 100 mp with a real score.
**Dies if** under 3% of moves. Then, from our games against Stockfish 1.1: how often its reply differed from our predicted reply while our score rose by
more than 300 mp within two moves; under 2% means there is nothing to trap.

**Cost.** One half-depth search per candidate at the end of a move, a few percent of time when it fires. **Character:** large; a style of play, and it
would matter most in the owner's own games. **Fair test:** the three judges separately; a gain at SF1.1 with SF18 level would be the honest picture.
**Partner:** none found.

---

## 7. (Probably wrong, and the one that would matter most.) A refutation with its footprint, applied to the sibling moves it does not depend on

**Kind:** new in this form; the thought is old. **In plain words.** At a node where every move fails, each move is refuted separately, and often by the
same reply for the same reason: we play a quiet move on the queenside, they take the pawn on g5; we play another, they take on g5 again. A killer
makes the second search find the reply first; it does not make the second search unnecessary. If the search knew *which squares the refutation depended
on*, it could say: this sibling does not touch any of them, so it fails the same way, and give it far less depth.

**Precisely.** A fail-high child returns, beside its score, a 64-bit footprint through a global: from and to squares of the cutting move, the squares
between them for a slider, the square of anything it captured, the same for the reply it expected, one more ply if the cut came from a deeper line, cut
off after three plies. Set where `updateMoveCacheForBetaCutoff` is called. In the parent's move loop, for a later quiet move that gives no check: if its
from and to squares are outside the last sibling's footprint, the moved piece does not attack a footprint square from its new square, does not unblock a
slider onto one, and the refuting move is still legal, the scout loses one more ply and tries that refutation first. Footprints of two siblings that
were refuted differently are OR-ed. `LMR_RED_CAP` still bounds the total.

**Why it could work.** (1) At all-nodes most siblings are refuted by one or two replies (the counter-move and killer statistics of every engine rest on
this); (2) a refutation's tactical content lives on few squares; (3) a move far from them cannot change it. **Least trusted: (3), plainly.** "Does not
touch the squares" misses everything positional: the sibling may make a threat of its own elsewhere that outweighs the refutation, and then the same
reply no longer refutes. The method of analogies (Adelson-Velsky, Arlazarov and Donskoy, 1975) tried to *prove* this kind of transfer and never became
practical; Stockfish's `connected` / `refutes` tests of 2009 to 2013 used such relations to exempt moves from pruning and were removed. A reduction asks
much less than a proof, which is the only reason to look again.

**Killing observation.** At fail-low nodes with at least six searched quiets: for consecutive siblings, was the second refuted by the first one's
refutation as its *first* move tried, split by "independent by the footprint test" against not; and the scout's rate of beating alpha in both groups.
**Dies if** independent siblings beat alpha more than half as often as dependent ones (then independence says nothing about failing), or if the
same-refutation rate is already above 90% in both groups (then killers have taken the whole gain and only the depth claim is left, which is the
unsafe part).

**Cost.** A footprint is a handful of OR operations per cut; the independence test a few attack lookups per late quiet, comparable to
`threatened_by_cheaper`, which the profile already carries in its diagnostic form. **Character:** the search remembers *why*; nothing like it in the engines
read. **Fair test:** equal mean reduction again (take the ply back from dependent siblings), so that the test is about placement. **Partner:** other side:
killers and the counter move cover the ordering half; the pair question is whether anything remains once they are in.

---

## How the ideas fit together

Ideas 1, 3, 4 and 5 are one thought: **beside every number the search uses, keep a second number that says how far to trust it, and measure that second
number instead of assuming it.** The eval's value gets a spread per kind of position (1); a returned score gets the kind of leaf behind it (3); a
fail low gets the work it took (4); a reduction gets the measured odds it is betting on (5). Idea 2 is the active form of 1 (do not only distrust, go
and look). The skeleton everyone inherited has the first numbers only, because in 1990 there was no room for the second, and because each engine since
added its guards one cut at a time (`PANEL-3` C1: "each cut has its own private guard, added when it failed alone").

If it worked, the engine would be one that **knows where it is weak**: it would prune hard in the positions its evaluation reads well, slow down and
look twice where it reads a king or an ending it has learned to doubt, and after a game it could print what it misjudged. That fits an engine whose
evaluation is hand-written and admittedly uneven, better than it fits a network engine whose error has no names. It is also how the two weak spots
could stop costing games *before* the evaluation is repaired, and the tables it fills say which repair is worth most.

What does not fit: 6 is about the opponent and stands alone; 7 is about one branch teaching another and shares only the wish that the search remember
reasons.

**On pairs, across the set.** 1B, 4 and 7 are guards or signals whose value shows only with a bolder cut behind them (tighter `RFP_MARGIN`, cap 3, a
deeper reduction); each has its three-arm test written above. 2 and 3 spend nodes and have their saver in 1. 5 has no partner and replaces a part.

## The one experiment

**The signature log of idea 1**, widened by two columns. One fixed-depth run on game positions (the Cython path; no timed work, no games), sampling
nodes as `corrhist_log` does, each line: signature, raw eval, search value with its bound, remaining depth, and for the root line of each iteration the
tag of idea 3 and whether the best move survived two more iterations. Half a day of building, an hour of running.

What each outcome teaches:
- **The signature explains a clear share of `search − eval`, with the largest cells where `WEAK-SPOTS` points** (way-in kings, raising cells, few
  pawns). Ideas 1, 2 and 3 are alive, in that order; and the eval arc gets, for the first time, the misjudged classes ranked by size *on the positions
  the search really evaluates* (what `PANEL-3` B8 asked the tree sampler for).
- **It explains a share, but in other cells than expected.** The weak spots from the owner's games are real and rare in the tree; the common error is
  elsewhere, and the table names it. Ideas 2 and 3 as written die, 1 lives, and the weak-spot work goes on as an evaluation matter judged on its own
  starts.
- **It explains no more than a random key.** The error of our evaluation, as a shallow search of ours can see it, does not depend on what the score is
  made of. Then `CORR2`'s +13 is position memory, not class learning; ideas 1 to 3 die together; and the two weak spots cannot be softened from the
  search side at all, which makes the king curve and the pawn ramp more urgent, not less.
- **The spread differs between cells though the mean does not.** Only reader B is alive: margins by class, no correction. That is the interval
  evaluation, and the cheapest form of the whole family.

Either way the run produces a calibration table of our evaluation by its own concepts, which we do not have and which the final retune needs.

## What I could not settle
- Whether the evaluation can hand out the signature and the safe-check squares without new work, and whether a cached value can carry 12 more bits
  (`eval_v2.cpp`, `cache_management.h` not read). If it cannot, ideas 1 and 2 pay an eval-cache change first, and 4b should be asked.
- How large the lazy share of reverse-futility cuts is today; it bounds reader B of idea 1.
- Whether `corrhist_log` writes what its arguments suggest (read only at its call site).
- Our record on quiescence checks in search v2 (`PANEL-2` row 33 says never built on v2; the `ENABLE_QCHECK_*` knobs exist, off).
- Novelty is from memory. I expect the skeptic to find relatives of 1 (uncertainty-scaled margins), 5 (learned reduction tables) and 7 (analogies);
  for 3 and for effort as a re-search test in 4 I know of none.
