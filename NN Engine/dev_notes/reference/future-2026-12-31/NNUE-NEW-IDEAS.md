# What could be new in our network (inventor's report, 2026-12-31)

Question: not the known best path once more, but ideas that could make this engine's network its own, grown from what it has and others do not: a readable hand-written
evaluation (HCE) with named concepts, a record of where that evaluation is wrong, a search with unusual parts, one person, one desktop.

**Everything in sections 1, 3 and 4 is invention or inference unless a source stands beside it. Nothing was built or run.** Odds are my own guesses.

**Read for this.** The brief, `NOTES.md`, `NNUE-STOCKFISH.md`, `NNUE-ONE-PERSON.md` (whole); `EVAL-V2-CURRENT-CONFIG.md` §0 and §1a, `SEARCH-V2.md`, `WORK-LIST-2026-12-31.md`,
`INVENT-4A` idea 1, `WEAK-SPOTS-ACROSS-ENGINES.md` §0; Triumviratus `NOVELTIES.md` (to the end of its §1), bullet `docs\3-data.md` and the head of `examples\advanced\inputs.rs`;
in our code only two lines: `ENABLE_CORRHIST_LOG` and `CORRHIST_LOG_STRIDE` in `search_engine.h`, and the call of `corrhist_log` in `search_v2.cpp`.
**Not read:** `eval_v2.cpp`, the caches, the self-play scripts. So every statement about what our evaluation can hand out, what a cache entry holds, what our game files
keep, and how fast the engine is, is "(not checked)".

**Web.** 28 searches in general terms, 22 pages opened (list in section 8). The pages were read through a tool that returns a summary with quotations, not the raw page, so
a quotation below is as that tool gave it. "[W n]" points to the list. Two documents could not be read (a thesis on network input sets and a set of conference slides, both
PDF) and one repository page was empty; they are named in section 7 and not used.

Units: mp, 1000 to a pawn, as in our evaluation.

---

## 1. The short version

Ranked by (chance to work) x (what it would give) / (effort). "Chance" means: gains in games at equal time, in the form described.

| # | idea, in one line | family | chance | gives | effort | can start |
|---|---|---|---|---|---|---|
| 1 | **Teach the concepts.** While training, the network must also predict the hand-written evaluation's named parts (king danger per side, winnability cell, passed-pawn part, threats). The extra outputs are dropped when the file is written | b, e | 35% | small to medium, free at play time | trainer only | first network |
| 2 | **A teacher with known faults.** The blend of search score and game result is set per kind of position, from the measured bias of our evaluation in that kind | b, c | 50% | small to medium; it is the only item that stops the network inheriting our two weak spots | no engine code | first network; its check today |
| 3 | **An interval, not a point.** A second output says how far the search usually moves this kind of position away from the static score; reverse futility, child futility and the lazy exit scale their margins by it | d | 40% | medium; ties evaluation and search together | one output + the readers | its table form is work-list item 3, now |
| 4 | **Network 0 is the hand-written evaluation.** The network starts as an exact copy of today's evaluation (its terms pass straight to the output, the learned part starts at zero), learns corrections, and the hand-written terms are then retired one by one, by measurement. What cannot be retired is our input set | a, e | 45% | large, and the most our own | large | first network |
| 5 | **Small specialist networks for the two weak spots**, added to the hand-written score only where our own labels say it is unreliable (exposed king with queens on; queenless with 1 to 3 pawns for the leader). Narrow enough to need no incremental update | e, f | 50% where it fires, 30% overall | medium where it fires; the full pipeline exercised years early | medium | while the HCE is the evaluation |
| 6 | **Flatten the training set over the evaluation's own labels**, not only over piece count, and seed the generating games from the weak-spot starts | c | 55% | small | small | first network |
| 7 | **The pawn part of the first layer comes from the pawn hash.** A whole first-layer vector per pawn structure, looked up, so pawn inputs can be as rich as we like (pairs, triples, passers with their relations) at no update cost | f, a | 40% | medium, later | medium | second or third network |
| 8 | **Train where the search reads the number.** Positions whose static score sat close to a pruning threshold in a real search count for more in the loss | c | 30% | small to medium | small once the log exists | first network |
| 9 | **A correction learned during the game as a function of features**, not of a hash key: the search's own error signal trains a small weight vector over the evaluation's terms (later over the network's hidden units) | d, e | 30% | medium | small; the offline check needs no engine change | now, as a check |
| 10 | **(Probably wrong; would matter most.) Labels for free from inside ordinary searches.** Every interior node already has a value or a bound at some depth; log a sample and train toward values and bounds. A hundred times more labels per hour of play | b, c | 20% | removes the one-desktop data limit | medium | the log today; the test at the first network |
| 11 | **A drawishness output** beside the value, used as side information: which of two equal moves keeps winning chances, when to trade, where to spend time | d | 25% for Elo, 60% for better behaviour | small in Elo | small | first network |
| 12 | **(Probably wrong.) A move-hint output used only when the ordered-move-list cache misses**, so its cost is paid once per position and kept by the cache | d, f | 10 to 15% | large if ordering on first visits is as poor as it could be | medium | later |

The three I would defend first: 1 (cheap and costs nothing at play time), 2 with 6 (they decide whether the network repeats our known errors), and 3 (it continues the trust
log that is already on the work list). Idea 4 is the one that would make the network most our own, and it is the largest.

---

## 2. What the field is doing now

**Well supported (measured in games by strong projects).**
- *Inputs that state relations between pieces.* Stockfish's threat inputs let its first layer shrink from 3072 to 1024 (`NNUE-STOCKFISH.md` §1.11, commit 8e5392d7); pawn-pair
  inputs followed in 2026 (f4bcd404), and bullet's advanced example already carries a `PawnPawnInputs` block (`bullet\examples\advanced\inputs.rs`). The price is in the
  forum record: "There is also a fixed overhead to speed, meaning that it will only become better with large NNUE", and one team reports no gain at all for its engine
  [W3]. Supported at the top, unproven for a small first network.
- *Routing by a cheap key* (output buckets, king buckets, experts by material): Stockfish's 192 slots, Triumviratus's experts +10.3 ± 4.3 (`NOVELTIES.md` §1). The limit is
  data per expert: in the one controlled study I opened, phase experts gained about +122 over one network with all the data and **lost 110 to 145 with half of it** [W7].
- *The data filter and the label mix* matter more than the shape at the start (both local reports). An academic note on dataset building says the same from the other side:
  drop positions whose static score and quiescence score differ by more than a margin [W2]; its evidence is thin (Xiangqi, no error bars).
- *Auxiliary training targets.* KataGo: removing the ownership and score targets made training 1.65 times slower, removing the opponent-reply target 1.30 times; stated
  principle: "whenever a desired target can be expressed as a sum, conjunction, or disjunction of separate subevents", predicting the subevents helps [W6]. Lc0's transformer
  networks train a soft policy, a game-result head, a value head, a categorical value and a **value-error** head together [W10]. **I found no NNUE that does this** (one
  search, so not proof).
- *Uncertainty read by the search*, in MCTS engines only: KataGo trains the network to predict the squared error of its own short-term value and weights playouts by it;
  with a variance-scaled exploration term the release was "about 75 Elo stronger" [W11]. In alpha-beta engines the nearest things are Stockfish's "complexity" number
  (`NNUE-STOCKFISH.md` §5) and margins taken from search statistics in one hobby engine [W15].

**Reported, mixed or small.**
- *Hand-made features beside the piece-square inputs in a small network.* One 2026 hobby engine: 768 inputs plus 166 hand-made ones (mobility counts, passed pawns by rank,
  king attackers, shelter). At 32 hidden units the plain network **lost 165 ± 69** to the hand-written evaluation it replaced, the same network **correcting** the
  hand-written evaluation gained +57 ± 28, and the 934-input network alone gained +35 ± 34; "Five kilobytes of extra input beat four times the hidden width" [W1]. 200 to
  600 games each and 10 million positions: a pointer, not a result. It is the only source I found that tests ideas 4 and 5 of this report in any form.
- *Loss for a three-way output.* Forum, developers of several engines: cross-entropy on win/draw/loss outputs was worse than squared error in two engines, −10 in one test;
  one engine reports a blend of both beating either; Stockfish's own answer is "It's just whatever works in practice" [W4].
- *Very small or coarse networks.* A ternary-weight hidden stack behind a 1024-wide first layer plays at "about 2600" on Stockfish's limited-strength scale, not a rating
  list [W12]. The claim that 16 to 64 hidden units beat any hand-written evaluation is a forum claim without numbers [W9]; the hobby engine above found the fit flat from
  16 to 128 units and +12.5 for 64 over 32 in games [W1].
- *A pawn-and-king network beside the main one*: "For Stockfish all typical implementations of additional pawn-king features have failed" [W13]. Pawn pairs as ordinary
  inputs later passed there (local report).

**Fashion, or not for one desktop.**
- *Networks that decide reductions or order moves in an alpha-beta search.* The one experiment with numbers lost "almost 100" at half the speed [W5]; a move-output network
  on a shared first layer was built and never measured [W14]. Nothing validated was found.
- *Large transformers that play without search.* Real, but the scale is the point: 270 million parameters, about 15 billion labelled points, and "robust generalization
  ... only arise at sufficient scale" (search summary of arXiv 2402.04494; the page itself not opened). A fine-tune of such a network on puzzles alone solved more puzzles
  and **lost about 260 Elo** [W18]: better on hard positions is not stronger.
- *Interpretability.* Probes find future moves inside Lc0 (92% for the move two turns ahead, where one line is best) [W17]; sparse decompositions of its layers exist
  [W19]. None of it has produced Elo. For us the direction runs the other way: we already have the concepts and can put them in (ideas 1 and 4).
- *Learning from the search tree instead of from games* is old and worked once: TreeStrap trained every node of an alpha-beta tree toward the deep value, and toward the
  bound where only a bound was known, to master level with a linear evaluation [W16]. Texel's tree sampling (`NNUE-ONE-PERSON.md` §4) is its living relative. Not fashion;
  neglected.

---

## 3. The ideas

Each has: mechanism, why, nearest known thing, needs, the test that kills it, when, speed. "Signature" means the few bits by which our evaluation says what a score is made
of (king danger band per side, share of safe checks and weak squares, winnability cell, pawns of the leader, queens on), as defined in `INVENT-4A` idea 1 and to be produced
by work-list item 3.

### Idea 1. Teach the concepts (families b, e)

**Mechanism.** The network is an ordinary small one, say (768 → 256) x2 → 1. In the trainer only, the 512 hidden values also feed a few extra linear outputs, each with its
own loss: (i) king danger in raw units for each side, (ii) the winnability cell as a 6-way choice, (iii) the passed-pawn part, (iv) the threats part, (v) the lazy
positional part our evaluation already keeps apart, (vi) phase. Total loss = main loss + 0.1 to 0.3 x the sum of the extra losses. When the file is written the extra
outputs are left out. The engine never sees them. The targets come from one traced call of our evaluation per training position, written by the data generator.

**Why it could work.** (1) Our score is by construction a sum of named parts, which is the case KataGo's principle describes [W6]. (2) Each position then gives about ten
labels instead of one, and the extra ones carry no search noise. With 100 to 300 million positions instead of billions, that is where a first network is short.
(3) The hidden units are pushed to hold quantities we know matter (attack on the king, a passer's state) instead of finding them late or never. **The step I trust least is
(3) for one hidden layer:** king danger depends on attacks, and a single layer over piece-square inputs may not be able to form it; then the extra outputs take capacity and
give nothing. KataGo's and Lc0's networks are deep.

**Nearest known thing.** KataGo's auxiliary targets [W6][W11]; Lc0's auxiliary heads [W10]. Different here: the targets are a hand-written evaluation's own terms, and the
network is an NNUE. Not found in the eight histories or in the searches.

**Needs.** Per training position ten more 16-bit numbers (section 5). No extra search. Training time unchanged to within a few percent.

**Kills it.** Two networks, (768 → 128) x2 → 1, with and without the extra outputs, three seeds each, at 5 million and at 20 million positions. Compare the main loss on
held-out positions and a 1,000-game match at fixed nodes per size. It dies if the pair is level at 5 million, where it should help most. Minutes per run on the 8 GB card.

**When.** First network. **Speed cost:** none.

### Idea 2. A teacher with known faults (families b, c)

**Mechanism.** Every first network in the histories was taught by its hand-written evaluation's searches, and "a network knows what its data shows it and no more"
(`NNUE-ONE-PERSON.md` §4, the Chess960 case). Ours would learn that an exposed king with queens on is fine and that a queenless lead with two pawns is worth more than it
is (`WEAK-SPOTS` §0.1, §0.8). So: (a) from games already played, measure per signature cell the curve from our search score to the real result; (b) where a cell's curve
sits off the common one, move that cell's labels: subtract the cell's mean error from the score, and give the game result more weight there (blend 0.5 instead of 0.75,
say); (c) cells that agree with the common curve keep the plain recipe.

**Why it could work.** (1) The bias exists per kind: the pawn-cap note has 0.67 / 0.74 / 0.86 of a claim with 1 / 2 / 3 pawns for the leader (`WEAK-SPOTS` §0.8). (2) The
game result is the one label our evaluation did not write. (3) Stockfish got Elo from a blunt form of this: dropping positions where score and result disagree, LTC
"3.30 +-1.8" (`NNUE-STOCKFISH.md` §4, 9ee58dc7). **Trusted least: (2).** A result is one noisy bit per game and was produced by the same biased engine on both sides; if
both sides misjudge an exposed king alike, the results do not show the bias either. The king case may need a second witness (deeper own search of the same position).

**Nearest known thing.** Result-agreement skipping and the blend schedule (Stockfish), a sigmoid constant fitted to the data's own curve (Ethereal, `a9e09b6`). Different:
the correction is per explanation, and it uses a fault list we already keep.

**Needs.** Games with a score per move and the result (section 5); a few thousand positions per cell for a curve, so about 2 million game positions for 200 live cells.

**Kills it.** No network. Draw the curves. It dies if every cell with at least 20,000 positions lies within 2 points of expected score of the common curve.

**When.** The check today, the use at the first network. **Speed cost:** none.

### Idea 3. An interval, not a point (family d)

**Mechanism.** A second output s beside the value v. Target: how far a search of fixed small depth moved this position from its static score, in win-probability units.
Two forms: one number trained on |search − static| (as KataGo trains the squared error of its short-term value [W11]), or two numbers trained as the 15% and 85% quantiles,
which gives a direction. Readers in the search, the same three as in `INVENT-4A` idea 1: the reverse-futility margin, the child-futility margin and the lazy-exit margin
are multiplied by a factor of s, clamped to 70..160%, and the base margins are lowered so that the number of cuts stays the same. The cut above beta reads the downward
quantile, the test below alpha the upward one.

**Why it could work.** (1) The error of a static score depends on the kind of position (two classes shown by hand, `WEAK-SPOTS`). (2) A network can learn it from pairs
(static, searched) that every training position already has. (3) Margins sized per position cut closer in dull positions and wider in doubtful ones at the same total.
In MCTS the chain is proved in games [W11]. **Trusted least: (3) in alpha-beta.** Our record has one near miss with |correction| as a signal for reductions, and Stockfish
used its "complexity" for four years for a few Elo at most.

**Nearest known thing.** KataGo's uncertainty weighting [W11]; Lc0's value-error head [W10], which I did not find used by its search; Stockfish's complexity; margins from
search statistics [W15]. Different: a learned, directed spread read by pruning margins in an alpha-beta search.

**Needs.** Nothing beyond the training set. One more output unit.

**Kills it.** Two tests, neither needs a network. (a) From the trust log: fit |search − static| on the evaluation's terms with any regression. Dead if it explains under 5%
beyond a constant and the phase. (b) Wrong reverse-futility cuts at equal cuts in the top against the bottom quarter of the predicted spread; under 1.5 to 1 kills the
readers and leaves the output as a diagnostic.

**When.** The table form now (work-list item 3); the output at the first network. **Speed cost:** one output unit; the readers cost what the correction tables cost.

### Idea 4. Network 0 is the hand-written evaluation (families a, e)

**Mechanism.** Three parts.
- *Pass-through.* score = Σ wᵢ · termᵢ + net(inputs). The termᵢ are our evaluation's term groups as computed today; every wᵢ starts at 1 and the network's last layer starts
  at 0. So **network 0 plays exactly like today's engine**, and the bench fingerprint must match. That is a pipeline check with a known answer, which none of the engines in
  `NNUE-ONE-PERSON.md` §7 had.
- *Concept inputs.* Beside the 768 piece-square inputs, about 120 on/off inputs written by our evaluation: king danger units per side in 8 rising bands, the share of
  safe checks and weak squares in 4, the winnability cell, the leader's pawn count, hanging pieces 0 to 3, passers by rank and state. They are few and are added to the
  first-layer sums after the incremental part, so they need no update logic.
- *Retirement.* Training moves the net and the wᵢ. Then, term group by term group, dearest first (the attack build behind king danger): train a version without that
  group's pass-through and inputs. If it holds at fixed nodes and gains at equal time, the group is retired and its code leaves the hot path. Whatever cannot be retired
  stays as an input the network gets from us. That remainder is our own input set, found by measurement, the way Stockfish found that threats were worth three times the
  width.

**Why it could work.** (1) A correction is easier to learn than the whole: the target is centred on zero and the material and piece-square part is already right. The
hobby engine saw exactly this order at 10 million positions: plain network −165, correcting network +57 [W1]. (2) Berserk's first network was worth +33 outside over a
strong hand-written evaluation; at 3300 ours will be a stronger teacher still and the plain first step smaller (`NNUE-ONE-PERSON.md` §9). Starting at zero loss instead of
from nothing may be the only way a first network is not a step back. (3) Retiring by measurement answers what the Stockfish commit left open: its remark that hand-written
code as input "did not materialize" was about a frozen evaluation and no test (`NOTES.md`). **Trusted least: the speed.** Network 0 costs today's evaluation plus a
network. Every hybrid in the histories ended with the hand-written path removed at a gain (Ethereal +11.1 / +8.5, `5e25d42`). The idea lives only if the ladder really
retires the dear terms; if king danger cannot go, the engine carries its dearest term for good.

**Nearest known thing.** Stockfish's material path "initialized to classical material values" (e8d64af1); Ethereal's small network trained as an offset on the static
evaluation (`513a93c`); Triumviratus's grafting, a new block added at zero to a frozen base (`NOVELTIES.md`), which this turns round; the 934-input hobby network [W1].
Different: the exact starting point, and retirement as the method for choosing inputs.

**Needs.** 10 to 20 million positions for the killing test, 100 to 300 million for a real first network; per position the term values (section 5). The 8 GB card is enough
for 256-wide networks (Koivisto retrained 50 million positions in "barely one hour").

**Kills it.** Offline first, three small networks on the same 10 to 20 million positions: (a) plain 768 → 64 to the search score, (b) the same net trained on
search − HCE, (c) as (b) with the concept inputs. Held-out error in win-probability units, on game positions and on in-tree positions separately. Dead if (b) and (c)
do not beat (a) clearly. Then the real one: 1,000 games at **fixed nodes**, (b) in the engine against the HCE. Under about +20 there, it cannot pay for its time.

**When.** First network; the offline half as soon as section 5's log exists. **Speed cost:** the whole network on top of today's evaluation at the start; falls with each
retired term.

### Idea 5. Small specialist networks for the two weak spots (families e, f)

**Mechanism.** A gate from the signature: (A) queens on and a king in danger band 2 or more; (B) no queens and 1 to 3 pawns for the leader. For each, a small network
(768 → 64) x2 → 1 trained only on gated positions, on search − HCE with idea 2's corrected labels. In play it is added to the hand-written score at gated nodes where the
lazy exit did not answer. **Arrangement:** a 64-wide first layer is rebuilt from nothing with about 30 vector additions of 64 values; that is a few hundred bytes of work.
So no incremental update, no stack of first-layer states, no refresh cache: the parts of an NNUE where the histories list most of the bugs are not needed.

**Why it could work.** (1) Narrow domains need little data: Ethereal's rook-ending network +5.5 (`3112e84`), its pawn-king network +25.8, Berserk's +12 to +20
(`NNUE-ONE-PERSON.md` §3). (2) It is aimed where we already know the hand-written score is off by 0.5 to 1.6 pawns. (3) It makes the whole chain (generator, trainer,
integer file, loader, checks) real while the HCE is still the evaluation. **Trusted least:** that a shallow search of ours, the teacher, sees the king error it should
teach. `INVENT-4A` has the same doubt. Class B is the safer half: tablebases and results witness it.

**Nearest known thing.** The small networks inside Ethereal's and Berserk's evaluations; Stockfish's second network for lopsided positions. Different: the gate is the
evaluation's own statement of where it is unreliable, and the network is a correction.

**Needs.** 10 to 30 million gated positions per class, from games started in those classes (`WEAK-SPOTS` E.5). About a week of generating at an assumed 10 to 30 million
kept positions a day; **the rate is not measured** (section 7).

**Kills it.** No network: the trust log. Dead if neither gated class shows a mean error beyond ±150 mp or a spread 1.5 times the median. With the network, before any
game: does HCE + correction predict the results of held-out games in the class better than the HCE alone? Then games from starts where it fires (our rule for narrow items).

**When.** While the HCE is the evaluation. **Speed cost:** one small network at gated nodes only; the share of nodes gated is a count to take first.

### Idea 6. Flatten the training set over the evaluation's own labels (family c)

**Mechanism.** Stockfish weights positions so that piece counts are evenly covered (6e0680ef). Do the same over signature cells: cap the share of any cell, raise thin
cells by starting generating games inside them. The seeds are positions from our own games in that cell, not a foreign book.

**Why.** A small set is dominated by quiet middlegames with safe kings; the cells where we are weak are rare in ordinary play and decide games. **Trusted least:** that
rare cells matter in proportion; over-feeding them takes the network's small capacity away from common positions. The puzzle fine-tune that lost 260 Elo [W18] is this
mistake at full size, so the cap must be mild (no cell above three times its natural share, say).

**Nearest.** Piece-count balancing; Chess960 data for Chess960 play. **Needs:** the signature per position. **Kills it:** a histogram of cells over a month of games; if no
live cell is under a tenth of a percent, there is nothing to do. Then two small networks, natural against flattened, in games from ordinary openings (harm) and from
weak-spot starts (gain). **When:** first network. **Speed:** none.

### Idea 7. The pawn part of the first layer comes from the pawn hash (families f, a)

**Mechanism.** first-layer sum = piece part (incremental, as everywhere) + pawn part (one vector of 256 16-bit values per side's view, looked up by pawn key). On a miss
the pawn part is built from every pawn feature we care to define: pairs on neighbouring files (Stockfish's set), triples, and each passer with its relations (Triumviratus
tested passed-pawn inputs at +7.0 and lists relations as untested). On a hit, which is nearly always, the cost is one vector read whatever the features were.

**Why.** (1) Pawn inputs gained in Stockfish and Triumviratus. (2) Rich pawn features are dear to update move by move, which caps what others can afford; a lookup removes
the cap. (3) This desktop's processor has a 96 MB cache: a table of 32,768 entries of 1 KB sits inside it. **Trusted least: (2) against (3).** A lookup of 1 KB is 16 cache
lines and may be slower than adding six columns; Stockfish chose incremental updates and wrote in 2026 that "memory bandwidth has become a bigger bottleneck" (5c4cef0b).
With three engines running the cache is shared.

**Nearest.** The pawn hash itself; the per-king refresh cache; a forum proposal to cache a pawn-king network's output and feed it to a hidden layer, answered with "all
typical implementations ... have failed" for Stockfish [W13]. Different: the cached thing is a first-layer vector of the one network, not a second network's score.

**Needs.** A network already 256 wide or more; billions of positions are not needed for pairs, but relations need pawn endings in the data.
**Kills it.** A counter in a fixed-depth run on a quiet machine: hit rate of a pawn table of 16K and 64K entries, and the time of a 1 KB read against six column adds,
with one and with three copies running. Dead under about 97% hits or if the read is slower. Before that, a graft test in Triumviratus's manner: add the pawn block at
zero to a finished network, train it alone; under +5 at fixed nodes it is not worth the code.
**When.** Second or third network. **Speed cost:** to be measured; this is the whole question.

### Idea 8. Train where the search reads the number (family c)

**Mechanism.** The search consults the static score against thresholds: beta + margin at reverse futility, alpha − margin at child futility, beta at stand-pat. An error of
300 mp far from every threshold changes nothing; 100 mp at a threshold flips a cut. So when a position is logged from inside a search, log d = the distance from its static
score to the nearest threshold it was tested against. In training, weight = 1 + k for d under half a pawn, falling to 1 beyond two pawns (k about 1 to 2).

**Why.** The network has little capacity; spend it where its number is used. **Trusted least:** thresholds move with every search change and with the network itself, so
the weights chase a moving target; and our own record says fit measures and Elo have gone opposite ways before.

**Nearest.** Stockfish's loss is 20% heavier when the network is too optimistic (1b7dea3f): a weight by direction, not by use. Uncertainty sampling in active learning picks
points near the model's own boundary; here the boundary is the search's. Not found elsewhere (inference from 28 searches).

**Needs.** In-tree positions (idea 10's log) with d. **Kills it:** from the log, the share of evaluated nodes where ±100 mp flips any decision. Above 60% or under 5%, the
weight is nearly constant or nearly unused: dead. Then two small networks at fixed nodes. **When:** first network. **Speed:** none.

### Idea 9. A correction learned during the game as a function of features (families d, e)

**Mechanism.** Correction history stores "this pawn structure: 0.2 too high". Replace the table by a function: c(position) = u · φ(position), where φ is 16 to 32 numbers
describing the position (today: our evaluation's term values, scaled; later: a narrow layer of the network) and u is a weight vector per side to move. At node exit, with
the same error and depth weight the correction tables use: u ← u + η · weight · (err − u·φ) · φ / (1 + φ·φ). u lives through the game; whether through the session is a
test.

**Why.** (1) Correction history is worth about +13 here from three hash keys (`SEARCH-V2.md` §5). (2) A hash key helps only on a revisit; a function of features helps on
the first visit to anything of the same kind. (3) It is `INVENT-4A` idea 1 without the cells: the signature table is this with φ as a one-hot code. **Trusted least:**
stability. The error signal inside one search is mostly about tactics of that position; a shared weight vector may swing with them.

**Nearest.** Correction history in all its keys; Stockfish tuning last-layer weights by games (`NNUE-STOCKFISH.md` §1.12), offline and slow; TreeStrap [W16], offline.
An online, in-search update of a readout over evaluation features: not found.

**Needs.** Nothing new. **Kills it:** offline replay of the correction log in the order it was written: predict each error from u·φ before updating. Dead if this lowers the
squared error on first-visit nodes by less than 10% beyond what the existing tables already give. **When:** the check now. **Speed:** one dot product of 32 at nodes that
read corrections, one update at exit.

### Idea 10. (Probably wrong; would matter most.) Labels for free from inside ordinary searches (families b, c)

**Mechanism.** A game position searched for 300,000 nodes gives one training label today. Inside that search thousands of interior nodes finished with a value or a bound
at 4 or more plies of remaining depth. Log up to 64 of them per search: the position, depth left, the value, whether it is exact, a lower or an upper bound, the window.
We already have the hook: `corrhist_log` is called at node exit with the state, the raw evaluation, the search value, the depth and the window, one node in
`CORRHIST_LOG_STRIDE` = 32 (`search_engine.h`, `search_v2.cpp`). Train as TreeStrap did [W16]: an exact value is a normal target; a bound costs only when the network is on
the wrong side of it. Weight by depth. A 4,000-game test would yield about 40 million labelled positions instead of 640,000, with no search added.

**Why it could work.** (1) It worked for a linear evaluation in 2009 [W16]. (2) The positions are the ones the search asks about, which is Texel's argument for tree
sampling (`NNUE-ONE-PERSON.md` §4). (3) Labels per hour are our scarcest thing. **Why I think it is probably wrong.** The values inside a pruned search are null-window
results at reduced depth, shaped by history tables, the transposition table and reductions; half are bounds; siblings are near-copies of each other. Texel, who had the
idea, paid for a fresh search per sampled position, presumably for these reasons (inference). And at cut nodes the position is usually one where a side has just blundered,
which is far from play.

**Nearest.** TreeStrap; Texel. Different from both: the labels are by-products of the games already played for testing, on an NNUE.

**Needs.** About 80 bytes a record; 40 million records are 3 GB per test, on `E:`, not in the synced folder.
**Kills it.** No network: take 100,000 logged nodes and search each again from an empty state at 5,000 nodes. Dead if more than about 15% of the logged values and bounds
are contradicted by more than half a pawn. If it survives: two small networks, 20 million in-tree labels against 20 million ordinary labels, 1,000 games at fixed nodes.
**When:** log from today; test at the first network. **Speed:** the log at stride 32 has a cost that must be measured before it runs under a timed test.

### Idea 11. A drawishness output (family d)

**Mechanism.** A second output D, the probability of a draw, trained on the three-way game result with its own cross-entropy loss; the value output keeps its squared-error
loss, since cross-entropy on the main output is reported worse [W4]. The search stays on one number. D is read only where two numbers cannot break alpha-beta: (a) at the
root, between moves within 100 mp of each other when ahead, prefer the lower D; (b) the owner's parked simplification idea becomes "trade when the trade lowers D";
(c) more time when D is in the middle; (d) high |v| with high D is the mark of a fortress or a dead ending: no reverse-futility cut on such a node.

**Why.** Our winnability cells are a hand-made D folded into the score; the lone-minor cap came from exactly such a class. A learned D covers classes nobody wrote down.
**Trusted least:** that anything is left once the value is trained on results too; then D is a function of v and adds nothing.

**Nearest.** Lc0's win/draw/loss head and the engines that train such outputs [W4][W10]. Different: in an alpha-beta engine, as side information with named readers.
**Needs:** results per position, which every set has. **Kills it:** from our games, among positions scored +1.0 to +2.0: does a simple model on the evaluation's terms
separate drawn from won with an area under the curve above 0.65? And how often per game do the two best root moves lie within 100 mp with material trades between them?
Under once per game, reader (a) has nothing to act on. **When:** first network. **Speed:** one output unit.

### Idea 12. (Probably wrong.) A move-hint output on a cache miss (families d, f)

**Mechanism.** Our engine keeps ordered move lists in a cache and promotes the cutoff move to the front. On a **first** visit the order comes from history, killers and
captures. Add to the network an output of 6 x 64 values (piece type and target square, for the side to move) on the shared first layer, as one hobbyist proposed [W14].
Compute it only on a cache miss at 3 or more plies of depth, only for the legal quiet moves (about 30 dot products), add it to their ordering keys, and let the cache keep
the resulting order. Target in training: the move that cut, at logged nodes.

**Why it would matter.** Ordering decides tree size, and other engines cannot amortise a hint this way because they do not keep the list. **Why it is probably wrong.**
The only measured attempt at a network for search decisions lost almost 100 [W5]; history tables are hard to beat; and our own rule says node savings under about 35% do
not show in games.

**Kills it.** No network. In logged first-visit nodes, put the move that eventually cut at the front and count the nodes saved at fixed depth: the most any hint can give.
Under 15%, dead. **When:** later. **Speed:** about one extra evaluation per cache miss.

---

## 4. The one general idea

**The hand-written evaluation is the network's coordinate system, not only its first teacher.** Elsewhere the old evaluation reaches the network through one channel, one
number per position, and is then deleted. Ours has names for what it sees, and each name can be used five ways: as an **input** (4), as a **target** (1), as a **key for
choosing and weighting positions** (2, 6), as a **key for trust** (3, 9), and as a **gate** (5). Seven of the twelve ideas are this one idea at different places. It is
also what would keep the engine readable after the switch: a report "the network corrects flank attacks downward by 0.4" needs the coordinates.

A second thread, for one desktop: **take more than one bit from every searched position.** Ten term targets per position (1), a spread (3), a draw probability (11), the
interior nodes (10), the distance to a threshold (8). Others solved scarcity with more machines.

Both threads say the same thing about today: what is worth keeping is the evaluation's breakdown per position and the search's own record of its errors, more than the
positions themselves.

---

## 5. What to log from today

Rules first: write outside the synced folder (`E:\chess_data\...`); tag every record with the engine generation and the bench fingerprint; never switch a log on inside a
running queue; measure the cost of each log once on a quiet machine before a timed test carries it.

**A. Games (almost free).** Every test game, self-play and against the judges, kept whole: start position, moves, and per move the score, depth, nodes and time, the result
and how the game ended. Whether our game files already hold score and depth per move is not checked; if not, that is the first thing to switch on. Store games, not
positions: positions can be cut out later under any filter, and bullet reads whole-game files ("heavily recommended to use a binpack-like format", `bullet\docs\3-data.md`).
Games against Stockfish and Berserk are for measuring (idea 2's curves, the weak spots); by the project's rule they are not teaching material.

**B. One traced evaluation per game position (cheap: one extra call per move played).** The term groups as 16-bit values (material and piece-square, king danger per side
with its channels, threats, passers, connectivity, the winnability factor and cell, the lazy positional part), the 12-bit signature, the phase. This is the target set of
idea 1, the input set of idea 4, the key of ideas 2, 5 and 6.

**C. A sample from inside the search (the existing correction log, extended).** Per record, about 80 bytes: position as bitboards with side, castling and en-passant
(40 bytes); remaining depth; raw static score; corrected score; search value; bound kind; alpha and beta; in check; lazy exit or full evaluation; signature; first visit
or revisit of the move list; index of the cutoff move in the list; distance to the nearest threshold tested; game and move number. At most 64 per search. Feeds ideas 3,
8, 9, 10, 12 and work-list item 3. Run it first in fixed-depth runs, then in a low-priority queue; in timed tests only after its cost is known.

**D. Per search at the root (free).** Score and best move per iteration, the pre-search's order against the final order, time used, how many times the best move changed.
For time management later and for idea 11's readers.

**Which games.** All of them, but mark the venue: ordinary openings, weak-spot starts, long time control. The long-control games are the most valuable per position (the
histories: more nodes per label beat more labels once there were enough) and the rarest.

**Volume.** A 4,000-game test is about 600,000 game positions. If the box plays 100,000 games a month, that is some 15 million positions a month with full play-depth
scores, at no cost in games: a twentieth of Berserk's first set, every month, before any generator is written (inference; the monthly game count is a guess).

---

## 6. What I would warn against

- **A permanent blend of hand-written evaluation and network.** Nobody kept one (Ethereal +11.1 / +8.5 on removing it; Stockfish's was worth about 2 Elo at the end).
  Ideas 4 and 5 are bridges; each needs the test that ends it. Do not read Stockfish's "did not materialize" as a failed test either (`NOTES.md`).
- **A second network for pawns and kings beside the main one.** Failed in Stockfish in every usual form [W13]; worked only inside hand-written evaluations.
- **Threat inputs or big input sets for the first network.** Fixed speed cost, pays with large networks and long controls [W3]; bullet's own list of beginner traps
  (`NNUE-ONE-PERSON.md` §7).
- **Experts and many buckets on little data.** −110 to −145 with half the data [W7]; over half of Stockfish's 192 slots were empty even at its size.
- **Cross-entropy for the main output**, because it is "the right loss" for win/draw/loss: reported worse in two engines [W4].
- **A network that makes search decisions at every node.** −100 at half speed [W5]. If tried, only where it is paid for once (idea 12) and after the no-network bound.
- **Feeding the network its hard cases.** Puzzle-only fine-tuning: more puzzles solved, 260 Elo lost [W18]. Stockfish mixed 2 billion "wrong" positions into 16 billion,
  it did not train on them alone (`NNUE-STOCKFISH.md` §4). Ideas 6 and 8 need caps.
- **Choosing a network by loss, or by any count.** Every history says games at fixed nodes; our own record says counts have closed ideas and never opened one.
- **Width at short time controls** (three failed tests in Stockfish, one each in Berserk and Ethereal).
- **Reading self-play gains of the first network as outside gains**: expect clearly less outside (`NOTES.md`).
- **Our own traps, which bite harder with a network:** a value that travels beside the score must live in the cache entry, not in a global (the signature, the spread);
  a silent fallback gives the same output at half the speed; integer overflow is quiet.
- **The 2025 `nnue.cpp`**: a memory, not a base (`NOTES.md`).
- **Interpretability tools as a route to strength.** Interesting, no Elo anywhere I looked.

---

## 7. What I could not settle

- **How fast we can label.** Positions per day at 5,000 nodes per move on three processes: not measured. Every data figure above assumes 10 to 30 million kept per day.
- **What each term of our evaluation costs in time.** Idea 4's ladder is ordered by it; I did not read `eval_v2.cpp`.
- **Whether our game files keep scores per move, and whether a pawn hash exists** in a form idea 7 could extend.
- **Whether one hidden layer over piece-square inputs can form attack-based quantities at all** (idea 1's weak step). The threat-input story suggests it does so badly.
- **Whether the spread of search − static is predictable** beyond material and phase. Work-list item 3 answers it.
- **Whether the correcting network of [W1] is real**: 600 games, one author, one engine near 2800 on a private scale. It is the only outside evidence for ideas 4 and 5.
- **Whether any NNUE engine already trains auxiliary outputs or a spread output.** Much of that community writes in chat rooms that are not indexed.
- **Result blending per class against a teacher biased on both sides** (idea 2's weak step).
- **Not read:** a master's thesis on NNUE input sets (mlomb.github.io/cs-master-thesis-doc/thesis.pdf) and NeurIPS 2025 slides on uncertainty-guided exploration in
  AlphaZero training: both came as unreadable PDF. An Lc0 fork said to use uncertainty weighting for "20 elo at LTC" (search summary): its page was empty. The papers
  on playing without search (arXiv 2402.04494) and on concepts inside AlphaZero (arXiv 2111.09259) were seen in search summaries only. Seven items below were read
  as abstracts only: W16 to W22.

---

## 8. Pages opened

| mark | page | used for |
|---|---|---|
| W1 | https://huggingface.co/shubhxho/sable-chess-net | 768 + 166 hand-made inputs; plain, correcting and standalone networks against a hand-written evaluation |
| W2 | https://arxiv.org/html/2412.17948v1 | filtering a training set by static against quiescence and search margins |
| W3 | https://talkchess.com/viewtopic.php?p=988632 | threat inputs: fixed speed cost, net size, one team without gain |
| W4 | https://talkchess.com/viewtopic.php?p=989424 | squared error against cross-entropy, win/draw/loss outputs |
| W5 | https://www.talkchess.com/viewtopic.php?p=930887 | a network for reductions: half the speed, almost −100 |
| W6 | https://ar5iv.labs.arxiv.org/html/1902.10565 | KataGo: auxiliary targets, 1.65x and 1.30x |
| W7 | https://arxiv.org/html/2401.16852v3 | phase experts: +122 with all data, −110 to −145 with half |
| W8 | https://talkchess.com/viewtopic.php?p=984394 | a relative piece-pair input proposal, untested |
| W9 | https://talkchess.com/viewtopic.php?p=987689 | claims about very small networks |
| W10 | https://arxiv.org/html/2409.12272v1 | Lc0 transformer training: auxiliary heads, value error |
| W11 | https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md | short-term value error, uncertainty-weighted playouts, optimistic policy |
| W12 | https://huggingface.co/JoshChomps/chesster | ternary hidden layers |
| W13 | https://talkchess.com/viewtopic.php?p=924777 | pawn-king network beside NNUE |
| W14 | https://talkchess.com/viewtopic.php?p=923514 | a move-output network on a shared first layer, unmeasured |
| W15 | https://www.talkchess.com/viewtopic.php?p=987228 | margins from search statistics; mirroring and buckets in a small engine |
| W16 | https://papers.nips.cc/paper/3722-bootstrapping-from-game-tree-search | TreeStrap (abstract) |
| W17 | https://arxiv.org/abs/2406.00877 | look-ahead inside Lc0 (abstract) |
| W18 | https://arxiv.org/abs/2608.27757 | puzzle-only fine-tune loses about 260 Elo (abstract) |
| W19 | https://arxiv.org/abs/2604.10158 | sparse decomposition of Lc0 (abstract) |
| W20 | https://arxiv.org/abs/2606.25176 | a policy re-ranking an engine's candidate moves (abstract); not used above |
| W21 | https://arxiv.org/abs/2403.03950 | value learning by classification (abstract); not used above |
| W22 | https://arxiv.org/abs/2607.26946 | an uncertainty gate in Go (abstract, no numbers); not used above |
