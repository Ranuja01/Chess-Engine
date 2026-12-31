# Skeptic 5a: the panel's findings, attacked (2026-12-31)

Reader 5 of `SYNTHESIS-BRIEF.md`, findings only (the inventions belong to 5b; `INVENT-*` was not opened). Read: the brief, `README.md`,
`PANEL-NOTES.md`, the three panel reports, `WEAK-SPOTS-ACROSS-ENGINES.md`, and from our side `SEARCH-V2.md`, `ROOT_SEARCH_MODEL.md`,
`TT-EVAL-DESIGN`, `THREATENED-PIECES-DESIGN`, `RECONSTRUCTION-LEVERS-PLAN` (whole), `EVAL-V2-PARKED-REGISTER` (whole), `S3-HISTORY-PROGRAM`
§2, §9, §11, §11a, §13, §14, `CAPTURE-REDUCTION-DESIGN` §2, §6, §9, §10, `ENDGAME-PAWN-CAP-DESIGN` §5-§7a, `SEARCH-TUNING-PLAN` §5h,
`SEARCH-DEFECT-REGISTER` §4, §6b (parts), §6e, `REFERENCE-BENCH-LADDER` (head and the anchor rows). Commits opened in the clones: Berserk
e151f22, 227c460, 60d36d3; Weiss cca90ea, 1d719e7; Koivisto 2cbff95c (#150); Ethereal 1b2726a. Code: three greps, `search_v2.cpp` and the
preset in `search_engine.cpp`. Nothing was built or run. "(inference)" marks what no source states.

**Three things to know before the items.**
1. **Almost nothing on the three lists can be read in half a day of games.** After the readers' own deflation the expected sizes are +2 to +6.
   4,000 games at 10+0.1 resolve about ±8, 2,000 at 40+0.4 about ±15. So a "do next" that goes straight to games mostly produces one more
   level result. What can be decided cheaply is whether an item deserves games at all.
2. **A count can close an idea here; it has not been able to open one.** Three signals passed their counts in December and then lost in
   games: the history skip by reduced depth (skipped moves beat alpha 0.24 times as often, then −15.5), the distance below alpha (met its
   rules, then −8.6), not-improving in the reduction (0.20 times the rate, then more nodes). The losing-capture reduction is the one that
   passed and won. Read every "count first" below as a filter that removes, not as a forecast.
3. **Changes that thin the tree have read worse against Stockfish 18 than in self-play three times in two weeks** (a3, `q`, `nd`; reader 2,
   A, view 5). Five of the readers' items thin the tree. None of the three lists uses this to rank.

## 1. Errors found in the panel and in the notes (beyond the one in `PANEL-NOTES.md`)

| where | claim | what the record says |
|---|---|---|
| reader 2, Do next 8 and D row 1; reader 3, D5 | check extension off "needs no build", was never removed; "four other forms are built and untested" | **Played.** #286 (11-21): `CHECK_EXTENSION=0` +2.8 (95% −9.1 … +14.6), 2,000 games, and **+1.3% nodes a move**, so it frees nothing. Form 3 #288 +3.1 (−8.2 … +14.4), form 1 #289 −5.6 (−17.3 … +6.1), form 4 inside combo4 (`SEARCH-DEFECT-REGISTER` §6b; S5 singular design §7). All before the singular package |
| reader 2, C1; `PANEL-NOTES` line on #351 | continuation history played "with every consumer at its old constants", statScore "not re-fitted" | The reduction's statScore **was** re-fitted for the arm (3374 / 5461, `S3-HISTORY-PROGRAM` §11a). Reader 2's arm (a) is #351's `cf` over again. What stayed at borrowed values: the ordering weights `CF_W*` (Stockfish's half) |
| readers 1 and 2 | Ethereal "loosened the skip once the reduction existed, +4.2 / +4.5" | 1b2726a: +4.19 / +4.45 is the bigger reduction **and** the looser limit against master. The looser limit against the reduction alone is **+0.57 ± 1.32 over 96,920 games**. The loosening has no measured worth |
| readers 2 and 3, `TT-EVAL-DESIGN` §5 | Koivisto #150 shows improving in reverse futility "passed only with the threat condition" | Commit 2cbff95c (2021-10-25): +10.44 ± 5.33 (4,496 games, 8+0.08) and +6.02 ± 4.00 (9,000), bounds [0, 5]. It is the step **with** the guard against **no step at all**, on a **network** (v7.0; `KOIVISTO-HISTORY` line 359 lists it under "network"). The failed plain version is not in the log: `KOIVISTO-HISTORY` §5.1 marks it as inference. Only reader 1 says "after the net" |
| readers 1 and 2 | Berserk "+5.6 / +5.8 for dropping the depth test" beside the hand-written figures | 60d36d3 is 2022-12-01, long after Berserk's network: a network figure, not marked |
| reader 2, row 26 and backlog | mate-score bundle "re-test due since 11-19" | Re-tested 11-21, #285: −7.3 (−18.7 … +4.1), z −1.26, parked; information legs #287 level. The register's §4 row is stale, §6b has the result |
| reader 2, Do next 5 | ProbCut is "built; one margin" | Built in a form our own audit calls defective: its child bypasses `score_move` (no repetition test, table probe or extension; register line 188), it reads the square's exchange value, has no quiescence pre-test and no table write (`S5-PRUNING-AUDIT` §1.5). It is a rebuild |
| reader 3, row 3 and B4 | the learned swing table is Koivisto's alone | IvanHoe and Gull 3 have it, and it is already a row of ours: "learned max positional gain per (piece, from, to)", never tried (`EVAL-V2-PARKED-REGISTER`, search phase) |
| reader 1, item 1, second partner | the null-move eval gate, "not read with a better eval behind it" | #319: −0.03% nodes, because the null searches it stops already return at once. A better eval does not change that. No partner there |

## 2. Every item on the three "do next" lists

Numbers 1 to 6 under each item are the brief's six questions: source, carry-over, our record, partner, the argument against, verdict.

### 2.1 The stored score as the node's eval (reader 1 no. 1, reader 2 no. 1)
1. Weiss cca90ea, 2020-09-08, hand-written: +10.78 ± 6.91 (4,966 games, 10+0.1) and +12.09 ± 6.83 (4,052 games, 60+0.6), bounds [−1, 4]; the engine's level then is not in the log. Stockfish 2010: "+14" on 908 games, no error bar (about ±20). Reckless +10.3 (2023) and +6.1 with correction history (2025, network). Berserk: in from week 4, no test of its own.
2. Shrinks: in the main search only reverse futility reads the value here (null gate inert, razoring off); correction history already moves the same eval (the Reckless-2025 case); quiescence has its own cache, which already holds a searched score for many stand-pat nodes; the table is one entry, always replaced. Enlarges: child futility reads it too, which is ours.
3. Untried. Written on `tt-eval`, registered at +5 (−4 … +14).
4. The margins as partner: plausible, not shown for this signal. Our 2×2 (+62 ± 39) was for an eval **term**. Block 3 leaned `RFP_MARGIN` to about 555 with no stored score at all (pooled z −2.10), so "form + tighter margin" must be read against "tighter margin alone": a pair needs its fourth cell or the margin's own lean is booked to the pair.
5. Against: by its own registration 4,000 games cannot separate it from zero, and it thins the tree (point 3 at the top). Cheaper: the design's step 1 counters (how often each place holds a score, changes the eval, makes or undoes a cut) and the fixed-depth screens. If bit 1 changes under about 2% of cut decisions and nodes are not down, no games.
6. **Stands**, as designed: counters, screens, one form, 4,000 games, judges. Not reader 1's three legs. The best-supported item on any list, and still only two hand-written measurements with an error bar (both Weiss).

### 2.2 Continuation history with its readers (reader 1 no. 2, reader 2 no. 3)
1. Weiss +44.7 / +34.0, Ethereal +23.7 / +34.5, Berserk +16.5 and +8.0: each the **first** continuation table over plain history. On a base like ours: Reckless +6.9 and +5.1 (network), Berserk's 4-ply key +2.3 / +5.0.
2. We already have a 1-ply continuation table in ordering and in the statScore, the move cache and threat ordering. What `CONT_FORM` adds is the key (piece and square) and plies 2, 4, 6.
3. #351: +7.3 (−4.2 … +18.8), 2,000 games, statScore re-fitted. **Mechanism reads were nearly nil: first-move cutoffs 90.74% against 90.67%, bench nodes −0.96%, late-mover rates unchanged.** The 1-ply key alone: −0.6 ± 12.6 over 4,000 (earlier) and +1.2 (−9.8 … +12.2).
4. Readers moved with it: shown in Weiss for a first table. Here the reader that matters was moved already. History pruning on the new sum is close to #357 again, because the sum it would read barely changes (inference from the cutoff rate).
5. Against: a real +3 to +5 needs about 16,000 games; reader 1's "one 40+0.4 leg of 2,000" reads ±15. Nothing cheaper exists; the cheap reads were made and say "small".
6. **Falls as a games item now.** Backlog with its own trigger (longer control, or the picker). One piece of it is a different question: see 4.5.

### 2.3 A capture-history guard on the gen 7.15 cut (reader 1 no. 3, reader 2 no. 6)
1. Weiss: capture history alone −4.2 / +3.7, overriding the exchange value both ways +2.8 / +4.2 and +3.5 / +5.7. Ethereal: see table 1; the chain is weaker than quoted.
2. Their cut was a skip with no reduction beside it; ours reduces first. Our capture table ages per search since gen 7.13 and gets no malus when a quiet cuts (`CAPHIST_QUIET_MALUS` off).
3. A bar of 0 kept 53 to 67% of losing captures at full depth; with no bar only 0.17% of the reduced ones would have beaten alpha (design §6, cold tables). So there is almost nothing for a guard to save in the reduction. On the skip the cost is real on puzzles (−7.5 pp at ply 2). **But `q`, a guard that won back nearly all of those misses (+2.8 pp, z +8.5), was level in self-play and lost to Stockfish 18 twice (−4.3 and −2.2 pp).** The cost this guard is meant to repair has been repaired once, and games did not pay for it.
4. Partner (a bolder slope once guarded): only plausible. Block 3 left the slope where it was in both runs (z +0.50, +0.56).
5. Against: the `q` result. Cheaper: both readers' count, on warm tables: do losing captures above the bar beat alpha at least three times as often as those below? `selfplay/_queue_362_sac.sh` is the second read.
6. **Only a count first**, low on the list.

### 2.4 The improving step of reverse futility, guarded by threats (reader 1 no. 6a, reader 2 backlog C6, reader 3 no. 1)
1. See table 1: one measured source, on a network, and not a test of the guard. Berserk c6881cd has no number. Reckless one line, +1.8 / +2.0 (network).
2. A network does not see a hanging piece; our eval has a threats term (gen 6.4) that prices it before reverse futility reads the eval. That is the most likely reason our count found nothing.
3. Blanket gate −5.8 / −30.0. Count of 12-22: wrong cuts with a piece attacked against none, 1.22 / 0.98 / 0.69 on three sets; among cuts within 250 of beta 4.4 / 2.7, 3.7 / 2.3, 2.9 / 2.5 (the last within noise). The step itself is unproven here: alone +8.3 (−3.1 … +19.8), and block 3 leans it down (pooled z −2.24, under the bar).
4. Dependence: not shown anywhere. A guard on a cut that may be worth nothing is worth nothing.
5. Against: reader 3's 2×2 is four cells of games on a step whose own value is inside the noise. Cheaper, and already written: the counters of `RFP_IMPROVING_GUARD` on the `tt-eval` build, with the rule "held under 3%: closed without games".
6. **Only a count first**, and it rides free on 2.1's build.

### 2.5 The endgame scale as one object (reader 1 no. 5, reader 2 no. 2, reader 3 no. 3, WEAK-SPOTS E.4)
1. Berserk 227c460 (2021-04-20, between 2933 and 3131, hand-written): +13.72 ± 7.55, 3,648 games at 8+0.08, bounds [−1, 4]. Koivisto #77 +13.76 ± 7.42. Weiss +7.6, then +9.4 / +3.0 on the endgame half. Texel's rook-ending table: −0.6 overall, +10 on 7,944 rook-ending games.
2. They had no scale before (inference, reader 1 G5); we have one from two pawns, cells that raise it, and a lone-minor rule. Berserk refitted its whole evaluation in the same commit (reader 2 G5).
3. #363: −1.3 (−8.8 … +6.2), calibration fixed (a one-pawn claim from 0.51 to 1.11 of its worth), +10% nodes in endings; with margins scaled, still +4.3%. Never read where it fires.
4. Partner (`ONEMINOR`): same function, opposite sign. **`ONEMINOR` worsens calibration by 14% where it fires and won games (z about +2.9 by start type); the ramp fixed calibration and won nothing.** Twice, then, calibration did not predict games in this function. A 2×2 would be readable; it is a full day.
5. Against: "the claims became right" is the only evidence for the ramp, and our record says that kind of evidence runs against Elo. Cheaper, with no box time: #363's 4,000 games exist. Score each arm on the games that reached an ending with one to three pawns for the leader (the lone-minor and Texel method, WEAK-SPOTS E.5a), the same split for rook endings by asymmetry, and WEAK-SPOTS F-B1 and F-B3.
6. **Only a count first** (a re-read of games in hand). The narrow-start match only if the subset shows +5 or more at z above 1.

### 2.6 King danger: the curve (reader 1 no. 6b, reader 2 no. 7, reader 3 B10 as backlog)
1. One document, `WEAK-SPOTS`, one reader's hand counts, checked against a trace for one position. Game 58 supports it; game 70 goes the other way with the same change.
2. Texel and Koivisto were strong with a cap; Stockfish 11's uncapped term reads game 70 worse than ours.
3. Never played. `KS_V2_MAX` 8000 is a static read only. The fit moved the limit up, not down.
4. Partner (steep only for safe checks and weak squares): rests on two games.
5. Against: three positions. Cheaper: WEAK-SPOTS F-A1 and F-A2 on a corpus we have, and a Stockfish 11 trace of game 70.
6. **Only a count first**; all three readers agree on that, and it is right.

### 2.7 The root: one ply less after a fail high, then a narrow window (reader 2 no. 4; reader 1 backlog)
1. Berserk e151f22 (2021-07-07, about 3250, hand-written): +21.58 ± 8.92, 2,112 games, 8+0.08, bounds [−1, 4], with a window of 10 centipawns. Reckless +4.6 (network).
2. Our window is 50 centipawns, so fail highs are rarer. Every pass re-runs the pre-search. The razor reads the last iteration's scores (C1 lost for that reason).
3. Reader 2's premise is wrong (`PANEL-NOTES`). Failed passes hold 9 to 14% of nodes on ordinary positions, both directions together; a drop of one ply on the fail-high part saves a few percent at most (inference), far under what games see.
4. The narrow window needs the savers: shown in Berserk's order only.
5. Against: the saving has a ceiling we can count. Cheaper: the `[aspiration]` counters on gen 7.15, share of nodes in fail-**high** passes.
6. **Only a count first**; under 5% it belongs to `nd`'s fair test, as reader 1 has it.

### 2.8 ProbCut (reader 2 no. 5; reader 1 backlog)
1. Stockfish 2011 +6 ± 5.4 and +7 ± 4.2; "~10" by ablation far above us; Berserk +5.9, "worthless" short and +4.3 long later; Koivisto +4.5 with an own threat; Ethereal −9 on removal.
2. Our multi-cut already returns at table-move nodes where a second move holds beta at reduced depth: part of the same nodes.
3. No verdict on search v2, and no playable form (table 1).
4. No partner needed.
5. Against: +3 after deflation, a rebuild, unreadable in a day. Cheaper: the audit's own test (tries, cuts, nodes in failed tries at fixed depth) once rebuilt.
6. **Falls from "do next"**; backlog.

### 2.9 Double extension (reader 1 no. 4; reader 2 backlog)
1. Weiss a15b415 (2023, hand-written, far deeper than us): +11.5 ± 7.2 / +11.2 ± 6.8. **Berserk, hand-written, at the level nearest ours: +2.90 ± 2.29, later +1.21 ± 1.04.** Stockfish "about 10" and Reckless +9.4 are network.
2. We search about 13.5 plies at 10+0.1. Every spending item of ours has lost depth and games at the long control (combo4 −16.3 at 40+0.4 with 0.9 ply lost).
3. Untried.
4. The per-line limit: shown (Stockfish, Berserk).
5. Against: reader 1's closing rule ("under +5 at 40+0.4", 2,000 games) cannot be met or missed at ±15. Cheaper: how often the excluded search fails low by twice the margin, and the node cost at fixed depth.
6. **Only a count first**; games when 3.4's measurement says depth is not our shortage.

### 2.10 A noisy draw score with the upcoming-repetition rule (reader 1 no. 7; reader 2 backlog)
1. Berserk +9.15 ± 5.66, Koivisto #54 +9.48 ± 5.98 (its own code comment doubts it), Weiss +3.1 / +5.3. Three hand-written measurements, all self-play.
2. Our scores are in 1/1000 pawn, so "a few units" has to be converted (their 1 to 8 units are 0.005 to 0.08 pawn). Our code has had tests on a score of exactly 0 (gen 5's fix, `FIX_DRAW_EXIT`): read those first.
3. The whole perpetual family was sized on 12-22: at most 2 to 5 Elo (register §6e). The rule is built and missed its bar.
4. Partner: plausible only.
5. Against: under 5 Elo by our own count, so games will read level. Cheaper: the three positions of §6e and `lost_wins.py`.
6. **Stands in a smaller form**: both together on the hygiene bar, when the box has a free day. Not a strength item.

### 2.11 Check extension off (reader 2 no. 8)
Done (table 1). What is new since is the singular package. **Falls**; the cheap residue is the bench with `CHECK_EXTENSION=0` on gen 7.15: games only if the tree is now smaller without it.

### 2.12 One colour's late moves reduced more (reader 3 no. 2)
1. Koivisto alone: first test 400 games (+49.85 ± 25.36), #35 +4.84 ± 3.76, #48 only as a pair. Reader 3 could not tell which half is intended.
2-3. Untried here. 4. The pair with the repair from the child is stated by its author, twice tested.
5. Against: point 2 at the top. A count that separates is exactly what #345 had.
6. **Falls from "do next"**; backlog, for the next reshaping of the reduction.

### 2.13 A dry run of the tuner; the tree against the corpus (reader 3 nos. 4 and 5)
Neither costs games. The simulator's main answer is known ("a lever worth 1 to 3 Elo does not show in 12,800 games", tuning plan §5h), but it sizes a block: **stands**, before any block 4. The tree sample is one engine's method, never isolated, on a network: **backlog**, to open with the retune arc.

## 3. The questions of the brief

### 3.1 Where the readers agree: three pieces of evidence, or one read three times?

| item | readers | independent measurements behind it | verdict |
|---|---|---|---|
| stored score as eval | 1, 2 (3 comments) | Weiss (two controls, hand-written), Stockfish 2010 (no error bar), Reckless and Berserk (network) | two real ones; three readers of the same four lines |
| continuation history | 1, 2 | three first-table adds that do not apply; one comparable (Reckless, network); **our own #351** | our number is the evidence, and it is unresolved |
| capture-history guard | 1, 2 | Weiss (two tests); Ethereal's adds nothing; our `q` speaks against | one source, one counter-example of ours |
| improving step with a threat guard | 1, 2, 3 | Koivisto #150 once (network, not a test of the guard); our count against; block 3's lean (pooled z −2.24) | **one source read three times**, plus `TT-EVAL-DESIGN` reading it a fourth |
| pawn ramp | 1, 2, 3 | Berserk, Koivisto, Weiss: three real hand-written tests, all "no scale before" | three for "a scale beats none", none for "a ramp on top of ours" |
| king curve | 1, 2, 3 | `WEAK-SPOTS` only | **one source read three times** |
| root depth drop | 1 (backlog), 2 | Berserk once | one |
| ProbCut | 1 (backlog), 2 | four engines, small each | real and small |
| double extension | 1, 2 (backlog) | Weiss (large), Berserk (small), two network | they disagree by level and eval |
| draw noise | 1, 2 (backlog) | three hand-written self-play tests | real and small; capped by our own count |

### 3.2 Reader 2's "our verdict no longer stands": which to reopen

| row | reader 2 says | check | reopen? |
|---|---|---|---|
| 12 history pruning with the capture pair, +5.5 (−2.5 … +13.5) | unreadable, leaning good | **Its own trigger 2 fired** (the singular package changed the late movers). Three reads of ours lean up: +6.4, +8.9, +5.5 (not independent: the parts were picked because they read well) | **Yes**: the one reopening backed by our own numbers and our own trigger |
| 17 node's own store, −9.0 (−20.7 … +2.6) | tested without readers or a replacement rule | True that the table is one entry, always replaced; `TT_REPL_FIX` exists, bench only. The explanation is a guess (reader 2 G2) | **Yes, as a pair**, after 2.1 is decided; fixed depth first |
| 35-37 pawn scale, −1.3 | does not exclude what four engines got | true, and never read where it fires | **Yes, by the re-read of 2.5**, not by a new match |
| 38, 39, 45 king curve | not a verdict on the curve | true: never played | by counts (2.6) |
| 21 correction at the stand-pat | count against games, not settled | true | only on top of 2.1's stand-pat bits |
| 9 ProbCut | no verdict | true | backlog, as a rebuild |
| 15 continuation history | a real small gain, unresolved | unresolved is right; "real" is not known | not now (2.2) |
| 25 aspiration | never tried narrow with its partner | premise wrong | no, with `nd` |
| 1 the guard on the improving step | not covered by our count | half true: the count was of all cuts, and has a hint near the line | the counter only (2.4) |
| 6 combo4 | close the trigger | −16.3 (−33.8 … +1.1) at 40+0.4 and +29% nodes agree with every history | keep parked (our rule), give it no slot |
| 7 check extension | unreadable, test the removal | done (#286) | no |
| 26 mate bundle | due since 11-19 | re-tested 11-21, parked | no |
| 2 reverse futility's reach | unreadable | the 12-22 count dropped the reach (2.1% wrong at 7 to 8 plies, no saving) | no |

### 3.3 What all three missed
1. **Our own fired triggers were ranked below borrowed ideas.** History pruning with the capture pair (3.2); the evaluation retune (its trigger "play depth up two plies" has fired, 12.0 to 13.7; the fit is 1.19 M rows from a shallower search; threats and the king channels were never in the fitter). The histories' biggest tuning gains came from new data from the engine's own newer games (Texel +39.4, Ethereal +10.5 / +12.8). Reader 2 has it as a backlog line; nobody weighed it against a search item.
2. **Skipping quiets by exchange value has never had a valid test here.** Every history has it early (Berserk week 1; Stockfish "+17", 2010; Ethereal −42 for the family on removal). Ours is off, and its one test is void: the branch still calls `see(move.to_square, …)`, the square's value, not the move's (checked in `search_v2.cpp` today). Only reader 2 names it, as "when someone is in that function".
3. **Equal nodes is where the gap shows, and nobody proposed to measure it.** `REFERENCE-BENCH-LADDER`: at our node budget Stockfish 11 searched five plies deeper on the same positions (measured on an older build); against Stockfish 1.1 at 60+0.6 gen 7.11 was 0.8 ply shallower and 20% slower, and still +45. Reader 1 asks the question (section G1) and lists no item for it. See 3.4.
4. **The control.** Every parked search item was read at 10+0.1 only (reader 1, B4), and the families that read low short everywhere are the ones we parked. No list turns that into a rule for which item gets its one long leg.
5. **A table bigger than the cache.** The 1-ply continuation table is 134 MB against 96 MB of L3. Its 3 MB replacement (`cf1`) was level twice in games (−0.6 ± 12.6 over 4,000; +1.2) and 4.7% faster alone on the pinned bench, which did not show in games (never explained). The 16-byte table entry gained 1% alone and 6% with three copies running. `cf1` was never timed with three copies.
6. **The Stockfish 18 pattern** (point 3 at the top) as a ranking rule.
7. **What our record says about counts** (point 2 at the top). Reader 3's whole list and half of the other two end in "count first" without it.

### 3.4 Past an engine rated 3131 by its parts, near 2870 by estimate
Possible explanations, with what our record already holds:
- **(a) The estimate is off.** It hangs on one anchor (Stockfish 1.1 put at about 2760 by interpolation), ±50 for control and hardware, then a chain of judge gains. Good for 50 to 80, not for 260. #366 answers it.
- **(b) The tree: parts by name, not by form.** Reductions capped at two plies, none at the root, a pre-search on 25 to 28% of the nodes, null move barred from plies 1 and 2, no stored move at the node, quiescence that never reads the main table. Our own ladder says we sit "at the un-pruned end".
- **(c) Speed.** 1.5 to 1.6 M nodes a second against Stockfish 1.1's 1.86 M on the same machine; Berserk's hand-written builds were probably faster still (inference, not in any report).
- **(d) The evaluation per node.** Berserk's was fitted from zero on millions of positions days before 2933 and refitted about a hundred times; ours has one fit.
- **(e) A count of parts is not strength**: each of theirs was accepted in an engine built around the others (the brief's own warning).

**The one measurement: build Berserk 3.2.1 (plain C, CCRL 2933) and play it twice, at equal nodes a move and at equal time, depth and nodes a second logged for both.** About 1,000 games a leg, two to three hours.
- Level or ahead at equal nodes, behind at equal time: speed (c).
- Behind at equal nodes while it searches two or more plies deeper: the tree (b). Nominal depth is not comparable across engines, so this needs the gap to be large.
- Behind at equal nodes at similar depth: the evaluation (d).
- Ahead in both: the estimate (a), and the mismatch is gone.
Berserk 4.2.0 (3131) afterwards gives the slope. This comes before any of the games items: (b) says the next gains are in the cap, the root and the reductions; (c) in the picker and the tables; (d) in the retune.

## 4. My list

Ordered. Only 2 and 3 take a day of games; the rest decide whether games are deserved.

| # | what | partner | test | closes it |
|---|---|---|---|---|
| 1 | **The yardstick**: Berserk 3.2.1 at equal nodes and at equal time (3.4) | none | two legs of 1,000 games, depth and speed logged | it is a measurement; its result orders the backlog |
| 2 | **Stored score as eval** (2.1), with the improving-step guard's counters on the same build (2.4) | margins, but only as a full 2×2 | counters, screens, one form, 4,000 games, judges | counters: under 2% of cut decisions changed and nodes not down, no games. Games: z above +2 goes to the judges; level is parked with both margins for the final tune; z under −1 closed. The guard: held under 3%, closed |
| 3 | **History pruning with the capture pair, on gen 7.15** (3.2) | the two parts act on separate tables; played as one arm, as #357 | re-bench, then 4,000 games on fresh seeds; the rule written first: fresh z above +1 **and** pooled with #357 above +2, then judges | fresh read at or below zero: closed until the final tune. Watch the Stockfish 18 leg: it thins the tree |
| 4 | **Endgame scale, from games in hand** (2.5) | `ONEMINOR`, `CAP_MARGIN_PCT` | #363's games split by leader's pawns at the ending; rook endings by asymmetry; WEAK-SPOTS F-B1, F-B3 | subset under +5 or z under 1: the form waits for the retune; otherwise a match from narrow starts, ramp × cell |
| 5 | **King term, two counts and one trace** (2.6) | curve with composition and onset | WEAK-SPOTS F-A1, F-A2; Stockfish 11 on game 70 | our ratio 0.6 or more in the top band: game 58 is one case |
| 6 | **Quiet moves skipped by their own exchange value** (3.3, 2) | LMP and child futility cover part of the same moves: count the overlap | fix the call; fixed-depth nodes and wrong skips with the verification build; games only at 5% fewer nodes and under 0.5% wrong | under 2% of nodes: closed as redundant |
| 7 | **Root: nodes in fail-high passes** (2.7) | the depth drop, then the window | counters on gen 7.15 | under 5% of nodes: belongs to `nd` |
| 8 | **Capture-history bar on warm tables** (2.3) | the slope | the 3× rule; the sacrifice sets | no separation, or no gain on the sets at under 2% more nodes: closed |

**Backlog** (what brings each back):
- Continuation history `cf`: a long-control slot of 4,000 games, or the picker.
- `cf1` as a speed item: one pinned timing with three copies (3.3, 5); under 2% faster, closed.
- Double extension: when item 1 says depth is not our shortage; count first, then 40+0.4 with at least 4,000 games.
- ProbCut: after item 2, rebuilt (quiescence first, the move's own exchange value, through `score_move`).
- Node store with "keep deeper, keep the move": after item 2 ships or closes; then internal reduction.
- Draw noise with the upcoming-repetition rule: a free day, hygiene bar, after reading every test on a score of 0.
- Check extension off: only if the gen 7.15 bench is smaller without it.
- Evaluation retune on games of today's engine, threats and king channels in the fitter: after items 4 and 5 settle their forms; sooner if item 1 says (d).
- Reduction cap 3, root reductions, `nd`: if item 1 says (b); `nd` on the owner's word.
- Staged picker: if item 1 says (c).
- One colour reduced more, repair from the child, node share in the tree, the swing table (reader 3 B2 to B5): at the next reshaping of the reduction, one count each, knowing what a count is worth here.
- Tuner dry run: before any block 4. Tree sample against corpus: with the retune arc.
- Block 4: after two structural ships.
- Tempo, rook-ending table, opposite-bishop grade: the retune.
- combo4 family, razoring, null-move verification, history extension: no slot (parked under our rule, not deleted).

## 5. Limits of this report
- No history report was read whole; I opened them where a claim rested on them. Seven commits were opened; other figures are as the readers quote them.
- The cutoff-rate argument in 2.2 and the saving in 2.7 are inferences from our own counters.
- `KING_SAFETY_MODEL.md`, `ROOT-REPLACEMENT-DESIGN` and `OPTIMIZATION_LOG` were read only through greps and through the documents that cite them.
- Item 3 of my list rests on reads that were selected for leaning up; the fresh-seed rule is there for that reason.
- Whether Berserk 3.2.1 builds cleanly here and takes a node limit was not checked.
