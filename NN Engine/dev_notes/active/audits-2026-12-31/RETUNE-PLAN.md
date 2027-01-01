# The evaluation retune of January: a plan that can be carried out step by step (2026-12-31)

Read-only work: nothing was built, run or measured for this page. "Record" means a result in our notes (source given); "proposal" and
"guess" are mine. Brief: `README.md` in this folder. It replaces `../research-2026-10-08/FINAL-RETUNE-PREPLAN.md` as the working plan; that
page stays as the inventory of tools and of what the other engines' tuners do.

## Summary
1. **Labels change, and that is the main new thing.** Every fit since October used Stockfish 18 scores as the target. This one uses only our
   own games: the game result and our own search score at play depth, half each. The one fit here that used results of our own games
   (the piece-square tables of 09-27) is the largest evaluation gain on record (+111 self-play, +38 against Stockfish 18).
2. **Data is on disk:** about 36,000 games at 10+0.1 from queues 360 to 367, all with one evaluation (gen 7's tables plus the lone-minor rule).
   About 1.1 million positions, split by opening pair. No new games before a learning curve asks for them.
3. **Shape from the fit, size from games, for the two dynamic groups.** Threats and king danger enter the fit with their total size held
   fixed, so the fit can only redistribute weight inside the group. Their sizes (two threat percentages, the height of the king curve) go
   into one tune in games together with the reverse-futility margin. Reason: on record the static fit said threats were worth nothing
   (joint −0.01%) and games said +38, +73 with the margin moved.
4. **Four groups, each a step that can ship:** T threats · K king danger · W drawishness (scale, caps, the two raising cells, the pawn ramp) ·
   L the linear tables (piece values, piece-square tables, mobility, pawns, passers, placement, Kaufman cells, shelter).
5. **The largest risk is on record four times:** the more accurate table played worse (C1 −5.5; all0 −9.4; cr3 −13.7; the 63-knob fit of v1
   −85.6). Section 4 gives five causes and what differs. The early test (step 2, about one hour): do the new loss and data rank the six
   tables of November, whose game results are known, the way the games did? It is the same test the d7 ruler failed on 11-07.
6. **Honest size (guess):** +10 to +25 Elo for the whole retune with margins, and zero is possible. 4,000 games resolve about ±8, so most
   single groups will read "neutral"; the plan says in advance what happens to a neutral group.
7. **Machine time (guess):** about 75 h for data, the early test and groups T, K, W; about 50 h more for group L and the stack check;
   about 100 h for the tune in games. Calendar about three weeks with the usual holds.
8. **Needed before a fit can run:** `_retune_export.py` knows ship gens up to 3 only (`SHIP_VALUES`, line 79; the log of 11-07 says "add
   gen 7 before any fit on a gen 7 base"); threats have no feature columns and no table file; no tool writes a quiescence leaf.

## 1. What the record says, in the form the plan uses

| fact | source |
|---|---|
| Gen 7 (11-07): one fit of every table on 779,074 rows × 1,047 columns, Stockfish 18 d14 labels (static on quiet rows + our d10 against the same label), L2 toward the ship, scale and side-to-move fitted and thrown away. +16.0 timed (4,000 g), +15.4 at 50k nodes, +33.5 at 200k. It moved the eval about 18 cp rms | OPTIMIZATION_LOG 11-06 04:15, 11-07 10:25, 17:35 |
| More rows gave nothing: S×2 +7.8, S×4 +5.3 against S +15.4; the apparent rise with rows followed the share of stress rows | same, #170 |
| The most accurate arm played worst: all0 static −3.1%, d10 −3.7%, games −9.4; cr3 −13.7; S (shipped) had nearly the smallest error gain | same, #174 |
| Two tables of the same recipe and near-equal accuracy (S and N) differed by +23 ± 10 in games; a quarter-data table sits 15 to 18 mp rms from the full one, so about 15% of S's move was sampling noise | 11-06 04:15 and 15:25 |
| The d7 move ruler ranked the two losing arms first on two disjoint sets | 11-07 19:45, #176 |
| Re-weighting existing tables on result labels: held-out −0.68%, games −5.5 ± 16 (C1, 09-27). "C1 mostly traded value between collinear blocks (mobility with PST, passer with pawn PST)" | `archive/eval/TEXEL-FIT-C-DESIGN-2026-09-27.md` §6 |
| The piece-square fit on results of our own games (3.69M positions, 384 tied cells, mean pinned): held-out −2.75%, +111 / +38 | EVAL-V2-CURRENT-CONFIG §1 |
| Threats: closed on a static fit 10-05 (joint −0.01%); shipped 10-30 at mg 50 / eg 100 from a grid in games, +38.4, and +73 with `RFP_MARGIN` 1000 → 600 where the margin alone read −27.5 | PARKED-REGISTER, search phase rows |
| King safety: the static measure read the first rung −1.44%, games +101; additive changes 0 for 11; the fit of 10-03 (attack weights + shelter on the depth target) +11.7 ± 6.3 | PARKED-REGISTER head; CURRENT-CONFIG §1 |
| Caps and the damp threshold gained static accuracy (−5.8%, −2.9%) and no Elo; the round that fitted caps on Stockfish cp labels drove them to about 0 | PARKED-REGISTER, transition rows |
| Threats and the king channels were never in a joint fit: "the fit tuned around them" | PARKED-REGISTER, focused-arc table |
| Search block tunes 2 and 3: no lever agreed between two runs (9,600 and 12,800 games a run) | SEARCH-TUNING-PLAN §5e, §5h |
| The others: Ethereal's largest tuning gains came from new self-play data (+10.5, +6.6 for doubling); king safety was tuned only after three years, with the true gradient, and two parts were removed to make it stable. Berserk and Weiss never fitted king danger by gradient (`TUNE_KS 0`; Weiss traces the danger "so that the other terms fit around it") and Weiss later tuned it in games with the search constants. Texel fits the quiescence score to the result, keeps tactical positions (+39.4 when it stopped removing them), and stopped gaining from fits after two years. Ethereal tuned threats on positions **not** made quiet, "as that defeats the purpose of most of the threat terms", and made quiet resolution switchable because it removes 7th-rank passers | `research-2026-12-31/ETHEREAL-HISTORY.md` §1, §3.3, §3.5, §3.6; `BERSERK-HISTORY.md` §3.7; `WEISS-HISTORY.md` §3.4; `TEXEL-HISTORY.md` §1, §3.1 |

## 2. Data (question 1)

### 2.1 Which games
- **Train and validation: `E:\chess_data\r360` … `r365e`** (self-play at 10+0.1, gen 7.13 to 7.15 against close relatives that differ in the
  search only), and `r367b` (block 3's tune, 25,600 games) **if its PGNs carry scores** (not checked: to verify in step 1). fastchess PGNs
  with score, depth, time and nodes on every move; play depth about 13.7.
- **Held out as the outside check, never trained:** `r366` (gen 7.15 against Stockfish 1.1, 1.4, 1.5.1 at 60+0.6) and queue 370's games
  against Berserk. Only our own moves' scores are read (`score_vs_result.py` already does this). Reason for holding them out: another time
  control and another kind of opponent is a differently made set (CORPUS-CHARTER rule 1), and in self-play both sides share a blind spot.
- **Not used:** games before gen 7.10 (other evaluation in lone-minor endings, play depth 11.4), the Stockfish-labelled corpora (`corpus_v3`
  to `v5`), the stress slices (variants, odds, K+P sets, puzzles). The last two groups stay what the charter says they are: instruments.
  This is a real change from gen 7, where the stress slices at half weight were part of the winning recipe (S against N, +23). It follows
  from the label rule: those positions have no game of ours behind them. See weak point 2.

### 2.2 Which positions, how many
- **One in four** of the positions one of our engines searched, a random offset per game, book moves skipped. About 30 a game, about
  1.1 million rows. (Fit A used 3.69M rows from 48k games; Ethereal samples 10 a game; Texel went to one in 7 and one in 12 when the set
  grew. The information in result labels is counted in games, not rows, so a denser sample buys little.)
- **Two forms of every row are exported, and each group uses the one that suits it:**
  - `Q`: the position at the end of our own quiescence search from the game position (Berserk 4.0, Ethereal's "resolved" positions). The
    static evaluation is what the search reads there. Used for groups L, W, K.
  - `R`: the game position itself, when the mover is not in check. Used for group T, for passers on the 7th rank, and as a second reading
    of every other fit. Ethereal's record is the reason (§1 table).
- **Rows dropped:** mover in check (for `R`); positions the draw classifier or the K+R against minor rule answers (flags & 3, as now);
  mate scores. Nothing else.
- **Filters that have hurt, and are therefore not used:**
  - removing tactical positions (Texel: +39.4 when kept);
  - "quiet = Stockfish's best move is not a capture" (our gen 7 tag): it needs an outside engine, and it removes exactly the rows threats act on;
  - dropping the last moves of games (`score_vs_result.py`: it selects positions by how the game ended);
  - dropping decided positions outright: they are down-weighted as in gen 7 (4 to 15 pawns ×0.5, above 15 ×0.2, by our own score).
- **A known defect of these games as labels (not fixable after the fact):** fastchess ended a level game as a draw when both engines read
  within 0.10 for eight moves after move 40, and a won one at 10 pawns for three moves. The draw rule labels "our evaluation says level" as
  a draw. Where the evaluation wrongly says level the label agrees with the mistake. Bound for it: count adjudicated draws per kind of
  position in step 1; and see 2.4.

### 2.3 The target: result and score
`target = λ · result + (1 − λ) · p(score)`, with `p(cp) = 1 / (1 + exp(−K·cp))`, score = our search score of that move from the PGN, both
from White's side. **λ = 0.5** (Koivisto trained its networks on the same mix; Ethereal used "50% static, 50% depth 10" for a time).
- The **score** half is almost free of noise and knows tactics, but it is our own opinion: a mistake the search shares with the evaluation
  (the hopeful queenless endings of games 61 and 64) is copied back into the fit.
- The **result** half is the only part that can correct such a mistake, and it is noisy: one number per game.
- λ is not tuned on the validation loss (different λ are different targets; their losses are not comparable). It is set here, and changed
  only by the score-against-result reading (section 8): on rows of a kind that reading marks, λ = 1.
- **Where an outside reference may still serve, as a check only:** the error scoreboard on the 5,988 held-out rows with Stockfish 18 WDL
  (`_v1_v2_accuracy.py`; a read, never a gate, since it ranked all0 first); tablebases for drawish classes before a cap or cell ships
  (`_draw_oracle.py`, the method of 11-29); WAC and STS as a veto for large falls only.

### 2.4 Are new games needed?
Not to start. Two conditions bring them:
1. **The learning curve** (`_retune_fit.py LC=`, by game, on disjoint halves): if the last doubling of games still gives more than 10% of the
   held-out gain, play 16,000 more (about 48 h at 10+0.1, gen 7.15 against itself, the 14,785-opening book, concurrency 3).
2. **The adjudication count** of 2.2: if more than a quarter of the rows of a kind that group W frees come from games ended by the draw rule,
   play 4,000 games with the draw rule off and the win rule kept (about 16 h; games get longer), and use them as the validation set for W.
Every match played in January for another purpose adds rows; they go to the held-out side only, so the corpus does not change under the
fits (charter rule 4).

## 3. What is freed (question 2)

### 3.1 Fixed, as the unit and the frame
- **The endgame pawn = 1000** (the unit), `values[]` (shared with exchange evaluation, ordering, null move: owner's rule), the phase limits,
  K, the draw classifier, KPK, the K+R against minor replacement, the bare-king technique value.
- **K is fitted once** on the unchanged evaluation against the target and then frozen. A global scale `s` and a side-to-move constant `t` are
  fitted in every run and thrown away, as in `_retune_fit.py` now. So no fit can win by stretching or shrinking the whole evaluation, and the
  margins of the search keep their meaning. If `s` leaves 1 by more than 3%, that one number is handed to the margin step (section 7).
- **Gauges pinned as before:** each piece-square table's mean per piece and leg (a mean is material); mobility's occupancy-weighted mean per
  piece type and leg (same reason; TEXEL-FIT-C §1); files tied a=h.

### 3.2 The groups

| group | cells (about) | how well determined (record, or guess marked) | how it enters |
|---|---|---|---|
| **L1** piece values (N, B, R, Q × 2, pawn mg), Kaufman cells (36), piece-square tables (384) | 430 | well: dense, fitted twice; values and Kaufman trade with each other, so they move only together | linear, as in gen 7 |
| **L2** mobility (132), placement (9 × 2) | 150 | well by support; trades with L1 (C1's finding) | linear |
| **L3** pawn structure, connected, passers with king distance, the 51 passer cells | 200 | medium; passer mg trades with the pawn table; rank-7 cells need `R` rows | linear |
| **L4** shelter and storm cells, king-flank, king-protector | 150 | medium to poor (sparse cells) | linear; support freeze |
| **T** threats: minor and rook victim tables, king, hanging, safe pawn, push, restricted, × 2 legs | 30 to 60 | never fitted jointly; the static fit of 10-05 read them as worth nothing | linear in the weights once counted; **size pinned** (3.3) |
| **K** king danger: attacker weights (4), coordination, weak, adjacent, four safe-check weights, no-queen, flank, knight defender, contest, blockers, unsafe | 22 | the fit of 10-03 moved them with gain; sparse in ordinary play | through the curve, exact gradient; **curve pinned** (3.4) |
| **W** scale base, per-pawn step, opposite bishops; the four caps; pawn-ending and one-minor cells; the pawn ramp | 10 to 12 | caps were driven to 0 by Stockfish cp labels; result labels are the first fair target for them | multiplicative on the eg share; few enough for a direct fit |
| not freed | | space, rook files, long diagonal, reach, latent, tempo, material taper: null on every reading so far | stay at 0; re-read on the new data in step 3 as columns at weight 0 (a count, no games) |

### 3.3 Threats in a fit
- The term is a sum of table entries times counts, times `THREAT_V2_PCT` and the leg percentages: linear in its weights. What is missing is
  the plumbing: per-leg count columns in `v2_features` and a `THREAT_V2_FILE` in the C1 / C3 file contract (off without the file, a missing
  cell keeps the live value). The probe `threats_counts` (7 legs) already exists for the collinearity gate.
- What is **not** linear about threats is their worth: it is paid through the search (a threat changes which moves are tried first and
  which nodes reverse futility cuts), and it depends on who is to move. The record shows the static fit cannot see it (§1 table).
- So the fit is allowed to move **only the shape**: for each leg, the mean absolute contribution of the whole group over the training rows
  is held at today's value (one linear constraint per leg, removed from the free directions before the optimiser runs). Victim against
  victim, hanging against restricted may move.
- The **size** (`THREAT_V2_MG_PCT`, `THREAT_V2_EG_PCT`) is tuned in games with `RFP_MARGIN` (section 7). That repeats, with a tool, what
  the grid of 10-29 did by hand.
- Fitted on `R` rows. One extra reading, no engine change: the same counts split by "the threatened side is to move" and "is not". If the
  two fitted weights differ by more than a factor of 2 with a range clear of 1, that is a design item for the owner (a threat the mover can
  answer is worth less), not a retune item.

### 3.4 King danger in a fit
- danger = `MAX · u² / (u² + HALF²)`, `u` = weighted counts − `ONSET`, plus the linear shelter cells. Exact Python copy exists and is gated
  to the millipawn on every row (`_texel_ks_pass.py`); the analytic gradient exists (`_texel_k_fit.py`, `_ks_depth_fit.py`).
- **The degeneracy inside it:** multiplying every unit weight, `ONSET` and `HALF` by one constant changes nothing, and for small `u` only
  `MAX / HALF²` matters. So `HALF`, `ONSET` and `MAX` are **pinned** in the fit; only the unit weights move, with L2 toward the ship in
  standardised units. Ethereal needed the same kind of cut (it removed two parts before its king fit was stable).
- The curve's height (`MAX`) and `KS_V2_EG_PCT` go into the tune in games (section 7), as Weiss did with its three king arrays in 2023.
- While other groups are fitted, king danger is a fixed offset per row (Weiss's trace), so they do not fit around a moving king term.
- Support rule before anything: the share of training rows with `u` above `ONSET`, and above `HALF`, is printed. A unit weight whose count
  is non-zero in fewer than 2,000 training games stays at the ship.

### 3.5 Avoiding the degeneracy on record
The collinearity page says: two terms that are the same function of the same data leave a flat valley, and a ridge toward **zero** answers
it by flattening. Four guards, none of them a ridge toward zero:
1. **L2 toward the ship.** In a direction the data cannot see, nothing moves. (Gen 7's recipe.)
2. **The gauges of 3.1** remove the exact valleys (table mean against piece value, mobility mean against piece value, king units against `HALF`).
3. **The collinearity gate on this corpus, with the new columns** (`_v2_term_collinearity.py`, 40 columns now; add the threat legs as
   fitted and the king unit counts). A pair across groups with |r| above 0.7 is fitted in one group or one of the two is frozen.
4. **Split-half agreement (step 3):** each group is fitted on two disjoint halves of the opening pairs. A cell moves only if both halves move
   it the same way and the mean move is at least twice its spread over five resamples of games (Fit A's rule); else it returns to the ship.
   A group whose two half-fits correlate below 0.6 over its cells is not determined and is frozen whole.

The gate's own limit stays (CURRENT-CONFIG §5): clean counts do not mean two curves have the right height against each other. That is why
the sizes of T and K are left to games.

## 4. Method (question 3)

- **Tuner: reuse `_retune_fit.py`** (sparse design, legs, L2 toward the ship in standardised coordinates, `s` and `t` nuisances, by-game
  learning curve, row weights, scopes, per-block shares) and **`_retune_export.py` / `_ship_tables_gen.py`** for tables and closure.
  To write or change (all small, none in the playing path except two byte-identical additions):
  1. PGN → corpus: the reader of `score_vs_result.py read` already walks these PGNs; it must also write FEN, game, opening pair, ply, score,
     depth, nodes, result, and how the game ended.
  2. A quiescence-leaf pass (the engine returns the leaf FEN of its own quiescence search; through the Cython entry, like `_px_export.py`).
  3. Target column = the blend of 2.3 in place of the Stockfish label; the "depth" half of the hybrid is dropped.
  4. Threat count columns + `THREAT_V2_FILE` (engine; default byte-identical; fingerprint and mirror test as for every loader).
  5. King units as a group inside the same run (call `_texel_k_fit.ks_eval` for value and gradient).
  6. Gen 7 in `_retune_export.py` (`ship_gen`, `SHIP_VALUES`, `ship_kauf`), and the lone-minor cap order (`POT_V2_CAP_LAST`) in the
     winnability model of `_texel_win_pass.py`.
- **Loss:** mean squared error of predicted against target win probability, each game's rows weighted to a common total (so long games do
  not dominate), band weights of 2.2. Cross-entropy is printed beside it and not used.
- **Scale constant:** K fitted once (3.1). The value 0.00368208 per cp belongs to Stockfish's scores and is not assumed.
- **Optimiser and stopping:** L-BFGS as now, cap 2,000 iterations; a run that stops at the cap is reported as such (C1 did). The strength of
  the pull to the ship is chosen by a rule written now: the weakest pull at which the split-half correlation of 3.5 stays at or above
  0.7. Not by validation loss (that is how all0 would have been chosen).
- **Holdout:** 15% of opening pairs (both games of a pair on the same side of the split); one whole match never seen (`r365e`); the outside
  sets of 2.1. Every printed range comes from resampling opening pairs.
- **Gates on every table before a game is played (all exist):** closure (engine against linear prediction: at least 70% of the predicted
  gain realised, residual median under 5 mp), colour and file mirror test 0 violations, UCI build equals Cython, fingerprint changes at the
  default (memory: a header default is not the runtime default).
- **Run time on this machine (from the gen 7 log, scaled; guess for the new parts):** PGN read 36,000 games about 1 h with 3 processes ·
  leaf pass about 1 h (guess) · feature export 21,000 positions a second per process, minutes · one fit 1 to 4 minutes at 4.6 GB ·
  split halves and resamples for all groups under 1 h. Fits are never the cost; games are: 2,000 games at 10+0.1 about 6 h, 4,000 about
  12 h, the outside judges (3 + 3 seeds, 3,000 games) about 5 h, 1,000 games at 40+0.4 about 12 h.
- These passes are fixed-work Python and Cython jobs; they load cores and must not run beside timed games. Each is a queue step.

## 5. Why the more accurate fits played worse, and what differs here (question 4)

### 5.1 Five causes, each with its evidence
| # | cause | evidence | answer in this plan |
|---|---|---|---|
| a | **The target was not ours.** The error was measured against Stockfish's view at depth 14; moving toward it can move away from what our search can use. Closing the static gap to Stockfish 11 (caps, damp, all0) never paid | #174; caps −5.8% static, level in games | labels from our games only; the outside label demoted to a read |
| b | **Fit noise is as large as the signal between near-equal tables.** S and N: same accuracy, 23 Elo apart; 15% of S's move was sampling noise; near-equal tables spread about 16 Elo | 11-06 logs; memory "games-harness-null" | split-half rule per cell and per group (3.5); fewer free cells per step; two half-tables as a direct read of table noise (5.3) |
| c | **Value traded between overlapping blocks** improves the average and scrambles move choice | C1's reading | gauges; groups fitted with the rest frozen; the joint arm only as a stack check |
| d | **The average position is not where games are decided**, and the loss has no notion of move choice. all0 (every row) beat S on both error columns; weight on critical rows (cr3) lowered the miss rate on puzzles and lost 13.7 | #173, #174 | not solved. The result label weights positions by what happened afterwards, which is closer to "decided" than a score label; no claim beyond that |
| e | **Worth paid through the search is invisible to a static loss.** Threats: fit 0, games +38 to +73 with the margin. King safety: static −1.44%, games +101 | §1 table | shape from the fit, size from games (3.3, 3.4); margin tuned with the sizes (section 7) |

A sixth cause from the v1 era (a global shrink toward a more careful reference, then a ridge toward zero) has been closed since October by
the thrown-away scale and the pull toward the ship; it is not counted again.

### 5.2 The early test (step 2): would this loss have picked November's winners?
- **What:** the tables of 11-06 / 11-07 whose game results against gen 6.7 are known: S +15.4, cr2 +17.4, cr1 +13.6 (winners); all2 +2.3;
  all0 −9.4, cr3 −13.7, N −5.6 (losers); and gen 6.7 itself (0). Load each as table files on today's binary (search plays no part in a
  static read), dump the static evaluation on the held-out rows of the new corpus (`Q` and `R`), and compute the new loss for each, with its own thrown-away scale.
  **To verify first:** that the arm files of those fits are still under `E:\chess_data\retune\` (the folder exists; I listed only its
  first 80 names).
- **Cost:** 8 static dumps of about 170,000 rows, minutes each; about 1 h with the checks.
- **Registered rule:**
  - PASS: all three winners read a lower loss than all three losers, and the gap between the group means is more than twice its spread
    over resampled opening pairs. Then the fit's own number may rank candidate tables inside a group (still never ship one).
  - FAIL: a loser is among the best three on both `Q` and `R`. Then a lower loss says nothing about play here. Consequences, fixed now:
    group L is not run (it is the pure re-weighting case, C1's case); T, K and W go on, because their value in this plan does not rest on
    the loss ranking tables (their sizes come from games), but each gets one fitted table only, no choosing among variants.
  - UNRESOLVED (neither): as FAIL for choosing among variants; group L runs once, at the strength the split-half rule gives.
- **Prediction (guess):** unresolved 50%, fail 30%, pass 20%. The d7 ruler failed this test, and the two error columns of #174 failed it.
  The reason to hope is only that the label and the positions are different in kind.
- The same dumps give a second early number: the loss of **gen 6.7 against gen 7** on results of games played by neither. Gen 7 gained +16
  to +33 in games. If the new loss cannot see gen 7 as better than gen 6.7 with a range clear of zero, it cannot see a 16 Elo evaluation
  step at all, and that alone is a FAIL.

### 5.3 A second early read, paid only once
With the first group that goes to games, a third engine plays in the same match: the table fitted on the **other half** of the data (same
recipe). If the two half-tables differ from each other by more than each differs from the control, the group's result is table noise and
the step is stopped whatever the better half read. Cost: 2,000 more games (6 h), once.

## 6. The order of steps (question 5)

Ship rule unchanged (self-play at +2σ, Stockfish 18 above −1σ, Stockfish 1.1 not negative, three seeds each pooled, the owner's yes).
"Games" means 10+0.1, fresh seeds, concurrency 3. Hours are machine hours (guesses from the rates in section 4).

| step | what | hours | pass rule, written now | on a fail |
|---|---|---|---|---|
| 0 | wait for the three readings: queue 371 (trust log), score against result, queue 370 (Berserk). Apply section 8 | 0 | — | — |
| 1 | **Data.** Tool changes 1, 2, 3, 6 of section 4. PGN → corpus, leaf pass, feature export on gen 7.15, K fit, counts (games, rows, rows per stage, per ending kind, share ended by the draw rule, support per cell) | 3 | closure of the unchanged evaluation: engine total = fixed part + X·θ within 2 mp median, 6 mp at the 99th percentile · at least 30,000 games and 800,000 rows · the split has no opening pair on both sides | fix the exporter; nothing downstream starts |
| 2 | **The early test** (5.2) | 1 | 5.2 | 5.2 (narrows the plan; does not stop it) |
| 3 | **What is determined.** Split-half and resample fits per group; learning curve by games; the collinearity gate with the new columns; the built-at-0 terms as columns | 1 | per group: half-fit correlation ≥ 0.6; gain of half A's table on half B's held-out rows ≥ 50% of its gain on its own; last doubling of games < 10% of the gain | group frozen · or play the games of 2.4 (48 h) and redo 1 and 3 |
| 4 | **Group W** (drawishness), first because result labels are the first fair target it has had, and because two live weak spots sit in it (hopeful queenless endings; the pawn ramp against the raising cells). Fit on `Q`; tablebase check of every class a cap touches | 2 + 6 + 6 | games where it acts (starts from `_make_transition_starts.py`, 1,000 pairs): lower 95% above 0 · then 2,000 games from the ordinary book: z above −1 · then the judges (5 h) | the classes that passed the tablebase and lost nothing stay as finalists for step 8; the rest park with the result in the register |
| 5 | **Group T shape** (tool change 4 first; fingerprint, mirror test). Fit on `R`, size pinned | 2 + 12 | 2,000 games fitted table against ship, with the other-half table as third engine (5.3): z above −1 and the two half-tables closer to each other than to the ship's result. A shape is not expected to read +2σ alone (guess: −3 to +6) | shape returns to the ship; T's sizes still go to step 9 |
| 6 | **Group K shape** (tool change 5). Fit on `Q`, curve pinned | 1 + 6 | 2,000 games: z above −1 · plus the set of king positions from UI games 58, 60, 70 and the Deep Blue position: no position gets worse at equal depth (a read, 10 min) | as step 5 |
| 7 | **Group L**, only if step 2 did not FAIL. L1 to L4 in one fit with W, T, K as now shipped or frozen; one table | 1 + 12 + 5 | 4,000 games: lower 95% above 0 (+2σ) · judges | not shipped. If the centre is positive and z above −1: finalist for step 8. No second recipe is tried (that would be choosing by games on the same seeds) |
| 8 | **Stack check**, only if two or more steps left finalists or ships: everything that passed, as one table, against production | 12 + 5 + 12 | 4,000 games lower 95% above 0 · judges · 1,000 games at 40+0.4 not negative | ship only the parts that passed +2σ alone; finalists park |
| 9 | **Sizes and margins in games** (section 7) | about 100 | `spsa_agree.py`'s rule between two runs · then 4,000 games lower 95% above 0, 40+0.4, judges | the values that agreed in neither run stay; leans are written for the final pass |

- After every ship: features re-exported on the new base (under 1 h), the ledger row in BASELINE_PERF, the parked register updated.
- **A neutral group is never shipped alone by this plan.** Small steps that each read −3 to +3 would be taken five times. They wait for
  step 8, where their sum is read once with 4,000 games. (The owner's rule of 11-06, that a game-neutral accuracy gain is worth taking,
  is a decision the owner may apply at step 8; it is listed below.)
- Total for steps 1 to 8 if all run: about 125 h. Steps 1 to 6: about 45 h plus the judges where a step passes.

## 7. How the search margins follow (question 6)

The aim is one tune after the evaluation has stopped moving, not one per group.
1. **Groups are judged without a margin sweep.** The thrown-away scale keeps the evaluation's overall size, so the margins keep their
   meaning to first order. Cost accepted: a group whose gain needs a tighter margin is judged at part of its worth (the threats case).
2. **One cheap reading per shipped group says whether that cost is large.** The measuring build of the trust log (`-DSV2_CORR_PROBE`)
   counts, at reverse-futility nodes, the cuts the node's own search contradicts. Read at **equal cuts**, new table against old, about
   20 minutes. If wrong cuts fall by 10% or more, the group's match gets one more engine: the group with `RFP_MARGIN` one step tighter
   (45). That is 2,000 more games for that group only. If they rise by 10% or more, the group is held for step 9 and not shipped before.
3. **Step 9 is one block tune in games on the final evaluation** (`spsa_uci.py`, two runs, a lever counts only if both runs agree):
   - evaluation sizes: `THREAT_V2_MG_PCT`, `THREAT_V2_EG_PCT`, `KS_V2_MAX`, `KS_V2_EG_PCT`;
   - the margins that read the evaluation: `RFP_MARGIN`, `RFP_IMPROVING_PCT`, `FUTILITY_MARGIN_SCALE`, `QDELTA_PERMOVE_MARGIN`, `CORR2_CUT_PCT`;
   - nine levers, 1,000 points a run (block 3 used 800 for eight), about 50 h a run.
   Left out on purpose: history, reduction and singular constants (they do not read the evaluation, and block 3 found them flat), the
   lazy-evaluation margins and time management (fixed by rule), anything tied to `values[]` (unchanged).
4. **When step 9 is not run:** if the evaluation moved less than 10 mp rms in total on the held-out rows and no reading of point 2 passed
   10%, the only tune is the four evaluation sizes with `RFP_MARGIN` (five levers, 600 points a run, about 30 h a run). Block 3 already
   says the margins are flat around today's evaluation; re-testing them on a nearly unchanged evaluation would be testing twice.
5. The work list puts "search constants again soon" under "not for us". Step 9 is narrower than that: it tunes the levers that read the
   evaluation, once, because the evaluation changed. The full pass at a longer time control stays where the search plan has it.

## 8. What the readings would change (question 7)

**Score against result** (`SCORE-VS-RESULT-2026-12-31.md`; a kind counts only if marked `<- follow`):
| outcome | change to the plan |
|---|---|
| nothing marked | no targets by kind; λ = 0.5 everywhere; group W keeps its place only because of the parked items (caps, ramp), and drops behind T and K |
| a shared kind promises too much (queens off, rook endings, opposite bishops, fifty-move count) | W stays first; a scale cell for that kind is added to W (in the scale's own form, on the endgame share); λ = 1 on rows of that kind, since the score half carries the same hope. The fifty-move kind is not an evaluation cell: it goes to the search list (Weiss's fade sits in its search) |
| pawn endings promise too little | the pawn-ending cell and the ramp are fitted together with a prior that allows the cell to rise; tablebase check on K+P before games |
| a king kind is marked (stuck in the centre, off the home ranks) | K moves before T. The retune can only re-weight existing king channels; if the fitted units do not move the marked kind's reading (re-run the tool on the fit's predictions, no engine), the gap is a missing term: the parked-register item "king stranded in the centre" opens with this as its venue, outside the retune |
| bishop pair off by more than 10 cp | the pair cell of the Kaufman block is freed even if L is not run |
| the whole score is too sure or too unsure | nothing in the evaluation (a common scale moves no move); K of the fit absorbs it; noted for step 9 |
| self-play sets and the Stockfish set disagree in sign for a kind | that kind is not a target; it is a shared blind spot or an opponent effect, and the outside set is too small to say which |

**The trust log** (`TRUST-LOG-DESIGN-2026-12-31.md` §3):
| outcome | change to the plan |
|---|---|
| a label beats `material` (the search part goes on) | one owner per error: the class **means** (eval too high or too low) belong to the evaluation, so they become the check table for groups K and W (the tool is re-run on each fitted table, 20 min; the fit should shrink them); the class **spreads** belong to the search and add one lever to step 9 (a margin scale by class). Reader A (fixed offsets in the search) is not built for a class the retune is about to move |
| only `material` passes | the class means by stage, leader's pawns and queens are W's and the Kaufman block's targets; they are compared with what the fit on results wants. Agreement in sign is required before a cell for them is freed |
| nothing passes | no change. Point 2 of section 7 still uses the same build, since it needs counts only |
| in every case | its truth is our own shallow search, so it cannot see the slow endgame misjudgements; it does not overrule the score-against-result reading there |

**Queue 370, Berserk at equal nodes and equal time** (work list item 2):
| outcome | change |
|---|---|
| behind at the same depth | the evaluation is the weak part: all steps run, and L runs even on an UNRESOLVED step 2 |
| behind only on time, or it sees deeper at equal nodes | the retune is not where the gap is: steps 1 to 6 only, L and step 8 wait, and the search list goes first |
| ahead | the estimate was low; the plan is unchanged, with less urgency |

## 9. The three weakest points of this plan (question 8)

1. **Every label is our own opinion or its consequence.** The score half repeats what the evaluation already believes. The result half comes from
   games where both sides share the evaluation, and a quarter or more of the drawn games were ended by a rule that trusts our own "level".
   A fit on this can make the evaluation more consistent with itself without making it more right. The games against other engines are
   the only check inside the rule, and they are about 2,000 to 3,000 games at another time control: enough to see a large class error,
   not a small one. If step 1's count of rule-ended draws is high, the 4,000 games without the draw rule (2.4) stop being optional.
2. **The plan drops the one ingredient that separated the winning table from its twin in November.** S beat N by 23 with near-equal accuracy,
   and the difference between them was the stress slices (variants, odds, stripped endings) at 5% of the loss. Those positions have no
   games of ours behind them, so the label rule excludes them here. Either the result label supplies the same corrective, or group L
   repeats N's result (−5.6). I cannot tell which from the record. The cheapest answer inside the rule: play the stress starts as games
   (the variant and odds books exist; 4,000 games, 12 h) and add them as a slice at half weight. It is not in the step table because its
   need is unknown until group L's fit can be compared with and without it on step 2's yardstick.
3. **Resolution.** Honest gains per group are +2 to +6 (guess, from every retune item since gen 7), a 4,000-game match resolves ±8, and the
   early test will most likely read "unresolved". So the plan can run to its end with every group neutral, one stack check that reads
   +6 ± 8, and no statistical ground to ship. The "shape from the fit, size from games" split makes this worse for T and K on purpose: a
   shape change alone is small. What the plan then has is the step 9 tune with four evaluation sizes in it, which is where the record
   says the Elo of threats and king safety was found before. If the budget has to be cut, cut L and step 8, not step 9.

## 10. Decisions that need the owner
1. **The label rule at its edges:** may results of our games against other engines enter the training rows (proposed: no, held out as the
   check), and may stress starts played as our own games enter as a slice (weak point 2)?
2. **λ = 0.5** for result against own score, and λ = 1 on kinds the score-against-result reading marks.
3. **A neutral group:** wait for the stack check (proposed), or apply the rule of 11-06 (a game-neutral accuracy gain is worth taking) per group.
4. **If the early test fails:** drop group L (proposed) or run it once regardless.
5. **Sizes of threats and king danger left to games, not to the fit** (proposed). The alternative is to free them in the fit and accept
   what cause (e) in section 5 predicts.
6. **Step 9 in January** (about 100 h, or about 60 h in its small form), against the work list's "not soon" for search constants.
7. **New games:** the two conditional sets of 2.4 (48 h and 16 h), and the stress-start games (12 h).
8. **The side-to-move reading of threats** (3.3): if it shows a factor of 2, is a threat term that knows who is to move wanted as a form?
9. **Scope and order** if queue 370 says the gap is not the evaluation: steps 1 to 6 only.

## 11. Looked at and set aside (so that nobody repeats it)
- A fit through the quiescence search itself (Texel's original): one quiescence search per position per trial value; with 1,200 cells it
  does not fit this machine. The leaf form is the usual substitute.
- Relabelling with a deeper search of ours for the score half: the 11-06 reading of d14 against d18 labels found the predictable part was
  scale only; the game score at play depth is already there and costs nothing.
- Fitting K per stage: the drawishness scale (group W) is the owner of "a score is worth less in this kind of ending"; a second K would be
  a second owner.
- Cross-entropy as the loss, mini-batches, Adam or AdaGrad: the set fits in memory and L-BFGS converges in minutes; no reason on record.
- Freeing `HALF`, `ONSET`, `MAX` in the gradient fit: the exact degeneracy of 3.4.
- Choosing the pull strength or λ by validation loss: it is the rule that would have shipped all0.
- Mirrored copies as extra rows: symmetry is built into the columns; copies add no information (charter, "on augmentation").
- The d7 move ruler or STS as a selector between tables: failed on the known arms (#176); STS is inside its floor.
- A dedicated data match before step 3: the learning curve decides; gen 7's "more rows" was a ghost at 779k rows, though on another label.

## 12. Checked afterwards (the coordinator, 2026-12-31)
The numbers quoted for November's tables, the threats grid and the piece-square fit agree with OPTIMIZATION_LOG. Four corrections:
1. **The early test (5.2) counts `cr2` as a winner, and that is not safe.** +17.4 is its reading at 50,000 nodes; at 200,000 nodes it read +1.7 (−11.6 … +15.1),
   32 behind S (#173). Only S was read at more than one budget and won each time (+15.4, +33.5, +16.0 timed). The others have one reading of ±13.6 at a budget
   well below play depth. **The rule is changed before any reading:** PASS = S reads a lower loss than gen 6.7, all0, cr3 and N, on `Q` and on `R`, each gap
   beyond twice its resampled spread. FAIL = all0 or cr3 reads lower than S on both forms, or S is not visibly better than gen 6.7. Anything else is unresolved.
   cr1, cr2 and all2 are printed and not counted.
2. The table files are there: `E:\chess_data\retune\arm_{v3s (= S), v3n (= N), all0, all2, cr1_s, cr2_s, cr3_s}`, each with all nine tables.
3. `E:\chess_data\r367b` is empty (no lever agreed, so that match was never played). The data is the 36,000 games of r360 to r365e.
4. In a first look at 200 of these games 139 ended by adjudication, wins and draws together. Step 1 has to split them before the draw rule is judged.

Steps 1 and 2 cost about four hours, change nothing in the engine and can stop group L before any game is spent on it. They go first.

**2027-01-01: the two readings are in** (`../SCORE-VS-RESULT-2026-12-31.md` §3, `../TRUST-LOG-DESIGN-2026-12-31.md` §5). By the tables of section 8:
- *Shared kinds promise too much:* W stays first. Scale cells for opposite bishops, minor endings, queen endings and pawns on one flank; λ = 1 on rows of those kinds. Use the values read at a clock of 20 or less, so that
  the cells do not take over what belongs to the fade. The fifty-move fade goes to the search list and should be settled **before** the fit, since it changes what the scores of the rows mean.
- *No king kind is marked:* K stays after T. What K should look for is in the trust log: safe checks underpaid by 0.1 to 0.3 pawn, danger without one overpaid.
- *Trust log, nothing passes:* no change. *Bishop pair:* right within 1 cp, its cell stays frozen unless L is run.
