# Review of the retune plan (2027-01-01)

Read-only work: nothing was built, run or measured. Reviewed: `RETUNE-PLAN.md` (this folder) against `../SCORE-VS-RESULT-2026-12-31.md` §3,
`../TRUST-LOG-DESIGN-2026-12-31.md` §5, `../FADE-AND-ENDINGS-DESIGN-2027-01-01.md`, and the tools as they are in the tree. "Plan §x" means a
section of `RETUNE-PLAN.md`. Grades: **SEEN** (the file shows it) · **LIKELY** (one link not checked, named) · **IDEA**. Guesses are marked.

## Summary
1. **The early test (plan §5.2) is tilted toward the table that is expected to win.** Every game of the corpus was played by gen 7's tables,
   and gen 7 is table S. Half of the plan's target is S's own search score, so S reads the lowest loss whether or not the loss means anything.
   The plan also calls these "games played by neither" table; that is wrong. The test must use the result alone. (§2.1, SEEN)
2. **As written the test has about one bit in it.** Only S against {all0, cr3, N} is known from games beyond 2σ. A ladder of evaluation
   changes whose game value is known at many σ (threats off, gen 6.7, the piece-square step) is a cheaper and stronger yardstick. (§2.2, IDEA)
3. **Three statements about the method do not hold as written**, each with a small fix: the threat size pin is not a linear constraint
   (§3.1); pinning the king curve does not pin the size of king danger (§3.2); returning single cells to the ship after a joint fit leaves the
   kept cells without their partners (§3.3). A fourth: K must not be fitted against a target that contains K (§3.4).
4. **The fifty-move effect is in the result labels and the fit has no column for it**, so it lands on whatever material kinds stall most:
   the light endings group W is about to fit. Treat the count as a nuisance that is fitted and thrown away, like scale and side to move. (§1.2)
5. **Only group W has to wait for queue 372.** Steps 1 to 3, T and K do not. The fade acts in the search, not in the static total the
   export reads. (§1.3)
6. **Tools:** most of the plan's statements hold. Five do not: no mobility gauge, no per-game weights and no band weights exist in the fit
   path that would be used; K is a constant in the file; the "closure of the unchanged evaluation" of step 1 has no tool. The change list
   is §4.2. Steps 1 and 2 need **no engine change** if the quiescence leaf is put off to step 3 (§4.3).
7. **With 30 machine hours:** steps 1 and 2 (result only), then the light-ending scale cells of W alone, played from starts where they act. (§5)

## 1. Does the plan still fit what is now known?

### 1.1 What the two readings change
| plan item | now |
|---|---|
| W first (plan §6 step 4) | stays first, and becomes the only group with a target from two tools that use different truths (results; our own shallow search). Both say light endings with few pawns read too high (SCORE-VS-RESULT §3 second table; TRUST-LOG §5 class table) |
| W's content | the plan's own note of 01-01 adds scale cells for opposite bishops, minor endings, queen endings, pawns on one flank. Right. The four old caps and the pawn ramp have no support from either reading; they should be fitted only as a second arm, not in the first W table (fewer cells, a cleaner read) |
| "queens off" as a kind | drops out. Ending with queens off and pieces on is worth 91 to 94% of a middlegame score (same table): honest |
| pawn endings | drop out as a target: 0% ± 21 and the two self-play sets disagree (§3 first table). The pawn-ending cell and the ramp stay at the ship |
| K before T? | no. No king kind is marked (4 cp ± 4, 1 cp ± 8). K's one lead, safe checks underpaid by 0.1 to 0.3 pawn, comes from a truth that finds checks by itself (TRUST-LOG §5 point 2 carries that warning). K stays last of the three |
| bishop pair | right within 1 cp: frozen, as the plan's note says |
| λ = 1 on marked kinds | right for the reason the plan gives; see §1.2 for what it does not cover |
| plan §8, trust log, "nothing passes" | no change, as the plan says. The class means are still a useful check table for W: after a W fit, the four light-ending rows of TRUST-LOG §5 should shrink |

**Order now (proposal):** 1 data → 2 early test, result only → 3 what is determined → T shape and K shape if wanted while queue 372 plays →
W after 372 is settled → L only on a PASS of step 2 → stack check → sizes in games.

### 1.2 The fifty-move effect in the labels (SEEN in the reading, the size of the bias is a guess)
The reading: in few-piece positions and endings a score is worth 56% after 15 to 20 half-moves without progress, 43% after 21 to 30, 23% after
41 to 60 (SCORE-VS-RESULT §3, "By the clock"). The result label carries this. The fit has no input for the count (neither has the
evaluation), so the loss assigns the shortfall to columns that are often on when the count is high.

**Worked example.** Minor-piece endings are worth 42% of a middlegame score over all rows and 57% at a count of 20 or less (same section,
second table). A scale cell for that kind, fitted on all rows, goes to about 0.42. If a mild fade then ships (87% left at count 40,
FADE design §1), a minor ending at count 40 is read at 0.42 × 0.87 = 0.37 where the results say 0.32 or less, and one at count 0 is read at 0.42
where the results say about 0.6 or more. The cell has taken an average over stalled and fresh positions and is wrong for both.

What to do with rows that have a high count, in order of preference:
1. **A thrown-away nuisance.** One factor on the endgame share per count bucket (the eight buckets of the reading), fitted with `s` and `t`
   and never shipped. The cells are then fitted "at count zero", every row stays in, and the fitted factors are a second reading of the fade
   curve at no cost. About 25 lines in `fit_hybrid` (§4.2 item 8).
2. **Cheaper:** drop training rows with a count above 20 when the stage is an ending. This is what the plan's note of 01-01 means by "use the
   values read at a count of 20 or less". It is legitimate (the count is known at the row; it is not a choice by outcome), but it throws away
   the rows where light endings are most wrong, and a bucket 15 to 20 still carries a 44% shortfall.
3. **Not enough:** λ = 1 on those rows. It removes the score half, which does not fade, but leaves the stalled result in as a label for the
   material columns.

The count is the fifth field of the FEN, so the corpus must keep whole FENs. For a quiescence leaf use the count of the **game** position
(a capture inside quiescence resets it).

The plan's weak point 1 (every label is our own) is sharpened by this: the stalled rows are the ones where the result half disagrees most
with the score half, so they dominate what W learns. That is a reason for the nuisance, not against W.

### 1.3 What has to wait for queue 372
- **Waits:** group W only. `POT_V2_ONEMINOR_NO_OCB` changes a cell W frees, and the wrong-bishop rule changes which rows the scale touches
  (FADE design §1). Fitting W on the old forms and shipping on the new ones would be a fit on another evaluation.
- **Need not wait:** steps 1, 2, 3, T and K. The fade multiplies the static eval inside the search ("at reverse futility, child futility, the
  stand-pat and the horizon", FADE design §1), so the static total that `_px_export.py` reads (`ev_breakdown`) is the same with or without
  it. **LIKELY**: in the branch worktree the fade is two helpers in `search_engine.cpp` (`fade_left` and its callers, near l.1999) that take
  the search state, and `eval_v2.cpp` does not name the switch; the call sites were not read. One run of the export with the switch on and
  off settles it (0 rows may differ).
- The plan's note says the fade "changes what the scores of the rows mean". True only for the score half, on rows with a count above about
  10, by 5 to 13% of the score for the two arms tried. With the nuisance of §1.2 that is inside what is thrown away. It is no reason to hold
  steps 1 to 3.

## 2. Will it repeat the failure on record?

### 2.1 The early test is not neutral between the tables (SEEN)
Plan §2 (summary item 2): the corpus is r360 to r365e, "all with one evaluation (gen 7's tables plus the lone-minor rule)". Plan §12 item 2:
`arm_v3s` = S. OPTIMIZATION_LOG 11-07 10:25: gen 7 shipped arm S. The file `E:\chess_data\retune\arm_v3s\env.txt` carries the piece values
that `search_engine.cpp` sets for `V2_SHIP_GEN >= 7` (1, 11, −128, −36 / −45, −91, 135, −83, pawn 1021). So **S is the table that played every
game of the corpus**, and plan §5.2's "results of games played by neither" is wrong.

**Worked example.** A table T that is truly **better** than S against results, and differs from S by 18 cp rms (what gen 7 moved, plan §1,
first row), about 0.04 in probability near the middle. Eight rows, all drawn (0.5); S's static eval and S's search score give 0.60 on each.
T reads 0.56 on five rows (toward the truth) and 0.64 on three (away).
- Against the result alone: S 0.0100 a row; T (5 × 0.0036 + 3 × 0.0196) / 8 = 0.0096. T is better by 0.0004.
- Against the blended target (0.55 on every row): S 0.0025; T (5 × 0.0001 + 3 × 0.0081) / 8 = 0.0031. T is **worse** by 0.0006.

In general: if T beats S by G on results and differs from S by δ, the blend shows (G − E[δ²]) / 2, as long as δ does not follow what S's
search adds to S's static eval. The score half is not an independent witness: it is S's own opinion one search deeper. With δ = 0.04 a
table must beat S by more than 0.0016 on results to read level with it. My estimate of what a 16 Elo table step is worth on result labels
is 0.0004 (guess: scaled from the piece-square fit, 2.75% of a loss near 0.09 for +111 Elo). So with λ = 0.5 S wins the comparison by
construction, against tables up to several times 16 Elo better than it.
The second early number, "gen 7 beats gen 6.7 with a range clear of zero", passes for the same reason.

**Fix:** step 2 is computed with the result alone (λ = 1). The blended number may be printed beside it.
With results only a smaller tilt remains, of unknown sign (guess): the positions are the ones S chose to enter. The clean set for S against
gen 6.7 is the match that shipped gen 7 (4,000 timed games, S against gen 6.7, OPTIMIZATION_LOG 11-07 10:25, #171 and #167): each side played
its own table. **To verify:** that those PGNs are still on disk. If they are, they are the better judge for that one pair.

Tried to refute: "the fit in steps 4 to 7 has the same tilt". It does not matter there in the same way: a fit on these labels is meant to
stay near the ship, and the pull toward the ship is part of the recipe. It matters only where the loss is used as a **judge between tables**.

### 2.2 How much the test can tell, and a better one
- The game values: S was read three times and won each (+15.4, +33.5, +16.0). all0, cr3 and N have one reading each of about ±13.6 (plan §12
  item 1). S against N is +23 ± 10 (plan §1). So the record holds three contrasts beyond 2σ, all sharing S, and no ordering among the losers.
- A loss that knows nothing puts S first among five tables one time in five. Adding "each gap beyond twice its spread" lowers that, but the
  three gaps share S's row noise, so they are closer to one event than to three. **A PASS moves the odds by at most about 5 to 1 (guess)**;
  a FAIL (all0 or cr3 ahead of S on results only) is stronger evidence than a PASS, because it repeats #174 and #176 on a third yardstick.
- **Use every game, not the held-out 15%.** Step 2 fits nothing on this corpus except two nuisances, so all 36,000 games are held out for it.
  My estimate of the resolution (guess): the standard error of a loss gap falls from about 0.00023 on 5,400 games to about 0.00009 on 36,000,
  which turns a 16 Elo step from under 2σ into about 4σ. Cost: eight static dumps of 1.1 million rows instead of 170,000.
- **The gap, not the two losses, is resampled:** the same resampled opening pairs for every table (a paired bootstrap). Unpaired ranges would
  be several times wider and the test would read "unresolved" for no reason.

**A better yardstick (IDEA): the ladder of known steps.** The November tables differ from each other by amounts inside the noise of their own
matches. The record has evaluation changes whose game value is known at many σ and which are one switch away on today's binary:
threats off (+38.4 for them, plan §1), gen 6.7's tables (+16 to +33), the lone-minor rule off (+9.6 where it acts), king danger off (the first
rung read +101). Dump each on the same rows; plot loss gap against known Elo. It answers two questions the six tables cannot:
1. does the loss see a known 16, 38 and 100 Elo step at all, and with which sign (cause e of plan §5.1 predicts threats and king danger read
   flat or backwards; if so, "shape from the fit" for T and K rests on a loss that cannot see the group);
2. how much loss is one Elo, per kind of change, which is what is needed to say whether a later fit's gain is large or small.
Cost: four more dumps, minutes each. It does not replace the S / all0 / cr3 / N read; it calibrates it.

**What result would convince me:** on results only, all rows, paired ranges: S below gen 6.7, all0, cr3 and N on both row forms, **and** the
ladder monotone for the static steps (gen 6.7, lone minor). Then the loss may rank tables inside group L. Anything less: L gets one table at
the strength the split-half rule gives, as the plan already says for UNRESOLVED.

### 2.3 The five explanations (plan §5.1)
- (a) target not ours, (c) traded value, (e) worth paid through the search: supported by the record as the plan cites it. No objection.
- (b) fit noise: right, and it cuts against the plan's own second read, §3.5 below.
- (d) "the result label weights positions by what happened afterwards": true, but the reading shows what that weighting contains. Half of the
  disagreement between score and result in endings is the stall (§1.2). Without the nuisance, "closer to decided" partly means "closer to
  stalled".
- Not on the list, and the record points at it: **the winning recipe was chosen among arms by games.** S was one of at least seven arms of the
  same family (S, N, cr1 to cr3, all0, all2; #170 to #174), and near-equal tables spread about 16 Elo. Part of S's +16 is the best of seven
  draws. The plan's rule "no second recipe is tried" (step 7) is the right answer to it, and it means the honest expectation for a single
  table of group L is lower than S's reading: nearer the mean of the seven arms, about +3 (guess from the seven readings in plan §5.2).

## 3. The method: four mistakes and what is right

### 3.1 The threat size pin is not linear (plan §3.3) — SEEN
"The mean absolute contribution of the whole group over the training rows is held at today's value (one linear constraint per leg)."
The columns are Black minus White counts. The absolute value of a signed sum is not linear in the weights.
**Worked example.** Two legs, two rows with count differences (1, −1) and (1, 1), weights (a, b). Mean absolute contribution =
(|a − b| + |a + b|) / 2 = max(|a|, |b|). From (40, 40) the fit may go to (40, 0): "size" unchanged by the rule, and half the term is gone.
**Fix:** pin the mean **per-side** contribution, Σ w_j · mean(count_j of White + count_j of Black) / 2. Per-side counts are not negative, so
this is linear and does what the plan means. `_px_export.py` stores only the difference (`diff = bc − wc`); the per-side column means must be
kept too (§4.2 item 10).

### 3.2 Pinning the king curve does not pin the size of king danger (plan §3.4) — SEEN
With `HALF`, `ONSET`, `MAX` fixed, the unit weights are free. Multiplying every unit weight by 1.2 raises `u` on every row, so the whole
danger term grows; by 0.8 it shrinks. The static loss can therefore still take the group's size, which is the thing cause (e) says it
reads wrongly. The plan's sentence "shape from the fit, size from games" is true for T after §3.1's fix and false for K as written.
**Worked example.** `u` = 600 against `HALF` = 800 (values for illustration): danger = MAX · 0.36. All unit weights × 0.8 with `ONSET` near
zero: `u` = 480, danger = MAX · 0.265, a cut of 26% that no pinned number forbids.
**Fix:** one more constraint of the same kind as for threats: the mean of `u + ONSET` (the weighted counts) over training rows with
attackers present is held at today's value. Linear in the unit weights. About 10 lines where group K is added.

### 3.3 Returning single cells to the ship breaks a joint fit (plan §3.5 point 4) — SEEN as logic
The rule keeps a cell's move only if both halves agree and the move is twice its spread, "else it returns to the ship". In a joint fit the
cells of overlapping blocks move as pairs.
**Worked example.** The fit moves knight mobility by +10 mp a square and the knight's central squares by −40 mp: for a knight with four more
squares than average on a central square the two cancel. The mobility cell passes the rule, the table cells (sparser) fail and return to
the ship. The table that is played now values a central knight 40 mp higher than either the ship or the fit did. This is cause (c) of
plan §5.1, made by the guard against it.
**Fix:** the rule selects the cells that are **free**; then one more fit runs with the others frozen at the ship (a column mask, §4.2
item 9), and that table is played. Fit A could use the rule directly because it moved one block with its mean pinned.
Two smaller points in the same rule: (i) a spread from five resamples has four degrees of freedom, so "twice its spread" lets about 12% of
cells that should not move pass (t with 4 degrees of freedom), about 100 of 900 cells in group L; use 20 resamples or a threshold of 2.8.
(ii) Plan §4 picks the pull so that the half-fit correlation is at least 0.7, and step 3 freezes a group below 0.6. The second test can then
fire only when no pull reaches 0.7. Say so, and state the strongest pull that is still allowed, or a strong enough pull passes any group.

### 3.4 K fitted against a target that contains K (plan §3.1, §4) — SEEN as logic, size a guess
"K is fitted once on the unchanged evaluation against the target." The score half of the target is p(K · score). For that half a smaller K
always reads better, because both sides shrink toward one half.
**Worked example.** Static 100 cp, search score 150 cp. K = 0.0105: p = 0.741 against 0.829, squared gap 0.0077. K = 0.005: 0.622 against 0.679,
0.0032. K = 0.002: 0.550 against 0.574, 0.0006. The result half has a true minimum; the sum has its minimum below it.
**Fix:** K is fitted on the **result** against the **search score** of the row (one parameter, rows clustered by game), and then used for
both halves. The reading already gives its neighbourhood: a middlegame +1.00 is worth 74% (SCORE-VS-RESULT §3), which is K near 0.0105 per cp
if that 74% is an expected score (guess), almost three times the constant in `_retune_fit.py` line 28 (0.00368208, Stockfish's).
Consequence for the pull: `fit_hybrid` divides the loss by its start value and the pull by 125, so the pull is relative to the start loss.
On result labels most of the loss cannot be removed, so the same `LAMBDAS` value pulls several times harder than in November. The grid has to
be found again; November's values mean nothing here.

### 3.5 The second read with a third engine (plan §5.3, step 5) cannot tell table noise from match noise
Rule: stop if the two half-tables differ from each other by more than each differs from the control.
**Worked example.** Both half-tables truly +3, 2,000 games each against the ship, one reading ±12 (95%), so a standard deviation of about 6.
The measured difference between the two has a standard deviation of about 8.5 and a median size of about 5.7; each table's own reading has a
median distance from zero of about 4.6. The stop rule fires in roughly four runs of ten (guess) with no table noise at all.
**Fix:** the two half-tables play **each other** (2,000 games, same cost). Table noise is declared only beyond 2σ, about 12 Elo. That sees a
difference like S against N (23) and nothing smaller, and the plan should say so.

### 3.6 Right as written (briefly)
- Half result, half score under squared error: the minimiser is the mean of the two targets' own best answers; it equals the sum of two
  losses. No mistake. λ not chosen by validation loss: right.
- One row in four, weighted per game: right; result information counts in games.
- Held-out by opening pair, one whole match unseen, outside sets never trained: right.
- Adjudication: the bias runs one way only. A hopeful score keeps a game from being adjudicated drawn, so "light endings read too high" cannot
  come from the draw rule. What the rule can hide is a cell that already scales **too far down** (the game is called drawn because we say
  level). So the count of plan §2.2 matters for the lone-minor cap and any cap near zero, not for the new scale cells. In one file of r365e,
  141 of 200 games ended by adjudication (`K_s365801.pgn`, header `Termination`); wins and draws are told apart by `Result`.

## 4. The tools as they are

### 4.1 The plan's statements, checked
| statement (plan §) | file, function | verdict |
|---|---|---|
| export knows gens up to 3 (summary 8, §4 item 6) | `_retune_export.py` `SHIP_VALUES` l.79, `ship_gen()` l.66, `ship_kauf()` l.82, and `min(ship_gen(), 3)` l.150 | **true, and worse than stated:** under `V2_PRESET=shipped` `ship_gen()` returns 3 while the engine defaults to 7 (`search_engine.cpp` l.2953). An arm exported on today's base would get gen 3's piece values as its base (queen mg −3 where gen 7 has −36) and Kaufman cells from `ship_tables_v4.h` where gen 7 reads `KAUF_SHIP7_*` in `ship_tables_v5.h`. The other blocks are safe: they start from the live engine (`v2_feature_theta`, `PST_V2_DUMP`) |
| threats have no columns and no file (§3.3) | `ChessAI.pyx` `V2F_PER_SIDE = 337`, last block CONN; no `THREAT_V2_FILE` in any tracked source | true |
| the probe `threats_counts` (7 legs) exists | `ChessAI.pyx` l.471 | true, but it returns **seven totals**, not counts per victim. Group T's "minor and rook victim tables" (30 to 60 cells) need new counts in the engine; with the probe alone T has 7 cells a leg |
| no tool writes a quiescence leaf | no "leaf" in `ChessAI.pyx` | true as far as named files show |
| scale and side to move fitted and thrown away | `fit_hybrid` (nuisances `t_s, s_s`); `load_arm()` reads only the named cells | true |
| learning curve by game, disjoint halves | `experiment_hybrid`, `LC=0.5,0.5@0.5` (hash of `group`) | true; the corpus needs a `group` column |
| piece-square mean pinned | `experiment_hybrid` `PIN` (a penalty, weight 1000, on only with `VAL=1`) | true, as a soft penalty |
| mobility mean pinned "as before" (§3.1) | — | **not in `_retune_fit.py`.** No mobility gauge exists there. To write (group L only) |
| rows weighted per game (§4 Loss) | — | **not there.** Weights are per row (`STRESS_W`, `SLICE_W`, `ROW_W` keyed by four FEN fields, which collide across games) |
| decided rows down-weighted "as in gen 7" (§2.2) | `SCHEMES` is used only by `experiment_weights`; `experiment_hybrid` is flat (its docstring: "flat / quiet / stress 0.5") | **LIKELY false:** unless November passed them through `ROW_W`, gen 7 was fitted flat. Not checked in the log |
| K fitted once | `K = 0.00368208` l.28, used in `wp`, both gradients and `closure()` | a constant today |
| target replaced by the blend (§4 item 3) | `tgt = wp(meta["sf"])` in `make_fit` l.189, `fit_hybrid` l.306, `experiment_hybrid` l.439 | the target is built from a **cp** column and `wp` returns **percent** (0 to 100). A blended probability cannot pass through `sf_cp`; it needs its own column, in percent |
| closure: 70% of the gain realised | `_retune_export.py` `closure()` | exists, but reads `corpus_v1.csv` by name (l.183, l.245) and scores against `sf_cp` on `quiet` rows |
| step 1: "engine total = fixed part + X·θ within 2 mp" | — | **no tool does this.** `closure()` checks an arm against `ship_total + X·δ`. See §4.2 item 6 for a check that exists |
| support freeze (§3.2 L4, §3.4) | `load()` l.170 keeps a column if it is non-zero on one training row | only zero support is dropped; a threshold is new |
| `score_vs_result.py read` walks these PGNs | `read_file` | true. It keeps no FEN, drops rows in check and rows beyond `--cap`, and takes every `stride`-th searched position with an offset of the game's index (not random, which is fine) |
| winnability model lacks the cap order | `_texel_win_pass.py` has no `CAP_LAST` or lone-minor | true |
| feature export "21,000 positions a second per process" | `_px_export.py` builds a python-chess board and two lists of 337 numbers per row | not checked; looks high for that loop (guess). Take the rate from the first chunk before planning hours |
| `_ship_tables_gen.py` | writes `*_SHIP<GEN>_*` names; piece values are not in the header, they are set by hand in `search_engine.cpp` | as stated; a ship needs a new header, a new branch in `V2_SHIP_CELLS` and in the Kaufman and piece-square selects of `eval_v2.cpp` (l.82, l.461, l.2524). Not needed before a ship |

### 4.2 Code changes for steps 1 and 2
| # | file, function | change | lines (guess) | proof |
|---|---|---|---|---|
| 1 | new `diagnostics/_retune_pgn_corpus.py` (imports `COMMENT`, `opening_key` from `selfplay/fastchess_report.py` and `kinds` from `score_vs_result.py`; do not change `score_vs_result.py`, its output is on record) | PGN → CSV with the columns `load()` asks for (`fen` whole, `slice` = `CUR`, `group` = file + game number, `split`, `quiet` = 1, `band`, `stage`, `sf_cp` and `ours_d10` empty) plus `pair` (file + opening key), `score_cp` (White's view), `result`, `depth`, `nodes`, `ply`, `clock`, `termination`, `in_check` | 120 | (a) with stride 8, cap 600 and the same files it must give exactly the rows of `E:\chess_data\svr` (`cp`, `y`, `clock` equal, row for row); (b) 200 random rows: replay the game to `ply`, FEN equal; (c) assert no `pair` on two sides of the split; (d) counts by `termination` × `result` |
| 2 | `_retune_fit.py` l.28 | `K = float(KV.get("K", 0.00368208))` | 1 | default run unchanged |
| 3 | `_retune_fit.py`, new `fit_k()` | one-parameter fit of `result` on `score_cp` (not on the blend, §3.4), range from resampled pairs | 20 | made-up rows drawn from a known K return it |
| 4 | `_retune_fit.py` `load()` l.67 and `meta` | read `score_cp`, `result`, `clock`, `pair`, `group` when present; `meta["tgt"]` = 100 · (λ · result + (1 − λ) · p(K · score)) with `LAM_RESULT`; fall back to `wp(sf)` when the columns are absent | 15 | November's command on `corpus_v5` gives the stored `fit_hybrid*.npz` deltas again, to the last digit |
| 5 | `_retune_fit.py` l.189, l.306, l.439 | `tgt = meta["tgt"]` | 3 | as 4 |
| 6 | closure of the corpus, with what exists | add gen 7 to `_retune_export.py` (`ship_gen()` returns 7 under the preset; `SHIP_VALUES[7]` = N 1, B 11, R −128, Q −36 mg, −45, −91, 135, −83 eg, P 21; l.150 takes 7 when the gen is 7 or more; `ship_kauf()` reads `ship_tables_v5.h`, suffix `7`); `closure()` takes `CORPUS=` and the new target | 6 + 12 | (a) an arm with every δ = 0 exported on today's base: `env.txt` equals the values in `arm_v3s/env.txt`, and the engine's total under those files equals the default on every row (residual exactly 0); (b) an arm with random δ of ±10 mp on every live column through `MODE=verify`: median residual under 2 mp. (b) is the closure step 1 asks for, with the tool that exists |
| 7 | `_retune_fit.py`, new `EXPERIMENT=score` (step 2) | reads N arrays of static totals for the same rows (from item 11), refits `t`, `s` per table on half the pairs, scores on the other half and the reverse; prints each table's loss, and each **gap to S** with a range from resampling pairs, the same resample for all tables; `LAM_RESULT=1` by default; per form (R, and Q when it exists), per stage, per count bucket | 60 | S given twice: gap exactly 0. S plus random noise of 20 cp: worse, beyond its range. Target made from table X's own totals: X first |
| 8 | `_retune_fit.py` `fit_hybrid` (`part`) | the count nuisance of §1.2: a factor per bucket on the endgame share, fitted and thrown away; or the short form `CLOCK_MAX=` as a row mask | 25 (or 3) | planted fade in made-up rows: factors recovered, and a planted scale cell comes back unbiased with the nuisance and biased without |
| 9 | `_retune_fit.py` `experiment_hybrid` | per-game weights (`wrow` divided by the game's row count; load `group` always, l.68); `FREEZE=<file of names>` as a column mask (for §3.3); `MIN_GAMES=` support threshold | 20 | weights sum equal per game; frozen names have δ = 0 in the saved file |
| 10 | `_px_export.py` | save the per-side column means (`wc`, `bc` are already there before `diff`) ; optional `TOTAL_ONLY=1` for the dumps of step 2 | 8 | old chunks unchanged in `diff`, `total` |
| 11 | no code: the eight dumps of step 2 | `_px_export.py IN=<new corpus> OUT=…` once per arm with the arm's `env.txt` as arguments (the script copies `K=V` arguments into the environment) | 0 | **`arm_v3s` as files must give totals identical to the default binary on every row**, since S is gen 7: an exact test of the whole loading path. gen 6.7: `V2_SHIP_GEN=6` also drops what later presets set; the lone-minor rule (`POT_V2_CAP_LAST=1`, `POT_V2_WIN_LONEMINOR=-64`, `search_engine.cpp` near l.3079) must be restated, and the preset block between l.2981 and l.3080 read for other evaluation switches first (not done here) |

Not needed for steps 1 and 2: threat columns and file, the king group, the mobility gauge, the winnability model, `_ship_tables_gen.py`.

### 4.3 The quiescence leaf can wait
It is the only engine change in steps 1 and 2 (plan §4 item 2; no entry exists). Step 2's verdict needs static dumps of fixed tables, and a
leaf depends on the table that searched. A leaf found by S's quiescence is again S's choice of position (the tilt of §2.1 in a second
form). For step 2 use the game position, and as the quiet form the rows where neither the move played nor the move before was a capture,
promotion or check and the mover is not in check. No engine work, and the same rows for every table. Build the leaf pass for step 3, when a
fit needs it. Its proof then: on every row the static eval of the leaf equals the quiescence value of the root except where a bound, a
delta cut or a lazy exit decided, with the share of exceptions printed; and the default bench unchanged (253 / 18,832,674, FADE design §2).

## 5. The smallest version worth doing (30 machine hours)
**Group W, new scale cells only** (opposite bishops, minor endings, queen endings, pawns on one flank), after queue 372.
- Why this one: it is the only target two tools with different truths agree on, the effect is large where it acts (a score worth 36 to 57% of
  what it says, at a low count), it has four to six cells, so none of the recorded failure (value traded between overlapping blocks, noise
  over a thousand cells) applies, and each cell can be checked against the plain table of the reading before a game is played.
- Why not more than that (record): caps and the damp threshold gained static accuracy and nothing in games (plan §1, transition rows). These
  positions are mostly drawn whatever we think; the gain is in not trading into them. Honest size: 0 to +5 (guess).
- Hours: steps 1 and 2 on results only, with the ladder (4) · fit with the count nuisance and tablebase check of each class (2) · 1,000 pairs
  from light-ending starts, lower 95% above 0 (6) · 2,000 ordinary games, z above −1 (6) · judges (5). About 23, which leaves room for the
  half-table match of §3.5 (6).
- What it leaves behind even if W reads level: the corpus, a calibrated loss (the ladder), and the verdict on group L before a game is spent
  on it.

## 6. Objections I dropped
- "One row in four wastes data": result information counts in games; no.
- "A half-and-half target is not a proper loss": it is the sum of two squared losses.
- "Dropping rows with a high count selects by outcome": the count is known at the row; it is a covariate. The loss of information is the issue, not bias.
- "Adjudicated draws make light endings look drawn": the bias runs the other way (§3.6).
- "November's arm files carry gen 3 piece values": `arm_v3s/env.txt` holds gen 7's values; the export was right on a gen 6.7 base.
- "The fade changes the static totals of the export": it acts in the search (LIKELY, §1.3).
- "The pull rule (weakest pull with agreement 0.7) always picks the strongest pull": no, agreement rises with the pull, the rule takes the weakest that passes; only the missing upper limit is a fault (§3.3).
- "λ = 1 on marked kinds makes losses incomparable across kinds": true and harmless; the loss is not compared across kinds.

## 7. Least sure of
- The sizes in §2.1 and §2.2 (0.0004 for 16 Elo, the standard errors): scaled from one fit on record; the first run of item 7 replaces them.
- K near 0.0105: rests on reading "74%" as an expected score.
- Whether gen 7 was fitted with flat row weights (§4.1).
- That the fade does not touch `ev_breakdown` (its call sites were not read).
- The export rate and therefore the hours of step 1; and whether the PGNs of the match that shipped gen 7 are still on disk.
