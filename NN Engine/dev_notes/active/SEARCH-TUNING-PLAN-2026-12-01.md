# Tuning search parameters — part 3, our design (DRAFT for the owner, 2026-12-01)

Builds on part 1 (our record, `SEARCH-TUNING-RESEARCH-2026-11-30.md`) and part 2 (`dev_notes/reference/search-tuning-giants-2026-11-30.md`,
`search-tuning-data-driven-2026-11-30.md`). Written after #312 (S2d neutral at 10+0.1 +9.0 and 40+0.4 +10.1; search register
item 50). Nothing here is built until the owner settles the open decisions in §6.

**Owner requirements (11-30):** the budget per tune sets how often tuning runs; a tune pauses and resumes with the box's holds;
it is saved gradually, so a partial tune is usable and nothing depends on finishing in one go.

---

## 1. The shape: three tiers, games decide

| tier | what it does | judged by | status |
|---|---|---|---|
| **A. Block SPSA in games** | tunes one coupled block of 5-12 search constants together, at play time control | games only | the proven route: every giant's search tune is this (part 2 §1-§2) |
| **B. Offline label fit** | fits the *shape* of a rule (first: the reduction) as a calibrated probability from logged decisions; 1-2 scalars then go to tier A | games, as any arm | published pattern (ProbCut, RankCut, Sato & Takahashi); one failure on record (Triumviratus's learned reductions, −1.4 over 60k games) |
| **C. The ship rule** | a tuned vector is an ordinary candidate: self-play lower 95% > 0, pooled SF18 + SF1.1 z > −1, SF1.1 not negative, the owner's yes | — | unchanged |

Why this order: the stuck point this month was co-adapted constants (Stack D's parts changed sign with their partners; S2d added
half a ply and read +9 / +10, unresolved). Tier A addresses exactly that and is the best-evidenced method. Tier B is the more
"Texel-like" idea, but it has the weaker record, so it comes second and hands its scalars to tier A.

## 2. Tier A — block SPSA, the tool

**A new driver, `selfplay/spsa_uci.py`**, on fastchess and the UCI binary (`option.Knobs=…`, the only knob path that works in
fastchess). The old `spsa.py` stays for the Cython lane; it is not reused because (a) it plays through the old harness, and (b) its
schedule has Triumviratus's defect (`c_k = c / k^γ` makes `c` the *first* step, so the run explores with a fraction of the
intended step by the end).

- **Schedule = fishtest / OpenBench exactly:** the run length N is fixed up front; `c_k` reaches `c_end` on the last iteration;
  `A = 0.1·N`, α 0.602, γ 0.101; `c_end ≈ range / 20` (never below 0.5 for an integer); `r_end 0.002`; stochastic rounding of
  integer knobs. The schedule is kept even if the run stops early.
- **One iteration = 8 game pairs** (θ+δ vs θ−δ, same openings both colours, UHO book, fresh seeds per iteration), concurrency 3.
  At 10+0.1 that is ~3-4 minutes of box.
- **Time management stays out** (self-play rewards spending time); TM knobs are fixed at gen 7.10's.
- **Read-outs built into the tool:** per-lever trend statistic (net displacement ÷ a random walk's with the same steps, Triumviratus)
  and the in-run z from our 09-25 lesson; neither is a ship signal.
- **The baked vector = the mean of the last 15% of iterations**, never the final point or a peak.

### Saved gradually, pausable, resumable (the owner's requirement)
- After **every iteration**: append one JSON line to `<tag>.iters.jsonl` (iteration, θ, δ, the 16 results, seeds) and rewrite
  `<tag>.state.json` atomically (θ, k, the RNG state, games used). A crash, reboot or kill loses at most the iteration in flight.
- **Holds:** before each iteration the driver checks `gaming.pause`, `tune.pause`, the evening block and the weekend-day hold (the
  same rules as the queues); a hold that starts mid-iteration SIGINTs it within 15 s and the partial iteration is discarded and
  replayed. While held it sleeps; nothing runs at concurrency 1 (timed games are not safe while held).
- **Resume** = rerun the same command; it reads the state file. Windows-update reboots and WSL restarts are therefore harmless.
- **Partial runs are usable:** every 10% of N the driver writes a checkpoint vector (the running mean). Any checkpoint can be
  verified like a finished run (Weiss's practice: their first 5k checkpoint already held +4-5 of the gain).

## 3. Budget and cadence (the owner sets the budget; these are the options)

Box rate: ~8,000 games/day at 10+0.1 with the evening block, ~2,000/day at 40+0.4.

| size | one run | replication (2nd cold start, a different seed) | verify (10+0.1 2,000 g + 40+0.4 1,000 g + judges) | box total | calendar (with holds) |
|---|---|---|---|---|---|
| **small** (5-6 levers) | 10k g, ~1.3 d | 10k g, ~1.3 d | ~1 d | **~3.5 d** | ~4-5 days |
| **medium** (8-12 levers) | 20k g, ~2.5 d | 20k g, ~2.5 d | ~1 d | **~6 d** | ~7-9 days |
| **large** (12-20 levers) | 40k g, ~5 d | 40k g, ~5 d | ~1 d | **~11 d** | ~2 weeks |

- **Replication is not optional** (memory `spsa-tuning-needs-replication-not-convergence-stats`): a lever is "established" only if
  both runs move it the same way; levers that disagree stay at gen 7.10's value.
- **Cadence options:** (i) a **block re-tune after each structural search ship** (or a structural NEUTRAL like S2d, whose partners
  may need to move), small or medium, on the levers that change touched; (ii) **a full pass near the end** of search v2 (memory
  `settle-forms-now-tune-constants-near-the-end`), large; (iii) a **calendar slot**, e.g. one medium tune every ~3 weeks. (i) + (ii)
  fits the "forms first, constants at the end" rule best; the budget decides how often (i) can afford to run.

## 4. Tier B — the offline label fit (reductions first)

- **Port the v1 shadow logger to search v2** (SW4, never ported): at a ~1% random sample of reduced moves, also search the move at a
  randomised smaller reduction (r−1, or 0) and log the features (remaining depth, move number, history / statScore, check,
  capture, TT move, killer / counter, improving, the phase scale, the material band) with the label **"the reduced search failed low
  AND the less-reduced one raised alpha"** (the costly miss the normal re-search never sees).
- **Collected in real 10+0.1 games** (warm history, play depth), in a separate logging build, never production.
- **Fit one logistic model per remaining depth** (Sato & Takahashi's form), check held-out calibration, then map p to a reduction in
  the existing 1/1024-ply accumulator (`LMR_FRAC`): `r = base + k·logit(p)`, keeping `LMR_RED_CAP`. `k` and the base scale are the
  1-2 scalars tier A tunes.
- **Distribution shift:** after adopting the fit, re-collect once under the new rule and refit; stop when per-cell rates settle.
- **The owner's mechanisms enter as features** (phase scale, material band, POT signals), so the fit prices them rather than
  replacing them.
- **Built 12-02 (step 1, the logger):** `-DSV2_SHADOW_LOG` (sv2_probe.h; the site in `sv2::score_move` after the re-search
  rules), knobs `SV2_SHADOW_N` (1 in N eligible scouts; 0 / unset = off) and `SV2_SHADOW_DIR` (default
  `/mnt/e/chess_data/shadow`, one `sv2shadow_<pid>.txt` per engine process). Eligible = a reduced scout that failed low on its
  own window and stands without a re-search; the shadow restores k of the r removed plies, k uniform in 1..r, on the scout's
  window; `lab` 1 = it beat the bound. Shadow nodes are kept out of the node count. Build: `OUT=chess_engine_uci_sv2shadow
  EXTRA_FLAGS=-DSV2_SHADOW_LOG bash selfplay/build_uci.sh`; check `selfplay/_sv2shadow_check.sh`.
  - Check (12-02): off, the logging build benches 254 / 29,326,268 (gen 7.10) and 250 / 24,923,117 (`LMR_FRAC=2`), the
    production fingerprints. On, N=64 on S2d's bench: 2,813,604 eligible, 43,962 logged, **107 raised (0.24%)**; r=1 /
    k=1 1.0%, every other (r, k) cell ≈ 0; 35 fields per row; 0 malformed rows; bench time ×1.7 at N=64.
  - ⚠️ The positive rate is low: a fit needs ~10⁴ positives ⇒ about 4 M events. At 10+0.1 a move searches ~325 k nodes
    (~37 k eligible), so N=1024 gives ~36 events a move (~0.3 GB and ~700 positives per 100 games) at ~3% time cost;
    N and the game count are fixed when collection is registered. `z` is the key as passed to `score_move`, not a reliable
    position id (one bench row reads z=1): use the bitboards.
- Honest prior: the one engine that did this for reductions lost a little over 60k games; the published successes all handed the
  trade-off to 1-3 game-set thresholds. So tier B is a FORM test, judged like any arm, with tier A's scalars on top.

## 5. The first tune (proposed)

- **Block: Stack D's interacting set** (the reduction amount and its cap, the history weight in LMR, the shallow pruning margins
  RFP / futility / LMP, the null-move reduction, the near-miss and re-search constants), 8-12 levers, each passed through
  `knob-audit` first (live at default, moves the engine). Final list fixed after a source read.
- **Two arms of the base:** gen 7.10 as is, and gen 7.10 + S2d (`LMR_FRAC=2`), since S2d added depth that its partners may not yet
  use; whichever tuned vector reads best then goes to the ship rule. (If the budget is small, gen 7.10 + S2d only.)
- **TC:** 10+0.1 for the run; the verification reads 40+0.4 too (S2d faded there; the giants' STC/LTC sign flips are common).
- **Registered before the run:** a few Elo per tune is the realistic outcome (giants: +2 to +10 verified); our resolution at
  2,000 g is ±11, so a pass needs ~+11 — a tune that lands +5 will read NEUTRAL and is then kept as a finalist, not shipped.

### 5a. The concrete lever list (12-02, from a source read of gen 7.10's v2 path; runtime values, not header values)
What is live at gen 7.10 decides the blocks:
- **The reduction amount has no continuous lever on gen 7.10.** The log table is saturated (`LMR_PRODUCT_K 2480 / DIV 64`:
  the product always exceeds `rem − 2`), so moves 1-3 lose nothing and every later quiet loses `min(rem − 2, LMR_RED_CAP 2)`.
  The only amount knob is `LMR_RED_CAP`, an integer worth a whole ply. On S2d (`LMR_FRAC=2`) `LMR_FRAC_DIV` becomes the
  continuous amount, and the history term (`STATSCORE_DIVISOR / _OFFSET`) acts at every depth instead of near the horizon.
- **Every verify / re-search constant is dead at gen 7.10** (`VERIFY_MARGIN 0` leaves only full-depth re-searches;
  `SV2_RESEARCH_ADJ 0`). The three `SV2_*_MARGIN` knobs join a block only if #311's form ever ships.
- Dead at defaults (not tunable without a form change): `DELTA_MARGIN` (the per-move margin replaces it), `HISTORY_LMR_*`
  and `CONT_HIST_LMR_THRESH` (statScore path on), `STATSCORE_CONT2_W` and `CONT2_GRAVITY_DIV` (2-ply history off),
  `SEE_PRUNE_MARGIN`, `HIST_PRUNE_*`, `LMP_HIST_EXEMPT`, ProbCut / singular / IIR, the improving knobs, `NULL_NPM_MIN`.
- Poisoned (one unit = a large change; tuned only with c_end 0.5 or left fixed): `LMR_RED_CAP`, `NULLMOVE_EXTRA`,
  `LMR_EXTRA`, `LMP_SCALE`, `STATSCORE_CLAMP`, `MALUS_DIV`, `CHECK_EXTENSION`, `MAX_QDEPTH`.
- Coupled: `STATSCORE_DIVISOR` with `MAX_HISTORY` and `HISTORY_BONUS_SCALE` (all set the history scale the divisor reads;
  tune the divisor, not `MAX_HISTORY`); `LMR_FRAC_DIV` with `LMR_PRODUCT_K` (tune one); `NULLMOVE_CURDEPTH_MINI/_MAXI` act as
  one gate (left out). The null-move target is an absolute depth from `DEPTH_REDUCTION` (register S2-25 / S2-2, known).
- **For block 3 (added 12-20):** `HIST_PRUNE_COEF` at `HIST_PRUNE_FORM 1`, start 3000. The form leaned up without resolving in #357
  (+5.5, 95% −2.5 … +13.5; S3-HISTORY-PROGRAM §14), and 3000 is one borrowed value that was never swept. Its deeper cousin `HIST_PRUNE_RED_COEF` is **not** for this block: −15.5 in games
  (#364, 12-25; `HISTORY-SKIP-COUNT-2026-12-22.md` §6). Keep the reach at 4 plies when sweeping this one.
- Kept fixed by rule: the root razor, the pre-search, TM, the lazy-eval margins.

| block | base | levers | spec |
|---|---|---|---|
| **1A** | gen 7.10 as shipped | 10: `RFP_MARGIN` 600 [300, 1200], `FUTILITY_MARGIN_SCALE` 100 [50, 200], `LMP_BASE` 1 [0, 5], `LMP_MAX_DEPTH` 5 [3, 8], `SEE_PRUNE_CAPTURE_MARGIN` 1000 [200, 3000], `NULLMOVE_EXTRA` 2 [0, 4], `STATSCORE_DIVISOR` 683 [300, 2000], `STATSCORE_OFFSET` 0 [−3000, 3000], `HISTORY_BONUS_SCALE` 100 [40, 250], `QDELTA_PERMOVE_MARGIN` 1500 [500, 3000] | `selfplay/spsa_block1a.json` |
| **1B** | gen 7.10 + S2d (`--base LMR_FRAC=2`) | 1A + `LMR_FRAC_DIV` 1024 [600, 2000] and `LMR_RED_CAP` 2 [1, 4]: the real Stack D set | `selfplay/spsa_block1b.json` |

Optional additions: `RFP_MAX_DEPTH` 6 [4, 9], `THREAT_ORDER_W` 100 [0, 300], `SEE_EXTEND_MARGIN` 300 [0, 1500]; the
aspiration constants. c_end ≈ range / 20 (0.5 for integers). The driver's preflight checks each lever moves the bench.

### 5b. Registered prediction for block 1B (2026-12-03, run 1 at ~476 / 1000; before any verification)
Live signal (`selfplay/spsa_progress.py`, the flip-vs-result z per lever) at 449 points: `LMP_BASE` ↑ z +4.4,
`HISTORY_BONUS_SCALE` ↑ +3.4, `STATSCORE_OFFSET` ↑ +3.0, `FUTILITY_MARGIN_SCALE` ↓ −2.3; the other eight |z| < 2.
Reading (from the code, unmeasured): less blind move-count pruning (LMP prunes later), more eval- and history-informed
cutting (futility fires more; the statScore re-centre makes the average quiet reduce ~0.4 ply more, so a move needs a
history record to escape; history learns faster). **Prediction, for the agreeing levers on the S2d base, on the equal-work
ladder (REFERENCE-BENCH-LADDER 12-03):** nodes per depth within ±5% of S2d; WAC at equal nodes up 2-6 solves at 25k-100k;
STS at equal nodes flat to +40. **Falsified if** the tuned point mostly adds nodes per depth with equal-work WAC and STS flat or
down (it slid along the curve; the Elo would then be the 10+0.1 TC rewarding a tree shape, the form B pattern, and the 40+0.4
leg should show it). Needs a ladder arm on the UCI binary (`go nodes`, Knobs option): the Cython module lacks `LMR_FRAC`.

### 5c. #316 leg A: what a NEUTRAL read means (written 2026-12-07 21:55 with A at 255 / 2,000 games, 0.0 ± 34; ADOPTED by the owner 12-07 ~22:15)
- **Not shipped on depth / NPS alone.** The games already price the half ply and the +5% NPS (a tree-shape effect, not a code
  speedup); tuned constants keep the +2σ bar (memory `hygiene-fixes-ship-on-not-harmful`: constant choices are not hygiene).
- **Power at 2,000 g** (SE ≈ 5.6 Elo, pass = 95% lower bound > 0): a true +5 passes ~14%, +8 ~29%, +15 ~76%. The tune's
  32,000 games say it gains, so a NEUTRAL A is weak evidence against it.
- ~~Extension: if A ends > 0 with a lower bound ≤ 0, extend A once to 4,000 games on the same bound.~~ Replaced before A ended
  (owner 12-07): a standalone extension could only ship constants for the CURRENT search, and the next structural items move
  their optimum anyway.
- **The rule: A passes ⇒ #316 as written (C at 40+0.4, the judges, the ship decision). A neutral or negative ⇒ the tuned point is
  a FINALIST, not rejected, and goes into the combo4 2×2:** {S2d, tuned} × {combo4 off, on}, combo4 = `CHECK_EXT_FORM=4,
  SV2_SINGLE_REPLY_EXT=1,SV2_NULL_THREAT=1` (a node ADDER, +21% nodes per ply; this point is a node SAVER, −4.9% vs S2d at d10:
  memory `node-increasing-fixes-park-and-pair-later`). Every game informs both main effects and their interaction. All arms and
  the control on ONE binary built from the current source (knobs default off = gen 7.10's fingerprint; PGO before timing), design
  and predictions registered before launch. The winning arm goes to the ship rule; the next block tune starts from the tuned
  values whatever happens (a closer start, fewer games).
- #316's leg B and the ladder run in every case (they say what the tune added on top of S2d, and whether it moved the curve).

### 5d. Outcome: A PASSED ⇒ GEN 7.11 (2026-12-09 01:08)
A +33.5 (95% +21.9 … +45.1), C at 40+0.4 +32.8 (+17.2 … +48.4), B +10.4 (−0.8 … +21.6), SF18 + SF1.1 pooled +0.07 pp (z +0.04):
every clause of the ship rule met; shipped as gen 7.11 (OPTIMIZATION_LOG 12-09). Forecasts were low for A and C (centres +15 /
+8). `spsa_agree.py` now uses the last-15% mean (§2); on block 1B it gives 572 / 2 / 406 / 108 vs the shipped 570 / 2 / 422 /
109 (same four levers; differences ≪ one c_k). Next: combo4 on gen 7.11 (#318), then block 2 from the shipped values.

### 5e. Block 2 (2026-12-10, queue #326): five never-tuned levers outside S4's groups
Owner 12-10 ~12:25 ("i suppose then we can do that"), after S4's knob-only arms ran out (N1, F1, the null-move ply gates, the
root candidates A3 / A5: S4 audit and ROOT_SEARCH_MODEL, 12-10). Small budget: two runs of 600 points × 8 pairs (9,600 games)
each at 10+0.1 on g711pgo, no base knobs; spec `selfplay/spsa_block2.json`, tags `b2_r1` / `b2_r2`.

| lever | gen 7.11 | range | c_end | why it is in |
|---|---|---|---|---|
| `ASPIRATION_DELTA` | 500 | 200-1500 | 65 | the root window's first width; never tuned |
| `ASPIRATION_WIDEN_PCT` | 200 | 130-400 | 15 | its growth after a fail |
| `ASPIRATION_MIN_DEPTH` | 5 | 3-8 | 0.5 | the first depth that uses it |
| `THREAT_ORDER_W` | 100 | 0-300 | 15 | threat-aware quiet ordering, shipped at 100 with gen 6.3 |
| `PROTECT_MAX_IDX` | 8 | 3-16 | 0.65 | how far down the list killers are kept from reductions |

- Proposed with a sixth, `SEE_EXTEND_MARGIN` (300, 0-1500). The first launch's preflight (12:20) found the bench identical at
  300 → 450: under the shipped `CHECK_EXT_FORM` 0 the margin is compared with `see()` values, which move in piece-value steps,
  so every margin from 200 to 999 acts alike. A step switch, not an SPSA lever; dropped (no state was written). Relaunched
  with five.

- Chosen so that no lever sits in a group S4 changes (reverse futility, null move, futility / LMP, lazy eval): S4 screens run in
  tune pauses (`b2_rN.pause`) without disturbing the tune, and an S4 ship does not invalidate it. Block 1B's twelve stay at
  gen 7.11's values.
- Registered: most levers end inside ±1 c_end (|r| < 2); 0-3 trend the same way in both runs; a verified gain 0 … +10,
  likely NEUTRAL at 2,000 g, then a finalist. The verification is the next queue, written after both runs.
- **Result (12-15 11:12; 118.9 h for both runs, with pauses): NO LEVER AGREES ⇒ block 2 changes nothing; gen 7.12 keeps its
  five values.** `spsa_agree.py b2_r1 b2_r2` (the 12-03 rule):

  | lever | z run 1 | z run 2 | pooled | end 1 / end 2 | why it drops |
  |---|---|---|---|---|---|
  | `ASPIRATION_DELTA` | −0.04 | −1.01 | −0.74 | 500.1 / 483.5 | run 1 flat |
  | `ASPIRATION_WIDEN_PCT` | **−2.43** | −0.17 | −1.84 | 189.5 / 198.3 | run 2 flat (it read −1.25 at k 390, then lost it) |
  | `ASPIRATION_MIN_DEPTH` | +0.09 | −0.01 | +0.06 | 4.97 / 5.08 | both flat |
  | `THREAT_ORDER_W` | −1.42 | −0.40 | −1.29 | 94.4 / 99.0 | run 2 flat |
  | `PROTECT_MAX_IDX` | +0.36 | −0.07 | +0.21 | 8.18 / 7.98 | both flat |

  The registered prediction held: every lever ended inside ±1 c_end; only run 1's widening passed |r| 2 (−2.9); two levers
  (widening, threat ordering) leaned the same way in both runs and neither passed. Replication did its job: run 1's one
  lever was mostly that run's luck. #347 therefore skips leg A (and the 150 line search) and runs leg L alone.
  **Parked, not rejected** (trigger: the final tuning pass, or earlier if the root window's form changes):
  `ASPIRATION_WIDEN_PCT` (pooled −1.84, lower) and `THREAT_ORDER_W` (−1.29, lower) re-enter that pass's block with a larger
  budget; a lean this small needs more than 600 points a run to resolve, and a single 2,000-game test at a guessed step
  would not read it either.

### 5f. Block 3, S4's form (drafted 2026-12-11; runs after block 2's two runs, not before) — **replaced by §5h, 12-25**
The "way back" step 3 (S4 audit 12-10): the improving form was compared on constants block 1B fitted to the incumbent's
form, so before any further comparison its own constants get a short tune. Spec `selfplay/spsa_s4_form.json`; both sides
carry the form's switches as base knobs (`--base SV2_NODE_EVAL_ALL=1,CORR2=1,CORR2_QS=0,CORR2_LEARN=7`), on a plain build that
has them (`chess_engine_uci_corrl` or its successor). Two runs (seeds 1, 2) as block 2; a lever is established only if both
runs move it the same way.

| lever | start | range | c_end | why |
|---|---|---|---|---|
| `RFP_MARGIN` | 570 | 300-1200 | 45 | fitted (block 1B) with no improving step and no correction |
| `RFP_IMPROVING_PCT` | 100 | 0-150 | 10 | the improving step (100 = SF's whole step); above 100 the step can cut below beta at rd 1, which the tune is free to reject |
| a flat offset on the margin (added 12-22; `RFP_SAFE_SUB_PCT` on branch `threat-pair` is the nearest built form) | 0 | 0-75% of a step | 8 | half a step less saved 4-5% of the nodes with no solves lost (`THREATENED-PIECES-DESIGN-2026-12-22` §4) |
| `LMP_BASE` | 2 | 0-5 | 0.5 | fitted with one threshold for every node |
| `LMP_NOTIMP_CUT` | 25 | 0-75 | 7 | iel (50) read +0.7 against ie's +8.3, so it starts halfway |
| `CORR2_WP` / `CORR2_WN` | 350 / 400 | 0-1000 | 40 / 45 | #339: full weights decide best at reverse futility (k ≈ 1) |
| `CORR2_CUT_PCT` | 40 | 10-100 | 7 | #339: 40 beat 100 at equal cuts |

- Which form it tunes follows #341: coie as above if its games keep it a finalist; without the correction (drop the three
  `CORR2_*` levers and the `CORR2` base knobs) if they do not.
- Budget: 800 points × 8 pairs a run (7 levers; block 2 used 600 for 5). Not registered yet; the prediction is written when it
  is launched, with #341's result in hand.
- **12-12: coie shipped as gen 7.12**, so the form is the production default: block 3 runs on `chess_engine_uci_g712pgo` with
  no base knobs (every start value above equals gen 7.12's, except `LMP_NOTIMP_CUT`, off in production, which starts at 25).
  The coie-vs-ie leave-one-out does not gate block 3 (the tune can drive the correction weights toward 0 on its own); it
  runs in #347 with block 2's verification, before block 3 starts.

### 5g. After block 2 (queues written 12-12, not launched)
- **#346**, the anchor gate (no tune lever involved): builds SF 1.4 / 1.5.1 / 2.0.1 from verified sources, UCI and bench
  gates, a 100-game crash check each vs gen 7.12 (REFERENCE-BENCH-LADDER 12-12).
- **#347**, waits for #326 DONE: `spsa_agree.py b2_r1 b2_r2` → leg A (b2 vs gen 7.12, 10+0.1, 2,000 g; registered §5e:
  0 … +10, likely NEUTRAL) when any lever agrees; leg L (`CORR2=0` vs gen 7.12, 2,000 g; registered ie − coie centre −8, band
  −24 … +8); A passing ⇒ C at 40+0.4 and the judges.
  **12-14, the widening line search (owner OK; written while run 2 was at k 362, before its end):** run 1 ended with one real
  lever, `ASPIRATION_WIDEN_PCT` (z −2.43, lower wins; end value ≈ 190), the other four noise (|z| ≤ 1.42). The runs' mean
  sits ~10 units from 200, a step 2,000 g cannot read, so when the two runs agree on lowering it, leg A tests 150 (x1.5 per
  fail) in its place, a step further along the measured slope; any other agreed lever keeps its agreed value. Registered:
  centre +4, band −4 … +12, likely NEUTRAL (then a finalist). Stockfish's x1.33 growth is corroboration only. No agreement
  on widening ⇒ #347 as written.
  **12-15 11:12: no lever agreed (§5e result), so leg A and the line search do not run. #346, #347 and #349 were launched
  in that order at 11:12 (#346 checks for other queues only at its start; #347 waits for #346, #349 for both).**
  **#347 DONE 17:06: leg L (`CORR2=0` vs gen 7.12) −13.2 (95% −24.8 … −1.6), inside its band; the correction adds ≈ +13 on
  top of ie (S4 audit 12-15), so block 3 keeps the correction levers.**
- **The history program's games** (S3-HISTORY-PROGRAM §8; #348's screen passed both arms 12-13): h1 (`HIST_H1=7` with the
  re-fitted statScore constants) and mf0 (`MOVE_FREQ_PCT=0`), each vs gen 7.12 at 10+0.1, 2,000 g, on the h1 binary; queue to
  be written once #347's outcome sets the baseline (gen 7.12, or gen 7.12 + the b2 levers if they ship).
  **12-15: written as #349**, chained after #347 (block 2 agreed on no lever, so the baseline is gen 7.12 whatever #347's leg
  L reads). Legs H (h1, registered centre +4, band −6 … +14) and M (mf0, centre −1, band −9 … +7), 2,000 g each at 10+0.1;
  H not harmful (z > −1, the hygiene rule) ⇒ C at 40+0.4 (1,000 g) and the judges (3 SF18 + 3 SF1.1 seeds), then the
  owner's yes. M is information: move frequency's removal is the owner's call.
  **12-16 06:05: H +42.6 (95% +31.3 … +54.0), far above its band (depth +0.7 ply at equal nodes); M +7.8 (−3.7 … +19.3),
  unresolved, move frequency stays. C and the judges running (S3-HISTORY-PROGRAM §10).**
  **12-16 17:15: C (40+0.4, 1,000 g) +35.6 (95% +19.7 … +51.5), depth +1.0 ply; the judges follow. #351 (H2 on h1's base,
  S3-HISTORY-PROGRAM §11) waits for #350.**
  **12-16 21:57: the judges +2.84 pp pooled (z +1.73; SF18 +2.80, z +1.35; SF1.1 +2.90 over 2 seeds, one leg hung), ≈ +22 Elo
  outside. h1 PASSES the ship rule; the ship waits for the owner's yes (S3-HISTORY-PROGRAM §10).**
  **12-17 10:23: h1 shipped as gen 7.13 (12-16 22:57). #351, H2 on gen 7.13: cf +7.3 (95% −4.2 … +18.8), cf1 +1.2 (−9.8 …
  +12.2), both on their registered centres, neither resolved ⇒ PARKED. Trigger (a) is block 3: tune `CF_W2/4/6` as levers
  (S3-HISTORY-PROGRAM §11a). #353 runs the mechanism profile, then h1's per-part check.**
- **Block 3 after the history games**: a landed H1 changes the history scale the statScore and pruning levers read, so block 3
  tunes on top of it (settle forms before constants).

### 5h. Block 3 (queue #367, ran 12-27 to 12-30): no lever agreed, gen 7.15 keeps its values
Replaces the list in §5f, which predates gens 7.13-7.15. Spec `selfplay/spsa_block3.json`; every start value is the shipped one, so the
tune starts from today's engine and needs no base knobs unless a root arm of #365 is about to ship.

| lever | start | range | c_end | why it is in |
|---|---|---|---|---|
| `RFP_MARGIN` | 570 | 300-1200 | 45 | fitted (block 1B) before the improving step, the correction and the new history scale |
| `RFP_IMPROVING_PCT` | 100 | 0-150 | 10 | Stockfish's whole step, never tuned here (gen 7.12) |
| `LMP_BASE` | 2 | 0-5 | 0.5 | fitted before gen 7.13 changed the order late quiets come in |
| `CORR2_CUT_PCT` | 40 | 10-100 | 7 | picked offline at equal cuts (#339) |
| `STATSCORE_OFFSET` / `_DIVISOR` | 2952 / 4779 | 0-8000 / 2000-12000 | 400 / 450 | re-derived from the tables' spread for gen 7.13, never tuned in games |
| `SINGULAR_MARGIN` | 12 | 4-40 | 2 | set once by the form rule in gen 7.14, not tuned (S5 singular design §12) |
| `SEE_PRUNE_CAPTURE_SLOPE` | 700 | 300-1500 | 60 | gen 7.15's skip, never tuned |

- **12-27: it tunes gen 7.15 as it is, today's root included, without base knobs.** The root without the pre-search is set aside (`ROOT-REPLACEMENT-DESIGN-2026-12-23.md` §7).
  A tune of that root would add one lever, `ROOT_ALPHA_DECAY_MAX_DEPTH` (start 14, range 4-22, c_end 2).
- **Left out:** `LMP_NOTIMP_CUT` (off in production, so starting it at 25 would not start from today's engine), `CORR2_WP` / `_WN` (#339: full
  weights decide best), `HIST_PRUNE_COEF` (its form is off; a tune cannot start from off), `HISTORY_BONUS_SCALE` (dead since `HIST_H1` bit 2),
  and the values one unit of which is a large step (`CAPT_LOSING_LMR`, `LMR_RED_CAP`).
- **What it tunes is settled first:** #365 (the root) and #365b, plus any install that follows from them. The script copies its binary, so both runs tune one
  engine. It is resumable and takes a time to stop at, so it can fill a gap between other matches and go on afterwards.
- **Cost:** 800 points a run at 180 s a point (what blocks 1B and 2 took), about 40 h a run, two runs.
- **Registered before any point:** one to three levers agree (`spsa_agree.py`'s rule), `STATSCORE_*` the likeliest; the tuned vector against its
  start in 4,000 games: centre +6, band -3 … +18. No lever agreeing, as in block 2, is a real possibility.

**RESULT, 12-30 22:49. Two runs of 800 points (25,600 games in all), no warnings, stalls or errors. No lever meets the rule, so no match was played.**

| lever | start | z run 1 | z run 2 | pooled (needs 2.5) | end 1 | end 2 | why it is dropped |
|---|---|---|---|---|---|---|---|
| `STATSCORE_OFFSET` | 2952 | -0.71 | -3.15 | -2.73 | 2895 | 2633 | run 1 is below 1.0 |
| `RFP_IMPROVING_PCT` | 100 | -1.64 | -1.52 | -2.24 | 94.2 | 93.6 | pooled below 2.5 |
| `RFP_MARGIN` | 570 | -0.81 | -2.16 | -2.10 | 561 | 549 | run 1 below 1.0, pooled below 2.5 |
| `LMP_BASE` | 2 | -1.38 | -1.14 | -1.78 | 1.86 | 1.89 | pooled below 2.5, rounds to 2 |
| `STATSCORE_DIVISOR` | 4779 | -0.29 | +2.40 | +1.50 | 4699 | 5027 | opposite signs |
| `SEE_PRUNE_CAPTURE_SLOPE` | 700 | +0.50 | +0.56 | +0.75 | 701 | 709 | below every bar |
| `SINGULAR_MARGIN` | 12 | -0.10 | -0.74 | -0.59 | 12.0 | 11.5 | below every bar |
| `CORR2_CUT_PCT` | 40 | -1.81 | +1.28 | -0.38 | 37.6 | 42.1 | opposite signs |

- **Reading:** the search is flat around today's values at this resolution; the registered "no lever agreeing, as in block 2" is what happened. It does not
  prove the values are best: a lever worth 1-3 Elo does not show in 12,800 games a run.
- **For the final tuning pass,** three leans had the same sign in both runs: `RFP_IMPROVING_PCT` near 94, `RFP_MARGIN` near 555, `STATSCORE_OFFSET` near 2760.
- `RFP_IMPROVING_PCT` met the rule at 644 points of run 2 (pooled -2.81) and no longer did at 782: an unfinished run is not a verdict.
- `SEE_PRUNE_CAPTURE_SLOPE` stayed at its start in both runs, so the trigger for a direct match of `red` (CAPTURE-REDUCTION-DESIGN §14) has not fired.

## 6. Decisions for the owner
1. **Budget per tune:** small (~4-5 days), medium (~7-9 days) or large (~2 weeks) calendar, replication included.
2. **Cadence:** block re-tune after each structural change + a full pass at the end, or a calendar slot, or end-only.
3. **Order:** tier A (the SPSA driver) first, then tier B — or the label fit first.
4. **The first block** (§5): two arms (gen 7.10 and + S2d), or + S2d only.
5. **Holds:** tunes pause on request and the evening block like every timed queue (proposed); weekend days too?

## 7. Build steps once decided (no box time until the first run)
1. `spsa_uci.py` + a 30-minute dry run (2 levers, tiny N) that checks: knobs echoed (0 "have option" warnings), the schedule
   (`c_k` ends at `c_end`), state written each iteration, kill-and-resume yields the same next iteration, a `tune.pause` hold.
2. The lever list from a source read + `knob-audit`.
3. The run as a queue (`_queue_NNN.sh`) around the driver, with the usual read wording and a checkpoint verification step.
4. Tier B afterwards: the v2 shadow logger (default off, byte-identical), the fit script, then the label collection.

## 8. Parked: PACE as a pre-screen for the block tunes (owner 12-15)

**What it is.** PACE (June 2026; memory `agentic-eval-tuning-system`; the retired skill is kept at
`dev_notes/archive/eval/eval-tune-skill-2026-06-29.md`): a fast inner loop on a cheap stand-in measure picks the candidates,
rare games confirm them, and a log of stand-in reading against games result (`selfplay/tune_data/proxy_elo.csv`) calibrates
the stand-in. The promise was ~5-10× fewer games than SPSA plus games, once the stand-in is calibrated.

**Why parked, not rejected (class UNREADABLE).** The loop worked; no stand-in it was given predicted games. Move-match on STS:
cut-H +1.23% played +0.7 ± 17.8 Elo, the placement bundle +2.37% played −0.5 ± 21.5, and single-theme gains reversed on the
full suite. Shallow fixed-depth self-play and the king-attack bench both over-credit king safety at low depth. Static fits run
opposite to Elo. The calibration log never got a point that discriminated. The 06-23 plan to use it on search constants was
not run (part 1, the plans table). What has changed since: many 2,000-game search results now each have cheap screens run
before them (nodes at fixed depth, the equal-work WAC / STS ladder, pinned time, the late-move "beats alpha" rates, cutoff
statistics), which June did not have.

**Triggers (checked by Claude at each ship, each handoff and before each block tune; the owner need not remember them):**
1. **The offline check** (no box time; any quiet stretch): tabulate every games-judged search arm since search v2 with its
   screen readings from before the games, and ask whether any reading predicts the games' sign and rough size beyond chance.
   Yes ⇒ PACE returns as a pre-screen that picks each block's levers and ranges (block 2 spent 118.9 h of box and moved
   nothing). No ⇒ write the result here; the item stays parked with it.
2. **Before the final tuning pass** (the largest tune), if (1) has not run by then.

**Check log.**
- **12-16, the gen 7.13 ship:** neither trigger has fired; (1) has not run (no quiet stretch: the box is booked through
  #351 and #353). A data point for it: h1's cold screen (#348: tables cleared per position) registered +4 and the games
  played +42.6, about ten times the screen; #353's mechanism profile reads the same counters cold and warm (in games), which
  says whether a warm screen would have seen it.
