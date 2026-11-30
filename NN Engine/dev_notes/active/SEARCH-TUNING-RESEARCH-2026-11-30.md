# Tuning search parameters — research for our own plan (started 2026-11-30)

**Why.** Owner 11-30: "we are definitely going to need some strong tuning mechanism for search parameters so they can keep
evolving as we add new things or shift how older items work now; just like in eval" and "that's something we can research
and design a plan of our own for just like we did with eval". Every pruning or history change moves the best value of the
other search constants (Stack D: the cap, the near-miss rule and the ±1 re-search all interacted), so retuning must become
cheap and repeatable.

**Structure (the eval program's):**
1. Our own record (this file, §1-§3).
2. The giants and the data-driven literature: two Opus research agents (owner: "use agents for part 2, Opus is fine … not
   too many"), written to `dev_notes/reference/search-tuning-giants-2026-11-30.md` and
   `dev_notes/reference/search-tuning-data-driven-2026-11-30.md`.
3. Our design: a plan in this folder, discussed with the owner before anything is built (memory
   `search-params-need-a-texel-like-tuning-pipeline`). Earliest build slot: after #312 (Stage 2 games, ends ~Tue evening).

---

## 1. What our record says about tuning SEARCH

### 1.1 Games are the only validated judge, and they are coarse
- The harness null is +4.6 Elo, not 0, and the spread of TRUE candidate effects is only ~16 Elo sd (77,247 games, 124
  pools; memory `games-harness-null-is-plus4.6-elo-and-true-candidate-spread-is-16`). 2,000 games resolve ±11.
- The box: ~8,000 games/day at 10+0.1, 3 at a time (core-bound); 40+0.4 is ~4× slower. A Stockfish-scale SPSA budget
  (tens of thousands of games per tune) is days of the whole box.

### 1.2 Search changes interact, and constants are co-adapted
- Two independent 2×2s (08-24/25) were ANTI-additive: two individually positive search changes bundled read worse than
  either, once worse than baseline (memory `search-changes-are-antagonistic-not-additive`). 52-config margin sweep: the
  margins are pinned at their tuned values and combinations are antagonistic (memory
  `margin-sweep-52-configs-margins-are-pinned-and-combos-are-antagonistic`; archive `SEARCH-SWEEP-2026-08-25.md`).
- Stack D this month: C1 (graded table with the near-miss rule) −27.3 vs gen 7.9 while B (cap 2, rule off) +35.9 vs gen
  7.8; the ±1 re-search on B reads ~−15 at 1,200 games (#311). The same parts change sign with their partners.
- ⇒ A tuning mechanism must tune the INTERACTING SET together, and be re-run after each structural change.

### 1.3 Benches mislead on search in known ways
- Fixed depth always favours less pruning; node counts on WAC reverse sign on the quiet corpus (memory
  `wac-node-counts-reverse-sign-on-the-quiet-corpus`); WAC d10 is a fingerprint and a tactical veto only.
- Equal-node solve counts are step-shaped: ±8 for the same pair depending on where the cap falls ⇒ always 2-3 budgets
  (memory `node-limit-equal-work-is-step-shaped-use-multiple-budgets`).
- Bench speed vs games: +31.6% NPS (+0.2 ply) won +71 ± 30 in games although benches stayed flat (memory
  `half-a-ply-is-elo-neutral-the-speed-bar`, corrected 10-23); −6% nodes from an ordering change was flat (memory
  `node-savings-below-35-percent-are-elo-neutral-dont-scale-from-a-bundle`).
- Bench-positive, game-null more than once: static ordering (+9 WAC, +34 STS; games +0.4 ± 20 / 1,600), `LMP_BASE=0`
  (−6.3% nodes; games +2.6 ± 40). A swept knob's best point needs its neighbours checked (memory
  `swept-knob-needs-plateau-check`); sweep both directions before calling a knob live.

### 1.4 SPSA, as run here (the eval v2 retune, 09-22..24)
- Only replication established anything: run 1 would have shipped four knobs; a cold-start run 2 moved two of them the
  opposite way (memory `spsa-tuning-needs-replication-not-convergence-stats`).
- Reversal rate and time-above-start are not tests; the valid in-run test is `z = displacement / (step_sd · √n)`; the
  paired score is ~0.5 by construction (it detects harness bias, never progress); check progress with checkpoints against
  the FROZEN baseline on disjoint seeds; picking knobs by significance after the run needs Bonferroni-level bars.
- `spsa.py --seed N` exists (fixed 09-25: the δ signs and openings now change with the seed).

### 1.5 Offline labelled data for search decisions already worked once (v1)
- `ENABLE_SHADOW_EVENTS` (08-29): each sampled pruning / reduction decision logged with a WRONG label (the shadow search
  disagreed) and every cheap signal available at the decision point; `diagnostics/_shadow_auc.py` ranks signals by AUC
  (memory `shadow-auc-evidence-map-and-protect-killers`).
- Results (WAC d10, v1): wrong LMR reductions separated by −move_index 0.886, −rd 0.798, killer/counter 0.750, statScore
  0.718, history 0.707; LMP by −rd 0.672, PV window 0.665; futility had too few positives. It found `PROTECT_KILLERS` (wrong
  reductions −57% for +1.16% nodes). Node type scored 0.568 against move index's 0.815, closing that lever for ~10 lines
  of probe (memory `cutnode-allnode-does-not-separate-wrong-lmr-reductions`).
- Its law: **guard cost scales with BREADTH, benefit with MARKER PRECISION** (`PROTECT_PV`: +151% nodes).
- Limits: v1 search only (search v2's port list SW4: the shadow logger, line tracer, LMR / cutoff profiles and prune log
  were not ported); AUC ranks signals one at a time, it does not fit weights; WAC positions only.
- ⇒ The label-fit idea (§3) is this tool grown up: port it to v2, label on game positions at play depth, fit jointly.

### 1.6 Lessons from tuning the EVAL that carry over
- The right fitting recipe works: the first textbook Texel fit (own-game results, tied cells, fitted K) won +111 self-play
  / +38 vs SF18 (memory `texel-pst-fit-is-the-biggest-eval-win`), refuting the blanket "fits are anti-correlated with Elo".
- But fitting a proxy can go against Elo (memory `corpus-fit-is-anti-correlated-with-elo`); fit data depth must match play
  depth (memory `fit-data-depth-must-match-play-depth`); the d7 regret ruler got one dose-response right (08-25) and ranked
  six near-equal arms upside down (11-07) (memory `d7-regret-ruler-validated-on-aggregate-not-on-critical-split`).
- Coordinate descent cannot discover a gated mechanism whose weights are separate knobs (memory
  `coordinate-descent-cannot-find-gated-mechanisms`); selection over many candidates is a winner's curse ⇒ a held-out gate
  and small knob sets (memory `low-depth-regret-tuning-method`).
- The objective is staged and criticality-weighted: what matters is changing CRITICAL positions a lot, not average ones
  correctly (memory `the-tuning-objective-is-staged-and-criticality-weighted`); "critical" is still undefined (n_crit 27).

---

## 2. What earlier plans already said about tuning search

| when | where | what it planned | status |
|---|---|---|---|
| 06-23 | memory `deep-lmr-opportunity` | PACE / SPSA-tune LMR guards × boost jointly on WAC + STS + timed depth | not run; superseded by search v2 |
| 10-08 | `research-2026-10-08/SEARCH-TRANSITION-PREPLAN.md` | "search params tuned by GAMES (SPSA)"; owner question 8: the nightly SPSA budget | the budget question was never answered |
| 10-09 | `research-2026-10-08/FINAL-RETUNE-PREPLAN.md` | hybrid for the eval: Texel bulk fit, games gate every part, SPSA only for ~5 scalars, two cold-start runs | the eval's plan; the same shape fits search |
| 10-22 | `research-2026-10-22/SEARCH-AUDIT-REDUCTIONS-EXTENSIONS.md` | Stage 4: the fine LMR terms via SPSA on a de-saturated base; a short SPSA on {S, statScore DIV, LMP scale} | Stage 2 (#312) is the de-saturation |
| 10-22 | `research-2026-10-22/SEARCH-AUDIT-PRUNING.md` | Stage 6: joint SPSA of the pruning margins, in games at equal time; convergence statistics are not evidence | not run |
| 11-10 | `SEARCH-V2-PLAN-2026-11-10.md` | S6 "tune and ship": SPSA on the margins of the winning stack (replicated) | the arc's last stage |

So the record planned SPSA in games every time, never with a budget, and never with an offline stage for search, although
the eval side moved to "fit offline, SPSA a few scalars, games gate".

---

## 3. Open questions the design must answer (from §1-§2; parts 2-3 address them)
1. **Budget:** how many games can one tune spend, at which time control, and how often? (10-08 question 8, unanswered.)
2. **Which parameters are fitted offline and which are tuned in games?** Candidates offline: the reduction terms (the
   label fit), the shallow pruning margins (a "would pruning have changed the result" label). In games: a few global
   scalars, then the ship rule.
3. **Which cheap instrument predicts games for SEARCH?** None is validated yet. Candidates: equal-node regret on game
   positions at several budgets (untested for search), the shadow AUC (signal ranking, not Elo), time-to-depth.
4. **Cadence:** what triggers a retune (a structural change? every ship?) and what is re-fitted each time.
5. **Labels and bias:** labels from the engine's own reduced search are biased; the v1 shadow method searched a sample
   unpruned. Which label ("raised alpha", "changed the node's result", "changed the root move") tracks Elo best?
6. **Depth and warm state:** label at play depth; history-dependent terms need warm tables (game order).
7. **Criticality:** whether the fit weights critical positions more, and how "critical" is defined for search.
9. **Owner 11-30 (design requirements):** the budget per tune sets how OFTEN tuning can run; and a tune must survive the
   box's routine pauses (gaming holds, the evening block, reboots): **saved gradually, resumable, never dependent on
   finishing in one go** (checkpoint the parameter vector and the iteration state after every iteration; any partial run
   is still usable). Part 3 is designed after #312's results.
8. **What stays ours:** the owner's mechanisms (phase scale, the pre-search, POT signals) enter the fit as features, so
   the tuning prices them instead of replacing them.
