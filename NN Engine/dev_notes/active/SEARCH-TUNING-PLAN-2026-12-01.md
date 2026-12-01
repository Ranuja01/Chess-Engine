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
  replayed. While held it sleeps; nothing runs at concurrency 1 (timed games are not safe while gaming).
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

## 6. Decisions for the owner
1. **Budget per tune:** small (~4-5 days), medium (~7-9 days) or large (~2 weeks) calendar, replication included.
2. **Cadence:** block re-tune after each structural change + a full pass at the end, or a calendar slot, or end-only.
3. **Order:** tier A (the SPSA driver) first, then tier B — or the label fit first.
4. **The first block** (§5): two arms (gen 7.10 and + S2d), or + S2d only.
5. **Holds:** tunes pause for gaming and the evening block like every timed queue (proposed); weekend days too?

## 7. Build steps once decided (no box time until the first run)
1. `spsa_uci.py` + a 30-minute dry run (2 levers, tiny N) that checks: knobs echoed (0 "have option" warnings), the schedule
   (`c_k` ends at `c_end`), state written each iteration, kill-and-resume yields the same next iteration, a `tune.pause` hold.
2. The lever list from a source read + `knob-audit`.
3. The run as a queue (`_queue_NNN.sh`) around the driver, with the usual read wording and a checkpoint verification step.
4. Tier B afterwards: the v2 shadow logger (default off, byte-identical), the fit script, then the label collection.
