# eval-tune skill (June 2026 method), retired 2026-12-10

This was the project's `/eval-tune` Claude Code skill (`.claude/skills/eval-tune/SKILL.md`, last edited 2026-06-29).
It was removed from `.claude/skills/` on 2026-12-10 because it describes the June v1 method: themed move-match as the
tuning target, `SCALE_*` knobs, up to 6-8 concurrent runs, the WAC `261 / 134,429,469` fingerprint and the overnight
`tournament` gate. Current practice: `NN Engine/CLAUDE.md` (the low-depth regret method), `current/INSTRUMENT-MAP.md`
§B, `current/BASELINE_PERF.md` and the ship rule in `current/OPTIMIZATION_LOG.md`. Kept unchanged below as the record
of the June method and the lessons it collected.

---
name: eval-tune
description: Run the agentic eval-tuning loop for the C++ chess engine in "NN Engine/". Use when tuning evaluation parameters (SCALE_* and finer eval knobs) to improve playing strength. Drives a fast move-match inner loop on themed positions (the proxy) and a rare SPRT tournament gate (ground truth). Invoke for "tune the eval", "improve positional play", "run the tuning loop", "/eval-tune".
allowed-tools: Bash, Read, Edit, Write, Grep, Glob, Agent, TodoWrite
---

# eval-tune — move-match inner loop + SPRT gate

Tune the engine's eval by **narrowing with reasoning, measuring with statistics**. The agent forms targeted
hypotheses and judges results; the cheap proxy (themed move-match) filters candidates in minutes; a rare
tournament confirms Elo. Eval precision is the engine's ceiling; this loop is how we move it.

## Hard-won priors (do not relearn these)
- **Tune against MOVE-MATCH, not eval-match.** Matching SF's static eval does NOT predict strength — every
  eval-match-fitted candidate degraded STS. Move-match forces params through search; it is the proxy.
- **Scalar `SCALE_*` knobs are too coarse** — most eval scatter is in PST/`pieces`, which scalars can't reach.
  Real gains need finer knobs (PST / per-phase term internals). Expose them the `env_int` way (see below).
- **Position-error guides; SPRT measures.** A cheap-proxy win is a candidate, not a result. Bank only on a
  no-regression tournament. Expect more gates early (calibrating the proxy), fewer later.
- **Fixed-depth has a ceiling** — a small move-match loss with held control can be a depth artifact; the
  delta-depth audit is the check. Large control regression is real, reject it.
- **Knobs INTERACT — move-match the BUNDLE, never an isolated member.** A blunt 4-knob bundle was a +0.15%
  wash while isolating the single over-weighted knob (cut-H: `PP_HORIZ_SUPPORT` 225→150) was +1.23%. A washed
  bundle is NOT "no signal" — it is masking (or wrong axis). Re-localize, then test the chosen knob alone.
- **The proxy is only worth as much as its CALIBRATION — building that curve IS the work.** SEARCH proxies
  (WAC nodes byte-deterministic, STS, timed-depth) already predict strength, so search tuning converges fast.
  EVAL move-match does NOT yet — so until `proxy_elo.csv` shows proxy-Δ predicting Elo (sign, then order), the
  first SPRTs are CALIBRATION, not just gates: stay SPRT-heavy. (As of 2026-06, the proxy→SPRT loop is
  confirmed end-to-end ONLY in the search domain — the SEE_EXTEND_MARGIN win. Eval remains unproven; do not
  assume a proxy win is real until the gate says so.)
- **The TOTAL is a LIAR — read the PER-THEME diff, always.** A candidate can post a strong TOTAL while
  REGRESSING a control you care about (2026-06-28: KS-knob `def1` was +83 TOTAL but Advancement −38 / Undermine
  −58 = a passer-breaker that the TOTAL hid). `movematch_diff` per-theme is mandatory before accepting anything.
- **Most of the real lever is POSITION-CONDITIONAL, not a flat scalar: `value × f(cheap detector)`.** Flat
  `SCALE_*` shifts the MEAN; the games are lost in the VARIANCE (eval right on average, wrong per-position).
  The fix is to make a term a live function of a cheap detector (the `mod_gain` hooks: MOD_KS_*, MOD_MAT_*,
  realizability). **CHESS picks the structure + direction + GRANULARITY; PACE only tunes the magnitude** — never
  let statistics pick the structure (that overfit the 14-detector placement fit). **SCALE, don't GATE** —
  condition continuously, not binary on/off (e.g. KS ← queen-presence is a scaling, not a switch).
- **Develop toward SF-AGREEMENT (oracle), move-match is the REGRESSION TRIPWIRE.** Until a tournament proves
  move-match predicts Elo, optimize the SF-probe (does the eval move toward SF on the classified pain FENs?) and
  use full-suite move-match only to flag regressions. **Don't tournament MARGINAL changes** — a few-Elo effect
  reads flat in the games an overnight can play; bank the tournament for a LARGE clean cumulative candidate.

## Narrow with the DETECTOR DUMP — the agent's edge over SPSA (use BEFORE sweeping)
This is the mechanism we keep forgetting and must default to: **the agent reasons about the cause and picks the
direction; sweeping is only the last-mile fine-tune within a range already reasoned into.** SPSA/grids are blind;
you can read the eval and the board and name WHY a change trades one thing for another.
- **Tool (built 2026-06-28, reusable):** per-FEN board-detector values are exposed via the `EvalBreakdown`
  `det_*` fields (`cpp_bitboard.h`) → `ev_breakdown` dict (`ChessAI.pyx`, diagnostic-only / byte-id) → read in a
  small script (pattern: `scratchpad/diagnose_def1.py`). Detectors: offense/defense per side, control edge,
  pieceval, central, pawn-count (add more as needed).
- **The loop (structure DISCOVERY, not guessing):** candidate `movematch_diff` vs anchor → **classify the
  positions it HELPED vs HURT** (the position-classes) → **dump detector values on each class** → **the detector
  with the biggest HELPED-vs-HURT gap IS the conditioner to build.** If NO current detector separates them, that
  gap names a **MISSING detector to ADD** (the vocabulary-growth engine — this is how mobility/spatial-control
  got proposed). Per position, `eval_breakdown` shows which terms are LOAD-BEARING → only 2-5 knobs are relevant
  → a sparse knob×class matrix, far cheaper than SPSA-over-all.
- **Proof it works:** `def1` looked best on TOTAL but the diff caught a passer regression; the dump found the
  discriminator (KS term trivial, |ks|≈20 vs 169, at midgame phase~31 on the broken passers) → the fix wrote
  itself: a `KS_FLOOR` deadzone conditioned on that. No guessing. See memory `position-conditional-eval-program`
  (the full program) + `tuning-funnel-probe-then-controls` (the gate order).
- **Root-static dump = DIRECTION; search proxy = EFFICACY (don't conflate).** The detector dump is a ROOT-static
  read — perfect for picking WHICH detector discriminates and WHICH way to condition (the direction + candidate
  range). It is the WRONG instrument to judge whether a change WORKS, because eval acts at every SEARCH LEAF, not
  just the root — root statics can't see the leaf distribution. **"Search is affected by eval accuracy" — search
  IS eval-propagation:** a change that makes leaf evals more accurate makes search MORE likely to hold the right
  line. So NEVER write off a search-propagated eval fix because the root-static signal looks weak/overlapping;
  the move-match (search-integrated, d10) is the honest efficacy test. Use root for direction, move-match for
  efficacy + the value within the range.

## The OBJECTIVE is the BROAD failure set — staged cross-validation, not "fix 10 + hope 1500 hold"
The narrow funnel (optimize <10 collapse FENs, guard ~1500 themes as CONSTRAINTS) CAPPED 2026-06-29: collapses
aren't move-match themes so the proxy saw only collateral and rejected every fix; and the themes are THEMSELVES
the failure set (we score <50% on most = wrong move in ~half of thousands of LABELED positions). So:
- **Optimize the BROAD failure set** = the weak-theme misses (labeled, move-match-measurable) + the collapses
  (SF-distilled to a `bm` label so they join the same objective), tagged by severity. Collapses are the weighted
  severe TAIL, not a special tiny set to over-index on.
- **STAGED sample funnel = built-in cross-validation (the overfit guard):** tune on **100** (random theme-misses
  + absolute failures) → validate on a DIFFERENT **300** → confirm on the **FULL** suite → tournament for Elo.
  A change that holds 100→300→full GENERALIZES; one that breaks at 300 was overfit (the agent re-guides from the
  300's eval_breakdown misses). This replaces "guard 1500 controls."
- **The agent steers at each checkpoint** (eval_breakdown + detector dump → which term too strong/weak & why in
  chess terms → next direction), with **JOINT multi-detector conditioners** (mobility+offense+phase+queen
  TOGETHER) — single-DOF perturbations on load-bearing terms regressed (see below).

## Why a board-state conditioner can LOSE to its scalar (the 4 failure modes — internalize these)
A scalar is the RISK-FREE optimum (the single best number averaged over all positions). Extra DOF add RISK as
well as upside: each helps ONLY if aimed correctly, else it adds NOISE and loses to the average. A conditioner
beats the scalar only when the detector genuinely correlates with the term's error, in the right direction, at
the right granularity, AND the proxy can SEE the benefit. The four misses (all observed 2026-06-28/29):
1. **Wrong/absent detector → noise** (matboost←compensation: the attack is LATENT, not at the decision point;
   imbalance←realizability: term too small to move any move). Varying the weight by an uncorrelated signal ≤ scalar.
2. **Right detector, wrong GRANULARITY** (placement←control −206: `br_pieces` is a SUM of PST+structure+activity;
   one detector fixes one and corrupts the rest). Condition the chess-meaningful sub-component, not the aggregate.
3. **Right detector, collateral on the term's LEGITIMATE job** (matboost←mobility: low mobility = "cramped"
   sometimes, "engaged in attack" other times; the knob damps both → breaks correct attacks, King-Activity −94).
   Fix = JOINT detectors (mobility AND not-attacking).
4. **Benefit invisible to the gate** (collapses aren't move-match themes → proxy sees only collateral). Fix =
   put the failures IN the objective (above) or gate on SF-agreement/tournament.
NNUE works because it aims millions of DOF with millions of labeled examples; we aim a few by chess intuition,
easy to mis-aim — so a mis-aimed DOF is strictly WORSE than no DOF. The staged broad-objective funnel + held-out
samples are how we prove the aim is right (statistically, not single-position guesswork) before accepting.

## When a track is pointless (kill fast — don't fit a dead axis)
Before sinking runs into a lever, prove it CAN move the outcome. Cheap to check, saves nights:
- **Bottleneck probe FIRST.** Hard-perturb the axis (huge knob swing, or the proxy itself) and watch the
  outcome metric. If a big perturbation barely moves it, that axis is not the bottleneck — fitting won't help.
  Live proof: the collapse FLOOR was DEPTH-bound — eval-tuning was flat on collapse-rate while +2 search plies
  cut it −40%. That killed the entire "tune eval to stop collapses" track and redirected effort to search.
- **Check the eval is actually BIASED on your target bucket.** If signed error ≈0 there, there is nothing to
  shift — equal-material eval was unbiased (≈−2cp), so equal-material magnitude tuning was futile; the fixable
  bias was MATERIAL-EDGE over-valuation (+390cp up-a-rook). If the mean is right but scatter is high, the lever
  is a POSITION-CONDITIONAL knob (variance), not a scalar magnitude (mean). Diagnose mean-vs-variance first.
- **A theme that only wins one position is noise.** Require broad gains across many changed moves, not a lucky
  single flip. Reject narrow wins even if the TOTAL looks positive.

## Position selection (where to mine the proxy set)
- **Pull positions from FAILURE-RUNUP / collapse zones, not at random.** Mine lost games for the positions a
  few plies BEFORE the collapse (multi-distance, gated on collapse-rate) — that is where the eval error bites.
  Random or purely themed sets dilute the signal. (Tools: `flip_extract.py`, `runup_probe.py`.)
- **Trust-gate the labels.** NNUE-static is a valid target ONLY where it tracks SF SEARCH. Use SF-search
  labels (MultiPV top-N distill) and drop positions where static and search disagree; rotate a held-out DRIFT
  set (signed-net + churn) so you are not overfitting the tuning set.
- **Bucket by material config, not just STS theme,** when the suspected bias is material-dependent (the
  material-edge over-valuation only shows up once positions are bucketed by |material delta|).

## Instruments (run via the WSL dispatcher, inline — stays in the allow-list)
Path prefix for every call:
`wsl.exe -e bash -lc "bash '/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine/selfplay/overnight_runner.sh' <sub>"`

- **Baseline / candidate scorecard:** `movematch <tag> <themes|all> [KNOBS]` — themed move-match (book off,
  d10). `<themes>` is a comma list of substrings (e.g. `"King Activity,Center Control"`) or `all`.
- **Diff:** `movematch_diff <base_tag> <cand_tag>` — per-theme delta + the changed-move list.
- **Delta-depth audit:** rerun the candidate's targeted themes with `MAX_DEPTH=20` (e.g.
  `movematch <tag>_d20 "<themes>" MAX_DEPTH=20 <KNOBS>`) and diff vs a same-depth baseline.
- **Diagnosis (not the target):** `diagnostics/eval_breakdown.py --fen <fen>` (our_static vs SF_static, per
  term) to localize which term/phase is off; `selfplay/tune_corpus.py` + `tune_fit.py` for corpus-level term
  divergence. Use these to FORM hypotheses, never as the optimization objective.
- **Gate (rare, ground truth):** `tournament <minutes> "<KNOBS>"` (base vs candidate, LIGHTNING, 6-way).
  Live progress: `selfplay/games/overnight_speed/summary.csv` (one row/game). Verdict: `result` subcommand /
  `tournament.json`. For a real verdict use `selfplay/sprt.py --elo0 0 --elo1 5` (≈1–2k games, an overnight).

## The loop
1. **DIAGNOSE.** Read current weaknesses: a full baseline scorecard (`movematch base all`, once), the worst
   themes, and `eval_breakdown` on a few loss FENs. Name the weakness → the theme(s) → the knob(s) likely
   responsible.
2. **HYPOTHESIZE (batch).** In ONE reasoning turn emit several candidate knob-configs, each with the theme
   subset that tests it. Amortize thinking across many runs.
3. **RUN.** Score each candidate on its targeted themes (+ a held-out control set = other themes). Short
   runs; launch in background where cores allow.
4. **JUDGE** (per candidate, all must hold):
   - targeted theme(s) improve by a clear margin (not one lucky position — prefer broad gains across many
     changed moves);
   - control themes do not regress beyond ~noise;
   - delta-depth audit: the gain does not invert at 2× depth.
   Verdict: accept-to-gate / refine / reject. Refine = adjust the knob magnitude and re-run.
5. **GATE (rare).** Take the single best survivor → one tournament/SPRT → bank only on no-regression Elo.
6. **LEARN.** Append the candidate's scorecard-deltas and measured Elo to `selfplay/tune_data/proxy_elo.csv`
   so we learn which proxy signal predicts Elo (path to fewer gates).

## Efficiency rules (minimize idle and wasted reasoning)
- **PARALLELISM IS SAFE — the `movematch` dispatcher auto-pins ALL thread pools; just bound concurrency to
  PHYSICAL cores.** Each process otherwise fans out OpenMP + the BLAS/TF pools keras imports, so a few
  unbounded runs oversubscribe every core → BOTH corrupts results (default-vs-default diverged −5% / a clean
  6-wide still drifted 504→509 with only OMP pinned) AND saturated the machine to a restart-level 92% CPU.
  The dispatcher now sets `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/TF_*=1` on every movematch run → each is
  single-core and **byte-identical to single-process even concurrently** (verified: fully-pinned 6-wide all
  == single-proc ref, +0). Cap concurrent runs at the **PHYSICAL** core count (this box is 8c/16t → ≤6–8;
  `nproc`=16 is hyperthreaded, don't use it as the bound). Memory ~300 MiB/process. If you ever bypass the
  dispatcher, pass the full pin-set yourself.
- **Shard the full suite across workers.** A full-suite control = split the 16 themes into ~6 shards, launch
  all shards × both configs at once (OMP=1, ≤ core count), then `movematch_diff` shard-by-shard and sum the
  TOTALs. ~70 min sequential → ~12 min. Speed = subsetting + bounded parallelism.
- **Batch the REASONING too** — emit N candidate configs in one turn, then run them within the concurrency cap.
- **Reason at checkpoints.** For the long tournament, poll `summary.csv` row count; at ~80% prep the next experiment.
- **Subagents for analysis only.** Delegate diff/scorecard READING to subagents returning a compact verdict.
- **Always sanity-check with a default-vs-default diff** before trusting any candidate delta — if it isn't
  ~0, the measurement is contaminated (oversubscription/stale CSV) and the candidate numbers are void.

## Adding finer knobs (when scalars are exhausted)
Mirror the `SCALE_*` pattern: add `inline int` to the `Config` namespace in `search_engine.h`, an `env_int`
load + echo in `initialize_engine` (`search_engine.cpp`), and apply it at the eval site in `cpp_bitboard.cpp`
so the default value is byte-identical (e.g. `x = Config::KNOB * base / 100`). One rebuild via the dispatcher
`build`, verify byte-identity (WAC 261 / 134,429,469 at defaults), then the knob is env-tunable with no
further rebuilds.

## Discipline
Move-match is the target, eval-match is diagnosis. Control + delta-depth on every candidate. SPRT for truth.
WSL via the dispatcher inline (a leading `VAR=…;` breaks the allow-list prefix). `USE_OPENING_BOOK=0`. No
commit footer. Don't sweep pre-existing untracked files. Comments and notes factual — no AI-dialogue/slop.
