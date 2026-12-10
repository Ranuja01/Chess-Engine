# Stack D, Stage 2: reductions in 1/1024 ply — design (2026-11-30, for the owner's review; nothing built)

**Order:** register items 39 and 48. D1 → B (shipped, gen 7.9) → C1 → the ±1 re-search (#311) → **Stage 2**. Owner 11-30:
"follow the registered order, go to stage 2". Audit source: `S5-PRUNING-AUDIT-2026-11-13.md` §1.8 (ours) and §5 Stack D;
giants: `dev_notes/reference/pruning-history-giants-2026-11-13.md` §1.3 (SF19) and SF18 `stockfish_1/src(SF18)/search.cpp`
:1042-1270, :1736.

## 1. What the reduction is today (gen 7.10, read from the code)

`sv2::negamax` (search_v2.cpp, the `do_lmr` branch) builds the reduced scout's depth in whole plies, rounding at every step:

1. Base, `reduced_search_depth` (search_engine.cpp, `LMR_SHAPE 1`): `LMR_PRODUCT_RED[rem][max(i − 2, 1)]` = `24.8 ln(rem) ×
   24.8 ln(i − 2) / 64` plies, times `2.0 / phase_scale` (1.5 … 2.25 by material), clamped to `rem − 2`. Saturated: from
   the 4th move on it always hits the clamp (item 29: 87% of children at remaining depth ≤ 1). Light endgames
   (phase ≥ 117) take the old depth table instead. A relevant pin keeps the child at 2 plies or more.
2. History, `history_lmr_delta` (`ENABLE_STATSCORE_LMR`): `(main + cont1 + cont2) / 683`, rounded, clamped ±2 plies; a
   negative delta takes another `−min(rem / 2, 2)`. Then `clamp(target, 2, depth_limit)`.
3. Improving, capture chain, `LMR_MIN_REM`, `LMR_REM_FLOOR_PCT`: all off.
4. **`LMR_RED_CAP 2`** (gen 7.9's guard): no scout loses more than 2 plies.

So in effect a late quiet loses exactly 2 plies, 1 or 0 with good history; moves 1-3 lose plies only to bad history. Three
levels, decided by the clamp and the cap, not by the table.

## 2. What SF18 does (the form Stage 2 is named after)

One integer `r` in 1/1024 ply accumulates every term, and is rounded once: `d = max(1, min(newDepth − r / 1024,
newDepth + 2))`. The base is `reductions[depth] × reductions[moveCount]` (`2747 / 128 · ln i` each), plus about a dozen
signed terms (offsets, move count, ttPv, cut / all node, TT capture, child cutoff count, TT move, correction, `statScore ×
850 / 8192`). Two small signals that each round to 0 plies alone still add up to a ply; ours vanish at each rounding.

### 2b. The other giants (the 11-13 read, `pruning-history-giants-2026-11-13.md` §1.3, §4, §5, §6)

| | units | base | terms | depth bound |
|---|---|---|---|---|
| SF19 | 1/1024, rounded once | `ln(depth) × ln(moveCount)` | ~15 (SF18's set + `alpha − eval` for quiets) | `[1, newDepth + 2]` |
| Reckless | 1/1024, rounded once | `269 × log2(depth)`, **no move-number log**: the move number enters as "laterality", a running sum of `log2(moveCount) − 1` along the line | ~20 (improvement as a number, distance to the last critical ply, checks reduce less −955, a dither) | `[1, newDepth + 2] + 2 × PV` |
| Triumviratus | 1/1024 (SF19's code, SPSA-tuned) | SF19's, with scale and offset **per material band** | SF19's + passed pushes reduce less, the causal reduction (+4.3 ± 4.1) | SF19's |
| SF11 | whole plies | `ln × ln` (our D1 table) | a few | plies |

What every modern engine shares is the 1/1024 accumulator rounded once; the base and the terms differ from engine to
engine (memory `adopt-reference-methods-only-if-universally-superior`: only the shared part qualifies). Triumviratus is
SF19's code, so it is not an independent vote. Our material-dependent scale (`phase_scale`) has a counterpart in
Triumviratus's per-band levers, so S2a keeps it. Candidates for later arms, one family at a time: checks reduce less
(Reckless), the causal reduction (Triumviratus; a reduce-more rule, the direction our record favours), Reckless's
laterality base as an alternative to the move-number log.

## 3. The design question: form or amount

Stage 2 can change two things at once:
- **the form**: one fine-grained sum, rounded once, graded by depth and move number instead of clamped to three levels;
- **the amount**: how much is reduced in total.

D1 (the graded SF11 table, no cap, no near-miss rule) read +2.6 vs gen 7.8, and B (flat 2 plies, capped) +35.9, so the
AMOUNT near the horizon is a large lever on its own. A Stage 2 that also changes the amount repeats D1 / B and cannot say
whether the fine arithmetic helps. **Proposal: change the form, hold the amount.**

## 3b. ★ Correction, 11-30 evening (found while writing the code): under the cap, S2a has almost nothing to change

At `LMR_PRODUCT_DIV 64` the product is ≥ 4 plies for every move from the 4th on, so the base is clamped to `rem − 2`; moves
1-3 get 0. The base is a whole number of plies everywhere, and with `LMR_RED_CAP 2` a late move loses exactly 2 plies (1 or 0
only with good history at remaining depth 3-5). "Hold the amount" therefore leaves the base as it is, and S2a reduces to
rounding the history term to the nearest ply instead of toward zero: a constant change, not a form. The 1/1024 sum only
matters once something graded feeds it (a base that grows with depth, or several small terms). Owner told 11-30.

**What was built instead (sources, unbuilt until #311 ends; all default 0):**
- `LMR_FRAC 1` (S2a, the plumbing): the history term in 1/1024 ply summed with the base, rounded once. `LMR_FRAC_ROUND 0`
  sums today's whole-ply delta: must reproduce the default bench exactly (the code's gate). `LMR_FRAC_ROUND 1`: fixed-depth
  read only.
- `LMR_FRAC 2` (**S2d, the depth-graded arm, the one for games**): a reduced move also loses at least the graded amount, the
  log product at `LMR_FRAC_DIV` 1024 (SF11's table, SF18's size) × the material scale − the history fraction, clamped so the
  child keeps a ply, rounded once. The cap then guards only the horizon (the graded amount is < 2 plies there); deeper, a late
  move loses ~3 plies at 8 remaining and ~4 at 12. Light endgames keep their table. Counter `[sv2_lmr_frac]` (with
  `ENABLE_LMR_COUNTERS`, `Debug true`) counts the moves it reduced past today's.
- Games (owner's go needed): S2d `LMR_FRAC=2` (ROUND 0 keeps the horizon byte-equal) vs gen 7.10 at 10+0.1, 2,000 g, AND at
  40+0.4, 1,000 g (owner 11-30: "plan a longer time control read"). Q1 (gen 7.9's flat cap vs gen 7.8 at 40+0.4) is optional.

## 3c. Tuning search parameters (owner 11-30: "a similar such tuning mechanism [to Texel]"; "we had a D7 tuning methodology")

- **Stage 3 proposal, a label fit:** log, at nodes where a reduction applies, the move's features (remaining depth, move
  number, history, check, capture, TT move, improving, the giants' candidate terms) and a label (searched unreduced on a
  random sample: did it raise alpha?); fit a logistic model; the reduction follows the fitted probability; games / replicated
  SPSA tune only 1-2 global scalars; the ship rule decides. Needs a v2 logger (SW4: not ported) and a fit script.
- **The d7 regret ruler as a screen, not the tuner:** usable for search only (1) at EQUAL NODES (fixed depth always favours
  less pruning), at several budgets (memory `node-limit-equal-work-is-step-shaped-use-multiple-budgets`); (2) deep enough to
  reach the change (d7 is blind to anything acting at depth ≥ 6; S2d acts at ~8 remaining); (3) with warm history (positions
  in game order, tables kept within a game) for history-based changes; (4) read as win% of changed moves against a measured
  null, cross-set, bar ~2-2.5 pp. Its record: one correct dose-response (08-25), one inversion on six near-equal eval arms
  (11-07, #176). So: a veto and a coarse screen for structural changes; games decide; constants by replicated SPSA.

## 4. Proposed first arm, S2a (one knob, default 0 = today, byte-identical) — superseded by §3b

`LMR_FRAC 1`:
- `r` (1/1024 ply) = base + history, one rounding, then the existing pin rule, `clamp(target, 2, depth_limit)` and
  `LMR_RED_CAP 2` exactly as today.
- Base: `reductions[rem] × reductions[max(i − 2, 1)] × LMR_FRAC_SCALE / 1024`, times `2.0 / phase_scale`, clamped to
  `(rem − 2) × 1024`. Light endgames and the pin rule unchanged.
- History: `−statScore × 1024 / 683` (today's slope, ungrounded), clamped to ±2048; the reduce-more extra `min(rem / 2, 2)`
  as 1024ths when the history term is negative. Same tables, same weights.
- **`LMR_FRAC_SCALE` calibrated at fixed depth** so the mean plies removed per reduced scout on WAC d10 equals gen 7.10's
  (the `ENABLE_LMR_COUNTERS` histogram, `Debug true`). That holds the amount; only the shape moves.
- Nothing from SF's term list enters yet (audit §5: cut / all node and the rest come last).

## 5. Later arms (registered now, run only after S2a reads)

- S2b: S2a without the cap (SF18's own floor, a child keeps at least 1 ply). Tests whether a graded base can carry the guard
  B gave the cap.
- S2c: S2a at SF's scale (`LMR_FRAC_SCALE` = 1024, the D1 table): the amount question, with the fine arithmetic.
- Then the ±1 re-search's bits on the winner (item 48, trigger 2), and the SF term list one family at a time.

## 6. Reads, in order (nothing timed until the owner says go)

1. Build (after #311 ends; a non-production binary). Gates: `LMR_FRAC 0` == gen 7.10 (254 / 29,326,268, game12 9/12
   2,255,909), v1, mirror not needed (search only).
2. Calibration: WAC d10 histograms for gen 7.10 and S2a at 3-4 `LMR_FRAC_SCALE` values; pick the one matching the mean.
3. S2a at that scale: WAC solves and nodes, game12, the quiet-threat set (d12 / 14 / 16).
4. Games: S2a vs gen 7.10, 2,000 g UHO 10+0.1, the form rule; predictions registered with the queue.

## 7. Risks and what would falsify the plan

- The mean is the wrong thing to hold (the shape moves reductions from deep to shallow nodes, and node cost follows the
  shallow ones). Check: total nodes at the matched scale; if they move by more than ±5%, hold nodes instead.
- History's slope was tuned with rounding; without it, the same slope reduces slightly more on average. Visible in step 2.
- 89% of reduced scouts sit at child remaining depth ≤ 1 (item 29), where 1/1024 sums can only choose 0, 1 or 2 plies;
  the form may matter mostly at deeper nodes, which are few. Expect a small effect; a 2,000-game read may be neutral.
