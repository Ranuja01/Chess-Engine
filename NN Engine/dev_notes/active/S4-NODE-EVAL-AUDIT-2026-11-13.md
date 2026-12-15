# S4 audit: our node-entry static eval and its consumers (2026-11-13)

Created 2026-11-13 for search v2 stage S4 (`SEARCH-V2-PLAN-2026-11-10.md` §3). A read of source only: nothing was
compiled or run, so every claim about behaviour is from the code as written. Statements marked INFERRED were not
traced to the end. The reference engines' side is in `dev_notes/reference/node-eval-giants-2026-11-13.md` ("giants
doc" below). How any option here is to be judged: `dev_notes/current/JUDGING-SEARCH-IDEAS.md`.

Scope: the interior that runs at the shipped default, `sv2::negamax` / `sv2::score_move` / `sv2::qsearch` in
`search_v2.cpp` (`SEARCH_ARM 1`, set by the shipped preset, `search_engine.cpp:2761`). The older maximizer / minimizer
pair in `search_engine.cpp` has the same sites (S1 was a one-for-one port) and is not described separately.
Line numbers are as read on 2026-11-13; the symbol beside each is the stable reference.

---

## 1. What the interior computes at node entry today

### 1.1 The node-entry eval (`rfp_eval`, `rfp_raw_eval`)

`sv2::negamax`, `search_v2.cpp:399-423`.

- **Computed only when a consumer wants it** (`rfp_want_eval`, :403-406): not in check, and either reverse futility is
  about to be tested (`ENABLE_RFP`, a null window `beta - alpha == 1`, remaining depth in
  `[RFP_MIN_DEPTH, RFP_MAX_DEPTH]`) or `ENABLE_NULL_EVAL_GATE` is on.
- Runtime values: `ENABLE_RFP true` (`search_engine.h:2863`), `RFP_MIN_DEPTH 1`, `RFP_MAX_DEPTH 6` (:2880-2881; no
  preset changes them), `ENABLE_NULL_EVAL_GATE false` (:2892; no preset changes it).
- **So at the shipped default a node has a static eval of its own only if it is a non-PV node, not in check, with
  remaining depth 1 to 6.** PV nodes, nodes with remaining depth 7 or more, and nodes in check have none.
- The value: `eval_by_mode(RFP_EVAL_MODE = 0, ..)` = `get_board_evaluation`, the full eval through the eval cache
  (`search_engine.cpp:1772-1789`), in the **root frame** (root side positive); `s * rfp_eval` is the side-to-move
  value. The corrections (`ENABLE_CORR_HIST`, `CORR2`, both off) are read first and added (:413-420).
- **Where it is kept: a local variable.** Not in a per-ply stack; not in the TT (`TTEntry` has no eval field,
  `cache_management.h:113-121`; `store_node_tt` takes none, `search_v2.cpp:857`). A child cannot read its parent's
  eval. The eval cache is the only place a second request for the same position finds it.
- No TT-value-as-better-eval step.

### 1.2 Consumers of the node-entry eval

| consumer | condition and formula | on at ship? | where |
|---|---|---|---|
| reverse futility | null window, bounds not mate, remaining depth 1-6: `s * rfp_eval - RFP_MARGIN * rd >= beta` → return `s * rfp_eval` (the raw eval; `RFP_RETURN_BLEND 0`) | yes; `RFP_MARGIN` **600** from the preset (`search_engine.cpp:2732`; header 1500, gens before 6.4 1000) | `search_v2.cpp:425-433` |
| null-move eval gate | `!ENABLE_NULL_EVAL_GATE \|\| s * rfp_eval >= beta` | **no** | :438 |
| null-move reduction by eval | `extra_R = min((s * rfp_eval - beta) / NULLMOVE_R_DIV, NULLMOVE_R_CAP)` | **no** (`ENABLE_NULLMOVE_EVAL_R false`, `search_engine.h:3042`) | :451-456 |
| OTV reference | computes the eval itself if absent | no (`ENABLE_OTV false`) | :568-571, :734-735 |
| correction update at node exit | reuses `rfp_raw_eval`, else evaluates again | no (corrections off) | :832-855 |

At the shipped default the node-entry eval has **one** consumer: reverse futility.

### 1.3 The other static-eval sites (not the node-entry eval)

| site | what is evaluated | formula | where |
|---|---|---|---|
| futility of a child | the **child** position, after the move is made | late, LMR-eligible move, `(RootSide \|\| cur_depth > 1) && rd <= 4 && rd > 1 && depth_limit >= 5`, no relevant pin: `early_score + FUTILITY_MARGINS_EFF[rd - 1] < alpha` → the move returns `early_score`. Margins `{200, 450, 650, 950}` × `FUTILITY_MARGIN_SCALE 100` (`search_engine.h:34`, :234), so 450 / 650 / 950 at rd 2 / 3 / 4; index 0 (200) is never read here because `rd > 1` | `sv2::score_move`, `search_v2.cpp:1037-1058` |
| qsearch stand-pat | the q-node | fail-hard: `static_eval >= beta` → return `static_eval`; raises alpha; node-level delta only when `ENABLE_QDELTA_PERMOVE` is off (it is on, `search_engine.h:2858`); per-capture `static_eval + pm_margin + victim <= alpha` | `sv2::qsearch`, :1262-1306 |
| horizon | the leaf when qsearch is off or at the q-depth cap | plain eval | :380, :1207-1212 |
| `g_evalStack` (improving) | the node, **cheap surrogate** | §2 | :394-397 |

### 1.4 The null move today (no eval involved)

`search_v2.cpp:435-496`. Conditions: `ENABLE_NULLMOVE`, `cur_depth >= NULLMOVE_CURDEPTH_MAXI (4)` for the root side's
nodes or `NULLMOVE_CURDEPTH_MINI (3)` for the other side's (`search_engine.h:3188-3189`), `depth_limit >= 5`, the
last move not a capture and not a null move, not in check, `isUnsafeForNullMovePruning` false. The reduction comes
from the **iteration** depth (`depth_reduction(depth_limit) - NULLMOVE_EXTRA (2)`, one more at `depth_limit >= 10`),
not from the eval or the remaining depth. The null move is tried whether the static eval is above beta or far below.

### 1.5 Late-move pruning and LMR today

- LMP: `rd in [1, LMP_MAX_DEPTH (5)] && i >= LMP_BASE (1) + LMP_SCALE (1) * rd * rd`, history exemption
  (`search_v2.cpp:987-999`, `search_engine.h:1374-1377`). No eval, no improving.
- LMR: `reduced_search_depth(depth_limit, cur_depth, pin, i, state)` plus the history delta; the improving step only
  under `ENABLE_IMPROVING` (:1060-1079).
- No razoring in the interior (the word does not occur in `search_v2.cpp`; root razoring is the root's,
  `ROOT_SEARCH_MODEL.md`). ProbCut and singular exist, both off (`search_engine.h:2899`, :2909).

---

## 2. Improving: exists, off

- Knobs: `ENABLE_IMPROVING false`, `IMPROVING_EVAL_WINDOW 6`, `IMPROVING_CHEAP true`, `IMPROVING_REDUCTION 1`,
  `IMPROVING_DELTA_MARGIN 0` (`search_engine.h:1354-1366`); env read `search_engine.cpp:3196`; no preset sets them.
- Signal: `g_evalStack[cur_depth]`, filled at node entry only under the flag, only within 6 plies of the leaf, and
  `NO_STATIC_EVAL` in check (`search_v2.cpp:394-397`). With `IMPROVING_CHEAP` the value is `cheap_eval` (material +
  PST), not the eval the node's pruning uses (`static_eval_for_improving`, `search_engine.cpp:1727-1767`).
- Definition (`search_v2.cpp:1070-1079`): root-frame values, so
  `RootSide ? ev[d] > ev[d-2] - MARGIN : ev[d] < ev[d-2] + MARGIN`; **default true** when either value is missing
  (in check, outside the window, `cur_depth < 2`). SF19's default in the same cases is false; SF11's is true.
- **One consumer**: not improving → `reduced_depth -= IMPROVING_REDUCTION` in LMR. Reverse futility, LMP, the null
  move and ProbCut do not read it.
- Record (memory `improving-heuristic-shelved`): shelved 06-11 on a sign bug; fixed and re-tested 06-13
  (+0.095 ply, −15 ± 26 Elo over 577 games); cheap-eval revival 06-21, tuned to `REDUCTION 2 / DELTA_MARGIN 150`
  (+125 STS), then **−7 ± 20 over 1,658 games** (06-22). All of it v1 era (`EVAL_ARM=0`), LMR-only, before the
  diagnostic-contamination fix of 08-14 for the STS numbers. Owner 10-30: a good option for the search arc once a
  node-entry eval is affordable. By the rule in `JUDGING-SEARCH-IDEAS.md` this is an unresolved null on a different
  engine, not a refutation of improving as the references use it (five consumers, on the real eval).
- ⚠️ Under v2 the cheap path is v1's `cheap_eval` (memory `the-fifteen-nulls-headline-mixed-three-classes`): the
  trend would be read on v1's material and PST values while the node prunes on v2's eval.

---

## 3. Correction history: state

Two implementations, both off, both kept.

| | `ENABLE_CORR_HIST` (phase 1, v1 era) | `CORR2` (consensus form, 10-27) |
|---|---|---|
| tables | `pawnCorrHist[maxbit][pawn key]`, an integer EMA of `best - raw eval`, `CORR_SHIFT 6`, `CORR_MAX 2000`, applied `× 192 / 256` (`search_engine.cpp:500-519`, `search_engine.h:3005-3008`) | three `int16` tables `[real side to move][16384]`: pawn key, white non-pawn key, black non-pawn key; limit 1024 (`search_engine.cpp:521-591`) |
| read | added to `rfp_eval`; with `ENABLE_CORRHIST_QSEARCH` also stand-pat and horizon | `(CORR2_WP 350 × pawn + CORR2_WN 400 × (white + black)) / 1024` millipawns, to `rfp_eval`, and with `CORR2_QS 1` to stand-pat and horizon (`search_engine.h:3010-3022`) |
| update | at node exit | at node exit: residual against the **corrected** eval, `bonus = clamp(resid × max(1, rd) / CORR2_BDIV 38, ±256)`, gravity; a bound guard refuses a fail high that does not exceed the eval and a fail low that is not below it (`corr2_update`, :574-591) |

**Why parked** (`dev_notes/current/EVAL-V2-PARKED-REGISTER.md`, search-phase table, row "Corrhist"; OPTIMIZATION_LOG
10-27 and 11-10):
- 10+0.1 against gen 6.2: full weights −8.7 ± 18.4, half −2.4 ± 19.6, quarter +7.6 ± 20.0, re-run +3.5 ± 19.2;
  pooled ≈ +5.5 ± 14 over 2,000 games.
- Re-sweep on gen 7.1 (#189): quarter weights −0.0 ± 13.5 (2,000 g, nps −2.9%); with `RFP_MARGIN 500` +6.9 ± 14.5
  (1,750 g, nps −2.2%). SF18 at equal nodes +3.8 / +1.5 pp, Mediocre +3.5 / +4.5 pp. Not harmful anywhere, +2σ nowhere.
- The register's own diagnosis: "It has only two consumers here (reverse futility, the qsearch stand-pat)".
- Earlier v1 record: the 08-24 offline gate found the residual predictable but equally by every key (memory
  `corrhist-signal-is-position-local-not-structural`); the 07-30 qsearch extension was live and harmful with the
  q-cache masking it (memory `corrhist-qsearch-harmful-and-qcache-masks-eval`). Both at `EVAL_ARM=0`.

**Trigger** (same row): search v2, once its node-entry static eval feeds the standard consumers (null-move gate,
improving, futility, LMR, ProbCut): test `CORR2` on vs off behind its switch on that search, from the quarter weights
with a weight sweep, and with that search's margins tuned with it on. Also in the final retune. S4 is that trigger.

**Lazy eval is ready for it**: every lazy site reads the correction first and shifts its bound by it
(`search_v2.cpp:413-416`, :1265-1268; LAZY-EVAL.md W4, fixed 11-09).

### 3.1 What differs from SF19's correction history (giants doc §1.4)

| # | ours (`CORR2`) | SF19 | consequence |
|---|---|---|---|
| C1 | **The update is reached only by nodes that did not cut.** The beta cutoff returns from inside the move loop (`search_v2.cpp:757-803`); the correction update sits after the loop (:827-856). | Updated at the end of every node, fail highs included (`search.cpp:1629-1638`); a fail high with a quiet best move is the "eval too low" teacher. | In side-to-move terms our tables are taught "eval too high" by every fail-low node, and "eval too low" only by the few nodes that finish inside the window. INFERRED consequence, not measured: the learned correction leans negative for the side to move, which would act like a slightly wider reverse-futility and stand-pat margin on both sides, and would fit the result that the smallest weights tested best. The bound guard in `corr2_update` is written for both directions, so the asymmetry is in where the call sits, not in the rule. |
| C2 | At a fail-low node `best_move` is the highest-scoring move (fail-soft), and the update is skipped when that move is a capture (:827-829). | No best move at a fail low, so every fail low not in check updates. | Fewer "eval too high" lessons than SF19 takes, from an arbitrary subset. Small. |
| C3 | Three tables, 16,384 slots each, per thread. | Five sources (pawn, minor, non-pawn ×2, continuation ×2), 65,536-class shared array. | No continuation term: SF19's only move-keyed (not position-keyed) source is absent. The 08-24 finding (every position key predicts the same) says the missing *kind* is the more interesting one. |
| C4 | Weights 350 / 400 / 400 mp at saturation (≈ 1.15 pawns max), fail high and fail low weigh the same. | ≈ 541 units max of which pawn ≈ 120; fail lows weigh 18 against 12. | Scale differs; weights were swept only by a common factor (full / half / quarter). |
| C5 | Two consumers of the value, none of its size. | The value in every consumer of `ss->staticEval`; its size in reverse futility, LMR and singular. | The register's diagnosis. |
| C6 | The correction is not stored anywhere stale: read fresh at each site. ✅ The q-cache masking of 07-30 is avoided for `rfp_eval`; the stand-pat value returned on a cutoff is the corrected one (:1272-1277) and is cached by the q-cache when that is on (INFERRED from the 07-30 record; the q-cache store was not re-read). | TT stores the raw eval. | Re-check before a `CORR2_QS` verdict. |

C1 is a defect against the stated design (`search_engine.h:3014-3016`: "a fail-high only teaches 'eval too low'" can
almost never happen). It is cheap to count before anything else: a sign histogram of the bonus beside the existing
`CORR2CNT` line (`search_engine.cpp:4856-4857`).

---

## 4. Lazy eval: sites and gates

Full description: `dev_notes/current/LAZY-EVAL.md` §1-5. On at ship: `LAZY_V2 7`, `LAZY_V2_KEEP 1`, `LAZY_V2_GATE 3`
(`search_engine.cpp:2746`); header defaults 0 (`search_engine.h:3473-3523`).

| bit | site | request | where |
|---|---|---|---|
| 1 | qsearch stand-pat | `lazy_request(root_side, s * beta - corrections, LAZY_SITE_QS)`; not at PV windows (`LAZY_V2_GUARDS & 2`) | `search_v2.cpp:1262-1274` |
| 2 | reverse futility's node-entry eval | `lazy_request(RootSide, s * (beta + RFP_MARGIN * rd) - corrections, LAZY_SITE_RFP)`; armed exactly where reverse futility is tested | :409-422 |
| 4 | futility of a child | `lazy_request(!RootSide, s * (alpha - fut_margin - 1), LAZY_SITE_FUT)`; not at PV windows | :1039-1046 |

Checked by reading: the direction and bound of all three requests agree with the test each site then makes, for both
values of `RootSide`. `g_lazy_nocut` (a lazy return the site did not cut with) is counted at the two sites that can
tell (:421, :1273).

Properties S4 must keep in view:
- **A lazy value is a bound, never a value.** It is not cached, and the node that received it cuts at once. So a lazy
  return can never be the eval a stack slot keeps for the node's children: a node that goes on to search always holds
  a full eval (when it holds one at all).
- **The estimate needs the parent's positional part** (`g_lazy_ply`, recorded by every full eval on the path,
  `search_engine.cpp:1535-1572`). A parent that computed no eval (PV node, remaining depth ≥ 7, in check) leaves no
  record unless something else evaluated it, and its children fall to the cheap path with the wider margin
  (`LAZY_V2_M_CHEAP 3000` against `LAZY_V2_M 1500`). Parent known at depth 10: 82.5% of asks (LAZY-EVAL.md §2).
- `LAZY_V2_KEEP` saves and restores the node's record around the null search, which evaluates in the same history
  slot (`search_v2.cpp:440-441`, :488-489).
- Watch item W1 (the equal-node accuracy cost, level at +0.13 ± 2.49 pp on 11-10) is tied to today's fire rates.

---

## 5. Asymmetric or missing against SF19

Numbered for reference; "A" = architecture, "M" = missing consumer or shape.

| # | ours | SF19 (giants doc §1) |
|---|---|---|
| A1 | The node's eval exists only at non-PV nodes, not in check, remaining depth 1-6. | At every node out of check. |
| A2 | A local variable; children cannot read it. The eval cache is the only store. | `ss->staticEval`; raw value in the TT. |
| A3 | No TT value as a better eval. | `eval` = TT value when its bound allows. |
| A4 | **Futility of a move is decided on the child's eval, after the move is made** (make, child state, eval, unmake). | On the parent's eval, before the move. No make, no eval. |
| A5 | The null move is not gated on the eval. Its gates are ply from the root (≥ 3 / 4), iteration depth ≥ 5, "last move not a capture". Its reduction follows the iteration depth. | Gate `staticEval >= beta - 13 d - 47 improving + 365` at expected cut nodes; `R = 7 + d / 3 + (staticEval - beta) / 256`. |
| A6 | The two sides' null-move ply gates differ (`MAXI 4`, `MINI 3`); futility of a child is off at ply 1 for the non-root side (`RootSide \|\| cur_depth > 1`). Inherited from the min / max split. | One rule for both sides. |
| M1 | Reverse futility: linear 600 mp per ply, remaining depth ≤ 6, no improving, no opponent-worsening, no TT-move condition, returns the raw eval. | Depth < 19, margin per ply 25-85 units, minus 2.7 plies' worth when improving, only without a quiet TT move, returns a blend toward beta. |
| M2 | LMP without improving. | Threshold halved when not improving. |
| M3 | LMR: improving optional, off, on a surrogate eval; no `alpha - eval` term. | Base reduction × 1.38 when not improving; `r += 3 * clamp(alpha - eval, -64, 96)`. |
| M4 | No interior razoring. | `eval < alpha - 482 d²` → qsearch. |
| M5 | No hindsight depth step; no quiet-history lesson from the eval change. | Both, from `(ss-1)->staticEval`. |
| M6 | No \|correction\| signal. | Reverse futility, LMR, singular. |
| M7 | Stand-pat is fail-hard on the raw value; no TT value as stand-pat. | Blend toward beta; TT value when allowed. |
| M8 | Correction learning at non-cut nodes only (§3.1 C1). | Every node. |

Ours with no counterpart there, to keep (owner's rule): the child-eval futility (it sees what the move does, which a
parent-eval margin can only bound), lazy eval's three sites and its parent-positional estimate, the passer and pin
exemptions on pruning, the capture-chain signals.

---

## 6. Dependencies (never rip a part out alone)

### 6.1 What was tuned around today's design

| value | tuned when, against what | what it silently assumes |
|---|---|---|
| `RFP_MARGIN` 600 | gen 6.4 (10-28/29), jointly with threats in the eval: 600 alone −27.5, with threats mg 50 +73.0 (#115); plateau check 800 / 400 (#116). `search_engine.cpp:2688-2691` | The raw eval; no improving (so 600 is an average over improving and non-improving nodes); remaining depth ≤ 6; returns the raw eval; the null move behind it ungated; lazy eval not yet present (lazy's reverse-futility site was added later and fires at `beta + 600 rd + 1500`). |
| `RFP_MAX_DEPTH` 6, `RFP_MIN_DEPTH` 1 | v1 era | It is also what limits where a node eval exists (A1). Widening the range and "eval at every node" are the same change at non-PV nodes. |
| `FUTILITY_MARGINS` 450 / 650 / 950 | v1 era, child-eval form | Margins for an eval taken **after** the move: they need not cover the move's own gain. A parent-eval futility needs a larger, differently shaped margin (it must cover what a quiet move can add). Not transferable. |
| `NULLMOVE_CURDEPTH_MAXI 4` / `MINI 3`, `depth_limit >= 5`, `NULLMOVE_EXTRA 2`, "not after a capture" | v1 era; the per-side split is the min / max legacy | They stand in for an eval gate: they limit how often a hopeless null move is tried. With an eval gate they may become redundant or over-restrictive (a null move at plies 1-2 is what SF does). `ROOT_SEARCH_MODEL.md` and S3's `PLY1_NODE_PRUNE` already touch ply 1. |
| `LMP_BASE 1`, `LMP_SCALE 1`, `LMP_MAX_DEPTH 5` | 07-02, with capture-gains conditions | One threshold for improving and non-improving nodes; `1 + rd²` is already far tighter than SF19's non-improving `(3 + d²) / 2` at small depth only by the base. |
| `LAZY_V2_M 1500`, `M_CHEAP 3000`, the gate and guards | 11-07 to 11-09, on today's ask mix and "parent known" rate | §4. Any change to which nodes hold a full eval changes the parent-known rate and so the fire and miss rates. |
| `CORR2_WP / WN` quarter weights | 10-27, 11-10, with two consumers and one-sided learning | §3.1. |
| the eval itself (gen 7 tables) | fitted at d10 play depth with today's pruning | memory `retune-depth-follows-play-depth`. |

### 6.2 What a stack-stored eval with improving changes, consumer by consumer

"Stack eval" below = a full static eval at every node out of check, kept per ply, with nothing else changed.

| consumer | with the stack eval alone | with improving wired in | retune with |
|---|---|---|---|
| reverse futility | unchanged where it fires today; available at remaining depth > 6 if the range is widened | a per-node margin instead of an average; the SF shape removes margin at improving nodes, which **tightens** an already tight 600 | `RFP_MARGIN`, `RFP_MAX_DEPTH`, the return blend; `CORR2` weights if on |
| null move | the eval gate becomes free (today it would cost an eval at every node that lacks one) | gate slope by improving | the ply gates, `NULLMOVE_EXTRA`, the reduction's shape; ply-1 pruning from S3 |
| futility of a child | the child's eval, once computed here, is the child's own node-entry eval if the child is searched (today that second read is an eval-cache hit); the parent's eval is available as a first, cheaper test | - | `FUTILITY_MARGINS`; a parent-form margin is a new parameter family |
| LMP | - | threshold by improving | `LMP_BASE / SCALE` |
| LMR | - | today's `ENABLE_IMPROVING` step, on the real eval instead of the surrogate | `IMPROVING_REDUCTION / DELTA_MARGIN`; the history delta |
| lazy eval | more parents with a positional record → more asks on the narrow margin → more fires; the reverse-futility site keeps its place; at nodes where no bound is being tested the eval must be full | - | `LAZY_V2_M`, `M_CHEAP`; W1 re-run (already S4's gate) |
| correction history | one read per node instead of one per site; every consumer inherits it | the correction largely cancels in an eval difference two plies apart when the keys do not change (memory `corrhist-qsearch-harmful-and-qcache-masks-eval`, unverified argument) | weights, with the margins |
| node count / bench | `get_board_evaluation` takes the node counter (`num_iterations`) and, per memory `improving-heuristic-shelved`, increments it; extra evals would then move the bench node count without changing a move. Not re-verified here. | | the fingerprint register |
| time | the cost side. Two things reduce it: children of late moves at remaining depth 2-4 are already evaluated by the futility site, and most interior nodes with remaining depth ≤ 6 already evaluate. The new evals are at PV nodes and at remaining depth ≥ 7, which are a small share of nodes (INFERRED from the tree's shape; count it, option 0). | | - |

### 6.3 Groups that move together

1. **Reverse-futility group**: `RFP_MARGIN`, `RFP_MAX_DEPTH`, improving in the margin, the return blend, `CORR2`
   weights, lazy's reverse-futility scale (`LAZY_V2_S_RFP`). The 11-10 re-sweep already showed `CORR2` and
   `RFP_MARGIN` interact (500 with the correction read better than 600 with it).
2. **Null-move group**: the eval gate, the ply gates (3 / 4), `depth_limit >= 5`, the reduction, the capture
   condition, and S3's ply-1 null move.
3. **Move-pruning group**: LMP's threshold, futility's form and margins, history and SEE pruning (S5), all sharing the
   "late quiet move at small remaining depth" population. Memory `search-changes-are-antagonistic-not-additive`
   applies: 2×2 before bundling.
4. **Lazy group**: any change in which nodes are fully evaluated; W1.
5. **Eval scale**: every margin is in absolute millipawns of today's eval; the after-search retune changes them all.

---

## 7. Options for S4, smallest and reversible first

Each is a knob beside today's design, default off and byte-identical, and nothing is removed. Names are proposals.
"Screen" means a fixed-depth or counter read under the Cython path; verdicts are games (`JUDGING-SEARCH-IDEAS.md`).

### Option 0. Counters first (no behaviour change)

One diagnostic build or guarded counters, read on the bench set and on game-like positions:

| counter | answers |
|---|---|
| interior nodes by (PV / non-PV) × remaining depth × in check, and how many hold an eval today; eval-cache hit rate of the node-entry eval | the true cost of A1 (how many new full evals "eval at every node" adds) |
| null moves tried, split by `s * eval >= beta` or not, and the fail-high rate of each class (needs the eval at those nodes: count under option 1) | what an eval gate would save and what it would lose |
| reverse-futility tests and fires split by would-be improving (real eval, two plies back) | whether improving separates safe cuts from unsafe ones before any margin is touched; pair with the prune-verification log (`ENABLE_PRUNE_LOG`) for the error rate per class |
| child-futility prunes: how many would a parent-eval test at margin X have predicted before the make | the size of option 5 |
| `CORR2` bonus sign histogram and the share of updates by node type | C1, directly |

Depends on: nothing. Cheap first test: it is the test.

### Option 1. The stack eval, no consumer changed (`NODE_EVAL_STACK`)

Compute the full eval at every node out of check, store it per ply (the `Stack` struct of the plan's §2, or
`g_evalStack` under a new mode beside `IMPROVING_CHEAP`), feed reverse futility from it. Nothing else reads it yet.

- Expected: the same moves at fixed depth with lazy eval off (the eval is a pure function of the position); with lazy
  on, the parent-known rate rises, so not identical. The bench node count may move through the node counter (§6.2).
- Screen: moves identical on the bench with `LAZY_V2=0`; time to depth and nps against today; the lazy fire / miss
  counters with it on.
- Depends on: option 0's first counter (if the added evals are a few percent, proceed; if not, see the two cheaper
  variants: store only what is computed anyway and treat a missing parent as "unknown", or fill the gaps with the
  eval's cheap part plus the parent's positional part, which the lazy machinery already produces).
- In-check rule to choose and record: SF19 copies the eval of two plies back (improving false); SF11 leaves it empty
  and defaults true; ours today defaults true.

### Option 2. Improving on the real eval, one consumer per bit (`IMPROVING_SRC`, `IMPROVING_USE`)

`IMPROVING_SRC`: 0 = today's cheap surrogate, 1 = the stack eval. `IMPROVING_USE` bits: 1 = LMR (today's step),
2 = reverse-futility margin, 4 = LMP threshold, 8 = null-move gate slope (needs option 3). Opponent-worsening as a
later bit.

- Screen: option 0's split tells which consumer has a signal to use. Then fixed-depth: nodes to depth and move
  agreement with the base per bit.
- Depends on: option 1. Each bit needs its group's margin re-swept (§6.3): bit 2 with `RFP_MARGIN` (start by keeping
  600 for non-improving nodes and widening, not narrowing, the other class, so the first test cannot be a pure
  loosening), bit 4 with `LMP_BASE`.
- The v1 null (−7 ± 20, LMR only, surrogate eval) is bit 1 on source 0; it stays registered as it is.

### Option 3. The null-move eval gate with a margin (`ENABLE_NULL_EVAL_GATE` + `NULL_GATE_BASE`, `NULL_GATE_SLOPE`)

Today's knob is `eval >= beta` flat. Add the references' shape, `eval >= beta + BASE - SLOPE * rd`, default
reproducing today's flat form; keep the ply gates as they are.

- Earlier read of the flat gate: `node_ab` +11.3 ± 40 (memory `statscore-lmr-shipped`), v1 era, unresolved.
- Screen: option 0's null-move split gives the saved searches and the lost cutoffs before any game.
- Depends on: option 1 (otherwise the gate adds an eval at every node without one). Then, as a 2×2 with the gate, the
  ply gates relaxed (`NULLMOVE_CURDEPTH_*`), since they were standing in for it.

### Option 4. Correction history on the stack eval (`CORR2` as it is, plus `CORR2_LEARN_CUT`)

- `CORR2_LEARN_CUT` (default 0): also call the update at the beta cutoff, quiet cutoff move only (C1). This is a
  correctness item against the knob's own description; it can be tested on today's search before S4, by counters
  (sign balance, mean |correction|) and then the same games as #189.
- With option 1, apply the correction once where the stack eval is set, so every consumer added later inherits it
  (the register's trigger). Keep the q-cache question (C6) in the test plan.
- Later, each behind its own knob: a continuation table (C3); |correction| as an uncertainty signal in reverse
  futility and LMR (S5's list); a material-band salt on the pawn key (`CORR2_BAND`, Triumviratus's CorrPhase, giants
  doc §4.1). The band salt has a specific reason here: the remaining eval gap is endgame-structural (memory
  `the-remaining-eval-gap-is-endgame-structural`), and CorrPhase's measured gain came from positions of 9 pieces or
  fewer. Its risk is the one Triumviratus hit: finer keys starve slots, and our tables are 16,384 slots.
- Depends on: C1's counter first. Weights re-swept with the reverse-futility group.

### Option 5. A parent-eval futility test before the make (`FUTILITY_PARENT`)

Before `make_move`, for the same move population as today's child futility: `parent eval + margin(rd) <= alpha` →
skip, with its own margin table. Today's child-eval test stays behind it for the moves that pass.

- Why: A4. It removes a make, a state copy, an eval and an unmake per pruned move (S3 step 0 found 56-63% of the
  moves made are pruned straight away; `SV2_PRUNE_EARLY` already moved LMP before the make).
- Screen: option 0's fourth counter (how many of today's child-futility prunes a parent test predicts at each
  margin, and how many it would add that the child test does not make).
- Depends on: option 1 (the parent's eval at remaining depth 2-4 exists today only at non-PV nodes). Lazy eval's
  futility site sees fewer asks, so W1 again.

### Option 6. Reverse futility's remaining shape knobs

Already present: `RFP_RETURN_BLEND` (0), `RFP_MAX_DEPTH`. Possible beside them: a quadratic or capped margin, no cut
when the cached best move is quiet (needs S3's TT move). Only after options 1-2, as part of the reverse-futility
group's sweep.

### Option 7. Eval in the TT and the TT value as a better eval

A field in the TT entry for the raw eval, and `eval = tt value` when its bound allows. Larger: it changes the entry
layout (S2 / S3 territory) and the eval cache's role. Deferred until the staged move source settles the entry.

### Not in S4 (S5's list, noted so they are not lost)

Hindsight depth steps, the eval-change lesson for quiet history, opponent-worsening, the `alpha - eval` LMR term,
interior razoring, the stand-pat blend, continuous improvement (Reckless) in place of the flag.

### Order suggested by dependency only

0 → (4's `CORR2_LEARN_CUT` in parallel, it needs nothing) → 1 → 2 and 3 as separate arms, then their 2×2 → 4 on top →
5. Each arm complete and tuned in its group before any comparison between arms (`JUDGING-SEARCH-IDEAS.md`).

---

## 8. Defects and oddities seen

| # | what | where | weight |
|---|---|---|---|
| D1 | Correction history learns only at nodes that do not cut (§3.1 C1). Off at ship, so no effect on play today; it bears on every `CORR2` game result on record. | `search_v2.cpp:757-803` against :827-856; the older pair the same way (`search_engine.cpp:7575-7601` sits after its loop; INFERRED for its cutoff path, not re-read) | medium, for the corrhist verdicts |
| D2 | A fail-low node skips the correction update when its highest-scoring move is a capture (C2). | `search_v2.cpp:827-832` | small |
| D3 | `ENABLE_IMPROVING` with `IMPROVING_CHEAP` (the default pairing) reads v1's `cheap_eval` inside a v2 search. Off at ship. | `search_engine.cpp:1733-1739` | small; matters the day improving is re-tested |
| D4 | `FUTILITY_MARGINS[0]` (200) is unreachable from the interior's futility site (`rd > 1`). Not a bug; a dead table entry to know about before tuning it. | `search_v2.cpp:1037-1040` | note |
| D5 | Improving's default when a value is missing is true, and values are missing in check and beyond 6 plies from the leaf, so under the flag the step is silently off over most of a deep tree. | `search_v2.cpp:394-397`, :1073-1076 | note; bears on reading the v1 nulls |

No defect was found in the shipped path's node-entry eval, reverse futility, or the three lazy requests.

## 9. Not verified

- Nothing was run: no counter in §7 has a number yet, and every "INFERRED" above is a reading.
- Whether `get_board_evaluation` increments the node counter today (taken from memory `improving-heuristic-shelved`).
- The q-cache's store of a corrected stand-pat value under `CORR2_QS` (C6).
- The older maximizer / minimizer pair beyond the lines cited; `PLY1_NODE_PRUNE`'s ply-1 eval
  (`search_engine.cpp:6687-6706`) was seen in a listing only.
- OPTIMIZATION_LOG entries were taken from the parked register's summary, not re-read.

## 9b. Option 0 read (2026-12-02, gen 7.10 and S2d)

Probe: `-DSV2_NODE_EVAL_PROBE` (`sv2_probe.h` `Sv2NodeEvalProbe`; counting only, from values the search already computes;
the probe build benches the production fingerprints, 254 / 29,326,268 and `LMR_FRAC=2` 250 / 24,923,117). Script
`selfplay/_nep_probe.sh`; the counters print at the end of `bench`. Read on the bench set only (game positions not yet).
Numbers below are gen 7.10; S2d's are the same in shape.

- **Cost of an eval at every node (Q1):** every non-PV node out of check at remaining depth 1-6 already holds one (100%).
  Missing: non-PV at rd 7+ (26,512) and every PV node (80,531): **~107 k of ~6.8 M interior nodes, ≈ 1.6%** (and interior
  evals are a minority of all evals, qsearch's dominate). The full form of option 1 is cheap.
- **Null move by the node's eval:** eval ≥ beta: 657,185 tried, 490,539 cut (**74.6%**); eval < beta: 533,970 tried,
  **1,436 cut (0.27%)**; no eval: 44,732 tried, 4,523 cut (10.1%). S2d: < beta 445,894 tried, 811 cut (0.18%). 45% of
  null searches are made where they almost never cut.
- **Reverse futility by improving** (the same eval two plies back): improving 2,505,224 tested, 73.2% fired; not
  improving 1,186,583, 13.7%; unknown 1,956,769, 63.9%. A strong separation of FIRE rates; the error rate per class needs
  the prune-verification log (not built for v2).
- **Child futility against a parent-eval pre-test** (rd 2-4; parent eval known in 95.5% of tests; child prunes 86.9% of
  the moves it tests): the parent test at the child's margin + extra catches, of the child's prunes, +0: 98.2% (adds
  48,928 prunes the child test does not make, 2.4% of its predictions); **+500: 94.3% (adds 12,942, 0.68%); +1000: 90.0%
  (adds 3,229, 0.18%)**; +2000: 82.6% (adds 312). So ~90% of today's futility prunes could be decided before the move is
  made, with a 0.1-0.7% change in which moves are pruned: option 5 is mostly a speed item.
- **The existing flat gate (`ENABLE_NULL_EVAL_GATE=1`, which also turns on the eval at every out-of-check node), bench:**
  gen 7.10 249 / 28,100,948 (**−4.2% nodes, −5 solved**, bench time 31.6 vs 32.2 s); on S2d 246 / 23,300,830 (**−6.5%,
  −4 solved**, 25.0 vs 27.8 s). The 534 k dropped null searches were small (~2.3 nodes each). One quiet-box bench each:
  time is indicative only. WAC is a tactical veto, not a strength read (memory `wac-at-d10-does-not-discriminate-strength`);
  −4 / −5 is worth a look before games, not a verdict.

**Ready arms (games wait for the box: #315's tune runs to ~12-08):**
1. **N1, the flat null gate** (`ENABLE_NULL_EVAL_GATE=1`, exists). Registered before any run: self-play vs its base
   −10 … +15, centre +3 (node saving below the ~35% that reads in games, memory
   `node-savings-below-35-percent-are-elo-neutral-dont-scale-from-a-bundle`); depth per move +0 … +0.2. Then, as the audit's
   option 3 says, a 2×2 with the null-move ply gates relaxed (they stood in for an eval gate).
2. **F1, the parent-eval futility pre-test** (option 5): to build, knob `FUTILITY_PARENT` = the extra margin (0 = off),
   started at 1000; needs N1's eval-at-every-node or today's (95.5% known). Screen: identical-move rate and time to depth;
   registered as a speed item, games "not harmful".
3. Improving (option 2) waits for the prune-verification log on v2, so its consumers are chosen by error rate, not fire rate.

**2026-12-09: S4 started on gen 7.11** (owner: optimise; the block 2 tune waits until S4's parts ship). N1 is queue #319
(`selfplay/_queue_319.sh`, after #318), re-registered for gen 7.11 before any run there: bench −4 … −9% nodes; ladder WAC
−5 … +2 per budget, STS within ±30; A −10 … +15, centre +3; C and the judges only if A passes. A neutral N1 stays a finalist
for option 3's 2×2.

**2026-12-09: N1 on gen 7.11 — the gate barely fires; leg A not played.** Bench `251 / 23,688,344` vs `252 / 23,695,629`
(−0.03% nodes against the registered −4 … −9%: the registration was wrong). The null searches the gate stops are already cheap:
the child cuts at once through RFP or stand-pat, so skipping them saves almost nothing. Equal-work ladder, ng − ctl at 25k /
100k / 249k nodes: WAC 0 / +5 / +2, STS −25 / +28 / +27 (inside the registered bands; noise-sized). Queue #319 was stopped before
leg A's first chunk, to give the overnight slot to F1 and the rating test (#321); relaunching `_queue_319.sh` resumes at leg A.
N1 stays a candidate only as one half of option 3's 2×2 (with the null-move ply gates relaxed), where its gate could matter.

**2026-12-09: F1 built as `FUTILITY_PARENT`** (default 0, byte-identical; `sv2::futility_before_make`, sharing the child-side
tests with `lmp_before_make` through `child_reaches_late_path`). Population: a late quiet, non-promoting move that would reach
the child-eval futility test (LMR eligibility and guards, LMP not reached, history / SEE pruning off, rd 2-4, the pin rule on
the child's pieces); prunes when the node's eval + `FUTILITY_MARGINS_EFF[rd − 1]` + `FUTILITY_PARENT` < alpha, and counts that
sum as the move's futility value (`best_early_eval`, `SV2_FUT_BOUND`). Not on a lazy node-entry eval. Checked by
`-DSV2_PRUNE_VERIFY` (every pre-make prune is also made and scored; "unreached" must be 0). Queue #320 builds, verifies and
pins the bench in the first box gap (registered there); games wait for #319's verdict.

**2026-12-10: F1 verified (after a fix to the check itself).** #320's first run (12-09 23:58) read unreached 1 / 1 / 4 at
`FUTILITY_PARENT` 1000 / 1000 + the null gate / 1 and aborted. The defect was in the check: the "reached" flag was one global,
and a kept move is searched on, so the plies below overwrote it before the checking node read it (a pawns-only or mated subtree
writes false there). The flag is now one slot per node ply (`g_sv2_fut_reached[SV2_FUT_SLOTS]`, verify builds only). Rerun
(12-10 00:04): unreached **0 / 0 / 0** over 1,746,929 / 1,735,123 / 1,838,659 checks; kept 2,465 (0.14%) / 2,739 (0.16%) /
33,306 (1.81%), each exactly the first run's kept + its unreached, so every one of those cases was a kept move misread. Default
bench unchanged (252 / 23,695,629). Registered kept ≤ 1% at +1000: met.

**2026-12-10: F1 is SLOWER — registration missed in the wrong direction; games not launched; PARKED.** PGO `f1pgo` gates
passed (default 252 / 23,695,629; F1 253 / 23,520,282 = −0.7% counted nodes; v1 250 / 35,310,775). Pinned bench ×11 on core 5:
F1 / ctl time **1.096** (F1 slower in 11 of 11; registered 0.93 … 0.99); NPS 945k vs 1,047k; ctl / g711pgo 1.011 (layout only).
The node counter counts evals and the 1.75M pruned moves skip theirs, so the evaluated tree grew ≈ 7% (23.52M + 1.75M vs
23.70M). Equal-work ladder, f1 − ctl at 25k / 100k / 249k counted nodes: WAC 0 / +1 / +4, STS −46 / +64 / +59 (registered WAC
±2, STS ±15; equal counted nodes give F1 the skipped evals for free, so this flatters it). Suspected cause, untested: under
`SV2_FUT_BOUND` a fail-low node returns the largest pruned bound, and F1's (eval + margin + 1000) sits a pawn nearer alpha than
the child test's, so its fail-low results and TT upper bounds cut less. `FUTILITY_PARENT_BOUND=1` (new, default 0) counts eval
+ margin instead. Queue #323 (after #321) benches ctl / f1 / f1b / SV2_FUT_BOUND=0 pair, registered in the script. The F1
games queue `_queue_322.sh` is written but stays unlaunched until a form is faster. If the bound is the cause, the finding
reaches beyond F1: the fail-low bound values move tree size by several percent.

**2026-12-10: #323 — the counted value is about half of F1's cost; no form is faster; F1 PARKED.** Plain build
`chess_engine_uci_f1b` (default 252 / 23,695,629 and F1 253 / 23,520,282 as before, so the new knob is byte-identical when
off). Pinned bench ×11 on core 5, five arms rotating, medians:

| arm | knobs | counted nodes | time | ratio | faster in |
|---|---|---|---|---|---|
| ctl | — | 23,695,629 | 20,088 ms | | |
| f1 | `FUTILITY_PARENT=1000` | 23,520,282 (−0.7%) | 21,457 ms | **1.080** vs ctl (registered 1.06 … 1.13) | 0 / 11 |
| f1b | + `FUTILITY_PARENT_BOUND=1` | 22,854,514 (−3.6%) | 20,954 ms | **1.039** vs ctl (registered 0.93 … 1.00 if the bound were the cause) | 0 / 11 |
| ctl0 | `SV2_FUT_BOUND=0` | 24,267,126 (+2.4%) | 20,563 ms | 1.027 vs ctl | |
| f10 | `FUTILITY_PARENT=1000,SV2_FUT_BOUND=0` | 22,726,286 (−6.3% vs ctl0) | 20,806 ms | **1.021** vs ctl0 (registered 0.93 … 1.00 if the cause) | 4 / 11 |

- Neither the confirmation band nor the falsification rule (both ≥ 1.05) was met: the counted value is PART of the cause.
  Changing only the value F1 counts for its pruned move halves the slowdown (+8.0% → +3.9%); what remains is still slower in
  every round.
- f10 is not a clean "no bound" arm: with `SV2_FUT_BOUND=0` the pruned move's value still reaches `best_early_eval`, which an
  all-pruned node returns, and in f10 that value still carries the +1000. The clean arm (f1b with `SV2_FUT_BOUND=0`) was
  not run.
- The evaluated tree tracks the time: f1b counts 22.85M plus ≈ 1.75M skipped evals ≈ 24.6M against ctl's 23.7M (+3.8%).
  So F1 grows the tree even when it counts the lower value, by about what it saves.
- `SV2_FUT_BOUND` itself saves 2.6% time on this build (ctl0 / ctl), consistent with its gen 7.8 ship.
- Not identified (unread, untested): the shipped child test's bound for a lazily answered prune is `alpha − 1`
  (`LAZY_FAIL_HARD`), a fail-hard value, while F1's is fail-soft, so F1 also changes how far below alpha the fail-low
  results sit; and F1 takes requests away from lazy eval's futility site, whose records later requests may build on (option
  5's "W1 again"). A made-move and lazy-fire counter per arm would separate the two.
- **F1 is PARKED** (a speed item slower in all three forms). The code stays default-off and byte-identical, with the
  verify build. Re-test triggers: (a) the eval gets more expensive, so a skipped child eval saves more; (b) lazy eval's
  futility site or `LAZY_FAIL_HARD` changes; (c) a made-move / lazy-fire counter is built for another reason (then run
  ctl / f1 / f1b through it). `_queue_322.sh` (F1 games) stays unlaunched; its binary `f1pgo` lacks the bound knob.

**2026-12-10: option 3 — the null-move ply gates relaxed (#324): slower or level, and STS falls with budget; no games.**
Knob arms on `g711pgo`. Ply 1 is minimizer's own branch and never reaches search v2's null code, so the ply-1 null move is
`PLY1_NODE_PRUNE=1` (null-window calls only); `NULLMOVE_CURDEPTH_MINI=1` was checked and is byte-identical (dead), as read.

| arm | knobs | bench | nodes | pinned time / ctl (x7) | WAC − ctl at 25k / 100k / 249k | STS − ctl |
|---|---|---|---|---|---|---|
| p1 (information) | `PLY1_NODE_PRUNE=1` | 249 | +0.52% | — | — | — |
| p2 | `NULLMOVE_CURDEPTH_MAXI=2` | 248 | +2.99% | 1.070 (faster 1 / 7) | +6 / +1 / −1 | −22 / +35 / **−59** |
| p12 | p2 + `PLY1_NODE_PRUNE=1` | 246 | +0.71% | 1.039 (1 / 7) | +1 / −5 / −3 | −49 / −21 / **−102** |
| p12g | p12 + `ENABLE_NULL_EVAL_GATE=1` | 246 | −3.38% | 0.992 (4 / 7) | +3 / −4 / −4 | −16 / +19 / **−125** |

- Registered: nodes p2 −4 … +3% (met, at the edge), p12 −6 … +2% (met), p12g within ±1.5% of p12 (**missed: −4.1%**); time
  follows nodes ±2 pp (missed for p2, +4 pp, and p12, +3 pp); WAC −5 … +3 per budget (met except p2's +6 at 25k); STS ±30
  (**missed at 249k by all three**). ctl's ladder equals #319's exactly (deterministic).
- The 2×2's premise holds in one respect: the eval gate, which does nothing on gen 7.11 alone (−0.03%), cuts 4.1% of nodes
  once null moves reach plies 1-2. But no arm is faster than the incumbent by the games bar (≤ 0.97), and every arm loses
  STS at the largest budget, more as plies 1-2 are opened (−59 → −102 → −125). Earlier null moves near the root dismiss
  positional root moves the incumbent keeps (the owner's 11-13 concern about ply-1 cuts; ROOT_SEARCH_MODEL §6).
- **Verdict: the 3 / 4 ply gates stay** (they are not merely a stand-in for an eval gate on this search). Parked, not
  rejected: re-test when the root changes (a pre-search-free root, where H2's ply-1 cut node closed most of A4's deficit),
  or as improving's null-gate slope (option 2 bit 8) on the stack eval.

**2026-12-10: reverse futility's error rate by improving (#327, the v2 prune-verification log, `-DSV2_RFP_VERIFY`).** One cut
in `SV2_RV_STRIDE` is also searched with the cut skipped at that node (same window); wrong = that search came back below
beta. Improving = the node-entry eval against the same eval two plies back (plies 0-1 are not v2 nodes, so cur_depth 2-3 read
unknown). Build `chess_engine_uci_rfpv`: stride off benches 252 / 23,695,629 (production); stride 16 on the bench set, 22 s:

| class | cuts | share | checked | wrong | rd 1 | rd 2 | rd 3 | rd 4 | clearance < 250 / < 1000 / more |
|---|---|---|---|---|---|---|---|---|---|
| improving | 933,989 | 34% | 58,261 | **0.43%** | 0.50% | 0.37% | 0.17% | 0.11% | 1.53% / 1.16% / 0.26% |
| not improving | 22,441 | **0.8%** | 1,426 | **2.17%** | 2.50% | 0.6% (159) | 0 (73) | 3% (34) | 3.6% / 2.2% / 0.3% |
| unknown | 1,759,004 | **65%** | 110,027 | 0.20% | 0.27% | 0.15% | 0.07% | 0.14% | 1.30% / 0.85% / 0.12% |

- Registered: overall 0.5 … 4% (**missed low: 0.30%**); falls with clearance (met); rises with remaining depth (**missed: it
  falls**, the margin grows 570 per ply); not-improving ≥ 1.5× improving at equal depth (**met at rd 1: 5×**; deeper rows
  are too small to read).
- So the premise holds, but **its leverage is small where it was planned**: not-improving cuts are 0.8% of all cuts, so a
  wider margin for them reaches about 490 of the ~8,000 wrong cuts per bench (6%; scaled from the sampled rates). Reverse futility is already accurate (0.3%);
  the references use improving the other way, a NARROWER margin when improving (SF: margin × (depth − improving)), which
  makes more cuts at improving nodes. That needs the error rate of the cuts it would ADD (near misses: nodes that miss the
  bar by less than one margin step), not of today's cuts.
- **Unknown is 65% of cuts**: two plies back has no eval at rd 5-6 (the eval exists only at rd ≤ 6), at PV nodes and in
  check. Option 1 (an eval at every node, ~1.6% more evals) would make the classes cover most cuts; without it improving
  speaks for a third of them.
- Next: extend the log to near misses (sampled nodes that miss the bar by under one margin step: is the node's own result
  ≥ beta, by class) — that is the number a narrower improving margin needs.

**2026-12-10: reverse futility's near misses (#328): a narrower margin for improving nodes clears the registered bar.**
Same build plus the near-miss count: an eligible node that misses the bar by at most one margin step (eval ≥ beta + margin ×
(rd − 1), the cuts SF's `margin × (depth − improving)` would add); 1 in 16 runs its own search through a nested call; "held" =
it reached beta (the added cut would have been right). Stride 16, bench set, 22 s. The cut lines replicate #327 on the rebuilt
binary: improving 0.39% wrong, not improving 3.62% (1,381 checked), unknown 0.21%.

| class | near misses (vs cuts) | held | rd 1 | rd 2 | rd 3 | rd 4 | by deficit thirds (smallest first) |
|---|---|---|---|---|---|---|---|
| improving | 131,956 (+14%) | **97.33%** | 96.9% | 98.4% | 99.4% | 99.5% | **97.8%** / 97.4% / 96.7% |
| not improving | 27,122 | 92.58% | 92.3% | 91.3% | 97% | 100% | 93.6% / 94.0% / 90.7% |
| unknown | 134,543 | 96.98% | 96.1% | 97.9% | 98.9% | 100% | 97.7% / 97.3% / 96.0% |

- Registered: held improving 94 … 99% (met), not improving 80 … 95% (met), unknown 94 … 99% (met); held falls with the
  deficit, first third ≥ last third (met in every class). **Decision rule met: improving near misses in the first third
  hold 97.8% (≥ 97%) ⇒ a narrower improving margin is worth a ladder screen.**
- The added cuts are less safe than today's average cut (2.2% wrong in the first third against 0.39%), and safest where they
  save most: at rd ≥ 2 improving near misses hold 98.4-99.5%. Not-improving near misses hold 4.8 pp less than improving
  ones, so the class separates the safe additions from the unsafe ones.
- Unknown near misses hold almost as well as improving ones (96.98%), and at rd 3-6 98.9-100%: the margin at deeper rd may
  be conservative for every class, a question for the end tuning pass, not for improving.
- Next: `RFP_IMPROVING_PCT` (default 0): at an improving node (exact eval known here and two plies back, cur_depth ≥ 4) the
  margin loses that percentage of one step. Arms 33 and 100 (SF's whole step), screened on the pinned bench and the
  equal-work ladder in a tune pause.

**2026-12-10: `RFP_IMPROVING_PCT` screened (#329, #330): the whole step (100) is faster and reads well; 33 does not.**
Built (default 0, byte-identical: plain build `chess_engine_uci_rfpi` 252 / 23,695,629). Improving needs the node's exact eval
two plies back, kept per ply in `g_sv2_node_eval` only while the knob is on; a lazy estimate is never improving.

| arm | bench | nodes | pinned time / ctl | WAC − ctl at 25k / 100k / 249k | STS − ctl |
|---|---|---|---|---|---|
| i33 | 251 | **+2.15%** | 1.026 (#329, disturbed rounds) | +1 / +2 / +2 | −40 / +34 / −82 |
| i100 | 249 | −2.42% | **0.975, faster 9 / 9** (#330, quiet; nps equal) | +2 / 0 / +4 | −31 / **+114** / −6 |

- #329's timing rounds were disturbed by load outside the queue (one i100 round 55,968 ms against ~20,000; the tune was
  held), so its time ratios are void; #330 re-benched ctl and i100 alone, 9 rounds, load logged (0.6-1.0): 0.975.
- Registered (#329): nodes i33 −1 … −5% (**missed: more nodes**), i100 −4 … −12% (**missed: −2.4%, smaller**); time follows
  nodes (met for i100: −2.5% time at −2.4% nodes, equal nps); ladder i33 STS ±30 (missed at 25k / 249k), i100 WAC −6 … +3
  (+4 at 249k, just over) and STS ±40 (+114 at 100k, over on the good side). #330 registered 0.95 … 0.995: met.
- **Games bar (time ≤ 0.97, WAC sum ≥ −6, STS sum ≥ −60): i100 passes WAC (+6) and STS (+77) and misses time by 0.005.**
  Not sent to games now: a 2.5% speed gain cannot read in 2,000 games, and improving speaks for only a third of the cuts
  (65% unknown, #327). Its reach grows with an eval at every node (option 1), so the next arm is option 1 under it, and
  i100 is screened again on top. i100 stays the first consumer.

**2026-12-10: option 1 under i100 (#331): `SV2_NODE_EVAL_ALL` + `RFP_IMPROVING_PCT=100` clears the games bar; games #332.**
`SV2_NODE_EVAL_ALL` (default 0, byte-identical): the node-entry eval at every node out of check (`rfp_want_eval`), so improving
can class PV nodes and remaining depth 7+. Plain build `chess_engine_uci_rfpe` (default 252 / 23,695,629; i100 = #329's 249 /
23,122,706, so #329's ctl and i100 ladders stand). Pinned x7, load 1.0-1.24 (the box was noisier than #330: ctl 21.1-25.7 s;
within-round ratios):

| arm | bench | nodes | time / ctl | WAC − ctl | STS − ctl |
|---|---|---|---|---|---|
| e1 `SV2_NODE_EVAL_ALL=1` | 251 | +2.93% | 1.034 (faster 2 / 7) | +1 / +1 / +1 | −2 / +15 / +25 |
| i100 | 249 | −2.42% | 0.958 (5 / 7) | +2 / 0 / +4 | −31 / +114 / −6 |
| **i100e1** (both) | 251 | **−5.59%** | **0.936 (7 / 7)**; 0.957 vs i100 (6 / 7) | **+6 / +5 / +4** | −48 / +84 / **−68** |

- Registered: e1 nodes +0.3 … +3% (met), time +0 … +3% (+3.4%, just over), ladder (met); i100e1 nodes −3 … −9% (met), time
  0.94 … 0.99 (0.936, just under: faster than predicted), WAC −6 … +4 per budget (+6 / +5 over, on the good side), STS ±50
  (**−68 at 249k: missed**).
- e1 alone costs ~3% time for its extra evals and changes little else, as expected of a reader-less eval. Under i100 it more
  than doubles the node saving (−2.4% → −5.6%): improving now speaks for most nodes.
- **Games bar: time 0.936 ≤ 0.97, WAC sum +15 ≥ −6, STS sum −32 ≥ −60 ⇒ an A leg.** The STS loss at the largest budget is
  the item to watch (the null-move arms of #324 lost STS there too).
- Queue #332 (`_queue_332.sh`): ie (= i100e1) vs ctl on `rfpe`, A 2,000 g 10+0.1 (registered −6 … +18, centre +6, a NEUTRAL
  read likely), C + judges only if A passes; the block 2 tune paused for the run.

**2026-12-10: #332 leg A — ie +8.3 (95% −3.1 … +19.8), NEUTRAL; a finalist.** 2,000 g 10+0.1 UHO, +629 −581 =790 (51.2%),
pentanomial [75, 231, 349, 261, 84]; 0 warnings, forfeits, stalls. Depth per move 12.5 vs 12.2 (registered +0.05 … +0.3: met at
the edge); nps 1.39 M vs 1.35 M. Inside the registered band, 2 above its centre. Per 200-game chunk 50.75 / 53.5 / 53.25 / 52.75 /
55.0 / 49.75 / 52.0 / 45.75 / 46.5 / 52.75%: spread ±3.2 pp against ±2.7 expected from chance alone, so no chunk is anomalous
(each opening is played with both colours). Not a ship (a search change keeps the +2σ bar); no C leg, no judges. ie stays the
base for S4's next consumers of improving, which are read stacked on it (late-move pruning by improving next, #333), so the
bundle's effect can reach a size the games resolve.

**2026-12-10: late-move pruning's band by improving (#333): a halved threshold at not-improving nodes clears the rule.** The
verify build counts, at null-window nodes, the late quiet moves a halved threshold would prune (index in [T / 2, T), T =
`LMP_BASE + LMP_SCALE · rd²`), as today's search scores them; "raised" = the score beat alpha (a cutoff the halving would lose).
Counting only, bench set; stride off bench = production. With `SV2_NODE_EVAL_ALL=1` (the base the consumer sits on):

| class | band moves | raised alpha | rd 1 | rd 2 | rd 3 | rd 4 | rd 5 |
|---|---|---|---|---|---|---|---|
| improving | 226,113 | 2.39% | 5.9% | 4.2% | 1.2% | 0.49% | 0.11% |
| not improving | **854,532** | **0.46%** | 1.39% | 0.93% | 0.27% | 0.10% | 0.01% |
| unknown | 309,645 | 0.64% | 3.5% | 1.6% | 0.69% | 0.27% | 0.05% |

(Without the knob: improving 2.56%, not improving 0.54%, unknown 0.63%, with 723k of 1.36M band moves unclassed.)
- Registered: overall 1 … 8% (**missed low: 0.81%**); not-improving ≤ 0.7× improving at equal rd (**met: 0.19× overall,
  0.2-0.25× at rd 1-4**); decision rule not-improving ≤ 3% with the knob (**met: 0.46%**) ⇒ build and screen on ie.
- The band at not-improving nodes is large (855k moves a bench), so the halving's node saving can be large too, at a cost of
  about one lost cutoff in 200 of the moves it prunes, mostly at rd 1-2.

**2026-12-10: `LMP_NOTIMP_CUT=50` on ie (#334): faster and better at tactics, worse at positional play; misses the games bar on
STS.** `LMP_NOTIMP_CUT` (default 0, byte-identical): late-move pruning's threshold (`lmp_threshold`) loses that percentage at
a node known not to be improving; improving's state per ply is kept in `g_sv2_node_imp` (0 unknown, 1 improving, 2 not) while
it or `RFP_IMPROVING_PCT` is on. Plain build `chess_engine_uci_rfpl` (default 252 / 23,695,629; ie = #331's 251 / 22,371,149).

| arm | bench | nodes vs ctl | pinned time / ctl (x7, load ~1.0) | WAC − ctl | STS − ctl |
|---|---|---|---|---|---|
| ie | 251 | −5.6% | 0.937 (7 / 7) | +6 / +5 / +4 | −48 / +84 / −68 |
| **iel** (ie + cut 50) | 252 | **−16.1%** (−11.1% vs ie) | **0.919** (7 / 7); 0.970 vs ie (5 / 7) | **+9 / +5 / +7** | −45 / +30 / **−112** |

- Registered: nodes vs ie −4 … −15% (met), time vs ctl 0.85 … 0.95 (met), WAC −8 … +6 per budget (+9 at 25k, over on the good
  side), STS ±60 per budget (**−112 at 249k: missed**). The counted nodes fall 11% against ie but the time only 3%: the pruned
  moves are cheap late quiets near the horizon (the counter's evals overstate the work saved, as with F1).
- **Games bar: time 0.919 and WAC +21 pass; STS sum −127 fails (≥ −60). No games (#335, written, not launched).**
- The pattern across today's arms: more pruning near improving / not-improving nodes buys tactics (WAC up at every budget) and
  costs positional choice at the largest budget (STS at 249k: e1 +25, i100 −6, ie −68, iel −112; the null-move ply-gate arms
  of #324 −59 … −125). STS at 249k is the instrument the S4 arms keep failing; whether it is a real positional cost or an
  STS-specific artefact is the next question (memory `sts-per-theme-deltas-do-not-replicate`): a second positional ruler
  (the regret sets, `INSTRUMENT-MAP` §B) on ie and iel before any form change.

**2026-12-10: what the improving arms taught, and the way back (agreed with the owner the same evening).**
- Sound and measured: improving separates safe from unsafe pruning (#328: 97.3% vs 92.6% held; #333: 0.46% vs 2.39% raised);
  the speed is real (time 0.937 / 0.919; +0.3 ply a move in #332's games); tactics rise at equal work in every screen.
- ~~The cost sits in one cell: STS at the largest budget falls for every arm that prunes more (ie −68, iel −112; #324's
  ply-gate arms −59 … −125). A sum over budgets hid a cost that grows with search effort; read the 249k cell (or the trend
  over budgets) on its own from now on.~~ **Corrected the same evening: INSTRUMENT-MAP §C measures STS300's arm-vs-arm
  resolution at ±150 ("do not rank inside ±150"; a near-inert arm read −151). Every STS delta of #324-#334 is inside it, and
  the STS bars these screens used (±30 … ±60 a budget, sum ≥ −60) sat far below what the suite resolves. The "falls at 249k"
  pattern also fits one shared control reading: ctl's STS jumps 1946 → 2118 from 100k to 249k, and most arms read positive at
  100k and negative at 249k (memory `a-shared-baseline-correlates-every-arm-of-its-seed`). So no positional cost is shown;
  the instrument was asked a question below its resolution. The STS clause comes out of the games bar; WAC (±5-6 solves) and
  pinned time stay.**
- The comparison was tilted: block 1B (12-07) fitted `RFP_MARGIN` and `LMP_BASE` to the incumbent's form, and the improving
  arms ran on those constants (JUDGING-SEARCH-IDEAS: complete and tuned before comparing). ie's NEUTRAL +8 is a floor for the
  form, not its value.
- Counted nodes overstate a pruning arm's saving when the pruned moves are cheap (iel −11% nodes vs ie, −3% time; F1 the
  same): register and judge time.
- Interim game reads were quoted without the registered prior beside them (+21 at 1,000 g, +8.3 at 2,000): quote both.
- The verify build's counters (`-DSV2_RFP_VERIFY`: reverse futility's errors, near misses, late-move pruning's band) answer a
  pruning premise in about a minute of bench, before any build of the rule itself.
- Check an instrument's measured resolution in INSTRUMENT-MAP before setting a screen's bar on it (the STS clause above).
- **The way back, in order:** (1) a second positional ruler (the game-regret sets) on ie and iel, as a check, not a gate (with
  the STS clause void, iel passes the games bar on time 0.919 and WAC +21: its games, #335, wait on the owner's word); (2) if it does, find what is lost (the STS positions iel misses, the quiet moves the
  cut takes there) and shape the form to keep them (a history exemption from `LMP_NOTIMP_CUT`, or the cut only at rd ≥ 3),
  not the constant; (3) a short SPSA block on the improving form's own constants (`RFP_MARGIN`, `RFP_IMPROVING_PCT`,
  `LMP_BASE`, `LMP_NOTIMP_CUT`) before the comparison; (4) games sized for the effect: 4,000 g, or the bundle with S4's next
  parts.

**2026-12-11: #335 leg A — iel +0.7 (95% −10.9 … +12.3), NEUTRAL; a finalist beside ie.** 2,001 g 10+0.1 UHO on `rfpl`,
+592 −587 =822 (50.1%), pentanomial [91, 226, 350, 254, 79]; 0 warnings, forfeits, stalls (a hold cut chunk s335004 at 140 g;
its PGN kept, the leg counts finished games from the PGNs). Per 200-game chunk 47.5 / 51.0 / 53.25 / 48.6 (140 g) / 54.5 / 46.25
/ 50.5 / 49.0 / 48.5 / 52.25 / 49.1 (54 g)%: no chunk outside chance.
- Registered −2 … +24, centre +11: **inside the band, 10 below its centre.**
- Per move at equal time: depth **12.8 vs 12.4** (+0.4 ply; ie's #332 gain was +0.3), nodes 310 k vs 326 k (−4.8%), nps 1.38 M vs
  1.45 M (−4.7%). The cut's extra depth over ie is about 0.1 ply, and the node-entry eval at every node costs nps (e1 alone
  ~3% time, #331). Memory `half-a-ply-is-elo-neutral-the-speed-bar`: a 0.4-ply gain was not expected to read in 2,000 games.
- ie vs iel cannot be ordered: +8.3 and +0.7 differ by 7.6 against a spread of about ±16 on the difference.
- Not a ship; no C leg, no judges (the queue's rule). The block 2 tune resumed when the queue ended (its trap lifted
  `b2_r1.pause`, 12-11 03:21).
- **Where this leaves the improving form:** two arms, both neutral, both faster and more tactical at equal work, neither
  resolving in 2,000 games. Per the way back above, the next step is (1) the regret-set positional check on ie and iel in a
  tune pause (a check, not a gate), then (3) a short SPSA of the form's own constants before any further comparison; (4)
  stacks the next S4 parts (`CORR2_LEARN_CUT`, option 3) on ie so the bundle's effect can reach a size the games resolve.

**2026-12-11: the second positional ruler (#336) — no positional cost in ie or iel.** SF18 win%-regret on the moves an arm
changes against ctl, at 249,014 nodes a position (`diagnostics/uci_ladder.py`, regret mode: the `_ks_footprint_regret.py` ruler
at equal nodes on the binary, `chess_engine_uci_rfpl`). win% = the share of changed moves that are better; null =
`ASPIRATION_DELTA=300`, the same run's neutral arm:

| arm vs ctl | `game_regret_set` (15,000): changed · win% (− null) | `_v2` (11,940): changed · win% (− null) | pooled win% (− null) |
|---|---|---|---|
| null | 28.9% · 48.8 | 28.5% · 49.9 | 49.3 |
| ie | 28.7% · 49.0 (+0.2) | 28.4% · 50.8 (+0.9) | 49.8 (+0.5) |
| iel | 29.9% · 49.8 (+1.0) | 30.2% · 50.6 (+0.7) | 50.1 (+0.8) |
| iel vs ie (the cut alone) | 28.5% · 50.4 | 28.4% · 49.8 | 50.1 |

- Registered: null 48.5 … 51.5 on each set (met); ie and iel within ±2 pp of null on each set (met). The rule for a real cost
  (≥ 2 pp below null on both sets) does not fire ⇒ the way back's step 2 (find what is lost) is skipped; step 3 is next.
- Resolution: the SE of arm − null is about 1.1 pp on a set and 0.8 pp pooled, so the pooled read excludes a cost beyond
  about 1 pp. How many Elo that is for a search change is not calibrated (a positive control, such as ctl at half the nodes,
  has not been run), so this is "no cost shown", not "no cost".
- #334's STS losses at 249k (ie −68, iel −112) do not repeat on this ruler, as expected of readings inside STS300's ±150.

**2026-12-11: option 4, correction history — what it is good for, measured before any game (#337-#340; owner: "go ahead with the
next S4 part").** New knobs, all inert at their defaults (a plain build benches 252 / 23,695,629; CORR2 at quarter weights reads
251 / 24,153,669 before and after): `CORR2_LEARN` (bit 1 = also a quiet beta cutoff, D1; bit 2 = a fail-low whatever its
highest-scoring move, D2; bit 4 = a fail-low by the bound it returns, `SV2_FUT_BOUND` included) and `CORR2_CUT_PCT` (a cutoff's
lesson weighs this percent; Stockfish weighs the two 12 against 18). Measuring build `-DSV2_CORR_PROBE` + `diagnostics/corr_probe.py`:
real games from #335 replayed at 150k nodes a move so the tables stay warm; sampled nodes searched at their own depth without
corrections, as the truth.

- **#337's bar was void and is withdrawn.** It asked how much of the squared error (search value − raw eval) the fitted correction
  removes: LEARN 1 / 3 / 7 read 28-30%, the old learning 2-3%. But the search reads ~0.95 pawn above the raw eval on average at
  these nodes (a constant alone takes 47-50%), so any flat shift passes, and a flat shift is the margins' business. "Same sign
  36% ⇒ the old learning points the wrong way", read off the same run, was the same artefact and is wrong too.
- **#338, the constant taken out** per remaining depth and side: the OLD learning correlates better with the error over all
  reverse-futility nodes (0.25 / 0.24, taking 6.1 / 5.5% at quarter weights; LEARN=7 0.8 / 0.9%, at full weights 3.2 / 3.5%).
  #338's rule (LEARN=7 at least 1 point above the old) **failed**. D1 as a defect is therefore not what held CORR2 back.
- **#339, the deciding measure** (fresh games s335002 / s335007, 30 each, 1 sample in 100; registered as the last probe round):
  at the SAME number of cuts as the raw eval makes, how many cuts does the search contradict, within a pawn of the bar?

| arm (correction at k = 1) | reverse futility, wrong of ~54,000 cuts | stand-pat, wrong of ~80,000 |
|---|---|---|
| q0: old learning, quarter weights | 652 → 582 / 643 → 595 (−11 / −7%) | 5,193 → 6,145 / 5,108 → 6,029 (**+18 / +18%**) |
| f0: old learning, full weights | 644 → 464 / 601 → 434 (−28 / −28%) | 5,471 → 7,518 / 5,424 → 7,322 (**+37 / +35%**) |
| f7: LEARN=7, full weights | 642 → 473 / 695 → 519 (−26 / −25%) | 5,213 → 6,749 / 4,998 → 6,246 (**+29 / +25%**) |
| **f7b: f7 + CUT_PCT=40** | **669 → 445 / 689 → 470 (−33 / −32%)** | 5,341 → 6,394 / 5,195 → 6,172 (+20 / +19%) |

  - **The correction helps reverse futility and hurts the stand-pat, in every form and on both sets.** Weights near full (k ≈ 1)
    are best at reverse futility, not the quarter weights the games had pointed to; half weights hurt the stand-pat less (f7b
    +3-4%) but never help it. The 10-27 and 11-10 games ran it at both decisions (`CORR2_QS=1`) apart from one 400-game arm
    (`CORR2_QS=0`, full weights, old learning: −16.5 ± 28.7), so the two effects were read as one near-zero sum. Consistent with
    that, not proof of it.
  - The old learning mostly lowers the number of cuts at today's bar (f0 51,815 → 44,268: "too high" lessons 4 : 1); LEARN=7
    raises it by a third, f7b by a fifth, with no more wrong cuts than today (669 → 649 of 66,007; 689 → 622 of 65,226).
  - Scale: near-bar reverse-futility cuts are ~1.2% wrong, so this is accuracy at the margin, not a rescue.
- **#340, the screen** (reverse futility alone: `CORR2=1,CORR2_QS=0,CORR2_WP=350,CORR2_WN=400,CORR2_LEARN=7,CORR2_CUT_PCT=40` = co;
  coie = co + ie), plain build `chess_engine_uci_corrl`, pinned bench ×7 on core 5:

| arm | bench | nodes vs ctl | time / ctl | WAC − ctl at 25k / 100k / 249k | STS − ctl (±150, not judged) |
|---|---|---|---|---|---|
| ie | 251 | −5.6% | 0.937 (7 / 7) | +6 / +5 / +4 (#331) | −48 / +84 / −68 |
| co | 254 | +0.4% | **1.018** (2 / 7) | +6 / +4 / +2 | −43 / +57 / +6 |
| **coie** | 253 | **−9.3%** (−4.0% vs ie) | **0.921** (7 / 7); 0.970 vs ie (7 / 7) | +7 / +6 / +1 | −40 / +2 / −26 |

  - Registered: co nodes −2 … −10% (**missed: +0.4%**), time 0.92 … 1.01 (missed, 1.018); coie nodes −8 … −17% (met), time
    0.86 … 0.97 (met); WAC −4 … +7 per budget (met). The bench clears the tables at every position, so it shows less of the
    correction than play does.
  - Games bar (time ≤ 1.00, WAC sum ≥ −6): co fails on time, **coie passes** ⇒ games, #341: coie vs ctl, 2,000 g 10+0.1,
    registered −2 … +26, centre +11.

**2026-12-11: #341 leg A — coie +22.1 (95% +10.7 … +33.5): A PASSES; C and the judges running.** 2,001 g 10+0.1 UHO on
`corrl`, +664 −538 =799 (53.1%), pentanomial [65, 202, 378, 251, 104]; 0 warnings, forfeits, stalls (a gaming hold cut chunk
s341002 at 100 g, kept). Per 200-game chunk 49.5 / 49.5 (100 g) / 54.0 / 54.75 / 54.75 / 54.0 / 53.0 / 55.5 / 54.25 / ...%.
Depth per move 12.8 vs 12.5, nps 1.53 M vs 1.51 M.
- Registered −2 … +26, centre +11: inside, near its top. Not a ship yet: C (40+0.4, 1,000 g) and the judges (SF18, SF1.1, 3
  seeds each) follow in the same queue, then the owner's word.
- ⚠️ **What the gain is from is NOT settled.** ie alone read +8.3 (−3.1 … +19.8) in #332; coie − ie ≈ +14 with a spread of about
  ±16 on the difference, so the two cannot be ordered. And #342's correction lines (below) do not show the correction cutting
  better ON TOP of ie. Candidates: the correction acting through improving (g_sv2_node_eval holds the CORRECTED eval, so it
  changes which nodes count as improving), the 3% speed, or chance. A leave-one-out (coie vs ie, games) is the way to split it,
  after the ship decision. **→ 12-15 (#347 leg L): not chance; the correction adds ≈ +13 on top of ie (entry 12-15 below).**

**2026-12-11: interior razoring measured (#342, first compile of `RAZOR_*`), and the correction once more.** Builds `rz` (plain;
default 252 / 23,695,629, coie 253 / 21,484,635 = the razor inert; `RAZOR_MARGIN=3000` 230 / 23,319,958, live) and `rzp` (probe).
Fresh sets s335003 / s335008, 30 games each, sampled null-window nodes with the eval below alpha: the quiescence search against
the node's own search on its own window. Form 1 (`RAZOR_VERIFY`) wrong = the quiescence search failed low and the search did
not; saved = full − quiescence nodes over the samples × 100 / all nodes (1,766 × 150k and 2,179 × 150k).

| margin below alpha | rd 1: form 1 wrong (a / b) · saved | rd 2 | rd 3 | rd 4 |
|---|---|---|---|---|
| 1,000 | 3.57 / 3.65% · 5.3 / 4.8% | 4.44 / 4.39% | 5.22 / 6.08% | 5.31 / 5.74% |
| 2,000 | 1.86 / 1.44% · 3.8 / 3.4% | 2.01 / 1.85% | 2.39 / 2.72% | 2.80 / 2.56% |
| 3,000 | 1.33 / 0.98% · 3.1 / 2.9% | 1.14 / 1.14% | 1.43 / 1.73% | 1.78 / 1.55% |
| 4,000 | 1.18 / 0.93% · 2.6 / 2.3% | **0.89 / 0.98% · 3.0 / 2.7%** | 1.10 / 1.47% | 1.30 / 1.37% |

- Registered: R1 (form 1 ≤ 1% at ≥ 2,000 at rd 1, ≥ 3,000 at rd 2-3) **missed** (rd 1 needs ~4,000 and still reads 1.18% on
  one set; rd 3 is over 1% at every margin); R2 (form 0 ≤ 3% there) met at ≥ 3,000 except rd 4; R3 (5-25% of below-alpha nodes
  razored at 2,000, rd 1) not readable (the report starts at 500 below alpha); R4 (saving < 3%) met at the safe margins.
  Form 0 (Stockfish 19's) is 0.1-1.5 points worse than form 1 everywhere.
- Decision rule (≤ 1% on both sets and ≥ 1% saved): **only rd 2 at 4,000 qualifies.** The knobs cannot express "rd 2 alone"
  (no lower bound on rd; with `RAZOR_SLOPE`, rd 1 gets a smaller margin than rd 2), so a `RAZOR_MIN_RD` knob comes first; then
  the pinned bench and the ladder. A ~3% counted-node saving is a speed item well under the half-ply bar, so it is worth a
  screen, not a games slot of its own (memory `half-a-ply-is-elo-neutral-the-speed-bar`); it rides with the next S4/S5 bundle.
- ⚠️ "Saved" counts evals on the probe's nested searches (warm TT after the first one) and overlaps across depths: indicative.
- **The correction's third read did NOT replicate #339 — on coie's base.** Registered: reverse futility ≈ −30% wrong at equal
  cuts, within 5 points. On coie (improving on): k = 1 1,683 → 1,601 (−5%), 1,935 → 1,957 (+1%); k = 0.5 −3 / −1%. #339 measured
  it WITHOUT improving (f7b on production's margins: −33 / −32%). With improving, the near-bar population is larger (75-97k cuts
  against 47-57k, 2.0-2.2% wrong against 1.1%) and the correction adds little there. So: the correction separates right from
  wrong cuts on the plain margin, but on top of ie this ruler shows no such gain. The stand-pat lines (k is hypothetical there,
  `CORR2_QS=0`) again read worse with the correction (+13-15%).

**2026-12-12: interior razoring screened (#343, `RAZOR_MARGIN=4000,RAZOR_MIN_RD=2,RAZOR_MAX_RD=2`, form 1) — PARKED.** Build
`chess_engine_uci_rzm` (`RAZOR_MIN_RD` added): default 252 / 23,695,629 and coie 253 / 21,484,635 (the razor inert at defaults).
Registered: bench solved 246-253, nodes −0.5 … −4%, time 0.96 … 1.01, WAC ±4 per budget; rule: rides in the next bundle if
rz / ctl ≤ 1.00, coierz / coie ≤ 1.00 and the WAC sum ≥ −6.

| arm | bench (d10) | nodes | median time / base, pinned ×7 | WAC − ctl at 25k / 100k / 249k | STS300 − ctl |
|---|---|---|---|---|---|
| rz | 249 / 300 | +6.1% vs ctl | **1.049** vs ctl (faster 0 of 7) | −32 −6 −6 (**−44**) | +9 −2 −29 (−22) |
| coierz | 248 / 300 | +6.0% vs coie | **1.064** vs coie (faster 1 of 7) | −21 −6 −1 (**−28**) | −81 −41 +38 (−84) |
| coie (check) | 253 / 300 | — | 0.909 vs ctl (faster 7 of 7; #340 read 0.921) | +7 +6 +1 (+14, #340) | −64 (#340) |

- All three clauses fail, and the node count went the wrong way (+6% where −0.5 … −4% was registered): the cut adds work at
  fixed depth rather than saving it. Why is not established (no ablation run). Two untested candidates: the rd-2 nodes it
  fires on may already be cheap under the child futility at rd 2-4, so the quiescence call is added cost; and a returned
  quiescence value changes the parent's ordering and bounds.
- ⚠️ #342's wrong-cut rate (≤ 1%) was measured on game positions; WAC's −32 at 25k shows the tactical cost the game corpus
  under-sampled. A static-cut change still needs the WAC veto after the equal-cuts probe.
- **Park trigger:** re-test if the rd 2-4 child futility is reshaped or removed (S4 option 5), or if a verify form that searches
  quiet moves (a reduced null-window search instead of quiescence) is built. The code stays, off by default; the `RAZOR_*`
  names are still to be renamed `INT_RAZOR_*` if it ever ships.

**2026-12-12: where S4 stands, and option 2's LMR bit built (`LMR_NOTIMP_RED`, screen #345 registered, not run).** Of §7's
options: 0 counted (12-02); 1 = `SV2_NODE_EVAL_ALL`; 2's reverse-futility bit = ie, its LMP bit = `LMP_NOTIMP_CUT` (iel neutral,
#335); 3 = N1, which barely fires on gen 7.11 (−0.03% nodes, #319), the ply gates stay (#324); 4 = the correction, in coie
(#341 passed A); 5 = F1 (`FUTILITY_PARENT`), parked as 8-10% slower (#320, #323); 6-7 later. Option 2's LMR bit on the
node-entry eval was the consumer left untested.
- `LMR_NOTIMP_RED` (default 0): at a node known not to be improving, a move the base reduction already reduces loses that many
  more plies; pin defenders exempt; `LMR_RED_CAP` bounds the total, so at 1 it mostly deepens moves reduced by under 2 plies.
  The improving state is computed while it is on (as for the other two consumers).
- Probe (same `-DSV2_RFP_VERIFY` build as #333's LMP band): reduced moves at null-window nodes by class × remaining depth ×
  plies removed, and how often their final score beat alpha.
- Written during a gaming hold; a syntax-only compile passed (plain and probe), the first real build is #345's. Its predictions
  and rule are in `selfplay/_queue_345.sh` (probe ratio ≤ 0.6, time / coie ≤ 0.99, WAC sum ≥ −6 ⇒ games vs coie).

**2026-12-12: coie SHIPPED as gen 7.12** (owner's yes after the judges; install #344; full record OPTIMIZATION_LOG 12-12).
#341: A +22.1 (95% +10.7 … +33.5); C at 40+0.4 +13.9 (95% −1.7 … +29.6), depth 15.4 vs 15.0; judges at equal nodes pooled
+1.60 pp (z +1.03), SF18 −0.40 pp (z −0.19), SF1.1 +3.60 pp (z +1.61). Bench 253 / 21,484,635 / EBF 3.687;
`RFP_IMPROVING_PCT=0,SV2_NODE_EVAL_ALL=0,CORR2=0` restores gen 7.11 (252 / 23,695,629). Options 1, 2's RFP bit and 4 are now
the default; the coie-vs-ie split (`CORR2=0` on gen 7.12) and #345 (`LMR_NOTIMP_RED` on gen 7.12) are next.

**2026-12-12: option 2's LMR bit screened (#345, `LMR_NOTIMP_RED=1` on coie = gen 7.12) — PARKED on time.** Builds
`chess_engine_uci_lmri` (plain) and `lmrv` (probe); lmri default == production 253 / 21,484,635 == coie; coiel 253 /
21,967,238. (The first launch aborted at its own gate: the bench line now ends "failed to cut 0", and the production
comparison was exact; fixed to compare the fingerprint part, as the coie comparison already did.)

| clause (registered) | result | bar |
|---|---|---|
| probe: raised-alpha rate of reduced moves, not improving / improving | 0.12% / 0.61% = **0.20** (1,182,592 and 239,829 reduced) | ≤ 0.6 ✅ |
| nodes vs coie | **+2.25%** | −4 … −12% ❌ (prediction) |
| time coiel / coie, pinned ×7 | **1.005** (faster in 3 of 7; rounds 0.97 … 1.08, round 1 disturbed) | ≤ 0.99, 5 of 7 ❌ |
| WAC − coie at 25k / 100k / 249k | −1 / 0 / +1 (sum 0) | sum ≥ −6 ✅ |
| STS300 − coie | −20 / +16 / −48 (not judged, ±150) | — |

- The separation is real and large: at a node known not to be improving, a move the reduction already reduces beats alpha
  a fifth as often as at an improving node (unknown nodes 0.13%, like not improving). But one more ply on those moves made
  the fixed-depth tree LARGER, not smaller, and no faster. Why is not established (not ablated). Untested candidates: more
  reduced scouts fail high at the shallower depth and pay a full-depth re-search; shallower entries in the TT cost ordering
  elsewhere; `LMR_RED_CAP 2` leaves the extra ply mostly to moves reduced by under 2.
- **Park trigger:** test again as a lever in a search tune (a block that holds the LMR constants), or in a fractional form
  (a share of a ply through the depth-graded reduction's 1/1024 scale) if one is built; or if `LMR_RED_CAP` changes.
  The code stays, off by default.

**2026-12-15: the coie-vs-ie split (#347 leg L) — the correction ADDS.** ie = gen 7.12 with `CORR2=0` (251 / 22,371,149) vs
gen 7.12 (253 / 21,484,635), one PGO binary, 10+0.1, 2,000 g in ten 200-game chunks (46.5 … 51.5% each).

| | result |
|---|---|
| ie vs gen 7.12 | +540 −616 =844, 48.1%, **−13.2 (95% −24.8 … −1.6)**; pentanomial [100, 249, 347, 235, 69] |
| registered (ie − coie) | centre −8, band −24 … +8: inside, below the centre |
| per move | depth 12.4 both; nodes 293,595 vs 287,544; nps 1.29 M vs 1.27 M (ie ~2% faster per node) |

- The ⚠️ of 12-12 above is half answered. The gain is not chance, and not speed: without the correction the engine searches
  ~2% faster per node and still loses ~13. ie +8.3 (#332, vs gen 7.11) plus ≈ +13 here ≈ #341's +22.
- Still open: HOW it earns that. #342 found no better cuts on top of ie at equal cuts, so the candidates left are the
  corrected eval changing which nodes count as improving (g_sv2_node_eval holds the corrected value), or effects the
  equal-cuts count does not see (the cuts' depth spread, the null gate). Not ablated; block 3 tunes its weights anyway.

## 10. Open questions for the owner

1. **Eval at every node, or only where it is computed anyway?** Option 1 in full costs evals at PV nodes and at
   remaining depth ≥ 7; the partial form costs nothing and leaves improving undefined there. Decide after option 0's
   count, or state a cost ceiling now (for example "up to N% time to depth")?
2. **In-check rule for improving**: SF19's (copy two plies back, improving false), SF11's (default true), or ours
   today (default true)? It decides how hard nodes after a check are pruned.
3. **`CORR2_LEARN_CUT` (D1)**: treat as a correctness fix to switch on inside `CORR2` before its S4 test, or as a
   separate arm so the two on-record results (10-27, 11-10) stay comparable?
4. **Child-eval futility** is ours and distinctive. Is a parent-eval pre-test in front of it (option 5) acceptable as
   "beside", given that it changes which moves reach the child test?
5. **The null-move ply gates (3 / 4, per side)**: keep the per-side split as an owner design, or allow the 2×2 of
   option 3 to test one common gate?
6. **Improving's first consumer**: start with the bit the counters favour, or with LMR on the real eval to close the
   v1 null on equal terms first?
7. **Material-band salt for `CORR2`** (CorrPhase): worth a slot in S4's corrhist test, or parked to the final retune
   with a trigger?
8. **W1 budget**: every option from 1 on moves lazy eval's fire rates. Re-run W1 once per option, or once at the end
   of S4 as the plan's gate says?
