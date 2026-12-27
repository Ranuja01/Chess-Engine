# ROOT SEARCH MODEL — how our root works, what depends on what, and every configuration tried

As of 2026-11-13 (production gen 7.3, the MOVEGEN_FAST build). Read this before changing the root. Detail with file:line
citations lives in three working documents; this one is the summary that stays true and is kept up to date:

- `active/S3-ROOT-AUDIT-2026-11-13.md`: our root as built, the per-feature inventory, the phased plan, the R1 results (§10)
  and the owner's rules (§11).
- `active/S3-ROOT-WITHOUT-PRESEARCH-2026-11-13.md`: how Stockfish 19, Stockfish 11, Reckless and Triumviratus run a root
  without a pre-search, against ours, with ranked hypotheses and tests.
- `reference/root-giants-2026-11-13.md`: the giants' roots as written.

How to judge any change here: [`JUDGING-SEARCH-IDEAS.md`](JUDGING-SEARCH-IDEAS.md). The owner's standing rules: never rip a
part out alone (the capture-gains lesson), keep v1 and the owner's systems in the code behind switches, and judge by headroom
as well as by the first result (memory `search-v2-traditional-beside-ours-with-switches`, `keep-v1-search-for-hybrid-ideas`).

## 1. The system as built (defaults)

Each iterative-deepening iteration (`get_engine_move` → `alpha_beta`):

1. **Pre-search** (`reorder_legal_moves` → `pre_minimizer`): every root move is searched one ply shallower, full width,
   with PVS. A non-best move's value is a null-window fail-soft bound, not an exact score. It produces a value per root move,
   a reply list and reply scores per root move, and TT / history / killer / move-cache writes.
2. **Merge** (`descending_sort_wrapper`): the previous iteration's best move goes first. Moves the previous main search
   reached keep the main search's values; the pre-search's values for them are discarded. Only the moves the previous main
   search did not reach (the "tail") take pre-search values. The rest of the list is sorted in one pass.
3. **Main loop** (`alpha_beta`): move 0 gets a full window; the others get a null window and are re-searched when they beat
   alpha. There are no reductions at the root.
4. **Root razoring** (`alpha_beta`, `ENABLE_ROOT_RAZOR`): when a move's stored value is more than the threshold below alpha,
   the loop ends and every later move is skipped. The threshold starts at `RAZOR_BASE` 300 (750 on the first iteration),
   decays by `RAZOR_DECAY_PCT` 75% per ply beyond depth 4, and floors at `RAZOR_FLOOR` 100 (200 on the first iteration). It
   widens when alpha jumps past move 0's stored value.
   *Not to be confused with* **interior razoring** (S5, 12-11; `RAZOR_MARGIN` / `_SLOPE` / `_MIN_RD` / `_MAX_RD` / `_VERIFY`,
   off by default): a node-level cut deep in the tree (rd 2) that drops into qsearch when the eval is far below alpha
   ([`SEARCH-V2.md`](SEARCH-V2.md) §2). It never touches the root, and the two coexist. Its knobs are to be renamed
   `INT_RAZOR_*` before any ship.
5. **Ply 1** (`minimizer`, the `cur_depth == 1` branch): replies are searched in the carried order, sorted by the carried
   reply scores. The node has no null move, no reverse futility and no other node-level cut; a ply-1 razoring block exists in
   the code but is commented out. The first reply that refutes ends the node.
6. **Aspiration** (`get_engine_move`): `ASPIRATION_DELTA` 500 around the previous score. The failing side widens ×2
   (`ASPIRATION_WIDEN_PCT` 200) up to `ASPIRATION_MAX_WIDENINGS` 3 times, then the full window is used. Every pass re-runs the
   pre-search.
7. **Interior null move** starts at ply 3 on the opponent's side and ply 4 on ours (`NULLMOVE_CURDEPTH_MINI` 3 / `_MAXI` 4,
   tuned with the pre-search present). Plies 1 and 2 never null-move.

Off at defaults, but built and wired: the root table (`ENABLE_ROOT_TABLE`), root LMR (`ENABLE_ROOT_LMR`,
`ROOT_LMR_EXEMPT_BEST`), the pre-search-off path with sorts (`ENABLE_ROOT_PRESEARCH=0`, `ENABLE_PRESEARCH_OFF_SORT`,
`PRESEARCH_OFF_SORT_MODE`), the razor hybrids, alpha decay, the pre-search subset (`ENABLE_PRESEARCH_SUBSET`), and since
11-13 `ROOT_RAZOR_REDUCE`, `ASPIRATION_RECENTER`, `PLY1_NODE_PRUNE` and `ROOT_TABLE_REPLY_SCORES`.

## 2. Dependencies: what the pre-search supplies, and to whom

| consumer | what it takes from the pre-search | measured weight (11-13, depth 10) |
|---|---|---|
| root razoring | the stored value of tail moves, as the razor's reference | the razor's whole decision on the tail; see §3 |
| order of the tail | pre-search values | 9-13% of iterations' winners carry a pre-search value |
| first-iteration order | pre-search values for every move | — |
| ply-1 reply order | reply lists and scores for tail moves, and for every move on the first call | — |
| interior warming | TT, history, killers, counter moves, move-cache writes | prefix warming no longer pays (subset arm −1 to −3.5% nodes at equal accuracy); tail warming unmeasured |
| time-out fallback | move 0 and its value | — |
| draw exit | `is_draw` set at pre-search ply 1 | inert at the shipped `FIX_DRAW_EXIT=1` |

**The pre-search and root razoring are one mechanism.** The razor discards moves that the search later plays: the played
move had been razored at some iteration in 57-80% of searches. The pre-search is what brings those moves back. With the
razor off, the pre-search falls to 10-12% of nodes and supplies 0.6-3% of winners. Removing it as well then costs fewer nodes
than keeping it.

## 3. Measured costs (2026-11-13, gen 7.3, depth 10, LONG_FORMAT; queues #226 / #227)

| | WAC | STS300 | quiet corpus | game set |
|---|---|---|---|---|
| pre-search share of all nodes | 40.3% | 24.6% | 23.8% | 23.4% |
| iterations whose best move changed | 28.6% | 34.8% | 27.2% | 26.5% |
| winner's value from: index 0 / main search / pre-search | 79 / 9 / 12% | 67 / 20 / 13% | 75 / 16 / 9% | 76 / 15 / 9% |
| searches whose played move was razored at some iteration | 80% | 72% | 60% | 57% |
| nodes in failed aspiration passes (pre-search's part of them) | 36% (52%) | 9% (29%) | 12% (41%) | 14% (28%) |

## 4. How the strongest engines do the same jobs

Read in Stockfish 19 and 11, Reckless and Triumviratus (§1 of the without-pre-search doc):

- Every root move is searched every iteration; none is skipped. The list is stable-sorted after each pass, and only the
  first move or a move that beats alpha keeps a value. Root reductions are small: in Stockfish 19 they work out to 0-3 plies.
- **A late root move is dismissed cheaply at its ply-1 reply node.** That node is an ordinary cut node whose first act is a
  null move at about `depth − (7 + depth/3)`, followed by reverse futility and the rest of the interior's pruning. Our ply 1
  has none of these.
- The previous iteration leaves a best move in the TT for every node it visited. Ours stores no node best move
  (`ENABLE_NODE_TT` off); the move cache plays that role.
- No giant's time manager needs a value for every root move.

**So our pre-search plus root razoring, and the giants' cheap ply-1 cut nodes, are two answers to the same job: making bad
late root moves cheap.** Ours skips them, using stored values, and revives them through the pre-search. Theirs searches each
one with a quick null-move test. A root that removes ours without adding theirs is an incomplete replacement.

## 5. Configuration register: every root configuration tried

No configuration below is rejected for good. Each non-winner has a written re-test trigger, and the triggers are reread at
the start of each search stage. "Untuned" means its margins were not refitted. "Incomplete" means a consumer from §2 has no
supplier.

⚠️ **2026-11-29: the interior below the root changed under every row here.** Gen 7.9 caps interior reductions at 2 plies
and drops the interior near-miss re-search (`LMR_RED_CAP 2`, `VERIFY_MARGIN 0`; OPTIMIZATION_LOG 11-29). The root's own
near-miss rule (`ROOT_LMR_VERIFY_MARGIN`) and every root knob are unchanged, but each row was measured on the older interior.
Triggers that name an interior pruning or reduction change have fired; reread them before the next root stage.

| config | knobs (on top of defaults) | depth-10 screen (WAC / STS / quiet nodes vs A0) | games | status | re-test trigger |
|---|---|---|---|---|---|
| **A0 today** | — | 249 / 2037 / — | — | default | — |
| A1 pre-search values replaced (diagnostic) | `PRESEARCH_TAIL_MODE=3` | 245 / 1954 / −4.0% (WAC +23% nodes) | — | diagnostic: the values matter on tactics | — |
| A2 razor off | `ENABLE_ROOT_RAZOR=0` | 257 / 2079 / +7.2% (WAC +27%) | — | trades nodes for accuracy | when a cheap ply-1 node exists (H1) |
| A3 pre-search subset | `ENABLE_PRESEARCH_SUBSET=1` | 250 / 2040 / −2.9% (WAC −3.5%). **12-10 on gen 7.11 (#325, UCI):** bench 256 / +2.6% nodes, pinned time **1.039** (faster 1 / 7); equal-work WAC +7 / −1 / +2, STS **−54 / −57 / +19** | not played | ~~candidate~~ **no longer saves anything on gen 7.11**: more nodes, slower, STS down at the two small budgets (registered nodes −1 … −5%, STS ±30: both missed) | a pre-search reshape, or when the interior's ordering changes again |
| A4 cascading tables | `ENABLE_ROOT_PRESEARCH=0 ENABLE_ROOT_RAZOR=0 ENABLE_PRESEARCH_OFF_SORT=1 PRESEARCH_OFF_SORT_MODE=2 ENABLE_ROOT_TABLE=1` | **258 / 2086** / +7.4% (WAC +18%) | #228 (2,000 g, 10+0.1): **−16.7 (95% −30.6 … −2.9)**, 0 forfeits. Per searched move: time 0.247 vs 0.240 s mean (+2.9%), 0.210 vs 0.197 median (+6.6%); depth 11.5 vs 11.4; nodes 354k vs 342k; nps level (1,432k vs 1,426k) | BEHIND, INCOMPLETE (no ply-1 cut node) AND UNTUNED; it also spends more clock per move (the time manager's node share counts every root move without the pre-search: H2) | H1's games; a time-manager share fix; again after retuning |
| A5 pre-search one ply shallower | `ROOT_PRESEARCH_REDUCTION=2` | 243 / 1962 / −22.6% (WAC −13%). **12-10 on gen 7.11 (#325, UCI):** bench 246 / −10.5% nodes, pinned time **0.955** (faster 7 / 7); equal-work WAC **−7 / −5 / +2**, STS −8 / +51 / −24 | not played | open: 4.5% faster, STS level, WAC lost at 25k-100k nodes and level at 249k. Missed the registered games bar on WAC only (sum −10 vs ≥ −6); a 4.5% speed gain is far under what games resolve (≈ +3 expected) | pair with another root or interior node saver (a bundle the games can resolve), or a WAC read at play budgets (≥ 325k nodes) |
| Sept: root LMR with the pre-search off | (09-03 arms) | — | −25.0 ± 19.6 at equal nodes (1,668 g), −11.7 ± 30.0 (713 g) | INCOMPLETE (no root table, no best-move exemption, no ply-1 cut node), v1 eval | after H1, with C4's supports |
| Sept: tiered sort with the pre-search off | `PRESEARCH_OFF_SORT_MODE=2` + table | v1: +2.7% nodes, WAC −7, STS −82 | — | superseded by A4 on today's engine | — |
| C1 razor reduces instead of skipping | `ROOT_RAZOR_REDUCE=1` | 234 / 1990 / +5.1% (WAC +10.7%, game −1.0%) | — | WORSE at depth 10 (fewer solves, more nodes): the reduced searches' bounds feed the next iteration's razor | a depth-aware store (`last_real_depth`) or the history-signalled razor |
| C2 / C3 aspiration re-centred | `ASPIRATION_RECENTER=1` / `2` | 253 / 2050 / +1.1% · 253 / 2009 / +4.0% (game −2.9 / −1.8%) | — | NO GAIN: failed-pass nodes unchanged (WAC 12.7 / 12.5 M vs 13.0 M) | a reason the windows fail (delta vs eval scale) |
| C4 A4 + root reductions | A4 + `ENABLE_ROOT_LMR=1 ROOT_LMR_EXEMPT_BEST=1` | **197** / 1909 / −38.7% (game −31.3%) | — | TACTICAL COLLAPSE: our index-keyed root LMR schedule is far deeper than SF19's 0-3 plies | a root LMR shaped like SF19's, on top of H2 |
| C5 A4 + re-centred aspiration | A4 + `ASPIRATION_RECENTER=2` | 256 / 1956 / +6.8% | — | ≈ A4 | — |
| **H1 / H2 A4 + ply-1 null move (+ reverse futility)** | A4 + `PLY1_NODE_PRUNE=1` / `3` | H1 257 / 1945 / −5.0% (WAC −11.3%, STS −16.6%, game −4.6%) · **H2 253 / 2083 / −5.0% (WAC −18.6%, STS −15.6%, game −6.9%)**; ply-1 null cuts 73% of tries on WAC | #231 + #234: H2 vs today, 10+0.1, 2,000 g (1,450 g seed 231, paused while the owner gamed, then 550 g seed 2341, same binary `r3pgo`; pooled): **−6.3 (95% −19.5 … +7.0)**, pentanomial [163, 141, 407, 147, 142], 0 forfeits, 0 disconnects. The halves agree (−6.9 over 1,450 g; −4.4 ± 24.3 over 550 g). Per searched move: time 0.246 vs 0.242 s mean (+1.7%), 0.202 vs 0.198 median (+2.0%); depth 11.7 vs 11.5; nps 1,475k vs 1,503k (−1.8%) | **LEVEL** by #231's registered rule (inside ±2σ), 11-14. **The first pre-search-free root below today's nodes on every set and level in games**; it closes most of A4's −16.7 (the ply-1 cut node, as §6 claims; the two reads overlap, so "most" is a point-estimate statement). Still spends +1.7% clock per move; untuned | (LEVEL's registered next steps) `TM_NORM` calibrated to equal mean time per move; a root reduction with a near-miss rule (L1-L3's trigger); then compared again after retuning, as a finalist (JUDGING-SEARCH-IDEAS) |
| **R3 `nd`: H2's successor with a shallower tail** | `PLY1_V2=1 PLY1_NODE_PRUNE=3 ENABLE_ROOT_PRESEARCH=0 ENABLE_ROOT_RAZOR=0 ENABLE_PRESEARCH_OFF_SORT=1 ENABLE_ROOT_TABLE=1 ROOT_TABLE_REPLY_SCORES=1 PRESEARCH_OFF_SORT_MODE=2 ENABLE_ROOT_ALPHA_DECAY=1` on gen 7.15 | bench 258 / −19.2% nodes, game100 58 / −12.4%, STS300 164 (base 171); pinned time **0.934** (8 of 8); equal-work WAC sum +18 (#365, 12-26) | 10+0.1, 4,000 g: **+17.2 (95% +9.1 … +25.3)**. Judges: SF18 **−2.33 pp, z −1.26**, SF1.1 +0.47 pp, pooled z −0.67 | **A gain in self-play that misses the SF18 rule: a finalist, untuned, not proposed.** At 250,000 nodes a move it gains as well: **+20.3 (95% +12.1 … +28.6)**, 4,000 g (#365e, 12-27), so the clock does not explain it. Set aside 12-27 (owner), to return from another angle | once block 3 (#367, on today's root) is in production or closed: one of the angles in `active/ROOT-REPLACEMENT-DESIGN-2026-12-23.md` §7, then a full new set of tests |
| R2 `p3`: today's root + both ply-1 cuts | `PLY1_V2=1 PLY1_NODE_PRUNE=3` on gen 7.15 | bench 251 / −1.0% nodes, game100 +4.7%; pinned time **1.053** (0 of 8); equal-work WAC sum −6 (#365) | not played (time bar 1.02) | the cuts do not pay while the pre-search and the razor stay | a pre-search-free root (where they are in use) |
| L1 / L2 / L3 H2 + gentle root reductions | H2 + `ENABLE_ROOT_LMR=1 ROOT_LMR_EXEMPT_BEST=1` and `ROOT_LMR_DIV=12` / `16` / `12 ROOT_LMR_MIN_IDX=5` (#232, 11-14) | WAC **233 / 239 / 238** at +5.4 / +8.6 / +4.1% nodes vs H2; STS 2058 / 2035 / 1951 at −20.6 / −21.2 / −18.2%; quiet −23.2 / −26.7 / −24.6%; game −25.2 / −16.3 / −24.6%. L1 against today (A0): nodes −33% STS, −27% quiet, −30% game, STS 2058 vs 2037, WAC 233 vs 249 | — | FAILED the registered WAC veto (within 4 of 253). BEHIND, INCOMPLETE: the root reduction re-searches only fail highs (1-2% of reduced moves) and has no near-miss rule, while the interior's root side re-searches 86-97% of its reduced fail lows (VERIFY; S5 Stack 0); and its linear schedule takes 1 ply from index 3 (SF19: about 0 plies at the root's PV node before move ~8). WAC also costs MORE nodes, not fewer | a root reduction with the interior's near-miss rule, or SF19's PV-node shape; or a node-limited / timed read where WAC is not the veto |
| V1 / V2 / V3 L1 + near-miss verify | L1 + `ROOT_LMR_VERIFY_MARGIN=1000` / `3000` / `16000` (full-depth verify; #235, 11-14) | vs H2: WAC **240 / 251 / 254** at +27.6 / +17.0 / +9.3% nodes; STS 2048 / 2052 / **1912** at −0.8 / +2.5 / +3.9%; quiet +0.6 / −3.2 / −5.9%; game −1.3 / −2.0 / −2.6%. Verifies 23% / 48% / 95% of reduced moves; rescued (verify beat alpha) 0.3-0.8% of verifies | — | V2 and V3 PASS the registered screen rule (WAC ≥ 249, nodes below H2 on 2 of 3) but the saving is gone (≤ 6%, under the 35% Elo-visibility bar) and STS falls 31 / 171. ★ V3 recovering WAC REFUTES the side-effect reading: L1's lost solves are the reduced moves' own fail lows. The near-miss rule buys WAC back only by buying the reduction back: not a games candidate | a discriminating near-miss signal (the fail-low bound does not discriminate: memory root-razoring-needs-scores-not-bounds), e.g. a reduced verify (`ROOT_LMR_VERIFY_RED=1`) or history |
| P1 H2 + SF19's root shape | H2 + `ENABLE_ROOT_LMR=1 ROOT_LMR_EXEMPT_BEST=1 ROOT_LMR_DIV=12 ROOT_LMR_MIN_IDX=8` (#235) | WAC **243** at +19.5% nodes; STS 1984 at −17.4%; quiet −20.8%; game −17.6% | — | FAILED the WAC veto, like L1-L3 | with SF's PV-node reduction adjustments, not only a later start |
| V4 near-miss verify one ply short | L1 + `ROOT_LMR_VERIFY_MARGIN=3000 ROOT_LMR_VERIFY_RED=1` (#240, 2026-11-14; H2 rerun beside it: WAC 253, STS 2083) | WAC **243** at +11.0% nodes vs H2; STS 1903 at −20.8%; quiet −22.9%; game −18.5%; 26,474 verifies rescued 179 | — | FAILED the registered bar (WAC ≥ 251 and nodes −5%): a verify one ply short rescues almost nothing (0.7%), so it behaves like L1 | a near-miss signal that discriminates (history, or the move's static gain), not a shallower verify |
| H3 today + ply-1 null move | `PLY1_NODE_PRUNE=1` | 252 / 1980 / −5.5% (WAC −2.2%, game +1.5%). **12-10 on gen 7.11 (#324, UCI bench):** alone 249 / +0.5% nodes; with ply-2 null (`NULLMOVE_CURDEPTH_MAXI=2`) 246 / +0.7%, time 1.039, equal-work STS −49 / −21 / −102; + the eval gate 246 / −3.4%, time 0.992, STS −16 / +19 / −125 | — | small: the razor already dismisses most bad moves (null tried 5.7k vs 79k in H1). On gen 7.11 it costs STS at 249k nodes with no speed gain (S4 audit 12-10) | if H2 wins, as the hybrid control; a pre-search-free root |
| D1 A4 + reply scores kept | A4 + `ROOT_TABLE_REPLY_SCORES=1` | 257 / 2020 / +5.2% (game −1.7%) | — | no material effect | — |
| owner hybrid: history-signalled razoring | not built | — | — | parked | when the history stage (S5) starts |
| owner hybrid: razor as a reduction | C1 is its first form | — | — | see C1 | — |

## 6. Claims, and what would falsify them

| claim | falsified by |
|---|---|
| The pre-search and root razoring are one mechanism (the pre-search's main job is reviving razored moves). | With the razor on, a sorted pre-search-off path keeps the played-move-razored rate and the node count level. |
| H2's ply-1 cuts lose important moves (owner 11-13). | **11-14 #239, not supported at depth 7:** footprint regret vs today, changed-move win% H2 50.0 / 51.4 (game_regret_set / _v2), A4 49.8 / 50.8, neutral arm 50.4 / 49.6: within 2pp of neutral on both sets, and H2 ≈ A4 (the cuts change no more moves than the missing pre-search does). Critical positions 20-26 per set: unreadable. Re-test at a deeper fixed depth or with a false-cut audit (root moves a ply-1 cut dismissed that today's search ranks best) if H2's games turn negative. |
| A4's deficit comes mainly from the missing ply-1 cut node. | H1 does not reduce A4's nodes under failing late root moves (`late_faillow_nodes`), or H1 stays behind A0 at equal time. **11-14: supported, not proven.** H2 (A4 + the ply-1 cut node) went from A4's −16.7 to −6.3 over 2,000 g each, LEVEL; the two intervals overlap. |
| The pre-search's prefix warming no longer pays. | The subset arm (A3) loses at equal time. |
| Failed aspiration passes are a real cost (9-14% of nodes on game positions). | A re-centred window (C2 / C3) cuts failed passes without cutting nodes. |

## 7. Counters to read for any root change

The `[root_r1]` line (`get_engine_move`'s end-of-search prints; counting only) gives:
- iterations, best-move changes, and where the winner's value came from (index 0 / main / pre-search / synthetic);
- root moves searched after index 0, and those raising alpha, by the same source split;
- searches whose played move had been razored;
- aspiration nodes, the nodes in failed passes, and the pre-search's part of those;
- nodes under late root moves, and under those that failed low (`late_nodes`, `late_faillow_nodes`);
- the ply-1 cuts (`ply1_rfp_cuts`, `ply1_null` cuts / tries).

Read it together with `[node_split]` (the pre-search's node total), `[razor_audit]` and `[aspiration]`. The suite totals are
on the last line of a single-process run. Node totals come from summing `(nodes=` in the run's stderr; the `[node_split]
total` field is per position only.
