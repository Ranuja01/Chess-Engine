# S5 singular extension: isolating the exclusion search (design, 2026-12-17)

**Status: SHIPPED as gen 7.14 on 12-21 (§12): the package `ENABLE_SINGULAR 1, SINGULAR_ISO 15, SINGULAR_MARGIN 12, SINGULAR_REST 3`.**
Built 12-18, after #355's binaries (10:20-10:22). Compiled and gated 10:47-10:51 during #355's node-limited
ladder (the owner's OK for a short run): syntax clean, plain and `-DSV2_SING_CHECK`. Written during the owner's gaming
hold of 12-17.

**Gate and first counts (bench, 300 positions, fixed depth; `chess_engine_uci_siso`, `_sisoc` = the check build):**

| setting | bench | singular eligible / gate passes / fires |
|---|---|---|
| default | **254 / 20,379,868** (== production; the check build too) | — |
| `ENABLE_SINGULAR=1` (ISO 0) | 255 / 23,537,954 | 284,213 / 26,205 / 14,430 |
| + `SINGULAR_ISO=1` | 255 / 23,526,252 (−0.05%) | 284,403 / 26,194 / 14,409 |
| + `SINGULAR_ISO=7` | 253 / 22,552,940 (−4.2%) | 288,836 / 27,884 / 14,217 |

- **C1 on the cold bench (ISO 0, check build): 26,205 tests; the list changed in 52 (0.2%); the searched part changed, so a
  move skipped or repeated, in 3; the move at the caller's index changed in 3; reallocated 0.** C1 is real but rare on a
  cold bench. Games, with warm killers and history, may differ: the check build can count there too.
- GATES and LEARN, not LIST, carry the node change (−4.2% against −0.05%).
- Fires are 55% of gate passes at ISO 0: `SINGULAR_MARGIN 2` per ply is tight (D4), so most tests extend.
- Node TT is still off in all of these; step 2 below adds it.

**As built (12-18), beyond §3:**
- **LIST swaps instead of copying.** `moves_list.swap(g_sing_spare[ply])` before the call and again after it. The inner
  search refills the spare's storage; the caller's storage, and the loop's `Move &move` reference into it, are untouched.
  A swap never moves elements, so the reference stays valid. The spare keeps its capacity, so nothing allocates once warm.
- **A second defect found while coding: the dangling reference.** Today (LIST off) the refill is `out = entry.moves`. If the
  rebuilt list outgrows the buffer's capacity (killers spliced in, for one), the vector reallocates, and the loop's `move`,
  which the singular block reads after the call, points at freed memory. The `-DSV2_SING_CHECK` counter `reallocated`
  measures how often.
- **LIST also restores two per-ply slots the exclusion search rewrites:** `g_evalStack[ply]` (the improving eval) and the
  lazy-eval record `g_lazy_ply` (as the null move already does). With `IMPROVING_EVAL_WINDOW 6`, a node at remaining depth
  7+ stores no improving eval, but its exclusion search (half the depth) does, so the caller's grandchildren at remaining
  depth 7-8 compare against an eval that should not be there.
- **GATES:** `excluding` is now computed before the null move. Gated: the null move, IIR, ProbCut's excluded move, and the
  cutoff's move-cache promotion.
- **LEARN:** gated: the cutoff's quiet history (killer, counter, butterfly, continuation, threat), its capture history and
  capture malus, the exit's history write and the exit's correction lesson.
- **Counters at bench:** `info string singular: eligible / gatepass / fire` whenever `ENABLE_SINGULAR` is on; under
  `-DSV2_SING_CHECK`, `singular list check: tests / changed / searched part changed / move at index changed / reallocated`.

## 1. Why singular needs this first

Singular extension (`ENABLE_SINGULAR`, off) has never had a fair test:
- before 08-24 it was starved: no site wrote the node's own move, so it never fired (memory
  `node-tt-dependency-starved-singular-and-ttmove`);
- the 08-24 "mirage" verdict (+9 WAC at fixed depth, -1 at equal nodes, STS -56) was measured with the shared move-list
  defect live (MOVEGEN-AUDIT C1) and with a margin about five to eight times tighter than its model (S5 audit D4);
- v2's exclusion search inherits most of S5 audit D2 (below).

So the record says "untested", not "neutral". SEARCH-DEFECT-REGISTER already lists it that way.

## 2. The exclusion search today (`sv2::negamax`, search_v2.cpp)

When the move loop reaches the TT move and the gate passes, the node calls `negamax` again **at the same ply**
(`cur_depth`) to half the remaining depth, with `g_excluded_move[cur_depth]` set and the window `(sb - 1, sb)`,
`sb = tt_score - SINGULAR_MARGIN * rem`. What that inner call shares with the node that called it:

| part | inside the exclusion search | effect on the calling node | SF19 |
|---|---|---|---|
| move list | `buildMoveListFromReordered(..., cur_depth, ...)` refills the per-ply buffer `g_moveBuf[ply]` that the caller is iterating by reference | the caller resumes at index i + 1 of a list rebuilt from the cache with the history as it is now; a move is skipped or searched twice whenever the order changed (MOVEGEN-AUDIT C1) | each call owns its `MovePicker` |
| null move | runs: `excluding` is computed after it | a null cut returns at least `sb`, "not singular" for a reason that has nothing to do with the alternatives | gated `!excludedMove` |
| IIR | can take a ply off (`ENABLE_IIR`, off today) | an exclusion search shallower than `rem / 2` | not gated |
| ProbCut | runs (`ENABLE_PROBCUT`, off today) and can choose the excluded TT move itself | the excluded move can cut the search meant to exclude it | skips `excludedMove` |
| cutoff: move-cache promotion (`updateMoveCacheForBetaCutoff`) | an alternative moves to the front of this position's cached list | the next visit searches that alternative ahead of the node's real best move | no persistent list |
| killers, history, capture history (cutoff), the node-exit history write | written from a search that lacks the best move | ordering learns from it | not gated |
| correction history | gated at the cutoff (`!excluding`), **not** at the fail-low exit | the exit lesson is a value without the best move, biased low: the correction tables drift pessimistic at singular nodes | not gated (inferred) |
| TT move write at a cutoff, `store_node_tt` | gated | none | gated |
| PV row (`updatePV(move, cur_depth)`) | written | the caller overwrites it when one of its own moves raises alpha; at a caller that fails low the row holds the exclusion's line, which nothing reads | none |
| `MalusList` (searched quiets / captures) | taken from the stack pool | none: the inner call gets its own entry | own lists |

## 3. Design: `SINGULAR_ISO`, one bit per part, default 0

`SINGULAR_ISO` is read only when `ENABLE_SINGULAR` is on, so production stays byte-identical whatever its value.

- **Bit 1, LIST.** Before the exclusion call, copy the caller's `moves_list` into a local vector; copy it back after.
  This gives SF19's semantics (the inner call has its own list) with a four-line change. The cost is one copy per
  singular test, and tests are rare (08-24 count: 3.8 M gate passes against 134 M eligible nodes).
  - Considered: Reckless's route, which runs the test once before the node builds its list and applies the extension when
    the loop reaches the TT move. It avoids the copy but moves the test ahead of ProbCut and of the list-dependent probes,
    and needs the extension carried to the TT move's index. **Recommendation (S5 audit open question 5): SF19's semantics
    through the copy now; revisit with S3's staged picker, which would give each call its own list anyway.** This is the
    owner's call; the copy is what gets built unless they say otherwise.
- **Bit 2, GATES.** Compute `excluding` at node entry, before the null move. Inside the exclusion search: no null move,
  no IIR, ProbCut skips the excluded move, and no move-cache promotion at a cutoff.
- **Bit 4, LEARN.** Inside the exclusion search: no killer, history or capture-history writes (cutoff and exit), and no
  correction learning at the exit. SF19 keeps these, so the arms are `SINGULAR_ISO 3` (its semantics plus our cache) and
  `7`.
- **Debug check** (`-DSV2_SING_CHECK`, counting only): with bit 1 off, compare the caller's list before and after the
  exclusion call and count the mismatches, which says how often C1 has been firing. MOVEGEN-AUDIT asked for this check.

## 4. Prerequisites and companions

- **The node's own move.** The cutoff write onto the node's existing TT entry runs when `ENABLE_SINGULAR` is on, but
  whether the parent's later store of that position keeps the move is unverified. `ENABLE_NODE_TT 1` (the node stores its
  own best move) is the safe base. The first measurement is the counters `g_sing_eligible`, `g_sing_gatepass` and
  `g_sing_fire` at fixed depth, with and without `ENABLE_NODE_TT`.
- **The margin (D4).** `SINGULAR_MARGIN 2` is SF11's per-ply number read in our millipawns, five to eight times tighter
  than SF11's model. Convert it by positional scale, not by the pawn (memory
  `convert-reference-constants-by-positional-scale-not-by-the-pawn`). Candidates are about 8 to 16 per ply. Test the form at
  one sensible value; the constant waits for the tuning pass (memory `settle-forms-now-tune-constants-near-the-end`).
- **Lazy generation (D3).** Turning singular on turns lazy generation off. `SV2_LAZY_GEN` is 0 today, so there is no
  effect.
- **The check extension.** Both extend forcing lines. A 2 x 2 with `CHECK_EXTENSION` comes after singular is shown live.
- **Later forms** (multi-cut, the negative extension, double extensions) come after the plain form has a fair read.

## 4a. Queue #356 (written 12-18 ~15:40, chained after #355; `selfplay/_queue_356.sh`)

Steps B-D of the plan below, after the owner's two test positions (A). Builds `chess_engine_uci_s5` (plain) and `_s5c`
(`-DSV2_SING_CHECK`) from the sources on disk at its start. Arms: **nt** = `ENABLE_NODE_TT=1`; **s7** = nt + singular +
`SINGULAR_ISO=7` + `SINGULAR_MARGIN=12`; **s3** = the same at ISO 3 (SF19's form, learning kept); **s7m2** = s7 at
today's margin 2 (record only). Margin 12: SF11's 2 per ply is in its units (PawnValueMg 128), about 16 mp per ply; 12
sits in D4's 8 … 16 band, a form test at one sensible value.

**Registered (12-18 ~15:40, before any run):**
- Counters: with node TT on, eligible rises 1.5 … 4x; C1 changes the list in 0.05 … 1% of tests; margin 12 fires on
  15 … 45% of gate passes (55% at margin 2).
- Screen: nt nodes −3 … +3% and time 0.97 … 1.03 vs gen 7.13; s7 nodes +3 … +20% vs nt; s7 WAC − base −4 … +6 per budget.
- Games (10+0.1, 2,000 g vs gen 7.13): nt centre 0, band −10 … +10; s7 centre +6, band −10 … +22.
- Rules: nt plays unless solved < 246 or WAC sum < −10; the singular arm (s7, else s3) also needs time / base ≤ 1.15.
  A gain goes to 40+0.4 and the judges, then to the owner.

## 5. Plan, after #355's build

1. Code bits 1, 2 and 4 and the debug check; all default off. Verify the default bench is unchanged
   (254 / 20,379,868) and syntax-check with and without the debug flag.
2. Counters at fixed depth (bench, WAC 300 at depth 10): `ENABLE_NODE_TT` alone, then with `ENABLE_SINGULAR` at `SINGULAR_ISO`
   0, 3 and 7. Report eligible, gate passes, fires and C1 mismatches.
3. An equal-work screen (pinned time and nodes; memory: measure node-increasing changes at equal work, not at fixed depth).
4. Register predictions, then play games: `ENABLE_NODE_TT` alone as the control arm, and node TT + singular +
   `SINGULAR_ISO 7` + the converted margin, each 2,000 games at 10+0.1 against gen 7.13. If either gains, follow with
   40+0.4: extensions often gain more at longer time controls.

## 6. Paying for the extension (research, 2026-12-19, during a gaming hold; no code yet)

The owner's question: are singular's extra nodes a calibration problem, because nothing is reduced elsewhere to match?
Read first-hand for this section: SF11, SF15.1, SF18, SF19 and Reckless. The nine-engine table is in
`archive/search/research-2026-10-22/SEARCH-AUDIT-REDUCTIONS-EXTENSIONS.md` §2d and §3.5.

### 6a. What #356's counters say (bench, node TT on, ISO 7)

| margin per ply | tests | fires | rate |
|---|---|---|---|
| 2 | 31,073 | 15,871 | 51.1% |
| 12 | 31,282 | 15,498 | 49.5% |

- Registered 15 … 45% at margin 12: **missed, high.** A margin six times wider moves the rate 1.6 points, so few tests land
  between the two bars. The outcomes look two-sided (the other moves are clearly worse, or clearly as good), so the margin is a
  weak lever in this range. D4's "five to eight times tighter" holds against SF11; SF18 / SF19 use about 0.9 internal units per
  ply, which is nearer to our 2 than to 12.
- The other half of the tests, about 15,800, cost a half-depth search each and change nothing afterwards.

### 6b. What the references do with the result

| result of the test | ours | SF11 | SF15.1 | SF18 / SF19 | Reckless |
|---|---|---|---|---|---|
| the others fall short | +1 | +1 | +1 … +2 | +1 … +3 | +1 … +3 |
| the others reach beta too (multi-cut) | nothing | return | return | return | return (a blend with beta) |
| TT score ≥ beta, no multi-cut (negative extension) | nothing | nothing | −2 | −3 | −3 |
| later moves, after the TT move was singular | nothing | reduced 2 plies **less** (~3 Elo) | 1 **less**, quiet TT move (~1 Elo) | node depth +1 | reduced **more**, up to ~2 plies, by how far the TT move stands clear |

- **Consensus:** the cost is paid in the failing half of the tests. Multi-cut is in every column of the October table (its summary counts eight of nine) and
  is as old as SF11; the negative extension is in eight of nine.
- **No consensus on the later moves.** Stockfish searches them deeper, Reckless shallower. The owner's idea is Reckless's
  direction, so it is a legitimate form to test and not a settled one.
- Inference, not measured: the later-move term has little room. When the extended TT move cuts, the node has no later moves, so
  it acts only at PV nodes and where the TT move failed to cut. The failing half has no such limit.

### 6c. Plan (after #356; step 1 builds nothing that plays)

1. **Count the failing half**, beside `g_sing_fire`: tests with `v >= beta`; of the rest, tests with `tt_score >= beta`; the
   remainder. Also nodes spent inside exclusion searches, and which gate drops the eligible nodes (remaining depth, TT depth,
   bound). This says how much each form below can save before any is judged.
2. **One knob, one bit per form**, default 0, read only with singular on:
   - 1 MULTICUT: `v >= beta`, not a mate score → return `v`, with no TT store and no learning.
   - 2 NEGATIVE: else if `tt_score >= beta` → the TT move one or two plies shallower. The references range from −1 (Ethereal,
     Weiss) to −3 (SF19); start at −2.
   - 4 LATER: after a singular TT move that did not cut, later moves are reduced more (Reckless's direction).
   Bits 1 and 2 act on disjoint results of the same test, so they can be read as one arm; bit 4 is a separate arm.
3. **Screen at equal time**, then games against gen 7.13 and against plain singular (s7), so the forms get their own read.
4. **Re-fit the reductions last**, for the form that survives: one offset on the late-move reductions, as h1 needed. This is
   the broad version of the owner's point; a fit made before the form is settled would have to be redone.

How s7's result in #356 steers this:
- a gain: 40+0.4 as registered, and bits 1 + 2 are tested on top of it;
- unresolved, or a small loss: **parked with this section as its partner**, not rejected;
- clearly harmful: step 1's counts first, since a 50% fire rate that no margin moves would be the lead.

## 7. The same trade in the check-extension record (2026-12-19, from our own notes)

The owner asked whether our check-extension work already covers "add the important nodes, and use the same information to
remove useless ones". It does, and it says the adding half alone does not pay:

| test | nodes (bench) | tactics at equal nodes (WAC, 25k / 100k / 249k) | games at 10+0.1 |
|---|---|---|---|
| no check extension (#286) | +1.3% per move in games | — | +2.8 (−9.1 … +14.6) |
| safe checks, form 1 (#289; ladder on gen 7.10) | +10.1% | +1 / +7 / +2 | −5.6 (−17.3 … +6.1), half a ply lost |
| king-must-move checks, form 3 (#288) | −1.9% | — | +3.1 (−8.2 … +14.4) |
| combo4: SF11's check rule + single reply + null-move threat (#318, gen 7.11) | +29.4% | +13 / +5 / +4 | −2.1 (−13.6 … +9.4); 40+0.4 −16.3 (−33.8 … +1.1), 0.9 ply lost |

- **Adding nodes bought accuracy per node and lost it again in depth**, every time it was large enough to see. Combo4 is parked
  for exactly this reason, with the trigger "when a node saver makes room".
- **The paying half was designed and never built.** A quiet check that loses its piece is exempt from LMR, late-move pruning,
  history pruning and futility (`lmr_eligible` in `sv2::score_move` still requires `!move_is_check`), so it is searched at full
  depth. Checks whose piece is attacked and lost were 53-69% of the checks the extension could take and 3.8% of all WAC nodes
  (#277, captures included; the quiet share and the nodes below them were not counted). SF11, SF18, SF19 and Reckless all
  prune such checks by their exchange value at shallow depth. Design: `archive/search/SWEEP3-S2-1-CHECK-EXTENSION-2026-11-20.md`
  §5.6, knob `CHECK_LOSING_LMR`, with the helper `quietCheckIsSafe` already in the code.

**So singular and checks have one shape:** one test, two uses. The test that says "this move matters" also says which moves do
not, and we use only the first answer in both places.

**Added to the plan of §6c:**
5. Build `CHECK_LOSING_LMR` (default 0). Count first: losing quiet checks and the nodes below them. Then screen it alone; it
   touches checks, not the TT move, so it can share a build with §6c's bits, but it gets its own arm.
6. If it saves nodes at level accuracy, it is combo4's partner: the 2×2 {saver off, on} × {combo4 off, on}. Combo4's registered
   trigger asks for a saver of about 15% of nodes per ply, so multi-cut, the negative extension and this one may be needed
   together.

## 8. The three node savers: written, not compiled (2026-12-19, during the gaming hold; owner: "yes go ahead with those three")

The code is on the local branch `node-savers`, in a separate working copy (`E:\chess_data\wt_node_savers`), so a restart of
#356 cannot pick it up. Everything is off by default.

| knob | what it does |
|---|---|
| `SINGULAR_REST` 1 | multi-cut: the other moves reach beta too → return that score, not stored by the parent; from ply 3 down |
| `SINGULAR_REST` 2 | negative extension: TT score ≥ beta → the TT move `SINGULAR_NEG_EXT` (2) plies shallower |
| `SINGULAR_ISO` 8 | no reverse futility inside the exclusion search |
| `CHECK_LOSING_LMR` 1 / 2 | a quiet check that loses its piece is reduced / also pruned where a losing capture is |

**Found while writing:**
- **The parent stores what a child returns, at full depth.** A multi-cut value rests on half the depth, so it uses the flag
  reverse futility already has for "do not store me". The pre-search calls ply 2 directly and ignores that flag, hence ply 3.
- **The exclusion search can return on the static eval alone** (reverse futility; the remaining depth is halved, so it is often
  inside the rule's depth limit). It says "not singular" without trying a move: the argument that gated the null move in ISO
  bit 2. #356's s7 runs with this hole. Stockfish 18 and 19 skip that cut when the TT move is quiet. `SINGULAR_ISO` 15 closes
  it; the counting build says how often it happens.
- A stopped search returns 0, which could read as "reaches beta"; multi-cut checks the stop first.
- Pruned moves cannot cause a false multi-cut: their bounds stay below the test's own bar.

**Registered before the first compile** (bench, depth 10; s7 = #356's arm, 255 / 23,277,707):
- off = 254 / 20,379,868, and s7 with the new knobs at 0 = #356's number exactly;
- of the tests that do not extend: multi-cut 50 … 80%, negative 5 … 25%; 10 … 40% of the multi-cuts on the eval alone;
- nodes against s7: multi-cut −3 … −10%, negative −1 … −5%, both −4 … −12%;
- ISO 15 against ISO 7: nodes +0 … +4%;
- nodes against production: `CHECK_LOSING_LMR` 1 −1 … −4%, 2 −2 … −6%; solved −4 … +1.

Check script: `E:\chess_data\node_savers\gate.sh` (two builds, fourteen fixed-depth benches, nothing timed). It runs when the
owner is done gaming, before the hold is lifted.

## 9. The check script's results (2026-12-19 16:36, box held; fixed depth 10, nothing timed)

**Gate passed.** Off = 254 / 20,379,868 (production), and s7 with the new knobs at 0 = 255 / 23,277,707 (#356's number), in both
the plain and the counting build.

| arm (all with the node TT, margin 12) | solved | nodes | against s7 | against production |
|---|---|---|---|---|
| s7 | 255 | 23,277,707 | | +14.2% |
| s7 + multi-cut | 252 | 21,261,690 | −8.7% | +4.3% |
| s7 + negative extension | 254 | 21,119,215 | −9.3% | +3.6% |
| s7 + both | 247 | 21,242,889 | −8.7% | +4.2% |
| ISO 15 | 253 | 22,994,877 | −1.2% | +12.8% |
| ISO 15 + multi-cut | 255 | 21,059,816 | −9.5% | +3.3% |
| **ISO 15 + both** | 251 | 20,690,433 | **−11.1%** | **+1.5%** |
| `CHECK_LOSING_LMR` 1 (no node TT, no singular) | 244 | 18,272,324 | | −10.3% |
| `CHECK_LOSING_LMR` 2 (same) | 246 | 17,796,933 | | −12.7% |

**Against the registered predictions:**

| prediction | measured | |
|---|---|---|
| of the tests that do not extend: multi-cut 50 … 80% | 68% (10,801 of 15,784) | hit |
| negative 5 … 25% | 12% (1,842) | hit |
| 10 … 40% of the multi-cuts on the eval alone | 5% (571) | **miss**: the hole is small |
| nodes against s7: multi-cut −3 … −10% | −8.7% | hit |
| negative −1 … −5% | −9.3% | **miss**: twice the saving, from a sixth as many tests |
| both −4 … −12% | −8.7% (ISO 7), −11.1% (ISO 15) | hit |
| ISO 15 against ISO 7: +0 … +4% | −1.2% | **miss** (sign) |
| `CHECK_LOSING_LMR` 1 −1 … −4%, 2 −2 … −6% | −10.3%, −12.7% | **miss**: far larger |
| its solved −4 … +1 | −10, −8 | **miss**: it costs tactics |

**What it says, and what it does not:**
- The savers pay back most of the extension's nodes: +14.2% becomes +1.5% for the full package. Nodes at a fixed depth are not
  strength; time, the equal-work ladder and games come next.
- The two savers overlap: at ISO 7 both together save no more than either alone. One bench cannot say why.
- Solved counts between 247 and 255 across near-identical arms are mostly noise. 244 for the losing checks is at the edge of it,
  but the direction is the one the check record gives (§7): fewer checks searched, fewer tactics found.
- Two thirds of the quiet checks lose their piece (453,289 of 680,795), and 19% of the tree sits under them. That is why the
  prediction was too small. The knob stays the partner of the parked combo4, never a candidate alone.
- The exclusion searches themselves are 4.6% of s7's nodes (1,074,516); the rest of the +14% is the extended subtrees.

**The package for games: ISO 15 + `SINGULAR_REST` 3**, the complete form, chosen by design and not by its solved count.

## 10. #356 in games: the node TT alone (2026-12-19 18:25)

**Leg N, `ENABLE_NODE_TT` alone against gen 7.13 at 10+0.1: −9.0 Elo (95% −20.7 … +2.6), 2,001 games**, +576 −628 =797. Unresolved,
inside its registered band (0, −10 … +10), leaning down. Depth (13.2) and speed (1.360 against 1.364 M nodes a second) are
the same on both sides, so if the loss is real it is not a cost in speed. No cause is known.

**Leg S (singular alone, 2,000 games) was skipped on purpose** (owner's OK, 12-19): the package of §9 replaces it.

**Consequence for #358:** the package must not carry the node TT unseen. It is benched with and without `ENABLE_NODE_TT`, and plays
without it unless that leaves under 70% of the singular tests. Registered: 85-95% of them survive.

## 11. #358 and #359: the package in games (2026-12-20)

**The package plays without the node TT.** Without it, 28,084 of the 30,350 singular tests that pass the gate remain (93%; registered
85-95%). So the package is **pk0 = `ENABLE_SINGULAR=1,SINGULAR_ISO=15,SINGULAR_MARGIN=12,SINGULAR_REST=3`**, bench 250 / 20,978,963
(+2.94% nodes against production's 254 / 20,379,868).

**Screen (#358, 09:12-09:27):**
- Pinned bench ×7 on core 5: package / base **1.041** (slower in 7 of 7; bar 1.10). Rounds 1-3 were marked disturbed (my light reads);
  all seven agree.
- Equal-work ladder against gen 7.13's fingerprint at 25k / 100k / 249k: **WAC +1 +1 −8 (sum −6; bar −10)**, STS −11 +77 +16 (sum +82;
  STS300 resolves arm against arm only to ±150). Passed.

**Games, leg P (#358, 09:27-22:55; a gaming hold 19:00-21:26): pk0 against gen 7.13 at 10+0.1 UHO, both on the same plain build
(`ns`, the node-savers branch without the training profile): +23.5 Elo (95% +15.6 … +31.4), 4,000 games**, +1252 −982 =1766, 53.4%,
pentanomial [108, 426, 743, 534, 189]. **Registered centre +6, band −8 … +20: above the band.** No forfeits, disconnects or new crash
dumps.

| per engine (searched moves) | mean s | depth | nodes / move | nodes / s |
|---|---|---|---|---|
| gen 7.13 | 0.224 | 13.4 | 323,000 | 1,441,835 |
| pk0 | 0.221 | 13.6 | 299,341 | 1,356,117 |

- The package is about 6% slower per node and still reaches 0.2 ply deeper in the same time.
- Read while running at 1,200 games (+16) and 2,600 (+21); not stopped early, all 4,000 played as registered.
- **Which part carries the gain was not measured.** The only part played alone is the node TT (−9.0, §10), and it is not in the package.
- The registered centre was about 17 Elo too low. The savers (§9) had never played before this leg.

**Next (#359, running): leg C**, pk0 against gen 7.13 at 40+0.4, 1,000 games (seeds 359201+; registered before #358's result: centre +6,
band −10 … +22), started 23:10, then the judges (3 SF18 + 3 SF1.1 seeds, node-limited). It is a form choice: it ships only on a 95%
lower bound above 0, the judges, and the owner's yes.

**Before an install, if it ships:** the package's code is on branch `node-savers`, not the main branch. Merge it (with `ply1-port`) on
a quiet box, rebuild, check that the default bench becomes 250 / 20,978,963 and the old fingerprint returns with the package off,
then make a training-profile build **with the package on** (the profile follows the code that runs), and a smoke match.

**The check-extension pair in the same queue (#358):** combo4 (`CHECK_EXT_FORM=4,SV2_SINGLE_REPLY_EXT=1,SV2_NULL_THREAT=1`) on gen 7.13:
265 / 23,762,501 (+16.6% nodes), ladder WAC +7 +6 +2 (sum **+15**), STS sum +7. With losing checks reduced (`CHECK_LOSING_LMR=1`):
257 / 21,878,356 (+7.4%), WAC +4 +1 −5 (sum **0**), STS sum −55. The reduction alone: 244 / 18,272,324, WAC sum −6. **Reducing the losing
checks gives back the tactical gain**, so they are the same checks: the pair does not go to games. The losing checks stay unreduced, and
combo4 stays parked on its trigger (defect register).

## 12. Shipped as gen 7.14 (2026-12-21)

**Leg C (#359, 40+0.4, 1,000 games): +20.5 (95% +5.2 … +35.9), z 2.62**, +295 −236 =469, pentanomial [24, 115, 178, 144, 39]; registered
centre +6, band −10 … +22. Depth 16.8 vs 16.5, nps −7% (1,433,884 vs 1,544,602). The gain holds with 4× the time (C ≈ 87% of P).

**Judges (#359, 10:22-14:27; ours 250k nodes, SF18 1,100, SF1.1 320k; 250 games per seed and arm, ctl = gen 7.13 on the same build):**

| judge | seed | pk0 | ctl | pk0 − ctl |
|---|---|---|---|---|
| SF18 | 359311 | 74.6% | 77.4% | −2.8 |
| SF18 | 359312 | 76.8% | 71.0% | +5.8 |
| SF18 | 359313 | 76.0% | 71.2% | +4.8 |
| SF1.1 | 359411 | 62.0% | 61.6% | +0.4 |
| SF1.1 | 359412 | 64.0% | 58.6% | +5.4 |
| SF1.1 | 359413 | 64.4% | 64.2% | +0.2 |

Pooled **+2.30 pp ± 2.85, z +1.58**; SF18 +2.60 pp (z +1.35), SF1.1 +2.00 pp (z +0.94). 0 warnings, no leg dropped. The ship rule
(self-play lower bound > 0, SF18 > −1σ, SF1.1 not negative) is met; the owner had said at 12:20 "if it stays ahead like this that we can
ship". About 80% of the self-play gain reached the outside judges (gens 7.12 and 7.13 kept about half).

**Merge (12-21 12:30-14:29):** branch `gen714` = NN-ENgine + `node-savers` + `ply1-port` (both clean), the gen 7.14 preset block, the id,
and `ENABLE_SINGULAR` in the order probe's tag (so the warm profile splits the arms). Checked on a plain build before the judges finished:
default 250 / 20,978,963 with the singular counters equal to pk0's; `ENABLE_SINGULAR=0` 254 / 20,379,868 (gen 7.13); `PLY1_V2=1` with
singular off the same, and with it on equal to the default. #359's leg A (a3 on gen 7.13) was stopped before its first chunk, and
#360 builds, gates, installs and profiles gen 7.14, then plays a3 on top of it. The install's numbers: OPTIMIZATION_LOG and BASELINE_PERF.

**What is still open:** which part carries the gain (the extension, multi-cut, the negative extension, the isolation bits) was never
split, and the margin (12) was set once by the form rule, not tuned. Both belong to the end-of-program tune (`SINGULAR_MARGIN`,
`SINGULAR_MIN_DEPTH` are levers there); a leave-one-out on REST is the cheap first split if one is wanted earlier.
