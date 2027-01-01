# Inherited rules audit: what the first search still decides inside the rebuilt one (read 2027-01-01)

## Summary
- Read only: no engine was run, so every share below is either taken from an older count in the notes or marked "not counted". Grades as in `README.md`.
- **1. In the lightest endings (no more than two phase units: pawn endings, one or two minors, a single rook) every late quiet move loses a flat two plies,
  from the second move on, at every remaining depth (SEEN).** The old depth table still decides there, and since gen 7.9 the cap of two plies sits on top of it.
  This is not the rule that won in October (that one took up to ten plies) and not the common rule either: it is a third form that no test has ever judged.
  `ENDINGS-READING.md` section 3.2 describes the October form; that description is out of date.
- **2. The null move's depth comes from the same table, which stops growing at iteration 14 (known form, new scope).** From iteration 14 on, a null move at ply 8
  or deeper is "pass, then quiescence" whatever depth is left: 11 plies left at iteration 20, 15 at iteration 24. The count that closed this as harmless was made
  at depths 10 to 12, where the references do the same. Switching the null move on in endings (the plan of `ENDINGS-READING.md`) would apply this form exactly
  where iterations are deepest and zugzwang is most common.
- **3. The continuation table is halved every 16 × `DECAY_INTERVAL` nodes of one search (2.0 to 3.2 million), so it is never halved at 10+0.1 and several times a
  move at long time controls (LIKELY).** The reduction constants that read this table were fitted at 10+0.1. The header says these tables "are not aged".
- **4. Killers and the counter-move are exempt from reduction, and through that from late-move pruning and futility (SEEN; tested 08-31 on the old search).**
- **5. No null move after a capture (SEEN; never tested alone; no reference has it).**
- Also: seven places where `SEARCH-V2.md` and the code differ (section 3).
- Least sure: the size of 1 (the share of game time spent at phase 2 or less was not counted), and the sign of 2.

## 0. What was read
`search_v2.cpp` (`negamax` from entry to the move list, `score_move` to the reduced scout, `qsearch`), and in `search_engine.cpp`: `depth_reduction`,
`lmr_phase_scale`, `reduced_search_depth`, `lmr_frac_graded_target`, `increment_node_count_with_decay`, `is_repetition_key`, the phase ladder at the top of the
root search, the shipped preset block. `search_engine.h` for the defaults, `uci_main.cpp` for what the UCI binary overrides (`TIME_CHECK_NODES 2048`, its own copy of
the `STANDARD` tables). `legacy/old_CE/search_engine.cpp` and `.h` for the origin. References: Stockfish 11 `search.cpp`, Ethereal 12.50 `search.c` (the gates
of the null move and of the reductions only). Weiss, Berserk and Koivisto were not opened for this report; where the table says "references" without a name it
rests on `S5-PRUNING-AUDIT-2026-11-13.md` section 1 and `ENDINGS-READING.md` section 1.

The known rule `isUnsafeForNullMovePruning` is not listed.

## 1. Every inherited rule that runs at the shipped settings

"v1" = present in `legacy/old_CE` (file and line given once). rd = plies left at the node (`depth_limit - cur_depth`). D = `depth_limit`, the iteration's depth
plus the extensions on the path.

| # | rule | where | since | acts in | references | tested? | verdict |
|---|---|---|---|---|---|---|---|
| 1 | Light endings skip the common reduction: `lmr_phase_scale` returns 0 at phase ≤ 2 and `reduced_search_depth` returns the table's target | `search_engine.cpp` | v1 table (`old_CE/search_engine.h:74-79`); the phase rule later | every reducible quiet at phase ≤ 2 | log product of rd and move number everywhere | October (#120) in its old form only; the form that runs now never | **test** (finding A) |
| 2 | Phase scale on the reduction: product × 2.0 / {1.5, 1.75, 2.0, 2.25} by material | `lmr_phase_scale` | v1 | every reduced move; more reduction with all pieces on (× 1.33), less at phase 3 to 8 (× 0.89) | none scales the reduction by material | not alone since the rebuild | keep until the retune; a tune lever |
| 3 | Null move's target depth from `DEPTH_REDUCTION[D]` − 2, − 1 more at D ≥ 10; the table is 12 for every D ≥ 14 | `negamax`, `depth_reduction` | v1 (`old_CE/search_engine.cpp:1287`, `:1625`) | every null move; 91 to 96% of null children start at remaining depth 0 (older counts at depth 10 to 12) | R = 3 to 4 + rd/4 to rd/6 + a term in (eval − beta); SF11 verifies at rd ≥ 13 | `NULLMOVE_EXTRA 2` was; the flat part of the table never | **test** (finding B) |
| 4 | Null move only at ply ≥ 4 (root side) / ≥ 3 (other side) | `negamax` (`NULLMOVE_CURDEPTH_MAXI/_MINI`) | v1 | plies 1 to 3 | none has a ply gate; SF11's `nmpMinPly` exists only during verification | yes, #324: stays | keep |
| 5 | Null move only when D ≥ 5; child futility only when D ≥ 5 | `negamax`, `score_move` | v1 (`old_CE:765`, `:919`) | iterations 1 to 4 only | a gate on rd, not on the iteration | no | keep (costs nothing: those iterations are a few thousand nodes) |
| 6 | No null move when the last move was a capture | `negamax` | v1 | every node reached by a capture | none (SF11: only "last move was not a null"; Ethereal 12.50 the same) | no | **test** (finding E) |
| 7 | Null move without an eval test and at PV nodes | `negamax` (`ENABLE_NULL_EVAL_GATE 0`) | v1 | every node that passes the gates | all: eval ≥ beta, not at PV nodes | the eval gate was tried and left off; known (S5 audit §1.3) | known; pair it with 6 |
| 8 | Killers and the counter-move among the first nine moves are never reduced, so never late-move pruned and never futility pruned | `score_move` (`PROTECT_KILLERS 1`, `PROTECT_MAX_IDX 8`) | 2026-08-31, on the old search | up to three quiets a node | Ethereal: one ply less reduction for them; SF11: nothing | +12.4 ± 9.4 (5,276 games) before the rebuild | **test** (finding D) |
| 9 | In check: no reduction, no late-move pruning, no futility for any evasion. A checking move is never reduced (unless it loses material) and is extended, three per path | `score_move` | v1 | in-check nodes and checking moves | SF11 and Ethereal reduce evasions (Ethereal reduces king evasions more) and extend no plain check; SF11 prunes late evasions | extension forms 1 to 4 built, untested | keep; low (evasion lists are short) |
| 10 | Pin defenders: no child futility, no extra reduction for a move while a "relevant pin" exists; the test runs for every reducible move | `score_move` (`relevant_pin`) | v1 (`old_CE:765`) | reducible moves at rd 2 to 4 and all reduced scouts | none | no | keep (owner's part); its cost was not measured |
| 11 | Child futility at rd 2 to 4 only, on the child's eval, and only for reducible moves | `score_move` | v1 | as stated; at rd 1 the child's stand-pat does the same job | parent's eval, before the move is made | `FUTILITY_PARENT` built, off | keep (S4 holds it) |
| 12 | History decay by node count with a phase ladder at the root (125k / 150k / 200k; 150k otherwise) | `increment_node_count_with_decay`, root search | v1 (`old_CE:272-278`) | since gen 7.13 only the 16× branch: the continuation table | continuation tables are never aged | `DECAY_FIX 3` (gen 7.8) fixed the stale value; the 16× branch never | **test** (finding C) |
| 13 | `use_q_precautions`: an endgame root takes the bare eval at a horizon whose target is below 6 | `negamax` | v1 (`old_CE:273-280`) | with `QPREC_FIX 3`: iterations below 6 of roots at phase ≤ 6, outside check and outside null searches | none | S2-2, repaired in gen 7.8 | drop when convenient (nothing left to protect) |
| 14 | Quiescence stops at 10 plies | `qsearch` (`MAX_QDEPTH 10`) | v1 (`old_CE/search_engine.h:28`) | long capture and check-evasion chains | no cap (SF11 limits only the checks) | a mate at the cap was fixed (gen 5) | keep; a count of horizons at the cap exists |
| 15 | Draw by one repetition inside the search, tested before every child and at every quiescence node | `score_move`, `qsearch`, `is_repetition_key` | v1, keys repaired gen 6.5, path stack later | every node | the same rule | yes | keep |
| 16 | A stored score cuts at PV nodes too, and is probed by the parent before the child is entered | `score_move`, `tt_use` | v1 | every node | no cut at PV nodes (SF11, Ethereal except at depth 0) | known (S5 audit, "TT probed by the parent") | known; not new |
| 17 | Ply 1 (the reply to a root move) runs the old node body without null move or reverse futility | `minimizer` (`PLY1_NODE_PRUNE 0`, `PLY1_V2 0`) | v1 | one node per root move | null-window nodes at ply 1 are pruned like any other | `PLY1_V2` same nodes; the pruning bits not in games | keep (the root is set aside) |
| 18 | The capture-chain counter is kept at every node though its reader is off | `negamax` (`g_captureChain`, `ENABLE_LMR_CAPCHAIN 0`) | 2026-09 | every node, a few instructions | — | — | drop at the next clean-up |
| 19 | Clock test every 2,048 nodes (UCI); 200,000 in the Cython module | `negamax`, `qsearch` | v1 value, UCI value 11-2026 | — | 1,024 to 4,096 | — | keep |

Rows 4, 7, 13, 15, 16 are in the notes already and are listed only so that the table is complete.

## 2. The five that could be worth most

### A. Light endings: a flat two plies off every late quiet move (SEEN)

```cpp
// search_engine.cpp, lmr_phase_scale
    if (phase_score < 117) return 2.25;
    return Config::FIX_LMR_EG ? Config::FIX_LMR_EG / 100.0 : 0.0;      // FIX_LMR_EG is 0
// reduced_search_depth
    int base = depth_reduction(depth_limit);
    const double scale = lmr_phase_scale(current_state);
    if (scale == 0.0) return base;   // a light endgame keeps the old depth table
// search_v2.cpp, score_move, after the history term
    if (Config::LMR_RED_CAP > 0) reduced_depth = std::max(reduced_depth, depth_limit - Config::LMR_RED_CAP);   // 2 since gen 7.9
    ... graded = lmr_frac_graded_target(...);   // returns depth_limit when scale == 0.0: no graded reduction
```

What runs. At phase ≤ 2 the table gives a target of D − 1 (D ≤ 9), D − 2 (D 10 to 13) and 12 (D ≥ 14). The cap then lifts the target to D − 2. The history
term moves the result by about two plies at most (its clamp, not re-read today), so from D = 16 (table reduction 4 or more) it no longer matters: **every** quiet after the first, killers and
checks aside, is searched two plies short. Move number plays no part (`return base` comes before the move number is used) and neither does rd.

Two consequences, in opposite directions:
- **Near the horizon it reduces more than anywhere else in the engine.** At rd ≤ 3 the reduced child is at or past its own limit and goes straight to
  quiescence: at rd 3 the second king move gets quiescence where the common rule leaves it at least one ply (`red` is clamped to rd − 2 there, and the product
  is near zero for early moves). In a pawn ending quiescence sees nothing of what matters (opposition, tempo moves, a pawn race).
- **Far from the horizon it reduces less than the common rule and far less than the references.** At rd 14, move 12, the log product takes 3 to 5 plies
  (more with the depth-graded part of gen 7.11); here it takes 2. With the null move also refused in these positions, a light ending has the thinnest pruning
  of the whole game where the tree is narrowest and depth is what decides.

Position: `8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w - - 0 1` (the known study: only 1.Kb1 wins, by a king walk of about twenty plies). Phase 0. At iteration 22 a node
at ply 19 sends every king move but the first to quiescence; a node at ply 8 searches its eighth move to ply 20 where the common rule would search it to about
ply 17 to 18.

History of the rule. October, #120: the common rule at scale 250 lost −19.8 ± 12.5 on endgame starts against the table. At that time there was no cap: the
table took up to ten plies near the root (iteration 22: target 12). Gen 7.9 (11-29) added `LMR_RED_CAP 2` for every position, judged on ordinary games. From
that day the light-ending rule is "flat two", which is neither arm of #120. The register's line ("open: base changed since") is right, and the base changed
more than it says: the thing the October result favoured no longer exists.

My attempt to refute. (1) A reduced move that beats alpha is searched again at full depth, so nothing is lost for moves the short search likes; true, the loss
is for quiet moves whose point lies beyond quiescence. (2) The iterations are cheap in these endings, so the engine reaches 21 to 25 anyway; true, but
`WHO-SAW-IT-FIRST.md` has us later than the opponents exactly with few pieces, at those printed depths. (3) Maybe `LMR_RED_CAP` does not apply on this path: it
does, the `max` comes after every adjustment and before the graded step, which is skipped here. Not refuted.

Cheapest check. (a) A count, no games: with `ENABLE_LMR_COUNTERS`, the existing histogram `g_lmr_child_rem_hist` on twenty pawn and minor endings at fixed depth
20, shipped against `FIX_LMR_EG=225`: share of reduced scouts that start at remaining depth 0, and time to depth. (b) Then games from light-ending starts
(phase ≤ 2 at the start), `FIX_LMR_EG=225` against shipped; and the same pair again with the null move allowed, as one 2 × 2, because the two rules thin the
same tree. Existing switch: `FIX_LMR_EG` (a percentage: 225 continues the ladder, 200 is the neutral scale).
Size (guess): ±20 on light-ending starts, sign open; +0 to +6 in ordinary games if it helps, since few game positions are that light.

### B. The null move's depth stops following the search at iteration 14 (known form; new: where it bites, and what it does to the endings plan)

```cpp
// search_v2.cpp, negamax
    int reduced_depth = depth_reduction(depth_limit);     // 12 for every depth_limit >= 14
    reduced_depth -= Config::NULLMOVE_EXTRA;              // 2
    if (depth_limit >= 10) reduced_depth -= 1;
    ... -negamax<!RootSide>(cur_depth + 1, reduced_depth, ...)
```

The target is 9 for every D ≥ 14. The null child sits at ply `cur_depth + 1`, so a null move tried at ply 8 or deeper is a quiescence search after passing,
and one at ply 5 gets three plies, whether 6 plies are left or 20.

| iteration D | null at ply 5: plies left / null child gets | null at ply 9: plies left / null child gets | SF11 at the same rd (before its eval term of 0 to 3) |
|---|---|---|---|
| 12 | 7 / 1 | 3 / 0 | rd 7: 2 · rd 3: 0 |
| 16 | 11 / 3 | 7 / 0 | rd 11: 5 · rd 7: 2 |
| 20 | 15 / 3 | 11 / 0 | rd 15: 8 · rd 11: 5 |
| 24 | 19 / 3 | 15 / 0 | rd 19: 11 · rd 15: 8 |

(SF11: `R = (854 + 68 × depth) / 258 + min((eval − beta) / 192, 3)`, only with eval ≥ beta, not at PV nodes, verified by a search without null move at
depth ≥ 13. Ethereal 12.50: `R = 4 + depth / 6 + min(3, (eval − beta) / 200)`.)

What is known. The S5 audit (§1.3) described the form and the register counted it: 91 to 96% of null children start at remaining depth 0, "not a defect by
itself (SF's R also sends shallow nulls to quiescence)". Both counts ran at depth 10 and 12. The first two rows of the table above agree with that judgement.
The last two do not: at the depths our games print, a cut that stands for 11 to 15 plies of search rests on "after passing, no capture sequence gets the
opponent back to beta", with no eval test before and no verification after. Reverse futility, which asks nearly the same question, is limited to rd ≤ 6 and
asks for a margin of 570 per ply.

Why it matters now. The finding of `ENDINGS-READING.md` section 2 will be tested by allowing the null move in light endings. Those are the positions with the
deepest iterations (21 to 25 printed) and the most zugzwang. With the table as it is, that test does not compare "null move on" with "null move off": it
compares "off" with "a zero-margin static cut at any depth from ply 8". If that arm loses, the ending rule will look justified when the depth form was at fault.

My attempt to refute. (1) The aggressive null move is a large part of our depth, and `NULLMOVE_EXTRA 2` was a measured gain: yes, and so a form that follows
rd may well lose in the middlegame; the claim here is only that the flat part was never judged (v1 rarely reached iteration 14, and the fixed-depth screens
run at 10). (2) The table is also read by `NULLMOVE_PROGRESSIVE`, off: it would reduce still more. (3) The horizon rule for endgame roots no longer turns
these leaves static (`QPREC_FIX 3`). Not refuted; the size is open in both directions.

Cheapest check. A count at fixed depth 18 and 24 on game positions: null cuts by rd at the cutting node (one added index on the existing `g_null_rem_hist`),
and for a sample of cuts at rd ≥ 8 a search at rd − 4 without null move: how often does it fall below beta? That is the wrong-cut rate by rd, the figure that
decides. Then, if the rate rises with rd, a remaining-depth form behind a new knob (`reduced_depth = depth_limit − R(rd)`), judged first from light-ending
starts together with the allowed null move. Existing switches: `NULLMOVE_EXTRA` (0 or 1 gives back two or one plies but keeps the flat shape);
`ENABLE_NULL_EVAL_GATE`. None gives a form by rd.
Size (guess): −10 to +15 in ordinary games; in the endings test it may be the whole result.

### C. The continuation table is halved by node count, so its behaviour depends on the time control (LIKELY)

```cpp
// search_engine.cpp, increment_node_count_with_decay
    if (num_iterations % Config::DECAY_INTERVAL != 0) return;
    if (!(Config::HIST_H1 & 4)) { decayHistoryHeuristics(); ... }       // shipped HIST_H1 7: skipped
    if ((num_iterations % (Config::DECAY_INTERVAL * 16)) == 0)
    {
        if (Config::CONT_FORM) decayContHistF(); else decayCounterMoveHeuristics();   // every entry >>= 1
        ...
```

`num_iterations` starts at 0 in every search. `DECAY_INTERVAL` is 150,000 at a root with phase ≥ 13 (`DECAY_FIX 3`, `DECAY_MG`), 125,000 / 150,000 / 200,000
below. So the table is halved at node 2.4 million of a middlegame search, again at 4.8 million, and so on (2.0 to 3.2 million in endings).
- At 10+0.1 a move is a few hundred thousand nodes: the halving **never** happens. All self-play gates and both tunes ran there.
- At 40+0.4 it happens in the longer searches. At the time controls of rating lists (tens of millions of nodes a move) it happens several times in every
  search, and the table entering the next move has been halved five to ten times more often than the one the constants were fitted on.

What reads the table: the quiet ordering and the statScore that steers the reduction (`STATSCORE_OFFSET 2952`, `STATSCORE_DIVISOR 4779`, fitted in gen 7.13
to the spread the tables have at 10+0.1). Gen 7.13 made every write a gravity update; a table under gravity bounds itself and needs no halving. The header
(`search_engine.h`, `HIST_H1` bit 4) says "the 134 MB continuation tables are not aged (as today)", which is true only below 2 million nodes a search.
References: continuation tables are never aged or halved, in Stockfish 11 or in the later engines.

Pointer, not proof: gen 7.13 to 7.15 each gained less at 40+0.4 than at 10+0.1 (42.6 → 35.6, 23.5 → 20.5, 14.7 → 9.4). Shrinking gains at longer controls
are normal, so this is only consistent with the finding.

My attempt to refute. (1) Perhaps the butterfly table dominates the statScore: then the effect is smaller, not absent. (2) Perhaps the dirty-chunk walk makes
it cheap: yes in time, but the values change all the same. (3) Not checked: that no other code path writes `DECAY_INTERVAL` between the root ladder and the
search (the ladder itself was read), and how large the continuation term is inside the statScore today. Hence LIKELY.

Cheapest check. Existing switch: **`ENABLE_HISTORY_DECAY=0`**. With `HIST_H1` bit 4 on, the 16× branch is the only thing that switch still controls. Step 1:
bench at the default depth, which must be node-identical wherever no search passes 2.4 million nodes, and differ at fixed 10 million nodes: that proves the
path. Step 2: games at a control where searches pass 5 million nodes (60+0.6 or slower), `ENABLE_HISTORY_DECAY=0` against shipped. At 10+0.1 the two are the
same engine, so no short-control test can read it.
Size (guess): 0 at 10+0.1 by construction; −5 to +10 at long controls. It matters most for the rating estimate, which is made at long controls.

### D. Killers and the counter-move are exempt from all quiet pruning (SEEN)

```cpp
// search_v2.cpp, score_move
    const bool guard_killer = Config::PROTECT_KILLERS && i <= Config::PROTECT_MAX_IDX &&
        (killerMoves[cur_depth][0] == move || killerMoves[cur_depth][1] == move || counterMoves[previous_move.from_square][previous_move.to_square] == move);
    const bool base_lmr = lmr_eligible && !guard_pv && !guard_killer && !guard_capchain && !guard_ttdepth;
    ... if (Config::ENABLE_LMP && do_lmr && ...)      // late-move pruning hangs on do_lmr
    ... if (do_lmr) { ... child futility ... reduction ... }
```

Late-move pruning, history pruning, child futility and the reduction all stand behind `do_lmr`. A killer or counter-move in the first nine list places
therefore gets a full-depth search at every rd, including rd 1 to 4 with the eval far below alpha, where every other quiet is cut by futility.
References: Ethereal 12.50 reduces these moves one ply less (`R -= movePicker.stage < STAGE_QUIET`) and still prunes by futility; Stockfish 11 gives them
nothing in the reduction. (Weiss, Berserk, Koivisto: not opened.)

What changed since the test (+12.4 ± 9.4, 08-31): the history tables were near zero then, so the killer flag was the only quiet signal the reduction had.
Since gen 7.13 the statScore carries a real signal, since 7.9 no move loses more than two plies near the horizon, and since 7.12 the node eval is known at
every node. The guard may now protect moves that the newer parts would have judged correctly.

My attempt to refute. Killers are searched right after the captures (`FIX_KILLER_SPLICE`), so they are usually moves 2 to 4, where the log product is small
anyway; the exemption then matters mainly for futility at rd 2 to 4 and for reductions at high rd. That narrows it but does not remove it: three full-depth
quiets at every futile node is a measurable share of a tree whose other quiets are cut.

Cheapest check. Existing switch: `PROTECT_KILLERS=0` (and `PROTECT_MAX_IDX`). Fixed-depth bench for nodes and time, then 2,000 games at 10+0.1. A softer form
(exempt from pruning, one ply less reduction) needs a few lines and should wait for the result of the plain switch.
Size (guess): −5 to +8.

### E. No null move after a capture (SEEN)

```cpp
// search_v2.cpp, negamax
    if (Config::ENABLE_NULLMOVE && !iso_gates && null_here && depth_limit >= 5 && !last_move_was_capture && !last_move_was_null_move && ...
```

From v1 unchanged (`legacy/old_CE/search_engine.cpp:1287` and `:1625`). No reference has it. Its likely purpose: the engine has no eval test before the null
move, and a node reached by a capture is often in the middle of an exchange, where passing loses; the rule is a rough stand-in for "eval ≥ beta".

Where it costs. A side that is ahead and is offered trades: the opponent captures, the recapture is not even needed to stay above beta, and the null move
would cut. Example: `6k1/5ppp/2b5/8/8/2N2N2/PPP2PPP/6K1 b - - 0 1`, White a knight up with beta near equality: after 1...Bxf3 the node is still above beta
before White recaptures (and far above it after). At rd ≤ 6 reverse futility covers such nodes when the margin is met (it has no capture gate); from
rd 7 on nothing does, and the node is searched in full. These are the conversion phases of won games, where depth is what finds the quickest win.

My attempt to refute. In balanced positions the node after a capture is below beta until the recapture, so the null move would fail and cost a search; the
gate saves that. True, and it is the reason to test the pair, not the removal alone: drop the capture gate **and** ask for eval ≥ beta. The eval gate alone
was tried before and left off, but with the capture gate still in place.

Cheapest check. A count with the existing node-eval probe: among nodes refused by this gate alone, the share with eval ≥ beta and rd ≥ 7. If under 1% of all
nodes, close it. Otherwise games: shipped against "no capture gate + `ENABLE_NULL_EVAL_GATE=1`". The capture gate has no switch: one knob to add.
Size (guess): 0 to +5.

## 3. Where `SEARCH-V2.md` says something the code does not do

1. **§2 "null move".** The row lists the ply gates and the pawns-only rule. The code also requires `depth_limit >= 5`, "the last move was not a capture", and
   the material rule already reported. It does not say that the null move runs at PV nodes and without an eval test, nor that the depth table is flat from 14.
2. **§3 "LMR".** Nothing says that positions at phase ≤ 2 take the old table instead of the product (`FIX_LMR_EG 0`), nor that the product is scaled by
   material (× 2.0 / 1.5 to 2.25). Neither word appears in `ENGINE-ORIENTATION.md` either.
3. **§3, all pruning rows.** `PROTECT_KILLERS 1` / `PROTECT_MAX_IDX 8` is not mentioned: killers and the counter-move are outside reduction, late-move
   pruning and futility.
4. **§3 "late-move pruning" and "futility of the child".** Both apply only to moves that are reducible: not in check, not a checking move, not a capture, not
   the first move. The rows say "a late quiet" and "a reducible move"; the in-check exemption of the whole node is missing.
5. **§4 history hygiene.** "The butterfly and capture tables age once per search" is right, but the continuation table is still halved every
   16 × `DECAY_INTERVAL` nodes (finding C), and `search_engine.h` says the opposite.
6. **§1, ply 1.** The row says every per-move rule acts at ply 1 except child futility (the code: `(RootSide || cur_depth > 1)`), which is right. It does not say
   that the ply-1 node itself has no null move and no reverse futility (`PLY1_NODE_PRUNE 0`).
7. **§4 quiescence.** The row names the depth cap; it does not say that a draw by repetition is tested at every quiescence node and the fifty-move rule too
   (`HYG_FIX`), nor that all evasions are searched when in check.

## 4. Looked like a finding, refuted or not new (do not repeat)
- "In light endings a late move at ply 3 is searched ten plies short" (`ENDINGS-READING.md` 3.2): not since gen 7.9; the cap makes it two (finding A).
- `depth_limit >= 5` as a gate on the iteration instead of on rd: harmless, only iterations 1 to 4 are touched.
- `use_q_precautions`: with `QPREC_FIX 3` it acts only below iteration 6; nothing left to gain or lose.
- The modulo on a run-time divisor at every node (`num_iterations % DECAY_INTERVAL`): a few cycles in a node of thousands; not a speed item.
- The two ply gates of the null move: tested (#324), stay.
- Repetition counted once inside the search: the references do the same; keys and the path stack were repaired earlier.
- Null move as "pass, then quiescence" at depth 10 to 12: counted before and matches the references there (finding B is about depth 16 and more).
- A stored score cutting at PV nodes, and the missing node-entry probe: S5 audit, known.
- The table move not first in the list: `SEARCH-CODE-AUDIT.md` F2, counted.

## 5. Not checked
- No count was made: the shares in A (game time at phase ≤ 2), B (null cuts by rd at depth 16 and more), D and E are open; each finding names its count.
- `generateLegalMovesReordered` in `move_gen.h` (ordering scores, the move frequency bonus, exchange evaluation by square), the move-list cache and the root
  (`alpha_beta`, `pre_minimizer`, root razoring) were not read: the root is set aside and ordering has its own design note.
- The size of the continuation term inside the statScore, and whether `DECAY_INTERVAL` is written anywhere besides the root ladder (finding C).
- Weiss, Berserk and Koivisto for findings D and E; the other two presets' depth tables (`LIGHTNING`, `BLITZ`): the old engine's four tables are identical
  from 10 up, today's were read for `STANDARD` only.
- The time manager and the aspiration loop.
