# Tactical efficiency: why SF1.1 turns nodes into WAC solves faster than we do (2026-12-03)

**Trigger.** The equal-work ladder (REFERENCE-BENCH-LADDER 2026-12-03): WAC at 25k / 100k / 249k nodes per position reads
us 207 / 240 / 254, SF1.1 208 / 267 / 282 (SF1.1 overshoots node limits by ~5-20% at the upper two), SF11 220 / 253 / 266.
On STS at equal nodes we are AHEAD of SF1.1. So the gap is tactical efficiency per node, and it opens with the budget.

**Status.** A reading contrast (code and the record only, nothing run), by an engine-contrast agent, checked against the
record. Ranked by likely impact. Paths: SF1.1 = `Chess Engine/stockfish_1/stockfish-1.1_ja/src/` (the sibling `src(SF18)`
is SF18); its runtime values come from `ucioption.cpp`, not the `search.cpp` initialisers; depth in half-plies (OnePly 2).
Cite stable symbols when acting on this; the line numbers below are as of 2026-12-03.

## The ranked differences

1. **Check extension reach.** SF1.1 extends EVERY check: +1 ply at PV, +½ at non-PV (`search.cpp` ~2084, `ucioption.cpp`
   ~107), capped per move only. Ours (live, `CHECK_EXT_FORM=0`) extends only when `see(to) <= 300`, about 10% of eligible
   checks on WAC (SWEEP3-S2-1-CHECK-EXTENSION-2026-11-20), whole plies, 3 per path. A four-check mating line costs SF1.1
   two to four fewer plies, and the saving compounds with budget. **Record:** forms 1 / 4 at WAC d10 265 / 258 vs 254
   (+10% / +17% nodes); in 10+0.1 self-play form 3 +3.1, form 1 −5.6, both parked neutral, "at equal nodes it leans the
   right way" (SEARCH-DEFECT-REGISTER). **Never read at equal nodes.** Screen: `CHECK_EXT_FORM=1`, `=4`.
2. **Single-reply extension.** SF1.1: +1 ply in check with exactly one legal move, both node types. Ours: absent.
   **Never tried.** Screen: a small arm in `sv2::negamax` under the existing per-path extension counter.
3. **Quiet checks in qsearch, under low-depth pruning.** SF1.1 generates quiet checks at the first qsearch ply (exempt from
   qsearch futility, dropped when SEE < 0); its null move and razoring land in that qsearch; it has no static reverse
   futility. Ours: no quiet checks in qsearch; RFP returns statically at remaining depth 1-6 (600 per ply, no threat gate).
   After a sacrifice the defender's eval clears beta + margin, so the quiet follow-up is never searched. **Record:**
   `ENABLE_QCHECK_MASK=1 ENABLE_QCHECK_DEPTH0=1` on v1 (07-28): WAC d10 253 vs 249 at +27% nodes, −42.6 ± 25.6 in games;
   before search v2, the stand-pat seed and the 08-14 harness fix, never at equal nodes. `RFP_THREAT_GATE` −5.8 / −30.0
   ("the form failed; the idea is kept"). ☠️ `QGEN_NOISY_ONLY=1` hides quiet checks except on move-cache hits: a retest
   needs `QGEN_NOISY_ONLY=0`. Screen: that triple, and separately `RFP_MAX_DEPTH=3`.
4. **The null-move refutation.** SF1.1 records the threat move on a null fail-low: a reduced parent move connected to it
   forces a full-depth re-search; moves that escape / defend / block it are exempt from move-count pruning; a MATE threat
   (null value = mated) marks every move dangerous (no futility, move-count pruning or LMR). Its mate-threat EXTENSION is 0
   at defaults; the effect is the pruning exemption. Ours: the null result is used only for the cutoff. **Never tried as a
   search feature.** Screen: a code arm, mate-threat half first (mated null score ⇒ the prune gate on, LMR off at that
   node). Relates to the threat-aware pruning the owner calls NEEDED (memory pruning-quality-is-what-it-leaves-behind).
5. **Move-count pruning shape.** SF1.1 prunes a late quiet only when its failure count exceeds depth × its success count, so
   a never-seen move is never pruned; passed-pawn and 7th-rank pushes exempt. Ours: pure index (`i >= LMP_BASE + rd²`).
   **Record:** `LMP_HIST_EXEMPT` on v1 lost; the passer exemption failed its gate. The live #315 tune is pushing
   `LMP_BASE` up (z +4) — the same direction. Screen: `LMP_BASE=3`, `ENABLE_LMP_HIST_EXEMPT=1`.
6. **Losing captures.** SF1.1 never prunes or reduces a capture in the main search (losing ones ordered last). Ours prunes a
   capture losing more than a pawn at remaining depth 1-3, checking captures included unless extended. **Record:**
   shipped in a bundle, alone +9.5 ± 36.7. Screen: `SEE_PRUNE_CAPTURES=0`.
7. **LMR depth.** SF1.1 reduces one ply at most; ours up to two (gen 7.9 form B, +35.9, a known cost of two WAC positions).
   Screen: `LMR_RED_CAP=1`.

Ordering is an unlikely driver (SF1.1 has a mate-killer slot; MVV/LVA; no check bonus).

## Our misses (100k, against SF11, not SF1.1)
We fail 60, SF11 47; 32 shared. Of our 28 own misses (hand-classified, approximate): ~12 sacrificial captures, 5 quiet
checks, 9 quiet non-checks (pawn pushes, quiet threats, quiet sacrifices). The cluster is sacrifices with forcing
follow-ups — items 1, 2, 3 and 6.

## Unverified
Our root path (whether it prunes or extends at the root); whether the ladder harness overrides any SF1.1 UCI option; where
our ordering puts losing captures (from the ordering audit note only); whether we have a mate-killer equivalent.

## Screen 1 — registered 2026-12-03 ~20:45, BEFORE running (owner: "if you still want to do stuff in this time")
Base gen 7.10 (s11pgo, no knobs; UCI arm `g710u`: WAC 206 / 240 / 256, STS 1754 / 1892 / 2091 at 25k / 100k / 249k).
Each arm: bench fingerprint must differ from 254 / 29,326,268 (else DEAD, row void), then the UCI ladder.
Floor: deterministic, but ~2 WAC / ~25 STS harness spread and ~150 STS balanced noise; a WAC move counts only at ≥ +4 at
two budgets with STS not below −40.

| arm | knobs | predicted WAC Δ (100k / 249k) | predicted STS Δ | nodes per depth |
|---|---|---|---|---|
| ce1 | `CHECK_EXT_FORM=1` | +3 … +10 | −30 … +10 | up |
| ce4 | `CHECK_EXT_FORM=4` | +2 … +8 | −30 … +10 | up |
| qchk | `ENABLE_QCHECK_MASK=1,ENABLE_QCHECK_DEPTH0=1,QGEN_NOISY_ONLY=0` | 0 … +8 | −40 … 0 | up |
| rfp3 | `RFP_MAX_DEPTH=3` | 0 … +6 | −20 … +20 | up |
| seep0 | `SEE_PRUNE_CAPTURES=0` | 0 … +4 | −20 … +20 | up slightly |
| lrc1 | `LMR_RED_CAP=1` | +1 … +4 | −20 … +20 | up |
| lmp3 | `LMP_BASE=3` | 0 … +4 | −20 … +20 | up |

Expected overall: the check-extension forms carry the largest equal-work WAC gain; if NONE clears the bar, the SF1.1 gap
is not in these switches but in the never-tried code arms (single reply, null threat), or in their interplay.

### Screen 1 — RESULT (2026-12-03 21:32-22:16, `selfplay/_ladder_screens.sh`, log `E:\chess_data\ladder_screens.log`)
All seven knobs LIVE (bench ≠ 254 / 29,326,268). Δ against `g710u` (WAC 206 / 240 / 256, STS 1754 / 1892 / 2091):

| arm | bench (WAC d10 / nodes) | WAC Δ 25k / 100k / 249k | STS Δ 25k / 100k / 249k | registered | verdict |
|---|---|---|---|---|---|
| ce1 | 259 / +9.5% | +1 / **+7** / +2 | +6 / +22 / −19 | +3 … +10 | one budget only: below the bar |
| ce4 | 264 / +16% | +1 / **+8** / −2 | −60 / +21 / −20 | +2 … +8 | one budget only: below the bar |
| qchk | 257 / +10% | −1 / 0 / +2 | 0 / +94 / −95 | 0 … +8 | null |
| rfp3 | 260 / +21% | 0 / +1 / **+7** | −4 / +38 / −46 | 0 … +6 | one budget only: below the bar |
| seep0 | 256 / +10% | +5 / −1 / −3 | +12 / −16 / −81 | 0 … +4 | null |
| lrc1 | 252 / +36% | −3 / −8 / −6 | −25 / −7 / −97 | +1 … +4 | **NEGATIVE, missed** |
| lmp3 | 254 / +12% | −5 / −6 / −5 | +30 / +110 / −57 | 0 … +4 | **NEGATIVE on WAC, missed** |

1. **No switch clears the registered bar.** The registered expectation for this case applies: SF1.1's tactical edge is
   not in any one of these switches. What is left: the never-tried code arms (single reply — `SV2_SINGLE_REPLY_EXT`,
   written 12-03, default 0, not yet built — and the null-move threat), and the interplay (SF1.1 runs all of them at once).
2. **The check-extension forms lean the right way again** (+7 / +8 at 100k, the record's "leans the right way" at equal
   nodes), but not at 249k. Worth one combined arm later, not a verdict.
3. **Two clean negatives, both confirming the current shape:** a one-ply LMR cap loses 3-8 WAC at every budget (form B's
   cap of 2 moved the curve, consistent with its ship), and `LMP_BASE=3` loses 5-6 WAC at every budget (pruning fewer late
   quiets costs WAC per node). ⚠️ This cuts against the WAC half of the block 1B prediction (plan §5b), where the tune
   pushes `LMP_BASE` toward 2. 3 is not 2, and the tune optimises Elo, not WAC; the §5b ladder read will settle it.
4. **STS at 249k reads lower for six of seven arms** (−19 … −97): the baseline's 2091 is likely a high draw within the
   ~150 balanced-STS floor. STS deltas here are noise; do not read them per arm.

### Screen 2 — the single-reply code arm, registered 2026-12-04 ~00:20 BEFORE building
`SV2_SINGLE_REPLY_EXT=1` (build `chess_engine_uci_srx`, gates: default bench == 254 / 29,326,268, `LMR_FRAC=2` == 250 /
24,923,117, on ≠ default). Predicted vs `g710u`: bench nodes +1 … +6% (evasions with one reply are rare but sit on forcing
lines); WAC Δ 0 … +5 at 100k and 249k; STS Δ within ±40. Same bar as screen 1 (≥ +4 WAC at two budgets, STS ≥ −40).

**RESULT (00:27-00:33, tune paused 6 min):** gates passed (default 254 / 29,326,268 byte-identical; S2d 250 / 24,923,117;
on = **249 / 29,425,525**, +0.3% nodes, −5 WAC at d10). Ladder vs `g710u`: WAC **−2 / −2 / +2**, STS +15 / −4 / −62.
⇒ **NULL** (the node prediction missed low: one-reply evasions are rarer than expected; WAC missed low). Kept in the code,
default 0, with a re-test trigger: as a partner of a wider check extension (screen 1's leaning forms) or of the null-threat
arm, since SF1.1 runs them together.

### Screen 3 — the null-move mate-threat arm, registered 2026-12-04 ~14:30 BEFORE building
`SV2_NULL_THREAT=1` (build `chess_engine_uci_nt`; same gates as screen 2): a null fail-low with a mate against the side to
move turns off futility / LMP / history / SEE pruning and LMR for every move of that node. Predicted vs `g710u`: bench
nodes +0.5 … +4% (the condition needs eval ≥ beta at the null gate and a found mate, so it is rare, but it sits exactly on
attacking lines); WAC Δ 0 … +5 at 100k and 249k; STS within ±40. Same bar.

**RESULT (14:05-14:10, tune paused 5 min; a first build failed on a declaration order, fixed by moving the flag to
`search_v2.h`):** gates passed (default byte-identical; on = **254 / 28,924,229**, −1.4% nodes, same solves). Ladder vs
`g710u`: WAC **+1 / −1 / +1**, STS 0 / −11 / +12 ⇒ **NULL** at equal work (the node prediction missed: it SAVES 1.4% at
d10 — un-pruned threat nodes find their refutations sooner — but too few nodes qualify to move the ladder). Kept, default
0. Re-test trigger: with the threat-MOVE half (exempt the moves that answer the null's refutation), which reaches far more
nodes than a mate threat, and as a partner of the check-extension forms.

**Where the study stands after three screens.** No single SF1.1 mechanism we can switch or cheaply add moves our equal-work
WAC. Left: (a) the threat-move half of item 4 (needs the null search's best reply carried back, a larger change);
(b) combinations, since SF1.1 runs every item at once (one combined arm: ce1 + single reply + null threat); (c) that the
gap is not search shape at all but evaluation of tactical outcomes at the leaves (qsearch / SEE accuracy). Owner's call
which, if any, before the tune's verification.

### Screen 4 — combined arms, registered 2026-12-04 ~15:30 BEFORE running (owner gaming; tune already paused)
Binary `chess_engine_uci_nt` (it carries both code arms). combo1 = `CHECK_EXT_FORM=1,SV2_SINGLE_REPLY_EXT=1,SV2_NULL_THREAT=1`;
combo4 = the same with `CHECK_EXT_FORM=4`. Predicted vs `g710u`: WAC Δ +3 … +10 at 100k, 0 … +8 at 249k (the check forms'
100k lean plus small partner gains; if the parts were truly independent nulls the sum stays inside the floor); STS within
±40. Same bar. If combo clears it, the interplay is real and worth a games test; if not, (a) or (c) above is what is left.

**RESULT (15:25-15:45, under the owner's gaming pause, no tune time lost).** Δ vs gen 7.10 on the same binary/driver:

| arm | WAC Δ 25k / 100k / 249k | STS Δ | WAC_MIRROR Δ | STS_MIRROR Δ |
|---|---|---|---|---|
| combo1 (ce1 + sr + nt) | +3 / +8 / +2 | +17 / −60 / −29 | — | — |
| **combo4 (ce4 + sr + nt)** | **+6 / +7 / +7** | −30 / +27 / −21 | **+11 / +12 / +4** | +108 / +79 / −6 |

(mirror baselines g710m: WAC_MIRROR 204 / 235 / 258, STS_MIRROR 1695 / 1856 / 2082.) combo4 bench = **263 / 35,370,471**
(+9 WAC at d10, +20.6% nodes per depth).
⇒ **combo4 clears the bar and REPLICATES on the colour-mirrored suite** (different trees: ordering depends on square
indices). Pooled 600 positions: WAC **+17 / +19 / +11**, STS −1 / +88 / −27 (holds). The parts alone were +1/+8/−2 (ce4),
−2/−2/+2 (sr), +1/−1/+1 (nt): **the gain is in the interplay**, as SF1.1's design suggests. It MOVES the equal-work curve
(more tactics per node, positional play held), at a bigger tree per ply. Caveats: 13 arms were screened today (one passing
by luck is possible; the mirror replication is what argues against it); WAC is one tactical family; the record has the
check-extension forms NEUTRAL in 10+0.1 self-play alone (form 1 −5.6, form 3 +3.1). **Games decide.** Candidate for a
games test (vs gen 7.10 at 10+0.1, then 40+0.4, then the judges) when the box frees up; by the antagonism law it should
also be read on top of the block 1B tune's result (a 2×2), not only on gen 7.10.

## 2026-12-09: combo4 in games on gen 7.11 (#318) — PARKED, not rejected
Read on top of gen 7.11 (the block 1B tune), g711pgo, combo4 by Knobs vs the default:
- Bench 259 / 30,658,404 vs 252 / 23,695,629: **+29.4% nodes** (registered +12 … +28, just above).
- Equal-work ladder c4 − ctl at 25k / 100k / 249k: WAC **+13 / +5 / +4** (registered +3 … +9: met), STS **−49 / −76 / −86**
  (registered ±30: missed). On gen 7.11 the positional cost is real, unlike the gen 7.10 screen (−30 / +27 / −21).
- **A, 10+0.1 UHO, 2,000 g: −2.1 (95% −13.6 … +9.4), neutral** (registered −15 … +20, centre +3).
- **C, 40+0.4 (information), 791 g: 47.7%, −16.3 (95% −33.8 … +1.1).** Depth 14.0 vs 14.9, nps 1.41 M vs 1.45 M: the
  bigger tree costs ~0.9 ply at this TC, and the WAC gain does not pay for it. C was registered at 1,000 g; stopped at
  791 on 12-09 17:52 to free the box for the owner's UI session (the read could not turn into a pass: 377 / 791 so far, so
  the remaining 209 would have needed ~70% to lift the 95% lower bound above 0, and ~59% just to reach 50%).
- Verdict: not a ship. **Parked with a partner trigger**: re-test when a node saver makes room (S4's N1 null gate or F1
  pre-make futility, or a later LMR / pruning reshape that lowers nodes per ply by ≥ 15%), as a 2×2 with that saver.

## Proposed next step (owner's call)
Screen items 1, 3, 6, 7 (knobs only) on the UCI ladder arm (`UCI_ONLY=1 UCI_ARMS="label|chess_engine_uci_s11pgo|KNOBS"`,
~4 min per arm, node-limited, a short tune pause or the evening). A screen is not a verdict: an equal-work WAC gain that
holds STS is the cue to build the code arms (2, 4) and to play games. Register each prediction before its screen.
Remember the record: several of these were parked NEUTRAL in timed games, so a ladder gain must still become Elo.
