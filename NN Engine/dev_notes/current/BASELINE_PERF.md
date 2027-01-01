# Baseline performance reference

The full fingerprint chain (every gen's default bench and the knob string that restores it, the v1 control) is in
[`BASELINE-FINGERPRINTS-REGISTER.md`](BASELINE-FINGERPRINTS-REGISTER.md). At a ship, update the CURRENT ENGINE section
here, that register, OPTIMIZATION_LOG, and the "as built" page of what changed: [`SEARCH-V2.md`](SEARCH-V2.md) §2-§4 and §6
for a search ship, [`EVAL-V2-CURRENT-CONFIG.md`](EVAL-V2-CURRENT-CONFIG.md) §1a for an eval ship.

## 📋 PER-BUILD TRACKING (owner 11-04: keep the bench and NPS numbers tracked)
Every new production build gets a row in the ledger below, before or at install:
1. **Fingerprints** on the installed binary: default bench (solved / nodes), the previous gen's knobs, `V2_SHIP_GEN=5`, v1
   (`EvalArm 0`), id. A behaviour change = a new fingerprint = a new gen number; a result-identical build keeps the gen.
2. **Pinned bench** (`taskset -c 5`), old vs new production ALTERNATING, ≥ 6 rounds, same session; set aside disturbed runs and
   say so. Only the same-session ratio is comparable; absolute seconds drift between sessions.
3. **Real-play nps** from the next match's per-engine table (`fastchess_report.py`, searched moves only), with depth and
   nodes/move; note the venue (UHO self-play, endgame starts, an outside opponent), since nps differs by venue.
4. For a result-identical build: the **build-identity games** (`_fix_firecount.py BIN=<old> BIN_ON=<new> ON=`, 120 games).
5. The **Cython module** (the UI's engine) when it is rebuilt: `depth_nps_bench.py --n 60 PRESET=LIGHTNING V2_PRESET=shipped`.
6. **Static ladder** (`_reference_ceiling.py`, SF18 WDL) only when the EVAL changes. Last run: gen 6.4 (own-play 147.5, diverse
   107.7, SF18 WDL 384.2; OPTIMIZATION_LOG 10-30). Gen 6.5 and the gen 6.6 candidate are search-only. **Owner 11-04: re-run
   it after the full retune steps** (the final retune at the end of the transition arc).

## 📊 PROGRESS CARD, v1 → gen 7.13 (2026-12-17 11:23-11:46, queue #354, log `E:\chess_data\q354.log`)
The owner asked for gen 7.13's numbers beside v1's, on the tests v1 was last measured with. Every milestone production
binary since gen 6 (gen 4 and 5 have no binary left; their rows are the records above) ran on the same box, in the same
session, on one pinned core (`taskset -c 5`), with #353 paused. v1 = `EvalArm 0` on `g713pgo`. Every fingerprint equals its
register entry. Re-run: `bash selfplay/_queue_354.sh` (it pauses and releases #353's pause file; edit that for another queue).

**A. The 300-position WAC bench at depth 10** (v1's and gen 4's fingerprint test). Time and nps are medians of 3 rotating
rounds; a cell moves by about ±5% between rounds. For gen 7.12 vs gen 7.13, the ×11 alternating read in #352 (time 0.955)
is the precise one.

| build | solved | nodes | EBF as printed (register) | time to d10, 300 pos | nps (bench) |
|---|---|---|---|---|---|
| v1 (final) | 250 | 35,310,775 | 3.784 | 64.9 s | 544k |
| gen 4, v2's start (10-20, record; no binary) | 258 | 47,689,413 | 3.926 | — | — |
| gen 6 (10-24) | 257 | 46,196,950 | 3.922 | 45.0 s | 1,026k |
| gen 6.5 (11-03) | 252 | 36,960,934 | 3.813 | 35.5 s | 1,040k |
| gen 7 (11-07) | 246 | 36,509,830 | 3.783 | 29.4 s | 1,244k |
| gen 7.5 (11-16) | 252 | 35,235,460 | 3.701 | 29.7 s | 1,185k |
| gen 7.9 (11-29) | 254 | 29,326,311 | 3.735 | 25.7 s | 1,142k |
| gen 7.11 (12-09) | 252 | 23,695,629 | 3.708 | 20.5 s | 1,155k |
| gen 7.12 (12-12) | 253 | 21,484,635 | 3.687 | 18.7 s | 1,151k |
| **gen 7.13 (12-16)** | **254** | **20,379,868** | **3.677** | **19.3 s** | **1,056k** |

**B. Time to depth on the first 60 positions** (one round; times move by about ±5-10%). The per-ply growth is
√(nodes at d12 ÷ nodes at d10), on the same positions for every build. It is the comparable branching factor; the
printed EBF is computed another way (memory `ebf-metric-is-not-comparable`). The values are low because WAC is tactical.

| build | d8 time / nodes | d10 time / nodes | d12 time / nodes | growth per ply d8→10 / d10→12 |
|---|---|---|---|---|
| v1 | 5.16 s / 1.54 M | 10.30 s / 5.79 M | 22.63 s / 16.58 M | 1.94 / 1.69 |
| gen 6 | 2.82 s / 2.30 M | 7.30 s / 7.81 M | 18.01 s / 21.33 M | 1.84 / 1.65 |
| gen 6.5 | 2.26 s / 1.72 M | 5.67 s / 5.63 M | 16.46 s / 18.56 M | 1.81 / 1.82 |
| gen 7 | 2.19 s / 1.78 M | 4.92 s / 5.47 M | 13.16 s / 17.79 M | 1.75 / 1.80 |
| gen 7.5 | 2.05 s / 1.68 M | 4.71 s / 5.44 M | 12.04 s / 16.77 M | 1.80 / 1.76 |
| gen 7.9 | 1.93 s / 1.35 M | 4.36 s / 4.49 M | 11.44 s / 13.82 M | 1.82 / 1.76 |
| gen 7.11 | 1.85 s / 1.28 M | 3.65 s / 3.63 M | 8.26 s / 10.50 M | 1.69 / 1.70 |
| gen 7.12 | 1.79 s / 1.19 M | 3.67 s / 3.39 M | 7.64 s / 8.92 M | 1.69 / 1.62 |
| **gen 7.13** | **1.51 s / 1.13 M** | **3.15 s / 3.07 M** | **6.18 s / 7.72 M** | **1.65 / 1.59** |

Gen 7.13 reaches depth 12 **3.7× faster than v1 and 2.9× faster than gen 6**. The lead grows with depth (over gen 6: 1.9× at
d8, 2.3× at d10, 2.9× at d12) because the tree now grows more slowly per ply (1.59 vs gen 6's 1.65 and gen 7's 1.80).
**Speed per node is not where it came from.** Bench nps has been flat or falling since gen 7 (1.24 M → 1.06 M): each node
does more work (the eval at every node, correction history, the history updates). The gain is in nodes per depth: −56%
at d10 since gen 6 and −42% since v1. v1 runs at half v2's nps on the same binary.

**C. STS at depth 10** (Cython, `V2_PRESET=shipped`, deterministic). STS300 resolves arm-vs-arm only to about ±150.

| | v1 | gen 4 (v2's start) | gen 7.13 |
|---|---|---|---|
| STS300 d10 | 1796 | 2115 | **2098** (level with gen 4 on 57% fewer nodes) |
| STS full, 15 themes d10 | 8746 | 9727 | **10068** (+341 over gen 4, +1322 over v1) |

Gen 7.13's themes: Recapturing 78%, Knight outposts 75% (+ an "0/10" row, a theme-name variant the parser splits off),
Undermine 73%, 7th rank 71%, Simplification 71%, Bishop vs knight 70%, Pawn play in the centre 70%, Center control 68%,
Square vacancy 66%, Open files and diagonals 65%, AKPC 61%, Offer of simplification 61%, King activity 60%, Advancement of
a/b/c pawns 60%, AT 58%.

**Real play** (#351, 10+0.1, UHO, gen 7.13 in its own self-play): depth 13.5-13.6, 1.55-1.57 M nps, 0.224 s a move.
Strength: gen 7.15 measured at **≈ 2904 CCRL 40/15** on 2027-01-01 (three anchors, 1,800 games; gen 7.13, the build of this table, was estimated at
2835-2845 and never measured; REFERENCE-BENCH-LADDER). Gen 4 beat v1 by +178 / +199 at equal time; the
self-play gains since then are in TIMELINE.

## ⭐⭐⭐⭐⭐ CURRENT ENGINE: v2 gen 7.15 + PGO, speed build of 2026-12-27 14:22 (owner), the build `chess_engine_uci_g715tt` (before it: gen 7.15 `g715` 12-24; gen 7.14 `g714` 12-21; gen 7.13 `g713m` 12-20 and `g713pgo` 12-16; gen 7.12 `g712pgo` 12-12; gen 7.11 `g711pgo` 12-09; gen 7.10 `g710pgo` 11-30; gen 7.9 `g79pgo` 11-29;
- 12-27: the same gen 7.15 with a transposition table entry of 16 bytes instead of 32 (T1, branch `tt-pack`). Every fingerprint below holds unchanged.
  - Time of the searches alone against `g715`, pinned: **0.991** with one copy (6 of 8), **0.943** with three (4 of 4) (#365b). Whole bench 0.897 / 0.837, which includes
    clearing the tables before each position: ⚠️ bench times and nps from before 12-27 do not compare with later ones; use the new `search N ms` field or a same-session ratio.
  - Real play: the 40-game smoke at 10+0.1 nps 1,443,732 vs 1,446,176, depth 13.4 vs 13.5, time/move 0.218 vs 0.223 s, clean.
  - UCI `Hash` default 64 (it was 128) = the same 2^22 entries. The Cython module agrees. Backup `g715`. Queue #368, log `E:\chess_data\q368.log`. OPTIMIZATION_LOG 12-27.
- 12-24: gen 7.15 = losing captures get less work, in the shipped preset (`CAPT_LOSING_LMR 2`, `CAPT_LMR_HIST_BAR 16384`,
  `SEE_PRUNE_CAPTURE_SLOPE 700`, `SEE_PRUNE_CAPTURE_GUARD 1`). A search change: a capture that loses its exchange is searched two plies
  shallower first, and the loss at which it is skipped grows with the plies left. Training profile: 7 of 7 files.
  - Bench **253 / 18,832,674** (−10.2% nodes, +3 WAC at d10). `CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0` = gen 7.14, 250 /
    20,978,963; + `ENABLE_SINGULAR=0` 254 / 20,379,868; + gen 7.12's switches 253 / 21,484,635. `SCRATCH_REUSE=2`, `EVAL_MAT_CACHE=2`,
    `EvalArm 1`, `PLY1_V2=1` and the plain build change nothing. game12 d10 **9/12, 1,231,780** (was 6/12, 1,429,490); eg60 d10 0/60,
    3,373,387 (was 3,335,798). The Cython module agrees. Id "AlphaUX (v2 gen 7.15)".
  - Pinned bench ×8 on core 5, three builds in rotation (#362S, 03:36-03:43; rounds 1-3 marked disturbed, the other five agree at 0.924):

    | | median time | median nps | within-round time ratio | registered |
    |---|---|---|---|---|
    | gen 7.15 (`g715`) | 14,990 ms | 1,256,329 | | |
    | gen 7.14 (`g714`) | 16,160 ms | 1,298,190 | new / old **0.923** (faster in 8 of 8) | 0.88 … 0.92 ✗ |
    | gen 7.15 without the profile | 16,031 ms | 1,174,750 | new / plain **0.930** (faster in 8 of 8) | |

    Nps new / old **0.968** (registered 0.98 … 1.02 ✗): the nodes it no longer visits were cheaper than the average one, or the build is a
    little slower; not measured which.
  - Real play: the 40-game smoke at 10+0.1 nps 1,607,554 vs 1,674,120 (−4.0%), depth 14.4 vs 14.1, nodes/move 362,084 vs 368,227,
    time/move 0.225 vs 0.220 s, 0 warnings, stalls or forfeits. In the long matches: 10+0.1 nps 1.535M vs 1.538M, depth +0.2 (#361);
    40+0.4 nps 1,475,227 vs 1,482,618, depth 17.0 vs 16.8 (#362).
  - Static ladder: not run (search-only change).
  - Backup `g714`. Queue #362S, log `E:\chess_data\q362s.log`. OPTIMIZATION_LOG 12-24.
- 12-21: gen 7.14 = S5, the singular package in the shipped preset (`ENABLE_SINGULAR 1`, `SINGULAR_ISO 15`, `SINGULAR_MARGIN 12`,
  `SINGULAR_REST 3`), merged with the `node-savers` and `ply1-port` branches (`PLY1_V2 0`). A search change: the TT move is searched
  deeper where it stands alone, and a node returns early where it does not. Built with its training profile under one name (8 games,
  7 of 7 profile files; `/mnt/e/chess_data/pgo_g714`).
  - Bench **250 / 20,978,963** (+2.9% nodes, −4 WAC at d10; singular eligible 268,112 · test passes 28,084 · extensions 13,516).
    `ENABLE_SINGULAR=0` = gen 7.13, 254 / 20,379,868; + gen 7.12's switches 253 / 21,484,635. `SCRATCH_REUSE=2`, `EVAL_MAT_CACHE=2`,
    `EvalArm 1` and the plain build change nothing. `PLY1_V2=1`: singular off 254 / 20,379,868, on 250 / 20,978,963 (= default).
    game12 d10 **6/12, 1,429,490** (was 10/12, 1,345,605; a fixed depth means more work where the extension fires, so it is not like
    for like: the equal-node ladder is the check) == the match build + the four knobs; singular off == gen 7.13. eg60 d10 0/60,
    3,335,798 (was 3,311,256). The probe build and the Cython module (250 / 20,978,963) agree. Id "AlphaUX (v2 gen 7.14)".
  - Pinned bench ×8 on core 5, four builds in rotation (#360, 14:37-14:47; round 1 marked disturbed at load 2.11, all rounds agree):

    | | median time | median nps | within-round time ratio | registered |
    |---|---|---|---|---|
    | gen 7.14 (`g714`) | 16,310 ms | 1,286,250 | | |
    | gen 7.13 (`g713m`) | 15,938 ms | 1,278,630 | new / old **1.020** (slower in 8 of 8) | 1.02 … 1.07 |
    | gen 7.14 without the profile (`g714s`) | 17,859 ms | 1,174,710 | new / plain **0.916** (faster in 8 of 8) | 0.89 … 0.96 |
    | a3 on gen 7.14 | 16,613 ms | 1,283,650 | a3 / new **1.020** (faster in 1 of 8) | 0.95 … 1.00 ✗ |

    Nps new / old **1.006** (registered 0.95 … 1.00, just above): at the bench, the singular code costs nothing per node once the
    profile has seen it, and the 2% more time is the 2.9% more nodes. The profile is worth 8.4% here.
  - Real play, the 40-game smoke match at 10+0.1 UHO (#360): nps **1,622,766 vs 1,732,214 (−6.3%)**, registered 0.91 … 0.98; depth
    **14.4 vs 14.2** (registered +0.0 … +0.4); nodes/move 357,591 vs 396,803; time/move 0.220 vs 0.229 s. 0 warnings, stalls or
    forfeits. In the long matches (both on the plain build): 10+0.1 nps −6% and depth +0.2 (#358), 40+0.4 nps −7% and depth +0.3 (#359).
    So games show about 6% fewer nodes a second that the bench does not; why is not measured (the bench clears the tables at every
    position and games keep them warm, which is one candidate).
  - Static ladder: not run (search-only change).
  - Backup `g713m`. Queue #360, log `E:\chess_data\q360.log`. OPTIMIZATION_LOG 12-21.
- 12-20: **`chess_engine_uci_g713m`, the same gen 7.13 from a build that reads its training profile** (owner 12-19: "yes install it
  once 357 finishes"). Result-identical, so the gen and the bench stay: **254 / 20,379,868 / EBF 3.677**. Why the old build had no
  profile: OPTIMIZATION_LOG 12-20.
  - Pinned bench x8, four builds in turn (12-19, `E:\chess_data\pgo_check\run.log`): g713m / g713pgo time **0.925** (faster in 7
    of 8); same play in 32 of 32 runs.
  - Real play, the 40-game smoke match at 10+0.1 UHO: nps **1,801,800 vs 1,601,067 (+12.5%)**, depth **14.0 vs 13.7**, nodes/move
    405,561 vs 358,792, time/move 0.225 vs 0.224 s. Registered +4 … +11%: above it. 40 games are a small sample; take the next
    long match's nps as the number.
  - Gates: gen 7.12's switches 253 / 21,484,635; `SCRATCH_REUSE=2`, `EVAL_MAT_CACHE=2` and `EvalArm 1` change nothing; game12 and eg60
    at depth 10 equal `g713pgo`; 0 warnings, stalls or time forfeits. No strength was measured.
  - Backup `g713pgo`. Log `E:\chess_data\install_g713m.log`.
- 12-16: gen 7.13 = S3 H1 in the shipped preset: history hygiene (`HIST_H1 7`: gravity on every write and credit only when
  the bound improved, the capped linear bonus, aging per search) with the statScore re-fitted (`STATSCORE_OFFSET 2952`,
  `STATSCORE_DIVISOR 4779`). A search change: history now carries a signal for ordering and the reduction.
  - Bench **254 / 20,379,868 / EBF 3.677** (−5.1% nodes, +1 WAC at d10). The three switches off
    (`HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683`) = gen 7.12, 253 / 21,484,635 / 3.687. v1 250 / 35,310,778 (UCI
    and Cython this time). game12 d10 **10/12, 1,345,605** (was 9/12, 1,592,767). Overrides: `HIST_H1=0` 254 / 21,606,397,
    `STATSCORE_DIVISOR=683` 252 / 19,396,065, `STATSCORE_OFFSET=422` 258 / 20,385,516.
  - Pinned bench ×11 on core 5, g713 / g712 alternating (#352, 22:50-22:57):
    - Medians: g713 18,576 ms / 1,097,094 nps · g712 19,392 / 1,107,899.
    - Within-round g713 / g712: time **0.955** (g713 faster in 11 of 11), nps **0.994**. Fewer nodes at about the same cost
      each: the bench's fixed depths cost ~4.5% less time.
  - Real play (#349 on `chess_engine_uci_h1`, UHO, h1 vs gen 7.12's settings): 10+0.1 nps **1,393,936 vs 1,360,245
    (+2.5%)**, depth **13.3 vs 12.6**, nodes/move 311,685 vs 311,317, time/move 0.224 vs 0.229 s; 40+0.4 nps 1,482,203 vs
    1,440,566 (+2.9%), depth **16.2 vs 15.2**. The bench reads nps −0.6% and real play +2.5%: the bench clears the tables at
    every position, while games keep them warm (#353's profile compares the two).
  - Static ladder: not run (search-only change; mirror test 0 / 800).
  - Profile `/mnt/e/chess_data/pgo_g713`. Backup `g712pgo`; old .so in `/mnt/e/chess_data/so_backup_g713/`. Queue #352.
    OPTIMIZATION_LOG 12-16.
- 12-12: gen 7.12 = S4 "coie" in the shipped preset: the eval at every node and reverse futility by improving
  (`SV2_NODE_EVAL_ALL 1`, `RFP_IMPROVING_PCT 100`), correction history at reverse futility only (`CORR2 1`, `CORR2_QS 0`,
  `CORR2_WP 350`, `CORR2_WN 400`, `CORR2_LEARN 7`, `CORR2_CUT_PCT 40`). A search change: more reverse-futility cuts.
  - Bench **253 / 21,484,635 / EBF 3.687** (−9.3% nodes, +1 WAC at d10). The three switches off
    (`RFP_IMPROVING_PCT=0,SV2_NODE_EVAL_ALL=0,CORR2=0`) = gen 7.11, 252 / 23,695,629 / 3.708. v1 250 / 35,310,775 (UCI) /
    35,310,778 (Cython). game12 d10 **9/12, 1,592,767** (was 8/12, 1,873,127). Overrides: `CORR2=0` 251 / 22,371,149 (= ie),
    `RFP_IMPROVING_PCT=0` 255 / 23,763,176, `CORR2_LEARN=0` 253 / 22,321,816.
  - Pinned bench ×11 on core 5, g712 / g711 alternating (#344, 18:45-18:52):
    - Medians: g712 17,866 ms / 1,202,505 nps · g711 19,241 / 1,231,483.
    - Within-round g712 / g711: time **0.928** (g712 faster in 11 of 11), nps **0.977**. Fewer nodes at a slightly higher
      cost each (the eval at every node): the bench's fixed depths cost ~7% less time.
  - Real play (#341 on `corrl`, UHO, coie vs gen 7.11's settings): 10+0.1 nps **1,529,261 vs 1,512,028 (+1.1%)**, depth
    **12.8 vs 12.5**, nodes/move 343,812 vs 341,073, time/move 0.225 vs 0.226 s; 40+0.4 nps 1,558,822 vs 1,545,999 (+0.8%),
    depth **15.4 vs 15.0**. The bench reads nps −2.3% and real play +1%: the bench clears the tables at every position.
  - Static ladder: not run (search-only change; mirror test 0 / 800).
  - Profile `/mnt/e/chess_data/pgo_g712`. Backup `g711pgo`; old .so in `/mnt/e/chess_data/so_backup_g712/`. Queue #344.
    OPTIMIZATION_LOG 12-12.
- 12-09: gen 7.11 = `LMR_FRAC 2` + the block 1B tune in the shipped preset (`RFP_MARGIN 570, LMP_BASE 2, STATSCORE_OFFSET 422,
  HISTORY_BONUS_SCALE 109`). A search change: a smaller tree per ply.
  - Bench **252 / 23,695,629 / EBF 3.708** (−19.2% nodes, −2 WAC at d10). The five at their old values
    (`LMR_FRAC=0,RFP_MARGIN=600,LMP_BASE=1,STATSCORE_OFFSET=0,HISTORY_BONUS_SCALE=100`) = gen 7.10, 254 / 29,326,268 / 3.735.
    v1 250 / 35,310,775 (UCI) / 35,310,778 (Cython). game12 d10 8/12, 1,873,127 (was 9/12, 2,255,909). Re-reads live:
    `STATSCORE_OFFSET=0` alone 249 / 25,703,601, `LMP_BASE=1` alone 250 / 23,063,517 (each == `s11pgo` + the other four).
  - Pinned bench ×11 on core 5, g711 / g710 alternating (#317, 01:00-01:08):
    - Medians: g711 19,269 ms / 1,229,703 nps · g710 24,317 / 1,205,995.
    - Within-round g711 / g710: time **0.792** (g711 faster in 11 of 11), nps **1.021**. Fewer nodes, not faster code: the
      bench's fixed depths cost ~21% less time.
  - Real play (#316 on `s11pgo`, UHO, tuned vs gen 7.10's search): 10+0.1 nps **1,459,156 vs 1,389,515 (+5.0%)**, depth
    **12.4 vs 11.8**, nodes/move 326,356 vs 316,133; 40+0.4 nps 1,406,917 vs 1,341,086 (+4.9%), depth **14.9 vs 14.1**.
  - Static ladder: not run (search-only change; the eval is unchanged, mirror test 0 / 800).
  - Profile `/mnt/e/chess_data/pgo_g711`. Backup `g710pgo`; old .so in `/mnt/e/chess_data/so_backup_g711/`. Queue #317.
    OPTIMIZATION_LOG 12-09. gen 7.8 `g78pgo` 11-26; gen 7.7 `g77pgo` 11-19; gen 7.6 `g76pgo` 11-17; gen 7.5 `g75pgo` 11-16; gen 7.4 `g74pgo` 11-15; gen 7.3 builds: search v2 interior `g73spgo` 11-14, MOVEGEN_FAST `g73fpgo` 11-13, first build `g73pgo`)
- 11-30: gen 7.10 = the lone-minor fix in the shipped preset: `POT_V2_CAP_LAST 1`, `POT_V2_WIN_LONEMINOR -64` (a side ahead
  with no pawns, no rook or queen and at most one minor scales to a draw; the caps act after the confidence cells). An eval
  change confined to that class.
  - Bench **254 / 29,326,268 / EBF 3.735** (−43 nodes). Both knobs at 0 = gen 7.9, 254 / 29,326,311 / 3.735. v1 250 /
    35,310,775 (UCI) / 35,310,778 (Cython). game12 d10 9/12, 2,255,909 (unchanged).
  - Pinned bench ×11 on core 5, g710 / g79 alternating (#310, 13:56-14:06):
    - Medians: g710 26,237 ms / 1,117,721 nps · g79 25,757 / 1,138,535.
    - Within-round g710 / g79: time **1.019** (g710 faster in 3 of 11), nps **0.981**, at 43 fewer bench nodes. The session
      drifted (round times 28.3 s → 25.3 s) and real play disagrees on the sign (below), so speed is read as unchanged
      within a PGO rebuild's layout noise (gen 7.8 read 1.013 the same way); not ablated.
  - Real play (#309, UHO 10+0.1 self-play, the arm on `g79lmpgo` vs gen 7.9): nps **1,528,751 vs 1,510,901 (+1.2%)**, depth
    12.0 vs 12.2, nodes/move 340,045 vs 336,893, time/move 0.222 vs 0.223 s. Lone-minor starts (#309): nps 3.90M vs 3.06M,
    depth 15.5 vs 18.5 (different positions once a game diverges; information only).
  - Static ladder: not re-run (an eval change, but confined to one endgame class; the ladder's corpora hardly contain it).
  - Profile `/mnt/e/chess_data/pgo_g710`. Backup `g79pgo`; old .so in `/mnt/e/chess_data/so_backup_g710/`. Queue #310.
    OPTIMIZATION_LOG 11-30 14:06.
- 11-29: gen 7.9 = S5 Stack D form B in the shipped preset: `LMR_RED_CAP 2`, `VERIFY_MARGIN 0` (no reduced scout loses more
  than 2 plies; no near-miss re-search).
  - Bench **254 / 29,326,311 / EBF 3.735** (−18.7% nodes, +5 WAC). B off (`LMR_RED_CAP=0,VERIFY_MARGIN=16000`) = gen 7.8,
    249 / 36,084,605 / 3.795. v1 250 / 35,310,775 (UCI) / 35,310,778 (Cython). game12 d10 9/12, 2,255,909 (gen 7.8 9/12,
    2,358,041).
  - Pinned bench ×11 on core 5, g79 / g78 alternating (#307, 11:20-11:30):
    - Medians: g79 25,335 ms / 1,157,527 nps · g78 27,894 / 1,293,620.
    - Within-round g79 / g78: time **0.906** (g79 faster in 11 of 11), nps **0.897**. The cut nodes were cheap ones.
  - Real play (#305, UHO 10+0.1 self-play): nps **1,488,038 vs 1,664,965 (−10.6%)**, depth 11.9 vs 11.7, nodes/move 337,973
    vs 379,299 (−10.9%), time/move 0.227 vs 0.228 s.
  - Profile `/mnt/e/chess_data/pgo_g79`. Backup `g78pgo`; old .so in `/mnt/e/chess_data/so_backup_g79/`. Queue #307.
    OPTIMIZATION_LOG 11-29 11:30.
- 11-26: gen 7.8 = the phase H hygiene bundle in the shipped preset: `SV2_FUT_BOUND 1`, `ROOT_M0_CUT 1`, `DECAY_FIX 3`,
  `QPREC_FIX 3`, `HYG_FIX 31`, `PS_SCOUT_FIX 1`, `PS_TT_PROBE_FIX 1`, `PS_TT_FLAG_FIX 1`, `PV_FIX 3`, plus the TM iteration
  cap `TM_ITER_CAP 300`, `TM_ITER_FLOOR 100` (clock games only; invisible in bench).
  - Bench **249 / 36,084,605 / EBF 3.795**. The EBF jump from 3.670 comes with only +0.45% nodes: the printed EBF divides by
    each position's exit depth, and 5 fewer WAC solves change those (memory `ebf-metric-is-not-comparable`). Not a pruning
    change.
  - All eleven at 0 = gen 7.7, 254 / 35,922,538 / 3.670. v1 250 / 35,310,777 (UCI) / 35,310,778 (Cython). game12 d10 9/12,
    2,358,041 (gen 7.7 7/12, 2,412,001).
  - Pinned bench ×11 on core 5, g78 / g77 alternating (#299, 13:27-13:37):
    - Medians: g78 27,423 ms / 1,315,850 nps · g77 26,872 / 1,336,773.
    - Within-round g78 / g77: time **1.013** (g78 faster in 2 of 11), nps **0.992**. That's 0.45% more bench nodes at 0.8%
      lower nps.
  - Real play (#298, UHO 10+0.1 self-play, both arms with the TM cap): nps **1,685,732 vs 1,676,375 (+0.6%)**, depth 11.8 vs
    11.7, nodes/move 379,801 vs 378,323, time/move 0.225 vs 0.226 s. The WAC bench and real play disagree on the sign
    (±1%), so speed is unchanged within the layout noise of a PGO rebuild.
  - Profile `/mnt/e/chess_data/pgo_g78`. Backup `g77pgo`; old .so in `/mnt/e/chess_data/so_backup_g78/`. Queue #299.
    OPTIMIZATION_LOG 11-26 13:23.
- 11-19: gen 7.7 = `ENABLE_QSTANDPAT_SEED = true` (C8, the qsearch stand-pat seed) + `SORT_KEYED = 1` (result-identical) in the
  shipped preset. Bench **254 / 35,922,538 / EBF 3.670**; `ENABLE_QSTANDPAT_SEED=0` = gen 7.6. Profile `/mnt/e/chess_data/pgo_g77`.
  Backup `g76pgo`; old .so in `/mnt/e/chess_data/so_backup_g77/`. Queue #278. OPTIMIZATION_LOG 11-19 11:07.
- 11-17: gen 7.6 = `SV2_VERIFY_PROMOTE = 1` in the shipped preset (PROMOTE: a shallower verify that crosses the node's bound is
  settled by one full-depth search). Bench **246 / 35,138,434 / EBF 3.698**; `SV2_VERIFY_PROMOTE=0` = gen 7.5. Profile
  `/mnt/e/chess_data/pgo_g76`. Backup `g75pgo`; old .so in `/mnt/e/chess_data/so_backup_g76/`. Queue #263. OPTIMIZATION_LOG 11-17 18:23.
- 11-16: gen 7.5 = C2c (`FIX_RESEARCH`, `FIX_MIN_SCOUT`, `FIX_MIN_RD1` = 1: the two halves of the search made symmetric) + the
  eval speed preset (`EVAL_MAT_CACHE 1`, `EVAL_FAST 31`, result-identical, never installed alone). Bench **252 / 35,235,460 / EBF
  3.701**; the three FIX at 0 = gen 7.4 (250 / 37,320,382 / 3.743, with the speed preset still on); plus `EVAL_MAT_CACHE=0,EVAL_FAST=0`
  = gen 7.4's code paths. Profile `/mnt/e/chess_data/pgo_g75`. Backups `g74pgo` (gen 7.4 as it played), `g74epgo` (gen 7.4 +
  speed); old .so in `/mnt/e/chess_data/so_backup_g75/`. Queue #257. OPTIMIZATION_LOG 11-16 13:57.
- 11-15: gen 7.4 = `SV2_VERIFY_DEEPER = 1` in the shipped preset (D7: a shallower near-miss re-search no longer replaces a deeper
  score). Bench **250 / 37,320,382 / EBF 3.743**; `SV2_VERIFY_DEEPER=0` = gen 7.3. Profile `/mnt/e/chess_data/pgo_g74`. Backups
  `g73spgo`, its .so in `/mnt/e/chess_data/so_backup_g74/`. OPTIMIZATION_LOG 11-15 11:26.
- 11-14: `SEARCH_ARM = 1` in the shipped preset (SW5, owner yes on a positive games read). Same nodes and moves; `SEARCH_ARM=0` =
  the previous interior. Backups `g73fpgo`, its .so in `/mnt/e/chess_data/so_backup_g73s/`. OPTIMIZATION_LOG 11-14 12:18.
- 11-13: `MOVEGEN_FAST = 1` in the shipped preset (owner: "pure speed ... we can ship it"). Same moves, same fingerprints (a
  result-identical build keeps the gen); `MOVEGEN_FAST=0` = the first build's path. Profile `/mnt/e/chess_data/pgo_g73f`. Backups:
  `g73pgo`, its .so in `/mnt/e/chess_data/so_backup_g73/`. Queues #222 A (build, gates, pinned bench), #223 (install, Cython,
  instructions −5.22% default vs off at equal nodes), #224 (identity games, Cython nps). OPTIMIZATION_LOG 11-13 11:50.
- WAC d10 fingerprint **249 / 37,279,382 / EBF 3.758** (UCI `bench` == Cython `V2_PRESET=shipped`). = gen 7.2 + `SEE_PER_MOVE 3`
  (the per-move exchange value in capture ordering and the qsearch filter) in the shipped preset's gen 7 block. Knobs:
  `SEE_PER_MOVE=0` = gen 7.2 247 / 39,861,964 · `SEE_PER_MOVE=0,MOPUP_V2=0` = gen 7.1 247 / 39,852,210 · `V2_SHIP_GEN=6` = gen 6.7
  251 / 36,859,850 · v1 250 / 35,310,778. Id "AlphaUX (v2 gen 7.3)". Profile `/mnt/e/chess_data/pgo_g73`. Backups: `g72pgo`
  (gen 7.2), gen 7.2's .so in `/mnt/e/chess_data/so_backup_g72/`. Queue #217. Evidence and games: OPTIMIZATION_LOG 11-12 15:43.

  The ledger table below runs from gen 7.3 to gen 7.7. Gen 7.8 to gen 7.12 are recorded in their dated entries above; the
  current production build is the one in this section's heading.

  | build (production from) | change | pinned UCI bench, same session | real-play nps (venue) | games check | Cython module (UI) |
  |---|---|---|---|---|---|
  | **`chess_engine_uci_g77pgo` (11-19)** | gen 7.7 (`ENABLE_QSTANDPAT_SEED` + `SORT_KEYED 1`) | #278, ×11 alternating vs `g76pgo`, pinned core 5 (medians; a noisier box than #275): **g77 26,898 ms · 1,335,477 nps; g76 26,352 · 1,333,423**. Within-round **time 0.992 (7 of 11), nps 1.030**: the same time on 2.2% more bench nodes. SORT_KEYED alone (#275, quiet, ×21): time 0.989 (19 of 21), nps 1.011 | #274 seed arm (the knob on gen 7.6, no SORT_KEYED), 2,000 g 10+0.1: **nps 1,581k vs 1,574k**, 0.227 vs 0.229 s per move, depth 11.6 vs 11.7 | 2,000 g vs gen 7.6 **+21.9 (+10.4 … +33.5)**; SF18 +3.50 pp z +2.26; Mediocre −0.50 pp z −0.27 (a null at 92%) | 254 / 35,922,538 / 3.670; `ENABLE_QSTANDPAT_SEED=0` 246 / 35,138,434 / 3.698 |
  | `chess_engine_uci_g76pgo` (11-17) | gen 7.6 (`SV2_VERIFY_PROMOTE 1`) | #263, ×9 alternating vs `g75pgo`, pinned core 5 (medians): **g76 26,806 ms · 1,310,805 nps; g75 27,073 · 1,301,493**. Within-round **time 0.995 (6 of 9), nps 1.002**: unchanged, on 0.3% fewer bench nodes | #257 prom arm (same knob on `g75pgo`), 2,001 g 10+0.1: **nps 1,343k vs 1,340k**, 0.226 vs 0.229 s per move, depth 11.3 both (two windows slowed by a hold, both arms alike) | 2,001 g vs gen 7.5 **+18.1 (+6.3 … +30.0)**; load-slowed pairs dropped +20.0 (+6.0 … +34.1); SF18 +1.40 pp z +0.90; Mediocre +1.17 pp z +0.59 | 246 / 35,138,434 / 3.698; `SV2_VERIFY_PROMOTE=0` 252 / 35,235,460 / 3.701 |
  | `chess_engine_uci_g75pgo` (11-16) | gen 7.5 (C2c + eval speed) | #257, ×9 three arms rotating, pinned core 5 (medians): **g75 26,467 ms · 1,331,254 nps; g74e (speed alone) 25,770 · 1,448,187; g74 27,498 · 1,357,173**. Within-round: **g75 / g74 time 0.981 (9 of 9), nps 0.962**; g74e / g74 time 0.957 (8 of 9), nps 1.045; g75 / g74e time 1.014, nps 0.931 (C2c's nodes cost ~7% more on 5.6% fewer). #255 (disturbed): def / g74 0.972, 5 of 9; #252 (quiet): speed −4.7%, 9 of 9; cachegrind −9.574% Ir | #252 c2c arm (same knobs on `g74pgo`, no speed preset), 2,000 g 10+0.1: **nps 1,513k vs 1,597k (−5.3%)**, 0.232 vs 0.239 s per move, depth 11.5 vs 11.8, nodes 350k vs 382k | 2,000 g vs gen 7.4 **+76.4 (+64.4 … +88.6)**; SF18 +9.63 pp z +6.07; Mediocre +7.00 pp z +2.84 | 252 / 35,235,460 / 3.701; three FIX off 250 / 37,320,382 / 3.743 |
  | `chess_engine_uci_g74pgo` (11-15) | gen 7.4 (`SV2_VERIFY_DEEPER 1`) | #248, alternating × 6 vs `g73spgo`, pinned: **g74 29,155 ms mean · 1,280,794 nps; g73s 28,201 ms · 1,322,511** ⇒ **+3.4% time, nps −3.2%** on a +0.1% tree (g74 slower in 5 of 6 pairs): the re-searches D7 skips were cheap, warm nodes, so the bench pays per node; games read level time per move at equal depth (next column) | #241's d7 arm (`d7pgo`, same rule), 2,001 g 10+0.1: **nps 1,466k vs 1,518k (−3.4%) at level time per move** (0.241 vs 0.242 s), depth 11.5 both, nodes per move −4.0% | 2,001 g vs gen 7.3 **+38.4 (+25.3 … +51.6)**; SF18 z +0.12; Mediocre z +0.50 | 250 / 37,320,382 / 3.743; `SV2_VERIFY_DEEPER=0` 249 / 37,279,382 |
  | `chess_engine_uci_g73spgo` (11-14) | `SEARCH_ARM 1` (result-identical) | #225, alternating × 6 vs `g73fpgo`, pinned: **g73s 28,084 ms mean; g73f 28,110 ms** (level). #207b: −1.87% instructions, −2.86% time to depth 13 | #225 + #236, 2,000 g 10+0.1: nps 1,554k vs 1,518k (+2.4%), time per move level | 2,000 g vs `g73fpgo` **+15.8 (+3.0 … +28.7)**; identity games 0 / 120 diverged | 249 / 37,279,382 / 3.758; `SEARCH_ARM=0` the same |
  | `chess_engine_uci_g73fpgo` (11-13) | `MOVEGEN_FAST 1` (result-identical) | #222 A, alternating × 6 vs `g73pgo`, pinned: **g73f 29,450 ms mean · 1,266,235 nps; g73 30,081 ms · 1,239,678** ⇒ **−2.10% time, nps +2.1%** on the same tree. #219 time to depth 13 (PGO, 5 reps): −3.52%, nps 1,489 → 1,544 k | next match | identity games #224: **diverged 0 / 120** (eg, kp, uho × 40 at 30k nodes, one process per side), 0 crashes | 249 / 37,279,382 / 3.758, `MOVEGEN_FAST=1` in the toggles; `depth_nps_bench` 60 FENs LIGHTNING pinned × 3: median 1.118 / 1.107 / 1.094 M nps, depth 14 / 14 / 13 |
  | `chess_engine_uci_g73pgo` (11-12) | gen 7.3 (`SEE_PER_MOVE 3`) | #217, alternating × 6 vs `g72pgo`, pinned: **gen 7.3 27,559 ms mean · 1,352,817 nps; gen 7.2 29,504 ms · 1,351,505** ⇒ **−6.6% time**, nps level, on a −6.5% tree. Earlier, the same binary (`sv2_pgo1pe`, #213) knob 0 vs 3 × 4: **28.9 s vs 26.8 s (−7.1%), 1.380 M vs 1.389 M nps (+0.7%)** on −6.5% nodes | the 2,800 gating games (#209 + #210, 10+0.1 UHO, search v2's port = production's trees): **1,638k vs 1,627k (+0.7%)**, depth 11.6 / 11.5 | 0 forfeits, 0 stalls in 2,800 g | 249 / 37,279,382 / 3.758 |

## ⭐⭐⭐⭐ PREVIOUS ENGINE: v2 gen 7.2 + PGO (2026-11-11 12:27 – 11-12, owner), `chess_engine_uci_g72pgo`
- WAC d10 fingerprint **247 / 39,861,964 / EBF 3.762** (UCI `bench` == Cython `V2_PRESET=shipped`). = gen 7.1 + `MOPUP_V2 100`
  (the bare-king technique value) in the shipped preset's gen 7 block, plus no resignation with a lone king against no pawns.
  Knobs: `MOPUP_V2=0` = gen 7.1 247 / 39,852,210 · `LAZY_V2=0,MOPUP_V2=0` = gen 7 246 / 36,509,830 · `V2_SHIP_GEN=6` = gen 6.7
  251 / 36,859,850 · v1 250 / 35,310,778. Id "AlphaUX (v2 gen 7.2)". Profile `/mnt/e/chess_data/pgo_g72`. Backups: `g71pgo`
  (gen 7.1), gen 7.1's .so in `pgo_g72/`. Queue #199. Mirror test N=4000: 0 violations.
- A narrow item judged where it fires (OPTIMIZATION_LOG 11-11 11:10): K+B+N vs K 30 / 30 at 1M nodes (was 1), two bishops
  30 / 30 at 100k (was 15); cachegrind +0.0009% instructions elsewhere.

  | build (production from) | change | pinned UCI bench, same session | real-play nps (venue) | games check | Cython module (UI) |
  |---|---|---|---|---|---|
  | **`chess_engine_uci_g72pgo` (11-11) = production then** | gen 7.2 (MOPUP_V2 100 + bare-king no-resign) | #199, alternating × 6 vs `g71pgo`: **gen 7.2 31,438 ms mean · 1,268,039 nps; gen 7.1 31,622 ms · 1,260,704** ⇒ −0.6% time (noise; tree +0.02%) | production smoke vs `g71pgo`, 60 g 10+0.1 UHO (#199): **1,463,095 vs 1,447,840 (+1.1%)**, depth 11.2 / 11.2, nodes per move 345,350 vs 344,733 | smoke 31.5 / 60, 0 forfeits, 0 stalls | 247 / 39,861,964 / 3.762 |

## ⭐⭐⭐⭐ PREVIOUS ENGINE: v2 gen 7.1 + PGO (2026-11-09 12:56 – 11-11, owner), `chess_engine_uci_g71pgo`
- WAC d10 fingerprint **247 / 39,852,210 / EBF 3.762** (UCI `bench` == Cython `V2_PRESET=shipped` == keep_gate's knobs on
  `chess_engine_uci_lazy3`). = gen 7 + lazy eval keep_gate (`LAZY_V2 7`, `LAZY_V2_KEEP 1`, `LAZY_V2_GATE 3`) in the shipped
  preset's gen 7 block. Knobs: `LAZY_V2=0` = gen 7 246 / 36,509,830 · `V2_SHIP_GEN=6` = gen 6.7 251 / 36,859,850 · `=5` 258 /
  47,689,586 · v1 250 / 35,310,775-778 (UCI; wobbles from run to run on one binary) / 35,310,778 (Cython). Id "AlphaUX (v2 gen
  7.1)". Profile `/mnt/e/chess_data/pgo_g71`. Backups: `g7pgo` (gen 7), gen 7's .so in `pgo_g71/`. Queue #188.
- A speed change, so compare it on time, never on nodes (bench nodes +9.2% at depth 10 on WAC).
- Games: timed self-play +12.9 (−0.7 … +26.5) over 2,000 g (#185, z 1.86); Mediocre 83.2% vs 79.2% (#186); SF18 @ 1,100 at
  equal nodes −1.02 pp over 8 opening sets (#185 + #187). OPTIMIZATION_LOG 11-09; watch list in LAZY-EVAL.md §7.
- **Build ledger of gen 7.1:**

  | build (production from) | change | pinned UCI bench, same session | real-play nps (venue) | games check | Cython module (UI) |
  |---|---|---|---|---|---|
  | **`chess_engine_uci_g71pgo` (11-09) = production then** | gen 7.1 (lazy eval keep_gate) | #188, alternating × 6 vs `g7pgo`: **gen 7.1 30,136 ms mean · 1,322,646 nps; gen 7 28,926 ms · 1,262,632** ⇒ nps +4.8%, **+4.2% slower to depth 10 on WAC** (tree +9.2%; the 22-set grid read −5.1%, #186) | production smoke vs `g7pgo`, 60 g 10+0.1 UHO (#188): **1,469,885 vs 1,392,146 (+5.6%)**, depth 11.2 / 11.1, nodes per move 343,960 vs 324,552; keep_gate knobs on lazy3, 2,000 g (#185): +6.3% | +12.9 (−0.7 … +26.5) on lazy3; smoke 29 / 60, 0 forfeits | 247 / 39,852,210 / 3.762 |

## ⭐⭐⭐ EARLIER ENGINE: v2 gen 7 + PGO (2026-11-07 10:23 – 11-09, owner), `chess_engine_uci_g7pgo`
- WAC d10 fingerprint **246 / 36,509,830 / EBF 3.783** (UCI `bench` == Cython `V2_PRESET=shipped` == arm S's file knobs on gen 6.7).
  = gen 6.7 + the big retune's stage 1 tables (arm S) compiled in `ship_tables_v5.h`, `V2_SHIP_GEN` 7 + S's piece values. Knobs:
  `V2_SHIP_GEN=6` = gen 6.7 251 / 36,859,850 · `=5` 258 / 47,689,586 · v1 250 / 35,310,775 (UCI) / 35,310,778 (Cython). Id
  "AlphaUX (v2 gen 7)". Profile `/mnt/e/chess_data/pgo_g7`. Backups: `g67pgo` (gen 6.7), gen 6.7's .so in `pgo_g7/`.
- Games: timed self-play +16.0 (+6.2 … +25.8) over 4,000 g (#167 + #171, z 3.20); 50k nodes +15.4 (+5.6 … +25.2) over 4,000 g;
  SF18 @ 1,100 −0.90 pp ± 4.88; Mediocre passed (#167). OPTIMIZATION_LOG 11-07.
- **Build ledger of gen 7:**

  | build (production from) | change | pinned UCI bench, same session | real-play nps (venue) | games check | Cython module (UI) |
  |---|---|---|---|---|---|
  | **`chess_engine_uci_g7pgo` (11-07 – 11-09)** | gen 7 (retune tables) | #175, alternating × 6 vs `g67pgo`, quiet box (OneDrive off): **gen 7 fastest 27.32 s · 1,336,214 nps, median 27.59 s**; gen 6.7 27.56 s · 1,337,679, median 27.74 s ⇒ nps level (−0.1%), 0.5-0.8% faster to fixed depth (0.95% fewer nodes) | S's knobs on `g67pgo` vs `g67pgo`, 4,000 g 10+0.1 UHO (#167 + #171): **1,493,327 vs 1,494,108 (−0.05%)**, depth 11.4 / 11.4, nodes per move 356,581 vs 360,204 (file tables vs compiled: same arrays at run time) | +16.0 (+6.2 … +25.8) | 246 / 36,509,830 / 3.783 |
- Benches (S, deterministic, #169): STS full d10 10,006 (gen 6.7 9,830), STS300 @ 249k 1,890 (1,928), WAC d10 246 (251); static
  ladder own-play 147.75 (147.48), diverse 106.01 (107.68); static WDL 372.3 vs 384.2 (−3.1%), d10 WDL 197.6 vs 201.3 (−1.9%).

## ⭐⭐⭐ OLDER ENGINE: v2 gen 6.7 + PGO (2026-11-05 ~10:05 – 11-07, owner), `chess_engine_uci_g67pgo`
- WAC d10 fingerprint **251 / 36,859,850 / EBF 3.812** (UCI `bench` == Cython `V2_PRESET=shipped`). = gen 6.5 +
  `ENABLE_TT_FLAG_FIX` in the shipped preset (the TT bound flag of a PVS re-search computed against the window actually
  searched; dead since 08-22 because its start-up read defaulted to off). Gen 6.6's mate bundle is off again. Knobs:
  `ENABLE_TT_FLAG_FIX=0` = gen 6.5 252 / 36,960,934 · + `FIX_TT_MATE=1,FIX_MDP=1,ENABLE_NULL_MATE_CLAMP=1` 249 / 38,002,371 · that
  with the flag fix 0 = gen 6.6 252 / 39,257,155 · gen 6.4 knobs 249 / 36,991,901 · `V2_SHIP_GEN=5` 258 / 47,689,586 · v1 250 /
  35,310,778 (UCI and Cython). Id "AlphaUX (v2 gen 6.7)". F15 flags (no hardening) by default. Backups: `g66pgo`, `f15pgo`.
- Games: flag fix +23.3 (+10.1 … +36.6) on gen 6.6 (2,000 g), +13.9 (−18.4 … +46.4) on gen 6.5 (400 g), **production binaries
  +24.4 (−4.8 … +53.9) vs `f15pgo`** (400 g, #157); SF18 @ 1,100 +0.50 pp (on 6.6) / +0.30 pp (on 6.5); Mediocre 81.7% vs
  79.6%. OPTIMIZATION_LOG 11-05.
- **Build ledger of gen 6.7:**

  | build (production from) | change | pinned UCI bench, same session (#157), fastest of 6 alternating rounds | real-play nps (venue) | games check | Cython module (UI) |
  |---|---|---|---|---|---|
  | **`chess_engine_uci_g67pgo` (11-05) = production then** | gen 6.7 (F15 flags by default) | gen 6.5 `f15pgo` 28.39 s · 1,301,943 nps; gen 6.6 `g66pgo` 30.63 s · 1,281,832; **gen 6.7 28.42 s · 1,297,090** ⇒ level with gen 6.5 (nps −0.4%, nodes −0.3%), **7.2% faster to fixed depth than gen 6.6** (its +6.2% nodes). ⚠️ 5 of 18 runs disturbed (41-44 s; medians 30.43 / 31.98 / 28.83 s) | vs `f15pgo`, 400 g 10+0.1 UHO: **1,250,365 vs 1,233,832 (+1.3%)**, depth 10.9 / 10.9, nodes per move 300,128 vs 296,477 (absolute nps below other sessions: same-session ratio only) | +24.4 (−4.8 … +53.9) | 251 / 36,859,850 / 3.812; WAC speed MAX_NPS 997,290 vs gen 6.5's 954,816 (#158, clean) and 966,436 vs 990,644 (#157, disturbed) ⇒ level |
- Benches vs gen 6.5 (Cython): WAC at LIGHTNING mean depth (non-mate) **15.372 vs 15.370** (#158, clean); solved **262 vs 268**
  (#158) and 267 vs 267 (#157, gen 6.7's run disturbed) — a timed count; the deterministic WAC reads show no tactical loss (d10 251
  vs 252, 249k nodes 250 vs 250), noted as a watch item. STS300 d10 **2,018** (6.5: 1,908, 6.6: 2,020), full STS d10 **9,830**
  (9,620 / 9,860), **STS300 @ 249k 1,928** (1,890 / 1,845), WAC @ 249k 250 (250 / 246), all inside STS's ±150 floor. Static eval
  unchanged since gen 6.4.
- d10 nodes per WAC position over the v2 gens (same bench, same counter; v1 35,310,778): gen 1 +43% · gen 5 +35% · gen 6.2 +31% ·
  gen 6.3 (threat-aware ordering) +20% · gen 6.4 (threats in eval + RFP 600) +4.8% · **gen 6.7 +4.4%**. The printed EBF is not a
  branching factor (`ebf-metric-is-not-comparable`); a per-iteration one is the search arc's first instrument.

## ⭐⭐⭐ NOT KEPT: v2 gen 6.6 + PGO (2026-11-04 18:54 – 2026-11-05 ~10:05, lazy pass), `chess_engine_uci_g66pgo`
- WAC d10 fingerprint **252 / 39,257,155 / EBF 3.700** (UCI `bench` == Cython `V2_PRESET=shipped`). = gen 6.5 + the mate-score
  bundle in the shipped preset: `FIX_TT_MATE 1` (mates stored in the TT as distance from the stored position), `FIX_MDP 1`
  (mate-distance pruning), `ENABLE_NULL_MATE_CLAMP 1` (an unproven null-move mate returns the bound; "shipped" 08-22 but off
  until now). The three at 0 = gen 6.5 = 252 / 36,960,934 (UCI and Cython); + the seven gen 6.5 fixes at 0 = gen 6.4 249 /
  36,991,901; `V2_SHIP_GEN=5` 258 / 47,689,586; v1 (`EvalArm 0`) 250 / 35,310,778 on this binary and on Cython (the F15 build
  read 35,310,775: v1 moves with code layout). Id "AlphaUX (v2 gen 6.6)". Gen 6.5's binary: `chess_engine_uci_f15pgo`.
- Games: vs gen 6.5 (same plain binary, knobs) **−9.0 (−28.3 … +10.2)**, 1,000 g — inside the not-harmful bar at its edge;
  owner 11-04: lazy pass. Replicate (production binaries, #152) −2.4 (−21.8 … +16.9) ⇒ pooled ≈ −5.7 ± 7.0. **SF18 @ 1,100
  (#152, paired seed 1521): 54.4% vs 58.0%, −3.60 pp ± 4.92, z −1.43 — below the −1σ bar ⇒ FLAGGED, owner's call.**
  `ENABLE_TT_FLAG_FIX` on top: +34.2 (+15.4 … +53.2), replicate +12.5 (−6.0 … +31.1) ⇒ **pooled +23.3 (+10.1 … +36.6)**, 2,000 g
  (#152 / #153). 2×2 (#155, SF18 seed 1521): the fix is SF18-neutral on both gens (+0.50 pp on 6.6, +0.30 pp on 6.5) and
  +13.9 (−18.4 … +46.4) in self-play on gen 6.5; gen 6.6 + fix vs gen 6.5 still −3.10 pp (z −1.22) ⇒ the bundle's SF18 deficit
  is not repaired by the fix. Mediocre for gen 6.5 + fix in #156.
  F15 re-check (#153): real play +3.4% nps, identical games ⇒ confirmed. STS: gen 6.4's knobs reproduce #117 exactly, so gen
  6.5's lower STS is its seven search fixes.
- **Build ledger of gen 6.6:**

  | build (production from) | change | pinned UCI bench vs gen 6.5's binary, same session | real-play nps (venue) | games check | Cython module (UI) |
  |---|---|---|---|---|---|
  | `chess_engine_uci_g66pgo` (11-04 18:54, production until gen 6.7) | gen 6.6 (F15 flags by default) | 6 alternating rounds: 29.38 s vs 31.69 s (+7.9%); without the first, disturbed pair 29.12 vs 31.02 s (+6.5%) = the +6.2% nodes per fixed depth, **nps level** (−0.3%) | #150 (same plain binary): 1,427,154 vs 1,433,885 (−0.5%, UHO); production binaries (#152 replicate): **1,395,907 vs 1,400,644 (−0.3%, UHO)**, depth 11.2 vs 11.3 | #150 −9.0 ± 19.3; replicate −2.4 ± 19.4; SF18 −3.60 pp ± 4.92 (flagged) | 252 / 39,257,155 / 3.700 |
- Benches vs gen 6.5 (queue #151, Cython): WAC at LIGHTNING 271 vs 267 solved; EBF 3.700 vs 3.813; STS300 d10 2,020 vs 1,908,
  full STS d10 9,860 vs 9,620, STS300 @ 249k 1,845 vs 1,890 (all inside STS's ±150 floor). WAC mates (92 per Stockfish): found 63,
  exact 63, impossibly short 0 (gen 6.5: 64 / 61 / 3). Static eval unchanged since gen 6.4 (owner 11-04: re-run the static
  ladder after the retune).

## ⭐⭐⭐⭐ PREVIOUS ENGINE: v2 gen 6.5 + PGO (2026-11-03), last build `chess_engine_uci_f15pgo` (2026-11-04)
- WAC d10 fingerprint **252 / 36,960,934 / EBF 3.813** (UCI `bench` == Cython `V2_PRESET=shipped`). = gen 6.4 + seven search
  correctness fixes (`FIX_MAX_NULL 1`, `NULL_NPM_GUARD 2`, `FIX_MATE_50 1`, `FIX_HALFMOVE 1`, `FIX_REP_KEY 1`, `FIX_KILLER_SPLICE 1`,
  `FIX_MATE_GATE 1`), all in the shipped gen-6 block (v1 frozen). The seven at 0 = gen 6.4 = 249 / 36,991,901; v1 (`EvalArm 0`)
  = 250 / 35,310,778 on the Cython module and on UCI builds up to `g65b8pgo`, **35,310,775 on `f15pgo`** (F15 layout; v2 exact).
  Id "AlphaUX (v2 gen 6.5)". Backup of gen 6.4 production: `chess_engine_uci_g64pgo`.
- vs gen 6.4 at 10+0.1 on UHO: +8.7 ± 18.7 (1,000 g). d10 nodes per position: UHO −6.5% (median ratio 0.937), WAC +0.5% (mate
  positions +27%, the mate gate searching defences it used to prune). OPTIMIZATION_LOG 11-03.
- **Build ledger of gen 6.5** (every build plays identically: same fingerprint, identity games where run):

  | build (production from) | change | pinned UCI bench, same session as the build before | real-play nps (venue) | games check | Cython module (UI) |
  |---|---|---|---|---|---|
  | `chess_engine_uci_g65pgo` (11-03 a.m.) | gen 6.5 | 32.9 s, 1,124,408 nps | 1,165,753 (UHO self-play) | — | — |
  | `chess_engine_uci_g65fpgo` (11-03 p.m.) | + batch 7 (`KS_FAST`, `REP_FILTER`, `PAWN_HASH`) | 30.9 s, 1,196,942 nps (**+6.4%**) | 1,268,698 (**+8.8%**, UHO) | +12.9 Elo (−5.9 … +31.7) | 915,540 → 1,006,721 (**+10.0%**) |
  | `chess_engine_uci_g65b8pgo` (11-03 ~21:00) | + batch 8 (`SCRATCH_REUSE`, `PIN_FAST`) | 28.56 vs 30.06 s (**+5.3%**) | 1,346,840 vs 1,295,095 (**+4.0%**, UHO) | 120/120 identical (#145); match −13.2, noise | 948,418 → 980,036 (+3.3%, ⚠️ disturbed) |
  | **`chess_engine_uci_f15pgo` (11-04 14:15) = production then** | + F15 hardening off (`build_uci.sh` default) | 28.78 vs 29.47 s (**+2.4%**, undisturbed runs) | read on gen 6.6's code (#153, `HARDEN=1` PGO build vs production): **1,490,133 vs 1,441,031 (+3.4%, UHO)**; pinned bench +3.0% | 120/120 identical (#147; #153 again on gen 6.6) | not applied (UCI binary only) |

  Cumulative, real play: gen 6.5 1,165,753 → 1,346,840 nps after batch 8 (**+15.5%**, UHO self-play), F15 on top still to read.
  Against gen 6.4 in the Mediocre legs (#143, same venue for both): 1,176,815 → 1,332,613 nps (**+13.2%**, depth 10.9 → 11.2).
  Endgame venues run faster: 2.40-2.44M nps (#144, halfmove-80 endgame starts).
- Outside opponents vs gen 6.4 (queue #143, 11-04): SF18 @ 1,100 nodes 56.10% vs 55.30%, paired +0.80 pp ± 4.82 · Mediocre 10+0.1
  +236.8 (79.6%) vs +212.4 (77.25%). Real play in the Mediocre legs: production **1,332,613 nps**, depth 11.2 vs `g64pgo`
  1,176,815 nps, depth 10.9 (+13.2%). OPTIMIZATION_LOG 11-04.

## ⭐⭐⭐⭐ PREVIOUS ENGINE: v2 gen 6.4 + PGO (2026-10-30)
- WAC d10 fingerprint **249 / 36,991,901 / EBF 3.903** (UCI `bench` == Cython `V2_PRESET=shipped`); `Knobs THREAT_V2_PCT=0,RFP_MARGIN=1000`
  = gen 6.3 = 256 / 42,263,170; adding `THREAT_ORDER_W=0` = gen 6.2 = 257 / 46,196,950; `V2_SHIP_GEN=5` = 258 / 47,689,586; v1
  (`EvalArm 0`) = 250 / 35,310,778. Id "AlphaUX (v2 gen 6.4)". Backup of gen 6.3 production: `chess_engine_uci_g63pgo`
  (gen 6.4's own copy: `chess_engine_uci_g64pgo`).
- = gen 6.3 + threats in the eval (`THREAT_V2_PCT 100`, `HANGING 1`, `KING 1`, `PAWN_TARGETS 1`, `MG_PCT 50`, `EG_PCT 100`) + the
  pruning margin `RFP_MARGIN 600` (was 1000), all in the `V2_PRESET=shipped` gen-6 block (v1 frozen).
- vs gen 6.3: 10+0.1 +73.0 ± 19.3 and +60.0 ± 19.9 (two seeds, 1,000 g each), 60+0.6 +61.4 ± 45.1 (200 g); SF18 @1100 55.4% vs
  53.8% (same openings); Mediocre 0.5 at 60+0.6 +208.7 ± 86.9 on 80 g (6.3 +113.3); Stockfish 1.1 at 3× time odds 29.5% vs 29.25%.
- Benches (queue #117, OPTIMIZATION_LOG 10-30): STS300 at 249,014 nodes **1,944** (6.3 1,890; gen 4 1,883); full STS d10 **10,063**
  (9,822; 9,727); WAC LIGHTNING depth 15.32 (14.94); Cython WAC speed 921k nps pinned (6.3 935k); UCI bench (PGO) 31.5 s vs 35.4 s
  for the gen 6.3 knobs on the same binary. Static: own-play ceiling 147.5 (SF11 151.4), diverse 107.7 (SF11 95.3), SF18 WDL 384.2
  (SF11 334.9).

## ⭐⭐⭐⭐ v2 gen 6.3 + PGO (2026-10-28)
- WAC d10 fingerprint **256 / 42,263,170 / EBF 3.938** (UCI `bench` == Cython `V2_PRESET=shipped`); `Knobs THREAT_ORDER_W=0` = gen 6.2 = 257 / 46,196,950; v1
  (`EvalArm 0`) = 250 / 35,310,778. Id "AlphaUX (v2 gen 6.3)". Backup of gen 6.2 production: `chess_engine_uci_g62pgo`.
- = gen 6 + the TM_MODE 1 clock rule (6.1) + the TM factors TM_START 175 / TM_SINGLE 1 / TM_SCALE 7 / TM_NORM 95 /
  TM_OPT_PLY 1 (6.2; clock games only, bench-identical) + threat-aware quiet ordering THREAT_ORDER_W 100 (6.3, −8.5% bench nodes).
- 6.3 games vs gen 6.2: 10+0.1 +21.4 ± 13.5 (2,000 g, 2 seeds), 60+0.6 +41.9 ± 45.6 (200 g); SF18 @1100 nodes 53.8% vs 50.4%
  (500 g each); Mediocre 0.5 at 60+0.6 +113 vs 6.2's +119 on the same openings (flat).
- Bench speed with a games queue running beside it: 898k nps (6.2 config on the same binary 911k); clean figure still to take.

## ⭐⭐⭐⭐ v2 gen 6 + PGO (2026-10-24)
- WAC d10 fingerprint **257 / 46,196,950 / EBF 3.922** (UCI == Cython); `V2_SHIP_GEN=5` = 258 / 47,689,586; v1 = 250 / 35,310,778.
- = gen 5 + speed batches 2-6 (atomics, sparse history decay, quick legal-move test, king-safety mask reuse, four-table prefetch,
  flat slider tables) + the depth-cap crash fix + EVAL_CACHE_FORM 2 + tables TT 2^22 / eval, q, move-gen 2^20 (≈ 0.25 GB per
  process, was 1.23 GB) + UCI `Hash` (default 128) + PGO.
- Real play (fastchess, 3 games at once): **st=1 900k nps vs gen 5's 656k (+37%), depth 13.0 vs 12.8; 60+0.6 1.28M vs 926k**.
  UCI bench ≈ 1.05-1.10M nps (the smaller tables clear faster per position).
- Games vs gen 5 production: st=1 **+41.0 ± 30.8** (400 g), 60+0.6 **+79.5 ± 41.2** (200 g), 0 crashes. vs Mediocre 0.5 (200 g each):
  st=1 +76.8, 60+0.6 +7.4 (our clock use under-spends: 0.94 vs 1.38 s/move).
- Concurrency (10-25, median per-move nps): gen-6 tables 821k / 803k / 739k at 1 / 3 / 4 games; old tables 864k / 622k / 742k.

## ⭐⭐⭐ v2 gen 5 + speed batch S1-S4 (2026-10-22)
Gen 5 = gen 4 + search correctness `FIX_DRAW_EXIT` + `FIX_QS_CHECK` (v2 block only). S1-S4 are result-identical speed changes (qsearch
quiet skip, noisy-only qsearch generation, huge-page tables, search-path repetition stack), applied to both arms.

| Gate | **v2 gen 5 (S1-S4)** | v1 (legacy control) | notes |
| --- | --- | --- | --- |
| WAC d10 | **258/300 · 47,689,586 · EBF 3.926** | 250/300 · 35,310,778 · 3.784 (unchanged) | `V2_SHIP_GEN=4` = 258 / 47,689,413 |
| STS300 / full d10 | 2068 / 9571 (gen 5, before S1-S4; results identical after) | 1796 / 8746 | gen 4 2115 / 9727 |
| WAC at LIGHTNING | 256 solved · mean depth 13.9 (gen 5, before S1-S4) | — | re-take after the speed batch |
| speed, UCI `bench` (v2, pinned) | **≈ 600-635k nps** (this morning ≈ 500k) | ≈ 450-460k | ⚠️ the bench clears all tables per position (~19% of its time): real play is faster than it says |
| equal-time games | gen 5 vs gen 4 +2.6 ± 29.4 (400 g) | — | speed batch vs this morning: queue #93 |

Native binary check (every build): `printf 'bench\nquit\n' | build_uci/chess_engine_uci` ⇒ `solved 258/300 nodes 47689586`.

## ⭐⭐ v2 gen 4 (2026-10-20) — the search-transition starting point
v2 is the engine since 2026-10-19 (OPTIMIZATION_LOG 10-19 / 10-20); the sections below this one are the **v1 legacy control**
history. Run v2 as `V2_PRESET=shipped`; v1 = no env (`EVAL_ARM=0`). Canonical byte-identity command unchanged:
`MAX_DEPTH=10 USE_OPENING_BOOK=0 PRESET=LONG_FORMAT`.

| Gate | **v2 gen 4** | v1 (legacy control) | notes |
| --- | --- | --- | --- |
| WAC d10 | **258/300 · 47,689,413 nodes · EBF 3.926** | 250/300 · 35,310,778 · 3.784 | fingerprint; `V2_SHIP_GEN=3` = 259 / 47,869,841 |
| STS300 d10 | **2115/3000 (70.5%)** | 1796 (59.9%) | reference ladder: SF11 1983 · SF15.1c 2134 · SF18 2414 (d10); SF11 @ 249k nodes 2374 |
| STS full 15 themes d10 | **9727/15000 (64.8%)** | 8746 (58.3%) | per-theme map in OPTIMIZATION_LOG 10-20 (themes do not replicate; totals do) |
| WAC at LIGHTNING | 254 solved · mean depth **13.8** | 257 · **14.5** | non-mate positions; v1 ~½ ply deeper at equal time |
| speed (WAC, pinned, max of 3) | **397k nps** | 354k nps | Cython path; the native binary's `bench` ≈ 500k nps (no cache-stat walk) |
| equal-time games | **+178 (st=1, 274 g) · +199 (60+0.6, 300 g) vs v1** | — | vs SF18 @ 5 ms 11.3% (200 g), @ 20 ms 0/200 |
| win% MSE vs SF18 d14 (calibrated) | static 106.2 / WDL 390.8 · d10 56.3 / 212.4 | 174.0 / 566.2 · 99.0 / 320.8 | SF11 static 112.1 / 334.9 — 5,988 held-out quiet rows |

Native binary check (every build): `printf 'bench\nquit\n' | build_uci/chess_engine_uci` ⇒ `solved 258/300 nodes 47689413`.

## ⭐ v1 LEGACY control (2026-06-15, post eval-speed bundle: rook surrogate + lossless attack-layer caches, commit `535513f`)

Shipped since the 2026-06-07 control: color-symmetry, **SEE fix**, A1 leaf-exit, A2a eval-cache 0-sentinel,
**cheap-bishop**, history-LMR (reduce-more), CH-A@2000, **capgain** (`621e251`), **TT-depth-honesty** (`c596f44`),
**dead-pin DELETED** (`c113875`), and (commit `535513f`, 2026-06-15) the **eval-speed bundle default-on**:
`ENABLE_CHEAP_ROOK_MOBILITY` + lossless `ENABLE_ATTACK_LAYER_CACHE` + `ENABLE_ATTACK_LAYER_CACHE_MIDGAME`.
Re-baselined at shipped defaults (`PRESET=LONG_FORMAT MAX_DEPTH=10 USE_OPENING_BOOK=0`):

| Gate | **CURRENT control** | Notes |
| --- | --- | --- |
| WAC d10 solved | **261/300** | new default (lazy+LMP on, 2026-06-16); env-off control = 262/300 |
| WAC d10 total nodes | **134,429,469** | new default tree (−48.5% vs env-off). The **byte-identity control is the env-off 260,960,881** (`ENABLE_LMP=0 ENABLE_LAZY_RESORT=0`) — a search-only change must reproduce THAT with the lazy/LMP knobs off |
| STS300 d10 | **52.2% (1566/3000)** | env-off = 52.3% |
| nps @ d10 | lower raw nps | the lazy-resort/LMP per-node cost lowers raw nps vs the ~607k pre-LMP, but node EFFICIENCY (−48.5% nodes) more than pays for it → **+0.50 ply at equal time** (in-play, `summary.py`) |
| EBF (mean, d10) | **~4.20** | down from ~4.65 (LMP prunes the late-quiet width); CPW/SF-optimal ≈ 2 → still the #1 depth lever. |
| first-move-cutoff | **~93%** | move-1 ordering near-tapped; remaining EBF levers = more pruning (SEE-pruning still ABSENT) + eval precision. |

Self-play: lazy+LMP scored **+59.2 ±19.2 Elo** over base (1729 LIGHTNING games, 2026-06-16, SF18-adjudicated); +0.50 ply at equal time. (Prior eval-speed bundle: +11.2 ±20.7 Elo, 1487 games.)

Repro (⚠️ `USE_OPENING_BOOK=0` for determinism; the CSV `nodes` col logs 0 in piped runs → sum the stderr `(nodes=`):
```
PRESET=LONG_FORMAT MAX_DEPTH=10 USE_OPENING_BOOK=0 python diagnostics/tactical_test.py wac.epd <tag> 2>&1 | tee /tmp/w.log
grep -oE '\(nodes=[0-9]+' /tmp/w.log | grep -oE '[0-9]+' | awk '{s+=$1} END{print s}'   # => 134429469 (new default, lazy+LMP on)
MAX_DEPTH=10 USE_OPENING_BOOK=0 PRESET=LONG_FORMAT python diagnostics/sts_test.py sts300.epd <tag>  # => 52.2% (new default)
```
The **byte-identity control is now 262 / 260,960,881 / STS 52.3%**, recovered with `ENABLE_LMP=0 ENABLE_LAZY_RESORT=0`
(lazy/LMP off) — a future search-only change must reproduce THAT with its own flag off. (Further `ENABLE_CHEAP_ROOK_MOBILITY=0
ENABLE_ATTACK_LAYER_CACHE=0 ENABLE_ATTACK_LAYER_CACHE_MIDGAME=0` recovers the older pre-bundle 260 / 249,966,786 / 51.7%.)
Behavioral changes judged on WAC-solved + STS300 + self-play.
Bench via the vetted dispatcher: `bash selfplay/overnight_runner.sh wac <tag>` (or `wac_timed` for nps).

---

# Baseline performance reference — `main.py` single-position search (older, pre-symmetry)

Captured **2026-05-28**, before the cache-bug fixes (Bug 1 / Bug 2). Use this to check for regressions and speedups after engine changes.

## Test position

Set at [main.py:31](../../main.py#L31):

```
r2qk2r/pb3pp1/4p2p/2bnP3/1p2N3/3B4/PP3PPP/R1BQK2R b KQkq - 1 15
```

Run with: `python main.py` (from `NN Engine/` in WSL, after `python setupAI.py build_ext --inplace`).

## Search characteristics

- **Time-bounded iterative deepening** — the loop at [search_engine.cpp:298](../../search_engine.cpp#L298) runs while `elapsed <= MOVE_TIMES[depth_limit]`. Each depth completes fully, so per-depth output is deterministic; the run stops because wall-clock after depth 11 exceeds the depth-12 budget.
- All 3 runs reached **depth 11** and analyzed exactly **3,144,112** positions → per-depth results are reproducible.

## How to compare (correctness vs speed)

- **Correctness (must not regress):** the per-depth PV lines (d9–d11) and the per-move score tables (d10, d11) below must match **at every depth both versions reach**. These encode the search's actual minimax decisions and are independent of move-ordering.
- **Speedups are expected to move:** `Positions Analyzed`, cache hit counts, `Time Taken`. A speedup may let **depth 12 start**, which legitimately changes the final `Evaluation`/`Move` — that is an improvement, not a regression. In that case, compare the d11 output instead.
- **Regression = any mismatch in a shared-depth PV or per-move score table.**

## Canonical run (Run 1 — all 3 runs identical except wall-clock)

Cache sizes at start: Q CACHE 96 MB (8,388,608 slots), MOVE GEN 256 MB (8,388,608 slots); EVAL/TT empty.

```
SEARCHING DEPTH: 4    ELAPSED: 0.0242134
SEARCHING DEPTH: 5    ELAPSED: 0.0191286
SEARCHING DEPTH: 6    ELAPSED: 0.075939
SEARCHING DEPTH: 7    ELAPSED: 0.312798
SEARCHING DEPTH: 8    ELAPSED: 0.583515

SEARCHING DEPTH: 9
(4,8)->(2,6) | (5,1)->(7,1) | (8,6)->(8,5) | (5,4)->(3,5) | (2,6)->(3,5) | (4,1)->(1,4) | (5,8)->(6,8) | (3,1)->(4,2) | (1,8)->(4,8) |
ELAPSED: 2.4524

SEARCHING DEPTH: 10   (Num Moves: 45)
0   -35   77  (4,8)->(2,6)
1   -35   77  (4,8)->(5,7)
2   -58   77  (4,8)->(3,8)
3   -36   77  (4,8)->(1,5)
4  -134   77  (2,7)->(1,6)
5   -46   74  (3,5)->(5,7)
6   -80   74  (4,5)->(6,4)
7  -145   73  (4,5)->(3,7)
8  -497   73  (8,8)->(8,7)
9   -60   73  (4,5)->(2,6)
10 -198   73  (4,8)->(2,8)
11 -198   73  (2,7)->(3,8)
12  -39   73  (1,8)->(2,8)
13  -59   73  (8,8)->(6,8)
14 -427   73  (8,8)->(7,8)
15 -280   73  (5,8)->(4,7)
16 -280   73  (5,8)->(5,7)
17  -51   73  (4,8)->(3,7)
18  -79   68  (3,5)->(6,2)
19 -135   66  (7,7)->(7,5)
20 -198   63  (4,5)->(5,7)
21 -198   63  (4,8)->(8,4)
22 -155   58  (2,4)->(2,3)
23 -166   57  (3,5)->(2,6)
24 -2449  37  (4,8)->(7,5)
25 -280   24  (5,8)->(6,8)
26 -104  -24  (4,5)->(5,3)
27 -116  -34  (4,5)->(3,3)
28  -40  -40  (6,7)->(6,5)
29  -65  -65  (6,7)->(6,6)
30  -47  -73  (7,7)->(7,6)
31  -74  -74  (3,5)->(4,6)
32  -95  -95  (2,7)->(3,6)
33 -133 -133  (3,5)->(6,8)
34  -47 -135  (3,5)->(4,4)
Best: 0
(4,8)->(2,6) | (5,1)->(7,1) | (8,6)->(8,5) | (5,4)->(3,5) | (2,6)->(3,5) | (3,1)->(4,2) | (1,8)->(3,8) | (4,1)->(1,4) | (2,7)->(3,6) | (1,4)->(2,3) |
ELAPSED: 2.27661

SEARCHING DEPTH: 11   (Num Moves: 45)
0   -56  -35  (4,8)->(2,6)
1   -56  -35  (4,8)->(5,7)
2  -220  -35  (4,5)->(6,6)
3   -56  -36  (4,8)->(1,5)
4  -159  -39  (1,8)->(2,8)
5  -178  -40  (6,7)->(6,5)
6   -59  -46  (3,5)->(5,7)
7  -135  -47  (7,7)->(7,6)
8   -84  -47  (3,5)->(4,4)
9   -78  -47  (8,6)->(8,5)
10  -56  -51  (4,8)->(3,7)
11  -58  -58  (4,8)->(3,8)
12  -59  -59  (8,8)->(6,8)
13  -56  -60  (4,5)->(2,6)
14  -67  -65  (6,7)->(6,6)
15 -193  -74  (3,5)->(4,6)
16  -79  -79  (3,5)->(6,2)
17  -77  -80  (4,5)->(6,4)
18  -56  -95  (2,7)->(3,6)
19  -84 -104  (4,5)->(5,3)
20 -116 -116  (4,5)->(3,3)
21  -65 -117  (1,7)->(1,6)
22 -133 -133  (3,5)->(6,8)
23  -56 -134  (2,7)->(1,6)
24  -86 -135  (7,7)->(7,5)
25  -56 -145  (4,5)->(3,7)
26  -60 -155  (2,4)->(2,3)
Best: 0
(4,8)->(2,6) | (5,1)->(7,1) | (1,8)->(4,8) | (5,4)->(3,5) | (2,6)->(3,5) | (4,1)->(7,4) | (7,7)->(7,5) | (6,1)->(5,1) | (4,5)->(6,6) | (7,4)->(3,4) | (6,6)->(4,7) |
ELAPSED: 10.889
```

### End-of-search stats (Run 1)

```
EVAL CACHE VISITS:    1470029     EVAL CACHE HITS:   212033   (14.4%)
MOVE GEN CACHE VISITS: 213606     MOVE GEN CACHE HITS: 32865  (15.4%)
TT VISITS:            1648582     TT PROBES: 231057   TT HITS: 129817
Q SEARCH VISITS:      1110075

Evaluation:           -56
Positions Analyzed:    3144112
Avg Static Analysis Speed: ~188,747 /s
Time Taken:            16.658 s
Move:                  29
```

### Wall-clock across the 3 runs (everything else identical)

| Run | Time Taken (s) | Avg static speed (/s) |
| --- | --- | --- |
| 1 | 16.658 | 188,747 |
| 2 | 16.627 | 189,093 |
| 3 | 16.915 | 185,937 |

> Note on the per-move table columns: `index  score_A  score_B  move`. Final `Evaluation` is **-56**; best move is index **29** with first PV move **(4,8) → (2,6)**.
