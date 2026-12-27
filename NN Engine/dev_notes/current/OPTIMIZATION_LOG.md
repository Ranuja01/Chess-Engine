# Optimization log (search/cache roadmap)

Baseline (pre-everything): eval **−56**, **3,144,112** positions, ~**16.7 s**, move 29. See [BASELINE_PERF.md](BASELINE_PERF.md). Methodology: one item at a time, rebuild + 3× `main.py`, diff at equal depth (per-depth PV/score = correctness invariant; nodes/time = effect).

> **⚠️ DEPTH-LABEL CONVENTION CHANGED 2026-06-03.** `MAX_DEPTH` is now **literal** — `MAX_DEPTH=10` searches to depth 10. Older commands/notes in this file used the off-by-one convention where the cap was `+1` (the iterative loop used `depth_limit + 1 < MAX_ITERATIVE_DEPTH`), so **a historical `MAX_DEPTH=11` ≡ today's `MAX_DEPTH=10`** ("d10"), `=12`≡`=11`, etc. When re-running any banked command below, subtract one from its `MAX_DEPTH`. New commands use the literal value.

## ⚡ 2026-12-27 14:22 — SPEED BUILD OF GEN 7.15 INSTALLED (owner's yes): a transposition table entry of 16 bytes
**What (T1 of RECONSTRUCTION-LEVERS-PLAN §2, branch `tt-pack`):** the entry went from 32 to 16 bytes, four per cache line instead of two. The two bounds
nobody read are gone, the move takes 16 bits, the depth 8, and bound, valid and generation share a byte. The full 64-bit key and the full score stay, so nothing
is rounded. Same number of entries (2^22) in 64 MB instead of 128. **The search is the same, so the generation stays 7.15.**

**Evidence:**
- **Same search (#365b):** nodes, move and verdict equal on every position of WAC300, STS300, game100 and eg60 at depth 10. **From warm tables (#368):** 20 games at
  100,000 nodes a move are the same games, move for move, with the old build (twice) and the new one.
- **Time, pinned (#365b), the searches alone:** one copy **0.991** of the old build (faster in 6 of 8 rounds), three copies at once **0.943** (4 of 4). The
  whole bench reads 0.897 and 0.837, but it also clears every table before each position, which half the memory makes cheaper and a game does not do.
- No Elo match: 1% of time is worth about 1.4 Elo by our rule of thumb, far under what a match resolves.

**Install (#368, 14:11-14:23):** the binary that was timed. Bench 253 / 18,832,674; the two switches off = gen 7.14 (250 / 20,978,963); game12 and eg60 equal to production; id
unchanged; 40-game smoke at 10+0.1 clean (nps 1,443,732 vs 1,446,176). `build_uci/chess_engine_uci` == `chess_engine_uci_g715tt`, **backup `chess_engine_uci_g715`**.
Cython module rebuilt (WAC 253 / 18,832,674).
- ⚠️ **UCI `Hash`:** the default is now 64, for the same entry count as before. `Hash=128` now means twice the entries, so an old match script that sets it changes the search.
- The `bench` line ends with a new field, `search N ms`: the searches without the clearing of the tables.

## 🚀 2026-12-24 03:49 — GEN 7.15 SHIPPED (owner, 12-23: "yes install whichever does better"): losing captures get less work
**What (search, CAPTURE-REDUCTION-DESIGN; RECONSTRUCTION-LEVERS-PLAN step 3c):** four shipped-preset defaults,
`CAPT_LOSING_LMR 2, CAPT_LMR_HIST_BAR 16384, SEE_PRUNE_CAPTURE_SLOPE 700, SEE_PRUNE_CAPTURE_GUARD 1`.
- **The reduction:** a capture that loses its own exchange is searched two plies shallower first, with 4+ plies left at a
  null-window node, unless it is the first move, gives check or answers one; it is searched again at full depth when it beats alpha.
- **The skip limit:** a capture is skipped when it loses more than 0.7 pawn per ply left (it was more than a pawn at 1-3 plies
  left), so small sacrifices are searched again near the leaves and large losses are skipped deeper; past 3 plies left a
  checking capture is never skipped.
- **Why:** such captures held 12-17% of the nodes and beat alpha about once in 200. Both rules act on every move but the root's own.

`CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0` restores gen 7.14 exactly. Id "AlphaUX (v2 gen 7.15)". Bench **253 / 18,832,674**
(gen 7.14 250 / 20,978,963: −10.2% nodes, +3 WAC).

**Evidence:**
- **10+0.1 UHO (#361 leg A): 4,000 g +1185 −1016 =1799, +14.7 (95% +7.1 … +22.3)**, pentanomial [104, 458, 755, 531, 152];
  registered centre +5, band −6 … +15.
- **40+0.4 (#362): 1,001 g +270 −242 =489, 51.4%, +9.4 (95% −5.1 … +23.9), z 1.27**, pentanomial [24, 117, 192, 142, 25];
  registered centre +10, band −7 … +27. Depth 17.0 vs 16.8, nps −0.5%. It agrees with the short games; alone it proves no gain.
- **SF18 + SF1.1 at fixed nodes: pooled 72.2% vs 70.7%, +1.57 pp ± 2.84, z +1.08**; SF18 +0.60 (z +0.32), SF1.1 +2.53 (z +1.18, most
  of it from one seed).
- The reduction alone (`red`): +11.4 (+3.5 … +19.3) over 4,000 g; no outside read. The games do not separate the two forms.
- Bar: the ship rule (self-play 95% lower bound > 0, pooled outside z > −1, SF18 > −1σ, SF1.1 not negative), all met.
- **Size, honestly:** the outside +1.57 pp is ≈ +14 Elo ± 25. Not measured as a rating.
- ⚠️ **It newly misses some sacrifices** (design §9; puzzles where a sacrifice wins, equal nodes, net against gen 7.14): our own at ply 2
  **−7.5 pp (z −6.8)**, the reduction alone −4.1; the opponent's at ply 3 **−2.7 pp (z −3.0)**, the reduction alone −0.2; the opponent's at
  ply 1 no change. About 70-77% of the new misses are found at four times the nodes. By the rule written before the run, the skip
  half goes back to the owner as a candidate to leave out (`SEE_PRUNE_CAPTURE_SLOPE=0` = the reduction alone, 257 / 18,792,845). **Open.**

**Install (#362S, 03:29-04:07):**
- PGO `chess_engine_uci_g715` (7 of 7 profile files), Cython module rebuilt (WAC 253 / 18,832,674).
- Gates, all passed: default 253 / 18,832,674; the two switches off = gen 7.14 (250 / 20,978,963), + `ENABLE_SINGULAR=0` = gen 7.13
  (254 / 20,379,868), + gen 7.12's switches = gen 7.12 (253 / 21,484,635); `SCRATCH_REUSE=2`, `EVAL_MAT_CACHE=2`, `EvalArm 1`,
  `PLY1_V2=1` and the plain, probe and counter builds = default; game12 and eg60 at depth 10 = the binary that played.
- **Pinned bench ×8 on core 5:** gen 7.15 / gen 7.14 time **0.923** (faster in 8 of 8; registered 0.88 … 0.92, just missed), median nps
  1,256,329 vs 1,298,190 (**0.968**; registered 0.98 … 1.02, missed). So 10.2% fewer nodes give 7.7% less time. Rounds 1-3 were marked
  disturbed (load 4.1 → 1.6); the other five alone give 0.924. With / without the training profile 0.930 (8 of 8).
- **Smoke, 40 games at 10+0.1:** clean. Nps −4.0% (1,607,554 vs 1,674,120), depth **+0.3** (14.4 vs 14.1); both inside their bands. The
  long matches read nps level (#361 −0.2%, #362 −0.5%).
- `build_uci/chess_engine_uci` == `g715`, **backup `g714`**. Ladder: 6 of 6 cells equal to #361's.
- **Mechanism profile** (cold = the 300-position bench; warm = 100 games at 250k nodes a move; `E:\chess_data\q362s\`):

  | | cold 7.15 | cold 7.14 | warm 7.15 | warm 7.14 |
  |---|---|---|---|---|
  | cut nodes: the first move cuts | 89.7% | 90.2% | 87.5% | 87.7% |
  | … with 6+ plies left | 94.8% | 95.1% | 93.9% | 94.4% |
  | exact nodes, 6+ plies left: the first move is best | 77.6% | 74.6% | 72.8% | 73.4% |
  | moves searched at a fail-low node, 6+ plies left | 29.8 | 30.4 | 17.8 | 17.7 |
  | reduced quiets per node that ran the move loop | 1.17 | 1.17 | 1.06 | 1.07 |
  | reduced quiets that raised alpha (improving) | 0.7% | 0.8% | 1.2% | 1.3% |

  - Registered: first-move cutoff within 1 point of gen 7.14, cold and warm (−0.5 and −0.2: inside).
  - **What changed:** the losing captures and little else. At the bench the nodes under them fall from 13.1% to 3.9% of the total, and one
    reduced capture in 200 is searched again. Ordering and the late quiets read the same in games. The better first move at deep exact
    nodes in the cold table does not appear in the warm one.

## 🚀 2026-12-21 14:29 — GEN 7.14 SHIPPED (owner, 12-21 before the judges finished: "if it stays ahead like this that we can ship"): S5, the singular package
**What (search, S5-SINGULAR-ISOLATION-DESIGN §11; RECONSTRUCTION-LEVERS-PLAN step 3a):** four shipped-preset defaults,
`ENABLE_SINGULAR 1, SINGULAR_ISO 15, SINGULAR_MARGIN 12, SINGULAR_REST 3`.
- **The extension:** the stored (TT) move is searched one ply deeper when no other move reaches the stored score minus 12 a
  ply in a half-depth search that leaves it out (the exclusion search).
- **ISO 15, the exclusion search isolated:** it leaves the caller's move list and per-ply slots alone (LIST 1), runs no null
  move, IIR or ProbCut and no move-cache promotion (GATES 2), writes no history or correction (LEARN 4), and does no reverse
  futility, so "another move is as good" never rests on a static eval alone (STATIC 8). The extension had never had a fair
  test: before 08-24 it never fired, and the 08-24 "mirage" verdict ran with the shared move-list defect live and a margin
  five to eight times too tight (S5 design §1).
- **REST 3, the two node savers:** a test that does not extend is still used. When another move also reaches beta the node
  returns at once (multi-cut, from ply 3 down); when the stored score is at or above beta the stored move is searched two
  plies shallower (negative extension, `SINGULAR_NEG_EXT 2`). Pairing the extension with savers came from the owner's 12-19 question ("do you think those extra
  nodes are possibly if its not calibrated to reduce elsewhere at a correct rate with these extensions?").
- The merge also brings two branches in with their switches at gen 7.13's behaviour: `node-savers` (the S5 code) and
  `ply1-port` (ply 1 as a form of `sv2::negamax`, `PLY1_V2`, off; #359's time check found it costs nothing, 0.999).

Set before the start-up reads, so `ENABLE_SINGULAR=0` restores gen 7.13 exactly. Id "AlphaUX (v2 gen 7.14)". Bench
**250 / 20,978,963** (gen 7.13 254 / 20,379,868: +2.9% nodes, −4 WAC at d10; the extension spends depth where the score is
singular, so a fixed-depth bench is not like for like). Singular counters at the bench: eligible 268,112 · test passes 28,084 ·
extensions 13,516.

**Evidence (pk0 = gen 7.13 + the four knobs; both arms on one plain build of the node-savers branch; ctl = gen 7.13):**
- **P, 10+0.1 UHO (#358): 4,000 g +1252 −982 =1766, +23.5 (95% +15.6 … +31.4)**, pentanomial [108, 426, 743, 534, 189];
  registered centre +6, band −8 … +20 (above it). Depth 13.6 vs 13.4; nps −6% (1,356,117 vs 1,441,835).
- **C, 40+0.4 (#359): 1,000 g +295 −236 =469, 52.9%, +20.5 (95% +5.2 … +35.9), z 2.62**, pentanomial [24, 115, 178, 144, 39];
  registered centre +6, band −10 … +22. Depth 16.8 vs 16.5, nps −7%. The gain holds with 4× the time (C ≈ 87% of P).
- **SF18 + SF1.1 at fixed nodes** (ours 250k; SF18 1,100; SF1.1 320k; 250 g per seed and arm; 0 warnings, no leg dropped):
  **pooled 69.6% vs 67.3%, +2.30 pp ± 2.85, z +1.58** (6 seeds); SF18 75.8% vs 73.2% (+2.60 pp, z +1.35; seeds −2.8 / +5.8 /
  +4.8); SF1.1 63.5% vs 61.5% (+2.00 pp, z +0.94; seeds +0.4 / +5.4 / +0.2).
- Equal-work ladder (#358, pk0 − gen 7.13 at 25k / 100k / 249k nodes): WAC +1 +1 −8 (sum −6), STS −11 +77 +16 (sum +82);
  both inside the ladder's resolution.
- Bar: the ship rule (self-play 95% lower bound > 0, pooled outside z > −1, SF18 > −1σ, SF1.1 not negative), all met.
- **Size, honestly:** the outside +2.30 pp is ≈ +18 Elo ± 23 (≈ 8 Elo per pp near 69%), about 80% of the self-play gain (gens
  7.12 and 7.13 kept about half). Not measured as a rating.

**Install (#360, 14:29-14:53):**
- PGO `chess_engine_uci_g714` (profile `/mnt/e/chess_data/pgo_g714`, 7 of 7 files, both passes under one name), plain `g714s`,
  probe `op14`, Cython module rebuilt.
- Gates, all passed: default 250 / 20,978,963 with the match build's singular counters; `ENABLE_SINGULAR=0` = gen 7.13
  (254 / 20,379,868), + gen 7.12's switches = gen 7.12 (253 / 21,484,635); `SCRATCH_REUSE=2`, `EVAL_MAT_CACHE=2`, `EvalArm 1` and
  the plain build = default; `PLY1_V2=1` changes nothing with singular off or on; game12 and eg60 at depth 10 = the match build + the
  four knobs, and with singular off = gen 7.13; the probe build agrees; Cython WAC 250 / 20,978,963; id "AlphaUX (v2 gen 7.14)".
- **Pinned bench ×8 on core 5:** gen 7.14 / gen 7.13 time **1.020** (slower in 8 of 8; registered 1.02 … 1.07), nps **1.006**
  (registered 0.95 … 1.00): the 2.9% more nodes cost 2.0% more time. With / without the training profile 0.916 (8 of 8).
- **Smoke, 40 games at 10+0.1:** clean (0 warnings, stalls, forfeits). Nps **−6.3%** (1,622,766 vs 1,732,214; registered −9 … −2%),
  depth **+0.2** (14.4 vs 14.2), time a move 0.220 vs 0.229 s.
- `build_uci/chess_engine_uci` == `g714`, **backup `g713m`**. Details: BASELINE_PERF "CURRENT ENGINE".
- **a3 on gen 7.14** (`SV2_HIST_ALLNODE_GATE=3`): 253 / 21,325,444, **+1.7% nodes and time 1.020** of gen 7.14, where on gen 7.13 it
  saved 2.8% nodes and took 0.964. Registered 0.95 … 1.00: **missed**. The two interact: at the bench, the node saving a3 brought
  does not survive the singular package. Its games still run (the bar is ≤ 1.03), and they decide.
- **Mechanism profile** (probe build `op14`, gen 7.14 against `ENABLE_SINGULAR=0`; cold = the 300-position bench; warm = 100
  games at 250k nodes a move, 182.9M vs 189.4M nodes; `E:\chess_data\q360\`):

  | | cold 7.14 | cold 7.13 | warm 7.14 | warm 7.13 |
  |---|---|---|---|---|
  | cut nodes: the first move cuts | 90.2% | 90.7% | **87.9%** | **89.3%** |
  | … with 6+ plies left | 95.1% | 95.3% | 94.7% | 96.0% |
  | moves searched at a fail-low node, 3-5 plies left | 10.09 | 10.41 | 8.33 | 8.66 |
  | reduced moves per node that ran the move loop | 1.17 | 1.22 | **1.07** | **1.20** |
  | reduced moves that raised alpha (improving) | 0.8% | 0.6% | **1.3%** | **0.7%** |
  | statScore P2.5 / P50 / P97.5 (warm, weighted) | | | −10240 / −1702 / 12980 | −10240 / −1704 / 12976 |

  - Registered: first-move cutoff within ±1.5 points, cold and warm (−0.5 and −1.4: inside); the warm − cold gap moves under 1
    point (0.9: inside).
  - **What changed:** the first move cuts a little less often, most at the deepest nodes (the extension and the negative
    extension change what the stored move is searched to); fail-low nodes with 3-5 plies left search fewer moves; the
    reduction runs about 11% less often per node in games, and the moves it does reduce raise alpha about twice as often.
    History's spread is unchanged. **Why the reduction runs less is not measured**; one candidate is that multi-cut ends
    nodes before their late moves.
  - **Not comparable between the arms:** the move classes. The probe looks the stored move up only with singular on, so gen
    7.13 shows "tt" 0.0% and its other classes (and the quiet-rank shares) include the stored move. Place shares compare.
- **Ladders:** gen 7.14 equals #358's package in every cell (as registered). a3 − gen 7.14 at 25k / 100k / 249k: WAC +0 +0 +6
  (sum +6; registered −6 … +6), STS −23 −25 −47 (sum −95; resolves only to ±150). a3 → games (15:11).

**Next:** #360 plays history credit at the interior's end of node (`SV2_HIST_ALLNODE_GATE=3`, a3) on top of gen 7.14 over
4,000 games at 10+0.1 (it was to run on gen 7.13 as #359's leg A, stopped before its first chunk), then its judges if z > −1.

**a3 PARKED (12-22 07:12, #360): it beats us and not others.** Production stays gen 7.14.
- Self-play, 10+0.1 UHO: 4,001 g +1157 −1029 =1815, 51.6%, **+11.2 (95% +3.3 … +19.2), z 2.77**; registered centre +3, band
  −8 … +14 (inside). Speed and depth level with gen 7.14.
- Judges, 1,500 games an arm: **pooled −2.30 pp ± 2.91, z −1.55**. SF18 73.9% vs 75.6% (−1.73 ± 3.86, z −0.88); SF1.1 61.1% vs
  64.0% (−2.87 ± 4.26, z −1.32). The bar is pooled z > −1 and SF1.1 not negative: **both missed**. SF18 alone is inside its bar.
- The outside loss is not resolved either (its 95% range reaches +0.6 pp), and a true null misses this bar about one time in
  six. More seeds were not registered, and adding them until it passes would bend the rule, so it is parked, not refuted.
- **Trigger:** the next change to the history scale or to what the late-move reduction reads (S3's bundle, step 3b's history
  half), or the final search tuning pass; then with fresh seeds for both judges.

## ⚡ 2026-12-20 09:08 — GEN 7.13 REBUILT WITH ITS TRAINING PROFILE (owner, 12-19: "yes install it once 357 finishes"): same play, time 0.925
**What was wrong:** a profile-guided build takes two passes, and the second finds the first's profile by the output name. Every ship
since #141 (11-03) gave its passes two different names, so the second found nothing and built without a profile, silently.
`build_uci.sh` now fails when no profile is found; both passes need the same `OUT`, and the result is then copied to the gen's name.

**Evidence** (pinned bench x8, four builds in turn, 12-19): the matched build takes **0.925** of production's time (faster in 7 of 8)
and 0.919 of today's two-name way (8 of 8). The two-name way equals production (1.001) and so does a plain build (1.004), which
is the proof that the profile was never read. Same play in 32 of 32 runs.

**Installed** as `chess_engine_uci` (== `chess_engine_uci_g713m`), backup `g713pgo`. Bench unchanged, 254 / 20,379,868; every gate and the
smoke match's nps (+12.5% over 40 games) are in BASELINE_PERF. **Elo: not tested.** By rule of thumb 7.5% less time is worth about 10.

**What it means for older results:**
- **Matches between two arms stand**: both sides were built the same way.
- **Batch 7's 11-03 read (below) probably compared a new build without a profile to an old one with it**, so its +6.4% bench and +8.8%
  real-play nps would understate the batch. Its two explanations (the gain being smaller because PGO had already helped the old
  paths; the knobs-off arm being slow because the profile was trained with them on) are doubtful for the same reason. Not re-measured.
- **Ratings against outside opponents at fixed time** since 11-03 were played without the profile. Node-limited judges are unaffected.

## 🚀 2026-12-16 22:57 — GEN 7.13 SHIPPED (owner, after the judges: "yes go ahead and ship it, and push if clean"): S3 H1, history hygiene with the statScore re-fitted
**What (search, a FORM ship; S3-HISTORY-PROGRAM §7-§10):** three shipped-preset defaults.
- **`HIST_H1 7`**, one bit per part, judged as one bundle (owner 12-12): bit 1, every history write is a gravity update and
  a node credits its quiet moves only when it raised its bound; bit 2, the cutoff bonus is a capped linear function of
  depth; bit 4, the butterfly and capture tables age once per search (×729 / 1024).
- **`STATSCORE_OFFSET 2952`, `STATSCORE_DIVISOR 4779`** (were 422 / 683): the reduction's statScore re-centred and re-scaled
  to the new spread by #348's rule (DIV = (P97.5 − P2.5) / 2 / 1.5, OFF = P50 + 422 × DIV / 683). Part of the bundle by
  rule ("revert together or never").
- Why it likely works (a hypothesis, not measured yet): gen 7.12's tables sat near zero (the bonus was ~0.7% of the table's
  range; 75% of quiets in the zero bucket), so ordering and the reduction read little from history. h1 spreads them to about
  ±7,000. The mechanism profile (#353, cold and warm) is the check.

Set before the start-up reads (HIST_H1 is read after the preset; STATSCORE_OFFSET and, new with this ship, STATSCORE_DIVISOR
are read again after it), so `HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683` restores gen 7.12 exactly. Id "AlphaUX
(v2 gen 7.13)". Bench **254 / 20,379,868 / EBF 3.677** (gen 7.12 253 / 21,484,635 / 3.687: −5.1% nodes, +1 WAC at d10).

**Evidence (#349; h1 and ctl on the plain build `chess_engine_uci_h1`, h1 by knobs; ctl = gen 7.12):**
- **H, 10+0.1 UHO: 2,000 g +717 −473 =810, 56.1%, +42.6 (95% +31.3 … +54.0)**, pentanomial [54, 170, 370, 290, 116];
  registered centre +4, band −6 … +14 (far above: the cold-table screen #348 under-predicted). Depth 13.3 vs 12.6 at equal
  nodes per move (311,685 vs 311,317), nps 1,393,936 vs 1,360,245 (+2.5%).
- **C, 40+0.4: 1,000 g +321 −219 =460, 55.1%, +35.6 (95% +19.7 … +51.5)**, pentanomial [30, 91, 170, 165, 44]. Depth 16.2
  vs 15.2 (+1.0 ply), nps +2.9%. The gain holds with 4× the time (C ≈ 84% of H; gen 7.12 held about two thirds).
- **SF18 + SF1.1 at fixed nodes** (ours 250k; SF18 1,100; SF1.1 320k; 250 g per seed and arm): **pooled 68.5% vs 65.6%,
  +2.84 pp ± 3.21, z +1.73** (5 seeds); SF18 72.2% vs 69.4% (+2.80 pp, z +1.35; seeds +1.8 / +4.2 / +2.4); SF1.1 62.9% vs
  60.0% (+2.90 pp, z +1.10; seeds +1.4 / +4.4). SF1.1 seed 349412's h1 leg hung on game 175 (ours White; no crash recorded,
  most likely SF1.1 as on 11-22, not proved) and is not counted. 0 warnings.
- M (the same queue): move frequency off (`MOVE_FREQ_PCT=0`) +7.8 (95% −3.7 … +19.3), unresolved: it stays.
- Bar: the ship rule (self-play 95% lower bound > 0, pooled outside z > −1, SF18 > −1σ, SF1.1 not negative), all met.
- **Size, honestly:** the outside +2.84 pp is ≈ +22 Elo ± 25 (≈ 7.9 Elo per pp near 67%), about half the self-play gain
  (gen 7.12 kept about half too). Gen 7.13 ≈ 2835-2845 CCRL 40/15 by estimate, not measured.

**Install (#352, 22:36-22:57):**
- PGO `chess_engine_uci_g713pgo` (profile `/mnt/e/chess_data/pgo_g713`), built from the current sources (`CONT_FORM` present,
  off).
- Gates: default 254 / 20,379,868 == `chess_engine_uci_h1` + the three == `SCRATCH_REUSE=2` == `EVAL_MAT_CACHE=2` == explicit
  `EvalArm 1`; the three switches off == g712pgo 253 / 21,484,635; overrides live and each == the h1 binary with the matching
  knobs: `HIST_H1=0` 254 / 21,606,397, `STATSCORE_DIVISOR=683` 252 / 19,396,065, `STATSCORE_OFFSET=422` 258 / 20,385,516;
  v1 250 / 35,310,778; game12 d10 default **10/12, 1,345,605** == h1 + the three, switches off == g712pgo (9/12, 1,592,767);
  `[toggles]` shows the three values.
- `build_uci/chess_engine_uci` == `g713pgo`, **backup `g712pgo`**.
- Cython rebuilt (pre-7.13 .so → `/mnt/e/chess_data/so_backup_g713/`): shipped 254 / 20,379,868 / 3.677 (== the UCI binary),
  switches off 253 / 21,484,635 / 3.687, v1 250 / 35,310,778 / 3.784. Mirror test at the shipped preset 0 / 800.
- **Pinned bench ×11 on core 5:** g713 / g712 time **0.955** (faster in 11 of 11), nps 0.994 (BASELINE_PERF).

**Next:** #351 screens and plays H2 (continuation history in the reference form) on gen 7.13; #353 then reads gen 7.13's
mechanism profile (cold and warm) and either H2's 40+0.4 and judges (if an arm gains) or h1's per-part check.

## 🚀 2026-12-12 18:52 — GEN 7.12 SHIPPED (owner, after the judges: "give me the ship info as well when we have it"): S4 "coie", reverse futility by improving with correction history
**What (search, a FORM ship):** eight shipped-preset defaults, three switches.
- **ie** (`SV2_NODE_EVAL_ALL 1`, `RFP_IMPROVING_PCT 100`): the static eval is computed at every node out of check, so
  "improving" (better for the side to move than two plies ago) is defined everywhere; an improving node's reverse futility
  cuts one margin step earlier. Alone: +8.3 (95% −3.1 … +19.8, #332).
- **co** (`CORR2 1`, `CORR2_QS 0`, `CORR2_WP 350`, `CORR2_WN 400`, `CORR2_LEARN 7`, `CORR2_CUT_PCT 40`): correction history
  (pawn, white non-pawn, black non-pawn tables) nudges the node-entry eval before reverse futility, not the qsearch stand-pat.
  It learns from quiet cutoffs, every fail-low and the pruned-move bound, a cutoff's lesson weighing 40%. #339: a third
  fewer wrong reverse-futility cuts at equal cuts, a fifth more wrong stand-pat cuts (hence `CORR2_QS 0`). On top of ie that
  equal-cuts gain did not replicate (#342), so what the stack's gain comes from is not settled (leave-one-out next).

Set before the start-up reads, so `RFP_IMPROVING_PCT=0,SV2_NODE_EVAL_ALL=0,CORR2=0` restores gen 7.11 exactly. Id "AlphaUX
(v2 gen 7.12)". Bench **253 / 21,484,635 / EBF 3.687** (gen 7.11 252 / 23,695,629 / 3.708: −9.3% nodes, +1 WAC at d10).

**Evidence (#341, both arms on the plain build `corrl`; ctl = gen 7.11's settings, coie = the eight knobs):**
- **A, 10+0.1 UHO: 2,001 g +664 −538 =799, 53.1%, +22.1 (95% +10.7 … +33.5)**, registered −2 … +26, centre +11 (inside,
  near its top). Depth 12.8 vs 12.5, nps 1.53 M vs 1.51 M.
- **C, 40+0.4: 1,001 g +289 −249 =463, 52.0%, +13.9 (95% −1.7 … +29.6)**, read against A's registration (inside). Depth
  15.4 vs 15.0. The gain holds with time at about two thirds of A's size.
- **SF18 + SF1.1 at equal nodes** (ours 250k; 3 + 3 seeds × 250 g per arm): **pooled 63.0% vs 61.4%, +1.60 pp ± 3.04, z
  +1.03**; SF18 69.8% vs 70.2% (−0.40 pp, z −0.19; seeds −0.2 / +1.0 / −2.0); SF1.1 56.2% vs 52.6% (**+3.60 pp, z +1.61**;
  seeds −0.4 / +7.6 / +3.6). 0 warnings over 3,000 games; SF1.1 seed 3's coie leg ran at concurrency 1 under a hold.
- Screen #340 (pinned ×7): coie time 0.921 vs ctl (7 of 7), WAC +7 / +6 / +1 at 25k / 100k / 249k.
- Bar: the ship rule (self-play 95% lower bound > 0, pooled outside z > −1, SF18 > −1σ, SF1.1 not negative), all met.
- **Size, honestly:** A +22 and C +14 overlap; the outside judges' +1.6 pp is ≈ +11 Elo ± 22 (≈ 7.2 Elo per pp). The general
  gain is probably in the +10 … +20 range. SF1.1 gained the most and SF18 nothing measurable.

**Install (#344, 18:31-18:52):**
- PGO `chess_engine_uci_g712pgo` (profile `/mnt/e/chess_data/pgo_g712`), built from the current sources (`LMR_NOTIMP_RED`
  present, off).
- Gates: default 253 / 21,484,635 == `corrl` + the eight == `SCRATCH_REUSE=2` == `EVAL_MAT_CACHE=2` == explicit `EvalArm 1`;
  the three switches off == g711pgo 252 / 23,695,629; overrides live and each == `corrl` with the matching knobs:
  `CORR2=0` 251 / 22,371,149 (= ie), `RFP_IMPROVING_PCT=0` 255 / 23,763,176, `CORR2_LEARN=0` 253 / 22,321,816; v1 250 /
  35,310,775; game12 d10 default **9/12, 1,592,767** == `corrl` + the eight, switches off == g711pgo (8/12, 1,873,127);
  `[toggles]` shows the eight values.
- `build_uci/chess_engine_uci` == `g712pgo`, **backup `g711pgo`**.
- Cython rebuilt (pre-7.12 .so → `/mnt/e/chess_data/so_backup_g712/`): shipped 253 / 21,484,635 / 3.687 (== the UCI binary),
  switches off 252 / 23,695,629 / 3.708, v1 250 / 35,310,778 / 3.784. Mirror test at the shipped preset 0 / 800.
- **Pinned bench ×11 on core 5:** g712 / g711 time **0.928** (faster in 11 of 11), nps 0.977 (BASELINE_PERF).

**Next:** the coie-vs-ie leave-one-out (`CORR2=0` on gen 7.12, games); the block 2 tune continues on its own gen 7.11
copy, and its verification runs on gen 7.12. #345 (`LMR_NOTIMP_RED` on gen 7.12, 19:05) **parked** it: time 1.005, +2.25%
nodes, WAC ±0 (S4 audit 12-12).
**12-15, the leave-one-out (#347 leg L, `CORR2=0` vs gen 7.12, 10+0.1, 2,000 g): +540 −616 =844, 48.1%, −13.2 (95% −24.8 …
−1.6)**, registered centre −8, band −24 … +8 (inside). Both parts of the stack hold: ie +8.3 (#332, vs gen 7.11) plus the
correction's ≈ +13 ≈ #341's +22. Block 2 (#326) agreed on no lever, so gen 7.12 stays as shipped (SEARCH-TUNING-PLAN §5e).

## 🚀 2026-12-09 01:08 — GEN 7.11 SHIPPED (owner: "yes, ship it as gen 7.11"): the depth-graded reduction + the first search block tune
**What (search, a CONSTANTS + FORM ship):** five shipped-preset defaults.
- `LMR_FRAC 2` (S5 Stack D Stage 2, "S2d"): a reduced move also loses at least the depth-graded amount (the log product in
  1/1024 ply), with `LMR_RED_CAP` guarding only the horizon. Alone it read neutral (#312: +9.0 at 10+0.1, +10.1 at 40+0.4).
- The four levers both block 1B SPSA runs agreed on (#315, two cold runs × 1,000 points on top of S2d, the rule in
  `selfplay/spsa_agree.py`: same sign, each |z| ≥ 1, pooled |z| ≥ 2.5, both moved that way, rounded value ≠ start):
  `STATSCORE_OFFSET` 0 → **422** (pooled z +6.40: a quiet with no history record reduces more), `LMP_BASE` 1 → **2** (+5.90:
  late-move pruning starts one move later), `HISTORY_BONUS_SCALE` 100 → **109** (+4.03), `RFP_MARGIN` 600 → **570** (−3.21).
  Dropped: `LMR_RED_CAP` (2.42 / 2.31 rounds back to 2), `FUTILITY_MARGIN_SCALE` (run 2 z −0.34), the other six.
  ⚠️ spsa_agree read each run's FINAL theta, where the plan (§2) said the mean of the last 15% (e.g. `STATSCORE_OFFSET` 406,
  not 422; gap ≪ one c_k); left as is for #316, fix before the next block.

Set before the start-up reads; `STATSCORE_OFFSET` and `LMP_BASE` (first read before the preset) are read again after it, so
`LMR_FRAC=0,RFP_MARGIN=600,LMP_BASE=1,STATSCORE_OFFSET=0,HISTORY_BONUS_SCALE=100` restores gen 7.10 exactly. Id "AlphaUX
(v2 gen 7.11)". Bench **252 / 23,695,629** (S2d 250 / 24,923,117, −4.9% nodes; gen 7.10 254 / 29,326,268, −19.2%).

**Evidence (#316, all arms on `s11pgo`; ctl = gen 7.10's search):**
- **A, 10+0.1 UHO, tuned vs ctl: 2,000 g +689 −497 =814, 54.8%, +33.5 (95% +21.9 … +45.1)**, registered +5 … +30, centre
  +15 (above). Depth 12.4 vs 11.8, nps 1.46 M vs 1.39 M.
- **C, 40+0.4, tuned vs ctl: 1,000 g +323 −229 =448, 54.7%, +32.8 (95% +17.2 … +48.4)**, registered 0 … +25, centre +8
  (above). The gain holds with time (form B had faded +35.9 → +2.8). Depth 14.9 vs 14.1.
- B, 10+0.1, tuned vs S2d: 2,000 g +614 −554 =832, +10.4 (95% −0.8 … +21.6), registered 0 … +20, centre +7 (in range).
- Equal-work ladder, tuned − S2d at 25k / 100k / 249k nodes: WAC −2 / +4 / 0, STS +2 / −7 / +45. The §5b prediction
  (nodes per depth ±5%, WAC +2 … +6 at 25k-100k, STS flat to +40) partly met and not falsified: the tuned point did not slide
  along the curve.
- **SF18 + SF1.1 at equal nodes** (ours 250k; 3 + 3 seeds × 250 g per arm): **pooled +0.07 pp ± 3.09, z +0.04**; SF18 68.5% vs
  69.9% (−1.40 pp, z −0.67); SF1.1 51.3% vs 49.8% (+1.53 pp, z +0.68).
- Bar: the ship rule (self-play 95% lower bound > 0, pooled outside z > −1, SF18 > −1σ, SF1.1 not negative), all met.
- **Size, honestly:** the outside judges read 0 ± ~22 Elo (≈ 7.2 Elo per pp at 60%); they rule out harm but cannot see +33.
  S2d (+9) + B (+10.4) ≈ +19 < A's +33.5 (≈ 1.4σ apart). The general gain is probably below the self-play +33.

**Install (#317, 00:47-01:08):**
- PGO `chess_engine_uci_g711pgo` (profile `/mnt/e/chess_data/pgo_g711`), built from the current sources (the combo4 knobs
  present, off).
- Gates: default 252 / 23,695,629 == `s11pgo` + the five == `SCRATCH_REUSE=2` == `EVAL_MAT_CACHE=2` == explicit `EvalArm 1`;
  the five at their old values == g710pgo 254 / 29,326,268; the re-reads are live through Knobs (`STATSCORE_OFFSET=0` alone
  249 / 25,703,601 and `LMP_BASE=1` alone 250 / 23,063,517, each == `s11pgo` + the other four); v1 250 / 35,310,775; game12
  d10 default == `s11pgo` + the five (8/12 1,873,127), knobs off == g710pgo (9/12 2,255,909); `[toggles]` shows the values.
- `build_uci/chess_engine_uci` == `g711pgo`, **backup `g710pgo`**.
- Cython rebuilt (pre-7.11 .so → `/mnt/e/chess_data/so_backup_g711/`): shipped 252 / 23,695,629 / 3.708 (== the UCI
  binary; the Cython module now has `LMR_FRAC` too), the five at old values 254 / 29,326,268 / 3.735, v1 250 / 35,310,778 /
  3.784. Mirror test at the shipped preset 0 / 800.
- **Pinned bench ×11 on core 5:** g711 / g710 time **0.792** (faster in 11 of 11), nps 1.021 (BASELINE_PERF).

**Next:** #318, combo4 (`CHECK_EXT_FORM=4,SV2_SINGLE_REPLY_EXT=1,SV2_NULL_THREAT=1`, a node adder) on gen 7.11, registered
A −15 … +20, centre +3; then the next block tune from these values.

## 🚀 2026-11-30 14:06 — GEN 7.10 SHIPPED (owner: "ship it on the hygiene bar if the judges pass"): a lone minor against pawns is a draw
**What (eval, a hygiene ship):** two shipped-preset defaults in v2's winnability scaling (`win_scale_adjust`, eval_v2.cpp).
- `POT_V2_WIN_LONEMINOR -64`: when the side ahead has no pawns, no rook or queen and at most one minor, its winnability factor
  is 0, the rule SF11 / SF15.1 / Ethereal apply as a replacement (built 10-09, never shipped).
- `POT_V2_CAP_LAST 1`: the material-class caps act after the confidence cells and the race feed, so the shipped
  `POT_V2_WIN_ONEMINOR` 16 cell no longer raises a cap again. Before, the class read f = 43 / 64, and the cap alone would
  have left 16 / 64; the code's own comment says the caps replace.

Both are set before the start-up reads, so `POT_V2_CAP_LAST=0,POT_V2_WIN_LONEMINOR=0` restores gen 7.9 exactly. The
`[toggles]` dump prints both. Id "AlphaUX (v2 gen 7.10)".

**Why:** UI game 57 (11-29, gen 7.9 BLITZ vs the chess.com Magnus bot). AlphaUX played 90.Nxd8 (SF18: Kg2 +3.90 → 0.00) into
K+N vs K+P, a tablebase draw it read as +1.88 at every depth. Register row "Lone minor against pawns"
(EVAL-V2-PARKED-REGISTER).

**Evidence (#309, the arm on `g79lmpgo` vs gen 7.9; every registered prediction held):**
- Tablebase check (11-29): 4,100 positions over 16 classes; the lone-minor side wins 1 (a mate in 7, still found under the
  cap), long wins 0.
- Static: game 57's K+N vs K+P from 97.Ng3+ reads +1.50 … +1.92 → **0.00**. Mirror test: 0 violations on the N=800 corpus
  and on the class's 4,099 tablebase positions.
- Search, game 57 (fresh hash): **90.Kg2 at 3.5 / 10 / 30 s (+0.93)** where gen 7.9 plays Nxd8; 66 / 70 / 77 unchanged (as
  registered).
- Lone-minor starts (434, both colours, 10+0.1): **868 g +9.6 (95% +3.2 … +16.0)**, registered −5 … +30, centre +10.
- Self-play 10+0.1 UHO: **2,000 g +614 −586 =800, +4.9 (95% −5.8 … +15.6), z +0.90**, registered −8 … +6, centre 0.
  Not harmful, not +2σ.
- **SF18 + SF1.1 at equal nodes**, 6 seed pairs × 250 g: **−0.30 pp ± 3.08, z −0.19**. SF18 68.1% vs 68.3% (−0.20 pp,
  z −0.10); SF1.1 49.7% vs 50.1% (−0.40 pp, z −0.18). The crash guard caught 1 SF1.1 crash.
- Bar: the hygiene bar (memory `hygiene-fixes-ship-on-not-harmful`): self-play z > −1 and pooled outside z > −1, both met.

**Install (#310):**
- PGO `chess_engine_uci_g710pgo` (profile `/mnt/e/chess_data/pgo_g710`).
- Gates: default 254 / 29,326,268 == `g79lmpgo` + the knobs == `SCRATCH_REUSE=2` == `EVAL_MAT_CACHE=2` == explicit
  `EvalArm 1`; knobs off == g79pgo 254 / 29,326,311; v1 250 / 35,310,775; game12 d10 9/12 2,255,909 in all three; live at
  default: game 57 move 90 → Kg2, the final K+N vs K+P at d12 → 0.
- `build_uci/chess_engine_uci` == `g710pgo`, **backup `g79pgo`**.
- Cython rebuilt (pre-7.10 .so → `/mnt/e/chess_data/so_backup_g710/`): shipped 254 / 29,326,268 / 3.735, knobs off
  254 / 29,326,311 / 3.735, v1 250 / 35,310,778 / 3.784. Mirror test at the shipped preset 0 / 800 and 0 / 4,099.
- **Pinned bench ×11 on core 5:** g710 / g79 time 1.019 (g710 faster in 3 of 11), nps 0.981, at 43 fewer nodes. Real-play
  nps +1.2% (#309 self-play). Read as unchanged within PGO layout noise (BASELINE_PERF).

**Still open:** 90.Kg2 reads +0.93 where SF18 reads +3.90. The flat minor-ending read (game 57's defect (b)) stays with the
eval arc. Owner 11-30: if more UI games turn on a minor-ending misread, open a focused investigation earlier (register row
"Minor-ending over-confidence").

**Next:** #311, the Stack D ±1 re-search on form B (`SV2_RESEARCH_ADJ=3`) vs gen 7.10, registered −20 … +15, centre −3
(SEARCH-DEFECT-REGISTER item 47).

## 🚀 2026-11-29 11:30 — GEN 7.9 SHIPPED (owner: "nice! We can keep going"): S5 Stack D form B, the reduction carries the guard
**What (search, a FORM ship):** two shipped-preset defaults.
- `LMR_RED_CAP 2`: no reduced scout loses more than 2 plies. Today's table is saturated (most reduced scouts started at
  remaining depth ≤ 1).
- `VERIFY_MARGIN 0`: a reduced move that fails low is trusted; the near-miss re-search (16,000 = 16 pawns, which re-searched
  ~82% of reduced scouts 2 plies short and carried ~40% of nodes) is off. The protection moves into the reduction itself, the
  way SF11 / 15 / 18 / 19 and Reckless protect (memory `near-miss-rule-is-a-guard-keep-the-protection-cut-the-cost`).

Both are read again at start-up, so `LMR_RED_CAP=0,VERIFY_MARGIN=16000` restores gen 7.8 exactly. The `[toggles]` dump prints
both. Id "AlphaUX (v2 gen 7.9)". The root's own near-miss rule (`ROOT_LMR_VERIFY_MARGIN`) is a separate knob, unchanged.

**Evidence (#305, B vs gen 7.8 on s9pgo, fresh seeds 3051+; harness null #302 −3.8):**
- Self-play 10+0.1 UHO: **2,000 g +719 −513 =768, 55.1%, +35.9 (95% +24.3 … +47.6), z +6.05**, pentanomial
  [60, 191, 351, 279, 119], 0 forfeits. Chunks (300 g): 58.2 / 51.7 / 54.7 / 57.2 / 54.2 / 54.7 / 55.8 (200 g): all above 50%.
- Per move: nodes 337,973 vs 379,299 (−10.9%), nps 1,488k vs 1,665k (−10.6%), depth 11.9 vs 11.7, time 0.227 vs 0.228 s.
- **SF18 + SF1.1 at equal nodes** (ours 250k; SF18 1,100, SF1.1 320,000), 6 seed pairs × 250 g: **+4.73 pp ± 3.12, z +2.97**.
  SF18 70.5% vs 65.8% (+4.73 pp, z +2.24); SF1.1 49.2% vs 44.5% (+4.73 pp, z +2.10). The crash guard caught 1 SF1.1 crash.
- Fixed depth: WAC d10 254 vs 249 at −18.7% nodes; game12 9/12 at −4.3%. Of the near-miss rule's rescue set (11 WAC + 3
  game12 positions solved only with it, s10), B keeps 9 + 2.
- Registered: self-play −15 … +20, centre +3 — **MISSED HIGH** (the lower bound +24.3 clears the registered top); per move
  nodes −8 … −20%, nps −12 … +2%, depth 0 … +0.3 all held; outside pooled z > −1 (centre +0.5) held far above.
- The other Stack D forms: D1 (`LMR_PRODUCT_DIV=1024,VERIFY_MARGIN=0`, #303) +2.6, NEUTRAL, a finalist. Why B beats D1 by
  ~33 is not measured; only games on the separate parts (the cap alone, the rule off alone) can say.
- 11-30, C1 (`LMR_PRODUCT_DIV=1024` with the near-miss rule) vs gen 7.9 (#308): 2,000 g **−27.3 (95% −39.5 … −15.2)**, +6.7%
  nodes and −0.7 ply per move ⇒ not shipped, a registered finalist (SEARCH-DEFECT-REGISTER item 46).

**Install (#307):**
- PGO `chess_engine_uci_g79pgo` (profile `/mnt/e/chess_data/pgo_g79`).
- Gates: default 254 / 29,326,311 == s9pgo + B == `SCRATCH_REUSE=2` == `EVAL_MAT_CACHE=2` == explicit `EvalArm 1`; B off ==
  gen 7.8 249 / 36,084,605; v1 250 / 35,310,775; game12 d10 9/12 2,255,909 == s9 + B, B off == g78pgo 9/12 2,358,041;
  `[toggles]` shows both values.
- `build_uci/chess_engine_uci` == `g79pgo`, **backup `g78pgo`**.
- Cython rebuilt (pre-7.9 .so → `/mnt/e/chess_data/so_backup_g79/`): shipped 254 / 29,326,311 / **3.735**, B off
  249 / 36,084,605 / 3.795, v1 250 / 35,310,778 / 3.784.
- **Pinned bench ×11 on core 5:** g79 / g78 time **0.906** (faster in 11 of 11), nps 0.897 (bench nodes −18.7%). Real-play
  nps −10.6% at −10.9% nodes per move: the removed re-searches were cheap shallow nodes.

**Watch items:**
- ✅ 11-29 13:25, the quiet-threat regression set on B (`diagnostics/_quiet_threat_set.py`, d12 / 14 / 16):
  - Cells passed: B **2/12**, gen 7.8 4/12. B's corners: the cap alone (`LMR_RED_CAP=2,VERIFY_MARGIN=16000`) 3/12, the
    rule off alone (`LMR_RED_CAP=0,VERIFY_MARGIN=0`) 5/12.
  - UNRESOLVABLE. Only 2 of the 4 positions ever pass (qt1117_a / _b fail in every arm), the cells flip with depth, and no
    part of B is consistently at fault.
  - Of note: B plays the 11-17 queen trap (qt1117_w24, 24.Qh7) at d14 and d16; gen 7.8 avoids it at d16.
  - The set needs more positions before it can judge a pruning change.
  - Registered "B ≥ gen 7.8": MISSED (−2 cells).
- ✅ 11-29 13:22, STS300 at equal nodes (249,014, Cython; REFERENCE-BENCH-LADDER 11-29):
  - Gen 7.9 **2106** (70.2%), against gen 7.5's 2111 (11-16) ⇒ SF11 2374 −268, SF1.1 1991 +115.
  - Gen 7.8 (B off; Cython gate 249 / 36,084,605) 1989, so B reads +117. That is near the instrument's floor (~150 on
    balanced STS). The yardstick is flat since gen 7.5 while self-play gained ~+77.
  - Registered predictions: 2100-2170 held; "B +0 … +25 over gen 7.8" MISSED (+117).
- LAZY-EVAL W1 (`dev_notes/current/LAZY-EVAL.md` §7): a pruning change, so its SF18 equal-node leg (default vs `LAZY_V2=0`,
  fresh seeds, template `selfplay/_queue_192.sh`) is due on gen 7.9.
- ROOT_SEARCH_MODEL §5: every root row was measured on the older interior; reread the triggers before the next root stage.
- PARKED items paired with Stack D re-test on its winner: S2-19 (`HYG2_FIX=4`), S3-20 (`UNDERPROMO_QUIET`).
- Next in Stack D: C1 (`LMR_PRODUCT_DIV=1024` with the rule) vs gen 7.9 (#308, registered −60 … −5), then the ±1
  re-search (`SV2_RESEARCH_ADJ`, s10) on the winner, then Stage 2.

## 🚀 2026-11-26 13:23 — GEN 7.8 SHIPPED (owner: "if its looking clean then sure. We can always keep an eye on it as well of course"): the phase H hygiene bundle + the TM iteration cap
**What (search, hygiene):** nine correctness fixes as shipped-preset defaults, each restoring a statable invariant with one
right form and no constant (JUDGING-SEARCH-IDEAS §4; owner 11-20: hygiene ships on "not harmful").
- `SV2_FUT_BOUND 1` (S2-3): futility's fail-soft bound is the futility value.
- `ROOT_M0_CUT 1` (S2-6): the root loop cuts after move 0 by its own rule.
- `DECAY_FIX 3` (S2-5): middlegame roots take an explicit history decay interval (`DECAY_MG` 150,000).
- `QPREC_FIX 3` (S2-2): an in-check horizon takes qsearch.
- `HYG_FIX 31`: the sweep-3 set (S2-8, S2-11, S2-16, S2-17, S2-32).
- `PS_SCOUT_FIX 1`, `PS_TT_PROBE_FIX 1`, `PS_TT_FLAG_FIX 1` (S2-4 + S2-10): the pre-search scouts at its own bound and
  stores honest flags.
- `PV_FIX 3` (S2-7 + S2-18): stale PV rows are cleared.

**What (time manager, S2-33b):** `TM_ITER_CAP 300`, `TM_ITER_FLOOR 100`. An iteration in which nothing has put the best move in
doubt stops at 3× the scaled optimum (clock games only). Its own evidence (#295): short leg −4.3 (z −0.76), 60+0.6 leg z +2.02,
12% of would-fires changed the move. The owner put it into this build with the bundle (11-25).

Every one is read again at start-up, so all eleven at 0 restore gen 7.7 exactly. The `[toggles]` dump now prints all eleven.
Id "AlphaUX (v2 gen 7.8)".

**Evidence (#298, the confirmation bundle vs gen 7.7, both arms with the TM cap, s8pgo, fresh seeds):**
- Self-play 10+0.1 UHO: **2,000 g +613 −608 =779, 50.1%, +0.9 (95% −10.9 … +12.7), z +0.15**, pentanomial
  [93, 221, 369, 222, 95], 0 forfeits.
- Per move: depth 11.8 vs 11.7, nodes 379,801 vs 378,323, nps 1,686k vs 1,676k.
- **SF18 + SF1.1 at equal nodes** (ours 250k; SF18 1,100, SF1.1 320,000), 6 seed pairs × 250 g: **+1.60 pp ± 3.15, z +1.00**.
  SF18 −0.67 pp (z −0.31), SF1.1 +3.87 pp (z +1.69).
- Registered: self-play −4 … +14 (centre +6), inside but below centre; outside "> −1", inside.
- The members' own point reads sum to ≈ +26 and do not add. **A correctness ship, not an Elo ship.**
- Per item: #280, #283, #290, #292, #293, #294, #297 (register items 12-30).

**Install (#299):**
- PGO `chess_engine_uci_g78pgo` (profile `/mnt/e/chess_data/pgo_g78`).
- Gates:
  - Default 249 / 36,084,605 == s8pgo + bundle + TM cap == `SCRATCH_REUSE=2` == `EVAL_MAT_CACHE=2` == explicit `EvalArm 1`.
  - All eleven at 0 == gen 7.7 254 / 35,922,538.
  - v1 250 / 35,310,777. game12 d10 9/12 2,358,041 == s8 + bundle; all off == g77pgo 7/12 2,412,001.
  - `[toggles]` shows the eleven values.
- `build_uci/chess_engine_uci` == `g78pgo`, **backup `g77pgo`**.
- Cython rebuilt (pre-7.8 .so → `/mnt/e/chess_data/so_backup_g78/`): shipped 249 / 36,084,605 / **3.795**, all off
  254 / 35,922,538 / 3.670, v1 250 / 35,310,778 / 3.784.
  - The EBF rise is the metric's exit-depth artifact, not pruning (BASELINE_PERF).
- **Pinned bench ×11 on core 5:** g78 / g77 time 1.013 (faster in 2 of 11), nps 0.992. Real-play nps +0.6% (#298). Speed is
  unchanged within the noise of a PGO rebuild.

**Watch items (owner: "keep an eye on it"):**
- The next queues run on gen 7.8, so its SF18 and SF1.1 legs are the monitor.
- The TM cap's fires appear on the TMCNT line (`Debug true`, `FIX_COUNT_LOG=1`).
- The SF1.1 crash guard is in use (register item 31). One stall after a caught crash is unexplained, and its real-SIGSEGV
  check is next.

## 🚀 2026-11-19 11:07 — GEN 7.7 SHIPPED (owner: "i reckon we can ship and continue on"): the qsearch stand-pat seed `ENABLE_QSTANDPAT_SEED` + `SORT_KEYED 1`
**What (search, C8):** `Config::ENABLE_QSTANDPAT_SEED = true` in the shipped preset, after the gen 7.6 line, and read again after
the preset. qsearch seeds its best score with the stand-pat eval (SF's `bestValue = staticEval`), and a futility-pruned capture
contributes its optimistic bound. Before it, a node whose captures were all delta-pruned returned the mated sentinel while not
in check, handing its parent a mate-sized fail-high (#273 `q_phantom`: 9.74% of qsearch visits on the WAC bench, 5.46% on
game12 d10); the much rarer second case (a return below its own stand-pat, `q_short` 0.046% on game12, #276) went with it.
**What (speed, result-identical):** `Config::SORT_KEYED = 1`, the move-ordering sort on unique 64-bit keys (#265/#266; #271's
15-round bench on a busy box read 0.999 and did not install; #275's quiet 21 rounds read 0.989).
**Also:** `uci_main.cpp` `ensure_init` keeps the shipped preset under an explicit `setoption name EvalArm value 1` (it gave the
bare v2 skeleton: 238 / 66,189,654 on g76pgo). No game path sends it (python-chess and fastchess skip default options).
Bench **254 / 35,922,538 / EBF 3.670** (gen 7.6 246 / 35,138,434 / 3.698: +8 solved, +2.2% nodes), id "AlphaUX (v2 gen 7.7)";
`ENABLE_QSTANDPAT_SEED=0` restores gen 7.6 exactly.
**Evidence (#274, registered ship rule, vs gen 7.6, fresh seeds):** self-play 10+0.1, 1,000 pairs: **2,000 g +685 −559 =756, 53.1%,
+21.9 (95% +10.4 … +33.5)**, pentanomial [70, 206, 353, 270, 101], 0 forfeits; per move 0.227 vs 0.229 s, depth 11.6 vs 11.7,
nps 1,581k vs 1,574k. **SF18 at equal nodes** (ours 250k, SF18 1,100) 6 seeds × 250: ctl 61.8%, seed 65.3%, **+3.50 pp ± 3.03,
z +2.26**. **Mediocre** 10+0.1, 2 seeds × 150: ctl 92.8%, seed 92.3%, **−0.50 pp ± 3.63, z −0.27** (the seeds split −3.7 / +2.7);
the registered "≥ 0" missed on the point, a null at a 92% score where 1 pp ≈ 24 Elo. The owner shipped and **retired Mediocre as
the third judge for Stockfish 1.1** (node-limited, calibrated by the #279 ladder). Prediction −10 … +25: inside. **W1** (lazy eval's
monitor, LAZY-EVAL.md §7): SF18 ctl − LAZY_V2=0 −0.47 pp (z −0.30) → lazy eval stays.
**Install (#278):** PGO `chess_engine_uci_g77pgo` (profile `/mnt/e/chess_data/pgo_g77`); gates: default == the seed knob on g76pgo
== `SORT_KEYED=0` == `SCRATCH_REUSE=2` (every sorted list checked against std::stable_sort) == `EVAL_MAT_CACHE=2` == explicit
`EvalArm 1` (254 / 35,922,538); seed off 246 / 35,138,434; + `SV2_VERIFY_PROMOTE=0` 252 / 35,235,460; v1 250 / 35,310,778; game12
d10 7/12 2,412,001 == g76 + seed (seed off 8/12 2,272,158). `build_uci/chess_engine_uci` == `g77pgo`, **backup `g76pgo`**. Cython
rebuilt (pre-7.7 .so → `/mnt/e/chess_data/so_backup_g77/`): shipped 254 / 35,922,538 / **3.670**, seed off 246 / 35,138,434 / 3.698,
v1 250 / 35,310,778 / 3.784.
**Pinned bench ×11 on core 5, g77 / g76 alternating (#278, ledger; the box noisier than #275's night run):** medians g77 26,898
ms / 1,335,477 nps · g76 26,352 / 1,333,423. Within-round **g77 / g76 time 0.992 (7 of 11 faster), nps 1.030**: the same time on
2.2% more bench nodes.
**Parked the same day (#275, vs gen 7.6):** C5 `SV2_MALUS_SEARCHED_ONLY=1` (plies 2 and below) self-play −3.0 (−14.5 … +8.6) over
2,000 g, neutral (trigger: S2-31 fixed); C6 `ASP_KEEP_FAILHIGH=1` used 0.85 per 1,000 moves, below the 1-per-1,000 bar (trigger:
aspiration or the TM cut reshaped). **Trigger fired:** the gen 6.6 mate-score bundle was to be re-tested on top of C8.

## 🚀 2026-11-17 18:23 — GEN 7.6 SHIPPED (owner: "Ship after C4"): a shallower verify that crosses a bound is settled at full depth, `SV2_VERIFY_PROMOTE=1`
**What:** `Config::SV2_VERIFY_PROMOTE = 1` in the shipped preset, after the gen 7.5 lines. In search v2, a near-miss re-search
that ran shallower than full depth and moved the result to the other side of the node's bound (a fail low that now beats alpha,
or a cut the shallower search no longer supports) is searched once more at full depth with the node's window, so the shallower
result never decides the move alone. The third item of the "a shallower search never overrules a deeper one" audit (after D7,
gen 7.4). Bench **246 / 35,138,434 / EBF 3.698** (gen 7.5 252 / 35,235,460 / 3.701), id "AlphaUX (v2 gen 7.6)";
`SV2_VERIFY_PROMOTE=0` restores gen 7.5 exactly.
**Evidence (#257, registered ship rule, vs gen 7.5):** self-play 10+0.1, 1,000 pairs: **2,001 g +684 −581 =736, 52.6%, +18.1 (95%
+6.3 … +30.0)**, pentanomial [87, 192, 353, 266, 102], 9 forfeits (all inside the load-slowed windows); per move 0.226 vs 0.229 s,
depth 11.3 both, nps 1,343k vs 1,340k. Other load slowed two windows (nps ~0.6-0.9M, ~1 ply shallower);
the side check registered before the result, every pair started in those windows dropped: **1,391 g +20.0 (+6.0 … +34.1)**
(slowed pairs alone 608 g +13.7). **SF18 at equal nodes** 6 seeds × 250: ctl 62.9%, prom 64.3%, **+1.40 pp ± 3.05, z +0.90**.
**Mediocre** 2 seeds × 150: ctl 90.7%, prom 91.8%, **+1.17 pp ± 3.85, z +0.59**. Prediction −5 to +10 (A1 already re-searches
every reduced move that beats the bound): it came in above. On gen 7.4 (#248 + #251) it was +13.6 (+0.5 … +26.7) over 2,001 g,
so the gain replicates across two bases. STS1500 on gen 7.4: +212.
**Install (#263):** PGO `chess_engine_uci_g76pgo` (profile `/mnt/e/chess_data/pgo_g76`); gates: default == the knob on g76pgo ==
on g75pgo == on c4pgo == `EVAL_MAT_CACHE=2` verify (246 / 35,138,434); `SV2_VERIFY_PROMOTE=0` 252 / 35,235,460; v1 250 /
35,310,778; game12 d10 verify == default (8/12, 2,272,158). `build_uci/chess_engine_uci` == `g76pgo`, **backup `g75pgo`**.
Cython rebuilt (pre-7.6 .so → `/mnt/e/chess_data/so_backup_g76/`): shipped 246 / 35,138,434 / **3.698**, PROMOTE off 252 /
35,235,460 / 3.701, v1 250 / 35,310,778 / 3.784. C4 on gen 7.6 (recorded for a later re-test): `SV2_HIST_ALLNODE_GATE=1` 251 /
35,394,481, `=2` 246 / 35,138,412.
**Pinned bench ×9 on core 5, g76 / g75 alternating (#263, ledger):** medians g76 26,806 ms / 1,310,805 nps · g75 27,073 /
1,301,493. Within-round **g76 / g75 time 0.995 (6 of 9 faster), nps 1.002**: speed unchanged, on 0.3% fewer bench nodes.
**Parked the same day:** C4 (`SV2_HIST_ALLNODE_GATE`), both arms neutral vs gen 7.5 over 2,000 g each (#262): gate +6.9 (−4.7 …
+18.7), bound +4.9 (−6.7 … +16.4); re-test at C7.

## 🚀 2026-11-16 13:57 — GEN 7.5 SHIPPED (owner: "as long as the mediocre numbers make sense"; "Ship both now"): the two halves of the search made symmetric (C2c) + the eval speed preset
**What (search, C2c):** `Config::FIX_RESEARCH = 1`, `FIX_MIN_SCOUT = 1`, `FIX_MIN_RD1 = 1` in the shipped preset, after the eval
speed pair. The search keeps a maximizer and a minimizer frame, and three spots were lopsided between them (H-C2,
`dev_notes/active/SEARCH-V2-PLAN-2026-11-10.md` §0b): **A1** a reduced move that beats the node's bound is re-searched at full
depth on both sides (it was only partly verified); **A2** the minimizer scouts at its own bound, as the maximizer does; **A3**
the minimizer-only full-window search at remaining depth 1 is dropped. Bench **252 / 35,235,460 / EBF 3.701**, id "AlphaUX (v2
gen 7.5)"; `FIX_RESEARCH=0,FIX_MIN_SCOUT=0,FIX_MIN_RD1=0` restores gen 7.4 exactly (250 / 37,320,382 / 3.743).
**What (speed, result-identical):** `Config::EVAL_MAT_CACHE = 1` + `Config::EVAL_FAST = 31` (in the sources since 11-15, owner yes
11-15): the piece-count part of the eval cached per exact material, the king-pawn distance from rings, direct C3 calls, the attack
build per piece type, PX skipping a side with no passer, the placement detector skipping counts the C1 values never read. Same
score for every position; `EVAL_MAT_CACHE=0,EVAL_FAST=0` restores the old paths. Never installed on its own: #255's pinned bench
was disturbed by outside load (6 of 36 runs 25-40% slow, on every arm; default / g74 median 0.972, faster in 5 of 9, below the
registered 7 of 9), so it shipped inside gen 7.5 on the owner's word. Evidence: #252 quiet bench −4.7% (9 of 9), cachegrind
−9.574% instructions (#255 A), #257's ledger bench below.
**Evidence for C2c (#252, registered ship rule, vs gen 7.4):** self-play 10+0.1, 1,000 pairs: **2,000 g +911 −478 =611, 60.8%,
+76.4 (95% +64.4 … +88.6)**, pentanomial [47, 129, 348, 296, 180], 0 forfeits, 0 stalls; per move 0.232 vs 0.239 s, depth 11.5
vs 11.8, nodes 350k vs 382k, nps 1,513k vs 1,597k. **SF18 at equal nodes** (ours 250k, SF18 1,100), 6 seeds × 250: ctl 55.2%,
C2c 64.8%, **+9.63 pp ± 3.11, z +6.07** (every seed up: 57.8→68.6, 51.4→67.0, 57.0→64.2, 54.8→59.8, 60.4→64.2, 49.8→65.2).
**Mediocre 0.5** at 10+0.1, 2 seeds × 150: ctl 84.33 / 82.00 = 83.2%, C2c 90.33 / 90.00 = 90.2%, **+7.00 pp ± 4.83, z +2.84**.
Registered prediction was 0 to +20; the artifacts checked and absent: knobs echoed, C2c spends less time per move, 0 forfeits,
resign adjudication on each engine's own score. Sibling C2a (`FIX_RESEARCH` alone): +41.4 (+28.8 … +54.1), SF18 +2.77 pp (z
+1.71), Mediocre +4.50 pp (z +1.79); not shipped (C2c contains it and leads every read; head-to-head skipped, owner).
STS1500 (#249) C2c +210 (z +0.52), WAC 252 at −5.6% nodes; C2a +589 at +27% WAC nodes.
**Install (#257):** PGO `chess_engine_uci_g75pgo` (profile `/mnt/e/chess_data/pgo_g75`); gates: default == C2c knobs on g75pgo
== C2c knobs on g74epgo == `EVAL_MAT_CACHE=2` verify (252 / 35,235,460); three off 250 / 37,320,382; v1 250 / 35,310,775; game12
d10 verify == default (8/12, 2,445,722). `build_uci/chess_engine_uci` == `g75pgo`, **backup `g74pgo`** (gen 7.4 as it played;
`g74epgo` = gen 7.4 + speed). Cython rebuilt (old .so → `/mnt/e/chess_data/so_backup_g75/`): shipped 252 / 35,235,460 / **3.701**,
three off 250 / 37,320,382 / 3.743, v1 250 / 35,310,778 / 3.784.
**Pinned bench ×9 on core 5, three arms rotating (#257, ledger):** medians g75 26,467 ms / 1,331,254 nps · g74e 25,770 /
1,448,187 · g74 27,498 / 1,357,173. Within-round: **speed alone g74e / g74 time 0.957 (8 of 9), nps 1.045**; **gen 7.5 / gen 7.4
time 0.981 (9 of 9), nps 0.962**; g75 / g74e time 1.014, nps 0.931 (C2c's nodes cost ~7% more each, as in games, on 5.6% fewer
of them). Rounds 1 and 9 were slow for all arms (outside load); the ratios are within-round.
**Next:** PROMOTE (`SV2_VERIFY_PROMOTE=1`) re-tested on gen 7.5 (#257 step 4) → shipped as gen 7.6 (entry above).

## 🚀 2026-11-15 11:26 — GEN 7.4 SHIPPED (owner: "it seems D7 can ship yes"): a shallower search no longer overrules a deeper one, `SV2_VERIFY_DEEPER=1`
**What:** `Config::SV2_VERIFY_DEEPER = 1` in the gen 7 block of the shipped preset. In search v2's `score_move`, a near-miss
(VERIFY) re-search at `depth_limit - VERIFY_RESEARCH_REDUCTION` is skipped when it would be shallower than the move's first
search: the rule tested `do_lmr`, not "was reduced", so moves already searched at full depth (or reduced by one ply) were
searched again two plies shallower and the shallower score replaced the deeper one (21-27% of the root side's VERIFYs; S5 audit
D7, `dev_notes/active/S5-PRUNING-AUDIT-2026-11-13.md` §3). Search v2 only: `SEARCH_ARM=0` keeps the old rule. Bench **250 /
37,320,382 / EBF 3.743**, id "AlphaUX (v2 gen 7.4)"; `SV2_VERIFY_DEEPER=0` restores gen 7.3 exactly (249 / 37,279,382).
**Evidence (registered ship rule):** self-play vs gen 7.3 at 10+0.1, three parts pooled as separate PGNs (#238 1,235 g, #241
766 g on a fresh seed): **2,001 g +879 −662 =460, +38.4 (95% +25.3 … +51.6)**, 0 forfeits, 0 stalls; per move 0.241 vs 0.242 s,
depth 11.5 both, nodes 353k vs 368k, nps 1,466k vs 1,518k (the skipped nodes were cheap, so nps falls at level time). SF18 at
equal nodes, 6 seeds × 250 per arm: 54.7% vs 54.5%, +0.20 pp, **z +0.12** (> −1). Mediocre, 2 seeds × 150 per arm: 84.7% vs
83.3%, **z +0.50** (≥ 0). d7 footprint regret (#240): changed-move win% 49.6 / 49.1 vs neutral 50.4 / 49.6 (no resolvable move
signal at d7: the gain lives where the benches cannot see, tables carried move to move). STS: sts300 −148 did NOT replicate on
STS1500 (#245, d10: S0 9,925, D7 9,945, neutral arm 9,927; the sts300 null spread for search changes is about ±150).
**Siblings (not shipped):** `SV2_VERIFY_DEEPER=2` (also skip the exact-repeat re-search) vs D7, 2,000 g: +0.2 (95% −13.2 …
+13.5), STS1500 −141 vs D7 ⇒ parked. D7 + `SV2_VERIFY_PROMOTE=1`: STS1500 10,157 (+212 vs D7) ⇒ next games.
**Install (#246):** PGO `chess_engine_uci_g74pgo` (profile `/mnt/e/chess_data/pgo_g74`), every gate equal (gen 7.3 / 7.2 / 7.1 / 6.7
knobs, `SEARCH_ARM=0`, v1 35,310,778); `build_uci/chess_engine_uci` == `g74pgo`, backup `g73spgo`; smoke 2 g, 0 warnings; Cython
rebuilt (old .so → `/mnt/e/chess_data/so_backup_g74/`): shipped 250 / 37,320,382 / 3.743, `SV2_VERIFY_DEEPER=0` 249 / 37,279,382 /
3.758, v1 250 / 35,310,778. Pinned bench vs `g73spgo` pending a quiet box.

## 🚀 2026-11-14 12:18 — SEARCH V2'S INTERIOR IS THE DEFAULT (SW5; owner: "if the play shows its positive we can ship and continue"): `SEARCH_ARM=1`
**What:** `Config::SEARCH_ARM = 1` in the gen 7 block of the shipped preset: plies 1 and below run `sv2::negamax<RootSide>`
(search_v2.cpp), one function for both sides in place of the `maximizer` / `minimizer` pair, keeping the max/min score frame
(S1 of `dev_notes/active/SEARCH-V2-PLAN-2026-11-10.md`). The root (`alpha_beta`, pre-search, razor) is unchanged. A one-for-one
port: node-for-node identical on the six identity sets, so the bench and the id stay (249 / 37,279,382 / 3.758, "AlphaUX (v2 gen
7.3)"). `SEARCH_ARM=0` restores the previous interior.
**Evidence:** #207b −1.87% instructions, −2.86% time to depth 13; #225 build identity games vs `g73fpgo` 0 / 120 diverged; pinned
bench ×6 level (28,084 vs 28,110 ms); **#225 + #236 (power outage at 1,695 g, then 306 g on seed 2251), 2,000 g 10+0.1 vs
`g73fpgo`: +15.8 (95% +3.0 … +28.7)**, 0 forfeits, 0 disconnects, time per move 0.241 vs 0.242 s, nps 1,554k vs 1,518k (+2.4%).
Registered rule (not harmful = above −2σ) met; registered prediction was 0 to +5, so part of the +15.8 is luck.
**Install (#237):** `build_uci/chess_engine_uci` == `chess_engine_uci_g73spgo` (profile `/mnt/e/chess_data/pgo_g73s`); backup
`g73fpgo`; Cython rebuilt (old .so → `/mnt/e/chess_data/so_backup_g73s/`), shipped / `SEARCH_ARM=0` / v1 fingerprints as above.

## 🚀 2026-11-13 11:50 — GEN 7.3 SPEED BUILD INSTALLED (owner: "It seems like pure speed so i think we can ship it"): `MOVEGEN_FAST=1`
**What:** `MOVEGEN_FAST = 1` in the gen 7 block of the shipped preset. The move generator's piece-type passes go through
`processMaskPairsFast` (move_gen.h): each of our pieces' attack sets computed once per list instead of once per pass, legality
by the pin test per piece instead of `is_safe` per move, moves written straight into the list; positions in check keep the
previous path. The list and its order are unchanged, so the engine plays the same moves: a result-identical build keeps the gen
(id "AlphaUX (v2 gen 7.3)", bench unchanged). `MOVEGEN_FAST=0` restores the previous path. The first speed item of the search v2
arc to reach production (shared code, both search arms).

**Evidence:**

| test | result |
|---|---|
| verify build `-DMOVEGEN_FAST_VERIFY` (#212): every fast pass also run the old way | **0 mismatches in 117 M passes** over 8 sets; every node count equal; `_sv2_identity.sh` SAME on 6 sets |
| instructions (cachegrind, equal nodes) | −6.47% (#215, 12 game positions d10); the installed binary, default vs `MOVEGEN_FAST=0`: **−5.22%** (#223, d8; proves the new default is live) |
| time to depth 13, PGO, 119 positions, 5 alternated reps (#219) | **−3.52%** (sd 1.79, 5 of 5 faster), nps 1,489 → 1,544 k; prediction −2 to −5% HIT |
| pinned UCI bench × 6, alternating with gen 7.3's first build `g73pgo` (#222 A) | **29,450 vs 30,081 ms mean (−2.10%), nps 1,266,235 vs 1,239,678 (+2.1%)**, 4 of 6 pairs faster; registered "candidate faster" HIT |
| fingerprints (#222 A, #223) | default **249 / 37,279,382** and `MOVEGEN_FAST=0` the same · `SEE_PER_MOVE=0` 247 / 39,861,964 = gen 7.2 · `+ MOPUP_V2=0` 247 / 39,852,210 = gen 7.1 · `V2_SHIP_GEN=6` 251 / 36,859,850 = gen 6.7 · v1 250 / 35,310,778 |
| build identity games (#224, `_fix_firecount.py` g73pgo vs production, 30k nodes, 40 starts per set, one process per side) | **diverged 0 / 120** (eg 0 / 40, kp 0 / 40, uho 0 / 40), results changed 0, crashes 0 |
| Cython module nps (#224, `depth_nps_bench` 60 midgame FENs, LIGHTNING, pinned × 3) | median 1,117,639 / 1,106,576 / 1,093,963 nps, median depth 14 / 14 / 13 (a record; the previous module was not run in the same session) |

Expected gain in play about +2 to +3 Elo, from speed alone: below what games resolve, kept on timing (owner 11-12: "Any pure
speed gain is welcome").

**Queue #223** (`chess_engine_uci_g73fpgo`, PGO, profile `/mnt/e/chess_data/pgo_g73f`, built in #222 A): installed 11:50; Cython
module rebuilt, **249 / 37,279,382 / 3.758** with `[toggles] MOVEGEN_FAST=1` under `V2_PRESET=shipped` (gen 7.3's first module
printed 0) and the same nodes at `MOVEGEN_FAST=0`; v1 250 / 35,310,778 / 3.784. Backups: `chess_engine_uci_g73pgo` (gen 7.3's
first build); its Cython module in `/mnt/e/chess_data/so_backup_g73/`.

## 🚀 2026-11-12 15:43 — GEN 7.3 SHIPPED (owner: "so we can properly ship"): the per-move exchange value, `SEE_PER_MOVE=3`
**What:** gen 7.2 plus `SEE_PER_MOVE = 3` in the gen 7 block of the shipped preset: a capture's exchange value is the move's own
(`see_move`: this piece takes first, then both sides recapture with their least valuable attacker) instead of the square's
(`see`: our least valuable attacker takes first), in capture ordering (bit 1) and the qsearch losing-capture filter (bit 2).
The square's value described another capture on 15-17% of the scorer's exchange-branch captures (search v2 S3 step 0, MOVEGEN
-AUDIT C3), e.g. a queen taking a once-defended pawn that a pawn of ours also attacks read +1 instead of −7. `SEE_PER_MOVE=0`
restores gen 7.2 exactly. The first item of the search v2 arc to reach production (shared code; the games ran on search v2's
port, which searches the same trees as production's search).

**Evidence (all registered before the games):**

| test | result | bar |
|---|---|---|
| self-play 10+0.1, 2,800 g (#209 2,000 + #210 800, pooled as separate files) | **+12.7 (95% +1.2 … +24.2)**, z ≈ 2.2; batches +7.3 / +26.1 agree (p 0.14) | ≥ +2σ ✅ |
| SF18 at equal nodes (ours 250k, SF18 1,100), 6 fresh seeds × 250 g per arm (#211) | **+2.60 pp ± 3.26 (95%), z +1.56** (55.2% vs 52.6%) | > −1σ ✅ |
| Mediocre 10+0.1, 2 seeds × 150 g per arm (#211) | **+2.33 pp, z +0.88** (86.3% vs 84.0%) | not negative ✅ |
| real-play nps (the 2,800 g) | 1,638k vs 1,627k (+0.7%), depth 11.6 vs 11.5, 0 forfeits | |
| WAC d10 | 249 / 37,279,382 (−6.5% nodes) vs 247 / 39,861,964; pinned same binary × 4: −7.1% time, +0.7% nps (#213) | |
| STS300 d10 / WAC mirrored d10 | 164 vs 166, −7.5% nodes / 246 vs 243, nodes level (#213) | |

Expected gain in play +5 to +15 (only self-play resolves on its own; all three instruments agree in sign).

**Queue #217** (`chess_engine_uci_g73pgo`, PGO; installed 15:43): default **249 / 37,279,382** (Cython the same, EBF **3.758**) ·
`SEE_PER_MOVE=0` 247 / 39,861,964 = gen 7.2 ✅ · `SEE_PER_MOVE=0,MOPUP_V2=0` 247 / 39,852,210 = gen 7.1 ✅ · `V2_SHIP_GEN=6` 251 /
36,859,850 = gen 6.7 ✅ · v1 250 / 35,310,778 ✅ · id "AlphaUX (v2 gen 7.3)". Pinned bench × 6 vs gen 7.2 (16:20-16:26): **27,559 vs 29,504 ms mean
(−6.6%), nps 1,352,817 vs 1,351,505 (level)**. No eval term changed, so no mirror test. Owner's UI games the same day (gen 7.3's
behaviour via the knob): a knight-odds win over SF18 at 60+0.6 each (SF18 grades every one of our moves as keeping 100%), and an
equal-time loss to Stockfish 1.1 from a won ending (SF18: 52...Bc4?? 100 → 50, 67...Nc3?? 50 → 0, both letting White's passed
e-pawn run; `E:\chess_data\owner_games\`, `diagnostics/_grade_game.py`). Backups: `chess_engine_uci_g72pgo`; gen 7.2's Cython module in
`/mnt/e/chess_data/so_backup_g72/`.

## 🚀 2026-11-11 12:27 — GEN 7.2 SHIPPED (owner: "sure"): MOPUP_V2 100 + no resignation in a bare-king defence
**What:** gen 7.1 plus two changes.
- `MOPUP_V2 = 100` in the gen 7 block of the shipped preset. `MOPUP_V2=0` restores gen 7.1 exactly.
- The search's resign check, and the UI's UCI wrapper (`ChessUI/chess_engine.py`, local submodule edit), never resign with a
  lone king against no pawns. The owner asked for this after the bare-king value turned out to pass −15000 near the K+B+N
  mating corner: "a small addition to not resign in bare endgames probably would help with no otherwise costs".

**Evidence:** #198 above (narrow item, judged where it fires) and #197 (the technique is knowledge, not depth).

**Queue #199** (`chess_engine_uci_g72pgo`, PGO; installed 12:27):

| check | result |
|---|---|
| default | **247 / 39,861,964 / 3.762** (Cython the same) |
| `MOPUP_V2=0` | 247 / 39,852,210 = gen 7.1 ✅ |
| `LAZY_V2=0,MOPUP_V2=0` | 246 / 36,509,830 = gen 7 ✅ |
| `V2_SHIP_GEN=6` | 251 / 36,859,850 = gen 6.7 ✅ |
| v1 | 250 / 35,310,778 ✅ |
| mirror test, N=4000 | 0 violations ✅ |
| pinned bench × 6 vs gen 7.1 | −0.6% time, +0.6% nps (noise) |
| smoke, 60 g at 10+0.1 vs gen 7.1 | 31.5 / 60, 0 forfeits, 0 stalls; real-play nps 1,463,095 vs 1,447,840, depth 11.2 both |

Backups: `chess_engine_uci_g71pgo`; gen 7.1's Cython module in `/mnt/e/chess_data/pgo_g72/`. BASELINE_PERF row added.

## 🔬 2026-11-11 11:22 — SEARCH OR KNOWLEDGE? (queue #197): bare-king technique is eval knowledge, not depth
**Why it ran:** the owner asked on 11-11 whether the giants mate with bishop + knight through "deep search" or through "eval
knowledge". It reused the #195 probe on its 60 KBNK + KBBK positions, with SF18 defending at 200k nodes.

Source survey first: hand-written KXK / KBNK handlers exist only in Stockfish's classical line (SF 1.1, SF11, SF15.1). There are
none in SF16-18, Reckless, Ethereal or Weiss, which rely on Syzygy, plus NNUE for the first three.

| arm (attacker) | what it has | KBBK | KBNK (moves / DTM) |
|---|---|---|---|
| SF11 @ 10k nodes | hand-written handler, almost no search | 30 | **29** (28 / 24) |
| SF 1.1 @ 1M | hand-written handler | 30 | **30** (25 / 25) |
| SF18 @ 100k | NNUE, no handler, no tablebases | 30 | **29** (31 / 25) |
| SF18 @ 1M | NNUE, no handler, no tablebases | 30 | **30** (25 / 25) |
| v2 gen 7.1 @ 10M | no knowledge, search only | 29 | **1** (28 fifty-move draws) |

- Registered: SF11 / SF 1.1 / SF18 100k ≥ 25, SF18 1M ≥ 28, v2 10M ≤ 6, v2 KBBK ≥ 28 → **all six inside**.
- **Reading:** it is **knowledge**. SF11 mates with 10k nodes, while v2 with 1,000× the nodes mates 1 / 30. SF18 has no rule, but
  its net has learned the technique: it mates at 100k nodes, 100× fewer than v2's failing budget. Depth alone does not find a
  mate 25+ moves away when the eval gives no gradient toward the right corner.
- That makes the cheap rule the right fix for an HCE. #198 above shows `MOPUP_V2=100` reaching the reference engines' level
  (30 / 30 at 1M, 27 / 30 at 100k). An NNUE would learn it from data, and tablebases would make it exact (owner: "whenever").

## ✅ 2026-11-11 11:10 — MOPUP_V2 BUILT AND GATED (queue #198): ship candidate, owner's call
**Why:** the owner decided on 11-11, after #195: "adding a tablebase can be done whenever. For now lets have a cheap technique
rule. As long as it adds negligible time in general."

**What it is:** `eval_v2.cpp` `mopup_value_mp`, a material-configuration replacement beside tier2b with the same contract. It
fires only when the position is pawnless, one side has a bare king, and the other side has mating material (a queen, a rook,
bishop + knight, or bishops on both colours). The value is material + the kings close together + the lone king pushed to the
edge; for K+B+N vs K the push is to a corner of the bishop's colour. Shapes and ratios are SF15.1's (`endgame.cpp`), and the
knob `MOPUP_V2` is a percent of its scale. Default 0 is byte-identical. Committed fb125f2.

**Run:** test copies only (`build_uci/chess_engine_uci_mopup`, Cython module `/mnt/e/chess_data/so_mopup`). It was queued for
the night, stopped by the Windows-update reboot at 03:29 before it started, and re-run at 10:44.

| check | registered | result |
|---|---|---|
| default fingerprint | 247 / 39,852,210 | **247 / 39,852,210** ✅ |
| `MOPUP_V2=100` bench nodes | < 0.5% change | 247 / 39,861,964 (+0.02%) ✅ |
| KBNK mates at 1M / 100k | ≥ 28 / ≥ 25 of 30 | **30 / 27** (were 1 / 1); moves 27 / 28 vs DTM 25 / 24 ✅ |
| KBBK mates at 100k | ≥ 29 | **30** (was 15); at 1M 30 ✅ |
| KQK, KRK | 30 / 30 at both | 30 / 30 at both; KQK at 100k 6 moves vs DTM 5 (was 15) ✅ |
| mirror test, 120 bare-king positions + N=800 | 0 violations | 0 and 0 ✅ |
| bench time, rule on vs off (4 alternating reps, pinned) | ±1% | +1.9% mean, +1.3% median ❓ (one rep +5.1%; the off arm alone spans 3.2%) |

- The 3 KBNK misses at 100k were fifty-move draws.
- **The timing leg could not resolve ±1%**, so the cost was re-measured with the instruction-count yardstick: cachegrind, 9
  game positions (6 midgame, 3 endgame) to depth 10, the same binary, one process per setting.

  | | `MOPUP_V2=0` | `MOPUP_V2=100` | change |
  |---|---|---|---|
  | instructions | 1,101,924,384 | 1,101,933,826 | **+0.0009%** |
  | L1 data misses | 60,341,568 | 60,341,566 | 0 |
  | best moves | — | — | all 9 identical |

  The trees are identical, so the difference is the rule's own cost: one pawn test per evaluation. It is negligible, and the
  bench gap was noise.
- **Verdict:** every gate passes ⇒ `MOPUP_V2=100` is a **ship candidate**. It is a narrow item, judged where it fires; games
  cannot see it, because self-play adjudicates long before a bare king. Shipping is the owner's call. It needs a PGO
  production rebuild with the knob in the shipped preset, a new fingerprint (expected 247 / 39,861,964) and a BASELINE_PERF
  row. Tablebases stay "whenever" (owner).

## ☠️ 2026-11-10 22:51 — BARE-KING CONVERSION PROBE (queue #195): v2 cannot mate with bishop + knight (1 / 30; SF11 29-30 / 30)
**Why it ran:** the owner said on 11-10 that "certain mate types (like bishop and knight) are unknown by our eval". The tool is
`diagnostics/_mopup_conversion.py`. It plays 120 tablebase-won positions, 30 per class, with White to move. Our arm attacks;
Stockfish 18 defends at 200k nodes. Both sides are node-limited.

**Result** (mates out of 30, then mean moves to mate / mean DTM):

| arm | KQK | KRK | KBBK | KBNK |
|---|---|---|---|---|
| v2 at 1M nodes | 30 · 7 / 5 | 30 · 12 / 10 | 27 · 24 / 11 | **1 · 7 / 7** |
| v2 at 100k nodes | 29 · 15 / 5 | 30 · 14 / 10 | **15** · 20 / 10 | **1** |
| v1 at 1M (generic mate drive) | 30 · 6 / 5 | 30 · 11 / 10 | 24 · 22 / 11 | 1 |
| SF11 at 1M | 30 · 5 / 5 | 30 · 10 / 10 | 30 · 12 / 12 | 29 · 25 / 24 |
| SF11 at 100k | 30 · 6 / 5 | 30 · 10 / 10 | 30 · 12 / 12 | 30 · 24 / 25 |

Notes on reading it:
- Every failure was a fifty-move draw. The "capture" endings all came at move 49-50: once the draw is certain, the attacker
  drops a piece.
- v2's single KBNK mate started 7 moves from mate, with the king already in the bishop's corner.
- No crash dumps; 16 minutes for 600 games at 3 threads.

**Against the registration** (`_queue_195.sh`):

| registered | outcome |
|---|---|
| KQK / KRK ≥ 29 / 30 for every arm at 1M | **passed** |
| KBBK, v2 ≥ 25 / 30 at 1M | **passed** (27) |
| KBNK, SF11 ≥ 28 / 30 | **passed** |
| KBNK, v2 at 1M 9-18 / 30 | **wrong:** 1 / 30 |
| KBNK, v1 no better than v2 | **held:** v1's generic drive has no bishop-corner rule |

Reading:
- ⇒ **A real technique defect** under the read rule (v2 ≤ 20 / 30 with SF11 ≥ 28 / 30).
- The generic-defect rule (two or more KQK / KRK failures at 1M) did not trigger: search converts those endings. But at 100k
  (below a 10+0.1 move, ~340k nodes), v2 takes 3× the DTM in KQK, draws one, and draws half its KBBK. That is a missing gradient, not a
  missing search.

**Proposal (owner's call; nothing built):** a v2 bare-king replacement value beside tier2b, with the same contract (a
material-configuration replacement after `draw_class`; publishes `EB_TOTAL`).
- **Knob:** `MOPUP_V2`, default 0 = absent and byte-identical.
- **When it fires:** pawnless, one bare king, mating material on the other side.
- **Value:** a won base plus push-to-edge for the lone king plus kings-close. KBNK pushes to a corner of the bishop's colour.
  The formulas follow tier2b's SF15.1 shapes.
- **Correctness check:** the tablebase, not a reference engine. This is objectively correct technique, so it is not an SF-clone
  question.
- **Gate:** re-run this probe with the knob.
  - KBNK ≥ 28 / 30 at 1M and at 100k.
  - KBBK ≥ 29 / 30 at 100k.
  - KQK / KRK no failures and fewer moves.
  - The mirror test.
  - The WAC bench may well be unchanged (bare-king positions there are unlikely; not checked), in which case the ship proof
    of activation is this probe.
- **Cost:** about an evening, mostly the 16-minute probe.

## 📈 2026-11-10 22:35 — BENCH CHECKPOINT #3 (queue #194): Stockfish 1.1 at 39.5%, the series high; record queue on gen 7.1
This is the transition's formal last bench step (the 10-19 list; the owner said "ok" to the close-out order on 11-10). The
close-out left production unchanged: gen 7.1, 247 / 39,852,210, fingerprint checked at the start.

Queue #194 ran the legs that were missing. Outputs are in `/mnt/e/chess_data/checkpoint3/` and `fastchess/g71_sf11_odds.*`.
There were no crash dumps.

**1. Stockfish 1.1 series point** (the #146 protocol: ours at 60+0.6 vs SF 1.1 at 20+0.2, UHO, seed 1082, 200 games, the same
openings as every earlier point):
- Result: **+61 −103 =36, 39.5%, −74.1 Elo (95% −118.5 … −31.9)**, pentanomial [24, 21, 37, 9, 9], 0 forfeits, 0 disconnects.
- Registered (`_queue_194.sh`): ≥ 33.6% means no regression → **pass**. Predicted 37-44% → **inside**.
- Series on these openings:

  | build | score |
  |---|---|
  | gen 6.1 | 22.5% |
  | gen 6.2 | 21.0% |
  | gen 6.3 | 29.25% |
  | gen 6.4 | 29.5% |
  | 11-04 production (gen 6.5) | 36.75% |
  | **gen 7.1** | **39.5%** |

  That is +2.75 pp over 11-04 (≈ +0.9σ unpaired, σ ≈ 3.1 pp at 200 games), which does not resolve a gain on its own. It is
  +17 pp over gen 6.1.
- Per engine (searched moves only):

  | engine | s / move | nps | depth | nodes / move |
  |---|---|---|---|---|
  | ours | 1.432 | 1,432,294 | 14.2 | 2.05 M |
  | SF 1.1 | 0.454 | 1,566,362 | 14.5 | 712k |

  With 3.2× the time and 2.9× the nodes we still search 0.3 ply shallower; on 11-04 the gap was 0.4 ply.
- The box was busier than on 11-04 (the live server): SF 1.1's nps reads 10% lower, and ours is level despite gen 7.1's +4.8% on
  the bench. Both engines shared the same box and clock, so the point stands.

**2. The record queue for v2** (`V2_PRESET=shipped`, Cython path, the #87 template; v1's 10-20 record stands because v1 is
frozen):

| measure | gen 4 (10-20, the transition's start) | **gen 7.1 (11-10)** | reading |
|---|---|---|---|
| WAC d10 (fingerprint) | 258 / 47,689,413 / EBF 3.926 | **247 / 39,852,210 / 3.762** | deterministic. Tighter pruning (RFP 600, lazy eval) costs fixed-depth solves; WAC at d10 does not discriminate strength |
| STS300 d10 | 2,115 | **2,006** | fixed depth falls as pruning tightens (10-30). Equal nodes is the honest reading, and it was not re-run here (gen 7: 1,890 at 249k nodes, #169) |
| STS full d10 (15,000) | 9,727 (64.8%) | **10,156 (67.7%)** | +429; above gen 7's 10,006 (#169) and SF11's 65.5% at d10 (07-28; equal depth flatters us) |
| WAC at LIGHTNING: solved · mean depth (non-mate) | 254 · 13.8 | **269 · 15.59** (n = 228); quiet re-run 269 · 15.54 (n = 229) | **+1.8 ply at equal time** over gen 4; the two runs agree |
| WAC speed, Cython, pinned, max of 3 | 397k nps | **1,016,120** (median 1,008,917, spread 1.1%); quiet re-run 959,832 (median 938,141, spread 3.7%) | **2.6× gen 4**; gen 6.7 997,290 (#158, clean) |

- My two side benches (20:14-20:17) overlapped the timed legs, so #196 step 1 re-ran them on a box where WSL held only the run
  itself (`checkpoint3/*_quiet.log`, 22:52-23:00).
- The overlap did no measurable harm. Depth agrees. The re-run's speed came out *lower*, and its session was the slower one:
  its own production bench took 33.0 s against 29.2 s at 19:59, from Windows-side load.
- Disturbance only lowers nps, so the higher reading (#194's) is the least-disturbed one and stays the headline.
- STS full's weakest themes are the same five as on 10-20: a/b/c-pawn advancement 57%, offer of simplification 59%, AT 60%,
  AKPC 62%, king activity 62%. Per-theme deltas do not replicate; the total is the tracked number.
- The EPD carries a second spelling of the knight-outpost theme name, so the theme splits into 0 / 10 + 722 / 990. The total
  is unaffected.

**3. Legs in hand** (production unchanged since they were measured):
- SF18 @ 1,100 nodes at equal nodes: 56.9% over 2,250 games (#189 / #192 control arms).
- Mediocre: 81.3% over 300 games (#189 control).
- Static ladder: #169 (gen 7's eval = gen 7.1's).
- Depth ladder: search v2 plan §6.1.
- Critical-move test: the d12 regret pass, mean 1.219 on `game_regret_set` (#193). The second set runs as #196 step 3.

**4. The transition end to end** (queue #196 step 2, 11-10 23:00 → 11-11 02:21): gen 7.1 vs gen 4 (`selfplay/gen4_uci.sh`,
fingerprint 258 / 47,689,413 checked), 300 games at 60+0.6, UHO, seed 196001. Registered as a summary, not a gate; predicted
+120 to +220.
- Result: **+231 −32 =37, 83.2%, +277.5 Elo (95% +234.9 … +328.5)**, pentanomial [1, 4, 30, 25, 90], 0 forfeits, 0 stalls;
  260 games adjudicated, 40 played out. **Above the predicted band.**
- Per engine (searched moves only):

  | engine | s / move (mean · median · p95) | depth | nodes / move | nps |
  |---|---|---|---|---|
  | gen 4 | 0.951 · 0.810 · 1.902 | 12.5 | 834k | 876,834 |
  | **gen 7.1** | 1.534 · 1.246 · 3.737 | **14.0** | 2.23 M | **1,452,512** |

- Gen 4 spends 62% of gen 7.1's time per move. That is the clock rule the transition shipped (gen 6.1 `TM_MODE=1`, gen 6.2 TM
  arm E), so it belongs in the end-to-end number, but this match cannot split it from search, speed and eval.
- Self-play between versions this far apart usually overstates the external gain. The independent anchor is the Stockfish 1.1
  series on fixed openings: gen 6.1 22.5% → gen 7.1 39.5%, about +140 Elo from gen 6.1 alone (no gen 4 point exists). Read
  +277 as "large, and larger than predicted", not as a rating difference against other engines.

## 2026-11-10 20:20 — Speed items F24 + F26 built and measured NEUTRAL by the instruction-count yardstick (knobs stay 0)

The transition close-out's speed batch (owner 11-10: "ok" to the order), from `owner-cpp-ideas.md` §14. Both are
result-identical knobs, default 0:
- `HIST_DIRTY_GATE`: counter-move history reads skip chunks `g_cmh_dirty` marks as never written (F24);
- `MF_PRESENCE`: `moveFrequency` reads go through a 1 KB presence map (F26).

Value 2 of either is a verify mode that reads both ways and counts disagreements (`bench` prints them). Every write was
checked to go through the marking path: `cmh_ref_bb` is read-only at all five of its uses, and `moveFrequency` has one
live write.

Binary `chess_engine_uci_b9`, plain build:

| check | result |
|---|---|
| default | 247 / 39,852,210 |
| both gates on | 247 / 39,852,210 |
| `LAZY_V2=0` with the gates | 246 / 36,509,830 |
| v1 with the gates | 250 / 35,310,778 |
| verify mode | 0 mismatches |

Yardstick (cachegrind, 9 game positions to depth 10, identical trees of 222,199 nodes):

| | gates off | gates on | change |
|---|---|---|---|
| instructions | 11,094,873,835 | 11,121,853,799 | +0.24% |
| L1 data read misses | 54.86 M | 52.98 M | −3.4% |
| last-level read misses | 9.60 M | 9.51 M | −0.9% |
| cost model (Ir + 10·L1 + 100·LL) | 12.604 G | 12.603 G | 0.0% |

Verdict: the misses saved are paid back in the gate's own instructions, and the history table's DRAM misses were already
small (§14.7 guessed "up to ~2%"). Knobs stay 0, code kept. Batch 9's other items:
- (a), the key once per node: `hash_castling` is already branch-free, so what is left is well under 1% for a refactor of
  about 17 probe helpers. Not done.
- (b), the move-cache copy, and (c), the zeroing: about 0.5% and 0.3% by the 11-03 profile. Folded into S2, where search
  v2's own move source and eval call sites replace them.

## 2026-11-10 12:00 — Margins re-sweep with corrhist (#189): not harmful, +2σ nowhere ⇒ corrhist PARKED for search v2 (owner)

Queue #189 on `chess_engine_uci_lazy4` (default = gen 7.1; lazy eval reads the correction first, ac7ba67). Arms are Knobs
against the default on the same binary: c2q = `CORR2=1,CORR2_WP=88,CORR2_WN=100` (quarter weights), c2r = c2q +
`RFP_MARGIN=500` (gen 7.1's is 600). Fingerprints: c2q 248 / 37,989,957, c2r 245 / 36,768,650, both "failed to cut 0".

| arm | self-play vs gen 7.1, 10+0.1 | SF18 at equal nodes (3 seeds × 250) | Mediocre (2 seeds × 150) |
|---|---|---|---|
| c2q | **−0.0 ± 13.5** (2,000 g), z 0.00, nps −2.9% | +3.8 pp, z +1.72 | +3.5 pp, z +1.23 |
| c2r | **+6.9 (−7.6 … +21.5)** (1,750 g), z +0.93, nps −2.2% | +1.5 pp, z +0.66 | +4.5 pp, z +1.62 |

- Registered bars: both arms are not harmful on all three instruments; neither reaches +2σ in self-play. c2r − c2q = +6.9,
  under the +10 screen, so the tighter margin is not shown to pay. Predictions: c2q 0 to +10 (it landed at the bottom); c2r
  within ±10 of c2q (held).
- The control was the lowest arm on SF18 (lazy off also beat it by 4.1 pp on those seeds), so the SF18 leans are inflated
  (memory a-shared-baseline-correlates-every-arm-of-its-seed). All 6 Mediocre time losses were Mediocre's own, 5 of them
  against c2r (about 1 pp of its +4.5).
- c2r has 1,750 games, not 2,000: the chunk on seed 189222 (00:00 11-10) played no games. `sf_block`'s loop variable was not
  local, so the evening SF18 block, run from inside that chunk's wait, left the chunk's arm as `ctl` and fastchess refused an
  empty `option.Knobs=` (memory queue-helpers-must-localise-every-variable). The replay (#191) was dropped: reaching +2σ would
  have needed about +60 in one 250-game chunk.
- **Decision (owner 11-10): park corrhist** for search v2, where the node-entry static eval gives it the standard consumers
  ("its something strong engines have though ... Even with NNUE engines have it"). Code and knobs stay, default off. Trigger in
  EVAL-V2-PARKED-REGISTER.md (search phase). Gen 7.1 stays production.
- The night's follow-ons: #190 (watch item W1) died with the WSL VM at 06:38:22, when Windows re-registered the WSL package
  (3.0.5.0); no Windows reboot, no crash dump, binaries bench exact afterwards. W1 after 4 of 9 fresh sets: lazy on − off
  −1.7 pp ± 3.7 (z −0.89). #192 played the other 5 sets: **W1 over all 9 fresh sets +0.13 pp ± 2.49 (z +0.10) ⇒ level,
  closed** (registered bar > −1σ; LAZY-EVAL.md §7).

## 2026-11-09 13:50 — Lazy eval made corrhist-aware (watch item 4); byte-identical at the defaults

The lazy exit used to decide on the uncorrected estimate, and CORR2 was added after it. At the shipped weights the
correction is at most 1,150 mp, below the 1,500 lazy margin, so every lazy return still cut. But the margin left for the
estimate's error could shrink to 350 mp. The reverse-futility and stand-pat sites now read the correction first and shift the
lazy bound by it. A counter (`bench`: "failed to cut N", printed while a correction is on) proves every lazy return cuts.
Plain build `chess_engine_uci_lazy4`:

| setting | result |
|---|---|
| default | 247 / 39,852,210 (= g71pgo) |
| `LAZY_V2=0` | 246 / 36,509,830 |
| `CORR2=1,LAZY_V2=0` | 250 / 36,797,138 (= g71pgo) |
| `CORR2=1`, old rule (g71pgo) | 251 / 37,221,047 |
| `CORR2=1`, new rule (lazy4) | 248 / 37,975,594; failed to cut 0 |
| `CORR2=1`, lazy margins 50% / double CORR2 weights | failed to cut 0 |

Production is unchanged (CORR2 is off by default), so g71pgo is not rebuilt. Details: LAZY-EVAL.md §7 item 3.

## 2026-11-09 12:40 — GEN 7.1 SHIPPED (lazy eval keep_gate, owner): #185 timed + themes, #186 grid + Mediocre, #187 SF18 repeat

**#185 timed games (registered: not harmful at ≥ −1σ, a gain at +2σ). keep_gate vs off at 10+0.1, 2,000 g: +12.9 (−0.7 …
+26.5), z 1.86.** Not harmful; the gain bar is missed by a hair. Per chunk +16.7 / +24.4 / +2.8 / +7.6; pentanomial [147, 143, 376,
157, 177]. Per engine: nps 1,559,136 vs 1,467,063 (+6.3%), nodes per move 369,406 vs 349,749 (+5.6%), depth 11.5 vs 11.4. 0
warnings, disconnects or time forfeits; no crash dumps. Build 1's equal-time read was +14.8, z 2.18 (#177).
Themes and passers at 0.25 s per move (both arms at once, cores 3 / 5): 5,116 vs 5,082 of 5,624 (+34). No suite moved by more than
±14; largest +7 (advancedPawn_mg, clearance), −5 (advancedPawn). keep_g3 read +31 on the same test (#178).

**#186 grid** (22 sets at depth 10, two replicates, cores rotated and order reversed):

| arm | time vs off | replicates | nodes vs off | themes (of 3,600) | WAC | lazy % of asks | parent known |
|---|---|---|---|---|---|---|---|
| build 1 | −8.2% | −7.6 / −8.8 | −3.3% | 3,275 | 245 | 42.1 | 70.6% |
| keep | −4.8% | −7.0 / −2.4 | −2.0% | 3,285 | 245 | 42.9 | 82.5% |
| **keep_gate** | **−5.1%** | **−10.0 / −0.1** | −1.4% | 3,281 | 247 | 58.6 | 85.2% |
| keep_m1000 | −9.9% | −14.7 / −4.7 | −3.9% | 3,276 | 249 | 47.4 | 82.6% |

Off itself moved 5.5% between replicates (421,071 vs 397,725 ms); build 1 is the only arm whose two readings agree. Every lazy
variant reaches depth 10 faster than off; keep_gate's −5.1% is the mean of two readings that disagree. #185's pinned WAC bench
(+3.2% slower) was the outlier, as WAC was for keep on #178. (lazy % for keep_gate counts returns of the asks the gate let through.)

**#186 Mediocre** (10+0.1, Mediocre `timemargin=1000`, 300 g per arm on two seeds; registered: not negative): **keep_gate 83.2% vs
off 79.2%, +4.0 pp ± 5.71, z +1.37 → NOT NEGATIVE.** All 5 time losses were Mediocre's (3 in off's games, 2 in keep_gate's).

**#187 SF18 at equal nodes, five fresh seeds** (all four arms per seed, 250 g per arm per seed; registered on the fresh seeds):

| comparison | 5 fresh seeds (1,250 g each) | every shared seed, #185 + #187 |
|---|---|---|
| keep_gate − keep | −1.16 pp ± 3.34, z −0.68 | +0.29 ± 2.84, z +0.20 (7 seeds) |
| keep − off | −0.92 ± 3.33, z −0.54 | −1.60 ± 2.84, z −1.10 |
| **keep_gate − off** | **−2.08 ± 3.30, z −1.24** | **−1.02 ± 2.63, z −0.76** (8 seeds) |
| build 1 − off | −1.20 ± 3.34, z −0.71 | −0.51 ± 2.83, z −0.36 |
| keep_gate − build 1 | −0.88 ± 3.34, z −0.52 | −0.80 ± 2.82, z −0.56 |

Per seed, off: 59.4 / 59.8 / 56.2 / 59.0 / 57.0; keep_gate: 56.4 / 56.2 / 55.8 / 55.6 / 57.0. Verdicts: **"the gate matters" is
not supported** (−1.16; it needed ≥ +2σ). **"KEEP without the gate is harmful" is not supported** (−0.92; it needed ≤ −2σ).
**"keep_gate level" FAILS on the fresh seeds** (z −1.24 against the > −1σ bar) and passes on all eight shared seeds (z −0.76).

**Reading.** #185's pattern (keep low, the gate rescuing it) did not replicate: gate − keep was +3.9 pp on #185's two shared seeds
and is −1.2 on five fresh ones, so the null-move hypothesis of 11-08 is unsupported. What holds over all eight seeds: every lazy
variant reads 0.5 to 1.6 pp below off against SF18 at equal nodes, and the variants cannot be told apart. Equal nodes charges lazy
eval for its misses and gives no credit for its speed, so this is the price; the timed games are price plus speed, and net +12.9.

**The ship rule.** The strict rule (self-play ≥ +2σ, SF18 > −1σ, Mediocre not negative) is missed narrowly on two legs (z 1.86;
z −1.24 on the fresh seeds, −0.76 on all). The owner's lazy-eval bar (11-07: the exit ships on "not harmful" in games) is met by
both timed legs. **Owner 11-09 ~12:30: "given the evidence we can ship this, but it seems we must monitor this as we continue on,
since there are some weaknesses."** keep_gate is the only variant with all three legs measured.

**Gen 7.1** = gen 7 + `LAZY_V2 7, LAZY_V2_KEEP 1, LAZY_V2_GATE 3`, set in the gen 7 block of the v2 shipped preset, before the
start-up reads, so `LAZY_V2=0` restores gen 7 and `V2_SHIP_GEN=6` / v1 are untouched. Id "AlphaUX (v2 gen 7.1)".

**Ship queue #188** (`selfplay/_queue_188.sh`; PGO profile `/mnt/e/chess_data/pgo_g71`). Fingerprints on `chess_engine_uci_g71pgo`:
default **247 / 39,852,210** (== keep_gate's knobs on lazy3) · `LAZY_V2=0` 246 / 36,509,830 (gen 7; also with KEEP=0, GATE=0) ·
`V2_SHIP_GEN=6` 251 / 36,859,850 · `=5` 258 / 47,689,586 · v1 250 / 35,310,775. **Installed 12:56**: production `chess_engine_uci`
== `g71pgo`; gen 7 stays as `g7pgo`. The first run (log `q188_run1.log`) stopped before installing on my v1 gate (it read 777
and the gate accepted 775 / 778). v1's UCI node count wobbles from RUN to run on one binary: the untouched gen 7 binary read 777
and then 775. So it is not the binary's layout, as the register had it, and v1 is now gated as 775-778. Lazy eval cannot reach
v1 (`EvalArm 0` drops the shipped preset). The rerun reused the build (`SKIP_BUILD=1`).
Cython module rebuilt (gen 7's .so in `pgo_g71/`): shipped 247 / 39,852,210 / 3.762, `LAZY_V2=0` 246 / 36,509,830 / 3.783, v1 250 /
35,310,778 / 3.784. Symmetry: colour 0 of 4,000, file 0 of 3,170, identical with `LAZY_V2=0` (the static eval is unchanged, so this
gate cannot see lazy eval). **Pinned WAC bench** (core 5, alternating × 6): gen 7.1 30,136 ms vs gen 7 28,926 ms mean (**+4.2%
slower to depth 10**), nps 1,322,646 vs 1,262,632 (+4.8%), fastest 29,322 vs 28,472 ms. WAC grows the tree +9.2%. The 22-set grid
read −5.1% (#186), so the sign depends on the venue (watch item 3). **Production smoke**, 60 g at 10+0.1 vs gen 7: 29 / 60, 0
warnings, disconnects, time forfeits or crash dumps; nps 1,469,885 vs 1,392,146 (+5.6%), nodes per move 343,960 vs 324,552 (+6.0%),
depth 11.2 vs 11.1.

**Watch list** (the weaknesses, also LAZY-EVAL.md §7):
1. The equal-node accuracy cost (−1.0 pp vs SF18 over eight sets, −2.1 on the fresh five). Re-run the SF18 leg on fresh seeds
   (default vs `LAZY_V2=0`) after any change to pruning or the eval's positional swing (search v2 steps, the margins re-sweep, a
   retune).
2. The gate has no game evidence of its own: on accuracy gate ≈ keep ≈ build 1. Its case is the probe (43% of misses after a
   capture for 9% of the fires).
3. Speed to depth is noisy: keep_gate's grid replicates disagree (−10.0 / −0.1%); build 1 is the consistently fastest at 1500 / 3000.
4. Corrhist: the exit returns before the correction is added. The margins re-sweep with `CORR2_*` must handle that first.
5. Equal-time self-play leaned positive in all four chunks but did not reach +2σ; the gain is not yet resolved.

## 2026-11-08 20:10 — #185 first reads: keep_gate PASSES the SF18 leg (level with off on shared openings); passers level; slower to depth on the WAC bench

**SF18 at equal nodes** (ours 250k nodes, SF18 1,100; chunks of 250; 0 warnings, 0 disconnects). Per chunk, by seed (arms on one
seed play the same openings):

| seed | ctl | keep_gate | keep | b1 | keep_m1000 |
|---|---|---|---|---|---|
| 185111 | 54.6 | 57.0 | 52.6 | 57.6 | |
| 185112 | 56.2 | 55.0 | 51.6 | 55.6 | |
| 185113 | 56.6 | 57.6 | | | |
| 184111 / 184112 (#184) | 60.4 / 60.0 | | | | 55.2 / 56.8 |

Against the control on the same openings: **keep_gate +0.73 pp ± 4.37 (750 g each), z +0.33**; b1 +1.2 (500 g, z +0.44); keep
−3.3 (500 g, z −1.20); keep_m1000 −4.2 (#184, z −1.54). keep_gate − keep on 185111 / 185112: +3.9 pp, z +1.42.

The registered read (against the control pooled over #184's and #185's seeds) also passes: keep_gate −1.03 pp ± 3.90, z −0.52
→ **PASS**. That pooled rule was a design error, and it erred against the gate. The opening sets alone moved the control 4.4 pp
(60.2% on #184's seeds, 55.8% on #185's, z ≈ 1.8), so a control pooled across sets is biased by the sets' difficulty: −1.03
pooled vs +0.73 on shared seeds for keep_gate, and −1.56 vs −4.2 for keep_m1000. The shared-seed comparison is the fair one, and
#184's FAIL of keep_m1000 was on shared seeds, so it stands.

**Reading.** Both arms that lean negative have KEEP on and no gate (keep, keep_m1000); build 1 (no KEEP) and keep_gate are level
with off. A hypothesis, not tested: KEEP gives positions after a null move a parent value, so they fire on the 1500 margin instead
of falling to the cheap path at 3000. The probe put stand-pat after a null move at 5.7% miss per fire and reverse futility at 29%.
The null bit of the gate bars exactly those. The probe's miss counts do NOT rank the SF18 results (keep has a third of
keep_m1000's misses and reads as low), so misses per fire is a screen, not a predictor.

**Passed-pawn suites** (fixed depth, of 1,500): keep_gate 1,271 (d10) / **1,358** (d12) against off 1,277 / 1,346, keep 1,273 /
1,348, keep_m1000 1,264 / 1,347. Paired vs off z +0.90 (off ahead) / −1.60 (keep_gate ahead); vs keep +0.39 / −2.04. The signs
flip between depths, so this reads level and is not harmful (registered rule not met in either direction).

**Pinned WAC bench** (depth 10, core 5, three rounds, off first each round): time to depth vs off: keep −1.0%, **keep_gate
+3.2%**, keep_m1000 −6.6%; nps +7.0% / +5.8% / +9.0%; bench nodes +5.9% / +9.2% / +1.9%. On WAC the gate keeps most of the nps gain
but searches 9% more nodes, so it reaches depth 10 later than off. WAC understated keep too (−1.0% here, −5.2% on #178's 22-set
grid), so #186 runs the 22-set grid before anything is concluded about speed.

The timed games (2,000, keep_gate vs off) started 20:03 (owner: early start).

## 2026-11-08 17:45 — #184 READ: keep_m1000 FAILS the SF18 leg at equal nodes; build 3 adds the capture / null gate, and queue #185 replaces #181

**#184** (`selfplay/_queue_184.sh`, binary `chess_engine_uci_lazy2`): ours at 250,000 nodes against SF18 at 1,100 nodes, fastchess
`go nodes` (tc=inf), UHO, ABBA chunks of 250 (ctl, arm, arm, ctl; seeds 184111 / 184112), 0 warnings, 0 disconnects. Equal nodes
remove the lazy speed, so this reads the accuracy cost alone.

| arm | games | W-L-D | score |
|---|---|---|---|
| lazy off | 500 | 242-140-118 | 60.2% (se 1.9 pp) |
| keep_m1000 | 500 | 225-165-110 | 56.0% (se 2.0 pp) |

arm − ctl **−4.20 pp ± 5.35** (95%), z −1.54: **FAIL** against the registered rule (> −1σ). The prediction (within ±1σ of 0)
was wrong. About −30 Elo at this score (60.2% = +72, 56.0% = +42), against keep_m1000's speed gain of −8% time to depth. The chunks agree in sign (seed 184111
−5.2 pp, 184112 −3.2 pp). This is the instrument that #183's miss count pointed at: keep_m1000 makes 3.5x the misses of the 1500 /
3000 margins.

**Build 3** (`chess_engine_uci_lazy3`, no PGO): `LAZY_V2_GATE`, bits 1 = no lazy exit in a position reached by a capture (a
capturing promotion is not gated, as in the probe's split), 2 = none after a null move (the side to move equals the position one
ply back); default 0. Checked in `get_board_evaluation` before the request is armed (`lazy_gated`); a refused request is a full
eval and is counted (`refused by the gate N` in the bench's lazy line). Fingerprints (WAC 300, depth 10):

| arm | bench | lazy returns / asks | refused by the gate |
|---|---|---|---|
| default | 246 / 36,509,830 (unchanged) | | |
| `LAZY_V2_GATE=3` alone | 246 / 36,509,830 (inert with lazy off) | | |
| keep | 245 / 38,661,603 (= lazy2) | 5,685,037 / 12,204,208 | |
| keep_m1000 | 249 / 37,197,972 (= lazy2) | 6,127,816 / 11,882,146 | |
| keep + `GATE=1` | 250 / 40,135,697 | 5,470,012 / 9,240,295 | 3,262,785 |
| keep + `GATE=2` | 249 / 36,922,472 | 5,444,720 / 10,817,986 | 732,001 |
| **keep_gate** (keep + `GATE=3`) | **247 / 39,852,210** | 5,374,176 / 8,331,331 | 4,060,868 |

The gate refuses a third of the requests but only 5.5% of keep's fires, as the probe predicted (captures are asked often and
rarely fire, but miss when they do).

**Owner 11-08:** "as long as we have the right structure for the future, we can improve upon it as time goes. For now let's note
the best we can do." keep_gate (`LAZY_V2=7,LAZY_V2_KEEP=1,LAZY_V2_GATE=3`, margins 1500 / 3000, guards on) is the current best:
the fewest misses per fire of any variant built (probe: 23.2% of asks, 0.41 misses per 1,000 against keep_m1000's 29.3% / 2.57).

**Queue #185** (`selfplay/_queue_185.sh`, launched 17:41; #181 stopped by its stop file before it ran anything):
- fingerprints;
- the pinned bench (off / keep / keep_gate / keep_m1000 × 3);
- the passed-pawn suites at depth 10 / 12 against #179;
- SF18 at fixed nodes: gate 750 g, keep 500, b1 500, ctl 750, pooled with #184's 500;
- from 00:45 (or `q185.go`): 2,000 timed games 10+0.1, keep_gate vs off, then the equal-time themes.

Registered in the queue header: the SF18 leg passes above −1σ against the pooled control, and self-play is "not harmful" at ≥ −1σ.

## 2026-11-08 16:30 — #183 READ: lazy misses cluster after captures and null moves (the owner's gate qualifies); narrower margins are the dear way to buy fires

The context probe (`chess_engine_uci_lzprobe2`: records follow `LAZY_V2_KEEP`; new columns `mv` = the move that led to the position,
`kz` = a capture within 2 squares of a king), depth 10, 1 position in 16, sets WAC / STS300 / ksattack / 400 game positions + the
1,500 passed-pawn positions: 6.15M decision rows. The probe logs what the build's rule would do at stand-pat, reverse futility and
futility against the full eval (lazy itself off). Reader `_lazy_probe_read.py` section 7 (ONLY_CONTEXT=1); data and reads
`E:\chess_data\lazy\c\`. The probe's own record fix: WAC parent coverage 62.8% → 76.2% (all sets 77.6%).

**Where the candidate's misses fall** (keep_m1000's margins 1000 / 2000; fires 29.3% of asks, 0.87% miss per fire, 2.57 misses per
1,000 asks). Stand-pat after a pawn capture: 4.3% of fires, 23.3% of misses (4.8% miss per fire); after a piece capture 1.9% / 14.5%
(6.8%); after a null move 1.4% / 8.9% (5.7%); reverse futility after a null move 29% miss per fire on few fires. Quiet moves and pawn
moves: 0.1-0.5% per fire. Stand-pat deeper in qsearch (the captures' own plies): 9% of fires, 37% of misses. Depth at reverse
futility does not matter: depth ≥ 4 holds 0.4% of fires.

**Gates** (registered: worth building if the share of misses removed is at least 3x the share of fires removed): after any capture
9.2% of fires / 43.4% of misses (4.7x, **qualifies**); stand-pat after a capture 6.1% / 37.8% (6.2x, qualifies; the prediction held);
after a piece capture 2.8% / 17.0%; after a capture near a king 3.0% / 17.4%; after a null move 1.4% / 9.4% (6.7x); after a king move
15.6% / 15.0% (no); after a promotion or 6th / 7th push 1.6% / 1.2% (no); reverse futility at depth ≥ 4 negligible; no parent value
(the cheap path) 9.6% / 27.4% (2.9x, just short).

**Margins against gates** (fires % of asks / misses per 1,000 asks):

| margins | no gate | gate: capture or null move |
|---|---|---|
| 1000 / 2000 (keep_m1000) | 29.3 / 2.57 | 26.2 / 1.21 |
| 1250 / 2500 | 27.2 / 1.33 | 24.6 / 0.68 |
| 1500 / 3000 (keep) | 25.4 / 0.72 | 23.2 / 0.41 |
| 1500 / 0 (no cheap path) | 23.2 / 0.45 | 21.3 / 0.24 |

Passers only: keep_m1000 18.6 / 2.18; 1500 / 3000 + gate 14.9 / 0.42 (5x fewer misses).

**Reading.** The fires that narrowing the margins adds miss at 3.4% (1500 → 1250) and 5.9% (1250 → 1000) per fire; the capture /
null fires at 1500 / 3000 miss at 1.4%. So keep_m1000's extra speed is bought with its worst fires, and part of its time saving is
the productive-bug kind (−3.9% nodes against keep's −2.0%). At equal fire rate the gated or wider-margin rules miss half as often.
The design that matches the owner's ideal ("fires only for needed situations, at a rate that boosts NPS") is the wider margins with
the capture / null gate. Next: a gate knob (build 3), then games for the gated variant.

## 2026-11-08 16:10 — #182 READ: the passer weakness is partly eval in piece endgames, not in pawn endings, and the eval share shrinks with depth

Owner: "it's not necessarily eval that's the issue ... search may not be correctly keeping everything that's needed". Our search with
SF11's static eval substituted (`ENABLE_ORACLE_EVAL`, binary `chess_engine_uci_orc`: lazy2's sources plus the oracle memo cleared at
ucinewgame, which had been unbounded; default bench 246 / 36,509,830; oracle live: WAC depth 4 = 126 / 935,416 vs our 128 /
1,015,705) against our own at the same fixed depth, so search, ordering and pruning are held and only the eval changes. Queue
`selfplay/_queue_182.sh`, data `E:\chess_data\lazy\oracle182\`.

| suite (of 300) | ours d10 | SF11 eval d10 | ours d8 | SF11 eval d8 |
|---|---|---|---|---|
| rookEndgame_passer | 247 | 253 (+6) | 221 | 238 (+17) |
| minorQueenEndgame_passer | 250 | 256 (+6) | 220 | 237 (+17) |
| advancedPawn_mg | 269 | 273 (+4) | 252 | 256 (+4) |
| promotion | 261 | 255 (−6) | 232 | 236 (+4) |
| pawnEndgame | 250 | 238 (**−12**) | 228 | 216 (**−12**) |
| passer group (1,500) | 1,277 | 1,275 (−2; paired z −0.14) | 1,153 | 1,183 (+30; z +1.83) |
| 18 themes (3,600) | 3,297 | 3,263 (−34; z −2.15) | 3,088 | 3,049 (−39; z −2.12) |
| ksattack (224) | 123 | 130 (+7) | 106 | 119 (+13) |

**Registered rule:** EVAL-BORNE (at least in part) if SF11's eval gains more per position on the passers than on the themes at both
depths: **met** (passers −0.13 vs themes −0.94 points at depth 10; +2.00 vs −1.08 at depth 8). Prediction (a little more on passers,
under half of the gap) held.

**Reading.**
- SF11's eval costs our search about 1 point on the tactical themes at both depths (z −2.1): our eval suits our search's tactics
  better, or the substitution carries a scale / margin mismatch. Read the passer result relative to that.
- Relative to the themes, SF11's eval is worth +0.8 points on the passers at depth 10 and +3.1 at depth 8. #180's passer *excess*
  (passer gap to SF11 minus theme gap) is 3.3-3.9 points, so the eval explains most of the excess at depth 8 and about a quarter at
  depth 10: **the eval share shrinks as depth rises**, so search v2's extra depth also eats into it.
- **It splits by endgame type.** Rook and minor / queen endgames with a passer: SF11's eval helps our search (+6 / +6 at depth 10,
  +17 / +17 at depth 8) — SF11 knows something about piece endgames with passers that we do not. **Pawn endings: SF11's eval makes our
  search worse (−12 at both depths)**, so the pawn-ending gap is not an eval gap against SF11. With SF11's three pawn-ending search
  rules already failing in our search (10-15, #69), the pawn-ending gap is depth / efficiency or knowledge no static eval has (race,
  tempo, opposition; memory `the-remaining-eval-gap-is-endgame-structural`).
- ksattack gains +7 / +13 with SF11's eval (king attacks, not passers).
- So the owner's read is half right: pawn endings are search / depth; piece endgames with passers carry real eval knowledge. Both
  belong to the parked endgame items after search v2, now with targets: SF11's piece-endgame passer terms (rook behind the passer,
  king proximity to the passer, passer scaling by the remaining pieces) are the place to look first.

## 2026-11-08 14:45 — #180 READ: passed pawns ARE a relative weakness against SF11 at equal work; lazy eval moves it by under a tenth

Owner: "passers are known to be somewhat of a weakness already ... test our passer positions against other engines to see if our
power has noticeably dropped in these critical situations". Equal work (REFERENCE-BENCH-LADDER's regime): every engine the same
nodes per move, 100k and 400k (400k is about our budget per move at 10+0.1). 5,624 positions: the 5 passed-pawn suites (1,500),
the 18 critical themes (3,600), WAC 300, ksattack 224. Ours = `chess_engine_uci_lazy2`, lazy off and keep_m1000; SF11, SF15.1
classical, SF18 native, 1 thread, Hash 128. Queue `selfplay/_queue_180.sh`, data `E:\chess_data\lazy\ref180\`.

| group | nodes | ours off | keep_m1000 | SF11 | SF15.1c | SF18 |
|---|---|---|---|---|---|---|
| passed pawns (of 1,500) | 400k | 1,360 | 1,351 | 1,478 | 1,481 | 1,498 |
| | 100k | 1,270 | 1,262 | 1,432 | 1,419 | 1,489 |
| 18 themes (of 3,600) | 400k | 3,364 | 3,356 | 3,529 | 3,555 | 3,591 |
| | 100k | 3,194 | 3,204 | 3,443 | 3,467 | 3,580 |
| WAC (of 300) | 400k / 100k | 254 / 230 | 254 / 228 | 273 / 251 | 272 / 253 | 273 / 260 |
| ksattack (of 224) | 400k / 100k | 122 / 118 | 122 / 115 | 133 / 132 | 145 / 143 | 150 / 147 |

**Q1, passed pawns a relative weakness: YES at both budgets** (registered: our share of SF11's solves lower on passers than on
the themes). Share of SF11: passers 92.0% / 88.7%, themes 95.3% / 92.8% (400k / 100k). Our gap to SF11 is 7.9 / 10.8 points of
the passer positions against 4.6 / 6.9 points of the theme positions, about 1.6-1.7x per position. By suite at 400k (SF11 − ours,
of 300): rookEndgame_passer 35, advancedPawn_mg 23, promotion 21, minor / queen endgame 20, pawnEndgame 19. Among the 200-sets the
same gap per position puts quietMove (23), sacrifice (21) and advancedPawn (20) with the passer suites; we match or beat SF11 on
mates in 2-4 and on interference. Caveat: Lichess solutions are found by Stockfish, so SF18 is close to the label source; SF11 and
SF15.1c are the fair columns.

**Q2, does lazy eval drop us there: NOT HARMFUL** (registered: harmful if off is ahead at z ≥ 2 at one budget and the same sign
at the other). keep_m1000 vs off, paired: passers z +1.17 (34 / 25) at 400k and +0.92 (42 / 34) at 100k, off ahead both times
but well short of 2; themes +0.77 / −0.85; WAC 0.00 / +0.43; ksattack 0.00 / +0.52. The passer cost is 9 and 8 positions of
1,500, **7.6% and 4.9% of our gap to SF11** (prediction: under a tenth; held). Equal nodes remove the lazy speed, so this is the
accuracy cost alone; tonight's #181 measures it at equal time. The passer direction is now the same in 3 of 4 readings for
keep_m1000 (#179 depth 10 +1.64, depth 12 −0.12; here +1.17, +0.92): small, consistent, never significant.

## 2026-11-08 13:05 — #179 READ: the passer guard test — short of the registered bar at both depths, same sign; keep_g3 is last on passers

Owner asked for the passed-pawn test after the lazy eval literature (talkchess 2010-2017, Rebel, Crafty, Komodo, IvanHoe, SF)
named passed pawns as the classic lazy eval hazard. Five Lichess passed-pawn suites × 300, seed 1108 (`_build_theme_suites.py`
GROUP=passer, now in `E:\chess_data\puzzles\passer\`): promotion, advancedPawn + middlegame, pawnEndgame, rookEndgame + passer,
minor / queen endgame + passer. Fixed depth 10 and 12, one position per new game, per-position results
(`_theme_movetime.py` LIMIT `dN`, env EACH; `E:\chess_data\lazy\passer179\`). Queue `selfplay/_queue_179.sh`.

| depth | off | b1 | keep | keep_g3 | keep_m1000 |
|---|---|---|---|---|---|
| 10 (of 1,500) | 1,277 | 1,274 | 1,273 | **1,262** | 1,264 |
| 12 | 1,346 | 1,351 | 1,348 | **1,333** | 1,347 |

Paired, on the positions only one arm solves (z = (a − b) / √(a + b)):
- **keep vs keep_g3 (the guard alone): +1.24 at depth 10 (45 / 34), +1.92 at depth 12 (38 / 23).** Registered "matters" bar z ≥ 2:
  not met at either depth, but the sign is the same at both. Where keep_g3 loses against keep: pawnEndgame −5 / −9, rookEndgame
  passer −6 / −2, minor / queen endgame −1 / −4 (advancedPawn_mg +4 / −3, promotion −3 / +3).
- off vs keep_g3 +1.46 / +1.52 (harmful bar not met, same sign); off vs keep +0.55 / −0.25; off vs b1 +0.42 / −0.67; off vs
  keep_m1000 +1.64 / −0.12; keep vs keep_m1000 +1.44 / +0.15.

**Reading.** The registered prediction (|z| < 2 for the guard at both depths) held, so the guard is not proven to matter. The
direction is consistent, though: keep_g3 is the lowest arm at both depths and gives most of it back in pawn and rook endgames,
the guard's own domain, while keep and b1 are level with off. With the guard on, keep_m1000 is level with off at depth 12 and
about as fast as keep_g3 at depth 10 (−8.0% vs −9.7%, within the grid's timing noise). So the evidence does not justify dropping
the guard: carry the guard, and get the speed from the margins (keep_m1000) rather than from the passer positions. keep_m1000 has
no games yet.

## 2026-11-08 09:50 — #178 READ: keep_g3 vs off +0.3 Elo (1,200 g, z 0.03), "not harmful"; themes at equal time +31; lazy eval as a class ≈ +9 ± 10

**Games** (`lz2_10p1`, 10+0.1 UHO, seeds 178111-178113; chunk 4 skipped at the 09:30 cutoff): +474 −473 =253, **Elo +0.3 (95%
−17.0 … +17.6), z = 0.03**; pentanomial [85, 112, 216, 91, 96]. Chunks −17.4, −13.9, +32.2 (each about ±30; spread chi2 about 6.8
on 2 df, p ≈ 0.03, unexplained: the box was otherwise idle). 0 warnings, 0 disconnects or stalls, 0 time losses, no WSL crash
dumps. Per searched move: nps 1,705,430 vs 1,569,116 (**+8.7%**, build 1 read +6.3%), nodes per move +7.4%, depth 11.7 vs 11.5.
Registered rule: keep (above −1σ), no gain.

**Critical-situation test at equal time** (0.25 s): off 3,726, keep_g3 **3,757** of 4,124 (+31; build 1 read +21 in #177). No suite
below −1 (defensiveMove −1, mateIn4 −1); clearance +5, advancedPawn +3, attraction +3, ksattack +3, quietMove +3, sacrifice +2,
mateIn5 +2. The off arm on two nights read 3,728 and 3,726, suites within ±2, so this instrument's run-to-run noise is small and
both lazy builds' gains on it are real at this time control.

**What the two runs say together.** Build 1 vs off +14.8 ± 13.3 and keep_g3 vs off +0.3 ± 17.3 (95%): the difference, 14.5 ± 21.8,
is unresolved, so games cannot rank the two variants. Pooled as "lazy on vs off" over 3,200 games: about **+9 ± 10**, close to
what the speed alone predicts (6-9% nps ≈ +6-8 Elo at this time control). On the instruments that resolve, keep_g3 is ahead of
build 1: faster in games (+8.7% vs +6.3% nps), more theme positions at depth 10 (3,279 vs 3,275) and at equal time (+31 vs +21),
with the record logic correct.

**Status:** lazy eval is not harmful on every test the owner asked for, in both builds, and buys 6-9% speed. Default-on is a ship:
the SF18 gauntlet (> −1σ) and Mediocre (not negative) are timed games, so they wait for a weekday slot or Sunday night after
midnight. Variant to carry, by the resolving instruments: keep_g3 (`LAZY_V2=7, LAZY_V2_KEEP=1, LAZY_V2_GUARDS=3`).

## 2026-11-08 06:25 — #178 grid READ: the record fix trades speed for accuracy; its accuracy pays for dropping the passer guard; pick keep_g3

Build 2 compiled and fingerprinted (default 246 / 36,509,830; LAZY_V2=7 = 245 / 37,305,726; +KEEP = 245 / 38,661,603 by option and
by env). Grid at depth 10, 8 arms × 22 sets, two replicates (05:41-06:20, `E:\chess_data\lazy\grid178\`, table.txt):

| arm | themes /3600 | WAC | time vs off | lazy % of asks | parent known | stand-pat / rfp / fut fire % |
|---|---|---|---|---|---|---|
| off | 3282 | 246 | 0 | - | - | - |
| b1 (build 1) | 3275 | 245 | −8.3% | 42.1 | 70.6 | 25.9 / 61.3 / 68.9 |
| keep | **3285** | 245 | −5.2% | 42.9 | **82.5** | 27.3 / 61.6 / 69.3 |
| keep, no cheap path | 3283 | 245 | −6.0% | 39.6 | 83.3 | 23.4 / 57.8 / 69.4 |
| keep, per-site (stand-pat 133%, fut 67%) | 3278 | 247 | −4.6% | 41.5 | 82.7 | 23.9 / 61.9 / 72.4 |
| keep, M 1000 / cheap 2000 | 3276 | 249 | −8.0% | 47.4 | 82.6 | 32.5 / 64.7 / 72.0 |
| **keep, no passer guard (g3)** | 3279 | 245 | **−9.7%** | 49.1 | 82.9 | 32.4 / 66.7 / 78.4 |
| keep, cheap margin 5000 | 3283 | 245 | −7.8% | 41.7 | 83.0 | 25.6 / 60.5 / 69.5 |

**Prediction check (registered 00:15):** parent coverage rose as predicted in direction (70.6% → 82.5%; b1 read 70.6 here, not the
probe's 66) but short of 85%. **The speed prediction FAILED**: keep is 3.1 points slower than b1, not 2-5% faster. Themes level as
predicted (+10, above off). Reading: the cheap-path misses build 1 made were cutting nodes the full eval would have searched, so they
saved work as well as costing accuracy (the productive-bug pattern, memory `search-value-bugs-and-the-productive-bug-pattern`). The
fix buys accuracy; the faster arms spend that accuracy on more fires (g3 drops the passer guard; m1000 narrows both margins) and land
at or under b1's time with themes still at or above b1's.

**Timing noise:** an arm's two replicates differ by up to 6% (g3 346,060 vs 368,236 ms), with arms early in a replicate slower in
both orders, so the reversed order cancels a drift in the mean; the spread among the keep variants (−4.6 to −9.7%) is close to that
noise, so g3 being first is partly selection. Per suite, g3 against off at depth 10: none beyond ±4 except ksattack +8, the game
positions +15, STS +10; advancedPawn −2, endgame_crushing +1, clearance −4, mateIn5 −3, sacrifice 0. The passer guard protected
nothing visible at depth 10.

**Registered pick: keep_g3** (`LAZY_V2=7,LAZY_V2_KEEP=1,LAZY_V2_GUARDS=3`), games vs off from 06:22 (tag `lz2_10p1`); at about 64
minutes per 400-game chunk, chunk 4 likely falls past 09:30, so expect 1,200 games, then the equal-time themes.

## 2026-11-08 05:40 — #177 READ: lazy build 1 (LAZY_V2=7) +14.8 Elo vs off, z 2.18, a gain at the registered +2σ; themes level at equal time

**Games** (2,000 at 10+0.1 UHO, fastchess, seeds 177111-177114, tag `lz7_10p1`, log `E:\chess_data\q177.log`): +829 −744 =427,
52.1%, **Elo +14.8 (95% +1.5 … +28.1), z = 2.18**; pentanomial [141, 143, 364, 194, 158] over 1,000 pairs. Chunks +9.7, +8.3, +9.7,
+31.4 (each about ±27): chunk 4 is the high one, but the four agree (chi2 about 2 on 3 df). 0 option warnings, 0 disconnects or
stalls, 0 time losses, no new WSL crash dumps. The fastchess A/A (#128) read −5.3 ± 12.9, so no harness offset is subtracted.
Per searched move: lazy nps 1,662,520 vs 1,563,732 (**+6.3%**), nodes per move +5.7%, mean depth 11.6 vs 11.5, the same time per move.

**Critical-situation test at equal time** (0.25 s per move, both arms together on cores 3 and 5): off 3,728, on **3,749** of 4,124.
No suite moved by more than 7 (flag ±14): clearance +7, zugzwang +7, WAC +3; worst advancedPawn −3, the mate suites −1 to +1,
sacrifice +1, sacrifice_long 0. At depth 10 the same build was −7 of 3,600 (3,282 → 3,275), so the misses it makes at a fixed
depth cost less than the speed buys back at equal time.

**Verdict under the registered rule:** keep (well above −1σ) and a gain (+2σ cleared, narrowly). This is one run of 2,000 games and
its lower bound is +1.5, so read it as "lazy eval helps by something like 5-25 Elo", not as +15. Not yet the default: making
`LAZY_V2` default on is a ship and needs the full ship rule (SF18 > −1σ, Mediocre not negative) and a changed default bench.
Build 2 (#178, now running) decides which variant goes to that gate.

## 2026-11-08 00:15 — LAZY EVAL build 2 written (a lost-record bug, per-site margins, counters); queue #178 registered behind #177

**#177 started 00:00**. Fingerprints matched (246 / 36,509,830 and 245 / 37,305,726). Pinned WAC at depth 10,
four alternations: off 27,463 ms, on 26,835 ms (−2.3%, nps +4%). The games started 00:12.

**A bug in build 1's parent record.** The null-move search flips the side to move in place, in the same history slot, so its eval
overwrote the node's lazy record. Every child searched after a failed null move then found no parent value and fell to the cheap part
alone, at the wider margin. Step 0 / 0b put that path's misses per fire about 9x the inherited path's (stand-pat 1.8% at 3000 against
0.2% at 1500), so most of build 1's misses probably come from it. The step 0b probe kept its records the same way, so its 66% parent
coverage is understated by the same bug. A lazy return or a mate also wrote "unknown" over its slot, erasing a valid record of the same
position (a singular re-search). A record is read only when its position key matches, so a kept older record is always correct.

**Build 2** (binary `build_uci/chess_engine_uci_lazy2`; every knob defaults to build 1, so LAZY_V2=7 must still bench 245 / 37,305,726):
`LAZY_V2_KEEP` (the record kept across the null search; no unknown overwrites); `LAZY_V2_S_QS / S_RFP / S_FUT` (per-site margin scale,
percent; step 0b's misses per fire at one margin: stand-pat 0.9%, reverse futility 0.4%, futility 0.1%); the bench line now adds the
asks with a parent value and the returns / asks by site.

**Queue #178 (registered before it runs; `selfplay/_queue_178.sh`, log `E:\chess_data\q178.log`).** Build, fingerprints (the KEEP arm
must agree between the Knobs option and env). Then a depth-10 grid of 8 arms over 22 sets (WAC, STS300, ksattack, 400 game positions,
the 18 theme suites), two replicates on rotated cores. The arms: off, b1, keep, keep + no cheap path, keep + per-site (stand-pat 2000 /
futility 1000), keep + M 1000 / 2000, keep + no passer guard, and keep + cheap margin 5000.
- **Pick:** the fastest arm other than off and b1 whose theme total is at least b1's − 5 and whose WAC is at least b1's − 1.
- **Games:** the pick vs off, up to 4 × 400 at 10+0.1 on fresh seeds (no chunk starts after 09:30), with #177's rule (keep at ≥ −1σ, a
  gain at +2σ).
- **Then** the equal-time theme test, if it can start by 10:00.
- **Prediction:** KEEP lifts the asks with a parent value from about 66% to 85% or more, and cuts a further 2-5% off the time to depth
  against b1, with the theme total level within noise.

## 2026-11-07 22:30 — LAZY EVAL: research supplement, step 0 / 0b probes, the first build (LAZY_V2, 86fe007); queue #177 overnight

The retune closed on gen 7 (#176), so close-out step 4 began. Owner 11-07: lazy eval is infrastructure for search v2, judged "not
harmful", not live or die (memory `lazy-eval-is-infrastructure-for-search-v2`). Research supplement on the classic HCE engines
(Crafty, Toga II, IvanHoe, Gull, Fruit, Arasan, Texel, SF's history) in `dev_notes/archive/speed/LAZY-EVAL-RESEARCH-2026-10-30.md` §1b:
window-aware lazy eval exists, two checkpoints were found independently, IvanHoe estimates from the parent's positional value.

**Step 0 (probe build `-DLAZY_PROBE`, depth 10, WAC / STS300 / ksattack / 400 game positions, 4.8M sampled evals; reader
`diagnostics/_lazy_probe_read.py`, rows `E:\chess_data\lazy\`).** The stages partition the total on every row. The gap between the
full eval and its cheap part (material, PST, bishop pair, Kaufman, narrow classes): median 0.8 pawns, p99 4.8. A position-only exit
at SF11's ~8 pawns fires on 17% of evals and changes the site's decision on 5.8% of its fires. A window-aware exit (the cheap part
clears the site's bound by M) does better at every fire rate: M = 3 pawns with guards fires on 33%, 2.8 decision changes per 1000
evals. What the misses carry: 2+ enemy pieces near a king (five times the gap tail), PV windows (2.3x), advanced passers (1.6x),
endgames; king safety and mobility are most of the gap on them.

**Step 0b, IvanHoe's estimate (the cheap part + the parent's positional part, matched by the position one ply back):** gap median
0.35, p90 1.2, p99 2.6 pawns, half the cheap part's. M = 1.5 pawns with guards fires on 33% at 0.67 changes per 1000; M = 2 pawns
without guards 36% at 0.31. Parent known on 66% of evals (cache hits included through a side table).

**The first build, `LAZY_V2` (bitmask of sites, default 0 = byte-identical; bench 246 / 36,509,830 both ways).** The qsearch stand-pat
cutoff, the reverse futility prune and the futility prune of a child may take the eval's estimate, on their cut side only, so a lazy
value is returned as the site's bound and nothing is searched under it. Estimate: cheap part + parent's positional part (M
`LAZY_V2_M` 1500), else the cheap part alone (`LAZY_V2_M_CHEAP` 3000). Guards `LAZY_V2_GUARDS` 7 (crowded king, PV, advanced passer).
Lazy values are never cached; the eval cache entry carries each position's positional part in its padding. Depth 10, same binary,
pinned, off / on:

| set | solved | time to depth | nps | lazy returns |
|---|---|---|---|---|
| WAC | 246 / 245 | −0.2% | +2.4% | 46% of asked evals |
| STS300 | 157 / 174 | −12.2% | +5.6% | 37% |
| ksattack | 120 / 122 | −8.8% | +3.4% | 39% |
| 400 game positions | 171 / 179 | −6.9% | +8.8% | 36% |

**Critical-situation test (owner 11-07), 18 Lichess theme suites x 200 (rating 1800-2800; `diagnostics/_build_theme_suites.py`,
`E:\chess_data\puzzles\themes\`), depth 10:** 3,282 → 3,275 solved (−7 of 3,600), time −12.7%. No theme moves more than 3 of 200
(noise about ±7). Sacrifice −2, sacrifice_long −2, attraction −3, exposedKing −3 lean the way the owner worried about, within noise;
kingsideAttack +2, defensiveMove +3; mateIn2-5 0 / +1 / −1 / 0 with mateIn4 and mateIn5 28-29% faster. Table
`E:\chess_data\lazy\themes_d10\table.txt`.

**Queue #177 (`selfplay/_queue_177.sh`, log `E:\chess_data\q177.log`), from 00:45 on 11-08:** fingerprints, pinned time to depth,
2,000 timed games at 10+0.1 lazy on vs off on the same binary, then the 20 suites at equal time (0.25 s per move). Registered: keep and
develop at ≥ −1σ, a gain only at +2σ; a theme moving more than 14 of 200 is flagged. Prediction +5 to +15, z 0.5-2.

## 2026-11-07 19:45 — Queue #176: the d7 regret ruler FAILS on the retune arms (the two arms that lost games read best on both sets)

Base gen 6.7, d7, 3 workers, 18:25-19:40. Statistic as registered: each arm's win% of changed moves minus a neutral arm's, on the
positions both changed, averaged over the three nulls (`ASPIRATION_DELTA=300`, `=800`, `EVAL_NOISE_SIGMA=30`). Games are vs gen 6.7 at 50k
nodes, 2,000 g each (S 4,000).

| arm | games at 50k | set 1, 15,000 pos (null spread) | set 2, 11,940 pos (null spread) |
|---|---|---|---|
| S (gen 7) | +15.4 (+33.5 at 200k, +16.0 timed) | +0.5 (1.0) | −0.1 (1.1) |
| cr1 | +13.6 | +1.3 (1.0) | +0.4 (1.2) |
| cr2 | +17.4 | +0.8 (1.5) | +0.3 (0.3) |
| all2 | +2.3 | +0.8 (1.4) | +0.0 (0.6) |
| all0 | −9.4 | **+1.5** (1.2) | **+0.6** (0.4) |
| cr3 | −13.7 | **+1.4** (1.2) | **+1.0** (0.6) |

**Verdict by the registered rule: FAIL.** all0 and cr3 are in the top half on both sets; they are the top two on both. PASS needed S, cr1
and cr2 above both of them. Prediction was unresolved 60%, pass 25%, fail 15%.
- The order repeats on the two disjoint sets (cr3 and all0 first two, cr1 third, cr2 fourth, all2 and S last two), so the ruler reads
  something stable, but not what the games read. The size of the inversion is small: bottom-group mean minus top-group mean is +0.58 pp
  (set 1) and +0.60 pp (set 2), about one null spread. The robust part is that a 25-30 Elo gap between the groups is invisible to it.
- 11 of 12 arm reads are ≥ 0 and the arms change more moves than the nulls (35-37% against 31-33%): the ruler sees that a retune changes
  moves without making them worse, and cannot say which retune is better.
- The unpaired win% does not rank them either and disagrees between the sets (set 1: cr1 51.8% first, S 50.0% last; set 2: S 51.1% first).
- Same shape as the corpus error (#174): all0, the most accurate arm there, also leads here. Two fixed-position proxies favour arms that
  play worse. Why is not tested.

⇒ **Stage 3 with d7 regret as its objective is not viable**: it cannot choose among arms this close. The retune arc closes on gen 7 (arm S)
unless the owner wants a different stage 3 objective. Next in the close-out order: lazy eval, then the margins re-sweep with corrhist
(`CORR2_*`) swept inside it. Dumps in `E:\chess_data\q176\`.

**UI note, the STANDARD preset's 45 s moves (owner games 11-07), explained from the code.** No limit in `go` ⇒ the preset's legacy rule:
another iteration starts whenever the last one took ≤ `MOVE_TIMES[d]` (6.0 s from d8; `search_engine.h` STANDARD), and 45 s is the hard
cut. When the started iteration runs past 45 s it is cut and its work discarded (`TM_PARTIAL` = 0; mode 1 failed its 10-25 judge and is
parked until search v2), so the last completed iteration's move is played. `info` lines print only at an iteration's end, so the UI shows
that iteration's nodes (1.4-7 s worth). An iteration that runs that long is often one where the previous best move is failing, so the
discarded work is the deeper look at a critical move. The clock route (`clock=` in the UI, `TM_MODE` 1) has the 1.75× start rule and the
score-drop scale, and rarely starts an iteration it cannot finish.

## 2026-11-07 17:35 — STAGE 2 CLOSED at 200k nodes (#173): S +33.5, cr2 +1.7; gen 7's pinned bench (#175); queue #176 registered (the d7 ruler on known arms)

**#173's afternoon leg, 200k-node self-play vs gen 6.7 (both arms as knobs on `g67pgo`), 2,000 g each:**

| arm | chunks (500 g) | pooled | W / L / D |
|---|---|---|---|
| **S (gen 7)** | +33.5, +28.6, +35.6, +36.3 | **+33.5 (+20.4 … +46.6)**, 54.8% | 861 / 669 / 470 |
| cr2 (stage 2, critical rows 0.5) | +2.1, −17.4, +22.3, −0.0 | **+1.7 (−11.6 … +15.1)**, 50.2% | 798 / 788 / 414 |

⇒ **Stage 2's first pass is closed with no winner; S stays.** cr2 was level with S at 50k (+17.4 vs +15.4) and is 32 behind it at 200k,
about 3.3σ. The held-out critical moves gave no arm a 2σ edge over S either. Extra weight on critical rows inside the same fit does not
become Elo. S's gain at 200k (+33.5) is above its timed (+16.0) and 50k (+15.4) reads. Timed 10+0.1 searches more nodes per move
(about 357k) than 200k, so this is not a clean rise with depth. The three reads agree that gen 7 is ahead at every budget tried.
Error vs games, the whole stage: on the 1,722 gated quiet rows (win% MSE, Lichess formula, gen 6.7 = 89.13) the order is all0 −1.53% ·
all2 −1.49% · cr1 −1.47% · cr2 −1.37% · N −1.35% · **S −1.31%** · cr3 −1.01%. The arm that plays best has one of the smallest error gains
(`corpus-fit-is-anti-correlated-with-elo`, once more).

**#175 step 3, the pinned UCI bench** (WAC d10, `taskset -c 5`, gen 6.7 and gen 7 production binaries alternating × 6, quiet box,
16:33-16:39): gen 6.7 fastest 27.56 s / 1,337,679 nps, median 27.74 s · **gen 7 fastest 27.32 s / 1,336,214 nps, median 27.59 s**.
Nps level (−0.1%); gen 7 is 0.5-0.8% faster to fixed depth, from its 0.95% fewer nodes. Last run of each pair slower (29.2 / 28.9 s),
both arms alike. QUEUE 175 DONE.

**Box note:** OneDrive was found stopped since ~10-22 with its Lists-sync engine writing ~110 GB of unrotated logs on C:. The logs were
deleted at 14:05 (C: 21 → 132 GB). The machine policy `DisableNucleusSync` = 1 did not stop the loop on OneDrive 26.195, and the restarted
catch-up loaded about 3 cores. OneDrive has been quit since 15:31 (owner), so no Windows-side load was present in #175's bench.
`selfplay/machine_health.ps1` now checks this at each handoff.

**Queue #176 registered (held; owner playing UI games first): does the d7 move-regret ruler rank the retune arms the way the games did?**
Base gen 6.7; arms S, cr1, cr2, cr3, all0, all2 with known game results, and three neutral arms (`ASPIRATION_DELTA=300`, `=800`,
`EVAL_NOISE_SIGMA=30`); both disjoint game sets, d7, then each arm against the nulls on the positions both changed (`_paired_null.py`).
PASS: on both sets S, cr1, cr2 all read above all0 and cr3 by more than the nulls' spread. FAIL: all0 or cr3 in the top half on both.
Otherwise UNRESOLVED. Prediction: unresolved 60%, pass 25%, fail 15%. Stage 3's design depends on it. `_ks_footprint_regret.py` now writes
one `DUMP` file per arm when several arms share a run (it kept only the last); one arm keeps the path as given.

## 2026-11-07 10:25 — GEN 7 SHIPPED (arm S); more rows are a ghost (#170); stage 2 at 50k (#173); all-rows refit and error scoreboard (#174)

**#171, the registered timed read (S pooled with #167, bar +2σ): +16.0 (+6.2 … +25.8) over 4,000 g at 10+0.1**, z 3.20, pentanomial
[306, 275, 722, 323, 374]; #171's own 2,000 g ≈ +21. Per engine: nps 1,493,327 vs 1,494,108, depth 11.4 both, nodes per move 356,581 vs
360,204. No crash dumps. With SF18 @ 1,100 −0.90 pp ± 4.88 and Mediocre (#167), S meets the whole ship rule. **Owner 11-07 ~10:10: ship.**

**Gen 7 = gen 6.7 + S's tables** compiled in `ship_tables_v5.h` (`*_SHIP7_*`, from `_ship_tables_gen.py GEN=7`), `V2_SHIP_GEN` 7 by default
with S's piece values; commit 65dab69, queue #175. Fingerprints on `chess_engine_uci_g7pgo` (profile `/mnt/e/chess_data/pgo_g7`):
default **246 / 36,509,830** == S's file knobs on gen 7 == S's file knobs on gen 6.7 · `V2_SHIP_GEN=6` 251 / 36,859,850 (gen 6.7) ·
`=5` 258 / 47,689,586 · v1 250 / 35,310,775. Id "AlphaUX (v2 gen 7)". Production `chess_engine_uci` == `g7pgo` (installed 10:23); gen 6.7
stays as `g67pgo`. Cython module rebuilt 10:54 (gen 6.7's .so backed up in `pgo_g7/`): shipped 246 / 36,509,830 / 3.783,
`V2_SHIP_GEN=6` 251 / 36,859,850 / 3.812, v1 250 / 35,310,778 / 3.784. ⚠️ `_retune_export.py` (`ship_gen`, `SHIP_VALUES`,
`ship_kauf`) knows gens ≤ 3 only: gen-6.7-based work sets `V2_SHIP_GEN=6`; add gen 7 before any fit on a gen 7 base.

**#170, does more data help (registered read): no, a ghost.** 50k nodes vs gen 6.7, 4,000 g each: S × 2 +7.8 (−1.6 … +17.2), S × 4
+5.3 (−4.4 … +15.0). S × 4 − quarters = −1.9 (bar for "data matters" ≥ +12), S × 2 − halves = −0.9 (≥ +6). The rise with rows in #168
(+7.2 / +8.7 / +15.4) followed the falling stress share, not the row count. No arm beats S by +14, so the stress share stays at S's.

**#174, refit on every labelled row + A2's d10 scores (`corpus_v5`), and the WDL error scoreboard** (5,988 held-out quiet own-play
rows, SF18 d14 WDL, calibrated, paired vs gen 6.7; games at 50k vs gen 6.7):

| arm | static | d10 | games (95% half-width ≈ 14 at 2,000 g) |
|---|---|---|---|
| S | 372.3 (−3.1%) | 197.6 (−1.9%) | +15.4 (4,000 g) |
| cr2 (critical rows 0.5) | 375.8 (−2.2%) | 196.2 (−2.5%) | +17.4 |
| cr1 (own critical × 3) | 373.2 (−2.9%) | 196.5 (−2.4%) | +13.6 |
| all2 | 373.9 (−2.7%) | 197.3 (−2.1%) | +2.3 |
| all0 (S recipe, all rows) | 372.1 (−3.1%) | 193.7 (−3.7%) | −9.4 |
| cr3 (critical rows 1) | 380.4 (−1.0%) | 198.7 (−1.2%) | −13.7 |
| gen 6.7 / SF11 | 384.2 / 334.9 | 201.3 | — |

Neither error column tracks the games: all0 is the most accurate on both and about 2.9σ below S in play (`corpus-fit-is-anti-correlated-
with-elo` again). With #170 the "more rows" line is closed: no static gain (all0 = S) and no Elo.

**#173, stage 2 at 50k, 2,000 g each vs gen 6.7:** cr1 +13.6 (+0.1 … +27.0), cr2 +17.4 (+3.8 … +31.1), cr3 −13.7 (−27.3 … −0.2); none
beats S's +15.4 by the +10 screen, so the afternoon is 200k-node self-play of S and cr2 (no chunk after 17:00). STS full d10 / STS300 @
249k: cr1 9,845 / 2,052 · cr2 9,930 / 2,008 · cr3 9,862 / 1,851 (gen 6.7 9,830 / 1,928, S 10,006 / 1,890; no bar).
**Held-out critical moves: my bug.** The queue fed `CR_hold.csv` to `_depth_residual_pass.py`, which keeps only rows with `best_cp`, so
every arm got 0 rows and the 07:30 read showed gen 6.7 alone (24.73% missed; sacrifice 30.4%, quiet 25.6%, check 28.5%, evasion 9.4%).
Redone 09:50-10:50 on a copy with `best_cp` added (`CR_hold_bc.csv`, scratch `hold_fix.sh`, log `E:\chess_data\holdfix.log`).
**Registered moves read (bar: miss rate below S's by 2σ of the paired difference): no arm passes.** 11,628 held-out critical rows, d10:

| arm | miss% | vs S (pp, z) | puzzles vs S | own games vs S | regret vs S |
|---|---|---|---|---|---|
| gen 6.7 | 24.73 | +0.23 ± 0.30 (+0.8) | +0.57 (+1.7) | −0.45 | +0.154 ± 0.077 |
| **S** | 24.50 | — | — | — | — |
| cr1 | 24.48 | −0.03 ± 0.28 (−0.1) | +0.24 | −0.74 | +0.091 ± 0.070 |
| cr2 | 24.14 | −0.36 ± 0.30 (−1.2) | 0.00 | −1.19 (−1.6) | −0.018 ± 0.076 |
| cr3 | 23.95 | −0.55 ± 0.31 (−1.8) | −0.68 (−2.1) | −0.41 | −0.165 ± 0.078 |

The miss rate falls with the dose of critical rows, inside the registered expectation (under 1 pp at 0.5), and mostly on puzzles, the
source the new rows come from; at dose 1 (cr3) the games fall to −13.7 and the average error rises. Per class, cr1 misses more
sacrifices (+1.77 ± 0.48, z +3.7: own-play critical × 3 pushes against sacrifices) and cr2 fewer check choices (−4.48 ± 1.66 on 513
rows, one of ~20 cells). S itself carries ≈ 2σ less regret than gen 6.7 on these rows (−0.154 ± 0.077). Stage 2's first pass gives at
best cr2 as a near-equal of S (games +17.4 vs +15.4, d10 error −2.5% vs −1.9%, static −2.2% vs −3.1%); the 200k-node games decide it.

**Predictions of 00:35 vs results:** S timed +16.0 (predicted best arm +10 … +20); static WDL error −3.1% (−3 to −4%).

## 2026-11-06 22:00 — QUEUE #168 GAMES and #172 DATA: S +15.4 at 50k on 4,000 fresh g; 46,627 critical rows; queue #173 built for stage 2

**#168, 50k nodes vs gen 6.7, fresh seeds, disjoint tables of each size:**

| level | tables | games | Elo (95%) |
|---|---|---|---|
| 25% of own-play rows | lc1 +13.2, lc2 +14.3, lc3 −5.9 (lc0 dropped by closure) | 3,000 | +7.2 (−3.6 … +18.0) |
| 50% | lc4 +13.7, lc5 +3.6 | 4,000 | +8.7 (−0.9 … +18.3) |
| 100% | S | 4,000 | **+15.4 (+5.6 … +25.2)** |

Not a verdict on rows: each smaller level also has a larger stress share, so the read waits for #170 (S × 2, S × 4), registered in its header. S replicates its 50k screen (+17.6) on seeds it was not selected on. Its timed result (+11.1 on 2,000 g) stays the bar that counts; #171 adds 2,000 more.

**#172, critical data.** 87,638 of 87,639 positions labelled (SF18 d14, K=4). One shard stopped at 18:39 for over 3 h on `8/p7/8/1P6/2b5/p2k4/8/K7 b - - 10 63` (depth 11 after 30 s and 75M nodes). The position is dropped; the shard's remaining 5,984 rows were labelled by a capped process and its Stockfish was stopped by hand. `_build_regret_set.py` now takes `MAX_S=`. Critical: 46,627 (puzzles 40,319 = 67.2%: quiet 22,079, sacrifice 11,004, evasion 6,384, check 852; collapses 6,308). Puzzle sacrifices need no cap (8,822 training rows against 17,657 quiet).

**Queue #173**, registered in its header: stage 2 first pass. Own-play critical rows × 3, new rows at 0, 0.5, 1 and 3, a check arm that must reproduce the base fit, an accuracy curve at 25 / 50 / 100% of the new rows; gates; 2,000 g each at 50k; d10 moves on 11,628 held-out critical rows; STS as judge, never trained on. An arm that beats the base's level by +10 at 50k gets timed games on the afternoon of 11-07 (owner's one-day exception); otherwise 200k-node self-play. Fits and gates run overnight beside #170.

**Correction to #173's registered accuracy curve, written 23:41 before `crlc50` was read:** cr3 at 25 / 50 / 100% of the new rows changes their share of the loss as well as their count, the same confound #168 had. The fair read of "do more critical rows help" is `crlc50` against `cr2`: equal weight in the loss, half the rows. If `cr2` beats `crlc50` on depth hold CRP by at least 10% of its gain, more rows help; otherwise it is the share that matters.

**Predictions, written 11-07 00:35, before any stage 2 game (rough, for checking later).** Average WDL static error stays near −3% vs gen 6.7, −3 to −4% after further tuning rounds with the current terms. Best retune arm: +10 to +20 in self-play, 0 to +15 vs other engines. Margins re-sweep on that eval: +10 to +25 in self-play. Together +20 to +45 in self-play, in line with the 10-30 forecast for the rest of the eval leg (+15 to +40; EVAL-TRANSITION-ITEMS §3). The gap to SF11 is not closable by tuning alone, but the cause is the form of existing terms and missing endgame knowledge, not absent SF11 terms (10-30 audit), and the endgame fixes tried so far gained accuracy without Elo (caps, damp), so the gap's closure is not a safe source of Elo either. Bases: S's +15.4 / +11.1 / SF18 −0.9 pp; threats plus `RFP_MARGIN` 1000 → 600, about +66 over 2,000 g (#115, #116); the 09-06 crank (SF11's eval at RFP 400: −40% nodes); +71 ± 30 for +31.6% nps (10-23).

**Tool bug found by the dry run:** a crc32 split of the puzzles is clustered (a "25%" sample kept 87%), because the puzzles were chosen by lowest crc32 and crc32 is linear. The split uses md5.

## 2026-11-06 16:12 — QUEUE #169: THE EVAL BENCH REPORT, retune arm S vs gen 6.7 (template #117; a read, not a gate)

| measure | gen 6.7 | **arm S** | reference |
|---|---|---|---|
| static WDL MSE, calibrated (5,988 rows, all in val) | 384.2 | **372.3** (−11.9 ± 2.0, −3.1%, paired) | SF11 334.9 · v1 566.2 |
| … by stage mg / mgl / egl / eg | 577 / 391 / 276 / 292 | **560 / 377 / 273 / 278** | SF11 538 / 362 / 230 / 209 |
| static win% MSE, same rows, cp label, calibrated | 103.8 | **100.0** (−3.8 ± 0.5, −3.7%) | SF11 111.5 |
| d10 WDL MSE, calibrated | 201.3 (gen 6.4 209.9) | **197.6** (−3.7 ± 2.4, −1.9%, ≈ 1.5σ) | v1 320.7 |
| … by stage | 236 / 190 / 160 / 219 | 228 / 183 / 161 / 219 | |
| static ladder, own-play (3,000 rows, not in corpus_v3) | 147.48 | 147.75 | SF11 151.41 · SF15.1c 192.35 · SF15.1n 72.76 · SF18 61.93 |
| static ladder, diverse (1.3% in train) | 107.68 | 106.01 | SF11 95.26 · SF15.1c 139.20 · SF15.1n 61.61 · SF18 68.85 |
| full STS d10 (15,000) | 9,830 | **10,006** | — |
| STS300 d10 | 2,018 | 1,951 | SF11 1,983 (reproduced) |
| STS300 @ 249,014 nodes | 1,928 | 1,890 | SF1.1 1,991 · SF11 2,374 · SF18 2,605 |
| WAC @ 249,014 nodes | 250 | 247 | SF11 266 · SF18 269 |
| WAC d10 (solved / nodes / EBF) | 251 / 36,859,850 / 3.812 | 246 / 36,509,830 / 3.783 | |

- **Gen 6.7's ladder reproduces gen 6.4's** (147.5 and 107.7), as it should: only search changed in between. Harness check good.
- ★ **The static gain is real where the fit aimed it, and sits mostly in the middlegame.** The WDL gap to SF11 closes 24% (49.3 → 37.4): mg 39 → 22, mgl 29 → 16, but egl 46 → 43 and eg 83 → 69. The endgame half
  still carries the gap ([[the-remaining-eval-gap-is-endgame-structural]]). The own-play ladder is flat (+0.27), on a mix that is not only quiet rows.
- **The depth read is weaker than the static one** (−1.9% at about 1.5σ, raw +0.7%), and the benches are mixed: full STS +176, STS300 −67 at d10 and −38 at equal nodes, WAC −3 at equal nodes. STS300 is the smaller set,
  and full STS was not run at equal nodes. No alarm, no verdict; games decide.

## 2026-11-06 15:25 — QUEUE #168 FITS (games not read): the accuracy curve is flatter under recipe S, and rows and stress share are confounded, so #170 adds the control
- **Check on the new path:** the full-set arm reproduces `fit_hybrid_v3s.npz` exactly (max |d| 0.000 mp over 1,039 cells).
- **Accuracy by size, recipe S, averaged over non-overlapping tables (25% four, 50% two):** depth all **−2.29 / −2.63 / −2.86**, static all −2.60 /
  −2.94 / −3.04. The last doubling gives 0.23 of 2.86 = **8%, under the registered 10%** (static 3.5%). N's curve gave 17% (−1.81 / −2.33 / −2.81),
  and that is what I told the owner: its early points are low because N has less stress data to lean on when own-play is scarce. The earlier
  extrapolation (−3.4% at 733k positions, −3.7% at 1.03M, at 0.5 per doubling) was too high: at most 0.23 per doubling gives about −3.1 / −3.2.
- ☠️ **Rows and stress share are confounded in #168.** The stress rows stay while own-play shrinks, so a quarter table has 4× S's stress share. All five
  stress holds worsen steadily as own-play grows: static VAR −2.54 / −1.42 / −0.58 · VARG −2.69 / −2.23 / −1.82 · ODDS −2.44 / −2.33 / −2.13 · KP +0.38 / +1.30 /
  +1.78 · STRIP +0.05 / +0.96 / +1.41. So level(100%) − level(25%) cannot read rows alone. **Queue #170** (after #168's games): S ×2 and S ×4, all rows with
  the stress weight raised to the halves' and quarters' share. The rows read becomes S ×4 − quarters and S ×2 − halves; S vs S ×2 vs S ×4 reads stress share
  by itself, at no data cost. Changed before any #168 game was read.
- **Gates:** lc0 (a quarter) dropped by the closure gate (predicted −0.39%, engine −0.24%, 61% against the 70% bar; residual fine, a small denominator), not
  rescued, so the 25% level is 3 tables and 3,000 g. It had the smallest predicted gain, so dropping it can only lift the 25% level. The others pass, symmetry 0.
- **Table noise:** a quarter table sits 15-18 mp rms from the full fit, a half 11 mp, S's whole move is 26.6 mp. By 1/n scaling about 10 mp rms of S's move is
  sampling noise (about 15% of its variance).
- **WAC is scatter here:** the five passing tables solve 244-252 from near-identical accuracy, so S's 246 and N's 242 say nothing by themselves.

## 2026-11-06 14:53 — QUEUE #167 READ: retune arm S +11.1 (−2.7 … +25.0) at 10+0.1, z ≈ 1.57 — SF18 and Mediocre pass, self-play misses +2σ, not shipped so far
- **Timed self-play, 10+0.1 UHO, S vs gen 6.7 on `g67pgo`, fresh seeds 167111-167114, 2,000 g: +11.1 (−2.7 … +25.0)**, chunks +30.0 / −4.2 /
  +30.7 / −11.8, pentanomial [160, 138, 360, 162, 180], 0 forfeits, 0 stalls. Inside the registered +0 … +20, under the ship rule's +2σ
  (about +14) by about 3 Elo.
- **SF18 @ 1,100, fresh seed 1671, 500 g paired: gen 6.7 61.0%, S 60.1%, −0.90 pp ± 4.88, z −0.36**: passes (> −1σ).
- **Mediocre 0.5 at 10+0.1, seed 1671, 300 g each: S 86.0%, +315 vs gen 6.7 81.8%, +261**: passes (not negative; about +54, inside its noise).
- **Speed:** real-play nps 1,462,927 vs 1,463,380, depth 11.3 both. Pinned bench, 3 rounds: ctl 1.33M (one disturbed run at 1.24M), arm 1.32-1.34M on
  its own tree. The tables cost nothing.

## 2026-11-06 04:15 — QUEUES #164-#166 FIRST READ: corpus v3 built, both retune arms through the gates, `TM_LOWCLOCK` revoked, d18 labels not needed
- **`TM_LOWCLOCK` REVOKED by its replicate (default stays 0, no gen 6.8).** Fresh seeds 165111-165114, 800 g 10+0: **+3.5 (−17.0 …
  +24.0)**, chunks +5.2 / +19.1 / +10.4 / −20.9, pentanomial [52, 70, 154, 66, 58], 0 forfeits either side. Pooled with #159 over
  1,600 g: **+11.9 (−2.1 … +26.0), z ≈ 1.66**, under the registered "stays ≥ +2σ". Mediocre 0.5 at 10+0 (seed 1651, 300 g each): on
  80.0%, +240.8 vs off 82.8%, +273.4, 0 forfeits by ours in either, so the second check ("not negative") reads negative too, at
  about −1σ. A real effect of around +10 is not excluded, but neither check passes. The first read was on the bar and regressed.
- **Label noise: SF18 d14 vs d18 on 10,000 positions** (2,500 per stage, all joined). Win% MSE between the two labels: mg 4.1 · mgl
  7.6 · egl 10.1 · eg 26.2 · all 12.0; best move the same on 75.6 / 69.1 / 64.2 / 55.8%. Out-of-fold ridge (5 folds by game, 632
  feature columns of gen 6.7) on win%(d18) − win%(d14): **+19% looks predictable (eg +23%) but it is all SCALE.** One number,
  the d14 win% deviation from 50, explains +30.7% (eg +43.2%), and the features explain +0.6% after it (eg −0.0%, mg −0.4%). Depth
  makes the same winner more decisive: slope +2.9% mg, +5.0% mgl, +6.3% egl, +8.9% eg; level positions barely move. ⇒ **Do not
  relabel at d18**; what is left is unpredictable noise, which more rows average down. Bound: 10k rows cannot see structure below
  roughly 1% of that MSE. Open, parked: the slope differs by stage, so d14 slightly under-scales endgames against middlegames.
  Worth a look only if the stage balance of the eval ever becomes the question.
- **corpus_v3:** identity check passed (default assembler output byte-identical, 1,053,423 rows); adds EGX 58,646 · CUR 38,813 ·
  VARG 19,935 · ODDS 7,990 · STRIP 12,000 and the ours1105 d10 pass, complete on A, GAUNT, EGX, CUR, VARG, ODDS, STRIP (A2 runs now, V1
  / KP / VAR have none). CUR is much more level than A (31.1% vs 18.9% in the level band; 21.8% vs 38.7% in 4-15).
- **The fits (#166), recipe of gen 3 on corpus v3:** 779,074 rows × 1,047 columns, load 308 s, 2,000 it cap, 59-226 s, peak RSS 4.56 GB
  side by side. Held-out own-play games, win% MSE vs gen 6.7:

  | scope | N 25% | N 50% | **N 100%** | **S** |
  |---|---|---|---|---|
  | static all | −2.02 | −2.52 | **−2.96** | **−3.04** |
  | depth all | −1.81 | −2.33 | **−2.81** | **−2.86** |
  | depth mg / mgl | −4.79 / −2.87 | −4.96 / −3.30 | −5.46 / −4.28 | −5.34 / −4.10 |
  | depth egl / eg | +1.20 / −1.38 | +0.34 / −1.95 | −0.13 / −2.32 | −0.21 / −2.49 |
  | depth val CUR / EGX / GAUNT | | | −2.17 / −2.98 / −6.58 | −2.32 / −3.16 / −6.48 |
  | static hold KP / VAR | | | +1.69 / −0.54 | +1.78 / −0.58 |
  | static hold VARG / ODDS / STRIP | | | −0.66 / −1.17 / +1.84 | −1.82 / −2.13 / +1.41 |

  **Predictions against the read so far.** Learning curve: 50% → 100% moves "depth all" by 0.48 of 2.81 = 17% of the gain, over the
  registered 10%, so on this statistic more depth rows still help; A2's pass is worth finishing. S: not worse on normal play, better
  on all three new holds, as registered. But [[real-d10-accuracy-gains-did-not-become-elo]] stands: none of this is Elo. GAUNT moves
  about three times as much as CUR, a question for later (positions a stronger opponent steers us into are misjudged more). The
  depth target gains almost nothing on egl.
- **Gates, both arms pass.** Closure: N engine −1.35% vs predicted −1.34%; S −1.31% vs −1.35% (residual median 4.5 / 3.3 mp, signed
  mean −0.09 / −0.19 mp). Symmetry 0 / 0 on both. UCI == Cython on both. Largest cell moves ~100-136 mp; rms ~18 cp on the eval.
  Values relative to gen 3: R mg −142 / −128 vs −136, R eg +135 vs +127, Q eg −82 / −83 vs −68, B eg −81 / −91 vs −64, N eg −46 / −45
  vs −70, pawn mg +20.
- ⚠️ **Bench: N 242 / 40,663,661 · S 246 / 36,509,830, against 251 / 36,859,850.** WAC −9 and −5 would be the largest fall of any shipped
  retune (gens 2 and 3 gained 2 and 3). WAC does not rank strength and gen 6.4 lost 7 while gaining Elo, so this is a thing to watch in
  the games, not a verdict.
- Timed legs took 2 h, not the 3.5 h planned, so the fits ran at 04:00.
- **The screen, 50k nodes vs gen 6.7, 2,000 g each, UHO, 0 warnings, 0 stalls: S +17.6 (+4.0 … +31.2), z ≈ 2.5,** chunks +33.5 / +21.6 /
  +16.0 / −0.7, pentanomial [144, 136, 377, 161, 182]. **N −5.6 (−19.2 … +8.1)**, chunks −4.2 / −9.7 / −6.3 / −2.1, pentanomial [167, 161,
  364, 153, 155]. Registered N +0 … +20: the point estimate is under it. Registered S within ±10 of N on normal-play val: yes (S is
  0.05-0.08 better), yet S − N in games is **+23 ± 10, z ≈ 2.4**. Two readings, not separated: the stress slices (5% of the depth
  target, 2.5% of the static) teach something own-play val cannot see, or near-equal tables differ by this much anyway (true candidate
  spread ~16 Elo, `games-harness-null`). The difference is a real property of these tables either way, so S goes to the timed check;
  a same-recipe fit on another sampling seed would separate the two readings if that ever matters. 50k is well below play depth, and
  K1p's +41 at 50k became −11 at 250k (`fit-data-depth-must-match-play-depth`), so this is a screen and nothing more.
- **Next, queue #167 (started 06:18):** SF18 @ 1,100 on fresh seed 1671 (gen 6.7 and S, beside the A2 pass), then A2 pauses for timed
  self-play 10+0.1, 2,000 g on fresh seeds, and Mediocre 300 g each, then A2 resumes until 20:00. Registered in the script.

## 2026-11-05 14:07 — QUEUE #159 READ: `TM_LOWCLOCK` +20.4 (+1.1 … +39.9) at 10+0, z ≈ 2.06 — passes the narrow-item bar, at its edge
- **The gap** (TIME-MANAGER-RESEARCH 10-25, "known gap"): `left = rem + inc·(h−1) − overhead·(2+h)` with h = 50 and the 30 ms
  Move Overhead reserves 1.56 s, so in sudden death with about 1-3 s left the allocation collapses to the 10 ms floor and the move
  is played after the first iteration. **`TM_LOWCLOCK=1`**: `left = max(left, rem / 2)` (the same idea as Stockfish shrinking its
  horizon under 1 s, in a form that scales with Move Overhead). With an increment above ~32 ms the reserve is already negative,
  so every increment game is unchanged by construction. Commit e628d2c, default 0; plain build `chess_engine_uci_tmlc`, bench 251
  / 36,859,850 (the clock rule is not in the bench).
- **Probe** (middlegame FEN, no increment): 3,000 ms left depth 5 → **7**; 1,500 ms depth 3 → **5**; 800 ms depth 3 both.
- **Self-play 10+0 UHO, arm vs ctl on the same binary, seeds 159111-159114: +20.4 (+1.1 … +39.9), 800 g**, chunks +15.7 / +19.1 /
  +5.2 / +41.9, pentanomial [41, 55, 177, 70, 57], **0 time forfeits on either side**, 0 disconnects; depth 10.1 vs 9.9, mean
  0.116 vs 0.114 s per move. Registered +0 … +30: inside. Narrow-item rule (≥ +2σ where it fires, unchanged elsewhere): passes at
  z ≈ 2.06, on the bar. A fresh-seed replicate before the ship, per the usual practice for a positive item (it can only revoke).

## 🚢 2026-11-05 ~10:05 — GEN 6.7 INSTALLED (owner): gen 6.5 + `ENABLE_TT_FLAG_FIX`; the mate bundle (gen 6.6) is not kept
- **Change:** the shipped preset turns `ENABLE_TT_FLAG_FIX` on (the TT bound flag of a PVS re-search is computed against the
  window actually searched; read again after the preset, so `ENABLE_TT_FLAG_FIX=0` restores gen 6.5) and no longer sets
  `FIX_TT_MATE` / `FIX_MDP` / `ENABLE_NULL_MATE_CLAMP`. v1 unchanged. Id "AlphaUX (v2 gen 6.7)". Commit 597efbb, queue #157.
- **Ship evidence (all three legs):** self-play +23.3 (+10.1 … +36.6) on gen 6.6 over 2,000 g, +13.9 (−18.4 … +46.4) on gen 6.5
  over 400 g, and on the production binaries (#157, gen 6.7 vs gen 6.5's `f15pgo`, seeds 157111-157112) **+24.4 (−4.8 … +53.9)**,
  400 g, pentanomial [27, 19, 87, 33, 34]. Inverse-variance pooled over the three: ≈ +22.3 ± 5.8 (z ≈ 3.9; mixed bases, a
  summary, not a test). SF18 @ 1,100: +0.50 pp on 6.6, +0.30 pp on 6.5. Mediocre 0.5 at 10+0.1 (#156, seed 1432): **81.7%, +259.5
  (+216.2 … +311.0)** on 300 g vs gen 6.5's 79.6%, +236.8 (#143, 400 g); the one time forfeit was Mediocre's.
- **Fingerprints on `chess_engine_uci_g67pgo`** (profile `/mnt/e/chess_data/pgo_g67`): default **251 / 36,859,850 / 3.812** ·
  `ENABLE_TT_FLAG_FIX=0` 252 / 36,960,934 (gen 6.5) · + mate bundle 249 / 38,002,371 · bundle on, flag fix 0 252 / 39,257,155 (gen
  6.6) · gen 6.4 knobs 249 / 36,991,901 · `V2_SHIP_GEN=5` 258 / 47,689,586 · v1 250 / 35,310,778. Cython module rebuilt: shipped
  251 / 36,859,850 / 3.812, gen 6.5 knobs 252 / 36,960,934, v1 250 / 35,310,778. Production `chess_engine_uci` == `g67pgo`;
  backups `g66pgo` (gen 6.6) and `f15pgo` (gen 6.5).
- **Bench report and nps:** BASELINE_PERF gen 6.7 section (pinned bench level with gen 6.5, ≈ 7% faster to fixed depth than gen
  6.6; real play +1.3% nps vs gen 6.5's binary; STS300 @ 249k 1,928 vs 1,890).
- **Gen 6.6's mate bundle, parked:** self-play pooled ≈ −5.7 ± 7.0, SF18 −3.60 pp (z −1.43) and −3.40 pp with the flag fix on.
  Later, if mate handling comes back up: which of the three carries the SF18 cost, and whether it is the +6.2% nodes per depth
  (the SF18 gauntlet gives our side a fixed 250k nodes per move).

## 2026-11-05 09:12 — QUEUE #155 READ (the 2×2): the flag fix is neutral vs SF18 on both gens; the mate bundle's SF18 deficit stays
- **Liveness in the Cython module:** gen 6.6 + flag fix WAC d10 249 / 38,002,371 (== UCI); gen 6.5 + flag fix 251 / 36,859,850
  UCI == Cython. The gauntlet arms below ran what they claim.
- **SF18 @ 1,100 nodes, seed 1521, all four on the same openings (500 g each):**

  | | flag fix off | flag fix on | flag fix effect |
  |---|---|---|---|
  | gen 6.5 | 58.0% (#152) | 58.3% | +0.30 pp ± 4.94, z +0.12 |
  | gen 6.6 | 54.4% (#152) | 54.9% | +0.50 pp ± 5.02, z +0.20 (registered > −1σ: **passes**) |
  | mate-bundle effect | −3.60 pp ± 4.92, z −1.43 | −3.40 pp (6.6f vs 6.5f) | |

  Gen 6.6 + flag fix vs gen 6.5: −3.10 pp ± 4.98, z −1.22. **The hypothesis that the flag fix repairs the mate bundle is not
  supported**: the flag fix moves SF18 by the same ~0 on both gens, and the 6.6 family sits ~3.5 pp under the 6.5 family in
  both pairs. The two pairs share openings (one seed), so the second pair is not a full replicate, but its game noise is fresh
  (~330 of 500 games changed per pair): pooled, the bundle's SF18 cost is z ≈ −1.4 to −2.0 depending on how much the shared
  openings correlate the pairs.
- **Self-play, gen 6.5 + flag fix vs gen 6.5** (gen 6.6's binary, knobs both sides, seeds 155111-155112): **+13.9 (−18.4 …
  +46.4)**, 400 g, chunks +8.7 / +19.1, pentanomial [33, 29, 70, 25, 43], 0 disconnects / forfeits, nps 1,526,500 vs 1,517,311.
  Consistent with the +23.3 pooled on gen 6.6: the flag fix's self-play gain does not need the mate bundle.
- **Where the two candidates stand:**
  - `ENABLE_TT_FLAG_FIX`: self-play ≥ +2σ (2,000 g on 6.6), SF18 > −1σ on both gens. Mediocre (not negative) is the last leg,
    queue #156 (gen 6.5 + flag fix, 300 g, seed 1432 = #143's gen 6.5 opening order).
  - Mate bundle (gen 6.6): self-play pooled ≈ −5.7 ± 7.0 (passes), SF18 below the −1σ bar twice on one seed. On the
    correctness rule it does not pass. **Recommendation for the owner: gen 6.7 = gen 6.5 + `ENABLE_TT_FLAG_FIX`, the three
    bundle knobs back to 0 and parked** (later: which of the three carries the SF18 cost, and whether it is gen 6.6's +6.2%
    nodes per depth).

## 2026-11-05 06:42 — QUEUE #153 READ: flag fix replicate +12.5 (pooled +23.3 ± 13.3) · F15 real play +3.4% · STS drop = gen 6.5's fixes
- **`ENABLE_TT_FLAG_FIX` replicate on gen 6.6** (seeds 153111-153115): **+12.5 (−6.0 … +31.1)**, 1,000 g, chunks +33.1 / −7.0 /
  +15.7 / +20.9 / 0.0. **Pooled with #152: +23.3 (+10.1 … +36.6), 2,000 g, z ≈ 3.4** — the self-play leg of the gain ship rule
  (≥ +2σ) is met; the replicate alone is z ≈ 1.3, so the first read's +34 was on the high side. Real play 1,447,683 vs 1,436,258
  nps (pooled). Outstanding for a ship: SF18 (> −1σ, queue #155) and Mediocre (not negative, not run yet).
- **F15 real-play read (owner: pass now, re-check later):** gen 6.6 built with `HARDEN=1` and its own PGO profile, 252 /
  39,257,155; build identity 120 / 120 games identical (eg, kp, UHO at 30k nodes). Pinned bench 6 alternating rounds: 30.58 s vs
  29.69 s (**+3.0%**). Real play, 600 g at 10+0.1 UHO: production **1,490,133 vs hardened 1,441,031 nps (+3.4%)**, match +6.4 ±
  24.0 (noise, as for every result-identical speed match). **F15 confirmed.**
- **STS check:** gen 6.4's knobs on today's Cython module reproduce #117 exactly (STS300 d10 2,003 · full d10 10,063 · STS300 @
  249k 1,944; WAC 249 / 36,991,901). The setup is unchanged, so **gen 6.5's lower STS (full d10 9,620, STS300 @ 249k 1,890) comes
  from its seven search fixes.** STS does not decide ships (gen 6.5 passed in games, +8.7 ± 18.7 and SF18 +0.80 pp); a
  per-fix STS split is cheap (deterministic, ~10 min each) if the equal-nodes yardstick needs explaining later.

## ⚠️ 2026-11-05 02:00 — QUEUE #152 READ: gen 6.6 FLAGGED (SF18 below the bar) · `ENABLE_TT_FLAG_FIX` +34.2 on gen 6.6
- **Replicate, gen 6.6 vs gen 6.5 production binaries** (10+0.1 UHO, seeds 152111-152115): −2.4 (−21.8 … +16.9), 1,000 g, chunks
  +34.9 / +13.9 / −15.7 / −12.2 / −33.1, 0 disconnects / forfeits. Pooled with #150's −9.0 ± 19.3: **≈ −5.7 ± 7.0 (z ≈ −0.8)**,
  above the registered −1σ. Real play: 1,395,907 vs 1,400,644 nps (level), depth 11.2 vs 11.3.
- **SF18 @ 1,100 nodes, seed 1521, paired:** gen 6.6 54.4% vs gen 6.5 58.0% ⇒ **−3.60 pp ± 4.92 (z −1.43), −25.4 Elo
  [−59.7, +9.5] — BELOW the registered −1σ bar.** Both instruments point the same way (neither resolves). Gen 6.6 stays
  installed for now (queues #153 / #155 check production == `g66pgo`); **the keep / revert call is the owner's.**
- **`ENABLE_TT_FLAG_FIX` on gen 6.6** (dead since 08-22, see `header-default-is-not-the-runtime-default`): liveness 40 / 40
  diverged (median ply 3), bench 249 / 38,002,371; match **+34.2 (+15.4 … +53.2), 1,000 g, z ≈ 3.6**, all five chunks positive
  (+59.6 / +15.7 / +19.1 / +24.4 / +52.5); registered expectation was −5 … +10, so the size is a surprise. nps 1,407,089 vs
  1,398,776. Fresh-seed replicate in #153 (it ran because the first read passed).
- **Hypothesis to test, not a finding:** the flag fix may repair an interaction with the mate bundle (gen 6.6 stores mates in the
  TT; a wrong bound flag on a stored mate would do the most harm). Queue #155 (replaces #154's Stockfish 1.1 point) runs the 2×2:
  SF18 for gen 6.6 + flag fix and gen 6.5 + flag fix on the same seed, and a first self-play look at gen 6.5 + flag fix vs 6.5.

## 🚢 2026-11-04 18:54 — GEN 6.6 INSTALLED (owner: lazy pass, keep the runs going): the mate-score bundle
`FIX_TT_MATE 1` + `FIX_MDP 1` + `ENABLE_NULL_MATE_CLAMP 1` in the shipped preset (details, the WAC mate tests and the match in
`dev_notes/archive/search/SEARCH-CORRECTNESS-ITEMS-2026-11-02.md`). Production `chess_engine_uci` == `chess_engine_uci_g66pgo` (profile
`/mnt/e/chess_data/pgo_g66`); gen 6.5's binary stays as `chess_engine_uci_f15pgo`. Checked on the PGO build: default 252 /
39,257,155 · the three at 0 → 252 / 36,960,934 · gen 6.4 knobs 249 / 36,991,901 · `V2_SHIP_GEN=5` 258 / 47,689,586 · v1 250 /
35,310,778 · id "AlphaUX (v2 gen 6.6)"; Cython shipped 252 / 39,257,155 / 3.700, gen 6.5 knobs 252 / 36,960,934 / 3.813, v1 250 /
35,310,778 / 3.784. Pinned bench vs gen 6.5's binary (6 alternating rounds, the box drifting faster through the run): +6.5% time
without the first, disturbed pair = the +6.2% nodes per fixed depth; nps level. Match (#150, same plain binary): −9.0
(−28.3 … +10.2), the edge of the not-harmful bar. Queue #152 tonight: replicate on the production binaries (seeds 15211-15215),
`ENABLE_TT_FLAG_FIX` on gen 6.6, SF18 @ 1,100 nodes for 6.6 and 6.5.

## 🚢 2026-11-04 14:15 — F15 INSTALLED (owner: pass it now, re-check it with batch 9)
`build_uci/chess_engine_uci` == `chess_engine_uci_f15pgo`; the batch-8 binary with hardening stays as `chess_engine_uci_g65b8pgo`.
Re-checked on the installed copy: 252 / 36,960,934 · gen 6.4 knobs 249 / 36,991,901 · `V2_SHIP_GEN=5` 258 / 47,689,586 · v1
250 / **35,310,775** · id "AlphaUX (v2 gen 6.5)" · `EXEC`, 7 `endbr64`, no stack check. `selfplay/build_uci.sh` now leaves the
hardening off by default (`HARDEN=1` keeps it), so every later build carries F15. The Cython module is unchanged (its v1 stays
35,310,778). Real-play nps not read yet: it goes into the batch-9 bundle's read.
**Bisection (queue #148, plain builds):** no flag alone moves anything (v2 252 / 36,960,934 and v1 250 / 35,310,778 for each of
the five); all of them together give v1 35,310,777 (plain) / 35,310,775 (PGO), v2 exact in every build. So no single flag
changes behaviour: the combination changes code layout, and v1's eval, which uses doubles under `-Ofast`, rounds differently
somewhere. Owner 11-04: v1 is not the engine, so this does not matter for play.

## ⚡ 2026-11-04 — F15 HARDENING FLAGS OFF (queue #147, owner: "we can go for it"): v2 identical, bench ≈ +2.4% nps; v1 moved 3 nodes (bisection #148)
The toolchain (Ubuntu GCC 11.4) turns on `-fstack-protector-strong`, `-fcf-protection=full`, `-fstack-clash-protection`,
`_FORTIFY_SOURCE=2` and default PIE; the production binary carries all of them (PIE `DYN`, 894 `endbr64`, `__stack_chk_fail`,
3 fortify `_chk` imports). PGO build `chess_engine_uci_f15pgo` (profile `/mnt/e/chess_data/pgo_f15`) through `build_uci.sh`'s
`EXTRA_FLAGS="-fno-stack-protector -fcf-protection=none -fno-stack-clash-protection -U_FORTIFY_SOURCE -fno-pie -no-pie"` — no
build-script change. The binary: `EXEC`, 7 `endbr64` (libc start-up objects), no stack-check or fortify imports. **Not installed.**
- Fingerprints: default 252 / 36,960,934 · gen 6.4 knobs 249 / 36,991,901 · `V2_SHIP_GEN=5` 258 / 47,689,586 — all exact.
  ☠️ **v1 (`EvalArm 0`) 250 / 35,310,775 vs 35,310,778**: 3 nodes. Codegen-only flags should move nothing; the v1 and v2 evals and
  the search all use doubles under `-Ofast`, so a different instruction schedule can round differently — or a flag exposes an
  uninitialised read. Queue #148 bisects with plain builds (each flag alone).
- Build identity (v2, production vs F15, fixed 30k nodes, both sides, 40 starts each from eg_critical / kp_dense / UHO):
  **diverged 0 / 40 in every set**, 0 crashes.
- Pinned bench, 6 alternating rounds: three runs were disturbed (+25%, 35-38 s; something else on the box). Undisturbed: production
  29.27 / 29.31 / 29.73 / 29.56 s (mean 29.47), F15 28.82 / 28.79 / 28.62 / 28.88 s (mean 28.78): **−2.3% time ≈ +2.4% nps**; the two
  fully clean pairs −1.5% and −1.8%. Inside the registered 0 … 3%.

## 📈 2026-11-04 — STOCKFISH 1.1 SERIES POINT (queue #146): production 36.75% at 3× time odds, gen 6.4 was 29.5%
Today's production PGO binary vs Stockfish 1.1 (us 60+0.6, it 20+0.2, UHO, seed 1082 = the same openings as #108 / #118), 200 g:
**+58 −111 =31, 36.75%, −94.3 (95% −140.8 … −51.0)**, pentanomial [31, 16, 33, 15, 5], 0 forfeits, 0 disconnects, no crash dumps.
Series on these openings: gen 6.1 22.5% · 6.2 21.0% · 6.3 29.25% · 6.4 29.5% (plain build, −151) · **today 36.75%** — +7.25 pp
(≈ +57 Elo) over gen 6.4, at the top of the registered 31 … 37%, about +1.7σ unpaired. Per engine: ours 1.419 s/move, 1,433,804 nps,
depth 14.2, 2.03M nodes/move · SF 1.1 0.452 s/move, 1,742,669 nps, depth 14.6, 788k nodes/move — with 3.1× the time and 2.6×
the nodes we still search 0.4 ply shallower, the node-efficiency gap search v2 is for.

## ⏸️ 2026-11-04 — FIX_TT_R50 ON A NEAR-50-MOVE VENUE (queue #144): +1.7 (−7.9 … +11.4), below its +2σ bar, not shipped
eg_critical starts at halfmove 80 / move 40 (464 starts); live there (15 of 40 fixed-node games diverged, 8 results changed);
`FIX_TT_R50=1` vs production, 10+0.1, no draw adjudication, 1,000 g: +210 −205 =585, pentanomial [10, 60, 353, 69, 8], 0 forfeits,
0 disconnects. Not harmful, no gain. Details and the open adoption question in `dev_notes/archive/search/SEARCH-CORRECTNESS-ITEMS-2026-11-02.md`.

## ✅ 2026-11-04 — OUTSIDE-OPPONENT READ FOR THE 11-03 SHIPS (queue #143): both within their registered bands, no harm
Today's production line (gen 6.5 search fixes + speed batches 7 and 8) against gen 6.4 (`chess_engine_uci_g64pgo`; Cython via the
seven FIX knobs at 0). Fingerprints first: production 252 / 36,960,934, g64pgo 249 / 36,991,901, Cython gen 6.5 252 / 36,960,934,
Cython gen 6.4 249 / 36,991,901 — all as registered. No crash dumps.

| leg | gen 6.4 | today's production / gen 6.5 | difference | registered |
|---|---|---|---|---|
| SF18 @ 1,100 nodes vs ours @ 250k nodes, 500 g, seed 1431 (node-limited: behaviour only, speed cannot show) | 55.30% (+37 vs SF) | 56.10% (+43 vs SF) | **+0.80 pp ± 4.82 (95%), paired by game, z +0.33 ⇒ +5.6 Elo (−28.1 … +40.2)**; 304 of 500 games changed | gen 6.5 − gen 6.4 > −1σ, expected −3 … +5 pp → **pass** |
| Mediocre at 10+0.1, 400 g, seed 1432 (timed: behaviour + speed) | +212.4 (+178.4 … +250.3), 77.25%, +292 −74 =34, ptnml [2, 9, 61, 25, 103] | **+236.8 (+198.8 … +280.4)**, 79.62%, +300 −63 =37, ptnml [6, 7, 46, 26, 115] | **+2.4 pp ≈ +24 Elo**, about +0.9σ (each side ±18-20 Elo σ) | production ahead by 0 … +40 → **pass (inside the band, not resolved on its own)** |

Real-play speed in the Mediocre legs (searched moves only, ~20,000 each, same 0.237 s / move): gen 6.4 **1,176,815 nps**, depth
10.9, 278,540 nodes / move → production **1,332,613 nps**, depth 11.2, 316,093 nodes / move: **+13.2% nps, +0.3 ply** for the day's
three speed steps together (gen 6.5's fixes are node-neutral on the bench, so this is batches 7 + 8 and PGO on the new code).
Mediocre ran at 847k / 839k nps, depth 11.1 / 10.7. Each leg had one time forfeit, both by Mediocre (we were White and won).
Collapses vs SF18: 67 (gen 6.5) vs 58 (gen 6.4), in `selfplay/games/g1100_g6{5,4}_s1431/collapses.csv` — inside the noise of a
500-game leg, unexamined.

Reading: the SF18 leg is the not-harmful check for the seven correctness fixes (node-limited, so batches 7 and 8 cannot move it)
and it passes with room; the Mediocre leg folds speed in and comes out on the positive side of the band. Neither is a gain claim.
Mediocre at 10+0.1 is no longer a useful absolute yardstick at ~80% — a later Mediocre read should give it more time or us less.

## 🚢 2026-11-03/04 — SPEED BATCH 8 ON BY DEFAULT (owner-confirmed): real play +4.0% nps; speed match −13.2 (−31.7 … +5.2) = noise, games identical at fixed nodes (queues #142, #145)
`SCRATCH_REUSE=1 PIN_FAST=1` are the header defaults (all engines; results identical). **Installed** as the PGO build
`chess_engine_uci` (= `chess_engine_uci_g65b8pgo`, profile `/mnt/e/chess_data/pgo_g65b8`); the batch-7 production binary stays as
`chess_engine_uci_g65fpgo`. Fingerprints on the new binary: 252 / 36,960,934 (default and with both knobs off) · gen 6.4 knobs
249 / 36,991,901 · `V2_SHIP_GEN=5` 258 / 47,689,586 · v1 250 / 35,310,778 · id "AlphaUX (v2 gen 6.5)"; Cython `V2_PRESET=shipped`
252 / 36,960,934 / 3.813, v1 250 / 35,310,778 / 3.784. Timed part started 23:10 on the owner's go (the evening was theirs).

**NPS reads:**

| instrument | before (batch 7) | after (batch 8) | change |
|---|---|---|---|
| UCI `bench`, production PGO binaries, pinned, 6 alternating rounds | 30.06 s mean of 5 (one run at 43.5 s set aside) | 28.56 s mean of 5 (one run at 34.9 s set aside) | **−5.0% time, +5.3% nps**; new faster in all 4 undisturbed pairs |
| Cython `depth_nps_bench.py --n 60 PRESET=LIGHTNING`, knobs off vs on, 3 alternating runs | median NPS mean 948,418 | 980,036 | +3.3%, ⚠️ disturbed (one "on" run's mean 828k) |
| **real play: the 1,000 match games, searched moves only (~59,500 each)** | **1,295,095 nps**, depth 11.2, 307,509 nodes / move | **1,346,840 nps**, depth 11.3, 321,220 nodes / move | **+4.0% nps** at the same 0.237 s / move |

Two of the twelve bench runs were hit by something else on the box (late evening, the owner still using it) — the reads are
softer than batch 7's. Across sessions the production line now reads gen 6.5 1,165,753 → batch 7 1,268,698 / 1,295,095 → batch 8
1,346,840 in real play (≈ +15% since this morning's gen 6.5 binary; compare session to session with care).

**Speed match** (batch 8 vs batch 7 production PGO, 10+0.1, UHO, 5 × 200 games, seeds 14211-14215, concurrency 3): **−13.2 Elo
(95% −31.7 … +5.2)**, from 500 pairs; 1000 games +369 −407 =224 (48.1%), pentanomial [76, 94, 186, 80, 64]; chunks −34.9 / 0.0 /
−26.1 / −47.2 / +41.9 (each ±37-45). Registered 0 … +20: **below the band**, −1.4σ from 0 and ≈ −1.9σ from the +5 that +4%
nps should buy. 0 disconnects, 0 time forfeits, no crash dumps. Both knobs are result-identical by construction and by their
verify modes (bench + 40 games, 0 mismatches), so the only lever in a timed match is the speed, which real play shows went UP;
the reading is noise on the unlucky side. ▶️ To close it rather than argue it: a **build-identity game check** (queue #145,
`_fix_firecount.py BIN=<batch 7> BIN_ON=<batch 8> ON=` — fixed nodes, full games from eg / kp / UHO starts; every set must report
"diverged: 0"). A divergence there would mean a real behaviour change and reopens the batch.
✅ **Closed 11-04 07:36 (queue #145): identical.** Batch 7 vs batch 8 production binaries, 30k nodes/move, ≤ 200 plies, both sides,
40 starts each from eg_critical / kp_dense / UHO: **diverged 0 / 40 in every set, 0 results changed, 0 crashes**, and every internal
counter equal (repetition hits 832,770 / 62,231 / 203,037, fifty-move 199,641, draw exits, qsearch mates, depth caps). The −13.2
was noise; batch 8 is a pure speed change.

## ⚡ 2026-11-03 — SPEED BATCH 8 (result-identical knobs, default 0): SCRATCH_REUSE + PIN_FAST = −7% bench time
**Where the time was** (perf on a `-g -fno-omit-frame-pointer` copy, 6 self-play games st=0.2 seed 652, frame-pointer stacks — this
perf cannot unwind DWARF and has no libelf, so frames are named from `dsoff` offsets with addr2line): libc **6.9%** of engine
samples, of which malloc/free **3.47%** (most chains break inside glibc, which reuses the frame register), memmove/memset 1.94%.
An LD_PRELOAD malloc census (every malloc counted, every 1024th stack kept; bench, knob off) named the callers exactly:
**19.4 M mallocs = 0.525 per node** — the history-malus lists `searched_quiets` / `searched_captures` grown by `push_back` at
every interior node 10.7 M, `std::stable_sort`'s temporary buffer in `generateLegalMovesReordered` 5.7 M, first-use growth of
move-cache slots 1.44 M, the by-value list copy in `updateMoveCacheForBetaCutoff` 0.22 M, root bookkeeping ~1 M.
- `SCRATCH_REUSE`: the malus lists come from a pool taken in nesting order (RAII lease; a same-node re-search such as the
  singular exclusion search gets its own pair; past the pool or knob off, a list owns its storage); the move-gen sort is a
  stable bottom-up merge sort with a kept buffer (a stable sort's output is fixed by the comparison, so it equals
  `std::stable_sort`'s; `=2` also runs `std::stable_sort` on a copy and aborts on any difference); the lazy re-sort's score
  array is reused; the beta-cutoff update takes the list by reference and copies into the slot's own storage.
  Census with it on: **2.69 M mallocs = 0.073 per node (−86%)**, the rest first-use slot growth and once-per-root-move work.
  Real play (same 6 games): malloc/free **3.47% → 1.65%**, libc overall 6.9% → 4.9%.
- `PIN_FAST`: the LMR pin test (`relevant_pin_exists`, ≈ 1.5% of samples plus its attack-mask calls) seen from the targets:
  for each king, queen and rook, enemy sliders on its empty-board lines with exactly one own piece between (a pawn only when
  the target is the king). A blocker next to a king or to each side's lowest-square queen lies on the scan's candidate lines
  by construction; for other targets the candidate lines are built and checked, as the scan does. `=2` runs both, aborts on
  any difference.

Plain build `chess_engine_uci_pf`: bench 252 / 36,960,934 with either knob and both; v1 250 / 35,310,778. Both verify modes
(`SCRATCH_REUSE=2,PIN_FAST=2`) over the bench and 40 games (UHO + eg_critical, st=0.1): 0 mismatches, 0 disconnects,
0 option warnings. Pinned bench, 5 alternating rounds: off 31.94 s · `SCRATCH_REUSE=1` 30.55 s (−4.4%, 5/5 rounds) · both
**29.66 s (−7.1%, 5/5 rounds; below scratch alone in 4/5)**. ⚠️ The box drifted faster through that run (off 33.3 → 30.2 s), so
the sizes are soft; two earlier SCRATCH_REUSE-only sessions read −1.8% and −1.6% (9 of 13 rounds). Real-play NPS and Elo to come
with the PGO build.

## 🚢 2026-11-03 — SPEED BATCH 7 ON BY DEFAULT (owner-confirmed): production PGO +6.4% nps (+8.8% in real play), Cython +10.0% nps, +12.9 Elo vs gen 6.5 production (queue #141)
`KS_FAST=1 REP_FILTER=1 PAWN_HASH=1` are the header defaults (all engines; results identical). **Installed** as the PGO build
`chess_engine_uci` (= `chess_engine_uci_g65fpgo`, profile `/mnt/e/chess_data/pgo_g65f`); the gen 6.5 production binary without
the batch stays as `chess_engine_uci_g65pgo`. Fingerprints on the new binary: 252 / 36,960,934 (default and with the three
knobs off) · gen 6.4 knobs 249 / 36,991,901 · `V2_SHIP_GEN=5` 258 / 47,689,586 · v1 250 / 35,310,778 · id "AlphaUX (v2 gen 6.5)";
Cython `V2_PRESET=shipped` 252 / 36,960,934 / 3.813, v1 250 / 35,310,778 / 3.784.

**NPS reads** (box otherwise idle, pinned to one core with `taskset`):

| instrument | before | after | change |
|---|---|---|---|
| UCI `bench`, production PGO binaries, 6 alternating runs each | 32.875 s, **1,124,408 nps** (spread 2.7%) | 30.879 s, **1,196,942 nps** (spread 0.8%) | **+6.4% nps**, every new run faster than every old one |
| Cython `depth_nps_bench.py --n 60 PRESET=LIGHTNING V2_PRESET=shipped` (~1.17 s per position), knobs off vs on, 3 alternating runs | median NPS 915,784 / 919,424 / 911,413 (mean **915,540**); depth mean 13.23 | 1,023,166 / 1,006,559 / 990,437 (mean **1,006,721**); depth mean 13.37 | **+10.0% nps**, +0.13 ply at ~1 s |

- The PGO gain is smaller than the plain builds' −8.8% time: PGO had already made the old paths cheaper. The Cython path is not
  PGO, and its +10.0% matches the plain-build figure.
- ⚠️ On the new PGO binary the knobs-off arm is slower than the old binary (36.9 s): the profile was trained with the knobs on,
  so the off paths are cold. Compare old vs new binaries, never knobs off vs on, on a PGO build.

**Speed match** (new vs old production PGO binary, 10+0.1, `openings_uho.epd`, 5 × 200 games, seeds 14111-14115, concurrency 3):
**+12.9 Elo (95% −5.9 … +31.7)**, +1.3σ, from 500 pairs; 1000 games +418 −381 =201 (51.8%), pentanomial [65, 83, 186, 82, 84];
chunks −19.1 / +17.4 / +20.9 / +12.2 / +33.1 (each ±42). Inside the registered 0 … +25 and close to the +10 … +15 expected from
the speed; 0 disconnects, 0 time forfeits, no WSL crash dumps. Result-identical, so the match was a check, not a gate.

**Real-play NPS** (the same 1000 games, searched moves only, ~59,850 moves per engine):

| engine | mean s / move | depth | nodes / move | nps |
|---|---|---|---|---|
| new production (batch 7) | 0.237 | 11.1 | 300,614 | **1,268,698** |
| old production (gen 6.5) | 0.237 | 11.0 | 276,650 | **1,165,753** |

**+8.8% nps in real play** at the same time per move, +0.1 ply. Larger than the bench's +6.4% because REP_FILTER only pays off
with a real game history (the bench's repetition map holds only the root) and the pawn hash hits more across a game.

## ⚡ 2026-11-03 — SPEED BATCH 7 (result-identical knobs, default 0): KS_FAST + REP_FILTER + PAWN_HASH = −8.8% bench time
All three keep bench 252 / 36,960,934 exactly; every verify mode together (`KS_VERIFY=1`, `REP_FILTER=2`, `PAWN_HASH=2`) over the
bench and 40 games (UHO + eg_critical, st=0.1): 0 mismatches, 0 disconnects. Pinned bench (`taskset`, 5 alternating rounds):
all off 34.87 s · `KS_FAST=1,REP_FILTER=1` 33.68 s (−3.4%) · + `PAWN_HASH=1` **31.81 s (−8.8%)**, the pawn hash faster in every round.
- `REP_FILTER`: is_repetition's `position_count.find` runs only when a 4096-bit filter of the root map allows the key (the map is
  fixed during a search). Invisible on the bench (its map holds only the root); in real play (perf, 16 self-play games, seed 651)
  the `std::unordered_map` internals went from ≈ 2.9% of samples to < 0.4%, is_repetition +0.5 points.
- `KS_FAST` in real play: king safety 6.85% → 4.57% of samples; it now also reads the king blockers mobility computed.
- `PAWN_HASH`: 16K entries keyed exactly by both pawn sets; holds the pawn detector, pawn_structure_mp's per-side legs (the phase
  blend stays per position) and the KS-B shelter legs for up to four king squares per side; cleared in v2_c3_init.
- `PREFETCH_EARLY` (child-table prefetches right after the board update): not resolved on the bench (−0.8%), TT share up in the
  perf comparison; left off.

## ⚡ 2026-11-03 — KS_FAST: king safety −4.4% bench time, result-identical (knob, default 0 until the owner flips it)
Sampled profile first (`perf` on a `-g` copy, 16 self-play games st=0.2; `_perf_symbolise.py` gained `LINES=<regex>` for per-line self
time): king safety 6.9% of all samples (≈ 10% of engine time); within it the contest planes (per-zone-square attack vs defence
counts, `int na[64], nd[64]` zeroed per king and filled per attacked square for every man, pawns included) ≈ 52%, the attacker
loop ≈ 16% (its contested-share divisions feed only `KS_V2_DEFAWARE`, off, and the probe), scoring ≈ 10%, king blockers ≈ 7% (also
recomputed for mobility's pin rule, 0.66% of samples), weak / checks / flank / zone ≈ 5%.
`KS_FAST=1`: the contest planes as bit-sliced counters over the zone (pawns added as two shifted bitboards, a borrow chain for
attackers − defenders), attackers whose stored mask misses the zone skipped before the plain-occupancy recompute (that mask is a
subset of the x-ray one), the share divisions only when DEFAWARE reads them. `KS_VERIFY=1` computes both forms per call and aborts on
any difference. Plain build `chess_engine_uci_ksfast`:
- bench 252 / 36,960,934 at `KS_FAST=0` and `=1` (identical); `KS_VERIFY=1` through the whole bench and 40 games (20 eg_critical,
  20 UHO, st=0.1): 0 mismatches, 0 disconnects; v1 250 / 35,310,778.
- bench time, alternating, 4 each: KS_FAST=0 33.50 / 34.05 / 34.02 / 33.65 s (mean 33.81) · KS_FAST=1 32.00 / 32.59 / 32.61 / 32.13 s
  (mean 32.33): **−4.4% time, +4.6% nps**, every fast run below every slow one.

## 📏 2026-11-03 — SPEED RE-PROFILE on gen 6.5 (profiler build, `E:\chess_data\profile_v2_g65.log`)
Same instrument as the 10-22 gen 5 profile: `evalprofile_mid` 40 midgame FENs d12 (Cython profiler build, `V2_PRESET=shipped`), plus
arms with threats in the eval off and threat ordering off (neither has its own scope, so each is priced by difference), and WAC d10.
Production rebuilt after: v2 252 / 36,960,934 / 3.813, v1 250 / 35,310,778 / 3.784 ✓. rdtsc scopes inflate what they wrap: shares
are upper bounds. ⚠️ The shipped arm printed 39 of 40 position blocks (one position stopped at depth 11 and skipped the profile
print; its counts are lost, not misattributed).

| share of SEARCH_ROOT | gen 6.5 (11-03) | gen 5 + S1/S2 (10-22) |
|---|---|---|
| V2_EVAL (whole evaluator) | **35.3%** (3,960 cyc/call) | 27.1% |
| · KS-A (`ks_units` + scoring) | **9.4%** (27% of eval, 1,059 cyc/call) | 9.4% |
| · attack build 4.9% · C3 3.9% · placement 3.0% · pawn detector 2.7% · structure 2.2% · PX / material+PST / Kaufman ~1.1% each · context 0.8% · winnability 0.5% | | |
| · threats in eval (by difference of the unscoped eval remainder) | ≈ 1.2% (≈ 138 cyc/call, 3.5% of eval) | — |
| MG_CACHE (main-search list build, generation nested) | 20.5% | 14.1% |
| QGEN (qsearch list build, generation nested) | 17.7% | 13.7% |
| MOVEGEN (nested in the two above): pseudo passes 7.6% · legality `is_safe` 7.5% · scoring 4.7% · sort 3.2% | 34.7% | 25.0% |
| MAKEUNMAKE 4.0% · REPETITION 1.4% · TT_PROBE 1.3% | | 4.5 / 0.6 / 1.6% |
| unscoped (move loop, pruning, history, ...) | ≈ 20% | ≈ 30% |

- NPS median 793k (gen 5 + S1/S2: 519k); the same 40 positions to d12 take about half the cycles (13.9M evals vs 18.6M).
- Threat ordering: +66 cyc per scoring call (≈ 0.3% of search) inside MG_SCORE; NPS medians 793k / 823k (ordering off) / 829k
  (threats off) are tree-dependent and not a clean price.
- Main-search move-gen cache: 7.86M list builds vs 6.80M generations ⇒ ≈ 32% of main-search builds are hits (13.5% of all
  builds). Its probe + copy overhead is at most ~3.5% of search (MG_CACHE minus the generation it nests, bounded by QGEN).
- Lazy-eval prize per firing eval (LAZY-EVAL-RESEARCH §4.2): the attack-based terms (attack build, KS-A, C3, placement, threats)
  are ≈ 63% of eval time; the fire rate is still unmeasured (§4.1 counter).
- Pawn hash: the detector it would memoize is ≤ 2.7%. TT occupancy is not measured by this profile (no hashfull counter yet).

## 🚢 2026-11-03 — GEN 6.5 = gen 6.4 + seven search correctness fixes (owner-confirmed)
Set in the `V2_PRESET=shipped` gen-6 block (v1 untouched): `FIX_MAX_NULL 1` (A4), `NULL_NPM_GUARD 2` (G5), `FIX_MATE_50 1`,
`FIX_HALFMOVE 1` (B1), `FIX_REP_KEY 1` (B2 bit 1), `FIX_KILLER_SPLICE 1`, `FIX_MATE_GATE 1`. `FIX_MDP` stays 0 until the TT stores
mate scores. Id "AlphaUX (v2 gen 6.5)". Evidence: queues #137, #139, #140 below (each item and the bundle not harmful; the
bundle vs gen 6.4 +8.7 ± 18.7, a correctness release, not a measured gain).
**Installed** as the PGO build `chess_engine_uci` (= `chess_engine_uci_g65pgo`; profile `/mnt/e/chess_data/pgo_g65`, bench + 8
games st=0.25): bench **252 / 36,960,934** (33.3 s) · all seven at 0 = gen 6.4 249 / 36,991,901 (32.6 s, same binary) · + gen 6.3
knobs 256 / 42,263,170 · `FIX_MDP=1` = the #139 candidate 251 / 40,921,706 · `V2_SHIP_GEN=5` 258 / 47,689,586 · `EvalArm 0`
250 / 35,310,778. Cython `V2_PRESET=shipped` 252 / 36,960,934 / EBF 3.813, v1 250 / 35,310,778 / 3.784. Gen 6.4 backup:
`chess_engine_uci_g64pgo`. Gen 6.4 knobs on a new binary:
`FIX_MAX_NULL=0,NULL_NPM_GUARD=0,FIX_MATE_50=0,FIX_HALFMOVE=0,FIX_REP_KEY=0,FIX_KILLER_SPLICE=0,FIX_MATE_GATE=0`.

## 🚢 2026-10-30 — GEN 6.4 = gen 6.3 + threats in eval (mg 50 / eg 100) + RFP_MARGIN 600 (owner-confirmed)
Set in the `V2_PRESET=shipped` gen-6 block (`THREAT_V2_PCT 100, HANGING 1, KING 1, PAWN_TARGETS 1, MG_PCT 50, EG_PCT 100`,
`RFP_MARGIN 600`); v1 untouched. Id "AlphaUX (v2 gen 6.4)". Evidence: the ship checks and bench report below (#115-#118).
**Installed** as the PGO build `chess_engine_uci` (= `chess_engine_uci_g64pgo`; profile `/mnt/e/chess_data/pgo_g64`, bench + 8
games st=0.25): bench **249 / 36,991,901** (31.5 s); `Knobs THREAT_V2_PCT=0,RFP_MARGIN=1000` = gen 6.3 256 / 42,263,170 (35.4 s);
+ `THREAT_ORDER_W=0` = gen 6.2 257 / 46,196,950; `V2_SHIP_GEN=5` 258 / 47,689,586; `EvalArm 0` 250 / 35,310,778. Cython
`V2_PRESET=shipped` 249 / 36,991,901 / 3.903, v1 250 / 35,310,778 / 3.784. Gen 6.3 backup: `chess_engine_uci_g63pgo`.
Binaries built from this source default to gen 6.4 (the older `_thr2` test binary still defaults to gen 6.2); a gen 6.3 arm on a
new binary must pass `THREAT_V2_PCT=0,RFP_MARGIN=1000`.

## 🚢 2026-10-26 night — GEN 6.2 = gen 6.1 + time manager arm E as the defaults (owner-confirmed)
Defaults now `TM_START=175 TM_SINGLE=1 TM_SCALE=7 TM_NORM=95 TM_OPT_PLY=1`; id "AlphaUX (v2 gen 6.2)". **Scope: UCI clock games
only** — presets, `go movetime`, fixed depth / nodes and the Cython path are untouched, so `bench` stays 257 / 46,196,950.
Evidence (60+0.6, 200 g each): +59.6 ± 46 self-play vs gen 6.1 (#106 arm E); **vs Mediocre 0.5 +119.1 ± 48.2** (122-56-22,
66.5%; gen 6.1 +96.2 in #102) in #107, 4 time forfeits all Mediocre's (dead-drawn king shuffles at 0.00; as draws ≈ +112),
0 by us. **Installed 2026-10-27** as the PGO build `chess_engine_uci` (= `chess_engine_uci_g62pgo`): bench 257 / 46,196,950,
v1 250 / 35,310,778, `V2_SHIP_GEN=5` 258 / 47,689,586, gen 6.1 TM knobs 257 / 46,196,950. Gen 6.1 backup: `chess_engine_uci_g61pgo`.
Gen 6.2 vs Stockfish 1.1 at time odds (us 60+0.6, it 20+0.2, #108): 21.0% (42/200; gen 6.1 22.5% in 100 g) — unchanged within noise.

## ✅ 2026-10-28 — THREATS 2×2 (queue #111): threat ordering +21 twice; threats in eval adds nothing on top
10+0.1, 1,000 g each vs gen 6.2 (same binary `chess_engine_uci_thr`, TM knobs both sides); 0 disconnects, 0 forfeits, 0 dumps.

| arm | result | Ptnml | registered |
|---|---|---|---|
| ord `THREAT_ORDER_W=100` (seed 1111) | **+20.9 ± 18.8** | 62-77-187-87-87 | −5 … +10 ✗ (above) |
| eval TH (seed 1112) | +7.3 ± 19.9 | 80-83-166-78-93 | −10 … +25 ✓ |
| both (seed 1113) | +19.5 ± 19.9 | 80-59-184-79-98 | > eval ✓ (≈ ord alone) |
| ord re-run (seed 1114) | **+21.9 ± 19.3** | 73-59-192-84-92 | > 0 ✓ |

- Ordering replicated on a fresh seed: pooled ≈ +21.4 ± 13.5 (95%) over 2,000 games, about 3σ. Its predicted band (SF's
  annotation of ~3 Elo) was too low: in our tree the escape moves had nowhere else to come from, as the bench's −8.5% nodes
  at equal depth showed.
- Threats in eval: +7.3 alone, and "both" ≈ ordering alone, so the eval term adds about nothing on top. Consistent with the
  accuracy result below (−2%, 1σ; mg worse, egl better). Next arm for it: separate mg / eg weights.
- Ship checks for ordering, queue #112 (0 disconnects, 0 dumps; 5 time forfeits, all Mediocre's):

  | check | result | registered |
  |---|---|---|
  | vs Mediocre 0.5, 60+0.6, 200 g (seed 1071 = #107's openings) | +113.3 ± 45.9 vs gen 6.2's +119.1; paired by opening and colour −0.75 ± 4.6 points (≈ −6 ± 37 Elo, 1 s.e.) | not below gen 6.2 ✓ (flat) |
  | self-play vs gen 6.2, 60+0.6, 200 g (seed 1121) | **+41.9 ± 45.6** (Ptnml 13-13-36-13-25) | +5 … +35 ✓ (above) |
  | SF18 @1100 nodes, ours 250k, 500 g each, seed 1122 | gen 6.2 50.4% · W100 **53.8%** (+3.4 points ≈ +24 Elo, ≈ 1.2σ unpaired) | > −1σ ✓ |

  Every ship-rule leg passes, the external two as non-harm reads (neither resolves +20). Plateau check before the ship:
  queue #113, W50 and W200 vs W100 at 10+0.1, 1,000 g each.
- Plateau check, queue #113 (0 disconnects, 0 forfeits, 0 dumps):

  | arm vs W100 | result | Ptnml | registered |
  |---|---|---|---|
  | W50 (seed 1131) | −15.3 ± 19.4 | 93-77-184-73-73 | −15 … +10 ✓ (edge) |
  | W200 (seed 1132) | −11.5 ± 18.8 | 77-94-184-75-70 | −15 … +10 ✓ |

  Both sides are below W100, neither resolves alone, so W100 stays and there is no fresh-seed re-run.
- **SHIPPED as gen 6.3 (10-28 evening):** `THREAT_ORDER_W = 100` set in the `V2_PRESET=shipped` gen-6 block (v1 frozen),
  id "AlphaUX (v2 gen 6.3)". `THREAT_ORDER_W=0` restores gen 6.2 exactly. Production = PGO build, backup
  `chess_engine_uci_g62pgo`.

## ✅ 2026-11-03 — QUEUE #139: every correctness item passes not-harmful; the gen 6.5 candidate is 0.0 ± 19.2; G5 did not replicate
Step 2 of `dev_notes/archive/search/SEARCH-CORRECTNESS-ITEMS-2026-11-02.md`. Binary `build_uci/chess_engine_uci_fix` both sides (no knob =
gen 6.4, bench 36,991,901), knobs through `option.Knobs`, preflight 0 warnings + both echoes, 10+0.1, each match five pausable
200-game chunks (seed base×10 + chunk) pooled by `fastchess_report.py`; 0 disconnects, 0 forfeits, 0 WSL dumps.

  | arm vs gen 6.4 | venue, seed base | pooled Elo (95%) | Ptnml | −1σ bar | registered |
  |---|---|---|---|---|---|
  | B1 + B2 bit 1 `FIX_HALFMOVE=1,FIX_REP_KEY=1` (930 g) | eg_critical, 1371 | +8.2 (−1.0 … +17.5) | 6-48-332-76-3 | −4.7 ✓ | −10 … +10 ✓ |
  | `FIX_MDP=1` | UHO, 1372 | −4.2 (−24.1 … +15.8) | 88-82-172-70-88 | −10.2 ✓ | −10 … +10 ✓ |
  | `FIX_KILLER_SPLICE=1` | UHO, 1373 | −7.3 (−26.6 … +11.9) | 83-82-185-73-77 | −9.8 ✓ (edge) | −10 … +15 ✓ |
  | `FIX_MATE_GATE=1` | UHO, 1374 | +3.8 (−14.8 … +22.4) | 65-92-189-75-79 | −9.5 ✓ | −10 … +10 ✓ |
  | **candidate** = A4 + G5 + MATE_50 + all four above | UHO, 1375 | **0.0 (−19.2 … +19.2)** | 84-68-188-84-76 | −9.8 ✓ | −5 … +20 ✓ (low end) |
  | G5 replicate `NULL_NPM_GUARD=2` | transition, 1376 | −1.0 (−13.4 … +11.3) | 25-67-318-66-24 | — | — |

- The candidate's 0.0 is what its UHO parts add to (A4 +8.3, MDP −4.2, killer −7.3, gate +3.8 ≈ +0.6); B1, B2, G5 and MATE_50 barely
  fire on UHO. No sign of antagonism at this resolution. Gen 6.5 is a correctness release, not a measured strength gain.
- **G5 did not replicate:** first run +15.0 ± 12.8, fresh seed −1.0 ± 12.4; pooled over 2,000 g **+6.9 (−2.0 … +15.9)**. Not
  harmful, not a gain; it stays as a correctness item and is no longer quoted as +15.
- Combined bench (fixed depth, box otherwise idle) and the same candidate without MDP (run after the queue, same binary):

  | | WAC bench solved / nodes / time | d10 nodes, UHO 300 (median ratio) | d10 nodes, WAC 300 | WAC, mate score seen / not |
  |---|---|---|---|---|
  | gen 6.4 | 249 / 36,991,901 / 33.0 s | — | — | — |
  | candidate | 251 / 40,921,706 (+10.6%) / 36.3 s | −2.6% (0.971) | +6.7% | +65.0% (77) / +2.5% (223) |
  | candidate without MDP | **252 / 36,960,934 (−0.1%)** / 30.9 s | **−6.5% (0.937)** | **+0.5%** | +27.0% (79) / −1.9% (221) |

  Removing MDP makes the candidate cheaper on every set, and solves one more. MDP's cost is not only in mate positions inside the
  bundle: on UHO it turns −6.5% into −2.6%, although alone it was −0.7%. The cause read on 11-02 (an MDP cut returns a mate-range
  bound, which the TT never stores) fits both. The remaining +27% on mate-seen WAC positions is the mate gate searching defences it
  used to prune, by design (+47% alone). **Proposed gen 6.5 = the candidate without MDP**; MDP returns only together with
  ply-adjusted mate storage in the TT. Confirm match for that bundle vs gen 6.4: queue #140 (UHO, seed 1401, registered −10 … +10).
- **Queue #140 (11-03 daytime, idle box):** candidate without MDP vs gen 6.4, 1,000 g, **+8.7 (−10.0 … +27.4)**, Ptnml
  70-78-185-91-76, −1σ bar −9.5 ✓, in its band ✓; 0 disconnects, 0 forfeits, 0 dumps. Start-up checks: gen 6.4 bench 36,991,901,
  candidate 252 / 36,960,934. The gap to the with-MDP candidate (+8.7 vs 0.0) is +8.7 ± 26.8, unresolved: the case for leaving
  MDP out rests on the benches, not on this difference. Passes the correctness ship rule; ship is the owner's call.

## ✅ 2026-11-02 — QUEUE #137: A4 `FIX_MAX_NULL=1` +8.3 ± 19.4 (UHO) · G5 `NULL_NPM_GUARD=2` +15.0 ± 12.8 on the transition starts (z 2.29)
Step 1 of `dev_notes/archive/search/SEARCH-CORRECTNESS-ITEMS-2026-11-02.md`, both vs gen 6.4 (production PGO binary both sides, knobs
through `option.Knobs`, preflight 0 warnings + both echoes), 10+0.1, 1,000 g each; 0 disconnects, 0 forfeits, 0 WSL dumps.

  | arm | venue, seed | result | Ptnml | registered |
  |---|---|---|---|---|
  | A4 maximizer null move searches (β−1, β) | UHO, 1361 | +8.3 ± 19.4 (51.2%) | 74-79-186-71-90 | −5 … +15 ✓ |
  | G5 SF's no-null-without-non-pawn-material rule added to ours | transition.epd, 1362 | **+15.0 ± 12.8** (52.15%) | 19-68-296-85-32 | −10 … +10 ✗ (above) |

- Both pass the correctness ship rule (not harmful, ≥ −1σ). G5 is also positive beyond 2σ where it fires (a pawn-only mover); it
  cannot fire elsewhere, since it only adds refusals in those positions. Its first run was registered and not selected, and the
  match was fixed-length, so there is no stopping bias; it came in above its band, so a fresh-seed replicate is proposed before
  it is quoted as a gain. Fingerprints: A4 bench 248 / 37,936,030; G5 leaves the bench unchanged and doubles the d14 nodes on a
  7-pawn ending (`8/1p3kpp/p1p2p2/8/2P5/1P2PP2/P5PP/6K1 w`: 1,119,689 → 2,265,305).
- Mode 1 (SF's rule replacing our count rule) was parked on 10-21 on a move test (−0.014 ± 0.012); mode 2 keeps both rules.
- Ship: owner's call, proposed together with the other step 1 / step 2 items that pass (one new gen, one PGO rebuild).

## 📏 2026-11-02 — QUEUE #136: STEP 0 FIRE COUNTS of the open correctness items (no behaviour change)
Counter build `chess_engine_uci_cnt2` (`-DFIXCNT_BUILD`) and the plain build of the same source: bench 36,991,901 both. Self-play
at 30k nodes/move, 30 starts each from eg_critical / kp_dense / UHO, resign at |score| ≥ 1000 cp (`_fix_firecount.py ADJ=1000`,
added after #136 played every game out). On UHO: mate-distance cuts on 2.6% of nodes and prunes with the best still mated or unset
on 0.22% of prunes, both in 30/30 games (registered < 5% of games ✗: general, not narrow); mates scored as 50-move draws and TT
cutoffs at clock ≥ 90 only in eg_critical (20 in 2 games; 2.4% of TT cutoffs in 7 games) ✓; killer / counter swaps displace a
capture on 2.7% of cache hits ✓; 22% of TT cutoffs have an open window. Full table and the plan changes it implies (MDP and the
mate gate judged as general items; TT PV cutoffs to SEARCH V2 because this move loop gives most non-quiet moves the full window):
`dev_notes/archive/search/SEARCH-CORRECTNESS-ITEMS-2026-11-02.md` step 0.

## 📏 2026-11-02 — QUEUE #135: GEN 6.4 VS STOCKFISH 1.1 AT 4× AND 8× TIME ODDS ≈ 47-49%; the 3× rotation stays
Not a ship gate: a calibration ladder. Us 60+0.6, SF 1.1 at a quarter / an eighth of that; UHO, 100 g each, 0 disconnects,
0 time forfeits by either engine, no new WSL dumps. Per-engine time and depth from the PGN comments (scratchpad awk).

  | SF 1.1 time | gen | score (ours) | Elo | SF 1.1 s/move · depth | ours s/move · depth |
  |---|---|---|---|---|---|
  | 1× 60+0.6 (#103) | 6.1 | 6.5% | −463 | 1.43 · 14.8 | 1.68 · 13.4 |
  | 3× 20+0.2 (#118, 200 g, seed 1082) | 6.4 (= C) | 29.5% | −151 ± 50 | 0.46 · 14.5 | 1.47 · 13.7 |
  | 4× 15+0.15 (seed 1351) | 6.4 | 47.0% | −21 ± 65 | 0.36 · 12.8 | 1.50 · 13.6 |
  | 8× 7.5+0.075 (seed 1352) | 6.4 | 48.5% | −10 ± 59 | 0.18 · 12.5 | 1.44 · 14.0 |

- Registered 4× 15 … 40% ✗ (above; registered without recalling #118's 29.5% at 3×, which predicts ~35-45%); 8× 25 … 55% ✓;
  SF 1.1 forfeits ≤ 2 at 8× ✓ (0). The handicap applied as set: SF 1.1 spent 3.2×, 4.2× and 8.2× less time per move.
- Shape: 3× → 4× +130 ± 82, 4× → 8× +11 ± 87. The gen 6.1 1× → 3× slope (~155 Elo per halving of its time) predicts +65 and
  +155; each step is about 1σ off in opposite directions, and 3× → 8× overall (+141 ± 77, ~100 per halving) is 1σ below.
  Read as noise around a flattening curve, not a time-management fault: endings look ordinary (adjudications 38 / 37 of our
  losses / wins at 4×, 36 / 41 at 8×; no forfeits).
- **Use:** the 3× rotation (20+0.2, since #108) already lands in the 25-40% band and has the series: gen 6.1 22.5%,
  6.2 21.0%, 6.3 29.25%, 6.4 29.5%. Keep it for continuity. 4× (~47%) is the more game-efficient point if a series ever
  restarts.

## ❌ 2026-11-02 — QUEUE #134: CAPS ON THE CAPPED-ENDING STARTS +9.7, −1.0 ⇒ pooled +4.3 ± 9.7 (z 0.88) ⇒ caps PARKED (owner)

**Owner 11-02: parked**, not the narrow-item pool. Their route back is the final retune or item 5 (the scale on the eg leg),
fitted with the scale rather than judged alone.

**Replicate (caps_ca_r, seed 1342, 07:50 → 09:35):** −1.0 ± 14.0, Ptnml 38-65-292-72-33, 0 disconnects / forfeits — within the
first run's ± as registered. **Pooled over 2,000 games +4.3 ± 9.7 (z 0.88)**: positive, far under 2σ, so by the registered
table the caps go to the narrow-item pool or stay parked, the owner's call; no ship checks. Both replicates fell back from the
runs that earned them (+12.9 → +5.2, +9.7 → −1.0), and the two replicates, which were not picked for being high, pool to
+2.1 ± 9.9: whatever the caps are worth where they fire, it is a few Elo at most, below what these venues resolve. All four
runs where they fire pool to +6.7 ± 7.0 (z 1.88), a figure inflated by the two selected first runs. Outcome types over both
capped runs: reversals 13.9% when caps were ahead vs 15.8% when gen 6.4 was, draws 26.2 vs 24.5%.

**Fresh SF18 baseline (filler, 09:37 → 11:08):** gen 6.4 (Cython, d10 249 / 36,991,901 checked first) vs SF18 @1100 nodes, 500 g
per seed: **seed 1331 53.9%** (70 collapses), **seed 1332 53.6%** (64) — level with its earlier reads (54.0% seed 1122, 55.4%
seed 1162). These are the baseline for the next candidate's SF18 check on seeds 1331 / 1332. No new WSL crash dumps; queue
done 11:08. `fastchess_report.py --roles` now prints the ahead side's W/D/L by engine as one comparison (win / draw / reversal
deltas) instead of the degenerate conversion / hold pair; the transition runs re-read as win +1.5 ± 4.4 pp, draws +1.4 ± 3.9,
reversals −2.9 ± 3.1.

Venue: `capped.epd`, 500 starts from 10,000 of our own games (the six transition sources + the A/A and pinned-defender runs),
each −10 … +6 plies from the first ply where a capped class has been on the board for 6 plies in a row; phase at onset 0-192,
edge 30-250 cp, quiet, disjoint from `transition.epd`. Onset classes picked: ocbx 247 · qnoq 193 · rooke 53 · loneminor 7;
338 starts before onset, 162 at or after. Before building it, the generator's default mode rebuilt `transition.epd`
byte-identically. Binary `chess_engine_uci_ks4` both sides (base 36,991,901 · caps 38,998,902), preflight 0 warnings.

**caps_ca, seed 1341, 06:03 → 07:50:** **+9.7 ± 13.4**, Ptnml 23-71-300-67-39, 0 disconnects / forfeits. Inside its registered
−5 … +30 (expected +10 … +20, so at the bottom of it); the venue check holds (middle 300 / 500 = 60% ≤ 65%). Above the +8
bar, so `caps_ca_r` (seed 1342) started 07:50; the registered decision is on those two runs pooled: ≥ 2σ ⇒ propose the ship
checks to the owner; positive under 2σ ⇒ narrow-item pool (owner decides); ≤ 0 ⇒ stays parked.

Outcome types (descriptive, not roles; see the #131-#132 entry): reversals 13.7% of games when caps were ahead vs 16.6% when
gen 6.4 was, draws 26.1 vs 25.4% — the same pattern as the transition starts. (2-point pairs outnumbered 0-point pairs in the
first three runs, 43 v 28, 34 v 26, 39 v 23; the replicate reversed it, 33 v 38.)

## ❌ 2026-11-02 — QUEUE #132: SHELTER → DANGER COUPLING flat (−6.3) ⇒ PARKED; item 4 (middlegame KS) closed

`KS_V2_SHELTER_K=12` vs gen 6.4, UHO 10+0.1, 1,000 g, seed 1323, ks4 binary both sides (fingerprint 38,767,998), preflight 0
warnings; 0 disconnects, 0 forfeits, no new WSL dumps. 03:20 → 05:58 Mon. **−6.3 ± 19.9**, Ptnml 90-82-166-80-82 — inside its
registered −10 … +15, under the +8 replicate bar, so no replicate. With pinned defenders parked (#129), item 4 of the eval
leg is closed with nothing shipped: neither middlegame KS refinement moves games at the screen's resolution.

## 🧪 2026-11-02 — QUEUES #131-#132: CAPS ON THE TRANSITION STARTS +12.9, +5.2 ⇒ pooled +9.0 ± 10.0 (z 1.77); damp −0.4

**Replicate (#132 caps_tr_r, seed 1321, 01:26 → 03:20):** +5.2 ± 13.9, Ptnml 26-88-265-87-34, 0 disconnects / forfeits —
within the first run's ± as registered (regression toward 0, as expected of a first run picked for being high). **Pooled over
2,000 games +9.0 ± 10.0, z 1.77**: positive where they fire, under 2σ, so #133's ship checks do not run. Per the 11-01 plan
(1-2σ ⇒ targeted venue) #134 judges them on starts where a capped ending is on the board or one trade away (`capped.epd`,
`_make_transition_starts.py NEAR=caps`), with a roles read (conversion when ahead / hold when behind, `fastchess_report.py
--roles`) of both transition runs first.

**Roles read (#134 step 0, 2,000 games, |edge| ≥ 30 cp, 62 of 1,000 pairs level):** caps ahead W 62.7 / D 24.7 / L 12.6% vs gen
6.4 ahead 61.2 / 23.3 / 15.5% ⇒ conversion +1.5 ± 4.4 pp, and hold +1.5 ± 4.4 pp — the same number by construction: in a
head-to-head match the arm's hold rate when behind is 1 − the control's win rate when ahead in the same games, so the two
cannot be separated without a control-vs-control reference on the same starts (INSTRUMENT-MAP §A). The caps gain is not
attributable to either side of the trade-down decision from these games. Descriptively it shows as fewer reversals (the side
ahead losing: 12.6% when caps were ahead vs 15.5% when gen 6.4 was), not as a different draw rate (24.7 vs 23.3%).

First run (#131):

Venue: the transition starts (`transition.epd`, 500 late-middlegame / early-endgame starts with a modest edge). Binary
`chess_engine_uci_ks4` both sides (fingerprints base 36,991,901 · caps 38,998,902 · damp 35,917,541), preflight 0 warnings;
0 disconnects, 0 forfeits, no new WSL dumps. 21:31 Sun → 01:24 Mon. Vs gen 6.4 at 10+0.1, 1,000 g each.

| arm | seed | result | Ptnml(0-2) | registered |
|---|---|---|---|---|
| caps (SF15.1 values) | 1311 | **+12.9 ± 14.5** | 28-81-260-88-43 | −5 … +20 ✓ |
| damp-only threshold | 1312 | −0.4 ± 13.9 | 32-85-262-94-27 | −10 … +15 ✓ |

- Caps: ≈ 1.7σ on one run, the first positive read for them in any venue (UHO pooled ≈ +6 ± 14). Above the +8 bar, so #132
  replicates on fresh seed 1321 (registered: within the first run's ±). If the two pool to ≥ 2σ, #133 runs the ship checks
  (WAC at 250k, SF18 @1100 on fresh seeds 1331 / 1332 with a fresh gen 6.4 baseline, Mediocre at 60+0.6).
- Damp: null where it fires as well, so the 11-01 parked verdict (#125-#127) stands; no replicate.
- The venue as an instrument: ±14 per 1,000 games against ~±19 on UHO, and about 2 h per 1,000 (shorter games).

## ❌ 2026-11-01 — QUEUE #129: PINNED DEFENDERS flat (+2.8, and +0.7 with BLOCKERS 0) ⇒ PARKED, no replicate

Item 4 of the eval leg. Binary `chess_engine_uci_pin` both sides (fingerprints base 36,991,901 · pin 36,176,814 · pin_b0
38,269,511), preflight 0 warnings; 0 disconnects, 0 forfeits, no new WSL dumps. 16:07 → 21:27 Sun. Vs gen 6.4, UHO 10+0.1.

| arm | seed | result | Ptnml(0-2) | registered |
|---|---|---|---|---|
| `pin` = `KS_V2_PIN_DEF=1` | 1291 | +2.8 ± 19.0 | 72-87-185-73-83 | −5 … +15 ✓ |
| `pin_b0` = PIN_DEF + `KS_V2_BLOCKERS=0` | 1292 | +0.7 ± 18.7 | 73-77-204-67-79 | −10 … +15 ✓ |

- Both in their registered bands and both null. The better arm is under the +8 bar the owner set tonight for spending a
  replicate (a +3 effect would need ~40,000 games to confirm), so #130 skipped its replicate (stop file set by a guard).
- BLOCKERS −20 vs 0 also reads flat (pin vs pin_b0 +2.1 ± 26.7), so the 10-03 joint-fit coefficient is not worth a refit now.
- ⇒ Pinned defenders PARKED (register); the depth-fit refresh and lean refit are not built. Changed from the 10-31 plan: the
  shelter → danger coupling does not park with them; it gets its own UHO read in #132 (`KS_V2_SHELTER_K=12`), being a
  separate mechanism (owner 11-01).

## 📏 2026-11-01 — QUEUE #128: THE FIRST A/A CONTROL — fastchess at 10+0.1 is unbiased and its ± is honest

Gen 6.4 against itself: binary `chess_engine_uci_damp` both sides, `Knobs=THREAT_ORDER_W=100` both sides (fingerprint
36,991,901), names `arm` / `ctl`, UHO, 10+0.1, concurrency 3, 1,000 games per run. 10:48 → 16:05 Sun; 0 disconnects, 0
forfeits, no new WSL dumps. Registered: each run 0 ± ~19, pooled 0 ± ~13.5.

| run | seed | result | Ptnml(0-2) |
|---|---|---|---|
| aa1 | 1281 | −10.1 ± 18.1 | 75-81-203-80-61 |
| aa2 | 1282 | −0.3 ± 18.4 | 73-78-192-91-66 |
| **pooled** | | **−5.3 ± 12.9 (z −0.79)** | 148-159-395-171-127 |

`fastchess_report.py aa1.pgn aa2.pgn --p1 arm --blocks 50`: between runs χ² 0.55 on 1 df (p 0.47); within runs (50-pair
blocks) χ² 7.7 on 18 df (ratio 0.43, p 0.98). Per side: identical depth 10.9, nodes, 1.17 M nps, move time 0.238 / 0.239 s.
- **No bias:** the pooled null is −5.3 ± 12.9, consistent with 0 (and with the old Python harness's +4.6, which was
  selection or bias, unseparated; this harness and colour-paired openings show neither).
- **The ± is not understated:** the two runs agree and the 50-pair blocks spread LESS than their error bars claim. RFP 500's
  between-run χ² 6.2 on 2 df (#127) is therefore read as a p ≈ 0.04 tail of honest noise, not a harness defect.
- **What it does NOT show:** two runs give one degree of freedom between runs, so a modest excess spread (say 1.3×) is
  not ruled out. The rule stays: fastchess ± ≈ 2σ, a single 1,000-game run under ~+30 is unresolved, ship on pooled
  fresh-seed runs. The A/A also makes the size of noise concrete: the engine against itself read −10 over 1,000 games.

## ❌ 2026-11-01 — QUEUE #127: RFP 500's third run −17.0 ⇒ pooled +2.3 ± 10.9 — the margin lead was noise; 600 stays

Branch B (RFP 500 pooled 1.76σ after two runs). Binary `chess_engine_uci_damp` both sides (fingerprints base 36,991,901 ·
RFP 500 36,670,022 · RFP 450 34,858,130 · RFP 550 36,533,110), preflight 0 warnings; 0 disconnects, 0 forfeits, no new WSL
dumps. 01:23 → 08:17 Sun. All vs gen 6.4 (RFP 600), 10+0.1, 1,000 g UHO.

| arm | seed | result | Ptnml(0-2) | registered |
|---|---|---|---|---|
| RFP 500 (third run) | 1274 | **−17.0 ± 18.8** (47.6%) | 86-81-197-68-68 | −5 … +20 ✗ (below) |
| RFP 450 | 1275 | −3.5 ± 19.6 (49.5%) | 91-63-192-73-81 | −10 … +20 ✓ |
| RFP 550 | 1276 | +11.1 ± 18.8 (51.6%) | 76-58-202-86-78 | −10 … +20 ✓ |

**RFP 500 over three runs: +13.6, +10.4, −17.0 ⇒ +2.3 ± 10.9 (z 0.42).** The margin curve vs 600 at 10+0.1 is flat from 400 to
600 (400 −5.2 · 450 −3.5 · 500 +2.3 · 550 +11.1 · 600 0) and falls at 800 (−19.8): a plateau, so 600 stays and WAC / SF18 were
not run. 550's +11.1 is the same single-run size RFP 500 started at — not chased.
- Lesson: the whole damp / RFP 500 thread (#124-#127) rode single 1,000-game reads of +13 … +20 (≈ 1.4-2σ). Memory
  `games-harness-null-is-plus4.6-elo-and-true-candidate-spread-is-16` already said a single run under ~+30 is UNRESOLVED.
  The three same-config runs spread more than their error bars predict (χ² ≈ 6.2 on 2 df, p ≈ 0.05) — one more hint that the
  fastchess ± understates run-to-run spread. No A/A control has ever been run on any harness (INSTRUMENT-MAP).

## 🧪 2026-10-31 night — QUEUE #126: RFP 500 replication +10.4 (pooled 1.8σ) · damp on top of RFP 500 −20.9 ⇒ damp PARKED

Binary `chess_engine_uci_damp` both sides (fingerprints base 36,991,901 · RFP 500 36,670,022 · damp + RFP 500 37,179,696),
preflight 0 warnings; 0 disconnects, 0 forfeits, no new WSL dumps. 16:54 Sat → 01:20 Sun.

| leg | seed | games | result | Ptnml(0-2) | registered |
|---|---|---|---|---|---|
| RFP 500 vs gen 6.4 (replication) | 1261 | 1,000, 10+0.1 | +10.4 ± 19.4 (51.5%) | 73-83-173-83-88 | −5 … +20 ✓ |
| damp + RFP 500 vs RFP 500 (head to head) | 1262 | 1,000, 10+0.1 | **−20.9 ± 17.9** (47.0%) | 76-93-201-75-55 | −10 … +15 ✗ (below) |
| RFP 500 vs gen 6.4 | 1263 | 200, 60+0.6 | +15.7 ± 38.5 (52.25%) | 10-15-45-16-14 | −10 … +40 ✓ |

- **RFP 500 at 10+0.1, pooled with #125: +12.0 ± 13.4 over 2,000 g (≈ 1.8σ)** — short of the +2σ bar; queue #127 took its
  branch B (a third run, then RFP 450 / 550 vs gen 6.4). 60+0.6 leans the same way (+15.7), unresolved alone.
- **Damp PARKED** (parked register): on top of RFP 500 it costs ≈ 2.3σ head to head. The indirect read (damp + 500 pooled
  +17.7 minus 500 pooled +12.0 ≈ +6 ± 19) disagrees with the direct one by ≈ 2σ; same knob strings and echoes as the earlier
  runs, so either a tail among ~12 comparisons or non-transitive self-play between close variants. The direct match is the
  sharper instrument (one variance, not two) and is the one acted on.

## 🧪 2026-10-31 — QUEUE #125: damp + RFP 500 replicates (+20.2), but RFP 500 ALONE is +13.6 ⇒ the gain is the margin, not the crank

Vs gen 6.4, 10+0.1, 1,000 g UHO each, binary `chess_engine_uci_damp` both sides (fingerprints base 36,991,901 · damp + RFP 500
37,179,696 · RFP 500 36,670,022 · damp + RFP 400 33,516,985); preflight 0 warnings; 0 disconnects, 0 forfeits.

| leg | seed | result | Ptnml(0-2) | registered |
|---|---|---|---|---|
| damp + RFP 500 (replication) | 1251 | **+20.2 ± 18.8** (52.9%) | 66-68-195-84-87 | −5 … +25 ✓ |
| RFP 500 alone (control) | 1252 | **+13.6 ± 18.3** (52.0%) | 59-84-198-77-82 | −15 … +10 ✗ (above) |

- Damp + RFP 500 pooled with #124: **+17.7 ± 13.4 over 2,000 g (≈ 2.6σ)**.
- The crank does NOT hold by the registered rule (leg 1 must beat the control by > 1σ): +20.2 vs +13.6 ≈ 0.5σ; pooled damp + 500
  vs 500 alone ≈ +4 ± 23. The threats crank was real because RFP 600 alone LOST (−27.5); here 500 alone gains by itself.
- Prediction miss: the #116 plateau (vs 600: 400 −5.2 ± 18.9, 800 −19.8) suggested the margin was flat below 600. 500 alone +13.6
  sits above both neighbours — a possible spike or noise (≈ 1.5σ from the neighbours' mean). Replication decides.
- Legs 3 (damp + RFP 500 at 60+0.6) and 4 (damp + RFP 400) asked the wrong question once the control came in: stopped 4 minutes
  into leg 3 (stop file + runner kill) and replaced by queue #126: RFP 500 replication, damp + 500 vs 500 head to head, RFP 500
  at 60+0.6.

## 🧪 2026-10-31 — QUEUE #124: damp + RFP 500 +15.3 (crank present, 1.6σ) · caps PARKED · passer exemption flat in its venue

Vs gen 6.4 (`THREAT_ORDER_W=100` both sides), 10+0.1 unless noted; 0 disconnects, 0 forfeits, no new WSL dumps. Binaries
`chess_engine_uci_g64pgo` (caps, passer) and `chess_engine_uci_damp` (damp); every fingerprint passed, preflight 0 warnings.
Ran 22:22 Fri → 11:06 Sat.

| leg | seed | games | result | Ptnml(0-2) | registered |
|---|---|---|---|---|---|
| damp (`WIN_V2_DAMP` set, SF11 ×4.69) | 1231 | 1,000 UHO | −5.9 ± 19.9 (49.2%) | 91-77-174-74-84 | −5 … +15 (just below) |
| passer exemption `ENABLE_PASSER_PRUNE_EXEMPT=1` | 1241 | 928 eg_critical | +4.5 ± 10.6 (50.6%) | 8-64-310-72-10 | −10 … +25 ✓ |
| caps + `RFP_MARGIN=500` | 1212 | 1,000 UHO | +7.0 ± 19.1 (51.0%) | 73-82-178-86-81 | −5 … +30 ✓ |
| **damp + `RFP_MARGIN=500`** | 1232 | 1,000 UHO | **+15.3 ± 19.1 (52.2%)** | 72-67-194-79-88 | −5 … +25 ✓ |
| caps, 60+0.6 | 1213 | 200 UHO | −8.7 ± 42.9 (48.75%) | 16-18-36-15-15 | −10 … +40 ✓ (bottom) |

- **Damp: the crank is present by the registered rule** — +15.3 with RFP 500 vs −5.9 without, a gap of +21.2 ± 14.1 (1σ),
  ≈ 1.5σ; the pre-registered park (both legs ≤ 0) does not apply. Against gen 6.4 it is ≈ 1.6σ, not a ship. Confound: RFP 500
  alone is unmeasured on gen 6.4 (RFP 400 alone was −5.2 ± 18.9 in #116, so 500 alone is expected near 0). Next: damp + RFP 500
  on a fresh seed, and RFP 500 alone as the control; if both hold, the ship checks (SF18, Mediocre, plateau).
- **Caps: PARKED** at SF15.1's values (registered: crank flat and 60+0.6 flat ⇒ park). Caps alone pooled ≈ +6 ± 14 (#119 + #122);
  RFP 500 adds nothing (+7.0); 60+0.6 −8.7. Their static gain (eg −5.8%) did not become Elo. Trigger in the parked register.
- **Passer exemption: 0.8σ in its own venue**; a narrow item needs ≥ +2σ there ⇒ not a ship, knob stays default 0. No harm, and
  the span check kept the cost down (bench +2.9% nodes vs the rank-only version's +12%). The venue is draw-heavy (310 of 464
  pairs level), and game 2's position type (a knight-backed passer run in a rook ending) may be rare in it. Goes to the search arc,
  where pruning exemptions are judged with the selectivity rework.

## 🎮 2026-10-30 evening — owner's UI games (gen 6.4 PGO vs SF18, our side with 3-5× the time): 4 losses from won positions

SF18 WDL (4M nodes / move, 1 thread) graded our moves (scratchpad `ui_grade_side.py`). Each loss came from a small edge in a late
middlegame / endgame; the one rook-odds game (equal time) was converted cleanly (no move cost ≥ 2 points).

| game | start | decisive errors (SF18 expected score) |
|---|---|---|
| 1 pawn ending, 13 v 12 pawns | 100% | 11. a5? (Ke2) 95 → 50 · 24. Kf2?? (Kf4) 50 → 0; eval +2.5…+3.8 throughout the draw (the PAWNEND cell doubles it) |
| 2 Greek gift → R+N ending | 99% | 5. Rxe6? (Nxe6) 99 → 58 · 11. Rxb7?? (Kf1) 50 → 6: a knight-backed d-pawn runs d4-d3-d2 |
| 3 same start, 5× time | 99% | 5. Nxe6 found · 10. Re1? (f3) 85 → 52 · 23. Ke4? (h4) 47 → 12 · 24. Rd7?? (h3) 40 → 0 |
| 4 (we are Black) | 100% | 28… Kb8? (a6) 97 → 63 · 45… h4? (Kc8; our d14 picks Kc8, the longer think switched) 48 → 11 |

**Search or eval** (owner: persistence with depth does not prove eval when the search prunes required nodes; scratchpad
`ui_prune.py`, 60 s per position, one process per config). Game 2 move 11: shipped plays Rxb7 at every depth to 17;
`ENABLE_PASSER_PRUNE_EXEMPT=1` finds Kf1 at d13-15; selectivity off (LMR / LMP / futility / RFP / null / razoring) finds it at d11
and the score falls toward the truth ⇒ **the search prunes a ~5-ply pawn-push line**. Game 1 move 24 Kf4: found only by long
thinks (d24+). Game 2 move 5 Nxe6: no config to d17, but game 3's 5× clock found it (deep). Game 1 move 11, game 3 moves 10 / 23:
not found within the ~12 plies full width reaches. ⇒ the passer exemption (span-checked version, never gamed; the rank-only
version over-fired 825k / +12% nodes in the summer) goes to games on eg_critical in queue #124.

## 🧪 2026-10-30 — DAMP-ONLY DRAWISHNESS THRESHOLD (static passes; games queue #124) · caps replication flat

**Caps replication (queue #122, seed 1211): −2.8 ± 20.1** (1,000 g, 49.6%, Ptnml 92-79-159-85-85). Pooled with #119: ≈ +6 ± 14
(≈ 0.8σ). Not a ship; the RFP 500 crank arm and the 60+0.6 leg run overnight. If both are flat, park the caps at SF15.1's values.

**The threshold.** `WIN_V2` (SF11's complexity inputs, unchanged) gets three default-off switches: `WIN_V2_DAMP=1` clamps C ≤ 0
(SF11's middlegame-leg shape: shrinks the leader's edge toward a draw, never adds, continuous at a level score — the signed port
lost −24 because it also added), `WIN_V2_PHASE_MAX` (0 = engine phase256 0 only), `WIN_V2_SKIP_PAWNEND=1`. It runs before the POT
scale, as SF applies initiative before its scale factor. Weights = SF11's ×4.69 (endgame pawn; the term is denominated in endgame
score): PASSED 42 PAWNS 52 OUTFLANK 42 INFILT 56 FLANKS 98 UNWIN −202 BASE −469. Binary `chess_engine_uci_damp`: defaults
249 / 36,991,901 (= gen 6.4), damp 249 / 35,917,541, v1 250 / 35,310,778. Static reads used a separate module build
(`CHESSAI_DIR=/mnt/e/chess_data/so_damp`, new option in `_triangulate_sf11.py` / `_eval_symmetry.py`) so the UI's live module stayed untouched.

Symmetry on the WDL calibration corpus (1,500 light-endgame rows): 0 violations of 6,000 colour / 5,229 file mirrors.
Static WDL MSE by stage (registered: eg −1 … −6%, other stages identical):

| arm | eg | egl | mgl | mg | eg initiative swap | eg scaling swap |
|---|---|---|---|---|---|---|
| gen 6.4 | 290.8 | 275.9 | 390.4 | 576.7 | −7.7% | −12.7% |
| damp 50% | 285.8 (−1.7%) | 274.3 (−0.6%) | = | = | −6.1% | −9.3% |
| **damp 100%** | **282.4 (−2.9%)** | 274.0 (−0.7%) | = | = | −3.5% | −6.3% |
| damp 150% | 281.2 (−3.3%) | 274.8 (−0.4%) | = | = | −0.3% | −4.3% |

Inside the registered range; flattens past 100%, so games run SF11's own weights (no fit). Prediction miss: egl moved too —
engine phase256 reaches 0 on some rows the corpus labels egl (its stage uses its own npm limits); the move is an improvement.
⚠️ It closes half of SF11's initiative swap AND half of the scaling swap: the threshold and the caps overlap (both shrink drawish
edges), and the caps' larger static gain (−5.8%) became ≈ +6 in games. Registered for #123: damp −5 … +15; damp + RFP 500
−5 … +25 (crank present if it beats damp alone by > 1σ); both ≤ 0 ⇒ park with the caps.

## ❌ 2026-10-30 — FIX_LMR_EG=250 (queue #120): −19.8 ± 12.5 in its own venue — the light-endgame LMR bypass is a productive bug

Light endgames (phase_score ≥ 117) return `base` from `reduced_search_depth`: no move-number term, no pin guard, no LMR_EXTRA.
FIX_LMR_EG=250 gives them the ladder's move-number reduction at scale 2.5 (continuing 1.5 / 1.75 / 2.0 / 2.25), i.e. reduces late
moves MORE. Binary `chess_engine_uci_lmreg` (gen 6.4 + the knob, non-PGO, both sides), fingerprints base 36,991,901 / fix 36,739,004,
preflight 0 warnings. eg_critical.epd starts, 10+0.1, seed 1201:

| leg | games | score | Elo | Ptnml(0-2) | registered |
|---|---|---|---|---|---|
| lmreg_eg | 898 of 928 (stopped at 907 by a runner kill; last stats line 898) | 47.2% | **−19.8 ± 12.5** (LOS 0.1%) | 23-86-268-63-9 | −10 … +30 |

Below the registered range by ~3σ where the change fires, so it fails the correctness rule (no harm) without a UHO leg (dropped).
Reading: in light endgames the bushier tree is worth more than the depth that move-number reductions buy — consistent with the
eval gap sitting in endgames. The bypass stays (knob kept, default 0). Open question for the search arc: whether reducing even
LESS there (or less in the 96–116 band) gains. PX passer cells are no longer to be re-judged "with FIX_LMR_EG on".

## 🧪 2026-10-30 — ENDGAME CAPS on gen 6.4 (queue #119): +13.9 ± 18.9, leaning positive, replication overnight
The four material-class caps (built 10-09, never played; round 3's cp-label fit had driven them to ~0) at SF15.1's values:
`POT_V2_WIN_OCBX −42 / OCBX_PC 3, ROOKE −28, QNOQ −27 / QNOQ_MINOR 3, LONEMINOR −64`. Binary `chess_engine_uci_g64pgo`; bench
caps 38,998,902 (base 36,991,901); symmetry 0 violations on 4,000 + 3,170.
- Static WDL by stage (`bench1030/stages_caps.txt`; base in `stages_all.txt`): eg 290.8 → **273.9 (−5.8%)**, egl 275.9 → 274.6,
  mgl 390.4 → 394.1 (+0.9%), mg 576.7 → 576.0; our excess over SF11 −9.5%; the eg scaling swap falls from −12.7% to −2.4%.
  (The q119.log static summary printed SF11's column by mistake; the file is right.)
- Games, 10+0.1, 1,000 g UHO, seed 1191: **+13.9 ± 18.9** (52.0%, Ptnml 67-79-184-87-83), 0 disconnects / forfeits / dumps.
  Registered −5 … +15 ✓. ≈ 1.5σ ⇒ follow-through (queue #121): fresh-seed replication, a crank arm with RFP 500, then 60+0.6.
- Material taper dropped from the overnight plan: static WDL on gen 6.4 worsens monotonically with a lower midgame pawn
  (`EVAL_V2_PAWN_MG` 800 / 650 / 550: mg 583.1 / 595.2 / 606.6 vs 576.7, total 384.5 / 387.7 / 391.1 vs 383.4). The gen 3 retune
  fitted piece values and PST around the flat pawn ⇒ the taper belongs inside the final retune, not on top of the fitted tables.

## 🔎 2026-10-30 — WHERE THE EVAL GAP IS, read only where SF11 is right (gen 6.4, SF18 WDL label, all stages)
Owner's rule: compare term breakdowns with SF11 only on rows where SF11's static read agrees with SF18's searched value.
`_triangulate_sf11.py MODE=egshare WDL=/mnt/e/chess_data/wdlcal STAGES=1 AGREE=<pts> SCALE_US=2.76` (new options: STAGES =
all four stages typed by the corpus stage; AGREE = keep rows where SF11 is within <pts> win% of the label and on its side).
Outputs `/mnt/e/chess_data/bench1030/stages_{all,agree5,agree10,agree15}.txt`. 6,000 rows, 1,500 per stage.

| | no filter | AGREE 15 | **AGREE 10** | AGREE 5 |
|---|---|---|---|---|
| rows kept · SF11 agreement mg / mgl / egl / eg | 6,000 | 4,221 · 56 / 68 / 77 / 80% | 3,629 · **45 / 57 / 69 / 71%** | 2,809 · 28 / 43 / 55 / 61% |
| share of our excess: eg / mg / mgl / egl | 49 / 12 / 13 / 26% | 38 / 26 / 20 / 16% | **41 / 26 / 16 / 16%** | 56 / 19 / 13 / 12% |
| eg: scaling · initiative swap | −12.7 · −7.7 | −7.1 · −5.2 | **−9.0 · −5.9** | −18.7 · −8.5 |
| egl: scaling swap | +3.1 | +8.2 | **+6.6** | +7.2 |
| mg: king safety swap | +3.1 | −10.5 | **−12.4** | −9.4 |
| mgl: king safety swap | +4.3 | −3.1 | **−2.8** | −3.7 |
| egl: passed swap | +2.8 | −2.2 | **−2.6** | −2.8 |
| material swap, ALL | +57.9 | +12.3 | **+19.3** | +23.8 |

(swap = our MSE change if that one pair took SF11's value, % of our total excess on the kept rows; − closes the gap.)

- **Endgame (eg stage) is the largest gap at every threshold**, and SCALING + INITIATIVE close it at every threshold. Scaling
  HURTS one stage earlier (egl +6.6 … +8.2), so a scale factor must be gated to the light endgame, not applied by phase.
- **Middlegame is second where SF11 is reliable** (26% of the excess at AGREE 10 vs 12% unfiltered), and KING SAFETY carries
  about half of it (−12.4% of the total, ≈ 47% of the mg share). Unfiltered, SF11's king safety would hurt (+3.1): the gap
  sits in the subset of middlegames SF11 reads right, i.e. a signal in some positions, not a mean shift. Prior: king safety's
  long failure record (memory ks-twelve-attempt-history…, ks-recall-is-structural…) ⇒ diagnose which component differs before
  any term. Middlegame accuracy has paid ~3× more Elo than endgame accuracy (eval-payoff-is-opening-midgame-not-endgame).
- The filter does not make every swap look good: material still hurts at every threshold, scaling hurts in egl ⇒ the signs
  discriminate. But on kept rows SF11's total is near the label by construction, so swap sizes there run large; rank, don't
  read magnitudes.
- SF11 agrees with SF18 least in the middlegame (45% at 10 points vs 71% in the endgame).

## 📊 2026-10-30 — BENCH REPORT (queue #117): gen 4 (10-20 record) vs gen 6.3 vs candidate C (threats mg 50 / eg 100 + RFP 600)
Box idle (one process at a time). Outputs `E:/chess_data/bench1030/`. Fingerprints: gen 6.3 256 / 42,263,170 / 3.938 · C 249 /
36,991,901 / 3.903.

| measure | gen 4 (10-20) | gen 6.3 | C | reference |
|---|---|---|---|---|
| STS300 @ 249,014 nodes | 1,883 (10-07 ship 1,838; 09-22 1,689) | 1,890 | **1,944** | SF1.1 1,991 · SF11 2,374 · SF18 2,605 |
| WAC @ 249,014 nodes | 252 | 249 | 247 | SF11 266 · SF18 269 |
| STS300 d10 | 2,115 | 2,074 | 2,003 | SF11 d10 1,983 (reproduced) |
| STS full d10 (15,000) | 9,727 | 9,822 | **10,063** | — |
| WAC at LIGHTNING: solved · mean depth (non-mate) | 254 · 13.8 | 267 · 14.94 | 264 · **15.32** | — |
| WAC speed, Cython, pinned, max of 3 | 397k nps | 935k (gen 6.2 923k) | 921k (threats at RFP 1000 923k) | — |
| UCI `bench` (PGO), 3 alternating reps | — | 1.17M nps · 36.1 s | 1.16M nps · **31.8 s** | — |
| static win% MSE, own-play val (SF18 d14 cp label) | 171.5 (10-07 ship) | 158.6 | **147.5** | SF11 151.4 · SF15.1c 192.4 · SF15.1n 72.8 · SF18 61.9 |
| static win% MSE, diverse val | 123.6 (10-07 ship) | 118.1 | **107.7** | SF11 95.3 · SF15.1c 139.2 · SF15.1n 61.6 · SF18 68.9 |
| static WDL MSE, calibrated (5,988 rows) | 390.8 | 390.8 | 384.2 | SF11 334.9 · v1 566.2 |
| d10 WDL MSE, calibrated | 212.4 | 214.2 | 209.9 (−1.9%, ≈ 1σ paired) | v1 320.7 |

- The threats term costs ≈ 1% nps (inside the spread); C's RFP 600 cuts bench time 12% at equal depth, so equal-time depth
  rises +0.4 ply over gen 6.3 (LIGHTNING) and +1.5 ply over gen 4.
- Fixed-depth STS300 falls with C (a tighter margin prunes more at the same depth); the larger full STS (+241) and equal
  nodes (+54) both rise. Equal nodes is the honest reading. The gap to SF11 there: 491 at gen 4 → 430.
- ★ C's static beats SF11 on the own-play ceiling for the first time (147.5 vs 151.4, cp label). On the WDL label SF11 still
  leads (334.9 vs 384.2): the cp label is material-scaled and kinder to us in drawish endings (memory sf-cp-labels-are-material-scaled-use-wdl).
- By stage on WDL (calibrated, static, ours vs SF11): mg 577 vs 538 · mgl 391 vs 362 · egl 276 vs 230 · eg 292 vs 209. The
  endgame half carries most of the gap; gap map unchanged from 10-29 (minor-only endings and pawn-up equal-piece rows).
- ★★ **SF11 term counterfactual on the WDL label** (`_triangulate_sf11.py MODE=egshare WDL=`, 3,000 endgame rows,
  phase256 < 128; one SF11 pair swapped in, % of our excess, − closes it): C's excess 60.8 per row (gen 6.3 67.1: the threats
  term closed 9%). 97% of the excess sits on rows SF18 calls level ⇒ draw recognition again.

  | SF11 pair | ALL | minor only | rook only | rook + minor | mixed / imbalanced | pawn endings |
  |---|---|---|---|---|---|---|
  | initiative | **−17.2%** | −4.6 | −4.1 | −3.0 | −6.4 | +0.9 |
  | scaling | **−12.7%** | **−15.8** | −4.9 | −2.1 | +6.3 | +3.8 |
  | threats | +7.1% (ours now better; gen 6.3 −2.0) | | | | | |
  | imbalance / passed / placement / pawns / material | +19.8 / +15.2 / +6.3 / +5.0 / +3.0 (ours better) | | | | | |

  The 10-07 cp-label run said SF11's scaling would HURT (+85%) and threats was the big closer (−75%); on WDL the threats
  share is taken and scaling HELPS, concentrated in minor-only endings, while hurting in mixed / imbalanced ones ⇒ a
  class-gated scale factor, not a global one. Initiative helps in every ending type. Upper bounds (a whole SF11 pair
  swapped in); games decide, and endgame accuracy has paid ~3x less Elo than opening / middlegame accuracy.
- Record check of the two items this points at (10-30):
  - **Scaling.** The shipped `POT_V2_WIN` already is SF's scale-factor form (pure OCB only), and gen 4's `ONEMINOR=16` cell
    pushes minor-only endings the OTHER way (more confident). Static WDL called that cell wrong (+14% on minor-only rows,
    POT brief 10-19) and games kept it (one-minor starts z ≈ +2.9), so this table is the instrument that already lost that
    vote. A flat per-class multiplier is pre-refuted by the gap map (a per-class constant recovers almost nothing). What is
    untested in games: SF's CONDITIONS as the existing caps `POT_V2_WIN_OCBX / ROOKE / LONEMINOR / QNOQ`, all at 0 and
    screened only on the cp label (10-07, "no harm"). Gaming those needs no code.
  - **Initiative.** The additive SF11 port `WIN_V2` lost −24.9 / −22.9 Elo on fresh seeds (resolved: the sign(T)·C form is
    discontinuous at 0). A continuous form is untested; the 10-18 complexity scaler was parked on the cp label. New code.

## ✅ 2026-10-29/30 — SHIP CHECKS for candidate C (threats mg 50 / eg 100 + RFP 600; queue #116): every gate passes
Binary `chess_engine_uci_thr2`, gen 6.3 TM knobs both sides; fingerprints base 42,263,170 · C 36,991,901 (C@800 40,659,007,
C@400 33,836,081). 0 disconnects / stalls and 0 time forfeits by us in every leg.

| leg | result | registered |
|---|---|---|
| self-play vs gen 6.3, 10+0.1, 1,000 g, fresh seed 1161 | **+60.0 ± 19.9** (Ptnml 56-57-166-102-119) | +35 … +75 ✓ |
| WAC at 250k nodes (tactical veto) | C 247 / 300 vs gen 6.3 250 (d10: 249 vs 256) | ≤ 5 below ✓ |
| SF18 @1100, 500 g each | C 54.0% (seed 1122; gen 6.3 53.8% in #112) · seed 1162: **C 55.4% vs gen 6.3 53.8%** (+1.6 points, ≈ +11 Elo, ≈ 0.6σ); collapses 65 vs 72 | pooled > −1σ ✓ |
| self-play vs gen 6.3, 60+0.6, 200 g, seed 1163 | **+61.4 ± 45.1** (Ptnml 12-8-39-15-26) | +20 … +80 ✓ |
| vs Mediocre 0.5, 60+0.6, seed 1071 | **+208.7 ± 86.9 on 80 g** (gen 6.3 +113.3 ± 45.9 on 200) | not below gen 6.3 by > 1σ ✓ |

- Self-play pooled with #115's +73.0 (seed 1153): ≈ +66 over 2,000 games.
- The 10-08 record of the term (+32 self-play, −5 ± 9 vs SF18) no longer holds with the margin: SF18 is now level to slightly
  positive (not resolved).
- Mediocre stopped at game 94: "mediocre engine startup failure: Engine didn't respond to uciok after startup" (fastchess
  restarts the engine every game; the one "timeout" in the report is that). First occurrence in our logs. The resume file
  (`config.json` in the fastchess working directory, which is also the untracked `NN Engine/config.json`) is overwritten by
  the next match, so the leg cannot be resumed; 80 games already resolve the gate.
- Plateau around 600 (10+0.1, 1,000 g each, vs C at 600; 0 disconnects, 0 forfeits, no new WSL dumps):

  | arm vs C | result | Ptnml | registered |
  |---|---|---|---|
  | RFP 800 (seed 1164) | **−19.8 ± 19.4** | 92-89-173-76-70 | −30 … +10 ✓ |
  | RFP 400 (seed 1165) | −5.2 ± 18.9 | 80-80-188-79-73 | −40 … +10 ✓ |

  600 stays. Not a spike: the loosening side falls off (800 ≈ −2σ), the tightening side is flat to 400, so the optimum
  sits at or slightly below 600. Queue #117 (bench report) runs with RFP 600.
- vs Stockfish 1.1 at time odds (us 60+0.6, it 20+0.2), queue #118, 200 g each, seed 1082 = #108's openings (not a ship
  gate; 0 disconnects, 0 forfeits, no new WSL dumps):

  | engine | score | Elo | Ptnml |
  |---|---|---|---|
  | gen 6.2 (#108, binary `_c2h`) | 21.0% | — | — |
  | gen 6.3 | 29.25% | −153.4 ± 47.4 | 39-20-30-7-4 |
  | C | **29.5%** | −151.4 ± 49.8 | 40-21-26-7-6 |

  Paired by opening (all 100 openings in common, `scratchpad` script over the three PGNs): **C − gen 6.3 +0.25 points,
  s.e. 3.9** (registered −3 … +8 ✓, flat: the eval term is neutral against a stronger external engine, as SF18 read it).
  Gen 6.3 − gen 6.2 +8.25 points, s.e. 3.9 (≈ 2.1 s.e.); a different build and day, so read it as "threat ordering at least
  did not hurt here", not as a resolved +70 Elo. Pairing by opening barely narrows the error against an external engine
  (3.9 vs ≈ 4.5 unpaired).

## 🗺️ 2026-10-29 — WDL GAP MAP vs SF11 (static, existing dumps; `diagnostics/_wdl_gap_map.py`)
Reproduces the record (calibrated WDL MSE ours 390.8 · SF11 334.9 · v1 566.2; excess 55.9 per row). Our static = gen 4..6.3.

| class (by ending / imbalance) | n | ours − SF11 per row (± 1 s.e.) | share of excess | left after a per-class own-scale refit | threats mg 50 change |
|---|---|---|---|---|---|
| minor-piece-only endings | 631 | **+177 ± 29** | **33%** (on 11% of rows) | +148 | −7 |
| equal pieces, one side a pawn up | 1,116 | **+122 ± 22** | **41%** | +121 | −18 |
| minor vs pawns | 1,155 | +64 ± 15 | 22% | +69 | −1 |
| rook-only endings | 566 | +62 ± 22 | 10% | +63 | +2 |
| pawn endings | 144 | −67 ± 47 (we are better) | −3% | −62 | +7 |

By stage: eg +84 (37%) · egl +58 (26%) · mg +44 (20%) · mgl +37 (17%). Rows SF18 calls level (< 10 win% points from 50):
+103 ± 17, 41% of the excess. ⚠️ ending-type and imbalance classes overlap; shares within one dimension sum to 100%.
- ★ **The gap is SHAPE, not magnitude:** refitting each class at its own constant scale recovers almost nothing (minor
  endings 404 → 374, pawn-up 606 → 604). A uniform "scale down in class X" will not close it; SF11 knows WHICH of these
  positions are won. Its candidates: the specialised endgame functions and scale factors (KBPKB / KBPKN / KNPKB / KBPPKB,
  opposite bishops, pawns on one flank) and the initiative / complexity term that shrinks an endgame edge.
- ★ **It is DRAW RECOGNITION.** On rows SF18 calls won (> 30 points from level) we and SF11 err alike (bias toward drawish
  −6.6 / −7.7 in minor endings, −18.5 / −16.7 pawn-up). On rows SF18 calls drawn (< 10) we sit about twice as far from 50:
  minor endings 26.7 vs 13.5 win% points, minor vs pawns 27.3 vs 16.5, rook endings 19.8 vs 14.5, pawn-up 22.4 vs 17.5.
- The 10-07 cp-label counterfactual said SF11's scaling would HURT (+85%) — that label is material-scaled, the one most
  likely to reward over-confidence in drawish endings. Next measurement: that counterfactual on the WDL label.
- Threats mg 50 helps most in pawn-up (−18), rook + minor and queen-vs-pieces (−14 / −16); not in minor endings.
- ⚠️ Memory eval-payoff-is-opening-midgame-not-endgame: an eval gain has paid ~3x less Elo in deep endgames than in the
  opening / middlegame. The biggest static gap is in the cheapest-paying phase; judge any fix in games, where it fires.

## ⭐ 2026-10-29 — THE CRANK IN GAMES (queue #115): with threats in eval, RFP 600 turns from −27 into +35 on top of the term
Same binary and control as #114 (gen 6.3, RFP 1000); 10+0.1, 1,000 g each, 0 disconnects, 0 forfeits, 0 dumps.

| vs gen 6.3 | RFP 1000 | RFP 600 | gain from 600 |
|---|---|---|---|
| no threats term | 0 | **−27.5 ± 19.1** (seed 1151) | −27.5 |
| threats mg 0 / eg 100 | +31.0 ± 19.1 (#114) | **+39.1 ± 19.1** (seed 1152) | +8 ± 27 |
| threats mg 50 / eg 100 | +38.4 ± 19.7 (#114) | **+73.0 ± 19.3** (seed 1153) | **+35 ± 28** |

- Registered: RFP 600 alone −20 … +10 (just below ✗); both crank arms above it ✓ and above their RFP 1000 forms ✓.
- The memory a-truer-eval-buys-pruning-headroom, now in games: the tighter margin loses on the gen 6.3 eval and wins with
  the term. Interaction (mg 50): +35 − (−27.5) ≈ +62 ± 39 (95%), about 3σ. The d10 crank screen (10-28) pointed the same way:
  the threats arms kept their accuracy at RFP 600 while the base lost 1.9%.
- Every cell is a separate seed against the same control, so the differences are unpaired.
- ▶️ Candidate C = mg 50 / eg 100 + RFP_MARGIN 600 (bench 36,991,901 with ordering). Queue #116 (restarted 12:35, before
  any game of its first form ran): fresh-seed 10+0.1, WAC at 250k nodes (tactical veto), SF18 @1100 on two seeds (1122 paired
  with gen 6.3's 53.8%, fresh 1162 for both), 60+0.6, Mediocre, then the RFP 800 / 400 plateau around 600.

## ✅ 2026-10-29 — THREATS IN EVAL re-test, step 3 (games, queue #114): both reduced-mg forms clearly positive on gen 6.3
Binary `chess_engine_uci_thr2`, both sides `TM,THREAT_ORDER_W=100` (= gen 6.3); arm adds the TH legs with the phase weights
below. 0 disconnects, 0 forfeits, 0 dumps.

| arm vs gen 6.3 | result | Ptnml | registered |
|---|---|---|---|
| mg 50 / eg 100, 10+0.1, 1,000 g (seed 1141) | **+38.4 ± 19.7** | 57-81-170-79-113 | −10 … +15 ✗ (above) |
| mg 0 / eg 100, 10+0.1, 1,000 g (seed 1142) | **+31.0 ± 19.1** | 64-63-188-90-95 | −10 … +10 ✗ (above) |
| mg 50 / eg 100, 60+0.6, 200 g (seed 1143) | **+61.4 ± 42.8** | 10-9-40-18-23 | (best arm's long-clock check) |

- Both forms are about 3σ positive on separate seeds, and the term's gain grows at the longer clock. At #111 the full-strength
  form (100/100) on top of ordering added ≈ −2, so the change is the middlegame weight, as the static screen pointed to (mg half
  worse than off, eg half better).
- Neither 10+0.1 result was predicted: the d10 win% reads had all forms within noise. The game result is the deciding
  instrument here; the d10 accuracy read did not foresee it.
- mg 50 taken forward (higher point estimate, the 60+0.6 leg). Ship checks: queue #116 (fresh-seed 10+0.1 re-run, SF18 @1100
  paired with #112's gen 6.3 run, Mediocre 60+0.6 on #112's openings), chained after the crank queue #115.

## 🧪 2026-10-28 — THREATS IN EVAL re-test, step 1 (static): the middlegame half is the problem, not a weak endgame half
New knobs `THREAT_V2_MG_PCT` / `THREAT_V2_EG_PCT` (852057b), TH legs as before, static win% on the 5,988 rows, paired vs gen 6.2
static (WDL label, calibrated, ± 1 s.e. game-clustered):

| mg / eg | WDL calibrated | cp label calibrated |
|---|---|---|
| 100 / 100 (the old form) | +4.9 ± 4.9 (+1.3%) | +0.5 ± 1.1 |
| **0 / 100** | **−7.1 ± 2.1 (−1.8%)** | **−2.3 ± 0.5 (−2.2%)** |
| 0 / 150 | −5.0 ± 3.0 | −1.6 ± 0.8 |
| 0 / 200 | +0.5 ± 3.9 | +0.4 ± 1.0 |
| 50 / 100 | −6.6 ± 3.1 | −2.4 ± 0.8 |
| 50 / 150 | −3.0 ± 3.8 | −1.2 ± 1.0 |
| 100 / 150 | +9.8 ± 5.6 | +2.1 ± 1.3 |
| 100 / 200 | +17.8 ± 6.0 | +5.0 ± 1.4 |

- Removing the middlegame half turns the term from net 0 into a clear static gain on both labels (3.4σ WDL, 4.6σ cp). Raising
  the endgame half makes it worse, so my "endgame half too weak" guess was wrong: the endgame half is about right as is.
- On the SF11 yardstick: SF11 static leads gen 6.2 by 55.9 on this table, so 0/100 closes about an eighth of it.
- Fits the 10-05/07 verdict "tactical ⇒ search's" for the middlegame (search resolves those threats; ordering now does it
  faster), while in the endgame the threats are structural enough to belong in the eval.
- d10 with ordering on, paired vs `d10_g62ord` (WDL calibrated): 0/100 −1.3 ± 4.3 (−0.6%) · 50/100 −5.5 ± 4.4 (−2.6%) · old
  100/100 −4.0 ± 4.8 (−1.9%): all within noise; the static edge of 0/100 does not carry to depth. Per stage, every form keeps
  the `egl` gain (0/100 −15.2 ± 7.6, 50/100 −13.6 ± 8.0, 100/100 −21.7 ± 8.1) and none is significantly worse in `mg`
  (0/100 +15.7 ± 10.5, 50/100 +6.8 ± 11.2). Stop rule (step 1) passed narrowly; d10 is the depth-matched read, so 50/100
  goes to games first, with 0/100 alongside (queue #114, at the shipped RFP 1000).
- ★ The crank (owner 10-28: "static correctness should at least translate as we improve on the static read parts of the
  search"; memory a-truer-eval-buys-pruning-headroom). d10, ordering on, `RFP_MARGIN` 1000 (shipped v2) → 600, WDL calibrated:

  | arm | vs base @1000 | vs base @600 | median nodes |
  |---|---|---|---|
  | base @600 | +4.0 ± 3.0 (+1.9%) | — | 169,123 (−14%) |
  | 0/100 @1000 | −1.3 ± 4.3 (−0.6%) | | 196,667 |
  | 0/100 @600 | **−4.1 ± 4.0 (−1.9%)** | **−8.1 ± 3.8 (−3.7%)** | 170,806 |
  | 50/100 @1000 | −5.5 ± 4.5 (−2.6%) | | 197,066 |
  | 50/100 @600 | −4.1 ± 3.8 (−1.9%) | **−8.1 ± 3.3 (−3.7%)** | 171,617 |

  The tighter margin costs the base accuracy but costs the threats arms none: 0/100 at 600 is more accurate than the base
  at 1000 on 13% fewer nodes, and its lead over the base at the same margin grows from 0.3σ to 2.1σ. The crank signature, as
  in 09-06. One crank point; the interaction itself has no error bar. ⚠️ WAC at RFP 600: 245/300 (base 256) — a tactical
  cost to watch in games. Queue #115: the 2×2 in games (base @600, 0/100 @600, 50/100 @600, each vs the base @1000).

## 🧪 2026-10-27 evening — THREATS: win% accuracy on SF18 labels (before the #111 games)
`_v1_v2_accuracy.py`, 5,988 held-out quiet own-play rows (`E:\chess_data\wdlcal`), SF18 d14 labels; arms on gen 6.2 code
(`V2_PRESET=shipped`). TH = `THREAT_V2_PCT=100,THREAT_V2_HANGING=1,THREAT_V2_KING=1,THREAT_V2_PAWN_TARGETS=1`; ord =
`THREAT_ORDER_W=100`. Paired vs gen 6.2 on common rows, ± = 1 s.e. from a bootstrap that resamples whole games (3,222 games);
calibrated = each arm at its own best global scale (grid now 0.3–6; at 2.5 every WDL arm was pinned at the ceiling).

| arm | WDL raw | WDL calibrated | cp-label raw |
|---|---|---|---|
| static TH | −1.5% (−9.5 ± 2.5) | **+1.3% (+4.9 ± 4.9)** | −0.3% (−0.3 ± 1.0) |
| d10 TH | −1.9% (−8.9 ± 3.0) | **−2.0% (−4.2 ± 4.0)** | −3.8% (−2.1 ± 1.9) |
| d10 ord | +0.8% (+3.9 ± 2.8) | +1.5% (+3.2 ± 3.3) | +3.7% (+2.1 ± 1.8) |
| d10 TH + ord | −1.0% (−4.5 ± 3.7) | −0.4% (−0.8 ± 4.4) | +0.7% (+0.4 ± 2.4) |

- The 10-08 "d10 −7.8%" (cp label) does not survive: on the WDL label the d10 gain is about 2%, one sigma once scale is
  removed. The raw WDL gain is mostly scale: every arm is under-confident against SF18's WDL (best d10 scale ≈ 3.2) and the
  threats term makes evals slightly larger. Statically, threats are no better once scaled (+1.3%, worse, 1σ).
- Where it helps: the `egl` stage at d10 on both labels — WDL calibrated 175.2 → 157.3 (−10%), cp label 51.4 → 43.0 (−16%);
  `both` shows the same (155.6). Paired, game-clustered: WDL −17.8 ± 8.0 (2.2σ), cp −8.6 ± 4.9 (1.8σ); `both` −19.6 ± 7.6.
  Other stages are within one sigma. It is the best of four stages, picked after looking, so treat it as a lead, not a result.
- Against the reachable yardstick, SF11 static (WDL, calibrated, paired vs gen 6.2 per stage): SF11 is better by mg −44 ± 19,
  mgl −38 ± 13, egl −58 ± 11, eg −84 ± 16 (8%, 9%, 20%, 29% of our error) — the static gap is largest in endgames. Static
  threats: egl −11.8 ± 5.4 (closes about a fifth of that stage's gap) but mg +30.9 ± 16.4 (worse); the cp label agrees on
  both signs (egl −3.8 ± 1.6, mg +7.3 ± 3.5). The term carries SF11's mg/eg ratios under one PCT (`eval_v2.cpp:2011`), so a
  separate eg weight is the obvious tuning axis.
- Ordering costs a little accuracy at equal depth (+1.5%, 1σ), as expected from a search that visits 8.5% fewer nodes;
  its case rests on time-to-depth, which the games measure.
- Cython fingerprint matched gen 6.2 (257 / 46,196,950); W100 256 / 42,263,170; first-move cutoff rate 90.0% → 89.7%.

## 🧪 2026-10-27 — CORRHIST (CORR2 consensus form), QUEUES #107/#108: no gain at 10+0.1, unresolved at 60+0.6
Binary `chess_engine_uci_c2h`; every arm vs the same binary with the gen 6.2 TM knobs only; 0 disconnects, 0 forfeits, 0 dumps.

| arm | TC | games | result | registered |
|---|---|---|---|---|
| **A** `CORR2=1` | 10+0.1 | 1,000 (400 + 600, seeds 1072 / 1081) | **−8.7 ± 18.4** (+18.3 then −26.7) | +0 … +20 ✗ |
| **A** `CORR2=1` | 60+0.6 | 200 | −26.1 ± 44.7 | +5 … +25 ✗ (unresolved) |
| **C** `CORR2=1,CORR2_GLOBAL=1` | 10+0.1 | 400 | **−199 ± 38** | −10 … +5 ✗✗ |
| **D** `CORR2=1,CORR2_QS=0` | 10+0.1 | 400 | −16.5 ± 28.7 | ≤ A ✓ (≈ A) |

- A's pooled interval excludes the +20 top of the prior; the point is negative. As built, corrhist does not pay.
- C was a mis-designed control, not a sign bug: one shared slot per colour under gravity with bonuses up to ±256/1024 follows the
  last few updates, so every read applies a near-random correction of up to ~1 pawn. Read: corrections of this size move play a
  lot, and position keying is what keeps them from being noise. Verified (`corr2_seq.py`, 3 games, movetime 300, ~7M reads each):
  mean |corr| A 127 mp vs C 520 mp; reads > 400 mp A 5.2% vs C 57.9% (> 800 mp: 0.06% vs 24%); decisions flipped A RFP 1.1% /
  stand-pat 1.8% vs C 3.7% / 7.3%.
- D ≈ A: removing the qsearch application neither rescues nor sinks it.
- Open hypothesis (not tested): A's corrections are too large / too noisy (mean |corr| 0.16-0.23 pawn, 1-2% above 0.8 pawn).
- Magnitude screen (queue #109, 10+0.1, 1,000 g each, same opponent): half weights `CORR2_WP=175,CORR2_WN=200` −2.4 ± 19.6
  (registered −5 … +15 ✓, seed 1091); quarter weights `CORR2_WP=88,CORR2_WN=100` +7.6 ± 20.0 (registered −5 … +10 ✓, seed
  1092). Full → half → quarter reads −8.7 → −2.4 → +7.6: smaller corrections score better, but every step is inside one sigma
  and zero weight is the control itself, so no level is shown to beat it. The quarter arm was positive, so by the stop rule it
  is re-run on a fresh seed (queue #110, seed 1093, registered −10 … +10; ≤ 0 parks corrhist).
- #110: quarter weights again +3.5 ± 19.2 (Ptnml 77-82-173-90-78; 0 disconnects, forfeits, dumps), in the band. Pooled with
  #109, +5.5 ± 14 over 2,000 games: positive, not resolved. Corrhist stays parked; the quarter weights are the retune start.

## ⏱️★★★★ 2026-10-26 evening — THE START RULE (queue #106): everything together +59.6 ± 46 vs gen 6.1
60+0.6, 200 g each vs the no-knob binary (= gen 6.1), `chess_engine_uci_tm4b`; 0 disconnects, 0 forfeits, 0 dumps.

| arm | result | registered |
|---|---|---|
| **D** TM_START=175, TM_SINGLE=1 | **+3.5 ± 44.1** (84-82-34) | −10 … +30 |
| **E** D + TM_SCALE=7, TM_NORM=95, TM_OPT_PLY=1 | **+59.6 ± 46.1** (101-67-32), 2.5σ | +5 … +45 |

Mean s/move by move number (`time_by_phase.py`), arm vs control:

| | 1–20 | 21–40 | 41–60 | 61+ |
|---|---|---|---|---|
| D | 1.70 vs 2.81 | 1.35 vs 1.35 | 1.09 vs 0.61 | 0.81 vs 0.59 |
| E | 1.85 vs 2.84 | 1.63 vs 1.35 | 1.17 vs 0.61 | 0.65 vs 0.58 |

- The front-loading is fixed in both arms: about 35% less time in moves 1–20 and nearly double after move 40.
- The start rule alone is flat, and the step 4 factors alone were +7 … +24 (#104/#105). Together they are +60. The point estimate sits above the
  registered band; picking the larger of two arms inflates it a little. Not explained yet: a guess is that the factors' "spend more here"
  decisions were wasted while every move overshot.
- E's games are shorter (636 vs 1,477 moves past move 60 in D's match).
- **Candidate gen 6.2 = E.** Mediocre confirmation in queue #107 (gen 6.1 was +96.2 there).
- Corrhist stage 1, correction size over 4 game sequences (1 s/move, `chess_engine_uci_c2h`): mean |correction| 161–234 mp per read;
  25–32% of reads under 50 mp, 13–19% over 400 mp, 1–2% over 800 mp. Bench NPS with CORR2 on: −2.3% (3 alternating pairs).

## ⏱️★★ 2026-10-26 — TIME MANAGER STEP 4, ARMS ALONE (queue #104): all positive, none resolved
- Knobs (6f0affc): `TM_SCALE` (1 node share, 2 stability, 4 score drop; Berserk's shapes), `TM_NORM`, `TM_OPT_PLY`.
- Probe (`diagnostics/_tm_factor_probe.py`, 600 middlegame positions at 2.5 s): the best move's share of root-move nodes has median
  **0.40** (p10 0.14, p90 0.81), so our root search spreads effort widely. That sets f_nodes median 1.81 → TM_NORM 55, and
  stability × drop median 0.606 → TM_NORM 165.
- **Results** (60+0.6, 200 g each vs the no-knob binary = gen 6.1, `chess_engine_uci_tm4`; 0 disconnects, 0 forfeits, 0 dumps):

| arm | result | registered | mean s/move, arm vs control |
|---|---|---|---|
| **A** node share (NORM 55) | **+7.0 ± 41.3** | 0 … +25 | 1.63 vs 1.66 |
| **B** stability × drop (NORM 165) | **+24.4 ± 40.7** | −10 … +15 | 1.72 vs 1.73 |
| **C** ply growth (SF 15.1 curve) | **+12.2 ± 40.9** | −10 … +20 | |

- The normalisation held (A and B within 1–3% of the control's time), so A and B measure redistribution, not extra time.
- ⚠️ **C did not fix the front-loading.** Moves 1–20: 2.97 vs 2.81 s; moves 21–40: 1.21 vs 1.38 s. The SF 15.1 ply growth is too
  gentle against a shrinking clock.
- Each arm took about 3.4 h, not 2.6.
- Next: the combined arm (queue #105 stage 1, TM_NORM 95). A +15 … +30 effect needs about 600–800 g to resolve.

**Queue #105 (0 disconnects, 0 dumps):**

| match | result | registered |
|---|---|---|
| all three step 4 features (TM_SCALE=7, TM_NORM=95, TM_OPT_PLY=1), 200 g | **+22.6 ± 43.9** | +0 … +35 |
| gen 6.1 vs Mediocre at **40/60 repeating**, 100 g | **+56 ± 64**, depth 14.1 vs 13.4, 1.64 vs 1.12 s/move, longest move 7.0 s | +0 … +150 |
| gen 6.1 (60+0.6) vs SF 1.1 at **3× time odds** (20+0.2), 100 g | **−215 ± 70** (22.5%) | −150 … −350 |

- **40/60:** the movestogo path works. The 2 forfeits there are both Mediocre's; we had 0.
- **SF 1.1:** 0 forfeits.
- **Root cause of the front-loading, found while re-reading the research:** both sides spent about 84 s (60 s + 40 increments) on moves
  1–40 in every arm. The soft stop acts only after the iteration that crosses the optimum, so a move spends about 1.3–1.5× the optimum.
  The references prevent this with a rule on when to start the next iteration:
  - SF stops going deeper past 50% of its target;
  - Weiss "don't start an iteration you can't use" (+57 Elo at its introduction);
  - Velvet starts an iteration only if 1.75× the last one fits.
- Ours, measured: the next iteration costs about 1.8× the last one.
- **`TM_START=175` and `TM_SINGLE`** (forced move → stop after the first iteration) were built in 8e420ca and go to queue #106.

## ⏱️★★★★ 2026-10-25 — TIME MANAGER STEP 1: +85 self-play, +96 vs Mediocre at 60+0.6
Research and design: [TIME-MANAGER-RESEARCH-2026-10-25.md](../archive/search/TIME-MANAGER-RESEARCH-2026-10-25.md). The cause of the clock gap is our start
rule. It compares the last iteration's own duration with budget × the preset's MOVE_TIMES ratio (STANDARD 6/45 = 0.133), so we used
about 0.3–0.55 of the budget. Measured cumulative iteration growth is 1.93 per iteration (30 positions, 8 s).

**Step 1 (`TM_MODE=1`, 28b0e97):**
- Allocation: optimum = min(0.025, 0.214·T/left)·left, with left = T + 49·inc − 52·MO; maximum = min(5·opt, 0.8·T − MO).
- Stop after the iteration that ends past the optimum, independent of the preset. UCI `Move Overhead` (default 30).
- Bench, movetime and fixed depth are node-identical.

**Queue #102** (plain `chess_engine_uci_tm1`; the control is the same binary without knobs; -recover):

| match | result | registered |
|---|---|---|
| self-play, 60+0.6, 200 g | **+85.0 (95% +40.7 … +132.3)**, 62.0%; pentanomial 11/5/37/19/28 | +25 … +70 |
| vs Mediocre 0.5, 60+0.6, 200 g | **+96.2 (95% +51.9 … +143.8)**, 63.5% | +35 … +75 |

- Mediocre baseline: gen 6 +7.4 (−39 … +54), 200 g pooled. Both point estimates are above their ranges; both ranges lie inside the CIs.
- 0 disconnects, 0 new crash dumps.
- **All 3 time forfeits are Mediocre's** (645–907 ms overruns). Its baseline rate was 4 / 200, so the forfeits do not explain the gain.

**Time per move**, mean s, at 60+0.6:

| moves | tm1 | gen 6 | Mediocre |
|---|---|---|---|
| 1–20 | 2.83 | 1.03 | 1.80 |
| 21–40 | 1.36 | 0.94 | 1.34 |
| 41–60 | 0.60 | 0.91 | 1.05 |
| 61+ | 0.58 | 0.75 | 0.80 |

- Moves 1–40 average ≈ 2.1 s (registered 2–3 s). Depth is 13.4 vs gen 6's 12.9, and 13.8 vs Mediocre's 13.8.
- ⚠️ **The flat 1/40 budget front-loads.** After move 40 it plays at about the increment, below both opponents. SF's optimum grows with ply, which is the candidate for step 4; the owner keeps the standard form for now.

**Step 2 (ID from depth 1): dropped for now.**
- The depth-3 first pass takes median 1 ms, p99 5 ms, max 10 ms (1,000 UHO positions). Depth 1 would save at most a few milliseconds.
- Doing it needs the pre-search hard-off path at depth ≤ 2 (a pre-search of depth ≤ 1 leaves empty second-level lists).
- Revisit inside step 4's low-time policy: a hyper-fast TC test with overrun and forfeit counts.

**Queue #103: gen 6.1 vs Stockfish 1.1 (2008), 60+0.6, 100 g: −463 (95% −685 … −361), 6.5%** (+4 −91 =5); pentanomial 42/4/3/1/0.
- The build is native: `/mnt/e/chess_data/engines/sf1.1/stockfish-1.1`. Its `init_safety()` reads `SafetyTable[100]`, which at `-O2`
  makes GCC derive wrong loop bounds and crash, so it is built with `-fno-aggressive-loop-optimizations`; the source is untouched.
- The match was fair: SF 1.1 ran single-thread at 1.5M nps against our 1.04M, used less time (1.43 vs 1.67 s/move), and reached
  depth 14.8 against our 13.4.
- Registered −100 … −350, so it is far stronger than expected. At equal time it cannot resolve our progress; to rotate it in, give it
  a time handicap.
- Step 3's st=1 stage was dropped before launch (below).

**Step 3 (`TM_PARTIAL=1`, 616a7a5 / d1807e9):**
- A cut iteration's best completed move is played if it scored above the cut pass's alpha. Bench identical.
- Probe, 40 positions at movetime 1000: 40 cuts, 9 usable, 3 changed the move (≈ 7.5% of fixed-time moves).
- `PARTIAL_DIFF` (Debug stderr) logs each change, for judging the two moves with SF18. The test plan is to be discussed with the owner.

## 🐛★★★★ 2026-10-24 — THE NIGHTLY SEGFAULT, GEN 6 (speed batches + crash fix + eval-cache form + normal footprint)
**Queue #96 (overnight):** footprint A (QCACHE_LOG2=20) **+9.6 ± 30.6**, nps +1.2% · B (TT 2^22, MG/EVAL 2^20) **−7.0 ± 31.8**, nps
−2.8% ⇒ both no harm · fixed-node identity: production→sb2 and sb2→sb2pgo 0/120 diverged each · **batch 2 vs production +30.5 ±
28.3 (54.4%), real-play nps 810k vs 692k = +17.1%** (bench said +12%; at st=1 the old 134 MB decay walk fired about once per move)
· PGO vs batch 2: nps +4.4%, but the match DIED at game 104 (−28 ± 63 on 102 g, meaningless).
**The crash:** dmesg segfault in sb2pgo; WSL keeps core dumps in `%LOCALAPPDATA%\Temp\wsl-crashes` (10 dumps, ~16 GB — the missing
C: space). gdb on the dump: fault in `get_score_for_maximizer` at `mov 0x210(%r11,%r9,4)` = `Config::ACTIVE->DEPTH_REDUCTION[
depth_limit]` (ConfigData offset 0x210) with **depth_limit = 272,797,021**. The 64-entry table is indexed unchecked by null move
(×2) and LMR; iterative deepening could search depth 64 (cap 64) and the per-ply tables (killers, PV, stacks) hold MAX_PLY = 64,
so depth 64 read/wrote past them; the garbage read became a child's depth. **Production segfaulted the same way 10-22 03:46 and
10-23 03:28, unnoticed** (the 10-23 one ended #94's "all small" arm at 308 games). Fix: ID stops at MAX_PLY − 4; `depth_reduction()`
continues the table's last step past its end; FIXCNT `depthcap=` counts searches reaching the bound (bench-neutral). Sanitizer
self-play #98a: 160 g, st=1, ASan + UBSan + `_GLIBCXX_ASSERTIONS`, positive controls verified (an array assert aborts → disconnect +
dump; a C-array overflow writes a report file): **0 reports, 0 disconnects, 0 dumps.** Open: whether gen 5's FIX_DRAW_EXIT is what
lets ID race to 64 (the crashes began the night after it shipped) — `depthcap` will tell.
**Gen 6 (5a0a2d1):** batch 6 code + crash fix + EVAL_CACHE_FORM 2 + v2 table sizes TT 2^22 / eval, q, move-gen 2^20 (env defaults
after the presets; Knobs and UCI `Hash` override; v1 keeps the old sizes) ⇒ **257 / 46,196,950 / 3.922** (UCI == Cython);
V2_SHIP_GEN=5 = 258 / 47,689,586; v1 = 250 / 35,310,778. PGO build identical. Per process ≈ 1.23 GB → ≈ 0.25 GB. Queue #98b: gen
6 + PGO vs production, st=1 400 g + 60+0.6 200 g, -recover (registered +40…+70 / +30…+60, 0 crashes). #97 was stopped by hand
before any stage (a PGO match with the crash live would have been confounded).
**#98b RESULT — GEN 6 + PGO SHIPPED (production binary, 10-24 19:10):** st=1 **+41.0 ± 30.8** (55.9%, 400 g), real-play nps 900k
vs 656k (+37%), depth 13.0 vs 12.8 · 60+0.6 **+79.5 ± 41.2** (61.3%, 200 g), nps 1.28M vs 926k (+38%), depth 13.0 vs 12.7 · **0
disconnects, 0 new crash dumps** in 600 games (production had crashed ~once a night). `build_uci/chess_engine_uci` = the PGO build
(id "v2 gen 6"); backups `chess_engine_uci_gen5` (old production) and `chess_engine_uci_g6pgo_q98b` (the exact match binary).
The 10-23 production dump was the same family: the PV copy loop read `pv_length[ply+1]` = 315,705,776 at ply 64.
**After the ship (queues #99-#101, 10-24/25, gen 6 + PGO):** vs Mediocre 0.5 (fastchess handles it fine), 200 g pooled each: st=1
**+76.8** (95% +28 … +129) · 60+0.6 **+7.4** (−39 … +54) · 10+0.1 +10 ± 50 (100 g) · 180+1.8 +61 ± 96 (40 g). The clock gap is OUR
TIME MANAGER: at 60+0.6 we spend 0.94 s/move vs Mediocre's 1.38 (the uci_main clock rule is a placeholder: budget = rem/30 +
0.8·inc, new iterations only below the preset's MOVE_TIMES fraction) ⇒ the time manager is the next transition item, judged by this
baseline. Mediocre is also more node-efficient (st=1, ~the same nps: depth 13.8 vs our 13.2). Warm depthcap probe (150 g, one
process per side): the depth cap was reached 7× in 5 games (≈3%) ⇒ the pre-fix depth-64 path was live in real play. 36.1% of move
time sits in cut iterations (10,913 moves). Concurrency (median per-move nps at 1 / 3 / 4 games): gen-6 tables 821k / 803k /
739k, old 1.23 GB tables 864k / 622k / 742k ⇒ the small tables remove most contention at 3 games; 4 costs ~10% per engine.
UI: gen 6 beat the chess.com Magnus bot for the first time (STANDARD preset).

## ⚡★★★ 2026-10-23 evening — SPEED BATCHES 2-6 (result-identical), PGO, THE EVAL-CACHE FIX, `Hash`
Source: the owner's `owner-cpp-ideas.md` (its results table has every item's detail). All items: bench v2 258 / 47,689,586 and
v1 250 / 35,310,778 unchanged; speed = SIDE-BY-SIDE benches of two binaries run concurrently (queue #96 loading the box), 2-6
rounds with the start order swapped (a single loaded bench reading moved ±30% and misled twice tonight).

    batch / item                                                    bench time ratio          commit
    2  F3 ten per-node atomics → plain · F14 branch-free castling key  vs production: 0.894 / 0.866   e499e3a
       F13 dirty-chunk bitmap: decay + clear walk touched chunks only (≈ −12%; part is the bench's 134 MB clear per position)
       F2 quick legal-move test before the move-gen probe; mate_state (MATE_TEST_VERIFY 14.07M answers, 0 wrong)
    PGO on batch 2 (build_uci.sh PGO=gen|use; bench + 8 games training) vs batch 2: 0.977 / 0.964 (≈ −3%)
    3  F5 flat SlidingTable · F4 move-gen insert by const& (perft ok)   vs batch 2: 0.9955 (4 rounds) = neutral   1b6eb3f
       isNearGameEnd initialised to TRUE: the compiled code always behaved so (only =true reproduces both
       fingerprints); UB gone, result-identical; the "normal endgame" quiet order has NEVER run   706adfc
    F7 16-pass collapse: partial (precomputed attacks) −1.5%; full (one generation + pass index, 7.13M lists equal)
       0.9975 over 6 rounds ⇒ PARKED, patches in E:\chess_data\patches\
    5  F6 king safety reuses build_side_attacks' per-piece masks (≈ 60 of ~114 attack computations per eval)
                                                                      vs batch 3: 0.973 (4/4 rounds)   2872272
    6  F1 PREFETCH_TABLES=15: child's TT / q / eval / move-gen slots at the end of make_move
                                                                      knob vs off: 0.930 / 0.940 (TT only 0.98)   8661bfa
    F12 (huge pages, history table) set aside: a 2 MB page commits whole → the 134 MB becomes resident (footprint goal).
    F15 (compiler hardening off) BLOCKED by the session's permission check (security-weakening edit): owner decision pending.

Real-play perf (10-23, `E:\chess_data\perf_play2.log`, fastchess, 2 processes): ks_units ≈ 11% of engine time (before F6), TT
probe ≈ 16%, the four table probes ≈ a third. ⚠️ The PROF_* scope profiler inflates fine-grained scopes (123M MG_PSEUDO entries):
judge speed targets on perf sampling. ⇒ What paid: removing real work (allocations, locked ops, 134 MB walks, recomputed
masks) and overlapping memory waits; what did not: layout tidying (F5) and pass restructuring (F7).
**Eval-cache fix (UNCOMMITTED, for the Phase B gen):** EVAL_CACHE_FORM (v2 only; v1 frozen at form 0): 2 = the cache holds the
fixed Black-positive value, side flip + noise after reading, and checkmate scores are not cached (ply-dependent). Form 0 =
258 / 47,689,586 (old); forms 1 and 2 = **257 / 47,675,623**, and at EVAL_LOG2=20 the same 47,675,623 ⇒ the eval cache is
decision-neutral on the mixed-colour bench. UCI `Hash` (MB → largest power-of-two TT; default 512 = 2^24): Hash 128 ≡
TT_LOG2=22 (257 / 47,685,244). Queues: #96 (footprint arms, batch-2 identity + games, PGO games), #97 chained (batch 6 + PGO
vs production, st=1, 400 g; registered nps +15…+25%, Elo +30…+60).

## ⚡★★★★ 2026-10-21/22 — GEN 5 (search correctness), THE VOID KNOB MATCHES, AND THE SPEED BATCH S1-S4
Details and every number: `SEARCH-CORRECTNESS-PLAN-2026-10-19.md` (queue #88-#93 sections, speed tally, transition scope).

**1. Gen 5 shipped (10-21): gen 4 + B3 `FIX_DRAW_EXIT` + C1 `FIX_QS_CHECK`, v2 `shipped` block only (v1 frozen).** B3: iterative
deepening quit on a 0 score with a repetition in view — at depth 3 it abandoned a won queen (`selfplay/_test_rep_key.sh`); C1: a mate
at the q-depth cap scored as a static eval. Fingerprint **258 / 47,689,586** (`V2_SHIP_GEN=4` → 258 / 47,689,413). Real harm check
(#92, gen 5 vs gen 4 through the fixed knob channel, st=1, 400 g): **+2.6 ± 29.4** — no harm. Gen 5 benches (#91): STS300 2068 (−47),
STS full 9571 (−156), WAC LIGHTNING 256 @ 13.9 — STS shifts of this size have not predicted Elo before.
Also: B2 `FIX_REP_KEY` (bit 1 key, bit 2 pre-root 3-fold — both OFF), a pre-existing empty-move SIGABRT when a node/time limit cut the
first depth-3 pass (fixed unconditionally), and an engine-crash watch in `_fix_firecount.py`.

**2. ☠️ Every fastchess `Knob_` match 10-19…10-22 was gen-vs-gen (VOID).** fastchess drops undeclared options; the binary never
advertised `Knob_<NAME>`. Void: A2 (+49), A1 (+31), A2 confirm (−10), A2×A1 (−26), the bundle (−3), bit 2 (−12), PE_PASSER_EXT
(+12, +28). Fix: the declared `Knobs` option (`option.Knobs=A=1,B=1`) with an `info string knobs …` echo; every knob queue asserts
0 "doesn't have option" warnings. Byproduct: ~2,080 identical-engine games, weighted mean ≈ +5.8, one 200-g null read +49 ± 37.

**3. Speed batch (result-identical; benches byte-identical on both arms after each step; v1 identical too):**

    step  change                                                       identity proof                         bench nps
    S1    qsearch skips quiets at defaults (dead quiet-check test)     quiet_checks_added 0, benches          ≈ +4.6%
    S2    QGEN_NOISY_ONLY: qsearch generates only noisy moves          QGEN_VERIFY 0 / 7.9M lists, benches    QGEN cycles −66%
    S3    HugeVector: 2 MB pages for TT / q / eval / move-gen caches   benches; 1.2 GB AnonHugePages          ≈ +5%
    S4    REP_STACK: search-path repetition stack, map = pre-root      benches; 120 self-play games 0 diverge ≈ +3.5%
    S1-S3 vs gen 5 morning, 3 pinned pairs: 500k → 610k (≈ +22%); with S4 ≈ +26%. The bench spends ~19% CLEARING tables per position
    (real play does not) ⇒ real-play gain ≈ +30%. Equal-time games for the batch: queue #93 (today vs this morning's binary).

**3b. Speed batch in games (#93, 10-23):** S1-S4 binary vs gen 5 morning (identical search decisions), st=1, 400 g: **+71.3 ± 30.2 Elo**
(60.1%) — registered +10 … +30, exceeded. **Real play (`fastchess_report.py`, 10-23): 644k vs 490k nps (+31.6%) at equal time
(0.963 / 0.966 s per move), mean completed depth 12.5 vs 12.3 (+0.2 ply)** — the bench's +26% understated it, as expected from the
clearing artifact. ⚠️ +0.2 ply bought +71 ± 30 (lower bound +42): games resolve what the timed benches could not (the 08-26
"half a ply is Elo-neutral" rate was a bench reading of cheaper plies from a search knob, not a pure speed-up). Then S5 (dead `g_ttMoveTable` deleted) + runtime table sizing (`initTableSizes`, knobs TT_LOG2 /
EVAL_LOG2 / QCACHE_LOG2 / MGCACHE_LOG2) shipped result-identical; production bench ≈ 706k nps (was ≈ 500k on 10-22 morning).
**3c. Footprint (#94/#95, 10-23):** one process held 1.23 GB. TT size, fixed-depth bench: 2^24 258 / 75.9 s · **2^22 258 / 60.4 s
(−20% time, same solves — the 96 MB L3)** · 2^21 256 / 59.7 s · 2^20 255 / 58.3 s. Equal time st=1 vs current: everything small
(TT 2^21, eval / q / move-gen 2^20) **−34.9 ± 35.8** (300 g), 60+0.6 −24.4 ± 44.9 · **TT 2^21 alone +28.7 ± 29.5** · move-gen 2^20
alone −2.6 ± 32.5 ⇒ the loss sits in the q-cache or eval cache (or an interaction). ☠️ The EVAL-cache size changes the search
(EVAL_LOG2=20: 257 / 47,692,575) — a memo of a fixed function should not; under investigation (decay timing vs v1 globals).
**RESOLVED (10-23 evening):** a bench artifact, not an engine one. The bench keeps the eval cache across positions while flipping
`side_to_play` per position (side-relative values ⇒ wrong-sign hits); split by root side, EVAL_LOG2=20 is node-identical (W 190:
167 / 30,133,528; B 110: 90 / 18,443,382). Real-play nps from the PGNs: TT 2^21 +0.9%, MG 2^20 −3.1%, all small −3.6% ⇒ the
bench's TT "−20%" was the clearing artifact, not the L3. Detail: SEARCH-CORRECTNESS-PLAN step 6.

**4. Profiles.** rdtsc (profiler build, new scopes MG_CACHE / QGEN / REPETITION): before S1/S2 the qsearch list build was 32% of all
search cycles. perf (sampling, real play, symbolised with `diagnostics/_perf_symbolise.py`): TT access ~17%, eval ~27% (KS ~10%),
pseudo-legal gen ~10%. ⚠️ `is_safe` is already pin-aware — "pin-aware movegen" is not a lever; the 16-pass structure is (~5-8%).
Wasted time: ~26-31% of each move's time is spent in a cut (discarded) iteration — a time-manager item.

## 📏★★★★ 2026-10-20 — THE v2 OFFICIAL-ENGINE RECORD: baselines at the start of the search transition
**The current point.** v2 gen 4 (`V2_PRESET=shipped`, fingerprint 258 / 47,689,413 / 3.926) is the engine; v1 (`EVAL_ARM=0`,
250 / 35,310,778 / 3.784) the legacy control. Everything below was measured 10-19/20 (queues #83-#87; native UCI binary +
fastchess for games, the Cython harness for benches). This entry is the baseline every search-transition step is judged against.

**1. Games at EQUAL TIME (fastchess, book off, UHO openings, colour-swapped pairs, `restart=on`):**

    match                                games   score                    Elo (95%)            time / move (actual)
    v2 vs v1, st = 1 s                    274    +188 −58 =28  73.7%       +178 (+138 … +221)   0.96 · 0.97 s
    v2 vs v1, 60+0.6 clock                300    +220 −65 =15  75.8%       +199 (+159 … +243)   0.95 · 1.00 s
    v2 @ 1 s vs SF18 @ 5 ms (~3.6k n/mv)  200    +19 −174 =7   11.3%       −359 (−440 … −299)
    v2 @ 1 s vs SF18 @ 20 ms              200    0 / 200
    search-fix screens (knob on vs off, same binary, st = 1, 200 g each — SEARCH-CORRECTNESS-PLAN):
      A2 FIX_MIN_SCOUT                    200    +95 −67 =38   57.0%       +49 (+12 … +87)      equal time, depth 12.2 / 12.3
      A1 FIX_RESEARCH                     200    +87 −69 =44   54.5%       +31 (−8 … +71)       equal time, depth 11.9 / 11.9
(v2 measured +65 over v1 at equal NODES on 10-01.) ☠️ **The A2 / A1 rows are VOID (found 10-22):** the `Knob_` option never reached the
engine, so both sides were the same gen 4 — see the 10-21/22 entry. The v2-vs-v1 and SF rows are valid (advertised options only).

**2. Benches (Cython harness, PRESET=LONG_FORMAT, book off):**

    bench                              v2 gen 4                       v1 (legacy)
    WAC d10                            258 / 300 · 47,689,413 · 3.926  250 / 300 · 35,310,778 · 3.784
    STS300 d10                         2115 / 3000 (70.5%)             1796 (59.9%)
    STS full (15 themes, 1,500) d10    9727 / 15000 (64.8%)            8746 (58.3%)
    WAC at LIGHTNING (~1 s)            254 solved · mean depth 13.8    257 solved · mean depth 14.5   (non-mate)
    speed (WAC, pinned core, max/3)    397k nps                        354k nps
    native binary `bench`              == WAC fingerprint, ~500k nps (no per-move cache-stat walk)
STS full, v2's weakest themes: a/b/c-pawn advancement 52% · AKPC 55% · offer of simplification 56% · AT 56% · king activity
59%; v2 trails v1 only on simplification (−39) and offer of simplification (−15). ⚠️ per-theme deltas do not replicate (memory
sts-per-theme-deltas-do-not-replicate) — a weakness MAP; the totals are the tracked number.

**3. Against the reference ladder (`REFERENCE-BENCH-LADDER.md`, STS300, same harness, 09-21):** at EQUAL DEPTH 10 v2 **2115**
is above SF11 1983 and SF1.1 2104, level with SF15.1-classical 2134 (SF18 2414 · SF19 2486); full STS 64.8% vs SF11 65.5%
(07-28). ☠️ Equal depth flatters the engine that prunes least (us: ~250k nodes/pos to d10 vs SF11 21k). At EQUAL NODES
(249k) SF11 scores **2374** ⇒ v2 −259 (was −520 on 09-21): the eval caught up; **search efficiency is the remaining gap**.

**4. Win% accuracy vs SF18 d14** (5,988 held-out quiet own-play rows, 1,500 / stage; `_v1_v2_accuracy.py`), each evaluator at
ITS OWN best global scale (calibrated — raw WDL MSE ranks by magnitude, not accuracy: v1's best scale is 0.63, too large):

    win% MSE (calibrated)     v1 static   v2 static   SF11 static   v1 d10   v2 d10
    historical cp label         174.0       106.2        112.1        99.0     56.3
    SF18 WDL expected score     566.2       390.8        334.9       320.8    212.4
⇒ v2 −31…−39% static and −34…−43% at d10 vs v1 on both labels. v2 static ≈ SF11 on the historical label, but SF11 is ~15%
better on SF18's own win model — most in ENDGAMES (eg 209 vs 292; consistent with the endgame-signature table: KRPKR /
KNPKB / KBPKN / fortresses).

**Process lessons (10-19/20):** fastchess REUSES engine processes and our engine's move-gen cache grows ~80 MB/game ⇒ two
matches aborted on swapping stalls ⇒ always `restart=on`. `update_cache()` walked 8.4M entries per move, untimed ⇒ time
forfeits ⇒ `PRINT_CACHE_STATS=0` in the binary (bench −12% wall time). Raw-WDL MSE must be scale-calibrated before ranking.
Docs: `UCI-BINARY-DESIGN-2026-10-19.md` · `SEARCH-CORRECTNESS-PLAN-2026-10-19.md` · `REFERENCE-BENCH-LADDER.md` ·
`EVAL-V2-CURRENT-CONFIG.md` · `EVAL-V2-REBUILD-LOG.md` (provenance) · `BASELINE_PERF.md` (v2 control). Raw logs:
`E:\chess_data\q83-q87_*.log`, PGNs `E:\chess_data\fastchess\`.

## 🏆★★★★ 2026-10-19 — v2 GEN 4 SHIPPED · v2 IS THE OFFICIAL ENGINE (≈ +170-200 Elo over v1 at EQUAL TIME) · native UCI binary
**v2 is now the engine; v1 (`EVAL_ARM=0`) is the frozen legacy CONTROL** (it stays the Cython path's no-env default so every
fingerprint script keeps working: v1 250 / 35,310,778). Official = `V2_PRESET=shipped` = **gen 4** = gen 3 + C64 (winnability
class cells `POT_V2_WIN_PAWNEND=64 POT_V2_WIN_ONEMINOR=16`, lazy-ship rule: not harmful anywhere, positive where it fires;
by start type both cells pooled z ≈ +2.9) — fingerprint **258 / 47,689,413 / 3.926**; `V2_SHIP_GEN=3` restores gen 3.

**First TIMED v1-vs-v2 measurement ever** — through the new native UCI binary + fastchess (book off, 1,000 UHO openings, pairs):

    match                     games   v2 score            Elo (95%)            time / move (v2 · v1)      forfeits
    st = 1 s / move            155    +108 −38 =9  72.6%   +170 (+112 … +240)   0.98 · 0.99 s (equal)      9 *
    60+0.6 clock (first ever)  300    +220 −65 =15 75.8%   +199 (+159 … +243)   0.95 · 1.00 s              0

\* the st=1 run stopped at 155 / 300 ("v1 not responsive" — under investigation, not reproducible from the position) and had 9
time forfeits (v1 6, v2 3; excluding them 72.9%) — cause FOUND: `update_cache()` walks all ~8.4M move-gen entries every move
just to print stats, before the search clock starts (spikes ~0.3 s; also wastes time on every UI move). Fixed by
`PRINT_CACHE_STATS=0` in the binary (committed, rebuild pending). Time-pressure verdict: v2 holds up — slightly LESS time, more score.
For scale: v2 measured +65 over v1 at equal NODES on 10-01 (skeleton era); the retunes + gen 2-4 since then show strongly at real
time controls. ⚠️ This is v2 RELATIVE to v1, not an absolute rating — absolute strength = bench checkpoint #2 (SF18 anchor, Mediocre).

**Infrastructure (search transition step 1 DONE):** native UCI binary `build_uci/chess_engine_uci` (`selfplay/build_uci.sh`):
perft == python-chess (361 positions) · `bench` == the WAC fingerprint EXACTLY (node-for-node with the Cython path) · native
polyglot book == python-chess choice · clock-accurate timing (`TIME_CHECK_NODES` 2048; Cython path keeps 200000) · fixed a
crash when alpha_beta's first pass is interrupted. fastchess + `selfplay/fastchess_report.py` (pentanomial Elo, actual time per
move). Owner's UI: `NNEngineUCI` (preset / movetime / clock, per-move summary, resign). ★ Owner's first win over SF18 @ 5 ms
(`dev_notes/owner_games/2026-10-19_vs_SF18_5ms.pgn`).
**Eval phase closed:** POT parked with re-read triggers (brief §5k-§5o, `EVAL-V2-PARKED-REGISTER.md`); WDL label lesson
(memory `sf-cp-labels-are-material-scaled-use-wdl`). Next: search correctness (`SEARCH-CORRECTNESS-PLAN-2026-10-19.md` — 4
verified max/min asymmetries + halfmove / repetition bugs). Docs: `UCI-BINARY-DESIGN-2026-10-19.md`, `SESSION-HANDOFF-2026-10-19.md`.

## 🏆 2026-10-12 — SHIPPED: retune round 2 + explicit piece values, v2 ship gen 3 (self-play +22.8 / SF18 +9 / Mediocre +7.3 pts)
- Hybrid λ 0.03 on the gen-2 base with `V2_VAL_*` piece values free and PST means pinned: material lives in per-phase values,
  Kaufman back to interactions. All three legs passed (2,000 g self-play · 2 × 500 SF18 @1000 · 200 g Mediocre); the no-values
  twin tied externally and was not shipped. Fingerprint 259 / 47,869,841 / 3.927; `V2_SHIP_GEN=2` restores gen 2.
- Two-round total vs the 10-04 ship: self-play ≈ +80, external ≈ +25-30 Elo.

## 🏆★★★★ 2026-10-11 — SHIPPED: the STRUCTURAL RETUNE, v2 ship gen 2 (self-play +56.6 / SF18 +22 / Mediocre +10)
- ONE hybrid fit of every structural block (C1 mobility/structure/passers/placement, KS-B, KFL, KPROT, PX, CONN, Kaufman cells,
  PST): static win% on quiet SF18 d14 labels (956k-position corpus, by-game split) + the depth target on 137k d10 rows, λ 0.1.
  Gates (owner rule, all three legs): self-play @50k **+56.6 ± 17.9** (2,000 g) · SF18 @1000 pooled **+22 ± 14** (2 × 500, both
  seeds +) · Mediocre @1 s **+10 ± 30** (200 g). First v2 accuracy gain to become Elo since 10-04; λ 1 (smaller move) +16.7 / ≈ 0.
- Compiled in `ship_tables_v3.h` behind `V2_SHIP_GEN=2` (seeded by `V2_PRESET=shipped`; `V2_SHIP_GEN=1` = the 10-04 ship).
  Config §1 of EVAL-V2-CURRENT-CONFIG.md; method + lessons in memory `static-only-fit-worsens-the-depth-target`.

## 📏★★★★ 2026-09-06→09 — THE EVAL LANE PRICED, THREE THESES REFUTED, NOTHING SHIPPED

    Fingerprint UNCHANGED throughout:  250 / 35,310,778 / EBF 3.784 / STS 1796  (verified after 5 builds)

**The prize is now a measured number.** Substituting SF15-classical's ENTIRE eval into our search wins
**57.0%** of the moves it changes vs a **49.8-50.4** null ⇒ **+7pp total available**, worth **3-4 plies**.
**SF11 — purely hand-written — reaches ~90% of it** (aggregate gap 0.08 on BOTH corpora); the entire
shortfall is ONE stratum, **high material (ps≤53)**. ⇒ **HCE-first is validated numerically.**
☠️ **And the bar closes term-at-a-time work by arithmetic**: single-corpus SE is 0.7pp, but two arms cleared
the primary band by ~+1pp and then died on cross-set ⇒ **the real bar is ~2-2.5pp**, i.e. a single term must
be worth a third of a whole-eval upgrade. **~15 items measured 09-07/09; all at or below the null.**

**Three theses refuted, each on its own designated test:**
1. **WIRING** — built SF's `mobility→kingDanger` edge (`evaluate.cpp:452`) at the same site as
   `KS_MOB_EDGE`: **null across a 4× range including cranked**, while live (23-31% of moves changed).
2. **CONSOLIDATION** — `_ks_channel_collinearity.py MODE=heat`: the three heat consumers are **NOT
   collinear** (heat×central +0.389, heat×OvD +0.420, central×OvD +0.131 — all under the 0.5 threshold)
   ⇒ **de-dup would SHED SIGNAL**. `central` is NOT a free re-sum (215.9mp); OvD is free to remove because
   it is **TINY (22.7mp)**, not redundant.
3. **CORRECTNESS COMPOSES FREE** — see the 09-09 entry below.

**The `attackingLayer` heat map is load-bearing and correctly weighted.** `SCALE_ATTACK_LAYER` 0/50/100/150
→ win% 48.9 / 49.4 / baseline / 49.9 ⇒ **−1.3pp to remove (replicated), monotone to 100 then FLAT** — a real
plateau check, and no cycles trade exists. ⚠️ This measures the current build's DEPENDENCE, not necessity.

🔧 **Instrument repairs (these outlast the findings):** the move-regret gate's null is large, arm-specific
AND corpus-specific ⇒ **use win%**, band measured per corpus and per stratum; `_ks_footprint_regret`'s `/tmp`
worker paths were **unqualified**, so every concurrent run in its history was silently wrong (now PID-keyed,
same defect fixed in 3 sibling tools); added `BY_PHASE`/`BY_PS`/`BY_CRIT`/`win%`/`DUMP=`.
☠️ **`n_crit` = 27** ⇒ criticality is unmeasurable on both corpora; no result above speaks to decisive
positions.
📄 [[eval-lane-state-2026-09-09]] · `SESSION-HANDOFF-2026-09-09.md` · `EVAL-TERM-REVIEW-TABLE-2026-09-08.md`

## ☠️ 2026-09-09 — TWO REAL BUGS: SHIPPED, MEASURED NEGATIVE, REVERTED

    Shipped fingerprint:   247 / 34,851,192 / EBF 3.779
    REVERTED back to:      250 / 35,310,778 / EBF 3.784   (exact match — clean revert)

Both defects are genuine: `get_latent_rook_activity_score` scanned **DIAGONAL** rays for a ROOK
(`cpp_bitboard.cpp:2285`, copy-pasted from the bishop version, while the same function is correct at
`:2237/:2242`); and the rook **MIDGAME** loop never writes `square_values` (`:7534`) though the endgame loop
does (`:7921`), so a midgame rook reads as **value 0** and `get_least_valuable_attacker` picks it as the
CHEAPEST attacker in the capture-gains gather (`:9031`, live since `ENABLE_CAPG_LVA_STATIC=false`).

**Leave-one-out on ONE binary:** baseline **250** · ray-fix only **248** · sqval-fix only **247** · both
**247**. Regret gate: ray **48.7%** (n=1410), sqval **49.2%** (n=2056) — each ~1σ below the band.
⇒ **FOUR aligned weak negatives ⇒ reverted.** ★ *Three unresolvable signals the same way are a result.*
☠️ **THE LAW: a correctness fix into a system whose constants ABSORBED the defect is NOT free.** A term's
value is `constant × mechanism`; the latent rook's `10`/`5` literals were hand-set against the WRONG
geometry. ⚠️ The symmetry precedent does not transfer (those were harmful in expectation AND had a mirrored
control). ★ **Run the leave-one-out BEFORE flipping a default.**
Both knobs remain, default-off, with the re-fit prerequisite in their comments.
📄 [[a-correctness-fix-into-absorbed-tuning-is-not-free]]

## 🏆 2026-08-31 — SHIPPED: `PROTECT_KILLERS` (+12.4 ±9.4 Elo / 5276 games)

    NEW default fingerprint:   250 / 35,310,778 / EBF 3.784 / STS 1796
    Prior (PROTECT_KILLERS=0): 249 / 34,362,161 / EBF 3.767 / STS 1657

The accuracy-map method's first ship: killers protected from LMR reduction. Also delivered the shadow-AUC
instrumentation (LMR markers: −move_index **0.886**, −rd 0.798, statScore 0.718).
🐛 **Called 'flat' at n=242 off a −8.6 that finished +17.4** — the origin of *never call a direction on
partial data*. 📄 [[protect-killers-games-result-and-my-premature-flat-call]] · [[shadow-auc-evidence-map-and-protect-killers]]

## 🏆 2026-08-27 — SHIPPED: the SF-style LMR product schedule (+20.7 Elo / 2800 games)

Replaced the reduction schedule with SF's log-product form as the default.
☠️ **Later found to be SATURATED against the `rem-2` clamp** — it is really a flat *"reduce every late move
to 2 plies left"*; `LMR_PRODUCT_K` 2200→3200 is **byte-identical**, and the live range was swept with
nothing beating baseline on `depth@1s` ⇒ **the saturation sits AT the optimum**.
⚠️ `LMR_PRODUCT_K=400` holds the record on BOTH fixed-depth suites (WAC 256 / STS 1865) and is **2 plies
worse in play** — the sharpest example of the fixed-depth benches misleading.
📄 [[lmr-product-schedule-is-fully-saturated-against-the-rem-2-clamp]] · [[lmr-shape-increased-wrong-reductions-yet-won-20-elo]]

## 🏆 2026-08-22 — SHIPPED: SEE-capture pruning + C1 search-value fixes (+18 Elo / 2400g diverse UHO)

    NEW default fingerprint:   243 / 31,764,817 / EBF 3.729 / STS 1703
    Prior default:             250 / 36,651,879 / EBF 3.751 / STS 1771

**Shipped (`f831263`):** four defaults flipped on — `SEE_PRUNE_CAPTURES=1`, `SEE_PRUNE_CAPTURE_MARGIN=1000`
(skip a low-remaining-depth capture whose static exchange loses > 1000mp; checking captures exempt), plus the two
C1 correctness fixes `ENABLE_TT_FLAG_FIX=1` (store the PVS re-search bound flag against the window it ACTUALLY used,
not the entry window — stops fail-soft bounds mislabelled EXACT) and `ENABLE_NULL_MATE_CLAMP=1` (clamp an unproven
null-move mate to the bound). SEE-pruning drives nodes **−13%** (36.65M→31.76M).

**Validation = DIVERSE-OPENING games (the real arbiter).** Pooled six 400-game segments on `openings_uho.txt` (1000-book)
with a **varied seed per segment**: W980 L853 D567 = 52.6% → **+18.4 Elo, 95% CI [+6, +31], six-for-six positive**
(seg7 was a mid-run −16 partial = noise; folding it in still ~+16). ⚠️ This bundle first looked like +32 on the small
fixed `openings.txt` — an ARTIFACT of the seed-0 replay bug (memory `fixed-openings-inflate-game-reads-and-maybe-d7`);
diverse openings are now mandatory for any game A/B.

**Fixed-depth WAC/STS both DROPPED** (WAC 250→243, STS 1771→1703) — expected for a node-reducer: at fixed depth you
search fewer nodes so a few tactics/positional slip, but at fixed TIME the node savings buy depth (that is where the
+18 came from). Judge node-savers at fixed time, not fixed depth. No colour-symmetry gate needed (search, not eval).
The C1 fixes were separately a confirmed practical null on fixed openings (+6/790g) but are shipped on **correctness**
merit; the gain is carried by SEE-capture pruning. Also landed (gated, byte-id, off): the KS-unification refactor
(`ENABLE_KS_UNIFIED`/`KS_PHASE_FLOOR`).

## ☠️★★★★ 2026-08-14 (later) — DIAGNOSTIC-HARNESS CONTAMINATION found + fixed; prior single-run positional/regret numbers were confounded

    CLEAN baseline (per-position clear):      250 / 36,651,879 / EBF 3.751 / STS 1771   <- USE THIS
    Contaminated (old, DIAG_NO_CLEAR=1):      250 / 36,831,767 / EBF 3.772 / STS 1670   <- = pre-fix, GAME ENGINE byte-unchanged

**The bug.** Every in-process diagnostic that searches many FENs in one process (`run_one` and all built on it —
`wac`/`sts`/`movematch`/the low-depth REGRET ruler) shared the engine's file-scope C++ learning tables ACROSS
unrelated positions. `run_one` builds a fresh `ChessAI` per FEN, but the tables are file-scope globals; `get_engine_move`
clears only per-ply scratch (killers/counters), and the move-indexed `historyHeuristics`/`counterMoveHeuristics`/
`moveFrequency` persist (only decayed). So ordering history from prior FENs biased the current position's LMR/LMP and
silently changed the chosen move — WORST at low material (few candidates, ordering decides). Sourced from code + reproduced
(a 6-piece endgame FEN gave `c4d3` isolated, `e6d8` after two midgames in-process — the exact move the regret ruler had reported).

**The fix.** `clearSearchTables()` (search_engine.cpp) zeros the history family + killers/counters + TT/qTT/ttMove;
exposed as `ChessAI.clear_search_tables()`; `run_one` calls it per position. **DIAGNOSTIC-ONLY** (default on; `DIAG_NO_CLEAR=1`
opts out for timing benches / reproducing old numbers). GAME PATH never clears → the shipped engine is byte-identical
(verified: contaminated WAC on the new build reproduces `36,831,767` exactly). **Nothing shipped is invalidated.**

**What WAS confounded (re-baseline before trusting):** search-based in-process POSITIONAL/REGRET numbers — the low-depth
regret method (incl. this session's KS criticality/queen exploration, esp. its low-material conclusions = GHOSTS),
move-match, absolute/delta STS·WAC. Measured cost (same build, contaminated→clean): **STS 1670→1771 (+101, +3.3pp)**
positional; tactical WAC ~0.5% nodes (concrete solutions survive ordering noise). ⚠️ "byte-id cancels" holds ONLY for a
LITERAL-identical eval, NOT a real-change DELTA. NOT affected: GAMES/SPRT (the +20.8 ship stands), STATIC-eval (symmetry,
per-term gap, collapse), byte-id. Detail: memory `diagnostic-harness-history-contamination`.

**KS diagnosis, re-run CLEAN (3 corpora) — it CHANGED the conclusion:** the "endgame/low-material KS hurt" was ~85%
contamination ghost (734→103 low-material changes; the endgame is help/neutral clean). KS HELPS critical (lichess
**−2.01 / 616 pos** — resolves the ±2-3 standard-set flip = sampling noise, not contamination) and queen attacks (−2.13 /
708). The real flaw is a **QUEENLESS OVER-READ at mid-high material** (sets A+B Qless +0.25..+0.37, Qon helps) ⇒ fix =
reference-scale NO-QUEEN SUPPRESSOR (SF −873 analog), NOT the endgame taper. Supersedes the contaminated "material-not-queens"
read. See memory `endgame-ks-hurt-is-material-not-queens` (corrected) + `dev_notes/archive/king-safety/KING-PHASE-TRANSITION-ANALYSIS-2026-08-14.md`.

**3-STAGE KS AUDIT (`dev_notes/archive/king-safety/KS-3STAGE-AUDIT-2026-08-14.md`, reusable method — memory `three-stage-subsystem-audit`):**
triangulation (`_ks_live.py`: our KS 0..1pw vs SF11 0.12..2.19) proved root KS is NOT inflated — the over-read is
SEARCH-INTEGRATED. The audit located it in **STAGE 3 (downstream/pruning), never examined before:** KS feeds RFP(+73)/
futility/qsearch-standpat via the full eval, and its discontinuities distort prunes — `KS_FLOOR=13`=0→~1260mp STEP
(> futility margins), `isEndGame` cliff 71%→0 on one phase point, derivative 180mp/unit. STAGE 2 = flat/typeless/inverted
weights (queen-HIGHEST proximity, flat typeless safe-checks, flat −6 no-queen). STAGE 1 = OPPOSITE under-read (KS_BATTERY
unwired, corner-zone shrink, open-file own-pawns-only, pinned-defenders-count). FIX = make KS CONTINUOUS (smooth floor,
kill cliff via KS_EXTEND_EG) + typed safe-checks (ENABLE_KS_CHECK_V2 built)/de-invert proximity — KEEP it in pruning (giants
do). NEXT: (1) prune-transmission diag `FUTILITY_EVAL_MODE=2 RFP_EVAL_MODE=2` on the regret ruler; (2) continuity; (3) Stage-2
shape; (4) Stage-1 feeders. Validate on CLEAN regret + ours/SF11/SF18. Details + full matrix in the audit doc + SESSION-HANDOFF-2026-08-14 top block.

## 🏆★★★★ 2026-08-14 — OvD+central+defaware BUNDLE **SHIPPED** (+20.8 Elo) · the CRITICALITY-SPLIT method

    SHIPPED (new default)  250 / 36,831,767 / EBF 3.772   (commit 7743cad; arch 8f21a36)
    pre-bundle recoverable 250 / 35,426,396 / EBF 3.800   (force OVD_BOUNDED_MODE=0 CENTRAL_BOUNDED_MODE=0 CENTRAL_CAP=100 KS_DEFAWARE_MODE=0)

The long-held "+15 lean / UNCONFIRMED" bundle (`OVD_BOUNDED_MODE=2 CENTRAL_BOUNDED_MODE=1 CENTRAL_CAP=150
KS_DEFAWARE_MODE=1`) is now **CONFIRMED +20.8 Elo** and shipped as default. Confirmation = pooling the old
sprt_bundle_ks run (1362 g, +14.3) with two fresh same-condition lightning batches (360 g +41.7, 149 g +30.4) →
**1871 g, +20.8 ±13.9, 95% CI [+6.9, +34.7] CLEARS 0.** Pooling was valid because the old PGN header showed the
SAME LIGHTNING TC + byte-identical bundle config (verified, not assumed); the +15↔+42 spread is variance within
overlapping CIs. Pre-ship gates PASSED: colour-symmetry NEUTRAL (11 viols on==off = pre-existing residual, bundle
adds 0); NPS tooling-clean (every eval getenv behind `g_capture_eval_breakdown`, gated branches init-latched ints —
the ~5-7% vs historical peak is cross-session noise, proven by code). Old baseline recoverable byte-exact (verified).

### ★★★★ The CRITICALITY-SPLIT method (owner insight) — read SIGNAL, not the average
Bucket move-regret by SF best-vs-2nd win% gap: benign <3% (noise), minor 3-8%, moderate 8-20%, CRITICAL >20%. The
project-long "net-neutral" aggregates were LYING — they diluted a real critical effect against benign noise.
`_ks_phase_split.py` now emits the criticality + non-pawn-material split. **VERDICT (3-corpus triangulation, KS on/off
ruler):** incumbent KS HELPS minor/moderate criticality + opening on ALL THREE corpora; HURTS low-non-pawn-material
endgame on all three; EVERY additive change HURTS critical (louder crude signal pulls precise moves off the one right
answer — mechanism for additive-KS 0-for-9). ★ AUC ≠ critical-help (detectors 0.81 AUC still hurt critical). Only
surviving direction = SUBTRACTIVE/REDISTRIBUTIVE at constant magnitude. The standard sets' extreme-critical band is
32 positions and flips sign between the two disjoint sets (+2.01 vs −4.45) = sampling-variance smoking gun; the
enriched Lichess corpus (814 crit) resolves it (−2.17). Method+data: memory [[criticality-split-reads-signal-not-average]],
[[additive-ks-hurts-critical-incumbent-helps]], [[bundle-ovd-central-defaware1-confirmed-plus20]]; SESSION-HANDOFF-2026-08-14.

### ▶️ NEXT (actionable): (1) SUBTRACTIVE endgame-KS gate — delete the measured low-material HURT (sketch: taper KS to
0 in the endgame / lower KS_PHASE_ZERO), validated on the npm≤12 critical slice. (2) Per-term FAILURE ATLAS — the
criticality ruler on threats/passers/capgains/imbalance = which term is weakest in which cell (needs a small tool ext).
(3) Re-baseline all diagnostics vs the NEW default (36,831,767). (4) TT/cache `run_one` contamination still UNFIXED.

## 🧰 2026-08-09 (late) — capgain ROOT-CAUSED, a 3-item bundle built, NOTHING SHIPPED

Detail: [`SESSION-HANDOFF-2026-08-09.md`](../archive/handoffs/SESSION-HANDOFF-2026-08-09.md).

**The defect.** `approximate_capture_gains` nets a real loss against a counter-capture that can never
happen. On `6r1/nk1q4/1p6/3p1n2/p2Pp3/4P2P/PB1Q1Pp1/2RK3R w` we prefer `c1c8`, hanging a rook to three
attackers, over `h1g1` which saves one (SF18 d16: −10.78 vs −4.34). The trace books Black's `g2xh1`
(5000) AND White's `c8xg8` (5000) and cancels them. ✅ Root cause verified by independent code read: the
two Black captures TIE, `capg_less` sorts the cheaper attacker LATER and the consumer pops `back()`, so
the PAWN capture wins the tie and leaves White's rook alive. 🎯 6-piece repro
`2R3r1/8/8/k7/8/8/6p1/3K3R b` — each capture alone is booked right (−3.50 / −2.00), together
`capture_gains` collapses to **0** and our eval reads **+6.77 vs SF18 −9.62**. A **16-pawn** error.
⚠️ `ENABLE_CAPG_TEMPO` is structurally blind to it: strict `opp > cur` never fires on equal trades.

**Second defect:** promotion uncredited — `promo_gxR` and `plain_gxR` both booked −2.00.
☠️ `apply_basic_capture` updates OCCUPANCY ONLY (no piece-type overlay), so an unguarded credit books
+9000 against a recapture priced at 1000. Guard: credit only when the promotion square is undefended.

**Built, all gated, defaults unchanged** (`LAZY_PIN` is default-true and byte-identical):

| knob | alone | in bundle |
|---|---|---|
| `ENABLE_CAPG_LAZY_PIN` | byte-identical, no measurable speed | — |
| `ENABLE_CAPG_NET_SELECT` | −100 STS, +0.72% nodes, **−7.5% NPS**, 3.0% move-change | |
| `ENABLE_CAPG_PROMO_CREDIT` | ~free, 0.8% move-change | |
| **NET + PROMO** | | **−65 STS, −1 tactical, −3.1% NODES, NPS neutral** |

★★★ **Bundling flipped the cost.** Net-select alone looked like an 8% time-to-depth tax; with promotion
credit the bundle is ~3% FASTER to depth at neutral NPS. Neither component predicted it.
⇒ Ship-on-invariant candidate, NOT an Elo candidate. ▶️ Missing: the bundle's move-change footprint, and
the 5-item version (+ `CAPG_FILE_INVARIANT_TIEBREAK` + `CAPG_LVA_STATIC`, whose −116 is stale).

### 🚨 Method findings that cost real time
- **FIVE code-reading hypotheses refuted by ablation** in one session. The ONE that survived was isolated
  with a REPRO first, then confirmed in code. ⇒ repro-first, read-second.
- **A precondition bounds where a rule CAN act, not where it DOES** — net-rule preconditions hold in
  50.8% of positions; realised move-change is 3.0%.
- **A tie-only knob under-bounds a general rule** — `CAPG_INVARIANT_ORDER` moves 1.7% (exact ties); I
  quoted that as the net rule's addressable set and was ~10× low.
- 📏 **The NPS ruler cannot resolve capgain micro-optimisations** — three provably-less-work changes
  (early-exit gate, lazy pin, double-sort removal) all measured flat. Node counts, being exact, are the
  only trustworthy speed evidence here.
- 🧰 New: `diagnostics/_d1_move_attribution.py` — depth-1 move choice vs the three-way reference in
  **win%**, no filter, SF used as an ORACLE OVER MOVES only. **73.5% of positions are neither static
  eval's to solve**; of the fixable remainder **54% have the truth move at rank 2**.

---

## 🎮 2026-08-09 — EG clamps GAME-TESTED NEUTRAL (parked) · the 5 mp class localised to `pt_queens`

    SPRT egclamp_h500 vs defaults:  +455 -450 =295 of 1200 (50.2%)
                                    elo ~ +1.4 ± 23.1   LLR -0.069   INCONCLUSIVE

Nothing shipped; `EG_CLAMP_*` stay 0 and the fingerprint is unchanged.

### ★★★ The bench and games now agree on the noise floor
The arm benched **−59** balanced STS and games measured **+1.4 ± 23.1**. That matches the near-inert
probe (H=2000 barely binds, read −151) from the opposite direction. ⇒ **|balanced STS| < ~150 is
UNRESOLVABLE.** Every clamp reading in the 250-2000 sweep was inside it, so the sweep never had a
signal to find — which is what the near-inert arm said before the games confirmed it.
☠️ **NEVER-PEEK, demonstrated on our own hardware:** at 91 games this run read **elo ~ −31** and looked
like a developing loss. Acting on that trend would have closed a live lane on noise.
★ The mechanism is real and reaches the move (rook exceeds the midgame's own headroom on **29%** of
positions; the bundle changes the d1 move on **6.0%**, near the +45 Elo `threats` control's 9.2%) — and
still measured ~0 Elo. ⇒ **Footprint is NECESSARY but not SUFFICIENT.** It buys resolvability, not value.

### 🎯 The 5 mp file-mirror class is `pt_queens` — three suspects killed by ablation
✅ 7-piece repro `2b2k1r/Q5b1/2q5/8/8/8/8/6K1 b`: `pt_queens` +149 vs +144, `pieces` inherits it.
`phase=64`, not endgame, **not turn-gated** ⇒ the MIDGAME queen evaluator. Leave-one-out: removing any
of the five non-king pieces zeroes it ⇒ an **interaction**, not a per-square table error.
☠️ Refuted: `BISHOP_MOB_SECONDARY=0` (byte-identical class, though the knob moved other evals — a
trustworthy null) · `CHEAP_QUEEN_MOB_MG=0` (the `|| g_eval_light` story was wrong; the gate was honest)
· the attacking layer — **`SCALE_ATTACK_LAYER=0` drops the term +149→+85 yet the gap stays EXACTLY 5.**
★ That invariance is the live clue: the defect sits in an **unscaled** part of the queen path. Leading
candidate is the xray block's `values[xRayPieceType] >> 6`, a raw per-type constant no SCALE knob touches.
⚠️ Three reading-derived suspects have now died here. Ablate; do not theorise.

---

## ✅ 2026-08-08 (late) — `KING_ZONE_SYM_MODE=2` SHIPPED · `EG_CLAMP_*` WIRED · a 194 mp lead found

    SHIPPED  250 / 35,426,396 / EBF 3.800 / STS 1631
    MIRROR   245 / 35,727,805 / EBF 3.856 / STS 1741
    BALANCED tactical 495 (was 500)      positional 3372 (was 3407)

↩️ `KING_ZONE_SYM_MODE=0` reproduces the previous fingerprint EXACTLY (250 / 34,426,396 / EBF 3.723), so
the change is one env value away and the `EG_CLAMP_*` wiring below is proven inert at its default.

**The knob call.** File-mirror violations **43 → 14** and the 24 mp `CHEAP_BISHOP_KING` class is
eliminated, for **−35 balanced STS** — inside the ~140 band on a 6000-point suite. ⚠️ But orig alone read
**−146** and mirror **+111**: on `sts300` alone this correct fix looks like a disaster. Third time the
skewed suite would have inverted a colour decision.
⚠️ **NOT free on nodes: +2.9% orig, +5.5% mirror, EBF 3.723 → 3.800.** Nodes are exact and deterministic,
so this cost is real where the STS delta is not. It returns most of the 7-fix bundle's −2.0%.

🚨 **CORRECTION — the file-mirror worst case is 194 mp, not 24 and not 5.** The handoff's "worst 24 → 5"
was read off the 24 mp class and missed a **194 mp outlier present in BOTH arms**:
`5k1r/5pp1/8/p3Rp2/3b4/3p2B1/6PP/7K w` (ours +5829, flipped +6023). The king-zone fix neither causes nor
touches it. ▶️ Live, unexplained, and the best remaining file-mirror lead.
★ Second fingerprint mis-read in two sessions (after WAC 243-vs-250): **read the worst case off the top
of the list, not off the class you went looking for.**

**`EG_CLAMP_KNIGHT/BISHOP/ROOK/QUEEN` are now wired**, at the end of each `evaluate_*_endgame`, per colour
(`std::max(total, -CLAMP)` for white, which accumulates negative; `std::min` for black) so the bound is on
magnitude and is mirror-symmetric by construction. Default 0 = disabled ⇒ byte-identical. They are now
genuinely testable content rather than a false null waiting to happen.
⚠️ Speed bounded BY CONSTRUCTION (4 predictable int-load-and-branch per endgame piece), not by ruler: the
`wac_speed` run was taken while the host was under load (5.4% spread) and was discarded. A same-session
two-arm reading is still owed.

### 🐛 TENTH DEFECT — the capgain tie-break is rank-invariant but NOT file-invariant

The 194 mp file-mirror worst case minimised to **six pieces**: `5k2/8/8/p3Rp2/8/8/6P1/7K w` (176 mp, all
four non-king pieces load-bearing, turn-gated). ✅ **Ablated, not read:** toggling
`ENABLE_CAPG_INVARIANT_ORDER` leaves the magnitude at exactly 176 and **swaps which orientation gets
which value** — the signature of a tie-break choosing between two equal-valued captures.

The shipped tie-break is own-perspective square, `sq` for white / `sq ^ 56` for black — a **RANK** flip.
Invariant under the colour mirror it was written for; a **FILE** mirror leaves ranks alone and reverses
file order, so same-rank ties drop straight back onto file order. Re5 attacks two undefended pawns worth
exactly 1000 each: base picks f5, the flip picks h5, where mirror(f5) is c5.

**`ENABLE_CAPG_FILE_INVARIANT_TIEBREAK`** (default off) ranks ties by attacker-to-target Chebyshev
distance first (`capture_span`), which BOTH mirrors preserve. ⚠️ Reduces but cannot eliminate — two
targets equidistant from the attacker still fall through to square order.

| | default | +tiebreak | +tiebreak +LVA_STATIC |
|---|---|---|---|
| colour violations | 11 (1.4%) | 12 | **3 (0.4%)** |
| file-mirror worst | **194 mp** | **5 mp** | **5 mp** |
| balanced STS | 3372 | 3289 (**−83**) | 3256 (**−116**) |
| balanced tactical | 495 | 498 (+3) | — |
| nodes | 35,426,396 | 34,993,191 (−1.2%) | — |

★ The residual file-mirror tail is now a **uniform 5 mp class** (median 5, worst 5) — a constant
magnitude, so by the standing heuristic it is ONE specific term, not a scatter. Best next lead.

### ☠️★★ THE PARTIAL-SWEEP LESSON HAS A LIMIT — completing this sweep did NOT recover the cost
The 7-fix bundle's costs dissolved as it completed (−147 → +1). These did not: **−83 alone, −116 as a
pair**, sub-additive but nowhere near zero, and NEGATIVE IN BOTH ORIENTATIONS (orig −23, mirror −60 for
the tie-break alone), which is much harder to explain as jaggedness than a split would be.
⇒ **"Costs dissolve when the sweep completes" is not a general law** — it was a property of that
particular interacting defect set. Do not use it to wave away a consistent negative.
⇒ Both capgain fixes stay **HELD, gated, default off**. As a pair they are a legitimate GAMES candidate
(STS was wrong in this exact direction for capped threats: −61/−77 STS, **+45 Elo**) — but that is a
games decision, not a bench-driven ship.

**`ENABLE_CAPG_LVA_STATIC` stays HELD.** Owner-reviewed. It is not merely "LVA ordering": the gather
picks the cheapest attacker by `square_values[]`, which is *also* the currency `value_gained` is computed
in (`CaptureInfo(from, r, square_values[r])`). `_static` ranks by material TYPE, leaving attacker-choice
and gain-valuation in two different currencies — a plausible mechanism for the −108 being real rather
than jagged. LVA-by-type is right for `see()`, where the currency IS material; this is approximate
capture-gains, where it is not.

---

## ✅★★★ 2026-08-08 (FINAL) — NINE symmetry defects; colour 74.5% → 1.4%; the bundle is FREE

    SHIPPED  250 / 34,426,396 / EBF 3.723 / STS 1777    peak NPS 456,765 (spread 0.8%)
    MIRROR   250 / 33,879,603 / EBF 3.785 / STS 1630
    BALANCED tactical 500 (was 485)      positional 3407 (was 3406)
    CORPUS   train 228.011 / val 230.105 (was 228.099 / 230.949)
    SPEED    nodes −2.0% (exact) · time-to-depth −3.1%

Seven of nine fixes shipped (`a87e2f5`). By mechanism: per-colour constant (knight endgame mobility
10 vs 15) · swapped file-wrap masks (pawn diagonal support) · two MUTUALLY EXCLUSIVE fixes both shipped
(rook `DBLCOUNT`, which recreated its own bug sign-flipped) · two non-mirrored rank windows (rook
own-pawn and enemy-pawn) · an unstable sort with no tie-break (capture-gains chose different captures
per orientation) · an arithmetic `>>` on a signed value (king safety) · a constexpr TABLE whose two
middle files are not file mirrors (`king_zones`, gated pending a call).

⚠️ **Two of the nine were introduced BY game-validated ships** (`MOD_KS_REALIZ` with +36.7 Elo, rook
`DBLCOUNT` with +45 Elo) ⇒ **winning Elo is no protection against carrying a colour bug in.** The mirror
test is now a SHIP GATE in `NN Engine/CLAUDE.md`.

### ★★★ Every per-fix cost measured mid-sweep was an ARTIFACT
Balanced STS as fixes landed: **−147 → −142 → −107 → −48 → −172 → +1**. Two intermediate costs were
written up as real, one of them explicitly as "a genuine cost I am not going to explain away" — and both
dissolved. Defects INTERACT, so a half-fixed eval sits on no meaningful line between broken and correct.
⇒ **Hold defaults OFF through a correctness sweep; take ONE bundle A/B at the end.** Per-fix numbers are
for choosing a DIRECTION only.
✅ **Validated, not assumed:** leave-one-out reverting each shipped fix raises violations every time
(+19 to +181). ★ A small COUNT delta can be a big MAGNITUDE fix — `CAPG_INVARIANT_ORDER` is +19 positions
but reverting it takes the worst case 1241 → 4724 mp.

### ☠️ An UNGUARDED `getenv` cost 7.5% peak NPS, and byte-identity could not see it
`CAPG_TRACE` was added as `if (std::getenv(...))` instead of the house
`if (g_capture_eval_breakdown && std::getenv(...))`; the flag is false in the search path and
short-circuits the getenv away. Without it a linear scan of `environ` ran per applied capture per eval in
the hot loop. Removing it: peak **424,755 → 456,765**, spread **6.7% → 0.8%**. Node counts were identical
throughout, so it survived a full re-baseline and only surfaced when the owner asked about leftover
instrumentation. **Every speed number taken earlier in the session measured the instrumentation.**

### 📉 The corpus is STRUCTURALLY BLIND to this work
Nine defects removed moved corpus error by **0.4%**. The loss scores each position INDEPENDENTLY, so it
cannot represent "the MIRRORED position evaluates wrongly". ⇒ **A corpus retune cannot harvest the
symmetry gains** — that is a games question. Fourth independent reason to distrust the objective.

### ⏸️ Pending calls · ☠️ Dead knobs found
✅ **RESOLVED in the 2026-08-08 (late) entry above:** `KING_ZONE_SYM_MODE=2` SHIPPED ·
`ENABLE_CAPG_LVA_STATIC` HELD · `EG_CLAMP_*` WIRED.
☠️ `ENABLE_BISHOP_FWD_RANK_FIX` remains a real defect in code unreachable behind
`ENABLE_CHEAP_BISHOP_COMPLEX` (0 of 1200 positions change) — keep the knob, it goes live the moment the
expensive path is re-enabled.
⇒ **A knob-liveness audit is the next task**: a descent that sweeps a dead knob banks a null about the
WIRING, not the mechanism.

---

## ★★★ 2026-08-08 — THE BENCH WAS THE BLOCKER: STS ranked two colour fixes BACKWARDS

🐛 Third symmetry site: **`evaluate_knights_endgame` pays 10 per free mobility square for White, 15 for
Black.** Midgame twin is symmetric (20/20, 5/5). The `4k3/8/8/8/8/3N4/P7/4K3 w` repro is off by exactly
35 mp = the d3 knight's **7** free squares × the **5** mp gap. Both repair directions were already built
and gated in 2026-06: `ENABLE_KNIGHT_MOB_SYM_UP` (White→15), `ENABLE_KNIGHT_MOB_FIX` (Black→10). They are
byte-identical on the symmetry test (both 57.4% → 47.1%, N=800), so symmetry cannot pick the value.

☠️☠️ **`sts300.epd` is 177 white-to-move vs 123 black-to-move — it cannot arbitrate a colour fix.**

| arm | STS orig | STS mirror | **balanced** | colour gap |
|---|---|---|---|---|
| baseline (10/15) | **1755** | 1651 | **3406** | +104 |
| `SYM_UP` (15/15) | 1712 | 1552 | **3264 (−142)** | +160 |
| `MOB_FIX` (10/10) | 1677 | **1728** | **3405 (−1)** | −51 |

★★★ Orig-only says `MOB_FIX` is the worst arm (−78) and `SYM_UP` better (−43). **Colour-balanced, that
inverts**: `MOB_FIX` is exactly neutral, `SYM_UP` is the loser. Same binary, same runs — only the colour
composition of the question set changed. Same shape as `rank-by-winpct-not-cp`: the metric flipped the
conclusion, not the data. 🧰 `make_mirror_suite.py` + the `sts_suite` runner sub.

✅ **`ENABLE_KNIGHT_MOB_FIX` is free on every axis**: violations 57.4%→47.1%, balanced STS 3406→3405,
colour gap +104→−51, **WAC 243→248**, nodes +0.06%. NOT shipped — a default flip is the owner's call.
⚠️ It was in the 2026-06 bundle that measured −32.2 Elo, but that bundle was never isolated and the
villain was pinned on `CAPGAIN_PAWN_FIX` (later shipped alone at ~neutral) ⇒ the −32 is **unattributed**.

🚨 **FINGERPRINT CORRECTION: the default is `243 / 35,138,590`, not 250.** Re-measured twice,
byte-identical. The 250 was the previous row's value carried across when only the node count was
updated ⇒ the 2026-08-07 symmetry fix was **+70 STS AND −7 WAC**. Re-read every field of a fingerprint
when you edit any field of it.

🐛 **Fourth site, localised not fixed:** `material` is really `blackPieceVal − whitePieceVal`, mutated
inside `approximate_capture_gains` — so the capture-gains rank bonus, which **fires in one orientation
only**, makes *material* colour-asymmetric on 16/400 positions. 6-piece repro
`8/6k1/1Rp5/8/8/4p3/5P2/4K3 w`; the asymmetry tracks `CAPG_PAWN_RANK_CLAMP` exactly (200→200, 275→275,
400→322) while the mirror side stays pinned at **exactly ±1000, the bare pawn value**, at every setting.
Ablating the clamp to 0 halves the violations (16→8), so a second independent root remains.

---

## ☠️☠️☠️ 2026-08-07 — THE BEST CORPUS FIT EVER RECORDED IS **−86 ELO**. Games, 116 of 700.

    DECISION: H0 accepted -- P1 is NOT a >= elo1 improvement
    +32 -60 =24 of 116  (37.9%)  elo ~ -85.6 +/- 74.3  LLR = -3.144   (tag sprt_noblend)

| measure | result |
|---|---|
| corpus val | **−41 — the largest movement this project has ever produced** |
| WAC | +2 (250 → 252) |
| STS | −46 (1755 → 1709) |
| **GAMES** | **≈ −86 Elo, rejected at 116 games** |

★★★ **This is the definitive statement on the corpus objective.** It is not merely unreliable — optimising
it hard makes the engine measurably worse. Five previous raw-corpus fits were bench-negative; this one is
now *games*-negative, decisively, at the largest proxy gain we have ever achieved.
⇒ **Never spend games on a raw-corpus winner again.** Route through `fit_bench_guarded.py` (benches
dispose) or don't fit at all.

↩️ **My error, recorded because it is the reusable part:** STS said −46 and I dismissed it as "within the
documented jaggedness" to justify the SPRT. **STS was directionally correct and I explained away the one
bench that disagreed with the conclusion I wanted.** The jaggedness note is real, but it is a reason to
distrust a SMALL POSITIVE, not a licence to ignore a negative on a config whose winners are all
"switch it off".

## 📉 2026-08-07 — JOINT DESCENT over the whole eval: val 230.9 → 185.5, and the ACHIEVABLE FLOOR measured

### 🎯 First: how good is good? (`_reference_ceiling.py`, 3,000 rows, same loss as the fit)
| evaluator (STATIC) vs SF18-SEARCH | train | val |
|---|---|---|
| SF18 static (NNUE) | 64.84 | 68.85 |
| SF15.1 NNUE | 67.60 | 61.61 |
| **SF11 classical** | 101.68 | **95.26** |
| SF15.1 classical | 141.44 | 139.20 |
| OURS (shipped) | 254.38 | 245.46 |

⇒ **The hand-reachable floor is ~95, not 0.** Every proxy number should be quoted against that.
★★★ **SF11 beats SF15.1-classical decisively (95 vs 139)** — newer is NOT better for hand-written eval.
📏 Same-binary classical→NNUE (139→62) sizes what is genuinely un-encodable by hand.
⚠️ 3k head-of-file sample, not random; re-run on the full 23k before quoting exact values.

### The descents (`joint_fit.py`, 63 knobs, seeded from SHIPPED DEFAULTS, 9 guard tiers)
| config | ALL.train | ALL.val | WAC | **STS** | nodes |
|---|---|---|---|---|---|
| shipped default (post symmetry fix) | 228.099 | 230.949 | 250 | **1755** | 35.1M |
| gates OFF, tuned | 184.926 | 190.003 | 252 | **1634 (−121)** | 37.9M |
| **gates ON, tuned** | **178.183** | **185.534** | 251 | **1584 (−171)** | 39.5M |

☠️☠️ **BENCH-NEGATIVE — this is the FIFTH consecutive raw-corpus fit to fail the benches.** A −41 val gain
costs **−121 STS**; the gates-on config buys 4.5 more val for another −50 STS. Both also need **8-13% more
nodes** for the same solves.
↩️ **RETRACTED mid-session:** I first called this a break in the bench-negative record on the basis of WAC
250 → 252. **WAC is at its ceiling here and is insensitive**; STS is the discriminating bench and it says
−121. The recorded guidance (weight STS ≫ WAC) exists precisely for this, and I read the wrong one first.
★ The tell was visible before the bench ran and I talked past it: the winners are overwhelmingly
"switch it off" (`PV_BOOST_MAG=0`, `IMBALANCE_SCALE=0`, `EG_EXIST_KNIGHT/BISHOP=0`, `SCALE_PAWN_RANK`
100→30), which is the `corpus-fit-flattens-eval` signature.

### ✅★★★ THE REAL WIN OF THE SESSION: the colour-symmetry fix is worth +70 STS ON ITS OWN
Current default **STS 1755** vs the pre-fix register value **1685**. A pure correctness fix — the king-race
tempo polarity, two sites — bought **+70 STS** with no tuning at all. That is larger than anything the
63-knob descent produced, in the opposite direction.
⇒ **Re-baseline the register: `35,138,590 / EBF 3.804→3.839 / WAC 250 / STS 1755`.**
⇒ And it strengthens the case for finishing the cleanup: 57.4% of positions still violate antisymmetry.

### ☠️ THE METHOD ERROR THAT NEARLY BURIED THE RESULT
The first descent tried `ENABLE_WINNABILITY` / `ENABLE_CLOSEDNESS` / `ENABLE_ENDGAME_SCALE` on every pass
and selected none. **Reported as a clean null. It was an artifact.** A gate is one knob and its weights are
others; flipping the gate evaluates it at hand-guessed defaults, and while the gate is OFF its weights are
inert, so the descent sees no gradient and never explores where the mechanism pays. `ENABLE_CLOSEDNESS`
was worse than untested — all-zero tables make gate-on **byte-identical** to gate-off.
✅ Forcing the gates on and tuning their weights makes them the **best config** (185.5 vs 190.0 val), and
gate-on at default weights is already −8.6 val. 🧰 `joint_fit.py FORCE=...`.
★ The closedness table, fitted freely, **reproduced Ethereal's shape unprompted**: `CLOSED_N1/N4 = −40`
(knights penalised in OPEN positions), `CLOSED_R7 = −120` (rooks penalised in CLOSED). Independent support.

### ⚠️ Caveats that must travel with these numbers
- **~14 knobs still pinned at grid edges in BOTH runs** (`PV_BOOST_MAG=0`, `IMBALANCE_SCALE=0`,
  `EG_EXIST_KNIGHT/BISHOP=0`, `SCALE_PAWN_RANK=30`, `PAWN_CLAMP_MID=60`, `STRUCT_OPPOSED_*=40`,
  `MOD_KS_REALIZ=512`, …). The values are bounded by my grid, not by the objective — widening once already
  doubled the gain (−20.9 → −43.2 train), so these are not converged.
- **The direction is largely "switch things off"** — the documented `corpus-fit-flattens-eval` signature.
  Mitigated but not removed by the WAC result.
- 🐛 **`passer_under_fire` regresses on VAL in every run** (301.7 → 338.1 gates-off, → 387.4 gates-on) and
  is worse in the *better* config. The guard never caught it because **guards test TRAIN only**.
- ⚖️ `_venue_power.py`: the 700-game SPRT cap resolves ~±30 Elo. +20 Elo would need ~1,087 games vs SF18,
  +10 Elo ~4,344. A sub-30 effect will not resolve.
- ☠️ **Still no reliable corpus→Elo mapping**: threats moved −5.2 and won +45; pawns moved −22 and won ~0.

## 🔧 2026-08-07 — COLOUR-SYMMETRY CLEANUP, partial: 74.5% → 57.4%. Fingerprint MOVED.

🚨 **New default fingerprint `35,138,590 / EBF 3.839`** (was `250 / 35,791,173 / EBF 3.804`). Byte-identity
was broken deliberately — a correct symmetry fix MUST change output. WAC still 250/300.
🚨 **The corpus baseline `228.347 / 231.177` is now STALE** — `our_total_base` on all 23,113 rows refers to
the old eval. Run `refresh_bank_ours.py` and re-derive before any fit.

### ✅ FIXED — king-race tempo polarity, the same bug in two places
`kingCanCatch` correctly flips polarity by colour; the tempo term beside it did not.
- `advanced_endgame_eval` inline passer block (**dead at default** — runs only when `ENABLE_PASSER_V3=0`)
- **`passer_king_race_one`, the V3 successor — LIVE.** The bug was copied forward verbatim.

In both, the White branch computed `diff = (turn) ? ... : ...` where `kingCanCatch` two lines up used
`(!turn)`. The catcher on that branch is Black, so the tempo credit had the wrong polarity and White's
passer was docked a penalty its Black mirror escaped. Hand-verified on b5/kings e1-e8: White's
`passedBonus` came out `3·ppInc/16` vs Black's `4·ppInc/16` — **exactly the 4/3 ratio measured**
(1.32 / 1.31 / 1.33 at b5 / c6 / d7).
✅ **Result: single pawn on a bare board is now PERFECTLY symmetric on all 48 squares** (was 30/46 broken,
worst +830 mp). Corpus-wide violations 74.5% → 57.4%.

### ↩️ TRIED AND REVERTED — capture-gains evasion polarity
`find_and_pop_last_viable_capture(opp_captures, …, current_turn)` at two sites reads as wrong: the stack
belongs to the other side, `find_last_viable_capture` beside it uses `!current_turn`, and both helpers
define `captureColour` identically. With the wrong polarity `isValid` fails for every entry and — since
the helper pops unconditionally — it DRAINS the opponent's whole stack. Changing it to `!current_turn`
**made asymmetry worse** (capture_gains 43 pos/583 mp → 50/688; total 82,264 → 92,450). Reverted; the
measurement is recorded in a code comment so it is not re-attempted on the same reasoning.

### ☠️ RETRACTED — `imbalance_white`/`imbalance_black` were never a defect
Reported as the largest remaining source (87 positions, 1722 mp mean). They are **signed** fields in the
Black-positive frame, so they negate-and-swap; the test checked plain swap and flagged all 87.
**`kaufman_imbalance` — the term that actually reaches `total` — is perfectly antisymmetric on every one.**
★★★ Three invariant families live in this breakdown and mixing them manufactures phantom bugs:
signed contributions **negate**; side-labelled magnitudes (`det_*_pieceval`, mobility) **plain-swap**;
side-labelled signed values (`imbalance_*`) **negate AND swap**. `_eval_symmetry.py` now encodes all three.

### ▶️ STILL OPEN — with a four-piece repro in hand
| source | positions | mean | note |
|---|---|---|---|
| `pieces` (`pt_pawns` 302, `pt_rooks` 233, `pt_knights` 223) | 616 | 69 | broadest |
| `advanced_endgame_total` / `ae_input` | 352 | 107 | |
| `material` / `capture_gains` / `det_*_pieceval` | 43 | 603 | all three fire on the SAME positions |
| `piece_value_boost` | 36 | 303 | **amplifier, not a source** |

🎯 **MINIMAL REPRO: `4k3/8/8/8/8/3N4/P7/4K3 w` — off by 35 mp, isolated to `pt_knights`.**
Own-side pawn + knight is asymmetric **24 out of 24** sampled placements. Clean in isolation: single piece
(N/B/R/Q all 0), single pawn (0/48), pawn vs enemy pawn (0/25), pawn + own rook (0/19), knight vs enemy
knight (0/29). Persists with the knight far from the pawn (+20 h3, +30 b3, +35 d3) ⇒ **not proximity**;
the knight evaluator reads some pawn-derived state asymmetrically. ✅ Already ruled out: the
`BB_PAWN_ATTACKS[colour][r]` guards at L3470/L3565 are correctly mirrored.
Also open: 2 white pawns is asymmetric 2/21 (worst +135 at `4k3/8/8/8/8/8/P6P/4K3`) — a separate
pawn-pawn thread.

⚠️ **`piece_value_boost` amplifies whatever remains.** Its ±1500 trigger is written symmetrically and is
NOT itself buggy, but it is a hard step: two positions differing by 61 mp landed either side of it and
came out 830 mp apart — a 13× magnification. Worth softening to a ramp regardless of colour.

## 🚨 2026-08-06 evening — TWO LATENT DEFECTS FOUND; pawn lane closed; 21 knobs + 8.5× corpus banked

**No games run. Engine byte-identical at defaults throughout (`250 / 35,791,173 / EBF 3.804`, verified 4×).**

### ☠️ BLOCKER: the eval is not colour-symmetric
`eval(mirror(b))` must equal `-eval(b)`. It fails in **1,121 / 1,500 = 74.7%** of positions, median 51 mp,
worst **3,738 mp (374 cp)**. Reproduces on four pieces: `4k3/8/8/8/8/8/4P3/4K3 w` vs its mirror, off by 27 mp.
✅ Instrument validated — bare kings / kings facing / startpos all return exactly 0; deterministic across
repeats; no order dependence (ruled out global-state contamination, which matters because our static eval
shares C++ globals). ⚠️ Side-to-move terms are not an excuse: `mirror()` swaps `turn` as well.
**Multiple sources**: `passed_pawn_support` owns the whole KPK case; `passer_king_race_one` (the eval's only
`turn` consumer) is ~7 of 27 mp; but in the worst real position ~2,300 mp of the asymmetry lies OUTSIDE
`passed_pawn_support`. ✅ Ruled out: `boost_pieces_for_supporting_passed_pawns` (its `y > 2` / `y < 5` gates
ARE correct rank mirrors). LATENT, not new — byte-identity held all day and cannot introduce this.
☠️ **Blocks the joint retune**: fitting ~60 constants against a function wrong in 3/4 of its domain lets the
optimiser absorb the bug. A correct fix MUST break the current fingerprint. 🧰 `_eval_symmetry.py`.

### 🐛 The phase blend never completes — a ~20% step
`blend_range = 30` implies a 40→70 ramp, but the blend only runs inside `!isEndGame` (phase ≤ 64), so the
endgame weight tops out at **24/30 = 80%** and then jumps to 100%. Every blended piece type has a
discontinuity of ~20% of `(result_end − result_mid)` at the boundary. Now knobbed (`PHASE_BLEND_LO/RANGE`);
RANGE=24 closes it.

### 📊 Where the pawn lane actually ended
- ☠️ **Sibling invariance REFUTED.** Deleting the pawn terms changes the top move **7.1%** of the time
  (≥25 cp regret) vs the `threats` control's **5.1%** — pawns reorder MORE than the +45 Elo term. The
  mechanism holds only among piece moves (`QUIET_ONLY` collapses spread 49.4 → 6.7 cp); the candidate set
  is not piece moves.
- **Exchange rate, one sample, full ladder**: rook exact (ours 4.98 vs 5.01/5.02/5.09) but **minors ~7%
  below the classical consensus** (N 3.37 vs 3.60/3.67/3.92). Global scale k ≈ 1.0 ⇒ a RATIO defect.
- **`pieces` is the top contributor in 56% of material collapses**, and its excess flips sign against a
  quiet control (+0.27 → −0.23).
- 🚨 **Ranking by cp vs win% INVERTS the conditioning** and the worst-decile sets overlap only 33-53%.
  Retracted a "6× worse when losing / 2× worse in endgames" conclusion on that basis. Error is fat-tailed
  and two-sided (worst decile = 31-36% of win% error) ⇒ a uniform ratio correction was withdrawn.

### ✅ Banked
Corpus **2,713 → 23,113 rows** (bank 24,656, fully SF18-labelled at **d13**, depth matched deliberately —
the script defaults to d18 and mixing depths would put two truth standards in one target column).
New shipped-default baseline **train 228.347 / val 231.177**; snapshots `*_pre0806b.csv`.
**21 new knobs, all gated, all byte-identical off**: `EG_EXIST_KNIGHT/BISHOP/ROOK/QUEEN`,
`MG_CLAMP_KNIGHT/BISHOP_A/BISHOP_B`, `EG_CLAMP_*` (declared, unwired), `ENABLE_WINNABILITY` + 11 `WINNAB_*`,
`ENABLE_CLOSEDNESS` + `CLOSED_N/R/B_PCT[9]`, `PHASE_BLEND_LO/RANGE`. NPS peak **454,491** vs register
445,330 ⇒ no cost. 🐛 `endgame_convertibility_scale` was found **built, wired and never run**
(`ENABLE_ENDGAME_SCALE=0`) — add it to the grid.

## ⚖️ Pawn iteration 3 — shipped regime, widened corpus, `PPS_*` exposed ⇒ **elo ~+18 at 389g, stopped** (2026-08-06)

First descent run **in the SHIPPED regime** (earlier ones optimised inside `ENABLE_KS_CHECK_V2=1`, which we
do not ship, so their winners were never directly applicable), on the corpus widened to **4,987 rows**, and
with the passed-pawn SUPPORT magnitudes exposed for the first time.

    corpus (new baseline)  shipped default  train 230.555 / val 234.881
    fitted                                  train 212.702 / val 213.028   (-21.85 val, all 9 guards held)
    SPRT vs base           +161 -141 =89 @ 389 games, LLR +0.556, elo ~+18  (stopped for context transfer)

★ **`PPS_OWN_ATTACK 60→35` was the single largest move of the round** — those magnitudes (`y*75`, `y*100`,
`y*60`, `y*50` in `boost_pieces_for_supporting_passed_pawns`) had never been tuned at all.
★★ Consistent across all three descents: **pawn values want to come DOWN nearly everywhere, except rank 7
which wants UP.** `PAWN_CLAMP_MID` has now walked **225 → 175 → 140**.
⚠️ The SPRT was volatile and unsettled when stopped: check trajectory **−6, +6, +4, +2, +2, +8, +18**.
Treat +18 as a local upswing, not a converged estimate.
⇒ **Four pawn arms now: −15, ~+4, +12.4 ±30.2, ~+18(unsettled).** None resolvable; none negative except the
first.
☠️ **The "sibling invariance" explanation was tested that evening and REFUTED** (`_sibling_spread.py`, 800
positions × 2 seeds, zero SF): deleting the pawn terms changes the top move **14.0%/16.6%** of the time
(**7.1%** at ≥25 cp regret) against the `threats` control's **10.0%/11.5%** (5.1%) — **pawns reorder more
than the term that won +45 Elo.** The mechanism holds only among piece moves (`QUIET_ONLY=1` spread
collapses 49.4 → 6.7 cp); the candidate set is not piece moves. ⇒ Leading explanation is now simply that
**the effect is ~10-20 Elo and under our measurement floor.** See
`pawn-scoring-may-be-unable-to-change-our-move` (kept as a refutation record).

🚨 **CORPUS CHANGED**: `diverse_corpus_wide` 2,713 → 4,987 rows (bank labelled to 4,925/4,987; ~4 pos/sec at
d13). Snapshots `*_pre0806.csv`. **No `val` measured before 2026-08-06 is comparable to one after.**
⚡ **SPEED, re-established properly**: pinned **peak 445,330 NPS** vs the register's 446,218 ⇒ today's
additions cost nothing measurable. (Median 431k, spread 5.9% — peak-of-N is the right statistic; a
median-of-3 would have shown a phantom slowdown.) 🐛 One genuinely unconditional cost was introduced and
then removed: the `opposed` mask was computed per pawn per eval even at the default. **Byte-identity cannot
detect added work — only added output change.**

## ⚖️ `ISOLATED`/`BACKWARD` ALONE, at last: **+12.4 ±30.2 Elo over 700 games** (2026-08-06)

First time these were ever tested in isolation. `ISOLATED_PAWN_PEN=120 BACKWARD_PAWN_PEN=120` (the value the
joint descent chose — note **2.5× below the hand-picked 200/100** they were previously judged on).

    W 280  L 255  D 165   score 51.8%   elo +12.4  margin ±30.2   LLR −0.013
    decision: inconclusive — hit max_games without crossing a bound

⚖️ **This is exactly what `_venue_power.py` predicted before the run**: resolving +10 Elo needs ~4,344
games; 700 buys ±30. So the honest statement is **"not ≥25 Elo, point estimate +12.4"** — NOT "failed".
★ It was also the **only** pawn arm of the session that never decayed: readings across ten checks were
+7, −3, +8, +8, +11, +17, +17, +20, +14, +9 — a flat non-negative band, versus `pawn2` which spiked to +44
and fell to +4, and iteration 1 which fell to −15.
⇒ The owner's thesis (isolated/backward measure *true structural weaknesses* and should be worth something)
is **not refuted and is mildly supported** — it simply sits under this project's game-resolution floor.
▶️ To resolve it would take ~4,000+ games. Worth doing only if it is bundled with other small positives, or
if a cheaper high-power venue is built.

## ☠️ Pawn iteration 2 — endgame surface + `opposed` + tunable caps ⇒ **elo ~+4, still nothing** (2026-08-06)

Made tunable for the first time: the ENDGAME structural literals (`EG_PHALANX/SUPPORT/DEFEND/LATENT` —
previously hardcoded, reachable by no knob, **never fitted once**), both per-pawn caps, per-phase structural
rank curves, `opposed` (the signal `getPPIncrement` computes then discards), `PASSER_R_MAX`, and the six
`PP_*` constants. Joint descent over ~105 knobs.

| metric | base | iter 1 | iter 2 |
|---|---|---|---|
| corpus val (shipped regime) | 279.51 | 265.53 | **262.10** |
| joint-run ALL.val | 300.37 | 256.71 | **252.32** |
| **SPRT vs base** | — | **−15** (232g) | **~+4** (324g, LLR −0.771, cut) |

☠️ **Three corpus improvements in a row (−7.3, −13.98, −17.4) and no Elo from any of them.** The pawn
subsystem is **0-for-3 in games**. The proxy improved monotonically while the game result did not move.
★★★ Matches `most-eval-error-is-move-neutral`: we keep making the eval agree with SF18 without changing the
moves we play.

**What the descent chose, and what it overturns:**
- ☠️ **Both caps want to go DOWN** (`PAWN_CLAMP_MID 225→175`, `PAWN_CLAMP_EG 175→125`) *even with new terms
  competing for the headroom* — against both the redesign brief and the "new terms need room" intuition.
- ✅ **`opposed` pays**: both phases pinned to the grid minimum 60% ⇒ an opposed pawn's structure is worth
  ~40% less. ⚠️ Corpus evidence only.
- ↩️ **`PASSER_R_MAX` declined the extra headroom** (offered 512, kept 384) ⇒ the earlier "the architecture
  blocks a passer valuation it wants to pay" reading was **overstated**.

## ☠️ Fitted pawn model: −13.98 corpus val, ALL nine guards improved ⇒ **elo ~−15 in games** (2026-08-05)

First time the pawn tables were ever FITTED rather than hand-picked (new per-rank `RANK_*_R2..R7` and
per-file `CHAIN_F_*`/`WALL_F_*` knobs; whole-table `SCALE_*` could only rescale a chosen shape). Joint
win%-descent also switched `ISOLATED_PAWN_PEN` on at **80** and `BACKWARD_PAWN_PEN` at **120** — 2.5× below
the hand-picked 200/100 they had previously been judged on.

| metric | base | fitted |
|---|---|---|
| corpus val (shipped regime) | 279.51 | **265.53** (−13.98) |
| all 9 guard tiers | — | **every one improved** |
| WAC / nodes / STS | 250 / 35,791,173 / 1685 | 245 / 34,724,789 / **1668** |
| **SPRT vs base** | — | **+84 −94 =55, LLR −1.731, elo ~−15** (stopped at 232g, trending to H0) |

☠️ **A −14 corpus gain with every guard improving produced no Elo.** Third proxy failure of the day, after
`+58 STS ⇒ ~0 Elo` (pawn structure) and the obstruction blend. ★★★ Consistent with
`most-eval-error-is-move-neutral`: 52% of our eval error is large but does NOT change the move we play, so
making the eval more SF-accurate moves the corpus number without moving the game result. **Pawn terms look
especially prone to this** — they shift standing evaluations more than they flip candidate moves.
⚠️ Not a clean kill of any single idea: the arm changed ~40 knobs at once. `ISOLATED`/`BACKWARD` in
particular remain untested individually.
⚠️ Caveat: ~4 minutes of the run overlapped a duplicate SPRT (see below), so a handful of games are suspect;
both arms were slowed equally so the bias is largely symmetric.

## 🐛 The `ps` sub reported a live SPRT as dead, and a duplicate was launched on top of it (2026-08-05)

`overnight_runner.sh ps` grepped only `tactical_test|sts_test|movematch|tournament.py|setupAI` — it never
matched **`sprt.py`** or **`pyrun`** jobs. A running SPRT showed "none running", was declared crashed, and a
second SPRT was started against it: seven workers competing on time-controlled games.
✅ Pattern fixed to include `sprt\.py|spsa\.py|gauntlet|annotate\.py|diagnostics/`.
★ Same blind spot had earlier caused two long `pawn_truth_generator` runs to be declared dead while merely
slow. **A negative from a monitoring tool is a claim about the tool until confirmed with `pgrep -af`.**

## ☠️ `ENABLE_IMPROVING` + `ENABLE_CONT_HIST_2PLY` re-tested — both FAIL, theory falsified (2026-07-30)

Both were queued as **revived by the malus ship**, on the triage rule *"does the feature CONSUME history?"*
Re-tested against gravcap (baseline `254 / 35,982,407 / STS 1629`), on the stripped build:

| arm | WAC | nodes | **STS** |
|---|---|---|---|
| `ENABLE_IMPROVING` | 243 (−11) | −0.6% | **1592 (−37)** |
| `ENABLE_CONT_HIST_2PLY` | 250 (−4) | +4.7% | **1541 (−88)** |

☠️ **Both fail on both metrics.** `CONT_HIST_2PLY` had **both** stated preconditions satisfied —
`CONT2_GRAVITY_DIV = 4` (the b/4 down-weight its header demanded) and the bonus/malus rework — and still
lost 88 STS. `ENABLE_IMPROVING` is worse than its banked −5 Elo despite the statScore recalibration that
was the reason to revisit it.
⇒ **The "consumes history ⇒ malus revived it" triage rule DOES NOT WORK.** It was stated in advance that a
positive `CONT_HIST_2PLY` would generalise the theory to `ENABLE_PIECE_CONTHIST` and `ENABLE_THREAT_HIST`;
it was negative, so **those remain speculative, not warranted.**
⚠️ Only `CONT_HIST_2PLY`'s WAC improved vs the earlier 240-under-gravcap note (→250); nodes and STS both
got worse, so that is not a revival.
⇒ Search is **0-for-9** for the session. ★ Both this year's search wins (qdelta, gravcap) came from a
**specific mechanism insight**, never from working through the knob list — which is now the ninth
data point for that pattern.

## ☠️ Ordering quality does NOT substitute for the pre-search (2026-07-30)

The pre-search sells **INTERIOR HEURISTIC POPULATION** (38.7% of all cutoffs) — owner: *"the ordering
gained there is somehow loadbearing; we haven't figured out how to replace it."* Since the pre-search-off
penalty fell **54.7% → 30.7%** when gravcap shipped, the hypothesis was that **history QUALITY substitutes
for pre-search QUANTITY**, which would give a program: stack ordering wins ⇒ trim the pre-search ⇒ the
LARGE node cut the corrected pricing says we need (halving ≈ 1.3 ply, vs 0.23 for `LMR_EXTRA=2`).

★ **Method worth reusing: the pre-search-off penalty is a far better instrument for ordering quality than
STS** — deterministic, node-based, and it moves in large legible steps.

**2×2, all arms `ENABLE_ROOT_TABLE=1` so p-on/p-off are like-for-like:**
| config | p-on | p-off | Δ solves | **node penalty** |
|---|---|---|---|---|
| control | 248 / 39,513,075 | 244 / 47,028,063 | −4 | **19.0%** |
| + `ENABLE_STATIC_ORDER` | 244 / 39,177,402 | 247 / 47,117,611 | +3 | **20.3%** |

☠️ **NO on the exact metric.** Static order does not cut the pre-search's node contribution (19.0 → 20.3,
slightly worse) ⇒ **gravcap's 54.7→30.7 was specific to history MALUS / discrimination, not to ordering
quality in general.** The "stack ordering until the pre-search is cheap" program is **not currently
justified.** ⚠️ The +3 vs −4 solve swing sits inside the ±3-4 band that failed to survive STS or pricing
every time this session — do not build on it.

📋 **UPDATED FIGURE: the pre-search is LESS load-bearing than the notes said** — fresh like-for-like control
is **19.0% nodes / −4 solves** vs the banked 30.7% / 10-14 solves. Measure future work against 19.0%.
🪤 **`ENABLE_ROOT_TABLE` defaults to FALSE**, and the table is what makes p-off viable (111→243 solves); a
p-off run without it returns ~113 solves. I made exactly that mistake and briefly computed a 50.5%
"penalty". ★ **A number that misses the banked figure by a wide margin is a SETUP MISMATCH, not a
discovery** — re-running the control in the same batch is what kept this interpretable.

## ⚖️ THE EXCHANGE RATE — why the search lane keeps losing (2026-07-30, owner's reframing)

★★ **Owner's observation: at d10 SF18 solves LESS tactically than us but is 24pp better positionally**
(STS ours 54.9% vs SF18 79.3%; our WAC is 254/300 = **84.7%, near ceiling**). ⇒ **Every search arm this
session was spending the resource we are POOR in (positional) to buy the one we are RICH in
(tactical/nodes).** That, not bad luck, is why 0-for-7 all priced 5-10× against.
▶️ **WEIGHT STS FAR ABOVE WAC when judging anything.** WAC deltas of ±3-6 are near-meaningless at ceiling;
STS deltas of 25+ are where strength actually lives. (I led with solves all session because the runner
prints them first, and mis-called `ENABLE_STATIC_ORDER` because of it — see below.)

☠️ **PRICING CORRECTION — I had been using the WRONG branching factor.** Ply-equivalents must use the
**real ~1.7/ply** ([ebf-metric-is-not-comparable]), not the **3.82** the bench prints, which that note
explicitly flags as not comparable. Corrected: `ply = ln(1 + saving) / ln(1.7)`, and STS ≈ 54/ply.

| node saving | ply | STS-equivalent |
|---|---|---|
| 3.32% (`RFP_MAX_DEPTH=8`) | 0.06 | ~3 |
| 12.9% (`LMR_EXTRA=2`) | 0.23 | **~12** |
| 50% (halving the tree) | 1.30 | ~70 |

⇒ Node savings are worth **~2.5× more** than I claimed; the "off by 15-25×" figures quoted earlier are
really **7-10×**. Every conclusion holds, the margin was overstated. ★ **Even HALVING the tree buys ~1.3
ply.** Node-saving is a weak lever for us at any magnitude we can reach.

★ **But pruning is BLOCKED, not dead** (owner: *"they do perform hyper aggressive pruning compared to us"*).
SF prunes far harder, uses **61.6× fewer nodes at d10**, and still judges 24pp better. Our pruning is too
**timid**, not too aggressive — and every attempt to fix that costs STS **because the eval cannot support
it**. Causal chain: **weak eval → pruning untrustworthy → 61× more nodes → which buy no judgment.**
⇒ SF's aggression is a **consequence** of a trustworthy eval, not a portable design choice. Eval and
pruning aggression are a pair, and **eval must go first.**

## `ENABLE_STATIC_ORDER` + aggression — ordering is mildly POSITIVE, aggression stays negative (2026-07-30)

Testing the owner's thesis that **move-ordering improvements should enable stronger pruning** (LMP/LMR key
on move INDEX, so what makes late-move pruning safe is that the tail is genuinely bad — an ordering
property, not an eval one). ★ The feature was **already built and gated off**, scoped exactly right:
`STATIC_ORDER_HIST_MAX = 0` = apply only where history is SILENT, i.e. in the **tail**, which is where
pruning safety is decided (`fmc-headroom-ordering-not-bottleneck`: FMC measures the HEAD).

| arm | WAC | nodes | **STS** |
|---|---|---|---|
| baseline | 254 | 35,982,407 | **1629** |
| `ENABLE_STATIC_ORDER=1` | 251 | **−1.6%** | **1637 (+8)** |
| `LMR_EXTRA=2` | 248 | **−12.9%** | **1567 (−62)** |
| corner (both) | 244 | −15.1% | — |

✅ **Static order alone is the only NON-NEGATIVE arm of the session: +8 STS at negative node cost.**
⚠️ I first dismissed it because it lost 3 WAC solves — **the wrong metric**, per the reframing above.
Small and not clearly gateable alone, but real and free.
☠️ **`LMR_EXTRA=2`'s −55 Elo was NOT stale.** Under gravcap it costs **−62 STS** against ~12 STS of node
value, and −62 tracks the original −55 Elo almost exactly ⇒ **gravcap's ordering gain did not buy the right
to reduce harder.**
☠️ The corner is **purely additive** (−3 + −6 = −9 WAC observed −10; −1.6% + −12.9% = −14.5% observed
−15.1%) ⇒ **no interaction**; ordering did not rescue aggression.
▶️ **The thesis is not fully tested though:** `LMR_EXTRA` is a **blunt GLOBAL** reduction increase, applied
even to moves history ranks confidently. The ordering-buys-pruning argument properly applies to
**INDEX-KEYED** pruning (LMP), where better tail ordering directly changes what sits at index 12. **Untested
— backlog.**

## Aggression × guard **Pair B — THESIS FALSIFIED, LANE CLOSED** (2026-07-30)

`[lmr_guards]` counters added first (`pv_saves` / `killer_saves` / `capchain_skips` / `capchain_less`),
each counting the branch that **acts** — a move the reduction would otherwise have taken and the guard
rescued. Refactor byte-identical: **254 / 35,982,407 / EBF 3.820**, all counters 0 with guards off.

The lane's premise was that guards had only ever been measured at **baseline** aggression, where they
cannot pay (null by construction), while the one aggression lever tried without a guard (`LMR_EXTRA=2`)
cost **−55 Elo** — *"both diagonals tested, never the corner."*

| arm | solves | nodes | vs base | guard fires |
|---|---|---|---|---|
| baseline | **254** | 35,982,407 | — | — |
| aggression `LMR_EXTRA=2` | 248 | 31,341,096 | **−12.9%** | — |
| capchain guard alone | 253 | 52,474,625 | **+45.8%** | `capchain_less` 3,833,402 |
| **corner A** agg + capchain | **244** | 43,643,465 | +21.3% | `capchain_less` 3,399,344 |
| **corner B** agg + `PROTECT_KILLERS` | **240** | 35,163,456 | −2.3% | `killer_saves` 600,169 |

☠️ **Both corners are worse than either diagonal.** Corner A (244) sits below aggression alone (248) *and*
guard alone (253); corner B (240) is worse still and returns nearly all the node saving
(−12.9% → −2.3%) while losing **14 solves**.
✅ **Conclusive rather than another ambiguous null because the counters FIRED** (3.8M / 600k acts) — the
"guard over an empty set" failure mode is ruled out, and the counters were built *before* the 2×2.
⚠️ Same **interaction-not-addition** signature as Pair A, now with two independent guard mechanisms.
☠️ The capchain guard alone costs **+45.8% nodes for −1 solve** — effectively disabling LMR inside capture
chains at enormous expense for nothing.
⚠️ **Unexplained, and deliberately not given a mechanism:** reducing *less* should search more thoroughly,
so at fixed depth solves should hold or rise; corner A instead falls below both baseline and aggression.
Outside the ±3 band, and not a clock effect (`TIME_LIMIT = 600 s/move`).
⇒ **Do not reopen by tuning guard thresholds** — Pair A already showed that surface is chaotic, and Pair B
shows the corner itself is the wrong place to stand.

## The q-cache is unsound-but-profitable — and the "masking" lead is **RETRACTED** (2026-07-30)

Knobs `QCACHE_EXACT_ONLY` + `[qcache_hits]` counters, default-off, byte-identical
(**254 / 35,982,407**). All comparisons fixed-depth and deterministic: `LONG_FORMAT` has
`TIME_LIMIT = 600 s/move` and the whole 300-position d10 run takes ~77 s, so **nothing truncates** — an
earlier worry of mine that the no-cache regime was time-truncated was simply wrong.

### Measurements
| config | solves | nodes | q-cache hits |
|---|---|---|---|
| full cache | **254** | 35,982,407 | 1,457,574 (**99.5% bound**) |
| `QCACHE_EXACT_ONLY=1` | **246** | 38,963,635 | 9,568 |
| `DISABLE_QCACHE=1` | **246** | 38,451,470 | 0 |

### ☠️ Do NOT read these as "unsound but profitable" — that reading was wrong
⚠️ **The bound reuse is CORRECT and STANDARD, the same as SF.** `LOWERBOUND` means "true >= score", so
returning it on `score >= beta` is a valid cutoff; `UPPERBOUND` on `score <= alpha` is a valid fail-low.
☠️ **`QCACHE_EXACT_ONLY` is near-tautological.** PVS runs most searches on a **null window**
(`beta = alpha + 1`), and no integer lies strictly between `alpha` and `alpha+1`, so **EXACT is impossible
on a null-window search** — it can only arise from the minority of full-window calls. The 99.5% / 0.5%
split is therefore **exactly what theory predicts**, and disabling bound reuse zeroed the cache because it
disabled **the only path that can produce hits**.
☠️ **"A real cache cannot change fixed-depth results" is also false** — every TT does, since a hit prunes a
subtree and returns a stored bound instead of a fresh fail-soft value (this is why engines are not
bit-reproducible across TT sizes). **254 → 246 on removal is ordinary**, and the 132-STS cost is **not a
puzzle**: it is what removing a working TT costs.

### ✅ Where the q-cache genuinely differs from SF
| | ours | SF |
|---|---|---|
| depth field | **none** | stores depth, requires `entry.depth >= needed` (qsearch at `DEPTH_QS`) |
| replacement | direct-mapped, always overwrite | 3-way bucket, depth + generation priority |
| aging | **none, never cleared** | generation counter refreshed per search |
| abort/draw stores | stored them (fixed, `19c1c21`) | refused |

★ The missing **age/generation** field is the most interesting gap — same root cause as the poisoning bug:
entries outlive the search that created them with no way to prefer fresh ones. The missing depth field is
defensible, since every `get_q_search_eval` call enters at `qDepth = 0`.

### ☠️ RETRACTED — "the q-cache masks eval work"
Measuring a **SEARCH** change in both regimes shows it is amplified as much as any eval change:

| change | type | cached | uncached | shift |
|---|---|---|---|---|
| corrhist RFP-only | eval | +1 | +81 | +80 |
| KS bundle | eval | −58 | +105 | +163 |
| **`LMP_MAX_DEPTH=8`** | **search** | **−170** | **+7** | **+177** |

Uncached absolutes — control **1497**, LMP8 **1504**, corrhist **1578**, KS **1602** — show **all three
changes beating the uncached control, including one that is unambiguously bad.** That is a **pathological
baseline**, not three good changes. ⇒ **`DISABLE_QCACHE` is not a valid measurement regime; deltas measured
in it do not transfer.** It stays a mechanism probe only.
★ **Same lesson as the depth artifact in a new costume: THE REGIME IS PART OF THE CONFIG.** There the bench
DEPTH was wrong, here the CACHE STATE was; in both the individual measurements were correct and
reproducible while the **cross-regime inference** was the error.
✅ **Method to reuse: before believing any cross-regime delta, measure a change of the OPPOSITE KIND in both
regimes.** If it moves too, the effect is generic.

## The d10 depth-artifact audit — **artifact CONFIRMED, 0-for-2 on rescuing knobs** (2026-07-30)

Re-tested the depth-capped knobs at d10 AND d12. Bases: d10 `254 / 35,982,407 / STS 1629`,
d12 `268 / 106,879,693 / STS 1737`.

| knob | d10 Δnodes | d12 Δnodes | ratio | d12 verdict |
|---|---|---|---|---|
| `RFP_MAX_DEPTH=8` | **−0.008%** (2,895 nodes) | **−3.32%** | **~415×** | ☠️ −4 solves, **STS 1712 (−25)** |
| `LMP_MAX_DEPTH=8` | +2.8%, −8 solves | +5.35%, −5 solves | ~2× | ☠️ bad at BOTH depths |

☠️ **The strong hypothesis is FALSE.** The audit was opened on the expectation that it might reopen failed
search work in bulk. It did not. The artifact is **real and large on `RFP_MAX_DEPTH`** — a d10 sweep of that
knob moved 2,895 nodes out of 36M and would have reported "null" for any value — but **measuring it properly
at d12 still says no**, and `LMP_MAX_DEPTH`'s d10 read was **directionally correct**.
⇒ **Do NOT assume a d10 null on a capped-depth knob is wrong; check the specific knob.**
📐 Ply-priced: −25 STS ≈ 0.46 ply bought with 3.32% nodes ≈ 0.025 ply ⇒ **off by ~18×**.
★ **Untested rule that fits n=2:** **node-level** prunes (RFP removes a whole subtree near the root) are
depth-sensitive; **move-level** prunes (LMP skips late quiets) are not. Predicts `HIST_PRUNE_MAX_DEPTH`
behaves like LMP. Would give a rule for which knobs ever need a d12 check.

🏛️ **✅ KEEP `RFP_MAX_DEPTH=6` — and a portability prediction confirmed.** Solves fall **monotonically**
with the cap at d12: **268 (6) → 264 (8) → 259 (11)**. SF's 6→8→11→14 is monotone across versions, which by
the portability heuristic means it **tracks a capability**; `sf-pruning-schedules-comparison.md` guessed
that capability is **eval trust via NNUE + corrhist**. RFP at high remaining depth prunes on a static eval
far from the leaf — and we have neither NNUE nor working corrhist. ⇒ **Our monotone solve loss is evidence
FOR an inference previously flagged "not stated in the source,"** and our value is correctly matched to our
eval quality rather than merely stale.

## Q-cache stored values the search never produced — **SHIPPED on correctness** (2026-07-30, later session)

Commits `daf3adf` (instrumentation, default-off) then `19c1c21` (`QCACHE_SOUND_STORE` default **on**).
Byte-identical throughout: **254 / 35,982,407 / EBF 3.820**.

`qSearch` returns a bare `0` on three paths that are not evaluations — **timeout abort, node-limit abort,
and repetition draw** (the last a property of the PATH, not the position). `get_q_search_eval` cached all
three, tagging them EXACT/LOWER/UPPER by comparison against the window. `quiesceEvalCache` has **no
generation or age field and is never cleared**, so a `0` written during one move's timeout unwind was
served as a real score for the rest of the game.

★ **The probe/store logic is textbook-correct** (EXACT always usable, LOWERBOUND only on a beta cutoff,
UPPERBOUND only on an alpha cutoff). The unsoundness is **entirely upstream, in what qsearch hands it** —
reading the cache code alone would never find it.

🚨 **Why no bench could see it, and why it shipped anyway.** `[qcache_hygiene]` reads **0 at fixed depth**
and **144 timed** (`PRESET=LIGHTNING MAX_DEPTH=30`, 300 positions). The blocked paths are unreachable at
fixed depth ⇒ the fix **cannot regress a bench by construction**, so it went in on correctness rather than
on a measurement. ⚠️ Timed WAC cannot judge it either — fixed-TIME drifts up to 125 solves on an unchanged
config; the 252 vs 250 observed here is noise.

☠️ **The main TT was never affected** — an earlier claim in this session that it shared the hole was wrong.
The unguarded `addToSearchEvalCache` overload sits inside a `/* ... */` block (closed at
`cache_management.h` L905); the live overload refuses `score == 0` unless `ENABLE_TT_STORE_DRAW`, and the
fabricated abort value **is** exactly 0. 🪤 **Therefore `ENABLE_TT_STORE_DRAW=1` removes that protection**
and starts caching aborts as real bounds — now warned about in the knob's header comment.

⚠️ **Realistic value: small.** ~0.5 poisoned stores per timed search ⇒ ~30 bad entries per game in a
**8.4M-entry** (`CACHE_SIZE = 1 << 23`) direct-mapped cache, many overwritten before being read. **It is
very unlikely to explain the lightning/standard game blunders** — those were ~1200 cp swings, the shape of
a systematic assessment error, not a rare stale leaf. The better-fitting hypothesis remains warm state in
the non-position-keyed history/killer/countermove tables. One amplifier argues against fully dismissing it:
the poisoned positions are exactly those being searched when the clock expired, so they are unusually
likely to recur on the next move.
▶️ **The one untested number that could change this verdict:** `draw_stores` read 0 only because WAC has no
repetition history. Games repeat constantly. Measure it in a real game — the counter is already in the build.
▶️ Delta pruning's unsound UPPERBOUND (`return static_eval` for a claim that only earns "true ≤ alpha") is
**dead code by default** — gated `!ENABLE_QDELTA_PERMOVE`, which ships `true`. Nothing to chase.

## `ENABLE_LMR_REMDEPTH` — remaining-depth LMR — **CLOSED, no gateable arm** (2026-07-30)

Commit `f8b3d11`, default-off, byte-identical. `reduced_search_depth` indexes `DEPTH_REDUCTION` with the
ITERATION depth, so one reduction constant hits every node and near the horizon truncates the child into
qsearch. The knob re-derives the base from the node's own remaining depth (`LMR_REMDEPTH_SCALE` = the
aggression dial), never letting the reduction consume the child's last ply.

🚨 **The durable lesson is about measurement: for a depth-keyed mechanism, the BENCH DEPTH is part of the
config.** `DEPTH_REDUCTION[D] = D − 1` for every D ≤ 9, and with root LMR off `rem` never exceeds 9 at
`MAX_DEPTH=10` ⇒ **the d10 bench sits entirely in the table's flat region while real timed play sits past
it.** The counters prove the two regimes are different features: `avg_ply_delta` is **−0.355** at d10
(a blunt 3:1 aggression shift) but **−0.0015** at d12 (balanced — the intended shape).
⚠️ The standing rule "run STS on the EXACT config being gated" was **obeyed and still gave a false verdict**,
because the config was held fixed while the depth was not. ★ Owner's catch.

| depth | SCALE | solves | nodes | vs base | STS |
|---|---|---|---|---|---|
| d10 | 100 | 248 | 40.50M | +12.6% | — |
| d10 | 200/250 | 256 | 36.32M | +0.9% (reads as a WASH) | 1595 (−34) |
| d10 | 300 | 249 | 32.49M | −9.7% | 1501 (−128) |
| d12 | 150 | — | 123.50M | **+15.6%** | — |
| d12 | 200 | 265 | 95.01M | **−11.1%** | **1627 (−110)** |
| d12 | 300 | — | 92.84M | −13.1% | — |

☠️ **No plateau exists** — 150→200 swings nodes 27 points with nothing between, because at the dominant
rem 4-9 the integer division can only yield 1 or 2 plies (which is also why 200 and 250 are byte-identical
at d10). 📐 **Priced in ply-equivalents:** baseline STS 1629@d10 → 1737@d12 ⇒ **~54 STS/ply**, so −110 STS
≈ 2 plies bought with an 11.1% node cut ≈ 0.08 ply — **off by ~25×**. ⚠️ Triage only; gravcap (−29 STS,
+33 Elo) is the standing counterexample.
▶️ **Re-examine every depth-keyed knob swept only at d10** (`LMP_MAX_DEPTH`, `HIST_PRUNE_MAX_DEPTH`, RFP
cap, `DEPTH_REDUCTION`) — part of the search 0-for-13 record may be this artifact.

## `ENABLE_CORR_HIST` re-wire — **CLOSED, the defect fix made it worse** (2026-07-30)

Commit `4115315`, both knobs default-off, byte-identical. Corrhist reached only `rfp_static_eval` (RFP +
the null-move eval gate) where SF applies the correction once at the `staticEval` assignment so every
consumer inherits it. Audit of the rest:
- ☠️ **`improving` is inert by construction** — it compares eval vs eval 2 plies apart, and a **pawn-key**
  correction rarely changes in 2 plies ⇒ it cancels in the difference. (Argued, **not measured**.)
- ✅ **qsearch stand-pat + horizon** were the real gap: bound comparisons, where an offset does not cancel.

`[corrhist_q] seen=8,085,408 flips=91,525 (1.13%)` ⇒ genuinely live, not inert. **And still harmful:**
matched no-qcache batch gives control **1497**, RFP-only **1578**, +qsearch **1529** ⇒ the extension costs
**−49 STS** against RFP-only *with the cache bypassed*, so it is not the cache artifact it first looked
like. ★ **Why SF can and we can't:** SF keys corrhist four ways (pawn + minor + non-pawn×2 + continuation)
with divisor 131072 — a fine, small correction; ours is ONE coarse pawn table, and a **structural**
correction mis-prices **tactical** leaves. Port FORMS, refit CONSTANTS — biting on the **KEYING** this time.

★★ **The incidental find is bigger than the lane: the q-cache MASKS eval work.** Corrhist RFP-only is flat
with the cache on (1630 vs 1629) and **+81 STS with it off** — while using **more** nodes (WAC no-qcache:
control 246 / 38,451,470 vs corrhist 247 / 38,720,267), which **falsifies** the obvious confound that the
time-truncated no-cache regime merely rewards node savings. ⇒ Cached qsearch values override corrected
evals downstream, which would suppress **any** eval-side improvement routed through qsearch.
⚠️ Still unexplained: removing a bound-checked q-cache costs **132 STS** (1629→1497) for only ~7% more
nodes — a large quality swing for a supposedly sound lookup. `DISABLE_QCACHE` is **diagnostic only**.

## `gravcap` — history gravity + capture history + recalibrated statScore — **SHIPPED, +33.0 Elo** (2026-07-30)

Commits `6e26ffd` (gated infrastructure, byte-identical) then `5a8655e` (defaults flipped).
**+506 −392 =305 over 1203 games = 54.74% ⇒ +33.0 Elo, 95% CI [+16.1, +50.1]** (`gate`, LIGHTNING, conc 4,
tag `sprt_gravcap`). First search-lane win since the per-move qsearch futility fix.

```
ENABLE_HISTORY_SATURATION  false -> true      # saturating h += delta - h*|delta|/MAX_HISTORY
ENABLE_HISTORY_MALUS       false -> true      # penalize quiets/captures tried-and-failed before the cutoff
ENABLE_CAPTURE_HIST        false -> true
STATSCORE_OFFSET           512   -> 0         # re-derived from the POST-gravity distribution
STATSCORE_DIVISOR          1024  -> 683
```

★ **Malus is a PRECONDITION, not a feature.** Without it history accumulates only bonuses, saturates and
stops discriminating — which is why every history CONSUMER had measured null or inert: capture history read
"marginal" (+0.7 STS/+1 WAC), `ENABLE_HIST_PRUNE` was literally inert (it prunes on *negative* history,
which a bonus-only table never produces), and malus alone scored +10.9 ±36.6. The whole machinery was built
and wired at every cutoff site, gated off, for weeks — this was a measurement failure, not a missing feature.

⚠️ The five values are **one atomic unit**: keeping the old 512/1024 constants under gravity costs **−90 STS**,
because they grade QUIET moves and gravity changes the scale of every table statScore reads.

**BASELINE CHANGE — old fingerprint RETIRED:**

| | pre-gravcap | **post-gravcap (current)** |
|---|---|---|
| WAC | 249/300 | **254/300** |
| nodes | 38,840,709 | **35,982,407** (−7.4%) |
| EBF | 3.934 | **3.820** |
| STS | 1662/3000 | **1629/3000** |

NPS unchanged (467k → 468k, median-of-3), so the node cut is not a speed artifact; fixed-time depth
+0.10–0.16 ply. The pre-gravcap engine remains reachable and **verified reproducible** via
`ENABLE_HISTORY_SATURATION=0 ENABLE_HISTORY_MALUS=0 ENABLE_CAPTURE_HIST=0 STATSCORE_OFFSET=512 STATSCORE_DIVISOR=1024`.

### ☠️ Measurement post-mortem — every bench missed it or argued against it
| stage | said | truth |
|---|---|---|
| WAC / STS | +2 solves, −29 STS ⇒ "flat" | blind to it |
| cploss tail screen, **1 run per side** | "+58% blunders — **cancel the SPRT**" | **noise** |
| same screen, baseline replicated ×4 | `rate>10%` = 5.3 / 4.9 / 6.7 / 6.5% | cannot resolve <2pp |
| 1203 games | **+33.0 ±17 Elo** | ✅ |

**Only games found it**, and it was nearly discarded twice. Two durable rules came out of this:
**replicate the control in the same batch before believing any delta**, and **`elo1=5` makes SPRT LLR crawl
regardless of true strength** — this run sat at LLR +2.06/2.944 while the point estimate was already +33, so
score the PGNs directly and use `elo1` 20-30 when a large effect is expected.

## King-safety swap Phase A + detector-placement DISCONFIRMED (2026-06-27)
After KPvK shipped, the campaign turned to the residual gap = `pieces`/placement VARIANCE (collapse term-
attribution: passers=0.00, so NOT a passer hole; one under-modeled-king-safety under-read). **Detector-
conditioned PLACEMENT tested cheaply offline (held-out fit, curated 5037-pos midgame corpus, per-piece-type ×
14 detectors, ridge) → DISCONFIRMED: conditioning OVERFITS (−4.9% beyond a per-piece flat scale); the variance
is NNUE-territory.** Only generalizable gain = per-piece-type FLAT placement recal (+14.6% static, but MSE≠play
→ play-gate; Phase C). Tooling: `diagnostics/detector_placement_proof.py` / `gen_midgame_corpus.py` /
`fit_conditioned_placement.py`. **Go-forward (user, the pre-NNUE HCE beef-up): REPLACE flat latent_threat with
the high-DOF attack-unit `king_safety_score`, data-tune it.** **Phase A SHIPPED gated (`cff38eb`, pushed):**
`ENABLE_KS_REPLACE_LT` (default false → byte-id 252/70,150,573) routes king danger through king_safety_score
instead of latent_threat (no double-count). **Neutral platform @`KING_SAFETY_MAG=600` (default knobs): STS 1548
(−20) / WAC 252 / +0.12 ply at equal time** — the untuned rich term matches the evolved flat one (the floor).
**Phase B (next): data-tune the KS shape knobs via PACE move-match + SPRT** (Texel static-fit is diagnosis/init
only — it degrades play; control-constrained static-gap safely inits the shape). DOUBLE-WIN thesis: cheaper term
→ speed + tuned positional; downstream revives eval-speed-dependent search. Plan/log:
`~/.claude/plans/handoff-lossless-speed-campaign-tranquil-rose.md`, `dev_notes/archive/collapse/collapse-campaign.md`.
**Phase B RESULT (2026-06-28): tuned `div6` (KS_DIVISOR=6) OVER-FIT — tuned on a 4-theme king-SUBSET (+73), but
−198 on the FULL 15-theme move-match (STS −99) = discard. Untuned `swap@600` is the real candidate but MARGINAL
(+40 full move-match, −20 STS ≈ neutral), never play-tested. The +22.7-Elo overnight tournament was on div6 and
was small-sample noise (batch2 post-power-outage −16, pooled +6.7 flat; cross-outage TIMED-tournament confound;
.so verified intact WAC 252/STS 1568 exact). LESSON: never tune eval knobs on a narrow theme subset (over-fits);
tune the FULL suite with controls, gate on full move-match. NEXT: re-tune from swap@600 with control sets, else
the COMPLEMENT (latent_threat + only KS safe-checks = clean +13 STS) or park.**

## Phase-2 collapse fix #1 (2026-06-27) — rook-pawn KPvK draw SHIPPED (chesscom-2200 conversion loss)
First Phase-2 worst-case hole, mined from `selfplay/external/chesscom_2200_white.pgn` (NN-Engine=White vs a
chess.com 2200 bot: won a pawn move 29, drew). **EVAL hole (not horizon): a drawn lone rook-pawn KPvK read
~+4870** (`piece_value_boost`/mate-drive on a 1-pawn lead, no draw detection) — d6→d18 all +4.4..+5.0, so
search can't fix it. Caused the half-point loss: at move 56 the engine, seeing the resulting KPvK as +4.7,
**traded rooks (Rxf5) INTO the dead draw**. SF confirms all critical positions = 0.00 (it keeps the rook).
**Fix:** new lone-rook-pawn KPvK case in `is_practically_drawn` (returns 0), gated `ENABLE_RP_KPK_DRAW`
(search_engine.h), mirroring the existing KBP/KN rook-pawn blocks; rule = `defender_dist <= min(pawn_dist,
attacker_dist)` to the promotion corner. **Validated against a full KPvK retrograde oracle (`diagnostics/
_kpk_oracle.py`, 83,238 states): 0 false-draws (never flags a won position drawn).** Position-fix: KPvK
+4870→0, move-56 Rxf5→f8h8 (keeps rooks), benoni-29 still a4b5. **No-regression: WAC 252/70,150,573 (byte-id)
+ STS 1568 (identical)** — touches only rook-pawn KPvK, never in the suites. **SHIPPED default-on** (gate:
self-play-invisible → tournament uninformative; ship on position-fix + no-regression per [[external-play-gaps]]).
Baseline unchanged WAC 252/70,150,573/STS 1568. Uncommitted (default-on in tree + `_kpk_oracle.py`/
`_chesscom_gap_fens.py` tooling). [[endgame-draw-detection]] (the is_practically_drawn family this extends).

## `is_light` v2 (2026-06-27) — stand-pat lever DEAD; FUTILITY-light = clean win (testing)
Goal: a cheaper STANDING eval to free per-node budget. **Stand-pat is the WRONG target — it's the LEAF eval
for quiet positions** (qsearch returns it; it backs up to pick moves), so cheapening `QSTANDPAT_EVAL_MODE`
craters positional play: mode1 (material+PST) STS@time **1266** (−235, +0.64 WAC ply), mode2 (new
surrogate-light) STS@time **1243** (−258). Stand-pat must stay FULL. improving + null-move ALREADY use
cheap_eval (improving SPRT-null → speed was never its problem). **FUTILITY (`FUTILITY_EVAL_MODE`, default
0=full; a fail-high prune that only `return early_score` = semi-load-bearing) is at least SAFE (no crater)
but its effect is bench-AMBIGUOUS: `FUTILITY_EVAL_MODE=1` standalone = WAC 253(+10)/STS@time 1511(+10), yet
in the `evalmode_sweep` (OMP=1) = STS@time 1367 (−107) — a SIGN FLIP (timed benches are wall-clock/thread
noisy). **KEY: BOTH proxies fail for SMALL effects (fixed STS mispredicts; timed-depth wall-clock-noisy) →
only a TOURNAMENT resolves a small change.** ⇒ the is_light track yields little: stand-pat DEAD, safe sites
already-cheap or too-small-to-confirm. **Built gated/byte-id 252/70,150,573 UNCOMMITTED:** `KS_LIGHT_MAG` +
light-only cheap queen/knight mobility + light king-safety surrogate (superseded). Higher-ROI next:
collapse-mining Phase 2 (+38.7) or king-safety graduation. [[lighteval-standpat-is-leaf]].

## COLLAPSE-ELIMINATION campaign (2026-06-26/27) — bundle SHIPPED, +38.7 Elo; "STS mispredicts PLAY"
Worst-case-Elo hole-plugging from real chess.com tal-BOT losses (self-play-invisible). Re-validated the
parked fixes on the post-combo1 baseline (252/67,931,145/STS 1503) and shipped a 6-knob bundle as default:
**VERIFY_MARGIN 6000→16000** (Gap-T, fixes the benoni-29 winning-capture: now plays a4b5) +
**ENABLE_ROOK_DBLCOUNT_FIX + ENABLE_ROOK_DBLCOUNT_SYM_UP** + **ENABLE_QPREC_PHASE_GATE** +
**PASSER_ENEMY_CREDIT_PCT=0 + ENABLE_PASSER_BLOCKADE_QUALITY** (Gap-P, fixes the french a-pawn passer-danger
under-read: F33 +0.93→−0.32). **Tournament bundle vs shipped-Gap-T baseline = +38.7 ±27 Elo (875 games,
SIGNIFICANT).** NEW BASELINE **WAC 252 / 70,150,573 / STS 1568 (52.3%)**; speed maintained (~162s / 432k
nps); old byte-id (252/67,931,145) recovers with the 6 knobs reset to old defaults.
- **▶️ KEY METHODOLOGY FINDING — fixed-depth STS MISPREDICTS PLAY for eval/search changes.** On STS the
  bundle looked DESTRUCTIVE (gapt+rookdblsym −77..−139, "non-additive"); in TIMED games it is +38.7. The
  "never bundle / non-additivity" scare was a FIXED-DEPTH SEARCH-HOLE ARTIFACT. Nearly parked Gap-P (the top
  contributor) on its −106 STS. ⇒ **gate collapse/eval/search changes on the TIMED TOURNAMENT (or
  depth-at-equal-time), NOT fixed-depth STS.** ([[fixed-depth-bench-ceiling]] far more severe than assumed.)
  Running log: `dev_notes/archive/collapse/collapse-campaign.md`.

## SEARCH/EBF campaign (2026-06-21) — SEE_EXTEND_MARGIN=300 SHIPPED, +43.9 Elo
Single-thread search-efficiency campaign (proxies predict strength → tuning converges). Baseline going in:
WAC 261 / 134,429,469 / STS 52.2%.
- **SHIPPED & committed (`5c194ae`): controlled check extensions, `SEE_EXTEND_MARGIN` default DISABLED→300.**
  The check-extension extended ALL checks (huge node adder); SEE-filtering extends only checks sac'ing ≤300.
  Pooled SPRT (2 runs, n=907, LIGHTNING/UHO) = **+43.9 Elo [+22.8,+65.3]**. Fixed-depth dip (−3 WAC / −4.7%
  STS) is the expected pruning artifact; depth-at-equal-time converts it to Elo. **NEW GOLD: WAC 258/300,
  97,507,126 nodes (−27.5%), EBF 4.20→3.83, STS 1426/3000 (47.5%)**; env-off `SEE_EXTEND_MARGIN=1000000`
  recovers old gold byte-exact. (Frontier: SEE=0 −31.5%/−9WAC; 300 is the sweet spot. Stacks on it — VERIFY,
  CHECK_EXT caps — all worse.)
- **KILLED by the measure-first gate (no code shipped): lazy/"light" eval** (skip expensive eval terms at
  qsearch stand-pat/futility). Eval-cache miss 79.4% = addressable, BUT the light-eval gap is ~85%
  `capture_gains` (median ~1.5 pawns) → the costliest tail term can't be skipped safely → low skip-rate.
- **SHELVED (gated default-off, byte-id): SEE cache + qsearch SEE re-sort.** Phase-A instrumentation measured
  199M see()/6.24-per-qnode and qsearch ALREADY well-ordered (qfmc 77.2%, qcut 0.31). `ENABLE_SEE_CACHE`
  (per-position [side][square], gen-validated) byte-identical but only 8.7% hit (see calls mostly distinct).
  `ENABLE_QSEE_RESORT` (noisy list by SEE-desc) −7 WAC fixed-depth / timed-depth NEUTRAL.
- **PARKED candidate: improving-cheap.** Revived the shelved improving heuristic with a standalone
  `cheap_eval()` (material+PST, sign-only trend) — net-+ on WAC timed-depth (+3 solves/+0.106 ply, beats
  full-eval improving). Knobs `IMPROVING_CHEAP`/`IMPROVING_REDUCTION`/`IMPROVING_DELTA_MARGIN` exposed
  (byte-id). Default-off, needs SPRT (deeper≠stronger caution).
- **BACKLOG: incremental-SEE rewrite (~3% search, byte-id).** `see_impl` recomputes the full attacker set each
  exchange iter; knight/king/pawn attackers never change, only sliding x-rays. Precompute non-sliders once /
  incremental x-ray → ~1.5–2.5×. Do the rewrite NOT the cache (cache+rewrite ≈ rewrite alone). Profiler re-run
  (post bishop/rook surrogates): PAWNS hottest eval term 20–28%; ATTACK_LAYER already cheap (cached).
- **▶️ NEXT:** PACE joint-tune (improving knobs + expose hardcoded formulas: `depth²` history bonus,
  `DEPTH_REDUCTION` table, decay) on reliable proxies → overnight SPRT. Memory [[search-ebf-campaign]],
  [[improving-heuristic-shelved]]; dev log `dev_notes/archive/search/search-ebf-campaign.md` (§Session 2026-06-21).

## Eval-tuning system (2026-06-16) — tooling, not a shipped gain
Built the `/eval-tune` Claude skill + its instruments to tune eval by **move-match** (the proxy that tracks Elo) with a rare SPRT gate. Committed: `1113c9c` (`SCALE_*` per-term knobs, `tune_corpus.py`, `tune_fit.py`), `36cc20c` (`diagnostics/movematch.py` + dispatcher `movematch`/`movematch_diff`), skill at `.claude/skills/eval-tune/SKILL.md`. **Findings:** eval-match (matching SF static) does NOT predict strength — every fitted candidate degraded STS, and `SCALE_LATENT_THREAT=144` regressed King-Activity move-match 426→376 (caught cheaply by the proxy); scalar term-scaling is too coarse (bulk of the eval scatter is in PST). **NEXT = finer PST/term-internal knobs** to give the loop headroom. Memory [[agentic-eval-tuning-system]].

## Post-speed-track strength arc (2026-06-05 → 06-11) — narrative; details in HANDOFF.md + memory

The table below is the **speed track** (done: ~16.7s → ~9.2s, EBF ≈ 3.4, pruning-bound). Everything after is the **strength track**:
- **SHIPPED (committed):** color-symmetry fix (mirror residual 0.000); endgame draw-detection (`is_practically_drawn`: R+N-vs-R/KRKN/KRKB); continuation-aware LMR `ENABLE_CONT_HIST`@`THRESH=2000` (−6.2% nodes); reduce-more history-LMR (`HISTORY_LMR_MORE_CAP=1`). Harness: concurrency 6.5×, timed mode, UHO book, paired/parallel annotate.
- **REVERTED:** `ENABLE_ENDGAME_SCALE` (scale-on STS bench = −3.3 STS suite regression; the FEN spot-checks under-sampled it).
- **SHELVED (gated default-off, dormant knobs, all byte-identical):** the 3 ordering features (2-ply CH / capture-hist / check-order); the gravity/malus family (decomposed into `ENABLE_HISTORY_SATURATION` + `ENABLE_HISTORY_MALUS` + `MALUS_DIV`/`MAX_HISTORY`/`CONT2_GRAVITY_DIV`/`ENABLE_HISTORY_DECAY`) — isolation matrix proved both halves hurt independently; the **improving heuristic** (`ENABLE_IMPROVING`/`IMPROVING_EVAL_WINDOW`) — lightning showed −0.18 ply (eval cost > node savings). Conclusion: **move-ordering/reduction lane is closed** (pruning-bound + eval-bound).
- **TOOLING:** found d10 **STS had a ±30 noise floor from flaky opening-book-hit detection** → bench with `USE_OPENING_BOOK=0` (deterministic). New no-book baseline: **WAC 262 / 267,284,369 nodes / STS 1487**.
- **NEXT = EVAL** (the double bottleneck: imprecise + slow). First step: per-term profiling across game phases (this file's BASELINE_PERF.md sibling is the perf anchor).

## Eval-speed track (2026-06-11 → 06-15) — SHIPPED

Per-term `__rdtsc` eval profiler built (`PROFILE_EVAL=1`); hottest terms made lazy/cheaper, each gated (byte-identity- or self-play-gated) then default-on:
- **cheap-bishop** (`ENABLE_CHEAP_BISHOP_COMPLEX`, `dd8486e`): popcount surrogate for the colour-complex flood-fill (~33% of midgame eval). ~25% cheaper midgame, STS +33.
- **rook mobility surrogate** (`ENABLE_CHEAP_ROOK_MOBILITY`, `535513f`): popcount surrogate for the per-rook mobility sub-block (drops the 5-way lower-value-attacker test + nested 2nd-order scan). +7.8% nps, WAC +2, STS +18; profiler ROOKS 34%→12% endgame.
- **attack-layer caches** (`ENABLE_ATTACK_LAYER_CACHE` + `_MIDGAME`, `535513f`): lossless content-keyed caches of `setAttackingLayer`'s king-danger layer (endgame = pure fn of the two king squares; midgame = two independent white/black half-caches keyed over the king 2-ring `king_ring2`). EG ≈ free on WAC (pays in endgame play); MG +0.8% nps.
- **Bundle total: +8.6% nps / −3.8% wall @d10; self-play +11.2 ±20.7 Elo (1487 games). New baseline WAC 262 / 260,960,881 / STS 52.3%.**
- **REJECTED (gated default-off):** queen mobility surrogate (STS −66 — the don't-count-enemy-defended-squares filter is load-bearing for the queen) and knight mobility surrogate (WAC −3 / +11% node bloat — term already cheap, eval change only disrupts pruning). **Lesson: the cheap-mobility trick does NOT generalize past the rook** — it wins only when the dropped detail isn't load-bearing for that piece AND the term is expensive enough to beat the search disruption.
- **NEXT = EBF sprint** (LMP + SEE-pruning, both ABSENT in the main search; cutoff move-index histogram diagnostic first; re-test improving now eval is cheaper). See STRENGTH_BACKLOG.

## EBF sprint (2026-06-15/16) — LMP + lazy-hybrid quiet re-sort — **SHIPPED default-on, +59.2 Elo**

EBF ~4.65 @d10 (vs ~2 optimal); the shipped cheaper eval makes eval-cost-gated pruning affordable. Cutoff move-index histogram (`g_cutoff_histogram`, `be5a1b1`): **96% of cutoffs at move 0/1 ⇒ pruning-bound, not ordering-bound** (ordering only reaches the √B≈6 minimal-tree floor; the gap to ~2 is pruning the all-node width, which the histogram — counting only cut-nodes — never sees).
- **LMP** (`ENABLE_LMP`/`LMP_BASE`/`LMP_MAX_DEPTH`/`LMP_SCALE`, gated-off, `8eaf80e`): late-move pruning in `get_score_for_{min,max}imizer` reusing the `do_lmr` eligibility (never prunes captures/checks/promos/killers/in-check). Alone @B3/MAXD3: −47% nodes / WAC **255 (−7)** / STS 51.5% — powerful but over-prunes at fixed depth (the lost solves are history-invisible positional quiets).
- **Gravity/malus × LMP — DROPPED.** Re-tested WITH the LMP consumer it was supposedly waiting for; still net-negative on STS at every `MALUS_DIV` (d2 46.7 / d3 49.5 / d4 47.2 vs 51.5 control; WAC noise; B2 push-harder 255 < control 260). **Root cause (falsifies the prior "no consumer" theory): malus pollutes the global `[side][from][to]` history table → demotes good non-cutting quiets everywhere → shallow/eval-bound search can't absorb it.**
- **Lazy-hybrid cached-quiet re-sort** (`ENABLE_LAZY_RESORT` + `PROMOTE_TOP_K`/`RESORT_AFTER_REUSES`/`LAZY_RESORT_MIN_CUTOFF_IDX`, gated-off, byte-identical 262/260,960,881): on a move-gen cache hit, re-rank the stale quiet tail by LIVE `score_quiet` (standalone helper in `move_gen.h`), pinning captures+killers/counter; data in `MoveEntry.last_cutoff_index`/`reuse_count`, cutoff index recorded in `updateMoveCacheForBetaCutoff`. **AGGRESSIVE (full resort, K=4, idx>1): WAC 261 at ~0 nps cost BUT STS 47.0% — the full re-sort over-concentrates survival on history = malus's failure mode.** **🔒 GENTLE (no full resort, K=2, idx>2): WAC 261 / STS 52.2% (held) / 134.4M nodes (−48.5% vs baseline) — baseline strength on BOTH benches at half the nodes.** B2-push (256) & K=3 (251) worse ⇒ B3/K=2/idx>2 is the operating point; the periodic full re-sort is the harmful part (shelved, knob retained via high `RESORT_AFTER_REUSES`).
- **Timed-depth confirmation** (new `wac_timed_depth`/`sts_timed_depth` dispatcher subcommands; lightning, uncapped depth, mean depth excl mate-found): at EQUAL TIME the gentle config is **+0.53 ply (WAC) / +0.57 ply (STS) deeper AND +3 WAC / +2.3% STS stronger** — the fixed-depth −1 inverts to a gain (the d10-ceiling nuance). Fixed a latent `tactical_test.py` bug en route (eval/nodes CSV columns were blank — Python-print stdout buffer not flushed before the fd-capture read; mate sentinel = 9999995).
- **SHIPPED default-on (2026-06-16):** overnight tournament base vs the gentle config = **+59.2 ±19.2 Elo** (1729 games, LIGHTNING, SF18-adjudicated); `summary.py` confirmed the mechanism in-play = **+0.50 ply at equal time** (11.62 vs 11.12, −12.7% nodes). Defaults flipped in `search_engine.h` (`ENABLE_LMP=true` B3/MAXD3, `ENABLE_LAZY_RESORT=true`, `PROMOTE_TOP_K=2`, `LAZY_RESORT_MIN_CUTOFF_IDX=2`, `RESORT_AFTER_REUSES=1000000`). **NEW DEFAULT BASELINE: WAC 261 / 134,429,469 / STS 52.2% / EBF 4.20**; env-off (`ENABLE_LMP=0 ENABLE_LAZY_RESORT=0`) recovers 262 / 260,960,881 byte-exact.
- **ANALYTICS (`paired_analysis.py` + new `selfplay/loss_patterns.py`):** fast better at every imbalance bucket, wins from behind (53.5% disfavored) → not opening luck; losses are NOT bad starts (87% equalish) but **~70% collapse-from-okayish + ~25% squandered-winning in long games** (median 89 plies) = the eval/horizon weakness, shared with base. ⇒ **eval/horizon precision is the #1 remaining lever.**
- **Passer-exemption (`ENABLE_PASSER_PRUNE_EXEMPT`, gated default-off): FAILED its gate** — ADV=5 rank-proxy over-fires (825k fires, +12% nodes, STS −3.8%); needs the true-passed-pawn-mask refinement.
- **COLLAPSE DIAGNOSTIC DONE (2026-06-16; `flip_extract.py` + `fen_vs_sf.py`):** of 573 losses, 401 flips, **90% MIDGAME = eval OVER-OPTIMISM** (we over-read vs SF and the error GROWS with depth — deeper search steers into positions the biased eval over-rewards → fantasy advantage → collapse); passer/endgame ~10% = horizon. **⇒ EVAL PRECISION is THE ceiling, not search.**
- **▶️ NEXT:** (B) passer TRUE-passed-mask exemption (concrete-ready; the ADV=5 rank-proxy over-fired) → (C) **FEN-based eval-tuning system** (Texel inner loop = SF-distill corpus + control set; SPRT outer gate = no-regression Elo; "FEN-tuning for speed, SPRT for truth"; user's agentic-orchestrator vision, likely a Claude skill) → then SEE-pruning / futility / decay-knob unification / SPSA. Memory: [[collapse-eval-overoptimism]], [[lazy-hybrid-lmp-ordering-safety]], [[fixed-depth-bench-ceiling]].

| Item | What | Result | Verdict |
| --- | --- | --- | --- |
| Bug 1 | TT/eval deque dedup (correctness-neutral) | no effect on this position (no eviction at this size) | kept |
| Bug 2 | move-cache miss store | **node drop** (better ordering on collision cutoffs) | kept |
| 1 | score memoization in move sort | byte-identical; timing within noise | kept (clean) |
| 2 | best-move-first via `moveGenCache` (Option A) | zero effect — slot clobbered by subtree at completion | **reverted** |
| 3a | TT → direct-mapped array (vector, depth-preferred) | **−11% time, −8% nodes** vs baseline (with Bug2+Item1), eval −56→−54, move 29, bounded 512 MB | **kept** |
| 3b | TT hash move (`storeTTBestMove` + read-side promote) | **+40% nodes**, corrupted deep eval | **FAILED, reverted** |
| E1 | PEXT sliding-attack tables (`unordered_map`→`SlidingRow` flat array via `_pext_u64`) | **byte-identical** to 3a (eval −54, 2,890,864 nodes, move 29, all cache stats + PV/score tables); **~15 s → ~11.16 s (−26%)**, eval throughput ~190k/s → ~259k/s (+36%) | **kept** |
| E2a | `pawn_rank_bonuses` `unordered_map<uint8_t,int>` → zero-init `std::array<int,64>` + 2 consumers' params by `const&` (kills 1 alloc + 2 map copies/eval) | **byte-identical** to E1; **~11.16 s → ~9.97 s (−11%)**, eval throughput ~259k/s → ~290k/s (+12%) | **kept** |
| E2b | the two `std::vector<CaptureInfo>` in `approximate_capture_gains`(+`_gains1`) → fixed `CaptureStack` (32-cap stack) via `CaptureStack&` helper params; kills 2 vector allocs/eval | **byte-identical** (confirmed by a forced-depth-11 run: same 2,890,864 nodes + every cache stat identical + d10/d11 tables identical to E2a). Same workload, **9.97 → 9.22 s**, eval throughput **290k → 313k/s (+~8%)** | **kept** |

**Current good state = E2b:** byte-identical search to 3a. Forced-depth-11 measurement: eval −54, 2,890,864 positions, **9.22 s**, 313k evals/s, move 29. (In normal time-bounded mode the freed time lets it reach depth 12 — see note.)

**⚠️ Measurement method (validated on E2b):** the engine sits on a **depth-step boundary** — a small per-node speedup flips whether the next ply runs, so time-bounded `Time Taken`/`Positions Analyzed` totals swing by a whole ply and are NOT comparable across builds. The clean method (used for E2b): **force a fixed search depth** so both builds run the identical tree, then compare `Time Taken` / `Average Static Analysis Speed` on equal node counts. Correctness gate unchanged (per-depth PV + score tables + cache stats must match). NB: the full time-bounded run's `Average Static Analysis Speed` is *diluted* by the extra deep ply — don't use it as the speedup figure; use the fixed-depth run.

## CORRECTNESS — SearchData grouped-scores refactor (2026-06-04, byte-identical + crash-killing)
Self-play found a warm-cache corruption crash family (`bad_array_new_length` / `"pseudo-legal"` throw). Root:
`SearchData`'s parallel arrays desynced — `top_level` pushed unconditionally by `alpha_beta`, the second-level
arrays conditionally by `minimizer` (skipped on draw/time-up early-exits), worsened by the PVS pop. Fix =
group the three drifting fields into `RootScore{top_score, second_moves, second_scores}` so `SearchData` is
`{vector<Move> moves_list; vector<RootScore> scores}`; `alpha_beta` is the sole writer (one push per searched
move, PVS pop deleted); `minimizer` writes one `out_entry`. Desync is structurally impossible. **Diagnostics
first proved aspiration was a non-cause** (`[INV]` 12/12 with DELTA=500, still 10/12 with DELTA=0; signature
always `34 34 33 33`). **Validated:** WAC `MAX_DEPTH=10` nodes byte-identical to the digit (254,973,405) +
259/300 + same 41 fails; speed neutral (two runs 574s/667s straddle old 609 = jitter, not regression — the
changed ops are root-only, the deep `dummy_entry` is now *fewer* allocs); replay loop 0 `[INV]`/`[BADMOVE]`/
aborts (was 12/12). `search_engine.{h,cpp}` only. Full writeup: `CRASH_INVESTIGATION_PLAYBOOK.md`.

## SPEED micro-opt sequence (2026-06-04) — on the clean grouped-scores base
Measured one-at-a-time, main.py forced-depth best-of-3 + WAC node-identity gate (254,973,405).
| Item | What | Result | Verdict |
| --- | --- | --- | --- |
| S1 | `-fno-semantic-interposition` (setupAI.py; .so internal calls skip the PLT) | byte-identical (nodes+cache stats); **~2%** (best 14.06→13.70s) | **kept, commit `5acfb7f`** |
| S2 | strip `-fwrapv` (add `-fno-wrapv`) | byte-identical, flat-to-slightly-worse | **reverted** (no gain + latent UB risk) |
| S3 | drop dead `use_tt_entry1` + TTEntry `alpha`/`beta` fields | analysis only: TT is **DRAM-bound** (512 MB ≫ L3, zobrist-random) so entry size barely matters, AND 24 B straddles 64 B cache lines → likely *neutral-to-worse* | **skipped** |
| S4 | move-list scratch buffers (kill per-node malloc in `generateLegalMovesReordered`) | ~440k malloc/free over a 5M-node search ≈ **~0.3%** | **skipped** |
| S5 | null-move progressive reduction `NULLMOVE_PROGRESSIVE` (env, default-off) | **depth-dependent**: −18% nodes @ genuine d12, **+4.7% @ d10** (check-extension inflation makes `depth_limit>=12` fire on shallow forcing lines). Refined to gate on `depth_limit - g_check_extensions ≥ 12/14`. | **parked** — overnight A/B → `NULLMOVE_OVERNIGHT.md` |

## STRATEGIC — depth is EBF-bound, not nps-bound (2026-06-04, the pivot)
STANDARD self-play (5 games): **~d13 @ 21s/move**, ~10.2M nodes/move → **effective branching factor ≈ 3.4**
(`10M^(1/13)`). 2010–2018 traditional engines hit ~d18–20 at EBF ~2.2–2.5. Depth ∝ log(nodes)/log(EBF), so
**EBF dominates; raw nps is logarithmic** (10% PGO ≈ +0.07 ply; EBF 3.4→2.5 ≈ +3.5 plies at the *same* node
budget). ⟹ the lever for ~3000 at the current system level is **search efficiency (move ordering + pruning)
+ eval** (coupled: eval → PV stability → first-move cutoffs → lower EBF), NOT speed micro-opts. **PGO deferred
to the finisher** (profiles final hot path; cheap to redo). NNUE/SMP = deliberate "easy multipliers", LAST.

Standard-game depth histogram (323 searched moves): mode d12–13, tail to d16–17, rare d20–21; opening ~d12.4,
midgame ~d14.1. **DIAGNOSTIC DONE → PRUNING-BOUND.** Behavior-neutral `g_fh_total`/`g_fh_first` cutoff
counters at the 3 main-search cutoff sites + `[search]` stderr line; byte-identical (WAC d10 still
254,973,405). **Measured `first_move_cutoff = 91.9%`** (10,782,520/11,729,997) — squarely in strong-engine
range (90–95%) → **move ordering is already good; the EBF gap is PRUNING-bound, not ordering-bound.** ⟹ do
NOT chase move ordering; the depth lever is **more-aggressive pruning (LMR/null-move/futility) + smarter
verification** (the engine prunes conservatively for tactical safety — `VERIFY_MARGIN` exists for that; the
play is "prune harder + verify smarter" without losing deep tactics, validated on STS + self-play). The
queued null-move depth-adaptive overnight is step 1.

## 3b failure — root cause analysis
`storeTTBestMove` created "move-only" TT entries at **near-horizon nodes** (whose score write is gated off by `if (cur_depth < depth_limit - 1)` in `get_score_*`). Those entries — the *bulk of the tree* — never upgraded to real entries, so they **flooded/thrashed the direct-mapped TT** (evicting deep score entries) and **promoted noisy depth-1 moves** to the front → ordering worsened → +40% nodes → time-budget overrun → corrupted deep eval.

**Process lessons (to not repeat):**
1. Reason about **volume/frequency across the whole tree**, not just per-call correctness. (A 2-min "how often does this branch fire?" estimate would have flagged the flooding; the gating `if` was in code I'd read.)
2. **Default to the minimal mechanism** (attach-only, not a new entry type) — especially for a marginal/uncertain benefit (the engine already has cut-node hash moves via `moveGenCache`).
3. For an **ordering change the gate is "node count must not increase"** — a rise is an abort signal.
4. **Re-challenge the plan at implementation time** — a detailed plan is a hypothesis, not a license to stop thinking.

## E1 — what worked (PEXT sliding attacks)
Replaced `std::vector<std::unordered_map<uint64_t,uint64_t>>` for `BB_DIAG/FILE/RANK_ATTACKS` with `std::vector<SlidingRow>`, where `SlidingRow{uint64_t mask; std::vector<uint64_t> data; operator[](occ)=data[_pext_u64(occ,mask)]}`. The `operator[]` does the pext internally, so all ~75 two-index call sites (`[sq][mask&occ]` and `[sq][0]`) stayed **unchanged** — only the type, the builder (`attack_table`), and the externs in **both** `cpp_bitboard.h` *and* `move_gen.h` changed (move_gen.h independently re-declares them — easy to miss). Correctness proven by a `#ifdef PEXT_SELFCHECK` block asserting `BB_X_ATTACKS[sq][subset]==sliding_attacks(...)` for all sq×subset, then confirmed byte-identical `main.py` output. The hash + pointer-chase + cache-miss per attack query was the dominant eval cost; removing it bought the eval-throughput jump.

## Next
**Re-assess Item 4** (q-search O(1) quiet-check) — E1 made `is_check` cheaper, so re-judge whether it's still worth it. Then E3 (incremental eval state), then the strength track. **Use the fixed-depth measurement method** (see note above) from here on. Same per-item correctness gate.

Process notes:
- E2a's ~11% beat the "modest" guess — `unordered_map` ctor+copy+hash is genuinely costly at 2.9M evals/search. Per-eval heap traffic is worth hunting.
- E2b measurement lesson: once the engine straddles a depth-step boundary, time-bounded totals are useless for diffing (a faster build searches an extra ply → looks 2× slower). Force a fixed depth for clean equal-workload timing. Also: don't read the speedup off a full run's `Average Static Analysis Speed` — the extra deep ply dilutes it (showed 3.7% vs the true ~8% on equal work).

---

## STRENGTH TRACK (behavioral — tactical harness, NOT byte-identity)

| Item | What | Result | Verdict |
| --- | --- | --- | --- |
| 7 | q-cache bound flag (`QTTEntry` + window-gated probe/store) | WAC@d10 238→**240** (+7/−5 churn) | **kept** (correct soundness fix; churn = order-sensitivity tell) |
| eval-vs-search | `ChessAI.ev()` static wrapper + `eval_at_resolution.py` (frozen SF resolution set) | static eval AGREES with Stockfish wherever comparison is meaningful (WAC.204≈equal, .018 White+10); misevals are forcing/mating-sacrifice lines | **EVAL EXONERATED → search is the bug** |
| ablation | `Config::ENABLE_*` env toggles at all 9 live pruning sites + `ablation_sweep.py` (subprocess/combo, position×combo matrix) | see below | **LMR is the culprit** |
| LMR exemptions | `PROTECT_KILLERS`, `PROTECT_PV` env toggles on `do_lmr` | deep12: KM **+0** (dead — already ordering-boosted); PV **+7 but 4.3×** (full-window nodes ≈ half the tree); the PV move is already protected via the live PV ordering bonus | **both DROPPED as gameplay levers** |
| **VERIFY_MARGIN** (margin-gated verification re-search) + **VERIFY_RESEARCH_REDUCTION** (graduated re-search depth) | re-search a *reduced* move that fails low within `VERIFY_MARGIN` of alpha, at `depth_limit − VERIFY_RESEARCH_REDUCTION` | **WAC @d10: 240 → 257 (r1: VM=6000, RR=1) = +17 (+22/−5) at 1.76×**; r2 (RR=2) 249 (+9, +15/−6) at 1.40×; r0 (full re-search) recovers most on deep12 but at 2.9×. The recovery needs ~full-depth verification (RR>2 collapses it; wider margin is non-monotonic = order-sensitivity noise). | **SHIPPED as default** (r2: VM=6000, RR=2 — the real-play-better config; r1 won bigger at d10 but its 1.76× cost plies in time-limited play) |
| **REPETITION_THRESHOLD 3→2** (in-search 2-fold repetition draw) | score the *first* repetition on the search path as a draw, not the true threefold | fixes won-games-walking-into-perpetual-draws: engine valued h8=Q at +14.5 when ...Rb1+ is a forced-draw perpetual (eval flat d10–22 = a *detection* gap, not depth). WAC@d10 255 vs 249 control (+6, no regression) | **SHIPPED (default 2)** |
| **timeout best-move fix** (`get_engine_move`) | adopt an iteration's move/score only if `alpha_beta` returned without `time_up` | the actual cause of a *lost game*: d12 correctly found Rg8 but d13 timed out mid-`reorder_legal_moves` and the abort fell back to `moves_list[0]` (stale list head = h8=Q), overwriting the last completed best. Position-general (any iteration that changes its best move, then the next times out before re-sorting) | **SHIPPED** |
| **CHECK_EXTENSION** (per-path-capped check extension) | a move that gives check searches its child +1 ply (bump local `depth_limit`); file-scope counter + RAII guard cap it per root-to-leaf path; gated so default-off is byte-identical | cap-sweep plateaus ~3–4. Equal-clock real play: **+9 @d10, +20 @LIGHTNING, +7 @BLITZ — and FREE on the clock** (mates found early hit the iterative-deepening score cutoff → *less* total time, confirming the cutoff-pays-for-itself effect). All 13 d10 gains are depth-gated forcing wins (cross-checked: each solves at d16). Fixes the perpetual *reliably* (no d12 coin-flip). | **SHIPPED (default cap 3)** |
| SEE-gated extension (`SEE_EXTEND_MARGIN`) | extend a check only if its checker is SEE-sound (opponent can't win it by > margin) — skip spite checks | **net LOSS**: @d10 256/255 (−8/−9) at margin 0/1000 for −30% time (782→550s); @LIGHTNING 226/223 (−5/−8) with **no** time gain (equal clock). **Cut a sac-mate** (WAC.266 PASS→fail — SEE can't tell a mating sacrifice from spite). The saved time is on *already-solved* positions, not reclaimable on a per-position budget; the extension is already free-on-clock in real play. | **PARKED** (revisit under self-play — cross-position clock-banking is the only real upside, unmeasurable on WAC). Smart king-pressure version can't cheaply reuse `get_latent_threat_score` (needs the full eval's `attack_bitmasks[]`). Knob kept, default disabled. |
| **STS positional harness + baseline** (`diagnostics/sts_test.py`) | scores positional move-CHOICE via the EPD `c9` (UCI) + `c8` (parallel points) ops → `{uci:score}`; reuses `tactical_test.run_one`; total %/max + per-theme + CSV. Deterministic `sts300_d10` reference (300-pos stratified sampler `awk 'NR%5==1'`, 20/theme, fixed depth = reproducible) | **baseline = 1387/2970 (46.7%)** [36% perfect / 40% zero / 24% partial], a faithful proxy of the full-1500 LIGHTNING run (47.4%). Per-theme = the expected fingerprint: **weak abstract/long-horizon** — AKPC 28%, a/b/c-pawn-advance 30%, King-Activity 38%, Open-Files 40%, Pawn-Play-Center 42%, Undermine 43%; **strong concrete/material** — Bishop-vs-Knight 64%, Recapturing 60%, Simplification 58%, 7th-Rank 53%. | **LOCKED** as the per-change positional reference (the dual gate alongside WAC). Engine untouched (diagnostic only). Repro (literal-depth convention): `MAX_DEPTH=10 PRESET=LONG_FORMAT python diagnostics/sts_test.py sts300.epd sts300_d10`. |
| **Aspiration windows + honest root TT** (`ASPIRATION_DELTA/MIN_DEPTH/MAX_WIDENINGS/WIDEN_PCT`, `HONEST_ROOT_TT`) | **Diagnosis** of why the prior attempt corrupted: 4 root/preliminary TT stores (`search_engine.cpp` alpha_beta + reorder_legal_moves) hardcoded `TTFlag::EXACT`, which is sound *only* under the infinite root window (move 0's full-window score is genuinely exact). Narrowing the root window (aspiration) makes the PV move's score routinely a fail-low/high **bound**, stamped EXACT at full depth → `use_tt_entry` hands it back as the true value → wrong score/move on the principal line. The deep machinery already flags honestly; only these 4 sites assumed infinity. **Fix**: `root_tt_flag(score,alpha,beta)` computes the honest flag at the 4 sites (gated by `HONEST_ROOT_TT`; off = hardcoded EXACT = byte-identical) + an incremental-widening aspiration loop in `get_engine_move` centred on the previous iteration's eval, asymmetric widen (×`WIDEN_PCT`), full-window fallback after `MAX_WIDENINGS`; root-only. | **VALIDATED keeper.** STS@d10 **46.7→48.9% (+2.2pp)** (honest +1.3, aspiration +0.9). **Broken vs fixed A/B** (DELTA=500, HONEST 0 vs 1): STS **47.3 vs 48.9 = +45 pts** *proves the corruption* — while **WAC was blind** (260 vs 259). LIGHTNING equal-clock (matched `asp_light_base`): **+4 solves (236→240), +0.32 mean depth (median 9→10), deeper 99 / shallower 33, time-neutral**. Efficiency @d10: **−18% nodes / −22% time** (holds on STS positions too: −21.6%). −5 WAC@d10 churn is depth-pinned (not the play regime). | **SHIPPED & live by default (`ASPIRATION_DELTA=500`, `HONEST_ROOT_TT=true`), DELTA confirmed (2026-06-03).** Sweep @d10 {250,500,800,1200}: **D=250 too narrow** (STS 46.4% < baseline = frequent-fail backfire ⇒ wants wider-than-textbook); **500–1200 = noise plateau** (d10 STS ~tied 48.9/49.3/48.3). LIGHTNING confirm of 500/800/1200 surfaced a **tactical↔positional axis**: wider (1200) = +7 WAC, fewer window-fails, but ~−3pp STS; **D=500 = best STS + efficiency sweet spot → kept** (positional is the weighted-heavier, weaker axis; the LIGHTNING STS split is partly noise — d10 had them tied). **Build-gotcha banked:** the incremental Cython build didn't recompile on a header-only change, so the flipped inline Config defaults reverted at link time (env-explicit runs were fine; no-env reproduced the OFF baseline) → `--force` rebuild fixed it; verify via the `[toggles]` echo. **Methodology proof case:** first change gated on BOTH suites — the +45 STS / WAC-blind split proves the positional third rung is *necessary* for eval-soundness changes. The DELTA-is-a-tactical/positional-knob finding → parked "context-adaptive search control" idea in `DEPTH_AND_POSITIONAL_NOTES.md`. |

**UPDATE (2026-06) — strength stack shipped, methodology refined.** The VERIFY → threshold-2 → timeout-fix → check-extension arc is all default-on and validated **in real play** (LIGHTNING/BLITZ at equal clock), not just at the d10 isolation control. Methodology upgrade learned this cycle: a fixed-depth solve = per-node accuracy, the fast-preset WAC = tactical real-play, but **neither is *positional* strength** — a regular game is ~90% quiet, which WAC cannot measure. The check extension is validated *tactically only*; the quiet-game arbiter (**STS** positional suite + self-play) is still owed before full confidence. Open items: SEE-gating the extension (`SEE_EXTEND_MARGIN` — cut the ~73% spite-check latency that lands on already-solved positions), the STS baseline, and the depth/selectivity track (aspiration windows are commented out; continuation history; staged movegen; lazy/incremental eval) — all in `DEPTH_AND_POSITIONAL_NOTES.md`. Note **WAC.213 still fails even at d16** (beyond the extension's reach — eval-resolution or far deeper).

## CORRECTNESS / INFRA (2026-06-03)

| Item | What | Result | Verdict |
| --- | --- | --- | --- |
| **Memory-corruption crash fix** (`sortSearchDataByScore`) | self-play surfaced a **deterministic** segfault / `std::bad_array_new_length` on a warm-cache, check-heavy, exposed-king position at fixed depth ≥ effective-d10. ASan (minimal build: drop `-flto`, add `-fsanitize=address`, run with `LD_PRELOAD=$(g++ -print-file-name=libasan.so)`) pinned it: the function set the reorder count `n` from `top_level_preliminary_scores` alone, then reordered all 4 parallel `SearchData` arrays as length-n — but `descending_sort_wrapper`'s append branch grows three of them (not `moves_list`) so they desync → `vec[indices[i]]` reads past the shorter array. **Fix:** `n = std::min({all four sizes})`. | **Blast radius proven NARROW.** Post-fix WAC (`MAX_DEPTH=10`) is **byte-identical** to the pre-fix shipped `asp_d500` baseline: 259/300, same 41 fails, **`nodes` column identical to the digit on every position** (only `time` jitters); STS300 identical to `asp_sts_d500` move/eval. `descending_sort_wrapper` runs on every ID iteration 4→10 of all ~600 cold searches (thousands of calls) with ZERO behavioral change ⇒ the desync **never fires in cold single-position search**; it required the warm-cache/accumulated-game-state regime (only ever reproduced via warm replay, never cold-from-FEN). So **all banked cold benchmarks are uncorrupted**; the bug lived **only in real full-game play** (crash = visible tip; possible silent in-game move-corruption removed by the fix). **CORRECTION:** NOT a contributor to the fixed-depth order-sensitivity churn (the byte-identical cold nodes disprove it). | **SHIPPED** (pure upside, zero benchmark cost). |
| **`MAX_DEPTH` literal-depth fix** (`get_engine_move` ID loop) | off-by-one: the loop guard `depth_limit + 1 < MAX_ITERATIVE_DEPTH` made `MAX_DEPTH=N` search to depth `N−1`. Changed to `depth_limit < MAX_ITERATIVE_DEPTH` **and reordered the guard before the `MOVE_TIMES[depth_limit]` read** (the array is `std::array<double,64>` with default cap 64 = zero headroom, so the naive operator flip would read `MOVE_TIMES[64]` OOB at the boundary). | **Pure relabel, proven:** new `MAX_DEPTH=10` reproduces old `MAX_DEPTH=11` exactly (259/300, identical 41 fails, identical nodes). `MAX_DEPTH` now means literal depth. See the convention banner at the top of this file. | **SHIPPED.** |

**Ablation result (deep12 = 43 fundamental fails, fixed depth 10):** baseline **3/43**; all-pruning-off **32/43** (+29); **`no_LMR` alone 31/43 (+28)**; the other four single-offs each +0…+3; `only_LMR` (LMR the only mechanism on) **4/43**; every `only_X` with LMR OFF = 32/43. ⇒ **LMR single-handedly drops ~28 of the 29 recoverable fails**; futility/razoring/null-move/q-delta are nearly tactically neutral. Mechanism: the reduced LMR scout undervalues the quiet winning follow-up and the re-search gate at `search_engine.cpp:900` (`score>alpha && score<beta`) never fires on the fail-low → the move dies at its reduced value (no extensions exist to re-deepen forcing lines).

**Splitter:** all-off solves 32/43, not 43 → ~32 are LMR-pruning errors reachable at d10; **~8 stay failing even all-off → depth-bound** (incl. **WAC.213**, a deep mating sacrifice — needs a *check extension*, not less pruning). **WAC.018** (trivial R+P) also never flips — anomaly, likely root move-ordering/conversion, flag for `line_probe`.

**Cost:** can't just disable LMR — `no_LMR` on deep12 was **853 s vs 99.7 s baseline (~8.6×)**; all-off ~67×. The fix must be **sound LMR** (keep speed, stop dropping wins): (1) soften the reduction magnitude in `reduced_search_depth` (cheap, direct), (2) add a check/forcing **extension** for the depth-bound mate cluster. Measure both on solves (deep12 + full wac.epd) AND fixed-depth speed; find the knee.

**Toggle scaffolding (kept, default-ON, byte-identical):** `Config::ENABLE_LMR/FUTILITY/RAZORING/NULLMOVE/QDELTA` (search_engine.h) guard the 9 live sites; `initialize_engine` overrides them from env (`ENABLE_LMR=0 …`) once/process, echoing `[toggles] …` to stderr. Diagnostic tooling — leave in.

## EVAL-SPEED TRACK (2026-06-11) — profiler-localized + adversarial-rescan batch

Driven by the phase-resolved per-term eval profiler (`diagnostics/eval_profile.py`, compile-gated `PROFILE_EVAL=1` `__rdtsc__`) and a cross-model full-code rescan (memory `adversarial-rescan-2026-06-11`; SEE confirmed empirically by `diagnostics/see_selfcheck.cpp`). Deterministic baseline: **WAC d10 262 / 267,284,369 nodes / STS 1487**, `USE_OPENING_BOOK=0`. Full order of operations in `HANDOFF.md` (Phase A byte-identical → B correctness → C re-tests → D bigger levers). **This is the EASY/early batch — the bigger speedups (ATTACK_LAYER ~18%-late-end memo, CH 134MB→12KB reindex, qsearch/stand-pat redesign, lazy/16×-hoisted movegen, TT-entry shrink) are later phases.**

| Item | What | Result | Verdict |
| --- | --- | --- | --- |
| **Bishop colour-complex surrogate** (`ENABLE_CHEAP_BISHOP_COMPLEX`, commit `dd8486e`, gated default-off) | `get_bishop_colour_complex_score` was ~33% of the midgame eval (a per-bishop flood-fill for a bounded ±0.3p signal). Replace with a 4-popcount surrogate (own pawns on bishop colour = bad-bishop, vs mobility/enemy-half/king-zone scope; K_* knobs). Also `depth_map int→uint8_t` (byte-identical). | **midgame eval ~25% cheaper** (BISHOP_COLOUR 33%→2%), **STS 1487→1520 (+33)**, WAC 262→259, nodes −7.3%, **lightning +0.089 ply**. K_* sweep = suite-churn → defaults locked. | **SHIPPED gated** (depth_map permanent/byte-identical). Default-on flip owed on a self-play A/B. |
| **A1 — `has_any_legal_move` leaf early-exit** (commit `3354ee9`, PERMANENT) | `is_checkmate`/`is_stalemate` ran a full `generateLegalMoves` into local vectors at every fresh leaf just to test `size()==0` (profiler-invisible — sits outside the eval). Replace with a generate-then-first-`is_safe` early-exit; boolean identical to `…size()!=0`. | **byte-identical** (WAC d10 267,284,369 / 262 unchanged) **and ~7% faster wall-clock** (10m27s→9m43s @ fixed d10). | **SHIPPED, permanent.** |
| **A2a — eval-cache 0-sentinel fix** (PERMANENT, in batch) | `accessCacheNew` returned 0 on both miss and a valid-0 hit; callers used `!= 0` → every is_practically_drawn / dead-equal eval recomputed each visit. Change to `bool accessCacheNew(key, int& out)` via the existing `valid` flag; update the 2 callers. | byte-identical node count (same value served); speedup is in the drawish-endgame regime (not WAC-visible). Build/verify pending. | implemented; permanent. |
| **A2b — TT draw caching** (gated, planned) | `addToSearchEvalCache` refuses `score==0` → draws never TT-cached. Removal lets the TT cut on draws (node↓ in the endgame regime). | repetition draws are PATH-DEPENDENT → verify the repetition-return doesn't reach the TT store before enabling. | gated `ENABLE_TT_DRAW_CACHE` default-off; hazard-check first. |
| **A3 — qsearch quiet-check cost** (gated, planned) | `buildNoisyMoveList` does a full board-copy + `is_check` per quiet move at every q-ply. (1) include quiet checks only at `qDepth==0`; (2) replace simulate+`is_check` with the `ENABLE_CHECK_ORDER` direct-check mask. | behavioral (changes searched check-set → move choice + nodes); expected to show at lightning. | gated `ENABLE_QCHECK_DEPTH0`/`_MASK` default-off; full bench. |

**Correctness fixes in the same rescan (strength, not pure speed — Phase B/C):** SEE 2 bugs (one-sided attacker refresh + stale-`square_values` LVA pick; 2.16% of captures wrong — `see_selfcheck.cpp` is the fix gate); endgame colour asymmetries (signed `pawn_rank_bonuses` in capture-gains, knight 10/15, black-rook double-count — target the late-endgame scatter); dead `get_relevant_pin` (fix-and-measure, else delete the 8-signature plumbing = speed); improving sign-bug (invalidated the −0.18 shelving verdict → re-test). See `adversarial-rescan-2026-06-11` memory + `HANDOFF.md`.

## RESCAN CORRECTNESS ARC — RESOLVED (2026-06-14); new control baseline + EBF

The Phase B/C correctness items above are now all resolved (shipped / kept-off-with-data / deleted / skipped). **New d10 control baseline: WAC 260/300, 249,966,786 nodes, STS 51.7% (1550/3000)** (`MAX_DEPTH=10 USE_OPENING_BOOK=0 PRESET=LONG_FORMAT`; supersedes the 262/267,284,369 above). **EBF mean 4.64 @ d10 (~3.4 @ STANDARD d13), first-move-cutoff 92.1%** — vs CPW/SF-optimal ~2, so ~2× high = the #1 depth lever (see `BASELINE_PERF.md`).

| Item | What | Result | Verdict |
| --- | --- | --- | --- |
| **capgain** (#1a) | sign of `pawn_rank_bonuses` in `approximate_capture_gains`' black branch (baseline erased Black's credit for capturing advanced White pawns) | mirror-verified correct (−2.06/+2.06 vs unchanged White +2.06); self-play **neutral** (−9.3 ±33.7); causal probe: fires 17.3% but net-neutral ⇒ strength not eval-correctness-bound | **SHIPPED default-on** (`621e251`) |
| **TT-depth** (#3) | `reorder_legal_moves` pre-pass searched `depth_limit-1` but stored `depth_limit` (+1 TT over-trust) | **WAC 259→260, −2.1% nodes, STS +33** | **SHIPPED default-on** (`ENABLE_TT_DEPTH_FIX`, `c596f44`) |
| qprec phase-gate (#8) | restore intended `use_q_precautions` phase-gating (a stray unconditional `=true` overrode it) | tested **WORSE** (−3 solves, +9.1% nodes) — the accidental always-skip-shallow-qsearch is better | **kept OFF** (`ENABLE_QPREC_PHASE_GATE`, documented negative) |
| null-move 3-vs-4 (#8) | min null-moves at `cur_depth>=3`, max at `>=4` | **NOT a bug — parity artifact** (min at odd cur_depths, max at even; MAXI=3 byte-identical, MINI=4 worse) | knobs kept, defaults 3/4 |
| **dead-pin** (#2) | `get_relevant_pin` ANDed disjoint masks → inert; measure-then-delete | revive play-negative (full +9.5%n/−67 STS; mobility-only sub-test +4.9%n/−54 STS); accuracy-positive where it fires (~0.3p→SF) but **redundant with the live LMR pin-handling `relevant_pin_exists`** (verified correct, left untouched) | **DELETED, byte-identical** (`c113875`) |
| symup (#1b/#1c) | knight/rook endgame asymmetries symmetrized UP | accuracy-NEUTRAL (~0.05p) | knobs kept default-off |
| A2b TT draw-cache (#4) | cache `score==0` | repetition/50-move draws path-dependent → unsafe to cache by zobrist; only stalemate (rare) safe ⇒ ~no benefit | **SKIPPED** (poor ROI) |

**Meta:** the eval-CORRECTNESS lane is exhausted as a strength source (capgain/symup/pin all neutral-or-redundant; even a 17%-firing mirror-correct fix moved Elo ~0). **PIVOT → eval-SPEED** (compounds: cheaper eval → affordable speculatively-prune→verify → lower EBF → more depth) **+ ordering/NPS/FMC**. EBF ~3.4–4.6 vs ~2 optimal is the exponential depth lever; ordering is near-tapped (92% FMC) so the lever is **pruning/reduction aggressiveness**, which is gated on eval-speed.

## BYTE-ID NPS LANE — MINED OUT (~+12% cumulative, all committed 2026-07-13)

Lane 2 (make the SAME byte-identical eval/movegen faster → depth → fewer collapses; regression-immune since decisions unchanged). All shipped, each gated by `wac byteid_check` = **247/41,479,610** + median-of-3 `depth_nps_bench.py` (bench is ±5% noisy → medians):

| Item | What | Result | Verdict |
|---|---|---|---|
| **movegen no-copy probe** (`7192005`) | `is_checkmate/is_stalemate` copied a `vector<Move>` by value just to test `.size()!=0`; replaced with `moveGenCacheHasMoves` (no-copy) | **+6.7% NPS**, byte-id 247 | SHIPPED |
| **statScore-LMR** (`bd19bd5`) | committed the previously-uncommitted shipped continuous statScore-LMR (defined byte-id 247) | +23 Elo lightning SPRT / +33 node_ab | SHIPPED (the one real strength ship this session) |
| scaffolding (`1082835`) | committed the gated default-off eval+search infra (threats/mobility/npedge/singular/probcut/otv/pawnKey) | byte-identical | SHIPPED |
| **PAWNS tables + mailbox scatter** (`de80343`) | getPPIncrement span-loop → `passed_span` tables (existed unused); latent_support loop → `[is_white][sq]` table; `initializePieceValues` → branchless scatter | **~+3% NPS median**, byte-id 247 | SHIPPED |
| **movegen blockers/checkers hoist** (`3adcee3`) | `processMaskPairs` recomputed king/`slider_blockers`/`attackersMask` 2×/gen-miss node; hoisted to once/gen | **+2.2% NPS median**, byte-id 247 | SHIPPED |
| TT-prefetch in make_move | `ENABLE_TT_PREFETCH` + `prefetchSearchEvalCache` | +0.26% (noise) | BANKED default-off, uncommitted |
| pieceTypeLookUp incremental-mailbox | measured the rebuild via new `PROF_INIT_PIECE_VALUES` term | only 2.2% of eval → not worth incremental surgery | STOPPED at measure-gate (scatter shipped instead) |

**Killed pre-build (verify-first discipline):** latent_threat lazy-skip (presence term always fires + inner loops already no-op → not byte-id AND no savings); CAPTURE_GAINS skip (circular: `g_capg_tension` is the call's output); x-ray recompute (SCOUTED IRREDUCIBLE — already one composite magic lookup); SEE-cache (shelved, 8.7% hit); pawn-hash (impure: reads king via attackingLayer + non-pawn blockers + phase → not byte-id). Tools built: `diagnostics/depth_nps_bench.py`, `eval_profile_corpus.py` (+ `overnight_runner.sh build_profile`/`pyrun` subs).

## LANE 3 (TT-rebuild/search-structure) — STRUCK; IIR the one survivor, tested NO-GO

Two scouts + a code-grounded Fable re-consult DEFLATED Lane 3: verified TT-move is pre-captured (movegen cache already key-verifies + `promoteMoveToFront`s the cutoff move); eval-in-TT is minor (eval already cached in `evalCacheNew`); singular is already built+tested-NEUTRAL; negamax-fold's payoff evaporated with them. The one salvageable lever — **cache-miss-keyed IIR** (reduce depth 1 at movegen-cache-miss/first-visit nodes; `ENABLE_IIR`/`IIR_MIN_DEPTH` in min+max, byte-id 247 default-off): WAC sanity encouraging (−6.2% nodes, solves 248 vs 247) but **paired seed-1 gauntlet (LIGHTNING, vs SF18@400) = 49.8% IIR vs 52.7% baseline = −2.9%.** BANKED default-off. ⇒ **search-structure lane confirmed mined out.**

## MILESTONE + the real eval hole (2026-07-13/14)

**AlphaUX beat the 2705 chess.com Tal bot for the FIRST TIME EVER** (win by mate; build = current committed engine). SF11-grounded analysis of the game's slips (`selfplay/games/manual/first-tal-win-2026-07-13.pgn`; memory [[first-tal-bot-win]]) decomposed the ONE real eval hole cleanly (eval/pruning/depth): **25.Qxc5 = EVAL over-read, NOT pruning/depth** — our engine evals the clean Qxe4 endgame accurately (+5.10 ≈ SF +4.78) but over-reads the messy Qxc5 grab (+5.84 vs SF +3.52), so it backs the grab up as "better." **KEY: our eval is TRUSTWORTHY when simplified, OVER-OPTIMISTIC in messy positions** (where opponent counterplay/king-attack lives). Same as the systematic over-read in `overread_bench.csv` (2,172 sign-flip positions) — **already-tried-to-fix-and-FAILED via eval-magnitude damping** (static eval HELD permanently). **NEXT-CANDIDATE (un-tried mechanism): a GENTLE, conditional simplification/safety MOVE-bias when clearly ahead** (steers into the accurate-eval regime; a move-selection bias, NOT an eval-magnitude fix). DOUBLE-EDGED — Game 06-05 (draw) is the opposite failure (over-simplified into a draw), so it must be gated on "clearly ahead AND still winning after". Gauntlet-gated; treat as a fresh careful campaign.

**Meta:** the strength picture after this session — search-structure levers exhausted (IIR NO-GO), byte-id NPS mined (~12% banked, modest ~+0.15 ply), eval-magnitude-damp dead. The remaining honest levers: (a) the simplification MOVE-bias (new mechanism, double-edged), (b) the LMR/pruning-margin SPSA tuning tail (expensive), (c) the ceiling (~3100-3300 classical; 2700→3000 doesn't need NNUE). The one clean strength ship this session was statScore-LMR (+23, now committed).

## Imbalance term NO-GO + simplification MOVE-bias NO-GO (2026-07-14, overnight)
Pursued the "eval accurate-when-simplified / over-optimistic-when-messy" hole from two angles, both offline-first.
- **Diagnostics (single-core):** (1) STS themed baseline — the count-keyed SF-Imbalance term's target themes are ALREADY our strongest (Bishop-vs-Knight 65%, Recapturing 68% vs 51.6% avg); (2) collapse N-vs-B filter (`diagnostics/nvb_filter.py`) — only 4-11% of collapse slips are minor-trade decisions. ⇒ **count-keyed material-Imbalance term = NO-GO** (targets our strength, barely touches collapses; cancelled before building). Term-attribution (`diagnostics/slip_term_attrib.py`) had pinned the over-read to `pieces`/PST (77%), and the STS weak spot is **Offer-of-Simplification 42%** (a when-to-convert hole) → pivoted to the simplification MOVE-bias.
- **Built + gauntletted (d) the simplification move-bias** (the line-305 next-candidate): gated `ENABLE_SIMPL_BIAS`/`SIMPL_AHEAD_THRESH`/`SIMPL_MARGIN` (search_engine.h), root-only exact-tie/near-tie argmax repoint in `alpha_beta` toward a non-pawn-trading move when clearly ahead (SIMPL_AHEAD_THRESH<best<mate). Pure argmax repoint (never touches best_score/alpha/tree) ⇒ **byte-id 247/41,479,610 holds OFF and ON** (mate-guarded; nodes identical). **Gauntlet A/B (fixed-node vs SF18@400, near-deterministic venue, 2 seeds × margins 0/300/750): pooled OFF 49.3% vs bias 48.4% = −0.9%, and collapses consistently UP (+1 s0, +4 s1) — the OPPOSITE of intent. NO-GO.** Thesis disproven: overriding the engine's best move toward a simplifying trade loses because that best move was, on average, correct (load-bearing optimism again). Knob left in code default-OFF, NOT committed.
- **Verdict:** the eval/conversion lane resists a MOVE-selection fix too, not just eval-magnitude damps. The (c) SF-initiative aggregate term + the existing `realizability_factor` (REALIZ_MAT_K) damp remain untried at the gauntlet, but they are eval-magnitude changes with 2-3 uncalibrated params → must be OFFLINE-CALIBRATED + design-reviewed first (do NOT blind-gauntlet). Recommend tackling (c)/realizability offline-first together. Results detail: scratchpad `simplbias_gauntlet_results.md`.

## SEARCH LANE: prune-verification methodology + RFP NO-GO + ordering-limited (2026-07-14 pt.3)
Eval/conversion lane fully closed → pivoted to SEARCH ("lower EBF 3.68 → SF's ~1.5-2 without removing important
nodes"). Full map: `dev_notes/archive/search/search-ordering-pruning-map-2026-07-14.md`. Fable SF11-search audit + 3 code-audits:
**we're NOT missing SF's machinery — it's built but keyed/gated/untuned** (contHist keyed from×to not piece×to;
TT-move/2-ply-contHist/capture-hist/check-order parked default-off; decay/margins handpicked). LMR re-search
is full-depth = SAFE (not the bug).
- **METHODOLOGY WIN — prune-verification harness.** User raised the core problem: a black-box gauntlet NO-GO
  conflates "genuinely low value" with "mis-integrated." Fix: judge each prune by MECHANISM — verify each fire
  against a labeled corpus of its own mistakes. Built `ENABLE_PRUNE_LOG` logger (byte-id-safe) +
  `diagnostics/prune_verify.py` (per-fire verification search, auto non-negamax POV calibration) +
  `prune_discriminate.py` (AUC) + `prune_collect.py`. See memory [[prune-verification-methodology]].
- **RFP conditioning = DEFINITIVE NO-GO (harness-verified).** The black-box pruning-A/B had fingered RFP
  (reverse-futility) as the over-pruning culprit (RFP-off +7 WAC solves). The harness REFUTED it: RFP prunes
  ~99.7% CORRECTLY on BOTH clean (WAC ~18k fires) and messy (`overread_bench` ~12.5k fires) corpora; the
  eval-reliability discriminator is INVERTED (eval_instab AUC 0.18 — wrong prunes are in STABLE not messy
  positions). The +7 was search-path CHURN, not blunders. **The harness caught a false lead before we built a
  gate against a non-problem** — the whole point of the methodology.
- **LMR push = ordering-limited.** `LMR_EXTRA` (reduce harder): WAC fixed-depth looked like headroom (−15% nodes,
  accuracy held) but the equal-budget gauntlet was flat-to-NEGATIVE (LMR_EXTRA=3 pooled −4.9% over 2 seeds,
  +collapses). **Pushing reduction causes blunders → our ordering can't safely support harder reduction.**
- **CONCLUSION / NEXT:** the path to <3 EBF is the ORDERING FOUNDATION (compress the cutoff TAIL so the best move
  isn't at ranks where pruning fires → unlock harder LMP/futility + steeper tail reduction). Highest-leverage
  first step = re-key continuation history from×to → **piece×to** (SF keying), then turn-on/tune the parked
  ordering signals + fail-high sibling malus/gravity + SPSA decay/margins. **Ordering changes can't hurt the MEAN
  (only reorder the search) = the first low-risk lane all session** (no load-bearing-optimism trap). Pre-search
  is a latent downstream lever (droppable if the foundation lands; needs rework, shelved). byte-id 247 preserved;
  nothing committed; banked-uncommitted knobs: SIMPL_BIAS(off), ENABLE_PRUNE_LOG(off) + the diagnostics scripts.

## ★ EVAL ARC MEASURED: +83 Elo (2026-07-25) — first tournament in weeks, and it is NOT flat

**`tournament 300 "<former defaults>" 4 evalarc_2026_07_25`** — 620 games, LIGHTNING, equal clock, paired UHO,
SF18-arbitrated, conc 4, OMP=1 both sides. p1 = current shipped defaults; p2 = the pre-upgrade set
(`KS_ZONE_ATTACK_PCT=100 KAUFMAN_SCALE=0 ENABLE_CAPG_PIN=0 ENABLE_KS_REPLACE_LT=0 KS_SAFE_CHECK_DEF=3`).

| | result |
|---|---|
| **base vs fast** | **+334 −188 =98 of 620 = 61.8% ⇒ Elo +83.4 ±32.1** |
| as White / as Black | +169−96=45 (62.9%) / +165−92=53 (62.4%) — symmetric, no colour artifact |

⇒ **the cumulative eval arc (KS v1 + DEF5 + Kaufman + CAPG_PIN + de-king) is worth ~+83 Elo**, CI entirely above
zero. The revert config was **verified non-inert FIRST** (WAC 243/41,326,736 vs shipped 248/44,038,704), so this
cannot be a silently-ignored-knob null ([[env-knob-name-verify]]). Commits: `8ca657d` (gated scaffolding, byte-id
247/39,971,153) + `e02219e` (ship de-king, byte-id 248/44,038,704).

### SF BENCH CEILING (first run of `diagnostics/sf_bench_ceiling.py`) — the missing frame
Full 1500-position STS, same c8/c9 scoring, **depth 10 for every engine** (factors out SF's 5× NPS):

| ours (pre) | ours (de-king) | SF11 | **SF15.1 classical** | SF15.1 NNUE | SF18 |
|---|---|---|---|---|---|
| 51.8% | **54.9%** | 65.5% | **73.3%** | 76.0% | 79.3% |

⇒ **NNUE is worth only 2.7pp over SF15-classical, while SF11→SF15 classical is 7.8pp.** ~18pp of CLASSICAL
headroom remains before NNUE is the relevant question — strong justification for continuing HCE work. It also
frames de-king: +3.1pp against a 10.6pp gap to SF11 ≈ 29% of the distance to SF11 closed by one change.

### EBF is INVARIANT to depth-local pruning — and the eval→EBF channel is DISCONFIRMED

| lever | nodes | EBF | WAC |
|---|---|---|---|
| base | 44.04M | **3.667** | 248 |
| `ENABLE_IMPROVING=1` | 37.77M (−14%) | 3.640 | 241 |
| `RFP_MARGIN` 1000 / 2200 | 38.95M / 45.14M | 3.640 / 3.695 | 237 / 246 |
| `LMR_EXTRA` 1 / 2 / 3 | 34.31M / 34.38M / 32.58M (−26%) | 3.626 / 3.617 / **3.604** | 239 / 238 / 231 |

**A 26% node cut moves EBF by 0.063.** EBF = nodes(d)/nodes(d−1), so a prune firing ~uniformly across depths
leaves the RATIO untouched — only savings that COMPOUND per-ply move it. Independently reconfirms the banked
`collapse-campaign` result ("maxing ALL pruning only gets EBF 3.8→3.6"). Also: `RFP_MARGIN=1500` is already
optimal (1000 and 2200 both worse) ⇒ **"free on/off" does NOT imply slack at the margin.**

Same binary, same search, only `KS_ZONE_ATTACK_PCT` flipped:

| | old eval (100) | new eval (50) |
|---|---|---|
| EBF | 3.656 | 3.667 |
| first-move cutoff | 86.40% | 86.33% |
| nodes | 39.97M | **44.04M (+10%)** |
| WAC at `LMR_EXTRA=1` | 242 (−5) | 239 (−9) |

The +83-Elo eval arc produced **no ordering gain, no EBF gain, and no gain in reduction safety.** Corollary worth
keeping: part of our old "efficiency" was FAKE — an over-optimistic eval buys beta cutoffs that shouldn't happen,
so a *more* accurate eval legitimately searches MORE nodes. **EBF is not purely a virtue metric.**

**★ ROOT-CAUSE HYPOTHESIS (untested):** `reduced_search_depth` returns an ABSOLUTE target depth
(`base = DEPTH_REDUCTION[depth_limit]` − `log2(move)/scale` − `LMR_EXTRA`) and **never reads `cur_depth`**;
null-move does the same. Reduction is therefore front-loaded near the root and vanishes deeper, whereas
SF/Ethereal reduce off REMAINING depth at every node (SF11 `reduction()`: `Reductions[d]*Reductions[mn]`,
`Reductions[i] = 24.8*log(i)` — a function of remaining depth AND move number). This predicts all three symptoms:
EBF cannot compound, `LMR_EXTRA` blunders (it eats the shallow region where lines resolve), and the 2026-07-14
"ordering-limited" verdict may be a misdiagnosis of a reduction-SHAPE problem. Revised theory: **SF's low EBF is
eval-enabled because SF's machinery CONVERTS eval accuracy into pruning** (corrhist, improving, per-move futility
crediting the victim, depth-relative reduction, singular); our search barely reads the eval, so accuracy has no
path to become depth.

### Closed / corrected this session
- **Root razoring is NOT SF razoring**: a root-only stale-score `break` (`max(300·0.75^(d−4), 100)`), saturated at
  its floor by depth ~8. Five magic numbers are now knobs (`RAZOR_BASE_FIRST/FLOOR_FIRST/BASE/FLOOR/DECAY_PCT`).
- **`ROOT_RAZOR_CONTINUE` is PROVABLY INERT** — the root list is sorted score-descending, so the razor condition
  is monotone in the move index and `continue` skips exactly the set `break` does. Byte-identical, as predicted.
- **`RAZOR_FLOOR=800` WITHDRAWN.** It scored WAC 249 / STS 1685 (base 248/1647) but the plateau check killed it:
  600→1495, 1000→1481, 1400→1502 vs base 1647. An isolated spike in a DETERMINISTIC-but-chaotic metric (root
  razoring perturbs which root moves are searched at all). Committing it would have fit the suite, not the engine.
  **Always check the neighbourhood before shipping a swept knob.**
- **Safe-check table (`ENABLE_KS_CHECK_V2`) is DEAD, unconfounded**: alone, at its default table (14/14/7/9) with
  `KS_FLOOR=13` INTACT → **WAC 234 (−14) / STS 1481 (−166)**. The earlier −166 was never a floor-change artifact.
  It was a corpus-fit selection, and **the corpus win%-MSE fit is now 5-for-5 bench-negative** (it also rejected
  de-king 3×). Principle is sound (SF15 really does weight checks per-type); our port mis-scales SF's
  quadratic-formula weights onto our linear knee-12 budget ⇒ park as **"principle sound, port wrong."**
- **`ENABLE_CONT_HIST` correction**: the *tier path* is NOT dead code — it is the reachable else-branch of
  `ENABLE_STATSCORE_LMR` and our only alternative LMR-history shape. Only `ENABLE_CONT_HIST`/`_2PLY`/
  `CONT_HIST_LMR_THRESH` are dead under the shipped default. Delete-candidate WITHDRAWN.
- **`ENABLE_PRUNE_SHADOW` verified REAL** (genuine shadow re-searches + enter%/cut% wrong-prune tallies,
  deterministic 1-in-`SHADOW_N` sampler, nesting-suppressed) — but instrumented at **LMP and futility only, NOT
  LMR**, and it is a live meter, not the offline record-once/sweep-many dataset previously assumed.
- **`ENABLE_CAPG_REALIZ` is the IDENTITY function** (`REALIZ_MAT_K=0`, `REALIZ_PHASE_K=0`, `REALIZ_FLOOR=256`
  ⇒ 256/256). It has never actually run. Worse, its material-backing signal is the one `6ac8855` already
  disproved for KS ("does not separate phantom from real king attacks at scale") ⇒ it needs a DIFFERENT signal,
  not merely opened knobs.
- **Open eval item: passer V3 + `PASSER_RFLOOR_R5/R6`** (one feature + its fix). Categorical game WIN on the OLD
  baseline (3 seeds, +2.8%, positional −10% all seeds) but bench-negative on the NEW one (WAC 245 vs 248, STS
  1600 vs 1647) ⇒ likely OVERLAPS de-king (both cut the same over-read). Needs re-judging on the current baseline.

## ★ SHIPPED: per-move qsearch futility = +53.8 Elo (2026-07-26) — `029f619` on `2487145`

Replaces the node-level qsearch delta prune with SF's per-move form, which **credits the captured piece**:

| | test | failure mode |
|---|---|---|
| old | `static_eval < alpha − DELTA_MARGIN` → **return** | skips EVERY capture at the node, incl. a hanging queen |
| new | `static_eval + margin + victim <= alpha` → **continue** | a queen needs a ~10000-larger gap than a pawn ⇒ big captures protected by construction |

**Game gate: 456 games** (LIGHTNING equal clock, paired UHO, SF18-arbitrated, conc 4, OMP=1 both sides) —
base `+149 −219 =88` = **42.3%** ⇒ **candidate +53.8 ±37.5 Elo** (CI +16..+91), colour-symmetric (58.8% W /
56.6% B). **Benches: WAC 248→249, STS 1647→1662, nodes 44,038,704→38,840,709 (−12%)** — better on all three axes.
Margin **plateau**: 1500 and 2200 both give STS 1662; 400/800 prune too hard (243/247); 3000 degrades (1597).
**NEW BYTE-ID REFERENCE: WAC 249 / 38,840,709.** `ENABLE_QDELTA_PERMOVE=0` reproduces 248/44,038,704 exactly.

**★ It was UNREACHABLE for two sessions.** The guard tested `move.promotion == 0`, but `move_gen.h` pushes **1**
for every NON-promotion (`:277,336,389`, comment "Else the move is not a promotion") and 2..5 for real ones.
Instrumented: `moves=3,912,755 caps=3,848,782 promo=3,912,755` — promo == moves exactly. **Use `promotion <= 1`.**
Two wrong diagnoses were published (dead mechanism, then wrong margin) before a fire counter settled it in ONE run.
**Tell: identical node counts across a swept margin = UNREACHABLE code, not a mistuned threshold** (same
fingerprint as `ENABLE_CONT_HIST`). `g_qdelta_permove_fires/_seen` are now permanent.

**★ CALIBRATION — fixed-depth benches UNDER-measure soundness fixes.** WAC moved **+1 solve (inside noise)** for a
change worth **~+54 Elo**, because a suite of forcing tactical positions rarely punishes "skipped every capture at
this node". The pre-run forecast was "probably flat in games". Weight games heavily for qsearch/soundness work.

**Capgains at stand-pat remains REQUIRED.** With the sound prune in place the `QSTANDPAT_EVAL_MODE=2` penalty
**halves (−13 → −6 WAC)** — confirming capgains was partly masking the broken selection (fable's audit vindicated)
— but the residual −6 WAC / **STS 1581 (−66)** shows it also does genuine **valuation** work at quiescent leaves.
**Selection (which captures to search) and valuation (what the node is worth) are separate jobs.** The
"cheaper eval" upside (capgains ≈13% of eval cost) stays closed.

### Same session: the LMR lane measured cleanly and paid NOTHING (contrast)
Built real LMR wrong-reduction measurement (`ENABLE_PRUNE_SHADOW` extended to the LMR drop site, node-type × level)
and fixed `lmr_profile_event`, which applied one maximizer-oriented drop/cutoff test to both sides — min-node
cutoffs were counted as drops, making the by-level rate alternate ~95%/~8% as a pure artifact.
Baseline wrong-reduction **1.58%** (LMP 1.25%, futility 0.21%); **MAX nodes degrade with depth (L6 4.12%,
L8 6.25%), MIN nodes flat ~1%**. Two fixes, both NO-GO: `LMR_REM_FLOOR_PCT` (inert where it mattered — at
remaining depth 1 the percentage floors to zero) and `LMR_MIN_REM=4`, which removes the **entire L6+L8 population
(~35% of ALL wrong reductions)** for WAC +1 / STS −8. ⇒ **our benches are insensitive to wrong-prune rates at this
scale** (same shape as the July RFP null). **A correctly-diagnosed defect is not automatically an exploitable one.**

### Cross-engine schedule study (`dev_notes/reference/sf-pruning-schedules-comparison.md`, SF11/15/16/17/18 + Ethereal)
Portability heuristic: **core expression invariant across versions ⇒ load-bearing ⇒ port** (the qsearch
victim-credit above); **monotone trend ⇒ tracks a CAPABILITY ⇒ check we have it** (RFP depth cap `<6`→`<8`→`<11`→
`<14`; **ours is 6 = SF11's**, and the growth plausibly tracks eval trust via NNUE+corrhist — inference, not
stated in the source); **oscillating detail ⇒ don't chase**. ⚠️ **SF's razoring ≠ ours** — theirs is node-level
"eval hopeless ⇒ drop to qsearch", ours is a root-only stale-score `break`; we may lack SF-style razoring entirely.
Two cheap unported items: **RFP should return a value pulled toward beta** (SF16+ `(2*beta+eval)/3`; we return raw
eval) and **`improving` belongs in the futility MARGIN** (SF11-era `217*(d − improving)`; ours only feeds LMR
reduction). **Port FORMS, refit CONSTANTS** — SF15+ runs ~356–385 internal per displayed pawn while `PieceValue`
in the same file uses 126–208, which is how the safe-check table died (WAC −14 / STS −166).

## ⚖️ MEASUREMENT CRISIS + two NO-GO games (2026-07-26) — nothing shipped, but the selector question is now open

**Overnight tournaments (both LIGHTNING equal clock, paired UHO, SF18-arbitrated, conc 4):**

| arm | games | score | Elo |
|---|---|---|---|
| `ENABLE_HISTORY_MALUS` | 478 | 51.6% | **+10.9 ±36.6 — n.s.** |
| `SEE_PRUNE_CAPTURES` (m=0) | 475 | 51.4% | **+9.5 ±36.7 — n.s.** |

Neither ships. Both were selected on **equal-time STS gains of +107 and +93** — the largest we have ever recorded
— and both converted to ≈ nothing. Contrast the qsearch prune shipped the day before: **+1 WAC / +15 STS ⇒ +53.8
Elo.** Across three measured cases the bench↔games relation is near-INVERTED.

**The ruler fix was real but insufficient.** Judging node-cutting changes at fixed depth IS wrong (it hands the
savings back): malus read **STS −30 at d10 vs +107 at equal time**, capture-prune **−47 → +93**. Correcting that
removed an ARTEFACT — it did not make STS predictive of Elo. ⇒ **do not ship on STS at any ruler.**

**New instrument evaluated: `cploss_frozen`** (win%-loss of OUR move vs SF18 over a frozen stratified corpus;
lower better; corpus path positional, SF judge cache config-independent, `--shard train|holdout` built in).
⚠️ **Its own default is `PRESET=LONG_FORMAT MAX_DEPTH=<d>` = fixed depth, which INVERTED the sign on the known
+53.8 Elo qdelta ship** (32.18 vs 31.69). Re-run with `PRESET=LIGHTNING MAX_DEPTH=64` it gets that case right
(30.49 vs 33.06). Against three known game outcomes it is **1-of-3**:

| config | timed cploss vs default 30.49 | games |
|---|---|---|
| qdelta OFF | 33.06 (+2.57 worse ⇒ ≈ −54 Elo) | −53.8 Elo ✅ |
| malus | 32.09 (+1.60 ⇒ ≈ −34 Elo) | +10.9 n.s. ❌ |
| capture-prune | 34.15 (+3.66 ⇒ ≈ −77 Elo) | +9.5 n.s. ❌ |

Not a resolution failure: −77 Elo ⇒ ~39% score, observed 51.4% over 475 games. **Hypothesis (untested): the
corpus is FAILURE-BIASED** — built from collapse positions, i.e. sharp spots where extra pruning is most
dangerous — so it over-penalises aggressive pruners, while flattering qdelta (a soundness fix, which helps most
exactly there). ⇒ good detector of "did this fix our failures", poor detector of "is this better overall".

**NEXT (critical path): mine a WIDE cploss corpus** from the ~2,000 recent games (`evalarc_2026_07_25` 620,
`qdelta_pm1500` 456, `malus_night` 478, `spc_night` 475) plus the 33,683-game archive. In self-play **both sides
are our engine**, so blunders by either colour are ours. Keep `stratum` separating broad-sample from
mined-blunder; sample the DECISION POINT (before the blunder); mix in SF-opponent/deeper positions since
LIGHTNING blunders are partly clock artifacts. Then re-score all four known configs — if the broad stratum calls
malus/capture-prune flat while the collapse stratum keeps penalising them, the bias hypothesis is confirmed.

**Other results this session:** RFP return-value blend toward beta (SF16+ form) = **NO-GO at every value**
(worse on both benches, +7…+27% nodes) — it and `RFP_MAX_DEPTH=14` are both **gated behind corrhist**.
`ENABLE_SEE_PRUNE` (quiets) NO-GO (STS −141, no node saving). **`ENABLE_HIST_PRUNE` is INERT** — it fires on
`history < −COEF·rd` but history never goes negative without malus, which is off; that is the **third**
unreachable-by-construction feature found in two days (after `ENABLE_CONT_HIST` and `ENABLE_QDELTA_PERMOVE`).
**`ENABLE_CORR_HIST` already EXISTS** (`search_engine.cpp:3660`) but is applied at the **RFP site only** — SF
applies the correction where `staticEval` is assigned, so everything downstream inherits it. Corrhist is
therefore a RE-SITING job, not a build-from-scratch, and it now gates a cluster of other items.

### ★★ The selector hunt (2026-07-26 pt.2): NO metric we have predicts Elo

Built a **wide tiered corpus** (`diagnostics/build_cploss_wide.py`): **77,432 games** (126 annotated
`tournament.pgn` self-play + 36,708 vs-SF `game_*.jsonl`) → 5.1M decision points → 4.29M unique → 9,000 sampled,
3,000 each of **general / blunder / stable**. Tiers come from the ENGINE'S OWN eval trace (the PGNs are annotated
`{ base +0.49/d10 }`), deliberately NOT from cploss — classifying by the metric that later scores it would inflate
that tier by selection and hand every new config a regression-to-mean gain.

Then scored the three configs whose game results we know, on BOTH corpora:

| config | collapse (n=813) | wide (n=1500) | **GAMES** |
|---|---|---|---|
| default (qdelta ON) | 30.49 | 23.18 | — |
| qdelta OFF | 33.06 worse ✅ | **22.01 better ❌** | **−53.8 Elo** |
| malus | 32.09 worse ❌ | 21.84 better ✅ | +10.9 ±36.6 n.s. |
| capture-prune | 34.15 worse ❌ | 22.44 better ✅ | +9.5 ±36.7 n.s. |

**Each corpus calls a DIFFERENT subset right; neither predicts Elo.** Gaps are 2–12× the ~0.3 noise floor (timed
scoring is nondeterministic — the same config measured 23.46 and 23.18), so these are real measurements: the
instrument is **precise but not accurate for Elo**. Composition explains the split — the collapse corpus is
tactical (rewards the soundness fix, punishes pruners), the wide corpus is quiet-dominated (rewards pruners
buying depth, punishes a soundness fix that does nothing there).

**★ LEADING HYPOTHESIS (untested): cploss and STS are MEAN metrics; Elo is TAIL-driven.** A game is decided by a
few sharp moments, not average move quality. The qsearch prune stops RARE catastrophes — it barely moves any mean
(WAC +1, cploss mean slightly worse) yet is worth +53.8 Elo; the pruners shave a little off many moves and buy
depth (good mean, ~0 Elo). This explains all four known cases AND the earlier STS failure (+107/+93 STS ⇒ ~0 Elo).
**Test: blunder RATE (loss > 5/10/20 win%) and p95 instead of the mean** — needs a per-position `--dump`, which
`cploss_frozen` does not yet emit. Cheapest decisive check = default vs qdelta-OFF only.

**Per-stratum (what the tiering bought):** both pruners improve `general` (24.07→22.07 malus) and `stable`
(22.20→20.40/20.11) while doing **nothing or worse in `blunder`** (23.28→23.12 / +0.31) — depth pays off in quiet
play, not where tactics dominate, which is exactly why the collapse corpus condemned them. Caveat: the blunder
tier marks where we ONCE erred, not where we err NOW (re-searched fresh we mostly handle them), so the three tiers
span only 1.9 points.

**Tooling bugs found, both silent:** stratum names were hardcoded (`["collapse","sts","neutral","game"]`) so a
corpus with other tier names printed NO breakdown — computed and dropped; and `--limit` takes a PREFIX, so
tier-grouped rows would have made a limited run read one stratum only (rows are now interleaved).
**Operational:** never edit a script while a job is executing it (bash reads incrementally; shifting offsets
produced a phantom syntax error mid-run), and don't pipe long runs through `grep`/`tail` (buffering hides all
progress until exit).

### ★★★★ RESOLVED (2026-07-26 pt.3): fixed NODES + the TAIL. The MEAN is blind.

**Ruler solved.** `PRESET=LONG_FORMAT NODE_LIMIT=250000 MAX_DEPTH=64` is **deterministic AND fair** — two runs of
one config gave byte-identical output (23.82 / n=1477 / identical tail buckets). A leaner search reaches DEEPER
inside a fixed node budget, so node-savers still convert their savings; and there is no clock variance.

| ruler | deterministic | fair to node-savers |
|---|---|---|
| fixed DEPTH | ✅ | ❌ savings handed back |
| fixed TIME | ❌ **σ≈1.0** (one config: 23.46 / 23.18 / 22.30) | ✅ |
| **fixed NODES** | ✅ exact | ✅ |

`node_ab` already used `NODE_LIMIT` for this reason; we never applied it to cploss. **⇒ every fixed-TIME cploss
comparison from earlier today is VOID** — σ≈1.0 swamped the 0.7–1.3 gaps, and the qdelta comparison flipped SIGN
between runs. The "wide corpus gets qdelta backwards" claim is retracted; it was noise, not a corpus property.

**★★ And the MEAN carries ZERO signal for a +53.8 Elo change.** Default vs qdelta-OFF, deterministic:

| | mean | rate>5% | rate>10% | **rate>20%** | **p99** |
|---|---|---|---|---|---|
| default | **23.82** | 14.6% | 5.1% | **0.5%** | **17.0** |
| qdelta OFF | **23.82** | 14.1% | 5.1% | **0.8%** | **18.4** |

qdelta-OFF is slightly BETTER on small errors and clearly WORSE on catastrophes; the two cancel exactly.
**⇒ Elo is TAIL-driven while every metric we owned is MEAN-like.** Explains the whole week: STS +107/+93 ⇒ ~0 Elo,
WAC +1 solve for a +54 Elo change, and cploss means flipping sign between corpora (average quality really does
differ by corpus; Elo tracked the tail throughout). **SELECT ON `rate>20%` AND p99, NOT the mean.**
⚠️ Thin: that bucket is ~7 vs 12 positions at n=1500. The `>5%`/`>10%` buckets carry mass and show NOTHING — the
signal lives only where we have least data. **Run the full 9,000** (~45 vs ~70) before trusting a verdict.
`cploss_frozen` now emits tail stats + an optional `--dump` of per-position losses so a finished run can be
re-analysed at other thresholds without re-searching.

**Idea backlog captured** in memory `ordering-and-reduction-idea-backlog`: static-table tiebreaker for history-0
quiets (also usable as REDUCTION CONFIDENCE where history is thin — which is where our wrong-reductions cluster),
ProbCut re-test (invariant SF11→18 + Ethereal; our 2.2-pawn margin vs SF's ~1.5 ⇒ likely too conservative),
RankCut alpha-reset and Caissa depth-decay (1 knob each, opposite directions), SF11's `ttHitAverage` as precedent
for a running reliability statistic feeding LMR. **MultiCut rejected** — absent from every reference engine.
⚠️ Correction to this log's earlier claim: "ordering changes can't hurt the mean" is **false** — LMP prunes and
LMR reduces by move INDEX, so a bad tiebreaker can get good moves pruned.

---

## 🏆 SHIPPED 2026-08-01 — the material-count fix bundle (+36.7 Elo, 503 games)

**New default fingerprint: `246 / 35,089,668 / EBF 3.846 / STS 1746`** (was `254 / 35,982,407 / 3.820 / 1629`).
Now default-on: `ENABLE_MATERIAL_COUNT_FIX`, `ENABLE_PASSER_V3`, `MOD_KS_REALIZ=128`.
Verified on the shipped build: WAC and nodes reproduce the env-knob measurement **to the node**.
⚠️ **WAC solves FELL 254 → 246 while STS rose 1629 → 1746 — that is the intended trade**, not a regression
(WAC is at ceiling 84.7%; STS carries the ~19pp positional gap). Do not "fix" it later.

### The bug
`cpp_bitboard.cpp` phase-blend path calls **both** `evaluate_X_midgame` and `_endgame` for the same square.
The returned scores are blended; the `whitePieceVal/blackPieceVal +=` **side effect is not** ⇒ pawns, rooks,
queens and kings counted **twice** whenever `phase_score > 40`. 277 of 600 banked positions carried a wrong
`material`; per-side accumulators inflated ~3.8 pawns (max 30). Found by triangulating a real-game collapse
(drew from **+7414**; search depth ROSE 16→22 through it, so not a clock problem).

### ★★ The lesson: a fix's value can lie entirely in what it UNBLOCKS
The fix alone is worth **+5 STS — indistinguishable from noise**, and was reported as "not measurably
helping". The owner overrode that (*"it reopens items that were formerly utilizing the double counting"*).
`MOD_KS_REALIZ=128` then measured **−196 STS without the fix and +88 with it — a 279-point swing**, because
the knob damps king-safety using the material edge, and a doubled edge damped the wrong side. It had been
banked "DISPROVEN" purely because it was judged against corrupted input.
⇒ **Testing a bug fix in isolation can understate it to zero.**

### ⚠️ …but the swing is a BENCH phenomenon; games are milder
| arm (vs defaults) | STS | games |
|---|---|---|
| A = fix + V3 + `MOD_KS_REALIZ=128` | 1746 | **+36.7, SPRT H1 accepted (503g)** |
| B = fix + V3 | 1658 | +25.4 [−7,+58] (439g) |
| B + `RFP_MAX_DEPTH=8` | 1689 | +19.5 ±35.8 (500g) |
| lever alone, **no fix** | **1467 (−196)** | **0.0 ±35.8 (500g)** |

The lever alone is **neutral in games, not harmful** — the dramatic bench swing does **not** reproduce.
A − B = +11, unresolvable at feasible sample sizes (needs ~4000 games). **Only the bundle has a verdict.**
🚨 **Forward consequence: large negative STS overstates real harm.** We have killed many candidates on
negative bench readings alone (search is 0-for-13 and 0-for-9); a −196 arm being game-neutral means some of
those deserve re-testing.

### Falsified this arc (measurements all held; the explanations did not)
- **"Eval unblocks pruning"** — `RFP_MAX_DEPTH=8` is +31 STS on B but **−167 on A**, and **+19.5 Elo in
  games, below B's +25.4** ⇒ deeper reverse-futility is worth nothing here. Pruning lane parked.
- **`RFP_MAX_DEPTH` saturates at ≥8 at d10** (8/10/12 all exactly 1689) ⇒ a d10 plateau check cannot tell
  "8 is optimal" from "the bench went blind". Real games reach d16-22.
- **"A third of our losses are thrown-away won positions"** — a **30× artifact** of per-ply snapshot mining
  (a side being mated is briefly "up a queen" mid-combination). With a persistence filter: **~1%**.
- **`MOD_KS_BACKING` ≡ `MOD_KS_REALIZ`** at default floors — verified in code (`mod_gain` clamps both to
  `[128,256]`, and `sig ≤ 0` makes backing's ceiling unreachable) and empirically byte-identical. **Never
  set both**; they double-damp (−95 STS).
- **Per-theme STS structure is noise** — the theme pattern at `MOD_KS_REALIZ=128` reverses at 256.
- **Equal-DEPTH engine ladders are biased by pruning** — SF1.1 spends **12.8× SF11's nodes** to reach
  "depth 10" and thereby out-scores it. We spend 61.6× SF18's ⇒ our measured gaps are **floors**.

### Reference ladder (true 1:1, `sts300.epd` @d10)
ours **58.2%** · SF11 64.3% · SF15.1-classical 72.1% · SF15.1-NNUE 76.0% · SF18 77.5%.
⇒ gap to SF18 is **19.3pp, not the 24pp long quoted**, and **13.9pp of it is CLASSICAL** (NNUE worth only
3.9pp; everything after SF15.1 worth 1.5pp). **The hand-reachable term is by far the largest.**
