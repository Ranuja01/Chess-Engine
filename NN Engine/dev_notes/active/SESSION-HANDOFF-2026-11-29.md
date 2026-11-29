# Session handoff — 2026-11-29 (phase H closed; S5 Stack D's first win shipped as gen 7.9)

HANDOFF (10-22 → 11-29; detail on 11-26 → 11-29). Since the last handoff doc (`SESSION-HANDOFF-2026-10-22.md`) the engine went from
gen 5 to **gen 7.9**: the time manager, threats, a big eval retune, lazy eval, then the search v2 arc. Search v2's interior became
the default, phase H ("harden the base") fixed the search's correctness defects, and S5 Stack D opened. Its form B (the
reduction carries the near-miss rule's protection) shipped this morning as gen 7.9: **+35.9 in self-play, +4.73 pp against
both outside judges.** A one-off absolute baseline put gen 7.8 at **≈ 2755 CCRL 40/15** (even time against Stockfish 1.1).

## ▶️ FIRST ACTIONS IN THE NEW CHAT, in this order

1. **Confirm what is running before anything else.** At handoff NOTHING was running: every queue (#303-#307) had ended and
   #308 was stopped before its start. Check from Git Bash with
   `MSYS_NO_PATHCONV=1 wsl.exe -e bash -c "pgrep -fa '[f]astchess'; pgrep -fa '[_]queue_3'; pgrep -fa '[c]hess_engine_uci|[s]tockfish'"`.
   Bracket every pattern, and never put the bare word in an `echo` on the same line: pgrep matches its own command line. Git
   Bash itself has no `pgrep`.
   - If something is running, the owner launched it since. Identify it from its log (`E:\chess_data\q3NN.log`), and check it
     is healthy: the log is advancing, RAM is sane (`free -g`), and the fastchess logs show no "not responsive". Launch nothing
     beside it.
   - Pause files: `E:\chess_data\gaming.pause` (the owner's gaming; it holds every queue) and `q3NN.pause`. `q248.pause` is
     old and inert; `q303.go` and `q304.go` belong to finished queues.
2. **Re-verify the fingerprints** (fixed-depth work, safe at any time). In WSL from `NN Engine/`:
   - `printf 'bench\nquit\n' | build_uci/chess_engine_uci` → **solved 254/300 nodes 29326311**; id "AlphaUX (v2 gen 7.9)".
   - With `setoption name Knobs value LMR_RED_CAP=0,VERIFY_MARGIN=16000` first → 249 / 36,084,605 (= gen 7.8).
   - With `setoption name EvalArm value 0` first → 250 / 35,310,775-778 (v1 wobbles by run; gate it as a range).
   - Cython: `wsl.exe -e bash -lc "bash '/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine/selfplay/overnight_runner.sh' wac fp_v2 V2_PRESET=shipped"` →
     254 / 29,326,311 / 3.735; `… wac fp_v1` → 250 / 35,310,778 / 3.784.
3. **Machine health:** `powershell -NoProfile -ExecutionPolicy Bypass -File selfplay\machine_health.ps1 -Games` (disk,
   OneDrive, the games folder). At handoff C: had 80 GB free, E: 58 GB.
4. **The owner's checks and UI games on gen 7.9.** Nothing may run while the owner plays.
   - Launcher: `bash selfplay/play_ui.sh`.
   - ★ SAVE every game the owner gives, in the same turn, with build, preset/knobs and opponent settings ("unknown" if
     unknown), via `ui_games/collect_ui_games.py` → `ui_games/ui_games.pgn`. Memory `ui-games-are-archived-by-build`.
   - Context for the owner: their last UI games were 11-18 on gen 7.6 (#55 lost to SF1.1 at 600+0.6, #56 beat lichess AI 7).
     Since then, in self-play: gen 7.7 +21.9, gen 7.8 +0.9, gen 7.9 +35.9. A Stockfish 1.1 rematch at 600+0.6 is the
     natural test.
5. **After the UI games, relaunch #308** (C1 vs gen 7.9): `MSYS_NO_PATHCONV=1 wsl.exe -e bash -c "cd '/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine' && sed -i 's/\r$//' selfplay/_queue_308.sh && bash -n selfplay/_queue_308.sh && bash selfplay/_launch_detached.sh selfplay/_queue_308.sh /mnt/e/chess_data/q308.log"`.
   - It clears `q308.stop` / `q308.go` at launch. Its holds: `gaming.pause`, `q308.pause`, the evening block 20:50-00:15, and
     weekend daytime 09:00-20:50. Place `E:\chess_data\q308.go` (marker "placed by Claude …") only on the owner's word that
     those hours are free.
   - Then watch it with a background until-loop on "QUEUE 308 (DONE|ABORTED)": about 6 h of self-play, plus ~4 h of judges
     if it passes.

## Ships and results

**This phase (11-26 → 11-29):**
- **Gen 7.8 (11-26):** the phase H hygiene bundle (nine invariants) + the time manager's iteration cap. +0.9 (a correctness
  ship). Bench 249 / 36,084,605.
- **#303, D1** (`LMR_PRODUCT_DIV=1024,VERIFY_MARGIN=0`: SF11's graded table, no near-miss rule): +2.6 (−9.1 … +14.3).
  NEUTRAL ⇒ a registered Stack D finalist. Its −14% nodes bought only +0.1 ply: the rule's time cost is far below its node
  share.
- **s10 build (11-28):** the ±1 re-search knob (`SV2_RESEARCH_ADJ`), the near-miss rescue profile and `BENCH_PER_POS`.
  - The near-miss rule rescues 1,029 of 2,406,904 re-searches (0.04%).
  - **The rescue SET** (positions solved only with the rule) is 11 WAC + 3 game12.
  - Narrow margins keep the in-tree rescues but not the positions (margin 1000 keeps 4 of 11).
  - B keeps 9 of 11 at −18.7% nodes.
- **#304, the absolute baseline** (gen 7.8 vs Stockfish 1.1, even time, balanced book, 0 crashes):
  - 60+0.6, 600 g: −4.6 (−28.0 … +18.7) ⇒ **≈ 2755 CCRL 40/15**.
  - 180+1.8, 151 g: +34.9 (−11.9 … +82.9) ⇒ ≈ 2794.
  - Both carry the anchor's ±20 and the TC / hardware gap's ±50.
  - The 180+1.8 headline leans on 21 games from two batches cut short by gaming (+13 −1 =7). The full batches read ≈ +11.
- **#305, B** (`LMR_RED_CAP=2,VERIFY_MARGIN=0`) vs gen 7.8:
  - Self-play: 2,000 g **+35.9 (+24.3 … +47.6), z +6.05**; all seven chunks above 50%.
  - Judges at equal nodes: SF18 70.5% vs 65.8%, SF1.1 49.2% vs 44.5%; pooled **+4.73 pp, z +2.97**.
  - Per move: −10.9% nodes, −10.6% nps, +0.2 ply.
- **Gen 7.9 shipped (11-29 11:30, #307):** g79pgo, bench **254 / 29,326,311 / 3.735**, pinned bench time **0.906** (11 of 11
  rounds faster), every gate equal, backup g78pgo. #306 (C1 vs gen 7.8) ended with no games by its own rule.
- Full record: OPTIMIZATION_LOG 11-29 and 11-26; SEARCH-DEFECT-REGISTER items 29 and 40-45.

**The road since 10-22** (each ship's numbers are in OPTIMIZATION_LOG and CLAUDE.md):
- **Gen 6 – 6.7 (10-24 … 11-05):** PGO, speed batches, the time manager, threats, seven search correctness fixes, and the TT
  flag fix.
- **Gen 7 (11-07):** the big retune's stage 1 tables. **Gen 7.1:** lazy eval. **Gen 7.2:** bare-king technique.
- **Gen 7.3 (11-12 … 11-14):** `SEE_PER_MOVE`, `MOVEGEN_FAST`, and search v2's interior (`SEARCH_ARM 1`, +15.8).
- **Gen 7.4 – 7.6 (11-15 … 11-17):** `SV2_VERIFY_DEEPER` +38.4, C2c symmetric halves **+76.4**, PROMOTE +18.1.
- **Gen 7.7 (11-19):** the stand-pat seed, +21.9. **Gen 7.8 (11-26)** and **gen 7.9 (11-29)** as above.
- **The absolute trend:** ≈ 2300-2350 (10-25), ≈ 2490 (11-04), ≈ 2640 (11-16, Mediocre at 90%), ≈ 2755 (11-29, SF1.1 even
  time).

## ⚠️ READ THE HONESTY FIRST

These errors reached reports or the owner, or would have.

1. **I called a time-control trend on a headline.** I told the owner the longer games "lean" toward AlphaUX gaining more from
   time. 21 games from two cut-short batches carried it; the full batches read ≈ +11 against 60+0.6's −4.6. The owner asking
   for the exact scores exposed it. ☠️ Split by chunk before calling any trend.
2. **My priors for Stack D were badly off.**
   - B was registered at −15 … +20, centre +3, and came in at +35.9. I reasoned from "the probes cost little time" (D1),
     which sized nothing.
   - Other registered misses: the rescue rate (0.04% against 2-10%), the narrow margins' position retention, three ±1-table
     claims, and #304's draw rate (30% against 35-55%).
   - Fixed-depth node and time numbers do not size Elo. Keep registering predictions, and record the misses.
3. **A silent tool.** `fastchess_report.py` printed no Elo line for a PGN book: it keyed pairs on the FEN header, which PGN
   books don't write. Fixed to key on the `{book}` moves; the EPD-book output is identical.
4. **Script bugs, all caught by a gate or a diff:**
   - `_build_s10.sh`'s `cb()` took its arguments in the wrong order; the counter gate failed.
   - The `mk305.py` regex `\bd1` also rewrote "d10"; the diff against #303 caught it.
   - A PGN tally keyed on "AlphaUX" when the PGNs say "alphaux" inverted the score; caught before reporting.
   - An awk field compare included a trailing `]`.
5. **Ops:**
   - A recursive Grep over the engine tree, against the standing rule (it returned fast).
   - A Git Bash until-loop on `pgrep` (not installed there) ran to its timeout.
   - A WSL pgrep count matched its own command line.
6. **Earlier in the phase:** the ops memories in MEMORY.md (☠️ OPS list) and the register's "Against the registration"
   bullets.

The pattern again: every correction came from a control (a gate, a diff, a per-batch split) or from the owner's question.

**Mode:** execution, interactive.

## Transfer documents, in reading order

1. This file, then memory **MEMORY.md "START HERE"** → [[state-2026-11-06-retune-arm-s]]. Its top entries (11-29) carry the
   pending list.
2. `dev_notes/active/SEARCH-DEFECT-REGISTER-2026-11-18.md` ★: items 29 (the C7 forms), 40-45 (D1, #304, s10's rescue profile,
   #306, #304 done, gen 7.9). Phase H's whole bug list is there.
3. `dev_notes/current/OPTIMIZATION_LOG.md`, entries 11-29 (gen 7.9, with its watch items) and 11-26 (gen 7.8).
4. `dev_notes/active/SEARCH-V2-PLAN-2026-11-10.md` ★: §0 the owner's decisions, §0b the status table (updated 11-29), §3 the
   build order and gates.
5. `dev_notes/current/JUDGING-SEARCH-IDEAS.md` ★: the protocol for any search idea against a tuned incumbent; §4 the hygiene
   rule.
6. `dev_notes/current/ROOT_SEARCH_MODEL.md`: the root as built; §5 every root configuration with its re-test trigger (read the
   11-29 note).
7. `dev_notes/active/S5-PRUNING-AUDIT-2026-11-13.md` + `dev_notes/reference/pruning-history-giants-2026-11-13.md`: Stack D's
   context, ours against SF11 / 15 / 18 / 19 and Reckless.
8. `dev_notes/current/BASELINE_PERF.md` (the current-engine section) · `dev_notes/current/REFERENCE-BENCH-LADDER.md` (the 11-29
   absolute anchor).
9. `dev_notes/current/INSTRUMENT-MAP.md` (what each probe resolves and how it lies) · `DIAGNOSTICS-TOOLKIT.md` (check before
   writing a probe) · `ENGINE-ORIENTATION.md` (the file map).
10. `dev_notes/current/LAZY-EVAL.md` §7 (the W1 re-run duty) · `dev_notes/current/EVAL-V2-PARKED-REGISTER.md` (the parked eval
    items and their triggers).
11. `dev_notes/README.md`: the layout and the index (regenerate it with WINDOWS python after adding a doc, memory
    `dev-notes-index-needs-windows-git`).

## Method memory — read before designing anything

- ★★★ [[two-fair-instruments-can-genuinely-disagree]]: **the ship rule.** Self-play lower 95% > 0, then the outside judges
  (3 SF18 + 3 SF1.1 seeds pooled, z > −1), SF1.1 not negative, and the owner's yes.
  - [[hygiene-fixes-ship-on-not-harmful]] (z > −1 on both halves).
  - [[gate-new-candidates-on-fresh-seeds-not-ship-seeds]] · [[a-shared-baseline-correlates-every-arm-of-its-seed]].
- ★★★ [[near-miss-rule-is-a-guard-keep-the-protection-cut-the-cost]] (the Stack D frame and outcome) ·
  [[pruning-quality-is-what-it-leaves-behind]] · [[node-increasing-fixes-park-and-pair-later]] ·
  [[settle-forms-now-tune-constants-near-the-end]] · [[strength-per-depth-first-depth-scales-it]].
- ★★★ [[search-changes-are-antagonistic-not-additive]] (2×2 first) · [[search-v2-traditional-beside-ours-with-switches]] ·
  [[keep-v1-search-for-hybrid-ideas]] · `JUDGING-SEARCH-IDEAS.md` (never drop an idea early).
- ★★ [[uci-binary-and-fastchess]] (☠️ knobs only via `option.Knobs=A=1,B=2`; assert 0 "have option" warnings) ·
  [[header-default-is-not-the-runtime-default]] (a ship must show the default bench change) ·
  [[baseline-fingerprints-register]] · [[track-bench-and-nps-for-every-build]].
- ★★ [[sts-at-equal-nodes-vs-sf11-is-the-progress-yardstick]] · [[the-sf18-gauntlet-anchor-drifted-too-weak]] ·
  [[sf11-legs-run-through-the-crash-guard]] · [[fastchess-log-engine-breaks-wrapped-engines]].
- ★ [[harden-the-base-before-new-search-parts]] · [[dont-reorder-for-a-faster-ship]] · [[see-one-subsystem-through-before-switching]] ·
  [[unique-where-better-never-self-nerf]] · [[sf11-is-a-reference-not-a-finish-line]].
- **Ops** (MEMORY.md ☠️ OPS list):
  - [[never-recursive-grep-the-engine-tree]] · [[never-edit-the-runner-while-a-job-is-in-flight]] ·
    [[no-side-runs-while-a-queue-saturates-the-box]] · [[owner-box-schedule]].
  - [[windows-update-reboots-the-box-overnight]] · [[evening-block-cut-falls-through-to-skipped-legs]] ·
    [[a-handoff-loses-the-task-timer-relaunch-a-watcher]] · [[no-commit-footer]] · [[report-the-unpushed-commit-count]].

## What this is

- **AlphaUX** ("NN Engine" is only the folder): a single-threaded C++ hand-crafted-eval engine. The roadmap is the strongest
  HCE first, then the owner's own NNUE taught by it. The long-term goal is ~3000 single-core.
- **The eval:** v2, `eval_v2.cpp`, millipawns {P 1000, N 3250, B 3450, R 5000, Q 10000}. v1 (`cpp_bitboard.cpp`,
  `EVAL_ARM=0`) is the frozen legacy control.
- **The search:**
  - The root and the owner's pre-search and razor live in `search_engine.cpp`.
  - Plies 1 and below run search v2's negamax, `search_v2.cpp` (`SEARCH_ARM 1`).
  - The old interior is kept for hybrid ideas.
- **Knobs** latch at start-up (`Config::` in `search_engine.h`, read in `initialize_engine`). The shipped preset sets the ship
  values before the start-up reads, so a knob at its old value restores the previous gen.
- **Two front ends, one engine:**
  - the Cython path (`ChessAI.pyx`, WSL) for fixed-depth / node-limited diagnostics;
  - the native UCI binary (`build_uci/chess_engine_uci`, PGO, built by `selfplay/build_uci.sh`) for fastchess, every timed
    test and the UI.
- **Our unique parts to keep:** the attacking-layer heat map, `ovd_imbalance`, `approximate_capture_gains`, latent bishop /
  rook activity, the multiplicative passer R, `piece_value_boost`, `EG_EXIST_*`, the pre-search, the razor, and the near-miss
  rule (now off by default, one knob from back on).

## 🚨 BASELINES — reverify every build

| build | WAC d10 bench (UCI `bench` = Cython `wac fp_v2 V2_PRESET=shipped`) | notes |
|---|---|---|
| **gen 7.9 `g79pgo` = production** | **254 / 29,326,311 / 3.735** | `LMR_RED_CAP=0,VERIFY_MARGIN=16000` → gen 7.8 |
| gen 7.8 `g78pgo` (backup) | 249 / 36,084,605 / 3.795 | all eleven 7.8 knobs at 0 → gen 7.7 254 / 35,922,538 |
| v1 control | 250 / 35,310,775-778 (UCI wobble) / 35,310,778 Cython / 3.784 | must never move |

game12 d10 (`bench /mnt/e/chess_data/sv2_speed/game12.txt 10`): gen 7.9 9/12 2,255,909; gen 7.8 9/12 2,358,041.
☠️ Compare arms on time / nps, never nodes alone.

## ▶️ THE MEASURED PICTURE

- **Speed:** pinned bench (core 5) g79 25,335 ms / 1.158M nps against g78 27,894 / 1.294M. In real play at 10+0.1: depth
  11.9, 1.49M nps, 338k nodes per move.
- **Outside judges at equal nodes (ours 250k):**
  - SF1.1 @ 320k: gen 7.8 44.5% → gen 7.9 49.2%.
  - SF18 @ 1,100: 65.8% → 70.5%. ⚠️ That judge has drifted further past its resolving range (memory
    `the-sf18-gauntlet-anchor-drifted-too-weak`), so a re-anchor is due.
- **Absolute:** ≈ 2755 CCRL 40/15 at 60+0.6 (gen 7.8); gen 7.9 is not measured on an absolute scale.
- **The progress yardstick, STS at equal nodes against SF11:** last read 11-16 (gen 7.5), 2111, SF11 −263 (−685 on 09-22).
  Due again at gen 7.9.
- **The near-miss rule's anatomy** (register item 42):
  - 81% of in-tree rescues miss by < 1 pawn.
  - Rescue rates rise at PV nodes (×5.6), on moves that make a threat (×3.3), that escape one (×2.6), or that have positive
    history (×2.5).

## ▶️ NEXT STEPS

**Immediate:** the first actions above, then #308.
- #308 is registered at −60 … −5, centre −30.
- A PASS ⇒ the owner's yes ⇒ C1 replaces B. Otherwise C1 is a finalist with the trigger "a node saver to pair with".

**Watch duties fired by gen 7.9 (a pruning change):**
- LAZY-EVAL W1: an SF18 equal-node leg, default vs `LAZY_V2=0`, fresh seeds (template `selfplay/_queue_192.sh`).
- The quiet-threat regression set on B (memory `pruning-quality-is-what-it-leaves-behind`).
- **Threat-aware RFP comes back** "whenever pruning is reshaped" (owner 11-18), and Stack D reshaped it.
- The SF18 judge re-anchor, and STS at equal nodes against SF11.
- ROOT_SEARCH_MODEL §5's triggers, before the next root stage.

**Stack D continues** (the agreed order; owner 11-23: never reorder for a faster ship):
1. C1 (#308).
2. The winner + the ±1 re-search (`SV2_RESEARCH_ADJ` bits 1 / 2 / 3). It runs on g79pgo with knobs, no build needed: verified
   11-29, g79pgo carries `SV2_RESEARCH_ADJ`, `HYG2_FIX`, `UNDERPROMO_QUIET`, `ASP_MATE_FULL` and `BENCH_PER_POS`. Its
   fixed-depth table is in register item 42: mixed by base, so only games can read it.
3. The parked items paired with Stack D re-test on its winner: S2-19 (`HYG2_FIX=4`), S3-20 (`UNDERPROMO_QUIET`).
4. Optional, for understanding (the owner's call): B's 2×2 corners in games (the cap alone, the rule off alone), to learn which
   part carries the +36.
5. Then Stage 2: 1/1024-ply reductions.

**The arc after Stack D** (SEARCH-V2-PLAN §3):
- S4: the node-entry static eval and its consumers (Stack E: improving, the null-move eval gate, futility on the parent's eval;
  corrhist waits for it).
- The history stacks A-C · Stack F (TT move, IIR, singular) · Stack G (ProbCut).
- The pre-search restructured into one root module with providers, for a fair on / off (owner 11-22); finalists compared after
  tuning (S6).

**Later:**
- The constants retune near the end: `VERIFY_RESEARCH_REDUCTION`, LMP, the futility margins, the `RFP_MARGIN` grid (memory
  `settle-forms-now-tune-constants-near-the-end`).
- After the search raises play depth ~2 plies: the focused eval arc at the new depth, with the parked endgame items (memory
  `retune-depth-follows-play-depth`).
- The final retune on a giant diverse corpus, with a staged, criticality-weighted objective.
- Then the owner's NNUE, taught by the HCE.
- Future ideas: a custom opening book, a bitboard position store, the parked owner idea "simplification bias".

## 🎯 THE REFRAMES (load-bearing)

- **The protection can live in the reduction, not in a re-check.**
  - The near-miss rule re-searched ~82% of reduced scouts to catch 0.04%.
  - Capping the reduction at 2 plies keeps 9 of its 11 rescue positions at −19% nodes, and plays +36.
- **Count OUTCOMES, not events.** A narrow margin kept most in-tree rescues but lost the positions. The rescue SET (via
  `BENCH_PER_POS`) is the instrument.
- **Cheap nodes are not free nodes, and not dear ones either.** D1's −14% nodes bought +0.1 ply; B's −11% nodes came with −11%
  nps. Judge on time and games, never node share.
- **Fixed-depth reads do not size Elo.** B: WAC +5 at −19% nodes, read as "maybe +3", played +36. Games decide.
- **An absolute rating is a baseline, not the work** (owner 11-28). Split it by batch before reading a TC trend.

## ★★★ OWNER CALLS (this phase)

- 11-27: the near-miss rule was a guard from the first sessions. "Same protections but much more efficiently"; "if removing
  truly helps that works too, I'm not attached to it" ⇒ unique AND helpful, or it goes.
- 11-28: "it's good to have a baseline but afterwards let's get back to real work". No further absolute sessions unless asked.
- 11-28: "we've got a long way to go as you know".
- 11-29: "nice! We can keep going" ⇒ ship B as gen 7.9, then C1 against B.
- 11-29: delay #308 until after the move to a new chat and the UI games; the new chat starts it.
- Standing (memory): harden the base first (11-15) · hygiene ships on "not harmful" (11-20) · settle forms now, constants near
  the end (11-19) · park node-adding fixes and pair them later (11-18) · never reorder for a faster ship (11-23) · save every
  UI game (11-18) · Opus agents by default, ASK before Fable (11-13) · push only on the owner's say-so.

## ⚠️ WHAT IS ALREADY THERE

- **Binaries (`build_uci/`):** `chess_engine_uci` == `g79pgo`. Backups `g78pgo`, `g77pgo` … (one per gen).
  - Test builds `s9pgo` and `s10pgo` (default == gen 7.8; s10 adds `SV2_RESEARCH_ADJ` and the profiles).
  - g79pgo carries every s9 / s10 knob.
- **Knobs:**
  - `LMR_RED_CAP` (2 shipped) · `VERIFY_MARGIN` (0 shipped; 16000 = gen 7.8) · `LMR_PRODUCT_DIV` (64; 1024 = SF11's divisor).
  - `SV2_RESEARCH_ADJ` (bit 1 deeper, bit 2 shallower; `SV2_DEEPER_MARGIN` 240, `SV2_DEEPER_PER_PLY` 10,
    `SV2_SHALLOW_MARGIN` 45).
  - `HYG2_FIX`, `UNDERPROMO_QUIET`, `ASP_MATE_FULL` (parked).
  - Counters: `BENCH_PER_POS=1` gives a per-position ok / miss line. `ENABLE_LMR_COUNTERS=1` with `Debug true` gives
    `[sv2_lmr]`, `[sv2_verify]`, `[sv2_rescue]`, `[sv2_resadj]`. A count through the UCI binary needs `Debug true`.
- **Queue templates (`selfplay/`):**
  - `_queue_305.sh`: the form test (gates, 2,000 self-play games, judges after a pass, the holds).
  - `_queue_308.sh`: ready to launch.
  - `_queue_307.sh`: build, gate, install, pinned bench.
  - `_queue_304.sh`: the even-time SF1.1 session.
  - `_build_s10.sh`: a PGO test build with gates and reads. `_s10_margins.sh`.
  - Launch with `_launch_detached.sh`.
- **Tools:**
  - `fastchess_report.py`: pentanomial; pass PGNs as separate args, never `cat`.
  - `sf11_guard.py`: the crash guard, while `E:\chess_data\sf11_guard\APPROVED` exists.
  - `machine_health.ps1`, `play_ui.sh`, `ui_games/collect_ui_games.py`, `overnight_runner.sh`.
- **Data (`E:\chess_data\`):**
  - `q3NN.log` + `r3NN/` (each queue's log and self-play PGNs); `fastchess/` (judge legs, UHO openings).
  - `books/8moves_v3/` (the balanced book); `pgo_g79/`, `so_backup_g79/`.
  - `build_s10/` (the rescue profile reads); `c7_forms/fixed.log`; `sv2_speed/game12.txt`.
  - `ui_games/ui_games.pgn` (56 games, the last on 11-18); `selfplay/GAMES-INDEX.csv`.

## STATE

- **HEAD** = this doc's last commit on `NN-ENgine`. Unpushed at handoff: 9 (check with `git rev-list --count @{u}..HEAD`; the 38
  before them were pushed 11-28 on the owner's word).
- **Never edit or stage** (the owner's): `dev_notes/active/owner-cpp-ideas.md`, both `config.json`, `graphs/`, `kp_*_fens.txt`,
  the ChessUI submodule, `legacy/`.
  - Leave unstaged: `tablebase_labels_draw.json`, `POT-LINE-OPENING-DESIGN-2026-11-12.md` (the regenerated index now lists it
    by title; the owner was told).
  - Untracked copies sit in the `dev_notes/` root (BASELINE_PERF, DIAGNOSTICS-TOOLKIT, EVAL-V2-PARKED-REGISTER, INSTRUMENT-MAP,
    OPTIMIZATION_LOG): not ours, flag them, don't touch.
- **The box:** nothing running at handoff.
  - Schedule: nights free; weekday days usually; weekends on the owner's word; evenings are gaming, so keep it LIGHT (fixed
    depth, or judge legs at concurrency 1).

## DISCIPLINES

- ★★★★ **A silent tool reads as a result.** Every queue checks the bench / fingerprints before games, and a count must prove its
  counter line exists.
  - Byte-identical to the control is the signature of a dead knob.
- ★★★★ **Games decide.**
  - Register predictions before every run, and record the misses.
  - Fresh seeds; split by chunk before calling a trend.
  - Never call a direction on partial data, and never drop an idea early (register it with a trigger).
- ★★★ **fastchess:**
  - Knobs only via `Knobs`; `restart=on`.
  - Never `-log engine=true` with a wrapped engine; a timed engine's stderr goes to `/tmp`, never `/mnt/*`.
  - Pool PGNs as separate args.
- ★★★ **Operations:**
  - Never edit a running queue's script or binaries; build to a separate output; ≤ 3 processes per queue (LIVE SERVER).
  - No side runs while anything timed measures.
  - Never recursive-grep / find the engine tree (name the files).
  - Multi-line Python goes in a scratchpad `.py`; foreground sleep is blocked (use until-loops in background tasks).
  - On "gaming", place `gaming.pause` with the marker "placed by Claude", and remove it on "done".
- ★ **Commits:** by feature, explicit paths, no footer; report the unpushed count at each ship and handoff; push only on the
  owner's say-so.

## ★ LOAD-BEARING OWNER CONTRIBUTIONS (this phase)

- **Asking where the near-miss rule came from** ("a guard … same protections but much more efficiently"). That reframed Stack D
  from "remove it" to "keep the protection, cut the cost". It led to the rescue profile and the rescue set, and B, gen 7.9's
  +36.
- **"Not attached to it"** made removal an equal outcome, so B could be judged on games alone.
- **"What were the exact scores?"** exposed that the 180+1.8 lean rested on 21 cut-short games.
- **"How much have we gained since my last UI games?"** gave the gen-by-gen ledger: +21.9, +0.9, +35.9 since 11-18.
- **"A baseline, then back to real work"** kept the CCRL session a one-off. **"Delay #308 until after the new chat and the UI
  games"** produced this clean handoff point.
