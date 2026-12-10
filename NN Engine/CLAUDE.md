# Chess Engine (C++) — Claude Code Instructions

**This file holds only what must be known BEFORE acting.** Everything else is a pointer, so it is read
on demand rather than loaded every session.

📂 **Before reading or writing any doc in `dev_notes/`, read [`dev_notes/README.md`](dev_notes/README.md) first.** It explains
the layout (`current/` = how the engine is now, `active/` = the arc in progress, `reference/` = other engines, `archive/` =
history only), indexes every file with its created / last-updated dates, and says where new docs go.

| you need | read |
| --- | --- |
| file map · data flow · what the search already has · symmetry defect shapes · triangulation | [`dev_notes/current/ENGINE-ORIENTATION.md`](dev_notes/current/ENGINE-ORIENTATION.md) |
| which probe exists (~200 of them) | [`dev_notes/current/DIAGNOSTICS-TOOLKIT.md`](dev_notes/current/DIAGNOSTICS-TOOLKIT.md) |
| **what a probe can RESOLVE and how it LIES** | [`dev_notes/current/INSTRUMENT-MAP.md`](dev_notes/current/INSTRUMENT-MAP.md) |
| has this been tried, and was it RESOLVED or just UNREADABLE | memory `KNOWLEDGE-MAP.md` (all 274) — or the `record-check` agent |
| where the program stands today | [`dev_notes/active/SESSION-HANDOFF-2026-11-29.md`](dev_notes/active/SESSION-HANDOFF-2026-11-29.md) → memory `state-2026-11-06-retune-arm-s` (top entries) |
| the ship record | [`dev_notes/current/OPTIMIZATION_LOG.md`](dev_notes/current/OPTIMIZATION_LOG.md) |

## Scope

This repo is a large, loosely-organized hobby project and **most of it is inactive**. All active work lives
in `NN Engine/`. Despite the name the current engine is **not** the neural-network engine the directory was
built for — it is a (mostly) standalone **C++ engine** driven through a Cython entry point, compiled under
WSL. The older NN engine and the rest of the repo are legacy. **Default assumption:** work concerns the C++
files in the orientation doc's file map; anything outside that set — flag it, don't silently touch it.

🎯 **Roadmap:** strongest single-threaded **hand-written** eval first, then train our own NN from it — now
validated numerically, since SF11 (purely hand-written) reaches ~90% of a modern classical eval's gain.
⚠️ The owner does not want an SF clone: **strength while staying distinctive.** Ours with no SF analogue —
the attacking-layer heat map, `ovd_imbalance`, `approximate_capture_gains`, latent bishop/rook activity, the
multiplicative passer R, `piece_value_boost`, `EG_EXIST_*`, material-as-realizability-conditioner.

---

## Build & run (WSL)

Everything compiles and runs under **WSL** (Anaconda `base` env), from this directory:

```bash
cd "/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine/"
python setupAI.py build_ext --inplace     # compile Cython + C++ → ChessAI*.so
python ChessUI/chess_ui_v2.py             # playable UI (pygame)
bash selfplay/play_ui.sh [KNOB=V ...]     # the same UI, every game saved to ui_games/ui_games.pgn with its build
python main.py                            # isolated single-position test
```

- To test a position with `main.py`, edit the `chess.Board("...")` FEN near [main.py:31](main.py#L31).
- `setupAI.py` uses `-Ofast -march=native -flto -fopenmp -mpopcnt -mbmi2`, C++20, `-fno-rtti`. The `.so` is
  **machine-specific**. ☠️ **Do not hand-optimize against `-Ofast -flto`** — and note that adding code at
  all can move NPS by tens of percent through layout alone.
- `main.py` loads two keras models at startup only because the `ChessAI` constructor requires them.

🚨 **BASELINE — reverify every build (2026-11-03):** **v2 gen 6.5 `252 / 36,960,934 / EBF 3.813`** (gen 6.4 + seven search correctness
fixes; `FIX_MAX_NULL=0,NULL_NPM_GUARD=0,FIX_MATE_50=0,FIX_HALFMOVE=0,FIX_REP_KEY=0,FIX_KILLER_SPLICE=0,FIX_MATE_GATE=0` → gen 6.4
`249 / 36,991,901 / EBF 3.903`). Gen 6.4 = gen 6.3 + threats in eval mg 50 /
eg 100 + `RFP_MARGIN` 600; `THREAT_V2_PCT=0 RFP_MARGIN=1000` → gen 6.3 `256 / 42,263,170`; + `THREAT_ORDER_W=0` → gen 6.2 / gen 6
`257 / 46,196,950`; full chain in memory `baseline-fingerprints-register`). Gen 6 = `257 / 46,196,950 / EBF 3.922` (gen 5 + speed batches 2-6, the
depth-cap crash fix, EVAL_CACHE_FORM 2, TT 2^22 / eval-q-movegen 2^20; `V2_SHIP_GEN=5` → gen 5 `258 / 47,689,586 / 3.926`; gen 4 =
`258 / 47,689,413 / STS 2115`). The production UCI binary is the **PGO build** (OPTIMIZATION_LOG 2026-10-24).
and the v1 control below; full table `dev_notes/current/BASELINE_PERF.md` §v2. v1 control: `250 / 35,310,778 / EBF 3.784 / STS 1796` · quiet **249,014**
(marginal EBF 1.914) · depth@1s **12** · STS d8 **1676**. NPS 450,201 is the **LIGHTNING** mean
(LONG_FORMAT ~386k). Canonical byte-identity command: `MAX_DEPTH=10 USE_OPENING_BOOK=0 PRESET=LONG_FORMAT`
— without `LONG_FORMAT` hard positions time-abort and node counts become machine-load dependent.
(That line is the frozen **v1** control, `EVAL_ARM=0`.)

🏆 **v2 IS THE ENGINE; v1 IS THE LEGACY CONTROL (2026-10-19).** At equal time v2 gen 4 beats v1 by ≈ +170-200 Elo (fastchess,
st=1 +170 / 155 g, 60+0.6 +199 / 300 g — OPTIMIZATION_LOG 10-19). v1 stays the Cython path's no-env default ONLY so the
fingerprint scripts keep working; every new measurement, the UI and the UCI binary (default `V2_PRESET=shipped`) use v2.
**The engine is AlphaUX** ("NN Engine" is only this folder's name). **Native UCI binary:** `selfplay/build_uci.sh` →
`build_uci/chess_engine_uci` = **gen 7.11** (2026-12-09, PGO `chess_engine_uci_g711pgo`; id "AlphaUX (v2 gen 7.11)") = gen 7.10 +
`LMR_FRAC 2` + the first search block tune (`RFP_MARGIN 570, LMP_BASE 2, STATSCORE_OFFSET 422, HISTORY_BONUS_SCALE 109`):
self-play +33.5 vs gen 7.10 at 10+0.1 (95% +21.9 … +45.1), +32.8 at 40+0.4, SF18 + SF1.1 pooled +0.07 pp (z +0.04); bench
**252 / 23,695,629 / EBF 3.708** (pinned bench time −20.8%); `LMR_FRAC=0,RFP_MARGIN=600,LMP_BASE=1,STATSCORE_OFFSET=0,
HISTORY_BONUS_SCALE=100` = gen 7.10; backup `g710pgo`. Gen 7.10 (2026-11-30, PGO `chess_engine_uci_g710pgo`; id "AlphaUX (v2 gen 7.10)") = gen 7.9 +
the lone-minor fix (`POT_V2_CAP_LAST 1, POT_V2_WIN_LONEMINOR -64`: a side ahead with no pawns, no rook or queen and at most one
minor scales to a draw, and the caps act after the confidence cells); a hygiene ship: 2,000 g +4.9 vs gen 7.9 (z +0.90), SF18 +
SF1.1 pooled −0.30 pp (z −0.19), lone-minor starts +9.6; bench **254 / 29,326,268 / EBF 3.735**;
`POT_V2_CAP_LAST=0,POT_V2_WIN_LONEMINOR=0` = gen 7.9; backup `g79pgo`. Gen 7.9 (2026-11-29, PGO `chess_engine_uci_g79pgo`;
id "AlphaUX (v2 gen 7.9)") = gen 7.8 +
S5 Stack D form B (`LMR_RED_CAP 2, VERIFY_MARGIN 0`: no reduced scout loses more than 2 plies, no near-miss re-search);
2,000 g +35.9 vs gen 7.8 (95% +24.3 … +47.6), SF18 + SF1.1 pooled +4.73 pp (z +2.97); bench **254 / 29,326,311 / EBF 3.735**,
pinned bench time −9.4%; `LMR_RED_CAP=0,VERIFY_MARGIN=16000` = gen 7.8; backup `g78pgo`. Gen 7.8 (2026-11-26, PGO
`chess_engine_uci_g78pgo`; id "AlphaUX (v2 gen 7.8)") = gen 7.7 +
the phase H hygiene bundle (`SV2_FUT_BOUND 1, ROOT_M0_CUT 1, DECAY_FIX 3, QPREC_FIX 3, HYG_FIX 31, PS_SCOUT_FIX 1,
PS_TT_PROBE_FIX 1, PS_TT_FLAG_FIX 1, PV_FIX 3`) + the TM iteration cap (`TM_ITER_CAP 300, TM_ITER_FLOOR 100`, clock games only);
2,000 g +0.9 vs gen 7.7 (z +0.15), SF18 + SF1.1 pooled +1.60 pp (z +1.00): a correctness ship, not an Elo ship; bench
**249 / 36,084,605 / EBF 3.795** (the EBF rise is the metric's exit-depth artifact, +0.45% nodes); all eleven at 0 = gen 7.7;
backup `g77pgo`. Gen 7.7 (2026-11-19, PGO `chess_engine_uci_g77pgo`; id "AlphaUX (v2 gen 7.7)") = gen 7.6 +
`ENABLE_QSTANDPAT_SEED` (qsearch seeds its best with the stand-pat eval, so an all-pruned node no longer returns a mate; 2,000 g
+21.9 vs gen 7.6, SF18 z +2.26) + `SORT_KEYED 1` (result-identical, −1.1% bench time); bench **254 / 35,922,538 / EBF 3.670**;
`ENABLE_QSTANDPAT_SEED=0` = gen 7.6; backup `g76pgo`. ☠️ **Third ship judge = Stockfish 1.1 (node-limited), not Mediocre** (owner
11-19). Gen 7.6 (2026-11-17, PGO `chess_engine_uci_g76pgo`; id "AlphaUX (v2 gen 7.6)") = gen 7.5 +
`SV2_VERIFY_PROMOTE 1` (a shallower verify that crosses the node's bound is settled by one full-depth search; 2,001 g +18.1 vs
gen 7.5, SF18 z +0.90, Mediocre +1.17 pp); bench **246 / 35,138,434 / EBF 3.698**; `SV2_VERIFY_PROMOTE=0` = gen 7.5; backup
`g75pgo`. Gen 7.5 (2026-11-16, PGO `chess_engine_uci_g75pgo`; id "AlphaUX (v2 gen 7.5)") = gen 7.4 +
C2c `FIX_RESEARCH 1, FIX_MIN_SCOUT 1, FIX_MIN_RD1 1` (the two halves of the search made symmetric: a reduced move that beats the
bound is re-searched at full depth on both sides, the minimizer scouts at its own bound, no minimizer-only full window at rd 1;
2,000 g +76.4 vs gen 7.4, SF18 z +6.07, Mediocre +7.0 pp) + the result-identical eval speed preset `EVAL_MAT_CACHE 1, EVAL_FAST 31`;
bench **252 / 35,235,460 / EBF 3.701**; the three FIX at 0 = gen 7.4; backup `g74pgo` (gen 7.4 as it played; `g74epgo` = gen 7.4 +
speed). Gen 7.4 (2026-11-15, PGO `chess_engine_uci_g74pgo`; id "AlphaUX (v2 gen 7.4)") = gen 7.3 +
`SV2_VERIFY_DEEPER 1` (search v2 skips a near-miss re-search shallower than the move's first search, so a shallower score no
longer replaces a deeper one; 2,001 g +38.4 vs gen 7.3; bench **250 / 37,320,382 / EBF 3.743**; `SV2_VERIFY_DEEPER=0` = gen 7.3;
backup `g73spgo`). Gen 7.3 (2026-11-12, PGO; id "AlphaUX (v2 gen 7.3)"), from 11-14 `chess_engine_uci_g73spgo`
(`SEARCH_ARM 1` in the shipped preset: plies 1 and below run search v2's `sv2::negamax`; same moves and fingerprints; 2,000 g
+15.8 vs `g73fpgo`; `SEARCH_ARM=0` = the previous interior; backup `g73fpgo`), before that, from 11-13, the speed build
`chess_engine_uci_g73fpgo` (`MOVEGEN_FAST 1` in the shipped preset: same moves and fingerprints, −2.1% pinned bench time;
`MOVEGEN_FAST=0` = the first build's path; first build kept as `chess_engine_uci_g73pgo`) = gen 7.2 +
`SEE_PER_MOVE 3` (a capture's exchange value as the move's own in capture ordering and the qsearch filter; bench **249 / 37,279,382 /
EBF 3.758**; `SEE_PER_MOVE=0` = gen 7.2; backup `chess_engine_uci_g72pgo`). Gen 7.2 (2026-11-11, PGO; id "AlphaUX (v2 gen 7.2)") = gen 7.1 +
`MOPUP_V2 100` (bare-king technique value) + no resignation with a lone king against no pawns (bench **247 / 39,861,964 / EBF
3.762**; `MOPUP_V2=0` = gen 7.1; backup `chess_engine_uci_g71pgo`). Gen 7.1 (2026-11-09, PGO; id "AlphaUX (v2 gen 7.1)") = gen 7 + lazy
eval keep_gate (`LAZY_V2 7, LAZY_V2_KEEP 1, LAZY_V2_GATE 3` in the shipped preset; bench **247 / 39,852,210 / EBF 3.762**;
`LAZY_V2=0` = gen 7; watch list in `dev_notes/current/LAZY-EVAL.md` §7; backup `chess_engine_uci_g7pgo`). Gen 7 (2026-11-07, PGO;
id "AlphaUX (v2 gen 7)") = gen 6.7 + the big retune's stage 1 tables (`ship_tables_v5.h`, `V2_SHIP_GEN` 7 with refitted piece
values; bench 246 / 36,509,830 / EBF 3.783; `V2_SHIP_GEN=6` = gen 6.7; backup `chess_engine_uci_g67pgo`). Gen 6.7 (2026-11-05, PGO; id "AlphaUX (v2 gen 6.7)") = gen 6.5 +
`ENABLE_TT_FLAG_FIX` in the shipped preset (bench 251 / 36,859,850 / EBF 3.812; `ENABLE_TT_FLAG_FIX=0` = gen 6.5). Gen 6.6
(2026-11-04, the mate-score bundle `FIX_TT_MATE`, `FIX_MDP`, `ENABLE_NULL_MATE_CLAMP`; not kept, below the SF18 bar) stays as
`chess_engine_uci_g66pgo`; the three at 1 turn it back on (bench 249 / 38,002,371 with the flag fix). Gen 6.5 (2026-11-03, PGO; backup of 6.4
`chess_engine_uci_g64pgo`; its last build `chess_engine_uci_f15pgo`) = gen 6.4 + seven search correctness fixes (OPTIMIZATION_LOG 11-03), built with speed batches 7 + 8 on (result-identical, same
fingerprints), and since 11-04 without the toolchain's security hardening (F15, `build_uci.sh` default; `HARDEN=1` keeps it; v2
identical, the UCI binary's v1 bench reads 35,310,775): production == `chess_engine_uci_f15pgo`; with hardening
`chess_engine_uci_g65b8pgo`, without batch 8 `chess_engine_uci_g65fpgo`, without either `chess_engine_uci_g65pgo`. Gen 6.4 = gen 6.3 (threat-aware quiet ordering) + threats in eval + `RFP_MARGIN` 600, on top of gen 6.2: gen 6.1 (2026-10-25: gen 6 + the time
manager's `TM_MODE=1` clock rule) + TM arm E as defaults (`TM_START=175 TM_SINGLE=1 TM_SCALE=7 TM_NORM=95 TM_OPT_PLY=1`, clock
games only). Gen 6.1 behaviour: `Knobs TM_START=0,TM_SINGLE=0,TM_SCALE=0,TM_NORM=100,TM_OPT_PLY=0` (backup binary
`chess_engine_uci_g61pgo`); `Knobs TM_MODE=0` = the pre-6.1 clock rule. Verify with `bench` (== 252 / 23,695,629 for gen 7.11; 254 / 29,326,268 for gen 7.10; 254 / 29,326,311 for gen 7.9; 249 / 36,084,605 for gen 7.8; 254 / 35,922,538 for gen 7.7; 246 / 35,138,434 for gen 7.6; 252 / 35,235,460 for gen 7.5; 250 / 37,320,382 for gen 7.4; 249 / 37,279,382 for gen 7.3; 247 / 39,861,964 for gen 7.2; 247 / 39,852,210 for gen 7.1; 246 / 36,509,830 for gen 7; 251 / 36,859,850 for gen 6.7; the UCI v1
bench wobbles 35,310,775-778 from run to run) —
memory `uci-binary-and-fastchess`. ☠️ Knobs in fastchess ONLY via `option.Knobs=NAME=V,NAME=V` (undeclared `Knob_*` are silently
dropped — every 10-19…10-22 `Knob_` match was void); assert 0 "doesn't have option" warnings. Anything TIMED (vs other engines,
time-sensitive A/Bs) goes through the binary; the Cython path is for fixed-depth / node-limited diagnostics.

🚨 **v2 — two presets, know which one you are on** (`EVAL_ARM=1` alone is a skeleton — always use a preset):
- `V2_PRESET=shipped` = the **OFFICIAL ship** (**gen 6**, 2026-10-24: `257 / 46,196,950 / 3.922`; gen 5, 2026-10-21 = gen 4 + search correctness `FIX_DRAW_EXIT=1 FIX_QS_CHECK=1`,
  set only in the v2 block; gen 4 = gen 3 + C64 `POT_V2_WIN_PAWNEND=64 POT_V2_WIN_ONEMINOR=16`): **`258 / 47,689,586 / 3.926`**. The UI
  default; the baseline any ship is judged against. `V2_SHIP_GEN=4` restores gen 4 exactly (`258 / 47,689,413`); `=3` gen 3
  (`259 / 47,869,841 / 3.927`); `=2` / `=1` the older gens.
- `V2_PRESET=candidate` = the **DEVELOPMENT BASE** ("lazy ship", owner 2026-10-18): the ship + the narrow-item pool. **Pool EMPTY**
  since C64 moved into gen 4 ⇒ `candidate == shipped` (same fingerprint) until the next item enters. Test NEW items on top of
  `candidate`; bundles carry the pool; revoke a pool item on any sign of harm. Pool + evidence: `dev_notes/current/EVAL-V2-CURRENT-CONFIG.md` §0.
- Game venues that start from FEN endgame positions need `USE_OPENING_BOOK=0` (the book holds endgame positions).

### The ONLY prompt-free invocation form

Unattended calls MUST auto-approve or they hang on a prompt. The `.claude/settings.local.json` allowlist is
a **prefix match**: `wsl.exe -e bash -lc "bash '<abs overnight_runner.sh>'` followed by `*`.

- ✅ **Auto-approved** — begins verbatim with:
  `wsl.exe -e bash -lc "bash '/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine/selfplay/overnight_runner.sh' <sub> <args…>"`
  The trailing `*` also covers `KEY=VALUE` knobs after the sub **and** a trailing
  `… 2>&1 | grep … >> '<literal path>'`.
- ❌ **Prompts (hangs)** — anything not starting with `bash '<runner>'` right after `-lc "`: a leading
  `R='…';`/`cd`/`export` wrapper, `wsl.exe bash -c` (missing `-e`/`-lc`), or raw commands (`pgrep`,
  `pkill`, `env … python`, `find`, `wsl.exe --shutdown`).

**Rules:** (1) launch **each** run as its own auto-approved call — never chain them in one `R='…'` wrapper;
(2) write paths and knobs **literally** — shell vars expand empty here; (3) read results with the **Read
tool** on the Windows path; (4) never `pgrep`/`pkill` unattended. Adapt step-by-step: launch → Read →
decide → launch next.

☠️ **`sts`/`wac` take `<tag>` FIRST, knobs after.** Reversing it is the tag artifact, and the harness
discards the guard's output — it fails **silently**.
☠️ **conc ≤4 · never `nohup` (it orphans the job and a relaunch double-books cores → OOM) · never rebuild
while a job runs · never `| tail` a long run** (output buffers until exit, so a crash is indistinguishable
from a slow run — this once cost 47 minutes waiting on a dead job).
⚠️ **RAM, not cores, is the binding constraint** — cap ~2 engine-loading runs.
⚠️ The owner games ~9pm–midnight and weekend afternoons: **fixed-depth work is safe then, timed work is
not**, and machine suspend corrupts fixed-time games.

**Waiting on long runs — do NOT use `ScheduleWakeup` to poll**; it is unreliable here. Launch as a
**background task** and wait for the harness's completion notification. For a mid-run read, `Read` the
task's output file.

📦 **ROUTINE — keep `selfplay/games/` small** (it lives inside OneDrive on a near-full C:). At each session handoff, or
whenever C: free space is under ~40 GB, check `df -h /mnt/c` and the folder's size. If it has grown past ~10 GB, archive
match folders older than ~2 weeks with `selfplay/archive_games.ps1 -Before <date>` (one verified `.tar.zst` per tag on
`E:\chess_data\archive\games\`, `manifest.csv` alongside; summaries stay in place; idle priority; never while a queue
writes into `selfplay/games/`). Restore one tag: `tar.exe -xf E:\chess_data\archive\games\<tag>.tar.zst -C selfplay\games`.
One command covers the routine and OneDrive's health: `powershell -NoProfile -ExecutionPolicy Bypass -File selfplay\machine_health.ps1 -Games`
(disk space, OneDrive file sync running, the Lists-sync log loop not back, OneDrive logs under 2 GB, `selfplay\games` size;
exit code = number of alerts; drop `-Games` while a queue times anything).
Index of every match: `selfplay/GAMES-INDEX.csv`. First run 2026-10-18 (1,391 tags, ~22 GB).

---

## 🚨 NEVER USE A SHELL TO READ — it prompts, and a prompt BLOCKS THE QUEUE

Read / Grep / Glob never prompt. Any shell invocation that is not the exact allowlisted runner prefix does,
and while the owner is asleep that stalls every job behind it. One careless read can cost an overnight block.

| need | ✅ use | ❌ never |
|---|---|---|
| read a file or task output | **Read** | `cat`, `tail`, `pyrun -c "print(open(...))"` |
| search contents | **Grep** | `grep`, `rg`, `Select-String` |
| find files | **Glob** | `find`, `ls -R`, `Get-ChildItem -Recurse` |
| file size / existence | **Read it, or don't check** | `Get-Item .Length`, `stat`, `wc` |

☠️ **PowerShell prompts, always.** ☠️ **Multi-line `pyrun -c` prompts** — the allowlist needs a SINGLE-LINE
command; put logic in a `.py` file and run `pyrun diagnostics/<file>.py`.
★ **Before any Bash call, ask: "is this reading something?" If yes, it is the wrong tool.**

---

## 🚨 Three pre-flight checks — run the check, don't rely on care

All three recurred in one 2026-08-08 session *after* two were already written down. Memory:
`three-recurring-self-check-failures`.

**1. Before concluding anything from a code fragment, prove it EXECUTES at defaults.** Check the enclosing
branch, the gate, and the phase. Removing a queen "proved the queen was involved" when it actually pushed
`phase_score` past the endgame threshold and switched *evaluators*; a `forward_mask` fix landed behind
`ENABLE_CHEAP_BISHOP_COMPLEX` and changed **0 of 1200 positions**.
✅ Then verify the knob MOVES the engine — **changed-rate, not byte-identity**. A null from a knob you have
not proven live is worthless. ☠️ Byte-identical-to-control is the signature of a **silent fallback**.

**2. To explain WHY a number moved, ABLATE — do not read.** Reading is the best tool for *finding* defects
(5 of 9 symmetry defects came from reading) and unreliable for *explaining measurements*: four such stories
were falsified in one session.
★ **When a violation magnitude is CONSTANT, divide it by the candidate knobs.** 30 mp = rounding ×
`KING_SAFETY_MAG`; 50 = `ROOK_ENEMY_PAWN_PEN`; 85 = `EG_SUPPORT − EG_LATENT`; 24 = 2×`CHEAP_BISHOP_KING`.
Four for four.

**3. Every diagnostic print goes behind the existing flag guard FIRST, `getenv` second.** Use
`if (g_capture_eval_breakdown && std::getenv("X"))` — the flag is false in the search path and
short-circuits the `getenv` away. An unguarded `getenv` in the capture loop cost **7.5% peak NPS** and
inflated run-to-run spread from 0.8% to 6.7%. ☠️ **Byte-identity cannot see this** — node counts were
identical throughout.

## 🚨 Colour symmetry is a SHIP GATE, not a debugging tool

**Any new or modified EVAL term must pass the mirror test before it ships.** `eval(board.mirror())` must
equal `-eval(board)` — mirror flips ranks, swaps colours AND side-to-move, so a correctly implemented
side-to-move term still passes.

```
pyrun diagnostics/_eval_symmetry.py N=800 [TERMS=1] [<your knobs>]
```

Zero Stockfish, seconds, exact. A 2026-08-08 sweep found **eleven** defects and cut violations 74.5% → 1.4%;
**two rode in with game-validated ships**, so winning Elo is no protection, and every constant fitted
afterwards silently absorbs the breakage. Defect shapes and the mirrored-bench rule:
[`dev_notes/current/ENGINE-ORIENTATION.md`](dev_notes/current/ENGINE-ORIENTATION.md).

## 🚨 Diagnostic-harness contamination

Any diagnostic searching MANY positions in ONE process (`run_one` and everything on it — `wac`/`sts`/
`movematch`/the regret rulers) shares the engine's file-scope C++ learning tables ACROSS positions. A fresh
`ChessAI` per FEN does **not** reset them; `get_engine_move` clears only per-ply scratch, so
`historyHeuristics`/`counterMoveHeuristics`/`moveFrequency` bleed ordering from unrelated prior FENs and
silently change the chosen move. Worst at low material. This FAKED an entire "endgame KS hurt".

- `run_one` now calls `ai.clear_search_tables()` per position. Default ON; **`DIAG_NO_CLEAR=1`** opts out
  (pure-timing NPS benches, or to reproduce old numbers).
- **DIAGNOSTIC-ONLY** — the game path never clears, so the shipped engine is byte-unchanged.
- Cost of the bug (contaminated→clean): **STS 1670→1771**. ⇒ **any search-based POSITIONAL/REGRET number
  from before 2026-08-14 is confounded.** Games/SPRT, static-eval diagnostics and byte-id are unaffected —
  but "byte-id cancels" holds only for a LITERAL-identical eval, never for a real-change DELTA.

---

## Before you measure anything — full protocol in `INSTRUMENT-MAP.md` §G

**`record-check`** (tried already? and was it RESOLVED or merely UNREADABLE — the record is ~85 eval
attempts, mostly unresolved nulls) → **`knob-audit`** (live at defaults? ECHOED ≠ WIRED) → **look up the
instrument's resolution and count the resolvable effect BEFORE calling a null** → **measure the null**
(rate-matched neutral arm, per corpus AND per stratum) → **register the prediction** → run.
★ **Cross-set or it didn't happen** — one corpus at +1pp is noise. ★ **Play games after any search
change.** ★ Knobs latch at init ⇒ **one process per setting**.

## 📐 Subsystem model docs — read before changing that subsystem

Each records the measured system, the evidence, and **what would falsify each claim**. Update the doc if you
change the system — a stale model doc is worse than none, because it reads as authoritative. Superseded
claims are struck through and kept, never deleted.

- **Root search → [`dev_notes/current/ROOT_SEARCH_MODEL.md`](dev_notes/current/ROOT_SEARCH_MODEL.md)** — the pre-search, root
  razoring, ply 1 and aspiration as built; what depends on what (measured); how the giants do the same jobs; the register of
  every root configuration tried, each with a re-test trigger. The owner's pre-search and razor stay in the code whatever wins.
- **Judging any search idea against an incumbent → [`dev_notes/current/JUDGING-SEARCH-IDEAS.md`](dev_notes/current/JUDGING-SEARCH-IDEAS.md)**
  — why games mislead when the engine was tuned around the incumbent, and the protocol (complete before comparing, register
  every non-winner with an event trigger, compare finalists only after tuning, never delete the incumbent).
- **Pawns → [`dev_notes/current/PAWN_MODEL.md`](dev_notes/current/PAWN_MODEL.md)** — rank/file tables, chain & wall,
  isolated/backward, passer detection and realizability, the per-pawn clamp, plus a **refutation record**
  (§8a). Check it before re-proposing a killed idea.
- **King safety → [`dev_notes/current/KING_SAFETY_MODEL.md`](dev_notes/current/KING_SAFETY_MODEL.md)** (§4a refutation
  record) and memory `ks-twelve-attempt-history-and-the-channel-law`. ☠️ Additive KS changes are **0-for-11**;
  only subtractive ones have won.
- **Before ANY eval RETUNE →
  [`collinearity-why-the-eval-cannot-be-tuned.md`](dev_notes/current/collinearity-why-the-eval-cannot-be-tuned.md)**
  (v1 code map, archived: `dev_notes/archive/eval/eval-architecture-degeneracy-map.md`). v1's eval was DEGENERATE
  (~30 terms, ~2 signals) — that, not the corpus, is why every v1 retune flattened (the −85.6-Elo fit); v2 was built
  with a 40-column collinearity gate, and the same rules apply to any new term. ★ The fix is STRUCTURAL re-shaping,
  **never ridge** (it resolves collinearity *by* shrinking) and **never removal** (that sheds load-bearing
  terms). ⚠️ **Bounded 09-09:** it does *not* hold for the three heat channels (max r=0.42).
- **To TUNE/VALIDATE eval → the LOW-DEPTH REGRET method, not static corpus fit** (which is anti-correlated
  with Elo). Score our fixed-**d7** search's move by `winpct(SF18_best) − winpct(SF18_of_our_move)` on
  `diagnostics/ks_sets/game_regret_set.csv` (~15k FENs, SF18 multi-PV @d14 cached). ⚠️ Read **win%**, not
  the mean, against a **measured** null band, and replicate on `_v2`. ⚠️ It is a d7 EVAL screen — **blind to
  anything gated at depth ≥6**. Full protocol: `INSTRUMENT-MAP.md` §B.

## Code style

- **Reuse, don't redefine.** Call the existing eval / move-gen / cache / hashing helpers. Define logic once.
- Functions `camelCase` (some eval functions are `snake_case` — follow the neighbouring code); locals,
  globals and struct members `snake_case`; constants `UPPER_SNAKE_CASE`; types `PascalCase`. **Tabs** for
  indentation. `uint64_t` for bitboards; explicit types over `auto`; `constexpr` for compile-time constants.
  `/* ... */` header comments on non-trivial functions; keep the `@author: Ranuja Pinnaduwage` banner.
- **Comments explain *what* and *why*, never *that it was added*.** No `// Phase 7 fix`, `// NEW:`, or
  AI-dialogue comments. Good: `// Skip pinned defenders when scoring captures`.
- **No magic numbers** for eval or search thresholds — use (or add to) the named constants in
  `cpp_bitboard.h` / `search_engine.h`. **In persistent docs cite STABLE symbols**, not line numbers.
- **Hot code.** Eval and move generation run millions of times per search: no heap allocations or logging in
  hot loops; use the existing caches rather than recomputing.
- **New experiment knobs default OFF and byte-identical**, with the rationale and the measured result in the
  comment beside them.
