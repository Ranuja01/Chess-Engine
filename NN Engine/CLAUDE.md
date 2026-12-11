# Chess Engine (C++) — Claude Code Instructions

**This file holds only what must be known BEFORE acting.** Everything else is a pointer, so it is read
on demand rather than loaded every session. Facts that change with each ship live in `dev_notes/`, never here.
Path-scoped rules in `.claude/rules/` add detail when matching files are touched: `cpp-code.md` (any C++ / Cython file),
`eval-terms.md` (the eval sources), `diagnostics.md` (`diagnostics/`).

📂 **Before reading or writing any doc in `dev_notes/`, read [`dev_notes/README.md`](dev_notes/README.md) first.** It explains
the layout (`current/` = how the engine is now, `active/` = the arc in progress, `reference/` = other engines, `archive/` =
history only, `history/` = the owner's record of decisions), indexes every file with its created / last-updated dates, and
says where new docs go.

| you need | read |
| --- | --- |
| the production build, its bench fingerprint, the previous gen's knob string | [`dev_notes/current/BASELINE_PERF.md`](dev_notes/current/BASELINE_PERF.md) "CURRENT ENGINE" |
| the ship record, newest first | [`dev_notes/current/OPTIMIZATION_LOG.md`](dev_notes/current/OPTIMIZATION_LOG.md) |
| where the work stands today | the latest `SESSION-HANDOFF-*` in [`dev_notes/active/`](dev_notes/active/) and the top of OPTIMIZATION_LOG; the running state log in memory (named in MEMORY.md's CURRENT line) is newer than both |
| file map · data flow · symmetry defect shapes · triangulation | [`dev_notes/current/ENGINE-ORIENTATION.md`](dev_notes/current/ENGINE-ORIENTATION.md) |
| the search as built, part by part (knob, shipped value, on or off) | [`dev_notes/current/SEARCH-V2.md`](dev_notes/current/SEARCH-V2.md) |
| which probe exists | [`dev_notes/current/DIAGNOSTICS-TOOLKIT.md`](dev_notes/current/DIAGNOSTICS-TOOLKIT.md) |
| **what a probe can RESOLVE and how it LIES** | [`dev_notes/current/INSTRUMENT-MAP.md`](dev_notes/current/INSTRUMENT-MAP.md) |
| has this been tried, and was it RESOLVED or just UNREADABLE | the `record-check` agent, or memory `KNOWLEDGE-MAP.md` |
| why a past decision was made (the owner's record; not required reading) | [`dev_notes/history/`](dev_notes/history/) |

## Scope

All active work is the (mostly) standalone **C++ engine** in this folder, driven through a Cython entry point and compiled
under WSL; the older neural-network engine and the rest of the repo are legacy. **Default assumption:** work concerns the
C++ files in the orientation doc's file map; anything outside that set — flag it, don't silently touch it.

🎯 **Roadmap:** strongest single-threaded **hand-written** eval first, then train our own NN from it — now
validated numerically, since SF11 (purely hand-written) reaches ~90% of a modern classical eval's gain.
⚠️ The owner does not want an SF clone: **strength while staying distinctive.** Ours with no SF analogue —
the attacking-layer heat map, `ovd_imbalance`, `approximate_capture_gains`, latent bishop/rook activity, the
multiplicative passer R, `piece_value_boost`, `EG_EXIST_*`, material-as-realizability-conditioner.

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

## The engine today: versions, presets, binaries

Build numbers (gen, bench fingerprint, Elo) change with every ship, so they live in [`BASELINE_PERF.md`](dev_notes/current/BASELINE_PERF.md)
"CURRENT ENGINE" and [`OPTIMIZATION_LOG.md`](dev_notes/current/OPTIMIZATION_LOG.md); at a ship, update those, not this file.

- **v2 is the engine; v1 is the legacy control** (v2 beat v1 by +178 / +199 at equal time, OPTIMIZATION_LOG 10-19/20). v1
  stays the Cython path's no-env default only for the fingerprint scripts. **The engine is AlphaUX** ("NN Engine" is a folder).
- **Production is the PGO build of the native UCI binary** (`selfplay/build_uci.sh` → `build_uci/chess_engine_uci`, id "AlphaUX
  (v2 gen N)"; the previous gen kept as a backup). 🚨 **Verify every build's `bench` against BASELINE_PERF "CURRENT ENGINE"**;
  a ship must show the default bench change (memory `header-default-is-not-the-runtime-default`).
- **Always use a v2 preset** (`EVAL_ARM=1` alone is a skeleton): `V2_PRESET=shipped` = the official ship, the UI default and
  every ship's baseline; `V2_PRESET=candidate` = the ship + the narrow-item pool (test new items on top; bundles carry the pool;
  revoke an item on any sign of harm; pool in `EVAL-V2-CURRENT-CONFIG.md` §0). `V2_SHIP_GEN=<n>` restores an older eval gen.
- **Anything TIMED goes through the binary** (games against other engines, time-sensitive A/Bs); the Cython path is for
  fixed-depth and node-limited diagnostics.
- ☠️ **Knobs in fastchess ONLY via `option.Knobs=NAME=V,NAME=V`.** Undeclared `Knob_*` options are silently dropped (every
  10-19…10-22 `Knob_` match was void); assert 0 "doesn't have option" warnings. Memory `uci-binary-and-fastchess`.
- **Ship judges:** self-play, SF18, and Stockfish 1.1 (node-limited; the third judge since 11-19, not Mediocre). The ship
  rule is in `dev_notes/current/JUDGING-SEARCH-IDEAS.md` and is restated at each ship in OPTIMIZATION_LOG.
- Venues that start from FEN endgame positions need `USE_OPENING_BOOK=0` (the book holds endgame positions).
- The v1 control's byte-identity command on the Cython path is `MAX_DEPTH=10 USE_OPENING_BOOK=0 PRESET=LONG_FORMAT`: without
  `LONG_FORMAT` hard positions time-abort and node counts become machine-load dependent. Its fingerprint is in BASELINE_PERF.

## Unattended runs: the ONLY prompt-free invocation form

Unattended calls MUST auto-approve or they hang on a prompt. The `.claude/settings.local.json` allowlist is a **prefix
match**: ✅ auto-approved only if the call begins verbatim with
`wsl.exe -e bash -lc "bash '/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine/selfplay/overnight_runner.sh' <sub> <args…>"`
(the trailing `*` also covers `KEY=VALUE` knobs after the sub **and** a trailing `… 2>&1 | grep … >> '<literal path>'`).
❌ Everything else prompts and hangs: a leading `R='…';` / `cd` / `export` wrapper, `wsl.exe bash -c` (missing `-e` / `-lc`),
or raw commands (`pgrep`, `pkill`, `env … python`, `find`, `wsl.exe --shutdown`).

**Rules:** (1) launch **each** run as its own auto-approved call — never chain them in one `R='…'` wrapper; (2) write paths
and knobs **literally** — shell vars expand empty here; (3) read results with the **Read tool** on the Windows path; (4) never
`pgrep`/`pkill` unattended. Adapt step-by-step: launch → Read → decide → launch next.

☠️ **`sts`/`wac` take `<tag>` FIRST, knobs after.** Reversing it is the tag artifact, and the harness
discards the guard's output — it fails **silently**.
☠️ **conc ≤4 · never `nohup` (it orphans the job and a relaunch double-books cores → OOM) · never rebuild
while a job runs · never `| tail` a long run** (output buffers until exit, so a crash is indistinguishable
from a slow run — this once cost 47 minutes waiting on a dead job).
⚠️ **RAM, not cores, is the binding constraint** — cap ~2 engine-loading runs.
⚠️ While the owner is using the machine (when: memory `owner-box-schedule`; a hold file may be set), **fixed-depth work
is safe, timed work is not**, and machine suspend corrupts fixed-time games.

**Waiting on long runs — do NOT use `ScheduleWakeup` to poll**; it is unreliable here. Launch as a **background task** and
wait for the harness's completion notification; for a mid-run read, `Read` the task's output file.

📦 **ROUTINE — keep `selfplay/games/` small** (inside OneDrive on a near-full C:). At each session handoff, or when C:
has under ~40 GB free, run `powershell -NoProfile -ExecutionPolicy Bypass -File selfplay\machine_health.ps1 -Games` (disk,
OneDrive sync and logs, the games folder; exit code = number of alerts; drop `-Games` while a queue times anything). Past
~10 GB, archive tags older than ~2 weeks with `selfplay/archive_games.ps1 -Before <date>` (verified `.tar.zst` per tag on
`E:\chess_data\archive\games\`; never while a queue writes there). Restore one tag: `tar.exe -xf
E:\chess_data\archive\games\<tag>.tar.zst -C selfplay\games`. Index of every match: `selfplay/GAMES-INDEX.csv`.

## 🚨 A command that prompts BLOCKS THE QUEUE

An unattended run stalls on any permission prompt until someone answers it. Prefer Read / Grep / Glob for reading (bounded,
searchable, never prompt). Plain Git Bash reads (`cat`, `ls`, `head`, `tail`, `grep`, `wc`, `diff`, `stat`, read-only `git`)
are Claude Code's built-in read-only set and don't prompt either. These DO prompt:

| prompts | instead |
|---|---|
| any PowerShell command | Read / Grep / Glob, or a Git Bash read |
| `wsl.exe …` other than the runner prefix above | a runner subcommand, or Read on the Windows path |
| multi-line `pyrun -c` (the allowlist needs ONE line) | the logic in a `.py` file: `pyrun diagnostics/<file>.py` |
| a chain (`&&`, `;`, `\|`) with any part that writes or isn't read-only; a `>` / `>>` whose target no `Edit` rule allows; `find -exec` / `-delete` | separate calls; write with the Write tool inside `NN Engine/` |

☠️ **Never recursive-grep or `find` the engine tree** (`selfplay/games` holds tens of thousands of OneDrive files; it hangs):
search `dev_notes/` or named files, or use `git grep` (tracked files only).

## 🚨 Three pre-flight checks — run the check, don't rely on care

Each of these has recurred after being written down (memory `three-recurring-self-check-failures`).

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

**3. Every diagnostic print goes behind the existing flag guard FIRST, `getenv` second**
(`if (g_capture_eval_breakdown && std::getenv("X"))`): an unguarded `getenv` in the capture loop cost 7.5% peak NPS,
and byte-identity cannot see it. Detail: `.claude/rules/cpp-code.md`.

## 🚨 Colour symmetry is a SHIP GATE

**Any new or modified EVAL term must pass the mirror test before it ships** (`eval(board.mirror()) == -eval(board)`):
`pyrun diagnostics/_eval_symmetry.py N=800 [TERMS=1] [<your knobs>]`. Winning Elo is no protection: two defects rode in
with game-validated ships. Detail: `.claude/rules/eval-terms.md`.

## 🚨 Diagnostic-harness contamination

Diagnostics that search many positions in one process (`run_one` and everything on it) share the engine's learning
tables across positions; `run_one` clears them per position (`DIAG_NO_CLEAR=1` opts out). **Any search-based
positional / regret number from before 2026-08-14 is confounded.** Detail: `.claude/rules/diagnostics.md`.

## Before you measure anything — full protocol in `INSTRUMENT-MAP.md` §G

**`record-check`** (tried already? and was it RESOLVED or merely UNREADABLE — most of the eval record is
unresolved nulls) → **`knob-audit`** (live at defaults? ECHOED ≠ WIRED) → **look up the
instrument's resolution and count the resolvable effect BEFORE calling a null** → **measure the null**
(rate-matched neutral arm, per corpus AND per stratum) → **register the prediction** → run.
★ **Cross-set or it didn't happen** — one corpus at +1pp is noise. ★ **Play games after any search
change.** ★ Knobs latch at init ⇒ **one process per setting**.

## 📐 Subsystem model docs — read before changing that subsystem

Each records the measured system, the evidence and **what would falsify each claim**. Update it when you change the system
(a stale model doc reads as authoritative); strike superseded claims through, never delete them. All in `dev_notes/current/`:

- **Root search → [`ROOT_SEARCH_MODEL.md`](dev_notes/current/ROOT_SEARCH_MODEL.md)**: the root as built, what depends on what, how
  the giants do it, every root configuration tried with its re-test trigger. The owner's pre-search and razor stay in the code.
- **Judging a search idea against an incumbent → [`JUDGING-SEARCH-IDEAS.md`](dev_notes/current/JUDGING-SEARCH-IDEAS.md)**: why
  games mislead when the engine was tuned around the incumbent; complete before comparing, register every non-winner with a
  trigger, compare finalists only after tuning, never delete the incumbent.
- **Time manager → [`TIME-MANAGER.md`](dev_notes/current/TIME-MANAGER.md)**; **lazy eval → [`LAZY-EVAL.md`](dev_notes/current/LAZY-EVAL.md)**;
  **eval v2 → [`EVAL-V2-CURRENT-CONFIG.md`](dev_notes/current/EVAL-V2-CURRENT-CONFIG.md)** (§1a: every eval change since gen 4)
  and [`EVAL-V2-PARKED-REGISTER.md`](dev_notes/current/EVAL-V2-PARKED-REGISTER.md); **search v2 → [`SEARCH-V2.md`](dev_notes/current/SEARCH-V2.md)**.
- **Pawns → [`PAWN_MODEL.md`](dev_notes/current/PAWN_MODEL.md)** (§V = v2 as built; the rest is v1: tables, chain & wall, passers,
  the per-pawn clamp; §8a refutation record: check it before re-proposing a killed idea).
- **King safety → [`KING_SAFETY_MODEL.md`](dev_notes/current/KING_SAFETY_MODEL.md)** (§V = v2 as built; the rest is v1, with the §4a
  refutation record) and memory `ks-twelve-attempt-history-and-the-channel-law`. No additive KS change has won (subtractive ones have),
  but the 09-06 audit found ~4 resolved negatives and ~7 unresolved nulls, not 11 refutations: read it before ruling either way.
- **Before ANY eval RETUNE → [`collinearity-why-the-eval-cannot-be-tuned.md`](dev_notes/current/collinearity-why-the-eval-cannot-be-tuned.md)**.
  v1's eval was degenerate (~30 terms, ~2 signals; the −85.6-Elo fit); v2 has a 40-column collinearity gate. ★ Fix by
  STRUCTURAL re-shaping, **never ridge** (it resolves collinearity *by* shrinking), **never removal** (that sheds load-bearing
  terms); measure before de-duplicating (the three heat channels were NOT collinear, max r = 0.42).
- **To TUNE/VALIDATE eval → the LOW-DEPTH REGRET method, not static corpus fit** (anti-correlated with Elo): win% against a
  measured null band; a d7 eval screen, blind to anything gated at depth ≥6. `INSTRUMENT-MAP.md` §B; `.claude/rules/diagnostics.md`.

## Code style

In `.claude/rules/cpp-code.md` (loads with any C++ / Cython file): reuse helpers, naming and tabs, no magic numbers, nothing
allocating or logging in hot loops, comments say what and why, new knobs default OFF and byte-identical, the `@author` banner.
In persistent docs, cite STABLE symbols, not line numbers.
