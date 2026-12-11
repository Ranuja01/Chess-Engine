# Session handoff — 2026-12-10 (gen 7.11 in production; the block 2 tune running; S4's improving arm a finalist)

Written at ~20:00 on 12-10 from the running state log (memory `state-2026-12-10-block2-tune`), OPTIMIZATION_LOG and the queue
scripts. **The state log is newer than this file: read its top entries first.** The previous handoff
(`archive/handoffs/SESSION-HANDOFF-2026-11-29.md`) covers 10-22 to 11-29.

## Since 11-29

- **Two ships.** Gen 7.10 (11-30): a lone minor against pawns scales to a draw (eval, one class). **Gen 7.11 (12-09)**: the
  depth-graded reduction `LMR_FRAC 2` plus the four levers both block 1B SPSA runs agreed on; **+33.5 at 10+0.1, +32.8 at
  40+0.4**, the judges level. Bench 252 / 23,695,629 / EBF 3.708. Detail: OPTIMIZATION_LOG 12-09, `current/SEARCH-V2.md` §6.
- **Absolute strength:** gen 7.11 ≈ **2805 CCRL 40/15** against Stockfish 1.1 at 60+0.6 (#321), up from gen 7.8's ≈ 2755 (#304).
  `current/REFERENCE-BENCH-LADDER.md`.
- **New instruments:** the equal-work WAC / STS ladder and per-arm screens inside a tune pause
  (`selfplay/_ladder_equal_work.sh`, `selfplay/_arm_screen.sh`); the SPSA pipeline (`selfplay/spsa_uci.py`, `spsa_progress.py`,
  `spsa_agree.py`); the SF1.1 crash guard. Rows in `current/DIAGNOSTICS-TOOLKIT.md` and `current/INSTRUMENT-MAP.md`.
- **The tactical-efficiency study against SF1.1** (`active/TACTICAL-EFFICIENCY-VS-SF1.1-2026-12-03.md`): single-reply extension and
  the null-search mate threat built and read null alone (both off, with partner triggers).
- **S4, the node-entry eval and its consumers** (`active/S4-NODE-EVAL-AUDIT-2026-11-13.md`, 12-10 entries): F1 parked (#320, #323);
  the null-move ply gates stay (#324); root A3 and A5 screened and parked (#325, ROOT_SEARCH_MODEL); reverse futility's error
  rate measured (#327, #328); **arm ie** (`RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1`) **+8.3 (95% −3.1 … +19.8) over 2,000 g,
  neutral, a finalist** (#332); the late-move-pruning band count passed (#333: moves a halved threshold prunes beat alpha 0.46%
  at not-improving nodes) ⇒ `LMP_NOTIMP_CUT` built (default 0); arm iel = ie + cut 50 read −16% nodes, time 0.919, WAC +21, but
  STS −127 summed over the three budgets (#334), short of the games bar. `_queue_335.sh` is written and **not launched**.
- **The docs cleanup** (a separate chat, 12-10; `active/DOCS-CLEANUP-2026-12-10.md`): NN Engine/CLAUDE.md cut to rules and
  pointers, path-scoped rules in `.claude/rules/`, memory turned into pointers to dev_notes, `history/` for the owner's record of
  decisions, and the new `current/SEARCH-V2.md`.

## Running at handoff

- **#326, the block 2 SPSA tune**: five levers never tuned before (`ASPIRATION_DELTA`, `ASPIRATION_WIDEN_PCT`, `ASPIRATION_MIN_DEPTH`,
  `THREAT_ORDER_W`, `PROTECT_MAX_IDX`), two runs (b2_r1, b2_r2) × 600 points × 8 pairs at 10+0.1 on production `g711pgo`; about
  4-5 days including holds. Log `E:\chess_data\q326.log`; design `active/SEARCH-TUNING-PLAN-2026-12-01.md` §5e. Screens and
  short game queues run inside a tune pause (`E:\chess_data\b2_r1.pause`, lifted by the queue's own trap).
- **While it runs:** nothing under `selfplay/`, `diagnostics/` or `build_uci/` is edited, moved or renamed; the hold files and logs
  in `E:\chess_data\` are left alone; no `wsl --shutdown`, no WSL package update, nothing CPU-heavy beside it.

## First actions in a new chat

1. Read the top of the memory state log, then the tail of `E:\chess_data\q326.log` with the Read tool: is the tune advancing,
   held, or finished? Launch nothing beside a running queue.
2. Fingerprints (fixed-depth, safe at any time), on the installed binary: `bench` → **252 / 23,695,629**, id "AlphaUX (v2 gen
   7.11)"; with `Knobs` = `LMR_FRAC=0,RFP_MARGIN=600,LMP_BASE=1,STATSCORE_OFFSET=0,HISTORY_BONUS_SCALE=100` → 254 / 29,326,268
   (gen 7.10); with `EvalArm 0` → 250 / 35,310,775-778 (v1). The register: `current/BASELINE-FINGERPRINTS-REGISTER.md`.
3. Machine health: `selfplay\machine_health.ps1` (drop `-Games` while a queue times anything).
4. Report the unpushed commit count (28 at writing); pushing is the owner's call.

## Open decisions and threads

- **Is the STS-at-249k loss real?** ie −68, iel −112, the ply-gate arms −59 … −125, while ie played neutral. Next: a second
  positional ruler (the regret sets) on ie and iel before any form change; #335 waits on that.
- **After #326:** `selfplay/spsa_agree.py` on b2_r1 / b2_r2 (the tail-mean fix noted at 12-09 applies), then the verification queue.
- **Triggers to keep in view:** combo4's only open trigger is a reshape cutting nodes per ply ≥ 15% (ie is −5.6%); S3-20's
  trigger fired (gens 7.9 and 7.11 changed the reduction form) and no re-test is recorded.
- **Parked for a free slot:** the game 61 endgame-optimism breakdown; the displaced-king case from games 58 and 60; the owner's
  Meran test position (memory `owner-volatile-meran-test-position`).
- **Docs, after #326:** the comment paths in `diagnostics/` and the older `selfplay/` scripts (leave `_queue_32x` / `_queue_33x`
  alone); sort `selfplay/kp_*fens.txt`; with the owner, the dynamic-lane row before archiving `active/research-2026-10-08/`.

## Where things are

| need | read |
|---|---|
| production build, fingerprints | `current/BASELINE_PERF.md` "CURRENT ENGINE" |
| every ship, newest first | `current/OPTIMIZATION_LOG.md` |
| the search as built | `current/SEARCH-V2.md`; the LMR detail in `current/ENGINE-ORIENTATION.md` |
| the eval as built | `current/EVAL-V2-CURRENT-CONFIG.md` §1a; king safety and pawns: §V of `KING_SAFETY_MODEL.md`, `PAWN_MODEL.md` |
| the search plan and the tuning plan | `active/SEARCH-V2-PLAN-2026-11-10.md`, `active/SEARCH-TUNING-PLAN-2026-12-01.md` |
| parked search items and their triggers | `active/SEARCH-DEFECT-REGISTER-2026-11-18.md`, `current/ROOT_SEARCH_MODEL.md` §5 |
| parked eval items | `current/EVAL-V2-PARKED-REGISTER.md` |
| how to judge a search idea; the ship rule | `current/JUDGING-SEARCH-IDEAS.md` |
