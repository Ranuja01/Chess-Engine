# Docs and Claude-configuration cleanup (started 2026-12-10)

The plan and findings for cleaning up what Claude sessions load (CLAUDE.md, memory, agents, skills) and for bringing
`dev_notes/` up to date. Findings come from a read-only sweep of `current/` and `active/` on 2026-12-10; line numbers are as
of that day. Spot-checked before acting: JUDGING-SEARCH-IDEAS l.48, EVAL-V2-CURRENT-CONFIG l.9 / l.39 / l.250, the
ENGINE-ORIENTATION file map, the "= current" rows in BASELINE_PERF.

## Aim and decisions (owner, 12-10)

The aim is to clean up what each session's context receives, not to take knowledge away from Claude. A lesson lives at
three depths: a one-line rule (memory index, CLAUDE.md), the method and evidence (`current/` docs, memory lesson notes), and
the story (`history/`, the owner's record for write-ups, not required reading).

- `CLAUDE.md` files hold rules and pointers only. The root file is the general guide; `NN Engine/CLAUDE.md` holds the
  working rules. History and per-ship numbers are referenced, not copied (OPTIMIZATION_LOG, BASELINE_PERF).
- `dev_notes` is the canonical record: one kind of fact in one doc, everything else points to it.
- Memory keeps how to work, a short state note and pointers. Logs and registers move to dev_notes whole; nothing is deleted.
- `current/KING_SAFETY_MODEL.md` and `current/PAWN_MODEL.md` are canonical subsystem docs, like `TIME-MANAGER.md`: they get
  rewritten for v2, not archived. `current/` holds two kinds of doc: the engine explained (subsystem docs) and working
  references (logs, registers, instruments).
- `active/owner-cpp-ideas.md` is the owner's idea list and stays. `active/POT-LINE-OPENING-DESIGN-2026-11-12.md` stays (still
  under consideration).
- The project agents default to Opus; Fable only with the owner's yes, per call.
- Commits for this reorganisation are allowed: no footer, only this cleanup's paths, and the owner is told so the two chats
  never commit at the same moment.

## Constraints while SPSA block 2 (#326) runs (from 12-10, about 4-5 days)

From the engine chat: do not edit, move or rename anything under `NN Engine/selfplay/`, `diagnostics/` or `build_uci/`; no
edits to the C++ sources (`search_v2.cpp`, `search_engine.cpp/.h`, `sv2_probe.h`, `uci_main.cpp`), comments included; do not
touch `E:\chess_data\` hold files, logs or PGNs; nothing CPU-heavy and no `wsl --shutdown` (the index refresh is fine).
Re-read these right before writing, never rewrite them from an older copy, and do not move them during the tune: memory
`state-2026-11-06-retune-arm-s.md` and MEMORY.md's CURRENT line, `active/S4-NODE-EVAL-AUDIT-2026-11-13.md`,
`current/ROOT_SEARCH_MODEL.md`, `current/REFERENCE-BENCH-LADDER.md`, `active/SEARCH-TUNING-PLAN-2026-12-01.md`,
OPTIMIZATION_LOG and BASELINE_PERF (at ships).

Facts any reorganisation must keep: gen 7.11 ≈ 2805 CCRL (#321); F1 parked (#320 / #323); the null-move ply gates stay
(#324); A3 and A5 screened (#325); the block 2 tune running (#326).

## Done

- 12-10, steps 1-2: `.claude/agents/` record-check, knob-audit and engine-contrast set to `model: opus` (were `fable`); their
  "never use a shell to read" blocks removed (the agents have no shell tool). The `/eval-tune` skill (June v1 method) retired
  to `archive/eval/eval-tune-skill-2026-06-29.md`.
- 12-10, phase A:
  - The five untracked copies at the `dev_notes/` top level (BASELINE_PERF, DIAGNOSTICS-TOOLKIT, EVAL-V2-PARKED-REGISTER,
    INSTRUMENT-MAP, OPTIMIZATION_LOG; Jun-Sep snapshots of their `current/` versions, which hold everything they held) deleted.
    The 10-27 reorganisation had moved these paths into `current/`; the copies came back afterwards with their old dates,
    most likely restored by OneDrive. If they reappear, that is the cause.
  - `config.json` (fastchess's per-run settings) added to `.gitignore`; the stray copy at the repo root deleted.
  - JUDGING-SEARCH-IDEAS l.24 / l.48 name SF1.1, not Mediocre, and state the ship rule as OPTIMIZATION_LOG does.
  - EVAL-V2-PARKED-REGISTER: the threats row says shipped in gen 6.4.
  - BASELINE_PERF: the gen 7.3-7.7 ledger no longer marks g77pgo "= current"; older sections' rows say "= production then".
  - KING_SAFETY_MODEL and PAWN_MODEL carry a status line (v1 today, v2 rewrite pending).
- 12-10: `dev_notes/history/` (DECISIONS, DIRECTION, TIMELINE), reviewed by the owner and committed.
- 12-10: `NN Engine/graphs/` (an untracked for-fun readout, one page from 08-08) deleted on the owner's word. The
  collinearity doc stays in `current/` with a status line; the degeneracy map moved to `archive/eval/`; NN Engine/CLAUDE.md's
  retune bullet now says v1's eval was degenerate and v2 has the collinearity gate.
- 12-10, phase B1 (closed files that needed no promotion): SESSION-HANDOFF-2026-10-22 → `archive/handoffs/`;
  BUILD-S7-KNOBS, S2-4-INVESTIGATION, SWEEP3-TRIAGE, SWEEP3-S2-1-CHECK-EXTENSION, SWEEP3-S2-5-S2-2,
  SWEEP3-S2-33-EXPLODING-ITERATION, SWEEP3-BUGHUNT-TM-PLY1, SEARCH-CORRECTNESS-ITEMS, SEARCH-CORRECTNESS-PLAN and the
  `research-2026-10-22/` folder → `archive/search/`; LAZY-EVAL-RESEARCH → `archive/speed/`; EVAL-TRANSITION-ITEMS →
  `archive/eval/`. Path references rewritten in dev_notes (OPTIMIZATION_LOG, the defect register, LAZY-EVAL,
  MOVEGEN-AUDIT, movegen-giants, two SWEEP3 files) and memory; bare file names left as they are (each is unique).
- 12-10, phase B2: findings promoted first (an Opus agent, edits reviewed): TIME-MANAGER (the gen 7.8 iteration cap,
  `TM_LOWCLOCK` revoked 11-06, `TM_PARTIAL` parked), the parked register (the POT re-read verdicts A-D; figures checked
  against SEARCH-V2-PLAN §7d), the defect register §4 (combo4, `SV2_SINGLE_REPLY_EXT`, `SV2_NULL_THREAT`, screen 1's
  negatives, N1, F1 and its triggers, the ply gates) and §10 (S3-20 … S3-27 statuses), ENGINE-ORIENTATION (the interior LMR
  at gen 7.11), JUDGING-SEARCH-IDEAS (benches mislead on search). Then moved: TIME-MANAGER-RESEARCH, STACK-D-STAGE2-DESIGN
  and SWEEP3-BUGHUNT-TT-LAZY-ORDERING → `archive/search/`; the POT-REREAD handoff and analysis → `archive/eval/`.
  Kept: SEARCH-TUNING-RESEARCH (part 1 of the tuning plan; archive it with the plan when the tuning programme closes).
  Flags from B2 for the engine work: combo4's trigger named N1 and F1 as partners and both are now stopped or parked, so
  only "an LMR / pruning reshape that cuts nodes per ply by ≥ 15%" is still open; S3-20's trigger has fired (gen 7.9 and
  7.11 changed the reduction form) but no re-test is recorded; ENGINE-ORIENTATION's older line "LMR keys ITERATION depth"
  is out of date (the interior's base keys on remaining depth except in light endgames), noted in the new subsection.

- 12-10, step 4: `NN Engine/CLAUDE.md` rewritten to rules and pointers, 313 → 197 lines (Anthropic's guidance: under 200
  lines per CLAUDE.md, for adherence and context). The gen-by-gen block and its stale baselines are gone (the numbers live in
  BASELINE_PERF "CURRENT ENGINE" and OPTIMIZATION_LOG; **at a ship, update those, not CLAUDE.md**). Detail that only matters
  with certain files moved verbatim into path-scoped rules, which load when matching files are touched:
  `.claude/rules/cpp-code.md` (code style, the `getenv` guard; any C++ / Cython file), `eval-terms.md` (the colour-symmetry
  gate; the eval sources), `diagnostics.md` (harness contamination, the regret method; `diagnostics/`). CLAUDE.md keeps a
  short form of each with a pointer. The KS line now matches the 09-06 audit (~4 resolved negatives, ~7 unresolved nulls).
  Checked: 108 key phrases from the old file all present in the new file or a rule.

## After the tune (#326): path references in frozen files

These are comments only (no script reads or writes the paths); rewrite `dev_notes/active/<name>` to the archive path once
the engine chat releases the files. ☠️ Git Bash `sed -i` strips CRLF: check `git ls-files --eol` first and edit a
CRLF-stored file (e.g. `search_engine.h`) with the Edit tool or WSL tools.
- C++ sources (`search_engine.h/.cpp`, `eval_v2.h`): **done** by the engine chat in `7473566` (12-10).
- `diagnostics/`: `_build_theme_suites.py`, `_fix_firecount.py`, `_lazy_probe_read.py`; B2 adds `_pot_mg_fit.py` and
  `_pot_shadow.py` (POT-REREAD-ANALYSIS, by name).
- `selfplay/`: `_build_s7.sh`, `_iso_s24.sh`, `_side_1121.sh`, `_queue_fc_fixes.sh` and the queue scripts #120, #136-#139,
  #149, #286, #288, #290-#295, #300 (old queues; header comments only); B2 adds #102 (TIME-MANAGER-RESEARCH), #159, #193
  (by name) and #312 (STACK-D-STAGE2-DESIGN). Leave `_queue_32x` / `_queue_33x` alone (the engine chat's current queues).
- `active/owner-cpp-ideas.md` names some of these files by name only (the owner's file; left as is).

## Step 5 progress (memory)

- 12-10: the fingerprint register moved from memory to `current/BASELINE-FINGERPRINTS-REGISTER.md` (memory keeps a pointer).
- 12-10: the engine chat rotated the running state to memory `state-2026-12-10-block2-tune`; the three closed logs
  (`state-2026-11-06-retune-arm-s`, `state-2026-10-24-morning`, `eval-v2-rebuild-state`; 254 KB) moved whole and
  byte-verified to `history/private/` (git-ignored; the logs mix project results with personal notes). Their memory notes
  are now pointers under the same names, so every link still resolves. Rotate the state file at each handoff or past ~30 KB.
- 12-10: MEMORY.md rewritten (owner: "apply it as is"): 19.2 KB → 18.1 KB, 103 lines, every note link kept (199). The
  CURRENT block is pointers only (the engine chat's two lines, kept verbatim); per-ship numbers removed; the ★ ratings gone and
  ☠️ kept on six items; details now in CLAUDE.md shortened. The load cap is 25 KB: when adding a line, fold an older related
  one. Backup of the previous index: the session scratchpad (not kept).
- Optional, not started: 5d (bodies of the 32 notes over 10 KB into dev_notes, lessons kept) and 5e (a memory backup zip
  in `history/private/` at each handoff).

## Sweep findings: `current/`

| doc | state on 12-10 | what is stale |
|---|---|---|
| BASELINE_PERF | partly stale | ledger table stops at gen 7.7 (fixed the marker, rows g78-g711 not added); l.13 static ladder "Last run: gen 6.4" |
| CORPUS-CHARTER | partly stale | the l.59 inventory (09-20) lacks corpus_v3 and the WDL-calibration sets |
| DIAGNOSTICS-TOOLKIT | partly stale | no section after 11-17: `sf11_guard.py`, `spsa_agree.py`, `_arm_screen.sh`, `_ladder_equal_work.sh` missing; l.225-227 point at v1 maps |
| ENGINE-ORIENTATION | stale file map | l.22 "`V2_PRESET=shipped` = gen 4"; no `search_v2.cpp/.h`, `sv2_probe.h`, `ship_tables_v5.h`; l.18 puts the interior search in `search_engine.cpp` |
| EVAL-V2-CURRENT-CONFIG | stale | "Last updated 2026-10-03", "Gen 4 = everything below"; threats listed as parked; nothing on gen 5-7.11 eval changes |
| EVAL-V2-PARKED-REGISTER | current | top sections (09-20) carry no "as of" date |
| EVAL-V2-REBUILD-LOG | closed log | copy the Register of omissions (l.161) and "Carried forward as priors" (l.175) into EVAL-V2-CURRENT-CONFIG, then archive/eval/ |
| INSTRUMENT-MAP | partly stale | no rows for the outside judges (SF18 + SF1.1 pooled, ~±22 Elo), the equal-work ladder, the absolute SF1.1 read |
| JUDGING-SEARCH-IDEAS | fixed 12-10 | — |
| KING_SAFETY_MODEL | v1 | canonical; rewrite for v2 |
| LAZY-EVAL | partly stale | l.4-5 production `g71pgo`; l.11 code locations (the lazy calls are in `search_v2.cpp` now) |
| OPTIMIZATION_LOG | current log | header l.1-3 ("search/cache roadmap", the pre-everything baseline); one 11-02 entry out of order (l.1837) |
| PAWN_MODEL | v1 | canonical; rewrite for v2 |
| REFERENCE-BENCH-LADDER | partly stale (top) | l.63 "v2 shipped" row and l.100 "SF1.1 BEATS v2" superseded by l.336; blocks not in the stated order |
| ROOT_SEARCH_MODEL | partly stale (header) | l.3 "As of 2026-11-13 (gen 7.3)"; A3 / A5 "not yet" (screened by #325). Engine-chat file: update after #325, from that chat or with care |
| SF_HARNESS_INTEROP | superseded | written for the old Python harness and binfmt; keep the `STOCKFISH_PATH` fact in the toolkit, then archive |
| TIME-MANAGER | partly stale | l.3 "gen 6.2"; §5 lacks `TM_ITER_CAP 300` / `TM_ITER_FLOOR 100` (gen 7.8) |
| UCI-BINARY-DESIGN-2026-10-19 | superseded design | as-built facts belong in ENGINE-ORIENTATION; then archive/search/ |
| collinearity-why-the-eval-cannot-be-tuned | method; v1 evidence | kept in current/ with a status line (owner 12-10: still relevant for eval work) |
| eval-architecture-degeneracy-map | v1 code map | moved to archive/eval/ 12-10 (owner agreed), linked from the collinearity doc and the parked register's heat-map row |
| position-bank-schema-2026-07-21 | v1-era tool doc | fold into a toolkit row or archive (whether the bank is still used: not checked) |

The README index dates were stale on 12-10 (regenerated in phase A).

## Sweep findings: `active/`

Open (keep): SEARCH-V2-PLAN (§0b stale at gen 7.5), S4-NODE-EVAL-AUDIT, S5-PRUNING-AUDIT, SEARCH-DEFECT-REGISTER (last item 51,
12-02), SEARCH-TUNING-PLAN, S3-ROOT-AUDIT, S3-ROOT-WITHOUT-PRESEARCH, the latest handoff (11-29, two ships behind),
owner-cpp-ideas, POT-LINE-OPENING-DESIGN. Dormant with triggers: MOVEGEN-AUDIT, S3-MOVE-SOURCE-DESIGN,
TACTICAL-EFFICIENCY-VS-SF1.1.

Closed (move to `archive/<topic>/`, after the promotions below): SESSION-HANDOFF-2026-10-22 (handoffs);
POT-REREAD-HANDOFF and POT-REREAD-ANALYSIS (eval); STACK-D-STAGE2-DESIGN, BUILD-S7-KNOBS, S2-4-INVESTIGATION, the six
SWEEP3 files, SEARCH-CORRECTNESS-ITEMS, SEARCH-CORRECTNESS-PLAN, TIME-MANAGER-RESEARCH (search); LAZY-EVAL-RESEARCH (speed);
EVAL-TRANSITION-ITEMS (eval); SEARCH-TUNING-RESEARCH (search, or keep beside the plan); `research-2026-10-08/` (planning /
eval) and `research-2026-10-22/` (search).

Promote before archiving:
- TIME-MANAGER-RESEARCH → `current/TIME-MANAGER.md` §5 (`TM_ITER_CAP`, `TM_ITER_FLOOR`) and §6 (TM_PARTIAL parked with its
  trigger; `TM_LOWCLOCK` revoked 11-06).
- POT-REREAD-ANALYSIS + SEARCH-V2-PLAN §7c-§7d → a POT row in EVAL-V2-PARKED-REGISTER (A-rep KEEP 1.327; B unresolved; C
  KEEP, thin; D MISS; where each goes), linking POT-LINE-OPENING-DESIGN.
- TACTICAL-EFFICIENCY and the S4 audit's parked items (combo4, `SV2_SINGLE_REPLY_EXT`, `SV2_NULL_THREAT`, N1, F1 and its
  triggers, the ply gates) → SEARCH-DEFECT-REGISTER §4, so the register stays the single search index.
- SWEEP3-BUGHUNT-TT-LAZY-ORDERING → a status for S3-21 … S3-25 in the register.
- STACK-D-STAGE2 → the interior LMR as it stands at gen 7.11, in ENGINE-ORIENTATION or a new search doc.
- SEARCH-TUNING-RESEARCH §1.2-§1.3 → JUDGING-SEARCH-IDEAS §1, if archived.
- Links to rewrite after the moves: `current/LAZY-EVAL.md` l.6, `current/TIME-MANAGER.md` l.5, OPTIMIZATION_LOG l.1101,
  1486, 1533, 1775, 1811, 1835, 2477, the SWEEP3 paths in the register §10, memory notes, scripts and code comments (not
  checked; code and scripts wait for the tune to end).

## Canonical homes (proposed)

| kind of fact | single home |
|---|---|
| current build and fingerprints | `current/BASELINE_PERF.md`, CURRENT ENGINE section |
| ship record | `current/OPTIMIZATION_LOG.md` |
| goals, principles, decisions | `history/` (owner's record); rules distilled in memory |
| instruments and their limits | `current/INSTRUMENT-MAP.md`; probes in `current/DIAGNOSTICS-TOOLKIT.md` |
| search as built | missing: a new `current/` doc (search v2, `SEARCH_ARM`, verify rules, LMR / LMP / statscore) |
| search plan and status | `active/SEARCH-V2-PLAN`, `SEARCH-TUNING-PLAN`; parked search items in `SEARCH-DEFECT-REGISTER` |
| eval as shipped | `current/EVAL-V2-CURRENT-CONFIG.md`, rewritten to gen 7.11 |
| parked eval items | `current/EVAL-V2-PARKED-REGISTER.md` |
| where the work stands | a fresh handoff in `active/` (today only the memory state log is up to date) |
| machine and operations rules | `NN Engine/CLAUDE.md` |

Duplicated today: the build fingerprint in NN Engine/CLAUDE.md (l.53 and l.132 stale), MEMORY.md, the memory fingerprint
register, BASELINE_PERF and OPTIMIZATION_LOG; the ship record in CLAUDE.md l.70-125, BASELINE_PERF and SEARCH-V2-PLAN §0b.

## Remaining

- **Open:** `selfplay/kp_*fens.txt` (untracked; after the tune).
- **Phase B, archive moves:** B1 and B2 done 12-10 (see Done). Left: `active/research-2026-10-08/`. Its
  FINAL-RETUNE-PREPLAN still holds a live plan nobody else records: the DYNAMIC lane (§2.5 and the §2.1 loader rows:
  threats, mobility, space, rook files, reach / longdiag / latent, KPROT and the eg-POT dynamic parts, fitted on the static
  target and each confirmed by a real d10 re-search before games; loaders not yet built; the owner's open question on a
  space eg leg). Next: add one dynamic-lane row to the parked register's focused-eval-arc table (with the owner), consider
  moving its §3 (how the giants tune) to `reference/`, then archive the folder (SEARCH-TRANSITION-PREPLAN → planning,
  POT-DESIGN-PREPLAN and EVAL-NUANCES-VS-GIANTS → eval; the parked register cites EVAL-NUANCES at its l.231).
- **Phase C, writing: done 12-10.**
  - New `current/SEARCH-V2.md`: the layers, a node and a move step by step (knob, shipped value, on or built-but-off),
    qsearch and ordering, the work in progress, every search ship since gen 5.
  - EVAL-V2-CURRENT-CONFIG: a new status block and §1a (every eval change since gen 4); the old status lines moved to an
    "Update history" section at the end; the 09-13 to 09-18 fingerprint rows marked as history.
  - ENGINE-ORIENTATION: the file map (search_v2, sv2_probe, ship_tables_v5, build scripts, nnue not compiled), the two score
    frames, the data flow through the root, ply 1 and v2.
  - KING_SAFETY_MODEL and PAWN_MODEL: a §V "v2 as built" at the top of each; the v1 sections stay below, unchanged.
  - INSTRUMENT-MAP: rows for the outside judges and the absolute SF1.1 read (§A) and the equal-work ladder (§D), plus a dated
    note under the 35% speed bar (gens 7.9 and 7.11 cut ~19% nodes and gained; reduction-shape changes).
  - DIAGNOSTICS-TOOLKIT: a section for 11-17 to 12-10 (`sf11_guard.py`, the equal-work ladder, `_arm_screen.sh`, the SPSA
    tools, the verification builds, the ship template); the subsystem maps marked as archived v1; the deleted `graphs/` noted.
  - `active/SESSION-HANDOFF-2026-12-10.md` written; the 11-29 handoff moved to `archive/handoffs/`.
  - NN Engine/CLAUDE.md pointers updated (198 lines).
  - ⚠️ For the owner: `_arm_screen.sh`'s gate fingerprints are still gen 7.10's (it lives in `selfplay/`, so it waits for #326).
- **Step 4:** `NN Engine/CLAUDE.md` to rules and pointers (drop the gen-by-gen history at l.53-129 and the stale l.132-138;
  keep the third-judge, `option.Knobs` and timed-work rules as bullets; repoint l.274-296 as docs move).
- **Step 5:** memory: move the running state log and the large registers into dev_notes whole (the state log after the tune,
  since the engine chat appends to it); cut MEMORY.md to one-line pointers; lessons stay.
- **Step 6: done 12-10.** No read allowlist was needed: Claude Code's built-in read-only set (`cat`, `ls`, `head`, `tail`,
  `grep`, `wc`, `diff`, `stat`, read-only `git`, …) runs without a prompt (code.claude.com/docs/en/permissions.md). 17 dead
  allow rules removed (14 in `.claude/settings.local.json`, 3 in the owner's user settings; backed up first). The CLAUDE.md
  shell section now lists what does prompt (`43a8d41`). The owner chose not to add a `wsl --shutdown` deny or a `git push`
  ask rule. Note: file-write permission rules match `Edit(path)` only; the remaining `Write(NN Engine/**)` rule is inert.
