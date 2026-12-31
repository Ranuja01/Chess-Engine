# Checks on the panel's claims (kept by the coordinator; read before you judge)

Checked against our own files and code, and the engines' commits. "Wrong" here means the claim must not carry an argument further.

## PANEL-2 (from our record)
- **Wrong: "a fail high at the root also searches a second move, counted (S2-6), never fixed."** It was fixed: `ROOT_M0_CUT=1`, played alone in #283 (+1.7, 95% -9.8 ... +13.3, no time saved) and shipped in gen 7.8's
  hygiene bundle (`search_engine.cpp`, preset; `BASELINE_PERF.md` 11-26). The counts 5.7 / 9.2 / 24.9% are from before that. What is really missing is the depth: we search the failed pass again at the full depth.
  `ROOT_SEARCH_MODEL.md` has failed aspiration passes at 9 to 14% of the nodes in later builds (36% in the oldest column).
- Right: `ASPIRATION_DELTA` is 500 (half a pawn), and tune block 2 found it flat locally (479 to 500).
- Partly right: continuation history in the reference form played +7.3 (95% -4.2 ... +18.8) in #351. Its reductions' history term **was** re-fitted for it (3374 / 5461); only the ordering weights were borrowed values.
- Right: ProbCut exists, off, with a margin of 2.2 pawns; no game result on search v2 was found by the coordinator either.
- Right: the losing-capture bar is built (`CAPT_LMR_HIST_BAR`) and set at 16384, the top of the history range, so it never spares a move. Production has the bar at that value on purpose (the form that was played).

## PANEL-3 (what only one engine did)
- Right, Koivisto v9.0 `search.cpp`: reverse futility reads `beta + (depth - (isImproving && !enemyThreats)) * FUTILITY_MARGIN`: a threat cancels the improving step and does not forbid the cut. Threat = a piece attacked by a cheaper one.
  Our `RFP_THREAT_GATE` forbids the whole cut (-5.8 / -30.0). Our improving step (`RFP_IMPROVING_PCT 100`) has no such condition.
- **A second, independent hint from our side:** in tune block 3 both runs moved `RFP_IMPROVING_PCT` down (94.2 and 93.6 from 100, z -1.64 and -1.52), below the rule's bar. A step that is right in most positions and wrong in some would look like that. It
  proves nothing alone.
- Right, Weiss v2.0 `search.c`: `doPruning` is false at the start of each search, so the first iterations run without pruning.
- For item 3 (`FORCED_ALL_NODE`): our 16-byte entry stores the move in 16 bits, and depth, bound, a valid bit and a 5-bit generation; the generation is read only under `TT_REPL_FIX`, which is off (`RECONSTRUCTION-LEVERS-PLAN` section 2), so spare bits exist.

## PANEL-1 (from the histories)
- Right: our own best-measured pair is threats and reverse futility, interaction +62 ± 39 (`OPTIMIZATION_LOG.md`, 10-30).
- Its question "more parts than Berserk at 3131, yet rated below its 2933 start" stands. Our 2870 is an estimate; #366 measures it now. Berserk 3.2.1 (CCRL 40/15 2933, hand-written evaluation) is plain C and could be built as
  a yardstick for depth, nodes and evaluation on the same positions. Not done.

## Corrections from the skeptics, checked
- Koivisto #150 was tested against no improving step at all (its diff replaces `depth` by `depth - (isImproving && !enemyThreats)`), with a network. It does not show that the step fails without its guard.
- The check extension's off arm was played: #286, +2.8 (95% -9.1 ... +14.6). It is not an open item.
- The quiet move's exchange prune has no valid test on record (register: "void, uses the same broken `see()` call as S2-1").

## INVENT-4A (chess and search)
- The tools it names exist: `RescueProfile`, `corrhist_log` / `SV2_CORR_PROBE`, the stand-pat probe, `ENABLE_OTV`, `LMR_RED_CAP`.
- Its open question on idea 1: `EvalEntry` is 8 bytes of key, 4 of value, one `bool`, one byte of padding and the 16-bit lazy part: 7 + 8 = **15 spare bits**, so a 12-bit signature fits with the size unchanged. Whether the evaluation can
  produce it cheaply is still open.
- Its caveat on lazy nodes has a number: 33 to 57% of reverse futility's returns are lazy estimates (register S2-9), and those never compute king safety.

## WEAK-SPOTS-ACROSS-ENGINES
- Right, in our code: the king-danger curve is `MAX u² / (u² + HALF²)` with MAX 5315, HALF 772, after an onset of 450; Stockfish 11's is `u² / 4096` with no limit. Safe rook check 1080 and queen check 780 there.
- Right, in our code: the endgame scale is full from two pawns of the leader (`64 - 37 + 34 × pawns`, at most 64), rises with one minor each, and doubles in pawn endings (`POT_V2_WIN_PAWNEND 64`).
- Open: no trace of Stockfish 11 exists yet for game 70, and no term dump for games 64 and 68.

## The histories
- BERSERK: CCRL 40/15 2933 for 3.2.1 (2021-03-30) and 3294 for 4.5.1 (2021-07-22), from its own README tables. The hand-written evaluation was in all of these.
- KOIVISTO: #150 (improving in reverse futility, only without an enemy threat, +10.4 and +6.0) and #48 ("both individual ideas seem to loose, while together they gain", +2.4 and +6.9) are as quoted.
- WEISS: stored score as eval +10.8 ± 6.9 short, +12.1 ± 6.8 long, with a hand-written evaluation. No network file at its last commit.
- ETHEREAL 1b2726a: reducing poor captures more and skipping fewer of them passed only a non-regression test against the reductions alone (+0.6 ± 1.3 over 96,920 games): evidence that it does no harm, not that it gains.
