# How Berserk grew (Jay Honnold, C, February 2021 to December 2026)

Reader's report in the format of `README.md` of this folder. Sources: `E:\chess_data\engines\histories\berserk\logs\*.txt` (all of it),
the release trees under `src\<release>\src\`, the `README.md` of each release (rating tables), and three plan documents in the clone
(`repo`, commit d94a269, `docs/plans/`). A hash in brackets is a commit; "4.5.0 `search.c` `Negamax`" is release + file + function.
Test results are quoted as the commit gives them: `Elo ± error`, then the SPRT bounds in square brackets. STC = 8+0.08 or 10+0.1,
LTC = 32+0.32, later 40+0.4 or 60+0.6. One author throughout; a handful of outside commits (build, README).

**Two facts that shape everything below.** (a) Berserk had a hand-written evaluation for only eight months (February to October 2021):
releases 1.0.0 to 5. Release 5 already carries a small king-and-pawn network inside the hand-written evaluation, release 6 (2021-10-17)
is a full network. (b) In 2026 the author put the hand-written evaluation of 4.6.0 under the search of Berserk 14 and released it
as **4.7.0** [1c91413, 2026-04-05]. It is the only tree in the history that pairs the old evaluation with the mature search, and it
was released **without any test** ("No Elo / OpenBench data", `docs/plans/2026-05-24-berserk-4-7-0-release.md`).

## 1. The short version

- **At our rating it had very little.** 3.2.1 is CCRL 40/15 **2933** with a 250-line search (TT cut, TT score as eval, RFP, null
  move, LMP, SEE pruning, check extension, log LMR, killers / counter / history) and a freshly Texel-fitted evaluation. No singular
  extension, IIR, ProbCut, staged picker or continuation history (3.2.1 `search.c`). It was six weeks old.
- **2933 → 3294 took 16 weeks and 151 tested commits**, hand-written evaluation throughout (4.5.1, README of 4.6.0). The
  release-to-release self-play gains are +94.9 (4.2.0, 360 games), +51.2 (4.4.0), +43.1 (4.5.0). There is no ablation, so the
  split between search and evaluation is not known.
- **The largest single steps of that climb**, as tested: packed score + analytic tuner +25.4 [bcb7d9b]; root depth drop on fail
  high +21.6 [e151f22]; skip-quiets LMP +18.8 [f9737ed]; counter-move history +16.5 [ffa2ecf]; space +14.6; queen-check threats
  +14.5; scale by the strong side's pawns +13.7 [227c460]; history with gravity +13.3 [abc6748]; RFP by improving +12.5 [5e149ee];
  history extension +11.3; lazy eval +10.9. All STC point estimates at the stopping bound.
- **Order that worked for one person**: tester in week 2, tuner in week 6 and a from-zero re-fit at once, then search and evaluation
  in alternating month-long blocks, with **the whole evaluation re-fitted in nearly every commit that added a term**.
- **Infrastructure first, then a burst**: the staged picker was followed within three days by three patches that needed it
  (+18.8, +6.4, +5.3); gravity history was followed by four history consumers in two days (+16.5, +8.0, +11.3, +5.0); the threat
  bitboards [c6881cd, no test of their own] fed six later patches. Section 5.
- **Bundles that passed where the parts did not** are stated three times in the log [fadab01, 5f029d6, 48d42e4], and one fix lost
  alone and held only when the mechanism tuned around the bug was removed with it [4146f00].
- **The stored score as the node's eval was there from week 4** (about 2800), depth-gated; dropping the depth gate in 2022 was
  +5.6 / +5.8 [60d36d3]. Correction history came in 2024-26 in seven steps of +1 to +5.5 each; the first did not pass. The raw
  eval goes to the TT, the corrected one to the search. Section 3.4.
- **King danger was never fitted by the Texel run** ("does not include KS", `TUNE_KS 0`); a games-based Bayesian tune gave +0.8
  ± 1.8. The evaluation has no term for an exposed central king beyond shelter tables and castling rights, and its queenless
  endgames rest on three blunt devices: opposite bishops at half with any material, `128 - (8 - pawns)²`, and "pawnless and up by
  at most a bishop → ÷8". Section 3.6. On our two weak spots Berserk offers little to learn from.
- **Things of its own that paid then left**: history extension (+11.3, 19 months), castle extension (+5.4, 3 months), null-move
  threat reduction (+5.1, 6 months), consecutive fail highs (8 months, "not working as intended"). Draw score `2 - (nodes & 3)`
  (+9.2) and the fail-high depth drop stayed.
- **Guards that paid sat on the singular search and on RFP's improving bonus**, not on the plain cuts: seven isolation fixes for
  the exclusion search over 20 months; RFP, LMP, SEE pruning and razoring came in bare. Null-move verification measured -0.7 / -0.2.
- **Late commits still gain by**: SPSA (search +10 at LTC in 2025, the net's last layer +17), correction-history variants,
  reduction-aware depth changes from the static eval of the last two plies [fd4cc59, 17e2cfe], ProbCut details, TT layout (10-byte
  entry, +5 to +10 under hash pressure). From 2022 several patches pass only at the long control and fail at the short one.
- **4.7.0 (2026) is the 2021 evaluation under the 2025 search, released untested and with no search constant retuned.** It is the
  one experiment in this history closest to our plan, and it has no result.

## 2. Timeline

Ratings are the author's own tables in the release READMEs: "CCRL" = CCRL 40/15 single CPU unless "blitz" (CCRL 40/2, written `2'+1"`
in the early tables), "Lars" = a private single-thread list at 15 minutes that the author quotes for every 4.x release. "Self" = the
release commit's own match against the previous release.

| release | date | added | removed | biggest measured items | rating in the log / README |
| --- | --- | --- | --- | --- | --- |
| 1.0.0 | 2021-02-17 | legal move generator, negamax, TT, aspiration windows, qsearch, repetition, MVV-LVA | - | no number | - |
| 1.2.0 to 1.2.2 | 02-19 to 02-21 | null move, delta pruning, PVS, check extension, futility, LMR ("Senpai LMR"), killers, counter move, SEE, SEE pruning | history + butterfly tables taken out one day after they came in [497ee7f] | no number | 1.2.2: CCRL blitz 2160 |
| 2.0.0 | 03-03 | PSQT, mobility, pawn terms, king safety with pawn storm, material draws, history heuristic (back) [664ad94], SEE pruning in qsearch, **own OpenBench instance** [033ddec] | connected-pawn bonus [15bfbf3] | first SPRT in the log: knight endgame value 475, +6.73 ± 5.01 [0, 5] [5eb3c1b] | CCRL blitz 2546; Lars ~2600 |
| 3.0.0 | 03-19 | Ethereal's LMR formula, threats in eval, king safety redone three times (chess22k copy, then quadratic) [a9bb5df, 7fec7cd], **TT score as eval** [3b709a1], LMP + `improving` [c6e4d55, 421ef52], NMP needs non-pawn material | - | NMP reduction up: +12.29 ± 7.46 [0, 5] [abb1e8a]; the rest carries only a bench | Lars 2818 |
| 3.1.0 | 03-22 | piece-on-square array, fifty-move rule, eval stored in TT, PV table | - | no number | - |
| 3.2.0 / 3.2.1 | 03-25 / 03-30 | **Texel tuner** (Adam on numeric gradients, `quiet-labeled.epd`, 725,000 positions) [8a040a2]; "total re-tune from 0s", king safety left out [5aa6862] | - | no number in the commits | 3.2.0: CCRL blitz 2896, Lars 2901. **3.2.1: CCRL 40/15 2933** (2935 in later tables) |
| 3.3.0 | 04-10 | passed-pawn terms, shelter/storm inside king safety, bishop outposts, **singular extension** [b0eea29], history in LMR, lichess positions added to the tuning set [885db71] | "defended pawn" [51666ee], "long defenders" in KS | passer guidance +5.81 ± 4.45 [0, 5] [f8a5c0f] | - |
| 4.0.0 | 04-27 | SMP, TT + history kept between moves, RFP margins tuned, **scale factor** and scaling by the strong side's pawns, IID, KPK bitbase (Cheng's), KRK/KQK, material-only endgame eval, "tactical LMR", time management, **packed mg/eg score + analytic-gradient tuner** [bcb7d9b] | mobility difference in KS, the tunable max phase | packed score + new tuner **+25.41 ± 11.28 [-4, 1]**; scale by pawns +13.72 ± 7.55; tactical LMR +10.21 ± 6.44 | Lars 3027 |
| 4.1.0 | 05-02 | candidate passers, incremental material, pawn-threat bonus, qsearch delta pruning by SEE, pawn hash, history ageing, Syzygy | - | qsearch/delta by SEE +8.16 ± 5.57; Syzygy +8.5 ± 6.8 | CCRL blitz 3117; Lars 3085 |
| 4.2.0 | 05-25 | IIR in place of IID, **ProbCut**, double extension, recapture extension, pinned pieces in KS, TT in qsearch, bad bishop, shelter tune, window and time by fail count, history formula | - ("Phase 128" failed its non-regression test, -2.44 ± 1.80, and was merged all the same [efa304a]) | history formula +13.28 ± 7.20 [abc6748]; shelter tune +10.60 ± 6.66; "another attempt at Beal" = draw score `2 - (nodes & 3)` in place of 0, +9.15 ± 5.66 [5e7dc49] | Self: +94.94 ± 24.59 (360 games). **CCRL 3131**; Lars 3143 |
| 4.3.0 | 07-03 | **staged move generation**, space, **lazy eval**, null-threat reduction, history pruning, king-side-relative PSQT, imbalance table, per-file isolated pawns, passer terms (slider behind, safe advance, square rule), eval stored at once in TT, SEE and KS values tuned with chess-tuning-tools | multi-cut [4c830b0], king-file term, KS square-attack term, rounding in the taper | skip quiets after LMP +18.80 ± 8.57 [f9737ed]; space +14.58 ± 7.47; isolated per file +11.55 ± 6.52; lazy eval +10.90 ± 6.16 STC / +4.17 ± 3.11 LTC | Lars 3248 |
| 4.4.0 | 07-10 | **counter-move history** and follow-up history, history extension, castle extension, counter-history pruning, depth lowered after a fail high at the root, castling-rights bonus, space refinements | history pruning (the first form) [c6505b5], depth limit on LMP | fail-high depth drop **+21.58 ± 8.92** [e151f22]; counter-move history **+16.50 ± 7.92** [ffa2ecf]; qsearch futility floor +11.64 ± 6.54; history extension +11.27 ± 6.46 | Self: +51.19 ± 3.82 (LTC, 10,008 games). CCRL blitz 3316; Lars 3314 (3317) |
| 4.5.0 / 4.5.1 | 07-21 / 07-22 | contempt (static, then by score), queen-check threats, multi-cut back [9ea9dc2], MultiPV, ponder, RFP scaled by `improving`, complexity term, several rook/queen terms, unsupported-passer penalty | check extension limited to depth < 8 | RFP with improving +12.48 ± 6.28 [5e149ee]; queen checks +14.45 ± 8.04; dynamic contempt +9.38 ± 6.05 | Self: +43.13 ± 3.82 (LTC). **4.5.1: CCRL 3294**; Lars 3344 |
| 4.6.0 | 09-18 | Chess960 | - | -0.1 ± 3.2 (20,000 games) | - |
| 5 | 2021-10 (last commit 10-03) | capture ("tactical") history, quiets with bad history skipped below alpha, 200-per-pawn eval scale, king mobility, outside passer vs knight, **pawn network, then king-and-pawn network** [12fa501, ed677f5], mini-batch tuner | history reset per game costs -5.75 ± 4.24 and is taken anyway [a59d294] | king-and-pawn net +20.74 ± 9.63 STC / +8.40 ± 5.35 LTC; pawn net +12.33 / +15.43 | Lars 3371 |
| 6 | 10-17 | **NNUE** [6bd54ef]: -7,547 lines, the whole hand-written evaluation and tuner go | hand-written eval, tuner, pawn hash, KPK | no test in the commit | **CCRL 3327**; blitz 3436 |
| 7 | 11-04 | net trained on own data, king-side-relative inputs, 512 hidden, eval scaling by phase, consecutive-fail-high reduction, more LMR at cut nodes, less LMR for checks | - | king-relative net +16.84 ± 3.27; less LMR for checks +13.94 ± 6.58 | Self: +71.80 ± 4.62 (LTC). CCRL 3387 |
| 8 | 12-05 | NMP returns the null-search score, mirrored inputs, pure-WDL training | skip connections, null-threat reduction [f0a57c8], passed-pawn LMR | NMP score +10.94 ± 5.78; no-memcpy accumulator +15.70 ± 7.05 | CCRL 3399 |
| 8.5 / 8.5.1 | 2022-01-03 | **threats in search** (history indexed by threat) [c6881cd], history pruning again, time management by node share and best-move stability | infinite window above 1000 cp | time management +30.57 ± 10.24 [b7d2298]; cyclic TC fix +36.46 ± 11.83 | CCRL 3422 |
| 9 | 06-14 | razoring, new SEE, king buckets (8), Koivisto's trainer, endgame-specific evals + bitbases, cached accumulator refresh, threat-indexed main history | dynamic contempt [3c40c3b], consecutive fail highs [4146f00], "TT exact" in qsearch | 8 king buckets +16.72 ± 4.86; net on 5B positions +14.19 ± 4.19 | Self: +82.98 ± 5.14 STC, +54.37 ± 2.65 LTC. CCRL 3434 |
| 10 | 10-04 | 16 king buckets, NMP reduces more without threats, PV-move memory in LMR, `improving` from grandparent | history pruning and counter-history pruning [8509541, dd1678c], root delta in LMR, tactical LMR [a7fcf67], 1024 hidden (back to 512 a month later) | 1024-hidden net -11.15 ± 3.94 STC, +7.02 ± 4.22 LTC, then reverted [527334e] | - |
| 11 / 11.1 | 2023-02-17 / 02-20 | search stack, 12-byte TT entry, upcoming-repetition detection, negative extensions, capture LMR, LMR-depth pruning, WDL output, 768 hidden | cornered-bishop code, TT-eval correction in qsearch (out, then back for PV) | apply-updates speedup +12.00 ± 5.56; "Updates" taken at a stated loss of 10 to 15 Elo [58fc09e] | README: CCRL 3433 (1 CPU) |
| 12 / 12.1 | 10-25 / 11-12 | deep net (2x1024-16-32-1, sparse), lazy accumulator, quiet checks in qsearch, eval scaled by the fifty-move counter, 10-byte TT entry, two SPSA tunes, PV depth drop + deeper LMR re-search | ProbCut out and back in three days [d4f70b7, db15c77], recapture extension [9debc6c], **all endgame code** [c0646c5] | SPSA tune -14.12 ± 6.72 STC, +8.74 ± 4.43 LTC [e4a2148] | - |
| 13 | 2024-03-30 | **pawn correction history** [8c72a1d], triple extension, NMP verification, RFP returns (eval+beta)/2, history in qsearch, best-thread voting | - | SPSA +5.07 ± 4.13 | README: CCRL 3480 |
| 14 | tagged 2026-05-24 (code of 2025-06) | continuation correction history, "opponent worsening" in RFP, gravity for corrections, TT replacement by age, SPSA of search and of the net's last layer | grandparent in `improving` [e1d4284] | SPSA of the last net layer **+17.23 ± 5.18** [eef2a8a]; SPSA of search +9.97 ± 3.88 LTC | README: CCRL 3480 (unchanged from 13) |
| 4.7.0 | 2026-05-24 | the 4.6.0 hand-written evaluation under the search of 14 [1c91413] | the network | **not tested** | none |
| after 14 | to 2026-12-28 | new net (threat inputs, pawn-pair inputs, Bullet trainer), non-pawn correction history, corrections shared across threads, stand-pat blended toward beta, ProbCut stores to TT | setjmp out of search | net with game results in stage two +11.67 ± 4.18 | - |

Notes on the table.
- The release order asked for in the task holds by date except that **4.7.0 is last** (2026), not between 4.6.0 and 5, and 14 was
  tagged on the same day.
- Only 3.2.1, 4.2.0 and 4.5.1 of the hand-written line have a CCRL 40/15 single-CPU number: **2933, 3131, 3294**. The author's
  "Lars" list gives a number for every 4.x release; where the two lists can be set side by side it is 32 below (3.2.0 against
  3.2.1), 12 above (4.2.0) and 50 above (4.5.0 against 4.5.1).
- The first network release, 6, is rated only 33 above 4.5.1 on CCRL 40/15 (3327 vs 3294) but 120 above 4.4.0 at blitz (3436 vs 3316).

### 2a. The climb in one view (hand-written evaluation only)

| CCRL 40/15 | release | search it had (code) | evaluation it had (code) |
| --- | --- | --- | --- |
| **2933** | 3.2.1, 6 weeks in | 3.2.1 `search.c` `negamax`, about 250 lines: TT cut, **TT score replaces the static eval when its bound points the right way**, RFP (depth ≤ 6, 85 per ply), null move (R = 3 + d/6 + min((eval-beta)/200, 3)), LMP by `improving`, SEE pruning (quiet -20·d², capture -70·d), check extension, log LMR (+1 non-PV, +1 not improving, -1 killer/counter), killers, counter move, history / butterfly ratio. Qsearch: delta 200, stops at the first SEE-negative capture. **No singular extension, no IIR, no ProbCut, no staged generation, no continuation history, 1 thread, TT cleared every move** | tapered PSQT, mobility tables, pawn terms, outposts, threats, a quadratic king-danger term, material-draw test; **every weight but king safety Texel-fitted from zero** on 725,000 positions a few days before [5aa6862] |
| **3131** | 4.2.0, 14 weeks in | + singular extension with multi-cut return and double extension, IIR, ProbCut, recapture extension, TT kept between moves and written in qsearch, history with gravity, aspiration window and time by fail count, draw-score jitter, Syzygy, SMP | + passers (king proximity, candidates), shelter/storm tables tuned, scale factor (opposite bishops, strong side's pawns), KPK bitbase, KRK/KQK, pawnless-endgame rule, pawn hash, incremental material, bad bishop, pins in king danger; analytic-gradient tuner on a larger set |
| **3294** | 4.5.1, 22 weeks in | + staged move picker, counter-move and follow-up history, history extension, castle extension, null-threat reduction, skip-quiets, counter-history pruning, depth drop on root fail high, RFP by improving, contempt by score, multi-cut back | + space, lazy eval, imbalance table, king-side-relative PSQT, safe checks per piece, queen-check threats, complexity, more passer and rook terms; tuned on lichess + "big3" positions |

From 2933 to 3294 took **16 weeks** (2021-03-30 to 2021-07-21) and 151 commits that carry a test result (30 + 72 + 21 + 28 in the logs of 4.2.0 to 4.5.0). The commits' own gains do not
add up to 360: summing the point estimates of the passed tests of 4.2.0 through 4.5.0 gives well over 500, the usual inflation
of SPRT estimates at the bound they stop on (inference; the release-to-release self-play numbers, +94.9, +51.2 and +43.1 for
4.2.0, 4.4.0 and 4.5.0, are the better guide).

## 3. What came in, by subsystem

### 3.1 Search: cuts at the node

- **Reverse futility.** First form 2021-02-18 "futility pruning" [eee8e1b], no number. 3.2.1: `depth <= 6 && eval - 85*depth >= beta`.
  Margins tuned (a quadratic `RFP[depth]`, 4.0.0 `search.c`) [519c967]; +2.55 ± 1.93 [0, 5] [f86c4b5]. Cleaned to one line, -0.08 ± 1.85
  [-4, 1] [6e54fb0]. **Scaled by `improving`: +12.48 ± 6.28 [-1, 4]** [5e149ee], the largest single RFP step; 4.5.0 form
  `eval - 80*depth + (improving ? 75 : 15) >= beta`. Not after a singular search [80e85dd]. `improving` counts only without opponent
  threats [c6881cd, 8.5]. Depth limit 6 → 9 by release 10 (10 `search.c`). Returns `(eval + beta) / 2`: +5.76 ± 3.43 STC [cd20de8, 13].
  "Opponent worsening" +1.65 ± 1.24 / +1.11 ± 0.90 [899c0be, 14]. Last form (14 `Negamax`): depth ≤ 10, margin 83·d, minus 148 when
  improving and the opponent has no easy capture, minus 25 when the opponent's last move lowered their eval, and **only when there is
  no hash move or the hash move's history is above 10,790**.
- **Null move.** 2021-02-17 [6582227]. Reduction raised: +12.29 ± 7.46 [abb1e8a]. Needs non-pawn material [56a2815]. Small tweak +5.20
  ± 3.82 [9395354]. Returns the null search's score, not beta: +10.94 ± 5.78 [79bdf2c, 8]. Margin by improving +1.58 ± 1.05 [0b1928f],
  simplified out three weeks later [ea4efc2]. One more ply without opponent threats +3.84 / +2.52 [386da56, 10]. Verification search
  "as-is from SF", -0.68 / -0.24 on [-2.5, 0.5] [accb7d6, 13]. Not when the opponent has an easy capture: +4.13 STC, LLR -0.24 at LTC,
  merged for fixed-node data generation [0afe5fa]. Last form: depth ≥ 5 (3 up to release 11, 4 in 12 and 13), `R = 4 + 367·d/1024 +
  min(9·(eval-beta)/1024, 4)`.
- **Null-move threat** (own form): if the null search's reply was a capture, quiets that do not move the captured piece get one more
  ply of LMR: +5.07 ± 3.83 [7560373, 4.3.0]. Removed in 8: "Useless, and maybe even a regression now", +2.12 ± 3.30 on [-5, 0]
  [f0a57c8]. Lifetime six months.
- **ProbCut.** +5.85 ± 4.28 [7808269, 4.2.0]: beta + 110 (after [4020be6]), qsearch first, then depth - 4. Hash-move bug during
  singular search fixed [e1c737b]. Only with an own threat on the board [c6881cd]. Removed "currently worthless" +1.14 / +4.87 on
  [-2.5, 0.5] [d4f70b7, 2023-09-05]; back three days later, -0.15 ± 4.40 STC, **+4.34 ± 3.00 LTC** [db15c77]. In late 2026: its cutoff
  stored in the TT at depth - 3, +3.00 / +1.45 [4dc442f]; SEE threshold = probBeta - eval, +3.11 / +1.85 [3e3c96b].
- **Razoring** came late: +6.02 ± 4.18 / +7.17 ± 4.62 [3a55e56, 9; 2022-01], `depth <= 5 && eval + 200*depth <= alpha` → qsearch,
  return if it fails low. The engine reached CCRL 3422 without it.
- **IID then IIR.** IID [a4525d2, 4.0.0, no number]; replaced by "Ed's IIR" (`depth--` at depth ≥ 4 without a hash move): +6.74 ±
  4.67 [7ba082b]. Off during singular search +3.64 ± 2.93 [b81aa1d]. **Moved before the forward pruning** so the lower depth meets more
  cuts: +2.17 ± 1.53, 79,600 games [9c1b743]. Limited to PV and cut nodes in the "Updates" commit [58fc09e].

### 3.2 Search: per move

- **LMR.** "Senpai LMR" 2021-02-18 → Ethereal's log formula [c94d7d4] → history term [8fbba06, f35db3a +3.11 ± 2.48] → captures
  reduced too ("tactical LMR" +10.21 ± 6.44 [5756ba6]; simplified away 16 months later [a7fcf67]; captures back in LMR +4.53 / +2.79
  [19c3c31, 11]) → killers/counter reduced less [5bc11f4, 09eed09 +6.31] → more at cut nodes +7.18 / +3.06 [45d7df1, 7] → less for
  checks +13.94 ± 6.58 [79747ab, 7] → more for quiets when the hash move is a capture +2.53 / +2.37 [94b30fc] → PV-move memory
  [f05f9dc] → by `ttPv` → by TT depth +2.24 / +3.03 [043a7ca, 13]. Re-search one ply deeper or shallower by how far the reduced
  search beat alpha [fadab01, 291b179]. Last form: `log(d)·log(m)/2.135 + 0.2319`, -8·history/65536, +1 noisy hash move, +2 not
  ttPv, +1 not improving, -2 killer/counter, -1 check, +1 or +2 cut node, -1 if TT depth ≥ depth (14 `Negamax`). In November 2026 the
  history term was found to have been **rounded to whole plies, so any |history| < 8192 did nothing**; now in 1/1024 plies [d7e1f05].
- **Late-move pruning.** `(3 + d²)/2` not improving, `3 + d²` improving from the first form [c6e4d55]; not for checking moves +9.02 ±
  5.87 [d60a23a], then that exemption removed again [48546fb]; **"skip quiets" (stop generating quiets once the count is hit) +18.80
  ± 8.57 [-1, 4]** [f9737ed]: the same rule made cheap by the staged picker. Depth limit removed [75681fb]. Not at the root [a0bf801].
- **SEE pruning.** 2021-02-19 [a7764b6]. Thresholds tuned with chess-tuning-tools +6.70 ± 4.66 [c9fd98c]; only past the good captures
  +6.41 ± 4.38 [38336e2]; quiet margin uses LMR depth [f594ab8, +3.94 / +3.37]. Last: quiets -13.8·lmrDepth², captures -108·depth.
- **History pruning**: section 6 (four attempts).
- **Singular extension.** "Another attempt" 2021-04-07 [b0eea29], no number, depth ≥ 8, margin 2·depth, half depth, with the
  multi-cut return `sBeta >= beta → return sBeta` in the same commit (4.0.0 `search.c`). TT and null move off inside it [e06b444].
  Double extension +2.90 ± 2.29 [60bcdd6], lower bar +1.21 ± 1.04 over 164,032 games [7cd325e]. **No extension for a move that met
  the conditions and failed the test: +8.13 ± 5.30** [513bf06]. Off when winning +2.92 / +2.81 [16bb7c0]. Negative extension from the
  hash move at a possible multi-cut +5.08 ± 3.71 [12243e7]; "almost always negative extension when it fails" +3.96 / +4.64 [7e37e31];
  limits on double extensions for search explosions [ddab64b, 6c17e81]; triple extension +6.73 / +1.43 [0e42746]. Last form: depth ≥ 6,
  margin 6·d/8, `(d-1)/2`; +3 / +2 / +1; -2 or -1 by case.
- **Other extensions**: check extension from 2021-02-18, restricted three times (not at root [78fdba9]; only below the singular depth
  +2.19 ± 2.26 [54b8ef1]; only just before qsearch +2.84 ± 2.28 [89a5766]: an in-check node at depth 0 is searched at depth 1); that last form was dropped in "Updates" [58fc09e, 2023-02] when qsearch got its own evasion stage. 14 has no check extension. Recapture extension +2.20 ± 1.50 over
  89,320 games [d1307c8], removed 2023-09 with the singular depth lowered "to offset" [9debc6c]. History extension and castle
  extension: section 8.

### 3.3 Move ordering and history

- Killers, counter move, history and a butterfly ratio in the first week [765fbea]; history taken out the next day [497ee7f], back
  in two weeks [664ad94].
- **History with gravity, replacing the history/butterfly ratio and the halving between moves: +13.28 ± 7.20** [abc6748]:
  `e += 64*inc - e*|inc|/1024`, `inc = min(d², 576)`, the same amount subtracted from every quiet tried before the cutoff move.
- **Counter-move history +16.50 ± 7.92** [ffa2ecf] and follow-up history +8.04 ± 5.30 [58908cc], indexed [piece type][to] of the
  earlier move × [piece type][to] (4.5.0 `history.c`). Colour in the index +2.89 / +3.84 [bc35e12]; capture-or-not in the index +2.24
  / +2.15 [f2aaf92]; a third table four plies back +2.25 / +4.96 [e04c204]; updated after an LMR re-search +1.40 / +2.65 [4d94973].
- **Capture history** ("tactical history") +6.66 ± 4.99 / +2.48 ± 2.42 [f6b2606, 5]; quiet histories not updated when the best move
  is a capture +2.43 / +2.32 [f8654ce]; qsearch ordered by it alone +2.28 / +2.69 [07c8b16]; "defended" in its index +3.72 / +2.15
  [2a59dac].
- **Threats in the history index** (from Koivisto and Seer, by the commit's own words): first the square of the lowest threatened
  piece [c6881cd, 8.5, no number]; then "opponent-threatened squares" +3.34 / +2.62 [716b009]; then **from-square threatened × to-
  square threatened: +8.82 ± 5.94 STC, +4.72 ± 3.44 LTC** [6df0179, 9]. In 14 the quiet score also adds 16,863 for leaving a square
  where a cheaper piece attacks the mover and subtracts 13,955 for entering one (14 `movepick.c` `ScoreMoves`) [bc624e7, +2.01 / +1.68].
- **Staged generation** in four steps, each tested: iterable list +6.96 ± 5.88 [1175516]; hash move tried before any generation,
  "~30% of nodes not generating any moves", +4.97 ± 3.76 [bbbd74b]; killers/counter fixed for the node +8.78 ± 6.73 [4ae68b7]; fully
  phased +5.55 ± 4.07 [61dbe05]. Then SEE pruning of qsearch moved into the picker +5.29 ± 3.89 [b8cdcd0], bad captures not sorted
  +3.82 [f26471c], legality checked when a move is handed out, not at generation: 2 to 3% faster [2bfdc02].
- History bonus formula changed for depth +4.54 / +2.18 [432c24a]; best-move bonus skipped when the cutoff was trivial (one quiet
  tried and depth ≤ 5) +2.05 / +8.11 [3e475ed]; malus shrinks with the number of quiets tried +2.26 / +2.04 [7451fd7].

### 3.4 The stored score as the node's evaluation, and corrections of the static evaluation

This is the line the task asks about; it is unusually early here.

| date | step | form in the code | worth |
| --- | --- | --- | --- |
| 2021-03-12 | TT score replaces the static eval [3b709a1], the engine then about 2800 | main search: only if `ttDepth >= depth` and the bound points away from the eval (lower bound above it, upper bound below it); qsearch: any depth | bench only, no test |
| 2021-03-21 | static eval stored in the TT [72c9e71] | `ttEval` | no number |
| 2021-06-26 | **eval stored at node entry**, before any pruning, as an entry of depth `INT8_MIN` with score "unknown" [ca93ce8] | `if (!ttHit) TTPut(..., UNKNOWN, TT_UNKNOWN, ...)` (4.5.0 `Negamax`) | +5.81 ± 4.14 [0, 5]: "evaluated nodes that were pruned would not get their eval stored" |
| 2021-07-05 | eval reused inside the singular search [1b95cfe] | | +1.22 ± 2.86, LLR 0.43, merged as a speedup |
| 2022-12-01 | **depth condition removed in the main search** [60d36d3] | any TT entry with a usable bound replaces the eval | **+5.58 ± 3.54 STC, +5.77 ± 3.55 LTC** |
| 2023-02-03 / 02-07 | taken out of qsearch [1da1c94, -1.30 ± 1.42 on [-3, 0], LLR -0.98, merged], put back "for PV" four days later [d356c01, +4.71 ± 3.99 on [-3, 0]] | in 14 `Quiesce` it applies at every node again | net about zero |
| 2024-01-03 | **pawn correction history** "idea from Caissa" [8c72a1d] | table by pawn key; rolling average `(old*255 + diff)/256` of search score minus raw eval; applied at 50%; updated only when not in check, the best move is not a capture, and the bound agrees with the direction of the error. The **raw** eval goes into the TT, the corrected one into the search stack | +1.02 ± 1.43 STC (LLR 1.59, not passed), +4.03 ± 3.46 LTC (LLR 2.31, not passed); merged |
| 2024-01-24 | table enlarged, reset on new game [ba2b7ba] | | untested |
| 2024-11-12 | update weighted by depth [d7b1329] | `3·(real-raw)·depth`, clamped | +4.13 ± 2.21 / +3.17 ± 2.02 |
| 2024-11-13 | **continuation correction** [525dab9] | keyed by the last move under the move two plies back | +2.75 ± 1.76 / **+5.46 ± 2.82** |
| 2025-03-01 | gravity update, as for histories [f5033c4] | `AddHistoryHeuristic` on the correction entry | +2.70 / +3.42 |
| 2025-03-21 | second continuation key, three plies back [bf918b5] | 14 `GetCorrectionScore`: `(31·pawn + 17·cont1 + 46·cont2)/8192` | +2.44 / +0.90 (LLR 2.40) |
| 2026-10-31 | non-pawn correction per colour [254e724] | incremental per-colour keys | +2.72 / +3.56 |
| 2026-11-01 | pawn and non-pawn tables shared across threads [03cebd6] | | +4.18 ± 2.21 (SMP) |

Uses of the corrected eval beyond the cuts, all from 2025: one ply **more** when the previous ply was reduced by ≥ 3 and the two static
evals do not sum above 1 ("the opponent's position is holding") +3.94 / +1.36 [fd4cc59]; one ply **less** when reduced and the two
evals sum above 79 (the reduced move was bad statically) +1.42 / +1.85 [17e2cfe]. Both read `ss->staticEval + (ss-1)->staticEval`,
that is, what the last move did to the eval. In 2026-12: qsearch stand-pat returns `(eval + beta)/2` when the eval is the static
one, a TT score unchanged: +5.06 ± 2.48 / +3.39 ± 2.11 [d8baece].

Sum of the correction-history line as tested, 2024-01 to 2026-11: about +20 at LTC by point estimates, in seven steps, none above
+5.5. The TT-score-as-eval line: the only measured steps are +5.8 (eval stored early) and +5.6 / +5.8 (depth condition dropped).

### 3.5 Root, aspiration, time

- Aspiration from the first week [c2c7759]; window 10 from depth 5 (3.2.1). **Starting window chosen by how often the last
  iteration had to widen: +2.15 ± 1.42 over 99,060 games** [85a4595] (gone by 4.5.0, where the window is fixed at 8).
- **Depth lowered by one on each root fail high** (reset on fail low): **+21.58 ± 8.92 [-1, 4], 2,112 games** [e151f22]. Made
  cumulative as "consecutive fail highs" +7.43 / +3.63 [813388b]; found later "not working as intended. Attempts to change them to
  their intended behavior resulted in a loss of Elo" [4912b3b]; back to the plain one-ply drop [4146f00]. The plain form is in 14.
- A fail low at a previous fail high does not replace the TT move +4.12 ± 3.10 [9f7e928]. Root window starts from each root move's
  rolling average score: +0.81 ± 1.56 / +0.81 ± 1.42, neither passed, merged [6c0bd3e].
- **Time.** 10% more on a score jump [a86cc11]; quadratic by the number of window widenings +4.01 ± 3.16 [b43863b]; less when the
  best move is stable +3.01 / +3.87 [38b96b4]; **rewrite with base allocation and a hard cap: +30.57 ± 10.24 / +27.72 ± 10.08**
  [b7d2298]; only moves faster +3.01 / +9.55 [954a783]; **share of nodes not on the best move × stability: +5.13 / +6.68** [3ac1057];
  score drop against the previous **game** move, not only inside this search [1476b9d, not passed, merged]. Last form (14 `Search`):
  stop when `elapsed > alloc × (1.311 - 0.0533·stability) × clamp(0.1127 + 0.0262·drop_in_search + 0.0261·drop_since_last_move,
  0.50, 1.66) × max(0.563, 2.267·(1 - bestMoveNodes/nodes) + 0.45)`; `alloc = min(0.4193·time, 0.0575·(time + 50·inc))`.
  Two time bugs were each worth more than any search patch of their year: cyclic time control +36.46 ± 11.83 [9bb3845] and +65.13 ±
  14.87 STC [463f5a5]. Node counting matters to the node-share rule: a razoring double count "historically impacted TM heavily
  resulting in -4 Elo" [e96a744].

### 3.6 The hand-written evaluation (as of 4.5.0 / 4.6.0; 4.7.0 adds three terms)

All from 4.5.0 `eval.c`, `pawns.c`, `endgame.c`; a pawn is 100, values are (middlegame, endgame).

- **Material and PSQT**: knight and bishop 325, rook 550, queen 1000, bishop pair (20, 89). PSQT is half-board (32 cells) in **two
  copies per piece: one for a piece on the enemy king's half of the board, one for the other half** (`MaterialValue`, `eks ==
  SQ_SIDE[sq]`), credited to Koivisto in the comment: +5.90 ± 4.31 [1f366c9]. Kept incrementally in `board->mat` [8f2718e].
- **Imbalance**: a 5×5 table, own piece count × enemy piece count, 10 cells used: +2.43 ± 2.46 [7376ff2].
- **Pieces**: mobility tables (knight 9, bishop 14, rook 15, queen 28), bishops and rooks seeing through queens (and rooks through
  rooks) +5.64 [c4eb2c5]; knight and bishop outpost tables, "outpost reachable"; minor behind pawn +6.31; bad-bishop pawns as a
  product (own pawns on its colour × blocked centre pawns) +7.94 [4f72f97]; long-diagonal bishop +4.88; trapped bishop and rook
  patterns; rook open / semi-open (not if it faces a defended pawn, +6.72 [f823ced]) / can reach an open file; a rook bonus per
  open file on the board +1.88 ± 1.92 over 61,256 games [436116f]; queen facing a rook +1.72 ± 1.70 over 79,568 games [c713050];
  queen-rook battery +2.33.
- **Pawns** (cached by pawn key together with the passer bitboard, per thread [ed2c7fd]): defended, doubled, isolated **per file**
  (+11.55 ± 6.52 [9f4f241]) with an extra if unopposed, backward, connected by file and rank with a multiplier `2 + phalanx - opposed`,
  candidate passers.
- **Passers** (outside the pawn cache): rank table, edge distance, king proximity difference at the stop square clamped to ±4,
  unsupported -25, **enemy rook or queen behind it (29, -121)**, "safe advance" by rank (stop square free and defended well enough,
  a rook behind counting as support), and in pawn endings the **square rule (0, 386)** +3.40 [f1a7479]. A pawn that becomes passed
  by one capture or push counts as passed already +2.40 [67c6b73].
- **Threats**: minor and rook threat tables by victim, king threat, pawn threat (83, 40), hanging, **safe pawn-push threat** +5.45
  [6386641] with a larger value against a pinned piece (52, 130) [a8205fa], and squares from which a minor or rook would attack the
  enemy queen safely +14.45 ± 8.04 [5a5ec85].
- **King safety** (`KingSafety`): shelter and storm tables [4 files][8 ranks] on the three files around the king, a separate table
  for a storm pawn blocked by a shelter pawn, a castling-rights bonus (41, -18) +5.30. Danger = (sum of attacker weights) × (number
  of attackers) + 279 / 311 / 272 / 213 per safe knight / bishop / rook / queen check + 57 per unsafe check + 78 per weak square in
  the king zone + 74 per pinned piece - 190 if the enemy has no queen - 87 if an own knight defends the zone; then
  **`(-danger²/1024, -danger/32)` if danger > 0**. The king zone is the king ring of a king clamped to files b-g and ranks 2-7, so an
  edge king has a 3×3 zone inside the board [912dc88, +9.73 ± 6.22].
  How the weights were set: the shelter tables by the gradient tuner (+10.60 ± 6.66 [0ab674b]); the danger weights by hand, then a
  gradient path for them was written [7348f45] but the tuner header ships with `TUNE_KS 0`, and one run of chess-tuning-tools
  (a Bayesian tuner playing games) gave +0.78 ± 1.77, "Does not improve, but does not lose" [20e7b1f]. So **the non-linear king
  danger was the one part of the evaluation the Texel fit never carried** (3.2.1: "Total re-tune from 0s. This does not include KS";
  3.3.0: "Back to quadratic KS. Proved to be hard to tune regardless").
  Nothing in it is specific to an exposed king in the centre beyond the shelter tables and castling rights.
- **Space** `SPACE × safe-squares × (pieces - open files)² / 1024`: +14.58 ± 7.47 [2cc721e], then three refinements.
- **Complexity** (endgame half only): `6·pawns + 5·(files where exactly one side has pawns) - 73`, never flipping the sign of the
  endgame score: +4.56 ± 3.85 [5ebda3d]; the second term replaced by "pawns on both wings" +4.89 / +5.78 [83b4dd6].
- **Scale** (`Scale`): 0 for a lone minor; **64/128 for opposite bishops, whatever else is on the board** (`IsOCB`); otherwise
  `128 - (8 - strong side's pawns)²`, so 8 pawns 128, 4 pawns 112, 1 pawn 79, 0 pawns 64. First form +4.53 ± 3.92 [a7efc4d], by strong
  side's pawns **+13.72 ± 7.55** [227c460], the quadratic form +5.32 ± 3.91 [e414703].
- **Endgames** (`endgame.c`, 139 lines): KPK from Cheng's bitbase [5651e70], K+X vs K with a push-to-corner term, and for any position
  **without pawns**: material difference + push, **divided by 8 (by 4 with rook + minor or more) when the stronger side is up by no
  more than a bishop** and has at most one more piece [5679253, no number]. That one rule is the whole treatment of R vs minor, R+B vs
  R, Q vs R+minor and so on. There is no queenless-endgame logic beyond `Scale`, the complexity term and the tapered tables.
- **Lazy eval**: after material + PSQT + pawns + imbalance, if `|mg + eg|/2 >= 1024` skip pieces, passers, threats, king safety and
  space [99d077e, a56991f]. By distance from zero, not from the window ("we can be more inaccurate the higher the score").
- Tempo 37; contempt as an eval term set from the last iteration's score.
- 4.7.0 `weights.c` additionally has king mobility (legal king moves, +3.39 / +5.49 [b4276e0]), outside passer against a knight
  (+1.77 / +2.31 [9fd9275]) and the two-wing complexity: it is the evaluation of early October 2021, the last one before the
  pawn network, not exactly 4.6.0 (inference from the constants; the plan document calls it "v4.6.0").

### 3.7 Tuner

| date | what | data |
| --- | --- | --- |
| 2021-03-25 | Adam on **numeric** gradients (one error pass per parameter), K fitted by line search (3.2.0 `texel.c`) [8a040a2] | `quiet-labeled.epd`, 725,000 positions with game results, committed to the repo |
| 2021-03-29 | "total re-tune from 0s", king safety excluded [5aa6862] | same |
| 2021-04-05 | lichess positions added [885db71] | `texel-set.epd` |
| 2021-04-25 | **rewrite**: per-position coefficient vectors and analytic gradients, each position first replaced by the end of its qsearch line (4.0.0 `tune.c` `LoadPositions`) [bcb7d9b, part of the +25.41] | `texel-set-clean.epd` |
| 2021-05-16 | "retuned to lower likelihood of overfitting" [766581a], no number | |
| 2021-06-10 | "hard tune": +5.2M positions, 1,000 iterations: +5.78 ± 5.60 [-4, 1] [9d0100f] | |
| 2021-06-24 | gradients scaled properly: **-2.85 ± 3.63, "Accepted loss for the sake of my sanity"** [2412bc9]; doubles +1.28 [cf9f20d] | |
| 2021-06-30 | positions in check dropped +1.64, retuned without them +2.24 (both [-5, 0]) [ba0e46a, e18cf16] | |
| 2021-07-01 | **only lichess + "big3" sets: +4.48 ± 3.79** [eb930f5]; tuned +2.21 [b136637] | `lichess-big3-resolved.book` |
| 2021-10-03 | mini-batches +0.51 [-5, 0] [ac8e566]; the tuner also trains the king-and-pawn net (224 → 8 → 1, 5 `types.h`) | |

Every new term from 4.2.0 on arrives in a commit that also rewrites 100 to 180 lines of weights (the `[5f +177 -149]` pattern in the
log): **the whole evaluation was re-fitted with each added term**, and the SPRT measured term plus re-fit together. Search constants
were hand-set until 2023, with chess-tuning-tools used three times in 2021-22 for SEE values and cutoffs (+6.36, +6.70, +7.92 STC
/ +2.97 LTC [11336ea, c9fd98c, fb49fd8]).

### 3.8 Speed and data layout

- Shift helper without a switch: "spending 3.6% of your time in Shift is bad", +4.27 ± 3.31 [d790cf3]. Constant max phase +4.36 on
  [-4, 1] [437865b]. Faster division +11.06 ± 7.20 on [-4, 1], 3,740 games [e48591c].
- Prefetch of the TT bucket at the end of make-move [0ea4971]; later as soon as the key is known, before the accumulator work +9.37
  ± 5.43 [21b0d40]; then on the key **predicted before the move is made** (`TTPrefetch(KeyAfter(board, move))`, 14 `Negamax`), which
  is what made lazy accumulator updates pay: "tested historically and seen to be ~-1 Elo. However, with the addition of moving
  prefetch to a speculative location, this is now okay", +11.83 ± 5.49 [d06828b].
- **TT entry**: 16 bytes × 4 per bucket (4.5.0 `transposition.h`) → bucket of 2 +9.11 ± 5.38 [4420e59] → 12 bytes × 5 in 64 bytes,
  +0.76 ± 0.97, failed [0, 3], merged [ba9b551] → **10 bytes × 3 in a 32-byte bucket**: move in 20 bits and eval in 12 bits of one
  word, 16-bit key; +4.88 / +6.47 / +10.21 "high hash pressure tests" [c0646c5]. Index by 128-bit multiply on the full key [c94730a].
  Replacement in `TTPut`: replace if exact, another key, `depth + 4 > stored depth`, or older; the move is kept when the new one is
  empty. Entry to replace found during the probe [0a71bee]. "Alternate TT replace, prioritizing recent position" +3.76 / +5.77
  [fe1363a]. `ttPv` bit in the entry.
- Threat bitboards computed in every make-move, used by history, ordering, pruning and for faster castling / king-move generation,
  about 1% faster [293b7d0]. Board fields ordered so history can be copied with one `memcpy`, 0.8% [11ec9cf]. Move picker put on the
  stack as late as possible, 1% [47ffcf1]. Loops for recursion in `NextMove`, 0.5% [92a1e28]. SEE 1.5% faster [1628fe4]. Packed fancy
  magics [af49c08, 2026].
- History entries fit `int16_t` [5fc8705]. Search stack struct with pointers to the continuation-history slice of each ply
  (`ss->ch`), +7.04 ± 4.70 on [-2.5, 0.5] [a44939b].
- PGO: +15.61 ± 8.20 on OpenBench builds [14ee025]; default build +3.37 ± 1.66 [e2c078b].
- Every speed patch was run as an SPRT like any other; a measured speedup table (mean, sigma, 3 sigma) appears in commits from 2023.

## 4. Taken out, undone or simplified

| what | in | out | lifetime | stated reason | came back? |
| --- | --- | --- | --- | --- | --- |
| history + butterfly tables | 2021-02-18 | 02-19 [497ee7f] | 1 day | none | yes, 03-02; the ratio form died 05-19 for gravity (+13.28) |
| connected-pawn bonus | 02 | 03-01 [15bfbf3] | days | "rely on pawn eval" | yes, as a file × rank table 07-19 (+2.61) |
| "defended pawn" | 03 | 04-06 [51666ee] | weeks | none | yes, 05-26: "Defending your pawns is good." +8.31 ± 5.46 [eb7b846] |
| pawn storm in king safety | 03-01 | lost in the rewrites | - | - | "added back" 03-12 [6811129] and again 04-04 |
| multi-cut | 2021-04-07 | 06-09 "Seems it doesn't do anything" +1.84 [-4, 1] [4c830b0] | 2 months | no effect | yes, 07-15 +3.10 ± 3.09 [9ea9dc2]; stays |
| king-file term, KS square-attack count | - | 05-27, 07-02 | - | "tuned very low" | no |
| per-piece king-threat values | - | 05-26 → one value, +4.37 [-4, 1] [7518cf1] | - | simplification | no |
| first history pruning | 06-05 | 07-04, -0.33 ± 1.51 [c6505b5] | 1 month | counter-move history had arrived that day | section 6 |
| check exemption in LMP | 05-02 (+9.02) | 05-23 [48546fb] | 3 weeks | not needed | no |
| IID | 04-20 | 05-15 for IIR (+6.74) | 4 weeks | - | no |
| rounding in the taper | 05-10 (+5.50) | 06-24 (+0.61 [-5, 0]) [ba432ee] | 6 weeks | - | no |
| null-move threat reduction | 2021-06-05 (+5.07) | 2021-12-01 [f0a57c8] | 6 months | "Useless, and maybe even a regression now" | no (threat bitboards took the role, inference) |
| passed-pawn LMR exemption | 2021-10-29 (+2.73) | 2021-12-01 [21df7b9] | 5 weeks | simplification, +0.51 [-5, 0] | no |
| NMP margin by improving | 2021-12-05 (+1.58, 119,936 games) | 2021-12-28 [ea4efc2] | 3 weeks | simplification | no |
| **the hand-written evaluation** | 2021-02 | 2021-10-17 [6bd54ef] | 8 months | NNUE | **yes, as release 4.7.0 in 2026, untested** |
| skip connections in the net | 2021-10-24 | 11-13, +7.90 ± 2.86 without [db0fa3a] | 3 weeks | - | no |
| dynamic contempt | 2021-07-17, again 2021-12-10 | 2022-02-13, -0.05 ± 2.93 [3c40c3b] | 7 months | no gain in equal matches | static contempt stays as an option, default 0 from 2023-01 |
| consecutive fail highs | 2021-10-25 | 2022-06-11 [4146f00] | 8 months | did not work as intended | no |
| history pruning, counter-history pruning | 2021-12-25 / 2021-07-05 | 2022-07-01 [8509541, dd1678c] | 6 / 12 months | passed [-5, 0] and [-4, 1] at both time controls | yes, 2023-02 (section 6) |
| tactical LMR | 2021-04-22 (+10.21) | 2022-08-25 [a7fcf67] | 16 months | "simplify away", LTC LLR -0.68 on [-3, 1] | yes, 2022-11 "captures in LMR" +4.53 / +2.79 |
| root delta in LMR | - | 2022-07-21 [02007d0] | - | +6.46 ± 5.77 LTC without | no |
| 1024-hidden net | 2022-07-18 | 2022-08-18 [527334e] | 1 month | "the scaling ... do not outweigh the negatives" | yes, 2023-09 with a deep net and sparse multiply |
| history extension | 2021-07-04 (+11.27) | 2023-02-06 in "Updates" [58fc09e] | 19 months | "changes I want ... even at a serious loss of probably 10-15 Elo" | no; negative extensions in LMR "a good offset to HE" [a7d4fd4] |
| castle extension | 2021-07-05 (+5.36) | present in 5 `search.c`, absent in 6: went with the NNUE commit [6bd54ef] or just before it | 3 months | none given | no |
| check extension | 2021-02-18 | restricted 2021-07 and 2021-12, removed 2023-02 [58fc09e] | 2 years | part of the "Updates" taken at a loss | LMR -1 for checks, evasion stage and quiet checks in qsearch |
| ProbCut | 2021-05-18 | 2023-09-05 [d4f70b7] | 28 months | "Currently worthless" | yes, after 3 days, +4.34 LTC [db15c77] |
| recapture extension | 2021-05-20 | 2023-09-17 [9debc6c] | 28 months | +6.17 ± 4.35 LTC without, singular depth lowered to offset | no |
| **all endgame knowledge** (KPK, KBPK bitbases, KBNK, known draws) | 2021-04 / 2022-06 | 2023-10-06 [c0646c5] | 2.5 years | "It didn't really do anything anyways" (the net and Syzygy cover it); freed 12 bits in the TT entry | no in the net line; KPK is back in 4.7.0 |
| grandparent in `improving` | 2022-10-03 | 2025-03-12 [e1d4284] | 2.5 years | simplification, +1.49 / +1.03 | no |
| cornered-bishop Chess960 rule | 2021-12-29 (+37 in FRC) | 2023-01-18 [5d37a63] | 1 year | the net had FRC data by then | no |

Accepted losses, stated as such: history reset on `ucinewgame` -5.75 ± 4.24 "this is the UCI spec" [a59d294]; tuner gradient scale
-2.85 [2412bc9]; move-picker fix -2.73 ± 2.15 "to keep Berserk's behavior expected" [32e5d12]; "Updates" -10 to -15 [58fc09e];
simpler space code -2.25 ± 3.49 "cleans up one of the ugliest sections of code" [a2a000f]; less aggressive lazy eval, not passed,
"it makes me sleep better at night" [a56991f].

## 5. Worked only after something else

Each row is what the log or the code shows; "(inference)" marks my reading of why.

| A had to be there | then B | evidence |
| --- | --- | --- |
| staged move picker (2021-06-22) | **skip-quiets LMP +18.80** the next day [f9737ed]; SEE pruning "only past good tactical moves" +6.41 [38336e2]; qsearch SEE pruning in the picker +5.29 [b8cdcd0] | LMP existed since March as a `continue`; the gain came when the picker could stop producing quiets. Three patches in three days after the picker landed |
| history with gravity (2021-05-19, +13.28) | counter-move history +16.50, follow-up +8.04, history extension +11.27, counter-history pruning +4.95, all within 2021-07-04/05 | none of these appears before the table had a bounded range; the first history pruning (06-05) was removed the day counter-move history arrived |
| counter-move history | removal of plain history pruning at -0.33 ± 1.51 over 75,848 games [c6505b5] | same day; the new table made the old cut worthless |
| singular extension | **its guards, each a separate passed test**: TT and null move off inside it [e06b444]; IIR off inside it +3.64 [b81aa1d]; no RFP inside it [80e85dd]; ProbCut skipping the excluded move [e1c737b]; no blanket extension when the test fails +8.13 [513bf06]; eval not stored during it [80ca5e3]; "return alpha when there are no legal moves in a singular search" [f81d68e] | seven fixes over 20 months to isolate the exclusion search |
| double / triple extension | explosion limits [ddab64b: -1.05 / -0.11, merged as protection; 6c17e81], `ss->de` counter, `ply < 2·root depth` | extension and its cap came apart by a year; the cap never gained by itself |
| extensions as a budget | recapture extension out **with** singular depth lowered [9debc6c]; history extension out, then negative extensions "a good offset to HE" [a7d4fd4]; "more double extensions" only passes at LTC (+0.74 STC failed, +3.98 LTC) [af5ff5c] | the author treats total extension as one quantity and trades parts |
| threat bitboards (2021-12-09, [c6881cd], no number by itself) | RFP's improving bonus only without opponent threats; ProbCut only with an own threat; NMP +1 ply without threats (+3.84 / +2.52); from/to-threatened history (+8.82 / +4.72); no NMP against an easy capture; ordering bonus for leaving / entering attacked squares | one piece of board state, six later consumers; the commit that introduced it carries **no test result** |
| improving flag | RFP by improving +12.48; LMP table by improving; LMR +1 | `improving` existed from 2021-03 for LMP only; RFP read it four months later |
| TT kept between moves + eval in TT | "store eval immediately" +5.81 | needs a TT that survives; before 4.0.0 the table was cleared at every move (3.2.1 `Search`: `ttClear()`) |
| lazy accumulator updates | **failed alone ("~-1 Elo")**, +11.83 once the prefetch moved before the move [d06828b] | the commit says so |
| cut (LMP at root) + ordering memory | "LMP at root has shown to be relatively neutral. Combine this with improved ordering by caching the two previous moves and it turns into a small improvement" +2.56 [a0bf801] | removal + compensation in one commit |
| PV depth drop + deeper LMR re-search | "both did well at STC, but struggled LTC (both looked yellow) and thus were combined to make 1 known good patch": +4.14 / +3.65 / +3.39 [fadab01] | **a bundle that passed where its parts did not** |
| under-promotion sorting + singular tweak | "tested separately, and both presented as tiny Elo gains. Together they do better", +3.20 ± 3.01 [5f029d6] | same |
| "many yellow patches + SPSA" | +8.62 ± 4.56 [48d42e4]: extra continuation history in ordering, history ratios, TT cutoffs only at cut nodes, more negative extensions, capture LMR at ttPv, qsearch futility | seven parts, none of which had passed alone |
| removing the PV TT cutoff in qsearch | "Standard removal results in ~10 Elo lost, which is the result of consecutive fail highs, which are also simplified out in this patch": -3.79 STC failed, +2.83 LTC passed [4146f00] | a fix that lost alone and held when the mechanism tuned around the bug went with it |
| eval scale | net retrained with a 1/160 sigmoid "should inflate evals slightly and result in more pruning" +1.30 / +6.71 [6cc94af]; "Evaluate on 200 pawn value scale" +2.21 / +2.20 [7884a51] | margins were never rescaled; the eval was moved under them |
| bigger / slower eval | 1024-hidden net -11.15 STC, +7.02 at 120+1 [2015f6e]; SPSA tune -14.12 STC, +8.74 LTC [e4a2148]; history formula "does so well at LTC relative to STC" [432c24a] | from 2022 several things passed only at the long control; the 2021 hand-written line was tested almost only at 8+0.08 |
| queen-check threats | the same safe-check geometry as king safety, reused against the queen +14.45 | (inference) the attack maps `twoAttacks` and `allAttacks` built for king safety made it a ten-line term |

Counter-examples to "pair a cut with a guard": RFP, LMP and SEE pruning came in bare in the first weeks and were worth keeping
without guards; null move got its verification search only in 2023 and it measured -0.68 / -0.24; razoring was added bare in 2022.
The guards that paid were on the **singular search** and on **RFP's improving bonus**, not on the plain cuts.

## 6. Tried more than once

- **History pruning, four times.** (1) 2021-06-05 "really negative history, prune at a really low depth" +4.64 ± 3.55 [7e9c23d]; out
  07-04. (2) 07-05 on the counter-move history alone, `depth < 3 && counterHist <= -8192` +4.95 ± 3.99 [5330f2a]; tweak +7.83
  [794f179]. (3) 2021-09-27 "skip quiets with bad history when below alpha": `eval + 100·depth <= alpha && depth <= 8 && hist <
  50000/(1 + improving)` +1.93 / +4.44 [2e7f1e3], and 12-25 a general form +3.41 [080fa8f]; both out 2022-07-01. (4) 2023-02-12 on
  **LMR depth**: merged at LLR 1.21 / 2.02 "to make TCEC deadline. Will revert if this ends up failing" [c8f04b7]. It stayed: 14 has
  `lmrDepth < 4 && history < -2850·(depth - 1)` with killers and the counter move exempt, and it also stops the remaining quiets.
  What differed in the survivor: the depth it reads is the reduced one, so the history enters twice (through the reduction and the bar).
- **King safety, at least five forms in six weeks** (2021-02-23 to 04-15): counter, chess22k replica, quadratic [7fec7cd],
  "Idk anymore" → "Back to quadratic KS. Proved to be hard to tune regardless, so went back to the better method" [3deb22a], "OG KS"
  [b579acf]. The quadratic form of 03-18 survives to the end. Later additions each passed alone: pins +4.82, larger zone on the edge
  +9.73, checks per piece +2.87.
- **Contempt**: static 24 [9d0784a] (measured against the weaker 4.3.0: 56.6 without, 59.8 to 61.0 with), by score +9.38 [804eb37],
  reworked +3.85 [2d8ea30], UCI value 12 [9bf0962], dynamic part removed [3c40c3b], default 0 [8f31bd7], phased [43bea21]. Kept as a
  user option only.
- **Multi-cut**: in with singular 2021-04, out 06-09, back 07-15, extended to "reduce the hash move at a possible multi-cut" 2022-04.
- **ProbCut**: section 3.1; out and back within three days in 2023, three small gains in 2026.
- **Hidden layer width**: 256 → 512 (+9.37 / +16.45) → 1024 (out after a month) → 768 (+4.48 / +10.69) → 2×1024 deep with sparse
  multiply (+6.39 LTC).
- **TT-eval in qsearch**: in 2021-03, out 2023-02-03, back for PV 02-07, everywhere in 14.
- **Lazy accumulator**: failed "historically", passed with speculative prefetch.
- **Phase / rounding of the taper**: 128-scale [96d8799 +(-0.20)], fake rounding +5.50 [6194644], phase 128 failed and merged
  [efa304a], rounding removed [ba432ee]. Net effect unclear.
- **Bucket size of the TT**: 4 [2a9d406, +0.24 on [-5, 0], "just more entries"] → 2 [+9.11] → 5 → 3.

## 7. How they worked

- **Testing.** An own OpenBench instance from day 13 of the project [033ddec]; the first SPRT in the log is day 14. Bounds [0, 5]
  for gains, [-1, 4] from 2021-06 for most eval terms, [-4, 1] or [-5, 0] for simplifications and fixes. One time control (8+0.08,
  some 32+0.32) through the whole hand-written period; STC + LTC pairs become the rule only with release 5 (2021-09). From 2022-10
  tighter bounds ([0, 3], then [0, 2] STC and [0, 2.5] LTC with pentanomial statistics). Bench node count in every commit.
- **Pace.** 4.2.0 to 4.5.0 (2021-05-02 to 07-21): about 170 tested commits in 80 days, more than two a day, with clusters: ten
  evaluation terms on 2021-07-01/02, six search patches on 07-04/05. After NNUE the pace is one or two patches a week.
- **Order of work** (from the dates): search skeleton (2 weeks) → evaluation terms by hand (2 weeks) → tester → search borrowed
  from Ethereal, evaluation ideas from chess22k (3.0.0) → **tuner at week 6**, followed at once by a from-zero re-fit → singular
  extension → SMP, endgame scaling, tuner rewrite (4.0.0) → pawn hash, Syzygy → a month of search (4.2.0) → staged picker and a
  month of evaluation terms with re-fits (4.3.0) → histories (4.4.0) → evaluation odds and ends, contempt (4.5.0) → two months'
  pause → capture history, small nets (5) → NNUE (6).
- **Tuning.** Evaluation: Texel fit on game results, re-run with nearly every term (section 3.7). King danger and SEE values:
  chess-tuning-tools. Search: by hand, one constant per commit, until **SPSA in 2023**: 12,000 iterations at 60+0.6 inside the
  "multiple changes" bundle [48d42e4]; "a large majority of the parameters", **-14.12 ± 6.72 STC and +8.74 ± 4.43 LTC** [e4a2148];
  7,016 iterations +5.07 [787b2e1]; 2025 +2.19 STC / +9.97 LTC [64f258b]; **the net's last layer by SPSA, +17.23 ± 5.18** [eef2a8a];
  2026-12 an LTC tune with "separate noisy LMR terms" +4.24 [64dba9f]. The float constants in 14 (`log(d)·log(m)/2.1350 + 0.2319`)
  are SPSA output.
- **Quiet stretches** went to simplification (2021-12, 2022-07/08: five removals in two months), to speed and layout (2023-01,
  2024-01/02), to data and nets (most commits of 2023-24 are "network trained on N more positions", +1 to +3 each), and in 2026 to
  an AI-assisted refactor ("Claude-Session" trailer in [3262851]; plan documents "author: Claude Agent" in [d94a269]).
- **Merging without a pass** is common and stated in the message each time (well over a dozen commits; not counted exactly),
  most often for speedups, cleanups, fixes, and for deadlines (TCEC).
- **Borrowing is named**: Ethereal (LMR, IIR via "Ed", king evasions), chess22k (king safety), Cheng (KPK, PRNG, TT replacement
  advice), Koivisto (king-side PSQT, threats, trainer), Seer (threats, history extension), Stockfish (SE skip move, verification,
  opponent worsening, cuckoo), Caissa (correction history), Weiss (makefile), CFish (thread pool), PlentyChess and Pawnocchio (2026
  net inputs).

## 8. Unusual

Judged from general knowledge of Stockfish and Ethereal, not from the other reports of this folder (not read): a later reader
should check each item against them.

1. **Draw score `2 - (nodes & 3)`** (values 2, 1, 0, -1) for repetition, fifty-move and material draws, one line, +9.15 ± 5.66
   [5e7dc49]. Stays to 14 (`Negamax`; qsearch returns plain 0). Also used as the alpha floor at an upcoming repetition.
2. **History extension**: the hash move is extended one ply when its combined history is very high (≥ 98,304 in 4.5.0), without any
   singular test: +11.27 ± 6.46 / +8.16 ± 4.85 [6734228]. Credited to Seer in a later comment. Lived 19 months.
3. **Castle extension** +5.36 ± 4.17 [1db2b86]. Gone in release 6.
4. **Null-move threat as an LMR term** (section 3.1): +5.07, six months.
5. **Depth minus one on every root fail high**, +21.58 at the time. (Stockfish has the same device; here it was the largest single
   search gain of the 4.x line.)
6. **Aspiration window and time from the previous iteration's widening count** [85a4595, b43863b]; both replaced later.
7. **Lazy eval by distance from zero**, not from the window, after the two cached parts (material/PSQT and pawns).
8. **Two PSQT sets by "same half as the enemy king"** in a hand-written evaluation (a hand-made precursor of king buckets) +5.90.
9. **Scale by `(8 - pawns)²` of the stronger side** for every position, not only named endings, and opposite bishops at one half
   regardless of other material.
10. **The pawnless-ending rule "÷8 when up by at most a bishop"**: one comparison in place of a table of endings.
11. **A small network inside a hand-written evaluation, trained by the Texel tuner itself**: pawns only (+12.33 / +15.43), then
    kings and pawns, 224 → 8 → 1 (+20.74 / +8.40) [12fa501, ed677f5]. It replaced the hand-written pawn terms two weeks before the
    full network replaced everything.
12. **RFP gated on the hash move's history** (no hash move, or its history > 10,790) in 14: a cut that trusts the static eval only
    when the stored best move is a "normal" one. No commit message names it: it entered inside the bundle "Multiple changes" [48d42e4, 2023-08-16] (found by a
    single pickaxe search on that line) and is in 12, 13 and 14.
13. **Depth changed at node entry from the previous ply's reduction and the sum of the two static evals** (+1 or -1 ply),
    section 3.4. The second is credited to nobody; the commit title is "Decrease depth if move is bad statically and we're in LMR".
14. **SPSA on the output layer of the network**, +17.23 ± 5.18 at LTC, the largest single gain of 2025.
15. **TT entry of 10 bytes** with move (20 bits) and eval (12 bits, clamped to ±2047) in one word; evals had to be clamped and the
    endgame code removed to make it fit.
16. **A 2026 re-release of the 2021 evaluation under the 2025 search** (4.7.0), with correction history left as it was ("these are
    additive adjustments to static eval, works identically with HCE", design document) and **no retune of any search constant** (14
    `search.c` and 4.7.0 `search.c` differ only in the accumulator lines).

## 9. Against our engine

Our side from `../../current/SEARCH-V2.md` (§2 to §6) and `../../current/EVAL-V2-CURRENT-CONFIG.md` (§1, §1a). No ranking.

| # | Berserk had | we have | status |
| --- | --- | --- | --- |
| 1 | TT score as the node eval when its bound points away from the static eval: from 2021-03 (≈ 2800), any depth from 2022-12 (+5.6 / +5.8) | SEARCH-V2 §2 "node-entry eval": static eval + correction history; no TT-score substitution listed. The design is the `tt-eval` branch (commit af623b1's message) | we do not have it (designed, not shipped) |
| 2 | Eval stored in the TT at node entry so pruned nodes keep it (+5.81) | SEARCH-V2 §2: eval computed at every node (`SV2_NODE_EVAL_ALL`); a separate eval cache exists (EVAL config §1a gen 6) | we have it in another form (an eval cache, not a TT field) |
| 3 | Correction history: pawn (2024), continuation ×2 (2024-25), non-pawn per colour (2026); applied to RFP, NMP gate, futility, stand-pat, improving | SEARCH-V2 §2: pawn + white non-pawn + black non-pawn tables, at RFP only, not at stand-pat (`CORR2_QS 0`), about +13 | we have it in another form; no continuation-keyed table; stand-pat use tried (#339: a fifth more wrong cuts) |
| 4 | RFP: depth ≤ 10, improving, no-easy-capture guard, opponent worsening, hash-move-history gate, returns (eval+beta)/2 | SEARCH-V2 §2: depth ≤ 6, improving on, threat gate built and off | we have it in another form; the threat gate is parked, the other three parts we do not have |
| 5 | Null move with eval ≥ beta gate, R growing with depth and eval - beta, +1 without threats, verification at depth ≥ 14 | SEARCH-V2 §2: null move on with ply gates; eval gate built and off | we have it in another form |
| 6 | IIR (2021-05, +6.74), placed before the cuts (+2.17) | SEARCH-V2 §2 `ENABLE_IIR` off | we have it built, off |
| 7 | ProbCut (+5.85 in 2021; "worthless" then +4.34 LTC in 2023) | SEARCH-V2 §2 `ENABLE_PROBCUT` off | built, off |
| 8 | Singular extension with seven isolation fixes over 20 months, multi-cut, negative, double, triple | SEARCH-V2 §2: singular with isolated exclusion search (`SINGULAR_ISO 15`), multi-cut, negative extension, gen 7.14 +23.5; no double extension listed | we have it; no double / triple extension |
| 9 | Staged picker, hash move before generation; skip-quiets (+18.80) | SEARCH-V2 §4: move-list cache with promote-to-front; staged picker "designed, not built"; lazy generation +3.6 neutral, off | we have it in another form |
| 10 | Counter-move and follow-up history (+16.50, +8.04), later 4 and 6 plies back | SEARCH-V2 §5: `CONT_FORM` built, off, parked (#351: +7.3, 95% -4.2 to +18.8, unresolved) | we tried it (unresolved, parked) |
| 11 | History pruning on LMR depth with killer exemption; capture history with "defended" index | SEARCH-V2 §3: history pruning built, off, "+5.5 with the capture-history pair", parked | we tried it (parked) |
| 12 | Threatened-from / threatened-to in the main history index and in the quiet score | SEARCH-V2 §4: threat-aware quiet ordering `THREAT_ORDER_W 100` (gen 6.3, +21); "from-to-attacked history" not built | we have the ordering part in another form; the history index we do not have |
| 13 | Depth drop on root fail high (+21.58 in 2021); draw-score jitter (+9.15) | SEARCH-V2 §1: aspiration 500 from depth 5, three widenings; nothing on either listed (ROOT_SEARCH_MODEL not read) | not found in the sections read |
| 14 | Scale: opposite bishops ½ with any material; `128 - (8 - pawns)²`; lone minor 0; pawnless ÷8 rule; complexity on the endgame half | EVAL config §1: winnability `f = 64 + BASE + SP·leader pawns + OCB·[opposite bishops only]`, lone-minor class 0 (gen 7.10), pawn-ending and one-minor cells (gen 4); complexity "belongs to POT's magnitude half" | we have it in another form (fitted, linear in pawns, OCB only with bishops alone) |
| 15 | King danger: attackers × weight, safe checks per piece, weak squares, pins, no-queen, knight defender, squared; never fitted by the Texel run | EVAL config §1: KS attack knobs + KS-B shelter/storm fitted jointly on a depth target (10-03), again in the gen 7 hybrid fit | we have it in another form, and ours is fitted |

## 10. What I could not settle, and what I did not read

Could not settle:
- **What the hand-written evaluation is worth under the modern search.** 4.7.0 is exactly that experiment and it was released
  without a single game ("No Elo / OpenBench data"). No rating exists for it in the material. It would also carry search constants
  tuned for a network's eval scale and error.
- **Where 3300 "came from" by part.** Only release-to-release totals (+94.9 at 360 games, +51.2, +43.1) and inflated per-commit
  estimates exist. No ablation was ever run; I did not split search from evaluation gain.
- 4.3.0 against 4.2.0 has no self-play number in the log; the Lars list says +105.
- What exactly "Evaluation uses single score eval" [bcb7d9b, +25.41 ± 11.28 on 1,808 games] changed in the evaluation: the commit
  squashes about ten, with the tuner rewrite and a re-fit; I read the result (4.0.0), not the diff. The gain cannot be assigned
  to a part.
- Which part of the seven-part bundle [48d42e4] carried its +8.62 (the RFP hash-move-history gate entered there, untested alone).
- Whether the "Lars" list is comparable to CCRL: the two overlap on three releases with differences of -32, +12 and +50.
- The first correction-history commit did not pass either test (LLR 1.59 and 2.31 of 2.94); its early worth is therefore unknown.
  The later steps passed.
- Whether king safety was ever re-fitted by gradient after 2021-06 (`TUNE_KS 0` in 4.5.0 and 4.6.0 `tune.h`; the 4.7.0 tuner was
  not opened).
- Failed ideas are absent from the log except where a message mentions them ("various failed attempts" in [bcb7d9b], "another
  attempt at" singular extension and at the draw score). "Never tried" cannot be concluded for anything.

Did not read:
- Source trees other than 3.2.0 / 3.2.1 (search, tuner header), 4.0.0 (scale, tuner, search constants), 4.5.0 (search, eval, pawns,
  endgame, history, tuner header and optimizer, TT header), 5 (network sizes only), 7 and 10 (pruning block of the search, 10 eval
  wrapper), 14 (search, history, move scoring, TT, eval wrapper, time allocation), 4.7.0 (diff of search against 14, weights,
  eval wrapper). 2.0.0 was skimmed only (search conditions and the list of evaluation constants: RFP at depth ≤ 6, null move R 3 or 4, LMR
  `numMoves <= 6 ? 1 : depth/2`, hand-set weights, knight = bishop = 475). Move generation, SMP, the network code,
  the trainer, Syzygy code: not read.
- Diffs: about 25 single commits, listed by hash where used. Everything else is the message plus the release code.
- Of the comparison files: `ETHEREAL-HISTORY.md`, `STOCKFISH-SEARCH-HISTORY.md` and the `../../reference/` sheets were **not** read;
  section 8 therefore rests on general knowledge of those engines and should be checked against those reports.
- Our side: `SEARCH-V2.md` in full; `EVAL-V2-CURRENT-CONFIG.md` §0, §1a and a keyword pass over §1; `OPTIMIZATION_LOG.md`,
  `ROOT_SEARCH_MODEL.md`, `TIME-MANAGER.md` and the king-safety model were not read, so rows 13 to 15 of section 9 are the weakest.

