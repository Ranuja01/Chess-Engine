# How Reckless grew: 2022-12 to 2026-12 (read 2026-12-30)

Reader's report in the format of [`README.md`](README.md). Sources: `E:\chess_data\engines\histories\reckless\logs\*.txt` (1,816 commits),
`src\<release>\` and single `git show` calls on `repo\`. A hash is a commit; "v0.8.0 `search.rs`" is the source tree of that release.
Gains are quoted as the commit gives them: `Elo ± 95%`, time control, SPRT bounds in brackets, games. STC = 8+0.08 s, LTC = 40+0.40 s,
one thread, unless said. Reckless's pawn is about 109 in the later code, so no constant below transfers to our scale.
What section 10 lists as skimmed is the limit of every "never" and "first" in this report.

## 1. The short version

- **Reckless was built twice.** On 2025-02-19 the author deleted the whole search (`0d7655f` "Back to the Future", −1,282 lines:
  alpha-beta, ordering, histories, correction history, time manager) and on 02-20 committed a bare alpha-beta of 141 lines (`e1b91af`
  "Primitive search"), keeping the board, the network and the TT. Everything after was added one part per test. The first 30 days of that
  rebuild are the cleanest record I know of **what each standard part is worth, in which order, on top of a strong evaluation** (table in §3.1).
- **The order of the rebuild was not Stockfish's historical order.** Ordering and TT first; reverse futility before null move; history with
  malus, gravity and threat keys on day 1; LMR on day 3; singular extensions on day 7; correction history on day 11, **before** continuation
  history; killers on day 24 for +2.1 and out again three months later; IIR and ProbCut late and small; check extension +2.3 and out after a month.
- **The stored score as a better node eval has been there since 2023** (`dedb5da`, +10.3 ± 8.4), first with no bound test (v0.7.0
  `alphabeta.rs`), from the rebuild on with one (`d3113cc`, +6.1 ± 4.2). The code keeps **two** numbers: the corrected static eval, used for
  trends (improving, hindsight, move futility, the correction target), and the stored-score estimate, used only where a cut is decided
  (razoring, reverse futility, the null-move gate) and for stand-pat (§3.3).
- **Correction history: six tables at the peak, three kinds at the end.** Pawn (+9.2), minor + major (+17.0), per-colour non-pawn (+11.8),
  last move (+6.9), a second continuation key (+1.3). Major was removed in 2026-01 and minor in 2026-04 at no measurable loss; the size of
  the correction as an "uncertainty" input (LMR +9.2, reverse futility +2.6, futility +1.8/+3.8 LTC) outlived two of the tables (§3.4).
- **Reductions talk to each other through the stack.** A child looks at its parent's reduction and the eval swing across the move and adds or
  removes a ply ("hindsight", +6.0 then +2.9); the re-search after a reduced search goes one ply deeper or shallower by the reduced score (+6.0);
  the reduction can go negative and extend (+2.8). Each needed two to five follow-up fixes for stale stack values (§5).
- **Simplification is half the work.** From the rebuild on, about one commit in six is a removal tested with non-regression bounds.
  Removed for good: killers, counter moves, check extensions, recapture extensions, the null-move history, hindsight TT cuts, eval grain,
  the history factorizers, the LMR log table and, in 2026-05, **the move number itself from the reduction** (§4).
- **Gains shrank from tens to ones within six weeks of the rebuild**, and the test sizes grew with it: 500 to 10,000 games per patch in
  2025-02/03, 50,000 to 270,000 by 2026 for patches of +1. The team kept the bar where it could still see: bounds went [0, 10] → [0, 5]
  → [0, 4] → [0, 3] and non-regression [−5, 0] → [−2.75, 0.25] (§7).
- **Short and long time controls disagreed often enough to change the rules.** Singular extensions were +10 at 8 s and +27 at 20 s; the move
  of singular before the move loop failed STC (−3.95 ± 2.88) and passed LTC; SPSA sessions tuned at LTC or with threads lose at STC by 1.5 to 7
  and were merged anyway (§5, §7).
- **Tuning is a scheduled event, not a finish.** Fourteen SPSA sessions in thirteen months (28,000 to 200,000 games each), worth +3 to +11
  at the control they were tuned at, the first one the largest (§7).
- **The hand-written evaluation lived one year and never got past tables.** PST → tapered → mobility → king-relative PST (own and enemy
  king) → passed and isolated pawns. The largest steps were table shape, not terms (king-relative PST +86.8, enemy-king PST +75.5).
  The network replaced it on 2024-01-22; the search around it was not re-tuned at that point (§3.6).
- **A bug in time management cost about 8 to 10 Elo for six months and nothing caught it** (`40008d8`): MultiPV support (2025-11-20) broke the
  eval-stability counter; the fix on 2026-05-17 gained +10.5 ± 4.8 STC, +7.8 ± 3.7 LTC. Same commit family: thread voting was off for six
  weeks (`ab53147`). Feature work outside the test loop is where their regressions came from.
- **Their own late ideas are path-shaped, not move-shaped:** distance from the last "critical" ply (+2.0), "laterality" (+6.1 STC, +2.2 LTC),
  the gap between the TT move's score and the singular score, the parent's reduction. Static terms in quiet ordering (checks, escapes,
  offense squares, wall pawns) arrived only in 2026 and are already in our brief of 11-06.

## 2. Timeline

Ratings are the README's own table as copied in `reference/reckless-search-brief-2026-11-06.md` (SPCC / CCRL Blitz); the log states none.

| release (window, commits) | added | removed | measured gain of the biggest items | rating |
|---|---|---|---|---|
| **v0.1.0** (2022-12-03 → 2023-05-15, 254) | board, magics, UCI; negamax + alpha-beta + qsearch (`b26a634`); PST (`ff33646`); MVV-LVA; check extension; killers; Zobrist, repetition, iterative deepening; TT (`6658f11`); aspiration; PVS; null move (`a9eb145`); history; staged ordering; mobility; LMR (`ac96e5e`) | time by branching factor (`69d5ace`: "significantly reduces the Elo rating" but removed its noise in testing) | no number anywhere | 2005 |
| **v0.2.0** (→ 2023-10-07, 116) | tapered eval + own weights; tuned weights; PVS + LMR with double re-search; copy/make; fail-soft; reverse futility; static-eval gate on null move | — | `ad319fb` +181.7 ± 109.7 (50 games, 60+0.6) and +133.6 ± 52.1 (150 games, 10+0.1) vs v0.1.0; `4ed8719` +41.9 ± 22.6 (700 games); `6a854ec` RFP +60.6 ± 31.2 (255 games, first SPRT); `b8be645` +44.0 ± 25.8 | — |
| **v0.3.0** (→ 2023-11-06, 36) | asymmetric PST, tuned; king-relative PST; tempo; bench signature; aspiration rework; no TT cut at PV nodes; time management; TT score as eval; adaptive LMR; quiet LMP; history malus | material term, knight mobility (`ac794e8`); UCI `stop` and the search thread (`91779b7`) | `0802105` king-relative PST +86.8 ± 33.8; `ac794e8` +60.8 ± 31.1; `643f5f8` time +51.7 ± 25.2; `43bc78c` malus +37.6 ± 20.8; `87d06bf` +33.3 ± 19.5 | 2616 / 2617 |
| **v0.4.0** (→ 2023-12-13, 46) | futility; log LMR; history gravity; adaptive null move; TT in qsearch; half-size TT entry; no move stored at upper-bound nodes; IIR; enemy-king PST; passed and isolated pawns; history in LMR; improving; delta pruning; adaptive aspiration | — | `793c219` enemy-king PST +75.5 ± 22.4; `39b0305` TT in qsearch +47.0 ± 17.3; `e0e8804` isolated +29.3 ± 13.3; `7d2295f` passed +25.9 ± 12.5; `16ef0a5` delta +25.6 ± 12.4 | — |
| **v0.5.0** (→ 2024-02-04, 38) | **NNUE** (`c9de498`, 12-29, random start, own self-play data; merged `33457c1`, 01-22), hidden layer to 64, then 128 (v0.5.0 `nnue.rs`: 768 → 128); qsearch generates captures only | **the hand-written evaluation** | `49cace1` +44.9 ± 16.9; hidden 64 +59.7 ± 27.2; CReLU +47.1 ± 23.7; `af2a1c1` +91.9 ± 35.0; hidden 128 `a34f6aa` +112.4 ± 28.5; delta-pruning tune +23.9 ± 15.7 | 3240 / 3211 |
| **v0.6.0** (→ 2024-03-22, 79) | OpenBench (`b17117b`, 02-24); own data generator; SCReLU; razoring; node-share time; counter-move and follow-up history; TT score adjusts eval (#10); SPSA (#17); lazy SMP; fractional LMR; deeper re-search after a promising reduced search (#30) | counter moves (in #9 03-04, out #25 03-14) | SCReLU +35.2 ± 20.1; **from 02-25 the messages carry only PR numbers, no result** | — |
| **v0.7.0** (→ 2024-08-23, 67) | SEE pruning and SEE ordering; mate-distance pruning; best-move and score stability in time; hidden 256, 384; output buckets; material scaling | second killer (#53) | `0d825b6` LMP in PV nodes 0.10 ± 2.41 [−4, 0], 40,142 games (first OpenBench-format message) | 3500 / 3422 |
| **v0.8.0** (→ 2025-08-30, 540) | until 2025-02: quiet SEE pruning, capture history, correction history (#75, 2024-10-18; minor, major, non-pawn by 12-07). **2025-02-19: search deleted and rebuilt (§3.1).** Then: everything in §3; Syzygy; FRC; 32 network updates up to (768×4 → 1024)×2 → 16 → 32 → 1; PGO; two co-authors | the old search; killers; check extension; null-move history; hindsight TT cuts; insufficient-material detection; data generator out of `main` | vs v0.7.0: **+334.8 ± 6.4** STC (10,116 games), **+301.5 ± 8.2** LTC (5,004 games) (`697e8a2`); single items in §3 | 3777 / 3765 |
| **v0.9.0** incl. four dev tags (→ 2026-03-01, 294) | threat-input network (`5bc41e8`); NUMA thread pool; MultiPV; root-move rescoring; second continuation correction key; recapture extension; singular before the move loop; adaptive ProbCut; correction history shared between threads; reverse qsearch; first static ordering terms; AGPL | secondary TT aging (reverted); major correction history; eval grain; random eval component; LMR table → `ilog2`; IIR as a step (folded into LMR) | vs v0.8.0: **+62.4 ± 3.3** (UHO, 40+0.4, 10,000 games), DFRC +68.1 ± 3.4, 8 threads +70.9 ± 3.2 (`0e92358`) | 3833 / 3767 |
| **v0.10.0-dev** two tags (→ 2026-05-01, 191) | more static ordering terms; fully legal move generation; LMP overhaul; correction bucketed by fifty-move clock; `|correction|` in futility; noise in reductions for thread divergence | recapture extension; minor correction history; many small rules | `0941ecc` LMP overhaul +3.2 ± 2.2 / +5.3 ± 3.0 LTC; `5e5443d` +2.8 / +9.5 ± 4.1 LTC; `5396028` SPSA 160k +3.3 / +4.3 | — |
| **after the last tag** (→ 2026-12-28, 155) | history pruning (`de645e1`, 2026-05-11); pawn history (`901ad7a`, 06-29); critical-chain and laterality terms in LMR; stable-search aspiration shrink | move count in LMR; both history factorizers; TT score as eval in check | `de645e1` +5.5 ± 3.1 / +4.5 ± 2.7; `40008d8` (bug fix) +10.5 ± 4.8 / +7.8 ± 3.7. **From 2026-09 on: fixes only** (12 commits in four months, one of them a tested hashing change) | — |

## 3. What came in, by subsystem

### 3.1 The rebuild of 2025-02: order and worth of the standard parts

Base: bare alpha-beta + qsearch + iterative deepening (`e1b91af`), with the network of the time (hidden 384, later lines of this log) and
the old TT file. All at 8+0.08 unless noted; bounds [0, 10] on the first day, then [0, 5]. The baseline of each row is the engine with
every row above it, so the numbers do not add up to independent worths.

| day | part (commit) | gain | games |
|---|---|---|---|
| 02-21 | captures ordered by MVV-LVA (`26dea51`) | +615 ± 379 | 160 |
| | TT cutoffs (`09598c4`) | +58.2 ± 24.1 | 542 |
| | TT move first (`63950c9`) | +204.5 ± 45.8 | 208 |
| | PVS (`2fcbe21`) | +11.5 ± 8.7 | 3,230 |
| | reverse futility (`4b0400d`) | +72.9 ± 27.5 | 474 |
| | butterfly history / + malus / + gravity (`63977f5`) | +104.0 ± 21.1 / +36.1 ± 12.6 / +23.5 ± 9.6 | 564 / 1,496 / 2,224 |
| | history keyed by "from attacked, to attacked" (`065f473`) | 8 s: +3.0 ± 3.8 unfinished (15,216); 20+0.2: +8.8 ± 5.6 | 6,512 |
| | TT cutoffs only at non-PV nodes (`de2bfc5`) | +69.7 ± 18.0 | 788 |
| | null move, basic / + depth-dependent reduction (`7a402dc`) | +24.2 ± 10.1 / +60.7 ± 16.4 | 2,174 / 908 |
| 02-22 | keep the old TT move when the new entry has none (`0c1aaac`) | +38.9 ± 12.9 | 1,310 |
| | capture history replaces LVA (`39f824f`) | +6.0 ± 4.3 | 10,008 |
| | never drop into qsearch in check (`5191708`) | +31.2 ± 11.5 | 1,618 |
| 02-23 | **LMR** (`dfdd508`) | **+127.7 ± 21.0** | 520 |
| | captures split good / bad by SEE (`ae4c193`) | +14.1 ± 7.1 | 3,432 |
| 02-24 | late-move pruning (`0148e41`) | +13.7 ± 7.0 | 3,568 |
| | futility pruning (`1eb5fd9`) | +7.6 ± 4.9 | 7,086 |
| 02-25 | skip losing captures in qsearch (`02df275`) | +37.7 ± 11.8 | 1,158 |
| | reduce checking moves less (`c4c1d43`) | +10.9 ± 6.1 | 4,396 |
| | SEE pruning in the main search (`24c0426`) | +18.2 ± 10.8 [0, 10] | 1,398 |
| 02-26 | reduce cut nodes more (`a7df800`) / former-PV nodes less (`02ae3ce`) | +7.4 ± 4.8 / +9.0 ± 5.3 | 6,948 / 5,262 |
| | aspiration windows (`048a5df`) | +9.1 ± 5.5 | 5,426 |
| 02-27 | one ply less at the root after a fail high (`fcea3ee`) | +4.6 ± 3.5 | 12,964 |
| | improving in reverse futility (`f11b799`) / in LMR (`6e42000`) | +5.0 ± 3.7 / +6.0 ± 4.2 | 11,344 / 8,930 |
| | **singular extension** (`8e747f0`) | 8 s: +10.4 ± 5.7; 20+0.2: +27.0 ± 9.5 | 4,276 / 1,522 |
| 03-01 | multi-cut (`a07d93e`) / razoring (`73f2bde`) | +14.2 ± 6.8 / +8.9 ± 5.2 | 2,992 / 5,132 |
| | re-search depth from the reduced score (`0b193c4`) | +6.0 ± 4.2 | 8,696 |
| 03-02 | double extension (`fed6e65`, 12+0.12) / TT in qsearch (`fee774d`) | +9.4 ± 5.4 / +7.5 ± 4.8 | 4,988 / 6,544 |
| 03-03 | cutoff count of the child in LMR (`0f25f89`) | +6.0 ± 4.1 | 8,688 |
| | **correction history**: pawn (`9d45b6e`) / minor + major (`9cfd761`) | +9.2 ± 5.4 / +17.0 ± 7.7 | 5,036 / 2,618 |
| 03-04 | correction applied in qsearch (`7e21eb5`) | +13.9 ± 6.7 | 3,062 |
| | **eval adjusted by the TT score** (`d3113cc`) | +6.1 ± 4.2 | 8,414 |
| 03-05 | 1-ply continuation history (`2dca4d3`) | +6.9 ± 4.6 | 7,266 |
| | static-eval gate on null move (`7e6253d`) | +7.7 ± 4.8 | 6,240 |
| 03-06 | time by the best move's share of nodes (`07fdc3c`) | +17.6 ± 7.5 | 2,352 |
| 03-07/08 | time by PV stability (`f07b341`) / eval stability (`246a521`) | +3.8 ± 2.9 / +6.2 ± 4.1 | 15,462 / 7,744 |
| 03-08 | 2-ply continuation history (`ae53398`) / triple extension (`2168b6b`) / IIR (`52feb07`) | +5.1 ± 3.7 / +4.6 ± 3.4 / +5.1 ± 3.7 | ~10–12k each |
| 03-10 | non-pawn correction, per colour (`8da9bfe`) | +11.8 ± 6.1 | 3,678 |
| 03-11 | `|correction|` lowers the reduction (`3edc87b`) / last-move correction (`be94e64`) | +9.2 ± 5.3 / +6.9 ± 4.5 | 4,962 / 6,902 |
| 03-12/13 | ProbCut (`4b8cfde`) / in the modern form (`0dafd51`) | +4.5 ± 3.4 / +7.2 ± 4.6 | 12,100 / 6,598 |
| 03-13 | null move only at cut nodes (`74abd27`) | +9.2 ± 6.2, bounds [−5, 0] | 3,934 |
| | history in the reduction (`df38213`) | +9.1 ± 5.3 | 4,970 |
| 03-15 | reverse futility returns (eval + beta)/2 (`c5b6133`) | +9.7 ± 5.5 | 4,654 |
| | check extension (`bf3bfb0`) | +2.3 ± 1.9 [0, 4] | 38,118 |
| | maximum time by move number (`5b3924c`) | +24.0 ± 8.7 | 1,870 |
| 03-16 | killers (`7fac4d0`) | +2.1 ± 1.6 | 53,332 |
| 03-27 | fully staged move picker (`db21434`) | +29.8 ± 10.0 | 1,356 |

Readings: (a) ordering by TT move and history, the TT cut, reverse futility, null move and LMR each brought 60 to 200 on this base; nothing
after day 5 brought 30 except the staged picker, a speed item (inference: the earlier picker scored every move at once). (b) Singular
extension was worth 2.6 times more at 20 s than at 8 s. (c) The whole correction-history family (pawn, minor, major, non-pawn, last move, in
qsearch, as an LMR input) sums to about +68 of sequential gains within nine days, more than null move's basic form and far more than
continuation history's +12 (1- and 2-ply; the base already had threat-keyed butterfly history). (d) Killers after continuation history: +2.

**Against Stockfish's order** (from `STOCKFISH-SEARCH-HISTORY.md` §1 and its timeline rows, opened only after §1 to §8 here were written):
- Stockfish started in 2009 with killers, IID and six extensions, and shed them over 15 years (extensions by 2013, IID 2020, killers,
  counter move and check extension 2024). The rebuild never took IID or the old extensions, and took killers and the check extension
  last, for +2 each, and dropped both within three months.
- Stockfish got the singular extension in 2009-11, the hash score as eval in 2010-01, ProbCut in 2011, counter-move history in 2015,
  history pruning in 2016, correction history on 2023-12-31, pawn history in 2023-10. The rebuild: singular on day 7, correction history
  on day 11, hash score as eval on day 12, continuation history on day 13, ProbCut on day 20; history pruning and pawn history in months 15 and 16.
  So the newest Stockfish table (correction) came second among the history-like parts, and two of its older ones came last.
- The ranking of worth agrees with Stockfish's own ablation comments (LMR ~200, shallow move pruning ~170 to 200, singular ~60 to 70, null move
  ~40, ProbCut ~10, razoring and IID ~1 to 2): here LMR +128, null move +24 then +61, singular +10 at 8 s and +27 at 20 s, ProbCut +4.5 then
  +7.2, razoring +8.9, IIR +5.1. First-add values on a short control, so singular reads lower than its long-control worth.
- Both engines dropped the major-piece correction table (Stockfish in the sf_18 window, Reckless in 2026-01); Reckless also dropped minor.

### 3.2 Move ordering and the history tables

- **Before the rebuild:** MVV-LVA (`773ded1`), killers (`6de4b81`), history (`b292ee0`), staged ordering (`6659781`), history malus
  (`43bc78c`, +37.6 ± 20.8), gravity (`fd2792d`, +15.7 ± 11.9), counter-move and follow-up history (#11, #12, 2024-03, no number), capture
  history (#68, 2024-09). v0.7.0 `alphabeta.rs` `update_ordering_heuristics`: one killer, main history by side, continuation history.
- **Quiet history** from the rebuild on: `[side][from attacked][to attacked][from][to]` (`065f473`); a "factorizer" (an unkeyed
  from-to entry added to the threat bucket, `7cd340c`, +3.1 ± 2.4, 22,474 games) lived 13 months and was removed (`8331f4d`, 2026-05-22:
  STC −2.3 ± 1.8, LTC −0.0 ± 1.1, both within [−2.75, 0.25]). The same for captures: in `29251fa` (+3.3), out `56d1f14`.
- **Continuation history:** 1 ply (`2dca4d3`), 2 plies (`ae53398`), a third key (`8045b38`, +4.0 ± 2.8), "more conthist" (`d8e4a3e`,
  +1.7 ± 1.3, 68,780 games); v0.8.0 `update_continuation_histories` writes plies 1, 2, 3, 4, 6 and `score_quiet` reads 1, 2, 4, 6.
  Keyed also by "in check" and "capture" of the earlier move (`6d472b9`: STC −1.2 ± 2.2 failed, LTC +2.7 ± 1.9 passed).
- **Extra write sites,** each +1.5 to +4: after a reduced move's re-search fails high (`dfae39f` +3.7; `41d59ae` +1.5 ± 1.1, 99,256
  games; restricted to after the re-search `f606a19` +3.2); bonus for the opponent's previous move when this node fails low ("prior counter
  move", `51b7617` +3.9, grown in `1ab60ff`, `2667ea3`, `6b2f90c`, extended to captures `a3a0ea1`, then limited to unexpected all-nodes
  `84ca304` +1.7 / +5.2 ± 2.9 LTC); on a TT cutoff (`e8e243a` +3.5, `65f12b1` +2.6); on an alpha raise (`032c42e` +2.6); from a qsearch
  fail high (`fb84e6d` +1.7 / +1.7); from the static-eval swing of the previous quiet move (`16e90b6` +3.6 ± 2.7; v0.8.0 `search`:
  `722 × −(static_eval + parent static_eval) / 128`, clamped to −60 … 128).
- **Malus shaping:** every tried capture is penalised whatever the best move was (`a343123` +1.9 ± 1.4, 63,412 games); malus shrinks with
  the number of tried moves and grows when LMP/futility fired (`30e9f76` +2.0, `abca667` +2.0); decays along the tried list (`5e669a6`,
  2026-05: +4.7 ± 2.8 / +5.2 ± 2.9 LTC); no history update for a lone quiet move at low depth (`1ca2d9b` +2.0).
- **Pawn-keyed history: only on 2026-06-29** (`901ad7a`, +4.4 ± 2.8 / +2.1 ± 1.7 LTC). **History pruning: only on 2026-05-11** (`de645e1`,
  +5.5 ± 3.1 / +4.5 ± 2.7). Both are old Stockfish parts that this engine did without for 14 months after the rebuild.
- **Static ordering terms (2026-02-27 on, mostly by one contributor):** direct checks (`350fc25`, +3.1 / +5.1 ± 2.8), moving out of harm
  (`e034a35`, +2.0 / +2.1), rook and bishop threats seen through a queen (`0edb9cd`, +3.4 / +1.3), offense squares (`fd0a3d1`, `1f6a3a7`),
  rook to the king ring (`3ecd8f9`, later folded into rook offense `500ef87`), wall pawns (`b14be1f`, +1.4 / +2.0), advanced pawn attacks
  (`60899f4`, +2.2 / +2.0). Raising plain history weight still paid in 2026-04: quiet history ×2 (`dad7f7b`, +3.4 / +1.9), counter-move
  continuation weight (`7411ea9`, +4.4 / +3.4).
- **Picker:** fully staged since `db21434`; killers their own stage (`5114896`) until removed; "at most 3 good captures before the quiets
  when the TT move was quiet" (`1396d01`, +1.05 ± 0.76 STC with 203,550 games, +0.85 ± 0.62 LTC with 273,648 games: the largest test in the log).

### 3.3 The stored score as a better evaluation of the node

| when | what | worth | source |
|---|---|---|---|
| 2023-10-31 | "Use TT score whenever possible" | +10.3 ± 8.4 (3,565 games) | `dedb5da` |
| v0.7.0 (2024-08) | `eval = entry.score` whenever an entry exists, **no bound test**; this one number feeds improving, reverse futility, null move, razoring, futility and is what the eval stack stores | no number (#10, 2024-03-05) | v0.7.0 `alphabeta.rs` |
| 2025-03-04 | rebuilt with a bound test: use the TT score if exact, or a lower bound above the eval, or an upper bound below it | +6.1 ± 4.2 (8,414 games) | `d3113cc` |
| 2025-04-14 | the same substitution for the stand-pat score in qsearch | +2.0 ± 1.6 (49,236 games) | `1bf2f0b`; v0.8.0 `qsearch` |
| 2025-04-17 | the TT stores the **raw** network output beside the score, so the correction is re-applied fresh on every probe; stand-pat saved to the TT | +2.0 ± 1.7; +20.3 ± 7.3 under hash pressure; `0f53164` +2.6 | `cf81069` |
| 2025-05-13 | the raw eval is written to the TT at node entry, before any search | +2.0 ± 1.6 (51,342 games) | `b86af16` |
| 2025-09-28 | in check (no static eval): use a bound-aligned TT score as eval | +1.7 ± 1.4; **removed 2026-05-24** (`c117317`, −0.2 ± 1.0 / +0.6 ± 1.5, non-regression) | `c682023` |
| 2026-01-03 | null-move margin by "confidence of the estimated score" | +2.9 ± 2.1 / +1.5 ± 1.2 LTC | `7cf974f` |
| 2026-05-20 | null-move bound adjusted with the TT score (fixed `4f85e01`) | +2.4 ± 1.8 / +1.7 ± 1.3 LTC | `f27c57c` |

How it is used (v0.8.0 `search`, names there: `raw_eval`, `static_eval` = corrected, `eval` = TT-adjusted; newest `search.rs`: `raw_eval`,
`eval` = corrected, `estimated_score` = TT-adjusted):
- **TT-adjusted number:** razoring (`eval < alpha − 305 − 239·d²`), reverse futility, the null-move gate, and in the newest code one LMR
  term for quiets (`418 × clamp(alpha − estimated_score, −65, 91) / 128`).
- **Corrected static eval, never the TT score:** `improvement` (against two plies back), the hindsight depth change, the static-eval
  history bonus, futility of single moves (`static_eval + 107·lmr_depth + …`), and the target of the correction update (`best_score − static_eval`).
- Null move asks for both: `eval >= beta && eval >= static_eval && static_eval >= beta − 15·depth + …` (v0.8.0). So a stored score can
  open the gate but cannot stand in for a bad static eval.
- Reverse futility is refused when the TT bound is upper (`cce8194`, "less than 0.25% probability", +2.0 ± 1.6), and razoring when the TT move
  is quiet (`2b0812d`, +3.6 / +2.5) or the TT bound is lower (`b2ad933`, +1.1 ± 0.8 with 186,484 games / +1.9 LTC).
- The v0.7.0 form shows the opposite choice worked too at that level (one number for everything); the split into two numbers came with the
  rebuild and no commit tests one against the other, so its worth is unknown.

### 3.4 Corrections of the static evaluation

| table (key) | in | worth | out |
|---|---|---|---|
| first version: pawn, then minor, major, non-pawn | 2024-10-18 … 12-07 (#75, #80, #81, #85) | no number | deleted with the search, 2025-02-19 |
| pawn structure | 03-03 `9d45b6e` | +9.2 ± 5.4 | in the newest code |
| minor pieces + kings | 03-03 `9cfd761` (with major) | +17.0 ± 7.7 together | **2026-04-17** `b0ceb62` (+2.2 ± 2.4 / +0.1 ± 1.1 LTC, non-regression) |
| major pieces + kings | same | same | **2026-01-05** `0a79b82` (+1.4 ± 2.0 / +0.4 ± 1.5, non-regression) |
| non-pawn, one table per colour | 03-10 `8da9bfe` | +11.8 ± 6.1 | in the newest code |
| last move (piece, to) | 03-11 `be94e64` | +6.9 ± 4.5 | generalised below |
| move before last | 05-24 `353f4d3` | +3.1 ± 2.4 | generalised below |
| continuation correction (ply −2 entry × last move) | 06-21 `9baf659` | +2.1 ± 1.7 (43,882 games) | in the newest code |
| a second one (ply −4) | 10-10 `6bdc77e` | +1.3 ± 1.1 (102,284 games) | in the newest code |
| all tables bucketed by fifty-move clock | 2026-04-26 `125807e` | +1.3 ± 1.0 / +2.3 ± 1.7 LTC | in the newest code |

- **Update rule** (v0.8.0 `search`, end of node): skipped in check, when the best move is a capture (`48acd17`, +1.9), when the result is
  an upper bound not below the static eval, or a lower bound not above it; bonus `141 × depth × (best_score − static_eval) / 128`, clamped
  to −4038 … +3244 (asymmetric; from SPSA). Updates are allowed inside the singular exclusion search (`4a29d10`, +2.7 ± 3.9, [−5, 0]).
- **Read rule:** sum of the tables (newest `eval_correction`: pawn + two non-pawn + two continuation, divided by 64), added to the raw
  eval after the fifty-move decay `raw × (200 − clock) / 200` (v0.8.0 `corrected_eval`). Also applied to stand-pat in qsearch (`7e21eb5`,
  +13.9 ± 6.7) and kept on when the eval is decisive (`22cdf91`, +4.7).
- **`|correction|` as an uncertainty signal** ("corrplexity"): less reduction (`3edc87b`, +9.2 ± 5.3), wider reverse-futility margin
  (`ad2a326`, +2.6 ± 2.1), smaller triple-extension margin (`1aff779`, +1.6), wider futility margin (`6f3ca28`, 2026-04: +1.8 / +3.8 ± 2.4
  LTC), wider qsearch futility margin (`2b33519`, +1.7 / +0.95 ± 0.65 with 256,268 games).
- **Threads:** sharing the keyed tables between threads failed the one-thread non-regression (−2.0 ± 1.8) and passed with 8 threads
  (+8.6 ± 4.4, `d5c8486`); sharing the continuation ones was reverted in two days for false sharing (`3a66835`).
- Scaling weights per table were added and removed twice (`047cc13`, `1402f96`, `b84dc78`): equal weights were never beaten for long.

### 3.5 Pruning before and inside the move loop

- **Reverse futility:** first search part ever tested (`6a854ec`, 2023). In the rebuild: improving (`f11b799`), less at former-PV nodes
  (`ecd5b25` +3.4), easier at expected cut nodes (`5d10c7e` +4.3), the fail-high return averaged with beta (`c5b6133` +9.7), by
  `|correction|`, unlimited depth with a quadratic term (`3b50b02`, +2.1 / +1.7), a second form (`f89a331`, +4.4 / +2.0; order swapped
  `e116240`; merged away `d8c4748`), "81% of wrong RFP cutoffs are basically depth 1" (`89c3cc6`, +1.3 ± 1.0), more when the opponent has
  no threats (`60a4ce9`, +1.8 / +2.0), continuous improvement instead of the flag (`272be84`, +3.0 / +1.8). Newest form: one inequality
  with depth², improvement, `|correction|`, the threat test, and a `lerp(estimated_score, beta, 0.69)` return.
- **Null move:** 2023 with fixed R (`a9eb145`), static-eval gate (+44.0), depth- and eval-dependent R. Rebuild: +24 basic, +61 with
  depth-dependent R; only at cut nodes (`74abd27`); verification at depth ≥ 16 (`e2f4e0b`, non-regression); not when a singular test is
  likely (`c3f1891`, +2.3); not when the TT move wins a knight or more (`845f49d`, from Seer, +3.4 / +3.7); non-pawn material on both sides
  (`713cbcc`, +1.8 / +0.95 ± 0.70 with 197,160 games); constants by Bayesian optimisation (`ebbb44b`, +2.6 / +2.8). A simplification of its
  conditions (`1928fb9`, passed non-regression with 91,980 games) was reverted three days later (`1b54853`, no reason given).
- **Late-move pruning:** `0148e41`; improving (`a131a51`); less aggressive (`f0cc650`); "unadjusted depth" (`13141b1`, +5.5 ± 3.1);
  overhaul (`0941ecc`); never for checking moves (`5e5443d`, +2.8 / **+9.5 ± 4.1 LTC**); not in a forced win (`4a2efd5`).
- **Futility of moves:** on LMR depth (`2efe79e`, `bc19115`), quiets only, history in the margin (`00915e4` +3.6), a cheap "might give
  check" exemption (`289ade5` +1.6), the pruned bound raises `best_score` (`66d5523` +3.4). **Bad-capture futility** (`43c3fec`, +5.3 ± 3.4;
  refined five times, partly simplified `14d0f02`).
- **SEE pruning:** thresholds from move score and history (`e7551df` +4.0, `a1024ac` +3.1), pins in SEE (`960e9cc` +1.4, `8d85377`
  +1.7 / +3.8), promotions (`3cbb36d`), never positive (`c182e56` +2.2), quiet margin by static eval (`6ff2105` +2.2), no pruning of
  quiet blockers in check (`3cebc77`, +3.1 / +1.6).
- **ProbCut:** late and small (+4.5, +7.2); only at cut nodes (`e94ebf0`: 95.45% of its cutoffs were there, +1.5); not with a quiet TT
  move (`dcb649b`, "1% probability", +1.9); adaptive depth by the qsearch result (`08adcff`, +5.1 / +3.4); tighter guard (`f846c12`, +6.4 / +1.6).
- **Razoring:** `73f2bde` (+8.9); before null move; guarded by TT move and bound (§3.3).
- **Qsearch:** skip losing captures (+37.7), TT (+7.5), evasions (#158) then limited (`b98b998`, +1.8 ± 1.3, 75,058 games), futility
  (`c372515`, +2.2), LMP (`d14dc29`, +5.5), SEE pruning (`9f967d8`, +5.1), upcoming-repetition test (`0c0b2e1`, +1.5), fail-high return
  averaged with beta (`0426fe6`, `836d295`, `b35135c`: +1.35 ± 0.92 with 144,952 games), "reverse qsearch" (§8).

### 3.6 The hand-written evaluation and the coming of the network

- 2023-01-23 material (`eda055b`) → 02-04 PST from the "Simplified Evaluation Function" (`ff33646`) → 05-01 mobility (`f80524c`) →
  05-18 tapered (`28733ce`) and own weights (`ad319fb`, +134 to +182 on 50 to 150 games) → 05-25 tuned (`4ed8719`) → 10-13 asymmetric PST
  with the material term and knight mobility removed (`ac794e8`, +60.8) → 10-17 king-relative PST (`0802105`, +86.8; the refactor before
  it was accepted at −21.2 ± 16.5 as a step toward it, `3a9cdae`) → tempo (+25.7) → 11-25 enemy-king-relative PST (`793c219`, +75.5) →
  passed pawns (+25.9), isolated pawns (+29.3).
- Final form, v0.4.0 `evaluation.rs` (136 lines): two PST sets indexed `[own king square]` and `[enemy king square]` per piece and square,
  mobility tables for bishop, rook and queen, passed pawn by square, isolated pawn by file, tempo 15, a 24-step phase. **No king safety, no
  threats, no pawn structure beyond those two, no endgame knowledge.** The weights are a binary file; the tuner is not in the repo.
- How far it got: v0.3.0 (before enemy-king PST and pawns) is 2616 on the README's list; v0.4.0 has no entry; v0.5.0 with the network is
  3240. So the hand-written peak is somewhere between, not stated anywhere I read.
- The network (hidden size at introduction not read) → 64 (+59.7) → CReLU (+47.1) → `af2a1c1` "Upload a network" +91.9 ± 35.0 →
  128 (+112.4). Whether any of these tests has the hand-written eval as its baseline is not stated; the branch was merged on 2024-01-22.
- **What changed in the search when it came: almost nothing.** Between `c9de498` and v0.5.0 the only search commits are a delta-pruning
  tune (`5a34679`, +23.9 ± 15.7) and a mate fix. `RFP_MARGIN` is 75 in v0.2.0 `alphabeta.rs`, in v0.5.0 `selectivity.rs` and still in
  v0.7.0 `parameters.rs`; futility 125 → 130. The eval scale was raised two months later (#33) and SPSA first ran on 2024-03-09 (#17).
  The real answer to "what does a network want from the search" is the rebuild a year later (§3.1), not this transition.

### 3.7 The root and time management

- **Time, old:** branching-factor rule removed in the first month (`69d5ace`); `main / moves_to_go + inc` (v0.2.0 `timeman.rs`);
  "Optimal time management" +51.7 ± 25.2 (`643f5f8`); node share, best-move and score stability in 2024 (no numbers).
- **Time, rebuilt:** node share of the best move +17.6 (`07fdc3c`; not at low depth +5.1); PV stability +3.8; eval stability +6.2;
  soft limit by move number +5.2 and **hard limit by move number +24.0 ± 8.7** (`5b3924c`); score trend +4.3 ± 2.9 LTC (`aebbcd6`);
  tighter node-share bounds +3.2 (`26df4c8`); **a constant hard-limit share** +8.2 ± 3.7 / +5.9 ± 3.0 LTC (`d4682b5`; v0.9.0 `time.rs`
  `hard_scale = 0.742` of the remaining time where v0.8.0 had 0.135 … 0.28); best-move changes +4.0 ± 2.7 LTC (`781078d`); node-share
  constants from Berserk +4.5 / +4.5 (`b6c14b9`). v0.9.0 `search.rs` `multiplier`: five factors multiplied (node share, PV stability, eval
  stability, score trend, best-move changes). Less time on recaptures came in at +4.5 / +4.9 (`2d0996e`) and went out ten weeks later (`e4743db`).
- **Root:** aspiration +9.1; one ply less after a fail high +4.6; delta from the squared average score +4.6 (`800881b`); average of scores
  as the centre +4.8 (`b761f1a`); delta grows with the number of fail highs +2.0; alpha adjusted after a fail high +2.5 (`22b3841`);
  asymmetric growth +1.4; fail lows enter the average with a weight +2.2 (`04dbbde`); smaller first window after stable searches
  (`4192617`, 2026-07: +4.6 / +2.1). Root moves kept as a list with scores and node counts (`6817b4d`) and re-sorted after each aspiration
  attempt (v0.8.0 `start`; `1163229` +2.7). At the root: no LMP (`95c003c`), no fail-high blending (`f66435e`, +1.5), no deeper/shallower
  re-search (`5cd7c69`, +1.1 ± 0.8 with 170,958 games). "Optimism" by side from the average score (`7fe7482`, +1.8 / +2.4).
  The window width relative to the root window enters LMR (`ec4ec41`, +5.3); the same idea applied to pruning was merged (+1.4) and reverted in two weeks (`20d17ae`).
- There is no separate root search function and no pre-ordering pass: the root is the same `search` with `NODE::ROOT`.

## 4. Taken out, undone or simplified

| what | in | out | life | stated reason / test | back? |
|---|---|---|---|---|---|
| time by branching factor | 2023-02 (`07571f1`) | `69d5ace` 2023-02-24 | days | "random noise and difficulties in benchmarking", knowingly at an Elo loss | no; node-share time in 2024 does the same job |
| material term, knight mobility | 2023 | `ac794e8` | 5–8 months | folded into asymmetric PST, +60.8 | no |
| UCI `stop`, search thread | 2023-02 | `91779b7` 2023-10 | 8 months | simplicity | yes, `d548c98` 2025-04 |
| counter moves | #9 2024-03-04 | #25 2024-03-14 | 10 days | none (continuation history had come in #11, #12) | no |
| the whole search | 2023-01 … | `0d7655f` 2025-02-19 | 2 years | rebuilt "from the ground up" after the FIDE & Google challenge (`697e8a2`) | rebuilt |
| check extension | `bf3bfb0` 03-15 (+2.3) | `87abfeb` 04-17 | 1 month | −0.3 ± 1.5 [−4, 0], 58,032 games | no ("reduce checks less" stays) |
| null-move history | `f5cfe9d` 04-12 (+2.0, 52,018 games) | `e60d3f3` 04-28 | 16 days | +2.0 ± 2.9 [−4, 0] | no |
| hindsight TT cutoffs | `f1cb6a7` 05-13 (+1.5 ± 1.1, 114,356 games) | `4d9874d` 06-21 | 5 weeks | +0.3 ± 1.4 [−3, 0] | no |
| killers | `7fac4d0` 03-16 (+2.1) | `342880a` 06-19 | 3 months | +0.5 ± 1.6 [−3, 0], 47,676 games | no |
| insufficient-material detection | old | `81daa9c` 2025-05 | — | +1.0 ± 1.8 [−3, 0] | partly (`e3756af` 2026-03, +2.5 / +1.8) |
| secondary TT aging | `4e1c372` 09-20 (+1.8) | `98b4f1e` 10-03 | 2 weeks | reverting gained +3.9 ± 2.9 at 8 threads, 40+0.4 | no |
| root-delta in pruning | `38c3a4a` 12-05 (+1.4) | `20d17ae` 12-20 | 2 weeks | revert passed LTC [−3, 0] | no |
| eval grain (round to 16) | `b237104` 2025-06 (+1.9) | `ff8d0eb` 2025-12-31 | 6 months | LTC +1.7 ± 2.1 [−3, 0] | no |
| random ±1 in the eval | 2025 | `7eb0aaa` 2025-12 | — | non-regression | as a randomized draw score (`83108f9`, `9c60b44`) |
| LMR log table | rebuild | `e088b91` 2025-11 (`ilog2`) | 9 months | float non-determinism across platforms | log terms back `08a4711` 2026-01 (+2.5 / +1.7), out `6141bc8` 2026-02 |
| major correction history | 2025-03 | `0a79b82` 2026-01-05 | 10 months | non-regression (§3.4) | no |
| recapture time factor | `2d0996e` 11-06 | `e4743db` 2026-01-14 | 10 weeks | non-regression | no |
| IIR as a depth step | `52feb07` 2025-03 | `d1f3374` 2026-02-15 | 11 months | became an LMR term (cut node without TT move); −0.3 ± 0.8 with 195,882 games | as that term |
| hindsight reductions for the full-depth search | `54c587f` 2025-08 (+3.9 LTC) | `4dff58d` 2026-02 | 6 months | non-regression | no |
| recapture extension | `8d37736` 11-06 (+6.4 / +6.1) | `fafb949` 2026-04-02 | 5 months | −0.1 ± 1.1 / +0.3 ± 1.3 | no |
| minor correction history | 2025-03 | `b0ceb62` 2026-04-17 | 13 months | non-regression | no |
| move count in the reduction | rebuild | `c67b117`, `146f651` 2026-05-14 | 15 months | removal **gained** +3.2 ± 2.3 [0, 3] STC | no |
| quiet and capture history factorizers | 2025-04 | `8331f4d`, `56d1f14` 2026-05 | 13 months | non-regression | no |
| TT score as eval in check | `c682023` 2025-09 | `c117317` 2026-05 | 8 months | non-regression | no |

Pattern: nearly every removed part had passed a test of +1.5 to +6 when it came in. The removals are not reversals of error so much as
proof that a small gain measured on one base is gone a few hundred patches later. Counted from the titles (Simplify / Remove / Revert):
38 of 540 commits in the v0.8.0 window, 55 of 294 in the v0.9.0 window, 61 of 191 in the v0.10.0-dev window, 41 of 155 after it.

## 5. Worked only after something else

1. **LMR on former-PV / cut-node flags needs the flags to be right first.** "Reduce cut nodes more" (+7.4) and "former-PV less" (+9.0)
   passed on 02-26; from then on a string of fixes in the log is about those flags and the stack values being stale: `086a8d5` (TT
   move in the singular search), `e42e5ca` (hindsight applied twice in the exclusion search), `b20620d` (hindsight in ProbCut "using
   garbage values", +1.8), `b7cef0b` (same in null move), `125384f` ("cuts a feedback loop created by assigning initial_depth after
   hindsight reductions", +3.1), `8eb70ec` (exclusion search overwriting the parent's former-PV flag, 2026-05). Evidence that the
   interacting-reduction design pays only with clean per-ply state, and that each new consumer of the stack re-opens it.
2. **Hindsight needs a trustworthy static eval at both plies.** The first form (`c56a59b`, +6.0) came 4 weeks after correction history and
   TT-stored raw evals. Its refinements say when the eval is *not* to be trusted: not at old PV entries (`1e5f68b`, "the static eval is not
   relevant anymore for such entry", +1.8), not across null moves (`6503511`). No test of hindsight without correction history exists. (inference
   for the dependency; the order is from the log.)
3. **Tablebases hurt until the graph-history problem was mitigated.** `e4d7d8a`: on the fortress book TB support was −6.4 ± 4.1 without,
   and +7.2 ± 3.3 with, the fifty-move-clock key in the hash (`9ff4965`, itself +9.7 ± 4.1 on fortress positions).
4. **Singular before the move loop only works at long control.** `88a8173`: STC −3.95 ± 2.88 (failing [−3, 0]), LTC +1.20 ± 0.96 with
   116,016 games, merged. Later singular changes repeat it: `ffafc7a` STC −0.3, 7 threads LTC +3.4; `d20f8c6` (low-depth singular) STC
   −0.6 ± 1.9, LTC +1.1 ± 0.8 with 157,644 games; the first singular test itself (+10 at 8 s, +27 at 20 s).
5. **The multilayer and threat networks needed speed work to show at game speed.** Input buckets: fixed nodes +25.5, STC +3.4, and the
   accumulator cache the same day +16.0 (`9d8cff5`, `0463b16`). Threat inputs: fixed nodes **+53.4 ± 2.4**, STC +4.2, LTC +6.9
   (`5bc41e8`), followed by some 15 speed patches of +1.5 to +6 each at 4+0.04 (`381ac2f` … `2a84742`, `45d9cc5`). Net v54: fixed nodes
   +19.6, STC −2.6, LTC +0.5, merged on an endgame book (+14.0) and 8 threads (+2.2) (`d52b702`).
6. **History pruning and pawn history worked late, after the history tables had been reshaped many times.** No earlier attempts are in the
   log (selection: failures are not committed), so "tried and failed before" cannot be shown; what can be shown is that they passed at
   +4 to +5 on a base where almost nothing else did (2026-05/06).
7. **`|correction|` in futility passed in 2026-04, thirteen months after it passed in LMR**, and three weeks after the minor table left.
   Whether it had failed earlier is not in the log.
8. **Staged picker after the histories.** The fully staged picker (+29.8) came five weeks into the rebuild, after every ordering signal;
   the TT-move stage alone had been a non-regression (`9af0712`: fixed nodes +0.3, STC +7.7 ± 5.7 on [−5, 0]). The saving is in not
   scoring what a cutoff makes unnecessary, so it grows with the cost of scoring (inference).
9. **A contradiction to the pattern "small parts need the big ones first":** killers (+2.1) and check extension (+2.3) passed *after* everything
   else and were removed; on the 2023 base killers were added ten days after the first search and stayed two years, never tested alone.

## 6. Tried more than once

- **TT score as eval:** 2023 unconditional → 2024 "adjust" (#10) → 2025 bound-tested, and split from the static eval. What stayed: two
  numbers with different consumers (§3.3).
- **Correction history:** 2024-10 (four tables, no numbers) → rebuilt 2025-03 in nine days → pruned to three kinds by 2026-04. What stayed:
  keys with a clear structural meaning (pawns, each side's pieces) plus move-sequence keys; the piece-class splits did not.
- **Killers:** two per ply (2023) → one (#53, 2024) → reset rules (#22, #34) → rebuilt as +2.1 → own stage → removed. Never stayed.
- **Counter moves:** 10 days in 2024; never rebuilt as a move, only as continuation history.
- **Check extension:** on in v0.2.0 (`depth += in_check`); moved in and out of the move loop three times in 2024 (#19, #40); rebuilt +2.3; removed.
  The surviving forms are indirect: checks reduced less, no LMP / bad-capture futility / qsearch LMP for checking moves.
- **Razoring:** 2024-02 (#3), moved before null move (#83), rebuilt (+8.9), "unadjusted depth" (+3.3), "current depth" (`b41e745`,
  −0.2 ± 1.0 non-regression), TT guards 2026. Stayed each time.
- **IIR:** 2023-11 (+12.5) → rebuilt (+5.1) → cut nodes only → an LMR term.
- **Reduction base formula:** fixed 3 plies (v0.2.0) → "adaptive" → `0.75 + ln d · ln m / 2.25` (`3cdf9a4`, +7.0 ± 5.1) → fractional
  (#29, #60) → 1024-unit table plus about fifteen terms (v0.8.0) → `ilog2` → log terms in, out → **no move number at all**: newest `search.rs`
  starts from `269 × ilog2(depth)` and gets "lateness" only from history, bound state and the path terms.
- **Aspiration:** five generations (2023-02, 2023-10 +21.4, 2023-12 +19.3, rebuild +9.1 and eight refinements, 2026-07 stable shrink).
  Each rewrite passed; "simplify aspiration" passed non-regression four times (`0a2f553`, `a6b57b3`, `b45334b`, `981451c`).
- **Null-move conditions:** tweaked or simplified at least 14 times after the rebuild; one simplification reverted without a test line.
- **Do-deeper / do-shallower margins:** `0b193c4` → depth-scaled (`2aedbaf`, +1.6) → also for the PV search (`0a75898`, +2.7) → "actual
  subtree depth" (`87ae032`, +1.3 / +1.1 with 151,926 games) → both margins simplified back to constants (`0ba110c`, `8d1083a`).
- **Sharing correction history between threads:** keyed tables stayed; continuation tables reverted (false sharing).
- **Hard time limit:** by move number (+24.0) → reduced at high move numbers (non-regression) → a constant share (+8.2 / +5.9).

## 7. How they worked

- **Four periods.** (1) 2022-12 to 2023-05: no testing; features in the order of a tutorial. (2) 2023-05 to 2024-02: matches of 50 to 700
  games against the last release at 60+0.6 and 10+0.1, then from 2023-10-04 an SPRT per patch ("Dev vs Main", 250 to 9,500 games; gains of
  +10 to +90) and a bench signature in every message from 2023-10-20. (3) 2024-02-24 on: OpenBench; for a year the messages hold only PR
  numbers. (4) From the rebuild: every functional commit carries its result.
- **Bounds and controls after the rebuild.** Gainers [0, 10] (day 1), [0, 5], [0, 4.5] (2025-03-28), [0, 4] (04-05), [0, 3] (06-26).
  Non-regression [−5, 0] → [−4, 0] → [−3, 0] → [−2.75, 0.25] (2025-11-19). STC 8+0.08; LTC 40+0.40 added as a second stage for networks,
  tunes and anything depth-sensitive from 2025-05, for most search patches from 2025-12; VLTC 120+1.2 twice; speed patches at 4+0.04;
  thread patches at 5+0.05 and 25+0.25 or 40+0.40 with 4 to 8 threads; networks also at fixed 25,000 nodes. Special books for special
  parts: fortress, endgame, DFRC, and a mate-finding suite with counts in the message (`b766b74`).
- **Counting before patching.** Several messages quote a measured event rate as the reason: "95.45% of the cutoffs" at cut nodes
  (`e94ebf0`), "81% of wrong RFP cutoffs are basically depth 1" (`89c3cc6`), "less than 0.25% probability" (`cce8194`), "1% probability"
  (`dcb649b`). The tree has `dbg_hit` / `dbg_stats` helpers for it (v0.8.0 `search.rs` imports).
- **Tuning.** SPSA through OpenBench over an `spsa` build feature (v0.9.0 `parameters.rs`: a macro that turns constants into UCI
  options; the list of tuned names is not in `main`). Sessions and what they were worth when merged:

  | date | session | result at merge |
  |---|---|---|
  | 2025-05-02 | LTC, 200k games (`11b7a60`) | STC −1.6 ± 3.1; **LTC +11.0 ± 5.1** |
  | 05-16 | 79k (`512a006`) | LTC +5.9 ± 3.6 |
  | 06-01 / 06-02 | 50k, 46k (`bd78aa7`, `377c67d`) | STC +5.2, LTC +8.2 ± 4.3; LTC +3.9 ± 2.7 |
  | 07-13 | 4 threads, 61k (`5ab9cba`) | STC −1.5 ± 2.4; LTC +0.8 ± 1.7; 4 threads LTC +6.6 ± 3.3 |
  | 08-20 / 09-17 | 28k, 37k (`bf5cf66`, `353bdb5`) | LTC +4.3 ± 2.6; 60+0.6 +3.7 ± 2.4 |
  | 11-21 | LTC, 197k (`967b6cd`) | LTC +4.0 ± 2.5 |
  | 12-03 / 12-11 | threads 132k; LTC + threads 74k after the new network (`ea92965`, `9565fa8`) | +2.6 (4 threads); STC +10.9, LTC +7.8, threads +2.4 |
  | 2026-01-11 | LTC, 8 threads, 56k (`0c92821`) | 8 threads +2.9 ± 2.2; **one thread LTC −3.3 ± 3.1, STC −6.9 ± 4.4** |
  | 04-06 | threads, 108k (`0f12e6c`) | STC −6.5 ± 4.3; 8 threads +10.0 ± 4.7 |
  | 05-01 / 05-12 / 06-06 | LTC 160k; threads 95k; threads 200k | +3.3 / +4.3; STC −1.4, threads +2.3; threads +3.6 ± 2.5 |

  About monthly; the largest gains are the first session and the one after a network of a new shape. They accept a loss at the control
  they do not target. Small parameter groups were also fitted by Bayesian optimisation (null move `ebbb44b`; an LMP formula by Optuna
  with a Gaussian process, `81030de`, +3.9 / +5.2).
- **Quiet stretches** are filled with simplifications, speed (PGO +10.0 `ef0d974`; large pages +4.3 at 16 MB and +9.0 at 128 MB hash
  `0ca82d9`; unsynchronised counters +13.7 `8921c42`; prefetch variants +1 to +6), and correctness (pseudo-legality, repetition, TB, mate scores).
- **Non-functional refactors are tested too** (`6575160`, `0068522`, `85d9fea` …), on [−5, 0] or [−3, 0].
- **People:** one author until 2025-03; then two co-authors (search; networks and hardware), and from late 2025 about ten contributors.
  By author lines in the log from the v0.8.0 window on: Surkov about 715, Shahin 161, protonspring 111, "87" 60, Adarsh Das 49. Idea credits in messages
  name Stockfish contributors (Vizvezdenec six times), Seer, Berserk, Viridithas, PlentyChess, Monty.
- **Change of pace:** commits per month: 126 in 2025-03, 40 to 100 through 2026-05, then 23, 19, 9, 1, 6, 2, 3 from 2026-06 to 2026-12, nearly all fixes. The log does not say why.

## 8. Unusual

- **Deleting a working 3500-level search to rebuild it in measured steps**, and reaching +300 over the old one in six months (with network
  growth in the same window; the split is not measurable from the log).
- **Fail-high returns are blended toward beta at every cut site** ("fail-middle" in `c5b6133`, later "fail-firm"): reverse futility
  `(eval + beta)/2`, qsearch stand-pat and cutoffs, the main search's final score `(score × depth + beta)/(depth + 1)` (`cf07a1b`,
  +2.4), multi-cut (`0d9ac30`, +4.3 / +4.5), ProbCut (`c23dfb3`, +2.4 / +3.4). Not at the root (`f66435e`).
- **Reverse qsearch** (`ae47783`, 2026-01: LTC +1.13 ± 0.88, 138,604 games): a non-PV qsearch node whose TT entry holds a quiet move
  goes back into the main search at depth 1 (guarded by a flag against recursion; a null-move loop it opened was fixed in `82df69a`;
  not for upper-bound entries, `44ce4cd`, +2.7 LTC). Two months later it was reduced to its core (`9895457`, non-regression +2.0 / +4.5
  ± 3.1 LTC): no return to the main search; qsearch simply does not skip quiet moves when the TT move is quiet and its bound is not upper.
- **Path terms in the reduction** (newest `search.rs`): plies since the last "critical" ply, i.e. since the line last took a reduced
  search or a non-first move (`3de3973`, +2.0 / +1.8); "laterality" carried down the stack and applied at non-PV nodes (`6463dd3`, +6.1 ±
  3.2 / +2.2 ± 1.7); the parent's reduction compared with one's own (in the code; commit not identified); more reduction after child
  cutoffs at a node expected to fail low (`0efe38e`, +3.1 / +4.1); TT-move score minus singular score.
- **A deterministic dither on the reduction** `(nodes + thread id × 27) % 128 − 59` (`0bf14a3`): passed as a thread-divergence patch
  (8 threads +3.2 ± 2.4) and as a one-thread non-regression (−0.1 ± 1.0).
- **Histories keyed by attack state from the first day** of the rebuild, before continuation history existed.
- **Static-eval-swing history** and **prior-counter-move bonus** as regular history write sites (credited to Stockfish contributors in
  `1ab60ff`, so not own; unusual only in how many variants were tested).
- **Search-depth-aware TT use:** the TT cut needs `tt_depth > depth − (tt_score <= beta) − (bound exact)` and agreement with the predicted
  node type below depth 6 (v0.8.0 `search`; `5f2f162` +3.7, `fd152d7` +1.9); no TT cut at fifty-move clock ≥ 90.
- **Left out for good, as far as the tree shows:** killers, counter moves, check / recapture / passed-pawn extensions, IID, a history-based
  "late" counter in LMR, a separate root search. Present but very late: history pruning, pawn history.
- **Ideas that read as their own** (no credit line; origin not verified): null-move history (removed), hindsight TT cut (removed), the
  speculative "might give check" test in futility, adaptive ProbCut depth, reverse qsearch, critical-chain length, laterality, the
  capture cap after a quiet TT move. Their summed sequential worth among those still in is roughly +15 to +20 at STC; no single one exceeds +6.

## 9. Against our engine

Our side from `current/SEARCH-V2.md` (section named) at gen 7.15. No ranking.

| # | Reckless had | AlphaUX has | status |
|---|---|---|---|
| 1 | TT score as a second, cut-only node estimate beside the corrected static eval (§3.3) | §2 "node-entry eval": the static eval with correction, no stored score; the idea is under design (branch `tt-eval`, commit `af623b1`) | we do not have it |
| 2 | Correction tables: pawn, per-colour non-pawn, two continuation keys; minor / major dropped | §2 `CORR2`: pawn, white non-pawn, black non-pawn; read at reverse futility only | we have it in another form |
| 3 | Correction applied to qsearch stand-pat (+13.9) | §5 S4: `CORR2_QS 0` after #339 measured a fifth more wrong stand-pat cuts | we tried it (worse on the wrong-cut count; not a games verdict) |
| 4 | `|correction|` widens margins and lowers reductions | not in §2 or §3 | we do not have it |
| 5 | Child changes its depth from the parent's reduction and the eval swing (hindsight) | not in §2 or §3 | we do not have it |
| 6 | Re-search one ply deeper / shallower by the reduced score | §3 "± 1 re-search" `SV2_RESEARCH_ADJ`, built, off | we have it in another form (off) |
| 7 | Continuous `improvement` in reverse futility, LMP, LMR, null-move margin | §2 reverse futility by improving (on); §3 `LMP_NOTIMP_CUT` off, `LMR_NOTIMP_RED` parked (#345) | we have it in part; LMR form tried (+2.25% nodes, parked) |
| 8 | Singular with double / triple extension, multi-cut, negative extension, pre-loop | §2 singular (gen 7.14): one ply, multi-cut, negative extension, isolated exclusion search | we have it in another form |
| 9 | Check extension removed; checks only exempt from pruning / reduced less | §3 check extension on (`CHECK_EXTENSION 3`, capped per path, SEE-tested) | we have it (they dropped it) |
| 10 | Killers and counter moves removed; continuation history 1/2/4/6 | §4 ordering uses killers, counter-move, frequency; `CONT_FORM` built, off, parked (#351) | we have the parts they dropped; theirs tried (unresolved) |
| 11 | Quiet history keyed by from/to attacked | §5 "Not built yet: … the from-to-attacked history"; threat-aware ordering `THREAT_ORDER_W` (§4) | we have it in another form |
| 12 | Staged picker, TT move first (+29.8 as the last ordering step) | §4: move-list cache with promote-to-front; staged picker designed, not built | we have it in another form |
| 13 | Fail-high scores blended toward beta at every cut site | not in §2–§4 | we do not have it |
| 14 | Null move only at cut nodes, with eval and static-eval gates | §2 null move: ply gates per side; `ENABLE_NULL_EVAL_GATE` off | we have it in another form |
| 15 | Monthly SPSA of all search constants, 28k–200k games at LTC, +3 to +11 each | SEARCH-V2 §5 block tunes; block 3 ended with no lever agreeing between two runs of 12,800 games (commit `af623b1`) | we have it in another form |

## 10. What I could not settle, and what I did not read

**Could not settle**
- How strong the hand-written evaluation was at its end (v0.4.0 has no rating in anything read), and whether any network test in the
  v0.5.0 window used it as baseline.
- How much of v0.8.0's +335 over v0.7.0 is search and how much is the network (32 network updates in the window; no ablation in the log).
- What every commit of 2024-02-25 to 2024-04-10 and most of 2024-08 to 2025-02 was worth: the messages hold PR numbers only. The numbers
  may exist on the project's OpenBench server or in the pull requests; I did not go to the network.
- Which constants an SPSA session touches and by how much (the tuned list is not in `main`; the session commits were not diffed).
- Whether history pruning, pawn history, `|correction|` in futility were tried and failed before they passed (failed tests are not committed).
- Which of §8's "own" ideas exist elsewhere first. The messages credit freely but not always.
- Why development slowed to fixes after 2026-08.
- The Stockfish order comparison at the end of §3.1 rests on `STOCKFISH-SEARCH-HISTORY.md` §1 and timeline rows found by keyword only;
  its subsystem sections were not read against this report part by part.

**Read fully:** logs v0.1.0 to v0.8.0 and the four v0.9.0-dev tags plus v0.9.0 (titles, results and message bodies; pentanomial lines,
bench lines and co-author lines stripped). **Read as one-line digests** (title + up to three results, message bodies dropped, cosmetic and
SIMD-only titles filtered): both v0.10.0-dev tags and `zz_after_last_tag.txt`.

**Code read:** v0.2.0 `search/alphabeta.rs`, `evaluation.rs`, `timeman.rs`; v0.4.0 `evaluation.rs`; v0.5.0 `search/selectivity.rs`,
head of `nnue.rs`; v0.7.0 `search/alphabeta.rs`, `search/parameters.rs`; v0.8.0 `search.rs` (main search whole, qsearch head, correction
and history helpers), `movepick.rs` scoring, `history.rs` layout, `time.rs`, `evaluate.rs`; v0.9.0 `search.rs` by search for the eval,
singular, correction and time-multiplier parts, `time.rs`, `parameters.rs`; newest `search.rs` (`git show HEAD`, 2026-12-28): eval
formation to reverse futility, both reduction blocks, correction helpers. `git show` of `0d7655f`, `e1b91af`, `ae47783`.

**Not read:** any `transposition.rs`; `movepick.rs` and `history.rs` after v0.8.0 (covered for 2026-10 by the brief of 11-06); v0.1.0,
v0.3.0, v0.6.0 trees; the 2024 correction-history code; the network code and the network repository; all diffs except the three above;
our `EVAL-V2-CURRENT-CONFIG.md`, `OPTIMIZATION_LOG.md`, `TIME-MANAGER.md` and `ROOT_SEARCH_MODEL.md` (section 9 therefore has no root or
time row for our side).
