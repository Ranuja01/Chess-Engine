# Timeline (oldest first)

Releases, rating estimates, notable games, and the start and end of major arcs. Paths are relative to `NN Engine/dev_notes/`; `OPTIMIZATION_LOG <date>` is the entry with that date in `current/OPTIMIZATION_LOG.md`; `memory: <name>` is a note in Claude's project memory.

Notes on the numbers:
- Elo figures are the measured difference against the previous production build unless stated, with the 95% range or ± where the source gives one.
- Bench = WAC 300 at depth 10: solved / nodes / printed EBF. Fingerprints identify a build; they are not strength.
- chess.com and Chessiverse bot ratings are those sites' own bot scales, not comparable to CCRL or FIDE.
- CCRL estimates are approximate: the anchor's own error and a time-control/hardware gap come on top of the statistical range.

| date | milestone | numbers | source |
|---|---|---|---|
| 2020 | Owner starts a chess engine by hand in Python | depth 3 in about a minute, depth 4 several minutes | memory: engine-name-is-alphaux |
| 2024 (approx.) | Owner's Medium article on creating the engine, already named AlphaUX (mostly Cython, some C++) | — | memory: owners-engine-origin-article · memory: engine-name-is-alphaux |
| 2025-05 (approx.) | NNUE attempt; decision to build a strong HCE first | — | memory: owner-writing-sequel-article |
| 2025-05-08 → 2025-07-10 | Owner's 2025 solo work: eval first, the C++ port (2025-05-26 / 06-01), then search features and the bishop system | — | memory: owner-writing-sequel-article |
| 2026-06-03 | Claude-assisted work recorded in OPTIMIZATION_LOG begins (correctness / infra); first checkpoint commit 2026-06-04 | — | OPTIMIZATION_LOG "CORRECTNESS / INFRA (2026-06-03)"; memory: near-miss-rule-is-a-guard-keep-the-protection-cut-the-cost |
| 2026-06-04 | Speed track result and the EBF pivot | bench time ~16.7 s → ~9.2 s; EBF ≈ 3.4; first-move cutoffs 91.9% | OPTIMIZATION_LOG 2026-06-04 and "Post-speed-track strength arc" |
| 2026-06-11 → 06-15 | Eval-speed track shipped (cheap bishop complex, rook mobility surrogate, attack-layer caches) | +8.6% NPS; self-play +11.2 ± 20.7 (1,487 games) | OPTIMIZATION_LOG "Eval-speed track" |
| 2026-06-15/16 | EBF sprint: late-move pruning + quiet re-sort shipped | +59.2 Elo | OPTIMIZATION_LOG "EBF sprint" |
| 2026-06-21 | Controlled check extensions (`SEE_EXTEND_MARGIN` 300) shipped | +43.9 [+22.8, +65.3]; WAC 258/300, nodes −27.5% | OPTIMIZATION_LOG "SEARCH/EBF campaign (2026-06-21)" |
| 2026-06-26/27 | Collapse-elimination bundle shipped (from chess.com Tal-bot losses) | +38.7 ± 27 (875 games) | OPTIMIZATION_LOG "COLLAPSE-ELIMINATION campaign" |
| 2026-07-04 | SF11 set as the aspiration; fixed-node paired game gate built | gate reproduced a known −202 disaster as −194.5 ± 57.9 | memory: fable-audit-2026-07-04-fixed-nodes-pivot |
| 2026-07-08 | Continuous statScore LMR shipped | +23 (lightning SPRT) | memory: statscore-lmr-shipped (catalogue entry in memory: knowledge-map) |
| 2026-07-13 | **First win ever vs the chess.com Tal bot** (2705 on chess.com's scale), by mate in 70 | — | memory: first-tal-bot-win |
| 2026-07-15 | Strategy reset: run tests to significance | test resolution then ~±15 Elo at 300 games | `archive/planning/strategy-reset-2026-07-15.md` |
| 2026-07-25 | Eval arc measured in a tournament | +83 Elo | OPTIMIZATION_LOG "EVAL ARC MEASURED: +83 Elo (2026-07-25)" |
| 2026-07-26 | Per-move qsearch futility shipped | +53.8 Elo | OPTIMIZATION_LOG 2026-07-26 |
| 2026-07-30 | History gravity + capture history + recalibrated statScore ("gravcap") shipped | +33.0 [+16.1, +50.1] (1,203 games) | OPTIMIZATION_LOG 2026-07-30; memory: gravcap-shipped-plus33-elo |
| 2026-08-01 | Material-count fix bundle shipped | +36.7 (503 games); bench 246 / 35,089,668, STS 1746 | OPTIMIZATION_LOG "SHIPPED 2026-08-01" |
| 2026-08-01 | **Draw vs the chess.com Magnus bot** (2882 on its scale) by a forced perpetual | — | memory: magnus-draw-game1-autopsy |
| 2026-08-04 (approx.) | First absolute anchor: parity with SF18 at ~600 nodes per move (ours at 250k) | 50.5% vs SF18 @600, 55.5% @400 (200 games each) | memory: absolute-anchor-sf18-600-nodes |
| 2026-08-07 | Best corpus fit ever loses in games | −85.6 Elo | OPTIMIZATION_LOG 2026-08-07 |
| 2026-08-08 | Nine colour-symmetry defects fixed | positions with colour asymmetry 74.5% → 1.4% | OPTIMIZATION_LOG 2026-08-08 (FINAL) |
| 2026-08-14 | OvD + central + defence-aware bundle shipped | +20.8 [+6.9, +34.7] (1,871 games) | OPTIMIZATION_LOG 2026-08-14; memory: bundle-ovd-central-defaware1-confirmed-plus20 |
| 2026-08-22 | SEE capture pruning + search-value fixes shipped | +18 (2,400 games) | OPTIMIZATION_LOG 2026-08-22 |
| 2026-08-27 | Stockfish-style LMR product schedule shipped | +20.7 (2,800 games) | OPTIMIZATION_LOG 2026-08-27 |
| 2026-08-28 | King-safety games arc closed | — | memory: ks-detector-lane-was-retired-on-a-structured-failure-not-a-null |
| 2026-08-31 | Killers protected from LMR shipped; the last v1 fingerprint | +12.4 ± 9.4 (5,276 games); bench 250 / 35,310,778 / 3.784, STS 1796 | OPTIMIZATION_LOG 2026-08-31 |
| 2026-09-06 → 09-09 | Eval lane priced; nothing shipped; two real bug fixes reverted after measuring negative | whole-eval prize +7pp of move choice (3-4 plies); SF11 reaches ~90% of it | OPTIMIZATION_LOG "2026-09-06→09" and "2026-09-09" |
| 2026-09-11 | **Eval v2 rebuild arc starts** (rung 0 scaffolding; v1 frozen) | v1 250 / 35,310,778 | `current/EVAL-V2-REBUILD-LOG.md` 2026-09-11 |
| 2026-09-12 | v2 rung 1 (king safety) passes in games, v2 with KS vs v2 without | +102.9 ± 22.9 @100k nodes; +95.2 ± 35.7 @300k | `current/EVAL-V2-REBUILD-LOG.md` 2026-09-12 |
| 2026-09-13 | v2 rung 2 (pawns + passers) passes | +60.4 ± 25.5 (987 games) | `current/EVAL-V2-REBUILD-LOG.md` 2026-09-13 |
| 2026-09-14 | v2 slice 2 mobility passes | ≈ +162 pooled (319 games) | `current/EVAL-V2-REBUILD-LOG.md` 2026-09-14 |
| 2026-09-18/19 | First v1-vs-v2 games: level | −9.5 ± 20.7 and −3.2 (two seeds, 3,000 games) | memory: v2-is-level-with-v1-two-slices-early; `current/EVAL-V2-REBUILD-LOG.md` 09-18, 09-19 |
| 2026-09-21/22 | Reference ladder: STS300 gap to SF11 at equal nodes | −520 (09-21), corrected to −685 (09-22) | `current/REFERENCE-BENCH-LADDER.md`; memory: sts-at-equal-nodes-vs-sf11-is-the-progress-yardstick |
| 2026-09-24 | v2 joint retune shipped | ≈ +10 | `current/EVAL-V2-CURRENT-CONFIG.md` |
| 2026-09-27 | Texel fit of v2's tapered piece-square tables shipped | self-play +111 ± 13 (2,356 games); vs SF18 +38 [+10, +67] | memory: texel-pst-fit-is-the-biggest-eval-win |
| 2026-09-29 | POT phase starts (OvD reworked and renamed POT) | — | memory: ovd-is-the-owners-long-term-pressure-concept |
| 2026-09-30 | Winnability as a scale factor passes its gate | +20.2 [+3.7, +37.4] vs SF18 @250k | memory: ovd-is-the-owners-long-term-pressure-concept |
| 2026-10-01 | v2 ahead of v1 at equal nodes | +65 | OPTIMIZATION_LOG 2026-10-20 (§1 note) |
| 2026-10-03 | Kaufman imbalance cells + joint king-safety fit shipped | bench 255 / 47,218,480 | `current/EVAL-V2-CURRENT-CONFIG.md` |
| 2026-10-04 | **v2 ship gen 1** (connected pawns) | bench 254 / 50,622,239 | `current/EVAL-V2-CURRENT-CONFIG.md` |
| 2026-10-07 | First v2 vs Mediocre 0.5; first absolute estimate | 45% (50 games) ⇒ v2 ≈ 2265-2340 (±100); v1 had scored ~15% in July runs (≈ −300) | memory: later-test-vs-mediocre-for-an-absolute-rating |
| 2026-10-11 | **Gen 2**: structural retune | self-play +56.6 ± 17.9; SF18 +22 ± 14; Mediocre +10 ± 30 | OPTIMIZATION_LOG 2026-10-11 |
| 2026-10-12 | **Gen 3**: retune round 2 + explicit piece values | self-play +22.8; SF18 +9; Mediocre +7.3 pts; bench 259 / 47,869,841 | OPTIMIZATION_LOG 2026-10-12 |
| 2026-10-19 | **Gen 4; v2 becomes the official engine.** POT phase closes (pieces beyond the winnability cells parked). **Search transition arc starts** with the native UCI binary. Owner's first UI win over SF18 at 5 ms per move | bench 258 / 47,689,413 / 3.926 | OPTIMIZATION_LOG 2026-10-19; memory: pot-may-not-work-use-stopping-points |
| 2026-10-20 | **Eval v2 rebuild arc closes** ("v2 WON and is THE ENGINE"); the v2 official-engine record | v2 vs v1 at equal time: +178 (1 s/move, 274 games), +199 (60+0.6, 300 games); STS300 d10 2115 vs v1 1796 | OPTIMIZATION_LOG 2026-10-20; `current/EVAL-V2-REBUILD-LOG.md` header |
| 2026-10-21 | **Gen 5**: two search correctness fixes | +2.6 ± 29.4 (no harm); bench 258 / 47,689,586 | OPTIMIZATION_LOG 2026-10-21/22 |
| 2026-10-24 | **Gen 6 + PGO**: speed batches, crash fix, table sizes | 1 s/move +41.0 ± 30.8; 60+0.6 +79.5 ± 41.2; real-play NPS +37%; bench 257 / 46,196,950 | OPTIMIZATION_LOG 2026-10-24 |
| 2026-10-24 | **First win ever vs the chess.com Magnus bot** (2882 on its scale), STANDARD preset, mate on move 78 (chess.com UTC 10-25) | — | memory: first-win-vs-chesscom-magnus-bot |
| 2026-10-25 | **Gen 6.1**: time manager step 1 | self-play +85; vs Mediocre +96 at 60+0.6 ⇒ ≈ 2300-2350 CCRL 40/15 | OPTIMIZATION_LOG 2026-10-25; memory: later-test-vs-mediocre-for-an-absolute-rating |
| 2026-10-25 | First match vs Stockfish 1.1 (even time) | −463 (100 games, 60+0.6) | memory: vary-external-opponents-include-sf11 |
| 2026-10-26 | **Gen 6.2**: time manager arm E | self-play +59.6 ± 46; vs Mediocre +119.1 ± 48.2 | OPTIMIZATION_LOG 2026-10-26 |
| 2026-10-28 | **Gen 6.3**: threat move ordering | +21 in two runs (threats 2×2) | OPTIMIZATION_LOG 2026-10-28 |
| 2026-10-30 | **Gen 6.4**: threats in eval + RFP margin 600 | RFP 600 +35 on top of the term; bench 249 / 36,991,901 | OPTIMIZATION_LOG 2026-10-29 and 2026-10-30 |
| 2026-10-30 | Owner's working estimate | ~2500 CCRL (unanchored) | memory: long-term-goal-3000-single-core-hce-via-search-v2 |
| 2026-11-03 | **Gen 6.5**: seven search correctness fixes; speed batches 7 and 8 follow | +8.7 ± 18.7 (correctness release); batch 7 +12.9 vs gen 6.5 | OPTIMIZATION_LOG 2026-11-03 |
| 2026-11-04 | Production vs Mediocre; Stockfish 1.1 series (3× time odds) | +236.8 ⇒ ~2490 (fast time control); SF1.1 series 36.75% | memory: later-test-vs-mediocre-for-an-absolute-rating; OPTIMIZATION_LOG 2026-11-04 |
| 2026-11-05 | **Gen 6.7**: TT bound-flag fix (gen 6.6 mate bundle installed 11-04, not kept) | +24.4 (−4.8 … +53.9) on production binaries | OPTIMIZATION_LOG 2026-11-05 |
| 2026-11-07 | **Gen 7**: the big retune (arm S) | +16.0 (+6.2 … +25.8), 4,000 games; bench 246 / 36,509,830 | OPTIMIZATION_LOG 2026-11-07 10:25 |
| 2026-11-09 | **Gen 7.1**: lazy eval | +12.9 (−0.7 … +26.5); bench 247 / 39,852,210 | OPTIMIZATION_LOG 2026-11-09 |
| 2026-11-10 | **Search transition arc closes** (bench checkpoint 3) | gen 7.1 vs gen 4 at 60+0.6: +277.5 (300 games); Stockfish 1.1 series high 39.5% at 3× time odds (gen 6.1 22.5%) | OPTIMIZATION_LOG 2026-11-10 22:35 |
| 2026-11-10 | **Search v2 arc starts** | — | `active/SEARCH-V2-PLAN-2026-11-10.md` |
| 2026-11-11 | **Gen 7.2**: bare-king mating technique, no resignation with a lone king | B+N mates 1 of 30 before (SF11 29-30) | OPTIMIZATION_LOG 2026-11-10 22:51 and 2026-11-11 |
| 2026-11-12 | **Gen 7.3**: per-move exchange value in ordering | +12.7 (+1.2 … +24.2), 2,800 games; bench 249 / 37,279,382 | OPTIMIZATION_LOG 2026-11-12 |
| 2026-11-13 | Faster move generator (same trees) | −3.5% time to depth | `active/SEARCH-V2-PLAN-2026-11-10.md` §0b |
| 2026-11-14 | Search v2's negamax interior becomes the default (same trees) | +15.8 (+3.0 … +28.7) | OPTIMIZATION_LOG 2026-11-14 |
| 2026-11-15 | **Gen 7.4**: a shallower search no longer overrules a deeper one (D7); **phase H (hardening) starts** | +38.4 (+25.3 … +51.6); bench 250 / 37,320,382 | OPTIMIZATION_LOG 2026-11-15; memory: harden-the-base-before-new-search-parts |
| 2026-11-16 | **Gen 7.5**: the two halves of the search made symmetric + eval speed preset | +76.4 (+64.4 … +88.6); SF18 +9.63 pp; vs Mediocre 90.17% ⇒ ~2640 | OPTIMIZATION_LOG 2026-11-16; memory: later-test-vs-mediocre-for-an-absolute-rating |
| 2026-11-16 | STS300 at equal nodes passes Stockfish 1.1 | 2111: SF1.1 +120, SF11 −263 | `current/REFERENCE-BENCH-LADDER.md` 2026-11-16 |
| 2026-11-17 | **Gen 7.6**: shallower verify crossing a bound settled at full depth | +18.1 (+6.3 … +30.0) | OPTIMIZATION_LOG 2026-11-17 |
| 2026-11-19 | **Gen 7.7**: qsearch stand-pat seed | +21.9 (+10.4 … +33.5) | OPTIMIZATION_LOG 2026-11-19 |
| 2026-11-26 | **Gen 7.8**: phase H hygiene bundle (nine invariants) + time manager iteration cap | +0.9 (hygiene ship); bench 249 / 36,084,605 | OPTIMIZATION_LOG 2026-11-26 |
| 2026-11-29 | **Absolute anchor vs Stockfish 1.1 at even time** (gen 7.8); **phase H ends** | 60+0.6: −4.6 (600 games) ≈ **2755**; 180+1.8: +34.9 (151 games) ≈ 2794 | `current/REFERENCE-BENCH-LADDER.md` 2026-11-29 |
| 2026-11-29 | **Gen 7.9**: Stack D form B, the reduction carries the guard | +35.9 (+24.3 … +47.6); nodes −18.7%; bench 254 / 29,326,311 | OPTIMIZATION_LOG 2026-11-29; `current/BASELINE_PERF.md` |
| 2026-11-29 | UI game 57: draw vs the Magnus bot at the BLITZ preset (a lone knight read as winning) | — | memory: ui-game-2026-11-29-magnus-blitz-draw-lone-minor |
| 2026-11-30 | **Gen 7.10**: a lone minor against pawns is a draw | +4.9 (hygiene ship); bench 254 / 29,326,268 | OPTIMIZATION_LOG 2026-11-30 |
| 2026-11-30 | Search tuning pipeline work starts (plan 12-01) | — | memory: search-params-need-a-texel-like-tuning-pipeline; `active/SEARCH-TUNING-PLAN-2026-12-01.md` |
| 2026-12-03 | Equal-work ladder at three node budgets (the arc's baseline, gen 7.10) | STS at 249k: AlphaUX 2106, SF1.1 1991, SF11 2374 | memory: sts-at-equal-nodes-vs-sf11-is-the-progress-yardstick; `current/REFERENCE-BENCH-LADDER.md` 2026-12-03 |
| 2026-12-09 | **Gen 7.11**: depth-graded reduction + first search block tune (SPSA) | +33.5 (+21.9 … +45.1) at 10+0.1; +32.8 at 40+0.4; bench 252 / 23,695,629 / 3.708 | OPTIMIZATION_LOG 2026-12-09; `current/BASELINE_PERF.md` |
| 2026-12-09 | **First win vs the Magnus bot at the BLITZ preset** (UI game 59, mate with 55.h8=Q); game 60: 3+2 win vs the Chessiverse "Bobby Fischer" bot (3304 on its scale) | — | memory: first-win-vs-chesscom-magnus-bot; memory: ui-game-2026-12-09-displaced-king-eval-blind |
| 2026-12-09 | UI game 61: loss vs lichess level 8 at 15+10 | — | memory: ui-game-2026-12-09-lichess-l8-endgame-optimism |
| 2026-12-10 | **Gen 7.11 absolute read vs Stockfish 1.1** | +45.4 (+22.9 … +68.4), 600 games ⇒ **≈ 2805 CCRL 40/15**; paired +50.1 over gen 7.8 | `current/REFERENCE-BENCH-LADDER.md` 2026-12-10 |
| 2026-12-10 | Second search block tune starts (five levers, ~4-5 days) | — | `active/SEARCH-TUNING-PLAN-2026-12-01.md` §5e |
| 2026-12-12 | **Gen 7.12**: S4 "coie", reverse futility by improving with correction history (eval at every node) | +22.1 (+10.7 … +33.5) at 10+0.1; +13.9 at 40+0.4; SF18 + SF1.1 +1.60 pp; bench 253 / 21,484,635 / 3.687 | OPTIMIZATION_LOG 2026-12-12; `current/BASELINE_PERF.md` |
| 2026-12-16 | **Gen 7.13**: S3 H1, history hygiene (gravity, capped linear bonus, aging per search) with the statScore re-fitted | +42.6 (+31.3 … +54.0) at 10+0.1; +35.6 at 40+0.4; SF18 + SF1.1 +2.84 pp; bench 254 / 20,379,868 / 3.677 | OPTIMIZATION_LOG 2026-12-16; `current/BASELINE_PERF.md` |
| 2026-12-21 | **Gen 7.14**: S5, singular extension with its search isolated, multi-cut and the negative extension | +23.5 (+15.6 … +31.4) at 10+0.1; +20.5 at 40+0.4; SF18 + SF1.1 +2.30 pp; bench 250 / 20,978,963 | OPTIMIZATION_LOG 2026-12-21; `current/BASELINE_PERF.md` |
| 2026-12-24 | **Gen 7.15**: losing captures searched shallower and skipped by depth | +14.7 (+7.1 … +22.3) at 10+0.1; +9.4 at 40+0.4; SF18 + SF1.1 +1.57 pp; bench 253 / 18,832,674 | OPTIMIZATION_LOG 2026-12-24; `current/BASELINE_PERF.md` |
| 2026-12-27 | Speed build of gen 7.15: cache entry of 16 bytes instead of 32 | same trees; searches 1% faster with one copy, 6% with three | OPTIMIZATION_LOG 2026-12-27; `current/BASELINE_PERF.md` |
| 2027-01-01 | **The rating of gen 7.15: ≈ 2904 CCRL 40/15** (three anchors, 1,800 games at 60+0.6) | SF 1.1 +143.8 ⇒ 2903; SF 1.4 +41.9 ⇒ 2907; SF 1.5.1 −10.4 ⇒ 2900; paired +98.3 over gen 7.11, +148.4 over gen 7.8 | `current/REFERENCE-BENCH-LADDER.md` 2027-01-01 |
