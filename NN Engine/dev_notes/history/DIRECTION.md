# Direction: goals, principles, current position

As of 2026-12-10. Links point to entries in [DECISIONS.md](DECISIONS.md); paths are relative to `NN Engine/dev_notes/`. Quotation marks are used only for the owner's recorded words.

## Goals

| goal | set | history |
|---|---|---|
| **Hand-written eval (HCE) engine in the ~3300 CCRL zone, single core** | 2026-12-07 ([entry](DECISIONS.md#2026-12-07-hce-goal-raised-to-the-3300-ccrl-zone)) | **Raised from ~3000.** The owner first set ~3000 single-core on 2026-10-08 ([entry](DECISIONS.md#2026-10-08-goal-of-3000-single-core-with-the-hce-via-search-v2-and-negamax)); on 2026-10-30 they described 3000 as the first ultimate goal, to be passed with the HCE before NNUE ([entry](DECISIONS.md#2026-10-30-go-beyond-3000-with-the-hce-before-nnue)). A ~3000 pre-NNUE target already framed the June research roadmap (2026-06-04 and 2026-06-06: [entry](DECISIONS.md#2026-06-04-search-efficiency-over-raw-speed-with-nnue-and-smp-last), [entry](DECISIONS.md#2026-06-06-build-the-tuning-and-validation-loop-first)). |
| **Reach, and if possible beat, Stockfish 11** (classical hand-written eval, ~3450 CCRL per the 07-04 audit) | 2026-07-04 ([entry](DECISIONS.md#2026-07-04-sf11-is-the-aspiration-and-sf18-only-the-arbiter)) | 2026-10-20: playable with SF11, ideally beyond, then the owner's own NNUE ([entry](DECISIONS.md#2026-10-20-progress-is-measured-against-sf11-at-equal-nodes)). 2026-11-06: an aspiration, not a finish line; a shortfall in places is expected given fishtest's resources ([entry](DECISIONS.md#2026-11-06-sf11-is-a-reference-not-a-finish-line)). |
| **More eval work after search v2, before NNUE** | 2026-11-04 ([entry](DECISIONS.md#2026-11-04-retune-closes-the-transition-and-more-eval-work-follows-search)) | 2026-11-07: one focused eval arc retuned at the new play depth ([entry](DECISIONS.md#2026-11-07-eval-returns-as-a-focused-arc-at-the-new-play-depth)); the final retune is one Texel fit on a giant, diverse corpus (2026-10-01, [entry](DECISIONS.md#2026-10-01-the-final-retune-is-one-fit-on-a-giant-diverse-corpus)). |
| **The owner's own NNUE, taught by the HCE; CCRL 40/15 top 100, maybe top 10, about a year out** | 2026-11-29 ([entry](DECISIONS.md#2026-11-29-ccrl-top-100-through-an-own-nnue)) | HCE first, NNUE later: 2025-05 (approx.) ([entry](DECISIONS.md#2025-05-approx-build-a-strong-hand-written-eval-first-and-nnue-later)); the HCE as the net's teacher, restated 2026-09-17 ([entry](DECISIONS.md#2026-09-17-the-hand-written-eval-is-the-future-nnues-teacher)). Cutoffs on 2026-11-27: #100 3471, #10 3636 (memory: ccrl-top-100-aspiration). |
| **Release readiness before any public release** | 2026-10-22 ([entry](DECISIONS.md#2026-10-22-plain-code-comments-and-a-release-readiness-sweep-later)) | Plain comments and a Windows binary near Linux speed (10-22); a multi-thread option is required before any public release (2026-11-10, [entry](DECISIONS.md#2026-11-10-search-v2-plan-with-its-own-history-tables-and-smp-later)). |

## Principles

How decisions get made, each with the date it was first recorded.

**Measuring and shipping**
- Games decide; no statistic stands in for Elo (2026-08-07, [entry](DECISIONS.md#2026-08-07-games-decide-and-corpus-fit-is-not-an-elo-proxy)).
- Ship rule: self-play ≥ +2σ, SF18 better than −1σ, a third judge not negative (2026-10-09, [entry](DECISIONS.md#2026-10-09-the-ship-rule-uses-self-play-plus-two-outside-judges)); the third judge is Stockfish 1.1 since 2026-11-19 ([entry](DECISIONS.md#2026-11-19-stockfish-11-replaces-mediocre-as-the-third-judge)).
- Narrow items are judged where they fire, and "not harmful" elsewhere (2026-10-16, [entry](DECISIONS.md#2026-10-16-narrow-items-are-judged-where-they-fire)).
- A justifiably cleaner fix ships on "not harmful" (2026-11-20, [entry](DECISIONS.md#2026-11-20-hygiene-fixes-ship-on-not-harmful)); a fix self-play cannot see ships on a verified position fix (2026-06 approx., [entry](DECISIONS.md#2026-06-approx-proportionate-verification-for-fixes-self-play-cannot-see)).
- An eval accuracy gain that is neutral in games is worth taking (2026-11-06, [entry](DECISIONS.md#2026-11-06-a-neutral-in-games-accuracy-gain-is-worth-taking)).
- Compare strength with STS, not WAC solve counts (2026-09-12, [entry](DECISIONS.md#2026-09-12-measure-strength-with-sts-not-wac-solve-counts)), and against SF11 at equal nodes (2026-10-20, [entry](DECISIONS.md#2026-10-20-progress-is-measured-against-sf11-at-equal-nodes)).
- Bundle tests only when each part stays readable (2026-11-01, [entry](DECISIONS.md#2026-11-01-bundle-tests-only-when-the-parts-stay-readable)).
- Track bench and NPS for every build; every ship proposal carries NPS, bench and Elo (2026-11-04, [entry](DECISIONS.md#2026-11-04-track-bench-and-nps-for-every-build)).

**Design**
- Be uniquely our own, never weaker on purpose: adopt a reference method when it is universally superior (2026-09-11, [entry](DECISIONS.md#2026-09-11-adopt-reference-methods-only-when-universally-superior)); keep good single-lineage ideas at weight 0 for games to price (2026-09-27, [entry](DECISIONS.md#2026-09-27-be-uniquely-our-own-but-never-nerf-ourselves)).
- Build standard parts beside the owner's designs behind switches (2026-11-05, [entry](DECISIONS.md#2026-11-05-build-traditional-search-parts-beside-the-owner-designs-behind-switches)); replace them only by measurement, part by part (2026-11-13, [entry](DECISIONS.md#2026-11-13-keep-v1-search-for-hybrids-and-phase-out-by-measurement)).
- A replacement test swaps the whole system, not just the supplier (2026-09-02, [entry](DECISIONS.md#2026-09-02-a-replacement-must-swap-the-whole-system)).
- As strong as possible per depth; depth scales it (2026-11-18, [entry](DECISIONS.md#2026-11-18-strong-per-depth-first-with-depth-as-the-scaler)).
- Judge pruning by what it cuts, not only by EBF (2026-11-17, [entry](DECISIONS.md#2026-11-17-judge-pruning-by-what-it-leaves-behind)).
- The static eval must rank positions well even where search fixes the verdict (2026-10-07, [entry](DECISIONS.md#2026-10-07-static-eval-must-discriminate-positions-even-when-search-fixes-the-verdict)).
- The HCE is the future NNUE's teacher, so its correctness matters beyond Elo (2026-09-17, [entry](DECISIONS.md#2026-09-17-the-hand-written-eval-is-the-future-nnues-teacher)).
- Pure speed gains are always welcome (2026-11-12, [entry](DECISIONS.md#2026-11-12-pure-speed-gains-are-always-welcome)).

**Order and pacing**
- See one subsystem through before switching (2026-10-04, [entry](DECISIONS.md#2026-10-04-see-one-subsystem-through-before-switching)).
- Harden the base (speed, correctness) before new parts (2026-11-15, [entry](DECISIONS.md#2026-11-15-harden-the-base-before-new-search-parts)).
- Settle forms now, tune constants near the end (2026-11-19, [entry](DECISIONS.md#2026-11-19-settle-forms-now-and-tune-constants-near-the-end)); size a tuning program from its levers (2026-12-07, [entry](DECISIONS.md#2026-12-07-size-a-tuning-program-from-its-levers)).
- Park, never delete: pre-registered stopping points (2026-10-17, [entry](DECISIONS.md#2026-10-17-pot-gets-pre-registered-stopping-points)); node-adding fixes wait for a partner (2026-11-18, [entry](DECISIONS.md#2026-11-18-node-increasing-fixes-are-parked-and-paired-not-rejected)); re-open lines retired too early (2026-08-28, [entry](DECISIONS.md#2026-08-28-re-open-lines-that-were-retired-too-early)).
- Time boxes are soft; promising items earn time (2026-10-30, [entry](DECISIONS.md#2026-10-30-time-boxes-are-soft-and-promising-items-earn-time)).
- No reordering just to ship sooner (2026-11-23, [entry](DECISIONS.md#2026-11-23-no-reordering-just-to-ship-sooner)); the order is free, throughput is the aim (2026-12-09, [entry](DECISIONS.md#2026-12-09-order-is-free-and-throughput-is-the-aim)).
- dev_notes is the canonical record, and history is kept whole (2026-12-10, [entry](DECISIONS.md#2026-12-10-dev_notes-is-the-canonical-record-and-history-is-kept-whole)).

## Current position (2026-12-10)

- **Production:** gen 7.11 (`g711pgo`, shipped 2026-12-09 01:08): the depth-graded reduction `LMR_FRAC 2` plus the first search block tune. Bench **252 / 23,695,629 / EBF 3.708**; self-play +33.5 (95% +21.9 … +45.1) over gen 7.10 at 10+0.1. Source: `current/BASELINE_PERF.md` (CURRENT ENGINE), OPTIMIZATION_LOG 2026-12-09.
- **Rating:** gen 7.11 **≈ 2805 CCRL 40/15** (vs Stockfish 1.1 at 60+0.6, 600 games, +45.4, 95% +22.9 … +68.4; the anchor's ±20 and a time-control/hardware ±50 come on top). Paired with gen 7.8 on the same seeds: +50.1 (gen 7.8 ≈ 2755 on 2026-11-29). About 500 below the 3300 goal; the CCRL top-100 cutoff was 3471 on 2026-11-27. Source: `current/REFERENCE-BENCH-LADDER.md` 2026-11-29 and 2026-12-10.
- **Against SF11 at equal work** (gen 7.10, 2026-12-03): STS300 at 249k nodes: AlphaUX 2106, Stockfish 1.1 1991, SF11 2374. On WAC, Stockfish 1.1 pulls ahead above 25k nodes. Source: memory: sts-at-equal-nodes-vs-sf11-is-the-progress-yardstick.
- **Arc in progress: search v2** (opened 2026-11-10). Shipped so far: the negamax interior (11-14), the move-generator audit items (gen 7.3), phase H hardening (gen 7.4 to gen 7.8), Stack D (gen 7.9, gen 7.11), the lone-minor eval fix (gen 7.10). Source: `active/SEARCH-V2-PLAN-2026-11-10.md` §0b.
- **Running now:** the second search block tune (queue #326, five levers never tuned before, started 2026-12-10, about 4-5 days). Source: `active/SEARCH-TUNING-PLAN-2026-12-01.md` §5e.
- **S4 / Stack E (node eval) screening:** the null-move eval gate (N1) barely fires and was stopped; parent-node futility (F1) was slower in every form and is parked; the null-move ply gates stay (#324); root candidates A3 and A5 did not earn games (#325). Source: `active/S4-NODE-EVAL-AUDIT-2026-11-13.md`, memory: state-2026-11-06-retune-arm-s.
- **Next, per the records:** the rest of search v2 (S4, the S5 pruning stacks, finalists compared after tuning, including a fair pre-search-off arm); then a focused eval arc retuned at the new play depth and the giant-corpus retune; then the own NNUE. Before any public release: a multi-thread option, a Windows binary and the comment cleanup.
