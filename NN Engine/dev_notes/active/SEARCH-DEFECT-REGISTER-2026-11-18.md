# Search defect register (2026-11-18)

Every search defect found in AlphaUX's search so far: the ones fixed and shipped, the ones tested and parked, and the
findings of the 11-18 code sweep (six read-only audits, each claim then checked in the code). It doubles as a brief for
anyone hunting more: §1 says how to read this code without being fooled, §2 lists the defect shapes that keep recurring,
and §8 lists what nobody has audited yet.

## 1. Reading this code without being fooled

- **The production engine** is the UCI binary (`uci_main.cpp`) built from these sources with `V2_PRESET=shipped`
  (`uci_main.cpp:80`).
- **The interior search** at plies ≥ 2 is `sv2::negamax` / `sv2::qsearch` in `search_v2.cpp`, `#include`d at the end of
  `search_engine.cpp`. Two parts are still the older v1 code in `search_engine.cpp`:
  - ply 1, the `minimizer` function's `cur_depth == 1` branch, which calls `sv2::score_move<false>` for each reply;
  - the root (`alpha_beta`, `get_engine_move`), the pre-search (`reorder_legal_moves` → `pre_minimizer`, about 38% of
    nodes) and the time manager.
- **Score frames.** v1 is max/min with root-frame scores; sv2 is negamax with side-to-move scores. The TT and the q-cache
  hold root-frame scores.
- **A header value is not the runtime value.** `search_engine.h` gives a knob's header default. What actually runs is
  decided by the start-up read in `search_engine.cpp` (`env_int` / `env_flag`, ~2100-3420) and by the shipped preset block
  (~2615-2815, `if (Config::V2_SHIP_GEN >= N)`).
- **Dead code.** Large parts of `search_engine.cpp` are dead: v1 interior functions, and code inside `/* */` blocks. One
  claim in an earlier sweep cited commented-out code. Prove a line runs at shipped settings before calling it a defect.
- **Units.** A pawn is 1000; `MATE` = 9,999,999 (`search_v2.cpp:101`); a mate score carries its distance through
  `state_history.size()`.
- **Instruments.** STS / WAC results (fixed-depth or equal-node) do NOT screen search changes. The 11-18 calibration
  (`dev_notes/current/INSTRUMENT-MAP.md` §D) is behind that rule. Search changes are judged by games: self-play 10+0.1,
  SF18 at equal nodes, and Mediocre.

## 2. Defect shapes that recur (one example each)

1. **A sentinel escapes as a real score.** qsearch started `best` at "mated" and returned it when every capture was
   delta-pruned (C8, §3).
2. **A returned value violates the bound it claims.**
   - A qsearch node returned less than its own stand-pat (C8).
   - A fail-low returned without its futility-pruned moves' values (S2-3).
3. **A TT flag set against the wrong window.** A re-search's flag was computed against the entry window instead of the
   drifted one, so bounds were stored as EXACT. Fixed in the main search (gen 6.7); still present in the pre-search (S2-4).
4. **Asymmetry between the two halves.** A fix or rule present only for the maximizer or only for the minimizer (gen 7.5,
   +76 Elo).
5. **A shallower search overrules a deeper one.** A verify re-search replaced the deeper first score (gen 7.4, gen 7.6).
6. **Global state that sticks.** A value set in one situation is never reset: `DECAY_INTERVAL` (S2-5), PV lengths (S2-7).
7. **A gate that reads the wrong quantity.** The endgame qsearch skip reads the line's own reduced depth, not the
   iteration depth (S2-2).
8. **A helper that is wrong for one caller's question.** `see()` with no attacker returns the piece's full value, which
   inverts the check-extension filter (S2-1).
9. **A pruning rule missing a standard exemption.** Delta pruning of checking captures (S2-8); a null move against a
   losing-mate beta (S2-14).
10. **A cached value outlives the conditions that made it true.**
    - A lazy-eval estimate stored as a search bound (S2-9).
    - A repetition draw stored in a path-free cache (S2-16).
11. **An instrument defect, not an engine defect, but it voided results.**
    - fastchess drops undeclared `Knob_X` options, so matches ran gen against gen.
    - Engine stderr written to a 9P mount (`/mnt/*`) crippled the engine.
    - History tables bled across positions in multi-position diagnostics.

## 3. Found and resolved (shipped)

| ship | knob | defect | games |
|---|---|---|---|
| gen 5 (10-21) | `FIX_DRAW_EXIT` | iterative deepening quit on a 0 score with a repetition in view; it abandoned a won queen at depth 3 | +2.6 ± 29 (no harm) |
| gen 5 | `FIX_QS_CHECK` | a mate at the q-depth cap scored as a static eval | (bundled) |
| 10-21 | — | crash (empty move) when a node or time limit cut the first depth-3 pass | fixed unconditionally |
| gen 6.5 (11-03) | `FIX_MAX_NULL` | the maximizer's null move searched the wrong window (now (β−1, β)) | bundle +8.7 ± 18.7 |
| gen 6.5 | `NULL_NPM_GUARD 2` | null-move zugzwang guard counted pawns as pieces (K+7P was null-moved); now also refuses with no non-pawn material | (bundle) |
| gen 6.5 | `FIX_MATE_50` | a checkmate on the 100th half-move was scored as a 50-move draw | (bundle) |
| gen 6.5 | `FIX_HALFMOVE` | the halfmove clock was not reset on pawn moves (it tested the post-move board) | (bundle) |
| gen 6.5 | `FIX_REP_KEY` bit 1 | repetition was keyed on piece placement alone (no castling rights or ep) | (bundle) |
| gen 6.5 | `FIX_KILLER_SPLICE` | on a move-list cache hit, killers were swapped in instead of inserted after the captures | (bundle) |
| gen 6.5 | `FIX_MATE_GATE` | move-loop pruning ran while every move searched so far was mated | (bundle) |
| gen 6.7 (11-05) | `ENABLE_TT_FLAG_FIX` | a PVS re-search's TT flag was computed against the entry window, not the drifted window searched: bounds stored as EXACT (61k on 300 WAC positions) | +23.3 ± 13.3 pooled |
| gen 7.3 (11-12) | `SEE_PER_MOVE 3` | capture ordering and the qsearch filter used the square's exchange value, not the move's own (a cheaper attacker of ours also hits the square on 15-17% of captures) | +12.7 |
| gen 7.4 (11-15) | `SV2_VERIFY_DEEPER` | a near-miss re-search shallower than the move's first search replaced the deeper score | +38.4 |
| gen 7.5 (11-16) | `FIX_RESEARCH`, `FIX_MIN_SCOUT`, `FIX_MIN_RD1` | the two halves were asymmetric: a reduced move beating the bound was re-searched at full depth on one side only; the minimizer scouted at the maximizer's bound; a minimizer-only full window at rd 1 | **+76.4**; SF18 z +6.07 |
| gen 7.6 (11-17) | `SV2_VERIFY_PROMOTE` | a shallower verify that crossed the bound decided the move; now one full-depth search settles it | +18.1 |
| June (v1 era) | `ENABLE_TT_DEPTH_FIX` | the pre-pass searched depth−1 but stored depth in the TT | bench win |
| **C8, SHIPPED 11-19 (gen 7.7)** | `ENABLE_QSTANDPAT_SEED` | qsearch `best` started at "mated". (a) Every capture delta-pruned: the node returned a mate while not in check (`q_phantom`: 9.7% of qsearch nodes on WAC, 5.5% in game positions). (b) The stand-pat raised alpha and every capture scored below it: the node returned less than its own stand-pat (`q_short`: 0.10% WAC, 0.046% game12), and in about half of those a fake fail-low the parent cuts on (`q_short_flip`: 0.051% / 0.024%; #276, below the registered 0.1% bar). So (a) is about 100× more frequent and carries the defect. | **self-play +21.9 (+10.4 … +33.5) over 2,000 g**; SF18 +3.50 pp (z +2.26, 1,500 g per arm); Mediocre −0.50 pp (z −0.27, 300 g per arm, a null at 92%). Shipped as gen 7.7 (#278, bench 254 / 35,922,538 / EBF 3.670); the owner retired Mediocre as the third judge for SF1.1 the same day |

## 4. Found, tested, not shipped (and whether the verdict still stands)

| item | knob | result | still valid? |
|---|---|---|---|
| mate-score bundle (gen 6.6) | `FIX_TT_MATE`, `FIX_MDP`, `ENABLE_NULL_MATE_CLAMP` | below the SF18 bar | **doubtful**: measured while phantom mates (C8) were storable as real mates; re-test on top of C8. **Trigger fired 11-19 (C8 shipped in gen 7.7): due** |
| 50-move TT guard | `FIX_TT_R50` | +1.7, below the bar | yes |
| static cut not stored as a searched bound (C3) | `SV2_STATIC_CUT_STORE` | STS only | **no**: STS cannot screen search changes; needs games |
| malus only on searched moves (C5) | `SV2_MALUS_SEARCHED_ONLY` | STS only | **no**: games running tonight (#275) |
| history credit only where alpha rose (C4) | `SV2_HIST_ALLNODE_GATE` | games neutral (+6.9, +4.9) | yes, parked until the verify retune. **Trigger fired (noticed 12-19): gen 7.13 changed the history scale and stopped the in-search halving; re-test after #358 (`RECONSTRUCTION-LEVERS-PLAN` §9)**. **Re-tested 12-22 on gen 7.14 (value 3, #360): self-play +11.2 ± 8.0, judges pooled −2.30 pp z −1.55 → parked again; trigger: the next change to the history scale or to what the reduction reads, or the final search tuning pass** |
| threat-aware RFP | `RFP_THREAT_GATE` | games −5.8 / −30.0 (node cost) | the form failed; the idea is kept |
| keep the aspiration fail-high on a clock cut (C6) | `ASP_KEEP_FAILHIGH` | its liveness count was void (9P stderr) | re-count tonight |
| root clock exits adopted as complete (C9) | — | 0.94 per 1,000 moves | yes, below the bar |
| null move with an unproven mate (clamp alone) | `ENABLE_NULL_MATE_CLAMP` | only in bundles, v1 | **open**: never played alone on sv2 |
| light-endgame LMR bypass | `FIX_LMR_EG` | −19.8 ± 12.5 on gen 6.4, v1 | **open**: base changed since |
| quiet SEE prune | `ENABLE_SEE_PRUNE` | STS −141 | **void**: uses the same broken `see()` call as S2-1 |

The rows below were promoted 2026-12-10 from `active/TACTICAL-EFFICIENCY-VS-SF1.1-2026-12-03.md` (screens 1-4 and the
12-09 games section) and `active/S4-NODE-EVAL-AUDIT-2026-11-13.md` §9b (12-09 / 12-10 entries).

| item | knob | result | still valid? |
|---|---|---|---|
| **combo4**: SF1.1's check extension + single-reply extension + null-move mate threat, together | `CHECK_EXT_FORM=4,SV2_SINGLE_REPLY_EXT=1,SV2_NULL_THREAT=1` | gen 7.10 ladder (screen 4): equal-work WAC +6 / +7 / +7 at 25k / 100k / 249k, replicated on the colour-mirrored suite (+11 / +12 / +4); the parts alone were null, so the gain is in the interplay. **Games on gen 7.11 (#318):** bench +29.4% nodes (259 / 30,658,404); WAC +13 / +5 / +4 but STS −49 / −76 / −86; A 10+0.1 UHO 2,000 g **−2.1 (95% −13.6 … +9.4), neutral**; C 40+0.4 791 g (stopped early) **−16.3 (−33.8 … +1.1)**, depth 14.0 vs 14.9: the bigger tree costs ~0.9 ply | **PARKED 12-09, not rejected.** Trigger: re-test when a node saver makes room (S4's N1 null gate or F1 pre-make futility, or a later LMR / pruning reshape that lowers nodes per ply by ≥ 15%), as a 2×2 with that saver. N1 and F1 have since been stopped / parked (rows below). **12-20 (#358, gen 7.13), with losing checks reduced as the saver
(`CHECK_LOSING_LMR=1`):** combo4 alone +16.6% nodes, ladder WAC sum +15, STS +7; with the reduction +7.4% nodes, WAC sum 0, STS −55 ⇒
**no games**: the reduction removes the very checks that carry the tactical gain. The trigger stands, for a saver that does not
touch checks (S5 design §11) |
| single-reply extension alone (screen 2) | `SV2_SINGLE_REPLY_EXT=1` | gen 7.10: +0.3% nodes (249 / 29,425,525); WAC −2 / −2 / +2, STS +15 / −4 / −62 ⇒ NULL | kept, default 0. Re-test only as a partner: of a wider check extension or of the null-threat arm (combo4 above) |
| null-move mate-threat arm alone (screen 3): a null fail-low with a mate against the side to move turns off futility / LMP / history / SEE pruning and LMR at that node | `SV2_NULL_THREAT=1` | gen 7.10: −1.4% nodes (254 / 28,924,229), same solves; WAC +1 / −1 / +1, STS 0 / −11 / +12 ⇒ NULL at equal work | kept, default 0. Re-test with the threat-MOVE half (next row) and as a partner of the check-extension forms |
| the null-move threat-MOVE half (SF1.1 item 4: moves that answer the null's refutation exempt from move-count pruning; a reduced move connected to it re-searched) | — (not built) | **never tried**: needs the null search's best reply carried back, a larger change | **open** |
| screen 1's two negatives (gen 7.10 ladder, equal work) | `LMR_RED_CAP=1`; `LMP_BASE=3` | a one-ply LMR cap: WAC −3 / −8 / −6 (+36% nodes); `LMP_BASE=3`: WAC −5 / −6 / −5 (+12% nodes); both negative on WAC at every budget. The other five screen-1 arms (`CHECK_EXT_FORM=1`, `=4`, the quiet-check triple, `RFP_MAX_DEPTH=3`, `SEE_PRUNE_CAPTURES=0`) were null or passed at one budget only | yes: both confirm the current shape (gen 7.9's cap of 2; gen 7.11 tuned `LMP_BASE` to 2, not 3) |
| **N1**, the flat null-move eval gate (S4 option 3) | `ENABLE_NULL_EVAL_GATE=1` | gen 7.11 (#319): bench 251 / 23,688,344 vs 252 / 23,695,629, **−0.03% nodes** (registered −4 … −9%): the null searches it stops already cut at once through RFP or stand-pat. Ladder WAC 0 / +5 / +2, STS −25 / +28 / +27. Stopped before leg A's games | barely fires; a candidate only as one half of option 3's 2×2 with the ply gates relaxed (next row but one). Relaunching `_queue_319.sh` resumes at leg A |
| **F1**, the parent-eval futility pre-test (S4 option 5) | `FUTILITY_PARENT=1000` (+ `FUTILITY_PARENT_BOUND=1`) | verified (#320: unreached 0 / 0 / 0). **Slower in time in every form** (pinned bench ×11): f1 1.096 in #320 (slower 11 / 11) and 1.080 in #323; f1b (counts eval + margin) 1.039; f10 (with `SV2_FUT_BOUND=0`) 1.021 vs its own control. The counted value is about half of the cost; the evaluated tree grows by about what it saves. Games not launched | **PARKED 12-10** (code default-off, byte-identical, with the verify build). Re-test triggers: (a) the eval gets more expensive, so a skipped child eval saves more; (b) lazy eval's futility site or `LAZY_FAIL_HARD` changes; (c) a made-move / lazy-fire counter is built for another reason (then run ctl / f1 / f1b through it). `_queue_322.sh` (F1 games) stays unlaunched; its binary `f1pgo` lacks the bound knob |
| null-move ply gates relaxed (S4 option 3) | `NULLMOVE_CURDEPTH_MAXI=2`; + `PLY1_NODE_PRUNE=1`; + `ENABLE_NULL_EVAL_GATE=1` | #324 on gen 7.11: p2 +2.99% nodes, time 1.070; p12 +0.71%, 1.039; p12g −3.38%, 0.992 (the eval gate cuts 4.1% once null moves reach plies 1-2). No arm faster by the games bar (≤ 0.97); STS at 249k −59 / −102 / −125. No games | **the 3 / 4 ply gates STAY** (not merely a stand-in for an eval gate). Parked, not rejected: re-test when the root changes (a pre-search-free root) or as improving's null-gate slope (option 2 bit 8) on the stack eval |
| **H2**, continuation history in the reference form (S3) | `CONT_FORM=1` (cf: plies 1 / 2 / 4 / 6, `CF_W*` 50); `+CF_W2=0,CF_W4=0,CF_W6=0` (cf1: the 1-ply piece × to key alone) | #351 on gen 7.13, 2,000 g each at 10+0.1: **cf +7.3 (95% −4.2 … +18.8), cf1 +1.2 (−9.8 … +12.2)**, both on their registered centres (+6, +2). cf1 was 0.953 in pinned bench time but showed equal nps and nodes in games. S3-HISTORY-PROGRAM §11a | **PARKED 12-17** (default off, byte-identical). Re-test triggers: (a) block 3 or any ordering retune, with `CF_W2/4/6` as levers; (b) threads or long time controls (a 3 MB table instead of two 134 MB ones); (c) S3's staged picker |

## 5. New from the 11-18 sweep: verified in the code

Class D = a search decision changes; V = a wrong value whose size is read later. None of these is counted yet.

| # | defect | where | class |
|---|---|---|---|
| **S2-1** | **The check-extension SEE filter is inverted for safe checks.** `see(to, opponent, after)` returns the checker's full value when the opponent has NO attacker on the square, so an unattacked checker counts as "losing SEE > 300" and is not extended. Extended today: checkers the opponent attacks but cannot win. Never extended: checks from a distance, safe knight checks, pawn checks, castling with check. SEE also ignores that the side is in check (discovered / double checks). In place since the 06-21 ship (+43.9 vs extending every check). | `search_v2.cpp:1001`; `cpp_bitboard.h` `see_impl` incremental path (~1858-1876) | D, frequent |
| **S2-2** | **Endgame searches skip qsearch on reduced lines.** When the root's material is low (`phase_score` ≥ 96, about R+minor each or less), `use_q_precautions` is set. Every horizon whose line target `depth_limit` < 6 then returns a bare static eval: no captures, even in check. The test reads the line's own reduced target (LMR, null, verify), not the iteration depth. The null child at `depth_limit` 10 gets target 5, so its whole subtree is static. The header comment calls the gate "default-off"; it is on (shipped in the June collapse bundle). | `search_v2.cpp:456-458`; `search_engine.cpp:4344-4366`; `search_engine.h:3193-3200` | D, every endgame search |
| **S2-3** | **Futility-pruned moves' values are dropped from the fail-low bound.** A pruned move only updates `best_early_eval`, which is returned only if every move was pruned (unreachable: move 0 is never pruned). The node returns the best searched move's score as its upper bound, too low by up to the gap, and the parent stores it at full depth. SF raises `bestValue` to the futility value. Three audits found this independently. | `search_v2.cpp:818-824`, `913-914` | V → D via the TT |
| **S2-4** | **The pre-search stores bounds as EXACT.** `pre_minimizer` narrows beta as moves come in (`beta = min(beta, lowest_score)`) but flags each child's TT store against the original window. A child failing high against the narrowed beta is stored as EXACT, and EXACT entries cut at any window. Same bug as gen 6.7's flag fix, never ported to this v1 function. | `search_engine.cpp:9202-9213`, `9230-9241`, `9269` | D via the TT |
| **S2-5** | **The history decay interval sticks.** `DECAY_INTERVAL` (35,000 nodes) is raised to 125k / 150k / 200k when a search starts from an endgame. Nothing resets it, not even `ucinewgame`. fastchess reuses engine processes, so from game 2 on, openings and middlegames decay history about 6× less often than game 1. Multi-position diagnostics depend on the previous positions' material. All tuning since has lived in the stuck setting. | `search_engine.cpp:4351-4363`, `10209-10231` | D |
| **S2-6** | **A move-0 fail-high doesn't stop the root.** After move 0 fails high in an aspiration window, the root still searches move 1 before its first beta test. That wastes a full-depth search and can switch the best move. | `search_engine.cpp:5126` (no test), `5545` (first test) | D (time) |
| **S2-7** | **Stale PV tails feed move ordering.** `pv_length` is reset only once per root pass, not per node, so `updatePV` can copy a tail left by another subtree. The PV then feeds `moveFrequency` (a quadratic ordering bonus), also after cut iterations. | `search_engine.cpp:10438-10444`, `4622-4641`, `4968` / `4994` | D (ordering) |
| **S2-8** | **Per-move delta pruning skips checking captures.** Only promotions and en passant are exempt; SF also exempts checks. | `search_v2.cpp:1457` | D, low-medium |
| **S2-9** | **Lazy-eval estimates are stored as search values.** The lazy exit returns its estimate (up to 2.6 pawns off at p99). RFP returns it and the parent stores it in the TT at full depth. A q-root stand-pat returns it and `qsearch_entry` stores it in the q-cache as a lower bound. A later probe within the margin then cuts on the estimate. This contradicts LAZY-EVAL.md §1 ("never cached"); that holds only for the eval cache. | `eval_v2.cpp:5154-5164`; `search_v2.cpp:518`, `1436-1437`, `223-229` | V → D via caches |
| **S2-10** | **The pre-search scouts at the wrong bound.** `pre_minimizer` (a min node) scouts at (α, α+1) and re-searches at full depth whenever score < β, so nearly every reduced move is searched twice. This is the A2 shape fixed in gen 7.5 elsewhere. Values stay exact; it costs nodes. | `search_engine.cpp:9167`, `9191` | efficiency |

### 5b. Counts (queue #277, 11-18, count-only build `chess_engine_uci_cnt18c`, every gate equal; d10, seed off)

Registered bar: "material" = fires on ≥ 1% of its own opportunities on game12 (12 game positions) or eg60 (60 endgames).
Every item below passes it, except S2-24.

| # | measure | game12 | eg60 | WAC | prediction |
|---|---|---|---|---|---|
| S2-1 | checks the SEE filter drops (of checks the extension could take) | 90.9% | 91.0% | 89.9% | 40-80% (low) |
| S2-1 | of the drops, checkers no enemy piece attacks | 31.5% | 42.3% | 24.1% | 60-90% (high) |
| S2-2 | horizon nodes taking the static eval (in check: 99 / 3,450 / 2,765) | 0.24% | 5.45% | 0.81% | eg 20-60% (high) |
| S2-3 | no-cut exits whose futility-pruned value beats the returned bound | 20.2%, mean 379 mp | 26.4%, 434 mp | 20.8%, 478 mp | 30-80%, 300-1,500 mp |
| S2-4 | pre-search stores mislabelled EXACT | 3.4% | 4.5% | 4.6% | 0.1-3% (low) |
| S2-9 | RFP returns that are a lazy estimate (RFP returns are ~12% of WAC nodes) | 38.0% | 33.0% | 56.7% | 30-70% ✓ |
| S2-9 | q-cache stores that are a lazy stand-pat estimate | 5.3% | 4.8% | 7.3% | 5-30% ✓ |
| S2-6 | root passes whose move 0 failed high (move 1 still searched) | 5.7% | 9.2% | 24.9% | 5-20% ✓ |
| S2-5 | searches run with a raised decay interval on a non-endgame root | 5 / 12 | 3 / 58 | 254 / 300 | > 50% of WAC ✓ |
| S2-24 | searches ending on a mate-range score, seed off / on | 1 / 1 | 0 / 0 | 65 / 63 | — (no difference: phantoms rarely end ID) |

**Reading:**
- **S2-1:** only about 1 check in 10 is extended at all. About a third of all checks are safe checks that are never
  extended (the defect). The rest of the drops are checkers the opponent attacks and wins by SEE > 300, which includes
  discovered checks, where SEE ignores that the capture may be illegal. A fixed rule would extend roughly 4 to 5 times
  more checks than today, so the three-arm test (§6b) stands.
- **The seed** leaves these rates nearly unchanged, apart from S2-4: mislabels rise to 6.1-6.7%.

## 6. New from the 11-18 sweep: reported, not yet checked by me

- **S2-11** Repetition detection crosses a null move: the scan does not stop at the null, and pre-root counts still apply
  (SF stops at `pliesFromNull`). A false draw can give a false null cut. Two audits found this. `search_v2.cpp:521-590`,
  `search_engine.cpp:10253-10262`.
- **S2-12** qsearch's lazy stand-pat request has no mate-range guard; RFP's has one. `search_v2.cpp:1424` vs `:510`.
- **S2-13** The seed-off family beyond the two counted cases:
  - (a) a fail-low below the stand-pat at a null window;
  - (b) a phantom from two q-plies down arriving as a mate-sized value;
  - (c) an open-window short value stored as EXACT.

  C8 fixes all three.
- **S2-14** The null move has no guard for a losing-mate beta (RFP has one; SF uses `!is_loss(beta)`). `search_v2.cpp:523-524`.
- **S2-15** Losing checking captures are SEE-pruned at rd 1-3, although the comment says checks never are. `search_v2.cpp:1125-1134`.
- **S2-16** The q-cache stores path-dependent draws (repetition zeros) found below the q-root, then serves them on other
  paths. `search_v2.cpp:226-227`, `1338-1339`.
- **S2-17** qsearch has no 50-move test (rare). `search_v2.cpp:1338`.
- **S2-18** The PV-update rule differs by side: the minimizer writes the PV on fail-lows. This feeds S2-7. `search_v2.cpp:848`.
- **S2-19** D7's "deeper" rule uses the requested scout depth when the TT answered the scout from a deeper entry, so the
  verify still runs shallower than the evidence. `search_v2.cpp:1203-1280`.
- **S2-20** `pre_minimizer` never checks `time_up`: a partial min(…, 0) is stored with an EXACT / LOWER flag, and fake
  cutoff history is written. Mostly matters in node-limited play. `search_engine.cpp:9036-9321`, `8764`, `8888`.
- **S2-21** A partial qsearch value after time-up can come back through a null cut and be stored (at most one entry per
  search). `search_v2.cpp:582-588`.
- **S2-22** The ep square is set after every double push and enters every key (FIDE: only when an ep capture is legal).
  Repetitions are caught one ply late, and transpositions are split.
- **S2-23** History writes outside sv2 (pre-search, ply 1) are raw adds with no bound or malus. Low.
- **S2-24** Iterative deepening stops on any score ≥ 9,000,000; a phantom mate reaching an exact root score would end it
  early. Count it in seed-off arms.
- **S2-25** The null-move target table is non-monotone (`DEPTH_REDUCTION[9]` = `[10]` = 8, then −1 at depth ≥ 10), so the
  depth-10 null search is shallower than the depth-9 one.

**Latent** (off at runtime; fix before enabling):
- ProbCut's child bypasses `score_move` (no repetition test, TT probe or extension).
- A singular exclusion search with one legal move returns the mated sentinel.
- `see()` scores en passant one pawn low.
- `bench` state leaks into a later `go`.
- A `position` sent before `isready` keys repetitions with the knob unlatched.
- `Resign` plays `legal[0]`.
- `go depth 1/2` searches depth 3.

## 6b. A second reader (a Fable session, 11-18, read-only)

**The register held up:** every item it checked is real in the code. It confirmed S2-12, S2-14, S2-17, S2-18, S2-19,
S2-24 and S2-25 by reading. It did not read `pre_minimizer` (S2-4, S2-10, S2-20).

**Three structural causes under the §2 shapes:**
- **The parent writes the child's TT entry at full depth.** `score_move` cannot know whether the value came from a search,
  a static cut, a null cut or a lazy estimate (C3, S2-3, S2-9, S2-26, S2-27).
- **`depth_limit` is the line's own target,** not the remaining depth and not the iteration depth. A gate written as
  `depth_limit >= N` changes meaning inside reduced and null subtrees (S2-2, S2-25).
- **File-scope state with no owner** (S2-5, S2-7).

**Corrections to entries above:**

| # | change |
|---|---|
| S2-1 | The plain fix extends nearly every check, which is the arm that lost 43.9 in June. Test three arms: today, `CHECK_EXTENSION=0`, and fixed. If today beats off, name the accidental rule (defended contact checks, including every check only the king can take) and tune it. |
| S2-2 | Sharper scope (`NULLMOVE_EXTRA` 2 and the −1 at depth ≥ 10): the null child's target for iteration depths 7 to 12 is 4, 5, 6, 5, 6, 7. So in endgames every null subtree is static-leaf at iterations ≤ 8 and at exactly 10 (S2-25's kink). At ≥ 11 only nested reductions hit it. Iterations 3-5 have no qsearch at all. |
| S2-3 | The fix must add the margin. `best_early_eval` holds the child's bare eval; the bound the prune justifies is `early_score + fut_margin` (still below alpha). Keep it in a separate variable and fold it in only at the fail-low return, so `g_best_mated` and the exit-history test keep reading the searched best. |
| S2-7 | One store at node entry fixes it (`pv_length[cur_depth] = 0`). No free count exists in the match logs: the UCI layer replays the PV and cuts it at the first illegal move, so fastchess never sees one (its 500 PV warnings in #274 are all "PV continues after threefold repetition"). |
| S2-11 | Real but likely rare. It needs a tempo-losing triangle from one side and an out-and-back from the other, at least 4-5 plies below the null, with the side that does not want the draw cooperating. Count before fixing. |
| S2-15 | Not a defect by reference practice: SF also SEE-prunes losing checking captures. Only the comment is wrong (also: `extend` is false once the per-path cap of 3 is used). Coupled to S2-1, so don't size it separately. |
| S2-16 | Mechanism: a perpetual at the horizon. Cheapest fix: `addToQCache` skips an exact 0, as `addToSearchEvalCache` already does. Incomplete in principle: a 0 can shape a non-zero value, like the TT's rule. |
| S2-21 | One-line fix: test `time_up` after the null search. The ply-1 copy already does (`search_engine.cpp:6872`). |

**New candidates:**

| # | candidate | status |
|---|---|---|
| **S2-26** | **RFP returns the raw eval, and the TT then removes the margin.** `RFP_RETURN_BLEND` 0, so `search_v2.cpp:518` returns the eval, and the parent stores it as a full-depth lower bound. A later probe cuts for any beta up to the eval: reverse futility with margin 0. C3 treated the store as the problem; the value is. Returning `eval − margin·rd` (what RFP proved) also shrinks the RFP half of S2-9. `RFP_RETURN_BLEND` (a blend toward beta) was built in October and never played (SEARCH-AUDIT-PRUNING G8: "the cheapest arm in the report"). | verified: return value, never played |
| S2-27 | Null cuts get the same full-depth label: a value from a search several plies shallower, stored at rd (shape 5; most engines accept it). A one-bit origin tag (searched / static cut / null cut) would count how many TT cuts rest on each. | reported |
| S2-28 | `moveFrequency` enters ordering unscaled. The PV bonus is (d−1)²(L−i)² per iteration (≈ 144,000 at depth 20), added raw to capture and quiet scores (`move_gen.h:1302/1407/1573` via `mf_get`), against a history cap of 16,384. With S2-7 some of it lands on moves that were never in the PV. Our own term (no reference analogue): size it, don't remove it. | verified: added raw |
| S2-29 | Same-position TT replacement is strictly depth-preferred with no age (`cache_management.h:1218`). A deep entry whose bound no longer cuts blocks every shallower fresh result. SF also replaces when the new depth is within ~4 plies, the new flag is EXACT, or the entry is from an older search. | verified (sharpens §0b's "always replace, no aging") |
| S2-30 | The null move has no eval gate (`ENABLE_NULL_EVAL_GATE` 0), and above rd 6 the node has no static eval, so the null is tried even far below beta. Efficiency. v1-only record (PRUNING G1). | reported |
| S2-31 | The ply-1 malus list ignores `SV2_MALUS_SEARCHED_ONLY` (`search_engine.cpp:6935-6936`), so tonight's C5 arm covers plies ≥ 2 only. Small: pruning at ply 1 needs iteration depth ≤ 6. | verified |
| S2-32 | qsearch searches all four promotions and exempts them from delta pruning. | reported |

- **S2-26, what other engines return from reverse futility (read from source 11-19; % = share of the way from the eval to
  beta, our `RFP_RETURN_BLEND` scale):** the raw eval (0%): SF11, Ethereal, Weiss, Koivisto (Koivisto returns beta in a
  separate depth-1 case), and us today. The midpoint (50%): Berserk, Obsidian, PlentyChess, Caissa (51%). Further toward beta:
  SF18 67% (`(2 * beta + eval) / 3`), SF19 65% (`(661 * beta + 363 * eval) / 1024`), Reckless 69% (`lerp(eval, beta,
  0.6945)`). Stormphrax interpolates by a tuned factor (its value was not in the fetched file). So the pull toward beta is the
  modern direction, not universal, and its size is tuned per engine (50-69%). #282 tests the FORM once at 67. **Final-tuning
  candidates (owner 11-19: exact values wait for a tuning pass near the end, since the engine keeps moving the optimum):** the
  other values (50 / 65 / 69), returning what the prune proved (`eval − margin · rd`, a fixed amount off the eval rather than
  a fraction of the gap), and treating a lazy-estimate return (S2-9: 33-38% of our RFP returns) differently from a full eval.
  **S2-9 is NOT a tuning item (owner 11-19: "a more serious problem ... still part of the bug fixing"):** knob
  `LAZY_FAIL_HARD` (default 0) returns the bound a lazy estimate proved (beta at reverse futility and at qsearch's stand-pat
  cut, alpha − 1 as a futility-pruned move's bound under `SV2_FUT_BOUND`); games in #281, before S2-26's blend (#282).
  Lazy eval itself is not ours alone: SF11 has a global `LazyThreshold` (1400 + non-pawn material / 64) and returns the lazy
  value raw through RFP too; ours differs in being asked per site with the window's bound. NNUE engines evaluate fully.
- **S2-9, the form (measured 11-19 16:35-17:03 on a plain check build, every gate equal):** the first form, mode 1 (return
  beta), costs **+28.9% bench nodes** (249 / 46,312,304; registered +0.5 … +5%, a large miss). Ablated by site: reverse
  futility alone +24.3%, the stand-pat cut alone +20.6%, no change with lazy eval off (35,160,332 both), and +26.8% with the
  near-miss re-search off (`VERIFY_MARGIN=0`; its margin is 16 pawns, so it already re-searched nearly every reduced fail
  low). The cost is the lost fail-soft information itself: later probes cut on the stored size. **Mode 2** returns what the
  lazy exit proved, the estimate less the margin M it cleared its bound by (`g_lazy_margin`; never below beta): 249 /
  37,325,964 (**+3.9%**; registered +5 … +15%), reverse futility alone −0.6%, the stand-pat cut alone +2.9%; game12 d10 **9/12**
  at 2,785,346 (+15%) vs 7/12 (mode 1 also 9/12, at 3,221,293). #281 plays mode 2. **Mode 1 PARKED**, trigger: mode 2 passes
  and the question becomes whether a tighter bound helps further, or a node saver frees ~25% of the budget.
- **S2-9 mode 2, #281 (2026-11-19/20) — NEUTRAL (leaning negative), PARKED.** 2,000 games +570 −633 =797, 48.4%, **−10.9 Elo
  (95% −22.4 … +0.5)**, pentanomial [90, 248, 375, 209, 78]; registered −6 … +12 (a miss, low). **Not a node cost:** game depth
  11.7 (lfh) vs 11.6, nodes per move 360,716 vs 361,418, nps 1,590,156 vs 1,594,991. So the lean is per depth, and the
  "node-adding fix, pair with a node saver" park reason does not fit. A reading (not yet ablated): "estimate − M" is proven
  but biased low by M (1.5-3 pawns × site scale) on every lazy fail high, while the raw estimate is unproven but roughly
  unbiased; SF11 returns its lazy value raw. If so, the defect is the full-depth TT store of an unproven size, not the
  returned value. Outside judges skipped (≈ 5.1 h saved). #282 and #283 therefore run on gen 7.7. Re-test triggers: a form
  that keeps the raw return but stores a lazily cut node's bound at reduced depth (or flags it so a probe cuts only at the
  window it was proved for); or lazy eval's margins reshaped. Split by site first (reverse futility vs stand-pat) if it is
  reopened: the stand-pat half carries the +2.9% bench nodes.
- **S2-26 `RFP_RETURN_BLEND=67`, #282 (2026-11-20) — NEUTRAL, PARKED (a final-tuning candidate).** 2,000 games +577 −600
  =823, 49.4%, **−4.0 Elo (95% −15.3 … +7.3)**, pentanomial [79, 247, 368, 230, 76]; registered −5 … +20 on the gen 7.7 base
  (inside, at its low end). Game depth 11.7 / 11.7, nodes per move 372,522 vs 373,127, nps 1,645,865 vs 1,653,442; bench
  +0.34% (registered +1 … +6%, a miss low). The 11-20 04:14 Windows Update restart cut the run: the 900 games of chunks
  2821-2823 were kept, chunk 2824 (193 games overlapping the install) was set aside unread and its seed replayed whole, and
  speed was unchanged after the update (every chunk 1.69-1.72 M nps on both sides). Outside judges skipped (≈ 5.1 h saved).
  A reading (not ablated): the two forms that shrink a static cut's returned value both read below zero (S2-9 mode 2 −10.9,
  S2-26 −4.0), so our pruning margins may be tuned around the raw return (an absorbed tuning,
  [[a-correctness-fix-into-absorbed-tuning-is-not-free]]). Re-test triggers: the end-of-arc tuning pass with the other values
  listed above (50 / 65 / 69, `eval − margin · rd`, lazy and full evals apart); a return-value form paired with an
  `RFP_MARGIN` re-sweep; or S2-27 / S2-29 changing what a stored static-cut bound does in the TT.
- **S2-1's off arm `CHECK_EXTENSION=0`, #286 (2026-11-21) — NEUTRAL (a form item, +2σ rule).** 2,000 games +643 −627
  =730, 50.4%, **+2.8 Elo (95% −9.1 … +14.6)**, pentanomial [91, 229, 348, 237, 95]; registered −15 … +5 (inside; my lean
  "slightly negative" was wrong in sign, not resolvably). Depth 11.8 vs 11.7 (registered +0.0 … +0.2: inside), nodes per
  move 370,279 vs 365,427 (+1.3%), nps +1.6%, time per move 0.225 vs 0.226 s. Chunks 56.2 / 48.2 / 51.2 / 50.5 / 46.3 /
  51.8 / last 200. Reading: today's contested-check rule earns nothing measurable over no extension at all, at 10+0.1. It is
  the reference arm for the fixed forms (`CHECK_EXT_FORM` 3, then 1, in s7pgo); not a ship candidate by itself (removing an
  extension is a form choice, and a neutral one). Re-test triggers: the forms' results (if both read below today, off
  becomes the simplest form); the C7 retune.
- **The mate bundle `FIX_TT_MATE=1, FIX_MDP=1, ENABLE_NULL_MATE_CLAMP=1`, #285 (2026-11-21) — PARKED (hygiene, z −1.26 ≤
  −1).** 2,000 games +571 −613 =816, 48.9%, **−7.3 Elo (95% −18.7 … +4.1)**, pentanomial [92, 231, 376, 229, 72]; registered
  −5 … +8 (below its floor). Time per move 0.224 vs 0.225 s, max 1.839 vs 1.765 s, depth 11.6 vs 11.7, nodes per move
  368,237 vs 370,363 (−0.6%), nps −0.3%. By its registered rule the targeted legs (eg_critical endgame starts, the 60+0.6
  behaviour run) and the outside judges did not run, so the venue where it was expected to matter (long thinks such as UI
  game 56's 150 s move; side check A: FEN 47 at d22 167.0M → 16.0M nodes) is UNREAD. Second non-positive read: as gen 6.6
  (11-04) it was below the SF18 bar. Both TT-hygiene items of the night (S2-4, this) read −5 … −7 at 10+0.1: the shape of
  [[a-correctness-fix-into-absorbed-tuning-is-not-free]]. Re-test triggers: the targeted legs read for information (the
  owner's call: ≈ 5.5 h); a mate-range cost found in long games or UI games; S2-33 recurring; the end-of-arc tuning pass.
  **Information legs, #287 (owner 11-21 "sure"; s6pgo vs g77pgo, no base knobs):** eg_critical endgame starts at 10+0.1,
  1,001 games +152 −165 =684 (68% drawn), 49.4%, **−4.5 Elo (95% −12.3 … +3.2)**, pentanomial [0, 70, 374, 55, 1];
  registered −5 … +15 (at its floor). Per move 0.212 vs 0.211 s, p95 0.506 vs 0.505, **max 3.044 vs 3.226 s**, depth 16.0 /
  16.0, nodes +1.5%. No conversion gain shows in endgame starts; the shorter longest think is one value, not evidence.
  60+0.6 behaviour run, UHO, 200 games +55 −62 =83, 48.2%, −12.2 (95% −48.1 … +23.5), pentanomial [9, 25, 36, 24, 6].
  - Per move: mean 1.359 vs 1.361 s, p95 3.458 vs 3.471, **max 11.69 vs 13.20 s** (−11%), depth 14.2 vs 14.3.
  - Registered: max −0 … −30%, mean and p95 ±3%, depth ±0.1. All inside.
  - **But the tail is the same** (scratchpad `think_tail.py`): moves over 8 s 46 vs 44, over 10 s 14 vs 15; the top ten
    run 11.69 … 10.40 vs 13.20 … 10.74. Only the single longest think differs, in both legs (3.04 vs 3.23, 11.69 vs
    13.20).
  - At 60+0.6 the clock manager caps a move near 13 s, so the pathological long searches the bundle shortens (side check A:
    FEN 47 at d22 167.0M → 16.0M nodes; UI game 56's 150 s move at a long time control) are out of reach here.
  - Three non-positive game reads in all (self-play −7.3, endgame −4.5, long −12.2). **Stays PARKED.**
  - Re-test triggers, sharpened: a long-TC venue where a move can run past ~30 s (UI games, the end-of-phase CCRL session);
    a mate-range cost found there.
- **S2-4 `PS_TT_FLAG_FIX=1`, #284 (2026-11-20/21) — self-play NEUTRAL (hygiene self-play bar met, z −0.84), but the
  outside judges read CLEARLY WORSE (pooled z −2.64 on one seed each) ⇒ NOT ELIGIBLE; PARKED pending the cause.** 2,001
  games +599 −627 =775, 49.3%, **−5.0 Elo (95% −16.7 … +6.6)**, pentanomial [92, 243, 351, 230, 84]; registered −5 … +12
  (at its floor). Chunks 48.8 / 47.0 / 52.5 (40 g) / 47.2 / 50.2 / 49.2 / 52.7 / 50.7 (146 g): the early deficit faded.
  Time per move 0.226 vs 0.225 s, depth 11.6 / 11.6, nodes per move 352,215 vs 351,163 (+0.3%), nps equal (registered depth
  −0.05 … +0.0: inside). Outside legs, played during a hold (ours 250k nodes): SF18 (1,100 nodes) seed 284111
  62.6% vs gen 7.7's 70.6% (−8.0 pp, z −2.16); SF1.1 (320k) seed 284211 41.0% vs 47.6% (−6.6 pp, z −1.71); pooled 51.8% vs
  59.1%, −7.3 pp ± 5.4, z −2.64. One seed per judge is a third of the hygiene bar's judge set, so it may be partly noise,
  but all three instruments lean the same way and the split (time-limited self-play ≈ −5, node-limited judges ≈ −25 Elo
  equivalent) is odd for a fix touching 3-7% of pre-search stores. Cause investigation (owner 11-20: an Opus agent when a
  fix fails oddly): `dev_notes/archive/search/S2-4-INVESTIGATION-2026-11-21.md` (Opus, read-only, 11-21 01:22-01:45). **Findings:
  no defect in the port** (✔ only beta narrows, `beta = std::min(beta, lowest_score)` at the end of the move loop; ✔ the
  stored `alpha_orig, beta_orig` are dead fields, their one reader `use_tt_entry1` has no caller; the agent: replacement is
  by depth only). **The structural difference from gen 6.7:** the pre-search's own reduced probe takes EXACT entries only
  (✔ `search_engine.cpp` ~9225, the bound-aware `use_tt_entry` call commented out beside it), so a false EXACT was a free
  dismissal and the honest LOWERBOUND is ignored; with S2-10's `score < beta` re-search rule each lost dismissal becomes a
  reduced plus a full-depth search. The fix's accuracy gain mostly has no reader (the merge discards pre-search values for
  root moves the last main pass scored, incl. root move 0, the main source of mislabels). Nothing is specific to fixed
  nodes. The agent's ranking: a small real cost plus one-seed noise ~55% (−7.3 pp at these score levels ≈ −51 Elo, 95%
  ≈ −89 … −13; overlaps self-play near −13 … −17); a productive bug (the false EXACT forced full-depth PV replies at ply 1,
  `search_v2.cpp` ~1314) ~25%; root-razor inputs ~10%; clock compensation ~7%; a port defect ~3%. **New partner knob for
  the next build: `PS_TT_PROBE_FIX`** (the reduced probe made bound-aware at the scout's own window; code in the report
  §b; gate: it alone must change the bench). Three registered fixed-depth checks in the report §c (6 single-threaded bench
  runs, holds only). Re-test triggers: S2-4 paired with `PS_TT_PROBE_FIX` (and/or S2-10 `PS_SCOUT_FIX`) vs gen 7.7, with
  the full outside set (the unplayed seeds 284112-3 / 284212-3 settle the size question); or the end-of-arc tuning pass.
  The base for #285 / #286 stays gen 7.7.
  **The three §c checks (11-21 14:33-14:42; results in the report §d):**
  - Check 1 failed as registered on WAC d10: 10 of 24 positions with no relabelled store still differ, against a 1%
    allowance. Seven differ by 1-5 nodes; the others by 548, 922 and 7,778. At d6 all 38 such positions are identical.
  - ✔ The counter is complete (only beta narrows), so the remaining channel is the eval and move-gen caches the bench keeps
    between positions. **Isolation run (11-21 20:52): 12 of 12 pairs equal** (registered "every pair equal": hit), so
    check 1 passes on its intent: the knob acts only through the stores it relabels. (Instrument note added to
    INSTRUMENT-MAP: a bench position's nodes carry cache state from the positions before it.)
  - Check 2: the pre-search grows on every set (WAC +2.34%, d6 +0.55%, game12 +8.27%). The main tree grows on WAC (+1.49%)
    and d6 (+0.80%) but shrinks on game12 (−2.32%). Neither "both sets" reading triggered.
  - Check 3: inside its bounds on WAC (best_changed +0.05 pp, razor −0.5%, winner_was_razored +0.23 pp). On game12 (12
    positions, information only) best_changed is +4.88 pp and winner_was_razored +2.0 pp: root decisions move on game
    positions.
  - Still PARKED. The pairing run with `PS_TT_PROBE_FIX` is unblocked and waits for its turn in the run order.
- **S2-6 `ROOT_M0_CUT=1`, #283 (2026-11-20) — NEUTRAL by the +2σ rule; HYGIENE ⇒ ELIGIBLE for the confirmation bundle
  (§10 item 4).** 2,000 games +621 −611 =768, 50.2%, **+1.7 Elo (95% −9.8 … +13.3)**, z ≈ +0.3, pentanomial [89, 217, 373,
  237, 84]; registered −5 … +10 (inside). The time saving did not show: time per move 0.227 vs 0.226 s, depth 11.6 / 11.6
  (registered +0.0 … +0.1 ply), nodes per move 353,498 vs 353,858, nps 1,559,782 vs 1,562,631. Hygiene because the root loop
  already returns after any later move that reaches beta; move 0 is the one exception. Outside judges skipped by the queue
  (≈ 5.1 h saved); they come with the confirmation bundle.
- **S2-3, #280 (2026-11-19) — FINAL: NEUTRAL, ~~PARKED (LOW)~~ → HYGIENE, ELIGIBLE for the confirmation bundle (owner's rule
  11-20, §10 item 4).** 2,001 games +620 −611 =770, 50.2%, **+1.4 Elo (95% −10.7 …
  +13.5)**, pentanomial [95, 241, 325, 239, 100]; depth 11.7 / 11.7, nps 1,603,024 vs 1,606,204. Outside judges skipped (no
  self-play pass), ≈ 5.1 h saved against the old form. Mid-run read: self-play even, 50.3% after 1,580 of 2,000 games. The registered
  prediction was −10 … +15, and the #277 count was below its prediction (20-26% of no-cut exits, ~0.4 pawn, against 30-80%,
  0.3-1.5 pawns). The games' own depth (1,587 games, 106k moves per arm): **11.674 vs 11.652**, time per move 0.226 s vs
  0.225 s, so the +22% game12 node cost does not appear in play. A plain null, not a masked per-depth gain: if neutral it is
  parked at LOW priority (not a front-line pairing partner), with triggers: futility pruning reshaped (its bound is eval +
  margin) or the root-razor work (PS-6, which S2-3's bounds feed).

- **Latent:** the correction-history update at a fail-low node learns from an upper bound; `moveGivesCheckFast` can report
  a false check on captures (its live callers pass quiets only).
- **For C7 (the verify retune):** since gen 7.5 no scout reduced by 3 or more is trusted on either side (a fail-high goes to
  full depth, a fail-low to depth − 2). So "cap the reduction at 2 and drop VERIFY" is the same search without the extra
  scouts: the honest baseline arm.

## 6c. The pre-search and the ply-1 entry (second Fable pass, 11-18)

Read in full: `reorder_legal_moves`, `pre_minimizer`, the merge and sorts, `root_tt_flag`, and the ply-1 `minimizer`
branch to its cutoff test. Not read: the ply-1 cutoff-history block (~7002-7078) and `minimizer`'s common exit.

**Known items, rescoped:**
- **S2-4: confirmed, but open-window calls only.** That means root move 0 of each pre-search pass, and the in-window
  re-search (~8880). In a null-window call beta cannot narrow without cutting, so those flags are right. Rare, but these
  are the PV nodes.
- **S2-10: confirmed, open-window calls only.** In a null window, (α, α+1) = (β−1, β), so the scout is right there and a
  re-search on score < β is a legitimate reduced fail-low. In open-window calls the scout-then-research pair removes LMR
  entirely.
- **S2-20: confirmed, narrower.** A returned 0 is refused by the TT's zero rule, so an unsound store needs a negative
  partial minimum above alpha. Second effect: with α ≥ 0 the first 0 makes a fake cutoff, and killer, counter, history and
  the move-cache order are written (~9272-9291).
- **S2-23: confirmed live** (~9277-9291, ~9316-9319). The continuation add is 4·rd² raw, where search v2 writes rd²
  through `hist_update`. The only commented block in `pre_minimizer` is ~9089-9129.

**New:**

| # | finding | class | status |
|---|---|---|---|
| **PS-3** | **After an aspiration fail-low, the front root move is picked by comparing upper bounds.** `descending_sort_wrapper` (~9777-9791) swaps the max `top_score` of the searched prefix to index 0. On a failed-low pass every `top_score` is a fail-soft upper bound, so the largest bound, not the best move, gets the next attempt's full-window search, seeds alpha, and takes the open-window pre-search (S2-10). S3 §7.2 covers `best_move` on such a pass, not the ordering. Count: flag a fail-low attempt, then on the next `alpha_beta` entry count front ≠ the completed move. Fix: no promotion when the failed pass's maximum did not beat its entry alpha. | D (ordering, time) | verified (mechanism) |
| PS-6 | S2-3 reaches the root razor: root `top_score`s are fail-soft bounds built from sv2 fail-low returns, which S2-3 makes too low by up to a futility margin (200-950 mp). That inflates `alpha − top_score`, and the razor's default action is break (threshold 100 mp from depth 8; ~5216, ~5252). Count: bucket `score_diff − razor_threshold` at each fire. | D, after S2-3's count | reported |
| PS-7 | S2-2 inside the pre-search: its target is D−1, so with `use_q_precautions` set every pre-search leaf is a static eval for D ≤ 6. Those scores order and razor the root at iterations 3-6. Count: split S2-2's counter pre-search vs main. | D, endgames | reported |
| PS-8 | Latent: `PRESEARCH_TAIL_MODE` 1-3 escape `TT_DEPTH_FIX` (mode 1 searches `tail_depth` but stores `depth`; modes 2-3 store `trusted_floor` with a real flag), at ~8888. | L | reported |
| PS-9 | Latent: `PLY1_NODE_PRUNE` returns a static eval that the root stores as a depth-D result and puts in `top_score` (~6807-6813, store ~5447): C3's shape at the root. Any earlier result for that knob carries it. | L | reported |
| PS-10 | Three root-level stores are safe after time-up only because a 0 is refused; `ENABLE_TT_STORE_DRAW=1` would arm them. | L | reported |

**Checked and clean:**
- **Reply lists stay paired with their root move.** The front swap stays inside the reached prefix, and appended pre-search
  entries keep their index.
- **Frames.** `negamax<true>` is in the root frame; the ply-1 `-score_move<false>(-β, -α, -β_orig, -α_orig)` is right.
- **Depth labels.** `TT_DEPTH_FIX` covers both live root-level stores.
- **Partial results never order the root:** on time-up, `reorder_legal_moves` returns the previous data.
- **The razor reads bounds, not partials.**
- **Ply-1 entry:** no RFP, null move or futility runs at shipped values. LMP and capture-SEE pruning reach ply 1 only at
  iteration depth ≤ 6 and ≤ 4.

## 6d. From the owner's UI games (11-19)

| id | finding | status |
| --- | --- | --- |
| S2-33 | **An iteration that explodes runs to the hard stop.** UI game 56 (`ui_games/ui_games.pgn`, 900+10 vs lichess AI level 7), 46.Kxg6 in a won pawn ending (FEN `8/6K1/6p1/6Pp/2k2P1P/2P5/8/8 w - - 1 46`, +24.5). | **reproduced 11-19** |

S2-33 in detail:
- **What happened:** depths 3-25 finished in 0.68 s (2.2M nodes). Depth 26 then ran 149 s, printed nothing and never
  finished. It was cut by the TM_MODE 1 hard stop, `min(5 × optimum, 0.8 × clock)`, which here was 5 × 29.9 s = 149.6 s
  (`uci_main.cpp`, the optimum / maximum block). The replay with the production binary and the game's clocks matched it to
  0.1 s.
- **Cost:** 150 s of the 224 s left. The next move, 47.f5, took 59 s for depth 22, its first mate score. A won ending
  reached 0:32 on the clock.
- **Why the 8 nodes/s:** the UI prints the last info line's nodes divided by the whole think, so its "8 nodes/s" is the
  depth-25 count over 150 s.
- **Two parts:**
  - (a) SEARCH: one iteration costs more than 200 times the one before it, at the depth where mate scores first appear. Look
    at aspiration windows and re-searches around mate-range scores, and at pruning switched off by mate-range bounds.
  - (b) TM: nothing stops an iteration that is far past the optimum. SF also has a maximum of about 5 × optimum, but its
    iterations do not jump 200 times in cost.
- **Same family:** 29.Rg5 in the same game took 145 s for one depth-18 iteration after the eval fell (+2.18 → +1.70).
  Optimum there was 39.5 s.
- **Count next:**
  - iterations whose nodes exceed 20 times the previous iteration's, per 1,000 moves, in the #275 games;
  - moves that hit the hard stop (the TMCNT line).

## 6e. Perpetual checks seen far too late (12-22, gen 7.14; the rule is built and parked; most of the gap is the endgame scale)

**Where it comes from.** An exchange-sacrifice position (32.Rxd5+, about +4) played out 50 times as White: 47 wins, 3 draws, all three
against SF18 at equal nodes, and all three a perpetual check AlphaUX walked into while it read +2 to +6. SF18 read 0.00 from the first
checking move on. Games, scripts and outputs: `E:\chess_data\owner_games\rxd5_2026-12-22\` (`perpetual.py`, `ablate.sh`).

| position, White to move | the move that lets the win go | AlphaUX | SF18 |
|---|---|---|---|
| `5r2/1kB5/1P3p2/2Qp3P/3P2P1/8/q4P1K/8 w - - 5 45` | 45.Qxf8 | still plays it at 8.1M nodes (d22), +5.5 | never picks it; 12M: Bg3 +4.3 |
| `4r3/8/3P4/8/3B4/3q2PP/1Q3P1K/5k2 w - - 7 68` | 68.d7 | still plays it at 10.1M nodes (d20), +5.1 | off it from 7,700 nodes; 12M: Be5 +3.8 |
| `7r/2Q5/4kp2/3q4/3P4/B4P1P/6PK/8 w - - 5 54` | 54.Qg7 | leaves it for good at 8.9M nodes (Qe7+) | off it from 7,100 nodes; 12M: Bc5 +1.4 |

The games gave each move about 240,000 nodes, so this is 35-40 times too little search, not a near miss: a defect per depth.

**What it is not:** no switch we have changes the first two at 4M nodes: the check extension's cap (6, 12, 30) and its forms 1-4, the
single-reply extension with and without them, singular off.

**The candidate: the upcoming-repetition rule**, which we do not have. Our search scores a repetition only once it stands on the path. SF
and Caissa also test, at each node, whether the side to move has a reversible move back to a position already on the path; if so it is worth
at least a draw to them, and alpha rises to the draw score. A checking cycle is then cut a ply earlier at every turn, so it collapses
instead of growing with the king's walk. Named once before as portable (`reference/caissa-search-brief-2026-07-14.md`, item 12). That it fixes
these positions is a hypothesis until it is built.

It should also help the other way round, by finding a perpetual when we are the side that is losing.

**How often it costs a game** (12-22, finished games, `E:\chess_data\uprep_check\lost_wins.py`): games of ours drawn by threefold in which
we claimed at least +2 within our last 15 moves.

| venue | games of ours | claimed +2 or more | the opponent agreed | claimed +1 or more |
|---|---|---|---|---|
| against SF18 (#358-#361) | 3,500 | 28 (0.80%) | 11 | 49 (1.40%) |
| against SF1.1 (#358-#361) | 3,305 | 43 (1.30%) | 22 | 100 (3.03%) |
| self-play, #361 leg A, both sides | 8,000 | 46 (0.57%) | 24 | 194 (2.42%) |

Turning every +2 case into a win would be worth 0.3-0.65 points in a hundred, about 2-5 Elo. Not every claim was a real win, so saving wins
alone is worth less than that; finding perpetuals when we are losing adds to it, and perpetuals adjudicated as draws are not counted here. So the
games' centre of +4 below is on the high side of likely, and 4,000 games (about +-8) may not resolve it.

**Written 12-22, not compiled yet:** `UPCOMING_REP` (off by default), branch `upcoming-rep` from `capt-losing`, worktree
`E:\chess_data\wt_uprep`. In the move loop, once a move is made: if the opponent can step back with one reversible move into a position
already on the path, the move is worth at most a draw. With alpha at a draw or better it fails low without a search; otherwise it is searched
against a draw. The test comes before the child's TT entry is read, since that entry knows nothing of the path. Like SF it looks only at
positions inside the search (three, five, ... plies back, no capture or pawn move between), stops at a null move, and finds the move in a table
of all 3,668 reversible moves by key. `-DSV2_UPREP_VERIFY` answers every question a second, slow way and counts differences.

**Registered before the first build** (`E:\chess_data\uprep_check\run.sh`, fixed depth and fixed nodes, about 3 minutes):

| | expected | range / bar |
|---|---|---|
| off | 250 / 20,978,963 | exact |
| differences from the slow answer | 0 | 0, else a bug |
| the three positions at 1M nodes | off the move that lets the win go on 2 | bar: at least 2 of 3 |
| nodes, WAC300 / STS300 / game100 at d10 | -0.5% | -3 ... +2% |
| WAC300 solved | 250 | 246 ... 254, bar 246 |
| time per node against off | +0.5% | bar +2% |
| 4,000 games at 10+0.1 | centre +4 | band -5 ... +13 |

Every bar met: it goes to games on top of whatever #361 leaves. The positions missed: the rule is not the cure, and the cause is looked for
again before any games.

**First build (12-22): the rule as written fails, because it is half of the rule.** Off is exact, 0 differences from the slow answer, WAC300 248,
time per node level by medians (849.5 against 850.4 ns; one of the twelve runs stalled at 47 s against 18, which made the script's plain sum
read +25%). But the nodes rose 1.2-3.7% (+7.0% on the endgame set) and only 1 of the 3 positions was fixed, against a bar of 2.

- *The cause:* SF's `has_game_cycle` does not ask whose piece the linking move belongs to while the earlier position is inside the search
  (`if (ply > i) return true`). The step can be the side to move's own (it can go back and repeat), or the other side's: it could have come
  here at once from the earlier position, so its detour gained nothing. The second case is the shape of a perpetual, the queen back on its
  square and the king one square further. Only the first was written, and the slow answer shared the assumption, so 0 differences proved nothing.
- *The yardstick was poor too.* In the 68.d7 game the checks are White's own: after 68.d7 Qf3 it is White who must take the draw, so the miss
  is a quiet threat, not a cycle. And SF18's 8,000 nodes partly show its eval, not that it sees a draw.
- *A better one:* `mkset.py` takes every game of ours drawn by threefold in which we claimed +2 or more within our last 15 moves (self-play of
  #358-#361) and keeps the position after our last such move when SF18 at 1M nodes calls it level: **134 positions** (`perp.epd`).
  `perpset.py` counts how many each setting sees as drawn (|score| < 0.60) at 250,000 nodes. Off 67 (50%), the half rule 65 (49%), **SF11
  111 (83%)**. The set holds our own misses, so the distance to SF11 is overstated; arms of ours compare fairly.

**`UPCOMING_REP 2` = both halves. Registered before its build:**

| | expected | bar |
|---|---|---|
| off | 250 / 20,978,963 | exact |
| differences from the slow answer (now both sides' pieces) | 0 | 0 |
| seen as drawn, of the 134 | 95 (71%) | at least 81 (+10 points over off) |
| nodes, WAC300 / STS300 / game100 at d10 | +1% (-4 ... +5%) | none; reported |
| WAC300 solved | 249 | 246 |
| time per node against off, medians | +0.5% | +2% |
| 4,000 games at 10+0.1 | +5 (-4 ... +14) | the ship rule |

**Second build (12-22): the full rule is correct and still misses its bar.** 0 differences from the slow answer; WAC300 247; nodes WAC +1.4%, STS300
+1.1% (160 solved against 166), game100 +4.5%, endgames +5.2%. The time read is missing (the script ran from the wrong folder); the first build's
was level. Seen as drawn, of the 134:

| nodes a position | off | full rule | gained / lost | constant checks, of 67: off → on |
|---|---|---|---|---|
| 250,000 | 67 | 71 (bar 81) | 9 / 5 | 48 → 52 |
| 1,000,000 | 82 | 89 | 12 / 5 | 51 → 57 |

So it helps perpetual checks a little, more so with more search, and it is not the cure. **PARKED, off, branch `upcoming-rep`.** Trigger: step 3f's
package (more reduction leaves more room for a cheap draw), or a longer time control. No games on its own: its likely gain (2-4 Elo) is below what
4,000 games resolve. Switching off late-move pruning, futility, reverse futility or null move, or lifting the check-extension cap, does not help either.

**What the set shows instead: most of the gap is not repetition.** By how SF18's line holds the draw (`classify.py`): constant checks 67 positions
(off 48, SF11 62), mixed 23 (6, SF11 18), quiet play 44 (13, SF11 31). Of the 67 mixed and quiet ones, 30 are still not level at 2M nodes
(`quiet.py`), mostly plain drawn endings: rook and rook pawn against rook, knight and pawns against knight and pawns, queen endings on one wing.
That is the eval's endgame scale: `ENDGAME-PAWN-CAP-DESIGN-2026-12-22.md`.

## 7. Records found wrong

- `search_engine.h:3193-3196` calls `ENABLE_QPREC_PHASE_GATE` "default-off, a documented negative"; it is on (S2-2).
- LAZY-EVAL.md §1 says a lazy value "is never cached"; it reaches the TT and the q-cache (S2-9).
- The S5 audit (§1.8, §1.10) still shows `FIX_RESEARCH` / `FIX_MIN_SCOUT` / `FIX_MIN_RD1` at 0; they have shipped since gen 7.5.
- Memory `search-correctness-asymmetries-2026-10` predates the gen 7.5 ship.
- KNOWLEDGE-MAP treats singular extension as resolved-neutral; that verdict was measured with live defects (MOVEGEN C1, S5 D2 / D4).
- CLAUDE.md's top baseline block (gen 6.5) is stale against gen 7.6.

## 8. Not yet audited (where to look next)

- The ply-1 node's own entry pruning: v1 `minimizer` `cur_depth == 1`, `search_engine.cpp` ~6640-7110 (RFP, null and
  futility at ply 1, and the A6 child-futility asymmetry).
- The root's carried ply-1 reply lists (`second_level_moves_list` / `SearchData`): do they still belong to their root move?
- TT replacement (direct-mapped, always-replace: the policy, not just its existence); q-cache aging (never aged).
- Move-scorer internals (`score_quiet`, `mf_get`, the threat-ordering terms) and history magnitudes and saturation.
- `lazy_request` internals and every caller's threshold.
- The time manager's rules (soft / hard limits, stability, score-drop) beyond what C6 / C9 cover.
- The Cython / UI path (one game per process: it plays the 35k decay regime of S2-5).
- Latent features before they are turned on: singular, ProbCut, IIR, improving, TT-move ordering.

## 9. What happens to each finding

1. Count it with a count-only counter on a fixed-depth bench. That is safe to run beside the owner's games.
2. If it fires, build a fix behind a knob (default 0 = byte-identical), with the result recorded in the knob's comment.
3. Register a prediction, then play games: self-play 10+0.1, SF18 at equal nodes, Stockfish 1.1 node-limited (the third
   judge since 11-19, replacing Mediocre; its node count from the #279 ladder).
4. Expect some findings to be "productive bugs". The engine was tuned around them (S2-1 and S2-5 especially), so fixing
   one may need its margins retuned with it.
5. **A node-increasing fix that reads flat or bad is parked, not rejected** (owner, 11-18). Its value can be masked until a
   node-saving change frees the budget, so park it with a trigger that names its partner. Expected node direction of each
   fix:
   - **more nodes:** S2-1 fixed (more extensions), S2-2 (qsearch at more horizons), S2-26 / S2-9 (smaller stored bounds,
     fewer TT cuts), S2-4 (fewer EXACT cuts);
   - **fewer nodes:** S2-6 (no move-1 search after a move-0 fail-high), S2-10 (LMR back at open-window pre-search nodes);
   - **unclear:** S2-3, S2-5.

## 10. Sweep 3 (2026-11-20): six read-only Fable agents, reports in `dev_notes/active/SWEEP3-*-2026-11-20.md`

Owner 11-20 (weekly-reset day): Fable agents for deep reads, design, bug finding and giants comparisons; "I don't mind spending
the time to see through all the items if they truly are things that we should be checking out". Nothing was run; every size
below is unmeasured unless marked. Claims I re-checked in the code are marked ✔.

| report | what it settles | headline |
|---|---|---|
| `SWEEP3-S2-1-CHECK-EXTENSION` | S2-1 | ✔ defect at `search_v2.cpp:1040`. Today's rule extends *contested* checks (attacked and adequately defended), incl. defended pawn checks (§5's "pawn checks never extended" is wrong). **§6b's "the plain fix extends nearly every check" is wrong:** by #277's counts the fix extends 31-47% of eligible checks (✔ arithmetic); June's −43.9 arm extended 100%, on v1. Every check is also exempt from LMR / LMP / futility, extended or not; SF11/18/19 and Reckless SEE-prune losing quiet checks (new, uncounted). Arms: knob `CHECK_EXT_FORM` 1 = SEE-correct, 2 = contact checks passing SEE, 3 = "king must move" (double, safe contact or knight checks), 4 = SF11's rule; plus `CHECK_EXTENSION=0` (no build). The agent leans to 3. ✔ The #277 count code is live in production (`search_v2.cpp:1039-1046`, an `attackersMask` per dropped check): guard it in the next build (result-identical). |
| `SWEEP3-S2-5-S2-2` | S2-5, S2-2 | ✔ Middlegame roots never reset `DECAY_INTERVAL` (`search_engine.cpp:4396-4412`), so after the first endgame-rooted search every later one runs at 125k-200k: 1-3 history halvings per move instead of ~10. That stuck regime is close to SF18/19 (age once per search); the designed 35k is not, so "restoring" it should lose. **The UI (one game per process) plays every opening at 35k**, a regime the tests almost never play. Arms `DECAY_FIX` 1 = re-decide per search (−25 … +5), 2 = reset on `ucinewgame`, 3 = middlegame roots take an explicit `DECAY_MG` 150000 (a deterministic null control). S2-2: one live site (`search_v2.cpp:459-470`); arms `QPREC_FIX` bits 1 in check / 2 null subtree / 4 iteration depth / 8 off; play 1, 3, 8; −3 … +8; judge partly on endgame starts. Separate runs, no 2×2. **Side finding ✔ (arithmetic, uncounted): `LMR_SHAPE 1` at `LMR_PRODUCT_DIV 64` is saturated.** SF11 divides the same product by 1,024; ours exceeds the `rem − 2` clamp at every remaining depth ≥ 3 and move ≥ 2, so every reduced scout starts at child remaining depth 1 before the history / improving / capture-chain adjustments. With `VERIFY_MARGIN` 16 pawns re-searching nearly every reduced fail-low, the effective reduction is the verify depth. Count: `_side_1120_fixed.sh` C. It belongs at the head of C7. |
| `SWEEP3-S2-33-EXPLODING-ITERATION` | S2-33 | H1 ✔ (mechanism): with `FIX_TT_MATE=0` no mate-range score is ever stored in the TT (`cache_management.h:1171-1177`, `:1195`), so a mate proof gets no transpositions; the game's first-mate iterations cost 21.6M / 42.9M / 172M nodes for mate in 9 / 10 / 12 (~2× per mate move). H2-H6: mate guards make mated nodes full width, re-search rules without a mate guard, the aspiration ladder (S3-1), no MDP. Ruled out: table bounds, S2-2, S2-5, the 32-bit counter. Decisive test: `_side_1120_fixed.sh` A / B. TM part: `TM_ITER_CAP=300` / `TM_ITER_FLOOR=100` (cut an iteration at 3× the scaled optimum unless the score dropped or the best move changed); 1-5 fires per 1,000 moves, −3 … +3. 29.Rg5 is a different mechanism (normal growth plus the score-drop scale). |
| `SWEEP3-TRIAGE` | every open item | 49 rows: GAMES NOW 2, COUNT FIRST 12, FIX-ONLY 11, PARK 17, **NOT REAL 6 (S2-12, S2-13, S2-15, S2-24, S2-27, A6)**. Games: the mate bundle + S2-14 (trigger fired 11-19), S2-29 TT replacement (count first), S2-4 + S2-10 (`PS_SCOUT_FIX`, −1 … −5% nodes), S2-7 + S2-18 (count first; the one-line S2-7 fix is insufficient), one hygiene bundle (S2-8, S2-11, S2-16, S2-17, S2-32). Bench identity only: S2-20, S2-21. The margin question: `RFP_MARGIN` was always set with the raw return, but the blend moved bench nodes 0.34%, so a fixed-depth 3×3 grid first and any game at the head of C7. Whole phase ≈ 105-120 h. Corrections: S2-10 overstated (a fail-soft scout ≥ beta skips the re-search), S2-11's shortest case is 3 plies, PS-3 is a heuristic, PS-6 covered by #280, A6 fires at iteration 5 only. |
| `SWEEP3-BUGHUNT-TM-PLY1` | TM, ply-1 entry, carried reply lists | No live class-D defect; ply 1 and the reply lists are sound; the TM cannot overrun the clock. New: **S3-1** a mate-range aspiration fail is widened ×2 from the old score three times before the full window, each pass re-running the pre-search (`ASPIRATION_RECENTER` excludes mates; SF11 re-centres), an S2-33 candidate; S3-2 the score-drop factor sees only the drop within this search, not since the previous move; S3-3 low clock: the hard limit floors at 10 ms and can cut the first pass (its suggested fix `TM_LOWCLOCK` is **out of date: revoked 11-06 by its replicate, +3.5**); S3-4 … S3-10 small or latent. S2-33(b) sharpened: the hard limit is 5× the unscaled optimum, up to 24× the scaled soft limit in "easy" positions (`TM_HARD_SCALE` sketch). |
| `SWEEP3-BUGHUNT-TT-LAZY-ORDERING` | TT, caches, lazy eval, move scoring | No new wrong-value defect in the TT, caches or lazy eval. New, ordering and sizing: **S3-20** quiet under-promotions score 5,000 / 10,000 / 15,000 (✔ `move_gen.h:1346`, `(promotion − 1) × 5000`), level with or above killers, and are never reduced or pruned; **S3-25** eval / q / move caches stay at 2^20 whatever `Hash` is (testable with existing knobs, no code); S3-21 the move-cache "best two quiets" re-rank swaps instead of inserting (the `FIX_KILLER_SPLICE` shape); S3-22 killers ahead of the remaining good captures after two cutoff moves; S3-24 same-piece captures score 0 in the good-capture tier; S3-23 a q-root q-cache hit rewritten with a recomputed flag; latent S3-26, S3-27. S2-28 sharpened: `moveFrequency` passes the capture tier from about iteration 17. |

**Status of the TT / lazy / ordering sweep's items, S3-20 … S3-27, as of 12-10** (promoted 2026-12-10 from
`archive/search/SWEEP3-BUGHUNT-TT-LAZY-ORDERING-2026-11-20.md` §1 and its per-item sections). Searched in this register,
OPTIMIZATION_LOG, `SESSION-HANDOFF-2026-11-29.md` and `search_engine.h`: only S3-20 was ever built.

| item | class | status | source |
|---|---|---|---|
| S3-20 quiet under-promotions ordered near the front, never reduced or pruned | E; D in endgames | built as `UNDERPROMO_QUIET` 1 / 2 / 3, read at fixed depth only (s9 build: bench nodes −0.14 / +0.49 / −1.62%). **PARKED, not run** in games: a form item moving nodes by ±0.5-1.6%, which 2,000 g cannot resolve. Re-test triggers: Stack D's reduction form changes, or an endgame-promotion venue is built. The first has fired (gen 7.9's form B, gen 7.11's `LMR_FRAC 2`); the "re-test on Stack D's winner" pairing (OPTIMIZATION_LOG 2026-11-29) has no recorded run | item 32 below |
| S3-21 on a move-cache hit, the "best two quiets" re-rank swaps instead of inserting (the `FIX_KILLER_SPLICE` shape), and scores captures in the tail with the quiet scorer | D (ordering, LMP index) | **no verdict recorded (not tested)**: neither the count nor the fix (`TOPK_INSERT`, sketched) was built. Sweep estimate: bench nodes −0.5 … +0.5%, games −3 … +6 | sweep §S3-21 |
| S3-22 after two different cutoff moves at a node, killers and the counter move are inserted ahead of its remaining good captures | E (ordering) | **no verdict recorded (not tested)**: `SPLICE_SKIP_LEADS` sketched, not built; estimate bench nodes 0 … −0.5%; to bundle with S3-21 (disjoint lines, one counter build) | sweep §S3-22 |
| S3-23 a q-cache hit at the qsearch root is written back with a flag recomputed against the probing window, so an EXACT entry becomes a bound | E | **no verdict recorded (not tested)**: `QCACHE_KEEP_EXACT` sketched, not built; estimate qsearch nodes 0 … −0.5%; take it when the q-cache is next touched | sweep §S3-23 |
| S3-24 the good-capture tier mixes two scales (fast path `victim − attacker`, slow path the exchange value), so every same-piece capture scores 0 | E (ordering) | **no verdict recorded (not tested)**: `CAPTURE_KEY` sketched, not built; estimate bench nodes −0.5 … −2% (mostly qsearch), games −2 … +6 | sweep §S3-24 |
| S3-25 the eval, q and move caches stay at 2^20 entries whatever `Hash` is; at long controls each is overwritten many times inside one search | E | **no verdict recorded (not tested)**: needs no code (`Knobs TT_LOG2=25,EVAL_LOG2=23,QCACHE_LOG2=23,MGCACHE_LOG2=22` vs the default, time to depth 20 on a few positions, one process per setting); no run found. Estimate: nothing at 10+0.1; a few % to 15% less time to depth at 30 s per move; about 1.6 GB per process at those sizes | sweep §S3-25 |
| S3-26 (latent) `TT_WAYS` > 1 buckets have no age, so deep slots fill with dead entries | L | not tested; fix (an age field) before any `TT_WAYS` test (the sweep placed it with S2-29's run) | sweep §S3-26 |
| S3-27 (latent) lazy move generation (`SV2_LAZY_GEN`, off) is not order-identical once a quiet scores ≥ 200,000 | L | not tested; fix before enabling it at long controls | sweep §S3-27 |

**Run order for the rest of phase H (my merge, 11-20; ≈ 6-7 days of box time, so ≈ 11-27/28):**
1. Running / queued: #283 S2-6 → #284 S2-4.
2. One build (all new knobs default 0, byte-identical; the S2-1 count code guarded): `CHECK_EXT_FORM`, `DECAY_FIX` + `DECAY_MG`,
   `QPREC_FIX`, `PS_SCOUT_FIX`, `PS_TT_PROBE_FIX` (S2-4's partner, 11-21), `TM_ITER_CAP` / `TM_ITER_FLOOR`, the S2-14 guard, the hygiene fixes, and S3-1 if tonight's count
   supports it. Built inside a queue step while no timed work runs.
3. Games, in order: the mate bundle (+ S2-14; promoted by S2-33's H1 if `_side_1120_fixed.sh` A confirms it) → S2-1
   (`CHECK_EXTENSION=0`, forms 1 and 3) → S2-5 (`DECAY_FIX=3`, then 1) → S2-2 (`QPREC_FIX` 1 / 3 / 8) → S2-33(b) the TM cap →
   S2-29 (after its count) → S2-4 + S2-10 → S2-7 + S2-18 (after its count) → the hygiene bundle → C7 last (the verify retune,
   with the LMR saturation question and the margin grid at its head).
4. **Owner decision 11-20: hygiene fixes ship on "not harmful"** ("if there is a justifiable reason to say something is
   cleaner, then I suppose we should go with it"). Rule in `dev_notes/current/JUDGING-SEARCH-IDEAS.md` §4: the fix restores a
   statable invariant with one right form and no constant; self-play z > −1, then pooled outside z > −1, then the owner's yes;
   items that clear their own self-play are confirmed together in one bundle against production before the ship. Applied:
   - **S2-3 (#280, +1.4, z ≈ +0.2) is hygiene** (a fail-soft upper bound below the true value is unsound; SF raises
     `bestValue` to the futility value) → eligible, joins the confirmation bundle. (I had listed it as a form choice before
     the rule was written; it is not one: there is one right bound.)
   - S2-6 (#283) and S2-4 (#284) are hygiene (the root loop's own rule after move 0; EXACT only for an in-window result): read
     their z under this rule. Result: S2-6 eligible (z +0.3); S2-4 self-play z −0.84 but outside z −2.64 ⇒ not eligible,
     parked pending the cause (§ results above).
   - The mate bundle (+ S2-14) and the sweep-3 hygiene bundle (S2-8, S2-11, S2-16, S2-17, S2-32; S2-20 / S2-21 by bench
     identity) are hygiene.
   - S2-9 mode 2 and S2-26 stay parked: more than one defensible form / a constant.
   - Run order gains one item: the **hygiene confirmation bundle** (everything eligible, together vs gen 7.7, self-play +
     outside judges) before C7, so C7 tunes the clean base.
5. **Owner 11-20: targeted items get venue legs where they fire** ("endgame starts, smaller but longer runs to see
   behaviour"), registered per queue; standard self-play stays the not-harmful check:
   - S2-2 `QPREC_FIX`: an endgame-start leg is the primary read.
   - The mate bundle: endgame starts (moves and time to mate in won endings) and a smaller 60+0.6 run read for behaviour
     (longest think, hard-stop hits).
   - S2-33(b) the TM cap: a smaller long-TC run (60+0.6 or 180+1.8) read for the time-per-move distribution, cap fires and
     hard-stop hits.
   - S2-5 `DECAY_FIX`: a fastchess `restart=on` leg (a fresh process per game, as the UI plays).
   - Every venue's resolving power is counted before its null is read (pairs not decided by colour).
6. **End of phase H: a dedicated CCRL estimate (owner 11-20)** from a timed session against Stockfish 1.1 (≈ 2760 CCRL 40/15,
   to re-check): ~600 games at 60+0.6 plus ~150 at 180+1.8, a balanced book (not UHO), Mediocre at time odds as a second anchor;
   errors reported separately (statistics, anchor, TC / hardware). Plan in memory `later-test-vs-mediocre-for-an-absolute-rating`.
7. **The s7 test build (2026-11-21, `chess_engine_uci_s7pgo`, commit 5ed88fc; knobs in `dev_notes/archive/search/BUILD-S7-KNOBS-2026-11-21.md`).**
   Built 13:59-14:03 under a hold (`_build_s7.sh`, log `/mnt/e/chess_data/build_s7.log`). Every gate passed:
   default 254 / 35,922,538 == g77pgo, game12 7/12 2,412,001, v1 250 / 35,310,775, and the s6pgo knobs reproduce (PS_TT_FLAG_FIX
   252 / 36,566,334; the mate bundle 252 / 35,107,909; CHECK_EXTENSION=0 248 / 35,451,696). One-sample bench time (box held,
   so noisy): s7 31.85 s, g77pgo 33.27 s, s6pgo 34.95 s, i.e. the count-only counters moved behind `ENABLE_LMR_COUNTERS` may be
   worth ≈ 4% over production at identical results. To measure on an idle box before calling it (a result-identical speed ship
   candidate, memory `pure-speed-gains-are-always-welcome`). Bench WAC d10 (solved / nodes vs 254 / 35,922,538) and game12 d10
   (vs 7/12 2,412,001), with the registered direction:

   | knob | WAC | Δ nodes | game12 | registered | read |
   |---|---|---|---|---|---|
   | CHECK_EXT_FORM=1 | 265 / 39,564,281 | +10.1% | 8/12 3,203,176 | +8 … +20% | inside |
   | CHECK_EXT_FORM=2 | 250 / 35,406,337 | −1.4% | 7/12 2,300,608 | −4 … −0.5% | inside |
   | CHECK_EXT_FORM=3 | 255 / 35,250,045 | −1.9% | 9/12 2,379,333 | +1 … +8% | **miss (sign)** |
   | CHECK_EXT_FORM=4 | 258 / 42,039,169 | +17.0% | 7/12 3,236,122 | +12 … +30% | inside |
   | DECAY_FIX=1 | 255 / 36,331,723 | +1.1% | 7/12 2,360,854 | moves 3-10% | miss (smaller) |
   | DECAY_FIX=2 | identical | 0 | identical | identical by design | as designed |
   | DECAY_FIX=3 | 254 / 35,954,994 | +0.09% | 8/12 2,385,385 | within ±2% | inside |
   | QPREC_FIX=1 | 255 / 36,423,130 | +1.4% | 7/12 2,404,833 | 0 … +0.3% | miss (larger) |
   | QPREC_FIX=3 | 254 / 36,028,614 | +0.3% | 7/12 2,404,833 | +0.2 … +1% | inside |
   | QPREC_FIX=8 | 255 / 36,005,849 | +0.2% | 7/12 2,379,134 | +0.5 … +2% | miss (smaller) |
   | PS_SCOUT_FIX=1 | 251 / 34,863,260 | −2.9% | 7/12 2,178,204 | −1 … −5% | inside |
   | PS_TT_PROBE_FIX=1 | 259 / 37,686,747 | +4.9% | 8/12 2,558,002 | not predicted | — |
   | PS_TT_FLAG_FIX=1 + PS_TT_PROBE_FIX=1 | 259 / 37,139,599 | +3.4% | 8/12 2,286,422 | below 36,566,334 | **miss** |
   | all three pre-search knobs | 253 / 35,467,310 | −1.3% | 9/12 2,235,693 | — | — |
   | FIX_NULL_LOSS_BETA=1 | 253 / 36,986,577 | +3.0% | identical | small, likely up | larger than expected |
   | HYG_FIX=1 (S2-8) | 256 / 36,808,181 | +2.5% | **11/12** 2,814,720 | +0.5 … +2% | slightly above |
   | HYG_FIX=2 (S2-11) | 254 / 35,922,546 | +8 nodes | identical | may be identical | live, rare |
   | HYG_FIX=4 (S2-16) | 254 / 35,910,206 | −0.03% | 7/12 2,412,262 | — | live, small |
   | HYG_FIX=8 (S2-17) | identical | 0 | identical | may be identical | not proved live |
   | HYG_FIX=16 (S2-32) | 254 / 36,210,626 | +0.8% | 7/12 2,410,488 | a small decrease | **miss (sign)** |
   | HYG_FIX=31 (all five) | 257 / 35,665,589 | −0.7% | **11/12** 2,864,498 | — | — |

   Readings to keep (none is a verdict; WAC d10 is a fingerprint and tactical veto only): PS_TT_PROBE_FIX ADDS nodes because a
   stored upper bound now answers the scout and sends the move straight to the full-depth re-search that the reduced scout
   used to avoid by failing high (so it is not the node saver the S2-4 report expected; with PS_SCOUT_FIX the trio is −1.3%).
   S2-8's exemption solves 4 more game12 positions (11/12), the largest tactical change in the build. HYG_FIX bit 8 (S2-17) is
   not proved live: it needs a position near the 50-move limit with an evasion in qsearch.

   **First counts for the two count-first hygiene bits (11-21 14:43-14:52, `selfplay/_side_1121.sh` step 2; s7pgo,
   `ENABLE_LMR_COUNTERS=1`; raw `/mnt/e/chess_data/side_1121/HYG_*.out`).** `ENABLE_LMR_COUNTERS=1` leaves the default bench
   unchanged (254 / 35,922,538: count-only ✔). `[qdelta_permove] fires=` is CUMULATIVE across a run's searches (read the last
   print, not a sum); the per-search `[sweep2] qdelta_check` / `q_underpromo` are summed.
   - S2-8 (checking captures among per-move delta prunes): WAC d10 173,338 of 1,352,726 final cumulative fires = **12.8%**
     (registered 2-10%: miss, above); game12 4,057 of 52,804 final cumulative fires = **7.7%** (inside). (The side log's
     "1.11%" divided by a sum of cumulative prints: void.) The exemption matters more on the tactical suite than predicted;
     HYG_FIX=1 solves 11/12 on game12.
   - S2-32 (bishop / rook promotions searched in qsearch): WAC d10 31,258 of 8,328,822 qnodes = **0.375%** (registered
     < 0.1%: miss, above); game12 474 of 627,659 = 0.076%. HYG_FIX=16 raises WAC nodes +0.8% (the liveness miss, sign).
   - Neither count closes its item; both stay in the hygiene bundle, read by games.

8. **Outside-judge legs for #288 pre-played in the 11-21 hold (s7pgo, `CHECK_EXT_FORM=3` vs none; ours 250k nodes).**
   SF18 seed 288111: ctl 67.2%, cx3 69.4% (250 g each). SF1.1 seed 288211: cx3 stopped at 180 g (51.1%) when **SF1.1
   segfaulted at 16:26:22** (a crash dump; fastchess did not recover the leg). #288 replays any leg without a "Games: 250,"
   summary, so this one is re-played in full. They count only after #288's self-play passes (it did not: item 9).
9. **#288 DONE (11-21 20:18 → 11-22 07:14): S2-1 form 3 (`CHECK_EXT_FORM=3`, s7pgo) vs today's rule (gen 7.7) — NEUTRAL,
   PARKED.** Self-play 10+0.1 UHO, 2,001 g (seeds 2881-2888; chunks cut by the evening block and a hold, all
   complete): +605 −587 =809, 50.4%, **+3.1 (−8.2 … +14.4)**, pentanomial [73, 237, 372, 235, 83]. A FORM item, so the +2σ rule:
   neutral ⇒ parked, no further judge legs. Registered checks: self-play −4 … +12 **inside**; bench WAC nodes +1 … +8% **miss
   (sign, −1.9%)**; time per move unchanged **inside** (mean 0.225 s both, p95 0.562 vs 0.564); depth −0.01 … −0.06 read
   11.6 vs 11.7 at the report's one-decimal precision (≈ −0.1, at or just past the registered edge); nodes per move −0.8%, NPS −0.8%.
   The four judge legs played in the holds (information only, ours 250k nodes): SF18 seeds 288111-2 cx3 69.0% vs ctl 65.1%,
   +3.90 pp ± 5.11, z +1.50; SF1.1 seed 288211 49.6% vs 51.0%, −1.40 pp ± 7.59, z −0.36; pooled +2.13 pp, z +0.97. Beside #286
   (`CHECK_EXTENSION=0`, +2.8, −9.1 … +14.6): neither removing today's rule nor form 3 moves self-play; form 1 (#289) is the
   third reading. Re-test triggers: pair form 3 with a node-adding fix (it saves 1.9% WAC nodes and solves 9/12 game12 vs 7/12),
   or read it again at a longer TC, where the extension's depth matters more. Log `/mnt/e/chess_data/q288.log`.
10. **#289 (S2-1 form 1, `CHECK_EXT_FORM=1`) started 11-22 07:14; gates equal (265 / 39,564,281; game12 8/12 3,203,176).** The
    weekend-morning hold (q289.pause, lifted 10:55 on the owner's word; q289.go set)
    played the judge legs at concurrency 3, information only until self-play passes: SF18 seeds 289111-3 ctl 61.4 / 61.0 /
    63.8%, cx1 64.0 / 63.6 / 62.4%; SF1.1 seeds 289211-2 ctl 48.2 / 47.8%, cx1 50.2 / 49.0%. **Second SF1.1 fault in two days:
    in s11 seed 289213 cx1, game 239 (ours White) HUNG from ~10:38** — SF1.1 kept searching (58 CPU-min, state R) past its
    320k-node limit, and fastchess (tc=inf, no move timeout) waited for it after all 249 other games finished at 10:40. Found
    11:26; fastchess interrupted, the spinning SF1.1 then exited; the leg is incomplete (replayed in full if self-play
    passes). Self-play started 11:27. ★ For the next queue template: a leg watchdog (the leg's log unchanged for ~10 min ⇒
    SIGINT fastchess, then kill the engines) so an opponent hang costs minutes, not a morning (11-21 16:26 was a segfault).
11. **#289 DONE (11-22 17:11): S2-1 form 1 (`CHECK_EXT_FORM=1`) vs today's rule — NEUTRAL, PARKED.** Self-play 10+0.1 UHO,
    2,000 g (seeds 2891-2897, one uninterrupted daytime run 11:27-17:09): +604 −636 =760, 49.2%, **−5.6 (95% −17.3 … +6.1)**,
    pentanomial [102, 221, 364, 233, 80]; chunks 49.7 / 52.0 / 50.5 / 49.3 / 49.3 / 47.7 / last 200 44.3. Registered:
    self-play −12 … +10 **inside**; bench WAC nodes +8 … +20% **inside** (+10.1%); time per move unchanged **inside** (mean
    0.229 vs 0.226 s, p95 0.582 vs 0.567, max 2.32 vs 1.86); **depth −0.06 … −0.14 ply: MISS, far larger — 11.0 vs 11.5
    (−0.5 ply)**, nodes per move 330,905 vs 340,507 (−2.8%), **NPS −4.1%** (1,445k vs 1,506k: extended checks are costlier
    nodes). Judge legs played in the morning hold (information only, 5 seeds): SF18 63.3% vs 62.1%, +1.27 pp ± 4.35, z
    +0.57; SF1.1 (2 seeds; the third was the hung leg) 49.6% vs 48.0%, +1.60 pp ± 5.41, z +0.58; pooled +1.40 pp, z +0.80.
    By the queue's own pre-registered reading ("if negative, read depth: lower depth = a node cost, park with a partner"),
    form 1 is a NODE COST: half a ply lost for −5.6, and at equal nodes (the judges) it leans the right way. **S2-1 as a
    whole:** off +2.8, form 3 +3.1, form 1 −5.6, all inside ±2σ against today's rule ⇒ **today's rule stays**; no form
    resolves at 10+0.1. Re-test triggers: form 1 with a node saver or a check cap (its per-depth lean is the reason to
    keep it); S5's extension set (singular, check extensions reshaped together); a long-TC venue. Log `q289.log`.
12. **#290 self-play DONE (11-22 17:19 → 23:00): S2-5 mode 3 (`DECAY_FIX=3`: middlegame roots take `DECAY_MG` 150,000, so
    the interval no longer depends on what the process played before) vs today's sticking interval (gen 7.7) — NEUTRAL.**
    s7pgo, gates equal (WAC 254 / 35,954,994 = +0.09% vs 35,922,538; game12 8/12 vs 7/12). Self-play 10+0.1 UHO, 2,000 g
    (seeds 2901-2907, one uninterrupted evening run, q290.go): +623 −585 =792, 50.9%, **+6.6 (95% −4.8 … +18.0)**,
    pentanomial [83, 208, 378, 250, 81]; chunks 50.2 / 55.2 / 51.2 / 51.7 / 44.7 / 54.7 / last 200 48.3 (the −37 and +36
    chunks are inside a 300-game chunk's ±30; all clean, 0 warnings / forfeits / stalls). Registered: self-play −6 … +6
    **centre just above (+6.6), interval inside**; bench ±2% **inside**; depth ±0.05 **inside** (11.6 = 11.6); time per move
    unchanged **inside** (mean 0.226 = 0.226, p95 0.565 = 0.565, max 1.89 vs 1.82); nodes per move +0.3%, NPS +0.2%. As
    designed for the deterministic null control: in a long-lived process gen 7.7 already sits at 125k-200k after its first
    endgame root, and mode 3's 150k is the same regime. Self-play z ≈ +1.1 > −1 ⇒ **mode 3 meets the hygiene rule's
    self-play half** (statable invariant: the interval is a function of the root, not of the process's history); the
    outside half and the owner's yes wait for the hygiene confirmation bundle. The restart=on leg (the UI regime, where
    gen 7.7 plays 35k in middlegames) started 23:01, 1,000 g, registered −5 … +25, centre +8; then #291 (mode 1).
13. **#290 DONE (11-23 01:59): the restart=on leg (a fresh process per game, the UI's regime) — mode 3 +16.0 (95% −0.4 …
    +32.5), INSIDE the registered −5 … +25, above its centre +8.** 1,000 g (seeds 2951-2954): +323 −277 =400, 52.3%,
    pentanomial [35, 112, 176, 126, 51]; chunks 52.5 / 53.3 / 51.8 / last 100 50.0, all clean. Depth 11.6 = 11.6, time per
    move 0.226 = 0.226, NPS +0.1%. Restarted, gen 7.7 runs its middlegames at the designed 35,000 until the game's first
    endgame root (every UI game does), while mode 3 runs them at 150,000; so this leg is the long interval against the
    short one where they actually differ, and the long one leads by +16 at z ≈ +1.9 (one-sided p ≈ 0.03). It agrees with
    S2-5's report (§1.8: the stuck long interval is the productive part, close to SF18 / SF19's once-per-search aging) and
    with #291's registered prediction (mode 1, 35k everywhere, −25 … +5). **Mode 3 standing:** hygiene-eligible on
    self-play (z ≈ +1.1) with a near-resolved UI-regime gain; the outside judges did not run (self-play NEUTRAL, by the
    streamlined rule), so the outside half and the owner's yes wait for the hygiene confirmation bundle, unless the owner
    wants mode 3 confirmed sooner because the UI plays the regime where it gains. Box time 8.72 h (judges skipped: ≈ 5.1 h
    saved). Log `q290.log`. #291 started 02:00.
14. **#291 DONE (11-23 02:03 → 07:44): S2-5 mode 1 (`DECAY_FIX=1`: every search restarts from the designed 35,000, then the
    endgame ladder) vs today's sticking interval — NEUTRAL, +8.3 (95% −3.4 … +20.1); the registered −25 … +5 (centre −8) is a
    MISS: the sign was wrong.** s7pgo, gates equal (WAC 255 / 36,331,723; game12 7/12 2,360,854). 2,000 g (seeds 2911-2917):
    +632 −584 =784, 51.2%, pentanomial [82, 226, 352, 242, 98]; chunks 49.2 / 54.7 / 46.3 / 49.5 / 53.8 / 52.5 / last 200
    53.0, all clean. Depth 11.7 = 11.7 **inside**, time per move 0.225 vs 0.226 **inside**, NPS +0.3% (both arms 1.61M here vs
    1.52M in #290: box load, equal across arms). The S2-5 report's §1.8 reason for predicting a loss ("35k makes butterfly
    history a memory of the last ~20 ms") is **not supported** in a long-lived process. **S2-5 across its three legs**
    (all vs gen 7.7, which in a long-lived process sits at the 125k-200k its endgame roots left): mode 3 (150k) +6.6 ± 11.4;
    mode 1 (35k) +8.3 ± 11.8; restarted, mode 3 against gen 7.7's own 35k middlegames +16.0 ± 16.5. The implied mode 1 −
    mode 3 in the long-process regime is +1.7 ± 16 and the restart leg says the long interval leads the short by +16: the
    three disagree at ≈ 1.5σ, i.e. **the interval's value does not resolve at 10+0.1 within about ±10**. What does hold in
    every leg: neither deterministic mode is worse than today's history-dependent interval (+6.6, +8.3, +16.0). Standing:
    mode 1 parked (a FORM read: +2σ not met); mode 3 stays the hygiene candidate (deterministic, never negative, the UI-regime
    lean), its 150,000 a constant for the tuning pass near the end (owner 11-19: settle the form now). A direct mode 3 vs
    mode 1 match under restart=on would settle the form if the owner wants it settled before the bundle. Log `q291.log`.
15. **#292 primary leg DONE (11-23 07:47 → 10:56): S2-2 arm 3 (`QPREC_FIX=3`: an in-check horizon takes qsearch, and the
    endgame qsearch skip is fixed in null subtrees) vs gen 7.7 from endgame starts — +5.2 (95% −1.0 … +11.5), INSIDE the
    registered −4 … +12, centre +3.** s7pgo, gates equal (WAC 254 / 36,028,614 = +0.3%, registered +0.2 … +1% inside; game12
    7/12 2,404,833). `eg_critical.epd` (464 starts, order=random per seed), 10+0.1, 2,000 g (seeds 292501-292507): +341 −311
    =1348, 50.7%, pentanomial [2, 136, 703, 148, 11]; chunks 49.8 / 49.8 / 51.5 / 50.8 / 50.5 / 52.8 / last 200 49.5, all clean
    (chunks 1 and 2 have the same W/L/D by coincidence: 150 distinct starts each, 51 shared, ≈ the 48 a random draw
    gives). Depth 15.8 vs 15.9 (registered 0 … −0.05: **borderline, slightly larger**), time per move 0.212 vs 0.213, NPS
    +0.1%. Endgame z ≈ +1.6: the hygiene rule's self-play half is met on the venue where it fires. The UHO not-harmful leg
    (2,000 g, registered −3 … +8) started 10:57; the reading is the owner's. Log `q292.log`.
16. **Owner 11-23 ~11:10 on S2-5: mode 3 goes into the hygiene confirmation bundle** ("bundling it is probably the best to
    get a put together outcome from it"). The direct mode 3 vs mode 1 match under restart=on stays a **backup item** (run
    it if the bundle reads badly and S2-5 is the suspect, or if the tuning pass wants the form settled first).
17. **#292 DONE (UHO leg 11-23 10:57 → 16:40): S2-2 arm 3 not harmful from ordinary openings — +5.7 (95% −5.5 … +17.0),
    INSIDE the registered −3 … +8; z ≈ +0.99.** UHO, 10+0.1, 2,000 g (seeds 292601-292607): +637 −604 =759, 50.8%,
    pentanomial [77, 218, 381, 243, 81]; chunks 49.8 / 47.5 / 53.7 / 48.5 / 53.5 / 50.2 / last 200 53.5, all clean (0
    warnings, stalls, forfeits). Per move: depth 11.5 vs 11.5, nodes 340,746 vs 341,733 (−0.3%), mean time 0.225 vs 0.226 s,
    NPS +0.2%. **S2-2 arm 3 is hygiene-ELIGIBLE** (both self-play legs z > −1: endgame +1.6, UHO +1.0; neither reaches +2σ,
    so it ships only inside the confirmation bundle on the pooled outside z > −1). Eligible list now S2-3, S2-6, S2-5 mode
    3, S2-2 arm 3 (+ #293 / #294 if eligible). Arms 1 / 8 alone stay unread (no reason to split a not-harmful pair). Log
    `q292.log`.
18. **#293 DONE (11-23 17:04 → 11-24 04:38): the sweep-3 hygiene bundle (`HYG_FIX=31`: S2-8, S2-11, S2-16, S2-17, S2-32) vs
    gen 7.7 — −4.7 (95% −16.6 … +7.2), NEUTRAL; hygiene z −0.77 ⇒ ELIGIBLE (just). The registered centre MISSED LOW**
    (registered −2 … +8, centre +3). s7pgo, gates equal (WAC 257 / 35,665,589, game12 11/12 2,864,498). UHO 10+0.1, 2,001 g
    (seeds 2931-2938; two holds stopped timed work 20:50 → 02:37): +613 −641 =747, 49.3%,
    pentanomial [104, 225, 355, 226, 90]; chunks 49.7 / 51.3 / 51.3 / **45.2** / 44.4 (80, cut at 20:50) / 52.3 / 49.3 /
    43.9 (106); 0 warnings, stalls, forfeits. Per move: depth 11.4 vs 11.4, nodes 318,240 vs 317,053 (+0.4%, registered ±3%
    inside), time 0.225 vs 0.225 s. Outside legs played during the holds (INFORMATION ONLY): SF18 2 seeds pooled hy − ctl
    **+3.6 pp ± 5.1, z +1.39** (293111 71.8 vs 67.2, 293112 65.2 vs 62.6); SF1.1 no shared seed (293211 hy 50.6%, 293212 ctl
    41.4%). The two instruments lean opposite ways, both inside noise. **For the confirmation bundle:** by the rule it is
    eligible; it is the bundle's weakest member (self-play −4.7 while S2-2 arm 3 / S2-5 mode 3 read +5 … +8), so if the
    bundle reads badly, leave-one-out starts here (with a dilution control). The parts are not separable from this run.
    **Judge-harness incident:** SF1.1 crashed at the start of game 5 of leg 293211 ctl on BOTH attempts (146 s, 134 s; two
    WSL crash dumps `wsl-crash-*_stockfish-1.1-11.dmp` in `%TEMP%\wsl-crashes`), straight after game 4, a fifty-move-rule
    draw; the hy arm's game 5 (same opening) ran fine, so the trigger is in SF1.1's process state, not the opening. Other
    legs hold 7-22 fifty-move draws each with no crash, so the fifty-move draw alone is not the trigger. Leg given up (the
    queue's rule). Re-test trigger: a second SF1.1 crash anywhere ⇒ reproduce it (replay game 4 then game 5 against SF1.1
    under fastchess) before the end-of-phase timed SF1.1 session. Log `q293.log`, leg log
    `/e/chess_data/fastchess/s11_q293_s293211_ctl.log`.
19. **#294 DONE (11-24 04:38 → 14:45): S2-4 + S2-10, the pre-search trio (`PS_SCOUT_FIX=1,PS_TT_PROBE_FIX=1,PS_TT_FLAG_FIX=1`)
    vs gen 7.7 — self-play +7.5 (95% −4.0 … +19.0), NEUTRAL, z +1.28; outside judges pooled −0.90 pp ± 3.14, z −0.56 ⇒
    HYGIENE-ELIGIBLE on BOTH halves. The registered self-play range MISSED HIGH** (registered −8 … +6, centre −1; S2-4 alone
    read −5.0 in #284). s7pgo, gates equal (WAC 253 / 35,467,310, game12 9/12 2,235,693). UHO 10+0.1, 2,000 g (seeds
    2941-2947): +650 −607 =743, 51.1%, pentanomial [78, 228, 355, 251, 88]; chunks 51.0 / 51.5 / 49.0 / 52.0 / 52.3 / 51.5 /
    last 200 49.8, all clean. Per move: depth 11.7 vs 11.7 (registered 0 … +0.1 inside), nodes 366,942 vs 368,263 (−0.4%;
    registered −1 … −4%, a smaller saving than predicted), time 0.225 vs 0.226 s. Outside, at equal nodes, run because z > −1
    (S2-4's open question): SF18 3 seeds 64.9 vs 63.7% **+1.13 pp ± 4.24, z +0.52** (294111 +3.8, 294112 −3.0, 294113 +2.6);
    SF1.1 3 seeds 42.6 vs 45.5% **−2.93 pp ± 4.40, z −1.31** (294211 −8.0, 294212 +3.6, 294213 −4.4). **S2-4's #284 outside
    read (z −2.64 on one seed each) does not recur in the trio form**: pooled −0.56, inside the registered "> −1". SF1.1 leans
    against it on 2 of 3 seeds (the #284 shape, weaker); one SF1.1 lean is not a verdict (the confirmation bundle re-reads it
    pooled). ⇒ the trio joins the confirmation bundle (owner's yes at the bundle). **Third SF1.1 crash** (dump
    `wsl-crash-1795545891-*`, 11-24 13:44): leg 294213 ps stopped at 120 games, the replay completed 250 without a crash ⇒ not
    deterministic under -concurrency 3. The re-test trigger of item 18 has FIRED (crashes 11-21 16:26, 11-23 23:31 + 23:33,
    11-24 13:44). Log `q294.log`.
    **The four SF1.1 crashes are one bug in SF1.1** (gdb on the four core dumps, 11-24; the binary is not stripped): SIGSEGV
    in `Position::see(Square, Square)` called from `MovePicker::score_evasions` (3) or `score_captures` (1), at the
    least-valuable-attacker loop `for (pt = PAWN; !(attackers & pieces_of_color_and_type(c, pt)); pt++)` (SF1.1
    `position.cpp:1650`, whose own comment says it "looks potentially infinite, but it isn't"; its `assert(pt < KING)` is
    compiled out). The index register read 34,950: the loop ran far past KING, so `attackers` held a bit of colour `c` that
    no piece type of `c` covers, i.e. SF1.1's board was already inconsistent or `c` invalid. That matches the #293 crash
    depending on the process's earlier games rather than on the opening. Root cause inside SF1.1 not established. Rate
    about 1 per 2,000 SF1.1 games; replayed legs cost time only. A deterministic one costs a seed pair (once in 4). Options
    for the owner (the judge is theirs): leave it; or a guarded copy of SF1.1 (the loop stops at KING) that changes no game
    in which the loop ends normally.
20. **#295 LAUNCHED 11-24 16:52 (gates 16:52-16:56, long leg from 16:56): S2-33(b), the TM iteration cap.** Script header
    = the registration (LONG leg cap `TM_ITER_CAP=300,TM_ITER_FLOOR=100` vs the count-only form `TM_ITER_CAP=-300` = today's
    moves, 60+0.6, both sides counted, 300 g; SHORT leg cap vs gen 7.7, 10+0.1, 2,000 g; liveness = fires or would-fires >
    0; registered: fires 1-5 per 1,000 moves, < 20% of would-fires change the move, short −3 … +3; not hygiene (two
    constants) ⇒ the reads go to the owner with a proposed rule). Gates: bench identical in both TM forms (no soft limit in
    bench). Two aborted launches first (logs `q295_abort1.log`, `q295_abort2.log`): fastchess `-log engine=true` with a
    wrapped engine fails the uciok handshake; dropped (memory `fastchess-log-engine-breaks-wrapped-engines`).
21. **#295 LONG leg DONE (11-24 16:56 → 22:08, 300 g, 0 warnings / stalls / forfeits / unfinished): every registered
    behaviour read held.** Cap vs the count-only form (= today's moves), 60+0.6 UHO, seeds 29501-29503:
    - Score (information only): +93 −69 =138, **+27.9 (95% +0.8 … +55.2)**, z +2.02, pentanomial [8, 27, 57, 49, 9];
      chunks 53.0 / 57.0 / 52.0%. A larger gain than a TM change is expected to carry on 300 g; the short leg decides.
    - Fires: cap side 98 on 20,310 moves (**4.83 / 1,000**, registered 1-5); count side would-fire 96 on 20,322
      (4.72 / 1,000), **12 of 96 (12%) changed the move** (registered < 20%), 1.27 s past the cap per would-fire.
    - Time per searched move: mean 1.359 vs 1.373 s (**−1.0%**, registered 0 … −3%), p95 3.387 vs 3.502 (−3.3%), max
      11.63 vs 12.35 (registered: below the count side's). Depth 14.5 both, NPS equal.
    - Hard cuts 179 (cap side, includes its 98 fires) vs 117: 81 non-cap cuts against 117, so the cap pre-empts some
      hard-limit cuts.
    The owner asked for the 20:50 block to run (q295.go set 18:59); gaming.pause from 22:58 held the short leg after its
    first chunk (s29601: 300 g, 86-94-120, 48.67%).
22. **The s8 test build (11-25 00:14-00:39 under a hold, `selfplay/_build_s8.sh`, log
    `/mnt/e/chess_data/build_s8.log`): `chess_engine_uci_s8pgo` + the counter build `chess_engine_uci_cnt8`.** New knobs, both
    default 0 (search_engine.h beside HYG_FIX): **`TT_REPL_FIX`** (S2-29; bits 1 an EXACT result replaces a deeper same-position
    entry, 2 a result fewer than `TT_REPL_SLACK` 4 plies shallower does, 4 an entry from an earlier search is replaced; a
    `gen` byte in TTEntry's padding, `static_assert` 32 bytes) and **`PV_FIX`** (bit 1 S2-7: `pvChildReset` empties the
    child's PV row before every child search: root, `sv2::score_move` entry, pre-search; bit 2 S2-18: the minimizer writes its
    row on a move above alpha in its own frame, at the ply-1 node and in sv2 negamax). Counters (FIXCNT build only):
    TTSCNT, PVCNT. **Every gate passed:** default 254 / 35,922,538 == g77pgo, game12 7/12 2,412,001 == g77pgo, v1 250 /
    35,310,775, the five s7 bundle knobs reproduce exactly, cnt8 default identical. Bench time (loaded box, one sample): s8
    39.7 s, g77 37.8, s7 40.2 (s7 read −0.65% vs g77 on an idle box, so this order is load; not a gate).

    | knob | WAC d10 | Δ nodes | game12 | registered | read |
    |---|---|---|---|---|---|
    | TT_REPL_FIX=1 | 253 / 35,794,151 | −0.36% | 7/12 2,412,566 | −2 … +2% | inside |
    | TT_REPL_FIX=2 | 255 / 35,811,570 | −0.31% | 9/12 2,459,565 | −4 … +4% | inside |
    | TT_REPL_FIX=3 | 255 / 35,772,598 | −0.42% | 9/12 2,459,565 | −4 … +4% | inside |
    | TT_REPL_FIX=4 | identical | 0 | identical | equal by design (bench) | as designed |
    | TT_REPL_FIX=7 | = 3 | −0.42% | = 3 | −4 … +4% | inside |
    | PV_FIX=1 | **248** / 36,044,794 | +0.34% | 8/12 2,580,879 | live, −3 … +3% | inside (WAC −6) |
    | PV_FIX=2 | 257 / 35,314,069 | −1.69% | 9/12 2,490,919 | may equal; ±2% | live, inside |
    | PV_FIX=3 | = PV_FIX=1 exactly | +0.34% | = 1 | −3 … +3% | inside |

    Counts, WAC d10 bench (TT cleared per position), cnt8 default:
    - **S2-29:** 8,681,109 stores, 4,314,864 for the position the slot holds; today's rule keeps a deeper entry on
      **228,268 = 5.3%** of those (registered 5-30%: inside, low). Of the kept: within 4 plies **92.0%** (registered > 50%),
      new result EXACT 2.9% (< 15%), a different bound kind **8.8%** (registered 20-60%: **miss, below**), from an earlier
      search 0 (by design).
    - **S2-7:** 1,838,808 PV copies, **977,904 = 53.2% take a stale row** (registered 1-20%: **miss, far above**), 3.2 moves
      per stale copy; **31.0% of completed iterations** end with a stale tail in pv_table[0] (registered 10-50%: inside), 7.0%
      of root-PV moves (13,578 → 12,624 clean). **PV_FIX=1: stale 0, iterations with a stale tail 0** (bench and replay): the
      self-check holds, and its root PVs are 12,606 moves, the clean count to within 0.1%.
    - **S2-18:** the minimizer's fail-low writes 834,123 (> 0, registered: fires) and cut no-writes 1,340,012; but **PV_FIX=3 ==
      PV_FIX=1 to the node**: once the rows are reset, the side rule never changes pv_table[0] in bench (copies 1.85 M →
      2.34 M, root PV identical). S2-18 alone (PV_FIX=2) moves the bench only through the stale rows it stops writing.
    - The script's REPLAY (one process playing both sides at d9) is VOID for the age count: the UCI layer clears every cache
      when the side to move changes between two searches (`uci_main.cpp` cmd_go, `g_last_side`), so its TT never held an
      earlier search's entry (kept_old 0 is the harness). Re-counted in game conditions by `selfplay/_side_s8_age.sh`
      (cnt8 vs cnt8 through fastchess at depth 9: each process plays one side).
    - **Game conditions (`_side_s8_age.sh`, 00:41-00:45, 8 games per setting at depth 9, log `build_s8/age.log`):** default:
      same-position stores 5,996,614, kept **7.63%**; of the kept: within 4 plies **93.4%**, EXACT 4.4%, **from an earlier
      search 40.9%** (registered 10-50%: inside), a different bound kind 11.3%. PV copies 4,144,982, stale **54.3%**;
      iterations with a stale root tail 29.7%; root-PV moves 11.4% stale. PV_FIX=1: stale 0 and 0 iterations (the self-check
      holds in games). TT_REPL_FIX=7: today's rule would still have kept 5.27% of same-position stores.
    - **Forms chosen (the counts' job):** S2-29 runs as **`TT_REPL_FIX=7`**, SF18's whole rule. The slack covers 93% of the
      refusals, age 41% (overlapping), EXACT 4%; no bit is empty, and a split would be a constant / form sweep the 11-19 rule
      leaves for the tuning pass. A FORM item: the +2σ rule. S2-7 + S2-18 run as **`PV_FIX=3`** (hygiene: one right form, no
      constant), although 3 == 1 in bench: the side rule completes the invariant and costs nothing once the rows are reset.
23. **#295 DONE (11-24 16:52 → 11-25 06:14, 13.35 h of which 2.43 h held): S2-33(b), the TM iteration cap
    (`TM_ITER_CAP=300,TM_ITER_FLOOR=100`), MEETS ITS PROPOSAL RULE on all three conditions.** SHORT leg, cap (s7pgo, counted)
    vs gen 7.7 (g77pgo, uncounted), UHO 10+0.1, 2,000 g (seeds 29601, 29603-29608; s29602 was cut by a pause
    and replayed): +605 −630 =765, 49.4%, **−4.3 (95% −15.6 … +6.9), NEUTRAL, z −0.76** (not harmful if > −1), pentanomial
    [90, 222, 378, 243, 67]; chunks 48.7 / 49.0 / 50.0 / 48.5 / 49.2 / 50.7 / last 200 49.8, all clean (0 warnings, stalls,
    forfeits, unfinished). The point estimate sits just below the registered −3 … +3 (centre 0); the interval holds it.
    - Fires: cap 270 on 132,391 moves (**2.04 / 1,000**, registered 1-5: inside). Time per searched move 0.227 vs 0.227 s
      (registered unchanged: inside), median 0.182 vs 0.183, p95 0.569 vs 0.567, max 1.918 vs 1.809.
    - ⚠️ **The counted side ran slower: NPS 1,583,358 vs 1,627,893 (−2.7%), nodes per move 359,091 vs 369,469, depth 11.6 vs
      11.7.** The same s7pgo binary uncounted matched g77pgo in #294 (NPS 1,630,407 vs 1,629,463), and in the long leg, where
      both sides were counted, NPS was equal. So the cost is the counting harness on one side only: `option.Debug=true`
      routes every engine diagnostic print to stderr (`uci_main.cpp` set_debug), which the uncounted side skips (the
      mechanism is read, not ablated). By the ~70 Elo per time doubling rule that is a handicap of about −2 … −3 Elo inside
      the −4.3. The verdict does not need the correction; the lesson for later legs: **count both sides or neither when
      the read is a not-harmful Elo.**
    - The three conditions (registered 11-24): short z −0.76 > −1 ✅ · long z +2.02 > −1 ✅ · would-fires that changed the
      move 12 of 96 = 12% < 20% ✅. **Proposal to the owner:** the cap becomes a default (two constants, so the owner's yes,
      not the hygiene rule). It is a clock-only change, separate from the search items. Recommended: it goes into the gen 7.8
      build with the confirmation bundle, with `TM_ITER_CAP=300,TM_ITER_FLOOR=100` on BOTH arms of that bundle's confirmation
      games so the bundle's read is not confounded by it. The constants wait for the tuning pass (11-19 rule).
    Log `q295.log`.
24. **#296 STARTED 11-25 06:14:35** (S2-29 `TT_REPL_FIX=7` on s8pgo vs gen 7.7; the script header holds the registration).
    Every gate equal (default 254 / 35,922,538 == g77pgo; TT_REPL_FIX=7 255 / 35,772,598 and game12 9/12 2,459,565 == the s8
    build; v1 250 / 35,310,778; preflight 0 warnings). Self-play from 06:17 (seed 2961); the next timed hold is the 20:50
    evening block, cutoff Thu 10:40. Both sides run s8pgo uncounted (no item-23 asymmetry).
25. **#297 QUEUED 11-25 06:20 behind #296: S2-7 + S2-18, `PV_FIX=3` on s8pgo vs gen 7.7, HYGIENE** (`selfplay/_queue_297.sh`,
    from #296's script; the header holds the registration). Gates: PV_FIX=3 == the s8 build's 248 / 36,044,794 and game12 8/12
    2,580,879. Self-play seeds 2971+, 2,000 g; the outside judges (SF18 297111-3, SF1.1 297211-3) run when self-play z > −1.
    **Registered:** self-play −6 … +6, centre 0 (the fix reaches play only through move ordering: the root PV feeds
    moveFrequency, and the stale tail is another subtree's line, which can still order well, so either sign); nodes per move
    −1 … +2%, depth −0.1 … +0.05 ply, time unchanged; outside pooled z > −1 ⇒ joins the confirmation bundle. z ≤ −1 ⇒ parked
    with a re-test trigger (the bundle shipped, or a change to how moveFrequency is fed from the PV).
26. **#296 DONE (11-25 06:14 → 11:54, 5.66 h): S2-29, TT replacement (`TT_REPL_FIX=7`, SF18's rule) vs gen 7.7 — +7.5 (95%
    −4.1 … +19.1), NEUTRAL, z +1.27 ⇒ PARKED (a FORM item: +2σ not met).** s8pgo, gates equal (item 24). UHO 10+0.1, 2,000 g
    (seeds 2961-2967, uninterrupted): +643 −600 =757, 51.1%, pentanomial [78, 229, 361, 236, 96]; chunks 46.8 / 52.2 / 50.7 /
    50.3 / 54.2 / 51.2 / last 200 52.8, all clean (0 warnings, stalls, forfeits, unfinished). Registered −3 … +12, centre +3:
    **inside, above the centre**. Per move: nodes 366,640 vs 367,812 (−0.3%, registered −2 … +2% inside), depth 11.7 = 11.7
    (registered 0 … +0.1 inside), time 0.227 = 0.227 (inside), NPS −0.3%. Outside judges not run (the queue's rule: only after
    a PASS; ≈ 5.1 h saved). **Re-test triggers (registered):** the hygiene bundle shipped (re-run on the new base), or a TT
    size / TT_WAYS change. It leans the right way at about 1.3σ; the S2-29 split (age bit alone, slack alone) stays a
    constant / form question for the tuning pass. Log `q296.log`. #297 started 11:54.
27. **Owner 11-25 ~12:30, the two calls.** (1) The TM cap: "things look clean here, but if you are looking to go with the
    hygiene bundle i don't mind" ⇒ **`TM_ITER_CAP=300,TM_ITER_FLOOR=100` goes into the gen 7.8 build with the confirmation
    bundle**, set on BOTH arms of the bundle's games so the bundle read is not confounded. (2) SF1.1's crashes: the owner asked
    for a catch-and-restart that still counts crashes, instead of the guarded copy. Found while answering: **a crash kills
    fastchess itself, not only SF1.1** (#293's leg log ends at "Started game 5 of 250" with no result and no summary;
    most likely SIGPIPE when fastchess writes to the dead engine), so `-recover` never runs and the whole leg is lost. SF1.1
    validates hash moves (`move_is_legal`) and clears its TT at `ucinewgame`, so a plain TT collision is not the cause; the
    root cause stays unknown and is not chased. ⇒ a UCI proxy around the unchanged SF1.1 binary (`selfplay/sf11_guard.py`):
    on a crash it restarts SF1.1, replays the options and the position, re-sends the pending `go`, and logs the crash.
    Its check, `selfplay/_side_sf11_guard_check.sh` (unit kills; raw vs guarded transparency; fault injection, raw vs
    guarded), waits for #297's self-play read. A queue uses the guard only once `/mnt/e/chess_data/sf11_guard/APPROVED`
    exists, written after the check is read.
28. **#298 QUEUED 11-25 15:31 behind #297 and the guard check: the HYGIENE CONFIRMATION BUNDLE vs gen 7.7, s8pgo, with
    `TM_ITER_CAP=300,TM_ITER_FLOOR=100` on BOTH arms** (owner 11-25: "yeah sounds good"). The script header
    (`selfplay/_queue_298.sh`) holds the registration. Members: S2-3 `SV2_FUT_BOUND=1`, S2-6 `ROOT_M0_CUT=1`, S2-5
    `DECAY_FIX=3`, S2-2 `QPREC_FIX=3`, the sweep-3 set `HYG_FIX=31`, the pre-search trio
    (`PS_SCOUT_FIX=1,PS_TT_PROBE_FIX=1,PS_TT_FLAG_FIX=1`), and S2-7 + S2-18 `PV_FIX=3` only if #297 clears both halves
    (decided from `q297.log` at start, printed).
    - Gates: each member alone must equal its own queue's recorded WAC value and differ from default. The TM cap alone
      must equal default. The bundle must differ from default, and the bundle + TM cap must equal the bundle (its WAC and
      game12 values are recorded at start).
    - Registered:
      - self-play −4 … +14, centre +6 (the members' own point reads sum to ≈ +18, discounted for selection and for
        antagonism on shared pruning and root paths);
      - nodes per move −2 … +2%, depth −0.1 … +0.1, time unchanged;
      - outside pooled z > −1, centre +0.5 pp.
    - Both halves ⇒ the owner's yes ⇒ the gen 7.8 build (the bundle + the TM cap as defaults). Otherwise nothing ships, and
      leave-one-out with a dilution control starts at `HYG_FIX=31`.
    - Self-play seeds 2981+, judges 298111-3 (SF18) and 298211-3 (SF1.1). Log `q298.log`.
    - **STARTED 11-26 02:48. `PV_FIX=3` joined (#297 z +1.24, outside pooled z −0.37). Every gate equal.**
      - Each member's WAC equals its record.
      - The bundle: WAC 249 / 36,084,605 (+0.45% nodes vs default, −5 solved) and game12 9/12, 2,358,041 (−2.2% nodes,
        +2 solved). The bundle + TM cap == the bundle.
      - Preflight clean. SF1.1 legs run guarded (APPROVED; each leg re-checks).
      - Self-play from 02:54. The evening block is Thu 20:50 to Fri 00:15; the cutoff is Fri 10:40.
    - **Self-play DONE 08:33: the bundle vs gen 7.7 (both arms with the TM cap) +0.9 (95% −10.9 … +12.7), NEUTRAL,
      HYGIENE z +0.15 ⇒ half 1 CONFIRMED.** The outside judges run.
      - UHO 10+0.1, 2,000 g (seeds 2981-2987): +613 −608 =779, 50.1%, pentanomial [93, 221, 369, 222, 95].
      - Chunks: 47.5 / 51.8 / 50.8 / 50.7 / 52.3 / 48.0 / 49.5 (200 g). All clean: 0 warnings, stalls, forfeits or
        unfinished games.
      - Inside the registered −4 … +14, but 5 below its centre (+6). The members' own point reads (+1.4 / +1.7 / +6.6 /
        +5.7 / −4.7 / +7.5 / +7.5 ≈ +26) do not add: each was within noise of 0 alone, and together they read 0. So this
        is a correctness ship that is not harmful, not an Elo ship.
      - Per move: depth 11.8 vs 11.7 (+0.1, the edge of the registered ±0.1); nodes 379,801 vs 378,323 (+0.4%, inside
        ±2%); time 0.225 vs 0.226 s; NPS 1,685,732 vs 1,676,375 (+0.6%).
    - **#298 DONE 13:07: ✅ CONFIRMED on BOTH halves ⇒ the owner's yes ⇒ the gen 7.8 build** (the bundle + the TM cap as
      defaults).
      - Outside pooled, 6 seed pairs: 55.7 vs 54.1%, **+1.60 pp ± 3.15, z +1.00** (registered "> −1", centre +0.5 pp:
        inside).
      - SF18, 3 seeds: 64.1 vs 64.7%, −0.67 pp ± 4.21, z −0.31 (298111 +1.6, 298112 +0.6, 298113 −4.2).
      - SF1.1, 3 seeds: 47.4 vs 43.5%, +3.87 pp ± 4.47, z +1.69 (298211 +10.6, 298212 −0.6, 298213 +1.6).
      - Time: 10.3 h wall (self-play 5.6 h, judges 4.6 h).
    - **The guard on real crashes.** It caught two real SIGSEGVs (dumps `wsl-crash-1795711864-*` 11:51:05 and
      `-1795715951-*` 12:59:11), restarted SF1.1 both times, and gave up 0 times.
      - The second (leg 298213 ctl) finished all 250 games 8 min later. That's the first leg saved from a real crash.
      - After the first (leg 298213 bu), the leg played ~17 more games and then stalled at 238 / 250 with every slot
        idle. The watchdog interrupted it at 12:15 (its first fire in any queue since #280), and the replay finished
        250 / 250 with no crash.
      - **Cause of the stall unknown:** the replay overwrote the first attempt's fastchess log and PGN.
      - Candidates: a second crash whose WSL dump never completed, so the guard waits in `child.wait()` and logs nothing
        (no third dump exists); a pipe deadlock between the proxy and fastchess; or something unrelated (the 11-21 raw
        segfault also hung a leg).
      - Follow-up, registered before running: inject SIGSEGV (not SIGKILL, which skips WSL's dump path) into SF1.1 under
        fastchess at concurrency 3, raw vs guarded. Also, a queue's leg replay must keep the failed attempt's log and PGN
        (rename to `.try1`).
    - **SHIPPED as GEN 7.8, 11-26 13:23** (owner: "if its looking clean then sure. We can always keep an eye on it as well
      of course"). Queue #299: every gate equal, `g78pgo` installed, bench 249 / 36,084,605 / 3.795, backup `g77pgo`.
      OPTIMIZATION_LOG 11-26 13:23. All eleven knobs at 0 restore gen 7.7. Every later queue is judged against gen 7.8.
29. **C7's head count, re-run 11-25 ~18:00: `LMR_SHAPE 1` at `LMR_PRODUCT_DIV 64` is saturated — CONFIRMED.** The 11-20
    count (`_side_1120_fixed.sh` C) was UNREADABLE, not done. It set the knob but not `Debug`, and the UCI binary sends the
    engine's stderr nowhere unless `setoption name Debug value true` (`set_debug` in `uci_main.cpp`), so `C_lmr.err` was
    empty and nobody noticed.
    - The re-run: g77pgo, game12 d10, `Debug true`, `ENABLE_LMR_COUNTERS=1`, nice 10, one process during a hold
      hold (12 s). Bench 7/12 with 2,412,001 nodes == default, so the counters change nothing. Log
      `/mnt/e/chess_data/side_1120/C_lmr_debug.err`; the counters are cumulative, so the last line is the total over the 12
      positions.
    - Child remaining depth at entry, over all 229,398 moves with `do_lmr`: 0: 17,788 · 1: 187,409 (81.7%) · 2: 10,878 ·
      3: 5,900 · 4: 4,361 · 5+: 3,062. ≤ 1 = 89.4%.
    - Of the 163,165 moves actually reduced (66,233 got r = 0), at least 85.2% start at remaining depth ≤ 1. That bound puts
      every unreduced move in buckets 0-1. Registered 11-20: mode at bucket 1 and ≥ 50% at ≤ 1 ⇒ confirmed.
    - Plies removed grow with the node's depth (r_hist 0 … 7+: 66,233 / 26,857 / 38,734 / 52,563 / 29,106 / 11,699 / 3,764
      / 442). The table reads "reduce to remaining depth 1" at every depth; the rem − 2 clamp does the work.
    - The near-miss rule (VERIFY) re-searches 81.5% of reduced scouts at depth − 2: opp 47,597 / 61,822 = 77.0%, root
      85,423 / 101,343 = 84.3%.
    - The nodes under those re-searches: 948,853 = 39.3% of the bench.
    - PVS full re-searches: 787 / 787. The equality is chance; the per-position counts differ.
    - Reduced fail-highs kept without a re-search: 0 / 0, as gen 7.5's `FIX_RESEARCH` intends.
    - Near-miss re-searches of unreduced moves: 7,811 / 7,616.
    - So a reduced move today is a probe at remaining depth 1, then, for about 4 in 5, a second search 2 plies short. Two
      exceptions:
      - At remaining depth 3 the reduction is 1 ply and the near-miss rule never fires: `SV2_VERIFY_DEEPER` 1 skips a
        re-search shallower than the probe.
      - At remaining depth 4 the near-miss re-search runs at the probe's own depth: an exact repeat in a null window.
        Uncounted; `SV2_VERIFY_DEEPER=2` is the existing form that skips it.
    - Side reading, null move (same run): 96% of null children enter at remaining depth 0 (143,656 / 5,599 / 850), so at
      this depth the null test is a qsearch. Cut rate: 47% in null windows, 57% in PV nodes. Not a defect by itself (SF's R
      also sends shallow nulls to qsearch); recorded for S5.
    - **C7 design consequence (nothing run; predictions get registered with the queue).** C7's first question is a FORM
      question, ahead of the margin grid:
      - A 2×2: the reduction table (today's saturated product vs a graded one, `LMR_PRODUCT_DIV` large enough that the
        clamp rarely binds; SF11's /1024 is the natural first value) × the near-miss rule (`VERIFY_MARGIN` 16000 vs 0).
      - The honest baseline from §6b (cap the reduction at 2 plies, no VERIFY: the same search without the probes) needs a
        new knob. No cap knob exists, and `LMR_REM_FLOOR_PCT` is a fraction, not a cap.
      - Order: fixed depth first (WAC and game12 nodes, this histogram per arm, the quiet-threat set), then games.
      - The constants come after the form is settled (memory `settle-forms-now-tune-constants-near-the-end`):
        `VERIFY_MARGIN`, `VERIFY_RESEARCH_REDUCTION`, LMP, the futility margins, and the `RFP_MARGIN` grid.
    - Instrument lesson: a count run through the UCI binary needs `Debug true`, and a count script must check that its
      counter line exists. An empty .err is a silent null.
    - **C7 forms at fixed depth, gen 7.8, 11-26 13:50-13:53** (`selfplay/_side_c7_forms_fixed.sh`, log
      `/mnt/e/chess_data/c7_forms/fixed.log`, histograms per arm in `<arm>.err`; existing knobs, no build). WAC nodes are vs
      A's 36,084,605; game12 is d10 with the counters on.

      | arm | knobs | WAC | WAC nodes | game12 | near-miss re-searches / reduced scouts | nodes under them |
      |---|---|---|---|---|---|---|
      | A | today (DIV 64, VERIFY 16000) | 249 | 36.08M | 9/12 2.36M | 82.0% | 40.6% |
      | A0 | `VERIFY_MARGIN=0` | 243 | −40.3% | 7/12 −30.8% | 0 | 0 |
      | C2 | `LMR_PRODUCT_DIV=512` | 249 | −0.7% | 9/12 −7.8% | 77.8% | 34.0% |
      | D2 | DIV 512, VERIFY 0 | 244 | −34.8% | 7/12 −13.0% | 0 | 0 |
      | C1 | `LMR_PRODUCT_DIV=1024` | **257** | +12.1% | 8/12 +26.5% | 56.2% | 17.3% |
      | **D1** | DIV 1024, VERIFY 0 | **249** | **−16.1%** | **9/12 +5.0%** | 0 | 0 |

      - At DIV 1024 the table is graded. Plies removed over reduced scouts, 1 / 2 / 3+: 41% / 43% / 16%, against DIV 64's
        16% / 24% / 60%. Child remaining depth ≤ 1: 34% of do_lmr moves, against 87% at DIV 64.
      - DIV 512 is still mostly saturated (r = 3 is its mode).
      - Against the registration:
        - A0 −40.3% inside (−25 … −45), its WAC −6 inside.
        - C1 nodes +12.1% MISSED LOW (+15 … +60); its r ≥ 3 share 16% inside (< 30%); its near-miss share 56% MISSED HIGH
          (< 30%). With r = 2 the near-miss re-search runs at the probe's own depth (allowed by `SV2_VERIFY_DEEPER` 1), so
          nearly every r ≥ 2 fail-low is repeated.
        - D1 −25.1% vs C1 MISSED (−5 … −20).
        - C2 "between" MISSED: −0.7%, below both DIV 64 and DIV 1024. D2 is between.
      - Reading (fixed depth only; games decide, memory `node-savings-below-35-percent-are-elo-neutral-dont-scale-from-a-bundle`):
        - D1, the standard form (SF11's divisor, no near-miss rule), keeps today's WAC at −16% nodes.
        - C1 solves +8 WAC at +12%.
        - A0 is today's probes accepted without the second look: −40% nodes, −6 WAC.
        - The fourth cell, B (cap at 2, no VERIFY), needs the `LMR_RED_CAP` knob.
30. **#297 self-play DONE (11-25 11:54 → 11-26 01:04; two holds): S2-7 + S2-18
    (`PV_FIX=3`, s8pgo) vs gen 7.7 — +7.5 (95% −4.3 … +19.2), NEUTRAL, HYGIENE z +1.24 ⇒ eligible, outside judges run.**
    - UHO 10+0.1, 2,000 g (seeds 2971-2978): +624 −581 =795, 51.1%, pentanomial [80, 240, 330, 257, 93].
    - Chunks: 51.7 / 49.7 / 49.2 / 52.7 / 55.4 (240 g, cut by the pause) / 47.8 / 53.8 (40 g, cut) / 51.5 (200 g). All clean:
      0 warnings, stalls, forfeits or unfinished games.
    - The registered −6 … +6 (centre 0) MISSED HIGH, by 1.5. That's the same shape as #294's miss.
    - Per move: depth 11.6 vs 11.6; nodes 330,375 vs 328,399 (+0.6%); time 0.224 vs 0.224 s; NPS 1,478,075 vs 1,468,314.
      The fix costs nothing measurable.
    - **Fifth and sixth SF1.1 crashes, and this time DETERMINISTIC.** Leg 297212 ctl died after game 40 on both attempts
      (00:08, 00:27), with identical results (12 / 17 / 11) and two dumps (`wsl-crash-1795669691-*`, `-1795670850-*`). The
      queue gave the leg up, so SF1.1 seed 2 has no control and the pooled outside read uses SF18 seeds 1-3 + SF1.1 seeds 1
      and 3.
    - Why it repeats: both attempts ran at `-concurrency 1` (the light hold). At fixed nodes, one process then replays the
      same game sequence, so SF1.1's state reaches the trigger again. #293's crash, which repeated, was also a light-hold
      leg; #294's replay at concurrency 3 did not repeat.
    - ⇒ Without the guard, a light-hold leg's retry is futile; a retry at concurrency 3 usually completes. The guard
      restarts SF1.1 as a fresh process, so it should clear exactly this case. That's a reason to approve it if its
      check passes.
    - Judge legs read so far (information until pooled):
      - SF18 297111: pv 64.0 / ctl 62.2.
      - SF18 297112: pv 60.8 / ctl 66.0.
      - SF1.1 297211: pv 48.4 / ctl 43.0.
    - **#297 DONE 11-26 02:47 ⇒ hygiene-eligible on BOTH halves, so `PV_FIX=3` joins #298** (printed by #298 at 02:48).
      - Outside pooled, 5 seed pairs: 55.7 vs 56.4%, **−0.64 pp ± 3.43, z −0.37** (registered "> −1": inside).
      - SF18, 3 seeds: 61.7 vs 64.3%, −2.53 pp ± 4.28, z −1.16 (297111 +1.8, 297112 −5.2, 297113 −4.2).
      - SF1.1, 2 seeds: 46.7 vs 44.5%, +2.20 pp ± 5.45, z +0.79 (297211 +5.4, 297213 −1.0). 297212 pv 44.6% is unpaired.
      - The two judges lean opposite ways, both inside noise, the #293 shape. SF18 alone leans against the fix (2 of 3
        seeds). If the bundle reads badly outside, PV_FIX is the second leave-one-out candidate after `HYG_FIX=31`.
      - Time: 14.9 h wall; 7.4 h of it held, all used for judge legs; judges outside held time 1.7 h (≈ 3.4 h saved over
        the old form).
31. **The SF1.1 guard check DONE (11-26 01:05 → 01:28) ⇒ APPROVED 01:29** (`/mnt/e/chess_data/sf11_guard/APPROVED`;
    deleting it sends SF1.1 legs back to the raw binary). Log `/mnt/e/chess_data/sf11_guard/check.log`, legs and crash
    logs alongside. Ran beside #297's node-limited judge legs, no timed game.
    - F1, one SIGKILL mid-search: a real bestmove (g1f3), 1 CRASH, 0 GAVE UP. As registered.
    - F2, three kills on one go: bestmove 0000, 3 CRASH, 1 GAVE UP. As registered.
    - Determinism, raw A vs raw C (20 g each, same seed): SAME.
    - Transparency, raw A vs guarded B: SAME moves, no crash log written.
    - D, raw, SF1.1 killed in game 2: **the registration MISSED.** Registered: fastchess itself ends early, as in #293.
      Observed: fastchess survived and finished 4 / 4, but scored game 2 as a forfeit ("White disconnects", termination
      abandoned, a loss for SF1.1).
    - E, guarded, the same kill: 4 / 4 finished. Game 2 ended as a real game (adjudication), and the crash log holds 1
      CRASH line with the pending `go` and position.
    - So an injected SIGKILL does not reproduce the real failure. All six real crashes were SIGSEGV with a WSL dump, and
      each one ended its leg early: #293 with no summary, #294 at 120 g, #297 at 40 g twice. A raw SIGKILL costs one
      forfeited game.
    - What the check shows: the guard is transparent; under a kill it turns a forfeit into a real game; and it logs every
      crash. Whether it saves a leg from a real SIGSEGV is shown only by the first real crash under the guard. #298's leg
      lines print "guarded: N crashes caught, M gave up", and the guard sees any child exit, whatever the signal.
    - **The real-crash check, 11-26 13:40-13:47 (`selfplay/_side_sf11_segv_check.sh`, log
      `/mnt/e/chess_data/sf11_guard/segv_check.log`, legs in `segv/`):** SIGSEGV (the core-dump path WSL captures) at games 10
      and 30 of a 60-game leg, g78pgo 250k vs SF1.1 320k, `-concurrency 3`. Both registered predictions held.
      - R, raw: **fastchess exit 141 (SIGPIPE) 60 s in**, 7 / 60 games in the PGN, no summary. This reproduces the real
        failure mode, and the "most likely SIGPIPE" of item 27 is now measured. An injected SIGKILL does not trigger it
        (fastchess survived and scored a forfeit).
      - G, guarded: **60 / 60 games, 2 CRASH, 0 GAVE UP, no stall** (380 s). 3 new WSL dumps (1 raw + 2 guarded).
      - ⇒ **The guard stays APPROVED.** It is what keeps an SF1.1 leg alive through a real crash.
    - The #298 stall (12:00, 9 min after a caught crash) was not reproduced. It stays unexplained, and the queues' 15-min
      watchdog + one replay bounds its cost. Instrument fix for the next queue template: a replayed leg keeps the failed
      attempt's log and PGN (`.try1`), and the watchdog saves a process snapshot (state, wait channel) before it kills, as
      the check does.
32. **Owner 11-26 ~14:15: the phase H leftovers go in before the reduction-form work** ("i suppose its slower this way
    but more thorough"). The reduction-form 2×2 (D1 / C1 / B) is S5 Stack D (S5-PRUNING-AUDIT §5), so it opens S5 after
    phase H, not C7. C7's constants wait for the end-tuning pass (memory `settle-forms-now-tune-constants-near-the-end`).
    - The giants' LMR is already read: `dev_notes/reference/pruning-history-giants-2026-11-13.md` §1.3 (SF19), the Reckless
      and Triumviratus sections, and our audit §1.8. Gaps: SF15 and SF18, to be read directly before Stack D.
    - **The s9 build (11-26 14:34-14:54, `selfplay/_build_s9.sh`, log `/mnt/e/chess_data/build_s9.log`): every gate passed.**
      Default == g78pgo 249 / 36,084,605; v1 250 / 35,310,775; game12 == g78; the gen 7.7 knobs 254 / 35,922,538. New
      knobs, all default 0:

      | knob | item | WAC | WAC nodes | game12 | replay, 8 openings × 40 plies at 250k nodes |
      |---|---|---|---|---|---|
      | `HYG2_FIX=1` | S2-20 | 249 | == | == | **0 of 8 lines differ** |
      | `HYG2_FIX=2` | S2-21 | 249 | == | == | **0 of 8** |
      | `HYG2_FIX=4` | S2-19 | 249 | −3.26% | 8/12, −11.3% | 8 of 8 differ, from ply 3 |
      | `ASP_MATE_FULL=1` | S3-1 | 249 | −0.10% | == | — |
      | `UNDERPROMO_QUIET=1 / 2 / 3` | S3-20 | 249 / 249 / 250 | −0.14 / +0.49 / −1.62% | 9/12, +1.9 / ±0 / +1.9% | — |
      | `LMR_RED_CAP=2` | Stack D | 253 | +2.09% | 6/12, −0.2% | — |
      | `LMR_RED_CAP=2,VERIFY_MARGIN=0` | Stack D arm B | **254** | **−18.73%** | 9/12, −4.3% | — |
      | `HYG2_FIX=7,ASP_MATE_FULL=1` | the leftover bundle | 249 | −3.36% | 8/12, −11.3% | 8 of 8 |

      - Against the registration:
        - S2-20 / S2-21 equal at fixed depth, as designed. But the replay prediction ("differ somewhere") MISSED: no
          line differs in 320 node-limited moves. Liveness is NOT shown; whether they fire needs a counter.
        - S2-19 MISSED wide (registered −1 … +1%): −3.3% WAC, −11% game12, every replay line differs. Far from narrow.
        - ASP_MATE_FULL inside (−5 … 0). UNDERPROMO 1 / 2 inside ±1%, 3 MISSED (−1.6%).
        - LMR_RED_CAP=2 MISSED low (registered +5 … +25%). Arm B MISSED narrowly (registered −20 … −40%).
      - For Stack D: arm B (today minus the depth-1 probes) solves 254 at −18.7% nodes, against D1's 249 at −16.1%
        (item 29's table).
    - **S3-20 `UNDERPROMO_QUIET` is PARKED, not run.** It is a form item (+2σ rule) that moves nodes by ±0.5-1.6%, so a
      2,000-game run cannot resolve it. Re-test triggers: Stack D's reduction form changes, or an endgame-promotion venue
      is built (memory `narrow-items-are-judged-where-they-fire`).
33. **#300 STARTED 11-26 14:57 on s9pgo: the leftover hygiene bundle `HYG2_FIX=7,ASP_MATE_FULL=1` vs gen 7.8**
    (`selfplay/_queue_300.sh`; the header holds the registration).
    - Registered:
      - Self-play −8 … +10, centre +1. Nodes per move −1 … −6%, depth 0 … +0.1, time unchanged.
      - Outside pooled z > −1, centre 0.
      - Both halves ⇒ the owner's yes ⇒ the next production build. Otherwise leave-one-out, starting with `HYG2_FIX=4`
        (S2-19 carries nearly all of the change).
    - Seeds 3001+, judges 300111-3 and 300211-3 (SF1.1 guarded).
    - New instruments: the watchdog's process snapshot (`$W/stall_*.txt`) and `.try1` files for a replayed leg.
34. **#300 DONE (11-26 14:57 → 11-27 02:04; 5.4 h of hold): the leftover bundle −11.5 (95% −23.2 … +0.3), z −1.91
    ⇒ NOT CONFIRMED, nothing ships.**
    - 2,001 g: +583 −649 =769, 48.4%, pentanomial [94, 258, 356, 204, 88].
    - Chunks: 49.0 / 48.0 / 47.7 / 48.8 / 50.8 / 46.8 / 41.0 (100 g, cut by the pause) / 53.2 (94 g). All clean.
    - Registered −8 … +10: MISSED LOW.
    - Per move: depth 11.6 vs 11.6 (registered 0 … +0.1: inside). Nodes 349,754 vs 352,740, **−0.8%** (registered −1 … −6%:
      MISSED, a smaller saving). Time 0.227 vs 0.227 s. NPS 1,538k vs 1,552k.
    - The fixed-depth saving (−3% WAC, −11% game12) does not appear in play. This is a quality loss at equal work, not a
      speed trade.
    - Outside legs pre-played in the hold (information only): SF18 300111 h2 65.6 vs ctl 67.4; SF1.1 300211 43.6 vs 43.4;
      pooled −0.80 pp ± 5.43, z −0.29. The guard caught 1 real crash (leg 300211 ctl), and that leg finished. No stall.
    - **The mechanism, measured (game12 d10, counters on, 11-26 20:25):**

      | | gen 7.8 | with S2-19 | change |
      |---|---|---|---|
      | near-miss re-searches | 131,768 | 116,887 | −11.3% |
      | … opponent's side | 48,625 | 39,503 | −18.8% |
      | … root side | 83,143 | 77,384 | −6.9% |
      | nodes under them | 956k | 824k | −13.9% (opponent's side −23.2%, root side −5.7%) |
      | total nodes | 2.36M | 2.09M | −11.3% |

      S2-19 mostly removes the opponent side's second look at its near-misses. Why that costs games is NOT ablated. The
      leading reading: the near-miss rule is our real reduction depth (item 29), so the "deeper" rule's reach is a pruning
      knob tuned with today's reach in place (memory `a-correctness-fix-into-absorbed-tuning-is-not-free`).
    - **⇒ S2-19 (`HYG2_FIX` bit 4) is PARKED, pending its own read.** #301 runs the bundle without it. Re-test triggers:
      S5 Stack D (the reduction form and the near-miss rule redesigned together), or `VERIFY_MARGIN` /
      `VERIFY_RESEARCH_REDUCTION` changed.
35. **#301 STARTED 11-27 ~02:15: leave-one-out, the bundle WITHOUT S2-19, `HYG2_FIX=3,ASP_MATE_FULL=1` vs gen 7.8**
    (#300's registered next step; `selfplay/_queue_301.sh`). The members are near-inert at fixed depth and in the replay
    (S2-20 / S2-21 ==, S3-1 −0.1% WAC), so this is their own hygiene read.
    - Registered: self-play −6 … +6, centre 0; nodes per move −1 … +1%; outside pooled z > −1.
    - The reading: if #301 is near 0 and #300 was −11.5, S2-19 carried #300's loss (dilution is not a worry here, since
      the remaining members barely act).
    - Seeds 3011+, judges 301111-3 and 301211-3.
36. **#301 DONE (11-27 02:06 → 07:51): the bundle without S2-19 −8.0 (95% −18.8 … +2.8), z −1.45 ⇒ NOT CONFIRMED.**
    - 2,000 g: +592 −638 =770, 48.9%, pentanomial [86, 213, 421, 221, 59]. The last four chunks: 45.3 / 48.7 / 52.2 / 53.3.
      All clean.
    - Registered −6 … +6: MISSED LOW.
    - Per move: depth 11.8 vs 11.8, nodes 378,689 vs 378,315 (+0.1%), time 0.225 vs 0.224 s, NPS 1,681k vs 1,685k. The arm
      does the same work as the control: its members barely act, as at fixed depth.
    - **Reading (not a verdict):** #301 does NOT support "S2-19 carried #300's loss". #300 − #301 ≈ −3.5 ± ~16, inside the
      noise. Three live explanations, none tested:
      - (a) chance: a true-0 arm reads z ≤ −1.45 about 7% of the time;
      - (b) the near-inert members act in timed games, where a search can be stopped mid-iteration, in ways the
        node-limited replay did not show;
      - (c) a bias in this harness configuration. Both #300 and #301 ran s9pgo on both arms, with the control sending no
        `Knobs` option, and both read negative at equal work. Memory: "a harness's null is not zero until measured".
    - Nothing ships. S2-19 stays parked; S2-20, S2-21 and S3-1 are not eligible on this read.
    - Next, the owner's call (reported 07:55): a harness null (gen 7.8 against itself, the arm sending an explicit
      no-op `Knobs`, 2,000 g) to separate (c) from (a) / (b), or park all four and move on to the CCRL session.
37. **Owner 11-27 ~10:15: "A" ⇒ #302 STARTED ~10:20, a HARNESS NULL for the #300 / #301 configuration**
    (`selfplay/_queue_302.sh`). Same binary on both arms (s9pgo); the arm sends `Knobs HYG2_FIX=0,ASP_MATE_FULL=0`
    (#301's knob names at their default values, so both arms play gen 7.8), the control none. Fresh seeds 3021+, self-play
    only.
    - Registered: −6 … +6, centre 0; per move identical within noise.
    - Inside ⇒ no bias shown, and #300 / #301 read as chance or a real timed-only effect.
    - At or below −6 ⇒ a bias of this configuration is likely: #300 / #301 are re-read against it, and future templates
      send a no-op `Knobs` on the control too.
38. **#302 DONE (11-27 10:44 → 18:01; 1.6 h of hold): the harness null −3.8 (95% −15.0 … +7.3), z −0.68 ⇒ inside the
    registered −6 … +6: no bias of this configuration shown.**
    - 2,000 g: +593 −615 =792, pentanomial [77, 235, 400, 209, 79]. Chunks 50.8 / 47.8 / 48.2 / 49.3 / 48.5 / 51.5 /
      37.5 (20 g) / 51.5 (170 g).
    - Per move identical: depth 11.5 vs 11.5, nodes 335,961 vs 335,696, NPS equal.
    - Recorded in INSTRUMENT-MAP §games beside the 11-01 A/A (−5.3). Both A/As lean slightly negative for the first-listed
      arm; that is not significant.
    - **Re-reading #300 / #301 against it:**
      - #301 − null = −4.2 ± ~16 and #300 − null = −7.7 ± ~16. Neither member set is shown to differ from a no-op.
      - The runs cannot resolve effects below about 10 Elo. The leftovers' true effects are most likely in −10 … +5, not
        "harmful", but not shown harmless either.
      - By the rule (each arm vs its own control, z > −1), none is eligible.
    - Proposed disposition (the owner's call):
      - PARK all four with triggers: S2-19 → S5 Stack D or the VERIFY constants; S2-20 / S2-21 → the release sweep (they
        are result-identical at fixed depth; ship there with a counter that proves they fire); S3-1 → the next mate-score
        work (S2-33 / the mate bundle).
      - Then the timed SF1.1 CCRL session, which closes phase H.
39. **Owner 11-27 evening: the leftovers PARKED as proposed in 38** (the owner moved on: "so all of them are neutral or
    negative? In that case, is the CCRL session just to get an elo idea before we move on"). Phase H's bug list is done;
    only the CCRL session remains, set for Saturday morning, unattended.
    S5 opens with Stack D (owner: "We spoke of stack D before so im curious to see that come to life").
    - **The order as reported 11-27 21:35:** D1 → B → C1 → the winner + the SF-style ±1 re-search (a new knob, coded and
      built Saturday, fixed-depth reads only) → Stage 2 (1/1024-ply reductions, the SF18 / Reckless
      form). D1 first because it is the shape every giant runs (a reduced fail-low is trusted); B is closest to ours; C1
      completes the 2×2 with the near-miss rule.
    - **#303 STARTED 21:32: D1 (`LMR_PRODUCT_DIV=1024,VERIFY_MARGIN=0`) vs gen 7.8**, s9pgo on both arms (the configuration
      #302 measured), fresh seeds 3031+, 2,000 g self-play; outside judges (SF18 303111-3, SF1.1 303211-3) only on a PASS.
      `q303.go` lifts the evening block.
      - The normal (form) ship rule: self-play lower 95% > 0, pooled outside z > −1, SF1.1 not negative, the owner's yes.
      - Registered: self-play −30 … +15, centre −8 (the engine was tuned around today's form; the near-miss rule's two
        fixes were worth +38 and +18; A0 costs 6 WAC solves; but D1 keeps every WAC solve at −16% nodes). Per move: nodes
        within ±6% of the control, depth −0.1 … +0.3 ply. Outside judges, if run: pooled z > −1, centre 0.
      - Not passing ⇒ nothing ships; D1 is registered as a Stack D finalist with its read (JUDGING-SEARCH-IDEAS), and B
        runs next.
      - Parked items to re-test on Stack D's winner: S2-19 (`HYG2_FIX=4`), S3-20 (`UNDERPROMO_QUIET`).
      - Gates 21:36, all equal: D1 on s9pgo reproduced its C7 read exactly (WAC 249 / 30,286,532, game12 9/12 /
        2,475,274); both 2×2 corners too. Self-play from 21:36, seed 3031.
    - **#304 QUEUED 21:37, the CCRL session** (`selfplay/_queue_304.sh`). It waits for #303 to end, then plays production gen
      7.8 vs SF1.1 at even time: 600 g at 60+0.6, then 150 g at 180+1.8. Book: fishtest's balanced `8moves_v3.pgn`
      (34,700 openings, downloaded 11-27 to `/mnt/e/chess_data/books/8moves_v3/`), not UHO. SF1.1 runs through the crash
      guard (Hash 64). Holds: gaming.pause, q304.pause, the evening block unless q304.go. Cutoff Sun 14:00.
      - Mediocre at time odds is dropped as a second anchor: it scores ~90% at even time, and a time-odds conversion adds
        an error (~±50) as large as the read it would check.
      - Registered: 60+0.6 −50, band −130 … +30. The node-calibrated judge (#279: 46% at a 0.78 node ratio; at even time
        the ratio is ≈ 1.48M / 1.9M nps = 0.77) implies ≈ −30; the Mediocre chain (~2640 on 11-16) implies ≈ −120.
        180+1.8 minus 60+0.6 within −40 … +40. Draws 35-55%. Our time per move ≥ 0.85 × SF1.1's. 0-2 crashes caught.
      - Reported as ours ≈ 2760 + diff, with the anchor (±20), the TC / hardware gap (±50) and the statistical 95%
        stated separately.
    - **Owner 11-27 ~22:00, on the near-miss rule's origin:** "back then it was when we first started working together. I
      believe the idea was that important items were being skipped and this was a guard. If we can have those same
      protections but much more efficiently, then that could be very useful". Then: "if removing truly helps that works
      too. Im not attached to it ... If it is helpful and it makes us unique then all the better". So removal (D1 / B)
      and a cheaper guard compete on equal terms, and games decide. Added to the plan (before the arm comparison is final):
      - Measure what it rescues (s10, Saturday evening, fixed depth): a counter of re-checks that change the answer
        (the interior has none; the root's `[root_lmr]` has verify_rescued), the rescued moves' profile (miss size,
        check, capture / threat, history rank, move index), and the rescue SET (solved with it, lost without it: WAC 6,
        game12 2, the Benoni axb5 game the 16000 margin was widened for).
      - Then cheaper forms judged on keeping those rescues: a narrow margin (existing knob, 1-2 pawns), a signal-gated
        re-check (a new knob, its signals chosen from the profile), or the protection moved into the reduction (the
        giants' way; D1 is its first form). The best one or two go to games.
40. **#303 DONE (11-27 21:32 → 11-28 03:18): D1 `LMR_PRODUCT_DIV=1024,VERIFY_MARGIN=0` vs gen 7.8 +2.6 (95% −9.1 … +14.3),
    z +0.44 ⇒ NEUTRAL: nothing ships; D1 is a Stack D FINALIST.**
    - 2,000 g: +622 −607 =771, 50.4%, pentanomial [81, 245, 345, 236, 93]. Chunks 51.3 / 50.8 / 45.5 / 52.2 / 50.7 / 51.7 /
      50.5 (200 g). 0 warnings, disconnects, forfeits or unfinished games.
    - Registered −30 … +15, centre −8: inside the band, +10.6 above the centre.
    - Per move: time identical (0.227 s mean), depth 11.6 vs 11.5 (+0.1, inside −0.1 … +0.3). **Nodes −14.3% (282,811 vs
      330,173) and NPS −14.5% (1.244M vs 1.455M): MISSED the registered "nodes within ±6%, NPS about equal".**
    - The same at fixed depth, read in TIME rather than nodes (C7 forms, WAC bench ms): D1 −3.4% time for −16.1% nodes. The
      other forms: A0 −30% time (−40% nodes), D2 −24%, B −8.1% (−18.7% nodes), C2 −1.3%, C1 +17.5%. So the near-miss
      rule's TIME cost is far below its node share. Two explanations, neither ablated: (a) the re-search nodes are cheap
      (they revisit subtrees whose TT and eval-cache entries are warm); (b) D1's graded reductions put more nodes at
      higher remaining depth, where a node costs more. For the "same protection, cheaper" aim, judge forms on TIME.
    - Reading: the giants' shape (graded reductions, a reduced fail-low trusted) plays level with today's form at equal
      time, before any tuning around it. By JUDGING-SEARCH-IDEAS it stays a finalist; finalists are compared after
      tuning. Re-test triggers: Stack D's tuning pass, the ±1 re-search, or up-front protection terms (reduce checks,
      threats, good history less).
    - Next: B (`LMR_RED_CAP=2,VERIFY_MARGIN=0`, s9pgo) after #304; the rescue measurement Saturday evening (s10).
    - #304 started 03:19: production gate equal, the book read 34,700 openings, guard APPROVED, preflight 0 warnings.
41. **#304 leg 1 DONE (11-28 03:19 → 14:02): gen 7.8 vs Stockfish 1.1 at even time, 60+0.6, 600 g: −4.6 Elo (95% −28.0 …
    +18.7) ⇒ AlphaUX ≈ 2755 CCRL 40/15 (statistical 2732 … 2779; plus the anchor ±20 and the TC / hardware gap ±50).**
    - +205 −213 =182, 49.3%, 300 pairs, pentanomial [41, 57, 106, 61, 35]. Chunks 44.0 / 57.0 / 49.0 / 49.5 / 46.0 / 50.5.
      Between chunks chi2 5.54 on 5 df (ratio 1.11): the ± describes the real spread. 0 warnings, disconnects, forfeits or
      unfinished games; the SF1.1 guard caught 0 crashes.
    - Per move: AlphaUX 1.331 s mean / depth 14.6 / 1.60M nps; SF1.1 1.287 s / 17.7 / 1.86M. Our time ≥ 0.85 × SF1.1's ✓.
    - Registered −50 (−130 … +30): inside the band, +45 above the centre. Draws 30.3%: **MISSED the registered 35-55%**
      (fewer draws than predicted; 500 of 600 games ended by adjudication).
    - Tool defect found and fixed: `selfplay/fastchess_report.py` keyed pairs on the FEN header, which a PGN opening book does
      not write, so every game of a file shared one key, no pair formed and the Elo line was silently missing (the queue's
      ABSOLUTE line would have been skipped). It now keys on the `{book}` moves when there is no FEN header; output on an
      EPD-book file (`r303/d1_s3031.pgn`) is identical to the committed version. The fix lands before #304's own end read.
    - Leg 2 (180+1.8, 150 g) started 14:02 (50-game chunks, ~2 h 40 each); 100-130 games before the 20:50 hold, the rest after 00:15 unless `q304.go`.
42. **s10 (11-28 17:22-18:00, box held, #304 held by gaming.pause at 17:13 after 56 of 150 leg-2 games, +22 −17 =17):
    the ±1 re-search knob and the near-miss rescue measurement, fixed depth only.**
    - Code (every new knob default 0, byte-identical): `SV2_RESEARCH_ADJ` (bit 1 deeper when the reduced scout beat the node's
      best by > `SV2_DEEPER_MARGIN` 240 + `SV2_DEEPER_PER_PLY` 10 × remaining; bit 2 shallower when by < `SV2_SHALLOW_MARGIN` 45;
      a shallower re-search no deeper than the scout on the scout's window is skipped); the `[sv2_rescue]` profile
      (ENABLE_LMR_COUNTERS) and `[sv2_resadj]` counts; `BENCH_PER_POS` now prints each position's move and verdict. Build
      `selfplay/_build_s10.sh` → `chess_engine_uci_s10pgo`; every gate equal (default 249 / 36,084,605 == g78pgo, v1 250 /
      35,310,775, game12 equal, gen 7.7 knobs 254 / 35,922,538, counters on == off and the old counter lines == g78's, B and
      D1 == their reads, the ±1 live). The first run's counter gate failed on a script defect (argument order); rerun
      without rebuilding.
    - **Rescue profile (WAC d10, default): 2,406,904 near-miss re-searches of reduced scouts, 1,029 end above the bound
      (0.043%); 2,942 crossed, 1,913 of those taken back by the full-depth promotion.** MISSED the registered 2-10%. By miss
      size, re-searches / rescues: < 0.5 pawn 7.7% / 52%, < 1 pawn 16% / 81%, < 2 pawns 27% / 92%, < 4 pawns 45% / 98%
      (registered "≥ 60% of rescues < 0.5 pawn" MISSED at 52%; "< 35% of re-searches" held at 7.7%). Rate multipliers vs the
      mean: PV node ×5.6 (half the rescues in 14.5% of re-searches), the move makes a threat ×3.3, escapes one ×2.6,
      positive history ×2.5, early index ×3 vs late (registered "falls with index" held). game12: 131,768 / 101 (0.077%).
    - **Rescue SET (default vs `VERIFY_MARGIN=0`): WAC 11 positions solved only with the rule (18, 22, 81, 82, 120, 204,
      208, 214, 231, 256, 284), 5 only without (90, 125, 189, 210, 248); game12 3 (3, 6, 12) and 1 (8).** Both inside the
      registered 8-14 / 2-8 and ≥ 2.
    - **Narrow margins keep the in-tree rescues but NOT the positions** (WAC solved · nodes · rescues kept WAC / game12):
      500: 246 · −34.4% · 4/11, 1/3; 1000: 244 · −21.7% · 4/11, 1/3; 2000: 249 · −15.7% · 7/11, 1/3; 4000: 248 · −10.9% ·
      9/11, 1/3. MISSED the registered 7-11 / 2-3 (1000) and 9-11 / 3 (2000); nodes inside. The profile's "a 1-2 pawn margin
      keeps 80-90% of the protection" counted re-searches, not outcomes: ELEGANCE IS NOT EVIDENCE again.
    - **The protection moved into the reduction keeps more:** B (`LMR_RED_CAP=2,VERIFY_MARGIN=0`) 254 · −18.7% · 9/11, 2/3;
      D1 249 · −16.1% · 8/11, 1/3. At like node savings B keeps more of the rescue set than any margin. B is next in games
      (#305) as agreed; a narrow margin is registered as a fallback form (trigger: B and C1 both fail in games).
    - **±1 at fixed depth** (WAC solved · nodes · game12 · rescues kept): on default bit 1 252 · +8.6% · 7/12 · 10/11, 1/3;
      bit 2 251 · −3.2% · 7/12 · 11/11, 0/3; both 249 · +9.4% · 7/12; on B 253 · −20.7% · 10/12 (bit 1), 253 · −22.7% · 8/12
      (bit 2), 251 · −19.9% · 10/12 (both); on D1 254 · −5.2% · 6/12, 254 · −16.8% · 9/12, 246 · −12.9% · 7/12. Registered:
      bit 1 nodes and solved held, "deeper on 5-30% of full re-searches" MISSED (15,280 deeper vs ~22,100 full re-searches,
      ~69%: against the node's best so far, an all-node's fail-soft best sits far below alpha); bit 2 nodes and solved held,
      "most shallower cases skipped" MISSED (122 of 1,246); both: nodes MISSED (+9.4% vs −5 … +6%). Mixed both ways by base:
      only games can read it. It stays the "winner + ±1" step after B and C1.
    - Times are not readable (other load doubled bench time); node counts and sets are exact.
    - **#305 queued 18:04 (waits for "QUEUE 304 DONE|ABORTED"): B vs gen 7.8 on s9pgo, seeds 3051+, the form rule.**
      Registered in its header: self-play −15 … +20, centre +3; per move nodes −8 … −20%, NPS −12 … +2%, depth 0 … +0.3;
      judges (on a PASS) pooled z > −1, centre +0.5. New hold: weekend daytime 09:00-20:50 unless `q305.go`; judge legs run one game at a time inside it.
43. **#306 queued 11-28 22:22 (waits for "QUEUE 305 DONE|ABORTED"): C1 `LMR_PRODUCT_DIV=1024` (the graded table WITH the
    near-miss rule) vs gen 7.8 on s9pgo, seeds 3061+, the form rule** (`selfplay/_queue_306.sh`, generated from #305).
    - Plays only if #305 did NOT pass: a B pass makes C1's control (B or gen 7.8) the owner's call, and #306 ends with no games.
    - Fixed depth (C7, item 29): 257 / 40,447,200 (+12.1% nodes, +17.5% time), game12 8/12 / 2,983,785: the only
      node-adding form of the four.
    - Registered in its header: self-play −20 … +15, centre −3 (it pays D1's NPS cost and keeps most re-searches; for it,
      the best per-depth read); per move NPS −18 … −5%, depth −0.4 … 0 ply; judges (on a PASS) pooled z > −1, centre 0.
    - A non-pass registers C1 as a finalist with the trigger "a node saver to pair with"
      (memory `node-increasing-fixes-park-and-pair-later`).
    - Holds as #305 (weekend daytime 09:00-20:50 unless `q306.go`, which the queue clears at its start).
44. **#304 DONE (11-28 03:19 → 11-29 01:30; play 19.2 h, held 3.0 h): gen 7.8 vs Stockfish 1.1 at even time.**
    The end of phase H's absolute read; record in `dev_notes/current/REFERENCE-BENCH-LADDER.md` (2026-11-29).
    - 60+0.6, 600 g: +205 −213 =182, **−4.6** (95% −28.0 … +18.7) ⇒ **≈ 2755 CCRL 40/15** (2732 … 2778).
    - 180+1.8, 151 g: +60 −44 =47, **+34.9** (95% −11.9 … +82.9) ⇒ **≈ 2794** (2748 … 2842).
    - Each also carries the anchor ±20 and the TC / hardware gap ±50. 0 crashes, forfeits, stalls or warnings.
    - Against the registration: 60+0.6 −50 (−130 … +30) held, 45 above centre; the 180+1.8 minus 60+0.6 difference
      (−40 … +40) held at its top edge (+39.5); draws 35-55% MISSED LOW at both TCs (30.3%, 31.1%); our time per move
      ≥ 0.85× SF1.1's held (1.03×, 1.04×).
    - Per batch, 180+1.8: the three full batches (50 / 50 / 30 g) +47 −43 =40 (51.5%, ≈ +11); the two batches cut short by
      a hold (6 and 15 g) +13 −1 =7 (79%). Both engines' NPS in the cut batches were normal (AlphaUX 1.47 /
      1.57M, SF1.1 1.91 / 1.93M), so no sign of a loaded box: most likely a lucky stretch (a cut batch keeps only the games
      that finished before the stop, a mild selection). The +34.9 leans on those 21 games; without them the two TCs are
      nearly level (−4.6 vs ≈ +11), so the "gains more from time" lean is weaker than the headline.
    - Owner 11-28: a baseline, then back to real work ⇒ no further absolute-rating sessions unless the owner asks.
45. **GEN 7.9 SHIPPED 11-29 11:30 (#305 PASSED + owner "nice! We can keep going"; #307 install, every gate equal):**
    gen 7.8 + `LMR_RED_CAP 2, VERIFY_MARGIN 0` in the shipped preset; bench 254 / 29,326,311 / EBF 3.735; pinned bench time
    0.906 (11 of 11 faster), nps 0.897; backup g78pgo. Record: OPTIMIZATION_LOG 11-29 11:30, BASELINE_PERF.
    - #305 in full: self-play 2,000 g +35.9 (95% +24.3 … +47.6), z +6.05, all seven chunks above 50%; judges pooled +4.73 pp
      (z +2.97), SF18 +4.73 (z +2.24), SF1.1 +4.73 (z +2.10). Registered −15 … +20 MISSED HIGH; per move held.
    - **#306 ended with no games** (its rule: a B pass leaves C1's control to the owner). **#308 (C1 vs gen 7.9) was stopped
      before its start on the owner's word**: the owner moves to a fresh chat at this clean point, does checks and UI games
      there, and that chat relaunches #308 afterwards (`bash selfplay/_launch_detached.sh selfplay/_queue_308.sh
      /mnt/e/chess_data/q308.log`).
46. **#308 DONE 11-30 01:24 (11-29 15:54 →; play 5.67 h, held 3.80 h): C1 vs gen 7.9 FAILED ⇒ C1 is
    a REGISTERED Stack D FINALIST; B stays the incumbent; the ±1 re-search (`SV2_RESEARCH_ADJ`) builds on B next.**
    C1 = `LMR_RED_CAP=0,VERIFY_MARGIN=16000,LMR_PRODUCT_DIV=1024` (SF11's graded table with the near-miss rule) on g79pgo.
    - Self-play 10+0.1 UHO, fresh seeds 3081-3087: **2,000 g +538 −695 =767, 46.1%, −27.3 (95% −39.5 … −15.2), z −4.41**,
      pentanomial [119, 275, 334, 188, 84]; 0 forfeits, 0 warnings. Chunks (300 g): 44.7 / 44.0 / 49.0 / 45.0 / 46.2, then
      44.25 (200 g, cut by a hold) and 48.8 (296 g, to 2,000): all seven below 50%.
    - Per move: nodes 329,234 vs 308,478 (+6.7%), nps 1,444k vs 1,366k (+5.7%), depth 11.1 vs 11.8 (−0.7 ply), time 0.228 vs
      0.226 s.
    - Registered: self-play −60 … −5, centre −30 — HELD (−27.3, near the centre); depth −0.6 … −0.2 MISSED LOW (−0.7); NPS
      −8 … +8% held.
    - Outside judges, information only (the form rule needs a self-play pass; played on the free box during a hold,
      one game at a time): SF18 seed 308111 c1 67.6% vs ctl 67.4% (+0.20 pp ± 7.20, z +0.05); SF1.1 seed 308211 c1 only
      (94-105-51, 47.8%), no paired control.
    - Reading (not measured): C1 pays the near-miss rule's re-searches again (+6.7% nodes per move) and loses 0.7 ply at equal
      time; at equal nodes against SF18 it is level with B. Its trigger: a node saver to pair with (memory
      `node-increasing-fixes-park-and-pair-later`). Of the Stack D forms on record: B +35.9 (shipped), D1 +2.6 (finalist,
      vs gen 7.8), C1 −27.3 (finalist, vs gen 7.9).
    - Next on the box: #309, the lone-minor fix (EVAL-V2-PARKED-REGISTER row "Lone minor against pawns"), an owner-approved
      interleave; then the ±1 re-search on B.
47. **11-30 10:31 — #309 / #310 / #311 in line.** #309 (the lone-minor fix): lone-minor starts +9.6 (95% +3.2 … +16.0), UHO
    self-play +4.9 (95% −5.8 … +15.6, z +0.90), judges from 09:05. Owner: "ship it on the hygiene bar if the judges pass" ⇒
    **#310** builds and installs gen 7.10 (shipped preset `POT_V2_CAP_LAST 1, POT_V2_WIN_LONEMINOR -64`; default bench
    254 / 29,326,268) only on #309's "hygiene bar MET" line. Owner: "excited to keep moving forward" ⇒ **#311 queued: the ±1
    re-search on B, `SV2_RESEARCH_ADJ=3` (SF17 / SF18's form, both bits) vs production** (gen 7.10, or gen 7.9 if #310 does
    not ship), both arms on the production binary, fresh seeds 3111+, the form rule (`selfplay/_queue_311.sh`).
    - Fixed depth on B (s10, item 42): adj 251 / 28,897,658 (−1.5% nodes, 3 fewer WAC solves) · game12 10/12 / 2,249,720
      (vs 9/12); bit 1 alone 253 / 28,616,950 · 10/12; bit 2 alone 253 / 27,910,689 · 8/12. Gates: these three on g79pgo
      exactly; adj live on the base binary.
    - Registered: self-play −20 … +15, centre −3 (it trades WAC solves for nodes at fixed depth; the deeper bit fires on ~70%
      of full re-searches, spending nodes where the plain re-search was tuned; SF's gains from the pair were single digits;
      weak prior: nothing at fixed depth predicted B's +36). Per move: nodes −4 … +4%, depth −0.2 … +0.2 ply. Judges (on a
      PASS) pooled z > −1, centre 0.
    - Not passing ⇒ adj registered as a Stack D finalist; fallback arms the bits alone (bit 2, the node saver, first) if the
      read is neutral; the constants (SF's converted by the pawn) wait for the Stack D tuning pass. Then Stage 2.
48. **11-30 ~17:45 — the owner's call on #311's next step (900 of 2,000 games in, adj −20, upper bound about −4).**
    - The registered rule (item 47) splits the pair into its bits only on a NEUTRAL read; a FAIL goes on to Stage 2
      (1/1024-ply reductions). I had first told the owner "the bits if #311 does not pass" from memory, then corrected it from
      the queue's text; the owner asked why, and then: **"follow the registered order, go to stage 2, but maybe keep this in
      mind as saving nodes could be something helpful in the future even if minor"**.
    - So, whatever #311's final read: no bits test now; Stage 2 next. A PASS still goes to the judges as registered.
    - **Bit 2 (`SV2_RESEARCH_ADJ=2`, the shallower re-search) is PARKED as a node saver**, not rejected. Fixed depth on B:
      −4.8% WAC nodes (253 / 27,910,689), 1 WAC and 1 game12 solve fewer (8/12). Never played alone. Its expected gain if
      nothing it skips matters is a few Elo, below what 2,000 games resolve (±11).
      Triggers: (1) a node-adding fix that is parked for a partner (memory `node-increasing-fixes-park-and-pair-later`;
      C1 #308 and S2-19 are on record) ⇒ try bit 2 as the partner; (2) Stage 2 done ⇒ re-read the ±1 bits on top of it
      (SF's ±1 acts on its 1/1024 reductions); (3) the Stack D tuning pass ⇒ its margin `SV2_SHALLOW_MARGIN` (45).
    - Correction recorded: I told the owner the deeper bit "spends extra nodes"; at fixed depth it saves 2.4% (253 /
      28,616,950). Which bit costs #311's games is not known.
49. **#311 DONE (11-30 14:11 → 19:55): the ±1 re-search on B, `SV2_RESEARCH_ADJ=3` vs gen 7.10 — −5.4 (95% −16.8 … +6.1),
    z −0.92 ⇒ NEUTRAL, NOT PASSED.** 2,000 g UHO 10+0.1, pentanomial [90, 234, 369, 231, 76]; chunks 47.8 / 48.3 / 45.0 /
    50.0 / 50.3 / 51.3 / last 200; 0 warnings, stalls, forfeits.
    - Per move: nodes 294,261 vs 295,462 (−0.4%), depth 11.7 vs 11.7, time 0.225 vs 0.226 s.
    - Registered: self-play −20 … +15, centre −3 — HELD (−5.4); nodes −4 … +4% held; depth −0.2 … +0.2 held.
    - The registered neutral trigger (the bits alone) is set aside by the owner's call in item 48 (Stage 2 first). adj is a
      Stack D finalist; bit 2 parked as a node saver (item 48's triggers). #312 (S2d, Stage 2) started 19:55.
50. **#312 at 10+0.1 (11-30 20:05 → 12-01 05:10; held 20:50-00:15): S2d (`LMR_FRAC=2`) vs gen 7.10 — +9.0 (95% −2.2 …
    +20.3) ⇒ NEUTRAL, not a pass at this time control.** 2,000 g UHO, pentanomial [64, 243, 353, 257, 83]; first chunk
    52.9% (260 g, cut by the hold), last 52.9% (238 g); 0 warnings, stalls, forfeits.
    - Per searched move: depth **12.2 vs 11.9** (+0.3 ply), nodes 324,805 vs 325,594, time 0.224 vs 0.226 s, nps +0.8%.
      So in play the node saving became depth, as designed, not fewer nodes.
    - Registered: 10+0.1 −20 … +25, centre +3 — HELD (+9.0, above centre); depth +0.1 … +0.8 — HELD (+0.3).
    - Held-time judge legs (information only unless a time control passes): SF18 seed 312111 ctl 68.4% vs s2d 74.6%
      (+6.2 pp, one seed); SF1.1 seed 312211 s2d 50.2%, ctl replayed later (interrupted 00:05 so self-play could resume).
    - 40+0.4 (1,000 g) started 05:10; the registered direction is 40+0.4 above 10+0.1 (centre +10).
    - **40+0.4 (12-01 05:10 → 16:43): +10.1 (95% −5.4 … +25.6) ⇒ NEUTRAL.** 1,000 g, 514.5 / 1,000, pentanomial
      [24, 130, 181, 123, 42]; chunks 55.8 / 52.3 / 52.5 / 49.0 / 47.8% (a falling run; first 600 g +22, last 400 g −10);
      0 warnings, stalls, forfeits. Per searched move: depth **14.7 vs 14.2** (+0.5 ply), nodes 1,275,506 vs 1,282,303,
      time 0.900 vs 0.907 s. Registered direction (40+0.4 ≥ 10+0.1, centre +10) — HELD (+10.1 vs +9.0), but within noise.
    - Outside (information only, no self-play pass): SF18 seed 312111 +6.20 pp (z +1.79, one seed); SF1.1 ctl leg never
      replayed (no shared seed). Crash guard: 0 crashes.
    - **Verdict: NOT PASSED ⇒ nothing ships.** S2d stays a Stack D finalist with both reads (+9.0 and +10.1, both positive,
      neither resolved; depth +0.3 / +0.5 ply at equal time). Next: Stage 3, the search tuning pipeline (part 3 design).
    - **#313 (12-01 17:06 → 20:25, owner's go, information only): the full outside judges, 6 seeds × 250 g per arm.** Pooled
      SF18 + SF1.1 s2d − ctl **+2.07 pp ± 3.08 (z +1.31)**, inside the registration (z > −1, centre +0.5); SF18 +1.87 pp
      (z +0.91; seeds +6.2 / +0.2 / −0.8), SF1.1 +2.27 pp (z +1.00; +2.4 / +1.4 / +3.0, all three positive). 0 crashes,
      warnings or stalls. Consistent with self-play: a small, probably real, unresolved gain; S2d stays a Stack D finalist
      and enters Stage 3's first tune as a candidate base.
51. **#314 DONE (12-01 20:27 → 12-02 10:28; held for the evening block and a pause), information only: does gen 7.9's form B
    (`LMR_RED_CAP 2, VERIFY_MARGIN 0`) hold at 40+0.4? Gen 7.10 vs gen 7.10 with form B off (`LMR_RED_CAP=0,
    VERIFY_MARGIN=16000`), same binary — +2.8 (95% −12.6 … +18.2) ⇒ UNRESOLVED.** 1,001 g UHO (two chunks cut by holds),
    +273 −265 =463, pentanomial [32, 121, 188, 125, 34]; chunks 55.0 (20 g) / 49.5 / 48.75 / 51.25 / 51.0 / 50.7%; 0 warnings,
    stalls, forfeits.
    - Per searched move: depth **14.3 vs 14.0** (+0.3 ply), nodes 1,352,847 vs 1,540,907 (−12%), time 0.911 vs 0.912 s.
      Form B still buys depth at the longer control; the reported nps is 12% lower with form B (nodes ÷ time; the near-miss
      re-searches it drops are cheap TT-warm nodes, so this is a node-mix effect, not a speed loss — not measured).
    - Registered: +5 … +50, centre +25 — **MISSED low** (+2.8; the interval still holds the range's lower half). At 10+0.1 it
      shipped at +35.9 (95% +24.3 … +47.6); the 40+0.4 point is 33 Elo lower, a difference just outside the two intervals'
      combined noise (≈ ±19). So the gain looks time-control dependent: large at 10+0.1, small or none at 40+0.4.
    - Not grounds for a revert (no harm resolved; the ship rule is read at 10+0.1). Meaning for Stage 3: form B's constants
      (`LMR_RED_CAP`, the re-search margin) are depth-gated levers whose best value may move with the time control, so the
      first tune's result must be confirmed at 40+0.4 before shipping (plan doc §5a / the ship rule, Tier C).
