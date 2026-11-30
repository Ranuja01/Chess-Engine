# Search v2: the plan (2026-11-10, for owner review)

The transition closed on 11-10: lazy eval shipped as gen 7.1, the margins re-sweep parked corrhist, and watch item W1
closed as level. This is the next arc. It turns the search into the structure strong engines share, built **beside** the
current one behind a switch, so every part of ours stays available and games decide what to keep.

## 0. Decisions already made (owner)

| date | decision | source |
|---|---|---|
| 11-05 | Build the traditional designs beside ours behind clean switches, never recode the old ones; games decide. Precedent: `EVAL_ARM`. | memory `search-v2-traditional-beside-ours-with-switches` |
| 11-05 | First instruments before the design is fixed: the `make_move` line profile with and without prefetch, a cache-miss map, `-fstack-usage`. | `owner-cpp-ideas.md` §13 |
| 11-07 | Lazy eval is infrastructure for search v2: re-measure it at each step; the window-aware request (site, bound, direction) is the contract to keep. | memory `lazy-eval-is-infrastructure-for-search-v2` |
| 11-10 | Corrhist waits for search v2's node-entry static eval and its consumers. | `EVAL-V2-PARKED-REGISTER.md`, search-phase row |
| 11-07 | Eval items wait for search v2: after it raises play depth by about 2 plies, a focused eval arc retunes at the new depth. | memory `retune-depth-follows-play-depth` |
| 11-11 | **S2 folds into S3**: its result-identical items are small on the profile (§6.2b), and per-position facts (F16) and 16-bit moves (F17) are built as the staged picker's infrastructure. | owner, 11-11 |
| 11-11 | **Reference reads, eval-program style, per subsystem** (not one shallow all-of-search comparison): each lands before the stage it informs and is kept for discussion. First: the move generator (ours vs the giants on correctness, accuracy, speed and support architecture: history-based scoring, lazy generation, ...), then "best of all worlds" is discussed. References include SF19 (newest on disk, `stockfish_19/stockfish/src/`); SF18 stays the games arbiter. | owner, 11-11 |
| 11-22 | **The pre-search may be restructured and optimized so it switches on and off cleanly**: past off-tests were unfair because it was ingrained (A4 −16.7 had no ply-1 cut node; adding one, H2, read −6.3, untuned). A fair off arm supplies every consumer in ROOT_SEARCH_MODEL §2, re-tunes the constants fitted with the pre-search present, and is compared at equal time as a finalist after tuning. Placement: the root and pre-search ported into v2 as one module behind one switch in the structure step before S4 (byte-identical for the pre-search provider); S4/S5 parts built to apply at ply 1 too; the finalist comparison at S6. | owner, 11-22 |
| 11-11 | The transition is closed and the search arc fully entered. The sealing UI games are deferred until search v2 brings gains worth playing (gen 7.2 added only the bare-king technique since the owner's 11-10 games). | owner, 11-11 |

## 0b. Where the arc stands (2026-11-16, at the gen 7.5 ship)

**Why the arc exists.** The gap to SF11 is about two-thirds node efficiency (memory `the-sf11-gap-is-two-thirds-node-efficiency`;
S0: EBF 1.92 vs SF11 1.78 over d8-13). The arc's promise is about two more plies at equal time, after which the eval is
retuned at the new depth (memory `retune-depth-follows-play-depth`).

**What has shipped since the arc opened (self-play at 10+0.1 against the previous production):**

| ship | stage | kind | self-play | SF18 at equal nodes |
|---|---|---|---|---|
| gen 7.3 `SEE_PER_MOVE 3` (11-12) | S3 (movegen audit) | ordering correctness | +12.7 | +2.60 pp (z +1.56) |
| `MOVEGEN_FAST` (11-13) | S3 | speed, same trees | (−3.5% time to depth) | — |
| `SEARCH_ARM 1` (11-14) | S1 | speed, same trees | +15.8 | — |
| gen 7.4 D7 `SV2_VERIFY_DEEPER 1` (11-15) | **S5 Stack D** (LMR v2) | correctness: a shallower search no longer overrules a deeper one | **+38.4** | +0.20 pp (z +0.12) |
| eval speed `EVAL_MAT_CACHE 1` + `EVAL_FAST 31` (11-16, inside gen 7.5) | H-S (speed) | speed, same scores | (−4.3% bench time, +4.5% nps) | — |
| gen 7.5 C2c `FIX_RESEARCH` + `FIX_MIN_SCOUT` + `FIX_MIN_RD1` (11-16) | **H-C2** | correctness: the two halves of the search made symmetric | **+76.4** | **+9.63 pp (z +6.07)**; Mediocre +7.00 pp (z +2.84) |
| gen 7.6 PROMOTE `SV2_VERIFY_PROMOTE` (11-17) | **H-C1** | correctness: a shallower verify that crosses the bound is settled at full depth | **+18.1** | +1.40 pp (z +0.90); Mediocre +1.17 pp (z +0.59) |
| gen 7.7 C8 `ENABLE_QSTANDPAT_SEED` + `SORT_KEYED` (11-19) | **H-C8** | correctness: an all-pruned qsearch node returns its stand-pat, not a mate | **+21.9** | +3.50 pp (z +2.26) |
| gen 7.8 the phase H hygiene bundle + the TM iteration cap (11-26) | phase H | correctness: nine invariants restored, and the time manager's iteration cap | +0.9 (a hygiene ship) | SF18 + SF1.1 +1.60 pp (z +1.00) |
| gen 7.9 form B `LMR_RED_CAP 2` + `VERIFY_MARGIN 0` (11-29) | **S5 Stack D** | the reduction carries the guard: no reduced scout loses more than 2 plies, no near-miss re-search | **+35.9** | SF18 + SF1.1 +4.73 pp (z +2.97) |

**Update 2026-11-29 (the gen 7.9 ship).** Phase H is closed: its bug list is done (SEARCH-DEFECT-REGISTER-2026-11-18.md),
and its absolute read (#304) put gen 7.8 at ≈ 2755 CCRL 40/15 at 60+0.6 (REFERENCE-BENCH-LADDER 11-29). S5 Stack D opened
with the C7 reduction FORMS (register items 29, 40, 42-45): D1 (`LMR_PRODUCT_DIV=1024,VERIFY_MARGIN=0`) +2.6, neutral, a
finalist; B +35.9 ⇒ gen 7.9; C1 (`LMR_PRODUCT_DIV=1024` with the near-miss rule) vs gen 7.9 −27.3 (#308, 11-30; +6.7% nodes,
−0.7 ply per move), a finalist (register item 46). Next: the ±1 re-search (`SV2_RESEARCH_ADJ`, built in s10) on B, then Stage 2
(1/1024-ply reductions). Bench EBF 3.735 (gen 7.8 3.795); game depth at 10+0.1 11.9 (gen 7.8 11.7): the first ship that buys depth by
pruning shape rather than correctness.

**What did not ship:** the pre-search-free root (A4 −16.7; H2 = A4 + a ply-1 cut node −6.3, level), root LMR in five forms
(all fail the WAC veto), lazy generation (+3.6, neutral), early LMP (speed unresolved), D7=2 (+0.2, STS1500 −141). All are in
ROOT_SEARCH_MODEL §5 / this file with re-test triggers.

**The honest gap.** Every ship so far is speed or correctness. The branching factor has barely moved: bench EBF 3.758 at
gen 7.3, 3.743 at gen 7.4, 3.701 at gen 7.5 (the first visible step, from C2c's symmetric re-search), and game depth at 10+0.1 is
11.5 (C2c played 11.5 against gen 7.4's 11.8 at 6% lower nps: its gain is accuracy, not depth). The depth the arc promised comes from the parts not yet started: S4's
node-entry eval and its consumers (Stack E: improving, the null-move eval gate, futility on the parent's eval), the history
stacks A-C, Stack F (TT move, IIR, singular) and G (ProbCut). Also: the self-play gains run well ahead of SF18's (D7 +38 vs
z +0.12), so each ship also gets the external yardstick (STS at equal nodes vs SF11, memory
`sts-at-equal-nodes-vs-sf11-is-the-progress-yardstick`).

**Route from here (owner 11-15: "making sure we are as fast as can be or as 'correct' before making changes so we're working
with a good base").** Phase H (harden the base) comes before any new part. Its two tracks share the box: correctness needs
timed games (evenings and nights), speed needs only fixed-work reads (safe while the owner games).

*H-C, correctness* (each behind its knob, default 0 until games decide; register before each run):

| # | item | knob(s) | evidence so far | next read |
|---|---|---|---|---|
| C1 | a shallower verify that crosses a bound is re-searched at full depth | `SV2_VERIFY_PROMOTE` | STS1500 +212 vs D7; bench 251 / 37,302,143. **Self-play vs gen 7.4 (#248 + #251, seeds 2481 + 2482, 2,001 g, 1,000 pairs): +800 −723 =478, +13.6 (95% +0.5 … +26.7) ⇒ passes the self-play bar, narrowly** (seed 2481 alone +23.7 over 773, seed 2482 +7.4 over 1,228); 0 forfeits; per move 0.243 vs 0.244 s, depth 11.5 vs 11.6, nodes −0.2% | #253 (SF18 + Mediocre on gen 7.4) stopped at the gen 7.5 ship; **re-tested on gen 7.5 (#257, 11-16/17): self-play 2,001 g +18.1 (95% +6.3 … +30.0; gaming-slowed pairs dropped +20.0, +6.0 … +34.1), SF18 +1.40 pp z +0.90, Mediocre +1.17 pp z +0.59; prediction −5 to +10 ⇒ SHIPPED as gen 7.6 (11-17 18:23, #263, bench 246 / 35,138,434 / EBF 3.698)** |
| C2 | reduced fail-highs verified, with the two symmetric halves (A1-A3) | `FIX_RESEARCH`, `FIX_MIN_SCOUT`, `FIX_MIN_RD1` | **#249 STS1500 vs gen 7.4 (per position):** C2a `FIX_RESEARCH` **+589 (263 / 193, z +3.28)**, WAC 255 at **+27% WAC nodes**; C2b the symmetric pair −89 (z −0.91), WAC 248 at −21%; **C2c all three +210 (z +0.52), WAC 252 at −5.6%** (more accurate and cheaper: the S5 "one mechanism" prediction). **Games (#252, 10+0.1 vs gen 7.4, 1,000 pairs each): C2c +76.4 (95% +64.4 … +88.6), C2a +41.4 (+28.8 … +54.1); SF18 equal nodes 6 seeds C2c +9.63 pp (z +6.07), C2a +2.77 (z +1.71); Mediocre 2 seeds C2c +7.00 pp (z +2.84), C2a +4.50 (z +1.79). Registered prediction for C2c was 0 to +20.** | ✅ **SHIPPED as gen 7.5 (11-16).** C2a vs C2c head-to-head skipped (owner: C2c contains C2a and leads every read). Later, for understanding: the 1+2 and 1+3 splits |
| C3 | a reverse-futility static value is not stored as a searched bound | `SV2_STATIC_CUT_STORE` | **#247: STS1500 9,638 (−307 vs gen 7.4; per position 192 better / 239 worse, sign z −2.26 ⇒ a real cost by #245's rule)**, WAC 254 at +4.6% nodes. Skipping the store also throws away the cheap cut it caches. For scale, the same per-position test against gen 7.4: production −20 (z −0.80), neutral arm −18 (z 0.00), D7=2 −141 (z −1.00), PROMOTE +212 (z +1.59) | as built: no games. **C3b (#254, 11-15), against gen 7.4 per position: `=2` (stored at depth 1) STS1500 9,743, −202 (190 better / 227 worse, sign z −1.81), WAC 252 / 38,556,508; `=3` (one ply shallower) 9,807, −138 (204 / 233, z −1.39), WAC 254 / 38,602,525.** Neither past 2σ, both below: the shallower the stored static cut, the worse (no store −307, depth 1 −202, rd−1 −138, rd = the base). The store at full `rd` is a productive behaviour, not a defect to fix ⇒ the C3 family is PARKED, no games. Re-test trigger: when S4's node-entry eval changes what reverse futility returns |
| C4 | history credit only where a move raised alpha; the node-exit write bounded (S5 D1) | `SV2_HIST_ALLNODE_GATE` bit 1 = the gate, bit 2 = the bound (built 11-16, `hist_update` instead of a raw add) | **#249 (gen 7.4 base): gate STS1500 9,810 (−135; 197 better / 222 worse, z −1.22)**, WAC 253 at +1.9% nodes. **On the gen 7.5 base (11-16, #259/#260, base 10,155 = #249's C2c arm move for move): bound alone (`=2`) 10,203, +48 (59 / 54, z +0.47), WAC 252 / 35,235,446 (−14 nodes); gate alone (`=1`) 10,254, +99 (227 / 217, z +0.47), WAC 252 at +4.0% nodes; gate + bound (`=3`) identical to the gate on every position and on WAC (under the gate the bound never binds: only the fail-low credits grow an entry far enough).** Prediction for the gate was −150 … 0: the sign flipped against gen 7.4, both readings within noise | all arms passed the screen ⇒ games (UCI test build `chess_engine_uci_c4pgo`, #261, every gate equal). **Self-play vs gen 7.5 (#262, 11-17, 10+0.1, 2,000 g each, seeds 2621+): gate `=1` +6.9 (95% −4.7 … +18.7), prediction −10 … +10; bound `=2` +4.9 (−6.7 … +16.4), prediction −5 … +5; per move and nps equal ⇒ BOTH NEUTRAL, PARKED.** The gate's +19 at 1,200 g came from its first chunk (58.5%). Re-test trigger: C7 (the verify retune; the bound is a correctness cap whose value may only show after a retune) or any change to the history scale |
| C5 | malus only on moves actually searched | `SV2_MALUS_SEARCHED_ONLY` | **#249: STS1500 9,684 (−261; 201 better / 244 worse, z −2.04 ⇒ a real cost)**; WAC 252 at −1.0% nodes. The malus on pruned moves is doing work. **#275 (gen 7.6 base, plies 2 and below only, S2-31): self-play −3.0 (95% −14.5 … +8.6) over 2,000 g: neutral** | **PARKED 11-19.** Trigger: S2-31 fixed (the ply-1 malus reads the knob) → the all-plies form gets its own run |
| C6 | an aspiration fail-high is kept when the clock runs out | `ASP_KEEP_FAILHIGH` | ~~PARKED 11-18: dead under this TM (#270: used 0 in 5,610 moves; the clock cut an iteration 4 times)~~ **VOID (#273):** #270's counting arm wrote its Debug stderr to a file on /mnt/e and was crippled (9% score). With the stderr on /tmp, the same setup scored 44% / 100 g, and the clock cut **33 iterations in 6,360 moves (5.2 per 1,000; the cut pass's best differed in 19)**. **#275 re-count (stderr on /tmp, 100 g at 10+0.1, 7,043 moves): asp_keep_used 6 (0.85 per 1,000 moves; prediction 0.5-2), the clock cut 18 iterations (2.56 per 1,000)** | **PARKED 11-19:** below the registered 1-per-1,000 bar, too rare for games to read. Trigger: aspiration or the time manager's cut reshaped (S2-33's TM part included) |
| C7 | the verify retune, LAST (memory `a-correctness-fix-into-absorbed-tuning-is-not-free`) | `VERIFY_MARGIN`, `VERIFY_RESEARCH_REDUCTION` | fitted with D7's defect in place; S5 Stack D also asks for LMP, the futility margins and `RFP_MARGIN` to be retuned with it | after C8 (the seed changes the fail-low sizes VERIFY reads). **11-26 → 11-29: the FORMS ran first, as S5 Stack D (register items 29, 40, 42-45): D1 neutral, B shipped as gen 7.9 (`VERIFY_MARGIN` 0 by default; 16000 restores the rule). The constants retune stays LAST.** |
| C8 | qsearch stand-pat seed: a node whose captures are all delta-pruned returns its stand-pat, not the mated sentinel (10-22 audit Q2; memory `search-value-bugs-and-the-productive-bug-pattern` #2) | `ENABLE_QSTANDPAT_SEED` (exists since 08-18; tested only in v1, never in games; the 10-08 pre-plan said "adopt in v2") | **#273 (11-18), count `q_phantom`: 9.74% of qsearch visits on the WAC bench, 5.46% on game12 d10; the seed reads 0.** Seed bench 254 / 35,922,538 (+8 solved, +2.2% nodes); game12 d10 7/12 at +6.2% nodes. **#276, the second case (stand-pat inside the window, every capture below it): `q_short` 0.046% of qsearch visits on game12 (WAC 0.10%), `q_short_flip` 0.024% (0.051%); below the registered 0.1% bar, and my prediction (2-15% / 0.1-3%) was far too high. The phantom case is ~100× more frequent.** Self-play #274: **+21.9 (95% +10.4 … +33.5) over 2,000 g**; SF18 +3.50 pp (z +2.26); Mediocre −0.50 pp (z −0.27, a null at 92%) | **SHIPPED 11-19 as gen 7.7** (#278, with SORT_KEYED; bench 254 / 35,922,538 / EBF 3.670). C7 may start: the fail-low sizes VERIFY reads are now the seeded ones |
| C9 | the root's clock exits (after move 0, and between root moves) return without setting `time_up`, so the driver adopts a partial root pass as complete and `g_tm_cut` / TM_PARTIAL / C6 never see it (S3-ROOT-AUDIT §7.3) | none yet; counters `root_clock_m0` / `root_clock_later` on the TMCNT line | **#273 (100 g at 10+0.1): m0 0, later 6 = 0.94 per 1,000 moves**, below the registered bar (≥ 1) | no fix knob for now; re-count if the time manager changes |

**The 11-18 re-sweep** (an Opus agent over the plan, the audits, the registers and memory; its claims checked in code before
listing; one claim was wrong: the pre-search TT-hit history scaling it flagged is inside a comment block). Open beyond C7-C9:
- LAZY-EVAL W1 is overdue: it should re-run after each pruning change, and D7, C2c and PROMOTE shipped since 11-10. Riding
  in #274's SF18 legs as the `lazy0` arm.
- `ENABLE_NULL_MATE_CLAMP` was only ever played inside the gen 6.6 bundle. The sweep reports 3 of 64 WAC mates scored one
  move short (not yet checked).
- TT cutoffs at open windows (22% of TT cutoffs, CORRECTNESS-ITEMS §4); count them first.
- Child futility skipped at ply 1 on the non-root side (S4 audit A6), an asymmetry.
- C3 and C5 were screened only on the gen 7.4 base (C4's screen flipped sign between bases).
- SW4: the shadow logger, line tracer and prune log are not ported to v2. "Run on SEARCH_ARM=0" stopped measuring
  production at gen 7.4, so the false-cut audits the pruning work needs are blocked.
- The Stack 0 counters were last read on gen 7.3.
- A3 (pre-search subset) is still waiting for "the next free games slot".
- The 32-bit node counter (`int &num_iterations` in ~41 signatures).
- Smaller items:
  - `FIX_REP_KEY` bit 2 was never judged where it fires.
  - Qsearch Q5: an in-check node at `MAX_QDEPTH` returns the static eval.
  - TT replacement: always replaces, no aging.
  - The unstable root `std::sort`, which makes the bench depend on libstdc++ (release sweep).
  - MOVEGEN C2 / C4 / C6.
- Speed (H-S):
  - W3: the qsearch filter recomputes `see_move` for every capture, even victim ≥ attacker.
  - W8: threat sets are built for capture-only lists.
  - Batch 9 (b) / (c) were orphaned when S2 folded into S3.
  - F27-F29.

Latent, fixed before Stack F turns them on: S5 D2 (the exclusion search is not isolated) with MOVEGEN-AUDIT C1, and D4
(`SINGULAR_MARGIN` in SF11's units). (D6's header comment is fixed.)

*H-S, speed* (result-identical: identity on the bench sets, then time to depth on a quiet box or cachegrind):
1. A fresh profile of gen 7.4 (cachegrind on game positions, the §6.2 form): the ranked list decides the order below.
   ✅ Done for gen 7.4 (#247) and **gen 7.5 (#258, 11-16; `/mnt/e/chess_data/q258/cg_annotate.txt`; 13.06 G Ir on game12 d10,
   2,445,722 nodes)**. Gen 7.5's ranking, by share of instructions:

   | block | share | functions |
   |---|---|---|
   | move list build and ordering | ~14% | `generateLegalMovesReordered` 7.6% + its scoring lambda 4.7% + the cache-path lambda 1.2% + vector 0.6% |
   | king safety and attacks | ~12.8% | `ks_channels` 6.9%, `build_side_attacks` 4.0%, `ks_units` 1.9% |
   | v2 search bodies | ~9.6% | `sv2::score_move` 5.6%, `sv2::negamax` 4.0% |
   | make / unmake | ~8.1% | `make_move` 5.0%, `update_state` 3.2% (in `cpp_bitboard.h`, the owner's file: not ours to touch) |
   | other eval | ~12% | `placement_and_piece_eval_v2` 3.8% (10% of all I-cache misses), `placement_detect` 3.1%, `rung0` 2.0%, `threats_mp` 1.5%, `kprot_side` 1.5%, `build_context` 1.4%, `kfl_side` 1.2%, `passer_value_mp` 1.0% |
   | bench-only | ~6% | `clearSearchTables` 3.7% (per bench position; in play only at `ucinewgame`), static init 1.6%, `kpk_build` 0.7% |

   Against gen 7.4 (#247, 2,372,218 nodes, a different tree): `placement_and_piece_eval_v2` 1,536 → 500 M (the eval speed
   batches), `kfl_side` 400 → 152 M. Move-list build +24%, its scoring lambda +30%, `make_move` +31% and minimizer `score_move`
   +72%, on only +3.1% nodes. **Checked the same evening (the engine's own counters, UCI `Debug`, game12 d10):** C2c on / off:
   move-gen visits 316,537 / 234,619 (+35%), hit rate **32.5% / 32.2% (unchanged)**, qsearch visits 639,625 / 735,586 (−13%).
   ⇒ not a cache defect: C2c moves work from qsearch leaves into interior nodes (full-depth re-searches), and an interior node
   costs more (a full list build and ordering), which is the ~7% nps drop. The list build stays the top speed block. Two-thirds
   of interior visits build a list from scratch; a larger move-gen cache is NOT result-identical (cached lists carry
   promote-to-front state), so it would be a games item, not a speed one.
2. Candidates already on record: the qsearch move-list build (a third of v2's search time on 10-22's profile; check what
   `MOVEGEN_FAST` and lazy generation already took), the per-position facts computed once per node (F16), lazy generation's
   second phase generating quiets only, the eval's biggest functions (`placement_and_piece_eval_v2` 13% on 10-22's profile,
   3.8% on gen 7.5's after the eval speed batches), early LMP (an unresolved ~1%: one read with enough repetitions, or dropped).
3. **`SORT_KEYED`** (11-17/18; the move-ordering sort on unique keys, result-identical): #268 on a quiet box read 0.982 (skpgo /
   g76, 12 of 15), about 0.6% from the switch itself and the rest from that build's profile. The ship build `g76spgo` (#271)
   read 0.9993 on a DISTURBED box (rounds 24.9 → 28.9 s), so it was not installed (registered bar < 0.995). The binary is kept;
   next is a re-read on a quiet box, ≥ 21 rounds.

*After phase H:* S4 then Stack E (the node-entry eval and its consumers, where the depth is expected to come from; corrhist
and lazy eval's re-measure wait on it), the history stacks A → B → C, then F and G. Held with triggers: S3's staged picker
(B) and the root 2×2 wait until S5's reads show ordering or the root as the limit; A3 (pre-search subset, −3% nodes at equal
accuracy) takes the next free games slot.

## 1. Principles

- **Strength while distinctive.** Standard structure, our own ideas kept where they win: the move cache with
  promote-to-front, the root pre-search, protect-killers, the eval's own lazy exit.
- **Two levels.** `SEARCH_ARM=0` is today's search, frozen and byte-identical (fingerprint 247 / 39,852,210 must not move).
  `SEARCH_ARM=1` is the new search file. Inside it, each part with a traditional alternative is a knob, and the default
  is whichever wins in games.
- **A switch must not slow the path it guards**: select once per search (a function pointer or template at the entry),
  never a branch per node.
- **Stacks first, then 2×2s.** Search parts are co-designed and antagonistic (memory
  `search-changes-are-antagonistic-not-additive`): root LMR needs the pre-search ordering, singular needs the node's own
  TT store. Test coherent stacks, then take parts out of the winner.
- **Equal time, then games.** Fixed-depth benches made mirages of nearly every search change. Speed is judged on time to
  depth and real-play nps, strength only in games (ship rule: self-play ≥ +2σ, SF18 at equal nodes > −1σ, Mediocre not
  negative; the skeleton port's bar is "not harmful").
- **Shapes transfer from the references, magnitudes do not.** Reckless's pawn is 109 against our 1000; every margin is
  re-tuned on our scale.

## 2. Architecture

| part | v1 today (`SEARCH_ARM=0`) | v2 (`SEARCH_ARM=1`) |
|---|---|---|
| form | `maximizer()` / `minimizer()` / `pre_minimizer()`, an absolute Black-positive score | negamax, one `search<NodeType>()` with Root / PV / NonPV templates and `qsearch<NodeType>()`; the eval stays Black-positive and is converted to side-to-move once, at the call |
| per-ply data | parallel globals (`g_searchStack`, `g_excluded_move`, `g_evalStack`, `g_captureChain`, `killerMoves[ply]`) | one `Stack` struct per ply (F18): static eval, move, excluded move, killers, continuation-history pointer, cut-off count, in-check, tt-PV |
| per-position facts | recomputed (`is_check` several times a node, checkers in movegen) | computed once into the state (F16): checkers, king blockers, pinners, check squares |
| move type | 3-byte struct | 16-bit packed move inside v2, converted at the boundary (F17) |
| shared, reused as is | board, `update_state`, movegen, eval v1 / v2, TT, Zobrist, repetition, the book, the time manager | same code; v2 may get its own TT entry layout later (F8, 16 B) behind its own knob |

New code lives in `search_v2.cpp` / `search_v2.h`. The entry `get_engine_move()` dispatches once on `SEARCH_ARM`. The UCI
binary, Cython path and `bench` see no difference except the switch. Knobs stay in `namespace Config`, prefixed `SV2_`.

## 3. Build order, each stage with its gate

| stage | content | gate |
|---|---|---|
| **S0 instruments** (now) | per-iteration EBF and time to depth (`_ebf_per_iter.py`, any UCI engine); `make_move` line profile with `PREFETCH_TABLES` 15 vs 0; cache-miss map; `-fstack-usage` | baselines recorded here (§6), for gen 7.1 and SF11 |
| **S1 skeleton port** | negamax + templates + `Stack`, with **our** current features re-expressed one for one: PVS, aspiration, the pre-search, our move source (cached list with promote-to-front), our null move / LMR / futility / razoring / RFP / IIR / LMP / qsearch / lazy-eval sites, the same knob values | correctness: perft unchanged, mate and draw suites pass, symmetry of the score sign (mirrored bench); moves at fixed depth agree with `SEARCH_ARM=0` on most positions (registered before the run); **not harmful** at equal time, 2,000 g at 10+0.1 |
| **S2 speed of the structure** | the per-position facts (F16), 16-bit moves (F17), PV-only work removed from non-PV nodes, F21 (look-ahead prefetch) and F22 (hint per table) where S0's miss map points | real-play nps and time to depth vs S1; result-identical where claimed (bench byte-identical to S1) |
| **S3 move source and root** (S2 folded in, 11-11; design input: `MOVEGEN-AUDIT-2026-11-11.md` options A-D and its prerequisites) | the traditional move source beside ours: verified 16-bit TT move first, then a staged picker (good captures by SEE, killers, counter, quiets by history, bad captures) with Reckless's static quiet terms as an option; the root by previous-iteration scores beside the pre-search | a 2×2 (cache vs staged × pre-search vs previous score) in games at equal time; time to depth |
| **S4 node-entry static eval** | the static eval stored in the stack at every node (TT-stored when the TT has it); `improving`; the standard consumers read it: RFP, futility, null-move gate (eval ≥ beta), LMR adjustment, ProbCut; **corrhist on as an option** (the parked trigger); lazy eval's request moved to this one site where it pays | games per stack; W1 re-run (SF18 at equal nodes, lazy on vs off) |
| **S5 the standard pruning and extension set** | shapes from the references, our margins: an LMR table with history adjustment, LMP by improving, history pruning, SEE pruning of quiets and captures, singular extensions with multi-cut and negative extensions (⚠️ prerequisite: today's exclusion search re-enters the node at the same ply and refills the per-ply move buffer the outer loop is iterating, so moves can be searched twice or skipped; off in production, `ENABLE_SINGULAR=0`, and the v1 "singular neutral" verdict may have been measured with it live; `MOVEGEN-AUDIT-2026-11-11.md`), the Reckless signals worth a test (|correction| as an uncertainty signal, fail-high lerp, line-based reduction signals) | each stack in games; 2×2s on the winners' parts |
| **S6 tune and ship** | SPSA on the margins of the winning stack (replicated, memory `spsa-tuning-needs-replication-not-convergence-stats`); time manager re-check; PGO build | the ship rule; then the focused eval arc at the new depth |

S1 is the expensive one. Its value is that every later stage is a knob on a modern structure rather than surgery on the
min/max split. S1 alone is expected to be about neutral; it is judged "not harmful" for that reason.

## 4. What each current feature becomes

| current feature | in v2 |
|---|---|
| move cache + `promoteMoveToFront` (91.9% first-move cut-offs) | ported in S1 as move source A (a snapshot copy, never a pointer); the staged picker + TT move is B (S3) |
| root pre-search (root razoring, root LMR substrate) | ported in S1; previous-score root ordering beside it (S3) |
| PVS, aspiration | ported; aspiration delta shape revisited in S5 |
| null move, IIR, RFP (600), futility, razoring, LMP, LMR product schedule | ported with today's values (S1), re-shaped in S4-S5 on the node-entry eval |
| protect-killers, threat ordering (`THREAT_ORDER_W`), killers / counter / history / move frequency | ported; history keying (from-to attacked, continuation at 1/2/4/6 plies) in S5 |
| SEE capture ordering; qsearch (captures and promotions only: at the defaults no quiet move enters qsearch, `ENABLE_QCHECK_*` all off, `buildNoisyMoveList`; corrected 11-11 by the move-generator read) | ported; qsearch SEE pruning in S5. ⚠️ the exchange evaluator answers per SQUARE, so a queen capture of a once-defended pawn that a pawn also attacks is valued as the pawn capture (`move_gen.h` scoring lambda): a staged picker needs a per-move exchange test (`MOVEGEN-AUDIT-2026-11-11.md`) |
| lazy eval (stand-pat, RFP, futility of a child) | ported with its sites (S1); moved to the node-entry eval in S4; W1 re-run at S4 and S5 |
| corrhist (`CORR2`, parked) | option in S4 |
| TT (depth-preferred, flag fix) | reused; F8's 16 B entry with a 16-bit move later, behind its own knob |
| the seven search correctness fixes (gen 6.5) and the TT flag fix (gen 6.7) | carried into the port by construction; each has a test case to re-run |

## 5. Risks

- **The port silently drops a productive bug.** Our record has several (memory
  `search-value-bugs-and-the-productive-bug-pattern`; FIX_LMR_EG lost −19.8). S1 compares moves at fixed depth with
  `SEARCH_ARM=0` and breaks down the disagreements by feature before games.
- **Equal-depth mirages.** Every stage is judged on time and games, never on nodes at fixed depth.
- **Antagonism.** Parts that win alone can lose together; stacks first.
- **Box time.** About 2,000 games (≈ 5.3 h) per read at 10+0.1. S3's 2×2 alone is 4 arms. Node-limited SF18 legs run in
  the owner's evening window.

## 6. Instrument baselines (S0)

### 6.1 Branching factor and time to depth (11-10, `_ebf_per_iter.py`)

120 game positions (`game_regret_set.csv`, 40 per phase, seed 1), one `ucinewgame` each, production gen 7.1 to depth 13
and SF11 (single thread, 16 MB hash) to depth 18. The figure is the two-ply ratio sqrt(nodes(d) / nodes(d−2)), since both
engines alternate odd and even iterations strongly. Output `E:\chess_data\ebf_2026-11-10\`.

| | gen 7.1 | SF11 |
|---|---|---|
| EBF, depths 8-13 | **1.92** (opening 1.91, middlegame 1.89, endgame 1.95) | **1.78** |
| EBF, SF11's last six depths (13-18) | — | 1.46 (endgame 1.37), still falling with depth |
| nodes to depth 13 | 1,890,577 | 142,085 (**13.3×** fewer) |
| time to depth 13 | 1,380 ms | 58 ms (**24×** faster) |
| nps at depth 13 | 1.37 M | 2.45 M (1.8×) |
| depth reached in our depth-13 time | 13 | about 18 (451 ms at 18) |

Node gap to SF11 by depth: 3.4× at depth 3, 8.4× at 6, 7.3× at 9, 10.6× at 12, 13.3× at 13. So the gap is set early
(a fat tree at shallow depth) and then widens because our EBF does not fall with depth the way SF11's does.

Reads:
- **The gap is mostly node efficiency.** In log terms 13.3× of the 24× is nodes and 1.8× is speed per node, about 80 / 20
  (memory `the-sf11-gap-is-two-thirds-node-efficiency` said two thirds; this real-play measure puts it higher). Our node
  counter also counts TT-hit bookkeeping, so the node part is somewhat overstated; the time column is exact.
- **Our EBF is flat at about 1.9 from depth 6 to 13; SF11's falls from 2.1 to 1.4.** A falling EBF is what depth-scaled
  reductions and pruning do (LMR growing with depth and move number, LMP, history pruning). That is S4-S5's target.
- **Our first reported iteration is depth 3** and already holds 766 nodes against SF11's 228: the pre-search and the
  shallow iterations are expensive. Worth a look in S3 (pre-search vs previous-score ordering).
- Our printed `bench` EBF (3.76) is a different quantity (memory `ebf-metric-is-not-comparable`); use this one.

### 6.2 Where the instructions and misses go (11-10, cachegrind)

Profiling copy `build_uci/chess_engine_uci_prof` (production flags + the gen 7.1 PGO profile + `-g -fno-omit-frame-pointer`;
bench 247 / 39,852,210). Workload: 9 game positions (3 per phase) to depth 10 through `_ebf_per_iter.py`. Simulated L1 32 KB
8-way, last level 128 MB 2-way. Output `E:\chess_data\s0_profile_2026-11-10\cg_annotate.txt`. About 5% of the instructions
are start-up and `ucinewgame` clearing (`clearSearchTables` 3.4%, static init 2.0%); they also own most last-level write
misses, and are excluded from the reads.

| group | share of instructions | biggest parts |
|---|---|---|
| eval v2 | **≈ 37%** | `placement_and_piece_eval_v2` 13.1, `ks_channels` 6.4, `build_side_attacks` 6.4, `placement_detect` 3.0, `ks_units` 1.8, `threats_mp` 1.5 |
| move generation | **≈ 18%** | `generateLegalMovesReordered` 8.1, `generatePseudoLegalMoves` 4.2, `generateLegalMovesPre` 5.3 (1.4 of it `std::vector` code) |
| search bookkeeping | ≈ 10% | maximizer / minimizer / `get_score_*` / `qSearch` |
| make / unmake | ≈ 7% | `make_move` 3.9, `update_state` 2.5, Zobrist 1.0, `hash_castling` 0.6 (F14) |
| SEE, attacks | ≈ 5% | `see_impl` 3.3, `attackersMask` 1.4 |

Reads:
- **Instruction-cache misses are about 7× the L1 data read misses** (362 M against 51 M). The eval alone takes 39% of
  them (`placement_and_piece_eval_v2` 69 M, `ks_channels` 27 M, `placement_detect` 17 M). The model has no micro-op cache,
  so the real cost is smaller, but code footprint is a lever on its own. It favours F11 (a frozen build drops v1's evaluator
  and every parked branch), v2's non-PV template (a smaller hot path), and keeping PGO.
- **Last-level data misses are few** (8.4 M read misses in 10.7 G instructions); the eval / TT cache probe owns 7% of them.
  Memory waits are not where this workload's time goes, which matches the downgrade of the prefetch items (§7).

### 6.2b The v2 path's profile (11-11, queue #206)

perf, profiling copy `build_uci/chess_engine_uci_sv2prof` (production flags + `-g -fno-omit-frame-pointer`, no PGO; bench
247 / 39,861,964), 24 game positions (`game_regret_set`, every 625th row) to depth 12, the same 17,622,774 nodes on both
arms: `SEARCH_ARM=1` 12,344 ms, `=0` 12,963 ms (−4.8%, one run each; consistent with #204's −1.87% instructions, not a
speed claim). perf data must go to `/tmp` (DrvFs: "Bad address"). Self time with `SEARCH_ARM=1`
(`E:\chess_data\sv2_profile\self_arm1.txt`):

| group | share | parts |
|---|---|---|
| eval v2 | ≈ 30% | `placement_and_piece_eval_v2` 10.1, `ks_channels` 6.6, `build_side_attacks` 4.3, `placement_detect` 2.8, `kfl_side` 1.9, `threats_mp` 1.6 |
| move generation | **≈ 20%** | `generateLegalMovesReordered` 10.5, `generatePseudoLegalMoves` 5.9, `generateLegalMovesPre` 3.8 |
| v2 search code | ≈ 17% | `score_move` 9.7 (true 6.0 + false 3.7), `negamax` 5.0, `qsearch` 2.6; the TT probe (~6.4 in arm 0), the repetition test and Zobrist update are inlined into it |
| make / unmake | ≈ 9% | `make_move` 6.8, `update_state` 2.2 |
| SEE, attacks | ≈ 4.5% | `see_impl` 3.1, `attackersMask` 1.5 |

**What it means for S2.** Move generation is the largest cost outside the eval: every interior node generates,
legality-checks and sorts its full list, though ~92% of cutoffs come on the first move. Today's order cannot be reproduced
lazily: a losing capture scores near zero and sorts among the quiets, quiet scores mix history, counter, continuation and
check bonuses, killers are spliced after the captures, and the move cache reorders lists. So saving that work changes the
order: it is S3's staged picker (a behaviour change, judged in games), not a result-identical S2 item. The result-identical S2
items (F16 per-position facts, F17 16-bit moves, prefetch) each address a few percent at most here.

### 6.2c Gen 7.4's profile (11-15, queue #247; phase H-S step 1)

Copy `chess_engine_uci_g74prof` (production flags + the gen 7.4 PGO profile + `-g -fno-omit-frame-pointer`; bench 250 /
37,320,382). cachegrind with cache and branch simulation on `bench game12 10` (12 game positions, depth 10, 2,372,218 nodes):
12.98 G instructions (about 5,100 per node after start-up), D1 misses 121 M, last-level data misses 44 M, **branch
mispredictions 100 M (7.5%)**. Per function, summed over the source files code was inlined from
(`/mnt/e/chess_data/q247/cg_annotate.txt`; `python diagnostics/_cg_by_function.py <report>`):

| group | share of instructions | biggest parts (instructions · mispredictions) |
|---|---|---|
| eval v2 | **≈ 46%** (was ≈ 37% on gen 7.1, §6.2) | `placement_and_piece_eval_v2` 11.8% · 3.7 M; `ks_channels` 7.6% · 12.7 M; `build_side_attacks` 7.6% · 13.1 M; `placement_detect` 3.6%; `kfl_side` 3.1%; `get_board_evaluation` 2.9%; `ks_units` 2.0%; `threats_mp` 1.6%; `px_counts` 1.2%; `passer_value_mp` 1.1% |
| move generation | ≈ 20% | `generateLegalMovesReordered` 12.7% · **24.5 M (the largest single source of mispredictions)**; `buildNoisyMoveList` 1.6%; `attackersMask` 1.5%; `see_move` 1.3%; `processMaskPairsFast` 1.0% |
| search v2 | ≈ 11.5% | `score_move` 4.9%, `negamax` 4.9%, `qsearch` 1.7% |
| make / unmake | ≈ 7.5% | `make_move` 4.5%, `update_state` 2.5%, `hash_castling` 0.5% |
| start-up and per-position clears (bench only) | ≈ 6.7% | `clearSearchTables` 3.7% (12.8 M last-level misses), static init 1.6%, `kpk_build` 0.7% |

Reads:
- **The eval is now about half the work**, and its two attack-map functions (`build_side_attacks`, `ks_channels`) carry a
  quarter of all mispredictions. It is the biggest result-identical lever; an eval speed audit (what is computed twice,
  what branches on data) comes first in H-S, with the legal generator's branches second (a quarter of the mispredictions
  on its own).
- **The 10-22 lead is closed:** the qsearch list build (`buildNoisyMoveList`) is 1.6%, not a third (memory
  `qsearch-movelist-build-is-a-third-of-v2-search-time` predates `MOVEGEN_FAST` and the per-move SEE work).
- Mispredictions cost roughly a quarter of the cycles (100 M × ~17 cycles against ~13 G instructions at IPC 2-3), so the
  audit counts branches as well as instructions.

**Eval speed batch 1 (queue #249, 11-15; from a read-only audit of the profile above, ten result-identical items ranked).**
Plain test build `chess_engine_uci_e1test`; every combination of the switches reads bench 250 / 37,320,382, the verify mode
(`EVAL_MAT_CACHE=2`) completes the bench and `bench game12 10` with no mismatch, gen 7.3's knob 249 / 37,279,382, v1 35,310,778.
cachegrind instructions on `bench game12 10` (2,372,218 nodes, base 13.52 G on the plain build):

| item | switch | instructions | audit estimate |
|---|---|---|---|
| the piece-count part of the eval cached per exact count key | `EVAL_MAT_CACHE 1` | **−4.28%** | −4.5% |
| king-to-nearest-pawn distance from cumulative rings | `EVAL_FAST` bit 1 | **−1.83%** | −2.6% |
| the C3 blocks call their side functions directly | `EVAL_FAST` bit 2 | −0.001% (not counted; the plain build already resolves the pointer; re-read with branch simulation on the PGO build) | −0.3% |
| all three | | **−6.11%** | |

**Batch 2 (queue #250, plain build `e2test`, every gate identical, verify clean), on top of batch 1 (12.73 G):**
`EVAL_FAST` bit 4 (the attack build as one loop per piece type) **−2.41%**; bit 8 (PX skips a side with no passer) **−1.26%**.
Batches 1 + 2 together ≈ −9.5% instructions against the plain base. Speed read in time: queue #251 (PGO `e12pgo`, pinned
bench against production with a batch-off arm).
**#251 pinned bench (PGO `e12pgo`, 11-15 15:35-15:43): UNREADABLE, disturbed.** Rounds 3-4 slowed every arm (batch-off 57.1 s
against ~27 s), so other load hit the box. Clean rounds 1, 2, 5: batch on 25,479 / 25,808 / 26,022 ms against production
26,483 / 26,312 / 29,165 and batch off 26,942 / 28,014 / 29,545; medians on 26,022, production 27,706, off 28,014. The registered
mean rule (on faster than production by > 1%) reads 28,917 vs 28,762 because of the disturbed rounds: re-run on a quiet box
with more rounds before calling it.
**#252 re-run (11-15 18:58-19:11, quiet box, 9 rounds on core 5, arm order rotating, same tree 250 / 37,320,382 every run):
batch ON is FASTER — a speed-ship candidate by the registered rule.** Medians: production `g74pgo` 27,497 ms, e12 batch on
26,355, batch off 27,943. Within-round ratios: **on / production median 0.953 (−4.7% time), on faster in 9 of 9 rounds**; on /
off 0.945; off / production 1.004 (the new build with the switches off is level with production, so the gain is the switches,
not the build's layout or profile). Prediction −3 to −6% ⇒ inside. Ship = `EVAL_MAT_CACHE 1` + `EVAL_FAST 15` in the shipped
preset, PGO-trained on that path; the bench node count does not change (result-identical), so the ship's liveness proof is the
time and the verify mode, not the fingerprint. Waits for the owner's yes and for #252 / #253 to finish (both use production).
**Owner's yes 11-15 ("if its looking clean then we can ship").**
**Batch 3 (queue #254, plain build `e3test`, every gate identical incl. gen 7.3 / v1 / game12 verify), on top of batches 1 + 2
(12.29 G):** `EVAL_FAST` bit 16 (the search-path placement detector skips reach_n / longdiag, which the C1 values never read)
**−0.247% ⇒ counts** (prediction −0.2 to −0.8%: inside, at the low end); bit 32 (PST summed from one packed eg·2^32+mg table)
**−0.106% ⇒ does not count** (prediction −0.3 to −1%: MISSED; the two-table loop was already cheap), left off. Ship preset =
`EVAL_MAT_CACHE 1` + `EVAL_FAST 31`; queue #255 builds `g74epgo` (PGO), proves the default is live by instruction count
(default vs all off ≤ −5%), and after #253 runs a pinned bench x9 (production / default / bit 16 off / all off) before the
install.

Next: a PGO build and a pinned bench on a quiet box (time, not instructions); then the rest of the audit's list (the attack
build as one loop per piece type, the passer / KingProtector cell sums, the unread placement counters, the PST layout, the
redundant `BB_X_MASKS` AND, an incremental PST in `make_move`).

### 6.3 Stack frames (11-10, `-fstack-usage`)

`E:\chess_data\s0_profile_2026-11-10\stack_top40.txt`. Per ply the search uses about 1.8 KB: `maximizer` 1,168 B +
`get_score_for_maximizer` 736 one ply, `minimizer` 1,232 + `get_score_for_minimizer` 416 the next. At a leaf the eval adds
`placement_and_piece_eval_v2` 2,848 + `ks_channels` 1,600 + `ks_units` 672. So near the leaves about 10 KB of the 32 KB L1
data cache holds stack. **v2 target: one search frame per ply well under 1 KB**, with move lists and per-ply data in the
`Stack` array rather than in frames.

### 6.4 Real-play profile and the prefetch question (11-10, perf)

perf on the profiling copy, 24 game positions to depth 12 (`E:\chess_data\s0_profile_2026-11-10\self_pf15.txt`,
`self_pf0.txt`, `annotate_make_move_pf*.txt`). Since the 11-10 WSL update, perf is called as
`/usr/lib/linux-tools/5.15.0-203-generic/perf record -e cpu-clock:u` (no call graphs at `perf_event_paranoid` 2; memory
`wsl-package-update-kills-detached-queues`), and it now resolves symbols itself.

Self time, prefetch on: `generateLegalMovesReordered` 11.2%, `placement_and_piece_eval_v2` 10.8, `accessSearchEvalCache`
6.9, `make_move` 6.6, `ks_channels` 6.2, `generatePseudoLegalMoves` 4.8, `build_side_attacks` 4.4, `see_impl` 4.0, `qSearch` 3.8.

**The 11-05 question: do `make_move`'s samples land on the prefetch hints?** Yes. With prefetch on, 53% of `make_move`'s
samples (about 3.5% of all) sit on the line after the TT hint in `prefetch_child_tables`. With prefetch off that cost moves
into the probes: `accessSearchEvalCache` 6.9 → 11.5%, `get_board_evaluation` 3.0 → 6.9, `qSearch` 3.8 → 7.1. The TT is
on 2 MB pages (checked: 208 of the engine's 218 MB in transparent huge pages), so it is not a guest TLB problem; WSL's
nested paging may still make each random probe a long walk (unproven). Time to depth 12, same 24 positions, identical
nodes, two alternating rounds:

| `PREFETCH_TABLES` | ms (mean) | vs none |
|---|---|---|
| 15 (TT, q-cache, eval cache, move-gen cache) | 641 | −11.1% |
| 14 (all but the TT) | 689 | −4.6% |
| 1 (the TT only) | 701 | −2.8% |
| 0 | 722 | — |

The four hints are worth more together than apart (the misses overlap), so the hot spot is the price of a hint that pays,
not a defect. Keep F1 as it is. Same-arm spread between rounds is about 5%, so only the 15-vs-0 and 15-vs-14 differences
are clear.

## 7. The 11-10 speed ideas (`owner-cpp-ideas.md` §14-15): review and placement

Each claim that could be checked against the code was checked (11-10); "verified" below means read in the source.

| item | verdict | where it goes |
|---|---|---|
| **15.1 deterministic yardstick** (cachegrind `Ir` + simulated misses) | **Adopt; the highest-value item.** It works on our `-march=native` build: the S0 run counted 10.7 G instructions with per-function misses. Limits: the model has no out-of-order overlap, no hardware prefetcher, a plain 2-way last level, so it cannot judge prefetch items (F20-F22) or branch-vs-cmov trade-offs. Use it to rank and reject result-identical changes; confirm with time. For search v2, instructions **per node** is a deterministic per-node cost even where the tree changes (S1, S2). | S0 now; every speed batch |
| **15.2 v1's bench wobble is a defect signature** | **Agree, and the check sharpened it.** `bench` runs at fixed depth 10 under the long-format limit with tables cleared per position, so a 1-3 node difference over 35 M cannot be a time abort (that moves thousands). Run the v1 bench once under Memcheck (`--track-origins=yes`). If clean, run it twice with ASLR off (`setarch -R`): if the wobble stops, the cause is address-dependent (ordering by a pointer value), which Memcheck cannot see. v2 benches do not wobble, but the code is shared. | one-off, next idle hour. **DONE 11-11 (#203, #205):** Memcheck CLEAN (0 errors, 0 bytes in use at exit). ASLR off: 35,310,775 on 5 of 5 runs; ASLR on: 775 / 777 / 778 ⇒ **address-dependent**. Per position (`BENCH_PER_POS=1`): only **WAC #76** moves (321,141 vs 321,143-144); alone it reads 197,823 on 11 of 11 runs either way ⇒ it needs the eval / move-gen cache state the bench carries from earlier positions. v2 per-position counts never move (and v2's eval cache is a different form). ⇒ a **v1-only** layout dependence in carried cache state; v1 stays gated as a range. Not chased further (legacy control); a dig would bisect the prefix 1-75 for the position that seeds it |
| **F24** gate the counter-move-history read with `g_cmh_dirty` | **Valid, exact** (verified: one 64-bit word per context row, bit = from-square, set by every write through `cmh_ref`; the decay already relies on the invariant). The prize is smaller than the guess: in the S0 cachegrind run the scorer's last-level misses are about 1% of the total. | small result-identical batch on today's search (it carries into S1's move source A) |
| **F26** presence map in front of `moveFrequency` | Valid, exact (verified: 2×64×64 ints = 32 KB, written only for PV moves). A small L1 saving. | same batch |
| **F25** rank / file attacks without PEXT | Valid premise (verified: separate rank, file and diagonal PEXT tables behind the `Row` proxy). Little here (PEXT is fast on Zen 3); its value is portability to Zen 1 / 2, where PEXT is microcoded. | release-readiness sweep |
| **History to 16 bits** | Right that it is not provable today (verified: five unbounded `historyHeuristics +=` sites). In v2, route every history write through the bounded update, which also makes the divisor a compile-time constant without F11. Changes results, so it is a v2 knob, not result-identical. | S5 |
| **F11** frozen-config build (X-macro, `dumpknobs`, compile errors as the audit) | A good release design; experiments keep the runtime knobs. Run its one-hour probe at the release sweep. | release sweep |
| **F20 / F21 / F22** prefetch window, look-ahead key, hint levels | Agree with the downgrade: removals before hiding. Keep T0 as the default; NTA only as a per-CPU option measured at the end. Time is the only judge (the yardstick cannot see prefetch). | after F24, only if misses remain; F22 at release |
| **F27** gives-check decided once | Valid and standard (SF's check squares + blockers); `attackersMask` is 1.4% of instructions in the S0 run. It is F16 in practice. | S2 |
| **F28** stop copying the board per child | Verified (`get_score_for_maximizer` takes `BoardState` by value). In v2 by construction: a preallocated state stack with a pointer bump. Not worth doing on today's search, which v2 replaces. | S1 by design |
| **F29** carry the piece in a 32-bit move | The problem is real (the piece is rediscovered by bitboard tests in several places). I would solve it the standard way instead: a 64-byte piece-on-square array in the state (SF, Ethereal), which serves every lookup (SEE, eval, history keys, not only moves in lists), and keep the 16-bit move for the TT and history. Widen list entries only if profiling shows decode cost. | S1 design decision |
| **F30** one 64-bit sort key per move | Valid; exact by construction (unique keys make any sort equal to the stable sort). Small. Applies to the sorted-list move source; the staged picker selects partially anyway. | S2 or any batch |
| **F31** material-signature table | Conditional, as written. Eval-side, ≤ 1%, and the eval cache already absorbs repeats. | eval arc |
| **Set-aside list** (TT probe before make, SSE2 both colours, eval attacks into movegen, incremental PST) | Agree with all four. | — |
| **15.4** newer compiler, `thread_local` | Worth one build each at the release sweep (we are on GCC 11: `/usr/include/c++/11` in the S0 run). Caveat: with `-Ofast` a different compiler or libm can change start-up floating-point tables (the LMR log table), so bench identity may break and has to be checked, not assumed. | release sweep |

## 7b. Transition items still open on 11-10 (owner: "let's at least give those remaining transition items a look")

Checked against the 10-19 transition list (`archive/handoffs/SESSION-HANDOFF-2026-10-19.md`), the 10-08 preplan and the
10-30 eval-items order:

| item | what it is | state on 11-10 | proposal |
|---|---|---|---|
| **Bench checkpoint #3** (10-19 list, the formal last step) | checkpoint #2's scope (POT brief §5f): static ladder; depth ladder vs SF11; critical-position move test vs SF11 / SF18; WAC / STS; strength vs SF18, Mediocre ≥ 200 g, plus a Stockfish 1.1 series point | **Partly in hand for gen 7.1:** static ladder (#169, gen 7's eval, which lazy eval does not change); depth ladder (§6.1); SF18 at equal nodes 56.9% over 2,250 g (#189 / #192 control arms); Mediocre 81.3% over 300 g at 10+0.1 (#189 control). **Missing:** the Stockfish 1.1 point, the record queue (`_queue_v2_record.sh`: STS300, STS full, WAC at LIGHTNING, speed) and the critical-position move test | run the missing legs (timed ones outside the owner's games) |
| **Batch 9** (banked 11-04) | (a) the child key once per node: `make_move_cache_key` + `hash_castling` run inside about 17 probe helpers, the prefetch and the repetition key; (b) the move-cache snapshot copy (`out = entry.moves`, a ~100-byte memmove per node); (c) no zeroing of what is overwritten (`KsChannels ch;` at two eval sites, the passer count array) | never built; result-identical; guess +1.5-2.5% nps. All three sit in code S1's port reuses | build with F24 + F26 as one batch, judged by the instruction-count yardstick, then real-play nps |
| **Tree blow-ups** (10-19 "v2's tree blows up on some positions") | positions where our tree explodes | **found again in §6.1's data:** position 54 (midgame) 21.9 M nodes / 12.1 s to depth 13 against SF11's 63 nodes (83 at depth 18); position 27 (endgame) 10.1 M against 1,870. SF11's tree collapses (a forced result is known); ours keeps growing about 2.7× a ply. Likely cause: no mate-distance pruning and no mate scores in the TT (the gen 6.6 bundle, not kept for its SF18 read). Not yet confirmed: the run did not save FENs (fixed in the probe 11-10; the sample can be regenerated) | confirm on the two FENs; then the mate handling is designed into v2 from S1 (standard, ply-adjusted TT mates + MDP), judged where it fires |
| **Owner-game triage re-run** (`_case_triage.py`, 17 cases; 10-18: EVAL 6, DEPTH 7, PRUNING 2, ok 2 on gen ~4) | which of your game positions fail by eval, depth or pruning | **re-run 11-10 on gen 7.1 (queue #193): ok 3, EVAL 6, DEPTH 7, PRUNING 1.** SF18's best moves are identical to 10-18, so every change is ours. g6c now solved (normal search h1h2 → e7f6, SF's move). g2a: the no-pruning search no longer finds f4f5 ⇒ now EVAL (static gap 15 win% pts). g3a stays the clean PRUNING case (no-pruning finds a4c3, normal plays e4g3). **Game 7 splits: g7a DEPTH** (neither search finds c3c4; our static at the end of SF's line within 9 pts) **and g7b EVAL** (gap 12). g1d's static gap closed most (ours at the end of SF's line +196 → +72 against SF −56). Logs `E:\chess_data\triage_*_1110.log`; the 10-18 inputs kept as `triage_*_1018.json` | the DEPTH (g1c g5b g5c g6a g7a g3b g2b) and PRUNING (g3a) cases are search v2's test set; test C proper (the plan moves' ordering index and reduction along SF's line at g7a / g7b) needs its probe, in S1+ |
| **POT-as-search** (10-19 list) | three parts: race + margins; the complexity scaler as an "unresolved" signal for LMR / time; pending-break protection (owner game 7) | never built. Two parked-register triggers point at "POT-as-search in the transition" (complexity scaler, middlegame POT) | owner's call: re-point all three to S4-S5 (they need the per-ply stack and reduction signals, and sit beside Reckless's line signals and the passer prune exemption), or build a first version now |
| SF11 pawn-ending rules (10-08 preplan, first item) | `NULL_NPM_GUARD`, `PE_PRUNE_GATE`, `PE_PASSER_EXT` | built 10-15; the guard shipped in gen 6.5; the other two did not fix the bias (the lever was the eval) | closed |

## 7c. POT reread: review of the analysis (`POT-REREAD-ANALYSIS-2026-11-10.md`, Fable 5.2, 11-10)

**Verified in the code or the record:**
- `PawnEntry` holds `lever`, `blocked`, `openFiles`, `halfOpen`; `pawn_hash_probe` and `passer_potential` exist.
- `ENABLE_PRUNE_SHADOW` / `ENABLE_SHADOW_EVENTS` and `_shadow_auc.py` exist.
- `transform_critical.csv` / `transform_trap.csv` exist in two sets (`classes_move/`, `classes_move_g2/`), so test S-2 can
  be cross-set.
- Test A's data is on disk: `E:\chess_data\deep\mg_cand_d12_s*of3.csv` and `mg_wdl_train_s*of3.csv` / `mg_wdl_val.csv`.
- The C64 pawn-ending cell raises the scale ceiling to 128/64 (`f += POT_V2_WIN_PAWNEND`, `fmax = 64 + …`). So a false edge
  in a dead-drawn pawn ending is amplified up to 2×, which makes E1 the missing guard on a shipped cell.

**Two corrections to my handoff brief that the analysis caught, and two more found while checking it:**
1. The material-scaled label matters little for the middlegame fit and the sibling move tests (agreed).
2. A feeder into an additive leg is an added score under another name, so M1 / M3 were in effect tested (agreed).
3. The boosted trees kept −7.26% (half their gain) at full size on SF's win model (POT brief §5o). "Did not survive" was
   the half-size check only.
4. `pot_owner_cases.txt` labels game 7 **EVAL** ("an unresolved, structurally pending break the KS term cannot see yet");
   only POT brief §5m re-read it as depth / pruning. I repeated the re-read as fact. Test C (with the triage re-run)
   decides.

**Agreed:**
- The core finding: magnitude is a second-moment quantity, and netting Black − White destroys it, so the magnitude half
  was never tested on its own terms.
- The split: magnitude steers trust and selectivity; direction becomes a narrow move class; neither adds to the eval.
- Tests A-D with their stop rules.
- The "unlikely" list.

**Additions:**
- **Test A:** replicate on the 5,988 held-out quiet WDL rows (`E:\chess_data\wdlcal`, d10). The trajectory starts are
  tactical.
- **Test B:** if no two-depth pass exists, run our d10 and d12 moves on `game_regret_set.csv` (fixed depth, safe at any
  time). The d7 regret ruler failed at ranking arms (#176). Depth gain by stratum within one arm is a different question,
  but read it with that in mind.
- **Test C:** today's LMR is keyed by **iteration** depth, not remaining depth (ENGINE-ORIENTATION). Near the leaves, a
  plan move can be reduced as if it had the whole depth ahead, which could make §4.2's reduction chain worse here than in
  SF. Record the reduction each plan move receives.
- **S-2:** the precedents both point at narrowness. `ENABLE_PASSER_PRUNE_EXEMPT` (+2.9% nodes) was flat; protect-killers
  (+1.16% nodes) won +12.4.

**Results so far (11-10 night):**
- **Test A** (`_pot_mg_fit.py MODE=magnitude`, registered in its docstring): structure summed over both sides predicts the
  size of our d12 error beyond the controls (score, phase, material, |static − d12|) by **1.22-1.25×** per fold, top fifth
  over bottom fifth; the shuffled null is 0.95-1.08. The bar was ≥ 1.25 in 4 of 5 folds ⇒ **registered MISS (0 / 5)**, by a
  hair and with a real, consistent effect. The bar is not moved after the fact; the owner decides whether the quiet-row
  replication runs anyway.
- **Test B** (`_pot_mg_fit.py MODE=depthgain`, registered before the d12 data finished; queue #193 d10 and d12 passes on
  `game_regret_set.csv`, 15,000 rows, mean regret 1.391 → 1.219, gain 0.172 win% pts): U = test A's β applied out of
  sample. Top fifth of U over bottom fifth, depth gain **1.13× on all rows** (+0.023 ± 0.066, 1 SE) against the 1.5× bar ⇒
  **registered MISS** (prediction 1.2-1.6×, too high). Opening 0.97, midgame 1.08, endgame 1.95 (+0.116 ± 0.119): every
  split within 1 SE. ☠️ **Underpowered:** the bar is a gap of ~+0.07, about 1 SE at this per-row variance (gain is mostly 0
  with rare large values), and the 2σ upper bound is ~1.9×. So the point estimate misses but the effect is not ruled out:
  UNRESOLVED, not refuted. A readable version needs ~4× the rows or a lower-variance target (critical rows only).
- **Reading A and B together:** structure carries a real but modest signal about where our score is wrong (A, ~1.24×),
  and no measurable signal about where two more plies fix it (B). The magnitude-as-selectivity form (extend or reduce on
  U) has no support yet. The trust form (wider aspiration windows or a less aggressive cut where U is high) is not what
  B measured; it stays a candidate for S5 only with its own test.
- **E1:** PARKED (tablebase study, register row).

### 7d. POT due diligence (owner 11-11: "lets give it the proper due diligence before writing it off or benching")

No POT item is closed or parked on tests A and B as they stand (A missed by a hair with a consistent effect; B was
underpowered). Four tests on today's engine come first. Each one's prediction and stop rule are written here BEFORE it
runs and are not moved afterwards. The search-side candidates (S-1 to S-5, analysis §5) are placed only after these.

| step | question | data and method | registered (11-11, before any run) |
|---|---|---|---|
| **A-rep** | does structural magnitude predict the size of our error on independent QUIET rows? | `wdlcal/cal_wdl.csv` (6,000 quiet rows, SF18 WDL labels). Fresh d10 pass of production (`_depth_residual_pass.py`) plus our static eval. β = test A's, fitted on all of test A's rows and FROZEN; the control model (same four controls) fitted on the quiet rows by 5 random folds; the same estimator (top fifth of U over bottom fifth of mean error, within control terciles). Shuffled-U null | **KEEP:** pooled ratio ≥ 1.25 AND bootstrap 95% lower bound > 1.10. **Prediction: 1.10-1.25** (quiet errors are smaller and less structural than the tactical trajectory starts) ⇒ a likely MISS on the bar with a lower bound above 1.0. **Stop:** lower bound ≤ 1.0 ⇒ the magnitude half has no quiet-row support |
| **B-powered** | is extra depth worth more where U is high? | `game_regret_set` (15,000) + `game_regret_set_v2` (11,940, after finishing its last 1,208 d12 rows) pooled ≈ 26,900 rows; the same U and estimator (`MODE=depthgain`, a `DIR` knob for both sets). Secondary: critical rows only, best-vs-second gap ≥ 10 win% pts in the stored multi-PV (lower variance) | **KEEP:** pooled ALL ratio ≥ 1.5 with top − bottom > 2 SE, OR critical-row ratio ≥ 1.5 with > 2 SE. **Prediction:** ALL 1.0-1.3 (MISS), critical 1.1-1.6 (open). **Stop:** both reads with 2σ upper bounds below 1.3 ⇒ magnitude-as-selectivity (S-3 extend / reduce on U, S-4 time on U) closes; the trust form (margins) needs its own test |
| **C** | are plan moves reduced or pruned as if they were ordinary late moves? | a probe on the triage cases' SF lines (g7a, g7b, g1c, g5b, g5c, g6a, g3a, g3b, g2b): for each SF move, its ordering index, reduction and whether it was pruned at the node where it is played, our normal search vs `NO_PRUNE` | registered 11-11 before any trace ran (`diagnostics/_line_trace.py` docstring; C++ `TraceRec`, `TRACE_TARGETS`, off = byte-identical). Unit: a visit, in the final iteration, to the board after SF's quiet move k ≥ 2. "Buried" = pruned (LMP / FUT / HIST / SEE) or reduced ≥ 2 plies. **KEEP** (supports S-2): in the missed cases (DEPTH + PRUNING) buried ≥ 50% of quiet visits, ≥ 1.5× the ok + EVAL cases, and in at least half of the missed cases. **STOP:** < 25% in the missed cases. **Prediction:** 35-60% missed, found lower but not 1.5×; most visits at k = 2-3 |
| **D** | do POT markers separate wrong prunes? | `ENABLE_PRUNE_SHADOW` + `_shadow_auc.py` with four new fields (U at the node; lever push; heavy piece onto a break file; break file at a king zone) on a quiet middlegame set, fixed depth | as analysis §5: **KEEP** a marker at AUC ≥ 0.60 on ≥ 200 wrong events that still separates within the existing leaders' strata; **Stop:** nothing above 0.55 (today, and again at S5) closes the move-class half. Made exact 11-11 before any pass (`diagnostics/_pot_shadow.py` docstring): the shadow record carries the node's board + move (log-only), markers computed offline with test A's features (U, lever, heavy_brk, brk_king); 1,500 quiet middlegame wdlcal rows at d10, `SHADOW_N=512`; KEEP = pooled ≥ 0.60 / ≤ 0.40 with ≥ 200 wrong AND stratum-weighted (i × rd × history sign) ≥ 0.57 / ≤ 0.43. **Prediction:** U 0.52-0.58 on LMR, lever / heavy_brk too rare or ≤ 0.57 ⇒ MISS, STOP not met |

Order: gen 7.2's ship queue first (#199; nothing else runs during a build), then A-rep and B-powered (no new code), then C
and D as their probes are written. All fixed-depth or node-limited: safe beside the owner's games.

**Results (queue #200, 11-11 13:02; `q200.log`):**
- **A-rep = KEEP (registered primary).** Production gen 7.2 at d10 on 5,940 quiet rows, test A's β frozen. Ratio **1.327**
  (bootstrap 95% 1.240 … 1.415), every fold ≥ 1.25 (1.264 1.304 1.414 1.252 1.367), shuffled-U null 0.964. Above the predicted
  1.10-1.25.
- The cross-check on the 11-06 arm-S dumps (`d10_v3s` / `static_v3s`, the pre-ship candidate; its static differs from gen 7.2
  on 173 rows and its d10 by 41.6 cp mean) reads **1.183 (1.097 … 1.282)**, null 1.001: a miss on that arm's bar by a hair.
- **Reading:** three reads on two independent row sets and three engines now agree: test A 1.22-1.25 on tactical trajectory
  starts, 1.33 and 1.18 on quiet rows, nulls ≈ 1.0. **Structural magnitude carries real information about WHERE our score
  is unreliable**, at about 1.2-1.35×. The size depends on the arm: an error-size ratio is conditional on which errors that
  engine makes. The magnitude half is not closed. Its use is the TRUST form: margins, aspiration and time where U is high
  (S-3, S-4), not an eval term.
- **B-powered = MISS, still UNRESOLVED (stop rule NOT met).** Both sets pooled, 26,919 rows: ALL ratio **1.31**, top − bottom
  +0.050 ± 0.050 (1 SE); opening 1.42, **midgame 0.74** (−0.063 ± 0.072), endgame 1.41. Critical rows (gap ≥ 10, n 1,403):
  top fifth +0.275, bottom −0.080, +0.356 ± 0.275 (1.3 SE). Set 2 alone (the named replication): ratio **1.53**, but
  +0.075 ± 0.074 (1 SE) ⇒ MISS on the SE half. The 2σ upper bounds (ALL ≈ 1.95×) are far above 1.3, so the stop rule is not
  met.
- **Reading:** the depth-gain signal points the right way on both sets and pooled, but the per-row target is too noisy to
  resolve it. +0.050 at 2 SE needs ≈ 4× the pooled rows (~110k SF18-labelled rows). The critical-row read needs ≈ 2.4× its
  rows. The midgame split is negative, the stratum where POT was expected to matter. **Selectivity on U (extend / reduce,
  S-4 time on U) stays unsupported but open.** A readable version needs a lower-variance target, not more of this one.

**Results, test C (11-11 13:20; `_line_trace.py`, test module `so_trace`; queue #201's own traces were VOID: the probe imported
the live module, which has no tracer, so 0 records; fixed, then re-run directly):**

| read | missed cases (DEPTH + PRUNING) | found cases (ok + EVAL) | ratio | registered |
|---|---|---|---|---|
| d10, final iteration | 11 / 20 = **55.0%** | 9 / 27 = 33.3% | 1.65× | **KEEP** (3 of 6 missed cases ≥ 50%: exactly the bar) |
| d12, final iteration | 13 / 23 = **56.5%** | 12 / 34 = 35.3% | 1.60× | **KEEP** (4 of 6) |
| d10, all iterations (secondary) | 36 / 78 = 46.2% | 20 / 92 = 21.7% | 2.1× | MISS (under 50%) |
| d12, all iterations (secondary) | 51 / 107 = 47.7% | 32 / 147 = 21.8% | 2.2× | MISS (under 50%) |

- **Ordering:** SF's quiet moves come late near the leaves: median index 5-7 at remaining depth 1, 3 at depth 2, 1-2 at depth
  6+. SF's tactical moves sit at index 0 at every depth.
- **Reach:** our search visits SF's line rarely, 0-152 records per case. Two cases (g5b at d12, g6b) barely touch it.
- **Reading:** by the registered rule, KEEP at both depths. Where we miss SF's move, SF's own quiet continuation is buried
  (pruned, or reduced ≥ 2 plies) in about 55% of final-iteration visits, against about 35% where we find it, and the
  contrast doubles across all iterations. The direction agrees at both depths and on both reads. The prediction (found
  lower but not 1.5×) was wrong.
- **Limits, stated with the KEEP:**
  - The primary reads rest on 20-23 visits from 6 missed cases; a single visit moves d10 across the 50% bar. A
    two-proportion test on the final-iteration counts is not significant (d12 p ≈ 0.18). The all-iteration contrast is
    large (z ≈ 4), but its visits cluster within cases.
  - The burial is consistent with the miss and does not prove that un-burying finds the move. The triage's no-pruning arm
    (LMR, LMP, futility, razoring and reverse futility all off) still misses 7 of the 8 missed cases at d10; only g3a
    recovers. So at equal depth, removing burial is not sufficient. The claim that survives: at equal time, the depth our
    reductions buy is spent away from these lines.
- **Consequence:** S-2 (reduce transformation moves less, exempt them from LMP) gains direct support as a WHERE-TO-SPEND
  item. Its own registered test stays the gate (transform sets + games, node cost under +3%).

**Results, test D (queue #202, 11-11 14:36; `pot_d/auc.txt`; test UCI build 247 / 39,861,964, test module `so_potd`
confirmed loaded):** 1,500 quiet middlegame positions at d10, 355,326 shadow events. "Wrong" = the honestly searched move
would have entered the window (`entered` in `record_shadow`: above alpha for the maximizer, below beta for the minimizer).

| mechanism | events | wrong | AUC SE | U pooled · within strata | lever | heavy_brk | brk_king |
|---|---|---|---|---|---|---|---|
| LMP | 300,638 | 2,728 (0.91%) | ±0.006 | 0.498 · 0.506 | 0.494 · 0.499 | 0.496 · 0.500 | 0.494 · 0.498 |
| LMR | 19,607 | 378 (1.93%) | ±0.015 | 0.485 · 0.499 | 0.496 · 0.492 | 0.483 · 0.496 | 0.489 · 0.488 |
| FUT | 35,081 | 26 (0.07%) | ±0.057 | 0.433 · n/a | 0.472 | 0.517 | 0.525 |

- **Registered verdict: MISS** (no KEEP; STOP not met). The only marker past 0.55 / 0.45 is U on futility (0.433), on 26
  wrong events, 1.2 SE from 0.5. On the two mechanisms with power, every marker sits within 0.02 of 0.5 pooled and within
  0.01 inside the strata. The prediction (U 0.52-0.58 on LMR) was wrong: LMR read 0.485.
- **Wrong rates where the markers fire (LMP):** lever 83 / 12,815 = 0.65%, heavy_brk 260 / 30,954 = 0.84%, brk_king 155 /
  20,925 = 0.74%, against 0.91% overall. Plan-type moves are pruned wrongly a little LESS often than other late quiets.
- **Futility here is almost never wrong:** 26 of 35,081 (0.07%). A U-scaled futility margin (S-3's margin form) has little
  to recover on quiet middlegames.
- **Reading, with C:** C showed SF's quiet plan moves are buried more often in the cases we miss. D shows that burying
  plan-type moves is not locally wrong at a higher rate: the honest search at that node does not see their value either.
  Together with the triage no-pruning arm (still 7 of 8 missed at d10), the plan miss is a HORIZON / KNOWLEDGE miss, not a
  pruning error. Exempting plan moves from LMP / LMR (S-2) would spend nodes on moves whose value the search cannot see at
  these depths.
- **Limits:** the label is local (does the move improve this node's bound), not root-relevant, and it is read at d10 on
  today's search. The registration's second read at S5 on search v2 stays (same tool, about 80 minutes).

**POT due diligence, the combined read (A-D):**

| test | verdict | what it says |
|---|---|---|
| A-rep | KEEP | structural magnitude U predicts where our ROOT SCORE is unreliable, 1.2-1.35× on two row sets |
| B-powered | MISS, unresolved | whether extra depth pays more where U is high: right direction, too noisy to resolve |
| C | KEEP, thin | SF's quiet plan moves are buried more in the cases we miss (55% vs 35%, 20-23 visits) |
| D | MISS (null on LMP / LMR) | the markers do not predict which prunes or reductions are locally wrong |

Placement, by the rule set before the tests (strong ⇒ build now; mixed ⇒ each part to its stage with its test attached):
- **U as a trust signal ⇒ S-4 (time) and aspiration.** The one supported use: spend more time, or widen the window, where
  U says the score is unreliable. A-rep's frozen β is the input; its gate is games at S-4.
- **Move-class exemptions (S-2) ⇒ not supported on today's search.** C's burial is real but D says it is not a pruning
  error. Re-read D at S5 on search v2; S-2 is built only if that read reaches KEEP.
- **U-scaled futility margins (S-3 margin form) ⇒ low ceiling** (futility is 0.07% wrong here). RFP is not in the shadow
  logger, so the margin form's RFP half stays untested.
- **The plan knowledge itself ⇒ the eval arc after search v2** (`retune-depth-follows-play-depth`): if the search cannot
  see a plan's value at the node, the eval has to.

## 7e. S1 port: method and log (started 11-11)

**Method.** The negamax search is built in `search_v2.h` / `search_v2.cpp` (namespace `sv2`; the .cpp is `#include`d at
the end of `search_engine.cpp` so it can call that file's helpers, and is not in either build's source list). It is ported
one piece at a time. A development build (`EXTRA_FLAGS=-DSV2_DEV=<step>`) routes today's function to its port; the step
passes only if that build's `bench` still reads **247 / 39,861,964**, node for node. Production builds never compile the
routing. When the whole search is ported, `SEARCH_ARM=1` dispatches to it once per search and the routing is removed.
- Every behaviour knob is ported as it is read today, so the port matches the old search under any setting, not only the
  shipped one; pure diagnostics (probes, logs, shadow searches, counters that change nothing) are not ported.
- Frames: v2 scores from the side to move, `v = s * root_frame` with `s = +1` when the side to move is the root side
  (today's maximizer). The TT, q-cache, lazy-eval requests and corrections keep the root frame in S1, so each access
  converts the score and the window (`root_side ? (a, b) : (-b, -a)`) and passes today's per-side flags unchanged.

| step | piece | result |
|---|---|---|
| 1 | `qSearch` → `sv2::qsearch` (`-DSV2_DEV=1` routes `qSearch` to it) | **identical** (11-11 14:51, bench 247 / 39,861,964) |
| 2a | both move scorers → `sv2::score_move<RootSide>`, its children still today's node functions (`-DSV2_DEV=2`: `child_search` calls them) | **identical** (11-11 14:56) |
| 2b | `maximizer` + the minimizer's interior branch (`cur_depth > 1`) → `sv2::negamax<RootSide>`; `child_search` calls it (`-DSV2_DEV=3`) | **identical** (11-11 15:01); also under the v1 eval (35,310,778, inside its 775-778 wobble) and gen 6.7's knobs (251 / 36,859,850) |
| 3 | `Config::SEARCH_ARM` (0 default; first after `EVAL_ARM` in the `[toggles]` dump). At 1, the root's three entries into the interior go to v2: the minimizer's ply-1 branch scores its moves with `sv2::score_move<false>`, and `pre_minimizer`'s three ply-2 searches call `sv2::negamax<true>`; v2's horizon calls its own q-search entry (`qsearch_entry`, today's `get_q_search_eval` with the q-cache store). The `SV2_DEV` routers are removed | |

**The root stays as it is in S1 (decision 11-11).** `alpha_beta`, the minimizer's ply-1 branch, `reorder_legal_moves` and
`pre_minimizer` each play one side only (the root maximizes, ply 1 minimizes), already in the root frame, so none of the
asymmetries A1-A4 lives there; they hold ~1,700 lines of root bookkeeping (the root table, root razoring and its hybrids,
root LMR, simplification bias). S3 rebuilds the root beside the pre-search anyway, so re-expressing it now would be done twice.
`SEARCH_ARM` is read at those three sites only (plies 0-2), so the interior pays no switch.

Step 3 result (11-11 15:07): plain build `chess_engine_uci_sv2`, `SEARCH_ARM` 0 and 1 node for node on every set of
`diagnostics/_sv2_identity.sh`: WAC 39,861,964 (also 35,310,778 under the v1 eval and 251 / 36,859,850 under gen 6.7's
knobs), WAC mirrored 38,059,595, STS300 100,753,502, STS300 mirrored 98,825,166, 48 bare-king endings (mates, the mop-up
value) 6,715,062, the perpetual probe 41,426: **1,249 positions, ~320 M nodes, all SAME**. The Cython module builds with v2
included (test copy `/mnt/e/chess_data/so_sv2`, 0 errors). Perft calls move generation only, which the port does not touch.

**Before S1 counts as done:** the correctness gates in §3 are met by the identity above (the mate, draw and mirrored sets
included). The games read was registered for a port expected to differ slightly; at node-for-node identity, games between
the arms can only see a speed difference. Proposed to the owner instead (11-11): cachegrind instructions for both arms on
the same trees (load-insensitive), real-play nps on a quiet box, and a short games smoke for crashes; the full 2,000-game read
only if the speed reads are not level.

**Re-placed 11-11 (not S1 after all):** the `Stack` struct (F18) and the PV / non-PV templates.
- The per-ply data a Stack would hold (`killerMoves`, `g_searchStack`, `g_captureChain`) is also read by the shared move
  orderer and history code and written by today's root, so in S1 it would have to mirror every write. It moves to S3, with
  v2's own move source and its separate history tables (owner 11-10).
- Today's search decides PV-ness by the window width at each node (`beta - alpha > 1`); a node-type template decides it from
  the call. Where they disagree the search changes, so the templates are a behaviour change, not a refactor; they belong to S2
  ("PV-only work removed from non-PV nodes"), judged there by its gate.

**S1 is complete as the port** (11-11): identity SW1 / SW2, speed SW3 part 1; the rest of SW3 (real-play nps, PGO) before
`SEARCH_ARM=1` becomes the default.

**Search v2 speed ledger** (owner 11-11: "speedups do add up"). One row per result-identical speed item, measured on
identical trees; the real-play column is time to depth 13 with PGO (`_sv2_speed_read.py`), filled when measured.

| item | instructions (cachegrind, 12 game positions d10) | real-play time to d13 (PGO) | cumulative vs today's search |
|---|---|---|---|
| S1 port (`SEARCH_ARM=1`) | −1.87% (#204) | **−2.86%** (sd 2.01, 3 reps; #207b) | −2.9% (real play) |
| early LMP (`SV2_PRUNE_EARLY=1`) | −3.16% on top (#208) | **+0.01%** (sd 1.77, 3 reps; #209) = level; prediction −3 to −8% MISSED. #219's 8-rep re-read UNREADABLE (+5.00%, sd 15.14: reps 3-5 disturbed by other load, arm 0 itself 14-26% slow). **#222 E (11-13, quiet box, 12 reps, same tree on 119 positions): +0.41% (sd 2.42, SE 0.70; 6 of 12 faster)** ⇒ not faster by 2 SE ⇒ UNCOUNTED; prediction −1 to −1.5% MISSED. Two quiet reads now say level at ±1.4%; the knob stays | −2.9% (real play) |
| fast generator passes (`MOVEGEN_FAST=1`; shared code, both search arms) | **−6.47%** (#215, arm 0; D1 misses −1.77%, mispredictions −5.75%, last-level misses level) | **−3.52%** (sd 1.79, 5 of 5 reps faster, same tree on 119 positions; #219, arm 0, nps 1,489 → 1,544 k); prediction −2 to −5% HIT ⇒ production candidate. PGO build `chess_engine_uci_g73fpgo` (#222 A, every fingerprint equal), pinned UCI bench against gen 7.3's `g73pgo` alternating x6: **−2.10% mean time** (30,081 → 29,450 ms; 4 of 6 pairs faster), nps 1,239,678 → 1,266,235 (+2.1%); registered "candidate faster" HIT, prediction −2 to −4% HIT at its edge. Owner 11-13: ship; installed by #223 | −2.1% (production, pinned bench) |

**Why early pruning's instructions did not become time (queue #215, cachegrind with cache and branch simulation; WSL2 has no
hardware counters):** on the same trees, −3.15% instructions, D1 misses +0.14%, last-level misses +0.00%, branch mispredictions
**+1.10%** (+1.56 M). The saved work (make / unmake of a move pruned at once) is cheap, cache-warm, well-predicted code; the
pre-make tests add mispredictions and leave memory traffic unchanged. Net, by a rough cycle count (562 M instructions at IPC
2-3 against 1.56 M mispredictions at ~17 cycles), about −1 to −1.5% time: below what #209's three alternated repetitions resolve
(sd 1.77%). So #209's "level" is an unresolved small gain, not a measured zero; the knob stays, uncounted in the ledger until a
read resolves it. MOVEGEN_FAST on the same instrument removes instructions AND mispredictions.

Each real-play figure is a within-session alternation; arm 0's absolute time moved ~5% between the 01:17 and 02:41 sessions
(sv2_pgo1 1,250-1,327 ms then 1,177-1,202 ms), so figures from different sessions are not compared directly.

**S1 accepted as not harmful for now; watched as v2 grows (owner 11-11: "lets keep a watch on it as we continue building").**
The fixed-depth bench cannot see everything, so these run again at every v2 step:

| # | watch | tool | when |
|---|---|---|---|
| SW1 | node-for-node identity on the bench sets (WAC, mirrors, STS300, bare kings, perpetual) | `diagnostics/_sv2_identity.sh` | every v2 change meant to keep results |
| SW2 | game conditions: tables carried from move to move (no reset), and searches stopped part-way by a node limit (the abort paths) | `diagnostics/_sv2_game_identity.py` (self-play per arm, fixed depth and fixed nodes) | every v2 change meant to keep results |
| SW3 | speed: instructions on identical trees; then real-play nps on a quiet box and a PGO build | cachegrind (queue #204's form); `_ebf_per_iter.py` | each step (instructions); before `SEARCH_ARM=1` becomes the default (nps, PGO) |
| SW4 | diagnostics not ported (shadow logger, line tracer, LMR / cutoff profiles, prune log): any test that needs them runs on `SEARCH_ARM=0` or ports them first. Test D's re-read at S5 needs the shadow logger in v2 | this list | when a test is planned |
| — | **S1 reads (11-11):** SW1 1,249 positions SAME; **SW2 12 of 12 games SAME** (6 starts × depth 8 / nodes 30000, up to 60 plies, tables carried over); SW3 −1.87% instructions. Not vacuous: `[toggles]` reads `SEARCH_ARM=1` and the instruction counts differ | | |
| SW5 | before `SEARCH_ARM=1` is shipped as the default: a games read at equal time, registered then, even at identity (the switch also changes the PGO profile and code layout) | fastchess, the ship rule | at that ship |

**Speed read 1 (queue #204, 11-11 15:17; registered in the queue header: level = within ±0.5%):** cachegrind, plain build,
12 game positions at d10, the same 3,179,520 nodes on both arms: arm 0 **18,171,848,914** instructions, arm 1
**17,832,294,422**, **−1.87%** ⇒ **v2 faster** by the registered rule. The prediction (within ±1%) was wrong. Likely source:
what the port leaves out (trace records, shadow-search tests, position-matched debug compares) and the side branches that
become compile-time constants; not yet ablated. Instructions are not time: real-play nps on a quiet box (and a PGO build,
production's form) remain.

**Speed read 2 + games smoke (queue #207's steps 2-3, run as #207b, 11-12 01:17-02:20).** #207 built and gated both PGO
binaries at 20:12 (`sv2_pgo0` trained on arm 0, `sv2_pgo1` on arm 1; both 247 / 39,861,964 under both arms). The owner was
gaming past #207's fixed 00:30 start, so #207 was stopped while it waited and #207b ran the same steps on the same binaries
after the owner's go (quiet box).
- Real play, `_ebf_per_iter.py` 40 positions per phase (seed 1), d13, alternated 3×: **same tree True** (cumulative nodes equal
  per position and depth in every repetition; 119 positions reach d13 in every run). Arm 1 − arm 0 time to d13: −5.02%,
  −2.51%, −1.04%, mean **−2.86% (sd 2.01)**; knps 1,439-1,528 vs 1,515-1,555. Registered: within +1% = not slower ⇒ **PASS**;
  prediction −1 to −4% ⇒ inside. The shrinking difference across repetitions is not explained (warm-up or clock drift on
  the first pair are candidates); the mean is the registered statistic.
- Games smoke, 300 games 10+0.1 UHO seed 207, arm 1 vs arm 0: **+9.3 ± 35.0** (128 W / 120 L / 52 D, ptnml [24, 18, 58, 26, 24]);
  0 "have option" warnings, 0 disconnects / stalls, **0 time forfeits** on either side; game nps 1,587k vs 1,545k (+2.7%),
  mean depth 11.4 both. Registered: all clean and Elo inside ±2σ or positive ⇒ **PASS**. The clock-abort paths that SW2 could
  not reach ran 17,241 searched moves without a fault.
- ⇒ SW3 is done for S1 (instructions −1.87%, real play −2.86%). SW5 (a games read at equal time) stays for the ship of
  `SEARCH_ARM=1` as default.

Not ported (diagnostics): `note_node_type` (only the shadow logger reads `g_node_type`), the `FIXCNT_*` / `MG_COUNT` counters
(no-ops in production), `TraceRec`, shadow searches, `lmr_profile_event`, `log_prune_fire`, the CORR2 flip counters,
`ENABLE_CUTOFF_CLASS`'s histogram, `dbg_bad_move` (acts only under `CHESS_DEBUG_INVARIANTS`), and the position-matched
`std::cout` debug prints. Cheap counters that the bench or knob audits read are kept (`tt_*`, `g_fh_*`, `g_cutoff_histogram`,
`g_sing_*`, fire counters).

More asymmetries, in the node functions:
- the null-move depth gate has one knob per side (`NULLMOVE_CURDEPTH_MAXI` / `_MINI`); A4's window as recorded;
- the capture-chain update sits before the time check on the max side, after `FIX_MDP` on the min side, and `FIX_MDP` skips
  the minimizer's ply 1;
- the PV update: the minimizer updates on `score > alpha` in the root frame, i.e. below its own constant bound.

**Asymmetries found so far** (each is a `root_side` branch in the port; S5's LMR v2 replaces A1-A3 together):
- The two move scorers differ in 112 of ~470 lines, almost all of them mirrors. The real differences:
  - **A1:** the maximizer re-searches a reduced fail-high only under `FIX_RESEARCH`; legacy VERIFY re-searches the
    absolute-frame near-miss `score <= alpha` on BOTH sides, so the minimizer verifies its reduced fail-highs and the
    maximizer its near-miss fail-lows.
  - **A2:** the minimizer scouts at the absolute `(alpha, alpha + 1)` (in its own frame, `(beta - 1, beta)`) unless
    `FIX_MIN_SCOUT`.
  - **A3:** a full window at remaining depth 1 on the minimizer side (`FIX_MIN_RD1 != 1`), on the maximizer side only at
    `FIX_MIN_RD1 == 2`.
  - Futility in the minimizer's scorer also needs `cur_depth > 1`.
  - The scout TT probe passes `is_maximizing = false` on both sides; the full-window probe passes the true side.

## 8. Questions for the owner

1. **S1 scope** (open, refined 11-10). One for one cannot be exact. Today's two halves do not mirror each other (memory
   `search-correctness-asymmetries-2026-10`), and negamax has one code path, so for each asymmetry v2 has to pick one form:
   - **A1** LMR re-search: the maximizer accepts a reduced fail-high unverified, the minimizer verifies it at full depth
     (`FIX_RESEARCH`). Standard = verify.
   - **A2** the minimizer scouts at (alpha, alpha+1) instead of its own bound (`FIX_MIN_SCOUT`). Negamax does the correct
     thing by construction. On WAC the fix read 258 → 250 with −12.6% nodes: the margins may have been fitted to it.
   - **A3** a minimizer-only full-window branch at remaining depth 1 (`FIX_MIN_RD1`: 1 drops it, 2 adds it to the max side
     too). Productive on WAC both ways round (243 and 254 against 258), so a v2 knob.
   - A4 (`FIX_MAX_NULL`) is already fixed in production since gen 6.5.
   - Other quirks carry over as they are, each a later knob: LMR keyed by iteration depth (LMP by remaining depth), the
     light-endgame LMR bypass (`FIX_LMR_EG` lost −19.8).
   The A1 / A2 game numbers on record are void (the 10-20 matches never sent the knobs), so none has a games read.
   ~~Proposal (S1a): play A1 × A2 on today's search and port the winner.~~ **Withdrawn 11-10 on a record check:**
   `SEARCH-CORRECTNESS-ITEMS-2026-11-02.md` §3 already found that the bound, the reduction scale and VERIFY are ONE mechanism
   (VERIFY is the hidden second look that makes the reduction size work), to be replaced together as LMR v2, not fixed one
   at a time. **Revised proposal:** the negamax port carries a "root side" flag, so it reproduces today's asymmetries exactly.
   Then S1 needs no knob games first, and it can be held to **node-for-node identity at fixed depth against today's
   production search** (bench 247 / 39,852,210 through `SEARCH_ARM=1`): any difference is a port bug or a listed, intended
   change. LMR v2 (the symmetric bound, the reduction scale and VERIFY, together) is an S5 stack.
2. **Separate history tables for v2: yes** (owner 11-10: "we may be revisiting history formulas as well as how the tables
   are designed and shaped").
3. **SMP: later, like NNUE** (owner 11-10): an nps booster to apply later. Strength testing stays single-thread against
   single-thread engines, but before any public release (CCRL or similar) the engine must have a multi-thread option to
   stay competitive. The `Stack` design (one per thread) keeps Lazy SMP possible.
