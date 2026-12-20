# The history program: S3's ordering half and S5's Stacks A-B (2026-12-12, design for owner review)

Read-only design: nothing here is built or measured. Inputs: `S3-MOVE-SOURCE-DESIGN-2026-11-11.md` (§6b: what S3's move-source
half already measured), `MOVEGEN-AUDIT-2026-11-11.md` (W7, option H), `S5-PRUNING-AUDIT-2026-11-13.md` (§2 the tables, §5
Stacks A-C), `archive/search/research-2026-10-22/SEARCH-AUDIT-MOVE-ORDERING.md` (§3-§5, the gaps G1-G11 and the closures),
and the code as of gen 7.12 (`search_v2.cpp` `quiet_cutoff_history`, `move_gen.h` quiet scoring, `search_engine.cpp`
`history_lmr_delta`).

## 1. Why the history tables, and not the staged picker, are S3's next build

S3's move-source half is largely measured (S3 design §6b):

| item | result |
|---|---|
| TT move first | the move cache already plays it: the cached head is the remembered move on 98.5-99.2% of hits (94-95% first-move cutoffs); a remembered move exists on only 0.1-0.5% of misses |
| staged / lazy generation (`SV2_LAZY_GEN`) | games +3.6 (95% −9.9 … +17.2), neutral; the best next form saves ≈ 2% of instructions (≈ +2 Elo) |
| pruning before the make (`SV2_PRUNE_EARLY`) | result-identical, −3.2% instructions, no time gained |
| per-move exchange value (`SEE_PER_MOVE 3`) | shipped, gen 7.3 (+12.7) |
| `MOVEGEN_FAST` | shipped (result-identical speed) |

The October audit's bottom line still stands: ordering at the head is not the gap (first-move cutoffs 87-95%); the
gaps are the **content** of the history tables and the **consumers** that read them (the reduction's statScore,
pruning). Reference annotations: history in LMR ~30 Elo (SF), countermove-history pruning ~20 (SF11); our own history
wins: gravity + capture history +33, statScore LMR +23, killer protection +12.4.

## 2. What we have (gen 7.12)

| table | key | in ordering | in the reduction (statScore) | update |
|---|---|---|---|---|
| butterfly `historyHeuristics` | [side][from][to] | yes | weight 1 | saturating `hist_update`, bonus `rd² × 1.09`, malus on tried quiets; periodic `>>= 1` aging (`ENABLE_HISTORY_DECAY`) |
| continuation, 1 ply `counterMoveHeuristics` | [side][prev from×to][from×to], **134 MB** | yes | weight 1 | as butterfly (×4 when unsaturated) |
| continuation, 2 plies `contHist2` | same shape | off (`ENABLE_CONT_HIST_2PLY 0`) | weight 1 (reads zeros while off) | b / 4 |
| piece continuation `pieceContHist` | piece×to | off (`ENABLE_PIECE_CONTHIST 0`) | — | — |
| capture history | [side][from][to] (victim key built, off) | captures | — | saturating, malus on tried captures |
| killers 2 / counter move / threat term / move frequency (ours) | — | yes | killers protected from reduction | — |

`MAX_HISTORY` 16384; our bonus at rd 10 is `109` ≈ 0.7% of it, where the references use 10-35%. The tables therefore
learn ~50× more slowly than theirs and are mostly near zero (the 10-22 audit: 75% of quiets in the zero-history bucket at
d10, memory `history-sparsity-is-coverage-not-architecture`).

## 3. What is open, with its record status

| item | consensus | record | status |
|---|---|---|---|
| G3 piece×to continuation at plies 2, 4 (6) | 7 / 7 (ply 6: 4 / 7) | only the from×to 2-ply form, on v1, at fixed depth (WAC −4 … −8, STS −88 / −126: inside STS300's ±150) | **unresolved**, never in games |
| G4 bonus scale and form; aging per search | 8 / 8 bonus 10-35% of max; 3 / 8 age per search | `HISTORY_BONUS_SCALE` tuned 100 → 109 (block 1B, inside a narrow range); a capped linear form and per-search aging never built | **open** |
| G5 gravity on every write | 8 / 8 | the v2 interior writes are saturating; the pre-search and root-side (v1 code) writes to be checked | **to verify** |
| G1 capture malus when a quiet cuts | 8 / 8 | never built | open |
| G2 capture history keyed by victim | 7 / 8 | built (`CAPTURE_HIST_VICTIM`), −4% nodes, never in games | **unresolved** |
| piece×to continuation, 1 ply | 7 / 7 | games −0.6 ± 12.6 over 4,000 (replicated): Elo-neutral at a 268 MB → 4 MB saving | **resolved neutral**; the base for G3 |
| move frequency (ours) | — | never ablated | keep unless measured worse |
| history in pruning margins (Stack C) | 6 / 8 | `ENABLE_HIST_PRUNE` exists (off), butterfly-keyed form failed | after G3 |
| pawn history (SF16+) | 3 / 8 | never | later |

## 4. Proposed build order (each a knob beside today's form, default off and byte-identical)

**H1, hygiene (S5 Stack A).** (a) gravity on every write that is still raw (G5); (b) a bonus form `min(c1·rd + c0, cap)` at
a scale near the references' (new `HIST_BONUS_FORM`), in a 2×2 with (c) aging once per search (`HIST_AGE`/1024, SF 729)
in place of the periodic halving. ⚠️ The statScore's `STATSCORE_OFFSET 422` / `DIVISOR 683` are calibrated to today's
distribution: every H1 arm re-derives them (`ENABLE_STATSCORE_PROFILE`), or the reduction is mis-scaled ("revert together or
never", the 10-22 audit §5 item 4).

**H2, continuation history in the reference form (S5 Stack B, G3).** One table of piece×to blocks: the move made at a
ply selects a block `[piece][to]`, each block is `int16 [piece][to]` (1.5 KB), the whole table ≈ 1.2 MB against today's
134 MB per ply. Per-ply arrays hold the block pointer and the moved piece (a null move points at a zero block, as SF does).
Read at plies 1, 2, 4 and 6 with weights as knobs (ply 1 highest), in ordering and in the statScore; written at a quiet
cutoff with the same bonus and malus at each ply. `CONT_FORM 0` = today's from×to tables; `1` = the new form in their place.
The control arm is the 1-ply piece×to form (resolved neutral), so the read is the reach (plies 2-6), not the key.
Also a speed item: today every quiet scored reads the 134 MB table, a probable cache miss (W7; 1-3% by inference).

**H3, the consumers.** The statScore weights of the new terms (a block-tune lever set), then Stack C (history pruning keyed
on the summed history) as a pair with its exemption.

**H4, the rest of the consensus:** G1 capture malus, G2 victim key, the move-frequency ablation, pawn history.

## 5. How each step is read (the 10-22 ladder, cheapest first)

1. The new term fires (counter on the taken branch); 2. first-move cutoff rate and cutoff-index histogram, the zero-history
bucket share; 2b. **how safe the late moves are** (owner 12-12: history decides first cutoffs, quick ordering, and how
safely late movers are pruned): the `-DSV2_RFP_VERIFY` probes already count, per remaining depth, how often a move in the
late-move-pruning band (#333's "lmp band") and a reduced move (#345's "lmr class") beats alpha when searched. Better ordering
should LOWER those rates (fewer good moves left late), which is what makes more pruning safe; a history arm that lowers them
earns a pruning re-tune with it (memory `eval-accuracy-payoff-is-pruning`, the same law for ordering); 3. nodes at fixed depth and the equal-work ladder (WAC / STS at 25k / 100k / 249k); 4. pinned time; 5. games
(10+0.1, 2,000) for the survivors, the ship rule for a winner. Pure ordering changes are worth a few Elo each, below what
2,000 games resolve: H1's parts are judged as one hygiene stack (memory `hygiene-fixes-ship-on-not-harmful`), H2 on its own,
and their constants go to a block tune afterwards (memory `settle-forms-now-tune-constants-near-the-end`).

## 6. Questions for the owner — answered 12-12

1. The history program as S3's next build: **yes** ("the history program affects a lot, including first cutoffs, ...
   pruning strength given how safe we feel about late scorers and ... quick ordering").
2. H1 as one bundle: **yes** ("H1 as one bundle is fine").
3. The move-frequency ablation: **yes** ("go ahead with the ablation"), as information.

## 7. Built 12-12 (during a gaming hold; syntax-checked only, plain and `-DSV2_RFP_VERIFY`; the first real build is the screen's)

- **`MOVE_FREQ_PCT`** (default 100 = byte-identical; 0 = the ablation): scales `mf_get`, the only reader of
  `moveFrequency` (capture and quiet ordering); the table is still written.
- **`HIST_H1`** (default 0 = byte-identical), with `HIST_BONUS_C1 384`, `HIST_BONUS_C0 −128`, `HIST_BONUS_CAP 3584` (22% of
  `MAX_HISTORY` at the cap) and `HIST_AGE 729`:
  - bit 1: `presearch_cutoff_history_h1` replaces the pre-search's raw cutoff writes at both of its cutoff sites (bonus
    `hist_bonus(rd)` through `hist_update`; no malus, the pre-search keeps no tried-quiet list); the end-of-node credit in
    `minimizer` and `pre_minimizer` goes through `hist_update` with the same bonus, and only when the node's best score
    improved the bound it was searched with (`beta_in`). `maximizer` (v1's interior, unused at `SEARCH_ARM 1`) is unchanged.
  - bit 2: `hist_bonus(rd)` (all eight cutoff-bonus sites now call it; at bit 2 off it is the old `rd² × scale / 100`)
    returns the capped linear form.
  - bit 4: `ageHistoryPerSearch()` at the start of each search (butterfly and capture history × 729 / 1024); the node-count
    halving of those two tables is skipped (the continuation tables keep their node-count decay).
- `[toggles]` prints `HIST_H1`, the bonus triple, `HIST_AGE`, `MOVE_FREQ_PCT`.
- **Still to do before games:** the statScore constants for bit 2 (re-derived from `ENABLE_STATSCORE_PROFILE` on the H1
  arm, keeping the tuned offset's share of a divisor), the screen (gates, the late-mover probe, pinned time, the ladder),
  predictions registered in it. *(Done 12-13: §8.)*

## 8. The screen, queue #348 (2026-12-13 00:46-01:08, a tune pause; log `E:\chess_data\q348.log`)

The first launch stopped at the re-fit with an empty profile: the UCI binary sends the engine's diagnostic prints (the
statScore profile, the `[search] first_move_cutoff` line) nowhere unless `setoption name Debug value true` (`uci_main.cpp`
`set_debug`). The queue now sets Debug for those two reads; Debug redirects output only.

**Gates passed.** The h1 build's default bench = production = gen 7.12 (253 / 21,484,635); `MOVE_FREQ_PCT=100` = default. Each
knob is live: `HIST_H1=1` 255 / +1.07% nodes, `=2` 250 / −9.32%, `=4` 253 / −1.49%, `=7` 252 / −5.75% (before the re-fit);
`MOVE_FREQ_PCT=0` 250 / +0.49%.

**The statScore re-fit.** Gen 7.12's profile does not resolve: P2.5 = P50 = P97.5 = 0 (95% of the summed history sits inside
one 1,024-wide bucket; mean 51, max 30,046), which is the small-bonus finding of §1 seen from the reduction's side. Under
`HIST_H1=7`: P2.5 −7,168, P50 0, P97.5 +7,168 (bucket-coarse, ±1,024), mean −748. The registered rule gives
`STATSCORE_DIVISOR 4779`, `STATSCORE_OFFSET 2952` (gen 7.12: 683 / 422). The h1 arm = `HIST_H1=7,STATSCORE_OFFSET=2952,STATSCORE_DIVISOR=4779`.

| read | ctl (gen 7.12) | h1 | registered h1 | mf0 (`MOVE_FREQ_PCT=0`) | registered mf0 |
|---|---|---|---|---|---|
| bench solved / nodes | 253 / 21,484,635 | 254 / −5.14% | 248…256 / −10…+10% | 250 / +0.49% | — / 0…+6% |
| first-move cutoff rate | 89.64% | 90.67% (+1.03) | +0.5…+3 | 89.75% (+0.11) | −0.5…0 (just above) |
| pinned time ×7 (median ratio to ctl; faster in) | 19,482 ms | 0.946 (5 of 7) | 0.93…1.05 | 0.999 (4 of 7) | 0.98…1.04 |
| WAC at 25k / 100k / 249k minus ctl | 210 / 245 / 257 | −1 / 0 / +8 (sum +7) | −6…+6 each | +1 / −3 / +2 (sum 0) | −5…+3 each |
| STS300 at 25k / 100k / 249k minus ctl | 1733 / 1948 / 2092 | +94 / −8 / +2 | (±150 resolves) | +22 / +26 / −119 | (±150 resolves) |

The ladder's ctl is #340's coie read (the same search as gen 7.12, built before the H1 code; its fingerprint is gen 7.12's).

**Late movers** (raised alpha per move searched in the lmp band, per reduced move in the lmr class; h1 vs ctl): lmp band
improving 1.57% vs 1.64% (−4%), not improving 0.37% vs 0.44% (−16%), unknown 0.60% vs 0.60%; reduced, improving 0.59% vs
0.61% (−3%), not improving 0.102% vs 0.117% (−13%), unknown 0.122% vs 0.126% (−3%). Registered 5-25% lower: met in the two
not-improving classes (the bulk of late movers), short in the others, higher in none. The h1 arm also reduces a different
set of moves (the re-fitted constants), so these rates read the bundle, not ordering alone. mf0's rates are unchanged
(1.69 / 0.45 / 0.61 / 0.11 vs 1.64 / 0.44 / 0.61 / 0.12).

**Verdicts by the registered rules.** h1 → games (WAC sum +7 ≥ −10, solved 254 ≥ 246, time 0.946 ≤ 1.08); every h1 read is
inside its registered band except the 249k WAC (+8, one above, on the good side). mf0 → games (WAC sum 0 ≥ −6, time 0.999 ≤
1.02): move frequency is not load-bearing at fixed depth, so the games decide whether it earns its place. Both games are vs
gen 7.12 at 10+0.1, 2,000 g, on the h1 binary; they wait for the block 2 tune to end and run after #346 / #347 (see
SEARCH-TUNING-PLAN §5g).

## 9. H2 built 12-13 (during a gaming hold; syntax-checked only, plain and `-DSV2_RFP_VERIFY`; nothing run)

`CONT_FORM` (default 0 = byte-identical) with `CF_W2` / `CF_W4` / `CF_W6` (default 50 each, percent of the ply-1 term,
Stockfish's half; 0 = that ply off, neither read nor written):

- **The table:** `contHistF[side to move][context][entry]`, 13 × 64 contexts (block 0 = the null / no-move sentinel, 1-6 the
  mover's own pieces, 7-12 the opponent's) × 7 × 64 entries, 3 MB. One table for every ply, as in Stockfish; the colour split
  keeps the ply-1 context (an opponent move) apart from the own-move contexts at plies 2, 4 and 6.
- **Ply 1** goes through `cmh_ref` / `cmh_get` and their mask twins, so every existing ply-1 read and write (v2's cutoff,
  the ply-1 minimizer, the pre-search, the three ordering sites, the statScore) uses the new table when the form is on; the
  piece is the one standing on the previous move's destination.
- **Plies 2, 4 and 6:** `cf_push_incoming` at the entry of v2's `negamax`, `minimizer` and `pre_minimizer` records each
  node's incoming move and its piece in `g_searchStack` / `g_searchPiece` (the stack was otherwise pushed only under the
  unused `ENABLE_CONT_HIST_2PLY`, so the root move is now recorded too). Read in the three quiet-ordering sites
  (`cf_more_sum`), at ply 2 in the statScore (`cf_ply`, weight `STATSCORE_CONT2_W`, in place of the from x to 2-ply read);
  written at v2's quiet cutoff with the same bonus at each ply and the malus on the quiets searched before
  (`cf_more_update`, always saturating). The minimizer and pre-search nodes sit at ply 1, so they have no deeper context.
- Cleared with the search tables, halved where the from x to counter-move table is halved (`decayContHistF`), not aged per
  search (as today's continuation tables). `[toggles]` prints `CONT_FORM` and the three weights.
- **Review 12-14 (a re-read during a hold, before any build), two fixes:** (1) `cf_ctx_back` now refuses a slot at or past
  `MAX_PLY` (64). qsearch orders at plies `cur_depth + q_depth`, up to about 60 + 10; such a read was past `g_searchPiece`'s
  end, and a garbage byte would have become a context index outside `contHistF`. (2) v2's `qsearch` pushes its incoming move
  too (`cf_push_incoming(cur_depth + q_depth, …)`), so evasion ordering two or more q-plies down reads this path's contexts,
  not a slot left over from an earlier branch (its first node repeats the calling node's push: same ply, same move).
  Checked and unchanged: the stack convention matches the old 2-ply code's (`g_searchStack[d]` = the move from depth d to
  d + 1); only `minimizer` and `pre_minimizer` call into v2, and both push; the null move is `Move{}` (from = to) ⇒ the
  sentinel; entry keys reach 447 of 448, contexts 831 of 832; every old-table access goes through the routed helpers; under
  H1 bit 4 `contHistF` keeps the node-count halving. The old `ENABLE_CONT_HIST_2PLY` reads (`g_searchStack[ply - 2]`) have
  the same missing upper bound: off by default, superseded by this form, left as they are. Syntax-checked, both builds.

**Screen to write** (after H1's games, on their base): arms `CONT_FORM=1,CF_W2=0,CF_W4=0,CF_W6=0` (the 1-ply piece × to key
alone: the resolved-neutral key, plus the speed item of a 3 MB table against 134 MB) and `CONT_FORM=1` (the reach); the
statScore gains a ply-2 term, so its constants are re-fitted as in #348; gates, first-move cutoffs, the late-mover probe,
pinned time, the ladder, then games for a survivor.

## 10. The games, queue #349 (from 2026-12-15 17:09; log `E:\chess_data\q349.log`)

Both legs vs gen 7.12 on the h1 binary (its default bench = gen 7.12's), 10+0.1, 2,000 g, UHO openings. Clean: 0 warnings,
disconnects, time forfeits or unfinished games. A gaming hold (12-15 21:01-22:47) cut chunk s349007 at 180 games; they are
kept and the leg finished with a fresh chunk.

| leg | arm | result | pentanomial | registered |
|---|---|---|---|---|
| H | h1 (`HIST_H1=7`, statScore 4779 / 2952) | +717 −473 =810, 56.1%, **+42.6 (95% +31.3 … +54.0)** | [54, 170, 370, 290, 116] | centre +4, band −6 … +14 |
| M | mf0 (`MOVE_FREQ_PCT=0`) | +609 −564 =827, 51.1%, +7.8 (95% −3.7 … +19.3) | [81, 225, 341, 274, 79] | centre −1, band −9 … +7 |

Per searched move: H: depth h1 13.3 vs ctl 12.6, nodes 311,685 vs 311,317, nps 1.394 M vs 1.360 M (+2.5%), mean time 0.224
vs 0.229 s. M: depth 12.8 both, nodes equal, nps 1.560 M vs 1.549 M.

**H is far above its registered band** (its lower bound, +31, is above the band's top, +14). The prediction treated h1 as a
hygiene stack of ordering changes worth a few Elo each; the games say otherwise. The visible mechanism is depth: +0.7 ply at
the same nodes per move and time, so the same nodes buy a deeper search (the screen's −5.1% bench nodes and +1.03 first-move
cutoff rate pointed the same way, smaller). Not split: which of the three bits, or the re-fitted statScore constants (which
move the reduction's centre, 683 / 422 → 4779 / 2952), earns it; the re-fit is part of the bundle by rule (§3, "revert
together or never"), so h1 is read as one bundle. A self-play gain against the parent can shrink against other engines;
leg C (40+0.4) and the judges are that check.

**M: unresolved; move frequency stays** (the queue's rule; removing it is the owner's call). Its centre, +7.8, sits just
above its band (z ≈ 1.3 toward removal), on gen 7.12's base, not h1's.

**C (12-16 06:05-17:15), h1 vs ctl at 40+0.4, 1,000 g: +321 −219 =460, 55.1%, +35.6 (95% +19.7 … +51.5)**, pentanomial
[30, 91, 170, 165, 44]; clean. Depth 16.2 vs 15.2 (+1.0 ply), nps 1.482 M vs 1.441 M (+2.9%), nodes per move about equal.
The gain holds with 4× the time (C ≈ 84% of H; gen 7.12 held about two thirds) and the depth lead grows.

**The judges (12-16 17:15-21:57; ours at 250,000 nodes per move, SF18 at 1,100, SF1.1 at 320,000, 250 g per seed and arm;
ctl = gen 7.12 on the h1 binary). h1 is ahead on every seed.**

| judge | seed | ctl | h1 | h1 − ctl |
|---|---|---|---|---|
| SF18 | 349311 | 67.0% | 68.8% | +1.8 pp |
| SF18 | 349312 | 67.0% | 71.2% | +4.2 |
| SF18 | 349313 | 74.2% | 76.6% | +2.4 |
| SF1.1 | 349411 | 61.2% | 62.6% | +1.4 |
| SF1.1 | 349412 | 57.8% | (58.6%, 249 / 250 games) | not counted |
| SF1.1 | 349413 | 58.8% | 63.2% | +4.4 |
| **pooled** (5 seeds, 1,250 / 1,250 g) | | 65.6% | 68.5% | **+2.84 pp ± 3.21, z +1.73** |
| SF18 (3 seeds) | | 69.4% | 72.2% | +2.80 ± 4.06, z +1.35 |
| SF1.1 (2 seeds) | | 60.0% | 62.9% | +2.90 ± 5.15, z +1.10 |

- About +22 Elo at these score levels (~7.9 Elo per pp near 67%); gen 7.12's judges read +1.6 pp (≈ +11). The outside gain
  is about 0.55 of h1's self-play gain (gen 7.12: about 0.5).
- **One game hung:** s11 seed 349412 h1, game 175 (ours White) never finished. The other 249 finished by ~20:16; the leg
  watchdog interrupted at 20:31 (cost ~20 min). No SF1.1 crash log and no new WSL crash dump. The same shape as the 11-22
  SF1.1 hang (ours White; SF1.1 searched past its 320k-node limit; SEARCH-DEFECT-REGISTER #289), so most likely SF1.1, but
  this queue's watchdog took no process snapshot, so which engine stalled is not proved. Our binary has played every
  fixed-node judge leg since #280 without a hang, h1's included. The queue counts complete legs only, so the SF1.1 read is
  2 seeds (as in #289). A replay of that one leg stays available if a later read needs it.
- **Ship rule: PASSED.** Self-play lower 95% > 0 (H +31.3, C +19.7); SF18 z +1.35 > −1; SF1.1 +2.90 pp, not negative; pooled
  z +1.73. The ship waits for the owner's yes; the install runs after #350 (which plays the production binary) under
  q351.pause.
- **🚀 SHIPPED AS GEN 7.13 (12-16 22:57, the owner's yes ~22:10; #352):** bench 254 / 20,379,868 / EBF 3.677, every gate
  equal, pinned time 0.955 vs gen 7.12 (11 of 11). OPTIMIZATION_LOG 12-16. #351 (H2) then started on gen 7.13; #353 reads
  the mechanism profile and runs either H2's follow-up or h1's per-part check.

## 11. H2's screen and games, queue #351 (written 12-16 ~17:00 while #349's leg C played; waits for #350; log `E:\chess_data\q351.log`)

Base = h1 by knobs on both sides (`HIST_H1=7,STATSCORE_OFFSET=2952,STATSCORE_DIVISOR=4779`), so the queue does not depend on
h1's install. Arms: **cf1** = `CONT_FORM=1,CF_W2=0,CF_W4=0,CF_W6=0` (the 1-ply piece × to key alone) and **cf** = `CONT_FORM=1`
(plies 2, 4 and 6 at 50% of ply 1 in ordering, ply 2 in the statScore at `STATSCORE_CONT2_W 1`). Each arm's statScore
constants are re-fitted to its own profile by #348's rule, the profile taken under h1's constants. (Under cf1 the statScore's
ply-2 read sees only own-move blocks, which nothing writes when `CF_W2 0`, so it adds 0.)

- **Builds:** plain `chess_engine_uci_h2`, probe `_h2v` (`-DSV2_RFP_VERIFY`), and `_h2asan` (address sanitizer; the H2 code's
  first real build, and the 12-14 review found an out-of-bounds read class). ASan runs the base first: a report there is
  production's search, reported and not blamed on H2; a report in an arm with a clean base aborts the queue.
- **Gates:** h2 default == production (gen 7.12, or gen 7.13 = h1 if installed first); h2 + h1's knobs == 254 / 20,379,868;
  cf1 and cf move the engine and differ.
- **Reads:** bench, first-move cutoffs, the late-mover probe, pinned time ×7 (h1 / cf1 / cf rotating), the equal-work ladder
  for cf1 and cf (h1's = #348's read).

**Registered (12-16, before any build):**

| read | cf (the reach) | cf1 (the key alone) |
|---|---|---|
| bench nodes vs h1 | −8 … +6% | −4 … +4% |
| first-move cutoffs vs h1 | +0.2 … +1.5 points | −0.5 … +0.5 |
| pinned time / h1 | 0.93 … 1.05 | 0.96 … 1.01 (the 3 MB table) |
| WAC − h1 per budget | −6 … +6 | −5 … +5 |
| late movers, not improving | 0 … 15% lower | — |
| games vs h1, 10+0.1, 2,000 g | centre +6, band −6 … +18 | centre +2, band −8 … +12 |

**Rules:** cf → games unless WAC sum < −10, solved < 246 or time / h1 > 1.08; cf1 → games unless WAC sum < −10, solved < 246
or time / h1 > 1.05. Leg F (cf, seeds 351001+) then leg K (cf1, 351101+). Their reading (C, the judges) is a later queue.

### 11a. Results (#351 ran 12-16 22:58 to 12-17 10:23; on gen 7.13, so h1 = production)

**Screen (all gates equal; ASan 0 reports on h1, cf1 and cf).** cf's statScore re-fit to 3374 / 5461; cf1's profile equalled h1's,
so it kept 2952 / 4779.

| read | registered cf | cf | registered cf1 | cf1 |
|---|---|---|---|---|
| bench nodes vs h1 (live, before the re-fit) | −8 … +6% | −0.96% (after the re-fit +0.07%, 253 / 20,394,312) | −4 … +4% | −2.64% (258 / 19,842,794) |
| first-move cutoffs vs h1 (90.67%) | +0.2 … +1.5 | 90.74% (+0.07, under the band) | −0.5 … +0.5 | 90.90% (+0.23) |
| pinned time / h1, ×7 rotating | 0.93 … 1.05 | 1.006 | 0.96 … 1.01 | 0.953 (faster in 6 of 7) |
| WAC − h1 at 25k / 100k / 249k | −6 … +6 | −2 +2 −6 (sum −6) | −5 … +5 | −1 +5 +4 (sum +8) |
| STS − h1 (resolves only to ±150) | — | −16 −43 +8 (sum −51) | — | −43 −27 −42 (sum −112) |
| late movers, not improving (raised alpha) | 0 … 15% lower | LMP band 0.37 vs 0.37; reduced 0.10 vs 0.10 (0%) | — | 0.35 vs 0.37; 0.09 vs 0.10 |

Both arms passed their rules into games.

**Games, 10+0.1, 2,000 g each vs h1 (gen 7.13):**

| leg | arm | result | Elo (95%) | pentanomial | depth | nps | registered |
|---|---|---|---|---|---|---|---|
| F | cf | +604 −562 =834, 51.0% | **+7.3 (−4.2 … +18.8)** | [69, 253, 331, 261, 86] | 13.5 vs 13.5 | 1,545,094 vs 1,553,282 (−0.5%) | +6 (−6 … +18) |
| K | cf1 | +571 −564 =865, 50.2% | **+1.2 (−9.8 … +12.2)** | [79, 215, 389, 254, 63] | 13.6 vs 13.6 | 1,565,502 vs 1,565,006 (0.0%) | +2 (−8 … +12) |

**Reading.** Both centres landed on their registered centres and neither resolves. H2 reshapes a continuation signal that
already works. h1, by contrast, made history learn at all. Its effect, if real, is below what 2,000 games resolve (about ±11
at 95%). One observation does not fit: cf1's 4.7% pinned-bench speed (−2.6% nodes plus the 3 MB table) did not appear in play.
Nodes per move (350,744 vs 350,731) and nps were equal, so the bench speed lead did not carry into games. It is unmeasured
whether the 134 MB tables' cache cost differs between a bench and a match with two engines on the box.

**Status: PARKED, not rejected** (`JUDGING-SEARCH-IDEAS.md`: never drop an idea early). `CONT_FORM` stays in the code, default
off. **Re-test triggers:**
- (a) The block-3 tune, or any retune of the quiet-ordering weights: cf's reach (plies 2 / 4 / 6) is the form most likely
  to gain once `CF_W*` are tuned rather than set at Stockfish's half.
- (b) A move to more threads or longer time controls. A 3 MB table instead of two 134 MB ones should matter more when
  caches are shared.
- (c) Whenever S3 builds the staged picker: re-read cf against the new ordering.

A later read should pool more games (4,000+) or use the 40+0.4 venue, where history has more nodes to learn from. #353 does
not take step 2 (neither lower bound > 0), so it goes to h1's per-part check.

## 12. h1's mechanism profile, queue #353 step 1 (2026-12-17 10:24-10:41; log `E:\chess_data\q353.log`)

The owner asked (12-16) to see what a search ship changes beyond EBF and NPS. Tool: `-DSV2_ORDER_PROBE` with
`diagnostics/_order_profile.py` (DIAGNOSTICS-TOOLKIT). Gen 7.13 vs gen 7.12 (`HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683`)
on one probe build; its gates were equal (default 254 / 20,379,868, switches off 253 / 21,484,635, profile on == default).
**Cold** = the 300-position bench, tables fresh, the same positions for both. **Warm** = 100 games gen 7.13 vs gen 7.12 at
250,000 nodes a move (+34 −30 =36), each engine process dumping its counts at quit (3 per arm). Warm counts come from
each arm's own positions, so the position mix differs between arms. The counts run to millions, so the shares carry little
sampling noise; the position mix is the larger caveat.

**Registered (12-16, before the build) vs measured, gen 7.13 − gen 7.12:**

| read | registered | cold | warm |
|---|---|---|---|
| first move decides a cut node | +0.5 … +3 points | 90.7 vs 89.6 (**+1.1**) | 89.4 vs 87.7 (**+1.7**) |
| a cutting history quiet is the first quiet searched | +2 … +10 points | 74.1 vs 71.7 (**+2.4**) | 77.8 vs 73.1 (**+4.7**) |
| statScore samples near zero (\|s\| < 1024) | far lower | 66.9% vs 98.9% | 27.6% vs 89.7% |
| every difference larger warm than cold | — | — | yes, for all three rows above and the late movers |

All four held.

**What else the profile shows (warm unless marked):**
- **Cut nodes** search fewer moves before the cut: 1.25 / 1.22 / 1.12 vs 1.29 / 1.26 / 1.15 at rd 1-2 / 3-5 / 6+ (about −3%);
  quiets before the cut 0.65 vs 0.69 at rd 1-2. The first-move gain is largest shallow (rd 1-2 +1.8, rd 3-5 +1.3, rd 6+ +0.5).
  The cutting move's class moves a little from killers (22.6% vs 23.7%) to counters (6.2 vs 5.7) and history quiets (17.1 vs 16.4).
- **Exact nodes** (raised alpha, no cut): the best move is first about as often (66.3% vs 65.6%), but a best history quiet
  is the first quiet searched more often (58.2% vs 55.5%). Moves searched at rd 3-5: 13.48 vs 14.05; at fail-low rd 3-5:
  8.75 vs 8.98.
- **Late movers raise alpha less often although more of them are reduced:**

  | late movers raising alpha | gen 7.13 | gen 7.12 |
  |---|---|---|
  | LMP band, not improving | 1.1% | 1.3% |
  | LMP band, improving | 2.0% | 2.3% |
  | reduced (LMR), not improving | 0.2% | 0.3% |
  | reduced (LMR), improving | 0.7% | 0.8% |

  Cold, all four rates are equal at 0.1% resolution.
- **The largest change is the reduction, not the order.** Warm, gen 7.13 reduces 1.19 moves per node that runs the move
  loop against gen 7.12's 1.00 (221.6 M vs 182.0 M over 185.5 M vs 182.5 M nodes): **+20%**. Cold it is 1.22 vs 1.19. The
  statScore spread warm is −10,240 / −1,700 / +12,636 against gen 7.12's 0 / 0 / +3,420.
  - **Reading (from the formula, NOT tested):** the reduction moves by (s − OFFSET) × 1024 / DIVISOR / 1024 plies, clamped to ±2
    (`STATSCORE_CLAMP`, `LMR_FRAC 2`). Both gens give a zero-history quiet −0.62 ply (more reduction), because #348's rule kept
    the ratio. Gen 7.12 left 90% of quiets there and sent the few with history straight to the ±2 clamp (+3,420 → +4.4, clamped).
    Gen 7.13's median quiet (−1,700) gets −0.97, and the tails are graded up to ±2.
  - **The likely link:** more moves whose base reduction rounded to 0 now round to 1, and the reduced set is the right one,
    since late movers raise alpha less often.
  - **The test:** the reduction distribution by statScore bucket, one of the profile gaps (below).

**What it means.** The ordering gains are real but modest (1-5 points). They are the visible half. The bigger mechanism is
that history became a graded signal for the reduction. Before, the reduction saw almost nothing; now it sees a spread.
That fits the games' +0.7 ply at equal nodes (+42.6 Elo). The cold screen (#348) predicted +4 because the effect needs warm
tables: cold, the reduced count barely moved.

**Profile gaps** (the next probe build): the reduction applied, by statScore bucket and depth; per-rule pruning counts (LMP,
futility, history pruning, SEE); EBF by depth. **The mechanism-profile rule** (memory `search-ships-get-a-mechanism-profile`):
run cold AND warm at every search ship; cold alone would have missed most of h1.

### 12a. h1's per-part check, queue #353 step 2 (2026-12-17 10:49 to 12-18 10:19; gaming holds 14:34-18:19 and 21:32-00:12)

Each arm is gen 7.13 with one `HIST_H1` bit off and the statScore scaling re-fitted by #348's rule, 2,000 g at 10+0.1 UHO
against gen 7.13. nb2's profile was zero-width (P2.5 = P50 = P97.5 = 0), so it kept gen 7.12's 683 / 422 (the 12-17 fix).
nb4 and nb1 took the re-fit 4437 / 2741, about 7% below the shipped 4779 / 2952: a small confound in both.

| arm | bit off | games | score | Elo (95%) | pentanomial | registered | depth vs ctl, equal nodes |
|---|---|---|---|---|---|---|---|
| nb2 | 2, the depth-linear capped bonus | 2,001 (+469 −761 =771) | 42.7% | **−51.1** (−62.6 … −39.7) | [138, 272, 374, 176, 40] | −20, band −40 … 0 | 12.3 vs 13.1 (nps −3.1%) |
| nb4 | 4, per-search aging | 2,000 (+555 −588 =857) | 49.2% | −5.7 (−17.1 … +5.7) | [94, 224, 373, 239, 70] | −6, band −20 … +8 | 13.2 vs 13.3 |
| nb1 | 1, gravity + credit only on a raised bound | 2,000 (+576 −589 =835) | 49.7% | −2.3 (−13.7 … +9.1) | [77, 255, 353, 234, 81] | −6, band −20 … +8 | 13.4 vs 13.4 |

Box time 23.6 h (16.6 h timed self-play). 0 warnings, disconnects or time losses in any leg.

**What it shows.**
- **Bit 2 carries h1.** Without it the tables stay flat, as in gen 7.12, and the depth gain disappears: −0.8 ply at equal
  nodes, against h1's +0.7 over gen 7.12 (§10). Chained across runs (indicative only), nb2 sits about 8 below gen 7.12,
  so bits 1 and 4 without bit 2 may cost a little; no leg measured that directly. The registration under-predicted it, as
  #348's cold screen did for h1 itself: both priced the ordering, and §12 shows the larger effect is the reduction.
- **Bits 4 and 1 are unresolved, and neither is positive.** nb4 landed on its registered centre; nb1 is 4 above its centre.
  Removing either one gains nothing measurable. They keep the reference forms (gravity, per-search aging), so they stay.

**Decision:** h1 stays as shipped, all three bits. Nothing here is a ship.

**What it changes downstream.**
- **The bonus constants are the lever** (`HIST_BONUS_C1` / `HIST_BONUS_C0` / `HIST_BONUS_CAP`, set once, never tuned): they
  go to the block-3 / end-tuning list, with the statScore re-fit alongside, since that scaling follows the table spread.
- **Consumers of history now read a signal.** #355's history pruning and LMP exemption (§13) get their first fair test.
- **Re-read bits 1 and 4** if a later change moves the table spread: another aging scheme, H2 re-tested (§11a), or a
  re-tune of the bonus.

## 13. H3 / H4 on gen 7.13, queue #355 (designed 12-17 ~12:45 on the owner's "yes go ahead with item 1"; waits for #353)

**Why now.** §12 found that gen 7.13 turned history into a graded signal (warm statScore near-zero share 28% against 90%), and
that the late movers it leaves are safer (raised-alpha rates 10-25% lower). The consumers that failed or never fired on a
flat table deserve their first real read:
- **History pruning** (`ENABLE_HIST_PRUNE`) was INERT when built: it prunes on negative history, which the tables never
  held before the malus (OPTIMIZATION_LOG 07-26). They stayed near zero until gen 7.13. It has never had a fair test.

**Built 12-17** (code only, during #353's games; the first compile is #355's build, its gate).

| knob | what it does | default |
|---|---|---|
| `HIST_PRUNE_FORM` | what history pruning and the LMP history exemption read: 0 = the butterfly entry (as built); 1 = `quiet_history_sum`, the butterfly + 1-ply + 2-ply continuation sum the reduction's statScore adds (same weights, no offset) | 0 |
| `CAPHIST_QUIET_MALUS` | G1: when a quiet move cuts, the captures searched before it take the capture-history malus (`capture_malus_on_quiet_cut`, the size a capture cut gives) | 0 |
| (fix) `ageHistoryPerSearch` | the victim-keyed capture table (`CAPTURE_HIST_VICTIM`, G2) now ages per search with the others. Under gen 7.13's `HIST_H1` bit 4 it was never aged (the node-count halving is off). Production does not use the table, so this is byte-identical | — |

**Arms** (all against gen 7.13 on one binary):
- **hp** = `ENABLE_HIST_PRUNE=1,HIST_PRUNE_FORM=1,HIST_PRUNE_COEF=3000`, rd 1-4. The 3000 is Stockfish's −4107 × depth,
  scaled by range (memory `convert-reference-constants-by-positional-scale-not-by-the-pawn`): three ±16,384 tables against
  SF's two ±30,000 and one ±8,192, about 6% of the range per ply.
- **hpx** = hp + `ENABLE_LMP_HIST_EXEMPT=1,LMP_HIST_EXEMPT=12000`. This is the pair (memory
  `guard-rescues-aggression-but-knobs-are-chaotic`: test the prune and its exemption together). 12000 ≈ the summed
  history's warm P97.5 in §12.
- **cap** = `CAPHIST_QUIET_MALUS=1,CAPTURE_HIST_VICTIM=1`, G1 + G2, one capture-history arm. Both parts change only the
  capture table, so they stay readable as one bundle.
- **lmp1** = `LMP_BASE=1`, late-move pruning one move earlier at every depth (the margin re-fit §12 suggests; gen 7.11
  tuned it to 2 on flat history).
- **Screen-only:** hpb (the old butterfly form on today's tables), cmal and cvic (cap's parts).

**Registered (12-17, before any build):**

| arm | nodes vs gen 7.13 | time / base | WAC − base per budget | other | games, 10+0.1, 2,000 g |
|---|---|---|---|---|---|
| hp | −3 … −12% | 0.90 … 1.00 | −5 … +5 | history prunes 5-50% of the LMP prunes, at every rd 1-4; first-move cutoffs ±0.3 | as hpx |
| hpx | hp's +0 … +4% | — | — | — | centre +6, band −8 … +20 |
| cap | −1 … −6% | 0.95 … 1.01 | −5 … +5 | first-move cutoffs +0 … +0.6 | centre +3, band −8 … +14 |
| lmp1 | −2 … −6% | 0.95 … 1.00 | −6 … +2 | — | centre +3, band −9 … +15 |
| hpb | moves the engine now; −1 … −8% | — | — | — | — |

**Rules.**
- **The pruning pair:** hpx → games unless WAC sum < −10, solved < 246 or time > 1.02 (a pruning arm must not be
  slower); if hpx fails and hp passes, hp plays.
- **cap** → games unless WAC < −10, solved < 246 or time > 1.05.
- **lmp1** → games under the pruning bar (1.02).
- **Legs:** P (pruning, seeds 355001+), C (cap, 355101+), L (lmp1, 355201+), each 2,000 g at 10+0.1 UHO vs gen 7.13.
  Each resolves about ±11, so a part worth under ~10 reads unresolved.
- **A gain** (95% lower bound > 0) goes to 40+0.4 and the judges in a later queue, then to the owner.

## 14. hp + cap together, queue #357 (2026-12-19 / 20): +5.5, unresolved, PARKED

#355 read the parts at 2,000 games each: hp +6.4 (95% −5.1 … +18.0), cap +8.9 (−2.4 … +20.1), lmp1 −1.4. hp and cap use separate
tables, so #357 played them as one bundle on gen 7.13:
`ENABLE_HIST_PRUNE=1,HIST_PRUNE_FORM=1,HIST_PRUNE_COEF=3000,CAPHIST_QUIET_MALUS=1,CAPTURE_HIST_VICTIM=1`.

- **Screen:** bench 259 / 19,876,299 (−2.47% nodes), pinned time 0.989 (faster in 5 of 7), equal-work ladder WAC sum +1, STS sum +114
  (inside STS300's ±150).
- **Games, 10+0.1 UHO, seeds 357001-357021, read once at the end:** 4,001 g +1185 −1123 =1693, 50.8%, **+5.5 (95% −2.5 … +13.5)**,
  pentanomial [149, 463, 732, 488, 168]. Registered centre +9, band −4 … +22: inside, below the centre. Depth 13.5 on both sides, nodes
  a move 341,383 vs 343,272, nps −0.6%. 0 warnings, stalls or time forfeits.
- **Verdict: unresolved, leaning up** (about 1.35 standard errors). The rule asked for a lower bound above 0, so there is no 40+0.4
  leg and no judges. The parts' own reads are not extra evidence to pool with it: hp and cap were chosen because they read well.
- **Not extended on purpose.** Adding games because the first read leaned up would bias the answer. Resolving +5.5 takes about 8,500
  games (some 23 hours); the singular package has more to say for that time.

**Parked, with triggers:**
1. Block 3 of the tune: `HIST_PRUNE_COEF` goes in as a lever (it has a continuous scale and was played at one borrowed value).
2. A ship that changes the late movers or the history scale (the singular package, C4's `SV2_HIST_ALLNODE_GATE`): re-bench the bundle
   on the new base, then play it as one arm on fresh seeds.
