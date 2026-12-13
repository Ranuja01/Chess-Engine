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
  predictions registered in it.
