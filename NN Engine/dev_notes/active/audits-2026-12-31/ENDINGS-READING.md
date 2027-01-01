# Light endings: what strong hand-written engines do that we do not (reading, 2027-01-01)

## Summary
- Sources read, nothing built or run. Ours: `eval_v2.cpp`, `search_v2.cpp`, `search_engine.cpp/.h` at the shipped preset (gen 7.15). References: Stockfish 11 and
  1.5.1, Ethereal 12.50, Weiss 2.0, Berserk 4.5.1, Texel 1.07, Koivisto 4.0 (the last release without a network folder).
- **The largest find is in the search, not the evaluation: our null move is switched off in almost every light ending.** `isUnsafeForNullMovePruning`
  (`search_engine.cpp`) refuses it when the side to move has no queen and fewer than seven men besides the king, pawns counted. King, rook and four pawns is five
  men: no null move. All seven reference versions allow it whenever the mover has one piece. This fits the depth table of `WHO-SAW-IT-FIRST.md` row by row
  (lead +3/+4 with pieces on, +2 at phase 5-8, 0 with a rook each). `SEARCH-V2.md` describes the rule as "not for a side with only pawns", which is not what runs.
- Second: in the lightest endings (pawns only, one or two minors, a single rook on the board) every reduced move gets one fixed target ply read from the
  iteration depth, 12 from iteration 14 on. Our "depth 21 to 25" there is a first-move line with side moves cut at ply 12. Known and parked (`FIX_LMR_EG`, -19.8 in
  October on the old search); what is new is that it makes our depth numbers in those rows not comparable, and that it was never tested together with a null move.
- Evaluation: the one thing every reference has and we lack is a pull that still acts at two to four leader pawns (we are at 0.95 / 1.0 / 1.0 / 1.0 for 1 / 2 / 3 / 4
  pawns; Stockfish 11 at 0.67 / 0.78 / 0.89 / 1.0; Weiss and Berserk at 0.62 / 0.72 / 0.80 / 0.875). Known (the pawn ramp, level in games, parked for the retune).
  Not known before: Texel's "stale pawn" factor, and Stockfish's rook-ending rules (`KRPKR`, `KRPPKRP`), which answer "rook endings 73%" directly.
- Speed: by our own midgame profile the evaluation is about a third of the time, so even a free evaluation cannot give Stockfish's 2.3 times. The part that does
  not shrink is mostly outside the evaluation (inference, section 4). Inside it, king safety runs all its channels for both kings in every rook ending, where its
  result is zero unless 702 units are reached.
- Least sure: how often the null-move rule actually bites in games (no count was possible today), and everything about speed outside the evaluation.

Grades as in the folder's README: SEEN, LIKELY (the unchecked link is named), IDEA. "guess" marks every size.

---

## 1. The table: mechanism, who has it, ours

Sources, by file and function: **SF11** `stockfish/src/sf_11/src/`: `evaluate.cpp` (`scale_factor`, `value`), `endgame.cpp` (`Endgames::Endgames`), `search.cpp` (`search`,
`qsearch`). **SF1.5.1** `sf_1.5.1/src/search.cpp` (`search`, `extension`, `ok_to_do_nullmove`), `material.cpp`. **Eth** `ethereal/src/V12.50/src/evaluate.c`
(`evaluateScaleFactor`, `evaluateComplexity`, `evaluateKings`), `search.c`. **Weiss** `weiss/src/v2.0/src/evaluate.c` (`ScaleFactor`), `search.c`. **Bers**
`berserk/src/4.5.1/src/eval.c` (`Scale`, `Complexity`), `endgame.c`, `search.c`. **Texel** `texel/src/1.07/texellib/src/evaluate.cpp` (`evalPos`, `kingSafety`),
`endGameEval.cpp`, `search.cpp`. **Koi** `koivisto/src/v4.0/src_files/search.cpp`. Ours: the function is named in each row.
No commit message was read, so the column "worth" holds only what our own records say; the references' own gains are not in their release trees.

### A. Evaluation
| # | mechanism | who has it | ours |
|---|---|---|---|
| A1 | scale by the leader's pawn count, acting up to 4 or more pawns | SF11 `min(64, 36 + 7p)/64`; Weiss, Bers `(128 - (8-p)^2)/128`; not Eth, not Texel | **another form**: `win_scale_adjust` f = 64 - 37 + 34p, clamped at 64: 27/64 at no pawn, 61/64 at one, full from two. The ramp to 4 pawns: **tried**, level (#363), parked for the retune |
| A2 | a "can this be won" term on the endgame leg (pawns, both wings, pawn ending, offset) | SF11 `initiative`, Eth `evaluateComplexity`, Bers `Complexity` | **built, off** (`WIN_V2`, `win_adjust`); damp-only form -5.9 +-19.9 alone (#124), parked |
| A3 | opposite bishops, pure | SF11 22/64, Eth 64/128, Weiss 64/128, Bers 64/128 | **have** (`POT_V2_WIN_OCB -80`), but the one-minor cell lifts it again; the repair is queued (#372) |
| A4 | opposite bishops with other pieces | SF11 `36 + 2p`, Eth 96/128 with a rook each, 106/128 with a knight each | **built, off** (`POT_V2_WIN_OCBX`), parked 10-31 with the other caps |
| A5 | fifty-move fade | SF11 (one step per four plies past 12), Texel `halfMoveFactor` (ten steps) | **queued** (#372) |
| A6 | rook-ending knowledge: rook and pawn against rook, rook and two pawns against rook and pawn | SF11 `KRPKR`, `KRPPKRP` (also `KRKP`, `KRPKB`); SF1.5.1 has the same family; Texel `krpkrTable.cpp`, `krkpTable.cpp` | **do not have it.** Our only rook rule is `POT_V2_WIN_ROOKE` (one wing, at most a pawn up, defender's king at its pawns), off |
| A7 | bishop-ending knowledge: bishop and pawn against bishop or knight, wrong rook pawn | SF11 `KBPKB`, `KBPPKB`, `KBPKN`, `KBPsK` | wrong bishop **queued** (#372), lone minor **have** (gen 7.10); same-bishop blockade rules **do not have** |
| A8 | leader's pawns that cannot advance scale the score down | Texel only: `stalePawnFactor` in `evalPos`, indexed by the number of files with such pawns | **do not have it.** Nearest: E1 "the leader cannot create a passer", parked 11-10 for want of a venue |
| A9 | lone queen against several pieces scaled down; lone piece with three or more extra pawns scaled **up** | Eth `SCALE_LONE_QUEEN 88`, `SCALE_LARGE_PAWN_ADV 144` | first **built, off** (`POT_V2_WIN_QNOQ`); second **do not have** |
| A10 | king danger dropped or skipped when little can attack | Texel `kingSafety` returns 0 at non-pawn material <= 2 x (R + B); Eth skips unless attackers > 1 - enemy queens | **another form**: always computed; no queen costs 252 units and the onset 450, endgame weight 66% (`ks_units`, preset in `search_engine.cpp`) |
| A11 | specialised endings found through a material hash, one probe | SF11 `material.cpp` `probe`, 17 endings; SF1.5.1 the same design | **another form**: `draw_class`, exact KPK, `mopup_value_mp`, tested in line at the start of `placement_and_piece_eval_v2`; a material cache for the Kaufman value only |

### B. Search rules that read phase, material or piece count
| # | mechanism | who has it | ours |
|---|---|---|---|
| B1 | null move allowed with any one piece | SF11 (`pos.non_pawn_material(us)`, verified at depth >= 13), SF1.5.1 (`ok_to_do_nullmove`, verified at depth >= 6), Eth, Bers, Koi; Texel (a piece and a pawn); Weiss (`nonPawnCount > (depth > 8)`: one piece to depth 8, two above) | **do not have it**: refused below seven men without a queen, below four with one, and with pawns only (`isUnsafeForNullMovePruning`, `NULL_NPM_GUARD 2`). Section 2 |
| B2 | no move-count, history or futility pruning when the mover has only pawns | SF11 (step 13), Texel (`lmpOk`, reverse futility `mtrlOk`) | **built, off** (`PE_PRUNE_GATE`); closed 10-15, it did not move the pawn-ending bias |
| B3 | passed pawn push extended | SF11 (killer move, advanced, passed), SF1.5.1 (every passed pawn move, and every push to the 7th) | **built, off** (`PE_PASSER_EXT`), closed with B2 |
| B4 | the capture that empties the board extended | SF1.5.1 `PawnEndgameExtension`, Texel ("going into pawn endgame"), SF11 "last captures" (a piece taken while non-pawn material <= two rooks) | **do not have it** (`search_v2.cpp` extends checks, single replies, the singular move) |
| B5 | reductions that read material | none of the seven | **ours alone**: `lmr_phase_scale` (1.5 to 2.25), and the fixed table for the lightest endings. Section 3 |
| B6 | quiescence: no futility for an advanced pawn push; no delta pruning when it would leave a side with pawns only | SF11 `qsearch`; Texel `quiesce` | not read in ours (`DELTA_MARGIN 1500` is flat; whether a material guard exists was not checked) |
| B7 | lazy evaluation margin that falls with material | SF11 `value`: `LazyThreshold + non_pawn_material / 64` | **another form**: `LAZY_V2_M 1500` with the parent's positional part, 3000 without, flat in material |

### C. Speed with an empty board
| # | mechanism | who has it | ours |
|---|---|---|---|
| C1 | every evaluation term is a loop over pieces; nothing has a fixed cost per king | all | king safety, shelter, pawnless flank and king protector run once per king whatever is left (section 4) |
| C2 | whole-evaluation cache and pawn-king cache | Eth (`getCachedEvaluation`, `pkentry`), Texel (`evalHash`, pawn hash), SF11 (pawn hash with the shelter per king square) | **have** (eval cache, `PAWN_HASH 1`, shelter memo `ksb_legs_memo`) |
| C3 | king danger skipped by rule in endings | Texel, Eth (A10) | do not have; a result-identical form may exist (section 4, S1) |
| C4 | a known ending returns before any term is computed | SF11 (`me->specialized_eval_exists()`), Bers `EvaluateMaterialOnlyEndgame` | **have** for our classes (`draw_class`, tier 2b, mop-up all return early) |

---

## 2. The null move is off in nearly every light ending (SEEN)

**Where.** `search_engine.cpp`, `isUnsafeForNullMovePruning`; called from `search_v2.cpp` `negamax` in the null-move gate
(`... && !currently_in_check && !isUnsafeForNullMovePruning(current_state) && ...`). Shipped `NULL_NPM_GUARD = 2` (the gen 6.5 preset line in `search_engine.cpp`).

```
int pieceNum = __builtin_popcountll(current_state.occupied_colour[current_state.turn]) - 1;
const bool legacy_unsafe = ((current_state.occupied_colour[current_state.turn] & current_state.queens) == 0)
                               ? (pieceNum < 7) : (pieceNum < 4);
...
unsafe = pe_pawns_only(current_state);
if (Config::NULL_NPM_GUARD == 2) unsafe = unsafe || legacy_unsafe;
```

**What it does.** `pieceNum` is every man of the side to move except the king, pawns included. Mode 2 keeps this old count and adds "pawns only". So:

| side to move has | men | null move |
|---|---|---|
| rook + 4 pawns | 5 | refused |
| rook + 5 pawns | 6 | refused |
| rook + 6 pawns | 7 | allowed |
| rook + minor + 4 pawns | 6 | refused |
| rook + minor + 5 pawns | 7 | allowed |
| two rooks + 4 pawns | 6 | refused |
| bishop + 6 pawns | 7 | allowed |
| queen + 2 pawns | 3 | refused |
| queen + rook + 2 pawns | 4 | allowed |

Example: `8/5pk1/6p1/7p/7P/6P1/r4PK1/1R6 w - - 0 1`, three pawns and a rook each. Neither side ever gets a null move, at any depth. Stockfish 1.5.1 and 11, Ethereal,
Weiss, Berserk, Texel and Koivisto all try it here.

**Why it matters.** The null move is the largest single source of depth in every one of these engines. `WHO-SAW-IT-FIRST.md` section 6 has our depth lead over the
old Stockfish versions at +3 and +4 with phase 9 to 24, +2 at phase 5 to 8, 0 at phase 3 to 4 (a rook each), -2 at phase 1 to 2. That report noted that phase 3 to 8
"already has the common reduction rule and loses the lead too", so the reduction switch could not be the whole reason. The men count explains exactly that band: at
phase 5 to 8 some positions still have seven men, with a rook each and four or five pawns none has. (Inference: the match is by rows of a table, not a measurement.)

**Why the rule is there, and whether the reason holds.** The rule is the first version's zugzwang guard (the commented-out lines above it show an older material
form). The notes say only that it "counted pawns as pieces (K+7P was null-moved)", which mode 2 repaired by adding the pawns-only test
(`SEARCH-DEFECT-REGISTER-2026-11-18.md`, gen 6.5 row). The other half, that it refuses positions with a rook and few pawns, was written down once, in
`archive/search/research-2026-10-22/SEARCH-AUDIT-PRUNING.md` (item G5: mode 1 "also enables null move in K+R+P-type low-material endings, where it is refused
today ... mode 1 only paired with verification"). Mode 1 had played -1.4 +-17.9 in self-play (#90, October, the old search, ordinary openings, no verification).
Since then: the search was rebuilt, the three measurements of 12-31 point at light endings, and `SEARCH-V2.md` row "null move" now reads "not for a side with only
pawns", so the count rule has dropped out of the current description. Zugzwang with a rook on the board is rare; the reason holds for pawn endings and for a lone
minor with blocked pawns, not for rook endings. A level result at ordinary openings with a +-18 bar says nothing about endings: they are a small part of such games.

**What suits us.** The switch is already there: `NULL_NPM_GUARD = 3` refuses only below `NULL_NPM_MIN` of non-pawn material (5000 = a rook allowed, a lone minor
refused), never played. Weiss's form is the other candidate (one piece is enough at low depth, two are asked for above depth 8). Neither has a verification search;
our null block has none either (read: `search_v2.cpp` `negamax` from the gate to the cut; LIKELY, the lines after the mate clamp were not read to the end).

**Tried to refute.** (1) Is the function bypassed in search v2? No: it is in the gate. (2) Does mode 2 replace the count? No: `unsafe || legacy_unsafe`.
(3) Does another rule give the depth back? Reverse futility runs (remaining depth 1 to 6) and needs no material; it cannot stand in for the null move above 6.
(4) Could the count be of all men on the board? No: `occupied_colour[turn]`, one side. Not refuted.

**Cheapest check.** No engine needed: over the 1,200 games of `E:\chess_data\r366\`, count our searched positions by stage and whether the mover passes the rule
(`who_saw_it_first.py` already walks them). Prediction: under 10% refused at phase 9 and above, over 80% at phase 3 to 4. If the refused share does not rise where
the depth lead falls, this finding is wrong as an explanation. Then, on a free machine: `eg60` at fixed depth with `NULL_NPM_GUARD` 2 against 3 (nodes and time to
depth, and whether any of the 60 flips to worse); then games from rook-ending and light-ending starts.
**Size (guess):** one to two plies in rook endings; +5 to +20 on light-ending starts, +2 to +8 in ordinary games.

---

## 3. Is there a reason besides speed that our depth falls behind? Yes, two

### 3.1 The null move: section 2.

### 3.2 The lightest endings run a fixed-target reduction, so their depth is not the same thing (SEEN as code, LIKELY as effect)
`search_engine.cpp`, `lmr_phase_scale` returns 0 at `phase_score >= 117` (no more than two phase units on the board: pawns only, one or two minors in all, a single
rook) and `reduced_search_depth` then does `return base;`, with `base = depth_reduction(depth_limit)`. `FIX_LMR_EG` is 0. By `S5-PRUNING-AUDIT-2026-11-13.md` section
1.3 the table is d - 1 to depth 9, 8 at 10, d - 2 for 11 to 13 and **12 for every iteration from 14 up** (`search_engine.h`: the `STANDARD` and `LONG_FORMAT` presets hold the same
table; the other two were not read). So at iteration 22 a late move at ply 3 is
searched to ply 12 (ten plies off), and a late move at ply 12 or deeper gets a target at or below its own ply. Move number and remaining depth play no part.
The null move's own target comes from the same table (`negamax`: `reduced_depth = depth_reduction(depth_limit) - NULLMOVE_EXTRA ...`), in the positions where it is
allowed at all.

What follows (inference): in phase 1 to 2 our printed depth of 21 to 25 is a line of first moves with nearly everything else stopping at ply 12, while Stockfish's
23 to 26 is a log-product tree with extensions for passed pawns. "We see the result 3.6 plies late with few pieces" is what such a tree gives when the deciding
quiet move is not first in its list.

**Why it is so, and whether the reason holds.** The comment in `search_engine.h` at `FIX_LMR_EG` calls it "the original". The common rule at scale 250 lost
-19.8 +-12.5 on critical endgame starts (#120, October); the register reads that as "a productive bug" and says: test reducing **less**, not more. Two things changed:
the search around it (corrections, singular, the history forms, the 16-byte table), and the finding of section 2. In October both arms ran without a null move in
most of these positions, so the fixed table was doing the null move's work of thinning the tree; the common rule alone reduces less near the root (a log product
gives 3 to 4 plies, not 10) and so lost depth. That is a reason for the old result which no longer holds once the null move is on (inference; it is also a
prediction that can fail).
**Still open, not checked by me:** which moves are exempt from the reduction at these nodes, and how the history terms shift the fixed target.

### 3.3 Rules that are *not* weaker in endings (checked, so nobody looks again)
Reverse futility, razoring, move-count pruning, futility, SEE pruning, ProbCut, the singular test and IIR do not read material (`search_v2.cpp` `negamax`,
`score_move`; only `PE_PRUNE_GATE`, off, would). The horizon rule for endgame roots (`use_q_precautions`) acts only while the iteration is below 6
(`QPREC_MIN_TARGET`). The history decay interval is set by phase at the root (`search_engine.cpp`, 150,000 and 200,000 in endings against the base): a learning
rate, not a depth rule. With phase 3 to 8 the reductions are the common product times 2.0 / 2.25, slightly **less** reduction than in the middlegame.

### 3.4 What the references add in endings that we lack
Extensions (B3, B4). They make their printed depth worth more than ours per ply: Stockfish 1.5.1 extends every passed pawn move, every push to the 7th and the
capture into a pawn ending. Our passed-pawn extension was judged on the pawn-ending bias of a static set, not on games (closed 10-15). Low priority until 3.1 and
3.2 are settled: extensions cost depth elsewhere.

---

## 4. Speed: what a position with king, rook and four pawns a side pays for

**First, where the time cannot be.** `OPTIMIZATION_LOG.md` (the profile of 2026-11-03, gen 6.5, 40 midgame positions): the evaluation is 35.3% of the search, king safety 9.4% (27% of the
evaluation, before `KS_FAST` took about a third off it). If the evaluation cost nothing at all in a rook ending the engine would be 1.54 times as fast; we
measure 1.65, Stockfish 2.3. So most of our gain already comes from outside the evaluation, and the missing part must too (inference from one profile of an older
generation; the shares may have moved). **The speed profile of a rook ending beside a middlegame, which `WHO-SAW-IT-FIRST.md` asks for, is the real instrument**;
the list below is what the code shows without it.

| # | work done with K+R+4P each | code | result-identical removal? |
|---|---|---|---|
| S1 | **All king-safety channels for both kings.** `ks_units` calls `ks_channels` with `full` true (the shipped `KS_V2_ADJ_INST`, `UNSAFE`, `FLANK_ATT`, `KNIGHT_DEF`, `CONTEST_*` are non-zero): contest planes over the zone, the attacker loop, weak squares, three ray lookups for checks, unsafe checks, flank counts. Then `if (!ch.enemy_queen) u -= KS_V2_NO_QUEEN` (252) and `u -= KS_V2_ONSET` (450); `return u > 0 ? u : 0`. With a lone enemy rook (weight 31) the 702 units must come from weak zone squares (78 each), attacked ring squares (49 each) and a safe rook check (249) | `eval_v2.cpp` `ks_units`, `ks_channels`; preset in `search_engine.cpp` (FULL KS TUNE step 2) | **Yes in principle, by an upper bound**: before `ks_channels`, bound the units from `att.all & zone`, `att.all & ring`, the flank count and the piece types present; if the bound is not above 702 (450 with a queen), return 0. Provable against `KS_VERIFY`'s pattern (compute both, abort on a difference). First count how often both results are 0 in endings |
| S2 | **The material scale recomputed for every reduced move**: three popcounts, an integer division, then a double multiply and conversion (`red * 2.0 / scale`), although material is fixed within a node. Both callers take the board **by value** (about 110 bytes) | `search_engine.cpp` `lmr_phase_scale`, `reduced_search_depth(..., BoardState current_state)`, `isUnsafeForNullMovePruning(BoardState current_state)`; called per late move from `search_v2.cpp` `score_move` | **Yes**: one scale per node, passed in; `const BoardState &`. LIKELY small: the compiler may already drop the copies where it inlines |
| S3 | **The middlegame legs of three king blocks, times a weight of 3 to 6 in 256**: shelter and storm, pawnless flank, king protector, each for both sides (`c3_block_mp` blends after both legs are fetched) | `eval_v2.cpp` `c3_block_mp`, `ksb_side`, `kfl_side`, `kprot_side` | **No saving**: both legs come from one lookup (the shelter is memoised). Listed so that nobody chases it |
| S4 | **Draw class, tier 2b and mop-up tests before anything else** | `placement_and_piece_eval_v2`, `draw_class`, `mopup_value_mp` | Already cheap: `draw_class` leaves at more than two men, mop-up at any pawn. Nothing to remove |
| S5 | **Per-node work that does not depend on the pieces** (not read in detail): the board copy at node entry (`BoardState current_state = state_history.back()`), the time and node-limit tests, the move-list cache lookup, the table probe, the correction lookups, the history updates at a cut | `search_v2.cpp` `negamax` | Unknown. This is where the profile has to look: with few pieces a node's moves and evaluation shrink and these do not |
| S6 | **A lazy margin that does not fall with material** (B7): 1500 / 3000 millipawns in a position whose positional terms are smaller than a middlegame's | `placement_and_piece_eval_v2`, the lazy exit | **Not result-identical** (an IDEA): Stockfish 11 adds material / 64 to its threshold, so its exit is easiest in endings |

Already reported in `EVAL-CODE-AUDIT.md` F11 and not repeated: the pawn-entry copy, `std::lround` per passer, the second magic lookup per x-ray attacker.

**Cheapest check for S1:** a counter in a probe build: per evaluation with no queens, were both `ks_units` zero? **Refuted if** under half are. **Size (guess):** king
safety is a fifth to a quarter of the evaluation; if 70% of endgame calls are skipped, 3 to 5% of engine time in endings, nothing in the middlegame.

---

## 5. Evaluation: what is left after what is already queued

Not repeated here: the fifty-move fade, the wrong bishop, the opposite-bishop cell (queued, #372); the class cells that scale up at trades, the pawnless leader at
42% and the passer's king distance (`EVAL-CODE-AUDIT.md` F3, F5, F4); the ramp (parked register, "Scale on the eg leg + pawn ramp").

**5.1 Our scale ends at two pawns; every reference with a scale runs to four or more (SEEN, known).** `win_scale_adjust`: `f = 64 + POT_V2_WIN_BASE (-37) +
POT_V2_WIN_SP (34) * sp`, clamped at 64. The score reading gives rook endings 73% and few pieces 67% of a middlegame score's worth; Weiss and Berserk sit at 72 to
87% for two to four leader pawns, Stockfish 11 at 78 to 100%. The ramp played level (#363) and waits for the retune. One thing to add to that row: Berserk
applies its scale to the **whole** blended score and Weiss and Stockfish to the endgame leg; ours multiplies the whole total by (256 - phase) / 256 of the
factor, which is the endgame-leg form. No difference in light endings.

**5.2 Rook endings have no knowledge of their own (SEEN).** Stockfish's two scaling functions cover the commonest drawn rook endings: `KRPKR` (the defender's king
in front of the pawn: third-rank defence and the back-rank cases, rook pawns) and `KRPPKRP` (two connected pawns against one with the king in front). Texel
carries generated tables for rook and pawn against rook. Ours reads rook and pawn against rook at 61/64 of a pawn-up score with a passer bonus on top.
`POT_V2_WIN_ROOKE` (Stockfish 15's one-wing rule) is the only rook rule and is off. This is narrow (one or two pawns left), so by the project's own rule it must
be judged where it fires: the tablebase tool that checked the wrong bishop (`_draw_oracle.py`) can check a rook-and-pawn rule the same way, with no engine.

**5.3 Texel's stale pawns (IDEA; the one that suits this engine).** `evalPos`: after everything else, `score = score * stalePawnFactor[nStale] / 128`, where
`nStale` counts the leader's files holding pawns that cannot move forward without being lost (`computeStalePawns`, in the pawn hash). It is a statement about
**potential**: a lead whose pawns are fixed is worth less. That is the same question as our parked E1 ("the leader cannot create a passer"), which found no venue
as a yes/no detector on pawn endings. As a graded factor on all endings it has a venue: the score reading itself. `score_vs_result.py` can split the existing
rows by the count of the leader's blocked pawns, with no engine. **Refuted if** the worth of a score does not fall with that count inside one material class.

**5.4 King danger in endings (IDEA, weak).** Texel and Ethereal drop it; we keep it at 66% weight behind a bar of 702 units. Where it passes the bar without
queens it pays for weak squares and a rook check near a king that is mostly an active king. No evidence either way; S1's counter also tells how often it is non-zero.

---

## 6. Next steps, cheapest first (at most eight)

| # | step | cost | refuted if | size (guess) | test together with |
|---|---|---|---|---|---|
| 1 | **Count the null-move refusals by stage** in the 1,200 rating games (section 2) | a script over PGNs, no engine | the refused share does not rise where the depth lead falls | decides whether 2 is worth games | nothing |
| 2 | **`NULL_NPM_GUARD=3`** (`NULL_NPM_MIN` 5000, then 3250) against 2: `eg60` and rook-ending positions at fixed depth, then games from light-ending starts, then ordinary games | one switch, already built | time to depth does not fall by a fifth in rook endings, or the light-ending starts read below zero | +5 to +20 on those starts, +2 to +8 overall, one to two plies | a verification search or Weiss's depth form as the second arm; the outside judges, since the old Stockfish versions are exactly who out-searches us there |
| 3 | **`FIX_LMR_EG=250` again, in a 2 x 2 with step 2** (null on/off x fixed table/common rule), on pawnless-piece light endings and on pawn endings separately | games on endgame starts | the common rule still loses with the null move on | unknown sign; the October -19.8 is the prior | step 2 by design; never alone again |
| 4 | **Counter: king safety zero in queenless evaluations** (S1), then the bounded skip behind a verify switch | a probe build, one bench | under half are zero | 3 to 5% of time in endings | nothing; result-identical |
| 5 | **Profile a rook ending beside a middlegame** (cycles per node by block) | one profiler run each | the evaluation's share is not below the middlegame's 35% | names the rest of the 1.65 against 2.3 | S2 goes in with whatever it finds |
| 6 | **Split the score reading by the leader's blocked pawns** (5.3) | a script, no engine | no fall in worth with the count | a factor for the retune, +0 to +5 | the ramp and the fade: all three pull the same scores down, fit them together or the sum overshoots |
| 7 | **A rook-and-pawn-against-rook rule checked against the tablebase** (5.2), ours in form: the defender's king on or next to the pawn's path ahead of it | the draw oracle, no engine | more than 2% of positions the rule calls drawn are won | narrow: +0 to +3, mostly on rook-ending starts | #372's two endings, by the hygiene rule |
| 8 | **The capture that empties the board, extended one ply** (B4) | a small search change | nodes rise more than 3% on the bench without a gain on endgame starts | +0 to +5 | after 2 and 3; it spends the depth they buy |

What is **not** on the list: copying Stockfish's initiative term (tried in its damp form, level), the endgame caps (parked with numbers), a pruning gate for
pawn-only movers (closed). The order puts the search first because sections 2 and 3 name a cause that our own depth table already shows, while the evaluation
items all wait for the retune anyway.

---

## 7. Dropped or refuted, one line each
- "Search v2 bypasses the old null-move guard": no, the gate calls it.
- "Reverse futility or razoring is switched off in endings": no material test in either.
- "`use_q_precautions` takes static leaves all through an endgame search": only while the iteration depth is below 6.
- "The draw-class and mop-up tests cost every evaluation": two or three bit tests before they leave.
- "The three king blocks waste their middlegame legs in endings": both legs come from one lookup.
- "Our scale is applied to the whole score where others use the endgame leg": it carries (256 - phase) / 256, the same thing in effect.
- "Ethereal has a pawn-count scale": it does not at 12.50; it has the complexity term and class factors.
- "Stockfish 11 skips king danger without a queen": it does not (that gate is Ethereal's); Stockfish computes it and applies a threshold.
- "Reductions scaled by material are a reference idea we tuned badly": no reference has them; they are ours.
- "The 1.65 against 2.3 is the evaluation's fault": it cannot be more than part, by the profile arithmetic in section 4.

## 8. Not read, so not claimed
Quiescence in ours (B6), the move generator's cost with few pieces, the exempt moves of the fixed-target reduction, the lines of the null block after the mate
clamp, commit messages of any reference (so no "worth" figures of theirs), Weiss's and Koivisto's evaluation beyond the scale, Berserk 4.5.1's `Complexity` body.
