# Evaluation code audit: `eval_v2.cpp` at the shipped settings (2026-12-31)

## Summary
- Read from start to end: `eval_v2.cpp` (5,578 lines), `eval_v2.h`, `ship_tables_v5.h` (gen 7 tables), the shipped preset in `search_engine.cpp`, the eval cache in
  `get_board_evaluation`. Nothing was built or run; every number below is a hand trace from the code and the compiled tables.
- **No sign, colour, index, overflow or leg-mix error was found** (list of what was checked: section 9). The mistakes that exist are of the kind the mirror test cannot see:
  table cells and rules that are wrong the same way for both colours.
- Eleven findings are kept. The three worth most: (1) losing the right to castle with the king in the centre costs almost nothing statically, and the king's
  middlegame table stops punishing a king from the 5th rank on; (2) king danger subtracts 450 units before its curve, so a one-piece attack reads zero; (3) the
  endgame class cells multiply the whole score by 1.25 and 2.0 at trades, and a pure opposite-bishop ending with four leader pawns is scaled UP by 25%.
- Queenless endings: every term sits at its endgame leg (phase 3 to 6 of 256) and nothing lowers the sum once the leader has two pawns. At 4 against 4 on two wings the
  references' pulls are small too, so the missing scale alone does not explain half a pawn. My candidates: the passer's king-distance term (blind to a blockade),
  threats at full endgame weight (never fitted), and the class cells reached by trades inside the tree.
- Caches: the pawn hash, the material cache and the eval cache key each cover what their values depend on.
- Cost: nothing large is plain from the code; three small items.

Shipped settings used throughout (`V2_PRESET=shipped`, `V2_SHIP_GEN 7`): `C1_V2_FIT 1`, `CONN_V2 1`, `KSB_V2 1`, `KFL_V2 1`, `KPROT_V2 1`, `PX_V2 1`,
`KAUF_V2_FORM 3`, `PST_V2_TAPERED 2`, threats mg 50 / eg 100, `POT_V2_WIN 1` (BASE -37, SP 34, OCB -80, PAWNEND 64, ONEMINOR 16, LONEMINOR -64, CAP_LAST 1),
`MOPUP_V2 100`, `LAZY_V2 7`, `PAWN_HASH 1`, `EVAL_MAT_CACHE 1`, `EVAL_FAST 31`, `KS_FAST 1`. Off: `KS_V2_SHELTER_K`, `KSB_V2_CASTLE`, `WIN_V2`, `POT_V2_RACE`,
`POT_V2_WIN_OCBX / ROOKE / QNOQ`, `MCL_V2`, `TIER2_V2_MAG`, `PASSER_V2_PATH_PCT`, space, rook files, tempo, `EVAL_V2_PAIR`.

Grades: SEEN = the code shows it and the path runs as shipped. LIKELY = one link unchecked (named). IDEA = not a mistake. "guess" marks every size.

---

## 1. Findings, in order of worth

### F1. A king that loses castling in the centre pays almost nothing; the king's middlegame table runs out at the 5th rank (LIKELY)
**Where.** `V2_PST_SHIP7[5][0]` (king, middlegame) in `ship_tables_v5.h`; `ksb_cells`; `trap_rook_units`; `kfl_cells`. All run in every middlegame.

**What the code holds.** King middlegame table, White's view, files a-d (e-h mirror), millipawns:
```
rank 1:  582  708  280  408      rank 5:  -42  -95 -169 -265
rank 2:  430  426   92  -44      rank 6:    5  -86 -119 -138
rank 3:  -22   25  -25 -406      rank 7:  -86  -72  -89 -116
rank 4: -171  -78 -206 -425      rank 8:  -51  -58  -91 -110
```
Three things follow.
1. **d1 = e1 = 408, and castling rights are read by one term only.** `c.castling_rights` is read in `placement_detect` (trapped rook: 1 unit with rights, 2
   without; fitted value -138 mg per unit, a third of SF11's 406) and in `ksb_side` under `KSB_V2_CASTLE`, which is off. So "may still castle" and "never will"
   differ by at most 138 per boxed rook.
2. **From the 5th rank on the table gets better again.** e4 -425, e5 -265, e6 -138, e8 -110; h6 and a6 are +5, above h3. These cells have almost no
   middlegame positions behind them, so the fit left them near its prior. Stockfish 11's king table falls with every rank (d/e file: 198, 179, 120, 98, 70,
   31, 33, -1 in its units; e4 to e6 is another -0.52 pawn, ours is +0.29).
3. **c1 = f1 = 280, below e1.** The table is tied by file, so a king castled long (c1) shares a cell with a king pushed to f1. Castling long moves the
   king from 408 to 280 (-128); Stockfish 11 ties the same way but its c1 (271) is above e1 (198).

The other king terms do not fill the gap. `ksb_cells` looks only at pawns at or AHEAD of the king (`own & fm & ahead`), so a king on its 4th rank or beyond
usually has no cell at all, which is the zero reference, the same as a king with open files. `kfl_cells` middlegame values for the nearest own pawn are -119
(distance 2), -97, -35, -6 (5 or more): the further the king walks from its pawns, the smaller the charge. `ks_channels` counts flank attacks inside the
king's own five ranks only (`camp`), as SF does, so for a king on its 6th rank they are counted where the king is not.

**Position (the register's own case).** Deep Blue - Kasparov 1997 game 6, `r1b1kb1r/pp1nq1p1/2p1pn1p/8/3P4/3B1N2/PPP2PPP/R1BQ1RK1 w kq - 0 10`, then
10.Bg6+ Kd8. Black's static cost of being driven to d8 with queens on, term by term:
- king table: e8 and d8 both read 408: **0**.
- shelter and storm: e8 = 109 (e6) + 34 + 27 = 170; d8 = 85 (c6) + 109 (e6) + 27 + 34 = 255: **+85 for Black**.
- trapped rook: at e8 the h8 rook has 3 area squares, 1 unit (-138); at d8 the a8 rook has 2, rights gone, 2 units (-276): **-138**.
- KS-A units for the king on d8: one attacker (Bg6 on e8), one attacked ring square, no weak square: about 250 raw, under the onset of 450: **0**.
- nearest own pawn: distance 2 both times: 0.
Sum: **-53 millipawns**. The register records ours +0.31 against SF11 +2.12 in the line that follows, and SF11's static trace gives king safety +1.03 and
rooks -0.49 there.

**What goes wrong.** The search is offered Kd8-type positions at no static price, and a king hunted up the board (games 58, 70) is scored better with each
step past the 4th rank unless pieces are attacking its 3x3 zone at that moment.

**Tried to refute.** The KS-A zone does follow the king, and for game 58 (`r4kr1/pp1b1p1Q/8/3pPp2/q4P1P/P1pK4/6P1/R1B2B1R w - - 3 20`, king on d3) I trace 1,109
units after the onset = 3.6 pawns of danger, so a king under direct fire is seen (then capped, F2). What is not seen is the king that is merely exposed. The
unchecked link: how few positions the rank 5-8 cells had in the fit, and whether the tuned search punishes such kings quickly enough to make the cells harmless.

**Cheapest check.** (a) Count, in the gen 7 fit rows, positions per king cell at phase above 128: if ranks 5-8 hold under 0.1% of rows the cells are
prior, not data. (b) `score_vs_result.py` already carries the labels "king in the centre, cannot castle" and "king off its two home ranks": this finding
predicts both come out too high for that side, the second more than the first. (c) A fixed-depth test on the three register positions with the king table's
ranks 5-8 set to the rank-4 value (a `PST_V2_FILE` with those 32 numbers changed): the moves 8.Nxe6 / 16...not Nxf5 / 27.Rc1 should come earlier.
**Size.** 3 to 8 Elo, guess; larger against opponents that sacrifice.

### F2. King danger subtracts its onset before the curve, so the first 450 units are worth nothing (LIKELY)
**Where.** `ks_units` and `ks_danger_mp`; runs for both kings in every full eval.
```
u -= Config::KS_V2_ONSET;            // 450
return u > 0 ? u : 0;
...
return MAX * uu / (uu + hh);         // MAX 5315, HALF 772
```
Stockfish 11 tests a threshold and then squares the WHOLE number (`if (kingDanger > 100) score -= make_score(kingDanger * kingDanger / 4096, ...)`). Ours
removes 450 first and squares the rest. Raw units to millipawns: 450 gives 0, 511 gives 33, 600 gives 193, 700 gives 504, 847 gives 1,112, 1,000 gives 1,789.

**Position.** Game 60, `5rk1/4bppp/p7/1p1pp1P1/6B1/2R1BP2/3QK2P/1q6 w - - 2 27`, White king on e2, Black queen on b1. Traced: one attacker 61, one weak
square 78, four attacked ring squares 196, ring instances -56, flank attacks 14 squares +294 and -73, contest +11: **511 raw, 61 after the onset, 33
millipawns.** The record has ours -0.03 and SF11 -1.42 for this king; the trace reproduces the -0.03.

**What goes wrong.** A queen alone on the back rank of an uncovered king reads as no danger at all. The flat part is followed by a very steep part: one safe
check appearing (247 units) moves 600 to 847 raw, which is +0.9 pawn. So sibling positions that differ by one covered square leap by most of a pawn (section 3).
Two fitted channels make the top flatter as well: `KS_V2_FLANK_ATT2 -3` peaks at 28 attacked flank squares and falls after (40 squares give 54 units
less than 28), and `KS_V2_BLOCKERS -20` lowers the danger for every pinned piece in front of the king (SF adds 98).

**Tried to refute.** The onset was kept at 450 "by design" while the weights were fitted around it (config page: "Onset kept 450"), so the fit may have
sized the other channels to the dead zone; the attack constants were last fitted on 10-03 and the shelter, king table, KFL and KPROT cells were refitted twice
around them since (`KING_SAFETY_MODEL.md` section V). That is the unchecked link: a joint refit could move the onset a little or a lot. The saturation at
`KS_V2_MAX` is known and not reported here.

**Cheapest check.** The trust log of queue #371 writes 44 king-safety counts and an open-window search value per sampled node. Bin the nodes by raw units
(scored units + 450 where positive; rebuild the raw sum from the counts where the score is 0) and read the search-minus-static residual for the king's side
in the bins 0-200, 200-450, 450-700. A residual that grows inside 200-450 is this finding; flat means the dead zone is harmless.
**Size.** 2 to 6 Elo, guess, mostly together with F1 in a king-safety refit.

### F3. The endgame class cells scale the whole score up at trades, and a pure opposite-bishop ending with four leader pawns gets +25% (SEEN)
**Where.** `win_scale_adjust`; runs in every full eval, acts through `(256 - phase256)`.
```
int f = 64 + BASE(-37) + SP(34) * sp + OCB(-80) * ocb ...
if (npm == 0){ f += PAWNEND(64); fmax = 64 + 64; }
else if (!(c.rooks | c.queens) && wmin <= 1 && bmin <= 1){ f += ONEMINOR(16); fmax = 64 + 16; }
...
if (f > fmax) f = fmax;      total += total * (256 - phase) * (f - 64) / (256 * 64)
```
Factor on the score at phase 0, by the leader's pawn count `sp`:

| class | sp 0 | 1 | 2 | 3 | 4+ |
|---|---|---|---|---|---|
| rooks or queens on the board | 0.42 | 0.95 | 1.00 | 1.00 | 1.00 |
| no rook or queen, at most one minor each (not opposite bishops) | 0.67 (0 if lone minor) | 1.20 | 1.25 | 1.25 | 1.25 |
| **pure opposite bishops** (same class, OCB -80) | 0 | 0 | 0.48 | **1.02** | **1.25** |
| pawn ending | 1.42 | 1.95 | 2.00 | 2.00 | 2.00 |

**Known already:** the one-minor cell is static-miscalibrated (parked register), the 2x ceiling can amplify a false edge in a drawn pawn ending (E1 row), the
scale is inert from two pawns (pawn cap, level in games, parked). **New here:**
1. **Opposite bishops.** The shipping note of 09-30 says the OCB scale returns to 1.0 at four pawns. The one-minor cell of 10-19 fires in the same class
   (one bishop each is "at most one minor each") and lifts the ceiling to 80, so the common opposite-bishop ending is now scaled up. Example:
   `8/5pk1/4p1p1/3bP2p/3P3P/4B1P1/5PK1/8 w - - 0 1` (5 pawns against 4, blocked, drawn): the pawn-up score is multiplied by 1.25. Stockfish 11 uses 22/64 =
   0.34 whatever the pawn count, Ethereal 12.50 and Weiss 2.0 use 0.5. One pawn traded (leader 3 to 2) then halves it: 1.02 to 0.48.
2. **The ladder.** From a rook-and-minor ending the same features read 1.00, then 1.25 once the rooks are off, then 2.00 once the minors are off. The
   leader chooses the trades, so leaf scores in a queenless ending can sit well above the root's own static without any new feature. This is one mechanism
   in the code that fits "more hopeful deeper in the tree than at the root".

**Tried to refute.** Pawn endings are more decisive and the cell was fitted (own pawn rows d10 error 170 to 76), so 2.0 may be right on average; the claim is
only that the step is applied to the whole score, including king-activity and structure edges at equal pawns, and that no reference steps by more than
Ethereal's 144/128. For opposite bishops I found no guard: `ocb` is computed before the cell and the class test does not exclude it.

**Cheapest check.** Static, one process per setting, no games: (a) 200 pure opposite-bishop positions with 3+ leader pawns from our own match games, SF18
WDL as label: shipped against `POT_V2_WIN_ONEMINOR=0` (then the factor is 0.48 / 1.0 / 1.0). (b) For the ladder: re-search the recorded positions of games
64 and 68 (moves 23 and 18-21) with `POT_V2_WIN_PAWNEND=0,POT_V2_WIN_ONEMINOR=0`; if the root score falls by 0.3 or more the cells carry the excess.
**Size.** Opposite bishops 1 to 3 Elo (rare class, half points), the ladder unknown; guess.

### F4. A passer's king-distance bonus ignores a blockade and the pieces on the board (IDEA, a suspect for game 64)
**Where.** `passer_value_mp`, C1 path; runs for every passed or candidate pawn on its 4th rank or beyond.
```
if (stop >= 0 && stop < 64)
    feg += lround((ps_kdist(theirK, stop) * c1_kd[ci][0] + ps_kdist(ourK, stop) * c1_kd[ci][1]) * w);   // 23.95, -12.70; w = 5r - 13
```
On the 7th rank w = 17: an enemy king 5 or more squares away is worth 23.95 x 5 x 17 = **2,036** endgame millipawns, on top of the rank value 1,141 and the
pawn table. A rook standing on the stop square takes off 108 (`PX_BLK_HEAVY`, rank 7). So a 7th-rank passer blockaded for good by a rook, with the enemy king on
the other wing, still reads about 3 pawns above a plain pawn. Stockfish 11 has the same distance term, but there the free path is the larger part (35 x w =
2.8 pawns on the 7th) and the blockade removes it; ours removes 0.7.

**State.** Game 64 from move 44: Black's pawn on a2, White's rook on a1, rooks and two minors each; SF18 0.00, ours +0.47 to +1.10 for Black.

**Cheapest check.** `fen_term_dump.py` on game 64's positions 44-50: read `v2_passers` + `v2_pxpass`. Registered guess: they hold 2.5 pawns or more for the a2
pawn wherever White's king is four or more files away. If so, test the distance term multiplied by a blockade cell in the retune.
**Size.** Decides single games; 1 to 3 Elo, guess.

### F5. A leader without pawns keeps 42% of its lead however large the lead is (SEEN)
**Where.** `win_scale_adjust`: `f = 64 - 37 + 34 * sp`, no test of the size of the lead. Stockfish 11's rule (material.cpp) applies only when the pawnless leader
is ahead by at most a bishop; Ethereal scales only the lone minor.

**States.** K+R against K+P: (5135 - 1000) x 0.42 = **+1.7**; the rook takes the pawn and `mopup_value_mp` returns about **+5.5**. K+Q against K+R: +2.0.
Q+P against R: 5,782 x 0.95 = +5.5; the pawn falls and it reads +2.0. K+R+R against K+R: +2.2.

**What goes wrong.** Won endings read low, and the leader's last pawn is priced at more than half the total, so the engine prefers keeping that pawn to winning
a piece (R+P against B+P: taking the bishop for the pawn moves +1.69 to +1.74).
**Tried to refute.** These endings are few and the search converts them anyway (mop-up 30/30). The harm is in the steps, and in labels for a later network.
**Cheapest check.** Static over tablebase positions of KRvKP, KQvKR, KRRvKR (the `_draw_oracle.py` method): share of tablebase wins read under +2.5.
Then a cap condition "lead at most a minor" on `BASE`. **Size.** Under 1 Elo, guess.

### F6. One safe check square is paid twice when two piece types can use it (SEEN)
**Where.** `ks_channels`:
```
ch.chk_r = rookRays & safe & att.by[ROOK];
ch.chk_q = (rookRays | bishopRays) & safe & att.by[QUEEN];
ch.chk_b = bishopRays & safe & att.by[BISHOP];
```
Stockfish 11, which this block follows, counts a queen check only on squares where no rook check exists and which our queen does not defend
(`& ~attackedBy[Us][QUEEN] & ~rookChecks`), and a bishop check only where no queen check exists. Ours pays 249 + 247 for one square open to rook and queen,
247 + 155 for queen and bishop. In the game 58 position b5 is such a square (queen and bishop). With F2's steep curve 155 units are up to 0.5 pawn.
**Tried to refute.** The four weights were fitted with this overlap in the counts, so on average it is absorbed; it is wrong only case by case.
**Cheapest check.** From the trust log's per-type safe-check counts: how often every safe square of one type is also a safe square of a dearer type. Under 3%
of firing nodes: leave it. **Size.** Under 1 Elo, guess.

### F7. Isolated pawns that are blocked or held are also counted backward; the backward endgame value is a bonus (IDEA)
**Where.** `build_pawn_entry`: `e.backward[s] = own & ~rear_nb & (e.blocked[s] | e.stop_held[s])`. An isolated pawn has no neighbour at all, so it passes the
`~rear_nb` test. `pawn_structure_mp` then adds the isolated cell and the backward cell. Stockfish 11 scores them as either-or (`else if`). Fitted values:
isolated -4 to -115 (endgame, by file), backward **-29 mg, +26 eg**, weak-unopposed -142 eg. The positive endgame value says the backward count is mostly
the rammed isolated pawns (a4 against a5), which are safe, not the true backward pawn. A real backward pawn on a half-open file gets +26 - 142; one that is
opposed gets +26.
**Cheapest check.** In the fit rows: share of backward-flagged pawns that are also isolated. If over a third, split the cell in the retune.
**Size.** Small; it sharpens "better structure" in endings. Guess.

### F8. Table cells with nothing behind them, outside the king table (SEEN as values, LIKELY as harm)
`V2_PST_SHIP7`: knight endgame b8/g8 = **+294**, the best knight square on the board (next d7 171); knight middlegame d8/e8 +237 against d1 -93; bishop
middlegame c8 -334; pawn endgame c-file by rank 2-7: -19, -49, -76, -52, -52, +346. `C1`: knight with 8 moves 97 eg, below 7 moves (164). `PX_BLK_KING` rank 4
+104 eg (a passer blocked by the enemy king is a bonus). Each is the fit's noise in a cell with few rows; a search will visit them.
**Cheapest check.** Rows per cell in the fit set (the same count as F1a). Cells under a floor of rows get tied to a neighbour in the retune.
**Size.** Under 1 Elo each, guess.

### F9. Magnitude knobs that no longer act at the shipped settings (SEEN, hygiene)
With `C1_V2_FIT 1` the compiled table names all 106 C1 parameters in both legs, and with `CONN_V2 1` all 102 connected cells. These knobs are then only
on/off switches or dead: `MOB_V2_MAG` (only "> 0"), `MOB_V2_EG_PCT`, `OUTPOST_V2_PCT`, `BADB_V2_PCT`, `BEHIND_V2_PCT`, `TRAPROOK_V2_PCT`, `WEAKQ_V2_PCT`
(only "!= 0"), `PS_V2_WEAKUNOPP_EG`, `PS_V2_DOUBLED_*`, `PS_V2_CONN_MAG / SUPPORT / EG_RATIO`, `PASSER_V2_CAND_PCT`, `PASSER_V2_KING_THEM / US`,
`PASSER_V2_MG_PCT` and `_EG_PCT` (the table holds passer mg values although `PASSER_V2_MG_PCT` is 0), `PST_V2_KING_EG_ONLY`. A tuning run or an A/B on any of
them reads byte-identical. The config page still lists their gen 4 values as "still set".
**Cheapest check.** One line per knob in the page: "gate only under C1". No engine work.

### F10. Kaufman cells make the same extra pawn dearer as pieces come off (IDEA, measured from the table)
`kaufman_mp` with `KAUF_SHIP7_*`: for a side one pawn up, a queen trade adds +179 (cells Q x own pawn -47, Q x their pawn +132), a rook pair +60, bishops +78,
knights +25; the pawn-by-pawn cell (23) prices the extra pawn at +207 with 5 against 4 and +69 with 2 against 1. So one extra pawn reads 1.00 + 0.12 in a
rook-and-knight ending at 5 against 4, and about 0.18 more right after the queens go. This is a fitted "trade when ahead" slope, not an error; it is listed
because it adds to F3's ladder in the same direction and game 68 read 0.6 too high directly after the queen trade.
**Cheapest check.** Part of the per-line dump in section 4.

### F11. Cost: three small items (SEEN)
1. `placement_and_piece_eval_v2`: `pe = c.ph->pe;` copies the 216-byte pawn entry on every pawn-hash hit. A pointer to the entry gives the same result.
2. `passer_value_mp`: per advanced passer, two double multiplications and `std::lround` (a library call). A table `[candidate][their distance][our
   distance][rank]` of 288 rounded integers gives the same value.
3. `ks_channels`: every enemy bishop or rook whose stored x-ray mask touches the zone gets a second magic lookup with plain occupancy, only because the
   attacker count is not x-ray (`KS_V2_ATT_XRAY 0`).
Nothing else is computed and thrown away: the lazy exit comes before the attack build, the pawn entry, king safety and the passer code, and after only the
census, the table sum and the cached Kaufman value. **Size.** Under 1% of eval time together, guess.

---

## 2. Terms that cannot act, act twice or cancel (item 2)
- **Cannot act:** F9's knobs. `reach_n` and `longdiag` are skipped by the `lean` flag (their percent is 0). `THREAT_V2_KING` never fires on a pawn
  (`& ~c.pawns`), where SF pays its king threat; a difference, not a mistake.
- **Twice, inside one fit (harmless by itself):** king distance to a passer's stop square is priced by `c1_kd` and by `PX_KD_US / _THEM / KD2`; a supported
  passer by the connected cell and `PX_PAWN_DEF`; the castled king by the king table and the shelter cells; every minor has exactly one `KPROT` cell, so
  those cells also hold part of the piece value (knight endgame -47 to -230).
- **Twice, NOT inside one fit:** a weak pawn attacked by a rook is charged as isolated / unopposed (fitted), as a threat (207 eg, +169 if undefended; threat
  weights are SF11's by the pawn, from a grid, never in the fit) and through both rooks' mobility (fitted). The register knows threats were not fitted; the
  point here is that the three meet on the same pawn in exactly the endings of section 4.
- **Twice by overlap:** F6 (check squares), F7 (isolated and backward).
- **Cancel:** `KS_V2_ADJ 49` per attacked ring square against `KS_V2_ADJ_INST -14` per attack on it; backward +26 eg against weak-unopposed -142.

## 3. Jumps (item 3), largest first
| # | step | one side | other side | size |
|---|---|---|---|---|
| 1 | defender's last man captured, pawnless leader (`BASE`, then `mopup_value_mp`) | K+R v K+P: +1.7; K+Q v K+P: +3.7 | K+R v K: about +5.5; K+Q v K: about +10.5 | 4 to 7 pawns |
| 2 | leader's last pawn gone (F5) | Q+P v R: +5.5 | Q v R: +2.0 | 58% of the total |
| 3 | lone minor's last pawn gone (`LONEMINOR`; true to the tablebase) | K+B+P v K+P: total x 1.2 | K+B v K+P: 0 | the whole total |
| 4 | last minors traded (F3) | B v N ending: total x 1.25 | pawn ending: total x 2.0 | +60% |
| 5 | pure opposite bishops, leader 3 pawns to 2 (F3) | x 1.02 | x 0.48 | half the total |
| 6 | one safe check square covered (F2, `if (ch.chk_q) u += 247`) | 847 raw units: 1.11 pawns | 600 raw: 0.19 | 0.9 pawn |
| 7 | rooks traded with one minor each (F3) | x 1.00 | x 1.25 | +25% |
| 8 | king steps off the wing that holds the pawns (`kfl_cells` cell 8, -424 eg; SF11 has the same, 0.45) | Kd3, pawns e-h | Kc3 | 0.42 pawn |
| 9 | queens traded a pawn up (F10) plus the phase step of 111/256 | | | +0.18 and all mg to eg shifts |

Phase itself is continuous (`build_context`), the piece values blend, and the scale is continuous where the leader changes (the total is near 0 there).

## 4. Queenless endings (item 4)
**The case.** Rook and minor each, 4 against 4. Non-pawn material 16,500 to 16,900 gives `phase256` 3 to 6: every term is 98% endgame leg.

**Which terms carry the score** (endgame values from `ship_tables_v5.h`):
- material: N 3205, B 3359, R 5135, P 1000, plus Kaufman: an extra pawn +0.12 at 5 against 4 (F10).
- structure (`pawn_structure_mp`): isolated -111 (a/h), -4 (b/g), -76 (c/f), -115 (d/e); unopposed weak pawn -142 more; doubled -260; backward +26.
- mobility (`mob_accumulate`): rook -397 (0 squares) to +952 (14), about 90 per square in the middle; bishop -308 to +406; knight -448 to +164.
- threats (`threats_mp`, 100%): rook on a weak pawn 207, +169 if it is undefended; minor on a weak pawn 150; "weak" includes a pawn defended once by a piece.
- passers: 156 / 139 / 254 / 330 / 727 / 1141 by rank, the king-distance term of F4, free stop and free path up to +288 and +295.
- king: endgame table -482 (corner) to +353; nearest own pawn at 5+ -202; pawnless wing -424. Placement: minor behind a pawn +165, knight outpost +157.
A side with "the better structure" (two unopposed isolated pawns against it, its rook tied to one of them, a more active king) reads about +1.2 with level material.

**What lowers it.** Nothing. `win_scale_adjust` gives f = 64 from two leader pawns. No initiative term (`WIN_V2` off), no fifty-move input, no
opposite-bishops-with-pieces rule, no one-wing rule (`POT_V2_WIN_ONEFLANK` 0).

**What the references do there** (read in `E:\chess_data\engines\histories`):
- Stockfish 11 `initiative`: 9 x passers + 11 x pawns + 9 x outflanking + 12 x infiltration + 21 x both wings + 51 x pawn ending - 43 x almost unwinnable - 100,
  added toward zero on the endgame leg. At 4 against 4 on two wings with the kings facing: about -25 units = **-0.12 pawn**. At 3 against 3 on one wing: -113 =
  **-0.53 pawn**. Then `scale_factor`: min(64, 36 + 7 x leader pawns), 36 + 2 x pawns with opposite bishops and any other pieces (44/64 at four pawns), minus
  one step per four plies of the fifty-move count beyond 12.
- Ethereal 12.50 `evaluateComplexity`: 8 x pawns + 82 x both wings + 76 x pawn ending - 157: -0.08 pawn at 8 pawns on two wings, -0.76 at 6 pawns on one. Scale
  96/128 for opposite bishops with a rook each.
- Weiss 2.0: (128 - (8 - p)^2) / 128 = 0.875 at four leader pawns. Berserk 3.2.1: no scale, only `isMaterialDraw`.

**What I think.** At 4 against 4 on two wings the references take 0.1 to 0.15 off, not 0.5 to 1.0, which agrees with the pawn cap playing level. So the
missing pull is not the main cause in this case; it becomes the cause with three pawns or one wing. The excess more likely sits in (a) F4 where a passer is
on the board (game 64), (b) threats and rook mobility paying for pressure on a pawn that is adequately defended (section 2), and (c) inside the tree, F3's
ladder and F10. One caution from the games themselves: in game 61 we were the defender and read the leader's edge too LOW; in 64 and 68 we were the leader
and read it too high. A symmetric evaluation cannot be hopeful "for us" in both, so part of what the three games share is search depth (in game 61 our root
static agreed with SF11's, and SF11 needed depth 18).

**How to check.** The register's own next step, now with predictions: dump our terms and SF11's trace along games 64 and 68 (`fen_term_dump.py`). Predicted:
in 64 the excess is in the passer rows (F4); in 68, directly after the queen trade, in threats + mobility + Kaufman, with SF11's initiative and scale rows
taking 0.1 to 0.3 off on its side. Then the re-search of F3(b). If neither holds, the cause is not in these terms.

## 5. The king in the centre or walked up the board (item 5)
| input | sees a king in the centre that cannot castle | sees a king on its 4th rank or beyond |
|---|---|---|
| king middlegame table | no: d1 = e1; castling long reads worse than staying (F1) | to the 4th rank yes (-0.4); from the 5th it improves (F1) |
| shelter and storm cells (`ksb_cells`) | partly: only the pawns in front; d/e files pay at most 138 per pawn, an open file is the zero reference | no: pawns behind the king are not read, no cell at all |
| castling rights | only through trapped-rook units, 138 per unit | - |
| nearest own pawn (`kfl_cells`, mg) | no change | the charge shrinks with distance (-119 to -6) |
| minors near the king (`kprot_counts`) | - | yes, weakly: up to about 0.17 per minor left behind |
| KS-A attackers, weak squares, checks | yes, when a piece attacks the 3x3 zone now, above the onset (F2) | yes, the zone follows the king |
| KS-A flank attacks | yes (files c-f) | only inside the king's own five ranks |
| pinned defenders | counted as full defenders (`KS_V2_PIN_DEF` off, parked) and each blocker lowers the units by 20 | same |
| shelter feeding the danger | no (`KS_V2_SHELTER_K` off, parked) | no |
| curve | zero under 450 raw units, capped at 5.3 pawns (known) | same |
One more point for whoever reads the comparisons in the register: our breakdown field `king_safety` holds KS-A only (`ks_mp`); the shelter is in
`v2_shelter`, the pawnless wing in `v2_kflank`. Stockfish's trace row "King safety" holds all of them. I could not check which of ours `fen_term_dump.py` adds up.

## 6. Caches (item 6)
- **Pawn hash** (`pawn_hash_probe`, `PawnHashEntry`): keyed and compared on both pawn sets exactly. It holds the pawn entry (pawns only, with
  `PS_V2_REAR_DOUBLED` inside), the structure legs (pawns and fitted cells only; the phase blend runs per position) and the shelter legs per side and king
  square (pawns, side, square). Castling is not in the key and is not needed while `KSB_V2_CASTLE` is 0; with it on the memo is still per square. Cleared in
  `v2_c3_init`. Complete.
- **Material cache** (`build_context`): key = all twelve counts, 5 bits each, compared exactly. It holds material, phase and Kaufman, each a function of the
  counts (the pair flag is "two or more bishops", a count). Complete.
- **Eval cache** (`eval_cache_key`): hash with side to move, castling rights and en passant. The eval reads the side to move only in `kpk_drawn` and castling
  only for the trapped rook; both are covered. Mate scores are not stored (`EVAL_CACHE_FORM 2`). The lazy positional part is stored beside the value and is
  dropped when it does not fit 16 bits. Complete. Not checked: whether a stored entry is verified by its full key (search audit).
- One side effect worth knowing: `g_v2_last_pos` (total minus the cheap part) includes the scale of F3. In a pawn ending the parent's "positional part"
  therefore contains one full copy of its cheap part. For a child with the same material the estimate comes out right; the spread of the estimate's error
  doubles there while the margin stays 1,500.

## 7. Held against the references
Only where a mistake shows: F1 (SF11 king table and trapped rook), F2 (SF11 threshold, not subtraction), F3 (opposite bishops: SF11 0.34, Ethereal and Weiss
0.5, ours 1.25), F5 (SF11 condition on the size of the lead), F6 (SF11 check de-duplication), F7 (SF11 either-or). Everything else that differs is by design
and not listed.

## 8. Refuted or harmless (one line each, so nobody repeats them)
- `pst_unpack` packing eg x 2^32 + mg: exact while each leg's sum stays inside 32 bits; it does.
- Black reads the tables at `sq ^ 56`; relative ranks, outpost ranks, low-rank masks, storm direction, lazy passer masks, flank camp: all mirrored correctly.
- `dv_light`, `PL_DARK_SQUARES`, the K+B+N corner in `mopup_value_mp`: colours agree (a1 dark).
- `ps_nfill` / `ps_sfill` directions in isolated, opposed, backward, doubled, candidate `rear`: correct.
- Table indices: `conn_cell` 0..95 and supporters 96..101; `ksb_cells` 0..55; `kfl_cells` 0..9; `PX` 0..50 with `ri` 0..3 and `KD2` only for rank 4-6;
  mobility counts cannot exceed 8 / 13 / 14 / 27; `c1_pass[..][..][r]` r 0..7. None runs out.
- Legs: every compiled table is loaded as `[leg][cell]` with leg 0 = middlegame; `c1_kd` is endgame only by design.
- Signs: king danger of the White king adds (Black-positive), Kaufman and the scale are antisymmetric, `kpk_drawn` reads `turn` correctly.
- `>> 8` on negative per-side sums (structure, shelter, PX): floors on both sides alike, so the mirror holds; bias under 1 millipawn.
- Overflow: `ks_danger_mp`, Kaufman, the scale use 64 bits where needed.
- King value 12,000 enters both material sums and cancels; it never enters `npm`.
- `ks_contest_planes` relies on pawns first and king last in the stored piece list; both build paths keep that order.
- Double pawn attacks in `build_side_attacks`: `dbl |= all & a` per pawn is right.
- Trapped rook on the king's own file counts on both wings (the file-mirror fix); same as SF for the king side.
- Rear pawn of a doubled pair earns no passer credit (`PS_V2_REAR_DOUBLED 2`) and cannot be a candidate.
- `draw_class`: the early exit above two non-king men comes before every case that needs fewer; K+P is decided by the exact bitbase.
- Lazy exit: taken after `draw_class` and the mop-up test, so a drawn class is never estimated; not cached.
- Pure-OCB discount "back to 1.0 at four pawns" before the one-minor cell: known at the ship of 09-30, reported here only for what the cell added.
- The scale acting on the blended total instead of the endgame leg: known (E8), exact at phase 0.

## 9. What was checked for item 1, and what could not be checked
Checked by reading: every blend site, every table load, every per-side loop for a colour parameter used one way only, every shift by rank or file, every
packed or narrowed integer, the three early returns. Result: section 8.

Could not check (no runs allowed, or outside the file):
- Every number is a hand trace; the game 60 trace matches the recorded -0.03, the others have no recorded value to match.
- How many fit rows stand behind the table cells of F1 and F8 (the fit set is not in the tree).
- Which fields `fen_term_dump.py` sums under "king safety" (section 5).
- The positions of games 64 and 68 were not traced term by term; F4 and section 4 give predictions instead.
- Whether the eval cache verifies its full key; the width of the cached value; how the search reads lazy estimates.
- `PAWN_MODEL.md` and `LAZY-EVAL.md` were read in part only; Texel 1.07 was not opened, Berserk 3.2.1 only for its scale.
- The `EVAL_V2_PAIR 1` path, the constant (non-C1) scorers and every parked block were read but not audited as shipped code, because they do not run.

## 10. Checked afterwards (the coordinator, 2026-12-31)
- **F1: the table is as quoted** (parsed from `ship_tables_v5.h`): e4 -425, e5 -265, e6 -138, e7 -116, e8 -110, and d1 = e1 = 408.
- **F2: the code is as quoted** (`u -= KS_V2_ONSET` before the curve). Whether it hurts is open; the trust log records what is needed.
- **F3: confirmed by hand from `win_scale_adjust`.** One bishop each on opposite colours, leader with 4 pawns: 64 - 37 + 136 - 80 + 16 = 99, held at 80 of 64, a factor of 1.25; with 3 pawns
  65 of 64. Without the one-minor cell the same cases read 1.00 and 0.77. Leaving opposite bishops out of that cell is a fix with one right form, so it can go by the hygiene rule.
- **F4 to F11** were not re-derived. They go where the report puts them: F4, F7, F8 and F10 into the retune, F5 and F6 with the next evaluation build, F9 into the config page.
- **Three of these can be read from results before anything is built:** `../SCORE-VS-RESULT-2026-12-31.md` carries `opposite bishops only`, `king in the centre, cannot castle` and
  `king off its two home ranks`. F1 and F3 predict all three come out too high for the side concerned. Its expectations were written down before this audit and point the same way.
- **2027-01-01, read from results:** F3 confirmed (an opposite-bishop score is worth 24 to 36% of a middlegame one). F1 not supported: king in the centre 4 ± 4 cp too high, king off its home ranks 1 ± 8 cp. F2 gets
  indirect support from the trust log: at the calm level a safe check is underpaid by 0.1 to 0.2 pawn.
