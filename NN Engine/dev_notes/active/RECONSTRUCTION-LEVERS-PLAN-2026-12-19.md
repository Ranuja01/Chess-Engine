# The reconstruction levers: root, tables, speed (plan, 2026-12-19, for the owner's review)

The owner's point (12-18): singular is not the biggest gain left. Replacing the pre-search, rebuilding the caches and speed are.
This page puts the three side by side: what is already measured, what is stale, what depends on what, and an order.
Written from our own notes and a code read during a hold. **Nothing here was run, and no engine code was changed.**
Estimates are marked as such.

Sources: [`../current/ROOT_SEARCH_MODEL.md`](../current/ROOT_SEARCH_MODEL.md), `S3-ROOT-WITHOUT-PRESEARCH-2026-11-13.md`,
`S3-MOVE-SOURCE-DESIGN-2026-11-11.md`, `MOVEGEN-AUDIT-2026-11-11.md`, `S4-NODE-EVAL-AUDIT-2026-11-13.md` (option 7),
`SEARCH-V2-PLAN-2026-11-10.md` §6, `S5-SINGULAR-ISOLATION-DESIGN-2026-12-17.md` §6.

## 0. Summary

1. **Root first.** The pre-search took 23-25% of all nodes on ordinary positions. The best root without it (H2) read −6.3
   (95% −19.5 … +7.0) untuned, on gen 7.3, and ten generations (7.4 to 7.13) have shipped since. It is
   the largest measured cost with a working replacement, and its re-test triggers have fired.
2. **The clean way in is ply 1.** Plies 0 and 1 still run the old min / max code, so nothing built for search v2 (improving,
   correction history at node entry, singular) reaches ply 1. Moving ply 1 into `sv2::negamax`, result-identical first, is the
   step everything else at the root needs.
3. **The table rebuild is an enabler more than a gain by itself.** A stored best move adds almost no ordering beside our move
   cache (it exists on 0.1-0.5% of cache misses). Its value is what it feeds: singular and its later forms, IIR, a better node
   eval, the staged picker, and fewer memory probes per node.
4. **Speed is steady, small and additive.** At about 100 Elo per doubling (our working figure, not measured here), 1% speed
   is about 1.4 Elo and 10% about 14. The last full profile is gen 7.5's (11-16), so the first step is a new one.

## 1. Root: replacing the pre-search

**Known**
- Pre-search share of nodes (gen 7.3, depth 10): WAC 40%, STS 25%, quiet 24%, games 23%.
- The pre-search and root razoring are one mechanism: the razor skips moves using stored scores, and the pre-search brings the
  wrongly skipped ones back. Removing one alone is an incomplete replacement.
- Other engines do this job at ply 1: a late root move's reply node is an ordinary cut node whose first act is a cheap null
  move. Adding that to our pre-search-free root moved it from −16.7 to −6.3 (the two intervals overlap).
- H2 spent 1.7% more clock per move, because the time manager's node share was fitted with the pre-search present.

**Ceiling, not a forecast:** 24% fewer nodes would be about 0.4 of a doubling. H2's real saving was 5-7% on quiet and game
positions, because the main loop then does work the pre-search had been doing.

**Stale:** every row of the root register predates gen 7.9's reduction cap, 7.11's tune, 7.12's eval at every node and 7.13's
history. Two rows re-read on gen 7.11 changed character (the subset stopped saving nodes; one ply shallower became 4.5%
faster).

**Steps**
| # | step | changes results? | gate |
|---|---|---|---|
| R0 | re-read the root counters on gen 7.13: pre-search share, where winners come from, razored-then-played | no | none, a reading |
| R1 | ply 1 through `sv2::negamax`, behind a switch, every ply-1 rule kept | no | same bench, same games at fixed depth |
| R2 | let the interior's node-level cuts act at ply 1, one at a time (null move, then reverse futility) | yes | equal-work screen |
| R3 | H2's successor: pre-search and razor off, the root table on, R2's ply 1, the time manager's share re-fitted to equal time per move | yes | games, 10+0.1 then 40+0.4 |
| R4 | a short tune of both finalists before they are compared (`JUDGING-SEARCH-IDEAS.md`) | yes | games |

The pre-search and the razor stay in the code behind their switches whatever wins (standing rule).

## 2. Tables: the TT, the node's own move, the caches

**Today**
| table | entry | entries | holds |
|---|---|---|---|
| TT | 16 bytes since 12-27 (it was 32, 8 of them dead) | 2^22 = 64 MB | score, depth, bound; the move only with node TT or singular on |
| move cache | 48 bytes + a heap list (a second cache miss) | 2^20 | the ordered list; its head acts as our hash move |
| eval cache | 16 bytes | 2^20 | the static eval, keyed without castling or en passant |
| q-cache | — | 2^20 | qsearch scores |

- TT scores are stored by the parent after the child returns, so a node's own best move is out of reach at the store.
  `ENABLE_NODE_TT` adds a store at the node's exit. Alone it read −9.0 (95% −20.7 … +2.6) over 2,001 games (#356), unresolved.
- The prefetch hints for these tables bought 11% of time to depth (11-10), so memory traffic is a real cost. How much a
  smaller layout saves is not measured.

**Steps**
| # | step | changes results? | gate |
|---|---|---|---|
| T1 | pack the TT entry: drop the dead fields, 16-bit move, narrow depth and score if every stored value fits → 16 bytes, four per cache line, same entry count | no | same bench; time, pinned |
| T2 | the node-exit store with its best move (`ENABLE_NODE_TT`) | yes | ships on correctness if not harmful (hygiene rule), since T3, IIR and singular need it |
| T3 | the raw static eval in the entry, then the TT score as a better node eval when its bound allows (S4 option 7) | first part no, second yes | screen, then games |
| T4 | buckets and replacement by age, at real game lengths | yes | 40+0.4: short games barely fill the table |

**T1 written 12-24 (branch `tt-pack`, syntax-checked, not built). The worry about the score field falls away: 16 bytes hold the full 64-bit key and the
full 32-bit score.** Depth takes 8 bits (`MAX_PLY` is 64), the move 16, and bound, valid and generation share a byte (generation modulo 32, read only
under `TT_REPL_FIX`, which is off). 2^22 entries become 64 MB, below the 96 MB L3 cache. Read in queue #365b: every position's nodes
must agree, then time, alone and with three copies at once.
**T1 measured 12-27 (#365b): the same search, faster. It meets its rule and goes to the owner as a speed change.** Nodes, move and verdict agree on every position of the
four sets at depth 10. Time of the searches alone, profile builds, pack against base:

| | time | faster in | registered |
|---|---|---|---|
| one copy running | **0.991** | 6 of 8 | 0.98 (0.95 ... 1.00) |
| three copies at once, as in our matches | **0.943** | 4 of 4 | 0.97 (0.93 ... 1.00) |

The gain is mostly room in the shared L3 cache, so it is large when several games run and about 1% for one engine alone. The install is written and waits for the owner's
yes (`selfplay/_queue_368_ttship.sh`): it adds the check #365b could not make, the same games move for move from warm tables. The bench is unchanged, so the build stays gen 7.15.
**T3's format on paper, same 16 bytes:** the stored key drops to its upper 32 bits (the index already uses the low 22, so 54 bits are checked, a false
match about once in 4 billion probes) and the freed 32 bits hold the raw static eval. S3's picker needs only the move, which is there.

## 3. Speed

**Last full profile (gen 7.5, instructions):** move list and ordering ~14%, king safety and attack maps ~13%, other eval ~12%,
search bodies ~10%, make / unmake ~8%. Gen 7.12 computes the eval at every node, so the eval's share has probably grown.

**What the record teaches**
- Eval batches 1-3 took 4-5% of time. Early pruning before the make took 3.2% of instructions and **0%** of time. Instructions
  rank candidates; only time decides.
- Reworking the generator's inner loops has measured nothing three times. What is left there is work that need not happen:
  quiets built and scored at nodes that cut on a capture (estimated 3-6%), and a 134 MB history table read once per quiet
  (estimated 1-3%).

**Steps**
| # | step | changes results? | gate |
|---|---|---|---|
| S1 | a new profile on gen 7.13, plus the cache-hit and cutoff counters | no | none, a reading |
| S2 | result-identical batches from S1's ranking, as before | no | same bench, pinned time |
| S3 | the staged picker: stored move, captures, then quiets only if needed. Its design exists; its entry format is T1-T3's | yes | cycles, ordering, time, then games |

## 4. What depends on what

- R1 → R2 → R3. Nothing else is needed first.
- T2 → singular's forms, IIR, T3. T1 and T3 fix the entry format that S3 reads.
- S1 is independent and cheap. It also tells us whether T1 or S3 is the larger speed item.
- Any change to the interior's pruning moves the root's numbers again, so **R3's games should not overlap a tune of the
  interior**.

## 5. Proposed order

1. **Readings: done 12-20 09:12 (#358, §10).** The pre-search still takes 25-28% of nodes on ordinary positions and 43% on WAC, so the
   root keeps its place.
2. **R1**, the result-identical port of ply 1. **Written, built and identical on every fixed-depth check, 12-19 (§9).**
   **Time check passed 12-20 23:07 (#359, §11): switched on it takes 0.999 of the plain build's time.** **Merged 12-21 with its
   switch off (`PLY1_V2 0`), in gen 7.14's merge (§12).** Next for the root: R2 builds on it.
3. **The interior's pruning and extension items, one after another** (owner's yes to each, 12-19):
   - **a. The singular package** (S5 design §6 and §9), because its code is fresh. Node TT alone read −9.0 (95% −20.7 … +2.6) over
     2,001 games in #356, unresolved. So the package is benched with and without `ENABLE_NODE_TT`, and plays without it unless
     that starves the test. **#358 (12-20): without the node TT, +23.5 (95% +15.6 … +31.4) over 4,000 games at 10+0.1** (S5 design
     §11). **SHIPPED as gen 7.14, 12-21 (§12):** 40+0.4 +20.5 (95% +5.2 … +35.9); judges pooled +2.30 pp (z +1.58), SF18 +2.60,
     SF1.1 +2.00.
   - **b. Skips keyed on the depth a late move will really get** (§7, first row). **The eval half is dropped, 12-19 evening (§8):**
     the child's reverse futility already returns at once on 99.7% of what it would skip. The **history and move-count** half
     stays. **#357 (12-20): history pruning with the capture-history pair read +5.5 (95% −2.5 … +13.5) over 4,001 games, unresolved.**
     That is no clear yes for reaching further with the signal, so this half moves **behind c and d**, and starts with a count
     on a fresh reduction log (does summed history tell the 12-18% of moves that cost something apart?) before any code.
     **Counted 12-22/23: with a game's tables, the moves it would skip beat alpha 0.24 times as often as the rest (bar 0.50) and hold up to
     12.7% of the nodes (bar 3%). The switch (`HIST_PRUNE_RED_COEF`) saves 2-4% at fixed depth.** **Played 12-25 (#364): -15.5 Elo (95% -23.2 … -7.8) over 4,000 games:
     harmful, closed.** `HISTORY-SKIP-COUNT-2026-12-22.md` §4-6.
   - **c. Losing captures:** the careful one-ply reduction, with the growing skip limit as its pair. Count first, games only if
     the counts allow: [`CAPTURE-REDUCTION-DESIGN-2026-12-19.md`](CAPTURE-REDUCTION-DESIGN-2026-12-19.md). **#361 (12-23): both
     together read +14.7 (95% +7.1 … +22.3) over 4,000 games and +1.57 pp (z +1.08) against the outside judges, which meets the ship
     rule. The owner's yes (12-23) covers the form that does better, unless #362's longer games contradict it. The reduction alone is
     playing; the install as gen 7.15 is queued behind #362 (`_queue_362_ship.sh`; the design's §8 has its profile).**
   - **d. The threatened-pieces pair** (§7, second row): more care while a piece of ours is attacked by a cheaper one, a longer
     reach or a closer cut where none is. Both halves in one package first. **Counted and stopped 12-22 (§12): the signal does not
     separate wrong cuts from right ones.**
   - **e. The upcoming-repetition rule** (added 12-22; **built the same day, correct, and parked: it missed its bar**, re-test with f): we walk into perpetual checks that SF18 sees with a thousandth of the
     nodes. Independent of b-d, and small: `SEARCH-DEFECT-REGISTER-2026-11-18.md` §6e.
   - **f. What the reduction reads** (added 12-22, from §7's open rows). **Counted 12-23, none of the three holds:** the child's cutoff
     count points the wrong way (reductions are wrong five times as often where it is high), the correction's size narrowly misses, the
     fail-low credit adds nodes. So there is no package and a3 stays parked. **The count showed the real signal: how far the side to move is
     below alpha**, which our reduction does not read (wrong 5.1% of the time at or above alpha, almost never from 2 pawns below). Written as
     `LMR_GAP_W`; it met its rules with the nodes level. **Played 12-25 (#364): -8.6 Elo (95% -16.6 … -0.6), harmful, closed**
     (its protecting half alone is unplayed, trigger in §7): `REDUCTION-SIGNALS-DESIGN-2026-12-23.md`. Reducing the other moves after a singular one (S5 design
     §6) is a separate arm, since the engines disagree on its sign.
   - **g. The endgame scale by the leader's pawn count** (added 12-22, eval; built the same day, plays as queue #363): 13,606 endings of our own games say a
     lead with 1-3 pawns is worth 0.67 / 0.74 / 0.86 of what we give it. **Played 12-24 (#363): -1.3 Elo
     (-8.8 … +6.2), level; the claims themselves became right.** Parked for the final retune, one partner to look at first (margins scaled with it):
     `ENDGAME-PAWN-CAP-DESIGN-2026-12-22.md` §6.
   - b, c and d all move how much is skipped near the leaves, so each is judged on top of what was kept before it.
4. **R2, R3, R4**: the root replacement, with the box to itself. **R2 and R3 written as queue #365 (12-23), behind #364, all switches in #364's
   binary, no new code:** [`ROOT-REPLACEMENT-DESIGN-2026-12-23.md`](ROOT-REPLACEMENT-DESIGN-2026-12-23.md).
   **Played 12-26 (#365): R2 costs time and is out. R3's `nd` gains +17.2 Elo (95% +9.1 … +25.3) in self-play but misses the SF18 rule
   (−2.33 pp, z −1.26), so it is a finalist and not a ship. At equal nodes it gains as well (#365e, 12-27: +20.3, 95% +12.1 … +28.6), and is
   set aside by the owner's call, to return later from another angle (its §7). Block 3 goes to today's root (#367).**
5. **T1, then T3**, with the S3 entry format agreed on paper first. **T1 installed 12-27 as a speed build of gen 7.15 (#368).**
6. **S3's staged picker**, then block 3 of the tuning plan on the new base. S2's speed batches fill the gaps.

**What would change this order:** R0 showing the pre-search share already well under 20% (the root drops behind the tables);
S1 showing the table probes above ~15% of time (T1 moves up); or node TT reading clearly harmful in #356 (T2 needs a cause
before anything builds on it).

## 6. For the owner

1. Is **root before tables** the right order for you? It is my recommendation, for the reasons in §0.
2. S3 could end with the move cache, one of the engine's own ideas, replaced by a stored move plus a staged picker. The plan
   builds the picker **beside** it and lets time and games compare them. Removing it would be your call, later.

## 7. A second reading of the search map, checked against the code and the record (2026-12-19)

The owner gave the map (`current/SEARCH-MAP.html`) to another model for review. Its ideas, with what we already know:

| idea | checked here | status |
|---|---|---|
| **skips keyed on the depth a late move will really get** (after its reduction), not the node's | not in our code, never tried. Child futility runs today where the child has 1-3 plies left; after today's reductions a late quiet reaches that from 6-8 plies left, so the existing margins would reach that far and no further. SF11 keys futility, history and quiet exchange pruning this way; SF19 keys futility and exchange this way, but its history pruning on the node's depth | **new; counted the same evening (§8): the futility half is redundant, the history and move-count half stays, §5 step 3b** |
| **reverse futility reaches further, or cuts closer, where nothing of ours is attacked by a cheaper piece** (the saving half of `RFP_THREAT_GATE`) | only the spending half was played (−5.8 / −30.0). Reaching to 8 for every node read +19.5 ± 35.8 in July, unresolved | **new half; in the plan as a pair (owner 12-19), §5 step 3d** |
| reduce the other moves after a singular one | in the S5 singular design §6 as its own arm. The engines disagree: Reckless reduces them more, SF11 and SF15 less | planned |
| one or two replies = a forcing check | one reply is built (`SV2_SINGLE_REPLY_EXT`): null alone. King-must-move checks (form 3): +3.1 (−8.2 … +14.4). The reducing half (many replies) is untried. The count is known only inside the child, so the child has to decide | half tested |
| re-search one ply deeper or shallower by the margin | built (`SV2_RESEARCH_ADJ`), #311: −5.4 (−16.8 … +6.1), parked; the shallower half is parked as a node saver. **It was missing from the map** | tested |
| the expected node type | offline on the old search it barely told wrong reductions apart (AUC 0.57, against 0.82 for the move number); some signal for skipping (0.62). Not carried in `sv2::negamax` | weak here; re-read before internal reductions and ProbCut |
| credit the opponent's last quiet move on a fail-low | S5 Stack B, never built. History learns nothing at a fail-low; the correction tables do, so "teaches nothing" is not quite right | open, small |
| the child's cutoff count in reductions | never built; SF16's comment gives it ~5 Elo | open, small |
| the stored score as a better eval | T3 here, S4 option 7. Still true: our quiescence never probes the main table | planned |
| the correction's size as doubt | S4 audit M6: named, never built. SF19 uses it in reverse futility and reductions | open |
| capture history beyond ordering | already a condition in `CAPTURE-REDUCTION-DESIGN-2026-12-19.md` | planned |

**For the first row, before any games:** count the moves it would skip at 5-8 plies left, and re-search a sample at the depth they
get today to see how many beat alpha. The old sweep of futility margins was noise in both directions, so this is a question of
reach, not of margins.

## 8. Step 3b counted on a log we already had (2026-12-19 evening, during a hold; nothing was run)

**Question:** how many late quiets would a child-futility test skip at 5-8 plies left if it read the depth the move gets after its
reduction, and how many of those are wrong?

**Data:** the 12-02 reduction log (`E:\chess_data\shadow_check\sv2shadow_62516.txt`, 43,962 reduced moves that failed low, one in 64
of the bench's; gen 7.10 with `LMR_FRAC 2`). Each row holds the eval after the move, alpha, the plies left and removed, and
whether a search with 1 … all of the removed plies restored beat alpha. Script beside it: `red_depth_pins.py`. The engine's pin
exemption was rebuilt from the bitboards; the check on it is that rows today's rule should have skipped must not exist
without a pin: **1 of 7,624**.

**Forms:** A = today's margins re-read as a line in the reduced child's plies c (650 at c = 0, +300 a ply). B = today's table read
at c.

| | skipped (no pin, 5-7 plies left) | wrong among them | wrong among the kept | **the child returns at once anyway** |
|---|---|---|---|---|
| A | 84% | 2 of 16,194 | 14 of 3,045 | **99.7%** |
| B | 87% | 5 of 16,787 | 11 of 2,452 | **96.7%** |

**The rule would be accurate and nearly worthless.** The child's reverse futility cuts as soon as its eval clears beta by 570 a ply
(1-6 plies left, null window), and that is the same comparison seen from the other side. At c = 1 and 2, line A sits above
570 × c, so every move it skips is one the child would have cut on entry: the overlap is arithmetic, not a property of these
positions. At c = 3-5 a sliver is left (51 of 16,194).

- What a skip would save is one child entry (the move made, a table probe, a few tests), not a subtree. The child's eval is
  computed either way, because the test reads it. Reading the parent's eval instead avoids the move and the eval, but that is F1
  (`FUTILITY_PARENT`), which was slower in time in every form (#320, #323).
- Size of the whole pool: about 82% of these reduced moves return on entry, some 2.3 M of the bench's 24.9 M nodes (9%), all of
  them the cheapest kind.

**The pin exemption** (futility is off when any piece on the board, of either side, is pinned to a king, queen or rook): it holds
47% of the logged positions and accounts for 66% of the logged moves at 3-4 plies left. It looked like a second lead. It is not:
the child returns at once on **all 7,634** of them. Leave it alone.

**What it means for the search map.** "From 6 plies left nothing is skipped, 31.6 moves searched" is true as a count of moves and
misleading as a cost: most of those moves end after one node. The moves that cost something are the 12-18% whose eval is near or
above alpha (median 0.1 to 0.3 pawns below it). An eval test cannot separate those. **History, the move number and threats can**,
so that is where a skip at depth has to come from: `HIST_PRUNE` by reduced depth (its place in the order: §5 step 3b).

**For step 3c (losing captures):** count the nodes below them, not the captures, for the same reason.

**Limits:** the log is from tactical bench positions with cold tables, where evals sit far from alpha, so the shares (84%, 82%) will be
lower in games. It holds only moves whose reduced search failed low, so moves that beat alpha on the scout are missing from
"wrong". The overlap argument depends on neither. Rows with a mate-sized eval or bar (1,215) were left out.

## 9. R1 written: ply 1 as a form of `sv2::negamax` (2026-12-19 evening; built and checked 23:25)

**Where:** branch `ply1-port` (local), working copy `E:\chess_data\wt_ply1`. Switch `PLY1_V2`, default 0. The live sources are untouched.

**How:** `negamax<RootSide, Ply1>`, where `Ply1` is a compile-time flag, so the interior's own code gets no extra test or
argument from it (its machine code can still move, so time is checked too). `sv2::reply_node` is the entry: it hands over the
root's carried reply list and takes back the list searched and its scores. `minimizer` calls it at ply 1 and is otherwise as it was.

**What the old ply-1 branch did differently from the interior, all kept:**

| part | ply 1 | the interior |
|---|---|---|
| draw by repetition or fifty moves | tested at the node | tested by the parent's `score_move` |
| moves | the root's list, ordered by the last search's scores | the move cache or the generator |
| reverse futility, null move | only with `PLY1_NODE_PRUNE` | yes |
| singular, single reply, ProbCut, internal reduction, razoring | no | by switch |
| futility of a child | no (the same test in `score_move`) | yes |
| after a cutoff | no correction lesson, no move-cache promotion, no node TT store, no malus for captures | each by its switch |
| at the end of the node | history credit only to a move that improved the bound, saturating (`HIST_H1` bit 1); a capture that fails low teaches no correction | raw history add to the best move either way; the capture case teaches |

Two findings on the way:
- **R2's first two cuts already exist.** `PLY1_NODE_PRUNE` was built for H2, and the port maps its bits onto the interior's own code.
- **C4's re-test trigger has fired.** The interior adds its end-of-node history raw, also for the best move of a node that failed
  low; gen 7.13 fixed only the root side's copies. The built switch is `SV2_HIST_ALLNODE_GATE` (1 = only a move that beat alpha
  earns it, 2 = through the saturating update). Both were neutral on gen 7.5 (+6.9, 95% −4.7 … +18.7, and +4.9, −6.7 … +16.4; 2,000 games
  each, #262) and parked until "any change to the history scale". Gen 7.13 was that change: it also stopped halving the butterfly table
  during a search, which the 11-20 audit named as this write's only bound, and it made the reduction read history far more. Nothing
  was measured that night.
  **Benches, 12-20 09:11, on production** (registered at the moment they were launched: nodes within ±4%, solved 248 … 259): arm 1
  251 / 19,816,606 (−2.8%), arm 2 254 / 20,333,137 (−0.2%), arm 3 251 / 19,802,888 (−2.8%).
  **Games: arm 3 in #359 (leg A, 4,000 g, then the judges if not harmful).** Arm 3 is both rules together, the form gen 7.13 already uses at
  the root side. The planned count of entries past `MAX_HISTORY` is dropped: it needs a new counter and would not change the decision.

**Check:** `E:\chess_data\ply1_port\gate.sh` (one build, about fifteen fixed-depth runs, nothing timed). The port must equal the old branch on
the bench, the bench with the gen 7.12 switches and with the capture-history pair, game12, eg60, and six warm games. The bench alone would miss draws by repetition and the fifty-move limit, since it clears the
tables and has no game history.

**Result, 12-19 23:25: the port equals the old branch everywhere it was compared.**

| check | old = port |
|---|---|
| bench (production) | 254 / 20,379,868 |
| bench, gen 7.12 switches | 253 / 21,484,635 |
| bench, capture-history pair | 257 / 20,127,768 |
| game12, depth 10 | 10 / 1,345,605 |
| eg60, depth 10 | 0 / 3,311,256 |
| six warm games, depth 9 | all 181 moves: same move, nodes and score |

- **The fifty-move limit at ply 1: covered 12-20 09:10.** The first run missed it (a start at a clock of 94 whose first move was a pawn
  move, and a sixth game that was a mate in one). `warm.py` now starts both at a clock of 99, one per side to move, where every quiet
  root move reaches the limit at ply 1. Rerun (`warm50.sh`): **all 216 moves the same**, three positions with a draw to claim. The
  clock is really read: the same position searches 19,839 nodes at 99 and 30,714 at 94.
- **Time was not measured.** Only the play is known to be the same.
- **For R2, information only:** with `PLY1_NODE_PRUNE=3` the old branch gives 256 / 19,531,987 and the port 257 / 19,462,917. They
  differ by design: the port's cuts read the corrected eval and the improving flag, as the interior does.

## 10. The readings on gen 7.13 (R0 and S1, #358, 2026-12-20 09:12)

**R0, depth 10** (Cython module, its WAC bench = production's 254 / 20,379,868):

| set | pre-search share | registered | gen 7.3 | played move razored at some iteration | best move found by the pre-search |
|---|---|---|---|---|---|
| WAC | 43.1% | 30 … 42% | 40% | 211 of 300 | 160 of 1,831 iterations |
| STS300 | 28.0% | 15 … 26% | 25% | 208 of 300 | 222 of 2,100 |
| quiet | 25.3% | 15 … 26% | 24% | 57 of 100 | 52 of 700 |
| game | 26.3% | 15 … 26% | 23% | 50 of 98 | 45 of 676 |

- **The share did not shrink; it grew a little on all four sets.** Three of four sit just above the registered band. The reason to
  put the root first stands. (As before, this is a ceiling: the main loop would do part of that work.)
- In 10-16% of the iterations after a razor the winner was a razored move, so the pre-search is still doing the repair it exists for.

**S1, instructions on game12 at depth 10** (cachegrind, 6.96 G in all). Largest: move list and ordering (`generateLegalMovesReordered`)
15.2%, `negamax` 15.9% (both forms), `placement_and_piece_eval_v2` 9.9%, `score_move` 11.4%, `ks_units` 6.9%, `build_side_attacks`
3.6%, `qsearch` 2.5%. `clearSearchTables` (7.7%) and the table constructors are this short run's start-up, not play.
- The list-and-ordering function is the largest single one, which is S3's target (the staged picker).
- The table probes are inlined into the search bodies, so this profile cannot say whether they pass the 15% mark that would move T1
  up. That needs a per-line read of the same file (`E:\chess_data\q358\cg_annotate.txt`).

## 11. #359's fixed stages (2026-12-20 22:56-23:10)

**Gates:** every binary and arm at its known bench (s5, p1 off and on, ns 254 / 20,379,868; a3 251 / 19,802,888; pk0 250 / 20,978,963;
c4k1 257 / 21,878,356).

**R1's time check, pinned bench ×8 on core 5, four builds in rotation** (round 1 marked disturbed: #358 had just ended, load 2.19):

| ratio of times | measured | faster in | registered |
|---|---|---|---|
| port on / port off | 1.006 | 1 of 8 | 0.98 … 1.02 |
| **port on / plain gen 7.13** | **0.999** | 4 of 8 | 0.97 … 1.03 |
| port off / plain | 0.990 | 5 of 8 | |
| a3 / plain | 0.964 | 8 of 8 | 0.96 … 1.00 |

**R1: on / plain 0.999 ≤ 1.01, so the port may be merged with its switch off.** Running ply 1 through `sv2::negamax` costs no
measurable time. The merge waits for a quiet box (§5 step 2).

**C4 arm 3 (`SV2_HIST_ALLNODE_GATE=3`):** 2.8% fewer nodes and 3.6% less time on the bench. Ladder against gen 7.13 at 25k / 100k / 249k:
WAC +1 −2 −2 (sum −3; registered −6 … +6), STS −23 +89 +12 (sum +78). Its games (leg A, 4,000) follow the singular package's 40+0.4 leg
and judges.

## 12. Gen 7.14 and the new order of #360 (2026-12-21)

The singular package passed its 40+0.4 leg and judges (S5 design §12) and shipped as gen 7.14 on the owner's conditional yes. **#359's leg
A was stopped at 14:28, before its first chunk**: a3 should be judged on the engine it would join. The merge (`gen714` = NN-ENgine +
`node-savers` + `ply1-port`, all clean) brings R1 in with its switch off.

**#360 (launched 14:29):** gen 7.14's build with its training profile → gates (gen 7.14 / 7.13 / 7.12 fingerprints, the speed switches,
the ply-1 port on and off) → pinned speed bench (gen 7.14 against gen 7.13, the plain build, and a3 on gen 7.14) → 40-game smoke → install →
the mechanism profile, cold and warm → ladders (gen 7.14 must equal #358's package cell for cell; a3 against it) → **leg A, a3 vs gen
7.14, 4,000 games at 10+0.1** (registered centre +3, band −8 … +14) → its judges if z > −1. Step 3's next items (c, then d, then b's
history half) follow on gen 7.14.

**Step 3c counted (12-21):** losing captures with 4+ plies left hold 12-17% of the nodes and beat alpha about once in 200. The reduction
goes to games at 2 plies without a history bar, alone and with the growing skip limit (which has to spare checks): queue #361, 4,000 games
each, behind #360. Numbers and the choice of arms: `CAPTURE-REDUCTION-DESIGN-2026-12-19.md` §6. Next: step 3d, then 3b's history half.

**Step 3c shipped as gen 7.15 (12-24):** the reduction with the skip limit, +14.7 at 10+0.1, +9.4 at 40+0.4, judges +1.57 pp. The skip half newly
misses some sacrifices, so whether it stays is an open question for the owner: `CAPTURE-REDUCTION-DESIGN-2026-12-19.md` §9.
**Step 3c, second round (12-24, owner's yes):** the skip's extra misses are mostly queen sacrifices, the reduction's land near the enemy king.
Five narrower forms were screened in #363b: **`q`** (never skip a losing queen capture with more than 3 plies left) keeps the node saving (+0.5%) and
     drops nearly all the newly missed sacrifices (+2.8 pp against gen 7.15, z +8.5). It plays gen 7.15 for 4,000 games as #364b, before #365 (design §11).
`CAPTURE-REDUCTION-DESIGN` §10.
**#364b (12-26): `q` is level with gen 7.15 in self-play (+2.6, −5.2 … +10.4) but −4.3 pp against SF18 (z −2.16)**, SF1.1 +2.4 pp. It meets the repair rule as
written, yet it is not proposed until #365c has played SF18 again on four fresh seeds (after #365b, ~1.6 h; design §12).
**#365c (12-27): −2.2 pp against SF18 on the fresh seeds (z −1.37, bar −1), so `q` is parked** and gen 7.15 keeps its form. `red`'s outside judges play next,
behind #365e; what they must show is written in design §13.
**`red`'s judges (12-27): passed, +3.12 pp pooled (z +2.02), SF18 +4.00, SF1.1 +1.80 (two seeds).** The games do not separate it from gen 7.15, which stays unless the
owner prefers `red`. Trigger for a direct match: both runs of block 3 push `SEE_PRUNE_CAPTURE_SLOPE` up clearly (design §14).

**a3 parked (12-22):** +11.2 ± 8.0 in self-play over 4,001 games, but −2.30 pp against SF18 and SF1.1 together (z −1.55; the bar is −1),
SF1.1 the worse of the two. Gen 7.14 stays, and #361 measures against it unchanged. Numbers and the trigger: OPTIMIZATION_LOG, gen 7.14.

**Step 3d counted and stopped (12-22):** reverse futility is wrong no more often where a cheaper piece attacks one of ours (0.98 times as
often on STS300, 0.69 on game positions; the bar was 1.5), so the pair does not play. A narrower margin at the other nodes saves 4-5% of the
nodes with no solves lost: a constant, for block 3. Numbers: `THREATENED-PIECES-DESIGN-2026-12-22.md` §4. **Next: 3b's history half, its count first**
(`HISTORY-SKIP-COUNT-2026-12-22.md`: written, predictions registered, runs after #361's leg A).
