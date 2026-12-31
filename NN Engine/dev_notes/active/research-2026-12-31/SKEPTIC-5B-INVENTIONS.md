# Skeptic 5b: the thirteen inventions (2026-12-31)

Role 5 of `SYNTHESIS-BRIEF.md`, for `INVENT-4A-CHESS-AND-SEARCH.md` (seven ideas) and `INVENT-4B-CODE-AND-MEMORY.md` (six). Nothing was built or run.
Verdicts: **check first** (its cheap test soon) · **keep** (backlog, with the condition that brings it back) · **merge** · **dead**.

**Read:** the brief, `README.md`, `PANEL-NOTES.md`, both invention pages in full; in the code `ks_channels`, `ks_units`, `ks_zone`, `v2_king_blockers`, the
lazy exit and the king-safety block of the main v2 eval function (`eval_v2.cpp`); `EvalEntry`, `MoveEntry` (`cache_management.h`); `eval_cache_key`,
`prefetch_child_tables`, `corrhist_log`, `corr2_update`, the shipped king-safety preset, the cache store at the end of `get_board_evaluation`
(`search_engine.cpp`); in `search_v2.cpp` the node-entry eval, reverse futility, the null move, `learn_correction`, `child_reaches_late_path`,
`lazy_phase1`, the re-search rules of `score_move`, `RescueProfile`, the head of `qsearch`. Record: `REDUCTION-SIGNALS-DESIGN-2026-12-23.md`,
`owner-cpp-ideas.md` (F20 to F23), the 07-28 handoff on quiescence checks, `SEARCH-V2.md` (knob table), `LAZY-EVAL.md` (fire shares).
**Not read:** `move_gen.h` beyond the generator's signature, `position.cpp`, `sv2_probe.h`, `PANEL-1/2/3`, `WEAK-SPOTS` (taken as the inventors quote them).

**Web search was available.** Pages opened and read: chessprogramming.org "Late Move Reductions" and "Kaissa". Everything else below marked
"(search summary)" is what a search returned about a page I did not open; nothing is quoted from those. Two fetches failed (the wiki has no page under
"Method of Analogies" or "Analogy"; the Carolus thesis came back as an unreadable PDF). Where the search found nothing, novelty is "none found", which is
weaker than "new": the forum is large and my queries were few (about fifteen).

---

## A. What the code says (the things the inventors did not check)

| question | answer in the code | consequence |
|---|---|---|
| Does `ks_channels` read outside the region 4b-2 keys on (zone, queen and knight lines from the king)? | **Yes, in three places, all live in the shipped preset.** The preset sets `KS_V2_UNSAFE`, `KS_V2_BLOCKERS`, `KS_V2_FLANK_ATT`, `KS_V2_FLANK_ATT2`, `KS_V2_KNIGHT_DEF`, `KS_V2_CONTEST_*`, `KS_V2_ADJ_INST` non-zero, so `ks_units` calls with `full = true`. Then: (1) `v2_king_blockers` looks for enemy sliders anywhere on the king's **empty-board** lines, behind the first blocker; (2) `flank_att` / `flank_def` count `att.all`, `att.dbl`, `def.all` on the king's flank inside its camp, 3 to 4 files by 5 ranks, up to 20 squares; (3) with `KS_V2_XRAY = 1` the attacker count recomputes each bishop's and rook's attack with **plain** occupancy, so a blocker between that piece and the zone, outside any region around the king, decides whether it counts. Also read: whether a safe-check square holds an enemy man (`~enemy`), and `ks_zone` depends on the king's own pawns. | The region must grow to zone ∪ ring ∪ check lines (traced through the own queen) ∪ flank-in-camp ∪ the sniper lines, and the key must add, per bishop and rook, "plain attack meets the zone". The piece lists hold **pawns one by one** (they come first in `piece_att`), so the signature mixes up to 32 entries per king, not 16. 4b's own closing rule (region over half the board) is not met for a castled king (about 20 to 30 squares) and is close for an open one. |
| Padding in `MoveEntry` | 8 (key) + 24 (`std::vector`) + 4 + 4 + 1 + 1 = 42, padded to 48: **6 spare bytes**, as 4b inferred. `last_cutoff_index` and `reuse_count` are `int`; if both fit a byte, 12 bytes are free, enough for four 16-bit moves (`PackedMove` exists). | Step 0 of 4b-4 fits. Whether `reuse_count` stays under 256 was not checked. |
| What `eval_cache_key` includes | On the default arm (0) and arm 2 it returns the zobrist alone. **On arm 1, which is v2 and so production, it returns `make_move_cache_key(zobrist, castling, ep)` xor a salt.** | 4b-4's cost line "the eval cache's key leaves out castling and en passant today" is wrong for the engine we play: no eval hits are lost by a shared record. One cost less. |
| Can the eval hand out 4a-1's signature without new work? | King half: `ks_w`, `ks_b` are locals of the eval; the split "share from safe checks and weak squares" needs `ks_units` to export two sums it already forms (a few adds). Winnability cell: `win_scale_adjust` runs near the end and depends on the leader (sign of `total`). So **yes after a full eval**, at the cost of a few stores. `EvalEntry` has 15 spare bits (panel note confirmed: key 8, value 4, `bool` 1, `int16_t pos` 2, one pad byte), so 12 bits travel with the cached value. | Fits. But see the next row. |
| How often does a lazy exit leave no signature? | **Always.** The lazy exit returns before the attack build, king safety and winnability; a lazy value is never cached. `LAZY-EVAL.md` has lazy at 42 to 59% of asks; `PANEL-NOTES` has 33 to 57% of reverse-futility returns. And the order at the reverse-futility site is: read corrections → arm the lazy request with them → call the eval. A correction keyed by the signature **cannot be in the lazy bound**, because the signature does not exist yet. | Readers A and B of 4a-1 idle on about half of the cuts, the half that clears the bar by the lazy margin as well. They act only on cuts decided by a full eval or a cache hit. That is also where the wrong cuts should be, so this may cost little; it must be counted, not assumed. |
| Do learning nodes have a signature? | Yes. `learn_correction` runs at node exit after the move loop; a node whose entry eval was lazy always cut (`rfp_lazy` comment), so it never reaches it. The raw eval there is full or a cache hit. | The table learns from full evals only: a selection (positions that did *not* clear the bar easily). Its mean is not the mean over the tree. |
| Do the safe-check squares of 4a-2 exist as bitboards? | Yes: `KsChannels::chk_r / chk_q / chk_b / chk_n`, local to `ks_units`. They are squares, not moves: queen and rook lines are traced **through the defender's queen**, and `att.by[ROOK/BISHOP]` uses x-ray occupancy, so some nominated squares are not reachable by a legal checking move. `generateLegalMovesReordered` does take `from_mask` and `to_mask` (`move_gen.h`). | Usable with a "does it really give check" test per generated move. On an eval **cache hit** the squares are gone: recomputing them means building both attack maps, the dear half of the eval. One spare bit in `EvalEntry` ("checks nominated and units above the gate") lets only qualifying q-roots pay for that. |
| Does `corrhist_log` write what 4a thinks? | It writes five keys, the side bit, raw eval, search value, remaining depth and a fail type (0 exact, 1 low, 2 high) to stderr, sampled by `CORRHIST_LOG_STRIDE`. No window, no position. | The signature can be added at the log site by calling the channel code directly there (the probe path that fills the same `KsChannels` exists). **The killing run of 4a-1 needs no eval-cache change at all.** |
| Quiescence checks on search v2 | `search_v2.cpp` has no `QCHECK` code at all; the knobs act in v1 only. Record (handoff 07-28): checks at q-ply 0 in v1 played -31 to -64 Elo, at every q-ply 19 times the nodes; the "safe" filter was a no-go. | 4a-2 starts against a resolved negative for the ungated form. Its gate is the whole idea. |
| 4b-1's guess about the early path | Confirmed as code, not as cost: `child_reaches_late_path` gets the child key, runs the check test and the repetition test, then reads the TT slot with **no request sent before**; the normal path requests four lines in `make_move`. | The smallest form of 4b-1 is one line: request the TT slot when the key is formed. No batch needed to test the guess. |
| 4b-3's buffer | `g_moveBuf[ply]` is also written "transiently" by `buildNoisyMoveList` for a q-node at that ply, and by an exclusion search (same ply). | "The buffer holds the brother's ordered list" fails when the brother was a q-node or ran a singular probe. The per-ply parent key 4b asks for covers it; the share must be counted. |
| 4a-4's node count | `num_iterations` is a plain counter (the "decay" in the name is a history side effect); the verify path already takes `verify_nodes_before`. Eval calls count in it. | Usable as written. |

---

## B. The seven of 4a

### 4a-1. Corrections and spreads kept per "what the eval says the score is made of"
1. **Kind: new combination.** Nearest: correction history (pawn key, from Caissa into Stockfish, 2024; search summary). The thought "an eval should return its likely error, learned from data, and the search should use it" is old: Warren Smith's Bayesian search (ICGA Journal 1998; search summary), Berliner's B* with probability densities (1994; search summary), Giraffe's probability-based search (arXiv 1509.01549; search summary). None became the standard in alpha-beta engines. No engine found that keys a correction by the eval's own named terms or scales a margin by a per-class spread; **none found**.
2. **Would it work?** Weakest step, beyond the inventor's own: **reader A that outlives the game is an evaluation term fitted online with a worse target.** A mean error per king-danger bucket × winnability cell is 4,096 offsets; a Texel-style fit of those cells offline uses game results and deeper labels, costs nothing per node and is reproducible. If the log shows large class means, the honest reading is "the eval is missing these offsets", and the table is the slow way to add them. What the online table has that a fit lacks is the *spread* (reader B) and adaptation to the opponent or the day, which nobody has shown to exist. Second weak step: a table that is not cleared makes every fixed-depth diagnostic depend on what ran before (our harness clears learning tables per position for that reason, `.claude/rules/diagnostics.md`); it needs a frozen-seed mode for all measurement.
3. **Cost:** two reads and one update at full-eval nodes; a few stores in the eval; 12 bits in `EvalEntry`. Small. It must gain more than `CORR2` leaves, on half the cuts (section A).
4. **Killing test:** real, with two repairs. (a) "Explains twice the variance of a random 12-bit key" is too easy: a random key explains nothing, and material alone (pawn count, queens) will pass it. Compare against **the material bits alone** and against the pawn key *after* `CORR2`'s own correction is subtracted, since that is what is left to gain. (b) The spread test for reader B at 1.5 times: our nearest measured relative, the size of the correction as a reduction signal, gave 1.44 (1.32 to 1.57) on 12-23 and failed by rule; expect the same neighbourhood and decide the bar before the run. Needs: the log build with the signature computed at the log site (section A), one fixed-depth run. Half a day and an hour, as 4a says.
5. **Fair test:** fair. Add an arm: the class means as **fixed eval offsets** (fitted from the same log). If that arm equals reader A, the table is not needed.
6. **Verdict: check first** (the log). It is the one run whose every outcome is useful, the inventor is right about that.

### 4a-2. The eval nominates safe-check squares, the horizon tries them
1. **Kind: new combination.** Checks at the first q-ply are old and mostly abandoned for cost (talkchess "checks in quies"; chessprogramming.org "Quiescence Search"; search summary). Forum suggestions to switch them on by a trigger from the main search exist (search summary); a gate by the king-danger term: **none found**.
2. **Would it work?** Weakest step: one ply of check then quiescence of the evasion sees a mate or a won piece, not "this king is worth 14 pawns"; the check extension one ply higher already covers the same squares at depth 1. And the nominated squares are not all legal checks (section A).
3. **Cost:** at a qualifying q-root, an attack build if the eval was a cache hit, a masked generation, 1 to 3 children each with an evasion list. Our own record for the ungated form is -31 to -64. It has to stay under about 3% of q-roots to be affordable.
4. **Killing test:** **can pass for a dead idea.** "Two plies beat the stand-pat by half a pawn" is also true when a capture does it, and quiescence already tries captures. The comparison must be against the **quiescence value**, and the gain must come from a nominated check. Better: a shadow at qualifying q-roots that runs the q-search with and without the nominated checks (nodes kept out of the count, as the LMR shadow does) and reports value changes over 500 mp per 1,000 q-roots and nodes per change. A probe build, half a day.
5. **Fair test:** equal-nodes tactical sets first is right; WAC at depth 10 does not separate strength here (`INSTRUMENT-MAP`), so use node budgets.
6. **Verdict: keep.** Comes back if 4a-1's log shows the "units from safe checks" cells with a large mean error in the attacker's favour **and** those cells are under 3% of q-roots. If the king curve is repaired first, re-read.

### 4a-3. A score that carries the kind of leaf it came from
1. **Kind: new as plumbing, none found;** relatives are the PV flag in the table (Stockfish) and our `g_static_cut`. In MCTS engines a second value (draw share) does travel up; in alpha-beta nothing found.
2. **Would it work?** Two weak steps the inventor did not name. (a) **Reader (a) is not cheap.** The best root move's subtree is the largest of the iteration; one ply more on it is roughly the first move of the next iteration, which iterative deepening searches anyway. So reader (a) only matters when the clock would have stopped the search there, and then it is reader (b). (b) The tag must be set on every return path (static cut, null cut, TT cut, q-cache hit, mate bound, draw); `g_static_cut` already needs a reset at every child call, and a stale tag is silent.
3. **Cost:** as built, a store per return and bits in two tables that 4b-5 and the stored-score design also want.
4. **Killing test:** real and worth running, but the bar of 1.3 can pass for a dead idea: a best line that ends in an ending is overturned more often for reasons of phase and depth alone. Control by root phase and score size; and count "overturned **and** the later move scored better at the end", not overturned alone.
5. **Fair test:** fair (equal time, queenless starts, SF18).
6. **Verdict: merge.** Keep only: **the class of the PV's end position, computed at the root, as a time-manager signal** (no tags, no table bits). Its count rides on 4a-1's run as one more column, as the inventor proposes. The tag plumbing is dead until that count is large.

### 4a-4. Effort as the guard for a deeper reduction
1. **Kind: new combination; none found** for "re-search a reduced fail low because its subtree was large" (the LMR page of the wiki, read, has re-search rules by score only). Relatives: node share at the root for time, Koivisto's extension by node share.
2. **Would it work?** Weakest step, not named: **the guard selects the most expensive re-searches.** The top tenth of fail lows by effort is not 10% of the cost; a full-depth repeat of exactly the large subtrees may be half of all reduced-scout nodes. Rescue rate per *move* is the wrong currency; it must be rescues per *node spent on re-searching*. Second: effort is partly the distance below alpha in disguise (a child that cuts statically costs one node), and that signal ranked wrong reductions with AUC 0.907 and still **lost 8.6 Elo** as a reduction term (12-25). A discriminating signal is not yet a gain.
3. **Cost:** two subtractions per scout; the re-searches are the cost.
4. **Killing test:** real, needs two additions: the **joint** table ratio × miss bucket (the profile has marginals only), so we see what effort adds to distance; and node-weighted rescue. Base rate matters: the old verify rescued 0.3 to 0.8%, so five times that is 2 to 4% of the selected moves. Needs `ENABLE_LMR_COUNTERS`, `VERIFY_MARGIN 16000`, one new bucket; a small build, an hour of fixed depth.
5. **Fair test:** the three arms are right. Add cap 3 with a **random** tenth re-searched, or the guard's share of the gain is unreadable.
6. **Verdict: check first**, together with 4a-7 and 4a-5 in one run (section E).

### 4a-5. Reductions from odds measured in this search
1. **Kind: known in spirit, new in the cell form.** History-based reduction began as a per-move success ratio (Fruit and Glaurung, 2005, on the wiki's LMR page, read); "ROC analysis of Late Move Reductions" (van Ewijk, talkchess 2013; search summary) treated the reduction as a classifier; "Adaptative LMR and TT" (Serrano, 2008) is listed there, not opened. A per-kind table re-measured each search: none found.
2. **Would it work?** Beyond the loop the inventor names: **the odds of beating alpha are the wrong target.** A move that beats alpha at reduced depth is re-searched; the loss comes from moves that fail low reduced and would not at full depth. That is the wrong-reduction rate, which needs a deeper look to measure (the LMR shadow does it). Cells with a high raise rate cost re-searches, not errors.
3. **Cost:** one increment and one read per scout. Free.
4. **Killing test:** real for the question "is a table better than the formula at predicting raises", wrong for the question that matters. Replace log-loss on raises by wrong reductions per cell from the shadow at equal mean reduction.
5. **Fair test:** equal mean reduction is right.
6. **Verdict: merge** into the tune (a reduction table fitted offline from the shadow's counts is a block of `SEARCH-TUNING-PLAN`), log its cells in 4a-4's run. The adaptive part is **keep**: comes back only if per-search tables beat the global one on wrong reductions.

### 4a-6. Between equal moves, the one the opponent is likelier to get wrong
1. **Kind: known.** "Trappy Minimax: using Iterative Deepening to Identify and Set Traps" (Gordon and Reda, 2006), which compares a reply's score across depths, exactly the `late` term (search summary; no result against strong engines found).
2. **Would it work?** The inventor's own objection stands and is enough: the candidates are rare, 100 mp is inside our noise, and self-play flatters it.
3. **Cost:** a half-depth search per candidate at the end of a move.
4. **Killing test:** real and free, if the logs hold a second root score that is not a bound; that was not checked.
5. **Fair test:** fair.
6. **Verdict: keep**, low. Comes back with the owner's opponent-model idea (`simplification-bias-is-an-opponent-model-idea`) or with a root that keeps real scores for several moves.

### 4a-7. A refutation with its footprint, applied to siblings it does not depend on
1. **Kind: known thought, new form.** The method of analogies (Adelson-Velsky, Arlazarov, Donskoy, Artificial Intelligence 1975; chapter "The Method of Analogy" in *Algorithms for Games*, 1988, whose abstract speaks of analogous moves and of which difference between positions is essential; search summary). The wiki's Kaissa page (read) mentions it only in a footnote to a 1998 forum question and not in the description of the playing program. As a reduction and not a proof: none found.
2. **Would it work?** A step the inventor missed: **under `LMR_RED_CAP 2` it does almost nothing.** Late quiets at an all-node are mostly at the cap already, and "the cap still bounds the total". So this is a second candidate for *which moves may take a third ply*, the same cut as 4a-4 with the opposite selector (4a-4 says which fail lows to distrust, 4a-7 says which moves to trust in advance).
3. **Cost:** a few attack lookups per late quiet, like `threatened_by_cheaper`.
4. **Killing test:** real; the 90% clause is a good one. Needs counters in the move probe build.
5. **Fair test:** equal mean reduction is right.
6. **Verdict: merge** with 4a-4 for the count (one run, both selectors, cap 3 in the shadow); as a mechanism **keep** until that count.

---

## C. The six of 4b

### 4b-1. The tail as a batch
1. **Kind: none found** for a batch of sibling decisions; requests one move ahead are known (Berserk; our F21, designed, not built).
2. **Would it work?** The same-search claim holds only inside a null window, as stated; the case to watch is the repetition test, which today changes the path counter per move and would run for all moves before any is searched (same answers, since each is undone). The weak step is the guess about the 0.0%, and it can be tested **without the batch**: one request for the TT slot when the child key is formed in the early path (section A).
3. **Cost:** a rewrite of the hottest loop, two training profiles. Must gain over 1% to be seen at all.
4. **Killing test:** real. The second read (the TT bit of `PREFETCH_TABLES` off) is the better one: no build, and it also says what the other three requests are worth.
5. **Fair test:** fair.
6. **Verdict: keep.** Comes back if the one-line request turns `SV2_PRUNE_EARLY`'s 3% of instructions into time. That one-line arm is part of check 4 in section E.

### 4b-2. King safety keyed by what it reads
1. **Kind: none found.** Relatives: pawn-king tables; our pawn hash.
2. **Would it work?** **Not as written.** The region is too small in three ways and the entry count is double (section A). With the repairs the signature costs about what the fast channel path costs for a quiet king (64 mask-and-mix steps over two kings, plus a plain-occupancy lookup per bishop and rook that reaches the zone, which is part of the work it wants to skip). The hit must then be common: a child differs from its parent by one move, which misses the far king's enlarged region often, but the eval cache already serves exact repeats.
3. **Cost:** 64 KB in L2 and the signature on every full eval. Break-even hit rate is nearer 50% than 20% (inference from the counts above; not measured).
4. **Killing test:** real. Run the free half first: the share of cycles in `ks_units` + `ks_channels` in an existing perf record.
5. **Fair test:** fair (verify mode, then time).
6. **Verdict: keep**, close to dead. Comes back if `ks_units` holds over 8% of cycles, or when a dearer king term is added.

### 4b-3. The brother's list
1. **Kind: none found** for inheriting a sibling's quiet order; killers and counter moves carry one or two moves.
2. **Would it work?** Weak step beyond the inventor's: quiets are ordered partly by continuation history keyed on the **opponent's last move**, which is exactly what differs between brothers. And it changes move indices at all-nodes, which late-move pruning and reductions read, so it is a search change at nodes where no order "cuts".
3. **Cost:** small. Saves the scoring reads of a generated list.
4. **Killing test:** **passes for a dead idea.** The first move of a generated list is a capture or a killer, which the idea leaves alone; the first-move cut rate can hardly move by 3 points whatever the quiet order is. Measure where it acts: at generated lists cut by a **quiet that is not a killer**, the cutter's rank in the repaired order against today's; and at fail-low nodes, how many moves change side of the `LMP` limit. Plus the share of generated interior lists with a true brother in the buffer (section A).
5. **Fair test:** right that history bonuses and `LMP_BASE` were tuned around today's order.
6. **Verdict: check first**, with the repaired count (it rides on check 3). This and 4b-4 are the pair that would be ours.

### 4b-4. One line per position; step 0, the list head in the slot
1. **Kind:** the record is the known design (every engine read keeps eval and move in one entry); several ordered moves per position and a fact byte: none found.
2. **Would it work?** Step 0: yes in principle; `lazy_phase1` already stages a list, so a "phase 0" fits. The expectation is wrong, though: 94.8% is the share of **cutting** hits that cut on move 0. Hit nodes that do not cut need the whole list. The count that decides is hits ending at move 0 over **all** hit nodes, which may be near the 60% bar. The node also needs the list for the history penalties of tried moves and for the cut index, both trivial when move 0 cuts.
3. **Cost:** step 0 none in memory. The record: one objection falls (the eval key already has castling and en passant on v2), the q-node pressure stays.
4. **Killing test:** real for both; the step 0 count needs one counter.
5. **Fair test:** fair; 40+0.4 as well is right.
6. **Verdict: check first** for step 0 (one counter). The record is **keep**: after the stored-score games (`TT-EVAL-DESIGN`), since both redraw the same entry.

### 4b-5. A node remembers how it ended
1. **Kind:** (b) has a close known relative: Crafty's "avoid null move" flag, set from an upper-bound entry deep enough to show a null search would fail (Crafty `hash.c`; talkchess "TT avoid nullmove flag", 2012: one report of about 5 Elo, the author's own tests mixed, one earlier gain traced to a bug; search summary). (a): none found.
2. **Would it work?** (a) A simpler rule gets most of it with no memory: the **parent** knows whether the child is a horizon node (needs q-cache and eval cache) or interior (needs the move cache and eval cache; the TT slot is read by the parent). That is a few lines in `prefetch_child_tables` and the same search. (b) The inventor's doubt stands.
3. **Cost:** (a) a branch per made move. (b) three bits that 4a-3 and the stored-score design also want.
4. **Killing test:** both real. (a) "requested and never read" needs counters in a probe build; (b) two counters.
5. **Fair test:** fair.
6. **Verdict: (a) merge** into "request by the child's kind" (check 4); **(b) keep**, comes back if failed null searches hold over 5% of nodes in the count of check 3.

### 4b-6. Two bodies by expectation
1. **Kind: a different road; known device** (Stockfish compiles its search per node type, for code selection).
2. **Would it work?** Unlikely. The training profile already lays out hot and cold paths per branch; two full bodies double the code that competes for the instruction cache; expectation by parity was weak here even as a signal (AUC 0.57).
3. **Cost:** a rewrite of the frame with every identity check repeated. The largest of the thirteen.
4. **Killing test:** the thresholds (8% front-end stalls, 4 misses per 1,000) are not tied to the idea: they can be met or missed for unrelated reasons. They do tell whether there is any layout prize at all, which is worth one `perf stat`.
5. **Fair test:** fair, and hard (effect and layout noise are the same size).
6. **Verdict: dead** as a project; keep the one `perf stat` line in check 4 because it is free.

---

## D. Are the two general ideas real?

**4a: "beside every number the search uses, keep a measured number that says how far to trust it."** Half real. It is a true description of a design pattern
(the brief's "signal + readers"), and the four ideas do share the shape. They share nothing else: different events (a wrong cut, a wrong root move, a wrong
reduction), different data, different readers. So one failing says nothing about the others, and one working does not prove the thought. Our own record
already holds three tests of the thought: the size of the correction (ratio 1.44, failed by rule), the distance below alpha (AUC 0.907 and -8.6 Elo in games),
improving in reductions (#345, nothing). The lesson there is the part the slogan leaves out: **a second number that ranks errors well can still lose, because
moving effort by it has a cost the ranking does not show.** The smallest experiment that tests the thought itself, where it should be strongest: reader B of
4a-1 **at equal cuts**, with the verify machinery that exists (`SV2_RFP_VERIFY`, the method of #339). Scale the reverse-futility margin by the class spread
from the log, lower the base margin until the number of cuts is unchanged, and count wrong cuts against the flat margin. No games. If a measured spread cannot
lower wrong cuts at equal cuts at the engine's most frequent cut, with a harness built for that count, the thought has failed its best case; if it can, the
other three earn their builds.

**4b: "decide what a child needs before paying for it" (1, 4, 5a).** Real, and one idea, **if** the payment is memory latency. That "if" is the whole
question, and our record points both ways (halving the entry gave 1% alone and 6% with three copies; pruning before the make gave 0.0%). One read settles the
premise for all three: time with each `PREFETCH_TABLES` bit off, alone and with three copies, plus the early path with its one-line request. If no bit is
worth 1% even with three copies, the three ideas shrink to "less L3 traffic", which only 4b-4's smaller footprint delivers.

**4b: "3 and 4 together replace the staged picker in our own way."** Partly. They do make one thing: a move source that asks a relative before scoring
(the position's own earlier visit, else its brother). That is ours, it extends the move cache, and no engine read has it. But it does not replace staging:
captures are still scored per position, and `lazy_phase1` is already a staged source. The claim to keep is the smaller one: quiets ordered by inheritance.

---

## E. Do 4a and 4b need each other?

- **4a-1 does not need 4b-4.** Its 12 bits fit `EvalEntry` today. 4b-4's fact byte would carry them later; nothing waits for it.
- **4a-2 needs one bit beside the cached eval** (same place), or it pays an attack build at every candidate q-root.
- **4a-3, 4b-5 and the stored-score design compete for the same spare bits** of the 16-byte TT entry (5 idle bits). Only one can have them; decide by evidence, not by who builds first.
- **4a-7 and 4b-3 both read "the brother just before at this ply"** and need the same per-ply parent key. They also interact: 4b-3 changes the order whose indices 4a-5's cells and late-move pruning read. Count them together, build them apart.
- **4b-2 cannot feed 4a-1 at lazy nodes:** the memo's key needs the attack maps, which are built after the lazy exit.

---

## F. My order: five checks, three of them counting runs at fixed depth

| # | run | needs | time | what each outcome decides |
|---|---|---|---|---|
| 1 | **The class log.** `corrhist_log` with the signature computed at the log site, the residual after `CORR2`, and per iteration the class of the PV's end position and whether the best move held two iterations later. | a log build; no eval-cache change; fixed depth on game positions | half a day to build, an hour to run | 4a-1: cells beat material-only and the pawn key → build reader A as fixed offsets first, table second. Spread differs between cells → run the equal-cuts test of section D. Neither → 4a-1, 4a-2, 4a-3 close together and the weak spots are an eval matter only. 4a-2 comes back only on a large mean in the safe-check cells. 4a-3's time rule lives if tagged bests fall more often after the phase control. |
| 2 | **Reduced fail lows, everything verified.** `VERIFY_MARGIN 16000` with counters: effort ratio × miss (joint), rescue per re-search node, the footprint flag of 4a-7 with "same refutation tried first", and the raise count per cell of 4a-5; the LMR shadow at cap 3 if it can run in the same build. | `ENABLE_LMR_COUNTERS`, one bucket and two flags added; fixed depth | half a day, an hour | Effort adds over distance and pays per node → three-arm games for cap 3 with the guard. Independence predicts a safe third ply → 4a-7 is the selector instead. Neither → cap 3 has no guard among these and both close. Cells: a table fitted offline for the tune, or nothing. |
| 3 | **Move-source and null counts.** In the move probe build: hit nodes ending at move 0 over all hit nodes; generated interior lists with a true brother in the buffer; at quiet-cut generated nodes the cutter's rank, today against repaired; moves changing side of the `LMP` limit; failed null searches as a share of nodes and how often the null cuts one ply deeper after a failure; requests sent and read per table by child kind. | one probe build; fixed depth | half a day, an hour | 4b-4 step 0 (over 60% → build it, it is result-identical). 4b-3 (cutter rank no worse and a brother present on over half → a tune of `LMP_BASE` and history bonuses, then games). 4b-5b (under 3% of nodes → dead). 4b-5a and 4b-1 get their unread-request numbers. |
| 4 | **The memory premise.** Production binary: time with each `PREFETCH_TABLES` bit off, alone and three copies; `SV2_PRUNE_EARLY` with and without the one-line TT request; one `perf stat` and one `perf annotate` for the shares of `ks_units`, the three cache loads, front-end stalls. | a quiet box (timed); one tiny build for the one-line arm | two hours | Decides whether 4b-1, 4b-4's record and 4b-5a are worth anything in time; gives 4b-2 its share; closes 4b-6. Timed, so it waits for a gap between queues. |
| 5 | **Free count for 4a-6** from existing game logs: moves with a second root score within 100 mp that is not a bound. | nothing, if the logs hold it | minutes | Under 3% → closed until the root keeps several real scores. |

Runs 1 to 3 are fixed depth and can share one probe build if the counters are added together; they are safe beside a games queue only in the sense that they
are not timed, and the rule against side runs on a saturated box still applies. Run 4 must not run beside games.

**Verdicts in one place.** check first: 4a-1, 4a-4, 4b-3, 4b-4 step 0. keep: 4a-2, 4a-6, 4b-1, 4b-2, 4b-4 record, 4b-5b, 4a-5 adaptive part. merge: 4a-3
(into a time rule counted in run 1), 4a-5 (into the tune), 4a-7 (with 4a-4), 4b-5a (into request by child kind). dead: 4b-6; the tag plumbing of 4a-3; 4b-2 as written.

---

## G. Which would make the engine most its own

**4a-1**, if its log comes back with structure. It is the first place where the search would read the evaluation's own concepts, it fits an engine whose
evaluation is hand-written and unevenly good, and its by-product (a table of where the eval was wrong today, by named class) is something a network engine
cannot print. The risk is the one in B: that the best use of what it finds is a plain eval fit. Even then the log is the tool that found it.
Second: **4b-3 with 4b-4 step 0**, quiets ordered by inheritance. It grows from the move cache, which is already the most unusual part of our search, and it is
cheap to count. 4a-7 would be the most striking if it worked, and is the least likely to.

## H. Not settled

- Whether `reuse_count` and `last_cutoff_index` fit a byte each; whether the game logs hold real second root scores.
- The true cost of `ks_units` per full eval in cycles (only the 6.9% of instructions is on record), so 4b-2's break-even is an inference.
- How much of the reduced-scout node mass sits in the top tenth by effort; run 2 measures it.
- The method of analogies was not read in the original; the two sources found describe it only by title and abstract.

## Sources (web)

- chessprogramming.org, "Late Move Reductions" (read): https://www.chessprogramming.org/Late_Move_Reductions
- chessprogramming.org, "Kaissa" (read): https://www.chessprogramming.org/Kaissa
- Adelson-Velsky, Arlazarov, Donskoy, "The Method of Analogy", in *Algorithms for Games* (1988), abstract page: https://link.springer.com/chapter/10.1007/978-1-4612-3796-9_3
- Gordon and Reda, "Trappy Minimax" (2006), listing: https://researchr.org/publication/GordonR06
- Crafty `hash.c` (avoid-null flag): https://sources.debian.org/src/crafty/23.4-9/hash.c · talkchess "TT avoid nullmove flag": https://talkchess.com/viewtopic.php?p=478024
- talkchess "ROC analysis of Late Move Reductions" (2013): https://talkchess.com/viewtopic.php?p=511995
- talkchess "checks in quies": https://talkchess.com/viewtopic.php?p=456961 · chessprogramming.org "Quiescence Search": https://www.chessprogramming.org/Quiescence_Search
- Static evaluation correction history (Stockfish commit page): https://m.nextchessmove.com/dev-builds/b4d995d0d910044cf4ea2ad3ee30fd1d21070cd8
- Giraffe (probability-based search): https://arxiv.org/pdf/1509.01549v1
- B* as probability-based search (Berliner and McConnell) and Smith's Bayesian search (ICGA Journal 1998) appeared in search summaries only; no page was opened and no link is given for them.
