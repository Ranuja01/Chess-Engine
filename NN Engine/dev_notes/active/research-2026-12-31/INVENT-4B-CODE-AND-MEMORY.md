# Inventions, role 4b: code, memory and caching (2026-12-30)

Six mechanisms, written to `SYNTHESIS-BRIEF.md` section "New mechanisms". **Every one is an idea, not a finding.** Nothing was built, run or
measured for this page. Numbers are from our notes and from a read of the code on 2026-12-30; anything I derived from them is marked
"(inference)". "New" means: I know of no engine among those read here that does it in this form; the skeptic checks that.

Read for this: `../RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md` §1-3 and §8, `../../reference/cpp-speed-techniques-2026-07-15.md`,
`../../reference/movegen-giants-2026-11-11.md` §3-5, `../../current/LAZY-EVAL.md`, `../../current/BASELINE_PERF.md` (progress card, current engine),
`../S3-MOVE-SOURCE-DESIGN-2026-11-11.md`, `../MOVEGEN-AUDIT-2026-11-11.md`, the F table of `../owner-cpp-ideas.md` (titles only), and in the code
`sv2::negamax`, `sv2::score_move`, `sv2::qsearch`, `sv2::lmp_before_make`, `sv2::child_reaches_late_path` (`search_v2.cpp`), `make_move`,
`prefetch_child_tables`, `buildMoveListFromReordered` (`search_engine.cpp`), the entry types and accessors of `cache_management.h`, `BoardState`
(`search_engine.h`), `PawnHashEntry`, `SideAttacks`, `ks_units` and the stage order of `placement_and_piece_eval_v2` (`eval_v2.cpp`). Of the
histories: the speed and layout parts of Berserk (§3.8), Koivisto (§3.4), Texel (table row of §3.4, §7) and Reckless (§7).
Not read: `move_gen.h` beyond what the audit quotes, the body of `ks_channels`, the root code, any PANEL file, role 4a's page.

## 0. What a node spends today (the facts the ideas start from)

About 3,000 cycles a node (1.4 to 1.6 M nodes a second in games, `BASELINE_PERF.md`).

| what | size or count | source |
|---|---|---|
| the position (`BoardState`) | 112 bytes; copied at node entry, twice more in `score_move` (one by value, one `updated_state`), again in the list builder | struct in `search_engine.h`; `MOVEGEN-AUDIT` §1.2 |
| big tables a child can touch | TT 16 B × 2^22 = 64 MB · move cache 48 B × 2^20 = 48 MB **plus a heap list per slot** · eval cache 16 B × 2^20 = 16 MB · q-cache 16 B × 2^20 = 16 MB: **four tables, five lines, 144 MB before the heap lists** | levers plan §2; `cache_management.h` |
| prefetches per made move | four, one per table (`PREFETCH_TABLES 15`, `prefetch_child_tables`); the heap list behind a move-cache slot is not requested | `make_move`, `search_engine.h` |
| other memory | from×to continuation table 134 MB, one read per quiet scored · pawn hash 2^14 entries of about 344 B = 5.6 MB (inference from the struct) · two `SideAttacks` of about 728 B each on the stack per full eval (inference) | `cache_management.h`, `eval_v2.cpp` |
| made moves pruned at once | **63% (WAC d10) and 56% (game set d12)** of all made moves; late-move pruning is 87% of them | S3 design §6b (gen 7.2; `LMP_BASE` has changed since) |
| interior lists | 43% / 39% come from the move cache; a generated list has 26.8 moves, 91% quiet; first move cuts on 94.8% of cutting cache hits and 82.5% of cutting misses | S3 design §6b, #214 |
| instructions (game12 d10, #358) | list build and ordering 15.2%, `negamax` 15.9%, `score_move` 11.4%, placement eval 9.9%, `ks_units` 6.9%, `build_side_attacks` 3.6% | levers plan §10 |
| what became time | halving the TT entry: 0.991 alone, **0.943 with three copies** · eval batches 4-5% · the training profile 7.5 to 8.4% on the bench · pruning before the make: −3.16% instructions, **0.0% time** | levers plan §2, §3; `BASELINE_PERF.md`; S3 design #209 |

Two readings I lean on. (a) The machine plays three games at once, so 96 MB of L3 is about 32 MB a game against 144 MB and more of tables: what is
fetched and how often matters more than what is executed. (b) The one failure that fits no story yet is pruning before the make. Its own note says
"not explained; a cycles-and-cache-misses read would separate these". Idea 1 is a guess at the cause with a test.

## 1. The tail as a batch: a child is a key until it needs a board  ·  new  ·  same search  ·  PROBABLY WRONG, and the one that would matter most

**1. Mechanism.** At a null-window node with 1 to 3 plies left, the moves after the first few are almost all decided by three cheap facts about
the child: its key, its TT entry, and whether the move gives check. Today each such move is handled alone and in full: the 112-byte position is
built, four table lines are requested, the repetition test and two check tests run, the TT is read, late-move pruning returns, the position is
dropped. Instead, treat the run of late quiet moves as one batch in three passes over the list: (i) compute every child's key, castling rights and
en passant square from the move (the code exists: `child_reaches_late_path`) and request **only the TT line** of each; (ii) by then the lines
have arrived together, so read them in list order and apply `lmp_before_make`'s tests exactly as written; (iii) any move the tests do not prune
(a check, a killer, a TT entry that decides, a move below the limit) is made and searched the normal way at its place in the order. The alpha bound
cannot move inside a null window without a cutoff, and a cutoff only wastes the requests already sent, so results are the same. Precisely: a new
loop in `sv2::negamax` around the existing `SV2_PRUNE_EARLY` block, with a key array of at most 64 entries per ply; requests in groups of 8 so the
core's fill buffers are not exhausted.

**2. Why it could work.** (a) 56-63% of made moves are pruned at once, about 20 M on the WAC bench. (b) `SV2_PRUNE_EARLY` already removes the make
for them and saved 3.16% of instructions. (c) It gained no time. My guess at why: on the normal path `make_move` requests the child's TT line and
some 100 cycles of other work pass before the read; on the early path `child_reaches_late_path` computes the key and **reads the line in the same
breath**, so each pruned move waits for memory with nothing else to do. The instructions went and a stall came. (d) A batch turns 20 serial waits
into 3 groups of overlapping ones, and drops three of the four requests, which nothing reads for a pruned move: about 1.8 unread lines per node
pulled through a shared L3 (inference: 3 × 22.7 M over about 37 M nodes). **Step I trust least: (c).** If the TT read was already an L3 hit of 40
cycles, the batch gains little with one copy running; like the TT pack, it would then show mainly with three copies.

**3. Nearest.** Berserk's request on the key predicted before the move is made (`TTPrefetch(KeyAfter(board, move))`, +11.83 with lazy accumulator
updates, `BERSERK-HISTORY.md` §3.8): one move ahead, for the move about to be searched. `owner-cpp-ideas.md` F21 (request the next child's lines
while the current child is searched): one ahead, all four tables. Networks batch evaluations in tree search on graphics cards. A batch of sibling
*decisions* in an alpha-beta search I have not seen (inference).

**4. Kills it in under an hour.** On today's binary, the WAC bench pinned, `SV2_PRUNE_EARLY=1` against 0 (same tree), under `perf stat` and
`perf annotate`: the share of all cycles on the load of `accessSearchEvalCache` inside `child_reaches_late_path`, once alone and once with two
other benches running. **Dead if that load holds under 1.5% of cycles alone and under 3% with three copies.** A second read without perf: the TT
bit of `PREFETCH_TABLES` off on the normal path; if time moves by less than 1%, TT latency is not the cost and the guess in (c) is wrong.

**5. Cost.** A key array per ply (512 bytes, L1), one extra pass over the tail. Code in the hottest function, so the layout moves: both arms need
their own training profile before time is compared. No table grows.

**6. Character.** None in play. In the code, the first place where the search works on a set of children and not on one: the base for idea 4's one
line per position, and later for testing several children's stand-pat at once.

**Pair.** Add + save. The spending half is the early path we have (`SV2_PRUNE_EARLY`, off, level in time); the saving half is the grouped request,
which never existed. The evidence that they depend on each other is the 0.0% itself. **Fair test:** same tree, so time only: pinned bench in
rotation ×8, alone and three at once, each arm built with its own profile. **Closes it:** time ratio above 0.99 in both settings.

## 2. King safety keyed by what it reads  ·  new combination  ·  same search

**1. Mechanism.** `ks_units` runs twice per full eval and reads only a small part of the board: the king's zone, the squares from which the king
can be checked, the pieces whose attack sets reach those squares, the shelter. Most moves change none of it for at least one king, yet the whole
computation is repeated at every full eval. Give it a memo keyed by its inputs. After the attack sets are built (they are needed anyway for
mobility and threats): region R = zone ∪ the queen and knight lines from the king square; signature = a 64-bit mix of the king square, R, the
shelter key from the pawn entry, whether the enemy has a queen, and for every piece of both sides (type, `piece_att & R`), summed so the order
does not matter. A direct-mapped table of 4,096 entries × 16 bytes (64 KB, stays in L2) holds signature and units. A hit skips `ks_channels`. A
verify mode computes both and stops on a difference, as `pawn_hash_mismatch` does today.

**2. Why it could work.** (a) `ks_units` is 6.9% of instructions, and "king safety and attack maps" 13% in the older profile. (b) Savings in the
eval became time before (batches 1-3: 4-5%), unlike savings in the generator: this code computes, it does not wait for memory. (c) The memo also
hits across siblings and transpositions, not only from parent to child, because the key is the picture around the king and not the position.
(d) Cost of the signature: about 16 pieces × (one AND, one multiply-add), 50 to 70 cycles (inference), against several hundred for both kings.
**Step I trust least: that R really covers everything `ks_channels` reads.** I did not read its body. The contest and safe-check channels read
both sides' attack maps, and if one of them looks outside R the signature must grow until the hit rate is gone. The verify mode finds any such
case; it cannot tell in advance how much is left.

**3. Nearest.** Our own pawn hash and material cache (keyed by the inputs of a group of terms) and v1's lossless attack-layer caches. A network's
accumulator: update only what a move touched. Ethereal kept king-safety partials in its pawn-king entry (`cpp-speed-techniques` §5), which covers
the pawn part only. A memo of the piece part keyed by the masked attack picture I have not seen (inference).

**4. Kills it in under an hour.** A probe build that computes the signature at every full eval and counts hits in a 4,096-entry table, per king, on
the game set at depth 12 from warm tables. **Dead if the hit rate is under 40% per king**, or if the verify mode cannot reach zero mismatches
without R growing to more than half the board. Before any build: per-line cycles of `ks_units` and `ks_channels` in an existing perf record;
**dead if together under 5% of cycles.**

**5. Cost.** 64 KB that competes for L2 with the slider tables (about 105 KB) and the histories; 50-70 cycles per full eval on a miss, so below
a hit rate of about 20% it loses (inference).

**6. Character.** Keeps our king safety exactly as it is and makes it cheaper, which leaves room for the parked king-safety additions that were
too dear. No resemblance to another engine is added.

**Pair.** Signal + readers, later: with the units known before the expensive part runs, the lazy exit could use the exact king-safety value in
place of the parent's, where the crowded-king guard blocks it today (that guard carries 5× the error tail, `LAZY-EVAL.md` §3). That second half
changes values and needs the SF18 leg; the memo alone does not. **Fair test:** same search: 117-million-style verify, then pinned time.
**Closes it:** time ratio above 0.99.

## 3. The brother's list: order a new node by repairing its sibling's order  ·  new  ·  changes the search

**1. Mechanism.** A generated list (57-61% of interior lists) is built from nothing: every quiet is scored with a read into a 134 MB table, then
all are sorted. Yet the buffer it is written into, `g_moveBuf[ply]`, still holds the ordered list of the node searched just before at this ply,
which is usually the sibling: the same position but for the opponent's last move. Use it. Generate the legal moves as today but **unscored**; keep
captures scored and placed as today (their values depend on the position); then walk the sibling's quiet order and emit each move that is still
legal (membership by two arrays of 64 masks, 1 KB), sibling's cutting move first; score and insert only the quiets the sibling did not have, and
those from or to squares the opponent's two different moves touched. No sort. A per-ply parent key says whether the buffer really holds a sibling;
if not, today's path runs.

**2. Why it could work.** (a) The cost: scoring and sorting are the larger half of the 15% list function (`MOVEGEN-AUDIT` §4: its own 10.5%
against 9.7% for generation), and each quiet scored is a probable cache miss (W7). (b) The order: on a revisit the first move cuts 94.8% of the
time, on a first visit 82.5%. The gap is what a position's own experience is worth; a sibling's experience is the nearest thing to it that exists
on a first visit, and killers pass on only two moves of it. (c) Staleness is not a risk by itself: a frozen local order beat a re-sort by current
history when tested (`MOVEGEN-AUDIT` §3). **Step I trust least: (b).** The opponent's move is exactly what differs, and the right reply to it is
the thing a sibling cannot know; history and the counter move do know something about it. The repair of moves near the touched squares is my
answer, and it may not be enough.

**3. Nearest.** Killers and the counter move (one or two moves from siblings), Berserk's "caching the two previous moves" at the root (+2.56 with
root LMP), our own move cache (the same position only). Incremental move generation from the 1990s patched the *set* of moves; this patches the
*order* and regenerates the set.

**4. Kills it in under an hour.** In the existing move probe (`SV2_MOVE_PROBE`), at every generated list whose buffer holds a true sibling: the
index the cutting move would have had in the repaired order, beside its index today. No search changes, so one bench run. **Dead if the first-move
cut rate of the repaired order is more than 3 points under today's (82.5% WAC, 81.6% game set), or if a true sibling is in the buffer on fewer
than half of the generated lists.** Second count, already asked for in `MOVEGEN-AUDIT` §7 and never made: the split of `generateLegalMovesReordered`
between scoring, sorting and the rest; **dead as a speed item if scoring + sorting are under 4% of time** (it could still live as an ordering item).

**5. Cost.** 1 KB of masks and 8 bytes per ply; one pass over the sibling's list (about 27 moves × a few cycles). It adds nothing on cache hits.

**6. Character.** This is the move cache's idea carried one step further: the engine already believes that an ordered list is knowledge worth
keeping; here the knowledge passes between brothers and not only between visits. It moves us away from the staged picker everyone has, and it
answers S3's question ("do not score quiets a node will never need") by another road.

**Pair.** Cut + guard with **late-move pruning**: LMP cuts by index, so a better order of the first few quiets is the guard that lets the index
limit drop. Tested alone the order may read level; the pair is order + `LMP_BASE` one lower. **Fair test** (`JUDGING-SEARCH-IDEAS.md`): history
bonuses and `LMP_BASE` were tuned around today's order, so a short tune of those two with the new order before games. **Closes it:** the count
above, or games below −1σ after that tune.

## 4. One line per position, and what its spare bits carry  ·  new combination (its core is the known design; the parts in **bold** are not)  ·  changes the search slightly

**1. Mechanism.** Today one position's knowledge lives in four tables under nearly the same key. Put it in one record of 32 bytes, two records
per cache line (one kept by depth, one always replaced): key 32 bits · TT score, depth, bound, move (8 B) · static eval and **its positional part
for the lazy estimate** (6 B) · q-score and flag (5 B) · **the first four moves of the ordered list as 16-bit moves (8 B), most recent cutter
first** · **one byte of facts the evaluation already computed** (crowded king, advanced passer, a piece attacked by a cheaper one, each side's
king-danger bucket). 2^22 records = 128 MB, or 2^21 = 64 MB, against 144 MB plus heap lists today. The parent reads the line once for the child's
TT test; the child's q-cache and eval-cache reads are then the same line, already in L1. One request per made move instead of four.

Step 0 needs no new table and keeps the search the same: `MoveEntry` has 6 bytes of padding and two 32-bit counters that fit in a byte each
(inference from the struct). Put the first four moves there. A cache hit then plays move 0 straight from the slot and touches the heap list
(a second, unrequested line, plus the copy and the killer splice) only if move 0 does not cut, which is about 5% of cutting hits.

**2. Why it could work.** (a) Our strongest speed result is of this kind: 64 MB less table gave 1% alone and 5.7% with three copies. This removes
80 MB of slots, the heap lists, and two to four line fetches per node. (b) The fact byte costs nothing to read, since it sits beside the value
every node reads; it is the cheapest possible way to let the search read the evaluation's concepts, which no part of it does today (brief,
"What is really ours"). **Step I trust least:** q-nodes are the majority, and in one table their records push out the deep ones. The two-per-line
rule is the standard answer; whether it holds at 2^21 lines in a 40+0.4 game is not known.

**3. Nearest.** Every engine read here keeps eval and move in the TT entry (Berserk 10 bytes, Koivisto #171), and uses depth 0 for qsearch. That
part is catching up, and levers plan T3 already has it on paper. Not found elsewhere: several ordered moves per position (our `MOVEGEN-AUDIT`
option C, never built), the lazy estimate's part, and a fact byte published by the evaluation.

**4. Kills it in under an hour.** `perf annotate` on a bench with three copies running: cycles on the loads of `probeQCache`, `accessCacheNewPos`
(eval cache) and `fillMoveGenCache` with its copy. **Dead if the three together hold under 4% of cycles** (then the lines are arriving in time and
the gain is only L3 room). For step 0: count cache hits whose node ends at move 0; **dead under 60% of hit nodes** (expected about 90%, inference
from the 94.8%).

**5. Cost.** The eval cache's key leaves out castling and en passant today; in a record it would not, so a few eval hits are lost. Different
collisions, so the tree changes while every value stays right. A 32-bit stored key with the index checks 53-54 bits (as T3 already accepts).

**6. Character.** It keeps what is ours in the move cache (a position remembers an order, not one move) at a sixth of the cost, and gives the
evaluation a voice in the search without a call.

**Pair.** Signal + readers: the fact byte is a signal with no reader yet; its readers are role 4a's business (a guard for a bolder cut is the
obvious one), and the byte makes any of them free to try. Also the base of `TT-EVAL-DESIGN-2026-12-30.md`. **Fair test:** step 0 on time alone.
The record: values identical, so the hygiene rule fits (self-play z > −1, judges z > −1), at 40+0.4 as well as 10+0.1 because of table pressure.
**Closes it:** the perf count; or time ratio above 0.98 with three copies.

## 5. A node remembers how it ended  ·  new use of spare bits  ·  part (a) same search, part (b) changes it

**1. Mechanism.** Each visit of a position ends in one of a few ways: reverse futility, a null-move cut, a null move tried and failed, a cut by
move 0, a cut by a later capture or quiet, no cut. Store that in 3 bits: the move-cache slot has room, and its line is already requested at make
time, so reading it at node entry costs nothing; the TT entry has 5 idle bits as well (`gen`, read only under `TT_REPL_FIX`, which is off).
(a) Same search: use the memory to choose **what to fetch**. A position that last ended before its move loop needs no move-cache line; one that
ended in its loop needs the heap list too, which nobody requests today. With (a) alone the parent can also decide from what it knows: a late quiet
at a depth where late-move pruning applies needs the TT line only (idea 1's observation without the batch, a change of a few lines in
`prefetch_child_tables`). (b) Changes the search: a position whose null move **failed** on the last visit at one ply less skips the null search
and goes to its remembered move.

**2. Why it could work.** (a) Of four requests per made move at most one is read for the 56-63% pruned at once; unread lines push useful ones out
of an L3 shared by three games. (b) A null search that fails costs a reduced subtree and returns nothing but the mate-threat flag; why a pass loses
(a threat, zugzwang) tends to persist one ply deeper. **Step I trust least: (b)'s persistence.** One ply deeper is exactly when a null move
that failed narrowly starts to cut.

**3. Nearest.** Stockfish and others skip the null move when the TT holds an upper bound below beta: an inference from a score. We cannot make it
(scores are stored by the parent, the node TT is off), and this is the direct record instead. Selective prefetch by a remembered outcome I have
not seen (inference).

**4. Kills it in under an hour.** (a) Counters in a probe build: lines requested and lines later read, per table. **Dead if under 25% of requests
go unread** (I expect over 50% for three of the four tables). (b) Two counters at the null-move site: of positions whose last visit recorded a
failed null move, how many cut by null move now; and the nodes spent inside failed null searches. **Dead if the null move now cuts on more than
25% of them, or if failed null searches hold under 3% of nodes.**

**5. Cost.** (a) saves requests and adds one branch in `make_move`. (b) one read of a line already in cache.

**6. Character.** The owner's idea of the move cache, a position that learns from its visits, extended from "which move" to "which work".

**Pair.** (b) is a cut whose guard is the record itself; its natural partner is `SV2_NULL_THREAT` (off), which is the only reader of a failed
null search today. **Fair test:** (a) time, alone and with three copies. (b) games after the count; no retune needed first, it removes work at
unchanged margins. **Closes it:** the counts, or (b) below −1σ in self-play.

## 6. Two bodies by what the node expects, not by side  ·  a different road  ·  same search  ·  probably wrong

**1. Mechanism.** The search body is compiled twice, once per side (`negamax<RootSide>`, `score_move<RootSide>`), a leftover of the old max / min
pair: the two differ in a sign. Keep two bodies but split them by something that changes behaviour: **expected to cut** and **expected to fail
low**, children the opposite of their parent, a re-search switching bodies. The sign becomes a runtime value. Each body then has a sharp profile
for the compiler's training run: in one, "the first move cuts" is nearly always true and the path eval → reverse futility → null move → first
move → return can be laid out straight; in the other the move loop is the straight path and the cut exits are cold.

**2. Why it could work.** (a) Layout is the largest speed lever this project has measured: the training profile alone is worth 7.5 to 8.4% on the
bench and 12.5% in a 40-game read; `NN Engine/CLAUDE.md` warns that adding code can move speed by tens of percent through layout. (b) Today both
bodies see the same mix of cut and fail-low nodes, so the profile is an average and the split by side buys nothing but a folded sign.
**Step I trust least: that a mixed profile leaves anything on the table.** The processor's own predictor already separates the two cases by
history, and a runtime sign costs a few instructions in every score comparison.

**3. Nearest.** Stockfish compiles its search per node type (root, PV, non-PV), for code selection. The expected node type as a *signal* read weak
here (AUC 0.57 for reductions, levers plan §7); as a *layout* device it needs no accuracy beyond the parity.

**4. Kills it in under an hour.** `perf stat` on the bench: branch misses per 1,000 instructions and `stalled-cycles-frontend`, and from `nm -S`
the size of each `negamax` and `score_move` instance. **Dead if frontend stalls are under 8% of cycles and branch misses under 4 per 1,000
instructions, or if the two bodies together are under 32 KB** (then they share L1 without trouble and the predictor has nothing to gain).

**5. Cost.** A real rewrite of the frame (the sign at every use, the per-side knobs `NULLMOVE_CURDEPTH_MAXI / _MINI`, `FIX_MIN_RD1`), with every
identity check of the ply-1 port to repeat. No memory.

**6. Character.** None in play; it would finish the move from the old max / min code to one frame.

**Pair.** No partner found. **Fair test:** same tree; both arms with their own profile, pinned, ×8 or more, because the effect and the layout
noise are the same size. **Closes it:** the perf count, or a time ratio above 0.99.

## 7. Same search or not, and the killing test, in one table

| # | idea | kind | search | killing observation → value that kills |
|---|---|---|---|---|
| 1 | the tail as a batch | new | same | cycles on the TT load in `child_reaches_late_path`, `SV2_PRUNE_EARLY=1` → under 1.5% alone and under 3% with three copies |
| 2 | king safety keyed by what it reads | new combination | same | signature hit rate in 4,096 entries → under 40% per king; or `ks_units` + `ks_channels` under 5% of cycles |
| 3 | the brother's list | new | changes | first-move cut rate of the repaired order on generated lists → more than 3 points under today's; or scoring + sorting under 4% of time |
| 4 | one line per position; step 0 the list head in the slot | new combination | step 0 same; record changes (values equal) | cycles on the q-cache, eval-cache and move-cache loads with three copies → under 4% together; step 0: hit nodes ending at move 0 → under 60% |
| 5 | a node remembers how it ended | new use | (a) same, (b) changes | (a) requested lines never read → under 25%; (b) null move cuts after a recorded failure → over 25%, or failed null searches under 3% of nodes |
| 6 | two bodies by expectation | different road | same | frontend stalls under 8% and branch misses under 4 per 1,000 instructions; or both bodies under 32 KB |

All "same search" items are judged on time only, with the standing cautions: both arms get their own training profile, pinned runs in rotation,
alone and three at once, and instructions are not evidence.

**The two I think are probably wrong:** 1 (the direct evidence, 0.0% from pruning before the make, is against its whole family, and my
explanation of that number is a guess) and 6 (the predictor likely does this already). **If 1 is right it matters most:** it acts on more than
half of all made moves, and it is the door to working on children as a set. **The one I believe in most:** 4, because it follows from the only
large speed result we have, and its step 0 is small and result-identical; of the ideas that are new in kind, 3.

## 8. Things I looked at and dropped (so nobody repeats the walk)

- **Vector units for sorting the list or scoring it by gather:** the sort is 1-2% after `SORT_KEYED`, and a gather on this processor is no faster
  than eight loads (inference). Idea 3 removes the sort, which is better than a faster one.
- **Per-piece attack sets carried from parent to child:** a per-node attack memo was identical and not faster (08-25); the lookups are cheap.
  Idea 2 skips the consumer, not the lookups.
- **Predicting the child's lazy exit in the parent from an incremental cheap part:** exact for quiet moves, but to stay result-identical it still
  needs the child's TT, q-cache and eval-cache reads, so it saves only warm instructions: the class that gained 0.0%. It becomes worth a look only
  if idea 1's test says the stall was the cause.
- **A helper thread on the core's second hardware thread that fills the eval cache ahead of the search:** large on paper, but it makes results
  depend on timing (a lazy estimate becomes an exact value when the cache happens to be warm) and it is a second thread under a single-thread
  goal. Not for us.
- **A middle tier of lazy eval from set-wise attack fills (AVX2):** at best the 4 points of extra fires that `keep_m1000` bought, and that arm
  failed its SF18 leg.

## 9. How the ideas fit together

Ideas 1, 4 and 5 are one line of thought at three sizes: **decide what a child needs before paying for it.** Idea 5(a) is the smallest form (fetch
only what will be read), idea 1 is the same for whole runs of children (keys first, lines together, a board only for the few that need one), and
idea 4 removes the question by giving a position one line, at which point 5(a) is absorbed and 1's batch requests one line per child with
nothing wasted. If 4 and 1 both worked, a late move at a shallow node would cost a key, one line that arrives with its brothers', and a handful
of tests, where it costs a 112-byte board, four requests and three function entries today; the board would be built for perhaps a third of the
children. Ideas 3 and 4 fit the other way round: both treat an ordered list as knowledge. Idea 4 keeps the head of a position's own list in its
line, idea 3 lets a first visit borrow its brother's order, and together they are a move source that scores from nothing only when it has no
relative to ask, which is our own alternative to the staged picker and keeps the move cache's idea while dropping its weight. Idea 2 stands
apart and is safe to do at any time; its value grows with every king-safety term added later. Idea 6 is independent of all of them and should be
tested last, since every other change moves the layout it tries to exploit. An engine with 4, 1 and 3 in it would spend its memory traffic on
one line per position, its instructions on the children that are really searched, and its ordering on what the tree has already shown; in play
it would look the same and reach about the same depth sooner, and the search would for the first time hold a byte of the evaluation's own
judgement at every node, ready for whatever role 4a wants to read from it.
