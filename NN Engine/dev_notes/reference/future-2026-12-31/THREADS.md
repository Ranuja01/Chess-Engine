# Threads: how engines went from one search thread to many, and what stands in our way (2026-12-31)

Reading brief: `README.md` in this folder. Sources are the prepared histories in `E:\chess_data\engines\histories\<engine>\`
(`logs\<release>.txt`, `src\<release>\`, single `git show` calls) and our own named files. A commit is cited as
`engine hash`; code as `release file function`. Dates are the logs' own. "(inference)" marks a statement with no source.
Nothing here changes today's plan; strength tests stay single-threaded.

## 1. The short version

- **Every engine read ended on the same design: "lazy" shared-table search.** Each thread runs the whole iterative
  deepening on its own copy of the position; the only thing they must share is the transposition table. Stockfish
  replaced nine years of split-point code with it in one commit (`stockfish ecc5ff66`, 344 lines in, 729 out). Texel
  tried harder designs before and after; the others never built anything else.
- **The first version is small once the state is per thread.** Weiss's whole first version: 211 lines in, 83 out, ten
  files, helpers run the same search and "only the main thread's search results are used": +172.4 ± 33.2 for 8 threads
  against 1 at 5+0.05 (294 games), 20,000 games without a crash (`weiss f9361f5`). It was that small because the
  position, history, killers and principal line already sat in one structure per search (`weiss v0.10 types.h`
  `SearchInfo`, `v1.0 types.h` `Thread`).
- **That is our gap.** Our search keeps its per-search state in about forty file-scope arrays and flags and about 150
  counters (§6). None of them is hard alone; together they are the work. The board itself is not a problem: it already
  travels as `state_history` by reference.
- **The transposition table is shared without locks everywhere.** Stockfish, Ethereal, Weiss and Berserk accept torn
  entries and guard the uses (`stockfish sf_18 tt.h` comment: "we even allow racy updates"). Texel stores `key XOR data`
  in two atomic words so a torn entry fails the key test (`texel 1.12 transpositionTable.hpp`). **Our 16-byte entry is
  exactly two 8-byte words, so Texel's form fits it with no size change** (§6, §7 step 6).
- **Three pieces of our state cannot be shared as they are:** the move-list cache (each slot owns a heap list: a
  second writer is a crash, not a wrong score), the code that keeps a pointer into a table entry and reads or writes
  it later (eight probes in `search_v2.cpp`), and the pawn and material caches of the evaluation (returned by pointer and
  filled in stages).
- **One table is too big to give each thread:** the from-to continuation history is 134 MB (`cache_management.h`
  comment at `g_cmh_dirty`). It must be shared with races accepted, or re-keyed small first. Stockfish shared exactly
  this table at first and measured sharing as slightly *better* up to 7 threads (`stockfish 5c58d1f5`).
- **What it is worth, as quoted:** Stockfish's own figure in 2019: 8 threads gain about 320 Elo over 1 thread at the
  same short time control, and lose 66 against 1 thread with 8 times the time (`stockfish 217840a6`). No log read here
  quotes 2 or 4 threads against 1.
- **Most of the cleverness added later was simplified away.** Depth skipping by thread: added by Stockfish, Ethereal;
  removed by both (`stockfish 66818f2e`, `ethereal bd3d639`). Coordination between threads: added, removed
  (`stockfish 217840a6`, `a0e2debe`). Reductions by thread count: added four times, removed (`stockfish 79261bec`).
  What stayed: choosing the best thread by a vote, and (2025-26) sharing the correction history.
- **The first version should not choose between threads at all.** Main thread's move only (Weiss, Berserk for two
  years, Koivisto). Choosing the best thread came later everywhere and was worth single digits (+6.0 ± 3.7 at 8
  threads, `berserk a3ee199`).
- **Only the main thread should look at the clock and set the stop flag.** Every engine arrived there after a bug
  (`stockfish 05513a66`, `weiss 5f24e77`, `reckless 6e13cf2`, `koivisto 4fd0caa5`).
- **Threaded changes are tested separately and expensively.** Stockfish runs each one at 8 threads with its own bounds,
  after a single-thread check for no change; a thread sanitizer build and a multi-thread valgrind run are in its
  continuous tests (`stockfish 3cb02004`, `9d95d43c`). A threaded bench is not deterministic; the single-thread bench
  stays the fingerprint.
- **For our machine (one socket, 8 cores) NUMA, processor groups and large-page work do not apply.** They mattered
  from 9 threads up on multi-socket machines (`stockfish bc3b148d`).

## 2. How each engine did it

### Stockfish

**Split points, 2008 to 2015.** From the first release the search handed part of a node's move list to idle threads
("split point"), with a lock per split point. The log of these years is mostly repairs: "Fix some races in SMP code"
(`43fa3a4d`, `c67b9916`), "Fix a possible crash in thread_is_available()" (`de17652e`), "Fix race while exiting"
(`c465f4c4`), "Fix subtle race with slave allocation" (`51e8efda`), "Careful SMP locking - Fix very occasional hangs"
(`613dc66c`). State moved per thread piece by piece: material table (`899b9455`, 2008), history (`b4a04d80`, reverted
`b45936a8`), generated moves (`800410ee`). The last improvement of the design balanced threads between split points:
0 to +50 at 16 threads depending on the machine, +6.2 ± 3.9 at 8, nothing at 4, 2 and 1 (`d65f75c1`).

**Lazy shared-table search, `ecc5ff66` (2015-10-06, release sf_7).** "Start all threads searching on root position and
use only the shared TT table as synching scheme."
- Per thread (`sf_7 thread.h` `class Thread`): the position (`rootPos`), root moves, pawn and material tables, endgame
  tables, butterfly history, counter moves, `rootDepth`, `completedDepth`, node-call counter. The comment there gives
  the reason for per-thread pawn and material tables: "once we get a pointer to an entry its life time is unlimited and
  we don't have to care about someone changing the entry under our feet".
- Shared: the transposition table, and at first the counter-move history table (`sf_7 search.cpp`
  `CounterMovesHistory`, file scope).
- How threads differed: in the first commit a helper started each iteration at
  `main depth + 3 * log(1 + thread index)` (`git show ecc5ff66`, `search.cpp`). By the release this was a skip rule: a
  helper skips an iteration when a bit pattern of its index and the depth says so (`sf_7 search.cpp` `Thread::search`,
  `HalfDensityMap`; `38adb487` "Distinct iteration paths", `9a10313a`).
- Best move: first the main thread's; then "Pick bestmove from the deepest thread" when it also has the better score
  (`27c5cb59`; `sf_7 search.cpp` `MainThread::search`: `completedDepth` greater and score greater).
- Stop: one atomic flag `Signals.stop`, read with relaxed order at each node (`sf_7 search.cpp` `search`). A timer
  thread existed and was removed (`9c920586`); from `05513a66` (2017) only the main thread checks the time.

**After.**
- Counter-move history made per thread (`5c58d1f5`, 2016): see §3, the one measured case of "shared is better at few
  threads, per thread at many".
- Thread vote for the best move (`d96c1c32`, 2018): each thread votes for its move with weight from its score above
  the worst thread's score and its completed depth. Formula changed (`67ae53b0`), simplified (`66820a26`), mates always
  win the choice (`9d3a2eca`, `84f3bf59`). Today (`sf_19 thread.cpp` `ThreadPool::get_best_thread`): vote weight
  `score - minScore + 14`, no depth term; ties go to the longer line.
- Time manager reads all threads: best-move changes averaged over threads (`1982fe25`).
- NUMA: thread binding from Texel's code (`0d9a9f5e`, 2016), only above 8 threads (`bc3b148d`); rebuilt in 2024 with
  network weights copied per node (`a169c78b`).
- **Shared histories, 2025-26.** Correction history shared between threads (`1a67ccc7`), then pawn history
  (`969285fa`), then continuation history (`f9b002cf`). Writes are relaxed atomics of 16-bit values (`sf_19 history.h`
  `StatsEntry` with `RelaxedAtomic`, `misc.h`). Table size grows with the thread count
  (`next_power_of_two(threadsInNumaNode)`, text of `969285fa`); grouped by shared L3 cache (`b4d4eecf`).

### Ethereal

- 2015: a first threaded search existed and was deleted: "since this engine is only to run on one core, no threading
  is needed" (`099a935`).
- **`d456f40` (2017-12-10, V8.60) "Add LazySMP".** 37 files, 807 in, 989 out. Per thread (`V8.60 thread.h`): board,
  principal line, pawn table, killers, history, node count, a `jmp_buf` to leave the search. Shared: the table, one
  mutex for the bookkeeping between iterations, the time figures. A thread starting depth d skips to d+1 when half the
  others are already at d or beyond, and a thread that finishes a depth aborts the others still on it
  (`V8.60 search.c` `iterativeDeepening`, `ABORT_DEPTH`). Any thread could report and stop the search.
- Later: abort flag made atomic (`2014901`); aspiration windows no longer read other threads' results, because "there
  was never any real guarantee that info->values and info->depth would have proper values, as seen by an individual
  thread, due to the unlocked and non-atomic nature of the SearchInfo structure" (`73f3b78`); a skip scheme from Laser
  (`46fcdbc`); then no skipping at all, "a pure form of Lazy SMP" (`bd3d639`); a 512 KB evaluation cache per thread
  (`16b9796`); best line chosen by depth and score (`cc12382`), fail-highs included (`be799ba`).
- Final form (`v14.00 thread.h` `struct Thread`): everything per thread, each table aligned to 64 bytes: pawn-king
  table, killers, counter moves, history, capture history, continuation history, network accumulator stack. One global
  `volatile int ABORT_SIGNAL`; helpers `continue` past all time logic (`v14.00 search.c` `iterativeDeepening`,
  `if (!mainThread) continue`); the choice is `select_from_threads` (equal depth and greater score, or a nearer mate, or
  greater depth without losing a nearer mate).
- Table entry: 10 bytes, three per 32-byte bucket, no lock, no check word beyond a 16-bit key
  (`v14.00 transposition.h`).

### Texel (its own road)

- **1.03 (2013): a split-point design of its own.** Work queue of split points ranked by an estimated probability of
  being useful; helper threads take the best one (`texel 316d19f`, `7800790`). The table was made "thread safe" first
  (`3fb8e34`). A helper failing high may interrupt the master: +5.8 at 120+1, 4 cores, 4,000 games (`9cf781e`).
- **1.07 (2017): removed** ("Removed most of the old SMP implementation", `2042009`) for a lazy design plus a cluster
  mode over MPI that shares table changes between machines (`85cce8d`). Merge note: "-9.3 elo ... at 6+0.06 1 core,
  although the regression is only on NUMA hardware when running multiple simultaneous non-NUMA aware instances"
  (`a399dc4`).
- **Then "approximate ABDADA"** (`943a864`): a table entry carries a busy bit; a move whose child is being searched by
  another thread is put off to a second pass. "Small loss at 1 core, -1.7 elo ... Big win at 16 cores, +18.4 elo ...
  after 2000 games at 24+0.24". Code: `1.12 search.cpp` (`abdadaExclusive`, `BUSY`), `transpositionTable.hpp`
  (`setBusy`).
- Table entry: two `std::atomic<U64>` words, the key stored as `key ^ data` (`1.12 transpositionTable.hpp`). Killers
  and history per thread, copied from the main thread at start (`5f1ea66`, `73d4d08`). A 512 KB evaluation hash per
  thread: +5.8 after 37,100 games at 1+0.08 (`464ce9a`).
- NUMA binding (`0769924`, 2014), Windows processor groups (`8dd61c8`), large pages (`14b7688`, `6fd1c7e`).

### Berserk, Koivisto, Weiss, Reckless

- **Weiss `f9361f5` (2020-05-09):** described above. Then: only the main thread checks time and prints
  (`5f24e77`, "avoids helper threads quitting search before the main thread"); table cleared by several threads
  (`89f93e1`); a double join when the move came from a tablebase or book (`722bd1b`); helpers may pass the depth limit
  so fixed-depth searches keep their speed (`e51b3a5`); `volatile` replaced by atomics three years later (`b5bb91d`).
  It still plays the main thread's move (no vote found in its log). Entry: full 64-bit key, move, score, depth, bound;
  no lock (`v1.0 transposition.h`).
- **Berserk `9ca4f89` (2021-04-11, 4.0.0):** the commit text lists the road: search moved to its own thread, "working
  through seg faults", any thread may leave when it sees the time is over. Results only from the main thread
  (`0deb18e`). Two years later: sleeping thread pool from CFish, merged although it lost −1.8 ± 1.7 at 8 threads
  because it "will improve reliability at high thread counts" (`494ebe1`); "Protect against SMP Race Conditions"
  (`5081326`: the stored evaluation is read once and may be "unknown"); best move from any thread +6.0 ± 3.7 at 8
  threads 4+0.04 (`a3ee199`); vote +3.5 ± 3.2 (`a9a2943`); correction history shared +4.2 ± 2.2 at 8 threads
  (`03cebd6`). Per thread today (`14 types.h` `ThreadData`): board, root moves, all histories, corrections,
  accumulators, atomic node count.
- **Koivisto `e055ca1a` (2020-09-06):** "Basic smp implementation / no locks cuz slowdown"; two days later "scales up
  to 32 threads" (`ff026bd3`). No figures. Stop only from the main thread (`4fd0caa5`). One later patch was undone
  "due to SMP issues" (`5433074a`, 1,136 lines).
- **Reckless `df2a618` (2024-03-13):** 146 lines in, 38 out, eight files; no figures. Later: node counter for many
  threads (`51309de`); vote +11.6 ± 5.9 at 8 threads 4+0.04 (`867dc4f`), found disabled by a later change for months
  (`ab53147`); stop flag only from the main thread (`6e13cf2`); persistent pool with NUMA +14.4 ± 8.7 at 120 threads
  (`bc56feb`); a soft stop decided by a vote of threads +4.5 ± 2.9 at 8 threads 25+0.25 (`b427f0c`); search constants
  tuned with threads on (`5ab9cba` and five more sessions).

### Summary table

| | first form | threads differ by | shared | best move | stop |
|---|---|---|---|---|---|
| Stockfish | split points 2008; lazy 2015 | start depth, then skip pattern, then nothing; today window +(index mod 8), one null-move ply on odd threads | table; counter-move history until 2016; from 2025 corrections, pawn and continuation history | deepest with better score, then vote | one atomic flag; main thread checks time |
| Ethereal | lazy 2017 | skip when half are at that depth, Laser's scheme, then nothing | table only | any thread at first; depth and score | atomic flag; main only |
| Texel | own split points 2013; lazy 2017; ABDADA 2017 | busy bit in the table | table (two atomic words, XOR key) | main thread takes helpers' finished results (`8e19ed1`) | main; helpers interrupt it |
| Weiss | lazy 2020 | nothing | table only | main thread | main only |
| Berserk | lazy 2021 | nothing found | table; corrections from 2026 | main (`0deb18e`), then any, then vote | any thread that sees the time is over (`9ca4f89`); later form not read |
| Koivisto | lazy 2020 | not read | table | not read | main (after fix) |
| Reckless | lazy 2024 | noise in reductions for helpers (2026) | table; some histories and corrections | vote | main (after fix) |

## 3. What it was worth

**Threads against one thread**
- Stockfish, quoted from its testing wiki in `217840a6`: "At STC, 8 threads gain roughly 320 Elo, vs sequential at the
  same time, however, loses 66 Elo against a single thread with 8x more time."
- Weiss first version: +172.4 ± 33.2, 8 threads against 1, 5+0.05, 128 MB, 294 games (`f9361f5`). The bounds were
  [0, 5], so this is a stopped test, not a measurement of size.
- No log read gives 2 or 4 threads against 1. (inference: the gain per doubling falls with each doubling; the 320 for
  three doublings above is the only anchor.)

**Lazy against split points (Stockfish `ecc5ff66`)**
- 3 threads, short control: failed the no-regression bounds [-3, 1] (LLR −2.95, 40,232 games).
- 3 threads, long control: passed [-3, 1] (28,186 games). 7 threads: passed both quickly.
- 20 threads, long control: +44.75 ± 7.6 (2,069 games); at 120 s: +28.0 ± 6.7 (2,275 games).
- So the simple design was **not** better at few threads and short games; it won at many threads, and it deleted 385
  lines net.

**Other designs**
- Texel ABDADA against its lazy form: +18.4 at 16 cores (2,000 games, 24+0.24), −1.7 at 1 core (10,000 games)
  (`943a864`).
- Stockfish "breadcrumbs" (reduce more at nodes another thread is searching): passed [0.5, 4.5] at 8 threads short and
  [0, 3.5] long (`217840a6`); removed two years later with no loss (`a0e2debe`).

**Choosing the thread**
- Stockfish deepest thread: passed [0, 5] short (26,930 games) and long (7,783) (`27c5cb59`). Vote: passed short and
  long; a 31-thread long test was stopped at +1.7 [−0.7, +4.1] after 25,602 games to save machines (`d96c1c32`); new
  formula +5.6 ± 2.8 at 31 threads, 20,000 games (`67ae53b0`).
- Berserk +6.0 ± 3.7 then +3.5 ± 3.2; Reckless +11.6 ± 5.9; Ethereal +2.3 ± 1.9 at 8 threads, +5.3 ± 3.3 at 16
  (`cc12382`).

**Per thread or shared (the one clean measurement, `stockfish 5c58d1f5`)**
- Counter-move history made per thread: 7 threads −2.5 ± 3.2 at 60+0.6 and −2.0 ± 4.1 at 180+0.6; 22 threads
  +3.5 ± 4.3; 32 threads +8.3 ± 6.9. Reason given: one thread fills a big table slowly, so sharing fills it faster;
  with many threads the memory contention costs more than that.
- Nine years later the direction reversed with better hardware handling: shared correction history passed at 8, 64 and
  256 threads and was a no-loss at 1 (`1a67ccc7`); shared continuation history passed at 8, 16 and 64 threads with a
  4 to 6% speed loss at very many threads from false sharing (`f9b002cf`). Reckless shared one more table and took it
  back the next day for the same reason (`6fda542`, `3a66835`: 194 M against 214 M nodes per second).

**Speed**
- Large pages on Windows: "5% - 30%, depending on the hardware, the number of threads and hash size" and it needs the
  "Lock Pages in Memory" privilege (`stockfish d4763424`).
- 44 to 88 threads: about 30% faster (`stockfish 0d9a9f5e`).
- Node counter: an atomic add is a locked instruction; plain load and store for a single writer gave about 1.3% at
  very many threads (`stockfish b083049f`, credited to Reckless). Our own code already notes this
  (`search_engine.cpp`, comment above `nodes_since_time_check`).

**Time control**
- Thread changes often fail short and pass long, or the reverse: removing the skip scheme failed at 5+0.05 and 20+0.2
  with 8 threads and passed at 60+0.6 (`stockfish 66818f2e`); the lazy design itself (above); Berserk blamed a very
  short control for its pool's loss (`494ebe1`).

## 4. What broke

- **Reading an entry twice.** Berserk's race fix makes the search read the stored evaluation once and handle "unknown"
  (`5081326`). Stockfish: "Fix asserts due to TT access races" (`4c7a71a4`), "Fix a race when extracting PV from TT"
  (`d8349f9d`), "Guard tt depth edits from racy underflows" (`db11ca42`, 2026: two patches that edited entries in
  place brought it back).
- **Plain variables read by other threads.** Node count, tablebase hits, root depth, last info time found by the
  thread sanitizer; fixed with a per-thread counter copied to a shared one "every few thousand nodes", because an
  atomic 64-bit add failed the speed test on 32-bit builds (`stockfish 3cb02004`). Texel: "Replaced volatile with
  atomic. Volatile is usually wrong in multithreaded situations" (`c4ec773`); its data-race fixes cost −2.0 Elo at one
  thread and were kept (`edaef45`).
- **State that stopped being read-only.** When the network accumulator moved into the position's state, the root state
  could no longer be shared and each thread needed a copy (`stockfish 27b593a9`). The lesson for us: adding a cache
  field to a structure that threads share turns a safe read into a race.
- **False sharing.** Texel: a change to `unique_ptr` made the threaded search "factor 2-4" slower, "possibly because
  of false sharing, but that is just a guess" (`c83f028`). Ethereal aligns every per-thread table to 64 bytes
  (`v14.00 thread.h`). Shared histories above.
- **Stop and ponder.** "Fix a race in pondering mode" (`stockfish ffa75215`), "Fix a race on Limits::ponder" applied,
  reverted, applied again (`5410424e`, `44236f4e`, `66c5eaeb`), "Fix broken UCI 'wait for stop'" (`ce84ab6e`).
  Fixed-depth and several-lines modes broke under the lazy design and were fixed one by one (`7904a7d9`, `dc0030de`,
  `0784bd54`, `2c1797ab` "Fix easy move bug in SMP mode").
- **Time losses.** Ethereal, found in TCEC games with many threads: the fix passed [0, 5] at 3 threads (925 games) and at 5 threads (475 games, twice) (`79dc38c`).
  Reckless "Fix time checking in multithreading" +6.1 ± 3.2 at 8 threads (`6d6edf0`). Texel: helper results arriving
  before the stop test could make the engine run out of time (`8df9a73`). Helpers that quit before the main thread
  (`weiss 5f24e77`).
- **Joining and exit.** Double join (`weiss 722bd1b`), threads never joined (`weiss 4c9c308`), detach replaced by join
  (`koivisto fdc13bea`), dangling threads at quit (`reckless 6f23b58`), crash at exit without `quit` on Windows
  (`stockfish beb327f9`).
- **Stack size.** Helper threads get a smaller stack than the main one: raised to 8 MB (`stockfish a858defd`,
  `bad18bcc`; `berserk 6db8174`). Our search recurses with large frames and per-node lists; this will apply.
- **Reproducibility.** Single-thread searches must stay identical after `ucinewgame`: a per-thread call counter
  differed by one between games (`stockfish 52cb3480`). Threaded benches are not reproducible; Reckless added a
  separate threaded bench only in 2026 (`a972ca4`).
- **Table size and clearing.** Clearing a large table took 50 s on one thread; done with all threads, also so the
  memory is first touched by the threads that use it (`stockfish 626d43a3`; `weiss 89f93e1`; `ethereal 961fc11`).
- **Mates.** The vote could play a non-mate or a longer mate (`stockfish 9d3a2eca`); any thread finding the mate now
  stops the search, 5 to 30% faster on 30 cores (`d5f883ab`).
- **Hyper-threading:** no commit in the logs read measures it. Unclear.
- **How they test:** a single-thread no-regression run for every threaded change ("No functional change in single
  thread mode" is checked by the bench), then 8 threads at short and long control with separate bounds; thread
  sanitizer and valgrind runs in continuous tests (`stockfish 3cb02004`, `9d95d43c`, `9382f854`); mate-search suites
  with threads (`f922fb5d`). Small engines: games at 8 threads on a shared test site, and a crash count ("20k games
  without crashing", `weiss f9361f5`; "One crash occured in 5,640 games ... assumed to be non releated",
  `ethereal 46fcdbc`).

## 5. What changed in the search because of threads, and what was taken out again

| change | added | fate |
|---|---|---|
| helpers start deeper / skip depths | `stockfish ecc5ff66`, `38adb487`, `9a10313a`; `ethereal d456f40`, `46fcdbc` | removed: `stockfish 66818f2e` (2019), `ethereal bd3d639` (2020) |
| keep a deeper entry of the same position (depth margin in the store rule) | `stockfish 12eb345e` (passed at 3 and 7 threads, no loss at 1); `ethereal e9a455f` copied it "verbatim": "On 1thread it is very rare to overwrite a hash entry from the same position in a situation where we would not want to ... with SMP this is not the case" | kept |
| accept a stored score one ply more easily on half the threads | `stockfish 927a84d3` | removed `5f290352` |
| reduce more as the thread count grows | `stockfish 005ad170`, `85bcf474`, `3d5b2c8a`, `135caee6` | simplified (`83e0af28`, `1163d972`), removed `79261bec` (2024, after 258,674 games at long control) |
| reduce more where another thread is searching | `stockfish 217840a6` | removed `a0e2debe` |
| contempt, time figures per thread | `stockfish c8ef80f4`, `1982fe25` | kept in some form |
| aspiration window read from shared results | Ethereal's first form | made per thread `ethereal 73f3b78` |
| wider first window and less reduction by thread index | `stockfish 8ecfc3c8`, `39c077f1` (2025) | reduction part removed a week later (`f2da0ccf`); window part is in `sf_19 search.cpp` (`delta = 5 + threadIdx % 8 + ...`) |
| one ply less null-move reduction on odd threads | `stockfish 61c68717` (2026-10) | new |
| noise in reductions for helpers | `reckless fb19535` (+2.0 ± 1.6), `0bf14a3` (+3.2 ± 2.4 at 8 threads) | new |
| search constants tuned with threads on | `reckless 5ab9cba`: −1.5 ± 2.4 at 1 thread short, +0.8 ± 1.7 at 1 thread long, +6.6 ± 3.3 at 4 threads long | repeated five times |

The pattern: thread-specific search rules gain a few Elo when added and stop paying as the rest of the search changes.
The table's store rule and the choice of thread are the two that lasted. What contradicts the pattern: Stockfish and
Reckless are adding small per-thread differences again in 2025-26.

## 6. Our code: every piece of mutable state the search and evaluation touch

Read: `search_engine.cpp`, `search_engine.h`, `search_v2.cpp`, `search_v2.h`, `eval_v2.cpp`, `eval_v2.h`,
`cache_management.h`, `move_gen.h`, `cpp_bitboard.h`, `uci_main.cpp`, `position.cpp`, `ThreadPool.h`. "Used today"
means the symbol is written or read on the `SEARCH_ARM 1`, `EVAL_ARM 1` path, checked at the cited function. The
definitions of the history arrays are in `cpp_bitboard.cpp`, which was not on the list; sizes come from the `extern`
lines.

**What is already right**
- The board. `make_move` / `unmake_move` work on `state_history` (a `std::vector<BoardState>` passed by reference) and
  copy the bitboards into locals; the file-scope `pawns, knights, ...` of `cpp_bitboard.h` are shadowed there and not
  the search's board (inference for the rest of the tree: not every function was checked).
- `position_count` is passed by reference, and `uci_main.cpp` `cmd_go` already hands the search thread its own copies
  of both.
- The node counter `num_iterations` is a reference parameter all the way down.
- The search already runs on a worker thread with an atomic stop (`g_uci_stop`, `time_up`).
- `Config` (846 `inline` knobs in `search_engine.h`): read-only during a search, except the three writes noted below.
- `move_gen.h` scratch lists are already `thread_local` (`generateLegalMovesReordered` and helpers).
- `ThreadPool.h`: a task queue with a mutex. Not referenced by `search_engine.cpp` (no match for `ThreadPool` or
  `omp`). It is the wrong tool for a lazy design (long-lived threads, no tasks); leave it.

**The table.** Verdicts: **T** per thread · **S** shared as is · **C** shared but needs care · **?** unclear.

| name | file | size | written by | verdict |
|---|---|---|---|---|
| `searchEvalCache` (TT), `TTEntry` | `cache_management.h` | 16 B × 2^22 = 64 MB | `addToSearchEvalCache`; direct `node_entry->move = move` in `sv2::negamax`; pre-search | **C** (below) |
| `g_tt_gen` | `cache_management.h` | 1 B | `get_engine_move`, once per search | **S** if written before helpers start |
| `quiesceEvalCache`, `QTTEntry` | `cache_management.h` | 16 B × 2^20 | `addToQCache` | **C**, same as the TT |
| `evalCacheNew`, `EvalEntry` (value + lazy `pos`) | `cache_management.h` | 16 B × 2^20 | `addToCacheNew`, `addToCacheNewPos` from `get_board_evaluation` | **C** or **T**. Values are Black-positive under `EVAL_CACHE_FORM 2` (set in the preset), so sharable; others give each thread a small one (Ethereal, Texel: 512 KB) |
| `moveGenCache`, `MoveEntry` with `std::vector<Move> moves` | `cache_management.h` | 2^20 slots, each owning a heap list | `addToMoveGenCache`, `accessMutableMoveGenCache`, `updateMoveCacheForBetaCutoff` (promote to front), `markMoveGenCacheQuietsPending` | **T**. Cannot be shared: two threads assigning one `std::vector` is a freed-memory crash. Hardest item |
| `g_moveBuf[]`, `g_noisyBuf[]`, fallbacks | `cache_management.h` | lists per ply | every node | **T** |
| `g_malus_pool[]`, `g_malus_top` | `search_engine.cpp` | lists per nesting level | every node (`MalusList`, `SCRATCH_REUSE 1`) | **T** |
| `sv2::g_sing_spare[]` | `search_v2.cpp` | list per ply | singular exclusion search | **T** |
| `thread_local` lists in `search_engine.cpp` (`qs_reused`, `noisy_gen`), `search_v2.cpp` (`full`), `move_gen.h` | — | — | — | already per thread |
| `killerMoves`, `counterMoves` | `cache_management.h` | 64×2, 64×64 moves | `storeKillerMove`, `sv2` cutoff code; cleared in `get_engine_move` | **T** |
| `historyHeuristics`, `moveFrequency`, `g_mf_present`, `captureHistory`, `captureHistoryV` | `cache_management.h` | 2×64×64 ints each and smaller | `hist_update` at node exit; `decayMoveFrequency`, `ageHistoryPerSearch` per search | **T** (small; every engine starts per thread) |
| `counterMoveHeuristics` (1-ply continuation, from×to) and `g_cmh_dirty` | `cache_management.h` | 2×4096×4096 ints = **134 MB** | `cmh_ref` | **C**: too big per thread. Share with races accepted (plain `int`, aligned: no torn value on x86, lost updates only), or re-key first (`CONT_HIST_PIECE_KEY`, `CONT_FORM`: built, off). The dirty-bit words are a second racy write per update |
| `contHist2` (2-ply) | `cache_management.h` | 134 MB | under `ENABLE_CONT_HIST_2PLY` (header: off) | **?** SEARCH-V2.md says the reduction reads `cont2`; the header default says off. Not settled here |
| `pieceContHist`, `threatHist`, `contHistF`, `counterMoveHeuristicsP`, `contHist2P`, `pawnCorrHist` | `cache_management.h` | — | only under knobs that are off (`ENABLE_PIECE_CONTHIST`, `ENABLE_THREAT_HIST`, `CONT_FORM`, `CONT_HIST_PIECE_KEY`, `ENABLE_CORR_HIST`) | not used today |
| periodic decay of the continuation table | `increment_node_count_with_decay` in `search_engine.cpp` | walks the table | every `DECAY_INTERVAL × 16` nodes of **this thread's** count | **C**: with threads, one thread only, or once per search |
| `g_corr2_pawn`, `g_corr2_npw`, `g_corr2_npb` (correction history, `CORR2 1`) | `search_engine.cpp` | 3 × 2×16384 `int16_t` = 196 KB | `learn_correction` in `sv2::negamax` | **T** first; **S** later is the one sharing others measured as a gain (`stockfish 1a67ccc7`, `berserk 03cebd6`). Keyed by root side, so all threads of one search agree on the frame |
| `g_searchStack`, `g_searchPiece`, `g_excluded_move`, `g_evalStack`, `g_captureChain` | `cache_management.h` | `MAX_PLY` each | every node | **T** |
| `sv2::g_sv2_node_eval`, `g_sv2_node_imp`, `g_nep_eval` | `search_v2.cpp` | `MAX_PLY + 2` | every v2 node | **T** |
| hand-over flags between a node and its callee: `g_best_mated`, `sv2::g_mate_threat`, `sv2::g_static_cut`, `sv2::g_sv2_node_best`, `g_sv2_fut_bound`, `g_qroot_lazy`, `sv2::g_verify_nest`, `g_verify_no_reduce_until`, `g_verify_count`, `g_in_verify`, `sv2::g_ply1` | `search_engine.cpp`, `search_v2.cpp`, `search_v2.h` | scalars | set by a caller "just before" a call, read "once at entry" | **T**. Each is a hidden parameter; a second thread between the write and the read corrupts it |
| `pv_table`, `pv_length` | `search_engine.cpp` | `MAX_PLY²` moves | `updatePV`, `pvChildReset` | **T**; the UCI callback reads `pv_table[0]` of the reporting thread |
| `g_rep_path`, `g_rep_len`, `g_rep_null_floor`, `g_rep_in_search` | `search_engine.cpp` | 1024 entries | `make_move` / `unmake_move` (`REP_STACK 1`) | **T** |
| `g_rep_filter`, `g_pre_root_counts` | `search_engine.cpp` | 64 words; a map | `get_engine_move`, once | **S** (read-only during the search) |
| `g_see_gen`, `see_cache_gen`, `see_cache_val` | `cpp_bitboard.h` | 8 B + 2×64 | `++g_see_gen` in **every** `make_move` and `unmake_move`; the cache itself only under `ENABLE_SEE_CACHE` (header: off) | **T**, or delete the increment while the cache is off. As it stands every thread would write one shared word per node |
| lazy evaluation request: `g_lazy_req`, `g_lazy_fired`, `g_lazy_margin`, `g_v2_last_pos` | `eval_v2.h` / `eval_v2.cpp` | a few ints | the search sets the request before the eval call and clears it after; the eval sets fired / margin / last positional part | **T**. Same hidden-parameter shape as the flags above, across two files |
| `g_lazy_ply[2048]`, `g_lazy_site_id`, `g_lazy_site` | `search_engine.cpp` | 32 KB | `lazy_record` at each eval on the path | **T** |
| `g_pawn_hash` (`PawnHashEntry`, filled in stages: `pe_ok`, `ps_ok`, shelter legs for 4 king squares) | `eval_v2.cpp` | 2^14 entries (entry size not measured, over 100 B) | `pawn_hash_probe` resets a slot and returns a pointer the eval keeps (`c.ph`) | **T**. Its comment says "One table: the search is single-threaded". Stockfish's reason for per-thread pawn tables is this exact shape |
| `g_mat_cache` (`MatCacheEntry`) | `eval_v2.cpp` | 2^11 entries | `build_context` keeps `c.mc` | **T**, same reason |
| `lazy_king_crowded` function static `zone[64]` + `zone_ready` | `eval_v2.cpp` | 512 B | first call | **C**: a hand-made first-use flag is a race; build it at start-up |
| KPK table (`kpk_probe`, a `static const` pointer built by a lambda) | `eval_v2.cpp` | — | first use | **S** (C++ makes this initialisation thread-safe) |
| eval tables and switches (`v2PstMg`, `ksb_w`, `px_w`, `conn_w`, `KS_W_LIVE`, `g_*_on`, …) | `eval_v2.cpp` | — | start-up (`v2_c3_init`) | **S**; but an init that runs again clears the pawn and material caches |
| `g_eval_light` | `search_engine.cpp` sets it around one eval call | 1 B | search | **T** if that path is live; not traced |
| `g_capture_eval_breakdown`, `g_eval_breakdown`, shadow and probe records | `cpp_bitboard.h`, `eval_v2.cpp` | — | diagnostics | off in play; keep off in threaded runs |
| clock: `time_up`, `g_uci_stop` (atomic), `nodes_since_time_check` (plain), `g_tm_iter_limit_s`, `g_tm_cap_cross_s`, `g_tm_scale` | `search_engine.cpp` | scalars | every node counts; `search_clock_expired` every `TIME_CHECK_NODES` | `time_up` **S**; the rest main thread only. Today any thread reaching the test would call the clock and could set `time_up` |
| `Config::NODE_LIMIT` test against this thread's `num_iterations` | `sv2::negamax` | — | — | **C**: a node limit must mean the sum, or the main thread's count |
| root state: `g_rp_valid`, `g_rp_move`, `g_rp_score`, `g_rp_alpha_entry`, `g_root_move_nodes[64][64]`, `g_root_main_nodes`, `g_prev_root_list`, `g_prev_razor_idx`, `g_r1_*`, `g_iter_depth`, `g_trace_iter` | `search_engine.cpp` | — | `alpha_beta`, `get_engine_move` | **T** (or main only). `SearchData` and `RootScore` are locals / parameters: fine |
| root pre-search (`reorder_legal_moves`, `pre_minimizer`) | `search_engine.cpp` | — | stores into the TT (`g_ps_store` counts them) | runs per thread like the rest; its TT stores follow the TT's verdict. Whether helpers should run it at all is a search question, not a state one |
| `use_q_precautions`, `is_draw` (atomic bools) | `search_engine.cpp` | — | `get_engine_move`; `is_draw` set inside the search and read by the iteration loop | `use_q_precautions` **S**; `is_draw` **T** (one thread's draw must not end another's loop) |
| writes to `Config` during play: `DECAY_INTERVAL` (each search, by phase), `side_to_play`, `ACTIVE`, `RESIGN_THRESHOLD` | `get_engine_move`, `uci_main.cpp` `cmd_go` | — | before the search starts | **S** if all of it happens before helpers start |
| statistics: about 150 file-scope `long` / `long long` (`eval_visits`, `tt_visits`, `tt_probes`, `tt_hits`, `move_gen_visits`, `qsearchVisits`, `g_qterm_*`, `g_hz_*`, `g_lazy_asks`, `g_fixcnt_*`, `g_sing_*`, `sv2::g_lmr_*`, …) | `search_engine.cpp`, `search_v2.cpp`, `cache_management.h` | 8 B each, adjacent | many increment in every build (`eval_visits++` in `get_board_evaluation`, `++g_fixcnt_rep` in `is_repetition_key`); others only under a knob or `FIXCNT_BUILD` | **T** or compile out. Shared, they are harmless to results and bad for speed: neighbours on one cache line written by every thread |
| `nodes` (`std::atomic<int>`) | `search_engine.cpp` | — | no write found by the pattern used | **?** |
| `Oracle::g_memo` and its pipe | `search_engine.cpp` | — | only under `ENABLE_ORACLE_EVAL` | diagnostic; single thread only |
| UCI: `g_worker`, `g_searching`, `g_iter_done`, `g_iter_callback`, `g_out_mx`, `g_last_side` | `uci_main.cpp` | — | UCI thread and search thread | **S**; output already goes through a mutex |

**The 16-byte entry: is it safe without locks?**
- Layout (`TTEntry`): word 1 = `key` (64 bits, the full key); word 2 = `score` (32) + `depth` (8) + `bound:2, valid:1,
  gen:5` + `move` (16). Each word is written with several separate stores (bit-fields are read-modify-write).
- What a second thread can cause today: (a) a reader matches `key` and then reads a score, depth, bound or move that
  another thread has just replaced with another position's; (b) the store path writes `entry.move` before it decides
  whether to take the slot, so move and key can belong to different positions for a moment; (c)
  `accessSearchEvalCache` returns a **pointer into the table**; `search_v2.cpp` calls it at eight places and reads
  fields through the pointer afterwards (`negamax` null-move and singular reads, `score_move` child reads,
  `tt_entry_cuts`), and at one of them writes through it (`node_entry->move = move`).
- Consequence: a wrong score at one node now and then. No memory fault: the table is flat. The stored move is only
  compared with moves from the node's own generated list (`move == tt_move` in `sv2::negamax`), never played unchecked,
  so a torn move cannot become an illegal move there. The root code's use of stored moves was not checked.
- The others: Stockfish and Ethereal leave it racy with a 16-bit key, Weiss with the full key (entry layouts read;
  that they test the stored move for pseudo-legality before playing it is from memory, their move pickers were not
  opened); Texel makes a torn entry detectable with `key ^ data`.
- For us: the entry is already two words, so `key ^ data` costs no space and is result-identical on one thread. It
  needs the probe to **copy the two words out once** and hand the search a value, not a pointer. That change (value,
  not pointer) is needed whichever scheme is chosen, and it is the part with reach: every site above.
- Scores are in the root side's frame and mates in the game-ply frame. All threads of one search share the root, so
  this is consistent between them. (It is the reason the UCI front end clears the caches when the side to move
  changes, `cmd_go`.)

## 7. A sequence of small steps to a working second thread

Every step keeps the single-thread search identical: the check is the fixed-depth bench fingerprint (nodes and move
list), plus time on the usual speed set, because a change of where state lives can be node-identical and slower.
"Helps today" = worth doing without threads.

| # | step | risk | check | today |
|---|---|---|---|---|
| 0 | Split `get_engine_move` in two **in place**: "prepare" (everything done once: `g_tt_gen`, `DECAY_INTERVAL`, the repetition filter, table aging, clears) and "iterate" (the loop). No behaviour change | low | bench identical | cleaner; helps |
| 1 | Counters: move the always-on ones behind the existing counter builds or one switch; group the rest in one struct | low; a counter someone reads in a report goes missing | bench identical; the reports that print them | **helps** (fewer stores per node) |
| 2 | Remove or gate the `++g_see_gen` in `make_move` / `unmake_move` while `ENABLE_SEE_CACHE` is off | low | bench identical | helps slightly |
| 3 | One structure for the per-search scratch (the **T** rows that are arrays by ply, flags, the repetition path, the malus pool, move buffers, PV, root state, lazy request and records), with **one** instance. Reach it either through a parameter (the search already passes `state_history`, `position_count`, `t0`, `num_iterations` to every call: fold those four into it) or through one `thread_local` pointer | **medium for speed**: an extra indirection on hot reads. `move_gen.h` records a `thread_local` memo costing −3.6% against −1.7% without. Folding four parameters into one may win it back | bench identical; time within noise on one and three copies | neutral to slightly negative; cleaner state |
| 4 | Evaluation state into the same structure: pawn hash, material cache, lazy request / fired / last-pos; build `zone` at start-up | medium: the eval is a separate file and takes no context today; a pointer must reach it | bench identical; eval speed test; the mirror test | neutral |
| 5 | Histories: small ones (butterfly, capture, move frequency, killers, counter moves, corrections) into the structure. The 134 MB continuation table stays shared; its decay moves to "prepare" or to the main thread only | medium: moving the decay off the node counter **changes the search** unless done only when threads > 1 | bench identical at one thread | neutral |
| 6 | Tables safe to share: the probe returns a copy; the store writes whole words; optionally `key ^ data`. TT first, then q-cache, then eval cache (or make that one per thread) | medium: eight probes in v2 plus the root's, and the in-place move write becomes read-change-write | bench identical; a debug build that asserts the copy equals the entry at one thread | neutral; removes a class of stale-pointer bugs |
| 7 | Move-list cache per thread, size by thread (helpers may take 2^16 to 2^18 slots) | **high for memory and design**: the promote-to-front learning then differs per thread. The staged move picker already designed (S3 option B) would remove the cache instead; decide which comes first | bench identical at one thread | none |
| 8 | Stop and time: only the main thread calls the clock and sets `time_up`; helpers only read it; the node limit means the main thread's count; helpers ignore depth limits (`weiss e51b3a5`) and the first-iteration stop guard (`g_iter_done`) still holds | low | UCI checks: `go depth`, `go nodes`, `go movetime`, `stop` during the first pass, `ucinewgame` during a search | none |
| 9 | Start one helper: its own structure, its own copies of `state_history` and `position_count`, the same "iterate" loop without the time manager, an 8 MB stack. **The main thread's move is played**; the helper's result is dropped | the real test of steps 1-8 | thread sanitizer build over a short search; several thousand fast games at 2 threads against 1 for crashes and time losses first, strength second; one thread must still bench the fingerprint | — |
| 10 | Only after that: more helpers, the store rule's depth margin (`stockfish 12eb345e`), choice of thread, shared corrections | each is a few Elo | games at the thread count of interest | — |

Order notes
- Steps 0-2 are free and could ride along with any speed work. Steps 3-5 are the bulk and are pure refactoring; they
  are also where a "result-identical but slower" change can hide, so each wants its own timing, not one at the end.
- Step 7 is the one with a design decision in it. Everything else is mechanical.
- Expect the first helper to give less than the reference engines got: the pre-search, the root's own code and the
  move-list cache are per thread in this plan, so helpers share less than in an engine whose whole ordering state is
  in the table. (inference)

## 8. What to avoid adding from today on

- A new file-scope variable written during the search. If one is needed, put it next to its kin so step 3 can lift
  the group together, and say in its comment whether it is per search, per ply or a counter.
- A new "set just before the call, read at entry" flag. It is a parameter; pass it, or it becomes one more row of §6.
- A new use of the pointer returned by `accessSearchEvalCache`, or a second probe of the same entry later in the node.
  Read what is needed once into locals.
- A new always-on counter. Put it behind `FIXCNT_BUILD` or a probe build from the start.
- A new cache whose slots own heap memory, or whose entries are filled in stages through a kept pointer.
- A rule keyed on the running node count (`num_iterations % N`) that changes tables: with threads the count is per
  thread and the rule fires at different moments.
- A write to `Config` after the search has started.
- A function-local `static` with a hand-made "ready" flag; build tables at start-up.
- A field added to `BoardState` that caches something computed lazily (the Stockfish accumulator lesson, `27b593a9`).
- Growing the from-to continuation tables' use. The compact keys exist (`CONT_FORM`, `CONT_HIST_PIECE_KEY`); a
  thread plan is one more trigger for re-testing them.

## 9. Not settled, not read

- **Not read:** `cpp_bitboard.cpp` (definitions and sizes of the history arrays, `update_state`, v1 eval),
  `ChessAI.pyx`, `book.cpp`; the root functions `alpha_beta`, `minimizer`, `reorder_legal_moves`, `pre_minimizer`
  beyond their signatures and globals (so: whether the root plays a stored move unchecked, and how much of the
  pre-search a helper should repeat); most of `eval_v2.cpp`'s body; `TIME-MANAGER.md` beyond its first sections.
- **Not settled in our code:** whether the 2-ply continuation table is live (the note says the reduction reads it, the
  header default of `ENABLE_CONT_HIST_2PLY` is off, and the preset's own value was not found by a simple pattern);
  which of the ~150 counters increment in the production build (a sample was checked, not all); whether `g_eval_light`
  and the atomic `nodes` are live; the size of `PawnHashEntry`.
- **Not settled in the histories:** Elo for 2 and 4 threads against 1; any measurement of hyper-threading; Koivisto's
  and Reckless's first versions in code (messages only); Stockfish's split-point code itself (log only); how
  Stockfish's shared history tables are sized and indexed beyond the commit texts; Texel's cluster code.
- **Caveat on the logs:** they hold what was committed. Failed threading ideas (and there must be many, given how
  expensive the tests are) are mostly absent; "nobody shares the move ordering state" is what the code shows, not
  proof that nobody tried.
