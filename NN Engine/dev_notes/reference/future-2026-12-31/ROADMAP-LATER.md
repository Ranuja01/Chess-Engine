# Later stages: what to decide first, what to prepare now (2026-12-31)

The coordinator's page over the five reports in this folder. It changes nothing in `../../active/WORK-LIST-2026-12-31.md`. Order of the stages as decided before: the hand-written evaluation (HCE) to about 3300, then our own
network taught by it; a thread option before any public release. Checked figures and corrections: `NOTES.md`. "(inference)" marks what no source states.

## 1. The short version
1. **The first network is a smaller thing than it looks, and the later ones a longer one.** Small teams started with 768 inputs and 256 units on 50 to 350 million positions of their own; the gain in self-play was +100 to +140, outside clearly
   less, and least where the HCE was strong (Berserk at 3294: between +33 and about +100). What followed was a loop of small steps.
2. **The usual way to lose months is bad data, not a bad design.** Koivisto's faulty filter: +40 instead of +104, no crash. Four checks belong before the first real network (section 3).
3. **What would make ours its own** is one thought: the HCE is the network's coordinate system, not only its first teacher. Its named parts can be training targets, inputs, a key for choosing positions, and a measure of trust.
   Elsewhere the old evaluation passed on one number per position and was deleted.
4. **Threads are mostly tidying up.** Everyone ended with the same design: each thread searches alone and only the main table is shared. Our work is lifting about forty pieces of search state out of globals, and one real decision, the move-list cache.
5. **A release needs steadiness, not Elo:** bounded memory, a Windows build, then threads. Tablebases (+2 to +15) and thinking on the opponent's time can wait.

## 2. Threads (`THREADS.md`)
- **Worth:** Stockfish put 8 threads at about +320 over one at a short control; Weiss's first version, 211 lines, read +172 ± 33 at 8 threads. No log gives two or four.
- **First decision:** the cache of ordered move lists. A second thread writing to it is a crash. Either one per thread, or the staged picker already designed in its place.
- **Way:** ten steps that each keep the one-thread search identical (its section 7). Steps 0 to 2 (split "prepare" from "iterate", fewer always-on counters) help today and can ride with any speed work.
- **From today on, free:** its section 8. No new search state in a file-scope global without saying whose it is, no new flag that is set before a call and read at entry, no always-on counter, no reading through a table pointer after the node has moved on.

## 3. The network
**Before the first one, no network needed.** Each of these can end an idea for the price of an hour:
| check | ends or opens | when |
|---|---|---|
| the trust log (#371): does the error depend on what the evaluation says? | an uncertainty output; small specialist networks for the two weak spots | queued |
| score against result, per kind of position, from games we already have: are we too optimistic in some kinds? | training labels corrected per kind; **also tells the evaluation retune where the claims are wrong** | the next quiet hour |
| positions a day at 5,000 nodes: a ten-minute run | every data plan. Arithmetic says a few tens of millions kept a day with the whole machine, so a first set in one to two weeks (inference) | before any plan is fixed |

**The pipeline first, on a throwaway network:** the engine's score equals the trainer's on 10,000 positions; the incremental update equals a full one through 1,000 games; the largest sums fit their integers with room; what the
generator wrote reads back right in code that shares nothing with the writer.

**Then two candidates side by side, small (inference):** the plain one everybody started with, and ours: *network 0 is an exact copy of today's evaluation* (same bench number, so the pipeline has a known right answer), it
learns corrections, and hand-written parts are retired one at a time when a network without them holds. The plain one is the control. Against ours: every engine that ran both paid in speed and gained by dropping the old
evaluation, so it must really shrink. For it: one hobby engine, small samples, where correcting beat replacing by a wide margin.

**Cheap additions to either:** have the network also predict the evaluation's parts during training only (free at play time; dead if it does not help at 5 million positions); mirror left and right; choose networks by games at
fixed nodes, never by loss.

**Not at the start:** threat inputs, many buckets or experts (data-hungry: +117 with the full set, about -110 to -145 with half in the one study read), widths above 256 to 384, a permanent mixture of old and new.

## 4. Before a release (`THE-REST.md`)
Memory bounded per process → stored values from the side to move, so the caches survive a change of side → Windows build and processor targets → `Threads` → several best lines. Free now: a protocol test script and a sanitizer run at ships.

## 5. Decided, and still open
1. **Decided 2026-12-31: own data only.** The two engines that added another engine's data did better with it, in comparisons that were not fair; own data was enough everywhere for the first network. Being our own is the point of the project.
2. **Direction 2026-12-31: both evaluations stay, with a switch**, as in Stockfish 12 to 15. What follows from it (inference):
   - "Retiring" a hand-written part (section 3) means taking it out of the network's path. The code stays, for the hand-written mode.
   - The hand-written mode stays purely hand-written, so a small network inside it (pawns and kings: +12 to +26 in Berserk and Ethereal) would belong to the network side or not be built.
   - The two modes need their own search margins: those are written in units of the evaluation, and a network's scale drifts with every new one.
   - **Still open: does the hand-written mode keep improving, or is it frozen at its best version?** Stockfish froze its own. Kept alive, every search change needs testing in both modes, about twice the games.
3. **Open: when to release.** A release before the network would put the hand-written engine on the lists as itself.

## 6. What brings this page back
The evaluation retune is done and the engine measures above 3100, or the owner opens a stage earlier. The first two checks of section 3 do not wait for that.
