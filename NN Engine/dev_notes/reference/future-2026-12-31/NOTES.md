# Checks on the reports (kept by the coordinator; read before building on them)

Checked against the engines' commits, READMEs and our own files.

## NNUE-STOCKFISH.md
- Right, read in the commits: first network +92.77 ± 2.1 at 10+0.1 over the classical evaluation, +89.47 at 20+0.2 with 8 threads (84f3e867, 2020-08-05); the first new architecture used "64 billion positions ...
  generated and scored with the current master net" and gave +21.74 short, +5.85 long (e8d64af1, 2021-05-18); a network with ten values changed by hand in a hex editor passed both tests (14b673d9); the value for "50% win"
  moved from 237 to 348 internal units between June 2020 and July 2022 (ad2aa8c0); removing the classical evaluation cost -2.35 ± 1.1 short and -1.74 ± 1.0 long (af110e02), and "the idea that this code could lead to
  further inputs to the NN or search did not materialize" is a quote from there.
- Read that last one with care: it says it did not happen in Stockfish, whose classical evaluation was **frozen**. It is not a test that failed.

## NNUE-ONE-PERSON.md
- Right, read at the source: Texel +82.2 / +122.6 (0efb6f0) while searching two plies less deep; Ethereal +121.51 ± 5.35 (b9b8463); Reckless 2929 → 3213 on CCRL 40/15 from a piece-square-only evaluation.
- **Too strong: "self-play overstates the first network about fourfold."** It rests on one engine and one list. Berserk 4.5.1 → 6 is 3294 → 3327 on CCRL 40/15, but the next release is 3387, and the blitz list of the same README
  has 4.4.0 at 3316 and 6 at 3436 (4.5.1 is not listed there). So the outside gain was somewhere between +33 and about +100. Safe form: expect clearly less outside than in self-play.
- "Nobody needed another engine's network" is right for the first networks listed; two of the four later did better with borrowed data added.
- Its section 9 (three networks for us) is the reader's inference; its four pipeline checks are worth keeping whatever the sizes become.

## Our own side
- `nnue.cpp` / `nnue.h` are the attempt of May 2025 (768 inputs, Eigen matrices, no incremental update). Nothing in the engine includes them (`git grep`: only a commented-out line in `ChessAI.pyx`). They are a memory, not a base.

## THREADS.md
- Right, read in the commits: Stockfish's change to shared-table search (ecc5ff66, 2015-10-06): 344 lines in, 729 out; no-regression failed at 3 threads short, passed at 3 threads long and at 7 threads; +44.75 ± 7.6 with 20 threads at the long
  control. Weiss's first version (f9361f5, 2020-05-09): 211 lines in, 8 threads against 1 +172.42 ± 33.19 on 294 games, 20,000 games without a crash. Stockfish on 8 threads against 1 at the short control: "roughly 320 Elo" (217840a6).
- Its section 6 (our state, piece by piece) was not re-checked line by line; its section 8 (what to avoid adding from today on) costs nothing and holds now: no new file-scope search state without saying whose it is, no new
  "set before the call, read at entry" flag, no new always-on counter, no new use of a table pointer after the node has moved on.

## THE-REST.md
- Right, read in the commit: Ethereal's move overhead inside the time plan, +68.43 ± 18.54 at sudden death, +13.10 ± 7.09 at 3+0.03, +0.27 ± 1.63 at the usual control (2b02a83).
- **Already in our engine, though its table lists them as open** (the reader did not open the search source): prefetching (four tables per made move, `PREFETCH_TABLES 15`), a profile-guided production build, and
  huge pages for the tables (`HugeVector`, `cache_management.h`). The three measured speed items of its section 5 and 6 are therefore not on our list.
- Open and free: `OwnBook` default to false (a UCI default; the UI and the match scripts set it themselves, to be checked first), a protocol test script, a sanitizer run at ships.
- Its release order (memory per process, then values stored from the side to move, then Windows and processor targets, then threads, then several lines) is inference, and agrees with THREADS.md, which needs the same clean-up of state first.

## NNUE-NEW-IDEAS.md (its web sources W1, W6, W7, W11 and W18 were opened a second time, separately)
- W1, the hobby engine: right that the plain 768-input network played -165 ± 69 (200 games) against its hand-written evaluation and the correcting one +57 ± 28 (600 games). **Not right as an Elo claim: "166 hand-made
  inputs beat four times the width".** That is the fit to the teacher (error 130 against 161); in games the larger input set and the correcting network were level (-3 ± 34, 400 games). The page does not state the width of
  the two networks played, and calls these rows "not measurements of what ships now". One author, small samples: a pointer for ideas 4 and 5, nothing more.
- W6, KataGo: 1.65 times longer training without the ownership and score targets, "approximate ... based on shorter runs", and it is Go.
- W11: "about 75 Elo stronger" is a whole release (uncertainty weighting together with another change), not the uncertainty alone.
- W7: +122 is an average over 55 experiments, the main match read +117 ± 21; -110 to -145 is on the half-sized data set. As quoted.
- W18: supported by the abstract (one preprint, play without search).
- Three of its open questions have answers here: our match files **do** keep score, depth, time and nodes for every move (`-pgnout ... nodes=true`, the format `fastchess_report.py` reads), so its log A runs already; a pawn hash exists
  (2^14 entries, eval v2); and its log C for reverse-futility nodes is the trust log of 31 December (`../../active/TRUST-LOG-DESIGN-2026-12-31.md`), which also carries the killing tests of ideas 3 and 5.
- Odds in its table are the inventor's guesses.
