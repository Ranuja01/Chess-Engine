# The Stockfish network line, read for a first network (2026-12-31)

Question: how did the strongest network line get where it is, and what in it matters to one person who trains a FIRST network from a hand-written evaluation and own games?

**How to read the sources.** `hash` = Stockfish commit, found in `E:\chess_data\engines\histories\stockfish\logs\<release>.txt`. `sf_NN/...` = file under `...\stockfish\src\`. `nnue.md` = `...\_networks\nnue-pytorch\docs\nnue.md` (read whole, 2961 lines). `history.md` = `docs\nnue_architecture_history.md`. `trainer:` = file in the nnue-pytorch clone. Test results are quoted as written: "passed <0.00,2.00>" is an SPRT pass with those Elo bounds, **not** a gain of that size. STC = 10+0.1, LTC = 60+0.6, VLTC = 180+1.8 unless stated. "(inference)" = my conclusion, no source.

---

## 1. The short version

1. **The first network was small and plain, and it was worth about 90 Elo over the best hand-written evaluation of its day**: HalfKP inputs, 256x2 -> 32 -> 32 -> 1, one output, no buckets, no material path. "ELO: 92.77 +-2.1" at 10+0.1 and "89.47 +-2.0" at 20+0.2 with 8 threads against the classical evaluation (84f3e867, 2020-08-05). Every later step together is smaller than that first one in any single test I found.
2. **The first network and the first new architecture (2020-08 to 2021-05) were trained only on Stockfish's own search scores.** The SFNNv2 network used "64 billion positions ... generated and scored with the current master net" at depth 8, 9 and 10 (e8d64af1). Leela data entered on 2021-06-13 (f8c779db). So the line shows that an engine's own shallow searches are enough to make a network much stronger than the hand-written evaluation that started it. What it does not show is that this works at 100 million positions: the numbers in the log are billions.
3. **Labels were shallow: depth 8 to 11, or 5000 nodes per position.** Not deep analysis. The value is in the count and the spread of positions, not the depth of each label (e8d64af1, b939c805, cb9c2594).
4. **Bigger first layers failed at short time controls every time.** L1 1024 -> 1536: "Failed STC", "Failing LTC", "Passed VLTC 180+1.8" (c1fff716). 1536 -> 2048: failed STC, LTC "0.68 ± 1.5" (91553218). 2048 -> 2560: failed STC **and** VLTC 180+1.8, passed only with 8 threads (70ba9de8). A project that tests at short controls on one core should not copy today's sizes.
5. **The hand-written evaluation stayed in the engine for three years as a fast path** for lopsided positions, was worth "roughly 2Elo" at the end (STC -2.35 ± 1.1, LTC -1.74 ± 1.0 on removal, af110e02, 2023-06), and the hope "that this code could lead to further inputs to the NN or search did not materialize" (same commit). Its successor, a tiny second network, lasted from 2023-12 to 2026-05 and was then removed too (ab8f901d).
6. **What the search needed from the network was mostly a scale.** In the first release the output was multiplied by 5/4 and a tempo added "for compatibility with search and classical evaluation" (sf_12/src/evaluate.cpp, `Eval::evaluate`). A search tune five days after the merge passed in 3376 games (220ef1d2). The internal value that means "50% win" drifted from 237 to 348 units in two years of network changes (ad2aa8c0), which is why every pruning margin in internal units goes stale as networks change.
7. **Positions filtered out of training matter as much as positions put in.** Skip positions where the move played is a capture or the side is in check (trainer: `data_loader/cpp/training_data_loader.cpp` line 1056), skip the first plies of each game (28 to 30 in 2023), skip positions whose score disagrees strongly with the game result, thin out decided positions, flatten the piece-count distribution. Each of these was an Elo-passing change by itself (9ee58dc7, be9bc420, 6e0680ef, d60859c3).
8. **The result of the game is blended in late and lightly.** Fresh networks train on the search score alone (lambda 1.0); retraining moves linearly to 0.75 or 0.7 of score and 0.25 to 0.3 of result (c079acc2, 3d2381d7). One early retrain used 0.2 score / 0.8 result on self-generated data and also passed (b939c805).
9. **The material path beside the positional path (the "PSQT" output) fixed a real fault of the first network** ("evaluations skewed towards zero" in lopsided positions, e8d64af1), and was removed again in 2026 without loss once the rest was strong (a17c0ce2). For a first network it is cheap insurance.
10. **Speed work came as a long series of 1 to 10 % steps,** and the two that changed what was affordable were register tiling of the accumulator update (8b8a510f, 2020-09) and sparse multiplication in the first dense layer (38e61663, 2023-06, "up to 10%"). The per-king-square refresh cache arrived only in 2024 (49ef4c93), four years in.
11. **Threat inputs (2025-11) let the first layer shrink from 3072 back to 1024** (8e5392d7). They are the largest input change since 2021, they came from other engines (Monty, Yukari, PlentyChess are credited in the commit), and they took "over half a year" and a thread of "over 11k messages". Not first-network material, but the direction matters for a project with an attack-aware hand-written evaluation.
12. **Hand-tuning network weights by games worked** when the network was small: SPSA or a similar tuner on the output layer and hidden biases passed STC and LTC repeatedly in 2020-21 and 2024 (36c28863, 63281352, 49283d3a, 5752529c). It needs hundreds of thousands of games per pass.

---

## 2. Architecture timeline

One row per lasting step. "Sizes" reads inputs -> first layer (per side) -> hidden -> hidden -> output. Dates are the dates in `history.md`; where the commit date differs it is the author date in the log.

| Date / first release | Name, commit | Inputs | Sizes | Buckets, output | Measured at (as quoted) | Speed cost | Trained on (as stated) |
|---|---|---|---|---|---|---|---|
| 2020-08-06, SF 12 | SFNNv1, 84f3e867 | HalfKP: (own king square, piece square, piece, colour), 41024 with 64 unused; board **rotated** for Black (a leftover from Shogi, nnue.md "Which set of weights") | 41024 -> 256x2 -> 32 -> 32 -> 1 | none; one output; x5/4 + tempo in the engine | vs classical: "92.77 +-2.1" 10+0.1 1 thread, "89.47 +-2.0" 20+0.2 8 threads | "NNUE eval is slower than classical eval for most of the hardwares" (3dca13a9); no figure | "evalutions of millions of positions at moderate search depth"; trainer = the nodchip C++ learner. No more detail in the log |
| 2021-05-18, SF 14 | SFNNv2, e8d64af1 | HalfKAv2: kings included as pieces, 11 piece planes per king square; board **flipped** for Black | -> 512x2 -> 16 -> 32 -> 1 | 8 subnetworks and 8 material ("PSQT") values per input, both chosen by (piece count - 1) / 4 | "21.74 +-3.4" at 10+0.1; "5.85 +-1.7" at 60+0.6; passed 20+0.2 8 threads <0.50,3.50> | "~15-20% slower", "~2x larger" | 64 billion positions (193 GB), depth 8 / 9 / 10, "generated and scored with the current master net"; first net from the PyTorch trainer; 400 epochs, lambda 1.0 (fb2d175f) |
| 2021-08-15, SF 14.1 | SFNNv3, d61d3858 | HalfKAv2_hm: each side's view mirrored so its king is on files e to h; halves the input count | -> 1024x2 -> 8 -> 32 -> 1 | as v2 | passed STC <-0.50,2.50> and LTC <0.50,3.50> | first layer doubled, second layer halved "to reduce the speed impact"; no figure | stage 1: depth-9 Stockfish data, 350+ epochs, lambda 1.0; stage 2: a mix with Leela data, lambda 0.8 |
| 2022-02-10, SF 15 | SFNNv4, cb9c2594 | same | 1024x2, then the two halves of each side's vector multiplied element by element -> 1024 -> 16 (15 + 1 that skips straight to the output) -> 32 -> 1 | as v2 | passed STC <0.00,2.50> (16952 games), LTC <0.50,3.00> (14944 games) | "slightly faster" than a sigmoid-like activation that had been tested and not merged; no figure against v3 | stage 1 from random weights: Stockfish data at 5000 nodes, 400 epochs, LR 8.75e-4, gamma 0.992; stage 2: Leela mix, 800 epochs, LR 4.375e-4, gamma 0.995 |
| 2022-05-14, SF 15.1 | SFNNv5, c079acc2 | same | after 1024 -> 15: each value used twice, once squared and once clipped (15 -> 30) -> 32 -> 1 | as v2 | passed STC <0.00,2.50> (27288), LTC <0.50,3.00> (21792) | not stated | as v4; retraining with lambda falling linearly 1.0 -> 0.75 over 800 epochs |
| 2023-05-31, SF 16 | SFNNv6, c1fff716 | same | first layer 1024 -> **1536** | as v2 | 25k nodes/move: "26.9 +/- 1.6"; **failed STC**, failing LTC, passed VLTC 180+1.8 and 60+0.6 with 8 threads | not stated | from random weights, four stages, 400 + 3x800 epochs |
| 2023-07-01 | SFNNv7, 91553218 | same | first layer **2048** | as v2 | 25k nodes: "21.1 +/- 3.2" vs 1536; **failed STC**; LTC "0.68 ± 1.5"; passed VLTC | "-7.04330% +/- 0.130%" on one laptop CPU | five stages from random weights; 178 GB + 141 GB + 223 GB + ... |
| 2023-09-22, SF 16.1 | SFNNv8, 70ba9de8 | same | first layer **2560** | as v2 | 25k nodes: "16.2 +/- 2.3" vs 2048; **failed STC, failed VLTC 180+1.8**; passed 60+0.6 with 8 threads | not stated | six stages from random weights |
| 2023-12-02, SF 16.1 | second network, 584d9efe | same | 128x2 -> 15 -> 32 -> 1, used when the material difference is above about 5 pawns (1050 units; a pawn is 208: sf_16.1/src/evaluate.cpp, types.h) | as v2 | passed STC <0.00,2.00> (62432), LTC <0.50,2.50> (64830) | a gain: it is the fast path | "trained only on positions ... with high material difference", abs(simple_eval) > 1000 |
| 2024-04-01, SF 17 | SFNNv9, 0716b845 | same | first layer **3072** | as v2 | passed "VVLTC" twice; earlier versions "failed STC compared to the base 3072 net" | not stated | "10-stage sequence from scratch, starting in May 2023", then 648 output-side weights tuned by games |
| 2025-11-12, SF 18 | SFNNv10, 8e5392d7 | HalfKAv2_hm **+ Full_Threats**: one input per (attacking piece on square, attacked piece on square) | first layer back to **1024**; rest as v9 | as v2; first-layer scale 255 instead of 127 | passed STC <0.00,2.00> (63424), LTC <0.50,2.50> (27876), VVLTC; "LTC elo estimate on ARM: 13.9 ± 1.9" | "Improve Threats Speed" the next day: +5.4 % (3ae76847) | recipe `threats.yaml` in vondele/nettest; "800+ GB of storage" for the full set (trainer: docs/training.md) |
| 2026-02 | SFNNv11, v12: fac506bd, 83e42045 | threats to and from the king removed | same | same | non-regression passes | saves "13MB" and "approximately 0.8 threat feature updates per incremental accumulator update" | same recipe |
| 2026-02-18 | SFNNv13, a6d055d7 | same | second layer 16 -> **32** | same | **failed STC**, passed LTC <0.50,2.50>, passed VLTC SMP | affordable only because the first layer had shrunk | - |
| 2026-04-02 | SFNNv14, 5eeca739 | + "pawn pushes against a pawn" as threat inputs | same | same | passed STC and LTC | not stated | - |
| 2026-05-04 | small network removed, ab8f901d | | one network again | | removal **failed** both non-regression tests and was merged anyway for simplicity | "-2.5% in NPS" | - |
| 2026-07-03, 07-20, SF 19 | SFNNv15 (e33bb26e), SFNNv16 (f4bcd404) | + PP_3Wide: one input per pair of pawns on the same or neighbouring files; pawn-pawn threats dropped | 1024 -> 32 -> 32 -> 1 (sf_19/src/nnue/nnue_architecture.h) | as v2 | v16: "Failed STC" <0,2> (144768 games), "Passed LTC" <0.5,2.5> (189888), passed VLTC and VVLTC | "some 10%" at first, "3.5% slowdown overall" after optimisation | v15: "newly relabled data" |
| 2026-09-30 | SFNNv17, a17c0ce2 | same | material ("PSQT") path **removed** | 8 subnetworks | non-regression pass; "Training speed is significantly faster" | a gain | - |
| 2026-10-13 | SFNNv18, 5c4cef0b | piece-square inputs now indexed by own king (32 buckets) x opponent has a queen (2) | first-layer weights stored as int8 | 32 subnetworks = piece count x queens | passed STC, LTC; "All three single addition ablations failed non-reg" against the full change | not stated | - |
| 2026-10-28, 11-09 | SFNNv19 (ff7cee42), SFNNv20 (26647279) | third input block for positions with no rooks or queens | same | 192 subnetwork slots (piece count, queens, pawn spread, officers), over half "impossible ... dynamically pruned" | passed STC, LTC | not stated | - |

What the table shows that the usual summary does not:
- Sizes went 256 -> 512 -> 1024 -> 1536 -> 2048 -> 2560 -> 3072 -> **1024**. The growth from 1024 to 3072 took 13 months of training-stage work and paid only at long controls and many threads. Better inputs then replaced it.
- The second layer went 32 -> 16 -> 8 -> 16 -> 32. Nobody found a stable answer; it follows whatever the first layer costs.
- The only steps that passed a normal short test with room to spare were v2 (buckets + material path + better inputs), v4 (pair multiplication), v5 (squared activation), the small network, and threats.

---

## 3. What each design element is for

**King-relative inputs (HalfKP, HalfKA).** The plain input set is one switch per (piece, colour, square): 768. HalfKP makes a separate copy of those switches for every square of the own king, so the first layer can hold a different piece-square table for each king position (nnue.md "HalfKP"). That is how the network learns king safety and the worth of pieces near or far from the king without any attack computation. Cost: 40960 inputs instead of 768, so each weight sees 1/64 of the data; and every king move forces a full rebuild of that side's first-layer sums. *Small scale:* the inputs most starved of data. With tens of millions of positions, a full 64-square version will leave most weights barely trained (inference; nnue.md says of large input sets: "certainly will require more time to converge"). Fewer king buckets is the usual answer and is what Stockfish itself moved to in 2026 (32 buckets, 5c4cef0b).

**Mirroring (the "_hm" in HalfKAv2_hm).** Each side's view is mirrored left-right so the own king is always on files e to h. Halves the inputs. "While this assumption obviously doesn't hold in chess it works well in practice ... the strength difference is hardly measurable" (nnue.md "HalfKAv2_hm"). *Small scale:* take it from the start; it doubles the data per weight for free.

**Perspective.** Two first-layer sums are kept, one as seen by White and one as seen by Black (Black's view flipped top to bottom with colours swapped), sharing the same weights. They are joined with the side to move first, so "the net can learn tempo" (nnue.md "How to combine multiple accumulator perspectives"). Stockfish started with a 180-degree rotation for Black, "arguably incorrect for chess, but it worked surprisingly well", and changed to a flip in v2. *Small scale:* essential, and no extra data cost because the weights are shared.

**Output buckets (subnetworks, "layer stacks").** The small layers after the first one exist in 8 copies; the copy is picked by piece count, `(count - 1) / 4`. "Only one subnetwork is evaluated for any position, no or marginal speed loss" (e8d64af1). It plays the part of the middlegame/endgame blend in a hand-written evaluation. In the trainer all copies are computed and one is selected, and the first of these layers gets a shared "virtual" layer so the copies start alike (nnue.md "Multiple subnetworks"; trainer: `model/modules/layer_stacks.py`, `FactorizedStackedLinear`). *Small scale:* cheap in speed; the cost is data, since each copy sees one eighth of it. Arrived with v2 nine months after the first network, bundled with two other changes, so its own worth is not in the log. In the 2026 ablation of three additions "the closest one seems to be output buckets only, which might have been a gainer on it's own" (5c4cef0b).

**The material part beside the positional part ("PSQT" output).** Each input also has a small weight that goes straight to the output, skipping every layer: a learned piece-square table. Reason given: it "allows learning piece values more directly than the previous network architecture. The effect is visible for high imbalance positions, where the current master network outputs evaluations skewed towards zero"; "initialized to classical material values on the start of the training" (e8d64af1). Side uses: the gap |material part - positional part| served as a "complexity" number for the search for four years (sf_17/src/evaluate.cpp, `nnueComplexity`), and the engine weighted the two parts a little unequally (125 : 131 in SF 17). *Small scale:* relevant. A first network trained on few lopsided positions will flatten large advantages, and this path is the cheap fix. Removed in 2026 as a non-regression (60888387, a17c0ce2), so it is a crutch, not a law.

**Factorisation.** Training-only extra inputs that tie related weights together: with HalfKP, a plain (piece, square) input is added beside each (king square, piece, square) input, learns what is common to all king squares, and is added into the real weights when the file is written (nnue.md "Feature factorization"). Purpose: "even the rarest of feature weights being populated quickly with reasonable values". The document's own verdict: "it seems to only be relevant in the early stages ... quickly becomes unimportant and in later stages of the training can be removed". *Small scale:* this is the element whose value goes **up** as data goes down (inference from the quoted purpose). Every training command in the log from 2021 on uses the factorised set (`--features=HalfKAv2^`, `HalfKAv2_hm^`).

**Clipped activation.** Values are cut to the range 0..1 after each layer. The cut at the top is there for integer arithmetic, not for learning: "ClippedReLU would ideally be replaced with ReLU, but aggressive quantization requires reducing the dynamic range" (nnue.md "Clipped ReLU layer"). It lets the first-layer output be stored in 8 bits. *Small scale:* essential the moment integer inference is used.

**Squared and multiplied activations.** v4 multiplies the first half of each side's first-layer vector by the second half, element by element ("product pooling", nnue.md "Pooling layers": "it increases the network's capacity, while other pooling layers only allow reducing dimensionality"). It also halves the input count of the next layer. v5 feeds the next layer's values in twice, once squared. *Small scale:* a later refinement in this line (18 and 21 months in). Costs nothing in data. Needs care in integer arithmetic: v5 shipped "with a ~0.8% error in quantization regarding the newly added activation function" (c079acc2).

**Sparse multiplication in the first dense layer.** After clipping, most of the first-layer outputs are zero: "<=15% density for the common sizes" (nnue.md "Linear layer with sparse input", figure `fc_input_density.png`). So the next layer finds the non-zero inputs first, in groups of four, and only multiplies those; the network's neurons are reordered once after training so that non-zeros sit together, "a minor (~2%), but essentially free, speedup" (nnue.md "Helping the odds"). *Small scale:* pays in proportion to first-layer width; "whether this approach works for your particular case needs to be thoroughly tested" (nnue.md). Came in 2023 when the layer was 1536 wide.

**Incremental and lazy updates of the first-layer sums ("accumulator").** A move changes two to four inputs, so the sums are updated by adding and subtracting a few weight columns instead of recomputed (nnue.md "Accumulator"). The sums live on the search stack, one per ply, so undoing a move costs nothing. *Lazy* means the update is not done in make-move but when an evaluation is asked for, walking back to the nearest ancestor that has sums; the search makes many moves it never evaluates. The first release already did this for one ply back (sf_12/src/nnue/nnue_feature_transformer.h, `UpdateAccumulatorIfPossible`); later versions look further back (2046d5da, "roughly 2-3% speedup"). *Small scale:* the one-ply version is essential; the rest is polish.

**The per-king cache ("Finny tables").** A king move changes every input of that side, which used to mean adding about 30 columns from zero. The cache keeps, per thread and per king bucket, the last sums computed for that bucket together with the piece placement they belong to; a refresh then applies only the difference between that placement and the current one (49ef4c93: "This idea, was first described by Luecx (author of Koivisto)"). *Small scale:* matters in proportion to how often kings move in the tree and how wide the layer is. Stockfish ran four years without it.

**A small network for lopsided positions.** A 128-wide copy of the same design, used when the plain material count differs by more than about 5 pawns, trained only on such positions; with the big network re-run when the small one says the position is close (0b089531). It replaced the hand-written evaluation in that role. *Small scale:* not for a first network. It existed because the big network had become slow; removed when the big one shrank (ab8f901d), and its removal commit reports a game lost because "all positions go to small net" in a fortress.

**Threat inputs.** One input per ordered pair (piece A on square X attacks piece B on square Y), seen from each side and mirrored like the rest. They "function as an add-on": "'piece' features ... providing the foundation, while the 'threat' features add many minor corrections" (nnue.md "Full_Threats feature set"). Redundant pairs are dropped (a rook attacking a queen implies the queen attacks the rook; same-type pairs keep one direction), and attacks on the king were dropped later because "evaluation is not called in check". 59808 inputs in SF 19 (sf_19/src/nnue/features/full_threats.h). Many more inputs change per move than with piece inputs, so update speed is the hard part: the log has about twenty speed commits for them in a year. *Small scale:* out of reach as a first step (data, and the update code). But they are the proof that giving the network attack relations directly is worth three times the first-layer width (inference from 3072 -> 1024).

**Pawn-pair inputs.** One input per unordered pair of pawns on the same or neighbouring files, either colour. "Invented by Jonathan for Pawnocchio, based on his observation that in a net trained on *all* pairs of pawns, the most important pawn pairs were those differing by at most one file" (f4bcd404). They cover passed, doubled, backward, opposed and connected pawns without naming them. *Small scale:* same answer as threats; but far fewer inputs change per move (only pawn moves), so of the two it is the cheaper to run (inference).

---

## 4. Data and training

### Where the positions came from, by stage

| Period | Source | Label | Size | Other engines' data? | Source |
|---|---|---|---|---|---|
| 2020-08, first nets | "millions of positions at moderate search depth"; first nets by two volunteers; nodchip C++ learner inside a Stockfish fork | first: static eval of the leaf of the main line; from 2020-08-10: the search score itself ("First trained net using search eval instead of pv leaf static eval") | not stated | no | 84f3e867, bcdf41da |
| 2020-09 | same pipeline; "Net trained from scratch, so it has quite different features extracted compared to the previous net" | - | SF 13 release note: "retrained on billions of positions" | no | 9cc482c7, sf_13.txt line 2634 |
| 2021-05, SFNNv2 | self-play with random opening moves, scored by the then-current network | fixed depth 8, 9, 10 | 64 billion, 193 GB | no | e8d64af1 |
| 2021-06-03 | + 2 billion positions chosen because "the static eval is significantly different from d9 search" ("wrongNNUE") | depth 9 | 2 billion | no | d53071ef |
| 2021-06-13 on | Leela self-play games (T60, T74) | Leela's own search value | 6.3 billion Leela beside 16 billion Stockfish in one mix | **yes** | f8c779db, 14b673d9 |
| 2021-07 | one retrain on fresh self-play from the newest net | depth 9 to 11, written from ply 10, |score| <= 1500 | "around 16B" | no (this stage) | b939c805 |
| 2021-11 on | Stockfish data at **5000 nodes** per position from unbalanced openings, beside Leela T60 to T76 | 5000 nodes; Leela value | 99 GB mix | yes | 9ee58dc7, cb9c2594, 7d82f0d1 |
| 2022-07 | + Chess960 positions at 5000 nodes | - | - | yes | 85f8ee61 |
| 2022-12 to 2024 | mostly Leela T77 to T80 by month, results corrected with 7-piece tablebases, filtered by a depth-6 two-line Stockfish search, de-duplicated | Leela value; game result from tablebases | 338 GB, later 514 GB | **mostly** | c6208861, 3d2381d7, c3ce2204, f12035c8 |
| 2025-11 on | recipe file `threats.yaml`; v15 "newly relabled data" | not in the log | "800+ GB" | not readable from the log | 8e5392d7, e33bb26e, trainer: docs/training.md |

**The dependence on Leela, stated plainly.** Everything up to and including the architecture change of May 2021 was Stockfish teaching Stockfish. From June 2021 the best networks were finished on Leela data, and from late 2022 the dataset was mostly Leela data. But **even then every new architecture was started from random weights on Stockfish-only data** (stage 1 of v4, v5, v6, v7, v8: `nodes5000pv2_UHO`, `large_gensfen_multipvdiff_100_d9` and similar, 400 epochs, lambda 1.0) and only later stages used Leela (cb9c2594, c1fff716, 91553218, 70ba9de8). The gain of the first Leela net over the best self-data net was an SPRT pass at <-0.50,2.50> and <0.50,3.50> (8ec9e108), a few Elo, not a new level.

### How positions were generated (the self-data recipe)

The one full command in the log (d53071ef, 2021-06):
`generate_training_data depth 9 count 31250000 random_multi_pv 2 random_multi_pv_diff 100 random_move_max_ply 8 random_move_count 3 ... eval_limit 32000`
and the later one (b939c805): `min_depth 9 max_depth 11 ... random_move_count 10 random_move_max_ply 80 random_multi_pv 12 random_multi_pv_diff 100 random_multi_pv_depth 8 write_min_ply 10 eval_limit 1500 book noob_3moves.epd`.
In words: self-play at a fixed shallow depth; a few moves per game are replaced by a random pick among the best 2 to 12 moves that are within 100 units of the best; nothing is written before ply 10; positions with a huge score are dropped. Diversity comes from the randomised moves and the opening book, not from the engine's own variety.

### Filters applied at training time

| Filter | What it does | Source |
|---|---|---|
| "smart fen skipping" | drop a position if the move played from it is a capture or the side to move is in check: the score of such a position is not a quiet-position score | trainer: `training_data_loader.cpp` line 1056 `config.filtered && (e.isCapturingMove() || e.isInCheck())`; on in every command from fb2d175f |
| random skipping | keep 1 position in N+1 at random (N = 3 by default, up to 14 for Leela data, where neighbouring positions are alike) | f8c779db; trainer: `data_loader/config.py` `random_fen_skipping` |
| result-agreement ("WDL") skipping | drop positions with a probability that grows when the score and the final result disagree: "less likely to try to learn from misevaluated positions" | 9ee58dc7 (LTC "3.30 +-1.8", STC "-0.44 +-1.8") |
| early plies | skip all positions with ply <= 28 (later 30; current default 18 hard, soft to 32) | be9bc420, 37160c4b; trainer: `early_fen_skipping`, `soft_early_fen_skipping` |
| piece-count balance | weight or sample so that 16-piece positions are most frequent: weight `i * (32-i)/(16 * 16)+1` | 6e0680ef; trainer: `pc_y0..pc_y4` |
| best-move-is-capture, by search | a depth-6 two-line search; drop the position if the best move is a capture; later also if there is "only one good move" | c6208861, 3d2381d7 |
| one legal move | dropped | 37160c4b |
| duplicates | keep a position once, the newest score winning | c3ce2204 |
| decided positions | "Skip 70% of the positions where |eval|>1000" | d60859c3 (2026-11) |

### Loss, blend, schedule

- **Loss.** Both the network's output and the label are turned into an expected score with a sigmoid (scale near 400 internal units in the early trainer; "in_scaling is set to 361" in b939c805); the loss is the difference to a power: `torch.pow(torch.abs(p - q), 2.6)` (b939c805, 2021-07), 2.5 a year later (4b4b7d12), 2.434 now (trainer: `model/config.py` `pow_exp`; `model/nnue.py` `calculate_sf_loss`). "Higher exponents give more weight towards precision at a cost of accuracy" (nnue.md "Mean Squared Error").
- **An asymmetry.** The loss is raised when the network is more optimistic than the label: "increasing loss by 20% when Q is too high" (1b7dea3f); now `qp_asymmetry` 0.229 (trainer: same files).
- **Blend with the result ("lambda", 1.0 = score only).** 1.0 for every from-scratch stage. 0.8 for the second stage of v3 (d61d3858). Back to 1.0 with v4 "because tests show that WDL-skipping ... performs better with lambda=1.0" (cb9c2594). From v5: linear from 1.0 at the first epoch to 0.75 at epoch 800 (c079acc2); end value 0.7 from 2023-01 (3d2381d7). The outlier: 0.2 on 16 billion fresh self-play positions (b939c805).
- **Learning rate.** From scratch: 8.75e-4 multiplied by 0.992 each epoch, 400 epochs. Retraining: 4.375e-4 multiplied by 0.995, 800 epochs ("to flatten the LR curve and allow for longer training ... possibly mostly noise after around epoch 600", cb9c2594). In 2026, a "longer finetune with one-tenth LR" passed STC and LTC (2d54ef33), and so did plain "longer training" (bc944563).
- **Optimiser.** Ranger (b939c805), ranger21 from 2023-12 for "faster convergence" (f12035c8), AdamW from 2026-08: "around 5% faster" training, and the net came out "less sparse and thus a little slower" for unknown reasons (f21610e5).
- **Batch.** 16384 in every 2021-23 command; 131072 is today's default (trainer: `config.py`).
- **Epoch.** Not a pass over the data. Today one epoch is 2^30 positions (trainer: `config.py` `epoch_size`); what it was in 2021-23 I did not check. 800 epochs of today's size is about 860 billion samples.
- **Picking the network.** Never by loss. Every 20th epoch was saved and played "at 25k nodes per move" against a baseline; "In total 16 runs were made with these settings and the best nets chosen according to playing strength" (cb9c2594). Loss curves were "very spiky" on Leela data and the net still passed (f8c779db).
- **Weight limits for integer inference** are enforced during training: the 8-bit layers can only hold weights up to 127/64, so weights are clamped after each step (nnue.md "Accounting for quantization in the trainer"). The current trainer also rounds weights and activations in the forward pass during training (trainer: `model/config.py` `use_fake_weight_quantization`, `use_fake_act_quantization`).
- **Tablebase scores** in labels are remapped before the sigmoid so they do not act as huge values (trainer: `model/nnue.py` `remap_tablebase_score`).

### What turned out to be a mistake, as stated

- The Shogi rotation for Black's view (corrected in v2; nnue.md).
- Missing bias in the shared part of the first small layer (c079acc2: "previously missing (no measurable improvement but at least neutral in principle)").
- A run "does not have adjusted scaling — not because we didn't want to, but because we forgot" and still passed (f8c779db).
- "half of the randomly interleaved dataset due to a mistake merging" (3bea736a).
- Data skewed to low piece counts, and Leela's "endgame weaknesses reflected in training data", blamed for "SF misplaying due to wrong endgame evals" (f12035c8). The answers were more result-agreement skipping and tablebase-corrected results.
- Removing positions where the best move is a capture was later partly undone: v9's last stages kept their scores "for compatibility with skipping SEE >= 0 positions" (0716b845), and a 2024 net used "data without bestmove captures removed" (1b7dea3f). The filter that stayed is the cheap one (move played is a capture, or in check).

---

## 5. The network and the search

### How the output was used and scaled

| Release | What the engine did with the network's number | Source |
|---|---|---|
| SF 12 (2020-09) | `NNUE::evaluate(pos) * 5 / 4 + Tempo`, then damped by the 50-move counter. A commit nine days after the merge set out to match magnitudes: "since we are mixing NNUE and classical evals matching their magnitudes closer allows for better comparisons" | sf_12/src/evaluate.cpp `Eval::evaluate`; 6eb186c9; tempo 8b8412ef; damping e5f450cf |
| SF 13 (2021-02) | scale by material: `* (641 + mat / 32 - 4 * rule50) / 1024`, "from about 1.5 in the opening to 1.0 for pure pawn endgames. This helps Stockfish to avoid exchanges of pieces ... when she has the advantage"; pawns added to the material count two days later | sf_13/src/evaluate.cpp; 1dbd2a1a, 5af09cfd |
| SF 14 (2021-07) | `scale = 903 + 32 * pawns + 32 * non_pawn_material / 1024`; inside the network the material part and the positional part are weighted (128-7) : (128+7) when material is about level | sf_14/src/evaluate.cpp; sf_14/src/nnue/evaluate_nnue.cpp `evaluate` |
| SF 15 (2022-04) | "optimism": a small value supplied by the search is added before the material scaling and taken out after ("SF will play a little bit more risky ... keeping even more material on the board when she has an advantage"); multiplied up by `complexity = |nnue - material tables|` | sf_15/src/evaluate.cpp; a5a89b27 |
| SF 16 (2023-06) | `v = (nnue * (945 + npm) + optimism * (150 + npm)) / 1024` | sf_16/src/evaluate.cpp |
| SF 17 (2024-09) | `nnue = (125 * psqt + 131 * positional) / 128`; complexity = `|psqt - positional|`; the score is pulled towards zero by complexity (`nnue -= nnue * complexity / 17864`); material scaling; rounding to a grain of 16 with one bit of noise from the position key | sf_17/src/evaluate.cpp |
| SF 19 (2026) | `nnue = psqt + positional`; `v = nnue + (nnue * material + optimism * 7675) / 91000`; 50-move damping. The complexity term survives; the unequal weights are gone | sf_19/src/evaluate.cpp; 60888387 |

Three things stayed for all six years: **material scaling** of the output (more pieces on the board = larger score, which makes the engine avoid trades when ahead), **damping by the 50-move counter**, and a clamp below the tablebase range. The pawn-count part of the scaling was removed (c6edf33f, 2021-12), put back (69639d76, 2023-02), removed (7bd23d4d, 2023-04), put back (ee53f8ed, 2023-07): it is worth about the resolution of the test.

### The scale of the output drifts

"our evaluation is, since NNUE, no longer related to the classical parameter PawnValueEg (=208). ... the eval needed to have 50% win probability at fishtest LTC (in cp and internal Value): June 2020: 113cp (237); June 2021: 115cp (240); April 2022: 134cp (279); July 2022: 167cp (348)" (ad2aa8c0, 2022-10). The fix was for display only: the printed score is rescaled so that 100 means a 50 % win chance; from 2024 the rescaling depends on material (9b92ada9). **The search still works in internal units**, so every margin in it is tied to whatever scale the current network happens to output.

### The hybrid period (2020-08 to 2023-06)

- Day 1 after the merge: use the network only "on quite balanced material positions", the hand-written evaluation otherwise, because the network "is slower than classical eval for most of the hardwares" (3dca13a9; passed STC in 3168 games, which means a large gain). The switch was the size of the piece-square score, threshold 550 then 682 internal units (sf_12, sf_13 `NNUEThreshold1`).
- Then a year of small rules: more network when there are many pawns (2bfde554); more network as the 50-move counter grows, "to double-check the potential fortress branches" (cd0b8b4c); back to the network if the hand-written score comes out small (1bcc981a); the hand-written evaluation at random in 1 node of 8 when the imbalance is moderate (d539da19, 0405f354); the hand-written evaluation for bare endgames, "the most critical case is a bishop + A/H file pawn vs naked king draw" (190dd26b, comment in sf_13/src/evaluate.cpp); a Chess960 correction term for cornered bishops (ace9632c, 329bdbd9).
- With SFNNv2 most of these were deleted: "for the new network architecture these rules can be simplified" (4c029983); the lazy shortcut inside the network went too (f1937784).
- By SF 16 one rule was left: hand-written evaluation only if the piece-square score exceeds 2048, annotated "(~4 Elo at STC, 1 Elo at LTC)" (sf_16/src/evaluate.cpp).
- Removed 2023-06 (af110e02, text in section 1 item 5). Three months later a pure material count took the same role for "about 2% of the leaves" (b25d68f6), then the 128-wide network (584d9efe), then nothing (ab8f901d).

The hand-written evaluation was never blended with the network's score in any release I read: each position got one or the other. The only use of both numbers at once was the "complexity" difference.

### Search constants

- A general search tune passed five days after the merge in 3376 games at STC and 8360 at LTC (220ef1d2). Passing that fast means the old constants were well off for the new evaluation.
- Named re-tunes follow the big network changes: "Search tuning at very long time control with new net" after L1 1536, where "the most significant change would be the singularBeta formula" (06186b78); "Post-NNUEv10 tune" after threats, where "the main changes are more aggressive corrections, futility pruning, and extensions" and which **failed STC and passed LTC** (d9fd5165).
- Which constants moved in 2020 is not in the message of 220ef1d2. I did not read the diff.

### Correction history

Arrived 2023-12-31, three and a half years into the network era, from another engine: "Idea from Caissa ... With given pawn structure collect data with how often search result and by how much it was better / worse than static evalution of position and use it to adjust static evaluation" (b4d995d0; passed STC <0,2> in 128672 games and LTC <0.5,2.5> in 97422). Material, non-pawn, minor/major and continuation variants followed in 2024 (ddc9f48b, 60351b9d, 6592b13d). It is a search-side patch for evaluation error and does not depend on the evaluation being a network. The timelines in `../../active/research-2026-12-31/` cover it.

---

## 6. Inference in code

### What makes it fast, in the order it came

| When | Trick | Gain as stated | Source |
|---|---|---|---|
| 2020-08, first release | first-layer sums kept per ply on the search stack; updated from the previous ply's sums when they exist, else rebuilt; AVX2 / SSE paths; 16-bit sums, 8-bit activations, 8-bit weights in the dense layers, 32-bit dot products | (the baseline) | sf_12/src/nnue/nnue_feature_transformer.h `UpdateAccumulatorIfPossible`, `RefreshAccumulator`; nnue_common.h `kWeightScaleBits = 6`, `FV_SCALE = 16` |
| 2020-08 | VNNI dot-product instruction | not stated | dd63b98f |
| 2020-09 | **tiling**: do the update a block at a time in local variables sized so "the compiler keeps the whole array in vector registers" | passed STC in 4872 games (W 623 L 477) | 8b8a510f |
| 2020-09 | large pages for the weights | not read | 485d517c |
| 2020-10 | look further back than one ply for usable sums; update only the nearest one | "roughly 2-3% speedup" | 2046d5da |
| 2020-12 | add two partial products in 16 bits before widening | "about 5% speedup" | d862ba40 |
| 2021-05 | only one of the 8 subnetworks is run per position | "no or marginal speed loss" | e8d64af1 |
| 2022-09 | special dense-layer code for small layers | +0.71 % | 82bb21dc |
| 2023-02 | ask for an update of the parent's sums before searching many children | passed <0,2> | ff5a6f8d; replaced 2025 by e9997afb |
| 2023-06 | **sparse first dense layer**: find non-zero inputs in groups of 4, multiply only those | "up to 10%" (+9.9 % on one CPU) | 38e61663 |
| 2023-06 | reorder neurons after training so zeros cluster | +1.13 % | 32d3284d |
| 2023-06 | compressed file format | 70 -> 39 MiB | a46087ee |
| 2023-09 | use 16 registers, not 32, on AVX-512 (the compiler was spilling) | "Up to 17%" | 95fe2b9a |
| 2024-04 | **per-king refresh cache** | STC results only as links | 49ef4c93 |
| 2025-04 | two moves applied in one update when the second captures the piece the first moved | passed <0,2> | fda269a2 |
| 2025-10 | split the sum update three ways | passed <0,2> | b09339a4 |
| 2026-06 | one combined sum per side for piece and threat inputs | "about a 2.5% speedup" | 7c7fe322 |
| 2026-07 | squared and clipped activation in one pass | +2.45 % | 1c384d3a |
| 2026-10 | first-layer weights in 8 bits, because "memory bandwidth has become a bigger bottleneck" | not stated | 5c4cef0b; nnue.md "I8 quantization" |
| 2026-12 | the plain-C++ path, no intrinsics: transposed weights, tiled updates | "~240%" | fc004657 |

### The integer scheme (unchanged since 2020)

From nnue.md "Stockfish quantization scheme" and "The math of quantization":
- First layer: weights and biases x127 (x255 since SFNNv10), stored and summed in int16. The activation maps the sum to 0..127 in int8.
- Dense layers: int8 weights x64, so a weight cannot exceed 127/64 = 1.98 and the trainer must clamp to that; int32 sums; shift right by 6; clip to 0..127.
- Output: scaled so that the network's 1.0 is a chosen number of engine units; divided by 16 at the end (`OutputScale`, sf_14 to sf_19 `nnue_common.h`).
- "Floating point is not an option for achieving maximum engine strength ... (though floating point representation is used by some engines due to its simplicity)" (nnue.md "Quantization 101").
- Overflow of the int16 sums must be impossible for every reachable set of inputs: "The quantization scheme must be chosen such that no combination of possible active features can exceed the maximum value" (nnue.md "Accumulator").

### The minimum set for a first version on one AVX2 core

All of this is in nnue.md with code, and all of it was in Stockfish by the end of 2020:
1. Two int16 sums per ply on the search stack (one per side's view); copy-and-update on evaluation, not on make-move; nothing to do on unmake.
2. Update from the parent when the parent has sums; otherwise rebuild from the piece list. A king move rebuilds that side (or, with a small number of king buckets, only when the bucket changes).
3. The update loop written so the running sums stay in registers ("tiling"). nnue.md gives the limit: 16 AVX2 registers x 16 int16 = 256 values per pass; wider layers need several passes over the same input list ("First set of hidden neurons").
4. int16 -> int8 clipping with `packs` + `max`; the dense layer with `maddubs` + `madd` (nnue.md "m256_add_dpbusd_epi32", "crelu16").
5. Weights aligned to 64 bytes, read once at start.

Not needed at first (inference from the dates above and from the layer widths at which they were added): the sparse dense layer (pays from about 1000 wide), the per-king cache (2024), looking back more than one ply, large pages, neuron reordering, a compressed file.

What the first release had and a new project can skip: the template-recursive layer definition (rewritten in 2022: "no longer uses a recursive implementation", cb9c2594) and SSE2 / MMX paths.

---

## 7. What did not work or was taken out again

| Item | What happened | Source |
|---|---|---|
| Hand-written evaluation as a partner of the network | shrank from the main fast path (2020) to "~4 Elo at STC, 1 Elo at LTC" (2023), then removed at -2.35 ± 1.1 STC | sf_16/src/evaluate.cpp; af110e02 |
| Hand-written evaluation as a source of inputs for the network or search | "did not materialize" | af110e02 |
| Shortcut inside the network: trust the material part alone when it is large | added with v2 (2021-05), removed nine days later as a simplification; came back for the small network in 2024 (78311315) and was removed again (8ee9905d) | f1937784 |
| Pure material count for lopsided leaves, with random noise | lasted three months | b25d68f6 -> 584d9efe |
| The second, small network | 2023-12 to 2026-05; removal lost a little Elo and was accepted | ab8f901d |
| Unequal weights for the material and positional parts | from 2021; removed 2024 (86b56405), restored six days later (025da6a0), removed 2026 | 60888387 |
| The material ("PSQT") path itself | 2021-05 to 2026-09 | a17c0ce2 |
| Material imbalance term added to the network's score | removed as a non-regression | ed24e3a0 |
| Probabilistic choice of evaluation by node count | a 2020 device, gone with v2 | d539da19, 4c029983 |
| Threats on and from the king as inputs | in v10, out in v11 and v12 | fac506bd, 83e42045 |
| Sigmoid-like activation ("Quantmoid4") | documented at length in nnue.md, "previously tested", never in a release; pair multiplication took its place | cb9c2594 |
| Second layer of 8 | v3 only; 16 from v4, 32 from v13 | history.md |
| Removing all positions whose best move is a capture | partly reversed in 2024 | 0716b845, 1b7dea3f |
| First layer of 1536, 2048, 2560 at short time controls | each failed STC; 2560 failed VLTC on one thread too | c1fff716, 91553218, 70ba9de8 |
| Second layer 16 -> 32 at short time control | failed STC, passed LTC | a6d055d7 |
| AdamW in place of ranger21 | passed, but the net is "less sparse and thus a little slower" for reasons "unclear" | f21610e5 |
| Hand-editing weights: "manually edited with an hex editor 10 values randomly chosen" | passed STC and LTC, and was then used as a start for retraining | 14b673d9, ba01f4b9 |

The last row is in the log as a success. It is better read as a measure of how much noise an SPRT pass at <0.50,3.50> can carry (inference).

What contradicts the pattern "more is better": threats made the first layer three times smaller; the 2026 work is more input kinds and more output buckets on a 1024-wide layer, not width.

---

## 8. For a first network by one person

Marked (S) where the Stockfish record supports it directly, (I) where it is my inference from that record.

### Essential (present in the 2020 network, or added within nine months and never questioned)

- Two views with shared weights, side to move first. (S: nnue.md)
- Sparse 0/1 inputs and incremental first-layer sums on the search stack. (S)
- Integer inference with clipped activations, and a trainer that clamps weights to what the integers can hold. (S: nnue.md "Accounting for quantization in the trainer")
- Labels from the engine's own shallow search, not its static evaluation: the switch from "pv leaf static eval" to "search eval" was the second net update in the log. (S: bcdf41da)
- Training on an expected-score scale through a sigmoid, not on raw centipawns. (S: nnue.md "Converting the evaluation from CP-space to WDL-space")
- Dropping positions where the move played is a capture or the side is in check. (S)
- Randomised early moves in the generating games, and nothing written from the first plies. (S: commands in d53071ef, b939c805)
- A fixed scale between the network's output and the search's units, set on purpose and checked after every new network. (S for the drift: ad2aa8c0; I for the conclusion)
- Choosing among saved networks by games at fixed nodes, not by loss. (S: cb9c2594)
- A search re-tune after the switch. (S: 220ef1d2)

### Worth having early because they cost little and help most when data is short

- Left-right mirroring by king side. (S: "hardly measurable" loss for half the inputs)
- A coarse king bucketing in place of 64 king squares. (I: Stockfish used 64, then 32 mirrored; with a hundredth of its data the argument for fewer is stronger. Not tested in this record.)
- Factorised inputs during training. (S for purpose; I that it matters more with less data)
- The direct material path, started from the hand-written piece values. (S: e8d64af1 gives both the fault and the fix)
- Flattening the piece-count distribution. (S: 6e0680ef)

### Later refinements (each real, each small, each after the basics were right)

- Output buckets by piece count. (I put it here and not above because each bucket divides the data by 8; with a few hundred million positions a smaller number of buckets is the cautious start. The record gives no single-change number for it.)
- Pair multiplication after the first layer; squared activation. (S: v4, v5)
- Result blending with a schedule; result-agreement skipping; the power-2.5 loss; the optimism asymmetry in the loss. (S)
- Tuning output-layer weights by games. (S; needs about 80k to 800k games per pass: 63281352, 49283d3a)
- Sparse first dense layer, per-king cache, deeper look-back. (S)
- Material scaling of the output and "optimism". (S; these are search-style terms and belong to the search tune)

### Pays only at billions of positions, or at long time controls and many threads

- First layers above 1024. (S: three failed STC tests)
- Multi-stage training of 6 to 10 stages. (S: 70ba9de8, 0716b845)
- 7-piece tablebase correction of results, depth-6 filtering of every position, de-duplication across runs. (S: 12 to 16 TB of tablebases in 3d2381d7)
- Threat inputs and pawn-pair inputs as Stockfish built them. (S for the effort; I for "only": the commit credits three smaller engines that had threat inputs first, which this report did not read)
- 32 or 192 output buckets. (S: over half of 192 were empty even at Stockfish's data size, 26647279)

### The three numbers to keep in mind when sizing the first attempt

- First network: 256 wide per side, about 10.5 million first-layer weights (20 MB), +90 Elo over a top hand-written evaluation. (84f3e867; size from nnue.md "Feature set")
- Its data: "millions" at first, "billions" within six months, 64 billion for the first new architecture. Nothing in this record says what 100 million positions buys. (S for the numbers; the gap is real)
- Trainer hardware as documented today: "at least 16 GB of system RAM and 8 GB of GPU VRAM. 8 GB of VRAM is tight" (trainer: docs/training.md). That is for today's architecture; the 2021 runs used one GPU with batch 16384.

### One thing this line did that fits this project's plan, and one that does not

- Fits: the bootstrapping loop. Train on the engine's scores; generate new data with the new network; in particular add positions "for with the static eval is significantly different from d9 search" (d53071ef). That last step is a teacher-error dataset, and a project with its own diagnostics for where the hand-written evaluation fails can build one on purpose. (I)
- Does not fit: from mid-2021 the strength of this line rests on another project's data. A plan that forbids that should take its expectations from the 2020-08 to 2021-05 part of the timeline only: +90 for the first network, then +21.74 ± 3.4 STC / +5.85 ± 1.7 LTC for a much better architecture trained on 64 billion self-scored positions.

---

## 9. What I could not settle, and what I did not read

**Not settled**
- How the 2020 networks were made in detail: depth, position count, blend, number of passes. The log says "millions of positions at moderate search depth" and no more. The trainer of that time was the nodchip fork, which is not in the material.
- The single-change value of output buckets, of the material path, and of HalfKA over HalfKP: they arrived together in e8d64af1 with one test.
- What an epoch was in the 2021-23 trainer (today 2^30 positions), so "400 epochs" cannot be turned into a sample count for those years.
- Whether result blending helps or hurts on self-generated data at small scale: the record has lambda 1.0, 0.8 and 0.2 all passing in different settings.
- The speed cost of each width step except 2048 (-7.04 % on one CPU).
- What the 2025-26 training data is made of (the recipe files live in another repository, not on disk).
- Gains of the per-king cache: the commit gives links, not numbers.
- Which search constants moved in the August 2020 tune.

**Not read**
- The diffs of any commit (messages and release sources only), the SIMD headers of SF 18 and 19 in detail, `full_threats.cpp`, `pp_3wide.cpp`, `nnue_accumulator.cpp`.
- The trainer's CUDA kernels and data-loader C++ beyond the skip predicate; `ftperm.py` (the neuron reordering); `docs/tiled_ft_backward.md`.
- The linked design documents and test pages on the web (the training log of the trainer's main author, the threat-input summary PDF, fishtest pages). No web pages were opened for this report.
- Net updates between the rows of the timeline were sampled, not all read (about 60 of roughly 105 by title).
- Unusual dates: `history.md` and the logs on disk run to SFNNv20 in 2026-11; rows after 2025 are reported as they stand in that material.
