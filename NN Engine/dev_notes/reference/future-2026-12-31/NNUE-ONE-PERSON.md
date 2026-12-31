# The first network of a small engine, and the next few (read 2026-12-31)

Question: how did one-person and small-team engines make their **first** network from a hand-written evaluation (HCE), what did the next few networks change, and what
would they do differently. Read: the commit logs and release trees of Berserk, Koivisto, Ethereal, Reckless, Texel and Weiss under `E:\chess_data\engines\histories\`, the
Reckless network changelog, the Triumviratus documents, the bullet trainer's documents and examples, and five release pages on the web (listed in section 10).

Source marks: `hash` = commit in that engine's `logs\` file; `[web]` = a page opened for this report; **(inference)** = my conclusion, not a statement in a source.
Elo figures are quoted as given, with their time control. Almost all are self-play against the engine's own previous version.

---

## 1. The short version

1. **A plain small network on the engine's own data was enough everywhere.** Berserk: 768 inputs, 256 hidden per side, one output, 350 million positions from its own
   games: +137.8 ± 5.4 at 40+0.4 over its HCE release (`[web]` Berserk 6 release page). Reckless: 128 hidden, own self-play data: 2929 to 3213 on CCRL 40/15 (README of
   v0.7.0). Texel: +82 at 6+0.06 and +123 at 24+0.24 **before** it had incremental updates or SIMD (`0efb6f0`). Nobody needed another engine's network.
2. **Self-play overstates the first network about fourfold.** Berserk's +138 in self-play was 3294 to 3327 on CCRL 40/15, +33 (README of release 9). Plan with the smaller
   number.
3. **The data filter is worth more than the architecture at the start.** Koivisto's first network gave about +40 with a faulty position filter and +103.9 ± 5.7 with the
   filter fixed, same games, one hour of retraining (`[web]` Koivisto 5.0 release page).
4. **The loop "network N plays the games for network N+1" works and pays for years, in small steps.** Berserk's second network, trained on data from the first: +7.0 ± 3.2
   (`2888494`). Later each refresh of 1 to 3 billion positions gave +1.5 to +6 (Berserk logs 12 and 13). It never stopped, it only got slow.
5. **More nodes per position beat more positions once the first billion existed.** Ethereal at 5,000, then 20,000, then 40,000 nodes per move, 100 million games each:
   +6.0, +19.3, +12.7 at 60+0.6 (`6cbc879`, `043e29a`, `cdd3fe7`). For us the first billion is far away, so this is a later lever.
6. **Wider hidden layers lose at short time control and win at long.** Berserk 1024: −11.2 at 8+0.08, +7.0 at 120+1, reverted after a month (`2015f6e`, `527334e`).
   Ethereal 512: −2.9 short, +5.5 long (`8ccc0a8`). Every size step needs a long-time-control test.
7. **Loss does not tell you which network plays better.** Triumviratus: training and validation loss kept falling through a 60-epoch Elo plateau; the cause was the
   label mix drifting toward pure score (`NETWORKS.md`, "The plateau and the lambda fix"). Reckless: a loss-function change failed at 8+0.08 and passed at 40+0.4
   (changelog, entry of 2025-03-30).
8. **The share of the game result in the label is a cheap and repeated gain.** Berserk fine-tune at 75% result: +11.1 short, +11.3 long (`29a9b6d`); Texel adding 10% game
   positions labelled by result (`7cedb4b`), then more: +13.6 (`70fd7dc`); Reckless raising it in a second stage: +5 to +8 (changelog v6, v8).
9. **The HCE was deleted in the same commit or within weeks in four of five engines.** Only Ethereal ran both for seven months, and removing the HCE path then gained
   +11.1 / +8.5 (`5e25d42`). No engine in this set kept a blend. The one lasting hybrid was a **small** network inside the HCE (pawns and kings), which Berserk and
   Ethereal both shipped first (+12 to +26).
10. **Output scale is re-tuned at once, and again after every change of label scaling.** Ethereal ×1.10, then ×1.20 (`e3976a8`, `2112757`); Koivisto ×1.25
    (`9eb0fed1`); Berserk three scaling commits in three weeks (`2925d20`, `41f5654`, `9c4803a`). Search margins were written for HCE units.
11. **Own trainers were all abandoned.** Berserk: own, then Koivisto's, then Grapheus, then bullet. Reckless and the others converge on bullet. The trainer is not where
    a one-person engine is distinctive; the data and the inputs are. **(inference from the pattern)**
12. **The contradiction to keep in mind:** in the two cases where borrowed data was compared, it helped. Koivisto: about +150 with 100 million Ethereal positions against
    +104 with 50 million own (`[web]`); Berserk mixing in Koivisto data: +5.3 / +6.1 (`a2a8582`). Staying on own data has a price; nobody here measured it cleanly
    (the sets differ in size).

---

## 2. One row per engine

| engine (authors) | strength before | date | first full network | positions | from | label | trainer | hardware / time | gain short TC | gain long TC | speed lost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Berserk** (one) | 3294 CCRL 40/15 (4.5.1, README r9) | 2021-10-17 | 768 → 256 ×2 → 1, ReLU, float file quantised at load (`src\6\src\nn.c`) | 350 M `[web]` | own games of Berserk 5 (HCE) | not stated | own, in C (`berserk-trainer`) | not stated | not given | +137.8 ± 5.4 at 40+0.4 vs 4.5.1 `[web]`; CCRL +33 | not stated |
| **Koivisto** (two) | not in material; 5.0 vs 4.0 +367 ± 31 over 919 games `[web]` | 2021-07-07 | 768 → 512 → 1, one accumulator, not side-relative (`src\v5.0\src_files\eval.h`) | about 50 M from 1.5 M games `[web]` | own self-play | not stated for 5.0; score at depth 10 + result from 6.0 `[web]` | own | "barely one hour" to retrain `[web]` | +103.9 ± 5.7 at 10+0.1 `[web]` | not given | not stated |
| **Ethereal** (one, plus donated test machines) | not in material | 2021-05-29 | HalfKP, 2×256 → 32 → 32 → 1 (`b9b8463`) | not stated for the first; 1.7 B three weeks later (`ed9173d`) | "all data from Ethereal self-play", no external engine (`b9b8463`) | not stated ("details ... left out") | own, in C, on CPU | "similar speeds to V100 setups" | +121.5 ± 5.4 at 10+0.1 vs HCE master | not given for the first | not stated |
| **Reckless** (one at the time) | 2929 CCRL 40/15 (v0.4.0, PSQT-only HCE) | 2023-12-29 to 2024-02-04 | 768 → 128 ×2 → 1, CReLU, i16 (README v0.5.0) | not stated | "original data generated entirely through self-play" | not stated | own (`RecklessTrainer` path in `c9de498`) | not stated | steps of +60, +92, +112, +44 on 236 to 447 games each (log v0.5.0) | CCRL 40/15: 3213 (+284) | not stated |
| **Texel** (one) | not in material | 2023-07-22 | 32 king buckets × 10 × 64 → 256 ×2 → 32 → 32 → 1 (`src\1.09\lib\texellib\nn\nntypes.hpp`) | not stated for 1.09; 871 M for 1.12 (`doc/training.md`) | positions sampled from its own search trees on its own test games | own search score; from 1.10 also the result | own, C++ on LibTorch, GPU | several own machines for labelling (`doc/evalfens.sh`) | +82.2 at 6+0.06 (`0efb6f0`) | +122.6 at 24+0.24; release total +252 (ChangeLog) | 2.1 plies at equal time before SIMD (10.03 vs 12.12) |
| **Weiss** (one) | — | — | **none**: no commit mentions a network in any log up to 2026-08-13 | — | — | — | — | — | — | — | — |
| **Triumviratus** (two) | not in material | release 4.2 | HalfKAv2_hm, 2560 hidden, Stockfish's code and trainer (`HISTORY.md`) | not stated for the first; about 472 B position-visits for the 8.0 network (`NOVELTIES.md` §1) | **public Leela data** (T80), not own games | score + result, lambda | nnue-pytorch | two RTX 4090, later four RTX 5090 (`NETWORKS.md`) | — | ≈ −39 vs the Stockfish network it replaced | — |

Notes on the table.
- Koivisto's release page does not say which of its three candidate networks shipped in 5.0 (own data +104, Drofa-generated about +80, Ethereal data about +150).
- Reckless's HCE was piece-square tables only (`ac794e8`, `3a9cdae`), so its +284 is the gain over almost no evaluation knowledge, at about our rating. With a full
  HCE at a similar rating Berserk got +33 on the same list. Our case is the Berserk one. **(inference)**
- Texel's sampler was committed in January 2021 (`2d83cbf`), the trainer in July 2022, the network in July 2023: two and a half years from first data tool to release.

---

## 3. From the first network to the fifth

### Berserk
Before the full network: a pawn network inside the HCE, +12.3 ± 7.4 short / +15.4 ± 7.6 long (`12fa501`), then pawns and kings, +20.7 ± 9.6 / +8.4 ± 5.4 (`ed677f5`).
Two weeks later the HCE was removed whole (`6bd54ef`, 7,547 lines deleted).

| step | what changed | gain | source |
|---|---|---|---|
| 1 | 768 → 256 ×2 → 1 on 350 M positions of the HCE engine | +137.8 at 40+0.4 vs HCE | `[web]` |
| 2 | same shape, "purely NN data" (games of network 1) | +7.0 ± 3.2 at 8+0.08, +6.2 ± 4.4 at 40+0.4 | `2888494` |
| 3 | inputs relative to the king's side of the board (1,536 inputs) | +16.8 ± 3.3 / +18.8 ± 8.1 | `87eb7a0` |
| 4 | piece-square inputs indexed by king quadrant | +12.0 ± 3.1 / +10.7 ± 5.6 | `7f00f75` |
| 5 | hidden 512; release 7 on 950 M positions of release 6 | +9.4 ± 3.0 / +16.5 ± 3.4; release 7 vs 6: +71.8 ± 4.6 at 40+0.4 | `88ae29a`, `c71145e`, `[web]` |

Later, in order: 530 M more positions +14.3 (`602ecbf`); 8 king buckets +16.7 / +14.8 (`44cba74`); 5 B positions at depth 9 and 5,000 nodes +14.2 / +14.5, 7.5 B +8.0 / +7.7
(`1d0c11d`, `d1948d8`); cached accumulator refresh +7.1 (`bb0961a`); 16 buckets +5 (`c4b1a3a`); a deeper network (2×768 → 8 → 32 → 1) only +2.6 ± 2.1 long (`8a051d6`).
**Wasted:** skip connections (0 Elo in, +7.9 when taken out: `9a0fa3f`, `db0fa3a`); hidden 1024 for a month (`2015f6e`, `527334e`); the move to Koivisto's trainer was
neutral (+1.6 ± 3.4, `6612455`) and that trainer was replaced again (`d81d17d`), then again by bullet (`90e053b`); mirroring gave no Elo but halved the file and cut
training time by a third (`da7044a`), which is not waste.

### Koivisto
1. 768 → 512 → 1, not side-relative, 50 M positions: +104 (`[web]`).
2. Side-relative inputs (two accumulators), "about 30 Elo" (`0c1f29aa`, `[web]` 6.0 page); weight scale 256 instead of 128 (`24d6ded3`).
3. New data: 2^24 games, about 1 B positions, depth 10 with the result, made in about a week: +88.8 ± 3.5 at 10+0.1 (`[web]` 6.0; probably the network of log entry
   `5847145c`, "gains about 100 elo").
4. Smaller weights and more epochs +10 (`3f0d7ee5`); 650 M newer positions +10 (`060ec76d`).
5. New topology on 1.8 B depth-10 positions, Adam, label half score half result (`3cb15a3e`); king-side-relative 512 (`eb35a722`); next architecture +35.7 ± 3.9 at
   30+0.3 (`387f94c5`); 10 B positions (7.5 new, 2.5 old) +30.3 ± 3.1 (`791c0c6f`).
The 6.0 page says the search "was made more aggressive" because the network's judgement was better than the HCE's. What they called a mistake themselves: the first
topology ("very far from optimal", `[web]` 5.0) and the filter fault.

### Ethereal
Before: pawn-king network 224 → 32 → 1 added to the HCE, +25.8 ± 10.4 at 10+0.1 (`513a93c`); the HCE terms re-tuned around it +6.8 / +7.1 (`b552e36`); a rook-endgame
network +5.5 (`3112e84`). Eight months later:

| step | what changed | gain | source |
|---|---|---|---|
| 1 | HalfKP 2×256 → 32 → 32 → 1, own trainer, own data | +121.5 ± 5.4 at 10+0.1 vs HCE | `b9b8463` |
| 2 | 1.7 B positions, 22 passes, changed loss | +35.6 ± 2.3 at 60+0.6 | `ed9173d` |
| 3 | 1.9 B positions **generated by network 2**, scores beyond ±1000 dropped, new sigmoid constant | +57.5 ± 1.8 at 60+0.6 since release 13.00 (includes search work) | `962c75e` |
| 4 | files a–d mirrored onto e–h: half the input weights, faster training | +8.2 ± 2.0 / +4.2 ± 1.6 | `79505d9` |
| 5 | 2×256 → 16 → 16, data filtered to quiet positions, weights clamped for 8-bit | +10.7 ± 1.9 / +6.6 ± 3.7 | `9f221d3` |

Later: learning-rate drop that keeps the optimiser state +8.4 / +10.8 (`a9e09b6`); three data stages joined +11.0 / +6.6 (`317ab11`); the king-distance factoriser
removed because it is unsound with mirroring +6.2 / +8.5 (`800750f`); hidden 384 +9.8 / +19.3 (`4dcd8a9`). **Wasted:** 2×196 instead of 2×256 for one series
(`c86b1b1`, back to 256 in `9f221d3`); poor shuffling that showed as spikes in the loss (`317ab11`).

### Reckless
In-engine steps before the first release, all on a few hundred games: hidden 64 +59.7 ± 27, first uploaded network +91.9 ± 35, hidden 128 +112.4 ± 28.5, new network
+43.9 ± 22.9 (log v0.5.0). Then the numbered networks (`reckless-networks\CHANGELOG.md`; it documents v1 to v11 only, the rest are bare uploads):

| net | change | fixed nodes | 8+0.08 | longer |
|---|---|---|---|---|
| v2 | hidden 256 | +102.7 ± 23.3 | +81.3 ± 20.5 | — |
| v3 | hidden 384 | +38.0 ± 13.1 | +21.1 ± 9.0 | — |
| v4 | 4 output buckets | — | +3.0 ± 2.5 | +6.9 ± 4.6 at 20+0.2 |
| v5 | data regenerated with the latest engine; output buckets **removed** | +13.7 ± 7.3 | — | +13.9 ± 6.7 at 20+0.2 |
| v6 | two training stages, more result weight in the second; weight decay 0.1 → 0.01 | +5.1 ± 3.9 | +8.1 ± 5.1 | — |
| v7 | hidden 512 | +27.1 ± 10.9 | +24.1 ± 9.2 | — |
| v8 | final result weight 0.5 → 0.6 | +4.8 ± 3.8 | +5.3 ± 3.7 | — |
| v9 | horizontal king mirroring, trained from scratch | +15.5 ± 6.8 | +11.2 ± 6.0 | +10.5 ± 5.7 at 40+0.4 |
| v11 | squared error instead of power 2.5 | — | −0.6 ± 2.8 (failed) | +7.1 ± 4.2 at 40+0.4 |

About seventeen months on plain 768 inputs with one hidden layer, growing 128 → 256 → 384 → 512 → 768 (`8e61b0b`), before input buckets (`9d8cff5`, June 2025) and
several layers (`7694b70`). By then it was a three-person project with its own test site (`697e8a2`). **Wasted:** output buckets in v4, removed in v5.

### Texel
1. 1.09: first network, +82 / +123 unoptimised; evaluation cache +24.8 (`4df4b8e`); AVX2 matrix product +118.1 (`de690a4`); incremental update (`68cb74b`). Release +252.
2. 1.10: data generated and scored by 1.09, about 10% of positions taken from the games themselves with the result as label (`7cedb4b`); aligned SIMD +17.5 (`81e951a`).
   Release +173.
3. 1.11: slower learning-rate decay +15.2 / +14.0; new data +32.6; more result data +13.6 (`70fd7dc`); quantisation-aware training (`17a29d0`). Release +63.
4. 1.12: data scored by 1.11 (`2ede95c`); four output heads by piece count (`c5913f2`); hidden 256 → 384 (`b41ba9e`); 871 M positions. Release +85.
Four networks in eighteen months, one architecture, one author.

---

## 4. Data generation in detail

**Openings.** Random moves, then a check that the position is still balanced.
- Reckless v0.6.0 (`src\v0.6.0\src\tools\datagen.rs`): 10 random plies; a depth-10 search must score inside ±400 or the opening is thrown away. In October 2024 it
  moved to an opening book and added draw adjudication (`460b614`).
- Ethereal: 10 random moves, dropped if a depth-10 score exceeds 600 for either side (`6cbc879`). Stages used cut-offs of 600, 200 and 400 (`317ab11`).
- Berserk: 10 random plies, positions written from ply 16, random exit inside ±600 (`5c15b68`); later a 3-move book plus 5 random moves chosen among the best lines in the
  first 24 plies (`ead4972`).

**Search per move.** Fixed nodes or fixed depth, never time.
- Reckless: 5,000 nodes. Berserk: depth 9, then depth 9 mixed with 5,000 nodes, then 20,000, 10,000 and 15,000 minimum nodes (`8728c0c`, `1d0c11d`, `5c15b68`,
  `1725523`, `19317aa`). Koivisto: depth 10 (`3cb15a3e`). Ethereal: 5,000 → 20,000 → 40,000 nodes. Texel: 100,000 nodes in its example script (`doc/evalfens.sh`),
  on positions it sampled from search trees, which is a different and much dearer design.
- Reckless turned **off** move-loop pruning and delta pruning while generating (`14685b1`, `cf42ed7`): the labels come from a more honest search than the one that plays.

**Filters** (which positions are kept).
- Not in check, best move not a capture: Reckless (`datagen.rs`), Ethereal ("not checked and the next move ... is not a capture or promotion", `9f221d3`).
- Scores outside a window dropped: Ethereal ±1000 (`962c75e`).
- Texel: optionally drop positions where evaluation and search differ by more than a threshold (`5f7667f`), and in-check positions (`6141077`).
- bullet's default for game files (`examples\advanced\filter.rs`): from ply 16, at least 4 pieces, no captures, no checks, no castling moves, score within 10,000,
  a random 15% skipped; its advanced example also re-weights positions toward a bell-shaped spread over piece count.
- Duplicates removed: Berserk (`4f3f13b`).

**Adjudication.** Reckless stops a game at ±2000 (`datagen.rs`). Ethereal: resign at 1000 after one move, tablebase adjudication, no draw adjudication, at most 512
moves (`6cbc879`).

**Volume.**
- First networks: 50 M (Koivisto), 350 M (Berserk). Second generation: 950 M to 1.9 B. Mature: 5 to 10 B.
- Koivisto made 2^24 games, about 1 B positions, in about a week on hardware it does not name (`[web]` 6.0). Ethereal played 100 M games per stage (`6cbc879`): not
  one desktop.

**Re-labelling.** Not found in these five. They generate new games instead of re-scoring old positions. Berserk keeps a rolling set: "oldest data swapped out for
2.1 B new" (`5c116e9` and six more like it). Triumviratus uses public sets that others re-labelled with a stronger network (`NETWORKS.md`, data table).

**The self-improvement loop and where it slowed.**
- Berserk: +7 for the first turn, then +14 for 530 M more, then +1.5 to +6 per turn in 2023 (`a4186d2` +0.7 / +1.9; `c279bfb` +1.6 / +1.1). Still positive after two years.
- Ethereal: first turn +57 with search work mixed in; later turns +5 to +10 (`27052ce`; `7addffb` for the Chess960 network).
- Texel: +32.6 for a turn (`70fd7dc`).
- Reckless: +13.7 for regenerating with the newest engine (v5).
- No source reports a turn that lost. That may be because failed networks are not committed.

**Own against borrowed.** Section 1, point 12. Two data points, both in favour of adding foreign data, neither controlled for size. Berserk also shows the opposite
need: only Chess960 data fixed Chess960 play (+93.7 ± 17.6, `4f3f13b`), so a network knows what its data shows it and no more.

**Search-tree sampling (Texel).** Each game position is searched and nodes of that search are written out with probability 2^-16, with their quiescence score and the
root score (`2d83cbf`, `doc/training.md`). The network therefore trains on the positions the search actually asks about, including bad ones no game reaches. Nobody else
in this set does it. It costs a second pass: every sampled position needs its own search for a label.

---

## 5. What happened to the hand-written evaluation

| engine | at the switch | later |
|---|---|---|
| Berserk | deleted in the network commit, with the tuner, pawn table and endgame code (`6bd54ef`); only a material-draw test stayed (`src\6\src\eval.c`) | "Removes all endgame related code. It didn't really do anything anyways" (`c0646c5`, 2023). In 2026 the old HCE was put back under the modern search as a separate release 4.7.0, no Elo measured (`1c91413`, `docs/plans/2026-04-05-hce-backport-design.md`) |
| Koivisto | 4.83 released as the last HCE version, then replaced (`069f1158`, `[web]` 5.0) | threat information the search used had to be computed apart from the evaluation, "somewhat of a slowdown", +4.8 (`1585cde7`) |
| Ethereal | **kept beside the network**: the network was used only when the side to move is not in check and the piece-square material balance is within 400; otherwise the full HCE with its pawn-king network (`src\v13.00\src\evaluate.c`, line 455) | seven months later the HCE path was cut: +11.1 ± 6.7 short, +8.5 ± 5.6 long (`5e25d42`); the committed form keeps a threshold at 2000 as a safety net, which measured +0.2 ± 1.9 against the full cut |
| Reckless | piece-square tables deleted in the network commit (`c9de498`) | — |
| Texel | deleted the day after (`478686a`); hand-written endgame corrections kept, measured −0.3 Elo, "nicer analysis" (`bd51a00`) | corrections removed in 2025 because the network had learned them and one gave a wrong score (`2e9e163`) |

Read plainly: **nobody found a blend that beat the network alone for long.** The HCE lived on in three other roles:
1. As the **teacher**: every first network here was trained on the HCE engine's own search scores.
2. As a **small network inside the HCE** before the full one (Berserk, Ethereal). Ethereal's was trained as a correction on top of the static evaluation ("put through
   a sigmoid after being offset by a static evaluation", `513a93c`) and worked through the pawn hash, so it cost almost nothing per node.
3. As **search inputs** that the network does not give: threats (Koivisto above; Berserk `c6881cd`), material for scaling (Reckless `1050dc9`).

Not found anywhere: a network that takes hand-written evaluation terms as inputs. Triumviratus's passed-pawn inputs (+7.0 over 2,596 games, `NOVELTIES.md` §2) are the
nearest thing, and it found none in nine engines it read.

---

## 6. What happened to the search

**Scale first.** See section 1, point 10. Also phase-dependent scaling: Berserk (`41f5654`), Koivisto middlegame up and endgame down +7.6 (`1730b25c`) and a tuned
pair of factors +9.3 (`6f6eecab`), Ethereal the same +2.4 / +6.4 (`5339acd`), Reckless material scaling in place of phase (`1050dc9`). Berserk also changed the
training sigmoid to make scores larger "and result in more pruning" (`6cc94af`). Ethereal fitted its sigmoid constant to the data's own score-to-result curve
(`a9e09b6`).

**Things that stopped working.**
- Ethereal: history extensions "obsolete" with the network, removed at −0.3 / 0.0 (`ff9a165`); evaluation conditions on ProbCut removed +4.3 / +0.7 (`45851f3`).
- Berserk: castle extension and contempt dropped in the network commit (`6bd54ef`); null-move threat logic "useless, and maybe even a regression now" (`f0a57c8`);
  passed-pawn rule in reductions removed (`21df7b9`).
- Koivisto had shipped lazy evaluation three months earlier (+5.1, `371cfb43`); no lazy evaluation of the network appears in any of the five logs after the switch.
  **(inference: with an incremental first layer there is little left to skip)**

**Things that started to work.**
- More aggressive pruning: Koivisto (`[web]` 6.0); Berserk "reduce more at expected cut nodes" +7.2 / +3.1 and reverse-futility margin changes (`45d7df1`, `1bb2631`,
  `b53396a`).
- No static evaluation when in check: Ethereal +2.7 / +3.3 (`6b905eb`), Reckless (`9af73cf`).
- Using the stored search score to adjust the evaluation: Reckless (`d88d067`), Berserk in quiescence at PV nodes +4.7 (`d356c01`).
- Correction history came years later and is not tied to the switch: Berserk 2024-01, +1.0 / +4.0 (`8c72a1d`), Reckless 2024-10 (`ded4708`). It works on HCE too:
  Berserk's 2026 backport keeps it unchanged (design note, point 8).

**Time per node.**
- Texel is the clean measurement. Full recomputation in scalar code: 2.1 plies behind the HCE at equal time and still +82. Evaluation cache +24.8. AVX2 +118.1.
  Aligned data +17.5. A stack of first-layer states instead of undoing updates +5.2 (`44e9869`).
- Berserk: no copy in accumulator updates +15.7 (`a9027b2`); prefetch +9.4 (`21b0d40`); loops written so the compiler vectorises them, about 6% speed, +7.2 (`f040da7`);
  lazy accumulator updates +11.8 (`d06828b`), after an earlier try had measured about −1.
- Koivisto: no memcpy in evaluation +11.7 (`85060fd8`); refresh table +3.9 and +7.7 in two short runs (`9db067ed`).
- Evaluation in the transposition table: Koivisto +1.4 and +6.1 in two short runs (`0176835b`). Berserk clamps the evaluation to 12 bits to shrink the entry (`c0646c5`).

**(inference)** Speed work on inference was worth as much as the second and third networks together in Texel and Berserk. For a first network, budget the SIMD and
update code as a strength item, not as polish.

---

## 7. The mistakes

**Data.**
- **Faulty filter**, Koivisto: about +40 instead of +104 from the same games (`[web]` 5.0). The network trained and played; nothing crashed. Found only because the
  result looked low.
- **Label applied to the wrong part**, Ethereal's pawn-king network: trained as if its output went to middlegame and endgame, used in the engine for the middlegame
  only (`c8b7199`).
- **Missing kind of position**, Berserk: needed a hand rule for cornered bishops in Chess960 until Chess960 data came (`5d37a63`).
- **Poor shuffling**, Ethereal: spikes in the training loss (`317ab11`).
- **Mate scores in the game-file parser**, Ethereal (`962c75e`).
- **A factoriser that no longer matched the inputs** after mirroring, Ethereal: removing it gained +6.2 / +8.5 (`800750f`).
- Reckless has six commits that repair data generation between March 2024 and April 2025 (`1e3c612`, `d13874c`, `fb7392d`, `8974371`, `7b92cbb`, `4c2a755`) and
  removed generation from the main branch in the end (`bd5daf3`). A generator that lives beside a changing search breaks quietly.

**Inference.**
- **Overflow of 8-bit activations**, Berserk: values above 127 were harmless in the dense product and wrong in the sparse one (`0138967`). Three days later an
  **overflow of 16-bit sums** forced a different quantisation factor (`accf84e`).
- **Stale refresh table** after loading another network file, Berserk (`649d619`).
- **Off-by-one write** when initialising the network, Ethereal, a crash (`3ccdd6d`).
- **Floating-point drift** in incremental updates, Ethereal's first small network: full recomputation was both exact and faster, +5.2 / +8.7 (`7184d49`).
- **Unbounded output**, Ethereal: capped as "a basic safety measure against bizarre values", 0 Elo (`033ca92`); Reckless clamped the static evaluation inside mate
  bounds twice (`85bf2a7`, `994aa6b`).
- **Wrong weight scale**, Koivisto: 256 against 128 in the first week (`24d6ded3`), then a quantisation change in the network worth "about 100" (`5847145c`).
- **Silent scalar fallback**, Berserk: every Linux ARM build ran without SIMD for years because of one macro name (`3262851`). Byte-identical output, half the speed.
- **Threads**, Texel: the quantised-loss routine ran on several threads over shared state and crashed (`1.10` log, "Fix crash when training with more than one
  thread"); Reckless reverted a shared table for false sharing (`3a66835`).
- bullet warns that it will **not save** a quantised file when quantisation overflows, and training goes on (`docs\4-saved-networks.md`). Its default rounding is
  truncation; `.round()` must be asked for.

**Better by loss, worse or no better by games.**
- Triumviratus's lambda plateau (section 1, point 7): the loss printed during training is computed at the current label mix, so it cannot be compared across a
  schedule. Against results alone the network had stopped improving at epoch 200; the Elo plateau began there. Fixed by holding the mix at 0.75.
- Triumviratus also registered a forecast before a match (−32) and got −70 ± 14 (`NETWORKS.md`): early points of a training curve do not extrapolate.
- Reckless v11: fails short, passes long.
- Berserk 1024 and Ethereal 512: better network, slower engine, sign depends on time control.
- Ethereal: 2×196 replaced 2×256 for a series and was reversed.
- Berserk's neutral trainer change, +1.6 ± 3.4: a new trainer with "the same" settings is a new experiment.

**Process.**
- Three trainers in Berserk, two in the others on the way to bullet.
- Koivisto's own judgement of its first shape: "very far from optimal". It was not side-relative; fixing that was worth about 30 (`[web]` 6.0). bullet's document
  says the same in general: side-to-move-relative inputs from the first day (`docs\1-basics.md`).
- bullet's list of beginner traps, which matches what the logs show: copying Stockfish's architecture, a huge input set before the data exists ("you won't have
  enough data for things like HalfKA/HalfKP at first (or perhaps ever)"), more than one hidden layer before the first is at least 1024 wide.

---

## 8. Triumviratus and independence

What it is: Stockfish's evaluation code and architecture (GPL), Stockfish's trainer, public Leela and Stockfish data, **own weights from random initialisation**,
later own input blocks (`NETWORKS.md`, opening section). Its independence is of the weights, not of the data or the code. That is a narrower claim than this project's
("taught by our own HCE and our own games").

What it did differently, and the bill:
- First own network: **≈ −39 Elo** against the Stockfish network it replaced, "the accepted cost of going own-lineage" (`HISTORY.md`, 4.2). The next release, on a
  newer architecture, measured ≈ +50 over 4.2.
- **Grafting.** A new input block is added with zero weights to a finished network and trained alone with the base frozen: passed pawns, about 4 epochs, +7.0 over
  2,596 games at 15+0.15 (`NOVELTIES.md` §2); pawn pairs as a fine-tune +18 (`NETWORKS.md` table). A cheap way to test an input idea without a full training run.
- **Experts by material** on the first layer: +10.3 ± 4.3 over 8,332 games at fixed nodes, and 7.5% slower (`NOVELTIES.md` §1, `NETWORKS.md`).
- **Search corrections split by the same material bands** as the network: +3.2 ± 3.8, inside its error (`NOVELTIES.md` §3).
- A public register of its own ideas in three states (in use, tested and off, written and untested), with the failed ones kept (`NOVELTIES.md`, blocks A to C).
- Hardware far from ours: runs of 374 to 550 epochs of one billion positions on two to four top graphics cards. Its limit was the data loader, not the cards
  (`NETWORKS.md`: one thread per card built features at about 350,000 positions a second).

The others that insist on independence do it more strictly and more cheaply:
- **Ethereal**: own trainer, own data, "No external engines or code are used aside from Cutechess" (`b9b8463`). Cost: the trainer took months and stayed private.
- **Reckless**: "trained on original data generated entirely through self-play"; the first in-engine file was a random network (`c9de498`). Whether the first games
  were played by that random network or by the HCE engine is not stated.
- **Texel**: own test games, own search for labels, own trainer on a library.
- **Berserk**: own data except one mix with Koivisto's (+5 to +6), and the rule that the network file works with no other engine (`[web]` 6).

---

## 9. For us: a plausible first three networks (inference throughout)

Everything here is inference from the sections above. The engine facts are from the brief: about 2900 CCRL now, the HCE to about 3300 first, one 8-core desktop,
an 8 GB card.

**Throughput to plan with.** Positions per day ≈ cores × nodes per second ÷ nodes per move × share kept. At 5,000 nodes per move the others kept roughly every
quiet position after ply 16. Measure this once with a 10-minute run before fixing any target below; the targets assume tens of millions per day are within reach.

**Before network 1: the pipeline on a throwaway network.** A (768 → 64) ×2 → 1 trained on 10 to 20 million positions. It need not be strong. It exists to pass
four checks that every engine above failed at least once:
1. The engine's network score equals the trainer's score on 10,000 positions (within quantisation).
2. Incremental update equals full recomputation after every move of 1,000 games.
3. The largest activation and the largest sum seen over those games sit inside their integer types, with the margin printed.
4. The generator's output, read back, reproduces score, result and side to move for 1,000 positions checked by hand-written code that shares nothing with the writer.
Stop here until all four hold.

**Network 1.** (768 → 256) ×2 → 1, side-relative, squared clipped activation, 16-bit, as in bullet's `examples\simple.rs`.
- Data: 100 to 300 million positions from the HCE engine's own games. Random openings checked by a short search, fixed nodes per move, quiet positions only, from
  ply 16. Label: search score mixed with the result.
- Measure: games against the HCE at short **and** long time control, and against the two outside judges; output scale swept first (three values), since the
  margins were tuned for HCE units.
- Expect: clearly positive in self-play, a small step on the outside (Berserk's +138 was +33).
- Stopping point: if it does not beat the HCE in self-play at long time control after the scale sweep, look at the filter and the label (Koivisto) before making more
  data. If it beats the HCE in self-play and loses to the outside judges, that is the known fourfold gap, not a fault.

**Network 2.** Same shape or 384 wide, horizontally mirrored.
- Data: new games played by network 1, 300 to 600 million, added to the first set.
- Measure: against network 1 at both time controls. Then the share of the result in the label as its own test (three values), since it paid everywhere.
- Expect: +7 to +30 from the data turn, more from mirroring (Reckless +11 to +15, Ethereal +4 to +8).
- Stopping point: if a data turn gives nothing twice, raise nodes per move instead of position count.

**Network 3.** Width 512, or a few king buckets, one change at a time.
- Data: toward 1 billion with the oldest part swapped out.
- Measure: long time control decides (width costs speed). Then re-tune search margins on this network, not before: Koivisto and Berserk both found pruning could be
  made more aggressive only once the evaluation was trusted.
- Stopping point: several layers, large input sets and threat inputs wait until the first layer is about 1024 wide and the data is in the billions (bullet's advice;
  Reckless took about seventeen months to get there).

**Where the project could be distinctive at low cost**, each with its source:
- Search-tree sampling for positions (Texel): the data then reflects our own search, which no public set can.
- A small pawn-and-king network trained as a correction on the HCE (Ethereal, Berserk): shippable **while the HCE is still the evaluation**, and a full test of
  trainer, quantisation and inference code years before the switch.
- Own input blocks grafted onto a finished network (Triumviratus): the place where hand-written evaluation knowledge can re-enter.
- Keeping the HCE as a second release line under the same search (Berserk 4.7.0).

**What the evidence says against the plan's premise.** No engine here trained its first network on a 3300-rated HCE. The strongest HCE teacher in the set is Berserk
4.5.1 at 3294, and its first network was worth +33 on the rating list. The stronger the HCE, the smaller the first step; the loop after it is what pays.

---

## 10. Not settled, not read

**Not settled.**
- The label mix of every first network (score against result) is unstated for Berserk, Koivisto 5.0, Ethereal and Reckless.
- Hardware and wall-clock time for the first networks: only Koivisto's "one hour" for 50 million positions and "about a week" for one billion, with no machine named.
- Nodes per second before and after the switch: no log gives it. Texel's search depth at equal time is the only speed evidence.
- Which network Koivisto 5.0 shipped. Whether Reckless's first games came from a random network or the HCE engine.
- Own data against borrowed data at equal size: not measured by anyone here.
- Whether any data turn lost: the logs hold only what was committed.
- Strength before the switch for Koivisto, Ethereal and Texel on a rating list.

**Differences from the brief.**
- `reckless-networks\CHANGELOG.md` holds entries for networks v1 to v11 (the last two both headed "v10"), not 43. Networks v12 to v46 are bare uploads; what is
  known about them comes from the engine's own commit messages, which mostly give Elo without saying what changed.
- Triumviratus is not trained on its own games. Its weights start from random values; its data is public Leela and Stockfish data.

**Not read.**
- Source diffs between releases beyond the files cited (no line-by-line reading of search changes around each switch).
- Berserk's, Koivisto's and Ethereal's trainers (separate repositories, not on disk). Koivisto's later trainer is not named in its engine log.
- Triumviratus `DEVELOPMENT_6.0` to `9.0` and `EXPERT_BLEND_8.0`; `NETWORKS.md` was read in part (tables, the plateau section, hardware).
- Reckless logs v0.1.0 to v0.3.0 and the search content of v0.8.0 onward; Texel logs before 1.08; Weiss beyond a word search of all its logs.
- bullet's `crates\` and `examples\advanced\main.rs`.
- Authors' forum accounts: one Texel thread was opened and held nothing on data or training.

**Web pages opened.**
- https://github.com/jhonnold/berserk/releases/tag/6 and `/tag/7`
- https://github.com/Luecx/Koivisto/releases/tag/v5.0, `/tag/v6.0`, `/tag/v7.0`
- https://talkchess.com/viewtopic.php?p=950796 (Texel 1.09 announcement)
