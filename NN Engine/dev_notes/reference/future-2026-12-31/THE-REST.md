# The rest: tablebases, pondering, several lines, Chess960, memory, builds, testing, robustness (2026-12-31)

Question: what the strong engines have that is neither search heuristics, nor evaluation terms, nor the network, nor threads; what it was worth; when it paid; and
what an engine near 2900 that will one day be released should have, in what order.

Sources: `E:\chess_data\engines\histories\<engine>\logs\<release>.txt` (commit hash given, release file in brackets where useful), the release source trees, and the
Stockfish wiki page "Useful data" (https://official-stockfish.github.io/docs/stockfish-wiki/Useful-data.html, opened 2026-12-31; called **[SF-wiki]** below).
"(inference)" marks my own reading. Gains are quoted as written in the commit.

## Short version

- **Nothing in this report is worth much Elo; almost all of it is worth lost games avoided.** The largest single number is a time bug: Ethereal planned
  without subtracting the move overhead and gained **+68 +/- 19 at sudden death** by fixing it (`2b02a83`). We already plan with the overhead subtracted.
- **Tablebases gave a hand-written evaluation about +15 with 6-piece tables and about +2 with 5-piece tables** (Stockfish 6 to 11, tables in memory, no
  adjudication); with networks the gain fell to zero by 2025. One-person engines measured +3 to +9. The cost is a foreign library of about 3000 lines and a
  bug list in score handling that every engine went through, twice in public tournaments. Use tables for labels and adjudication now; probe later.
- **Pondering and MultiPV are user features, not strength.** Rating lists play with pondering off (CCRL conditions page); MultiPV 2 costs 97 Elo. Both have
  long bug histories that are about protocol state, not chess.
- **A rating list needs little:** `Hash`, `Threads`, a working repeating time control, an own book that can be (and by default is) off, one file that runs,
  a Windows binary. All five released option lists have `Hash`, `Threads`, `SyzygyPath`; four have `MultiPV`, `UCI_Chess960` and a move-overhead option.
- **Our gaps are on the release side, not the time side:** Linux-only front end, no `Threads` / `MultiPV`, `OwnBook` on by default, caches cleared when the
  side to move changes, and a memory-growth note from October that must be rechecked.
- **Cheap speed that every engine took:** hash prefetch (+2 to +10 Elo at introduction, more when issued earlier), large pages on Linux (+4 to +9 at
  128 MB hash), a profile-guided build (+10 +/- 5 in Reckless, the only measurement). All result-identical.
- **Move overhead defaults were changed after field losses in every engine** (Stockfish 2017 and 2020, Ethereal three times, Berserk four values in three
  months). Expect to do the same after the first outside games; test at a very short time control for forfeits before release.
- **Testing bounds tighten with strength:** [0, 5] at one short time control for a young engine, [0, 2] to [0, 3] at two time controls near the top.
  Stockfish tightened in 2020 after five individually passed patches summed to a loss; the control is a periodic match of the whole engine against fixed
  older versions.
- **Contempt was removed or zeroed as a default in Stockfish, Ethereal and Berserk**, yet it is real against weaker opponents (+33 Elo against a much weaker
  engine in Stockfish's 2017 test). Self-play is the wrong judge for that family. The survivor is a tiny randomised draw score (+1 to +5 in two engines).
- **Chess960 costs nothing in normal chess when done carefully, and its measured benefit is data diversity** (Weiss +3.9 / +5.1 in normal chess from adding
  such positions to tuning). Decide it with the network, not with the release.
- **Score normalisation (100 = 50% win chance) exists because network scores drift**; it is not needed before our network and is cheap once
  data-generation games exist.
- **Free today:** set `OwnBook` default to false, write a protocol test script (stop / quit / end of input / options during search / no legal moves),
  add a sanitizer build at ships, and fix the rule "same `bench` count on every build target" before a second target exists.

---

## 1. Endgame tablebases

### 1.1 When each engine added them, and in what form

| engine | first support | library | root | in search | measured at introduction |
|---|---|---|---|---|---|
| Texel | 2014-06/07, branch `tb`, 60 commits in six weeks (`177e489` .. `537ac36`, [1.05]) | Gaviota (distance to mate) **and** Syzygy (win/draw/loss + distance to zeroing) | yes | yes | none given; the merge note says the tree is identical to 1.04 without tables (`cfa6087`) and the later clean-up recovered +2.0 Elo of lost speed (`af708c1`) |
| Stockfish | 2014-11-26 `7caa6cd3` [sf_6], 2837 lines, written by the author of the format | own | filter, later rank | yes | none in the commit ("No functional change if Tablebases are not used") |
| Ethereal | 2018-04-29 `855c9c4` [V9.65], 4845 lines | Fathom, then Pyrrhic from 2020-08 (`ad44e1a`) | yes | yes | 4083-3751-11870 = 50.8% over 19704 games at 20+0.2 with tables on a hard disk, probe depth 8 |
| Weiss | 2019-08-20 `c686411` [v0.6] | Fathom, then Pyrrhic (`477f4d2`) | from 2020-04 (`711f806`) | yes | none |
| Koivisto | 2020-08-14 `ab60a590` [v1.0] | Fathom | yes | yes | none |
| Berserk | 2021-05-01 `6d07f47` [4.1.0], 3029 lines | Pyrrhic | from 2023-03 (`8e370a7`) | yes | +8.5 +/- 6.8 over 4393 games (SPRT passed) |
| Reckless | 2025-05-12 `e4d7d8a` [v0.8.0] | Fathom through C bindings | from 2025-10 (`97758af`) | yes | +2.81 +/- 2.19, 8+0.08, bounds [0, 4], 24378 games |

Nobody but Stockfish and Texel wrote a prober. Every one-person engine took a ready library (Fathom or Pyrrhic, both derived from the original prober) and wrote
only the glue: converting the position, the score mapping, and the root filter. The glue is where all their bugs were (1.4).

### 1.2 What it was worth, and at which strength

- **[SF-wiki], 6-piece tables against none, 10+0.1, tables in memory, no adjudication:** SF6 +14.5 +/- 1.4, SF7 +15.6, SF8 +15.8, SF9 +16.5, SF10 +16.2, SF11 +15.8,
  SF12 +7.2, SF13 +11.1, SF14 +7.3, SF15 +2.7 +/- 1.4. A later line on the same page: SF17.1 with 6-piece tables on a solid-state disk, 10+0.1, 50000 games:
  **-1.26 +/- 1.46**. So: about +15 for a hand-written evaluation at every strength from SF6 to SF11 (roughly 3250 to 3500 on rating lists), halving with the
  first network and reaching zero by 2025.
- **By piece count [SF-wiki], SF10 development version, 10+0.1, tables in memory:** 6-piece +13 +/- 2, 5-piece +2 +/- 2, 4-piece -7 +/- 2 (same as none). At 60+0.6,
  6-piece against none: +10.55 +/- 2.25. **Almost all of the gain is in the 6-piece set (151 GB, `9afa03b8`); the 5-piece set (about 1 GB) is worth about 2.**
- One-person engines measured +3 to +9 at introduction (table above), on smaller sets and slower disks.
- Contradiction worth keeping: Ethereal's first measurement on a hard disk was +5 Elo-equivalent with the author expecting "much larger with the proper hardware";
  Weiss (`f2c1e1f`, 2021-05) had to check the clock twice as often and add overhead because test workers kept the tables on hard disks and lost on time.
  Tablebases on a slow disk are a time-loss risk first and a gain second.
- The gain is conditional on how the opponent and the match are set up. Match runners adjudicate with tablebases (Ethereal's data games: "adjudicated via 1000cp,
  TB", `317ab11`), and rating lists that adjudicate at 5 or 6 pieces remove most of what an engine's own probing could win. (inference from the two facts.)

### 1.3 The form that survived

- **Stockfish options** (sf_18 `engine.cpp`): `SyzygyPath`, `SyzygyProbeDepth` (default 1), `Syzygy50MoveRule` (true), `SyzygyProbeLimit` (7). Ethereal: `SyzygyPath`,
  `SyzygyProbeDepth` (0). Weiss, Berserk, Koivisto: `SyzygyPath` only.
- **In search:** probe win/draw/loss only, only when the halfmove clock is zero (a capture or pawn move just happened) and no castling right remains
  (`8c3a5bbc`, 2016, after two bug reports). A result that allows a cutoff is taken; otherwise the search **continues** and the final value is clamped to the table's
  bound, so that mates behind a table win are still found (`fd4d800c`, 2018; Ethereal added the same clamp only in 2022, `b1b7f21`; Reckless `e7a50d2`).
- **At the root:** distance-to-zeroing probes. Stockfish moved from *filtering* root moves to *ranking* them in 2018 (`108f0da4`), which fixed MultiPV and
  `searchmoves` with tables; winning moves share one rank so the search picks among them, except after a first repetition, when they are ranked strictly by distance.
- **Scores:** a table win is a separate score band below mate scores. Weiss left a gap between the two bands so that a stored mate score with a ply adjustment could
  not be read as a table win (`d2faeff`).
- **Texel's extras:** a swindle mode for table draws (`a30ce54`: prefer the drawn move that gives the opponent the most chances to go wrong); playing for the longest
  resistance in "cursed" wins that the 50-move rule turns into draws (`b961aed`, `635b9db`); on-demand generation of 4-piece pawnless tables in memory at start-up, so
  the basic mates need no files (`d2f851f`, 2015, 1960 lines); a tool that checks the three table families against each other (`8528daa`).

### 1.4 The bugs (the real cost)

Every engine has a list, and the list is longer than the feature:
- Score storage: table scores written to the hash with the wrong ply adjustment (Ethereal `4bd6ff4`, Berserk `a3a296c`, Koivisto `dc8b1afd`); table wins returned from
  a null-move search where the move count is wrong (Weiss `59ce301`; Stockfish as late as 2023: `fa143922`, `a4fedd81`, and from ProbCut `3f5adc03`).
- Using the table result even when it was worse than the search's score (Weiss `3e1138a`).
- Pruning that avoids "being mated" also has to avoid table losses (Ethereal `4f4e02b`: +0.67 +/- 1.90, not a gain; Stockfish `22a502ac`).
- En passant and castling: Stockfish `46b5a5f0` (2015) and the same bug copied into Texel (`f36e5be`); the Gaviota tables had their own en passant bug (`59bc08b`).
- Repetitions: Reckless passed "no repetition yet" to the root probe as a constant and could score a drawn position as won (`7d6ac67`, 2026-05; three follow-up fixes
  in two weeks). Stockfish's version of the same class: `f7bae2de` (2018).
- Threads: Weiss crashed with tables and several threads until thread safety was switched on in the library, and "there are still crashes, although rarer" (`0730db6`);
  joined threads joined twice after a root table move (`722bd1b`).
- Crashes on special inputs: Berserk in singular search with a table hit (`9dff5bf`), Stockfish with strength limiting and tables at the root (`9700f6f2`, 2026-07),
  partial sets of files (`c5828c4e`), a missing distance file (`5ba43735`), corrupted files (`5fd94536`, 2026-08).
- Tournament incidents: Ethereal disabled its root filter after "a bug that occurred at TCEC" and re-enabled it a release later (`03d5b0b`); it removed an extension
  that "may or may not have caused a blundered TB win during a TCEC event" (`ff9a165`). Both are table-related losses in public play that self-play testing had not shown.
- Disk behaviour: Stockfish tells the operating system that table files are read at random (`de7182f4` Unix, `ae5d2c38` Windows, 2018); Ethereal copied this in 2022
  after TCEC moved to 7-piece tables (`15b5d72`) and wrote that this was "the only noticeable difference" between Stockfish's prober and the common library.

### 1.5 Tablebases for data and for testing

- **Testing in the framework:** Weiss removed its hand-written drawn-material code (46 lines) the day its test framework got tables: "all tournaments use it too, so
  specialized code for endgames is now redundant" (`a3569a9`, 2021-05). Reckless found the reverse dependency: an opening book with fortress positions gave -5 without
  and +7 with tables "because of fake TB scores" (`e4d7d8a`). **Whether the test setup adjudicates with tables changes which endgame code is worth having.**
- **Data:** Texel re-fitted its evaluation on games that used tables (+8.0 Elo, 99.9%, 37100 games at 1+0.08, `7f5b71a`). Ethereal adjudicated its network-data games
  by tables (`317ab11`, `9f221d3`). Stockfish's network data is rescored with tables (see `NNUE-STOCKFISH.md`; not re-read here).
- **Continuous checks:** Stockfish runs its sanitizer jobs over the table code with a 4-piece set downloaded by the script (`c959871a`, 2018), added table positions to
  `bench` (`a87da2c4`), made `bench` with tables deterministic (`a0afe32d`) and added table checks to its mate-finding test job (`1fb4dc2e`, `d46c0b6f`).

**For us (inference):** we label evaluation positions with tablebase results already (`diagnostics/ks_sets/tablebase_labels_draw.json` is in the working tree), which is
the use with no engine risk. In-engine probing with a hand-written evaluation is worth about +2 with the 5-piece set and about +13 with the 6-piece set, **only where
the tables are installed and the match does not adjudicate**; it costs a library of about 3000 lines and a known bug class in score handling.

---

## 2. Thinking on the opponent's time, and move overhead

### 2.1 Pondering

| engine | added | note |
|---|---|---|
| Stockfish | inherited (2008) | bugs fixed in 2009, 2010, 2011 (two hangs: `44c78fdb`, `ffa75215`), 2014 (`7ad59d9a`, `4509eb13`), 2015, 2016, 2017 (a data race, fixed, reverted and re-applied: `5410424e`, `44236f4e`, `66c5eaeb`), 2019, 2026 |
| Texel | before 1.02 | time allocation with pondering re-done twice in 2017 (`d47292c`, `c32c79c`); default switched to **off** in 2017 (`08e1829`) |
| Ethereal | 2018-08 `5100957` [V11.00], three years after the first release | measured: 311-71-618 = 62.0% over 1000 games at 5+0.05 against itself without pondering; 60.8% at 20+0.2 (293 games) |
| Berserk | 2021-07 `fef1ce0`, then "Actually enable Ponder" (`6b23d0e`) and "Fix Ponder." (`5092243`) within five days; `dfc8087` (2022) stops the search ending while pondering |
| Weiss, Koivisto, Reckless | no `Ponder` option in the option lists read (weiss v2.0 `uci.c`, koivisto v9.0 `uci.cpp`; Reckless: no commit subject mentions it) |

- **Worth:** Ethereal's 62% (about +85 Elo) is the only measurement in the logs, and it is against a non-pondering copy on the same machine: it is the value of the
  extra time, not a rating gain. CCRL 40/15 plays with "Pondering: OFF" (conditions page, section 9.2), so it adds nothing there.
- **The bugs are all about the protocol state machine, not about chess:**
  - the default: Stockfish had `Ponder` true by default and the match runner never switched it off, so time management assumed pondering in every test game
    (`69240a98`, 2015: fixing it together with a simplification gave +3.51 +/- 3.0 at 10+0.1);
  - a `ponderhit` that arrives while the `go` line is still being parsed is lost (Ethereal `cc0fa3e`, 2021; it added a lock, and removed it again in 2023, `bb87549`);
  - a graphical interface that sends the next position before the engine has answered `stop` (`44c78fdb`);
  - `go ponder` or `go infinite` on a position with no legal moves must wait for `stop` and not answer at once; Stockfish re-broke this and fixed it again in
    2026-12 (`8ba621c8`: "early bestmove in 600/600 searches on master");
  - the ponder move printed after `bestmove` must be legal and must match the printed line (`4509eb13` out-of-bounds read; `82d02a31`; `b9f3273a`, 2026).
- Stockfish's test framework cannot test pondering ("fishtest doesn't support ponder", `58d3ee61`); those patches were verified by local matches.

### 2.2 Move overhead and time losses

- The option exists in every engine read; defaults today: Stockfish 10 ms (`Move Overhead`, sf_18 `engine.cpp`), Ethereal 300 ms, Berserk 50 ms, Reckless 100 ms
  (`3c4cd97`), Koivisto 0 with a choice of per-move or per-game.
- **History of the number:** Stockfish raised it in 2017 after "time losses experienced by users after new time management code" (`21926ce2`, verified as no regression
  at 4s+0.1), and in 2020 stopped capping it by the increment because slow networks with small increments need a large overhead (`83c9e591`). Ethereal: 250 -> 100 in
  2020, then up again in 2021 (`ff9a165`). Berserk went from 300 ms per game to 6 ms per move (`ad67ba7`), to 10 (`bb1edb0`), to 50 "to avoid timeouts on OpenBench STC
  tests" (`bf3ba80`). **No engine found the right value once; all of them moved it after losses in the field.**
- **The one large number in this section:** Ethereal counted the overhead only when deciding to stop, not when planning; in sudden death the remaining time fell under
  the overhead and it moved instantly. Planning with the overhead subtracted: **+68.43 +/- 18.54 at 10+0.0** (`2b02a83`, 2020). Reckless had the same class in 2025:
  overhead and time bounds could exceed the time left (`1606e17`).
- Other time-loss causes in the logs: checking the clock too rarely when one node can be slow (table probes on a hard disk: Weiss `f2c1e1f`; Stockfish forces a check
  after a probe, `4b88bea4`, `4b71d8e2`); `go movetime` treated as a normal clock (Texel `4fe93ee`, Berserk `8084dff`, Koivisto `7bcf4061`; Stockfish still fixing
  "check movetime after every iteration" in 2026-12, `7974e961`); Koivisto "try to fix time losses" (`946d1cc9`) by adding one to `movestogo` (`12228fe5`).

---

## 3. Several best lines, analysis, `searchmoves`, win/draw/loss output, score scale

- **MultiPV dates:** Stockfish inherited it; Texel 2013-12 (`8b1b173`); Ethereal 2019-11 (`27eb02c`, four years in; tested only for no slowdown: +0.17 +/- 2.72);
  Berserk 2021-07 (`da2896c`); Weiss 2021-07 (`b6e6c80`); Koivisto added it in 2022-06 and **reverted it** three months later (`05be27fe`); Reckless 2025-11
  (`cb43ab0`), and the patch silently disabled its thread voting until 2026-01 (`ab53147`).
- **Worth in play: negative.** [SF-wiki], SF15.1 at 60+0.6: MultiPV 2 costs -97.2 +/- 2.1, 3 costs -156.7, 5 costs -234.5. At fixed depth 18 it gains (+45.7 for 2),
  which is why fixed-depth data generation sometimes uses it. It is a feature for users and for analysis, and it is a requirement for strength limiting in Stockfish's
  form (section 8), not a strength feature.
- **Its bugs:** wrong draw scores for the second line (Texel `ad0b661`), analysis stopping early (`fe16921`), hash writes in the MultiPV case (Stockfish `2e1369d0`),
  time management (`371b522e`, and again `afc3e378` in 2026-11), bound flags (`f5a31b7e`, `b01fdb59`, `3e3e976f`), interplay with tables (`86ac5040`, `e57fba7f`,
  `4c3a14e8`, `666af41f`). Stockfish added protocol tests for MultiPV, positions without legal moves and `stop` only in 2026-12 (`64e2b0ce`).
- **`searchmoves`:** Stockfish 2011 (`adcfffce`), Ethereal 2020 (`838e773`), Berserk 2021 (`fba5d2f`), Weiss 2021 (`707ea8b`), Reckless 2026-10 (`ffe556d`). Small once
  the root has a move list; it interacts with the book (`1ae6ae9b`) and tables.
- **Analysis mode:** Stockfish removed special evaluation behaviour in analysis in 2013 (`c2902112`). What remains everywhere is small: Ethereal's `AnalysisMode` only
  decides whether to keep searching at a table root (`a201220`); Texel does not age the hash between analysis searches (`74e2435`) and does not stop early (`af8dc86`).
- **Win/draw/loss output and the score scale:**
  - Stockfish added `UCI_ShowWDL` in 2020 and had to default it to **false** because graphical interfaces that did not know the field crashed on it (`fb83da08`).
  - 2022-10 `ad2aa8c0`: printed scores are rescaled so that **100 centipawns = 50% win probability** in self-play at the framework's long time control. The reason given
    is drift: the internal value at 50% went 237 (2020) -> 240 -> 279 -> 348 (2022-07). In 2024 the model's variable changed from move number to material (`9b92ada9`,
    fitted on 340M positions from 5.6M games).
  - Berserk copied the convention in 2023 (`9a5a3f6`, default `UCI_ShowWDL` true), Reckless in 2025 (`7ab56bc`); both refresh the model at releases. Ethereal
    normalised in 2023 (`73e12e2`).
  - What it needs: a few million own games at one time control and a public fitting script (the `WDL_model` repository named in `9b92ada9`). No engine change beyond
    one scaling function at output.
- **For us (inference):** a hand-written evaluation anchored on a pawn does not drift the way a network's does, so normalisation is not needed before the network.
  It becomes needed at the first network release, and it is cheap then because the data-generation games are exactly the input the fit wants.

---

## 4. Chess960 and other variants

- **Dates:** Stockfish inherited it (2008). Ethereal 2019-06 (`ed4fe7a`, V11.50). Berserk 2021-09 (`bb77446`). Weiss 2021-08 (`9651b79`, 115 lines). Reckless 2025-07
  (`a47e381`). Koivisto and Texel: no commit subject found. Two-sided random starts (different set-ups for the two sides, "DFRC") appear only in Reckless
  (`a573265`, `56ce430`).
- **What had to change:**
  - Castling is stored as "king takes own rook" with the rook's start square, since king and rook can start anywhere (Ethereal `e88c9c5`; Stockfish's
    simplifications of 2011-12: `c2a4856f`, `6a48325c`). Everything that looks at a move's target square (history tables, move printing, legality of a hash move,
    the "is this a capture" test) then sees a king landing on its own rook.
  - The position reader has to accept two notations for castling rights (letters of rook files, and the classical letters): Stockfish `ffb63899`, `f1359845`;
    Berserk `7bd9408`; Reckless `db67fb9` (still being fixed 2026-12-28).
  - Castling legality: the squares between, attacks on the king's path, and a rook that shields the king from a check on the back rank.
- **Cost in normal chess:** none measurable when done carefully: Ethereal +0.09 +/- 2.66 on the "no slowdown" test (`ed4fe7a`), Berserk -0.1 +/- 3.2 over 20000
  games, Reckless +0.05 +/- 1.21 over 73934 games. But Ethereal's switch of the move encoding measured **-3.06 +/- 2.86** and was merged anyway as "absurd"
  (`e88c9c5`); the encoding touches the history tables, so it is a real functional change.
- **What broke:** Stockfish: an "embarrassing" bug in 2009 (`32dfaa56`), a threads bug in 2010 (`290caf99`), three fix attempts in one day in 2011 (`22ede444`,
  `2bb55502`, `f200f3cc`), printing of lines (`7f519a24`), a crash in 2012 (`22a5f91a`). Berserk: illegal castling moves (`50cd07e`, 137 lines, 2023), black
  queen-side castling (`2aea760`), castling where the king does not move (`e66299a`). All found by users or by move-count tests, none by game results.
- **Benefit for data and tests: yes, measured.**
  - Ethereal tuned its hand-written evaluation on a book made from random-start games: "MASSIVE elo gains on FRC" (+27.61 +/- 9.55 there) and neutral in normal
    chess (-1.35 +/- 2.84 short, +1.38 +/- 2.09 long), `524cc26`; piece-square tables on both data sets: +14.81 in random-start chess, +1.33 +/- 2.44 in normal
    chess (`d5b229e`). Its network got about 9.6 million random-start positions "to increase diversity" (`c8b7199`).
  - Weiss added positions from random-start games to its tuning set: **+3.87 +/- 2.99 at 10+0.1 and +5.06 +/- 3.52 at 60+0.6 in normal chess** (`f59c14d`).
  - Stockfish needed a hand-written correction for a cornered bishop on top of the network because the network had seen no such games (about 40 Elo in
    random-start chess, `ace9632c`, 2021), and removed it once the network's data included them (`c2aaaa65`, 2022). Berserk the same (`5d37a63`).
  - Move-count test suites for random starts caught generator bugs (Ethereal `504be27`, Reckless `22d7558`).
- **Other variants:** none of the seven engines carries any (no commit subjects for crazyhouse, atomic, and so on). Unclear whether any tried and dropped it.

**For us (inference):** playing random-start chess is not needed for a rating list and costs a move-encoding change in the make/unmake file. The benefit seen in
two engines is **diversity of evaluation data**, which matters for a network taught by our own games; that needs the engine to *play* such games, so the decision
belongs to the network stage, not to the release.

---

## 5. Memory: prefetch, large pages, hash sizing and clearing

### 5.1 Prefetch of the hash entry

| engine | commit | gain as given |
|---|---|---|
| Stockfish | 2009 `cd4604b0` (first), 2014 `82d065b0` "speculative prefetch" (compute the next key before making the move) | 2014: +3.19 +/- 2.1 at short time control with 3 threads; passed [0, 6] and [-1.5, 4.5] |
| Texel | 2013 `6e39859` "unclear how much it helps"; 2014 `1cd3b6c` earlier request | **+6.0 Elo (99.9%), 32000 games at 1+0.08** |
| Ethereal | 2020-02 `57e33d5` | +6.27 +/- 4.41 (8+0.08, 1 thread, 8 MB); +4.24 +/- 3.26 (8 threads, 64 MB) |
| Weiss | 2020-02 `15430ec` | +10.54 +/- 7.17 (8+0.08, 32 MB); +7.36 +/- 5.79 (10+0.1) |
| Reckless | 2025-02 `a7a038b`; 2026-03 `fa8f25a` into all cache levels | +2.26 +/- 1.74; then +1.09 +/- 0.82 over 173144 games |
| Stockfish, late | 2026-06 `6f97594e`: prefetch as soon as the move is known, one make-move earlier | speed +0.69% [0.47, 0.91] on 48 paired runs; passed <0, 2> over 473504 games |

Pattern: the first prefetch is worth 2 to 10 Elo in every engine; **earlier** is better than later (three engines gained a second time by moving it earlier);
after that the gains are under 1%. It needs the key of the position after the move before the move is made, which for normal moves is a few XORs.

### 5.2 Large pages

- **Linux (ask the kernel for 2 MB pages; about 15 lines):** Stockfish 2019-12 `39437f4e`: +1.5% speed at the default hash, +1.1% at 16 MB with 12 threads, **+7.0% at
  16 GB with 12 threads**; hash initialisation 3.6 times faster. Ethereal `e0a5caf`: +0.21 +/- 1.93 at 8 MB, +4.16 +/- 4.43 at 128 MB. Weiss `c4828fc`: +4.77 +/- 4.73
  at 32 MB (a non-regression test). Reckless `0ca82d9` (2025-08): +4.25 +/- 2.64 at 16 MB, **+8.97 +/- 4.09 at 128 MB**, at 4+0.04.
- **Windows:** Stockfish 2020-05 `d4763424`: only for users who grant the "Lock Pages in Memory" right; "5% - 30%, depending on the hardware, the number of threads
  and hash size". Texel 2017 `6fd1c7e`. It is an expert setting: it needs administrator rights once, and a failed attempt has to fall back silently (Stockfish
  was still fixing a leaked handle on that path on 2026-12-29, `fac16825`; no large pages on 32-bit, `d4b864ff`).
- **Beyond the hash:** network weights on large pages (`485d517c`, 2020, passed {-0.25, 1.25}); per-thread search data (28 MB) on large pages (`75edbee0`, 2025,
  passed <0, 2> over 166272 games); continuation history tables on large pages: speed +1.0% to +1.8% (`5062aee5`, 2026-08); Reckless the same, +2.31 +/- 1.85 with
  8 threads (`5020912`).
- The gain grows with table size and thread count. At rating-list settings (one thread, 256 MB or less) it is a few Elo on Linux, and nothing on Windows without
  the user right. (The last clause is inference: no Windows measurement at small hash is in the logs.)

### 5.3 Sizing and clearing

- **Hash size is worth a lot when it is too small.** [SF-wiki], SF15.1: from the reference size down, each halving costs little until the table is about half full
  (-0.8 +/- 6.6 at 39.7% full), then -12 (59% full), -21 (77%), -32 (87%), -52 (93%), -95 +/- 6.6 at 1 MB. The page's advice: keep the average "hashfull" under 30%.
- **Do not clear between moves, and think about clearing between games:** Stockfish 2009 `403db5a6` "Don't clear hash at the beginning of a new game": +8 Elo after
  900 games at 1+0 (too few games to trust; the modern engines clear on `ucinewgame` for reproducibility).
- **First-touch cost:** after a resize, the first search paid for the page faults; Stockfish zeroes the table explicitly at resize (`2ba47416`, 2018), reallocates
  when the thread count changes (`6cc56141`) and only resizes when no search runs (`fda0161e`; Texel crashed on a resize during search, `7905382`).
- **A "Clear Hash" button** exists in Stockfish and Texel (`b1c997d`). **Saving or loading the hash to a file:** not in any of the seven logs (no commit subject
  matches); it exists in engines outside this set. Unclear what it is worth; it is an analysis feature.
- **Processor groups and memory nodes** (machines with more than 64 logical processors or several sockets): Texel 2014-2016, Ethereal 2018 "as per Stockfish as per
  Texel" (`aba0371`), a long 2024-2026 series in Stockfish. Irrelevant on a desktop; it is a source of crashes on big tournament machines (`5634dcc`, `03f0860`).

---

## 6. Builds and packaging

- **Processor targets.** The smallest useful set is three binaries, and all the one-person engines ship exactly it: no population count, population count, and
  the bit-extract instruction set (Ethereal `a6d641f`, 2018; Weiss v2.0 `makefile` lines 95-97; Koivisto `566581bd`). Networks add the vector sets later
  (Koivisto `50129e55`, Berserk `05fb92f`, Texel `75454f6`, `eadb653`).
  - The bit-extract instruction is slow on the first two Ryzen generations; Weiss's makefile switches it off there (`f02225f`, makefile line 48), Stockfish's
    native-detection script does the same (sf_18 `scripts/get_native_properties.sh` line 50). Texel measured it at "about 3% faster" on an Intel machine (`21df2c9`, 2017).
  - A build detail that bites: Berserk's bench number differed between the bit-extract build and the other one because random table initialisation ran in a
    different order (`f2a9969`). **A different node count per target makes every later check harder.**
- **Runtime dispatch.** Stockfish asked the user to pick the right binary for 17 years; a single "universal" binary that builds every target, detects the
  processor at start-up and jumps to the matching copy arrived only in 2026-04 (`c3bcf749` and seven follow-ups for Windows, clang and packaging). Before that,
  `708319a4` (2023) made a plain `make` detect the building machine. No one-person engine in the set has runtime dispatch.
- **Profile-guided builds.** Stockfish since 2009-2010 (`5c703b75`, `52fd1a3d`); Weiss 2019 (`4e9147c`); Berserk 2021 (`2d3081b`); Reckless 2025 (`ef0d974`):
  **+10.01 +/- 4.72 Elo at 8+0.08**, the only measurement in the logs. The profile run is the engine's own `bench`, so `bench` has to cover the code paths that
  matter (Stockfish made it a "mixed bench" for that reason, `ea6220f3`).
  - Fragile: broken on Windows gcc (`860223c5`), on Cygwin (three commits), on macOS (`939b694b`), with clang (`e6c83bee`, Weiss `2f91de4`), in Berserk
    (`c52868e`); Berserk switched it off for test-framework builds (`4b8bd94`) and later for its update script (`14e7970`).
  - Not automatically reproducible: Stockfish found in 2026-01 that process ids and unordered maps made two profile builds of the same source differ
    (`c0f24530`).
- **Compilers.** Stockfish carried a rounding difference between two compilers as a "hack" in 2010 (`b839ea6c`), fixes for the Microsoft compiler in nearly
  every release, and real miscompilations by clang (`40c6a844` 2023, `d39bfb61` 2026-01 in the tablebase code). A raised inlining threshold for clang gave +3.0%
  speed (`005f0f9b`, 2026-02, passed <0, 2>). Texel builds its Windows release with clang (`e77e242`).
- **Windows against Linux speed:** nothing measured in any log. Unclear.
- **Embedded network.** Stockfish 2020-08 `406979ea`: the default network is compiled into the binary so that "a download of that binary will result in a
  working engine"; non-default files are still looked up in three directories. It conflicts with link-time optimisation in some tool chains (`234d2156`,
  `ca41ee66`). Texel `57a2f73`. This is the "single file" a tester wants (section 9).
- **Version string and binaries from the build server:** Stockfish development builds carry date and commit hash (`e048d118`, 2022); release binaries are
  attached automatically for a tag (`295f5782`, 2023).
- **`bench` as the identity of a build.** Every commit message in Stockfish, Ethereal, Weiss, Berserk and Reckless ends with the node count of `bench`; the test
  framework refuses a build whose count differs from the one claimed. It is the cheapest tool here and the one all of them have.
- **Continuous checks on every commit** (Stockfish, in order of arrival): perft (`c43146ed`, 2016), sanitizer and valgrind runs including the tablebase code
  (`c959871a`, 2018; address sanitizer `7ede1ed0`; leaks `98cbaa6c`), a standard-library build with assertions (`6075e787`, 2024), a mate-line checker over 2000
  positions that verifies every printed mate line is complete and legal (`44cddbd9`, 2024; with several threads `82320c0e`), protocol tests (`64e2b0ce`, 2026-12).
  Weiss runs `bench` with debug assertions on (`282a5ea`); Reckless builds and tests in debug mode and plays a few test games (`906e9dc`, `b1724c8`); Koivisto
  runs valgrind (`ea5ae3df`).

---

## 7. Testing

### 7.1 The frameworks and their bounds over the years

Counts of sequential-test bounds per release log (the most used forms; counted from the logs today):

| engine, period | gain test | "no regression" test | time controls |
|---|---|---|---|
| Texel 2013-2017 | fixed 32000 games, later 37100, reported as "+x elo (confidence%)" | same | 1+0.08, later 6+0.06 |
| Stockfish 5-6 (2013-2014) | [0, 6] short, [-1.5, 4.5] long | [-3, 1], [-4, 0] | 15+0.05 / 60+0.05 |
| Stockfish 8-10 (2016-2018) | [0, 5] and [0, 4] | [-3, 1] | 10+0.1 / 60+0.6 |
| Stockfish 11 (2019) | [0, 3.5] and [0.5, 4.5] | [-3, 1] | same |
| Stockfish 12 (2020) | {-0.5, 1.5} short, {0.25, 1.75} long | {-1.5, 0.5} | same |
| Stockfish 14 (2021) | <-0.5, 2.5> short, <0.5, 3.5> long | <-2.5, 0.5> | same |
| Stockfish 16-19 (2023-2026) | <0, 2> short, <0.5, 2.5> long | <-1.75, 0.25> | same |
| Ethereal 2018-2022 | [0, 5], some [0, 4]; [0, 3] after the last release | [-3, 1] | 10+0.1 / 60+0.6 |
| Weiss 2020-2026 | [0, 5] -> [-1, 4] -> [0, 3] | [-3, 1] -> [-3, 0] | 10+0.1 / 60+0.6, then 8+0.08 / 40+0.4 |
| Berserk 2021-2026 | [0, 5] -> [-1, 4] -> [0, 3] -> [0, 2] and [0, 2.5] | [-5, 0] -> [-3, 0] -> [-2, 0] | 8+0.08 / 40+0.4, later 10+0.1 / 60+0.6 |
| Koivisto 2020-2022 | [0, 5] -> [0, 2.5] | [-5, 0] -> [-2.5, 0] | 15+0.15, 10+0.1, 8+0.08 |
| Reckless 2025-2026 | [0, 5] -> [0, 4] -> [0, 3] | [-4, 0] -> [-3, 0] -> [-2.75, 0.25] | 8+0.08 (most), 40+0.4 |

(The bracket style in Stockfish changed with the unit: square brackets are plain Elo, braces and angle brackets are later normalised units; they are not
directly comparable.)

- **Everyone tightens with strength.** A young engine accepts [0, 5] at one short time control; near the top the bound is [0, 2] at two time controls.
- **Why Stockfish tightened in 2020:** five merged patches together lost Elo in a regression test; all five were reverted, and "as a result of this experience,
  the SPRT testing bounds will be made more strict" (`6ccb1cac`, 2020-01-30). Ethereal reverted a version's functional changes for +5.90 +/- 4.12 (`93a3bb1`).
  **Individually passed patches can sum to a loss; a periodic test of the whole against an older fixed version is the control.**
- **Two time controls.** All frameworks test short first and long second; Reckless did almost all of v0.8.0 at 8+0.08 only (305 short tests against 28 long)
  and moved to both later.
- **Pentanomial statistics** (pairs of games with colours reversed from one opening) appear in Stockfish's records from 2020 ("Ptnml") and in the OpenBench
  engines from about 2023 ("Penta").
- **Books in the test records:** Stockfish 2moves / 8moves (2014) -> `noob_3moves` (2020) -> `UHO_XXL_+0.90_+1.19` (2022) -> `UHO_Lichess_4852_v1` (2025).
  One-person engines: `4moves_noob`, `Pohl`, then `UHO`. The move from balanced to deliberately unbalanced openings follows the draw rate. Ethereal names its
  book in tuning commits, not in tests.

### 7.2 Tests other than Elo

- `bench` node count on every commit (section 6).
- Perft suites, including random-start positions (Ethereal `ed4fe7a`, `504be27`; Reckless `22d7558`; Berserk `49376fb`; Weiss in its build server, `9b9166d`).
  Texel's perft variant also checks evaluation symmetry and consistency of "gives check" against "in check" (`22289a4`, 2013).
- Sanitizers and valgrind: Texel fixed data races found by a race detector and measured the fix at -2.0 Elo (10.1% confidence), and kept it (`edaef45`, 2014);
  Ethereal used valgrind from its first year (`24be340`).
- Mate-line and protocol checks (Stockfish, section 6).
- Regression tests against the previous release at every release (Stockfish's release notes, for example "an Elo gain of up to 46" against the last release in
  the Stockfish 17 notes, sf_17 log line 7321).
- Time-loss screens at very short time controls: Stockfish verified a larger overhead at 4s+0.1 (`21926ce2`) and a start-up fix at 0.2+0.02 (`3c04b5c4`,
  2026-03, which names "some fishtesting workers, and delayed move senders like Arena").

### 7.3 What one person with one machine can copy

Copyable in full: the `bench` identity, perft suites, sanitizer builds, a mate-line check, a regression match of each shipped version against two older fixed
versions, sequential tests with pentanomial pairs. Not copyable: the volume. A <0, 2> test in Stockfish's records commonly runs 100000 to 470000 games
(`6f97594e`: 473504); Reckless's [0, 3] tests run 15000 to 200000 (`fa8f25a`: 173144). The engines of one person (Texel) used a **fixed** 32000 to 37100 games
at about one second per game for years and reported gains of 2 to 8 Elo with a confidence figure, accepting some at 70% to 90%. (inference:) for one 8-core
machine, bounds near [0, 5] at a short time control, with a periodic whole-engine regression match as the control for accumulated false positives, is what
the one-person histories actually did at our strength.

---

## 8. Playing-strength features that are not search

- **Opening books in the engine.** Stockfish: "Don't use OwnBook by default" (2012, `9b263563`); book disabled during analysis (`4a310baa`); the whole book code
  removed in 2014: "Book handling belongs to GUI" (`f4dcec0b`). Koivisto added a polyglot reader in 2021 (`1b448a3d`, option default off). Weiss and Berserk
  queried an online position database; Berserk removed it (`fc5335d`, 2022). Texel is the exception: a hand-maintained book updated 13 times
  2013-2015 and its own book builder with a graphical tool. **Testers and rating lists supply their own openings; an internal book that is on by default is a
  defect in that setting.**
- **Contempt (preferring to play on against a weaker opponent).**
  - Stockfish: static option 2012 (`c9f9262a`); reworked in 2017 after a tournament showed its value; against a much weaker opponent (Stockfish 7) contempt 40
    gave +154 instead of +121 Elo over 20000 long games (`be382bb0`); score-dependent "dynamic" contempt in 2018 passed [0, 5] twice in self-play, with direct
    measurements of +1.45 +/- 2.9 and +2.18 +/- 3.2 (`cb132431`); default 21 then 24; **option removed in 2021** with the network (`ed436a36`).
  - Ethereal: two separate numbers (draw penalty and a side-to-move bonus), introduced 2020-02 with a table showing the draw rate falling from 60.8% to 55.5%
    (`828edf4`); **both set to 0 by default two months later** (`0ba5702`); options removed 2021 (`dcc63a0`).
  - Berserk: contempt 24 (`9d0784a`, 2021, a non-regression pass), dynamic contempt added, tweaked and **removed** (`3c40c3b`, -0.05 +/- 2.93), default 0 in
    2023 (`8f53527`); the option survives as a user setting, phased out towards the endgame (`43bea21`).
  - What survived everywhere is the smallest form: **a tiny random or positive value for draws**, to make the side heading for a repetition look at
    alternatives. Weiss: +3.12 +/- 2.95 at 60+0.6 and +5.27 +/- 4.36 at 10+0.1 (`e9021fb`, 2021). Reckless: +1.06 +/- 0.76 and +2.04 +/- 1.59 (`9c60b44`, 2026).
  - Pattern: contempt gains against weaker opponents and against a mixed field, is neutral or negative in self-play, and was removed as defaults once engines
    were tested mainly against themselves. For a rating list (mixed field, many weaker opponents) the Stockfish 7 measurement is the relevant one.
- **Limiting strength.** Stockfish `Skill Level` 2011 (`41fe70d7`): MultiPV search plus a random pick weighted by score, at a reduced depth; steps of about
  143 Elo per level, made fractional in 2019 (`ca51d1ee`); `UCI_LimitStrength` / `UCI_Elo` in 2019, calibrated by tournaments against rated weak engines at
  60+0.6 (`0dbc72d8`), recalibrated 2023 (`a08b8d4e`: levels 0 to 19 cover about 1320 to 3190 on a blitz list, "only to within +- 100 Elo"). Its bugs
  continued into 2026 (crash with tablebases `9700f6f2`; wrong final line `92c6666c`; assert `ee889173`). No other engine in the set has it.
- **Style settings.** Stockfish had `Aggressiveness` and `Cowardice` (king-safety weights), retired, re-added in 2013 (`bff65a21`, `d3fe153f`) and later
  dropped; nothing comparable elsewhere. No measurement of any style option in any log.

**For us (inference):** the project already has an owner idea parked that is a relative of contempt ("trade down when ahead" as an opponent model). The
histories say two things about that family: it pays against weaker opponents and not in self-play, so **self-play is the wrong judge for it**; and the
draw-score randomisation is the one member that passed self-play tests in two engines.

---

## 9. Robustness in tournaments and on rating lists

### 9.1 What lost games

Share of commits whose **subject** names a crash, an illegal move, a hang, an overflow, a race, a deadlock or a time loss (keyword count over unique
commits, counted today; subjects only, so a lower bound): Texel 44 of 1547 (2.8%), Berserk 10 of 829 (1.2%), Koivisto 12 of 1163 (1.0%), Stockfish 58 of
7536 (0.8%), Ethereal 10 of 1441 (0.7%), Reckless 10 of 1816 (0.6%), Weiss 2 of 783 (0.3%). Texel's higher share is mostly its tools and cluster code.
Causes named in the logs, by class:

1. **Time.** Overhead too small for the interface or the network (section 2.2); planning that ignored the overhead (Ethereal, +68 Elo at sudden death);
   slow single nodes (tablebase on a hard disk); `movetime` mishandled; start-up cost counted against the first move (Stockfish `3c04b5c4`); a statistics
   walk over a large cache after every move (our own record, design note 2026-10-20).
2. **Protocol state.** `stop` before initialisation (Texel `8280614`); end of input while thinking (`499a95d`); `quit` right after a hash resize joining a
   thread twice (Weiss `2a045fe`); option changes during a search (Texel `213e31a`, `7905382`; Stockfish defers the resize, `fda0161e`); `ponderhit` races;
   an integer overflow parsing `go` (Reckless `2a3fac8`, 2026); overflow in boolean option parsing (Berserk `8b7c936`).
3. **Illegal output.** Illegal moves in the printed line from stale line storage (Ethereal `4fac353`); "Illegal Moves fix" (Koivisto `1f019ad2`); illegal
   castling in random-start chess (Berserk `50cd07e`); out-of-bounds read printing the ponder move (Stockfish `4509eb13`).
4. **Limits.** Move-count overflow "extremely rare and outright causes crashes" (Berserk `5334a42`); overflow at deep ply (`dc05598`); a line longer than the
   maximum ply (Stockfish `ee515ad9`, 2026).
5. **Big-machine code.** Processor-group and memory-node code crashing on tournament hardware (Ethereal `03f0860`, `dd74700`; Texel `5634dcc`).
6. **Tournament-only failures.** Koivisto "fixed tcec crash" (`381783c1`, 2021) and "TCEC Crash Fix" (`b1d181b0`, 2022), neither with an explanation;
   Ethereal's two tablebase incidents (section 1.4). These were found in public events, after the test framework had passed the code.

### 9.2 What a tester or rating list needs from an engine

Read off the option lists of the released versions (Stockfish 18 `engine.cpp`, Ethereal 14 `uci.c`, Weiss 2.0, Berserk 14, Koivisto 9):

- Present in **all five**: `Hash`, `Threads`, `SyzygyPath`. In four of five: `MultiPV`, `UCI_Chess960`, a move-overhead option. In three: `Ponder`.
- Defaults that matter: `Threads` 1, `Hash` 16 (Stockfish, Ethereal, Berserk, Koivisto), `Ponder` false, no book.
- One file that runs from any directory (embedded network), binaries for the common processor levels, a Windows binary.
- A version string that identifies the build.
- **CCRL 40/15, conditions page** (https://computerchess.org.uk/ccrl/4040/about.html, opened 2026-12-31): a **repeating** time control (40 moves in 15
  minutes on a reference processor, scaled by a Stockfish 10 benchmark); "Pondering: OFF"; hash "256 or 512 MB for all engines in a match"; a generic book
  for all engines, at most 12 moves a side; "Engines with their own books should have them disabled", and an engine that cannot disable its book "can't
  participate"; "4, 5 or 6 piece tablebases"; learning off. The page does not state the operating system, adjudication rules or a required option list.
  So for that list: `movestogo` time controls must work, an own book must be switchable off, `Hash` must be honoured, and pondering and learning are unused.

---

## 10. For us

### 10.1 What we have today (read from the three named files)

- **Protocol** (`uci_main.cpp` lines 787-832): `uci`, `isready`, `ucinewgame`, `setoption`, `position`, `go`, `stop`, `quit`, plus `d`, `perft`, `divide`,
  `bench`. `go` reads `wtime btime winc binc movestogo movetime depth nodes infinite` (lines 170-181); it does not read `ponder`, `searchmoves` or `mate`.
- **Options** (lines 796-806): `Preset`, `EvalArm`, `V2Preset`, `Resign`, `Move Overhead` (30, 0..5000), `OwnBook` (**default true**), `Debug`, `BookFile`,
  `BookMaxPly`, `Knobs`, `Hash` (64, 1..4096). There is no `Threads`, `Ponder`, `MultiPV`, `SyzygyPath` or `UCI_Chess960`.
- **Output:** `info depth score nodes time nps pv` (lines 128-130); no `seldepth`, `hashfull`, bounds or win/draw/loss. The printed line is replayed from the
  root and cut at the first illegal move (design note, M2), so an illegal line cannot be printed.
- **Time:** the overhead is reserved in the plan over the whole horizon (`TIME-MANAGER.md` section 2: `left = rem + inc*(h-1) - mo*(2+h)`), the clock is
  checked every 2048 nodes (design note, M4), `movetime N` is "exactly N ms less 30 ms" (TIME-MANAGER section 1), `movestogo` is handled. Listed weaknesses:
  sudden death under about 2 s (section 6 item 1) and "No pondering" (item 5). Evidence rows show 0 forfeits by us.
- **Platform:** the front end uses `/proc/self/exe` (line 60) and `malloc_trim` (line 812), and the design note says Linux first, Windows "later only if
  needed", Microsoft's compiler unsupported. Build flags: -O2, link-time optimisation, bit-extract instructions; no profile-guided build is mentioned.
- **State between searches:** caches are cleared on `ucinewgame` and whenever the side the engine searches for changes (design note section 3 item 3), because
  stored values are relative to the engine's side. The design note of 2026-10-20 records 1.2 GB at start, growth of about 80 MB per game, and
  `restart=on` in every match as the workaround; whether that still holds after the later cache work was not checked here.
- **Build identity:** `bench` = 300 positions at depth 10 with a solved count and a node count (design note section 5).

Compared with the histories (inference): the time side is ahead of where most engines were at their first release (overhead in the plan is the fix that
was worth +68 to Ethereal; a fine clock check; no forfeits). The gaps are all on the release side: platform, options, memory bound, and the state rule
that clears caches when the side changes.

### 10.2 The table

Effort: S = under a day, M = days, L = weeks. "Reason" cites the section above.

| item | when | effort | reason |
|---|---|---|---|
| `OwnBook` default **false** (keep the option) | now, no cost | S | CCRL: own books must be off, and a tester may not set options (9.2); Stockfish made this change in 2012 and removed the book in 2014 (8). Our own tests already run with the book off, so no test result changes. |
| Read and ignore unknown `go` tokens safely; clamp numbers (`go` with huge or negative values) | now | S | Reckless overflow in `go` 2026, Berserk boolean parsing (9.1 class 2). Check only; our parser may already be safe. |
| A protocol test script: `stop` before the first iteration, `quit` during search, end of input during search, `setoption` during search, `position` with an illegal move, `go` on a mated or stalemated position, `go movetime 1`, `go wtime 1` | now | S-M | Every engine fixed these one by one after reports (2.1, 9.1); Stockfish wrote the tests only in 2026-12. Runs in seconds, needs no box time. |
| Keep `bench` node count identical across build targets and record it per build | now (already done per build) | none | Berserk's target-dependent count (6). We already keep a fingerprint register; the rule to add is "same count on every target" before a second target exists. |
| Sanitizer build (address + undefined behaviour) run over `bench` and a few games, at each ship | now | S-M | Found real errors in Texel, Ethereal, Stockfish, Koivisto, Reckless (6, 7.2); no engine risk, a second build directory. Needs box time only for minutes. |
| Tablebase results as **labels and as match adjudication** | now (already in use for labels) | none | 1.5: the data use carries no engine risk. If matches adjudicate by tables, hand-written drawn-ending code tests as worthless (Weiss removed it); note that when judging endgame terms. |
| Whole-engine regression match against two fixed older versions after every few ships | now (we do this in other forms) | box time | Stockfish 2020: five passed patches summed to a loss (7.1). |
| Draw-score randomisation (one or two units around zero) | when the search work list allows; it is a search-side test | S | The only contempt relative that passed self-play in two engines: Weiss +3.1 / +5.3, Reckless +1.1 / +2.0 (8). Belongs on the search list, named here because it is not a heuristic. |
| Hash prefetch | when the speed programme next opens | S | +2 to +10 Elo at introduction in five engines, more when issued earlier (5.1). Result-identical, so it fits the standing rule on speed gains. Check first whether we already issue one; I did not read the search source. |
| Large pages for the hash on Linux (one `madvise` call and 2 MB alignment) | with prefetch | S | +0 to +4 Elo at small hash, +4 to +9 at 128 MB in three engines (5.2); result-identical. Matters more once the hash is 256 MB as on rating lists. |
| Profile-guided build | first public release (try earlier as a speed item) | M | Reckless +10.0 +/- 4.7 (6). Fragile across compilers and not reproducible by default; needs `bench` to cover the hot paths. |
| **Windows binary** that needs no other file | first public release | M-L | Rating-list testers run Windows interfaces; every engine in the set ships Windows binaries. Our front end has two Linux-only calls and the engine has code the design note calls unsupported on Windows; a MinGW or clang build is the route Texel and Stockfish use (6). The largest single release item. |
| Three processor targets (no population count / population count / bit-extract), bit-extract off on the first two Ryzen generations | first public release | S-M | The standard set (6). Runtime dispatch is not needed: Stockfish lived without it until 2026. |
| `Threads` option | first public release | L (see `THREADS.md`) | Present in all five option lists (9.2). A release with `Threads` fixed at 1 is acceptable to a single-thread list but is the first thing users ask for. |
| Memory bounded by `Hash` and stable over hundreds of games in one process | first public release (blocker) | M | Testers reuse the process; a tester will not add `restart=on` for us. Check the 2026-10-20 figures against today's build first. |
| No cache clear when the side to move changes | first public release | M-L | Analysis interfaces send positions with alternating sides; clearing on each change throws the hash away between moves of a user's analysis, and in a game the opponent's-move search (pondering) would need it too. Needs stored values relative to the side to move, not to the engine's side. Listed in the design note as a known quirk. |
| `MultiPV` and `searchmoves` | first public release, after the root rework settles | M | In four of five option lists; costs strength when used (-97 Elo at 2 lines), so it only has to be correct, not fast (3). Bug-prone with time management and with tables; do it once the root code is stable. |
| `seldepth`, `hashfull`, score bounds in `info` | first public release | S | Cosmetic for users; `hashfull` is also the tool for the "keep it under 30%" hash advice (5.3). |
| Syzygy probing through a ready library (Pyrrhic or Fathom) | later, after the first release | M, plus a long bug tail | +2 with 5-piece, +13 with 6-piece tables for a hand-written evaluation (1.2), only where tables are installed and matches do not adjudicate; 3000 lines of foreign code; the score-handling bugs of 1.4 in a search whose score conventions (millipawns, mate bands) are our own. CCRL permits tables but does not require them. |
| Score normalisation and win/draw/loss output | with the first network | S | Needed because network scores drift (Stockfish: 237 -> 348 internal units for the same win rate in two years, section 3). Not needed for a pawn-anchored hand-written evaluation. Default the output option to off (interfaces crashed on it). |
| Embedded network file | with the first network | S | "A download of that binary will result in a working engine" (6). |
| Pondering | later | M | Off on rating lists; worth the extra time only; a long list of state-machine bugs in every engine that has it (2.1). Requires the side-change cache rule above first. |
| Strength limiting (`UCI_LimitStrength`, `UCI_Elo`) | later, if the engine is offered for play against people | M | Only Stockfish has it; needs MultiPV and a calibration tournament against rated weak engines (8). The owner already plays the engine against bots and people, so it has a use here that the other one-person engines did not have. |
| Chess960 | decide at the network stage | M | No rating-list need. Measured benefit is **data diversity**: Weiss +3.9 / +5.1 in normal chess from adding such positions to its tuning set; Ethereal neutral in normal chess, large in random-start chess (4). Costs a castling-encoding change in the make/unmake code, which Ethereal measured at -3 before accepting. |
| Large pages on Windows; memory-node and processor-group code | later / with many threads | M | Needs a user right on Windows; gains grow with hash and threads (5.2); node code crashed on tournament machines (9.1). |
| Runtime processor dispatch in one binary | later or never | L | Stockfish only, 2026 (6). Three binaries do the job. |
| Contempt as a tuned default | never as a default; possible as an option | S | Set to zero or removed in Stockfish, Ethereal and Berserk (8). Real against weaker opponents (+33 Elo against Stockfish 7 at contempt 40), so it is a **rating-list** lever, not a self-play one; if tried, judge it against the outside opponents only. |
| Own opening book shipped and on | never by default | none | 8, 9.2. The owner's future custom book is a separate product for UI play. |
| Saving or loading the hash, learning files | never for lists | - | CCRL: learning off (9.2); no engine in the set has it (5.3). |
| Own tablebase generator or prober | never | L | Only the format's author and Texel wrote one (1.1). |

### 10.3 Order (inference)

1. Now, free: `OwnBook` default, the protocol test script, the sanitizer build, the "same `bench` on every target" rule.
2. Next speed window: prefetch, large pages on Linux, a trial profile-guided build.
3. Release gate, in this order because each unblocks the next: memory bound per process -> side-relative stored values (no clear on side change) -> Windows
   build and three targets -> `Threads` -> `MultiPV` / `searchmoves` / fuller `info`.
4. After release: Syzygy, pondering, strength limiting.
5. With the network: normalised scores, win/draw/loss output, embedded file, and the Chess960 decision.

---

## 11. Not settled, not read

- **Windows against Linux speed, and compiler against compiler:** no measurement in any of the seven logs.
- **Tablebase gain for an engine at 2900 with adjudicated matches:** the Stockfish wiki numbers are without adjudication and start at Stockfish 6 (about 3250
  or more). The one-person measurements (+3 to +9) are single tests on unspecified table sets.
- **Rating-list operating system, adjudication and whether testers set non-default options:** not on the CCRL conditions page; I did not open other lists'
  pages (CEGT, SPCC, Ipman) or the TCEC and CCC engine rules.
- **Stockfish:** I read commit subjects for each topic and the full message of about 60 commits; the 170000-line log was not read through, and the wiki
  pages on tablebases, the build guide and the fishtest documentation were not opened. Bounds for Stockfish 7, 9, 13, 15 and 17.1 were not counted.
- **Source code:** only option lists (five engines), two makefiles' target lines and one script line were checked in the code. The form of tablebase probing,
  prefetch and large-page allocation was taken from commit messages, not from reading `tbprobe`, `tt` or `memory` sources. Reckless's option list was not read.
- **Texel:** its cluster code, book builder and tablebase generator were seen as commit subjects only. Whether its swindle mode or cursed-win handling gained
  anything is not stated in the log.
- **Koivisto's MultiPV revert** (`05be27fe`) gives no reason. **Koivisto's two "TCEC crash" fixes** give no cause.
- **Hash saving/loading, learning, other variants:** absent from all seven logs; that says nothing about engines outside the set.
- **Our side:** I read only `uci_main.cpp` (by its protocol lines), the design note in full and the headings and overhead lines of `TIME-MANAGER.md`. I did not
  check whether the search already prefetches, whether today's build still grows in memory per game, or how the Windows-unsupported code is used.
  Each "for us" line that depends on these says so.
- **Keyword counts in 9.1** match commit subjects only and miss fixes described in the body; they are a lower bound and indicative only.
