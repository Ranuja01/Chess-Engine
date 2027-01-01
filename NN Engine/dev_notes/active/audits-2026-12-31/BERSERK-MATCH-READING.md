# The Berserk match read move by move: why the fast-clock lead is not there at the slow clock (2027-01-01)

## Summary
- **The slow leg is not just bad luck, but its size is open.** T (10+0.1) is +50.4 [+32.4, +69.7], R (60+0.6, 300 of 600 games) is -12.7 [-41.9, +18.5];
  the difference is +64 [+29, +98], z 3.5. A true R edge of +20 or more has about 2% support in the R games, one as large as T's lower end (+32) about 0.4%.
  A fall of 30 Elo and a fall of 90 are both inside the data.
- **T is the odd leg, not R.** By every reading below, N (equal nodes) and R look alike and T stands apart. The better question is "what makes us so good at
  10+0.1", not "what breaks at 60+0.6".
- **The lead is lost in the middlegame, not in endings.** Games that turned with 15 or more pieces on the board give us +4.1 points of score in T and -3.7 in R
  (difference +7.9 [+3.2, +12.4]; N: -1.9). Games that turned with 14 or fewer give +3.1 in T, +1.8 in R, +2.0 in N (difference +1.2 [-1.3, +3.6]).
- **Refuted as the cause of the T to R fall:** a different use of the clock (both engines spend time in the same shape in T and R), speed by phase (the same in
  T and R), the growth of our tree where the games are lost (with 15+ pieces we gain 4.0 to 4.4 plies from six times the time, Berserk 3.7 to 4.6), endings.
- **Two explanations survive and this data cannot separate them:** (a) our way of using the clock is worth much at 0.2 s a move and little at 1.3 s;
  (b) with more nodes Berserk's play improves more than ours at equal depth gain (the ladders of the same queue point that way: our lead on the tactical set
  shrinks from +32 to +12 positions between 25k and 249k nodes, and on the positional set Berserk passes us at 249k, 2213 to 2103).
- **Three corrections to the numbers as first reported.** (1) "About the same nodes per second" is not right: the N leg times 250,000 nodes directly and Berserk
  is 17% faster overall (7% with all pieces on, about 30% with few). (2) The N leg is not a clean equal-nodes test: we throw away a cut iteration, Berserk
  plays from it; on average 31% of our 250,000 nodes were in the iteration that was cut. (3) Berserk 3.2.1 clears its table before every move.
- **Side finding that stands on its own:** with 8 or fewer pieces we reach depth 17 at the slow clock, Berserk 31; six times the time buys us 2.9 plies there
  and Berserk 8.1. It did not cost games in this match (see 5), but it fits the earlier report that we are late with few pieces.
- **Next:** an equal-nodes leg at the slow leg's budget (2.2M nodes) is the one test that separates (a) from (b). Section 9.

## 1. Data, method, and what was expected before any number was run

**Data.** `E:\chess_data\r370\`: N 1,000 games (4 files), T 1,000 games (4 files), R 300 games (files s370201 to s370203; the fourth was still being written
and is not read). Every searched move carries the mover's score, depth, time and a node count. Scripts: two small ones in a scratch folder, not in the repository
(a PGN walk with a regular expression; no board, no engine). Existing tools were read but not run: `who_saw_it_first.py` answers a narrower question, and its
`show` mode is the right tool for step 4 of section 9.

**Phase** is the number of pieces and pawns on the board (32 minus the captures so far), in five bands: 27-32, 21-26, 15-20, 9-14, 2-8.
**Ranges** are 95%, from drawing the opening pairs again as whole units (500 pairs in N and T, 150 in R). Differences between legs draw each leg on its own.
**Points of score** means percentage points above 50%: the match score of T, 57.2%, is +7.2 points.

**The node count is the count at the last finished iteration**, not at the stop. In N, where every move is cut at 250,000, the PGN shows 173k for us and 199k
for Berserk. So printed nodes and nodes per second understate both engines whenever a move is cut inside an iteration: always for Berserk, which has no
rule for stopping between iterations, and for us at a node limit or the hard time limit.

**Expected beforehand, and what came out**
| | expectation | outcome |
|---|---|---|
| E1 | both time managers scale with the clock, so the ratio of our time to theirs by move number has the same shape in T and R | held (section 3) |
| E2 | six times the time buys us about 2.3 plies and Berserk about 3.0 | wrong in size (3.7 and 5.1), and wrong where it matters: with 15+ pieces the gains are equal (section 4) |
| E3 | nodes per second about equal, and the same in T and R | half wrong: Berserk is faster, more so with few pieces; the same in T and R (section 4) |
| E4 | the T lead is made with pieces on and lost in endings at R | wrong: the fall is in games that turn with 15+ pieces (section 5) |
| E5 | T against R differs by about three standard errors | held: z 3.5 (section 2) |

The queue's own rule for reading the match (header of `selfplay/_queue_370_berserk.sh`) has no line for what happened: level in N, ahead in T, level or behind in R.
Its forecasts: N +40 (-20 ... +100), came +0.3; T -40 (-95 ... +15), came +50.4, outside; R -30 (-80 ... +20), -12.7 so far.

## 2. How likely is it that R is only noise?

| leg | games | W / D / L | score | Elo [95%] | draws | mean plies |
|---|---|---|---|---|---|---|
| N, 250k nodes | 1000 | 350 / 301 / 349 | 50.0% | +0.3 [-16.7, +17.7] | 30% | 142 |
| T, 10+0.1 | 1000 | 402 / 340 / 258 | 57.2% | +50.4 [+32.4, +69.7] | 34% | 150 |
| R, 60+0.6 | 300 | 84 / 121 / 95 | 48.2% | -12.7 [-41.9, +18.5] | 40% | 157 |

- T minus R: +63.7 [+29.1, +97.9], z 3.5. T minus N: +50.0 [+25.8, +75.3], z 3.9. R minus N: -13.7 [-49.9, +22.0], z -0.8.
- Share of the drawn R samples at or above 0: 21%; at or above +20: 1.9%; at or above +32.4 (the lower end of T): 0.4%.
- The three R files scored 45.5%, 53.5%, 45.5%: no trend inside the leg.
- From T to R we win fewer (40.2% to 28.0% of games), lose more (25.8% to 31.7%) and draw more (34.0% to 40.3%). A longer clock alone raises the draw share and
  pulls any Elo gap towards zero; that could take a +50 to perhaps +35 to +40 (guess) and cannot change its sign.

**Verdict.** "R is noise around the same edge as T" is refuted at about 1 in 2,000. "R is noise around a smaller but still clear edge of +20" is unlikely (2%).
What the data supports is a true R value between about -40 and +18. The other 300 games will bring the range to about ±21.

## 3. Use of the clock (explanation 1)

Berserk's rule (`uci.c`): time for the move = remaining / 30 + increment - 30 ms, one hard stop, nothing else. It does not finish an iteration first; when the
time is up it plays the move its table holds for the root, so a cut iteration's work is used. Its time per move therefore falls smoothly through the game
and hardly varies. Ours (`dev_notes/current/TIME-MANAGER.md`): a budget that is a growing share of the clock, scaled from about 0.2 to 5.6 by how settled the best
move is, stopped between iterations; a cut iteration is thrown away.

Mean time per move in seconds, and our time divided by theirs:
| move number | T ours | T theirs | T ratio | R ours | R theirs | R ratio |
|---|---|---|---|---|---|---|
| 8-15 | 0.291 | 0.378 | 0.77 | 1.700 | 2.402 | 0.71 |
| 16-25 | 0.298 | 0.309 | 0.96 | 1.921 | 1.954 | 0.98 |
| 26-40 | 0.274 | 0.238 | 1.15 | 1.773 | 1.494 | 1.19 |
| 41-60 | 0.216 | 0.178 | 1.21 | 1.346 | 1.103 | 1.22 |
| 61-90 | 0.138 | 0.135 | 1.02 | 0.734 | 0.814 | 0.90 |
| 91+ | 0.096 | 0.106 | 0.91 | 0.581 | 0.625 | 0.93 |
| all | 0.220 | 0.214 | 1.03 | 1.335 | 1.317 | 1.01 |

| unevenness | T ours | T theirs | R ours | R theirs |
|---|---|---|---|---|
| moves longer than twice the engine's median of that game | 15.9% | 5.6% | 18.1% | 6.7% |
| share of all time spent in those moves | 36.8% | 9.0% | 42.5% | 11.2% |
| 95th percentile / median | 3.15 | 1.92 | 3.51 | 2.02 |
| longest move | 1.94 s | 0.41 s | 12.77 s | 2.59 s |
| clock at the end of the game, median (5th percentile) | 1.37 s (0.16) | 2.09 s (1.00) | 4.91 s (0.55) | 7.72 s (1.83) |
| clock unused at the end, share of all time the game gave (mean) | about 11% | about 13% | about 8% | about 9% |

**What this shows.** The shape is the same in both legs: Berserk has a quarter more time than we do in the first moves out of the book, we have 15 to 22% more
in moves 26 to 60, and both are level late. Our long thinks take a slightly larger share at R (42.5% against 36.8% of our time). Both engines leave a little
less of the clock unused at R, by about the same amount, so the fixed 30 ms reserves do not favour one side at one clock.

**What it refutes.** That we, or Berserk, divide the clock differently at 60+0.6. **What it cannot say.** Whether the *same* division is worth less when each
move already gets a deep search. That is explanation (a) of the summary and it stays open.

One check on the long thinks themselves (moves with 15+ pieces; the mean of both engines' scores, from our side, six plies after our move minus at the move):
after a long think -0.03 pawns in T and -0.06 in R; after other moves +0.04 and -0.01. Long thinks follow a falling score (our own score is down 0.09 and 0.07
going into them), so they sit in worse positions in both legs, and the distance to the other moves is the same (0.07 and 0.05). No sign that long thinks
turned from good to bad. This does not measure what they are worth.

## 4. Speed and the growth of the tree (explanations 2 and 3)

**Speed, measured where it can be: the N leg**, in which each move is exactly 250,000 nodes and the time is on the move.
| pieces | 27-32 | 21-26 | 15-20 | 9-14 | 2-8 | all |
|---|---|---|---|---|---|---|
| our time for 250k nodes, s | 0.193 | 0.179 | 0.156 | 0.139 | 0.096 | 0.150 |
| Berserk's, s | 0.179 | 0.162 | 0.134 | 0.105 | 0.076 | 0.128 |
| Berserk faster by | 7% | 10% | 17% | 32% | 26% | 17% |

So in the timed legs Berserk searches more nodes than we do, not the same number. The printed figures (T: 366k ours, 356k theirs; R: 2.19M and 2.24M) hide
it, because Berserk's count stops at its last finished iteration. The printed nodes per second by phase are the same in T and R for each engine (ours with
27-32 pieces: 1.30M and 1.30M; Berserk's 1.16M and 1.19M), so speed does not explain why T and R differ. Berserk's small gain at R (2.5%) is about 9 ms of
fixed cost a move, which fits clearing a 64 MB table before every search (`ttClear()` at the top of its search); worth perhaps 2 Elo at T (guess).

**Growth from T to R** (mean depth; time and nodes both grow about 5.9 times, which is 2.5 to 2.7 doublings):
| pieces | our depth T | R | gain | nodes times per ply | Berserk depth T | R | gain | nodes times per ply |
|---|---|---|---|---|---|---|---|---|
| 27-32 | 12.9 | 16.9 | 4.0 | 1.57 | 13.8 | 17.5 | 3.7 | 1.65 |
| 21-26 | 13.5 | 17.6 | 4.1 | 1.57 | 14.3 | 18.0 | 3.8 | 1.64 |
| 15-20 | 14.4 | 18.7 | 4.4 | 1.50 | 15.7 | 20.3 | 4.6 | 1.49 |
| 9-14 | 14.6 | 17.9 | 3.3 | 1.67 | 17.6 | 22.2 | 4.6 | 1.47 |
| 2-8 | 14.4 | 17.3 | 2.9 | 1.81 | 23.1 | 31.2 | 8.1 | 1.24 |
| all | 14.1 | 17.7 | 3.7 | 1.61 | 17.2 | 22.3 | 5.1 | 1.42 |

**What this shows.** With 15 or more pieces our tree grows as cheaply per ply as Berserk's, or more cheaply. With 14 or fewer it does not: each further ply
costs us 1.7 to 1.8 times the nodes and Berserk 1.2 to 1.5, and the depth gap with 8 or fewer pieces widens from 9 plies at T to 14 at R.
**Caution.** A ply is not the same unit in two engines, and Berserk's depth in endings rests on its table and its reductions; the depth gap alone is not a
strength gap. At equal nodes (N) the gap with few pieces is already 6.6 plies and that leg is level.

**Verdict on (2).** As a cause of the T to R fall it is refuted for the middlegame, where the fall is (section 5), and not shown for endings, where the
growth really is worse but the results did not move. As a finding about endings it stands.
**Verdict on (3).** Berserk is faster and more so late in the game; this is the same at both clocks, so it is not the cause of the fall.

## 5. In which phase the games are decided (explanation 4)

**Rule.** A decided game "turned" at the first ply from which the mean of both engines' latest scores stays at least one pawn on the winner's side until the
end. The phase is the piece count at that ply. Per 100 games: wins minus losses, halved, is that phase's share of our score above 50%.

| turned with | N: W / L per 100 | N net | T: W / L | T net | R: W / L | R net |
|---|---|---|---|---|---|---|
| 27-32 | 3.1 / 4.0 | -0.4 [-1.2, +0.4] | 4.6 / 2.1 | +1.2 [+0.5, +2.0] | 2.3 / 3.0 | -0.3 [-1.8, +1.0] |
| 21-26 | 10.6 / 13.9 | -1.7 [-3.3, -0.1] | 14.8 / 10.3 | +2.2 [+0.8, +3.8] | 9.3 / 12.3 | -1.5 [-3.5, +0.8] |
| 15-20 | 12.0 / 11.7 | +0.1 [-1.5, +1.6] | 11.1 / 9.8 | +0.6 [-0.7, +1.9] | 8.3 / 12.0 | -1.8 [-4.3, +0.5] |
| 9-14 | 7.3 / 5.0 | +1.1 [+0.0, +2.1] | 7.5 / 3.3 | +2.1 [+1.0, +3.1] | 6.3 / 3.7 | +1.3 [-0.5, +3.3] |
| 2-8 | 2.0 / 0.3 | +0.8 [+0.3, +1.4] | 2.2 / 0.3 | +0.9 [+0.4, +1.5] | 1.7 / 0.7 | +0.5 [-0.3, +1.5] |
| **15 or more** | | **-1.9 [-4.2, +0.2]** | | **+4.1 [+2.0, +6.6]** | | **-3.7 [-7.7, +0.5]** |
| **14 or fewer** | | **+2.0 [+0.9, +3.1]** | | **+3.1 [+1.8, +4.2]** | | **+1.8 [-0.0, +3.8]** |

T minus R: 15 or more pieces +7.9 [+3.2, +12.4]; 14 or fewer +1.2 [-1.3, +3.6]. T minus N: +6.1 [+2.9, +9.2] and +1.0 [-0.6, +2.6].

A second ruler that needs no turning point gives the same picture. Take both engines' scores at the first move with at most P pieces, turn their mean into an
expected result for us with one fixed curve (a finished game counts as its result), and average over all games:
| leg | P 30 | P 26 | P 22 | P 18 | P 14 | P 10 | final |
|---|---|---|---|---|---|---|---|
| N | 50.0 | 49.0 | 48.4 | 46.8 | 46.3 | 46.4 | 50.0 |
| T | 50.3 | 51.1 | 52.1 | 52.3 | 53.0 | 54.0 | 57.2 |
| R | 50.8 | 49.9 | 47.8 | 46.9 | 45.8 | 44.8 | 48.2 |

The curve is not fitted, and it reads about 3.4 points low at the end in all three legs (3.6, 3.2, 3.4), so only differences between legs mean anything. T and
R are together out of the book (P 30), 4.3 points apart by 22 pieces, 5.4 by 18 and 9.2 by 10; the final gap is 9.0. About half the gap is there before the
middlegame is half over, and all of it before the last phase. Each engine's own score taken alone shows the same order of the legs.

**What this shows.** In all three legs we come out ahead in games that turn late; T to R changes that little. What changes is the middlegame: in T we win
more games there than we lose (30.5 against 22.2 per 100), in R and N fewer (19.9 against 27.3, and 25.7 against 29.6).
**What it refutes.** That the lead is lost in endings. This was the expectation, and the earlier report against Stockfish 1.1 and 1.5.1 made it likely; in this
match it is not what happened. **Caution.** The rule uses the engines' own scores; a game lost through a slow ending that both engines saw coming early counts as
an early turn. The R bands hold 7 to 65 decided games each.

## 6. Do the scores keep their promise?

First time in a game that an engine shows a score in the band (from our side), and our result in those games:
| 15-26 pieces | -1.5 to -0.5 | -0.5 to +0.5 | +0.5 to +1.5 | +1.5 to +3 |
|---|---|---|---|---|
| our score, N / T / R | 29.5 / 34.0 / 26.4 | 47.4 / 53.2 / 44.2 | 64.0 / 69.1 / 61.4 | 85.4 / 87.0 / 79.0 |
| Berserk's score, N / T / R | 38.8 / 44.9 / 35.9 | 53.7 / 60.1 / 51.4 | 75.0 / 78.2 / 73.5 | 92.1 / 93.9 / 87.1 |

- Our score is the more hopeful of the two in every leg: a level score of ours is worth 44 to 53%, a level score of Berserk's 51 to 60%. A plus of 0.5 to 1.5
  on our side is worth 61 to 69%; on Berserk's side 73 to 78%. This is the known optimism, seen again against a third opponent.
- From T to R every band falls by 3 to 9 points, for both engines' scores, so this table restates the result and does not locate it. It does not show our
  score becoming less reliable at R in particular. With 14 or fewer pieces the bands move by less (level score of ours: 52.2 / 53.7 / 50.0).

## 7. T is the odd leg: what could make 10+0.1 special

N and R agree with each other in sections 2, 5 and 6; T disagrees with both. Candidates, with what speaks for and against each:

1. **N understates us, so T is not as far from N as it looks.** Seen in the data: in N only 69% of our nodes are in finished iterations (Berserk 80%), and the
   time manager document says a cut iteration is discarded (`TM_PARTIAL` off) while Berserk plays from its table. Not checked in the code: that a node limit takes
   the same path as the hard time limit. If it does, N is "we on about 173k useful nodes against Berserk on 250k", and level there is a real lead at equal
   useful nodes. Size unclear; +20 to +35 (guess). This makes N and T agree better and leaves R alone as the low leg.
2. **Our clock handling is worth a great deal at 0.2 s and less at 1.3 s.** For: T minus N is +50 [+26, +75] although Berserk gets about 17% more nodes than we do
   in T; the time manager is the only part that works in T and not in N. Against: nothing; not testable from these games, since the shape of the time use is
   the same at both clocks.
3. **With more nodes Berserk gains more than we do.** For: the ladders of the same queue. Tactical set (WAC, 300 positions): we lead by 32, 23 and 12 at 25k, 100k
   and 249k nodes. Positional set (STS300, 3,000 points): 1790 to 1788, 2049 to 2053, then 2103 to 2213 at 249k. Our lead is largest where searches are
   shortest and is tactical; the middlegame is where it shows in T and is gone in R. Against: each ladder rung is one run, per-set differences of this size
   have failed to repeat in this project before, and N at 250k nodes does not show the lead (but see 1).
4. **Berserk is handicapped at a very short clock.** Its table is cleared before every move and it loses 30 ms a move. Measured: about 9 ms a move of fixed
   cost, and its unused clock is 13% of the game's time at T against 9% at R, ours 11% against 8%. Too small and too even to carry 60 Elo. Mostly refuted.
5. **Table pressure on our side at R** (we keep the table between moves, 2.2M nodes a move into 64 MB). No trace: with 15+ pieces our nodes per extra ply do
   not get worse against Berserk's. Not measured directly; the PGNs carry no fill figure. Unlikely.

Candidates 2 and 3 are the two that survive, and 1 changes how far apart N and T really are. The three legs give three numbers for at least three unknowns
(value of the clock handling at each speed, scaling with nodes, the size of the N handicap), so the split cannot be computed from this match.

## 8. Refuted or set aside, one line each
- R is noise around T's edge: z 3.5 against it; around +20: 2%.
- We or Berserk divide the clock differently at the slow control: same shape by move number, same unevenness.
- Long thinks go wrong at the slow control: the score after them moves the same way, relative to other moves, in T and R.
- Speed changes between T and R: the same by phase for both engines.
- Our tree grows faster per ply than theirs, as the cause: not with 15+ pieces, where the fall is.
- The lead is lost in endings: late-turning games are a plus for us in all three legs and barely move from T to R.
- Berserk's fixed costs at a short clock: about 9 ms and 30 ms a move, and it banks no more of its clock than we do.
- The slow clock's extra draws: they shrink a lead, they do not turn +50 into -13.
- "Equal nodes per second" and "N is a clean equal-nodes leg": both wrong, see the summary.

## 9. Next steps
1. **Equal nodes at the slow leg's budget**: leg N again at 2,200,000 nodes a move, 300 games, same book. It removes both time managers and carries the same
   cut-iteration handicap as N, so N2 minus N is the pure effect of more nodes. About -50 or lower: scaling (candidate 3) explains the fall. About level: the
   clock handling stopped paying (candidate 2). Cost: about as long as 300 R games. Size: this places up to 60 Elo at the control the rating list plays (guess).
   Free and first: the remaining 300 R games, which bring R's range to about ±21.
2. **Longer ladders**: WAC and STS300 for both engines at 1M and 2.2M nodes. Cheapest check of candidate 3, minutes not hours: does Berserk's lead on the
   positional set grow, and is our tactical lead gone? Size: none by itself; it decides how to read step 1 (guess: it will point the same way as 249k).
3. **The cut iteration.** Confirm in `search_engine.cpp` that a node limit discards the cut iteration, then count in the T and R games how often our move ends on
   the hard limit or the iteration cap (our printed nodes against time times speed gives it). If N really ran us on 69% of the nodes, note it beside every
   equal-nodes reading, and re-judge `TM_PARTIAL` (parked since 2026-10-25 with "reassess when we become stronger"). Size: +0 to +10 in clock games (guess).
4. **Read the middlegame losses of R.** About 73 games of R were lost after turning with 15 to 26 pieces and about 53 were won. `who_saw_it_first.py read` and `show` on the
   R files, then 12 of each by hand: is it a slow positional slide that our score (the hopeful one, section 6) did not see, or tactics? This says whether the
   evaluation retune or the search is the place to work. Size: the whole 8 points of score are in these games (seen); what share a retune recovers: unclear.
5. **Depth with few pieces.** Six times the time buys 2.9 plies with 8 or fewer pieces, against 8.1 for Berserk, and each ply costs 1.8 times the nodes. Cheapest
   check: a fixed-depth count on 50 such positions of what the table returns and how many moves are reduced, against the same count at 15-20 pieces. Not
   the cause of this fall; at slow controls and against stronger opponents worth perhaps +5 to +15 (guess).
