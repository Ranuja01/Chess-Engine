# Stockfish: how the hand-written evaluation grew, sf_1.4 (2009) to sf_11 (January 2020)

Written 2026-12-30 from `E:\chess_data\engines\histories\stockfish\` for the brief in `README.md` (same folder).
Scope: evaluation only (evaluate, pawns, material, piece-square tables, endgame knowledge, scale factors, lazy evaluation, tuning).
Search is mentioned only where an evaluation change depended on it.

**How to read the sources.** A bare 8-character hash is a commit in `filtered\eval_sf_<release>.txt`. "sf_X `file` `function`" is the
source tree of that release under `src\sf_X\src\`. Gains are quoted as the commit message gives them. Test bounds are written as the
commit writes them, for example "[0, 5]"; "[-3, 1]" is their test for "this removal does not lose strength". STC and LTC are their short
and long time controls (from 2013: 15 s and 60 s a game, later 10+0.1 and 60+0.6). "(inference)" marks what is mine and not in a source.

**Selection.** The log holds what was committed. Failed ideas appear only when a message mentions them, so "they never tried X" does
not follow from anything below.

---

## 1. The short version

- **The skeleton was there in 2009 and never changed.** sf_1.4 already has: a middlegame and an endgame score blended by material, a
  king-danger sum of "attack units" turned into a penalty by a rising curve, mobility tables per piece, passed pawns with a rank bonus
  times king distance and a "free path" grade, space, and scale factors for drawish endings (sf_1.4 `evaluate.cpp` `do_evaluate`,
  `evaluate_king`, `evaluate_passed_pawns`). Ten years of work changed what goes **into** each sum, not the sums.
- **No single evaluation step after 2010 is measured above about 10 Elo.** The largest figures in the log are from 2009-2012 and rest on
  about 1,000 games each (+13 polynomial material `044ad593`, +15 attacked pieces in mobility `cff9ff21`, +11 threats `b3868562`).
  From 2013 on, almost every commit is "passed [0, 5]" or "passed [0, 6]" with no Elo figure. The growth is many small steps.
- **Retunes are worth as much as new terms, per step.** Where a retune carries a figure it is 3 to 9 Elo at short time control
  (+9.22 ± 3.1 for all king-safety terms together `25b492ab`; +3.46 ± 2.2 `32310382`; +4.13 ± 2.2 mobility and outposts `a4b98a05`;
  +4.77 ± 2.2 pawn table `50182f11`). That is the size of a good new term. By 2018 a contributor wrote that the engine "has been tuned
  to death" (`b9220630`).
- **King safety grew by widening where it applies, in five steps over five years**: only with an enemy queen and two attackers (sf_1.4)
  → looser trigger (`899a2c03`, `8aa4f3fd`, 2013) → without a queen (`fed3e752`, 2014) → later in the endgame (`8e98bd61`, 2014) → a linear share in
  the endgame score, then check analysis down to rook + knight (`cf893bcd`, `c216dcbe`, 2017) → every position (`69dc5568`, 2018). Each
  step passed on its own. The last one was neutral at short time control and its authors thought it gained at long.
- **Over-optimism was handled three ways, all late**: scale the endgame score by the stronger side's pawn count (`660c38f7`, 2015), an
  "initiative" term that subtracts from the endgame score when the position is simple (`7ea5659c`, 2015; grown into "complexity" by
  2019), and a scale-down by the 50-move counter when nothing changes (`7b064752`, 2019). Specific fixes for attack over-optimism:
  blocked pawn storm (`59d10374`), king ring fixed at 8 squares (`862934d7`, `f0f6da2d`), king flank defenders (`34681382`).
- **Removal was a method, not an accident.** From April 2014 a removal could be committed if it "does not regress" on [-3, 1]. In the
  sf_10 and sf_11 files those tests are about as frequent as gain tests. Section 4 lists about 50 removals.
- **The clearest dependency pattern: simplify, then the improved form passes.** A linear tropism term in king danger was removed
  (`6e66e7aa`), then a quadratic one passed the same day (`bb58bc21`); a later message says it "would not have passed without the
  simplification" (`87ed9fac`). The same happened with king defenders (`34681382` → `87ed9fac` → `df340a83`).
- **A failed removal was read as "this term is out of tune"** and followed by a value test that passed (`e12fc10b`, `ff97a9fd`). This
  is the cheapest tuning signal they had.
- **Loose-piece terms were tried four times and none stayed**: undefended minors (2012-2014), loose enemies (2016-2017), connectivity
  (2018, four months), overload (2018, eight months). What stayed is "hanging" and "weak", defined from attack maps.
- **Endgame rules were removed more often than added.** Exact unstoppable-pawn logic, the KBBKN function, the KmmKm function and the
  pawnless scale table all went, replaced by one-line statistical bonuses or left to search. The stated reason each time: small or no
  Elo, much code, and the rules were sometimes wrong (`b6ba5f7f`, `3d58092e`, `df201175`, `af750bd2`).
- **Method changed the content.** Before 2013: one tester, about 1,000 games, terms kept on +1 to +3 Elo that later could not be
  justified. After fishtest (first SPRT in this log `79bcb2ca`, April 2013): two-stage tests, and from 2014 SPSA tuning in games.
  A fit of static scores against depth-8 search was tried once in 2010 and reverted: it gained at 5 s a game and lost at 1 minute
  (`b24a2dfc`, `21de03fa`).
- **Evaluation and search were adjusted together only a few times in this log**: king danger fed a futility margin until 2013
  (`eed508b4` removed it at equal strength), the evaluation was made symmetric so that it need not be recomputed after a null move
  (`adeded29`), and lazy evaluation came in 2017 (`de02768a`).

---

## 2. Timeline

Dates are the first and last commit in each filtered file. "No number" means the message gives no test.
The last column gives rating statements only where a commit states one; those figures include search.

| release | commits dated | added | removed | measured gain of the biggest items | rating statement in the log |
|---|---|---|---|---|---|
| sf_1.4 (base) | to mid-2009 | (code read) king danger curve, mobility tables, passed pawns with unstoppable race, pawn storms for opposite castling, space, trapped bishop, mate-threat detection, material rules after Kaufman, scale factors, grain 4 | | | |
| sf_1.5 | 2009-07 .. 2009-09 | polynomial material imbalance; attacked pieces counted twice in mobility; grain size 4 → 8 | old material rules | material +13 in 999 games (`044ad593`), retune +9 (`ba04eb04`); mobility +15 (`cff9ff21`); grain +11 / +13 (`a7cb05b1`) | none |
| sf_1.6 | 2009-10 .. 2009-11 | threat table by attacker and victim, penalty for pieces attacked by pawns; promotion-race rule | the mobility double count (replaced by threats) | threats +11 in 956 games (`b3868562`), tuned values "+20" (`d9b920ac`) | none |
| sf_1.7 | 2009-12 .. 2010-04 | nothing in evaluation | quick_evaluate (`000a975e`) | | none |
| sf_1.8 | 2010-04 .. 2010-07 | threat retune (about 30,000 iterations) | mate-threat detection (-1 in 999 games, `e0e4bdc9`); discovered checks in king danger (+0, `0d207ec2`); non-linear threats (added and reverted, `0c5e89e3`); a depth-8-fit PSQT (reverted, `21de03fa`) | none positive | none |
| sf_1.9 | 2010-07 .. 2010-09 | larger contact-check bonuses; rook contact checks | unstoppable pawns (-2 in 6,494 games); trapped bishop (+1 ± 3.2); pawn storm (-2 ± 3.2) | contact checks +8 ± 4.2 (`4143d000`), rook contact +5 ± 4.1 (`dd8a0761`) | none |
| sf_2.0 | 2010-10 .. 2010-11 | unstoppable pawns, a careful form | | +3 ± 2.7 in 10,544 games (`8a858aea`) | none |
| sf_2.1 | 2011-01 .. 2011-04 | cornered bishop for Chess960 | | +33.8 in Chess960 games (`d5f2e32b`) | none |
| sf_2.2 | 2011-06 .. 2011-12 | CLOP tuning against three other engines (mobility, passed pawns) | bonus for no own piece in a passer's path (`a40ded28`) | -1 ± 4.3 and +2 ± 3.6 in self-play (`36cc2147`, `b56a098c`) | none |
| sf_2.3 | 2012-01 .. 2012-08 | pin bonus; undefended minors; pawn shelter and storm per king square; king close to own pawns in the endgame | undefended rook (-1 in 16,000 games) | pin +4 ± 2.7 then +3 ± 2.4; undefended minors +5 ± 3.7; king-pawn distance +7 in 19,895 games (`4f568095`) | none |
| sf_3 | 2012-09 .. 2013-04 | rook or queen attacking pawns on a rank; KQKP draws; bishop and own pawns on its colour; CLOP values | pin bonus (partly back); evaluation cache | rook on pawns +8.2 (`fdbe8006`); first SPRT test in the log (`79bcb2ca`) | none |
| sf_4 | 2013-05 .. 2013-08 | mobility area: only pawns and king restrict; passed pawns get a middlegame bonus; shelter and storm rewritten; pawn in front of a minor | enoughMaterial test; grain 8 → 4 | shelter rewrite passed the long test in 2,744 games (W 628, L 505; `7487eb0d`) | none |
| sf_dd | 2013-08 .. 2013-11 | king-safety weights doubled, safe checks ×4; connected pawns by rank, then by formula; pinned pieces lose mobility; rook behind passer; statistical unstoppable bonus | eval margin and gains (search); three imbalance parameters | all "passed"; unstoppable rewrite +1.08 ± 2.0 in 40,000 games (`af750bd2`) | master +50.11 ± 2.1 over SF 4 at 60 s (`f86d2aee`) |
| sf_5 | 2013-12 .. 2014-05 | hanging pieces; unsupported pawns; pinned pieces in king danger; queen vs three minors; one-pawn scale factor; SPSA on tables | grain size; KBBKN, KmmKm, pawnless scale table; king-exposed table, rook on 7th (both into PSQT); queen on 7th; rook-passer rules; undefended minors; knight vs few pawns | grain retired +2.98 ± 2.2 at 60 s (`45dbd9cd`) | none |
| sf_6 | 2014-06 .. 2015-01 | symmetric king safety; king danger without a queen and later in the endgame; lever; all threats summed; two SPSA retunes of king safety | file span of pawns; candidate table (merged into connected) | king-safety retunes +3.46 ± 2.2 and +9.22 ± 3.1 at short control (`32310382`, `25b492ab`) | master +54.69 ± 2.1 over SF DD at long control (`adeded29`) |
| sf_7 | 2015-01 .. 2015-12 | pawn-push threats; mobility area with pawns; endgame scale by pawn count; initiative; file bonus for passers; reachable outposts; many SPSA retunes | safe pawn pushes; threats by queen; rook contact checks | retunes +3.21, +4.13, +3.40, +4.77 (± 2.1-2.2, short control) | none |
| sf_8 | 2016-01 .. 2016-10 | unsafe checks; weak queen; flank attacks ("close enemies"); pawnless flank; king danger as a square; space cap and open files; hinder passed pawn | the weight layer; centre bind; king-danger table; linear imbalance; pawn span; stonewall malus | all "passed" | none |
| sf_9 | 2016-11 .. 2018-01 | lazy evaluation; king protector distance; king danger share in the endgame; "strongly protected"; weak unopposed pawns; long-diagonal bishop; slider on queen; contempt in the score | unstoppable (into passers); safe-check score; queen contact checks; loose enemies; lever; pawn-count and queen-minor imbalance tables | all "passed" | master +121.2 over SF 7 at long control, 20,000 games (`be382bb0`) |
| sf_10 | 2018-02 .. 2018-11 | knight and slider threats on the queen; overload; restricted piece; queen out of the mobility area; bad bishop with blocked centre; king ring of 8 squares; four large SPSA sessions | connectivity; several storm tables; king-protector for majors; pawn-count bonus (two days); many conditions | combo of yellow tunes: STC 6.25 [1.76, 10.69], LTC 3.02 [0.29, 5.67] (`b5581b77`) | none |
| sf_11 | 2018-12 .. 2020-01 | king danger in every position; king flank defenders; 8×8 pawn table; midgame initiative; almost-unwinnable; 50-move scale-down; king infiltration; weak lever; KNN v KP | overload; rook on pawn; threat by rank; outpost tables; passed-file table; open-file bookkeeping in pawns | all "passed" | none |

Counts that show the change of method (lines in the filtered files, two per two-stage test, so roughly halve them for commits):
[-3, 1] lines: sf_5 22, sf_6 14, sf_7 18, sf_8 36, sf_9 54, sf_10 86, sf_11 97. Gain-test lines: 39, 29, 53, 31, 58, 108, 76.

---

## 3. What came in, by subsystem

### 3.1 King safety

**First version (sf_1.4 `evaluate.cpp` `evaluate_king`).** Shelter = own pawns on the three ranks in front of the king, weighted
64 / 32 / 16. Danger is computed only if the enemy has a queen, at least two attackers of the king zone, non-pawn material of at least
queen + rook, and at least one attack on a square next to the king. Then
`attackUnits = min(attackers × weight / 2, 25) + 3 × (adjacent attacks + undefended squares) + InitKingDanger[king square] − shelter / 32`
plus safe contact checks by the queen (doubled if the attacker is to move), safe distant checks, discovered checks and a mate-threat
bonus. The units index `SafetyTable[100]`, a curve with a maximum slope and a peak set by UCI options. The result is also added to the
futility margin of the side to move, "because capturing a single attacking piece can result in a score change far bigger than the
value of the captured piece" (comment in that function).

**How it changed.**
- 2010: mate-threat detection out (-1 in 999 games, `e0e4bdc9`); discovered checks out (+0, `0d207ec2`); contact-check bonuses up
  (+8 ± 4.2, `4143d000`); rook contact checks back (+5 ± 4.1, `dd8a0761`). Pawn storm for opposite castling out (-2 ± 3.2, `fa2478a8`).
- 2012: shelter and storm computed per king square and castling right, cached in the pawn table (`374c9e6b`, no number). sf_2.3
  still asks for an enemy queen and queen + rook of material, now in `init_eval_info`; `evaluate_king` adds two attackers and one
  adjacent attack. In sf_5 the gate is a queen and more than queen + pawn of material; in sf_8 a queen's worth of material with
  `−717` in the sum when there is no queen; in sf_11 no gate.
- 2013: shelter and storm rewritten as `ShelterWeakness[rank]` and `StormDanger[type][rank]` (`7487eb0d`; passed the long test in 2,744
  games, the fewest I saw for any evaluation commit). Weights doubled (`5aeb907f`, passed [0, 6] in 40,509 games). Safe-check bonuses ×4: passed, reverted because
  "king safety is highly critical, very TC dependent and very difficult to test" and the regression test against SF 4 did not move
  (`67f91bc5`), re-added two days later on 40,000 more games that showed no loss (`f86d2aee`). Trigger loosened to "any attacker"
  (`899a2c03`: "reduce eval discontinuity"; passed the long test in 6,743 games).
- 2014: `KingExposed[]` folded into the king PSQT (`71440cf7`); pinned pieces add danger (`af0c13ba`); a blocked enemy pawn on the 6th
  rank is priced high in the storm table, "instrumental in limiting king mobility in multiple losses" (`0e8ad40e`). The asymmetric
  weights (own king "Cowardice", enemy king "Aggressiveness", by root colour) were removed: first attempt passed [-3, 1] and was
  reverted on a 40,000-game regression test (2-3 Elo, `ad937d0b`); the second passed and stayed (`adeded29`). King danger without an
  enemy queen (`fed3e752`), then whenever the attacker has a queen's worth of material (`8e98bd61`: "we didn't apply KS in a RR vs. Q
  ending, which causes poor play"). Two SPSA retunes: shelter and storm indexed by file pair, 93 parameters (`32310382`,
  +3.46 ± 2.2 at short control), then every king term together with units four times finer (`25b492ab`, +9.22 ± 3.1 at short control).
- 2015: a score bonus for safe checks outside the danger sum (`9f5b31c2`); rook contact checks out (`55b46ffa`).
- 2016: undefended squares of the extended ring (`e9e5f72c`); "unsafe checks" (`4b9ed656`: checks from squares that are occupied or
  defended, which "will indirectly detect some pins, discovered checks and square vacation"); checks defended only by a queen count as
  safe (`eb20a87c`); attacks on the king's flank, called tropism or close enemies (`1d09ee70`); the lookup table replaced by
  `kingDanger² / 4096` (`01f2466f`, tested as a removal). sf_8 `evaluate_king` shows the form: a sum in units about 100 times finer than
  before, the attacker product capped at 807, the sum squared and divided by 4096, the penalty capped at two bishops.
- 2017: the separate safe-check score removed as "a hack compensating for the fact that checks were mistuned" (`ab4f498b`); queen
  contact checks removed by redefining "safe" to include squares defended only by the king and attacked twice (`ddecdc97`); pieces far
  from their own king are penalised (`9f48e1ec`, later only minors, one value: `1e9397a2`, `3913726d`); both caps removed (`b258b4fe`,
  `b948b037`); king ring limited to 8 squares because it "varies abruptly from eight squares when the king is in g8 to 12 squares when
  it is in g7 [and] may lead to an overestimation of king danger" (`862934d7`); `kingDanger / 16` added to the endgame score
  (`cf893bcd`) and the computation extended down to rook + knight (`c216dcbe`); the mobility difference added to the sum (`33682bfb`).
- 2018: blocked storm priced low (`59d10374`, from a position scored +4.5 that could not be won); ring always 8 squares including the
  corner case (`f0f6da2d`: the engine "would shift the king around on the back rank like g1h1 … because it makes king safety look a
  little better"); pawns count as attackers over the whole ring (`bf01bd07`); all king blockers, not only pinned pieces (`c163c2fc`);
  tropism added to the sum (`ba2a2c34`), removed (`6e66e7aa`), back as a square (`bb58bc21`); squares protected by two pawns leave the
  ring (`9dc6d270`); computed in every position (`69dc5568`).
- 2019: overlapping safe checks counted once, rook before queen before bishop (`3f7ec977`); a knight next to the king lowers danger
  (`65145002`), then a bishop (`9a11a291`), then a count of own attacks on the king's flank (`34681382`), after which the bishop term
  was removed (`87ed9fac`); the penalty applies only above 100 because below that the linear endgame part exceeded the squared
  middlegame part (`ab4b94e1`); the blocked-storm penalty gets an endgame half (`5f4d44fd`).

**Final form (sf_11 `evaluate.cpp` `king`, `pawns.cpp` `evaluate_shelter`).**
`kingDanger = attackers × weight + 185 × weak ring squares + 148 × unsafe checks + 98 × king blockers + 69 × ring attacks
+ 3 × flankAttack² / 8 + (enemy mobility − own mobility, middlegame) − 873 if no enemy queen − 100 if a knight defends
− 6 × shelter / 8 − 4 × flank defence + 37`, plus 1080 / 780 / 635 / 790 for a safe rook / queen / bishop / knight check.
If above 100: middlegame −kingDanger² / 4096, endgame −kingDanger / 16. Outside the sum: pawnless flank S(17, 95), flank attacks S(8, 0).

**What it was worth.** No single step is measured above +9. The steps with figures are the 2010 check bonuses (+8, +5) and the two
2014 retunes (+3.5, +9.2 at short control). Everything else is "passed".

### 3.2 Threats

- **First version** was not a term: enemy pieces attacked by a piece counted twice in its mobility (`cff9ff21`, +15 in 999 games),
  unless defended by a pawn (`3713bb26`). One month later a table `ThreatBonus[attacker][victim]` plus `ThreatenedByPawnPenalty[victim]`
  replaced it (`b3868562`, +11 in 956 games; tuned after 39,089 games, `d9b920ac`). In sf_2.3 `evaluate_threats` a victim counts only
  if it is not defended by a pawn.
- 2010: a non-linear version (more for several threats and for the side to move) gained +3 in 999 games and was reverted: "added
  complexity … could even scale worse with longer TC" (`0c5e89e3`).
- 2012-2014: undefended minors (+5 ± 3.7, `3c6a4bfb`); table reduced to minor or major attacker (`26689d8c`); hanging pieces
  (`d3ffd0ff`), then undefended minors removed (`a3c8c4b7`); minors attacking pawn-defended pieces (`6b354305`); king attacking a pawn,
  then any piece, in the endgame (`2eec7103`, `4b926f22`); the best single threat (`8d62ece9`), ten days later every threat summed with
  SPSA values (`0608d6aa`).
- 2015: safe pawn pushes that attack a piece (`18b08096`); threats by hanging pawns reduced (`63500274`); threats by the queen removed,
  "seem to be worthless" (`540b49a1`); midgame weight +37% (`5a42427c`).
- 2016-2018: loose enemies in and out (`24dac5cc`, `faedcf08`); bonus by rank of the victim (`e7289465`, removed 2019 `abd4400c`);
  "weak" redefined as not strongly protected, where strongly protected = by a pawn, or by two pieces and not attacked twice
  (`8f7e032b`, 120,995 long games to pass); safe slider attacks on the queen (`a87a1005`, passed in 8,629 and 7,093 games), knight
  attacks on the queen one move ahead (`6d8f583a`), sliders likewise (`1093047e`); connectivity S(2, 2) in and out (`5dc381a5`,
  `41bc0d56`); overload in (`759d129e`) and out, its job given to "hanging" for weak pieces attacked twice (`79e3710f`); restricted
  piece S(7, 7) for squares the enemy attacks that we also attack and that are not strongly protected (`39257509`).
- **Final form (sf_11 `evaluate.cpp` `threats`, constants):** ThreatByMinor[victim], ThreatByRook[victim], ThreatByKing, Hanging,
  RestrictedPiece, ThreatBySafePawn S(173, 94), ThreatByPawnPush, KnightOnQueen, SliderOnQueen.
- **A contributor's reasoning on why large threat bonuses fail** (`d5e3e7d2`): the quiescence search has already tried the good
  captures, so a leaf with a hanging piece is one where the capture did not work; "huge bonuses for possible captures in the
  evaluation … don't tend to work. Such things are best left to the search".

### 3.3 Mobility and its area

- **sf_1.4** (`evaluate_mobility`): squares attacked that are not occupied by own pieces; bishops x-ray through queens, rooks through
  queens and rooks. No exclusion of squares attacked by pawns.
- By sf_2.3 the area is `~(enemy pawn attacks | own pieces)` (sf_2.3 `evaluate_pieces_of_color`; the commit is not in the filtered
  log). 2011: values raised by CLOP against three engines, -1 ± 4.3 in self-play (`36cc2147`).
- 2013: "only consider pawns and the king as restricting" (`73232317`, no number): own pieces no longer block. Pinned pieces move only
  along the pin (`13d1f0ae`, passed although it cost 3.5% speed; made exact in `091aff04`).
- 2014: queen mobility restricted to squares not attacked by minors or rooks (`5c75455c`), later simplified (`0553b468`); a low-mobility
  penalty added then folded into the tables (`8863afeb`, `0510112f`).
- 2015: two SPSA retunes (+4.13 ± 2.2, +3.40 ± 2.2: `a4b98a05`, `966bc477`). Area change: own pawns that are not blocked and stand on
  rank 4 or higher are in the area (`4a6d59c6`). That commit reports its own ablation: removing both conditions failed, "rank 3 and
  above" failed.
- 2018: the own queen leaves the area of minors (`04a228f9`), then of all pieces (`45072612`). 2017: x-ray through enemy queens too
  (`7d4d3a2c`, LTC 1.20 [-0.27, 2.55]). 2019: king blockers leave the area (`764b9add`, "tried a couple of times by now but now it passed").
- **Final form (sf_11 `initialize`)**: area = all squares except own king, own queen, own blocked or low pawns, king blockers and
  squares attacked by enemy pawns. Tables concave, per piece, middlegame and endgame.

### 3.4 Passed pawns

- **sf_1.4** (`evaluate_passed_pawns`): middlegame `20 × r(r−1)`, endgame `10 + 10 r²`; enemy king distance ×6, own king ×3 and ×1 to
  the next square, each times `r(r−1)`; free path graded 17 / 15 / 13 / 8; +r × 20 if a pawn stands beside it; rook pawns ±25% by enemy
  material; and exact logic for unstoppable pawns including which side queens first.
- 2010-2011: unstoppable logic out (-2, `b6ba5f7f`) and back in a careful form (+3 ± 2.7, `8a858aea`); bonus for no own piece in the
  path removed (`a40ded28`); weights by CLOP (`b56a098c`).
- 2013: stepped rank function and a middlegame part (`653c0527`); values by simulated annealing at 15 s (`d8b266af`); rook behind a
  passer (`4b9e3385`, "one of the longest tests to pass"; removed 2014 with all rook-passer rules, `fe23f270`, 106,327 long games);
  more bonus with more pieces (`fc17d0de`); unstoppable replaced by "a statistically based one … leaving to the search to sort out the
  details" (`af750bd2`).
- 2014-2016: supporting pawns removed (`619d66b7`); bonus when own pieces block (`a9b8e8b9`); values retuned (`f4ace94f`); a file
  table (`83e19fbe`); bonus for attacking the path of an enemy passer (`344616e9`, later reduced to blockers on the path `f0a7bed6`).
- 2017-2019: candidate passers defined from levers and support (`471f7a1b`, `d5e3e7d2`, `53d197b8`); king distance capped at 5
  (`0a5b03af`); a doubled pawn can be passed (`f1088c98`); a pawn sacrifice that creates a passer (`69ec09bd`); the path grade `k`
  simplified to four cases (`434b2c72`), enemy pieces no longer make squares unsafe unless they attack them (`fd96cba6`), rooks and
  queens count through other pieces (`bf6b647a`); the rank factor made linear (`a0360cc2`); more for a path whose neighbours are free
  (`37ffacf2`); file table replaced by a linear term (`9dc57b66`); king ratio 19 : 8 (`f0047ce0`).
- **Final form (sf_11 `passed`)**: `PassedRank[r]`; from rank 4 with `w = 5r − 13`: endgame `(min(enemy king dist, 5) × 19/4 −
  min(own king dist, 5) × 2) × w`, minus own king distance to the second square; if the next square is empty `k × w` in both phases
  with k = 35 / 20 / 9 / 0 by where the unsafe squares are, +5 if the next square is defended; halved if not passed after one step or
  the next square holds a pawn; minus `PassedFile × distance from the edge`.
- Unstoppable pawns ended as nothing at all: last form "a small bonus when the opponent has no pieces left" (`e3a8b8bc`), then gone
  (not in sf_11 `passed`).

### 3.5 Pawn structure

- **sf_1.4 `pawns.cpp`**: doubled, isolated, backward by file (isolated and backward cost half as much again when no enemy pawn stands on
  the file), chain bonus by file, candidate by rank, and two 64-entry storm tables with lever bonuses.
- 2013 (sf_dd): chain bonus by rank (`25cb851f`), then by formula (`e8f9447b`). 2014: unsupported pawn (`e7362dae`); doubled by distance
  (`45973245`); lever by rank (`2312c267`, removed 2018 `2e113885`); candidate merged into connected (`069073ea`: "these two notions are
  very correlated"). 2015: centre bind (`e1185700`, into PSQT 2016 `aa31f7f0`); safe pawn pushes (`a8f9c7a7`, out after six months
  `69a1a808`); mobile phalanx (`2f465927`); pawns supported twice (`fce79929`).
- 2016-2019, mostly removal: isolated, backward and doubled lose their file tables and conditions (`2694ef23`, `29b5842d`, `16c603ce`,
  `ab0f4c03`, `cb4bda0f`, `6634f41a`); "unsupported" penalty turned into a "supported" bonus because 85% of pawns are unsupported, so
  the penalty was really part of the pawn's value (`b24bd762`); weak unopposed pawns scored only if the enemy has a rook or queen
  (`043a469f`), then without that condition (`5935daf8`); weak lever S(0, 56) for an unsupported pawn attacked by two pawns
  (`d889bb47` → `82d66f6b` → `d980d7c0`).
- **Final form (sf_11 `pawns.cpp` `evaluate`)**: connected `Connected[rank] × (2 + phalanx − opposed) + 21 × supporters`, endgame part
  scaled by rank; else isolated S(5, 15) or backward S(9, 24), each + WeakUnopposed S(13, 27) if no enemy pawn in front; doubled
  S(11, 56) and weak lever S(0, 56) only if unsupported. Compare sf_5: isolated up to S(60, 52), backward up to S(49, 46). The
  middlegame penalties fell by a factor of five to ten as PSQT and connected took over (inference from the two source trees).

### 3.6 Space

- sf_1.4 `evaluate_space`: safe squares on the four centre files, ranks 2-4, squares behind own pawns twice, weight = (number of
  minors)², middlegame only.
- 2016: formula simplified (`8abb9845`), bonus capped at 16 squares (`3d10cfcd`), weight reduced by open files because "opening a file
  often helps [the cramped side] to exchange pieces" (`d37dfe9a`). 2017: cap removed and bonus raised in one step; "an attempt to only
  increase the bonus passed STC but failed LTC" (`06175c60`). 2018-2019: conditions removed one by one (`62619fa2`, `eb077755`,
  `a8abba0b`, `3ec362e4`); a malus for attacked squares (`dab66631`).
- **Final form (sf_11 `space`)**: only if total non-pawn material ≥ 12222; `bonus = safe squares + safe squares behind own pawns not
  attacked by the enemy`; score = `bonus × (own piece count − 1)² / 16`, middlegame only.

### 3.7 Initiative / complexity, and scale factors

- **Scale factors in sf_1.4**: per-material functions (KBPK, KQKRP, KPsK, KPKP, KNPK, KRPKR, KBPKB, KBPPKB, KBPKN, KRPPKRP: sf_1.4
  `material.cpp`), a pawnless table 6 / 12 / 32 of 64 by bishop count, opposite bishops 8 / 32 / 50 (sf_1.4 `do_evaluate`).
- 2014: scale when the stronger side has one pawn (`153309e2`); KmmKm and the pawnless table replaced by one drawish factor
  (`df201175`, 0.00 ± 2.1 and +0.77 ± 1.9); pawns on one or two adjacent files (`6c9f4cf3`, no number).
- 2015: **endgame score scaled by the stronger side's pawn count** (`660c38f7`, passed [0, 5] in 9,994 and 11,240 games). In sf_8
  `evaluate_scale_factor` it applies only if `|eg| ≤ bishop`, pawns ≤ 2 and the weaker king is not in front: `37 + 7 × pawns` of 64.
  2018: the restriction on the score removed (`213166ba`), opposite bishops with other pieces use slope 2 (`9d219c07`, four slopes
  tested), opposite bishops alone depend on passed pawns (`0fa957cf`, removed again `1fdf1f1f`).
- 2015: **initiative** (`7ea5659c`, passed [0, 5] in 14,563 and 14,363 games): `8 × (asymmetry + king file distance − king rank
  distance − 15) + 12 × pawns`, added to the endgame score with the sign of that score, never more than the score itself can pay
  (sf_8 `evaluate_initiative`: "the endgame score will never be divided by more than two"). Later: both flanks (`eefbe967`), passed
  pawns in the asymmetry count (`7a03450b`), pure pawn endings (`840605c1`), outflanking weight (`34321fcc`), asymmetry reduced to the
  passed-pawn count (`7133598a`), almost unwinnable (`8aecf269`), a middlegame share (`843a6c43`), king infiltration (`de4e1cb8`).
- 2019: scale factor reduced by `(rule50 − 12) / 4` (`7b064752`).
- **Final form (sf_11 `initiative`, `scale_factor`)**: `complexity = 9 × passed + 11 × pawns + 9 × outflanking + 12 × infiltration
  + 21 × pawns on both flanks + 51 × no pieces − 43 × almost unwinnable − 100`. Endgame: add `sign(eg) × max(complexity, −|eg|)`.
  Middlegame: add `sign(mg) × max(min(complexity + 50, 0), −|mg|)`, so the middlegame part can only shrink the score. Scale factor:
  opposite bishops alone 22 / 64; otherwise `min(sf, 36 + 7 × strong side's pawns)` (2 per pawn with opposite bishops); then minus
  `(rule50 − 12) / 4`.

### 3.8 Material and imbalance

- sf_1.4 `material.cpp`: bishop pair, knights by pawn count and redundant majors after Kaufman's paper, as separate rules.
- 2009: second-degree polynomial over piece counts, own and enemy (`044ad593`; +13 in 999 games; values "after 40,000 games" of the
  tuning branch; values after 100,000 games were not better and were reverted, `00eab733`).
- 2013: parameters shown redundant and removed (`53c04c04`, `52ae0efc`, `3ed86ed3`). 2014: queen against three minors (`299afcd8`),
  folded into the tables (`8bfb53ef`). 2016: linear part removed, piece values adjusted (`7f2eb10e`). 2017-2018: three side tables
  added and each removed within months by adjusting the quadratic table (pawn count `c076216a` → `03a9b3bd`; queen-minors `c8e5384c` →
  `83e829c9`; non-linear pawn count `41cc4eb9` → `4d22d3e5` two days later).
- **Final form (sf_11 `material.cpp`)**: `QuadraticOurs` and `QuadraticTheirs` over bishop pair, pawn, knight, bishop, rook, queen.

### 3.9 Piece-square tables

- Tuned by hand until 2013 (pawn table `d0bc9518`; king `1fee23a5`; knight `be61edbd`). SPSA from 2014 (bishop, 49,000 iterations,
  `77341f67`; pawns +4.77 ± 2.2 `50182f11`; all tables, passed the long test only after 282,710 games, `411e704f`). A "custom tuner"
  in 2017 (`973ede00`, no test in the message).
- The tables absorbed terms: king exposed (`71440cf7`), rook on 7th (`3705559f`), centre bind (`aa31f7f0`), part of doubled pawns
  (`16c603ce`), part of rook on pawn (`28dcd700`).
- 2018: the pawn table became a full 8×8, not mirrored (`883367d2`); the author expected little from doing the same for other pieces.
- A PSQT tuned against an older base failed a regression test against the current one and was reverted: "there might be some unknown
  interactions between the PSQT tables" (`9f312c80`).

### 3.10 Endgame knowledge

- Added: KXK stalemate (`03473399`), KQKP (`cee63365`), KBPsK, KRPKB, KQKRPs fixes (2013), KNN v KP (`badb2aca`, 2019: +105 =868 −27
  from random positions of that ending, against master).
- Removed: KBBKN (`3d58092e`: wins take more than 50 moves, "better to retire and allow the search to work out the endgame"), KmmKm
  (`df201175`), KBPKB with opposite bishops reduced to "always 0" after a tablebase check (`d9cac9a4`).
- Tempo is not added to draw scores from endgame functions (`9cae6e66`, `29bc1283`: passed [0, 4] at long control in 156,613 games;
  "more nodes being evaluated as VALUE_DRAW … more opportunities for cut-offs").

### 3.11 Lazy evaluation, grain, tempo

- Grain (rounding of the score): 4 → 8 gained +11 / +13 in about 1,000 games each (`a7cb05b1`, 2009); 8 → 4 in a combo (`d4a02b13`,
  2013); removed at +2.98 ± 2.2 at 60 s and +2.50 ± 2.6 at 120 s (`45dbd9cd`, 2014: "seems useless at long TC").
- Lazy evaluation: absent from sf_1.4 to sf_8 in the code read (sf_1.4 has a `quick_evaluate` of material and PSQT only,
  retired in `000a975e`). Introduced 2017 (`de02768a`, passed [0, 5]): after material, PSQT,
  imbalance and pawns, return early if the score is far from zero. Simplified to `|mg + eg| / 2 > 1500` (`cf4a38e0`). 2019: threshold
  `1400 + non-pawn material / 64` (`3edf0e6b`). sf_11 `value`.
- Evaluation made independent of the path (`f6981b13`): search derived the score after a null move as the negated score plus twice
  the tempo, which was wrong for lazy and specialised evaluations that carried no tempo; now the tempo is always added.

---

## 4. Taken out, undone or simplified

"Life" is from the commit that added it to the commit that removed it; "pre-2009" means it is in sf_1.4 and came from Glaurung.

| what | in | out | life | stated reason | came back? |
|---|---|---|---|---|---|
| attacked pieces counted twice in mobility | 2009-09 `cff9ff21` | 2009-10 `b3868562` | 1 month | "obsoleted as redundant" by the threat table | as threats |
| mate-threat detection in the evaluation | pre-2009 | 2010-05 `e0e4bdc9` | | "complex, obscure and useless code"; -1 in 999 games | no |
| discovered checks in king danger | pre-2009 | 2010-05 `0d207ec2` | | "does not help and it slows down"; +0 | indirectly: unsafe checks 2016, king blockers 2018 |
| non-linear threats | 2010-05 `66b75171` | 2010-05 `0c5e89e3` | 1 day | +3 in 999 games, complexity, might scale worse | summing every threat, 2014 `0608d6aa` |
| PSQT from a fit to depth-8 search | 2010-03 `b24a2dfc` | 2010-07 `21de03fa` | 4 months | +6 at 5 s a game, -6 at 1 minute | no; SPSA in games from 2014 |
| exact unstoppable-pawn logic | pre-2009 | 2010-08 `b6ba5f7f` | | 100 lines for -2 Elo | 2010-11 careful form (+3 ± 2.7) → 2013 statistical → 2017 gone |
| trapped bishop on a7/h7 | pre-2009 | 2010-08 `421867ea` | | "dubious and ad-hoc"; +1 ± 3.2 | only the Chess960 corner case (`d5f2e32b`) |
| pawn storm for opposite castling | pre-2009 | 2010-09 `fa2478a8` | | "almost useless"; -2 ± 3.2 | 2012 as shelter + storm per king square (`374c9e6b`) |
| weighted backward pawns | 2010-07 `26a8b844` | 2010-07 `5c3aeae5` | 3 days | +3 "easily in error bar", complexity | 2015-2018 backward was redefined several times |
| undefended rook | 2012-03 `f41a21fe` | 2012-04 `f30f3847` | 2 weeks | -1 in 16,000 games | no |
| evaluation cache | 2012 | 2012-12 `3cf64717` | | -9; the earlier +18 was a test-framework bug | no |
| pin bonus | 2012-02 `cf0561d3` | 2013-12 `9b1d5944` (bishop pins; the rest seems to have gone in 2013-01 in commits without messages: inference) | 22 months | 0.03 ± 2.7 at long control | pinned mobility 2013, pins in king danger 2014, weak queen 2016 |
| king "eval margin" fed to futility pruning | pre-2009 | 2013-11 `eed508b4` | | 0.82 ± 2.1 and 0.59 ± 2.0 without it; frees 16 bits in the table entry | no |
| grain size | pre-2009 | 2014-01 `45dbd9cd` | | removal gained +2.98 ± 2.2 at 60 s | no |
| KBBKN function | 2013-09 `9ff594c3` | 2014-01 `3d58092e` | 4 months | not a known win within 50 moves | no |
| KmmKm function, pawnless scale table | pre-2009 | 2014-01 `df201175` | | one drawish factor does the same | no |
| king-exposed table | (not in the log) | 2013-12 `71440cf7` | | merged into the king PSQT; passed quickly | no |
| queen on 7th, queen on pawn | pre-2009 / 2012 | 2014-04 `be641e88` | | "easier to manoeuvre a queen … let the search do its job" | no |
| rook on 7th | pre-2009 | 2014-04 `3705559f` | | merged into PSQT | no |
| rook behind passer and all rook-passer rules | 2013-08 `4b9e3385` | 2014-04 `fe23f270` | 8 months | [-3, 1] after 106,327 long games | partly: rooks and queens behind the pawn in the path grade |
| knight penalty when the enemy has few pawns | 2013-10 `f011a5af` | 2014-04 `6579a65b` | 6 months | removal passed | no |
| passer supported by pawns | pre-2009 | 2014-04 `619d66b7` | | removal passed | connected bonus covers it (inference) |
| undefended minors | 2012-03 `3c6a4bfb` | 2014-05 `a3c8c4b7` | 26 months | removal passed, two weeks after "hanging" came in | loose enemies 2016, out 2017 |
| stalemate detection in the evaluation | 2014-05 `9e8bf823` | 2014-05 `145d2931` | 1 day | slowdown failed [-3, 1] | no |
| asymmetric king weights by root colour | pre-2009 | 2014-06 `adeded29` | | simpler; evaluation no longer recomputed after a null move | contempt in the score, 2017 |
| file span of pawns | 2013-12 `cf0a2a26` | 2014-11 `d3091971` | 11 months | "it is useless"; one week after it had been retuned with a pass | pawns on both flanks, 2017 |
| candidate-passer table | pre-2009 | 2014-10 `069073ea` | | "very correlated" with connected | candidate passers defined inside the passer set, 2017 |
| safe pawn pushes | 2015-02 `a8f9c7a7` | 2015-08 `69a1a808` | 6 months | "possibly due to recent changes to MobilityArea and Connected" | no |
| threats by the queen | 2009 | 2015-10 `540b49a1` | 6 years | "seem to be worthless" | no (threats on the queen came instead) |
| rook contact checks | 2010-09 | 2015-10 `55b46ffa` | 5 years | removal passed | inside unsafe checks, 2016 |
| centre bind | 2015-02 `e1185700` | 2016-01 `aa31f7f0` | 11 months | compensated in PSQT | no |
| the UCI weight layer | pre-2009 | 2016-02 `56dd58e6` | | folded into the terms | no |
| file tables for isolated, backward, doubled | pre-2009 | 2016 `2694ef23`, `16c603ce` | | removal passed, PSQT compensation | no |
| king-danger lookup table | pre-2009 | 2016-09 `01f2466f` | | a square does the same, no memory access | no |
| pawn span in the scale factor | 2014 | 2016-08 `9585f8ef` | 2 years | pawn count does the same | no |
| linear imbalance coefficients | 2009 | 2016-08 `7f2eb10e` | 7 years | compensated in piece values | no |
| stonewall malus | (not in the log) | 2016-09 `0162fb83` | | removal passed | no |
| safe-check score outside the danger sum | 2015-10 `9f5b31c2` | 2016-12 `ab4f498b` | 14 months | "a hack … compensating for mistuned checks" | no |
| unstoppable bonus (pawn endings) | 2013-09 | 2017-01 `e3a8b8bc` | | folded into passers | no |
| queen contact checks | pre-2009 | 2017-01 `ddecdc97` | | a wider "safe" does the same | no |
| loose enemies | 2016-03 `24dac5cc` | 2017-02 `faedcf08` | 11 months | removal passed (148,343 long games) | connectivity 2018 |
| pawn-count imbalance table | 2017-03 `c076216a` | 2017-11 `03a9b3bd` | 8 months | removal passed | tried again 2018, lasted two days |
| queen-minors imbalance table | 2017-07 `c8e5384c` | 2017-12 `83e829c9` | 5 months | compensated in the quadratic table | no |
| threat by hanging pawn | 2015-03 | 2018-01 `66ce8ad5` | 3 years | (no message) | no |
| lever bonus | 2014-06 `2312c267` | 2018-01 `2e113885` | 3.5 years | removal passed | weak lever (a penalty, other side), 2019 |
| connectivity | 2018-03 `5dc381a5` | 2018-07 `41bc0d56` | 4 months | "strange interaction" with overload: "pick one or the other" | no |
| king protector for rooks and queens | 2017-02 | 2018-06 `1e9397a2` | 16 months | tuning drove them to almost nothing | no |
| pawns on both flanks | 2017-02 `eefbe967` | 2018-08 `e846a930` | 18 months | removal passed | three days later `2bfaf454` |
| tropism inside king danger (linear) | 2018-07 `ba2a2c34` | 2018-11 `6e66e7aa` | 4 months | tuning drove it down | same day, squared `bb58bc21` |
| overload | 2018-04 `759d129e` | 2018-12 `79e3710f` | 8 months | "hanging" extended to weak pieces attacked twice | no |
| threat by rank, pinned-pawn threat | 2016-11 `e7289465`, 2018-07 `a4eda305` | 2018-09 `0370077c`, 2019-09 `abd4400c` | 3 years | removal passed | no |
| outpost tables by piece and support | 2009 | 2019 `3c92f849`, `09caea5c`, `23a02298` | | one value; only pawn-protected squares; none for a bishop that can only reach one | rank-based table for five days (`a1319751` → `37698b03`) |
| rook on pawn | 2012-09 `fdbe8006` | 2019-09 `28dcd700` | 7 years | "overlapping with a few other parameters"; passed only after an SPSA retune of rook terms | no |
| bishop defender in king danger | 2019-04 `9a11a291` | 2019-11 `87ed9fac` | 7 months | covered by king flank defenders | no |
| passed-file table, quadratic rank factor, half of the path grades | 2015-2018 | 2019 `9dc57b66`, `a0360cc2`, `434b2c72` | | linear forms do the same | no |

**What made things redundant, when the message says.** (1) A broader term arrived: threats over the mobility double count, hanging over
undefended minors, king flank defenders over the bishop defender, connected over candidates and supported passers. (2) The PSQT was
retuned to carry it: king exposed, rook on 7th, centre bind, doubled-pawn file table, part of rook on pawn. (3) Search: queen on 7th,
unstoppable pawns, KBBKN, rook-passer rules; the messages say "let the search do its job" without measuring search depth. (4) The term
was a patch over a mistuned neighbour: safe-check score, queen contact checks. (5) Tuning drove the value toward zero: king protector
for majors, tropism, the second ThreatByKing value (`0f480957`).

**Against the pattern.** Several removals were not neutral in fact: symmetric king safety passed [-3, 1] twice and lost 2-3 Elo on a
40,000-game regression test (`ad937d0b`); "PawnsOnBothFlanks" was removed on a pass and restored three days later on another pass. A
contributor's worry recorded in `be641e88`: grouping removals in one test is safer than testing each, because each [-3, 1] pass may
hide a loss of 1 Elo.

---

## 5. Worked only after something else

Ordered by how well the log supports the link.

1. **A linear term had to leave before its squared form could pass (stated).** Tropism in king danger: linear version removed
   (`6e66e7aa`, 2018-11-24, passed [-3, 1]); squared version passed [0, 5] at both controls the same day (`bb58bc21`). One year later
   the author of the removal writes that the squared term "would not have passed without the simplification" (`87ed9fac`). The squared
   author adds that a "tropism difference term passed STC 6 times but failed LTC all the time" before (`bb58bc21`).
2. **King flank defenders → the bishop defender became removable → the linear flank-attack share became removable (stated).**
   `34681382` (2019-11-16) → `87ed9fac` (2019-11-23; earlier attempts to raise the bishop term had "all failed STC with significantly
   negative scores") → `df340a83` (2019-11-26).
3. **King danger in the endgame score → check analysis later in the game (stated).** `cf893bcd` adds `kingDanger / 16` to the endgame
   score; `c216dcbe` the same day: "the previous patch has added a fraction of the king danger score to the endgame score … so it seems
   natural to perform the king danger computation later in the endgame". Both passed [0, 5] quickly (31,293 and 14,234 long games).
   Two years later the linear endgame part forced a threshold: below 100 it was larger than the squared middlegame part (`ab4b94e1`).
4. **A removal passed only after a retune of the neighbours (stated).** Rook on pawn: "some long STC greens but red LTC"; then a local
   SPSA of rook PSQT rows and rook terms, still red at long control; then an SPSA at long control, after which the removal passed both
   (`28dcd700`). Non-linear pawn count: replacing it with guessed values passed short and failed long; SPSA values for the quadratic
   diagonal and the pawn value passed both (`4d22d3e5`).
5. **Two changes that fail apart pass together (stated).** "These two simplifications appear to be affecting and/or offsetting each
   other. Neither can be removed independently, but in combination they pass" (`13d06edb`, passed pawns). Space: "an attempt to only
   increase the bonus passed STC but failed LTC, and an attempt to remove the cap without increasing the bonus … will probably fail";
   both together passed (`06175c60`). Ten "combo" commits join tweaks that each ended just short (`d4a02b13`, `0915f858`, `3cc47edf`,
   `328d314f`, `d5b24ad7`, `b5581b77`, `489357d7`, `4a0db9ea`, `31ac538f`, `474d1335`). Caution: combining near-misses selects for
   lucky halves, and the log cannot show how many combos failed.
6. **A failed removal as a tuning signal (stated).** "Whenever we have a passed evaluation simplification, we should consider the
   possibility that the master bonus has become slightly out of tune" (`e12fc10b`, hinder passed pawn: value doubled, passed [0, 4]).
   Tropism weight: a removal "passed STC but failed LTC. This was an indirect sign that maybe the tropism factor was slightly untuned",
   1/4 → 5/16 passed (`ff97a9fd`).
7. **A table tuned against an old base fails on the new one (stated).** Rook PSQT tuned before the other tables changed: failed
   [-3, 1] against current master and was reverted (`9f312c80`).
8. **A term became unnecessary after its neighbours changed (the author's guess).** Safe pawn pushes: "possibly due to recent changes
   to MobilityArea and other changes to Connected" (`69a1a808`).
9. **Asymmetry counting passed pawns → retune passers (announced, weak evidence).** `7a03450b`: "Stockfish will now evaluate more
   positions with passed pawns, so tuning the passed pawns values may bring Elo". A passed-pawn retune is part of a combo 18 days
   earlier (`917fe69f`) and of the SPSA session three months later (`fc0a1f37`); the log does not isolate the effect.
10. **Three king-safety changes → retune asked for (announced).** `9dc6d270`: "third king safety patch in recent times so we
    probably need retuning"; `69dc5568`: "next step will be to tune all the king danger terms once more". I found no single retune
    commit that answers this; the values moved in small tests during 2019.
11. **Evaluation change that search depended on.** King danger was added to the futility margin from sf_1.4 on; halving that margin
    passed and was reverted on outside evidence (`4b3a0fda`, `b0fd2b6b`: "a 16 elo drop" on a rating list); removing margin and gains
    together was equal in 40,000 games at each control (`eed508b4`). Symmetric king safety let search skip the evaluation after a
    null move (`adeded29`). No commit in the filtered evaluation log retunes a search margin because of an evaluation change, except
    combos that mix both (`31ac538f`, `489357d7`, `5a7827d5`). Whether margins were retuned in separate commits is the search
    reader's question.

**What the log does not show.** I found no case of "term B was tested, failed, A was added, B was retested unchanged and passed" with
both tests quoted. The nearest are item 1 and "exclude king blockers from the mobility area … tried a couple of times by now but now it
passed" (`764b9add`), with no reason given. Most dependencies are told by the authors after the fact.

---

## 6. Tried more than once

| idea | attempts | what differed in the one that stayed |
|---|---|---|
| unstoppable pawns | exact race logic (to 2010) · careful form avoiding false positives (2010, +3 ± 2.7) · bonus by the most advanced pawn (2013, +1.08 ± 2.0) · simplified 2014, 2016 · "small bonus when the opponent has no pieces" (2017) · nothing | none stayed; each step was simpler. The 2013 message: "leaving to the search to sort out the details" |
| pawn storm | tables for opposite castling (out 2010) · shelter and storm per king square (2012) · rank tables (2013) · by file pair with SPSA (2014) · consolidated (2018) | computed relative to the king's actual file and cached with the pawns, not a bonus for the attacker by castling side |
| symmetric king safety | 2014-05 (reverted, -2 to -3 on regression) · 2014-06 (stayed) | the second also changed search to reuse the evaluation after a null move and was checked against SF DD (`adeded29`); the eval diff is larger (40 lines against 21). What exactly differed in the evaluation I did not read |
| safe checks ×4 | passed · reverted · re-added (2013-10) | nothing; the revert was caution, the re-add was a 40,000-game check |
| protecting or attacking loose pieces | undefended minors 2012 · undefended rook 2012 (failed) · loose enemies 2016 · connectivity 2018 · overload 2018 | none stayed. "Hanging" (attacked and undefended, or weak and attacked twice) did |
| "all pawns on one flank is drawish" | file span bonus 2013 (out 2014) · scale factor for one or two files 2014 · pawn span in scale factor (out 2016) · both-flanks term in initiative 2017 (out and back 2018) · almost unwinnable 2019 | the survivors live inside the initiative sum and can only take away as much as the score has |
| pins | pin bonus 2012 · bishop pins only 2013 · pinned mobility 2013 · pinned piece adds king danger 2014 · weak queen 2016 · all king blockers 2018 · blockers out of the mobility area 2019 | pins as input to other terms (mobility, king danger), not as a bonus for the pinner |
| king danger outside the middlegame | queenless 2014 · "later in the endgame" 2014 · endgame share + rook-and-knight limit 2017 · always 2018 | each step kept the previous; none was undone |
| tropism / flank attacks | score term 2016 · inside danger, linear 2018 · removed · squared 2018 · weight 1/4 → 5/16 → 6/16 2019 · linear share out 2019 | the squared form inside the danger sum, plus a small linear score outside |
| king ring size | 12 squares when the king is on the 2nd rank (to 2017) · 8 squares · always 8 including edges (2018) · 3×3 block shifted off the edge (2019) | constant size, so danger does not jump when the king steps |
| candidate passed pawns | rank table in pawns (to 2014) · merged into connected · separate again as half-value passers with lever logic (2017) · widened twice (2018, 2019) | defined by whether levers can be answered, scored at half a passer |
| outposts | square tables (2009) · by support (2015) · reachable (2015) · halves (2017) · one value (2019) · by rank (2019, five days) · averaged | one value, pawn-protected squares only |
| PSQT tuning | fit to depth-8 search 2010 (reverted) · hand tweaks 2013 · SPSA 2014-2019 · asymmetric pawn table 2018 | tuned in games, checked at long control |
| material tuning by long runs | values after 40,000 games kept, after 100,000 games reverted (2009) · piece values at long control 2018 (failed short, passed long twice, `cd732c08`) | the 2018 one was accepted after "an interesting discussion about testing methodology" |
| pawn-count non-linearity | table 2017 (8 months) · massive non-linear tuning 2018 (2 days) | neither; the quadratic matrix absorbed both |
| queen mobility on safe squares | 2014 `5c75455c` · simplified 2017 `0553b468` | the plain area |
| non-linear threats | 2010 bonus by number of threats and side to move (reverted) · 2014 best threat only (10 days) · 2014 sum of all | plain sum |

---

## 7. How they worked

**Testing.**
- 2009 to mid-2010: one or two private machines, 999 games at 1 minute, a +/−/= count and an Elo figure with no error bar. Changes
  were kept on +1 to +15. The authors knew the limit: "we are well below our radar level" (`7eefc1f6`).
- Mid-2010 to 2012: a "russian cluster", 4,000 to 16,000 games, error bars of ± 2.7 to ± 4.2. The first wave of removals belongs to
  this period (three in six weeks, each inside its error bar: `b6ba5f7f`, `421867ea`, `fa2478a8`), with a rule stated in the commit:
  "One hundred lines of code should be compensated by an important ELO increase, otherwise are candidate for removal".
- 2011: tuning against a pool of three other engines with CLOP, kept although self-play showed nothing (`36cc2147`, `b56a098c`).
- From 2013 (fishtest): SPRT at 15 s then 60 s; bounds [-1.5, 4.5] at short and [0, 6] at long control in 2013, [0, 5] or [0, 4] at both from 2014-2015, [0.5, 4.5]
  then [0, 3.5] in 2019, and pentanomial bounds {-1, 3} then {0, 2} at the very end (`de4e1cb8`). Value changes used the tighter
  [0, 4]. Removals: [-3, 1] from 2014-04 (`0ba814b3` is the first in the evaluation log).
- Fixed-length "regression tests" of 40,000 games against the previous release were used to overrule SPRT passes in 2013-2014
  (`67f91bc5`, `ad937d0b`).
- Long control overruled short: several commits failed or stalled at short control and were committed on a long-control pass
  (`e9e5f72c`, `eb20a87c`, `eefbe967`, `5ce63058`, `cd732c08`, `843a6c43`, `82d66f6b`). Reasons given: king safety and scaling terms
  behave differently with depth; a slowdown costs less at long control (`69dc5568`).
- Opening books for tests are named twice (`8e98bd61`: "8moves_v3", "2moves_v1"); a king-safety retune used "a custom book" (`a4b98a05`).

**Tuning.**
- 2009: a "tuning branch" playing 40,000 to 100,000 games for material (method not named in the log). Longer was not better:
  100,000-game values were reverted for the 40,000-game ones (`00eab733`).
- 2010: threats "after ~30k iterations" (`6c0b2f50`); the depth-8 fit for PSQT, reverted.
- 2011-2013: CLOP. 2013: simulated annealing at 15 s for passers (`d8b266af`).
- 2014-01: first SPSA in this log (bishop table, 49,000 iterations, `77341f67`). 2014-12: king safety, 93 parameters, tuned at long
  control (`32310382`). 2015: mobility, outposts, pawn table, all tables, passers, shelter, threats, weights: about a dozen tuning commits in
  the sf_7 file. 2018: sessions of 419,000, 505,000, 1 million and 2 million games at 60 s with a node-based clock (`fc0a1f37`,
  `062eb074`, `efd4ca27`, `d2d4e85f`); the 2-million author: "I reached the limit of the fishtest framework … some parameters are
  also correlated to others".
- They never retuned the whole evaluation at once. Every session is one subsystem or one family (king safety; pawns and passers;
  one table). The largest set named is "all king safety related terms" (`25b492ab`).
- Tuned values were edited by hand before testing: passed-rank values forced to increase with rank and file values made symmetric
  (`fc0a1f37`, `062eb074`); "1/6 of the changes of the last tuning session" (`c243cd5f`); "about half the changes of the SPSA tuning
  run" (`3804effb`); "a middle ground" between a short-control and a long-control tune (`3549d98d`); odd values queried afterwards
  ("a strange negative value during a tuning run", `0f480957`; rook table "hard to explain", `8a9c298d`).
- A tune could be used as a probe: castling disabled in a tuning run "to get more hits on the TrappedRook and the king" (`3ef0c3c3`).

**Retune against new terms.** Where both carry numbers they are the same size (section 1). In count, tuning is a growing share:
lines that mention tuning in the filtered files: sf_5 2, sf_6 7, sf_7 18, sf_8 4, sf_9 9, sf_10 45, sf_11 17. The sf_10 year, the
most tuned, ends with "I feel like SF has been tuned to death recently … we need to step away from existing-parameter tunes"
(`b9220630`). In sf_11 new terms return (king defenders, midgame initiative, almost unwinnable, rule-50 scale, weak lever).

**Quiet stretches.** Simplification. The sf_8 file (2016) has more [-3, 1] lines than gain lines (36 against 31). Each removal
comes with the remaining values adjusted by hand or by a small SPSA.

**Notes to successors.** From 2018 most commits end with "How to continue from there?" and list what to retune or try next
(`7a03450b`, `6d8f583a`, `759d129e`, `45072612`, `8aecf269`, …). These are the only place where failed attempts are recorded
regularly.

---

## 8. Unusual

- **Removal with its own statistical test**, run as often as gain tests, by contributors who specialised in it. No other engine I
  know from the reference notes made "does not lose" a first-class test this early (2014).
- **A term that may only take away.** The initiative sum is signed toward the side ahead and capped so it cannot flip the score: at first
  it could take at most half of it (sf_8 `evaluate_initiative`), in sf_11 all of it, and its 2019 middlegame half is clipped to be non-positive (sf_11 `initiative`). It
  prices "how hard is this to win", separately from "who is better".
- **The evaluation as a few shared maps.** By 2017 almost every term is an expression over `attackedBy[colour][piece]`,
  `attackedBy2`, the mobility area, the king ring and king flank. New terms cost one or two bitboard lines, which is why so many could
  be tried, and why they overlap (connectivity against overload, bishop outposts against bishop-pawns: `41bc0d56`, `23a02298`).
- **Mobility difference as an input to king danger** (`33682bfb`), and king blockers removed from the mobility area (`764b9add`):
  terms feed each other instead of being summed side by side.
- **The 50-move counter in the scale factor** (`7b064752`): the score decays while nothing is captured or pushed, which the author
  says also makes the engine "panic a little bit" and change the position when it is ahead and shuffling.
- **Contempt inside the evaluation score** (`be382bb0`, 2017), dynamic by root score (`cb132431`): +121.2 became +154.11 against SF 7 at contempt 40
  (20,000 long games each), while the self-play test was a plain non-regression pass. Not an evaluation term in our sense, but it is how they addressed drifting into drawn endgames
  against weaker opponents.
- **Short-control failures overruled by long-control passes** for exactly the families we care about (king safety, scaling).
- **They removed the weight layer** (`56dd58e6`) and, later, most tables indexed by file or rank, in favour of one value or a short
  formula; the 8×8 pawn table is the one place where they went the other way (`883367d2`).

---

## 9. Against our engine

Our side is from `current/EVAL-V2-CURRENT-CONFIG.md` (§0, §1a, §2) only. No ranking and no recommendation.

| # | what Stockfish had | what we have (section of our document) | status |
|---|---|---|---|
| 1 | King danger computed in every position, with a squared middlegame part and a linear endgame part, threshold 100 (`69dc5568`, `cf893bcd`, `ab4b94e1`) | "SF-shaped zone + x-ray, Hill curve `MAX·u²/(u²+HALF²)`, onset subtracted … No phase gate, deliberately" (§2 shipped) | we have it in another form |
| 2 | A constant-size king ring and flank attack / flank defence counts (`862934d7`, `f0f6da2d`, `1d09ee70`, `34681382`) | tables named KS-B, KFL, KPROT are in the gen 7 fit (§1a); I did not read their definitions | not settled from the sections read |
| 3 | Threat tables by attacker, hanging, king threats, safe pawn and pawn-push threats (section 3.2) | threats shipped at gen 6.4: middlegame 50%, endgame 100%, hanging, king and pawn-target parts, with a tighter reverse-futility margin in the same ship (§1a); parked before that (§2) | we have it |
| 4 | Mobility by concave tables over an area without enemy pawn attacks, own blocked or low pawns, king; pins restrict it (`73232317`, `4a6d59c6`, `13d1f0ae`) | SF11 tables, the same area, `MOB_V2_PIN`, `MOB_V2_EXCL_LOWRANK` (§2 shipped) | we have it |
| 5 | Own queen and king blockers out of the mobility area (`04a228f9`, `45072612`, `764b9add`) | `MOB_V2_EXCL_QUEEN=0`, its one positive reading reversed on re-measurement (§2 parked) | we tried it (queen: null); blockers: not found in the sections read |
| 6 | Space: safe centre squares times (piece count)², middlegame only, only with much material (sf_11 `space`) | built, parked: "SF's quadratic-weight form is HARMFUL at every magnitude; Ethereal's linear form at scale parity is INERT" (§2 parked) | we tried it (harmful / inert) |
| 7 | Initiative / complexity: a signed sum that can only reduce the score in simple positions (sf_11 `initiative`) | winnability class cells `POT_V2_WIN_PAWNEND`, `POT_V2_WIN_ONEMINOR`, `POT_V2_WIN_LONEMINOR` (§0, §1a gen 7.10) | we have it in another form (cells by material class, not a sum over pawns, passers and king positions) |
| 8 | Endgame scale by the stronger side's pawn count, `36 + 7 × pawns` of 64 (`660c38f7`, `213166ba`) | "convertibility scale" listed as not yet built; v1's version was reverted the same day on an unresolved null (§2 not yet built) | we do not have it |
| 9 | Scale-down by the 50-move counter (`7b064752`) | not found in the sections read | we do not have it (as far as those sections show) |
| 10 | Opposite-bishop scale factors 22 / 64, and 2 per pawn with other pieces (sf_11 `scale_factor`) | binary draw classifier, 8 cases, exact KPK, lone minor (§2 shipped, §1a gen 7.10); no graded opposite-bishop factor in the sections read | we have the hard draws; the graded factor not found |
| 11 | Quadratic material imbalance owning the bishop pair (sf_11 `material.cpp`) | "Kaufman cells" in the gen 7 fit (§1a); bishop pair built and parked as "already owned" by PST + mobility (§2 parked) | we have it in another form |
| 12 | Passed pawns: rank table, capped king distances, path grade, half value for candidates (sf_11 `passed`) | "`PassedRank[]` unconditional + additive, rank-gated at the 4th, king distance enemy:ours ≈ 2.4:1, candidate ×50%" (§2 shipped); tables PX in the gen 7 fit | we have it |
| 13 | Weak unopposed pawn and weak lever (`043a469f`, `d980d7c0`) | "weak-unopposed: absent"; "weak-lever: absent … 3.59% firing, pure endgame" (§2 parked) | we do not have it |
| 14 | Lazy evaluation inside the evaluation: early return on material + PSQT + pawns far from zero (`de02768a`, `3edf0e6b`) | lazy evaluation at the stand-pat cut, reverse futility and child futility, records kept across the null move (§1a gen 7.1) | we have it in another form (decided at the search's cut points) |
| 15 | Tuning: SPSA in games, one subsystem at a time, checked at long control (section 7) | one hybrid fit of every table and the piece values on 1.19 M rows, then games (§1a gen 7) | we have it in another form |

Also checked: tempo (theirs a constant, ours parked as "a binary switch on search thresholds", §2 parked); mate drive for bare kings
(theirs KXK functions, ours `MOPUP_V2`, §1a gen 7.2): we have both in some form.

---

## 10. What I could not settle, and what I did not read

**Could not settle.**
- **Which step was worth the most.** After 2012 the log gives pass/fail, not Elo. The few figures (section 1) are short-control
  estimates of retunes. A ranking of king safety against threats against mobility by Elo cannot be made from this material.
- **Why the second symmetric king safety held and the first did not** (`ad937d0b`, `adeded29`). I compared only the size of the two
  diffs, not their content.
- **sf_3 period (2012-09 to 2013-04).** Many commits carry no message body in the filtered file: "Simplify evaluation" and its
  revert (`e83b9075`, `0901e121`), "CLOP tuned" and four follow-ups (`f32f8994` … `d570260a`), "Give a small penalty for bishop for
  each pawn on the same colored square" (`3e4dfb49`), "Slight tweak to king safety" (`0c06b450`). What was tested and how is not in
  the log I read.
- **When squares attacked by enemy pawns left the mobility count.** It is not in sf_1.4 and is in sf_2.3; the commit is not in the
  filtered files (probably marked or classed differently).
- **Where king-exposed and the stonewall malus came from**: both are removed in the log and never added in it.
- **Whether the retunes asked for after the 2018-2019 king-safety changes happened** as one session. I saw only single-value tests.
- **Search margins retuned after evaluation changes**: outside the combos named in section 5 item 11, nothing in the evaluation log.
- **"a 100M fishtest SPSA at LTC"** in `28dcd700`: I quote it as written; whether it means games, nodes or something else is unclear.
- **Our rows 2, 5 (blockers), 9 and 10** in section 9 rest on three sections of one document; our code or other documents may say more.

**Read.**
- All 19 filtered evaluation files, 1.5 to 11. For the second half of sf_10 and all of sf_11 I read every message but with the
  game-count lines and test links stripped, so game counts quoted for those two releases come only from the first half of sf_10.
- Code: sf_1.4 `evaluate.cpp` (main routine, king, passed pawns in full; the rest by outline), `pawns.cpp` (constants and scoring),
  `material.cpp` (by comments). sf_2.3 `evaluate.cpp` (constants, main routine, threats, king, passed pawns), `material.cpp`
  (constants). sf_5 `evaluate.cpp` (constants, king trigger, main routine), `pawns.cpp` (constants), `material.cpp` (constants).
  sf_8 `evaluate.cpp` (constants, init, king, initiative, scale factor, main routine), `pawns.cpp` (constant names). sf_11
  `evaluate.cpp` (constants, king, passed, space, initiative, scale factor, main routine), `pawns.cpp` (scoring, shelter),
  `material.cpp` and `psqt.cpp` (layout only).
- Two `git show --stat` calls (`40f5abba`, `adeded29`).

**Not read.**
- The full per-release logs in `logs\`, and `filtered\search_sf_*.txt` (the search reader's material).
- `endgame.cpp` of any release: endgame functions are described from commit messages and from `material.cpp` only.
- `psqtab.h` / `psqt.cpp` values, the mobility and threat table values, and sf_8 `pawns.cpp` beyond constant names.
- Any release between the five named (sf_3, sf_4, sf_dd, sf_6, sf_7, sf_9, sf_10 source trees).
- Releases after sf_11, and anything before sf_1.4.
- Our reference notes beyond their headings (`sf-evolution-fact-sheets`, `sf-source-evolution-bank`, `sf11_eval_reference`), so some
  final-form detail in section 3 may repeat them.
- Our `SEARCH-V2.md` and `OPTIMIZATION_LOG.md` (section 9 uses `EVAL-V2-CURRENT-CONFIG.md` only).
