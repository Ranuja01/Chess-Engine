# Panel 1: from the histories to us (2026-12-30)

Reader 1 of the panel of `SYNTHESIS-BRIEF.md`. Sections A to D were written from the eight history reports and `WEAK-SPOTS-ACROSS-ENGINES.md`
alone, before any of our own documents was opened; E to G after. A source is a report and its section ("BERSERK §5"); the commit hashes are in
those reports. "(inference)" marks what no report states. **On every number below:** it is the point estimate of a test that stopped when it was
ahead, on the engine of that day. Berserk's own tested gains from 2933 to 3294 sum to "well over 500" for a real 360 (BERSERK §2a), so read each
figure at roughly two thirds, and a figure from an engine far below our level (Reckless 2023, Weiss v0.10, Ethereal 2016) as a rank, not a size.

## A. The road from about 2850 to 3300 with a hand-written evaluation

**Who documents the stretch, and how well.**

| engine | what fixes its place on the scale | the stretch | quality |
| --- | --- | --- | --- |
| Berserk | CCRL 40/15: 2933 (3.2.1), 3131 (4.2.0), 3294 (4.5.1) (BERSERK §2a) | 16 weeks, 151 tested commits, one time control (8+0.08) | the only rated one; no ablation, release matches +94.9 (360 games), +51.2, +43.1 |
| Ethereal | own gauntlet 2838 / 2849 at V8.37 (2017-11); "about 3300 at V11.00" is the reader's memory (ETHEREAL §10) | ten months, about 260 commits | start is measured, end is not; search / eval / tuning split exists for two releases only |
| Weiss | no rating in the log; "v2.0 a little above 3100" is the reader's memory (WEISS §10) | v1.2 to v2.0 is the lower half at best; the rest is 230 commits "after v2.0" | self-play only; +850 summed from v0.7 to v2.0 |
| Stockfish | no rating in either report | its HCE record (2009 to 2020) lies in and above the zone (inference) | by release; before 2013 tests of 1,000 games; ablation tables 2018 and 2020 are far above the zone |
| Texel | per-release gains in its change log (+112, +72, +57, +56, +35), no absolute number | 1.03 to 1.07 | fixed-length tests with honest flat and negative results |
| Koivisto | none | 13 months of HCE, level unknown | search half is poorly described ("test" commits) |
| Reckless | HCE ended near 2616 | not in the zone | useful only for order and rank of search parts (rebuild of 2025, on a network) |

**What Berserk added, in order** (BERSERK §2, §2a; gains as tested at STC, inflated):
- *At 2933 it already had:* TT cut and **the stored score as the node's eval**, reverse futility, null move, LMP by improving, SEE pruning, check
  extension, log LMR, killers / counter move / history, and an evaluation fitted from zero six days earlier (king danger left out of the fit).
- *2933 to 3131:* singular extension with multi-cut (no number), IIR for IID +6.7, ProbCut +5.9, history with gravity +13.3, TT kept between
  moves, draw-score jitter +9.2, the tuner rewritten with analytic gradients and a packed score +25.4, scale by the stronger side's pawns +13.7,
  shelter tables fitted +10.6, passers, pawn hash, Syzygy +8.5.
- *3131 to 3294:* staged picker (four steps, +5 to +9 each) and the next day skip-quiets +18.8; counter-move history +16.5, follow-up +8.0,
  history extension +11.3, depth drop on a root fail high +21.6, reverse futility by improving +12.5; space +14.6, queen-check threats +14.5,
  isolated per file +11.6, lazy eval +10.9 (+4.2 at the long control), eval stored at node entry +5.8, imbalance, king-side PSQT +5.9.

**The split, as far as the evidence goes.**

| part | evidence | what carried it |
| --- | --- | --- |
| **Search** | Ethereal V10.55 + V11.00: summed LTC estimates 181 for search, 34 for new terms, 41 for tunes (ETHEREAL §1.2). Berserk's eleven largest steps: six search, four eval, one tuner (BERSERK §1) | **move-ordering memory and its readers**: bounded history, then counter-move and follow-up history (Berserk +16.5 / +8.0, Ethereal +23.7 / +34.5 and +7.0 / +8.9, Weiss +44.7 / +34.0 and +14.3 / +4.1), then skip-quiets (+18.8, "STC +30"), LMR by history (+14 Weiss), history pruning. Second: SEE and its family (Ethereal; Weiss +18 / +22 and +35.7 / +24.9). Third: singular (Ethereal +6, +3.5, +12.7; Weiss +11.5 / +24.2; Texel +7.0) |
| **Evaluation terms** | no term above about +15 anywhere after the first copy of a standard part (BERSERK §1, WEISS §1, SF-EVAL §1, TEXEL §1) | fitted **tables** beat hand-shaped terms (Texel shelter +15.0, asymmetric PST +11.6; Koivisto king-relative +15.2; Ethereal asymmetric PST +11.8); king safety as one block (Weiss +20.7 / +30.6, Koivisto +9.0); **scale by the leader's pawns** (Berserk +13.7, Koivisto +13.8, Weiss +7.6 then +9.4 on the endgame half) |
| **Evaluation fitting** | first fit: Texel +87 of a +112 release, Weiss +32 / +52, Ethereal 2772 to 2838 (+65), Berserk +25.4 for the rewrite. Later refits +2 to +10 each | a gradient tuner on game results **before** the stretch in every engine but Stockfish; then a refit with nearly every term (Berserk) or after each group (Weiss, Ethereal) |
| **Speed** | staged picker, pawn cache (Weiss +10.1), lazy eval (Berserk, Koivisto +5.1), prefetch, PGO (Berserk +15.6 on test builds) | no engine got more than about +10 from one speed item with a hand-written eval; the +100 speed items are all network inference (TEXEL §1) |
| **Time** | Weiss +57 / +36 and +18.5 / +22.1 early; Berserk rewrite +30.6 (after the stretch); Ethereal "steady earner", removal of rules +11.9; node share +9.9 (Koivisto), +17.6 (Reckless), +11.4 (Weiss 2024) | large and cheap in every log, and the largest regressions too (Berserk +36 and +65 for two bugs, Reckless −8 to −10 for six months unnoticed) |

**Where they agree.** (1) A tester and a tuner come first; nothing in the stretch was hand-valued. (2) Search carries more than terms. (3) Inside
search the gain is ordering memory plus the cuts that read it, not new node-level cuts: ProbCut (+4 to +7; "~10" by Stockfish's ablation),
razoring (0 to +9) and IIR (+5 to +9) are small in every engine. (4) Singular extension arrives inside the stretch in all of them. (5) Eval terms
come as many steps of +2 to +10, each with a refit. (6) King danger stays outside the gradient tuner for years (Berserk never, Weiss never,
Ethereal three years, Stockfish by games only).

**Where they do not.** (1) *Tuning against search:* Texel's 1.03 is three quarters tuning, Ethereal's V10.55 is one tenth. The difference is how
bad the values were before, not the method (inference). (2) *King safety:* the largest term in Weiss, arriving after singular and SEE; in Berserk
present from week 3 and never fitted. (3) *What the stored score as eval is worth:* +10 to +14 as a first add (Stockfish 2010, Weiss, Reckless
2023), +6.1 when correction history was already in (Reckless 2025), "~4 / ~7" by ablation with a network (STOCKFISH-SEARCH §1). (4) *Check
extension:* Koivisto gained +25.5 by dropping its SEE guard; Stockfish gained by adding one; Berserk, Reckless and Stockfish ended with none.
(5) *Order:* Berserk had the stored-score eval before singular; Weiss eighteen days before; Reckless's rebuild put correction history before
continuation history and still got its gain.

**The clearest answer.** A hand-written engine went from 2930 to 3290 on a search of a few hundred lines by (a) making its history tables
bounded and adding continuation keys, (b) letting LMR, move-count pruning and the picker read them, (c) singular extension with its multi-cut,
(d) a staged picker that makes skipping cheap, and on the evaluation side by (e) refitting everything each time a term went in, (f) one scale
rule for few pawns, (g) a handful of fitted tables. No single evaluation idea is worth what (a) and (b) are. What is **not** on that road:
correction history (2023 on, all engines far above the zone or on a network; on a hand-written eval only Weiss, about +45 summed, at an unknown
level), SPSA of search constants (2019 Stockfish, 2023 Weiss and Berserk), double extensions, threat-keyed history.

## B. Patterns across engines

Each with the engines that show it and the one that does not.

1. **Groundwork, then a burst of readers.** Berserk: picker → three patches in three days; gravity → four history readers in two days; threat
   bitboards (no test of their own) → six readers. Ethereal: SEE → a family of six; picker → skip-quiets → history tables → pruning by them.
   Weiss: decay → history kept between moves "finally works". Texel: parameter layer → tuner → four fitted tables. Koivisto: threat terms in the
   eval → gates in the search. *Not:* Stockfish's SEE pruning of 2010 (+17) and Weiss's malus (+37.5, 12 lines) needed nothing first.
2. **A term with a refit beats the term; sometimes the refit alone beats both.** Measured once apart (Ethereal shelter: "with vs without the
   retune" passed twice); Weiss "the tune alone did better than adding the term"; Berserk refits in every commit; Texel's tables exist only
   because the tuner fills them. *Not:* Stockfish never fitted the whole evaluation and tuned one family at a time by games; Ethereal's hand
   values beat the tuner's three times (outposts, safe checks, queen pin).
3. **Tuning pays most the first time and after a change of structure or data.** First fits +25 to +87; later +2 to +10; Texel's last two +2.2
   at 148,000 games; Stockfish "tuned to death" by 2018. New data beats new maths (Ethereal own-game data +10.5 / +12.8; Texel newer games
   +39.4, mate and tablebase positions +8.0; ten times more data +2.2). Search constants: first SPSA the largest (Reckless +11.0 LTC, Weiss
   +7.3 then +15.5, Berserk +8.7 LTC), the one after correction history or a new net large again (Weiss +14.8 / +10.4, Reckless +10.9 / +7.8),
   a settled search +1 to +4 (Stockfish +0.6 to +3.4). *Not:* Texel never tuned its search and its margins of 2014 are still there.
4. **Short and long controls disagree in the same families everywhere.** More singular / more extension (Reckless ×2.6 at 20 s; Stockfish
   −2.5 STC then passed at 180+1.8; Berserk +0.7 STC / +4.0 LTC), SPSA output (Berserk −14.1 / +8.7, Weiss −2.8 / +3.4, Reckless, Stockfish),
   tables that fill slowly (Stockfish history pruning, Weiss capture history −4.2 / +3.7), king safety and scale terms (SF-EVAL §7, Ethereal
   opposite bishops), anything that makes the eval slower. The other way: early Stockfish gains at 1 minute that vanished at 5 (IID, LMR by
   time), an eval fit to depth-8 search +6 at 5 s and −6 at 1 minute. *Not:* Stockfish's 2020 note that singular's gain "is not TC sensitive"
   while child futility's is (STOCKFISH-SEARCH §3) contradicts Reckless; Berserk's whole climb was tested at one short control and still rated.
5. **A newer, broader part makes the older narrow one removable.** Killers and counter move after continuation history (Stockfish 2024,
   Reckless, Weiss's second killer); razoring and delta pruning after per-move pruning (Weiss, Ethereal, Stockfish 2020); IID for a one-ply
   reduction (all six that had IID); six extensions down to the singular test (Stockfish, Reckless, Berserk, Texel); narrow eval terms into
   the PST or a broader term (SF-EVAL §4). *Not:* Berserk added razoring late for +6.0 / +7.2 and kept killers to the end; Texel keeps IID
   beside IIR; Koivisto's check extension stayed.
6. **Small gains do not last, large ones grow.** Parts that passed at +2 to +6 are worth nothing two or three years later (WEISS §4, RECKLESS
   §4: "nearly every removed part had passed"); the big blocks gain as their neighbours improve (Stockfish child futility ~30 → ~50 with
   identical code). *Not:* Texel's narrow endgame rules never became positive and stayed ten years on subset results.
7. **A correct fix into a tuned engine costs until the retune.** Weiss −25.1 and −3.0 / −7.7, Ethereal 2016 and −0.7, −2.3, Berserk −5.8,
   −2.9, −2.7 and the ~−10 of 4146f00. *Not:* Weiss's passer bug fix −0.4 ± 1.6; Ethereal's queen x-ray fix +10.8 / +7.8.
8. **A better evaluation is cashed in the margins.** Stockfish 2010 (+12 five days after the full eval), Weiss ("now that evaluation is much
   better", window halved +14.1 / +8.1), Ethereal (margins down "following the trend of evaluation tuning" +4.7 / +2.5), Koivisto (threat gates
   re-tuned after the net: +10.4, +8.6, +10.1, more than they gave when added). *Not:* Texel and Reckless changed no margin when the network came.
9. **Early is worth more than late, per part.** Counter-move history +44.7 in Weiss (plain history before it), +16.5 Berserk, +7.3 Stockfish
   (2015, at 7 threads); continuation history +6.9 and +5.1 in Reckless's rebuild where threat-keyed history was already in; killers +2.1 when
   added last. So the order decides which part gets the credit, and a late arrival's small number says little about the part.
10. **King safety is built in many small steps and resists the tuner.** Five forms in six weeks (Berserk), three (Koivisto, Ethereal), five
    widenings in five years (Stockfish). *Not:* Texel, whose tuner fitted the attack table from the start (and capped it at 3.2 pawns).
11. **Narrow knowledge is judged where it fires only by Texel** (subset Elo); Reckless uses special books and Stockfish mate and zugzwang
    suites as guards. Everyone else judged on the total and removed what the total could not see.
12. **Removal as a tested patch type** appears once gains fall under about +3 (Stockfish 2014, Weiss 2021, Reckless 2025, Berserk 2021-12)
    and then makes up a sixth to a half of the commits. *Not:* Texel; Koivisto only for refactors.
13. **Unions of near-misses pass** (Stockfish 2013 and 2018, Berserk three times, Koivisto three times). No log shows how many unions failed,
    and only two say the parts interact (section C, rows 22 and 23).

## C. Pairs and chains

Evidence: **S** = the author states the dependence; **T** = two tests show it (apart and together, or before and after); **O** = only the order
in the log. "−" in the gain column: no number.

**Cut + guard**

| # | engine | the cut | the guard | what happened | ev. |
| --- | --- | --- | --- | --- | --- |
| 1 | Koivisto | improving in reverse futility | only when the opponent attacks nothing | passed "but with additional enemy threat condition" +10.4, +6.0; 16 months of improving and RFP side by side before (KOIVISTO §5.1) | S |
| 2 | Berserk | RFP's improving bonus | only without opponent threats | came inside the threat-bitboard commit, no test of its own; still in 14 with "no easy capture" (BERSERK §3.1) | O |
| 3 | Koivisto | RFP, shallow null move, depth-1 cut | threat sum of the eval, later a count | +3.5 to +6.7 each alone; +8.6 to +10.4 when re-tuned after the net (§5.2, §5.3) | T |
| 4 | Koivisto | RFP | "fewer than 2 enemy threats" | **removed** after 11 months, +2.1: the improving-and-no-threat form had taken its place (§4) | T |
| 5 | Berserk, Koivisto | ProbCut | only with an own threat | Koivisto +4.5 in that form; Berserk untested alone | O |
| 6 | Weiss, Berserk, SF | reverse futility | no TT move, or a TT move with good history / not quiet | Weiss +3.5 / +2.6 alone; Berserk inside a bundle; in sf_19 | T (Weiss) |
| 7 | Reckless | razoring; RFP | TT move quiet / TT bound | +3.6 / +2.5, +1.1 / +1.9, +2.0, each from a counted event rate (RECKLESS §3.3) | T |
| 8 | Berserk | singular extension | seven fixes isolating the exclusion search over 20 months | each a passed test (+3.6, +8.1 the largest) (§5) | T |
| 9 | SF, Berserk | double extension; deeper re-search | per-line limit | "worth about 10 Elo and cannot be removed" only with the limit; the limit alone −1.1 / −0.1 (Berserk) | S |
| 10 | Stockfish | shallow futility | its depth limits | removal passed twice and halved the mates found; restored (STOCKFISH-SEARCH §4) | T |
| 11 | Texel | LMP | off in PV nodes | needed for the KQKRP fortress rule; +11.8 together, never apart (TEXEL §5.7) | S |
| 12 | Reckless | LMP | never for checking moves | +2.8 STC, +9.5 LTC; Berserk had removed the same exemption in 2021 | T |
| 13 | SF, Texel, Berserk, Ethereal | null move | verification search | Elo-neutral or negative everywhere (−0.7 / −0.2; "appeared to worsen play"); kept by Stockfish and Texel for zugzwang | T |
| 14 | Koivisto | check extension | SEE guard | guard **removed** for +25.5 at 60+0.6 | T |
| 15 | Ethereal | SEE pruning of captures | capture history first reduces the bad ones | "we can prune them less": +2.8, then +7.2, then +4.2 (ETHEREAL §5.9) | S |

**Add + save**

| # | engine | spends | saves | what happened | ev. |
| --- | --- | --- | --- | --- | --- |
| 16 | Stockfish | singular test (half-depth search) | multi-cut, then negative extension from the same search | "the whole add-and-save balance concentrated in one excluded search" (§8) | S |
| 17 | Berserk | extensions as one budget | recapture extension out **with** singular depth lowered; history extension out, negative extensions "a good offset" | stated twice (§5) | S |
| 18 | Ethereal | singular tests more often | IID removed in the same commit | STC failed (+1.4 ± 1.0), passed at 8 threads | S |
| 19 | Koivisto | multi-cut | — | passed only merged with a second "yellow" (+7.6); Berserk's went out at +1.8 and came back | T |
| 20 | Stockfish | singular | non-PV IID to give it a hash move (+2); PV re-insert stopped so its entries survive (+28) | (§5.2) | S |
| 21 | Texel | singular | a two-entry TT, assumed necessary | **false pair**: the TT change −5.2 alone, reverted for +9.2 with singular kept | T |
| 22 | Berserk | deeper LMR re-search | PV depth drop | both "yellow" at LTC alone, passed as one (+3.4 to +4.1) | S, T |
| 23 | Koivisto | singular child cancels its parent's reduction | per-side reduction at every PV node | "both individual ideas seem to lose, while together they gain", tested twice (+2.4, +6.9) | S, T |
| 24 | Stockfish | skip quiets in the picker; killers out; gain table out; R = 4 | LMR formula / history fill / futility margin / LMR horizon moved in the same patch | compensation stated each time (§5.11) | S |
| 25 | Berserk | a fix (no PV TT cut in qsearch) | the mechanism tuned around the bug removed with it | ~−10 alone; −3.8 STC / +2.8 LTC together | S |
| 26 | Berserk | LMP at root removed | ordering memory of two previous moves | neutral alone, +2.6 together | S |
| 27 | SF-EVAL | two removals; cap off + bonus up | each other | "neither can be removed independently" | S |
| 28 | Reckless | tablebase probing | fifty-move clock in the hash key | −6.4 without, +7.2 with, on a fortress book | T |

**Signal + readers**

| # | engine | the signal | its readers | ev. |
| --- | --- | --- | --- | --- |
| 29 | Ethereal, Berserk, Weiss, SF | improving (needs an eval at every node; Ethereal: "strong enough to outweigh the loss of computing an evaluation in the PV nodes") | LMP, RFP (+12.5 Berserk, four months later), LMR, history limits | S (Ethereal), O |
| 30 | Berserk, Weiss, SF, Texel | history with a bounded update | counter-move and follow-up history, history extension, history pruning; history kept between moves (Weiss "finally works out") | S (Weiss), O |
| 31 | SF, Berserk, Weiss | continuation history | predecessors removable (Berserk same day −0.3 ± 1.5; Stockfish in 16 days to 9 months); LMR grows (Weiss: "late moves are thus less likely to be good", +7.4, +6.3, +4.2 the same day) | S |
| 32 | Weiss | continuation history, a year in | RFP and null-move conditions on the previous move's history (+3 to +9) | O |
| 33 | Berserk | threat bitboards (untested alone) | six: RFP, ProbCut, null-move depth, history index +8.8 / +4.7, ordering, easy-capture gates | O |
| 34 | Koivisto | threat terms in the eval | search gates five weeks later ("reuse evaluation information in search"); threat-keyed history only once threats were squares | S, O |
| 35 | Berserk, Ethereal, SF | staged picker | skip-quiets (+18.8 next day; "+30"); Koivisto did it in the other order | O |
| 36 | Ethereal | SEE | qsearch, main-search pruning, ProbCut, bad captures after quiets; the older attack-map pruning "useless since adding SEE" | S |
| 37 | Reckless | correction history | its size as uncertainty: LMR +9.2, RFP +2.6, futility +1.8 / +3.8 thirteen months later; hindsight four weeks after (inference) | O |
| 38 | Weiss | correction history | the largest of nine search tunes two weeks later (+14.8 / +10.4), one data point | O |
| 39 | Weiss, SF, Ethereal | a fitted / fuller evaluation | singular passes ("possibly due to poor eval" before); margins and windows tighten (pattern B8) | S |
| 40 | Ethereal | no eval in check | LMR-depth futility passes ("tried long before, and was not successful") | S |
| 41 | Stockfish | symmetric king safety | eval reuse after a null move (−13 before) | T |
| 42 | Koivisto | incremental material; per-move node counts | lazy eval next day; node-share time, then the in-tree "forced" extension | O |
| 43 | Berserk, Weiss | TT that survives / TT in qsearch | eval stored at node entry +5.8; stored score in qsearch (Weiss, four years later) | O |
| 44 | Ethereal | tuner with the true gradient + large data | king safety tunable at last, and only after two standard inputs were removed | S |
| 45 | Ethereal, Texel | which positions the fit sees | threats fit only on non-quiet positions; mates and tablebase games in the data +8.0 | S |
| 46 | SF-EVAL | a linear term removed | its squared form passes the same day ("would not have passed without the simplification") | S |
| 47 | SF-EVAL | king flank defenders | bishop defender removable, then the linear flank share | S |
| 48 | SF-EVAL, SF | neighbours retuned / an unrelated change nearby | a removal that had failed now passes (rook on pawn; null-move material threshold) | S, T |
| 49 | Weiss | capture history (−4.2 / +3.7 alone) | history overrides SEE both ways (+2.8 / +4.2, +3.5 / +5.7) | T |
| 50 | Weiss | scale by pawns | the same on the endgame half only, two days later (+9.4 / +3.0) | O |

**The other side: two parts on the same nodes.** Row 4 (the plain threat guard once the improving guard existed), row 21, B5 as a whole, Reckless's
minor and major correction tables beside the per-colour non-pawn ones (both out at no loss), Stockfish's connectivity against overload ("pick one
or the other"), Berserk's first history pruning the day counter-move history arrived.

## D. What does not repeat

| item | where it gained | where it did not, or went the other way |
| --- | --- | --- |
| check extension without a SEE test | Koivisto +25.5 | Stockfish +4 for adding the test; Berserk, Reckless, Stockfish end with no check extension |
| history extension (extend a move for its history alone) | Berserk +11.3, Ethereal +9.1 / +6.2 | both removed (depth explosion, a blundered tablebase win; "obsolete" with a network); absent elsewhere |
| razoring | Berserk +6.0 / +7.2 (late), Reckless +8.9 | Ethereal 0 twice, Weiss "no value", Stockfish ~1 to 2, out and back |
| fitting the eval to the engine's own search | Ethereal, each of six forms passed over two years; Texel fits through quiescence | Stockfish +6 at 5 s, −6 at 1 minute; Ethereal went back to static eval of quiet positions |
| a separate eval cache | Ethereal +11.9 / +4.0, Texel +5.8 | Stockfish −9 against keeping the eval in the TT; Ethereal's own went useless once qsearch wrote the TT |
| king safety's worth | Weiss +20.7 / +30.6, the largest term | no Stockfish step above +9; Berserk's games-based tune +0.8 ± 1.8 |
| defenders next to the king | Texel +4.4, +6.0 | removed by Texel at −0.2 three years later; Stockfish's bishop defender lasted 7 months |
| loose / overloaded pieces | Ethereal "overloaded" stayed | Stockfish tried four forms in six years, none stayed |
| more or more varied data | Ethereal 10M → 20M +6.6 / +7.3; Weiss + Chess960 positions +3.9 / +5.1 | Weiss 20M → 42M nothing; Texel ×10 +2.2; Ethereal's FRC tune failed at standard chess |
| time pressure on reductions early in a search | Koivisto **more** reduction in the first tenth of the time +4.4 | Weiss **no** pruning or reduction in the first 1/32 (−5.8 / +4.0, then +8.2 / +1.1) |
| singular and the time control | Stockfish 2020: gain "not TC sensitive" | Reckless +10 at 8 s, +27 at 20 s; every later Stockfish tune for "more singular" fails STC |
| TT replacement by a depth offset | Berserk, Stockfish | Weiss failed, then `depth·2`, then the offset again: each "in its own surroundings" |
| size of counter-move history | Weiss +44.7, Ethereal +23.7 | Stockfish +7.3 (already above 3300 with threads) |
| null-move threat detection | Berserk +5.1 (LMR term) | gone in six months; Stockfish and Texel removed theirs; the survivor everywhere is a static threat signal |
| contempt / trend | Weiss trend +11.0, stays | Stockfish, Berserk, Ethereal all ended at default 0 or removed |
| an uncapped king-danger curve | Stockfish 11, Ethereal, Berserk | Texel and Koivisto cap at 3.2 and 5 pawns and were strong; and the uncapped term reads game 70 worse than ours (WEAK-SPOTS §0.5, §0.10) |

## E. Where we are

Our side: `SEARCH-V2.md` (gen 7.15), `EVAL-V2-CURRENT-CONFIG.md` §0 and §1a, `ROOT_SEARCH_MODEL.md`, the ship entries of `OPTIMIZATION_LOG.md` since
10-19, `RECONSTRUCTION-LEVERS-PLAN` (RL), `SEARCH-TUNING-PLAN` §5e and §5h, `TT-EVAL-DESIGN`. Five single facts were looked up elsewhere and are
marked "(grep)".

**First, the mismatch.** By its list of parts gen 7.15 is past Berserk's 3131: it has the singular package, correction history, lazy eval,
threats in the eval, a fitted king safety, history with gravity. By our own estimate it is about 2870 (SEARCH-V2 §6), below Berserk's 2933,
which had none of those and a search of 250 lines. So either the parts are worth less here, or something basic costs us that no history
shows. What we have that none of the eight has: a pre-search taking 25 to 28% of the nodes with a root razor (RL §10), an aspiration window
of half a pawn re-running that pre-search on every pass, reductions capped at two plies (`LMR_RED_CAP 2`), a bench EBF of 3.68 and depth
12.6 to 13.3 at 311,000 nodes a move. **No report states a depth or a branching factor**, so the histories cannot be laid against these
(section G, item 1).

| pattern | where we are | concretely |
| --- | --- | --- |
| A: tester and tuner first | past | three judges with a written rule; one hybrid fit of every table (gen 7, +16.0); block SPSA |
| A: ordering memory and its readers | **in the middle** | bounded history is in (gen 7.13, +42.6: the same step as Berserk's +13.3 and Weiss's +11.1, larger here because the tables had sat at zero). Continuation history is built and parked at +7.3 (95% −4.2 … +18.8), 2,000 games at 10+0.1, statScore re-fitted for it (grep, S3 program §11a): **unreadable, not resolved**. In another form we have what it would partly duplicate: the move-list cache with promote-to-front, move frequency, threat-aware ordering (+21, twice). Readers: LMR reads the statScore; history pruning by reduced depth is resolved harmful (−15.5), by node depth with the capture pair unreadable (+5.5, −2.5 … +13.5) |
| A: SEE and its family | past | exchange value per move (gen 7.3), capture skip and losing-capture reduction (gen 7.15) |
| A: singular with multi-cut | past | gen 7.14, +23.5; the isolation that took Berserk seven fixes shipped in one piece. No double extension (untried: grep, S5 design "later forms") |
| A: stored score as the node's eval | **not there** | designed on branch `tt-eval`, nothing measured. Every engine of the road had it before 3000 (Berserk at about 2800, Weiss, Stockfish, Koivisto from its first release) |
| A: staged picker, skip-quiets | not there, another form | LMP skips late quiets to rd 5; the list is still built and ordered whole (15.2% of instructions, the largest function, RL §10); lazy generation +3.6, neutral |
| A: scale by the leader's pawns | another form, and the direct form unreadable | winnability is linear in pawns and full from two; two cells raise the scale. The ramp to four pawns made the claims right and read −1.3 (−8.8 … +6.2) on ordinary games, never where it fires (RL §5g; WEAK-SPOTS §0.9) |
| A: a refit with each term | **not there, by our own rule** | forms are tested once at a sensible value and constants wait for the end; B2 says that under-reads every eval term (section G, item 4) |
| A: time | past | start rule and node share are in; the lesson that stays is the regressions |
| A: correction history | ahead of the road | three keys at reverse futility only, about +13 by leave-one-out. No continuation key; not at stand-pat (a fifth more wrong cuts); its size unread ("narrowly misses" as a reduction signal, RL §5f) |
| B1: groundwork, then readers | in the middle | signals of ours with one reader or none: improving (RFP only; LMP form +0.7, LMR form +2.25% nodes), the correction's size, the node's own TT move (−9.0, −20.7 … +2.6 alone, feeds nothing yet), the capture table (ordering only) |
| B3: tuning pays after structure | matches | block 1B (first tune) was part of +33.5; blocks 2 and 3 found no lever in 19,200 and 25,600 games. The histories say the same of a settled search (+1 to +4), so a block 4 before the next two structural ships would read nothing again |
| B4: short against long | partly | ships get a 40+0.4 leg (gen 7.13 kept 84% of its size, 7.12 two thirds, 7.15 64%). **Parked items were judged at 10+0.1 only**, and two of them are of the kind that reads better long everywhere: continuation history (its own trigger says so) and anything on the singular test |
| B5: the broader part removes the narrow | one case | gen 7.9: the reduction cap took over the near-miss re-search (+35.9). Killers, counter move, move frequency (off: +7.8, unresolved), check extension all still in |
| B7: a fix costs until the retune | lived | gen 6.6 (−3.6 pp at SF18), `FIX_LMR_EG` −19.8 "a productive bug"; the hygiene rule exists for this |
| B8: better eval cashed in margins | past, and measured better than anyone | the 2×2 of 10-29: `RFP_MARGIN` 600 is −27.5 without the threats term and +35 on top of it, interaction +62 ± 39. Not repeated with correction history (c2r − c2q +6.9, 11-10) |
| B11: judged where it fires | past | the lone-minor ship is Texel's method (+9.6 from its starts, +4.9 ± 10.7 overall) |
| C1 / C2: improving in RFP guarded by threats | **only the unguarded cut** | `RFP_IMPROVING_PCT 100` is on without a threat condition; block 3 leaned it down to 94 in both runs. The threat gate as a blanket was played as its spending half only (−5.8, −30.0), and the count of 12-22 says a cheaper attacker does not mark wrong RFP cuts (0.98 and 0.69 times as often). That count was of all RFP cuts, not of the ones the improving step adds (inference: the design note was not read) |
| C16 / C17: singular as one budget | past, minus the top | extend, multi-cut, negative extension shipped together; `SINGULAR_MARGIN` flat in block 3 |
| C15 / C49: capture history guards the capture cut | **only the cut** | the skip and the reduction read the exchange value alone (`CAPT_LMR_HIST_BAR` out of reach). A bar of 0 was too strict on cold-table counts (grep, capture design §6); nothing between 0 and none was played. The known cost of the cut is missed sacrifices (`q` parked at z −1.37 against SF18) |
| C29: improving and its readers | one reader | see B1 |
| C31: reductions grow as ordering improves | **the opposite so far** | since gen 7.13 three "reduce or skip more" forms lost or were level: `LMR_NOTIMP_RED` (more nodes), `LMR_GAP_W` −8.6, history skip −15.5. Only the losing-capture reduction gained |
| C39: singular after a fitted eval; margins after a better eval | past | see B8 |
| C43: TT that survives, eval kept in it | another form | eval cache beside the TT; the 16-byte entry has room planned for the raw eval (RL §2, T3) |
| root: one ply less after a fail high, a window of a few centipawns | not there, and tied to our root | Berserk +21.6, Reckless +4.6, Koivisto, Stockfish 2018. `ASPIRATION_DELTA` 500 was flat in block 2; re-centring gave nothing. Every failed pass re-runs the pre-search, so a narrow window is dear on today's root and cheap on `nd`, the finalist without it (+17.2, +20.3 at equal nodes, SF18 −2.33 pp) |

## F. The list

Sizes below are what I would register, after the inflation of section A's first paragraph and pattern B9: a part that arrives late beside
substitutes gets a third to a half of its first-add figure.

### Do next

**1. The stored score as the node's eval, played together with its readers.**
1. Take the table's score in place of the static eval where its bound says the eval is off that way; keep the static eval for improving and for what the corrections learn. 2. Stockfish 2010 +14 (908 games), Weiss +10.8 / +12.1, Reckless +10.3 (2023) and +6.1 with correction history already in (2025), Berserk from week 4 and +5.6 / +5.8 for dropping its depth gate. 3. They had a null-move gate on the eval, which was the reader it was built for (Stockfish: "the null search conditions … to be more accurate"; Weiss and Reckless ask the raw eval to agree as well). Ours is off, so only reverse futility reads the value. 4. Untried; registered +5 (−4 … +14), which is the Reckless-2025 size and the right one to expect. 5. **Partner: the margins of reverse futility and child futility** (already named in the design; C39, B8 and our own 2×2 say the gain sits there), and second **the null-move eval gate** (`ENABLE_NULL_EVAL_GATE`: with the static eval it cost STS at 249k, grep, S4 audit; it has not been read with a better eval behind it). Signal + readers; we have neither half. Together: the best form, then that form with each margin one step tighter, not the form alone. 6. Written; small; three legs of 4,000 games at most. A tune after it is worth more than block 3 was (B3). 7. Level alone **and** level with the tighter margins: backlog until the final tune.

**2. Continuation history, read where it can be read.**
1. History keyed by the previous moves (1, 2, 4 plies), in ordering and in the reduction's statScore. 2. The largest search step of the road in three engines (section A). 3. They had plain history only; we have three ordering parts of our own that overlap it, so expect +5 to +10, which 2,000 games at ±11.5 cannot see. 4. `CONT_FORM`: +7.3 (−4.2 … +18.8), **unreadable**; its own trigger asks for 4,000 games or 40+0.4. 5. **Partner: its readers, moved in the same test** (Weiss retuned LMR, LMP and history pruning the day after, C31; our statScore is re-fitted already) and, for its cost, the staged picker (backlog). We have the signal built and one reader. 6. No code. One 40+0.4 leg of 2,000, then 2,000 more at 10+0.1 pooled with #351. 7. Pooled 4,000 with an upper bound under +8 and a 40+0.4 centre under +5: parked until the picker exists.

**3. A capture-history guard on the gen 7.15 cut.**
1. A losing capture whose capture history is clearly good keeps its depth and is not skipped; one with clearly bad history may be reduced one ply sooner. 2. Ethereal (capture history +2.8 alone, reduction of bad captures by it +7.2, then looser SEE pruning +4.2, stated as one chain); Weiss (−4.2 / +3.7 alone, history overriding SEE both ways +2.8 / +4.2 and +3.5 / +5.7). 3. They had a warm capture table read by the cut; ours has the table (aged per search since gen 7.13) and a cut that ignores it. 4. Bar 0 counted too strict on cold tables; nothing else played. The cut's known cost is sacrifices: `q` (a static exemption) is parked. 5. **Cut + guard, we have the cut.** With the guard in, the slope of the skip is the half that can be made bolder (flat in block 3 without it). 6. A knob that exists. Count first with a game's tables, as for the history skip: do losing captures above the bar beat alpha at least three times as often as those below? Then 4,000 games. 7. No separation with warm tables closes it.

**4. Double extension with its per-line limit, judged at 40+0.4.**
1. A TT move that beats every other move by a wide margin in the singular test is searched two plies deeper, at most a few times on one line. 2. Weiss +11.5 / +11.2 (hand-written eval), Stockfish "about 10", Reckless +9.4; Berserk only +2.9 and +1.2. 3. All had the singular test first; we do. 4. Untried. 5. **Add + limit (C9): the limit never gains alone and the extension is not safe without it.** Its saving partners, multi-cut and the negative extension, are in. 6. A dozen lines. B4: this family reads low at short control, so 40+0.4 first (2,000 games), 10+0.1 as the harm check. 7. Under +5 at 40+0.4: backlog until play is deeper.

**5. The pawn ramp where it fires, with the cells that raise the scale.**
1. Scale the endgame share down as the leader's pawns fall from four to one. 2. Berserk +13.7, Koivisto +13.8, Weiss +7.6 and +9.4 on the endgame half, Stockfish 2015, Ethereal 2021; all on total results at a short control. 3. None of them also raises the scale in the same function; we do (`ONEMINOR` +16, `PAWNEND` +64). 4. The ramp calibrated the claims and read −1.3 (−8.8 … +6.2) on ordinary games, with 10% more nodes in endings: **unreadable where it matters**. 5. **Partner: the `ONEMINOR` cell (the two pull against each other for one-minor endings; WEAK-SPOTS E.4), then the futility margins scaled with it.** Two parts on the same nodes: one may have to go. 6. Built on branch `pawn-ramp`. A 2×2 (ramp × cell) from starts with one to three pawns for the leader, about 900 games a cell as for the lone minor; the total stays the harm check. 7. Level from its own starts: it stays a calibration for the final retune and no more.

**6. Two counts before any games.**
(a) *The improving step of reverse futility, split by whether the opponent attacks one of ours with a cheaper piece* (C1, C2): of the cuts made only because of the step, how many does a search overturn, with and without a threat? Koivisto could not pass the step without the guard; ours passed without it inside a bundle and leans down in the tune. Partner: the guard would allow a larger step where nothing is attacked. A ratio under 1.5 closes it, as it closed the blanket gate. (b) *Our king term against Stockfish 11's by band* (WEAK-SPOTS F, A.1): if ours holds 0.6 of theirs in the top band, the curve is not the defect of game 58. Neither costs box time worth naming.

**7. A small noisy draw score, with the upcoming-repetition rule.**
1. Repetition and fifty-move draws return a value of a few units taken from the node counter instead of 0. 2. Berserk +9.2, Koivisto +9.5, Weiss +3.1 / +5.3; Koivisto's own later comment doubts it for other engines. 3. Nothing needed. 4. Not found in the documents searched; our upcoming-repetition rule is built and parked for missing its bar (RL §5e). 5. **Partner: that rule** (Berserk uses the same value as its alpha floor at an upcoming repetition). 6. One line; 4,000 games; self-play may flatter it, so the judges decide. 7. Level with the rule on and off.

### Backlog

- **Staged picker / lazy generation:** when item 2 ships (scoring then costs more) or when the node's own TT move exists; it is the speed half of the ordering work.
- **Node-exit TT store (−9.0, unresolved):** when its first reader is ready (picker, IIR); on the hygiene bar.
- **IIR:** after the node TT; +5 to +9 as a first add elsewhere, and it depends on table pressure (Texel).
- **ProbCut:** after the next tune, only with an own threat on the board (Berserk, Koivisto), read at 40+0.4 (Berserk: "worthless" short, +4.3 long).
- **History pruning on the summed history:** when item 2 is in; Berserk's first form died the day counter-move history came, and the survivor reads the sum.
- **LMP and LMR by improving:** as levers of the next tune (Weiss: out as neutral, back after a tune).
- **The correction's size as doubt, a continuation-keyed correction, correction at stand-pat:** after item 1, which changes what the correction corrects at each of those places.
- **One ply less after a root fail high, and a narrow window:** when the root returns; they belong to `nd`'s fair test, not to today's root.
- **Re-search one ply deeper or shallower (−5.4, unresolved):** with item 4; Berserk's two halves passed only as one (C22).
- **The reduction cap at 3 for the latest quiets:** after item 2, as a tune lever; C31 is the reason, section G item 2 the doubt.
- **Less reduction for a move that makes a new threat; threat-keyed history:** after item 2; both overlap `THREAT_ORDER_W`.
- **Search tune, block 4:** after two of items 1 to 4 have shipped, at 40+0.4 if the budget allows.
- **The king curve:** after count 6b, with its partner from WEAK-SPOTS E.1 (checks and weak squares steep, attackers flat).
- **Graded opposite-bishop factor, a rook-ending factor by pawn asymmetry, the fifty-move fade:** at the final retune, each from its own starts.
- **Tempo:** its trigger has fired; Texel +4.1, Koivisto and Stockfish dropped it only with a network.
- **Parked eval nulls (shelter into danger −6.3 ± 19.9, pinned defenders +2.8 ± 19.0):** re-read as term + refit of the neighbours, not as the term alone (B2).
- **Null-move verification:** only if zugzwang losses show up; no engine got Elo from it.

### Not for us

- **History extension, castle, recapture and passed-pawn extensions:** each gained once and was removed by every engine that had it.
- **Dropping killers, counter move or the check extension because the leaders did:** they dropped them above 3400 with four continuation tables; Berserk kept killers to 3480, and Koivisto's check extension contradicts the rest.
- **Stockfish 11's uncapped king curve as it stands:** it would fix game 58 and read game 70 worse than we do now; Texel and Koivisto were strong with a cap. A copy would also make our king term theirs.
- **Fitting the evaluation to our own search scores:** Ethereal left it, Stockfish measured −6 at the longer control, and our own corpus fits ran against games.
- **A small network inside the evaluation:** Berserk +20.7, Ethereal +25.8; it is the first step of the network road, which the plan takes later and whole.
- **Unions of near-misses:** no log shows the unions that failed, and our rule that a bundle's parts stay readable is the better one.
- **Monthly SPSA at long control:** +1 to +4 a round on a settled search, at 30,000 to 200,000 games.
- **Contempt, trend, optimism:** removed or defaulted to zero in four engines of five.
- **The root of everyone else as a goal in itself:** the pre-search is ours; `nd` is a finalist on its results, not because eight engines have no pre-search.

## G. Not settled, and where the reports are weak

1. **Depth.** No report gives the depth or branching factor of any engine at any release. The largest difference between us and the road
   may be there (section E, first paragraph), and I cannot show it from this folder.
2. **Why bolder reductions lose here.** Every history shows reductions growing as ordering improved (C31); our three attempts since gen 7.13
   went the other way. Missing readers, the cap, the root, or the evaluation's noise: the reports cannot say, and I did not read the
   reduction-signals note.
3. **The road rests on one engine.** Only Berserk is rated across the stretch: one author, 16 weeks, tests of 2,000 to 8,000 games on [0, 5]
   at 8+0.08, no ablation. Ethereal's 3300 and Weiss's 3100 are the readers' memories; Stockfish is not placed at all.
4. **A term alone against a term with a refit.** One measured case (Ethereal's shelter). If it holds here, part of our eval "nulls" are
   under-read; if not, our rule of settling forms first is right. Unsettled, and it decides how item 5 and the parked eval rows are tested.
5. **The pawn scale.** Three engines report +8 to +14 on totals; ours is level on totals. Their starting evaluations had no scale at all,
   ours had one (inference); nothing in the reports tests the ramp on top of an existing scale.
6. **What the stored score is worth on a hand-written eval with correction history.** The only such number is Reckless's +6.1, on a network.
7. **Pairs or sums.** Of fifty rows in C about a third carry two tests, and only five show a part that lost or was level alone and gained
   with its partner (19, 22, 23, 25, 28). The rest are an author's sentence or an order of commits; the unions of B13 prove nothing either way.
8. **Weak places in the reports.** Koivisto's search is mostly undescribed commits; Reckless has no numbers for a year of 2024; Stockfish
   search after 2023 was skimmed; Ethereal's search / eval split sorts commits by keyword; Weiss's first 136 commits and Stockfish before
   2013 have no usable tests; Texel's "never retuned" means "never committed". The reports contradict each other once (singular and the time
   control, section D). Their sections 9 were written from summaries of our documents and several rows say "not found" where we have a
   record (Berserk row 13 on the root, Weiss row 6 on the malus).
9. **My own reading.** Our record on items 3, 4 and 7 rests on greps, not on the design notes; the parked register, the king-safety model and
   the S4 audit were not read. Each "untried" above means "not found there".
