# Panel reader 2: from our record to the histories (2026-12-30)

Reader 2 of the synthesis panel (`SYNTHESIS-BRIEF.md`). Section A was written from our own documents **before** any history was opened; B to G after.
Sources for A: `current/OPTIMIZATION_LOG.md` (ships 12-27 back to 10-19 read, older headings only), `current/SEARCH-V2.md`, `active/SEARCH-DEFECT-REGISTER-2026-11-18.md`
(§3, §4, §5, §6e, §7-§10), `current/EVAL-V2-PARKED-REGISTER.md` (whole), `current/ROOT_SEARCH_MODEL.md` §5, `active/RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md` (§0, §2, §5, §7),
`active/SEARCH-TUNING-PLAN-2026-12-01.md` §5e and §5h, `active/CAPTURE-REDUCTION-DESIGN-2026-12-19.md` §10-§13, `active/TT-EVAL-DESIGN-2026-12-30.md`,
`current/KING_SAFETY_MODEL.md` §V, `current/EVAL-V2-CURRENT-CONFIG.md` §0 and §1a. Not read in full: see G.

**Words.** *Resolved* = the error bar excludes a useful gain (about +5 Elo) or shows harm. *Unreadable* = level inside ±8 or more, or a screen without games.
*Count only* = stopped on a fixed-depth count or screen, no games. Elo is self-play at 10+0.1 with its 95% range unless said otherwise; "pp" is score against the outside judges.

## A. Our rejected, parked and half-tested ideas (written before the histories)

### A1. Search

| # | idea (knob) | our numbers | kind | what I want to know from the others |
|---|---|---|---|---|
| 1 | Reverse futility with a threat guard, spending half (`RFP_THREAT_GATE`) | −5.8 and −30.0 (node cost); the pair was counted 12-22 and stopped: "attacked by a cheaper piece" does not separate wrong cuts from right ones | resolved for this guard signal; the saving half never played | Do the others guard reverse futility at all, with what signal, and did the guard let them cut closer? |
| 2 | Reverse futility reach (rd 8 for every node) | +19.5 ± 35.8 (July, old search) | unreadable | How deep does it reach elsewhere, and what was in place when it was extended? |
| 3 | Interior razoring (`RAZOR_MARGIN`) | screen: +6% nodes, time 1.049, WAC −44 / −28; no games | count only | Is razoring still in the others at 2900? Did it go out once reverse futility and the correction were in? |
| 4 | Null-move eval gate (`ENABLE_NULL_EVAL_GATE`) | −0.03% nodes on gen 7.11: it barely fires behind reverse futility | resolved as inert on today's stack | Which gate do they use (eval ≥ beta, plus a depth term), and what does the null move read that ours does not? |
| 5 | Null move at plies 1-2 (ply gates relaxed) | +3.0% nodes, time 1.070; with the eval gate −3.4%, 0.992; STS −59 … −125 at 249k; no games | count only | Nobody else has ply gates: what made them unnecessary (verification search, the stored-score gate)? |
| 6 | Null-move mate threat, single-reply extension, SF1.1's check extension, together (combo4) | parts alone null; together WAC +6 +7 +7 at equal work; games −2.1 (−13.6 … +9.4), 40+0.4 −16.3 (−33.8 … +1.1), +29% nodes | unreadable short, leaning bad long | Did threat extensions survive anywhere past 2800? What saved the nodes? |
| 7 | Check extension forms 1-4 (the SEE filter is inverted for safe checks, S2-1) | form 3 (king must move) +3.1 (−8.2 … +14.4) | unreadable | What is the check extension at 2900 in the others: all checks, SEE-positive, or gone in favour of singular? |
| 8 | Internal iterative reduction (`ENABLE_IIR`) | best profiled saver on the old search (−16% nodes on quiet sets); **no games on search v2 found in the record** | untested on today's search | Gain when added, and what they had (a stored move per node). We have the move cache's head, a stored move only with singular on |
| 9 | ProbCut (`ENABLE_PROBCUT`, margin 2200) | built, off; no game on search v2 found | untested on today's search | Gain, margin in pawns, and whether it needed capture history or the stored move |
| 10 | Late-move pruning by improving (`LMP_NOTIMP_CUT`) | +0.7 (−10.9 … +12.3) | unreadable | Size of the same step elsewhere; was it tuned with the LMP base? |
| 11 | Reduction by improving (`LMR_NOTIMP_RED`) | signal separates (not-improving reduced moves beat alpha at 0.20× the rate); one ply more gave +2.25% nodes, time 1.005; no games | count only | Whole ply or fraction in the others; does it need fractional reductions? |
| 12 | History pruning with the capture-history pair | +5.5 (−2.5 … +13.5), 4,001 g | unreadable, leaning good | Gain elsewhere, at what depth, on what history sum |
| 13 | History skip keyed on the reduced depth (`HIST_PRUNE_RED_COEF`) | −15.5 (−23.2 … −7.8), 4,000 g | **resolved, harmful** | Is this form used anywhere with success, and with what guard? |
| 14 | Reduction by distance below alpha (`LMR_GAP_W`) | −8.6 (−16.6 … −0.6) | **resolved, harmful** as a pair; the protecting half alone unplayed | Does anyone reduce by eval − alpha? |
| 15 | Continuation history, reference form (plies 1/2/4/6) | +7.3 (−4.2 … +18.8); the 1-ply key alone +1.2 (−9.8 … +12.2) | unreadable | What it was worth elsewhere and in which order the plies came |
| 16 | History credit only where alpha rose, at the interior's node end (a3) | self-play +11.2 (+3.3 … +19.2); judges −2.30 pp (z −1.55) | self-play resolved, outside unresolved | Self-play gains that outside play did not confirm: how did others treat them? |
| 17 | Node's own store with its best move (`ENABLE_NODE_TT`) | −9.0 (−20.7 … +2.6), 2,001 g | unreadable, leaning bad | Everyone stores at the node: why would it lose here? (replacement policy, depth preference) |
| 18 | Re-search one ply deeper / shallower by margin (`SV2_RESEARCH_ADJ`) | −5.4 (−16.8 … +6.1) | unreadable | When it came in elsewhere and on what LMR base |
| 19 | Staged / lazy move generation | +3.6 (−9.9 … +17.2) | unreadable (a speed item) | Speed gain of a staged picker in engines with a legal generator |
| 20 | Move frequency off (`MOVE_FREQ_PCT=0`) | +7.8 (−3.7 … +19.3) | unreadable: removing it may gain | Ours only. What do the others have in its slot (PV move, root ordering)? |
| 21 | Correction history at the qsearch stand-pat (`CORR2_QS`) | a fifth more wrong stand-pat cuts at equal cuts (offline); no games | count only | Everyone applies the correction to the stand-pat. Did they test it apart? |
| 22 | Losing captures: skip slope with the reduction (shipped) against the reduction alone; form `q` (spare queen sacrifices) | shipped +14.7; reduction alone +11.4; `q` +2.6 (−5.2 … +10.4), SF18 −2.20 pp (z −1.37) on fresh seeds. Costs sacrifices: −7.5 pp at ply 2 | games do not separate the forms; `q` parked | Which guard do others put on SEE pruning of captures (capture history, check, depth)? |
| 23 | Root without the pre-search (`nd`) | +17.2 (+9.1 … +25.3); at equal nodes +20.3 (+12.1 … +28.6); SF18 −2.33 pp (z −1.26), SF1.1 +0.47 | finalist, set aside | Nothing comparable exists elsewhere; what did the others' roots have that `nd` lacks (root reductions, PV handling)? |
| 24 | Root reductions on a pre-search-free root (L1-L3, P1, V1-V4) | WAC 233-243 against 253: failed the veto; the verify buys WAC back by buying the reduction back | count only | How much do the others reduce at the root, and with what exemptions? |
| 25 | Aspiration (re-centre; delta, widening, first depth in tune block 2) | re-centre no gain on screens; no tune lever agreed (9,600 games a run) | flat at this resolution | Window sizes relative to a pawn; what changed them (eval scale, average score) |
| 26 | Mate-score bundle (`FIX_TT_MATE`, `FIX_MDP`, null mate clamp) | SF18 −3.60 pp, measured while phantom mates were storable | doubtful, re-test due since 11-19 | — (correctness) |
| 27 | Move-number LMR in light endgames (`FIX_LMR_EG`) | −19.8 ± 12.5 (old search, endgame venue) | resolved then; base changed | Do others reduce less in endgames? |
| 28 | Passed-pawn push: extension and prune exemption | exemption +4.5 ± 10.6 on its venue, +2.9% nodes; extension off | unreadable | Was a passer extension kept anywhere, or removed? |
| 29 | Upcoming-repetition rule (perpetuals seen 35-40× too late) | built, correct, missed its bar; most of the gap is the endgame scale | parked | What do the others have (cuckoo upcoming repetition, draw randomisation)? |
| 30 | Malus only on searched moves (C5) | −3.0 (−14.5 … +8.6) | unreadable | — |
| 31 | Signals read by the reduction: child's cutoff count, correction's size, fail-low credit | counts 12-23: cutoff count points the wrong way, correction size narrowly misses, fail-low credit adds nodes | count only | Their sizes elsewhere and what they sat on (Signal + readers) |
| 32 | The first Stack D finalist D1 (log product ÷1024, no verify) | +2.6, neutral finalist; form B shipped (+35.9) | superseded | — |
| 33 | Never built: staged picker with a stored move first, learned max positional gain per move, the null move's threat-move half, quiet SEE prune (void test), qsearch checks on v2, expected node type (cut-node flag) | — | never measured | Which of these carried weight at 2850-2950? |
| 34 | Tune blocks 2 and 3 | no lever agreed in two runs each (25,600 games in block 3) | flat at this resolution | How do others find gains after a tune goes flat: more games, or new forms? |

### A2. Evaluation

| # | idea | our numbers | kind | what I want to know |
|---|---|---|---|---|
| 35 | Endgame caps at SF15.1's values (opposite bishops, rook endings, queen with no queen) | transition starts +9.0 ± 10.0 (z 1.77); capped starts +4.3 ± 9.7; unselected replicates +2.1 ± 9.9 | unreadable, small | What scale factors hand-written engines had at 2900 and what they were worth |
| 36 | Damp-only drawishness threshold | alone −5.9 ± 19.9; with RFP 500 against RFP 500 alone −20.9 ± 17.9 | leaning bad | Complexity / winnability terms elsewhere: additive or a scale? |
| 37 | Endgame scale by the leader's pawn count | −1.3 (−8.8 … +6.2); "the claims became right" | level; parked for the retune | The same scale in Stockfish 11 / Ethereal: gain when added |
| 38 | Pinned defenders in king safety | +2.8 ± 19.0 | unreadable | — |
| 39 | Shelter deficit feeding the danger units | −6.3 ± 19.9 | unreadable | Do the hand-written engines couple shelter and danger? |
| 40 | Rook on (half-)open files | every dose at or below its null (−0.4 / −0.7 / −1.6 pp), replicated | **resolved** on two move-level sets | All four references have it: what does ours already count in its place? |
| 41 | Weak unopposed pawn | flat across four arms, no dose response | resolved move-null | — |
| 42 | Material taper, space, long diagonal, reach, latent | null on the depth target, all fire | unreadable (no games) | Which positional terms kept paying at 2900 in Berserk and Weiss |
| 43 | Tempo | parked at 0; indistinguishable from the side-to-move nuisance | unreadable | — |
| 44 | Heat map of attacks as an addition | never built for v2; worth 1.3 pp in v1, channels not collinear | never measured; trigger met | Anything like an attack-density map anywhere |
| 45 | King stranded in the centre / displaced king (games 58, 60, Deep Blue g6) | three positions; our king safety −1.99 where SF11 reads −12.08 | live misread, nothing built | How the hand-written engines priced an uncastled king with queens on |
| 46 | Queen vs minors, KR vs K+minor, flat minor endings | live misreads, no fix | never measured | — |
| 47 | Middlegame POT (levers, storm, majority), POT race, complexity scaler | −0.46% vs control; race z +1.57 / +0.63; scaler −0.41% | unreadable | Does anyone feed the search from a "how unresolved" value? |
| 48 | Rook / queen behind a passer with a path-safety ladder | never built (v2 has no ladder) | never measured | What the passer term looked like at 2900 in Berserk / Weiss / Ethereal |
| 49 | King-safety attack constants not refitted since 10-03; threats and king-safety channels not in the fitter | — | never done | How often and with what data the others retuned; gain per retune |
| 50 | Capture gains (static booking of pending exchanges) | left out of v2; the horizon diagnostic was never run | never measured | — |

**My view before the histories.** (1) The record has few true refutations: rows 13, 14, 40, 41 and the spending half of row 1. Almost everything else is level inside ±10. (2) Three rows
are halves of pairs by our own account: 1 (guard without the closer cut), 6 (extensions without a saver that leaves checks alone), 22 (a cut whose guard `q` lost to SF18). (3) Rows 8, 9, 17,
19 and 33 hang on one missing part, a stored move at the node with a picker that tries it first. (4) Both tune blocks after 1B came back flat, so the next gains are forms, not constants.
(5) Self-play and Stockfish 18 disagree three times in two weeks (rows 16, 22, 23), each time on a change that makes the tree thinner near the root or in ordering.

---

Sections B to G were written after the histories. A source in brackets is the history file's own citation: BER = `BERSERK-HISTORY.md`, WEI = `WEISS-HISTORY.md`,
ETH = `ETHEREAL-HISTORY.md`, SFS = `STOCKFISH-SEARCH-HISTORY.md`, SFE = `STOCKFISH-EVAL-HISTORY.md`, KOI = `KOIVISTO-HISTORY.md`, TEX = `TEXEL-HISTORY.md`,
REC = `RECKLESS-HISTORY.md`, WS = `WEAK-SPOTS-ACROSS-ENGINES.md`, with the section number. Their gains are short-test point estimates of passed tests, so inflated; "/" separates
short and long control. Gains measured on a network (REC, late BER, late KOI) are marked "net". Code checks of mine are marked ✔ with the file.

## B. What the others found, row by row

| A row | what the others found | what they had in place that we did not | does our verdict stand? |
|---|---|---|---|
| 1 threat guard on reverse futility | KOI: the search read the eval's threat sum from 2021-05; gates on reverse futility, null move, a depth-1 cut, ProbCut at +3 to +7 each (KOI §1). **"Improving" in reverse futility passed only with the threat condition** (#150, +10.4 and +6.0), and the plain `enemyThreats < 2` guard on the whole cut was later **removed with a gain** (babb6197). BER: the improving bonus counts only without opponent threats [c6881cd, no number]; last form −148 when improving and the opponent has no easy capture (BER §3.1) | Threat bitboards made at every move (BER) or a threat sum in the eval (KOI). We have `threatened_by_cheaper` (✔ `search_v2.cpp`) | **Stands for the guard on the whole cut** (−5.8 / −30.0, and KOI removed the same). **Does not cover the form two engines kept**: the guard on the improving step only. Our own count has the hint: among cuts clearing beta by under 250, threatened ones are wrong 4.4 / 3.7 / 2.9% against 2.7 / 2.3 / 2.5% (`THREATENED-PIECES-DESIGN` §4) |
| 2 reach of reverse futility | BER depth 6 → 9 → 10 over four years; with the returns `(eval + beta) / 2` (+5.8) and the hash-move-history gate (BER §3.1, §8.12) | a stored move and its history at the node | unreadable; no evidence to move it now |
| 3 razoring | WEI out 2021 "no value" once per-move pruning existed (WEI §5.6); ETH four states, out for ±0 in 2020 (ETH §4); SFS 1-2 Elo, out 2020, back 2022; BER reached 3422 without it, then +6 / +7 (net) | — | **stands**: parked is right, and at our level two hand-written engines took it out |
| 4, 5 null-move gate and ply gates | Everyone gates on eval ≥ beta with R growing in depth and in eval − beta (BER §3.1; REC static gate +7.7 net). Nobody has ply gates. Verification: SFS only at depth ≥ 13; BER −0.7 / −0.2; ETH removed after 3 days | The gate reads the **stored-score estimate**, not the static eval (REC §1 keeps two numbers; WEI §9.1) | stands as measured (inert behind reverse futility). Re-read only with the stored score as eval (`TT_EVAL` bit 1) |
| 6 threat extensions (combo4) | SFS: six extensions in 2009, all but check and singular out by 2013 at +0 to +2 each; threat move out 2013 (+3.0 long without it). BER: null-threat reduction +5.1, "useless" after 6 months. REC: check extension +2.3, out after a month (net) | singular extension as the one place where extra depth is decided | **stands, and I would close the trigger**: after singular is in, the others removed this family. Only the null move's threat as an *ordering* signal survived (SFS §6) |
| 7 check extension forms | KOI removed the SEE guard: "always extend" +25.5 at 60+0.6 (2020, a weak engine); BER restricted it three times and dropped it 2023; SFS "~2 Elo" from 2018, out 2024; ETH ended with "plain check extension or singular result" | — | unreadable stays. The others say the whole extension is worth about 2 once singular exists: see D |
| 8 internal reduction | BER +6.7 replacing IID, +2.2 moved before the cuts; WEI +8.0 / +5.6 / +3.8; REC +5.1 late (net); SFS IID 1-2 | a stored move at every node; ours has one on 0.1-0.5% of move-cache misses (levers plan §0) | untested on search v2; small. Needs row 17 first |
| 9 ProbCut | SFS ~10 (classical ablation); BER +5.9, "worthless" in 2023, back at +4.3 long; ETH −9 when removed; KOI only when the mover has threats +4.5; WEI beta + 200 with quiescence first | margins of 0.8 to 2 pawns (BER 110, ETH 80-100, WEI 200 centipawns); ours is 2.2 pawns (`PROBCUT_MARGIN 2200`), flagged too wide in our own log (OPTIMIZATION_LOG, old entry) | **there is no verdict**: never played on search v2. Four engines, +4 to +10 |
| 10, 11 improving in LMP and LMR | LMP by improving from the first form in BER and ETH; LMR +1 when not improving in BER, REC +6.0 (net) | fractional reductions (SFS 2024; BER found in 2026 that whole-ply rounding had made its history term dead, BER §3.2) | LMP unreadable. LMR: our "one ply is too coarse" is what they found; we have `LMR_FRAC`, so it is a tune lever, not a form |
| 12 history pruning | BER four attempts (BER §6); WEI +9.1 / +10.5, margin halved the day after continuation history (+6.3 / +3.5, WEI §5.5); SFS: "needs filled tables", sensitive to time control (SFS §5.6); ETH −8 when removed | continuation history at full strength as what the pruning reads | unreadable (+5.5) stays; it was played **without** the signal the others paired it with (C1) |
| 13 history skip on reduced depth | BER's survivor is this form (`lmrDepth < 4 && history < −2850·(depth−1)`, killers exempt), merged **unpassed** for a deadline (BER §6) | killer / counter exemption | **stands** (−15.5 resolved). BER's evidence for the form is weak by its own account |
| 14 reduction by distance below alpha | nearest: BER "bad history skipped below alpha" (2021, out 2022); BER and REC use the eval swing across the last move ("hindsight", +3.9 / +6.0 net) | — | **stands** |
| 15 continuation history | WEI +44.7 / +34.0, ETH +23.7 / +34.5, BER +16.5 and +8.0: all on bases without good quiet ordering. REC on a base with threat-keyed history, malus and gravity already in: **+6.9 and +5.1** (net). 4-ply key BER +2.3 / +5.0 | we already sum 1-ply and 2-ply continuation into the statScore (✔ `cmh_ref`, `ch2_ref` in `search_v2.cpp`), plus the move cache and threat ordering | our +7.3 (−4.2 … +18.8) is the size REC got on a base like ours. I read it as **a real small gain not yet resolved**, not a null |
| 16 self-play gain, outside loss (a3) | SFS: dynamic draw value and contempt "passed self-play twice and failed against weaker engines" (SFS §5.13). WEI removed "bonus when a move raises alpha" for +3.1 / +4.6 | — | **stands**; the outside judges are doing a job the others' self-play tests did not do |
| 17 node's own store | REC "keep the old move when the new entry has none" +38.9 (net, early); BER replaces on `depth + 4 > stored` or age and keeps the move; WEI: depth-preferred replacement "failed a long time ago, now it works" after singular and the stored-score eval read the entry (WEI §5.4); TEX: a two-entry table for singular cost −5.2 and was not needed | a replacement rule and readers of the entry. Ours is one entry, always replaced (register §8) | **unreadable, and tested as a signal without readers and without its guard** (C4) |
| 18 re-search depth by margin | SFS needed an explosion guard; BER: passed only bundled with the PV depth drop [fadab01]; REC +6.0 (net) | — | unreadable stays; low |
| 19 staged picker | BER +7.0, +5.0, +8.8, +5.6 and then skip-quiets +18.8; ETH skip-quiets "+30"; REC +29.8 (net); KOI +5.4 as speed | pseudo-legal generation, so a cutoff before generation saved "~30% of nodes" (BER §3.3) | **stands**: our move cache already hands out the ordered list, so the saving is mostly taken (inference; our +3.6 agrees) |
| 21 correction at the stand-pat | REC +13.9 (net); WEI and BER apply it at every node incl. stand-pat; BER blends a static stand-pat toward beta (+5.1 / +3.4) | corrections learned with continuation keys; the stored score read at the stand-pat first (SFS: ~7 Elo there, more than in the main search) | count only. Their tests were games, ours a count of wrong cuts. **Not settled**; belongs with the stored score in quiescence |
| 22 skipping losing captures | ETH states the trade: capture history → reduce bad captures → **prune them less** ("reduced searches achieve a better balance … than either full pruning or full search", 1b2726a, +4.2 / +4.5). WEI: good capture history overrides a losing SEE (+2.8 / +4.2), needed capture history first (WEI §5.7) | capture history as the guard of the skip. Ours has the table; the bar is set out of reach (`CAPT_LMR_HIST_BAR 16384`) | the ship stands. The open question (leave the skip out?) has an answer in ETH's direction: keep the reduction, loosen the skip, guard by capture history (C3) |
| 23, 24 root | SFS: no root machinery since 2011; BER one ply less after each root fail high **+21.6** (2021), REC +4.6 (net), also in SFS; BER LMP at the root neutral, small gain with two remembered moves | — | `nd` stays a finalist. The fail-high depth drop is not in our code (✔ no such rule near `ASPIRATION_DELTA` in `search_engine.cpp`; one grep, so "not found") |
| 25 aspiration | Windows of 8-15 centipawns: BER 10 → 8, ETH 14 → 10, TEX 15 → 9; WEI halved it right after the eval was fitted, +14.1 / +8.1 (WEI §5.2). Ours is 500 of 1000 = 50 centipawns from depth 5 | cheap fail highs (the depth drop) and a root that stops on a fail high. Ours searches move 1 after move 0 failed high on 5.7 / 9.2 / 24.9% of root passes (S2-6, register §5b) | block 2's flat read stands **locally** (range 200-1500, small steps). It never tried a narrow window with its partner (C2) |
| 26 mate scores | every engine stores mate scores ply-adjusted | — | doubtful, as the register says; trigger fired 11-19 |
| 28 passer extension / exemption | SFS out 2011, back 2019-20, out; BER exemption +2.7, out after 5 weeks | — | **stands**; not worth a venue |
| 29 upcoming repetition | WEI hand rule +3.6 / +5.4, cuckoo +6.1; BER 2023; draw score with noise BER +9.2, WEI small positive noisy draws | — | parked stands; the rule is standard and small. Draw noise is a separate, untried, one-line item |
| 31 signals for the reduction | REC cutoff count +6.0, \|correction\| in LMR +9.2 (both net); SFS cutoff count ~5 | six correction tables, applied everywhere | our counts stand for our tables. \|correction\| "narrowly misses" with three tables and one reader: see C5 |
| 34 flat tunes | WEI nine rounds, about +70 long in total, each **after a batch of new parts**, at long control, ~25 values; SFS +0.6 to +3.4 a run with 200,000 to 1,000,000 games; BER −14 short / +8.7 long; REC 14 sessions of 28,000 to 200,000 games | budgets 2 to 40 times ours, long controls | **stands as "flat at this resolution"**; the others say resolution, not the search, is the limit |
| 35-37 endgame scales | **Scale by the stronger side's pawns: BER +13.7 then +5.3 for the squared form; KOI +13.8; WEI +7.6, and +9.4 / +3.0 more for applying it to the endgame half only; ETH and SFS have it.** Opposite bishops WEI +4.8 / +4.0 | applied to the endgame half; the eval re-fitted around it (BER §3.7); no cell that raises the scale as material comes off (WS §0.8) | **our "level" (−1.3, 95% −8.8 … +6.2) does not exclude what four engines got.** It was played with the +16 and ×2 cells left on and on ordinary openings only (WS §D) |
| 38, 39, 45 king safety | BER, WEI, ETH: danger was never in the gradient fit for years; set by hand or by games; uncapped square. WS: our inputs fire and the output is compressed (limit 5.3 pawns, onset 450): 3.6 pawns where SF11 has 14.4 | a curve without a top | "no additive king-safety change has won" was v1 and total-score tests. **Not a verdict on the curve**, which was never played (WS §D) |
| 40 rook files | WEI replaced the file form by "the squares in front of the rook" (+4.3 / +5.6) and dropped the queen's; BER not when facing a defended pawn (+6.7); ETH: fixing a dead rook-file term lost until refitted | a retune with the term | stands for the plain form (resolved on moves, not in games) |
| 42 positional terms | ETH: search 117 + 64 against new eval terms 16 + 18 in its steep year. WEI never had outposts, space, storm, tropism. A term against a plain retune lost to the retune (WEI §5.11); term + retune beat term alone in the one isolated test (ETH §5.2) | a full re-fit with every term | stands; terms are not where their Elo came from |
| 44 heat map | nothing like it. Nearest: piece tables **relative to the enemy king** (BER two table sets by "same half as the enemy king" +5.9; KOI king-relative tables +15.2 and a pawn table relative to the enemy king "+18"; TEX left/right tables +11.6) | a tuner that fills tables | never measured stays; the fitted cousin of the idea exists elsewhere and paid |
| 49 retune cadence and data | TEX five fits +86.6 in three weeks, the largest (+39.4) on **games of the newest version with tactical positions kept**; ETH largest tuning gains from new data (+10.5 / +12.8, then +6.6 / +7.3 for doubling); WEI twelve retunes on 7 to 42 million positions; BER re-fit with every term | 6 to 35 times our rows (1.19M) | our gen 7 fit (+16.0) is one fit, on games of a search about two plies shallower than today's |

## C. Half-tested pairs

**C1. Signal without readers, reader without signal: continuation history and history pruning (rows 12, 15; also 10, 11).**
- *What we played:* the reference continuation form alone on gen 7.13, with every consumer at its old constants (+7.3, 95% −4.2 … +18.8); history pruning alone on the old
  tables with the capture-history pair (+5.5, −2.5 … +13.5). Never together, and the statScore offset and divisor were not re-fitted to the new sum.
- *Evidence that they depend:* WEI the day after its continuation tables: reductions up +7.4 / +4.9, reduction-by-history retuned +2.6 / +4.8, history-pruning margin halved +6.3 / +3.5,
  LMP earlier +4.2 / +4.2 (WEI §5.5). BER: four history consumers within two days of the table that fed them, +16.5, +8.0, +11.3, +5.0 (BER §5). SFS: history pruning "needs filled tables" (§5.6).
  Ours: gen 7.13 gained +42.6 when the tables got a spread **and** the statScore was re-fitted in the same ship ("revert together or never").
- *Missing half:* the readers' constants, moved with the signal.
- *Test that keeps both readable:* three arms on one build against gen 7.15, 4,000 games each: (a) `CONT_FORM=1` with the statScore re-derived by #348's rule, (b) a + history
  pruning at one borrowed coefficient, (c) history pruning alone (already known: +5.5). a against control reads the signal with its first reader; b against a reads the second reader on the new signal.

**C2. A cut without its saver: the aspiration window (rows 23, 25, S2-6).**
- *What we played:* the window's width as tune levers around 500 (flat), and re-centring (no gain on screens). Never a window of 100-150 (the others' 10-15 centipawns), because
  each fail high costs us a full pass, and on 6 to 25% of root passes a second move's search on top (S2-6, counted, never fixed).
- *Evidence:* BER's largest single search gain of its 2933 → 3294 climb is the saver itself, one ply less after each root fail high (+21.6 ± 8.9); REC +4.6 (net); SFS has it. WEI halved the
  window after its eval was fitted, +14.1 / +8.1.
- *Missing halves:* (1) stop the root pass when move 0 fails high, (2) re-search a fail high one ply shallower, (3) only then a narrow window.
- *Test:* 1 and 2 are savers and can be read alone as nodes and time to depth at fixed depth (same best move rate on WAC as the veto); then 1 + 2 against control, and 1 + 2 + delta 150
  against 1 + 2, in games. The parts act on different passes, so two matches read all three. Caveat: our root razor and pre-search read last iteration's scores; a shallower
  fail-high pass changes what they see (ROOT_SEARCH_MODEL C1 lost for that reason). Check the razor's inputs first.

**C3. A cut whose guard was the wrong kind: the skip of losing captures (row 22).**
- *What we played:* reduction + skip (shipped), reduction alone, and a guard by piece type (`q`: spare queen sacrifices), which lost to Stockfish 18 twice.
- *Evidence:* ETH and WEI both guard by **capture history**, not by piece: a capture that has worked before is not skipped (WEI +2.8 / +4.2); and ETH loosened the skip once the reduction
  existed (+4.2 / +4.5). Our history bar is built and set out of reach.
- *Test:* one arm, `CAPT_LMR_HIST_BAR` and the same bar on the skip at a value from the table's spread (as #348 did for the statScore), with `CAPHIST_QUIET_MALUS` so the table has both signs.
  Judge first on the sacrifice sets of design §9 (a count: does it win back the −7.5 pp at ply 2 at under 2% more nodes?), games only if it does.

**C4. A signal stored where nobody reads it, without its guard: the node's own table entry (rows 8, 9, 17, 19, 21).**
- *What we played:* the store alone, −9.0 (−20.7 … +2.6). Its readers were all off (internal reduction, ProbCut's stored-move test, the stored score as eval, a picker that tries the stored move
  before the list), and the table is one entry per slot, always replaced, so the new store can evict a deeper entry.
- *Evidence:* WEI: depth-preferred replacement failed until parts that read the entry existed; REC: keeping the old move +38.9; BER: move kept when the new one is empty; the stored score as
  eval at +6 to +14 in five engines (C5).
- *Test:* the stored-score eval (`TT_EVAL`) goes first, since it needs no node store. Then node store + "keep the deeper entry unless older, keep the move" as one arm against today, and
  the store without the replacement rule as its leave-one-out. Do not judge the store alone again.

**C5. A signal with one reader: the stored score and the correction (rows 4, 21, 31).**
- *What we have:* the correction (about +13) read by reverse futility only; the stored score read by nobody as an eval.
- *Evidence:* the stored score as node eval: SFS +14 (2010), WEI +10.8 / +12.1, REC +10.3 and +6.1 (net), BER from 2800 on and +5.6 / +5.8 for dropping its depth test. In the others it
  feeds the null gate, razoring, futility **and the stand-pat** (SFS: more there than in the main search). REC keeps two numbers: the corrected static eval for trends, the stored-score estimate
  only where a cut is decided. Our `TT-EVAL-DESIGN` already has this split.
- *What their history adds to our design:* (1) bit 2 / 4 (stand-pat) is where SFS and REC measured more, and ours has the fewest readers in the main search, so I expect the stand-pat bits to
  carry it; (2) WEI got the quiescence form only after the main table was probed in quiescence; (3) the correction at the stand-pat (row 21) should be re-read **on top of** the stored score there,
  not before it.

**C6. The guard on the improving step (row 1).** We played the guard on the whole cut. KOI's passed form and BER's last form guard only the improving bonus. With the guard in, the step can
be bolder where nothing is attacked (the saving half): block 3 leaned `RFP_IMPROVING_PCT` down to 94 in both runs, which is what a step that is right on safe nodes and too bold on threatened
ones would look like (inference). Test: `RFP_IMPROVING_PCT` 100 → 0 on threatened nodes and 100 → 130 on safe ones as two knobs; count wrong cuts at equal cuts first (#339's method), games if
the safe side holds 97% of near misses.

**The other side: pairs I looked for and did not find.** A guard for LMP, for child futility or for SEE pruning of quiets: BER, WEI and SFS brought these in bare and kept them bare (BER §5, end).
Null-move verification: measured at zero or below in three engines. "No partner found" for rows 3, 14, 27, 28.

## D. Rules of ours that may cover the same nodes

| ours | covers the same nodes as | what the others did once they had what we have now | how to check here |
|---|---|---|---|
| Check extension (cap 3 a path, SEE filter known to be inverted for safe checks) | the singular extension (gen 7.14), and checks are already exempt from LMR, LMP and futility | SFS "~2 Elo", out 2024; BER restricted three times after singular, out 2023; REC +2.3, out; ETH kept the plain form | `CHECK_EXTENSION=0` needs no build: nodes and WAC at equal work, then games. If level, the freed nodes are the saver combo-type ideas never had |
| Child futility at rd 2-4 | the child's own reverse futility: it returns at once on 99.7% of what a deeper futility would skip (levers plan §8) | WEI never had futility of single quiets; SFS's is worth 30-50 | an ablation, `ENABLE_FUTILITY=0`, at fixed depth and in time. I expect it to cost (lazy eval makes ours cheap), but it has never been removed on today's stack |
| Killers, counter move, move frequency in ordering | summed history after gen 7.13, the move cache's promoted head | killers out in SFS 2024, REC, WEI down to one; follow-up moves out 16 days after counter-move history (SFS §5.5). Ours: move frequency off read +7.8 (−3.7 … +19.3) | one removal arm each, hygiene bar. Worth doing **after** C1, as the others did |
| `LMR_RED_CAP 2` (the guard that replaced the near-miss re-search) | singular's negative extension and multi-cut, which now trim the same late moves; reduced moves per node fell 11% with gen 7.14 (mechanism profile) | — (ours only) | a tune lever, not a removal: it rounded back to 2 in block 1B before singular existed |
| Null-move ply gates (3 / 4) | reverse futility and the root's pre-search | nobody has them | stays (#324 measured it); returns with a pre-search-free root |
| Root pre-search + root razor | ply-1 null move and reverse futility (`nd`) | nobody has a pre-search | already a finalist; nothing to add from the histories |
| Winnability cells that raise the scale (`ONEMINOR` +16, `PAWNEND` ×2) | the pawn-count ramp pulls the other way in the same function | every reference only lowers as pawns come off (WS §0.8) | fit ramp and cells together (Do next 2) |

Removal as a method: SFE has about as many passed removals as gains in its last two classical releases; REC one commit in six; WEI's cluster right before and after its first tune.
We have removed two things in the v2 search (the near-miss re-search, gen 7.9, +35.9 with its replacement; and the minimizer's extra window). A failed removal is also their cheapest
tuning signal ("the term is out of tune", SFE §5.6).

## E. What they had at 2850 to 2950 that we lack, and what we have that they did not

**They had, we lack (source: BER §2a for 2933 and 3131, ETH §1 for its 2850, WEI §1):**
1. The stored score as the node's eval (BER at 2800, WEI at its v1.2, ETH in pieces 2018). Ours: designed.
2. The main table probed and written in quiescence (BER by 3131). Ours: a separate q-cache; "our quiescence never probes the main table".
3. A stored move at every node, kept on replacement, with internal reduction and ProbCut reading it (BER by 3131).
4. SEE pruning of quiet moves (BER week 1, quiet −20·d²; ETH −42 when removed; SFS +17 in 2010). Ours: built, and its only test is void, since it still calls the square's exchange
   value, not the move's (✔ `search_v2.cpp`, the `ENABLE_SEE_PRUNE` branch calls `see(move.to_square, …)`; register §4).
5. One ply less after a root fail high, a 10-centipawn window, a draw score with noise (BER by 3131).
6. An evaluation re-fitted with every added term on 5 to 40 million positions (BER, ETH, WEI); the scale by the stronger side's pawns on the endgame half.
7. Tables relative to the enemy king's side (BER 4.3.0, KOI).
8. Double extension inside the singular test (BER by 3131, +2.9; REC +9.4 net). Ours stops at one ply.

**We have, they did not at that rating:** correction history (BER 2024, WEI 2024: three years after 2950); singular with an isolated exclusion search, multi-cut and negative
extension from the first ship (BER needed seven fixes over 20 months); history hygiene with a fitted statScore; reductions in 1/1024 ply; lazy eval that answers a bound; threat-aware
ordering; the time manager's node-share rule (BER 2022, ours ✔ `TIME-MANAGER.md`); king safety fitted jointly (none of BER, WEI, ETH managed that before 3300); three outside judges and
node-limited equal-work ladders, where they had self-play only; the move-list cache; the pre-search and root razor.

**Reading.** Berserk's search at 2933 was far poorer than ours is now, and its evaluation was fresher. Its 16 weeks added what E.1-E.5 list plus a staged picker and continuation
history, with the whole evaluation refitted about a hundred times. Our search is closer to Berserk's at 3131-3294 than to its 2933; what we lack is on the table side (1-3), the root (5) and the fit cadence (6).

## F. The list

### Do next (ordered; each with its partner)

1. **The stored score as the node's eval, stand-pat bits included** (`TT_EVAL`, written). *Idea:* where the table holds a bound that contradicts the static eval, cut decisions use the stored score.
   *Others:* SFS +14 (2010, 807844ea), WEI +10.8 / +12.1 (cca90ea), BER +5.6 / +5.8 for the depth-free form (60d36d3), REC +6.1 (d3113cc, net). *They had:* the main table in quiescence;
   null gate and futility as readers. *Ours:* untried. **Partner:** the main-table probe at the stand-pat (bit 4) and, behind it, the correction at the stand-pat (row 21). Tested apart by bits, as the
   design says, but **do not stop at bit 1**: we have one reader there. *Size:* written; no retune first; `RFP_MARGIN` and the improving step are the levers after. *Closes it:* no bit or sum of bits
   above +3 at the lower bound of 4,000 games and nodes not down: then the q-cache already does this job.
2. **The endgame scale as one object: pawn ramp to 4, on the endgame half, with the raising cells refitted, judged where it fires.** *Others:* BER +13.7 (227c460) and +5.3; KOI +13.8 (#77); WEI +7.6
   (b56e648) and +9.4 / +3.0 for the endgame half (9b2ebb0); SFS 2015. *Ours:* ramp alone, capped after the cells, ordinary openings: −1.3 (−8.8 … +6.2), unreadable; `EVAL_V2_PAIR` never run. **Partner:**
   the `ONEMINOR` / `PAWNEND` cells (same function, opposite sign) and the venue (starts with 1 to 3 leader pawns; the lone-minor ship is the model: +9.6 where it fires, +4.9 overall).
   *Size:* built on branch `pawn-ramp`; a small fit of four ramp values and two cells on our own game outcomes; margins untouched first. *Closes it:* under +5 at the lower bound on its venue with the
   total not negative: then it waits for the big retune as it does now. WS §F-B1 (where do the leaves sit) is the count to run before any game.
3. **Continuation history in the reference form with its readers re-fitted, then history pruning on it** (C1). *Others:* WEI §5.5, BER §5, REC +6.9 / +5.1 (net). *Ours:* each half alone, +7.3 and +5.5,
   both unreadable and both leaning the same way. **Partner:** statScore offset and divisor re-derived (the gen 7.13 rule), then `HIST_PRUNE_COEF`. *Size:* built; three arms on one build.
   *Closes it:* arm (a) under +5 at 4,000 games with the re-fit: the form is level here and the 3 MB table is its only merit.
4. **The root's fail high made cheap, then a narrow window** (C2). *Others:* BER +21.6 (e151f22), REC +4.6 (fcea3ee, net), SFS; windows of 8-15 centipawns everywhere. *Ours:* S2-6 counted, unfixed;
   window flat around 500. **Partner:** S2-6's fix + the depth drop are the savers, the narrow window is the cut. *Size:* small code at the root; needs the razor's inputs checked; `ASPIRATION_DELTA`
   re-set after. *Closes it:* savers under 2% of time to depth and the narrow window not positive on top of them.
5. **ProbCut at a sane margin, with quiescence first** (row 9). *Others:* SFS ~10, BER +5.9 / later +4.3 long, WEI, ETH (−9 on removal), KOI +4.5. *Ours:* never played on search v2; margin 2.2 pawns.
   **Partner:** none needed for the test; it is itself a saver that does not touch checks, which is the kind combo-type spenders and the capture-history guard (C3) were waiting for. *Size:* built; one
   margin from the others' 1 to 1.5 pawns in our units (converted by our eval's spread, not by the pawn); isolation inside the exclusion search already exists. *Closes it:* nodes not down 2% at fixed
   depth, or games under +3 at the lower bound.
6. **The capture-history guard on the skip of losing captures** (C3). *Others:* WEI +2.8 / +4.2 (WEI §5.7), ETH 1b2726a. *Ours:* the guard by piece type lost; the history bar never played.
   **Partner:** the capture table getting both signs (`CAPHIST_QUIET_MALUS`). A count on the sacrifice sets first; games only if the count pays.
7. **King danger: the two counts of WS §F-A, then the curve with its composition** (rows 38, 39, 45). *Others:* uncapped square in SF11, ETH, BER; none fitted it by gradient before 3300.
   *Ours:* limit 5.3 pawns, onset 450; three lost positions; never played. **Partner:** the steep part only for safe checks and weak ring squares (game 70 is the control), and the lazy-eval and
   reverse-futility margins, which assume how far the eval can swing. *Size:* two counts (no build), then constants only. It needs a venue (kings off the back two ranks with queens on before move 30).
   *Closes it:* WS §F-A1 shows our ratio holds 0.6 in the top band: then game 58 is one case.
8. **Check extension off, as a removal** (D row 1). No build. **Partner:** singular (in). If level within the hygiene bar it frees nodes and ends the open S2-1 question; if it loses, that is the first
   measured size of the extension on today's search.

Items 1, 3, 4, 5 and 8 touch different nodes (cut decisions, quiet ordering, the root, good captures, checks), so each can be judged on the last one kept. Items 2 and 7 are evaluation and can run between them on their own venues.

### Backlog (with the condition that brings each back)

- Node's own store with "keep deeper, keep the move" (C4): after item 1 is decided. Internal reduction and a stored-move-first picker: after that store ships.
- A retune of the evaluation on games of today's engine, tactical positions kept, 5M+ rows, king-safety constants and threats in the fitter (row 49): when items 2 and 7 have settled their forms; the "play depth up two plies" trigger of the eval arc has fired (12.0 at gen 7.10, 13.7 at gen 7.15).
- Guard on the improving step with a bolder step on safe nodes (C6): after item 1, since both move the same cut.
- Reduction by improving as a fraction, LMP by improving, `RFP_IMPROVING_PCT` 94, `RFP_MARGIN` 555, `STATSCORE_OFFSET` 2760: the next block tune, run after items 1, 3, 5 as one batch, at a longer control if the budget allows.
- Removal arms for killers, counter move, move frequency (D): after item 3.
- Child-futility ablation (D): any quiet half-day.
- Quiet SEE pruning with the move's own exchange value: when someone is in that function; its old test is void.
- Double extension in the singular test: after the next tune (it needs a cap on a path; BER and SFS both met explosions).
- Re-search depth by margin, shallower half: with item 4's depth drop, as BER bundled them.
- Draw score with noise; upcoming-repetition rule: together, on the perpetual-check positions of register §6e plus the hygiene bar.
- Mate-score bundle: due since 11-19; hygiene bar.
- `|correction|` as doubt: when a fourth correction table (continuation key) exists; with three tables it narrowly missed.
- Tables relative to the enemy king's side, and the heat map as a search signal: the eval arc; a count first (does such a table's fitted spread exceed our positional scale of 5-35 mp?).
- Root `nd`: as set by the owner; the histories add nothing against it, and item 4 changes the root it is compared with.
- Passer path-safety ladder, rook behind passer: the eval arc.

### Not for us

- **Threat and single-reply extensions (combo4), passer extension, castle and history extensions.** Each paid a few Elo somewhere and was removed within months to two years once singular existed (SFS §4, BER §4). Our own read agrees (−16.3 at 40+0.4).
- **Razoring in the interior, null-move verification.** At or below zero in the hand-written engines at our level.
- **History skip on reduced depth, reduction by distance below alpha.** Resolved harmful here; the one engine with the first form merged it unpassed.
- **A staged picker for its own sake.** Its gain elsewhere is generation avoided; our move cache already avoids it. It would make us more like them at a cost in code and no measured gain.
- **Dropping the pre-search and razor because nobody else has them.** That is an argument from likeness; `nd` must win on our judges.
- **More small evaluation terms one at a time (space, outposts, rook files in the plain form).** ETH's steep year was 180 search to 34 terms; WEI never had them.
- **Contempt.** Passed self-play and failed outside in SFS; out in BER and ETH.
- **A small network inside the hand-written evaluation** (BER +20.7, ETH +25.8). It works and it is the step that ended both hand-written lines within weeks; the project's plan puts the network after the hand-written goal.

## G. What I could not settle

1. **Whether our level reads are "small real gains" or nulls.** Rows 12 and 15 lean the way the others' numbers point, but 4,000 games cannot tell +5 from 0, and the others' numbers are inflated at the bound.
2. **Why the node's own store read −9.** C4 is a guess from WEI and REC; I did not read `cache_management.h`.
3. **Whether the root's fail-high handling can take a depth drop** without breaking what the razor reads. I checked only that no such rule is near the aspiration code.
4. **The worth of check extension on today's search.** KOI's +25.5 for always extending and our old −43.9 for the same contradict each other; neither is on a comparable engine.
5. **How much of the others' scale-by-pawns gain was the scale and how much the refit that came with it** (BER re-fitted everything in the same commit).
6. **Internal reduction and ProbCut on search v2:** I found no game result in the documents read; the full log before 10-19 and the S5 pruning audit were not read line by line, so "never played" is "not found".
7. **The correction at the stand-pat:** our count (a fifth more wrong cuts) against three engines' game results. Not comparable instruments.
8. **Not read, or only in part:** OPTIMIZATION_LOG between 11-10 and 10-19 by headings and keyword only, and before 10-19 by headings; the defect register's §6, §6b-§6d and §10 item list; `KING_SAFETY_MODEL` §4a (I used WS §D for it);
   `EVAL-V2-CURRENT-CONFIG` §1 and §2; `JUDGING-SEARCH-IDEAS` (headings only); `S5-SINGULAR-ISOLATION-DESIGN` (grep only); `ROOT-REPLACEMENT-DESIGN` (through ROOT_SEARCH_MODEL §5); the histories' sections 2, 3 and 7
   except Berserk's (read whole) and Reckless §3.1; WS sections A and B. The knowledge map was used as an index only.
9. **Selection in the histories.** Every "they removed X" is a committed removal; failed removals and failed additions are mostly invisible, so "nobody guards LMP" means "no guard was ever committed".
