# Data-driven tuning of search parameters: literature brief (2026-11-30)

Research only. The question: is there a "Texel-like" (offline, statistical) way to fit search control for a one-machine
alpha-beta engine, and how do the published methods hold up against our failure record (a)-(e)?
Tags: **[V]** = read in the cited source (primary unless marked "via"); **[I]** = my inference, or a source seen only as an
abstract or search snippet. Reference keys ([LL06] etc.) are listed at the end.

## 0. Bottom line

- A family of such methods exists, and it is older than LMR: ProbCut / Multi-ProbCut fits a regression from shallow to deep scores, RankCut fits
  P(a later move beats the current best), and Realization-Probability Search (RPS) fits P(move is played, or best) and turns it into fractional depth.
  In every success the fitted object is **a probability that describes the engine's own search**. The Elo trade-off was always left to
  **1-3 thresholds set by games**. [V: JB03, LL06, WB08, ST09]
- **Closest match to our logistic idea:** Sato & Takahashi (shogi, 2009/2010). They used logistic regression on about 50 move features, including killer
  and history. The label was "this move was best in a depth-i full-width search". They fitted one model per remaining depth (i = 1..7), and the depth cost per move was a function of p,
  clipped to [3/4, 3] ply. Results in 500-game matches: 58% against record-based RPS and 70% against full-width search. [V: ST09]
- **Not found:** any chess work that does exactly "random-sample unreduced re-search as the label at LMR nodes, then logistic regression, then reduction, validated
  by games". The nearest chess items are RankCut (2006, Crafty, 62% in 124 games) and a 2013 talkchess ROC study of LMR
  (label = full-depth score > alpha; no Elo). [V: LL06, vE13] (The "not found" is [I]: this was a web search, not an exhaustive one.)
- Black-box game tuners (SPSA, CLOP, Bayesian optimisation) work but need many games. Stockfish search tunes used about 44k SPSA games
  plus 50-100k verification games, and chess-tuning-tools recommends at least 30,000 games per parameter. [V: SF-VLTC, SF-PR, CTT]
- Test suites and fixed-depth comparisons misranked search changes in the literature too. For example, RPS solved 130 test positions against 186 for the plain search,
  yet won 62.5% of 600 games. [V: WB08]

## 1. Methods found

| Method | What is fitted | Objective | Data / cost | Elo evidence | Main failure seen |
|---|---|---|---|---|---|
| ProbCut / MPC (Buro 1995; chess: Jiang & Buro 2003) | linear v_deep = a·v_shallow + b + e, per depth pair and phase | regression fit; cut threshold t chosen by games | ~2,700 positions searched to depths 1-10 | MPC: 59.4% in 64 games against the original; against Yace, 51%→56% | single-pair ProbCut: good fit but no Elo; threshold sweeps very noisy |
| RankCut (Lim & Lee 2006) | P(some remaining move > best so far \| 7 discrete features) | relative frequency; threshold t by hand | 50 self-play games of logs | 62.0% in 124 games against the original | assumes stats collected without RankCut still hold with it on |
| RPS (Tsuruoka 2002) / ERPS (Winands & Björnsson 2008) | P(move category is played) → fractional ply = log P / log C | frequencies from expert games; C by experiment | game records; 277 move categories (LOA) | RPS 62.5%, ERPS 72.2% against the original (600 games each) | tactical holes: early-move cap + intermediate re-search needed |
| RPS from search results (Sato & Takahashi 2009/10) | logistic P(move is best at depth i), one model per remaining depth | log-loss (LIBLINEAR) | 300 game records × full-width searches at depths 1-7 | 58% against RPS, 70% against full-width (500 games); floodgate +134 | 16% NPS loss; labels only go up to depth 7 |
| Giraffe (Lai 2015) | NN P(child is best \| parent), for probability-limited search | cross-entropy | 5M positions labelled by time-limited search | +48±12 Elo (3,000 games) ignoring speed, about +20±12 net | network cost halves the gain |
| Björnsson & Marsland 2002/03 | 4 fractional extension values | total nodes to solve a test suite (gradient descent) | test suite (ECM) | none found | proxy objective (test suite) |
| GA on search params (David-Tabibi et al. 2010) | 18 params (null move, futility, multi-cut, extensions) | nodes to find the key move on 879 ECM positions | population 10 × 50 generations | only matched the hand-tuned values (51.1% in 300 games) | trained on the test suite it was scored on |
| SPSA / RSPSA (Kocsis & Szepesvári 2006; Stockfish) | any parameters | game result directly | 10^4-10^5 games | Stockfish search tunes pass SPRT | needs variance reduction; optimum depends on time control |
| CLOP (Coulom 2011) | local quadratic model of win rate | game result | games | no chess figure read | local only; Stockfish moved to SPSA in 2014 |
| Bayesian opt. (chess-tuning-tools) | GP surrogate of Elo | game result (pentanomial pairs) | ≥30k games × n_params | Lc0 use reported, no figure read | cost grows with parameter count |
| ROC of LMR (van Ewijk, talkchess 2013) | prune/search classifier | false-positive rate against full-depth truth | not stated | 50-game test only | "you still need to play games" |

### 1.1 Details (all [V] unless tagged)
- **ProbCut / MPC [JB03].**
  - Model and data: v = a·v' + b + e with e ~ N(0, σ); a node is pruned if v' ≥ (Φ⁻¹(p)σ + β − b)/a. Crafty (null move on) searched about 2,700 positions from
    tournament and ICC games to depths 1-10. The fit used only |v'| ≤ 300; mate scores were excluded (about 1 in 1,000 at pair (4,8)).
  - Fits: pair (4,8) middlegame a=1.02, b=2.36, σ=82, r=0.82; endgame σ=75, r=0.90.
  - Single-pair ProbCut: 11.6 against 11.5 plies at 30 s; games not significant. With null move off on both sides, ProbCut won 40-24.
  - MPC (pairs (2,6),(3,7),(4,8),(3,9),(4,10)) reached 12.0 plies. Thresholds were chosen by 64-game tournaments; endgame scores were 48.5-59.3% across adjacent
    thresholds ("high fluctuations"). Each 10+60 s tournament took about 8 CPU days.
  - Against Yace: 42.0% → 57.0% at 2 min + 10 s; 50.8% → 55.5% at 8 min + 20 s.
  - The authors warn: "better results against another version of the same program do not necessarily translate into better results against other
    opponents". They suggest a deeper-search "oracle" move-quality measure (Junghanns et al. 1997) as a complement.
- **RankCut [LL06].**
  - Statistic: Π'(f_i) = p(max{v(m_i..m_k)} > v_best | f_i), estimated offline as x/y counts. Collected from 50 Crafty self-play games at 80 min/40 moves;
    a cell is used only if seen ≥1,000 times.
  - Features: depth; in check; move number; number of best-move changes; v_best − α (7 bins); v_last − v_best (7 bins); move-generation phase.
  - Action: if Π' < t = 0.75%, reduce by 1 ply. Applied only from the history-move phase on, at depth ≥ 7, and never when the move is extended.
  - Fixed depth 8/10/12 on 2,180 tactical positions: nodes −9.5/−28.3/−38.7%; solved −3/−6/−16 (within 1 SE).
  - Games: +40 −10 =74 (62.0%) against the original at 40/40. Against Fruit 2.1 (64 games, blitz): 28.1% → 30.5%, inconclusive.
  - The authors flag that statistics collected without RankCut are assumed to hold with it on. Their proposed remedy: "recollect the statistics with forward
    pruning until the probabilities stabilize", left untested.
- **RPS / ERPS [WB08].**
  - P_c = n_played(c)/n_available(c) from expert games; fractional ply FP = log P_c / log C, with C = 0.25 found by experiment; FP ∈ [0.5, 4.0]. A move
    whose value exceeds α is re-searched at depth minFP.
  - ERPS fixes: E1 caps the reduction of the first m=5 moves at t=1 ply; E2 inserts an intermediate re-search at the averaged depth when it exceeds delta=1.5.
    All three settings were found "by trial and error".
  - Games (600 each, 10 s/move): RPS against classic 62.5%; ERPS against RPS 62.1%; ERPS against classic 72.2% (">100 ELO").
  - The paper notes category weights are "typically constructed manually", though ML has been used to tune them (Björnsson 2002; RSPSA).
  - RPS's Gekisashi won the 2002 World Computer Shogi Championship.
- **RPS from search results [ST09, ST10].**
  - Probabilities come from logistic regression (LIBLINEAR) on about 50 features: material, capture, recapture, promotion, escape, attack, check, evasion, king-danger
    change, killer, history. Gekisashi uses about 100,000 features with logistic regression.
  - Labels: positions from 300 professional games, each searched full-width at depths 1..7; label = the move chosen as best at depth i. The model for depth i is used when
    remaining depth ∈ [i, i+1).
  - Results (500-game matches):
    - Killer/history features: 296-204 (59.2%).
    - Depth-indexed models against a single depth-7 model: 273-227 (54.6%).
    - Against record-based RPS: 291-209 / 294-206.
    - Against full-width search: 349-151 / 356-144.
  - Win rate rises with the deepest label depth used (≈0.5 at 1-2 → ≈0.6 at 5-7, Fig. 3). NPS −16%. Floodgate after 100 games: 2067/2080 against 1933 (RPS) and 1901 (full-width).
  - Draws were replayed. The time control is probably 4 s/move; the PDF text is garbled [I].
- **Giraffe [Lai15].**
  - Probability-limited search beat naive depth-limited search by 26±12 Elo.
  - Move evaluator: trained on 5M positions sampled from internal nodes. Labels = best move of a time-limited search that used a *uniform* move model, so it was not
    the learned one. Accuracy: top-1 46%, top-3 70%.
  - Elo: +48±12 in 3,000 games excluding the network's speed cost; about +20±12 when restricted to nodes with more than about 100 nodes below them.
- **Björnsson & Marsland [BM03, via DKN10 §3 and KS06 p.252].** They tuned the check, passed-pawn, recapture and one-reply extensions to minimise total nodes to solve
  test positions (a finite-difference style method). No game validation was reported in the summaries I read.
- **GA [DKN10].** 70-bit chromosome, fitness = total nodes until the key move (cap 500k per position) on 879 ECM positions.
  - Fit: best organism 226M → 199M nodes; solved 488 → 547.
  - Games (300 or 1,000): Evol* against Crafty 59.5% (hand-tuned Falcon: 57.8%); Evol* against Falcon 51.1% (+6); against random-init organisms 71.4%. So it matched hand tuning but did not beat it.
- **Kocsis et al. 2003 [KUH03, I: abstract via search snippet only].** Tabu search over forward-pruning vectors, and an RL gradient method for forward-pruning
  functions, both in Crafty, judged on "search-tree size and move quality". Reported to beat comparable full-width search. No game figures were seen.
- **SPSA [KS06].**
  - "TD-methods have their own objective function, separate from f(θ)": this is our failure (a).
  - Plain SPSA "failed to make progress" in their poker tests. It needed common random numbers, antithetic pairs (about 20× variance reduction) and RPROP steps.
  - For a fixed budget, one evaluation per perturbation (q=1) minimises gradient error (Eq. 7-8).
  - They cite Kocsis (2005), which used RSPSA to tune MIA's realization-probability weights. I did not read that paper.
- **Stockfish practice [SF-VLTC, SF-PR, FT].**
  - Dec 2023 VLTC search tune: "44k games at 120+1.2"; passed VLTC (52,806 games) and VLTC-SMP (27,630) checks, but LTC came out −0.59 ±1.8 over 32,060 games.
  - Oct 2023 shallow-pruning tune at 45+0.45: STC pass after 109,056 games, LTC pass after 61,290.
  - Fishtest guidance: "tuning many values at once ... generates random change"; "If after a few thousands games the values are barely changing ... the tuning run
    is useless".
- **CLOP / Bayesian.**
  - CLOP fits a local regression of win rate and discards confidently inferior samples [CLOP]. "Goodbye CLOP, hello SPSA" (Linscott, FishCooking 2014) is listed by title
    only; the reason is unread [I].
  - chess-tuning-tools [CTT]: "you should run at least `30000 * n_params` games", 1,000-1,500 iterations, a GP whose cost "scales cubicly with the number of
    iterations", default 10 paired rounds per iteration.
- **Online statistics in classic engines [CPW-HLP].** Fruit (2005) reduced a move by 1 ply when its history score was below a threshold (non-PV, not in check, ≥5 moves
  played, not extended). That statistic is learned online, not fitted offline. The CPW LMR page gives no source for the log-log coefficients that engines use (Ethereal 0.7844 +
  ln d · ln m / 2.4696; Halogen has a three-term log fit) [CPW-LMR].

## 2. The logistic idea (Q3): how others did it

| Source | "The move mattered" = | Labels collected with | Selection-bias handling | Data | Game-validated? |
|---|---|---|---|---|---|
| RankCut | some remaining move scores > v_best | Crafty search, RankCut **off** (null move, futility on) | acknowledged; "recollect ... until stable" proposed, untested | 50 games, ≥1k per cell | yes, 124 games |
| ProbCut | deep score vs the bound (continuous) | search with null move on, ProbCut off | outliers (mates, \|v'\|>300) dropped | ~2.7k positions | yes, 64-game sets |
| Sato & Takahashi | move is best at depth i | full-width search, RPS **off** | depth-indexed models; labels at depth ≤7 | 300 games' positions | yes, 500 games + floodgate |
| Giraffe | move is best | time-limited search with a *uniform* move model | learned model kept out of its own labels | 5M positions | yes, 3,000 games |
| van Ewijk (ROC) | full-depth score > alpha after the model said prune | own engine | none discussed | not stated | 50 games only |

- Every case that worked collected labels with **the learned mechanism switched off** (the other pruning stayed on). None of them used randomised
  exploration. [V for each row; "none" is I]
- Feature notes. Search-time features (killer, history) were worth 59% on their own [ST09]. Including the reduced-search result made the prune/search classifier
  accurate ("indispensible") [vE13]; that is what the existing re-search rule already does. "Only applying LMR in ALL nodes is pointless" in that program [vE13].
- Depth. A label from deeper searches gave a better fit, up to the deepest depth tried (7) [ST09]. RankCut collected at the game time control "or longer" [LL06].
- Mapping p to depth. One published form is r = log p / log C with one global C [WB08]. Others clipped the per-move cost to [3/4, 3] ply [ST09] or capped the reduction of the first 5 moves [WB08].

## 3. Judging search changes cheaply (Q4)

| Cheap measure | Where checked against games | How it predicted |
|---|---|---|
| Tactical suite at fixed depth or nodes | RankCut: −16 solved at d12, +62% in games [LL06]; RPS: 130 against 186 solved, 62.5% in games [WB08] | **wrong sign or blind** for pruning |
| Suite node count as fitness | GA: 226M→199M nodes, Elo only equal to hand tuning [DKN10] | weak |
| Depth reached at fixed time | ProbCut +0.1 ply → no game gain; MPC +0.5 ply → gain [JB03] | necessary, not sufficient |
| Deeper-search "oracle" move quality | proposed by [JB03], not validated there | unknown |
| Classifier ROC (FP rate against efficiency) | [vE13]: "still need to play games for fixing significance levels" | sets the trade-off curve, not the operating point |
| Short TC games for long-TC value | SF VLTC tune: pass at VLTC, −0.6±1.8 at LTC [SF-VLTC] | time-control dependent |

- CPW: test positions are good for spotting breakage, but "solving (possible tactical) test-positions does not necessarily correlate with practical playing strength". Also, search changes
  "tend to be more sensitive to the time control than the tuning of evaluation parameters". [V: CPW-ET]
- Small-match noise is the norm in this literature: 64-game threshold sweeps [JB03]; 50-game tests [vE13]; 3,268 games for +10 Elo at 95% LOS (a tool output quoted
  in vE13). [V]

## 4. What looks realistic on one 8-core box (Q5)

Budget reference: about 8,000 games/day at 10+0.1 (from the brief).
- **Offline fit (cheap).** Logging costs almost nothing. Labels cost the extra unreduced searches on the sample. Published data sizes ranged from 50 games of logs [LL06] to about 2.7k
  positions [JB03] and 5M positions [Lai15]; a ~15-feature logistic model likely needs 10^5-10^6 labelled reduced moves, i.e. a few hundred to a few thousand logged games [I].
- **Scalar tuning.**
  - SPSA on 1-2 scalars: about 20-40k games per run (2.5-5 days), two independent runs [I, sized from SF-VLTC / FT].
  - Bayesian optimisation by the CTT rule: ≥60k games for 2 parameters (≈7.5 days) [V rule, I arithmetic].
  - A 3-5-point grid with SPRT per point is the cheapest readable option [I].
- **Combination seen to work:** fit the structure offline; set 1-3 thresholds by games; verify by games against outside opponents [JB03, LL06, WB08, ST09]. Nobody
  replaced the final games.

## 5. What this means for us (separate from the facts above; all [I])

- **The design is sound in form.** It is the published pattern: fit a calibration of our own search ("P(this reduced move would raise alpha)") offline, and give the
  Elo trade-off to 1-2 game-tuned scalars. It differs from eval Texel tuning: the fit does not claim to predict results, so a better log-loss is not a ship signal.
- **Label design.** Our LMR already re-searches every reduced move whose reduced search raises alpha, so unreduced outcomes are observed **only** for those moves. The
  costly error (reduced fails low, unreduced would raise alpha) is invisible without the random sample, so the sample is required. Two refinements:
  - Label the specific miss event (reduced at r fails low AND unreduced raises alpha).
  - Randomise r on the sample (r, r−1, 0), not only r against 0, so the fit learns how the miss rate grows with the reduction.
- **Distribution shift.** Use RankCut's untested remedy, which costs one extra collection round: after adopting the fit, re-collect under the new policy and refit until the per-cell rates stop moving.
  Collect at 10+0.1 in real games, not at fixed depth.
- **Fit to our code.** Fit one model per remaining depth (Sato's 54.6% result). Map p → reduction in the 1/1024-ply accumulator (LMR_FRAC, commit 3ba8922), with
  r = base + k·logit(p) or r = log p / log C. Keep the existing caps: LMR_RED_CAP plays the role of ERPS-E1. ERPS-E2's intermediate re-search is the same idea as our parked
  "shallower re-search" (bit 2, commit dc2bc13).

| Check | (a) proxy ≠ Elo | (b) ruler inverts | (c) fixed-depth bias | (d) data depth | (e) replication |
|---|---|---|---|---|---|
| Logistic fit + 1-2 scalars | fit is calibration only; scalars by games | no ruler used to rank arms | collect in games; judge at equal time | collect at play TC; depth-indexed | two SPSA runs or SPRT grid + fresh seeds |
| ProbCut-style regression | good fit gave no Elo alone [JB03] | n/a | depth-reached filter only | collect at play depth | 64-game sweeps were noise |
| RankCut-style counts | same as the logistic fit | suites showed losses while games won | yes, risk | collect at play TC | 124 games is too few by our rules |
| GA / test-suite fitness | **fails**: suite is the objective | **fails** | **fails** (node count to solution) | n/a | n/a |
| SPSA / Bayes on many knobs | direct Elo, no proxy | n/a | games at TC | TC-dependent optimum [SF-VLTC] | our own record: only the 2nd run counts |
| Move-quality oracle ruler | proxy | **known to invert for us** | n/a | n/a | n/a |

- **Suggested order** (per the Stage 2 plan; not a proposal to reorder):
  1. Build a collection version with sampling at about 1% of reduced moves, kept out of the production binary.
  2. Run a few hundred 10+0.1 games and fit depth-indexed models.
  3. Check held-out calibration and the rate shift under the new policy.
  4. Tune the 1-2 scalars by SPRT grid or two SPSA runs.
  5. Apply the normal ship rule (self-play + SF18 + SF1.1) and the quiet-threat veto.

## References
- [LL06] Lim & Lee, RankCut, AAAI 2006, pp. 1026-1031. https://www.comp.nus.edu.sg/~leews/publications/AAAI06-161.pdf
- [JB03] Jiang & Buro, First Experimental Results of ProbCut Applied to Chess, ACG 10 (2003) 19-31. https://www.cs.ubc.ca/~jiang/papers/mpc_main.pdf
- [WB08] Winands & Björnsson, Enhanced Realization Probability Search, NMNC 4(3) 2008. https://staff.ru.is/yngvi/pdf/WinandsB08a.pdf
- [TYC02] Tsuruoka, Yokoyama, Chikayama, ICGA J. 25(3) 2002 (abstract only). https://content.iospress.com/articles/icga-journal/icg25304
- [ST09] Sato & Takahashi, 探索結果を利用した実現確率探索 (GPW 2009). https://www.hpcs.cs.tsukuba.ac.jp/~ysato/gpw09r.pdf
- [ST10] same authors, IPSJ Journal 51(11):2021-2030 (2010), record and abstract. https://ipsj.ixsq.nii.ac.jp/records/71074
- [Lai15] Lai, Giraffe, arXiv:1509.01549. https://ar5iv.labs.arxiv.org/html/1509.01549 (thread: https://talkchess.com/viewtopic.php?p=637922, snippet only)
- [DKN10] David-Tabibi, Koppel, Netanyahu, Optimizing Selective Search in Chess, arXiv:1009.0550. https://arxiv.org/pdf/1009.0550
- [BM03] Björnsson & Marsland, Inf. Sci. 154 (2003) 95-118. Not read; described via DKN10 and KS06.
- [KUH03] Kocsis, van den Herik, Uiterwijk, ICGA J. 26(3) 2003, 165-181 (snippet only). https://cris.maastrichtuniversity.nl/en/publications/two-learning-algorithms-for-forward-pruning
- [KS06] Kocsis & Szepesvári, Mach. Learn. 63 (2006) 249-286. https://www.jhuapl.edu/spsa/PDF-SPSA/Kocsis_Szepesvari_MachineLearning06.pdf
- [SF-VLTC] Stockfish commit 36db936 (Dec 2023). https://nextchessmove.com/dev-builds/36db936e769a2e7a95fc4032eec3b79251bbaef5
- [SF-PR] Stockfish commit 0024133 (Oct 2023). https://nextchessmove.com/dev-builds/0024133b08777b578c1036eb1e4a36343b7fa1bb
- [FT] fishtest wiki, Creating my first test (mirror). https://github-wiki-see.page/m/xoto10/fishtest/wiki/Creating-my-first-test
- [CLOP] https://www.chessprogramming.org/CLOP and https://remi-coulom.fr/CLOP (paper itself not read)
- [CTT] https://chess-tuning-tools.readthedocs.io/en/latest/faq.html and /parameters.html
- [vE13] ROC analysis of Late Move Reductions, talkchess 2013. https://talkchess.com/viewtopic.php?p=511995
- [CPW-LMR] https://www.chessprogramming.org/Late_Move_Reductions · [CPW-HLP] https://www.chessprogramming.org/History_Leaf_Pruning ·
  [CPW-ET] https://www.chessprogramming.org/Engine_Testing · [CPW-SPSA] https://www.chessprogramming.org/SPSA
- [git] this repo: commit 3ba8922 (LMR_FRAC sources), commit dc2bc13 (bit 2 parked), from `git log` 2026-11-30.
