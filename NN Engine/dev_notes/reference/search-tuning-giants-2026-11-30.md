# How the giants tune search parameters in practice (2026-11-30)

Research only; nothing in our engine was changed. Tags: **[V]** = read in the cited source (code, official doc,
commit message, fishtest API record); **[I]** = my inference, or a fact I could not check directly. Commit links
use short SHAs (GitHub resolves them). Fishtest run records were read through `https://tests.stockfishchess.org/api/get_run/<id>`
(the HTML pages refuse automated readers). See also the sibling note `search-tuning-data-driven-2026-11-30.md`
(offline / statistical methods, literature).

## 1. Stockfish / fishtest SPSA

### 1.1 The algorithm as coded (fishtest `server/fishtest/spsa_workflow.py`, `spsa_handler.py`)

| item | what it is | tag / source |
|---|---|---|
| parameter line | `name, start, min, max, c_end, r_end` (6 fields; `c_end` > 0, `r_end` ≥ 0) | [V] [spsa_workflow.py](https://github.com/official-stockfish/fishtest/blob/master/server/fishtest/spsa_workflow.py) |
| iterations | `num_iter = num_games // 2`; one iteration = one game pair | [V] same |
| A | stored as `int(A_ratio * num_games / 2)`; form default `A_ratio = 0.1` (so A = 10% of the iterations) | [V] same |
| alpha, gamma | defaults 0.602 and 0.101 (Spall's values); only the "classic" algorithm exists | [V] same; [CPW SPSA](https://www.chessprogramming.org/SPSA) |
| set-up | `c = c_end * num_iter^gamma`; `a_end = r_end * c_end^2`; `a = a_end * (A + num_iter)^alpha` | [V] spsa_workflow.py |
| per task | `c_k = c / k^gamma`, `R_k = a / (A + k)^alpha / c_k^2`, with `k = iter + 1`; so c reaches `c_end` and `R` reaches `r_end` at the last iteration | [V] same |
| perturbation | one random ±1 flip per parameter per task; white plays `theta + c_k*flip`, black `theta − c_k*flip`, both clipped to [min, max] | [V] [spsa_handler.py](https://github.com/official-stockfish/fishtest/blob/master/server/fishtest/spsa_handler.py) |
| update | `theta += R_k * c_k * (wins − losses) * flip`, clipped; draws carry no signal; `iter += num_games // 2` of the task (a task's batch of pairs shares one flip and one `k`) | [V] spsa_handler.py, spsa_workflow.py |
| meaning of c and r | choose per-axis `c_i` so that `theta ± c_i` gives "a small, measurable Elo gap (≈ a few Elo)"; then one global learning rate `r` fits all axes (normalised parameters `theta_i / c_i`) | [V] [Fishtest Mathematics](https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html) |
| fixed budget | the game count cannot be changed during a run, because the schedule is built from it | [V] [Creating my first test](https://github.com/official-stockfish/fishtest/wiki/Creating-my-first-test) |

### 1.2 `tune.h` / the TUNE macro (local SF19 source)

- [V] Remove `const` from a global and write `TUNE(var, ...)`; arrays of any dimension expand to `name[i]`; only `int`
  (and post-update functions) are accepted (`tune.h:55-78`, `:104-107`, `:136-141`, `:183-187`).
- [V] Default range `[0, 2v]` for v > 0 (`tune.h:38`); `SetRange(min, max)` or a range function overrides it
  (`tune.h:40-52`). A parameter whose range is empty (e.g. v = 0 with the default) gets no option (`tune.cpp:51-53`).
- [V] Each tuned value becomes a UCI spin option, and the engine prints the fishtest line
  `name,v,min,max,(max−min)/20,0.0020`: the **default `c_end` is 1/20 of the range and `r_end` is 0.002**
  (`tune.cpp:58-67`). `UPDATE_ON_LAST()` delays the update until the last option arrives (`tune.h:71-78`, `:189`).
- [V] After a tune, results are pasted into `Tune::read_results()` so the bench signature matches the tuned values
  before the constants are hard-coded (`tune.cpp:112-124`). `Tune::init` is called once from `main.cpp:48`.
- [V] SF19's `search.cpp` contains no `TUNE(`: release code keeps plain constants; TUNE is added only for a tuning branch.

### 1.3 Practice: what Stockfish's search tunes actually used

| tune | params | TC / threads | games planned → played | per-param settings | verification |
|---|---:|---|---|---|---|
| VLTC search tune, Dec 2023 ([36db936e769a](https://github.com/official-stockfish/Stockfish/commit/36db936e769a)) | 72 | 120+1.2, 1 thread, Hash 128 | 300,000 → ~84,000 (41,987 iterations) | c_end = range/20, r_end 0.002, A = 15,000 | VLTC pass 52,806 g; VLTC SMP pass; **LTC −0.59 ± 1.8** (32,060 g) [V] [run](https://tests.stockfishchess.org/api/get_run/656ee2a76980e15f69c7767f) |
| VVLTC search tune, Feb 2024 ([ededadcd6f](https://github.com/official-stockfish/Stockfish/commit/ededadcd6f7fbb9eb122f5fe336025cc4b11753b)) | 71 | 60+0.6, 8 threads, Hash 512 | 600,000 → 66,016 (33,008 iterations) | range/20, 0.002, A = 30,000 | SPRT [0, 2] normalised, 60+0.6 8 th: pass, 26,136 g [V] [run](https://tests.stockfishchess.org/api/get_run/65b84e8dc865510db0276030), [verify](https://tests.stockfishchess.org/api/get_run/65baec69c865510db0278f19) |
| Tune fail-low bonus, May 2024 ([c14297a483f7](https://github.com/official-stockfish/Stockfish/commit/c14297a483f7)) | 7 | 60+0.6, 1 thread | 120,000 → ~119,500 | c_end = range/6 (33 of 200), r_end 0.006 | **STC fail** (67,424 g); LTC pass 146,910 g; VLTC pass 27,248 g [V] [run](https://tests.stockfishchess.org/api/get_run/6652d5d5a86388d5e27da9d6) |
| VLTC time-management tune, Mar 2024 ([0f01a516d2dd](https://github.com/official-stockfish/Stockfish/commit/0f01a516d2dd)) | ? | 180+1.8 | 35,000 | ? | VLTC 180+1.8 and 240+2.4 passes [V] commit |
| Correction histories, Sep 2024 ([60351b9df901](https://github.com/official-stockfish/Stockfish/commit/60351b9df901)) | ? | ? | 75,000 over two runs (first stopped early) | ? | STC and LTC passes [V] commit |
| Net output-layer tunes 2024 (e.g. [5d81071953bd](https://github.com/official-stockfish/Stockfish/commit/5d81071953bd), [0716b845fdef](https://github.com/official-stockfish/Stockfish/commit/0716b845fdef)) | 208–648 | 70+0.7 to 180+1.8 | 12k–112k of 120k planned | weights c 4–6, biases c 64–128 | STC + LTC passes; one VVLTC-tuned net read **−7.66 ± 3.8 at STC** [V] commits |

- [V] Verification is an ordinary SPRT of the baked values, `[0, 2]` normalised Elo, alpha = beta = 0.05, at the tune's
  time control (above), often plus STC and LTC "scaling checks" (verify records linked above).
- [V] The wiki: normal-TC tuning is usually preferred for search parameters; short TC for fast approximations or to check a
  tune is wired correctly; long TC (60+0.6) "for better scaling values"; Hash 16 at 20+0.2, 64 at 60+0.6
  ([Creating my first test](https://github.com/official-stockfish/fishtest/wiki/Creating-my-first-test)).
- [I] Pattern: planned budgets are set large (so `c` and `R` stay large for the whole run) and the run is stopped early
  (11–28% of the plan for the 71-72-parameter tunes) once the values look settled; then the verification SPRT decides.

## 2. OpenBench SPSA and the engines that use it

### 2.1 Implementation ([`OpenBench/spsa_utils.py`](https://github.com/AndyGrant/OpenBench/blob/master/OpenBench/spsa_utils.py), [`Client/worker.py`](https://github.com/AndyGrant/OpenBench/blob/master/Client/worker.py))

- [V] Same formulas as fishtest: `c = c_end * N^gamma`, `a = r_end * c_end^2 * (A_ratio*N + N)^alpha`; per point
  `c_k = c / k^gamma`, `r_k = a / (A_ratio*N + k)^alpha / c_k^2`, with `k = 1 + games / (pairs_per * 2)`.
- [V] Differences: line has 7 fields (`name, int|float, value, min, max, C_end, R_end`); integer parameters get
  `c_k ≥ 0.5` and **stochastic rounding** of the perturbed values; one SPSA point is played as `pairs_per` pairs;
  the client sums `r * c * (W − L) * flip` over its batches and the server adds the delta and clips.
- [V] Documented defaults ([wiki: SPSA Tuning Workloads](https://github.com/AndyGrant/OpenBench/wiki/SPSA-Tuning-Workloads)):
  alpha 0.602, gamma 0.101, A-ratio 0.1, `R_end` "ideal" 0.0020, `C_end` "about 1/20th the reasonable range",
  large enough to affect strength "but not much more"; 8 pairs per point "seems to work well for LTC tunes";
  BATCHED reporting + SINGLE distribution recommended. Warns of **"poisoned parameters"** (extremely sensitive ones
  that can derail a whole tune; merge them with related conditions).

### 2.2 Tunable-parameter machinery in the engines

- [V] Obsidian `src/tuning.h`: `DEFINE_PARAM_S(name, value, step)` gives range `value ± 10*step`; with `DO_TUNING`
  off they compile to `constexpr int`. `tuning.cpp` prints `name, int, v, min, max, max(0.5, range/20), 0.002`
  ([tuning.h](https://github.com/gab8192/Obsidian/blob/main/src/tuning.h), [tuning.cpp](https://github.com/gab8192/Obsidian/blob/main/src/tuning.cpp)).
- [V] Reckless (local): `define!{ type name: value; }` makes `const fn name()` normally, and with Cargo feature `spsa`
  makes mutable statics exposed as UCI string options (`E:\chess_data\engines\reckless_src\src\parameters.rs:3-35`,
  `src\uci.rs:165-166, 335-338`, `Cargo.toml:14`). No `define!` invocation exists in the current tree: the constants
  sit inline in the search. [I] Parameters are added to `define!` only for a tuning session.
- [V] Berserk moved to "table-driven UCI, SPSA tunables, LMR in 1/1024 plies" on 2026-11-03 ([ad9cc18191](https://github.com/jhonnold/berserk/commit/ad9cc18191)).

### 2.3 Practice (commit messages; numbers as written there)

| engine | tune budget and TC | verification (TC, Elo, games) | cadence |
|---|---|---|---|
| Reckless | "SPSA session" 28k–200k games, titled LTC or SMP | each SPRT at 40+0.4 (1 or 4–8 threads): +2.3 to +8.2 Elo; SMP tunes read **−6.5 and −6.9 at 8+0.08** while passing at LTC SMP ([0f12e6c99e](https://github.com/codedeliveryservice/Reckless/commit/0f12e6c99e), [0c92821508](https://github.com/codedeliveryservice/Reckless/commit/0c92821508)) [V] | 12 sessions, Jun 2025 – Jun 2026 (e.g. [967b6cde17](https://github.com/codedeliveryservice/Reckless/commit/967b6cde17) 197k, [f9390b4fcf](https://github.com/codedeliveryservice/Reckless/commit/f9390b4fcf) 200k, [bf5cf6697a](https://github.com/codedeliveryservice/Reckless/commit/bf5cf6697a) 28k) [V] |
| Obsidian | "Tune at LTC with 40K games" / "90K LTC games" | +2.6 to +7.5 Elo at 6+0.06 … 60+0.6 ([dbfc53f654](https://github.com/gab8192/Obsidian/commit/dbfc53f654), [ee12233002](https://github.com/gab8192/Obsidian/commit/ee12233002), [ee7cd83e51](https://github.com/gab8192/Obsidian/commit/ee7cd83e51)) [V] | ~8 tunes Jan 2024 – May 2025 [V] |
| Berserk | 7,016 and 12k iterations; one stated at 60+0.6 | +5.1 (60+0.6, [787b2e1bfa](https://github.com/jhonnold/berserk/commit/787b2e1bfa)); +8.6 (40+0.4, [48d42e4f11](https://github.com/jhonnold/berserk/commit/48d42e4f11)); one tune **−14.1 at 10+0.1 and +8.7 at 60+0.6** ([e4a2148e0b](https://github.com/jhonnold/berserk/commit/e4a2148e0b)) [V] | irregular |
| Ethereal | "121k LTC iterations" | +1.6 ± 3.1 at 10+0.1 (not passed), +3.1 at 60+0.6 ([68ab36b662](https://github.com/AndyGrant/Ethereal/commit/68ab36b662)) [V] | rare |
| Weiss | "SPSA tune search and history", checkpoints labelled 5k / 10k / 15k / 25k [I: iterations] | at 60+0.6: 5k vs master **+4.3 / +4.9**; 10k vs 5k +1.9; 15k vs 5k +5.5; 25k vs 15k +1.5 ± 1.2 (95,908 g) ([693b322a0b](https://github.com/TerjeKir/weiss/commit/693b322a0b), [352c5f5d4f](https://github.com/TerjeKir/weiss/commit/352c5f5d4f), [c4caad4e9c](https://github.com/TerjeKir/weiss/commit/c4caad4e9c)); one tune −2.8 at 8+0.08, +3.4 at 40+0.4 ([5baabfd391](https://github.com/TerjeKir/weiss/commit/5baabfd391)) [V] | 10 tunes Oct 2023 – Jan 2025, 5 of them within 3 months [V] |
| Viridithas | "SPSA at 20s+0.2s & 4 threads" | not stated ([59c995aa1e](https://github.com/cosmobobak/viridithas/commit/59c995aa1e)) [V] | — |

- [I] Common shape: tune at LTC (40+0.4 or 60+0.6) with tens of thousands to ~200k games, verify by SPRT at LTC
  (bounds like [0, 2]–[0, 3]), accept a loss or a null at STC. Parameter counts per run are almost never stated in
  these commits; I could not verify them.

## 3. Triumviratus (local docs) and Reckless (local source)

### 3.1 Triumviratus SPSA runs (`E:\chess_data\engines\triumviratus_src\docs\development\archive\`)

| run | levers | TC | length | result | source |
|---|---:|---|---|---|---|
| mega co-tune (6.0) | 50 | 10+0.1 | ? | +15.8 ± 10.9, 1,058 g; a later bake "B1" decayed toward zero | DEVELOPMENT_6.0.md:82, :147 [V] |
| correction block (7.0) | ? | 15+0.15 vs 30+0.3 | ? | weight pushed **up to 162 at 15+0.15 (package −11.4)**, **down to 85 at 30+0.3** (+2.65 ± 2.14, 30,530 g) | DEVELOPMENT_7.0.md:78-86 [V] |
| M20 | 45 | 20+0.2 | 13,104 it, mean of last 1,100 | gate +9.9 ± 6.6 (2,978 g), but no visible gain against 7.0 | DEVELOPMENT_8.0.md:452-461 [V] |
| re-tune after restructured pruning | 29 | 15+0.15 | stopped on a plateau at 3,509 it | +6.3 ± 6.0 (3,366 g at 20+0.2) | :543-554 [V] |
| RW1 (new search on new net) | 51 | 20+0.2 | 5,481 it, mean of last 1,000 | +9.7 ± 9.4 at 10+0.1 | :611-617 [V] |
| LTC1 (what 20 s cannot see) | 25 | 40+0.4 | stopped at 1,929 of 4,000 | −3.9 ± 10.5 / −4.6 ± 14.1; 0.6 ply **shallower** at equal time; RW1 kept | :686-708 [V] |
| PR4 (ordering + pruning) | 46 | 20+0.2 | 6,000 it, mean of last 300 | +3.4 ± 3.9 (~8,100 g, four SPRTs); the two sockets disagreed by ~3 SE | :1418-1427, :1552-1562 [V] |
| EXP1 (per-expert margins) | 12 | 20+0.2 | 6,314 it | +1.64 ± 4.27 (6,562 g), zero not excluded, baked as "part of the design" | :1812-1816, :2022-2031 [V] |
| ORD1 (ordering) | 11 | 5+0.05 | 2,045 it | +0.22 ± 2.90 (15,680 g), closed; it gained only on the slowed (hyperthreaded) socket | :1997-2018 [V] |
| EXP2 | 43 | 8+0.08 | 1,440 it | −4.50 ± 7.26 (2,470 g), nothing baked | :2177-2179 [V] |
| SF1 (20 untuned SF19 constants) | 20 | 8+0.08 | 1,093 it | "no lever beyond twice a random walk", stopped | :2180 [V] |

[I] The doc never defines an "iteration" in games; "mirrored pairs" (:1422) suggests one pair per iteration.

### 3.2 Per-material-band ("expert") levers

- [V] Margins per network expert (`RfpExp`, `FutExp`, `LmrExp`, four values each) were SPSA-tuned (EXP1) and baked,
  `LmrExp` −25/102/−6/101 (1/1024 ply); only `LmrExp1` and `LmrExp3` moved clearly (DEVELOPMENT_8.0.md:2022-2030).
- [V] Removed or parked: LMR slope per expert +1.11 ± 3.65 (9,118 g) "to the SPSA"; time share per expert +1.90 ± 5.93
  parked; per-expert null-move / singular / ProbCut offsets, history per expert and piece values per expert removed
  (:2153-2159, :2204-2207). Correction history per material band (`CorrPhase`) +3.2 ± 3.8, 8,634 g, adopted
  (NOVELTIES.md:60, :133-147).

### 3.3 Method lessons Triumviratus reports

- [V] **Schedule defect**: their tool used `c_k = c_end / k^0.101`, so `c_end` was the *first* step; after 4,000
  iterations it explored with two fifths of the intended step. Fixed to fishtest's schedule; earlier vectors are called
  "a rough tuning" (:2212-2220).
- [V] A simulation showed a learning rate of 0.06–0.08 "loses Elo on a flat landscape: noise moves the parameters more
  than the gradient does"; M20 used 0.02 (:452-454).
- [V] Trend test: net displacement of each lever ÷ that of a random walk with the same steps (`tools/spsa_trend.py`,
  not in the source drop) (:2182-2183).
- [V] "Single estimates of +1 to +2 Elo stopped early, chosen because they were high, add up to nothing. Seven tests out
  of thirteen had an early peak between +5 and +17 and ended between −2 and +2" (:2229-2231).
- [V] Time management is kept out of self-play SPSA: "the side that spends more time wins, and the tuner would reward it"
  (:693-694, :806-807); a TC-sensitive lever "is to be tuned only at the target time control, or kept fixed" (:883-884).
- [V] Hardware: tune with one thinking engine per physical core; ORD1 "tuned for a slowed machine" (:2015-2018).
- [V] Release builds fold the parameters back into constants; 79 hard-coded search constants became options with an
  identical tree for development builds (:2143-2147).

## 4. Non-game tuning of search parameters

- [V] Triumviratus: "reductions learned from our own search logs (264 million reduced searches, a table per expert,
  depth, move number, history and tactic)": **−1.36 ± 1.44 over about 60,000 games, H0, removed** (DEVELOPMENT_8.0.md:2155).
- [V] Triumviratus: a regression of the remaining eval error said every correction weight should be larger (the two-ply
  one about twice); SPSA "which optimises games won, chose half of that"; the regression's weight read −4.8 ± 8.7.
  Their reason: the correction also moves pruning margins, and at fail-high / fail-low nodes the error is only a bound
  (:983-991).
- [V] Triumviratus: a cost-free learned correction for the expert boundary was dropped because the target was almost
  unpredictable (R² ≈ 0.02) (EXPERT_BLEND_8.0.md:40-42).
- [V] Genetic-algorithm tuning of search parameters, "comparable with ... manually tuned parameters of top tournament-playing
  chess programs" (David-Tabibi, Koppel, Netanyahu, [arXiv 1009.0550](https://arxiv.org/abs/1009.0550)); [I] its fitness
  function is not stated in the abstract and I did not read the paper.
- [I] In Stockfish, Reckless, Obsidian, Berserk, Weiss and Ethereal I found no offline fit of search constants in the
  material read; every search constant change I saw was verified by games. The literature of offline methods is in the
  sibling note.
- Game-based alternatives for small budgets: [V] chess-tuning-tools (Bayesian optimisation) gives a rule of thumb of
  "at least 30000 * n_params games" and 1,000–1,500 iterations ([FAQ](https://chess-tuning-tools.readthedocs.io/en/latest/faq.html));
  [V] CLOP (Coulom 2012) needs games that grow polynomially with the number of parameters, and the SF community moved
  from it to SPSA in 2014 ([CPW CLOP](https://www.chessprogramming.org/CLOP), [CPW SPSA](https://www.chessprogramming.org/SPSA)).

## 5. Reported pitfalls

| pitfall | evidence | tag |
|---|---|---|
| converging to noise | fishtest wiki: tuning many values at once "tends to produce random change"; rarely used values barely move; if values barely change after a few thousand games the run is useless (c too low) | [V] [wiki](https://github.com/official-stockfish/fishtest/wiki/Creating-my-first-test) |
| converging to noise | Triumviratus SF1 / EXP2 flat; learning rate too high moves parameters by noise; early-stopped peaks add to nothing (§3.3) | [V] |
| time-control dependence | SF fail-low tune: STC fail, LTC + VLTC pass; SF VLTC tune: LTC −0.59; a VVLTC-tuned net −7.66 at STC; Berserk −14 STC / +8.7 LTC; Reckless SMP tunes −6.5 / −6.9 at STC; Weiss −2.8 STC / +3.4 LTC; Triumviratus correction weight 162 vs 85 by TC (§1.3, §2.3, §3.1) | [V] |
| depth the tuner never saw | Triumviratus: their LMR table was tuned at TCs where "searches never pass depth 15, so its slope beyond that was never seen by the tuner" (DEVELOPMENT_8.0.md:370-376). But the 40+0.4 tune of those levers (LTC1) lost. They also state both "short games bias it toward pruning less" (:557-558) and that LTC1 trended toward "reduce and prune less at long time controls" (:696-697): their own record conflicts here | [V] |
| parameter interactions | restructured pruning alone −35 ± 20 because "the rest of the search was tuned for a wider tree"; a 29-lever co-tune recovered +6.3 (:546-553). Stockfish's tree shape "comes from all its parameters tuned together, at long time controls"; single transplants failed (:370-374). Ordering bonuses depend on histories and thresholds, so a hand value "says little about the term itself" (:1414-1416) | [V] |
| tuning debt | margins SPSA-tuned around a broken scale "had absorbed most of the error", so the fix read −0.99 ± 8.88 (DEVELOPMENT_6.0.md:241-243). The OpenBench engines retune every 1–3 months as the search changes (§2.3) | [V] / [I] |
| over-sensitive parameters | OpenBench "poisoned parameters" (§2.1) | [V] |
| self-play rewards time use | keep TM out of self-play SPSA (§3.3) | [V] |
| machine conditions | ORD1 tuned for hyperthreaded, slower-memory socket; gains appeared only there | [V] |
| budget size | Weiss at 60+0.6: the first 5k checkpoint already gave +4–5 Elo; later checkpoints +1.5 to +1.9 each. Stockfish search tunes play 60k–120k games; OpenBench users 28k–200k. Triumviratus gates read +3 to +10 after 1,000–6,000 iterations at 20+0.2, with wide error bars. I found no primary source that sets a minimum useful budget for SPSA | [V] / [I] |

---

## 6. What this means for a single-machine engine (my inference, separate from the facts above)

1. **Budget arithmetic.** At ~8,000 games/day at 10+0.1 we can do one 40k-game STC run in ~5 days; at 40+0.4
   (~2,000/day) a 40k-game run takes ~20 days. The giants' LTC runs of 60k–200k games are out of reach, so a run must
   cover few levers: one coupled block of about 5–15 levers that the last search change touched, not 45–70.
2. **Copy the fishtest schedule exactly** (c reaches `c_end` on the last iteration; A = 0.1·N; alpha 0.602; gamma
   0.101; `c_end` ≈ range/20 or "a few Elo"; `r_end` 0.002). Check our tool for Triumviratus's defect (`c_end` used as
   the first step) before trusting any past vector. Use stochastic rounding for integers (OpenBench) and keep `c_end`
   ≥ 0.5 integer steps. Fix the game count up front; plan the full length and keep its schedule even if the run stops early.
3. **Decide which levers moved by replication or a trend statistic, not by one run.** This matches our two-seed lesson:
   a second cold start, or Triumviratus's displacement ÷ random walk, before a lever is called established; bake the mean
   of the last 10–20% of iterations, never an extrapolated or peak vector.
4. **Tune where the engine plays, verify at two TCs.** Every giant verifies at LTC, and STC/LTC sign flips are common.
   A workable split for one box: run the SPSA at a short TC only for levers that are not depth-gated (ordering weights,
   history constants); run depth-gated levers (LMR slope, pruning depth limits, null-move reduction) at a longer TC or
   leave them fixed; always confirm the baked vector by games at 40+0.4 as well as 10+0.1.
5. **Expect a few Elo per tune.** Verified tunes at the giants give +2 to +10 Elo. A single-box SPRT needs tens of
   thousands of games to resolve +3, so the ship bar for a retune should be the agreed one (self-play ≥ +2σ), not a
   faster read.
6. **Retune after each structural change, locally.** The giants re-tune every 1–3 months and after each restructure;
   for us, the neighbours of each pruning or history change should get a short block re-tune before the change is judged
   final (in line with "search changes are antagonistic, not additive").
7. **Keep time management out of self-play SPSA**, and run one engine per physical core during a tune.
8. **Offline fits have not beaten games in what I read**: Triumviratus's learned reductions failed over 60k games, and its
   regression disagreed with the game-optimal weight. Use offline statistics to choose ranges and starting points, not
   final values.
