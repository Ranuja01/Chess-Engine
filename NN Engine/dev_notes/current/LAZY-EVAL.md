# Lazy eval

How AlphaUX's v2 eval may stop early when a search site only needs to know whether the score is past a bound. This is
the reference for the system as of **2026-11-09**: **SHIPPED as gen 7.1** (keep_gate, on in the v2 shipped preset; production
`chess_engine_uci` == `chess_engine_uci_g71pgo`, installed 11-09 12:56). `LAZY_V2=0` restores gen 7 exactly. The research, the
reference-engine survey and the design history live in [LAZY-EVAL-RESEARCH-2026-10-30.md](../archive/speed/LAZY-EVAL-RESEARCH-2026-10-30.md);
the measured record is in [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md) (2026-11-07 22:30, 2026-11-08 00:15, 05:40, 06:25, 09:50,
13:05, 14:45, 16:10, 16:30, 17:45, 20:10, 2026-11-09 12:40).

Code: the exit is in `placement_and_piece_eval` (`eval_v2.cpp`, block "LAZY EXIT", after the cheap terms and before king
safety); the request, the per-ply records, the gate and the counters are in `search_engine.cpp` (section "LAZY EVAL, the search
side", `lazy_request`, `lazy_record`, `lazy_parent_pos`, `lazy_gated`) and the wrapper `get_board_evaluation`. Knobs: `Config::LAZY_V2*` in
`search_engine.h`. `LazyReq` is in `eval_v2.h`.

Owner framing (11-07): lazy eval is **infrastructure for search v2**, not a live-or-die item on today's search. Exact parts
ship on speed; the value-changing exit ships on "not harmful" in games. Owner 11-08: "as long as we have the right structure for
the future, we can improve upon it as time goes. For now let's note the best we can do." So the variant carried forward is the
one that misses least per fire (keep_gate), not the fastest; section 7 lists what to improve.

---

## 0. Status (2026-11-09: shipped as gen 7.1)

| variant | knobs (against the gen 7.1 default) | state |
|---|---|---|
| **keep_gate = gen 7.1 (SHIPPED)** | default (`LAZY_V2=7,LAZY_V2_KEEP=1,LAZY_V2_GATE=3`) | bench **247 / 39,852,210**; timed +12.9 vs off (2,000 g, z 1.86, #185); Mediocre +4.0 pp (#186); SF18 at equal nodes −1.0 pp over 8 opening sets, −2.1 (z −1.24) on the fresh 5 (#187); grid −5.1% time to depth 10 (replicates −10.0 / −0.1); passers level; themes at equal time +34 |
| off = gen 7 | `LAZY_V2=0` | bench 246 / 36,509,830 |
| build 1 | `LAZY_V2_KEEP=0,LAZY_V2_GATE=0` | games +14.8 vs off (2,000 g, z 2.18, #177); SF18 −0.5 pp over 7 sets; the most consistently fast (grid −8.2%, replicates agree); has the lost-record defect (section 2) |
| fix only (keep) | `LAZY_V2_GATE=0` | SF18 −1.6 pp over 7 sets, level with keep_gate (+0.3); grid −4.8%; no games |
| keep_g3 | `LAZY_V2_GATE=0,LAZY_V2_GUARDS=3` | games +0.3 vs off (1,200 g); weakest on passed pawns (section 8) |
| keep_m1000 | `LAZY_V2_GATE=0,LAZY_V2_M=1000,LAZY_V2_M_CHEAP=2000` | **FAILED the SF18 leg** (#184: −4.2 pp vs off at equal nodes, z −1.54); 3.5x keep's misses |

The ship (owner 11-09): "given the evidence we can ship this, but it seems we must monitor this as we continue on, since there
are some weaknesses." It met the owner's lazy-eval bar ("not harmful" in games, both timed legs) and missed the strict ship rule
narrowly on two legs (self-play z 1.86 against +2σ; SF18 z −1.24 on the fresh seeds against −1σ). keep_gate was the only variant
with all three legs measured. **The weaknesses to monitor are the watch list at the top of section 7.**

## 1. What it does

Three search sites prune or cut once the static eval is past a bound. At those sites, and only on their cut side, the search
**asks** the eval: "I only need to know whether you are past `need`." The eval computes its cheap terms, forms an estimate of
the full value, and if the estimate clears the bound by a margin it returns the estimate at once, skipping king safety,
mobility, threats, pawns, passers and the rest (about nine tenths of the eval's work). Otherwise it finishes normally.

- The site then cuts or prunes with the returned value, so nothing is searched under a lazy value.
- **A lazy value is never cached** (eval cache, TT). Only full evals are stored, so a lazy value cannot reach a later search.
- The request is window-aware: it carries the site's bound and direction, not a fixed threshold.

## 2. The estimate

`estimate = cheap part + the parent's positional part`

- **Cheap part**: material, PST, bishop pair, Kaufman imbalance, narrow material classes (everything computed before the
  attack build).
- **Positional part** of a position = its full eval − its cheap part. Every full eval on the search path records its
  positional part by ply (`g_lazy_ply[history size & 2047]`, with a key of the position's bitboards, side, castling and
  en passant); an eval cache hit records the value carried in the cache entry's padding. A child reads the record one ply up
  only when the key matches its own parent position.
- **No parent record**: the cheap part alone, with the wider margin `LAZY_V2_M_CHEAP` (or no exit if that is 0).

Step 0b measured the estimate's gap to the full eval: median 0.35 pawns, p90 1.2, p99 2.6 (the cheap part alone: median 0.8,
p99 4.8).

**The lost-record defect (build 1; fixed by `LAZY_V2_KEEP=1`).** The null-move search flips the side to move in place, in
the same history slot, so its eval overwrote the node's record; every child searched after a failed null move then had no
parent value and fell to the cheap path. Lazy returns and mate scores also wrote "unknown" over a valid record. KEEP saves
and restores the record around the null search and stops unknown values overwriting. A record is used only when its key
matches, so a kept older record is always correct. Effect at depth 10: parent known on 70.6% → 82.5% of asks. Build 1's
extra cheap-path cut-offs had also been saving nodes, so the fix alone is more accurate but slower (section 8).

## 3. The decision and the guards

```
M = (parent known ? LAZY_V2_M : LAZY_V2_M_CHEAP) * site scale / 100
exit when  estimate >= bound + M   (site cuts above the bound)
      or   estimate <= bound - M   (site cuts below the bound)
and no guard applies
```

| guard bit | no exit when | why (step 0, 11-07) |
|---|---|---|
| 1 crowded king | 2+ enemy knights / bishops / rooks / queens within 2 squares (king distance) of either king | these carry 5x the gap tail |
| 2 PV | the window is wider than one (applied at the request: stand-pat and futility; reverse futility is non-PV already) | PV misses 2.3x |
| 4 advanced passer | a passed pawn on its 6th or 7th rank (pawn entry, hashed) | passers 1.6x; the literature's classic hazard |

Guards 1 and 4 are checked only once the estimate has cleared its bound, so their cost falls on calls about to return early.

**The gate by the last move (`LAZY_V2_GATE`, build 3).** Checked before the request is armed, from the last two history entries:

| gate bit | no lazy exit when the position was reached by | probe 11-08 (#183, keep_m1000's margins) |
|---|---|---|
| 1 capture | a move that removed an enemy piece (en passant included; a capturing promotion is not gated) | 9.2% of fires, 43.4% of misses |
| 2 null move | the null move (the side to move equals the position one ply back: the null search flips it in place) | 1.4% of fires, 9.4% of misses |

This is the owner's idea from 11-08: bar the lazy exit where search itself would not trust a static value, as search exempts
captures and the PV from its own pruning. A position just after a capture is mid-exchange, so its positional part moves most
from its parent's; after a null move the parent is the same position with the other side to move. A refused request is a full
eval. Gates the probe tested and rejected (removed no more misses than fires): after a king move, after a promotion or a push to
the 6th / 7th rank, reverse futility at depth ≥ 4.

## 4. The sites

| site | where | `need` (max side / min side) | search's own conditions it inherits | misses per fire (step 0b, build 1 era) |
|---|---|---|---|---|
| stand-pat (bit 1) | qsearch, before the stand-pat cutoff | beta / alpha | every qsearch node that reaches its stand-pat (no exemption beyond the PV guard) | 0.9% |
| reverse futility (bit 2) | main search, the RFP static eval | beta + RFP_MARGIN × depth / alpha − RFP_MARGIN × depth | non-PV, not in check, depth `RFP_MIN_DEPTH`-`RFP_MAX_DEPTH`, bounds not mate scores | 0.4% |
| futility of a child (bit 4) | main search, the futility eval of a late move | beta + margin + 1 / alpha − margin − 1 (`FUTILITY_MARGINS_EFF`) | LMR-eligible late quiet moves only (no captures, checks, promotions, killers / counter, passer pushes, pins, pawn-only positions, in check), remaining depth 2-4 | 0.1% |

"Miss" = the lazy value changed the site's decision against the full eval. The site that inherits search's full exemption list
misses a ninth as often per fire as the site that inherits none.

## 5. The knobs (defaults)

Header defaults are 0 (v1 and the gens before 7.1 stay off); the v2 shipped preset sets `LAZY_V2 7`, `LAZY_V2_KEEP 1`,
`LAZY_V2_GATE 3` from gen 7.1, before the start-up reads, so the environment or `Knobs` still override them.

| knob | header default (gen 7.1) | meaning |
|---|---|---|
| `LAZY_V2` | 0 (7) | sites, bits: 1 stand-pat, 2 reverse futility, 4 futility of a child; 0 = off, byte-identical |
| `LAZY_V2_M` | 1500 | margin with the parent's positional part, millipawns |
| `LAZY_V2_M_CHEAP` | 3000 | margin with the cheap part alone; 0 = no exit without a parent value |
| `LAZY_V2_GUARDS` | 7 | bits: 1 crowded king, 2 PV, 4 advanced passer |
| `LAZY_V2_S_QS` / `S_RFP` / `S_FUT` | 100 | per-site margin scale, percent of both margins |
| `LAZY_V2_KEEP` | 0 (1) | 1 = keep the per-ply records across the null search and against unknown values |
| `LAZY_V2_GATE` | 0 (3) | bits: 1 no exit after a capture, 2 none after a null move (build 3 and later) |

Every knob is env-wired and settable through the UCI `Knobs` option. Knobs latch at engine start: one process per setting.

## 6. Operating it

**Turning it on.** UCI: `setoption name Knobs value LAZY_V2=7,LAZY_V2_KEEP=1,...`; fastchess: `option.Knobs=LAZY_V2=7,...`
(never `option.Knob_X`, which is silently dropped; assert 0 "have option" warnings); env for the Cython path. The 11-08 builds
checked that the Knobs option and env give the same bench.

**Fingerprints** (`bench`, WAC 300 at depth 10, binaries `chess_engine_uci_lazy2` and `chess_engine_uci_lazy3`, which agree on
every lazy2 arm):

| variant | bench |
|---|---|
| off | 246 / 36,509,830 |
| build 1 (`LAZY_V2=7`) | 245 / 37,305,726 |
| fix only | 245 / 38,661,603 |
| keep_g3 | 245 / 38,269,252 |
| keep_m1000 | 249 / 37,197,972 |
| keep_gate (lazy3) | 247 / 39,852,210 |
| keep + `GATE=1` / `GATE=2` (lazy3) | 250 / 40,135,697 · 249 / 36,922,472 |

With `LAZY_V2` on, the bench also prints `info string lazy eval: F lazy returns of A evals asked; parent known on P;
returns/asks by site: stand-pat a/b rfp c/d futility e/f` and, with a gate on, `; refused by the gate N`.

**Binaries** (`build_uci/`): **production `chess_engine_uci` == `chess_engine_uci_g71pgo`** (gen 7.1, PGO, profile
`/mnt/e/chess_data/pgo_g71`, queue #188; gen 7 stays as `chess_engine_uci_g7pgo`). Development builds, none PGO:
`chess_engine_uci_lazy` (build 1), `chess_engine_uci_lazy2` (build 2, all knobs but the gate), `chess_engine_uci_lazy3` (build 3,
all knobs, lazy off by default), `chess_engine_uci_lzprobe2` (the context probe), `chess_engine_uci_orc` (lazy2 plus the oracle
memo cleared at ucinewgame), `chess_engine_uci_lzprobe` / `lzplain` (11-07). On g71pgo the default bench is 247 / 39,852,210 and
`LAZY_V2=0` gives 246 / 36,509,830, the same as keep_gate's knobs and off on lazy3.

**The probe.** `EXTRA_FLAGS=-DLAZY_PROBE` builds log sampled fresh evals with the site, window, every eval stage, the board
features, the move that led to the position (`mv`) and a capture near a king (`kz`); `diagnostics/_lazy_probe_read.py` reads them
(gap by feature, fire and miss rates, the inherited estimate; section 7 with `ONLY_CONTEXT=1` splits by site, last move and depth
and prices gates). `build_rule` in the reader simulates any margins and guards on the same rows, so a candidate rule can be
priced before it is built. Rows in `E:\chess_data\lazy\` (context probe: `lazy\c\`). Since 11-08 the probe's records follow
`LAZY_V2_KEEP` (parent coverage 77.6% with KEEP).

**The test kit for any lazy build** (owner requirement 11-07: critical situations by theme, lazy on vs off, against how much the
rest gains):
- 18 Lichess theme suites × 200 (sacrifices, sequences forced into a sacrifice, mates in 2-5, attraction, deflection, clearance,
  interference, quiet and defensive moves, exposed king, kingside attack, x-ray, zugzwang, advanced pawn, crushing endgames):
  `E:\chess_data\puzzles\themes\`, built by `diagnostics/_build_theme_suites.py` (seed 1107).
- 5 passed-pawn suites × 300: `E:\chess_data\puzzles\passer\` (`GROUP=passer`, seed 1108).
- Fixed depth: the UCI `bench FILE DEPTH` (totals; the grid in `selfplay/_queue_178.sh`), or `diagnostics/_theme_movetime.py
  BINARY CORE dN KNOBS FILES` with `EACH=DIR` for per-position results (paired comparison, `selfplay/_queue_179.sh`).
- Equal time: `_theme_movetime.py` with seconds per move (0.25 s used), both arms at once on separate cores
  (`selfplay/_queue_177.sh`). Lazy off read 3,728 and 3,726 of 4,124 on two nights: suites within ±2.
- Against reference engines at equal work: `_theme_movetime.py` with `nN` (nodes per move) drives Stockfish too (`UCI_OPTS` for
  its options); `selfplay/_queue_180.sh` runs SF11, SF15.1 classical, SF18 and ours on every suite at 100k and 400k nodes.
- Games: 10+0.1 UHO, fastchess, the candidate vs `LAZY_V2=0` on the same binary (`selfplay/_queue_177.sh`).
- **SF18 at equal nodes** (the accuracy cost alone, the most sensitive instrument so far): ours at 250,000 nodes against SF18 at
  1,100, fastchess `-each tc=inf` with per-engine `nodes=` (pure `go nodes`), 250-game chunks, the candidate and lazy off on the
  same openings (`selfplay/_queue_184.sh`, `_queue_185.sh`). Node-limited, so safe beside the owner's evening.

**Timing caveat.** Time to depth on the grid moves up to 6% between replicates of one arm, with arms early in a replicate
slower; run two replicates in reversed order and read the mean. Compare arms on time, never on nodes.

## 7. Weaknesses and open items

**Watch list since the ship (owner 11-09: "we must monitor this as we continue on").**
- **W1, the equal-node accuracy cost.** Every lazy variant reads 0.5-1.6 pp below off against SF18 at equal nodes, keep_gate
  −1.0 over 8 sets (−2.1 on #187's fresh 5). After any pruning change (each search v2 step, the margins re-sweep) or eval change
  that widens the positional swing (a retune, new king safety), re-run the SF18 leg on FRESH seeds: default vs `LAZY_V2=0`,
  250k vs 1,100 nodes, both on the same openings (`selfplay/_queue_187.sh` is the template).
  **11-10: CLOSED AS LEVEL on the registered read** (#189 + #190 / #192, 9 fresh sets, 2,250 g per arm; level if > −1σ):
  gen 7.1 − `LAZY_V2=0` **+0.13 pp ± 2.49, z +0.10** (the 6 sets of #190 / #192 alone +2.27 pp, z +1.45; #189's 3 −4.1). The
  earlier −1 to −2 pp was seed noise. The re-run duty after each pruning or eval change stays (`selfplay/_queue_192.sh` is
  the newer template: complete chunks only, every helper variable local).
- **W2, the gate is unproven in games.** On SF18 gate ≈ keep ≈ build 1 (#187 refuted "the gate matters" on fresh seeds). Its case
  is the probe's misses. Re-price it with the probe when the depth or the search changes.
- **W3, speed to depth is noisy.** keep_gate's two grid replicates read −10.0% and −0.1%; build 1's agree at −7.6 / −8.8%. Real
  play is +6.3% nps (#185). Re-read the grid with more replicates before attributing speed to the gate.
- **W4, corrhist. FIXED IN CODE 11-09** (item 3 below): the exit now decides on the corrected value; checked on
  `chess_engine_uci_lazy4`.
- **W5, the gain is unresolved.** Equal-time self-play leaned positive in all four chunks (+12.9, z 1.86), below +2σ.

1. **The passer guard is unresolved.** Dropping it (keep_g3) is weakest on the passed-pawn suites at both depths (z +1.24 and
   +1.92 against the fix alone, short of the registered 2.0, the same sign, losses in pawn and rook endgames). Kept on.
2. **The gate is a first cut** (build 3; the context probe of 11-08 measured where build 2 misses). Its known limits, the
   improvements to make as time allows:
   - what it leaves is mostly stand-pat at the qsearch entry after a quiet or king move (at keep_m1000's margins, 16% and 12% of
     all misses, 0.5% and 1.1% per fire). The existing per-site scale `LAZY_V2_S_QS` is the first knob to try there, priced on
     the probe rows first (`build_rule`); qsearch positions below the entry are reached mostly by captures, so the gate already
     covers most of them;
   - it is all-or-nothing: a raised margin after a capture (instead of no exit) might keep some fires cheaply;
   - the cheap path (no parent value) holds 27% of the misses for 10% of the fires, just short of the 3x bar; with search v2's
     per-ply stack the parent value would be known nearly always, and this path would mostly vanish;
   - **narrower margins buy speed with the worst fires** (keep_m1000's extra fires miss at 3-6% each, and it failed the SF18
     leg). Do not narrow the margins again without the SF18 leg at equal nodes.
3. **Corrhist (fixed 11-09).** The exit used to decide on the uncorrected estimate, and the correction was added after it.
   With the shipped weights the correction is at most 350 + 2 × 400 = 1,150 mp, below the smallest margin (1,500), so every
   lazy return still cut. But a correction toward the bound shrank the margin left for the estimate's error to as little as
   350 mp. Now the reverse-futility and stand-pat sites read the correction (CORR2, and the old ENABLE_CORR_HIST) before the
   eval and pass the bound minus it (`lazy_request`). A lazy return therefore always cuts on the corrected value with the full
   margin. A counter checks it: `g_lazy_nocut`, printed by `bench` as "failed to cut N" whenever a correction is on; it must
   read 0. Checks on `chess_engine_uci_lazy4` (plain build of the fix):

   | setting | result |
   |---|---|
   | default | byte-identical, 247 / 39,852,210 |
   | `LAZY_V2=0` | 246 / 36,509,830 |
   | `CORR2=1,LAZY_V2=0` | equals g71pgo (250 / 36,797,138) |
   | `CORR2=1`, old rule (g71pgo) | 251 / 37,221,047 |
   | `CORR2=1`, new rule | 248 / 37,975,594; failed to cut 0 |
   | `CORR2=1`, lazy margins at 50% | failed to cut 0 |
   | `CORR2=1`, double weights | failed to cut 0 |

   Futility of a child takes no correction, so it is unaffected.
4. **The margins fit today's eval.** They are set against how far the positional part can swing. Any eval change that widens
   that swing (new king safety, a retune) raises the miss rate: re-check the guards and margins after such a change.
5. **Ordering with the margins re-sweep.** The fire rate depends on the reverse-futility and futility margins (the bound
   includes them). Lazy eval shipped first (gen 7.1), so the re-sweep tunes the margins with it on.
6. **The cheap part is not incremental.** It is about a tenth of the eval, so incremental material / PST is a refinement, not
   the prize; the fire rate decides the prize.
7. **Records travel through a side table keyed by position.** A real per-ply search stack (search v2) would make the parent
   value exact and near 100%, and remove this class of defect.
8. **The Elo is below one run's resolution.** Pooled lazy on vs off is about +9 ± 10 over 3,200 games; the speed alone predicts
   low single digits. Variants are chosen on the instruments that resolve (time to depth, fixed-depth and equal-time suites,
   the probe's misses per fire, and SF18 at equal nodes, which resolved keep_m1000's cost where self-play could not).
9. **Passed pawns are a weakness of the engine, not of lazy eval.** At equal nodes (#180) SF11 / SF15c / SF18 solve 1,478 /
   1,481 / 1,498 of the 1,500 passer positions at 400k nodes against our 1,360; lazy eval moves ours by under 10. With SF11's
   eval in our search (#182), rook and minor / queen endgames with a passer gain, pawn endings lose: the gap is partly eval
   (piece endgames) and partly search (pawn endings). Both belong to the search v2 and endgame arcs, not to lazy eval.

**Search v2 hooks** (owner 11-08 asked whether search v2 can harden it): a per-ply stack (exact parent values, the eval two
plies back); search v2's criticality signals as gates (tt-PV, singular / check extensions, cut-node, the null-move threat,
improving); learned margins from history-style tables (IvanHoe's positional gain per move, Schröder's adaptive margin); a
cheaper node (staged move generation) raising eval's share and so the prize; possibly a bound-typed eval cache. Risks: more
eval-consuming prune sites (why Komodo and Stockfish found lazy eval incompatible) and a TT-stored static eval shrinking the
prize. Re-measure at each search v2 step; keep the window-aware request as the contract every new site uses.

## 8. Evidence

Depth 10 grid (22 sets: WAC, STS300, ksattack, 400 game positions, 18 themes; two replicates), against off:

| variant | time to depth | nodes | nps | themes (of 3,600; off 3,282) | WAC (off 246) | lazy % of asks | parent known |
|---|---|---|---|---|---|---|---|
| build 1 | −8.3% | −3.3% | +5.5% | 3,275 | 245 | 42.1 | 70.6% |
| fix only | −5.2% | −2.0% | +3.3% | 3,285 | 245 | 42.9 | 82.5% |
| keep_g3 | −9.7% | −2.8% | +7.6% | 3,279 | 245 | 49.1 | 82.9% |
| keep_m1000 | −8.0% | −3.9% | +4.5% | 3,276 | 249 | 47.4 | 82.6% |

The same grid on lazy3 (#186, 11-09; replicates in brackets, off moved 5.5% between them): build 1 −8.2% (−7.6 / −8.8), keep −4.8%
(−7.0 / −2.4), **keep_gate −5.1% (−10.0 / −0.1)**, keep_m1000 −9.9% (−14.7 / −4.7); nodes −3.3 / −2.0 / −1.4 / −3.9%; themes 3,275 /
3,285 / 3,281 / 3,276 (off 3,282); WAC 245 / 245 / 247 / 249; lazy % of asks 42.1 / 42.9 / 58.6 / 47.4 (keep_gate: of the asks the
gate let through); parent known 70.6 / 82.5 / 85.2 / 82.6%.

Passed-pawn suites, fixed depth (of 1,500; paired z on the positions only one arm solves):

| variant | depth 10 | depth 12 | z vs off (d10 / d12) |
|---|---|---|---|
| off | 1,277 | 1,346 | |
| build 1 | 1,274 | 1,351 | +0.42 / −0.67 |
| fix only | 1,273 | 1,348 | +0.55 / −0.25 |
| keep_g3 | 1,262 | 1,333 | +1.46 / +1.52 |
| keep_m1000 | 1,264 | 1,347 | +1.64 / −0.12 |

Games (10+0.1 UHO, fastchess, vs off on the same binary; Elo ± 95%):

| variant | games | Elo | nps | depth | themes at equal time (of 4,124) |
|---|---|---|---|---|---|
| build 1 (#177) | 2,000 | **+14.8** (+1.5 … +28.1), z 2.18 | +6.3% | 11.6 vs 11.5 | 3,749 vs 3,728 (+21) |
| keep_g3 (#178) | 1,200 | +0.3 (−17.0 … +17.6) | +8.7% | 11.7 vs 11.5 | 3,757 vs 3,726 (+31) |
| **keep_gate (#185)** | 2,000 | **+12.9** (−0.7 … +26.5), z 1.86 | +6.3% | 11.5 vs 11.4 | 5,116 vs 5,082 of 5,624 (+34; themes + passers) |

Against Mediocre (#186, 10+0.1, 300 g per arm): keep_gate 83.2% vs off 79.2%, +4.0 pp ± 5.7, z +1.37.

SF18 at equal nodes (ours 250k nodes, SF18 1,100; score vs SF18; "vs off" = against lazy off on the same openings, because the
opening sets alone moved lazy off's score by 4.4 pp between #184 and #185):

| variant | games | score | vs off (same openings) |
|---|---|---|---|
| off | 500 (#184) + 750 (#185) | 60.2% / 55.8% | |
| build 1 (#185) | 500 | 56.6% | +1.2 pp, z +0.44 |
| keep (#185) | 500 | 52.1% | −3.3 pp, z −1.20 |
| keep_m1000 (#184) | 500 | 56.0% | −4.2 pp ± 5.35, z −1.54, **FAIL** |
| **keep_gate (#185)** | 750 | 56.5% | **+0.7 pp ± 4.4, z +0.33, PASS** |

**#187, five fresh opening sets** (all four arms per set, 1,250 g per arm; registered on these sets): keep_gate − off −2.08 pp ±
3.30, z −1.24 (**the "level" bar of > −1σ FAILED**); keep_gate − keep −1.16, z −0.68 ("the gate matters" not supported); keep −
off −0.92, z −0.54 ("KEEP harmful" not supported); build 1 − off −1.20, z −0.71. Over every set both arms played (#185 + #187):
keep_gate − off −1.02 ± 2.63, z −0.76 (8 sets, 2,000 g each); keep − off −1.60, z −1.10; build 1 − off −0.51, z −0.36; keep_gate −
keep +0.29, z +0.20.

#185's reading from the table above ("the two arms that lean negative both have KEEP on and no gate") did NOT replicate on
fresh sets: every variant pays about 1 pp at equal nodes and the variants are indistinguishable. Passed-pawn suites at fixed depth (#185): keep_gate 1,271 /
1,358 at depth 10 / 12 (off 1,277 / 1,346; paired z vs off +0.90 / −1.60): level. Pinned WAC bench (#185, three rounds): time to
depth vs off keep −1.0%, keep_gate +3.2%, keep_m1000 −6.6%; nps +7.0 / +5.8 / +9.0%.

Context probe (#183, 6.15M decision rows, rule simulated on the probe's rows; fires % of asks / misses per 1,000 asks):

| margins | no gate | capture or null gate |
|---|---|---|
| 1000 / 2000 (keep_m1000) | 29.3 / 2.57 | 26.2 / 1.21 |
| 1250 / 2500 | 27.2 / 1.33 | 24.6 / 0.68 |
| 1500 / 3000 (keep / keep_gate) | 25.4 / 0.72 | **23.2 / 0.41** |

Step 0 / 0b (probe, 4.8M sampled evals, WAC / STS300 / ksattack / game positions): a position-only exit at Stockfish 11's
~8 pawns fires on 17% of evals and changes the decision on 5.8% of its fires; a window-aware exit with guards at 3 pawns on the
cheap part fires on 33% at 2.8 changes per 1,000 evals; the inherited estimate at 1.5 pawns with guards fires on 33% at 0.67
per 1,000.
