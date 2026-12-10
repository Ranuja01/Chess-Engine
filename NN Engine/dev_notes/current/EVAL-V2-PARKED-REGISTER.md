# EVAL v2 — PARKED / DEFERRED / SKIPPED REGISTER  ★ built 2026-09-20

Decision aid for the "unpark and revisit" stretch. Every parked eval item, classified by **why** it is
parked — because the distinction that matters is not *"was it tried?"* but *"was the trial READABLE?"*

**Classes:** `REJECTED` a real result exists · `UNREADABLE` measured, but the instrument was later
invalidated or the knob was dead · `NEVER-MEASURED` deferred/blocked/lapsed · `ON-RULE` failed the
>=3-of-5 reference universality bar.

⚠️ **INSTRUMENT TRUST.** §I = static accuracy vs SF18 — a STATIC PROXY. The record's own verdict: it "read
KS at −1.44% where games said +101", and **six consecutive concepts died MOVE-NULL while reading positive on
§I first**. ⇒ a §I-only verdict, positive *or* negative, is not a move-level result. ★ Asymmetry worth
keeping: instruments detect HARM better than small GAIN, so a §I-harm verdict is stronger than a §I-gain one.
STS alone is untrusted (±150 floor). Pre-2026-08-14 game harness = contamination era. TB (tablebase
win-preservation) and GAMES are trusted.

---

## ★★★ THE PATTERN: TRIGGERS THAT FIRED AND WERE NEVER CASHED

The shelter finding was not a one-off. **Multiple items are parked behind conditions that have since been
met**, and nobody went back:

| item | its recorded trigger | status |
|---|---|---|
| **tempo** | "re-test at the checkpoint margin re-sweep" | ☠️ **FIRED** — `RFP_MARGIN=1000` shipped 09-18. No re-test on record |
| **KS-B shelter** | "needs pawn structure (rung 2)" + "eval has no castling rights" | ☠️ **BOTH STALE** — rung 2 shipped; v2 reads castling rights for trapped rook |
| **corrhist** | "LAST BY NECESSITY — a residual corrector measured where the residual is huge looks essential" | ☠️ **CLEARED** — slices 1-4 are now dispositioned |
| **heat map as an ADDITION** | "if it still pays once dedicated KS / mobility exist" | ⚠️ **MET** for KS + mobility (central/space never built) |
| **weak queen** `WEAKQ_V2_PCT=25` | "inert on §I; keep-or-drop at the checkpoint" | ⚠️ checkpoint passed, never ablated |
| **KS-A frontier maps** | "cash the maps at checkpoints" | ⚠️ a checkpoint (v1-vs-v2) happened, not cashed |
| **weak-unopposed** | "revisit after passers are tuned" | ⚠️ passers shipped 09-13 |

⇒ **Add a standing step to every park: name the trigger AND who checks it.** A trigger nobody re-reads is a
silent permanent rejection.

---

## ▶️ EXECUTION ORDER AGREED 2026-09-20 (the "parked items slice")
Owner's framing: *a parked items slice before finishing things off* — precursor to corrhist, ending where
the search lane begins. Ordered by **signal per hour**, which is NOT the same as the evidence ranking below:

~~**1. Rook files**~~ ✅ **DONE 09-20 — REJECTED** → **2. `PROFILE_EVAL` on v2** (build flag) → **3. Tempo re-test** (one ladder)
→ ~~**4. `WeakUnopposed`**~~ ✅ **DONE 09-20 — BUILT, MOVE-NULL** (flat across 4 arms, no dose response; it is
a CONDITIONING of pawns v2 already penalises — `P(weak | weak_unopp) = 100%` — not the coverage addition
this register called it; knobs kept, trigger = the joint retune)
→ **5. Material taper** (games) → **6. Shelter KS-B** (needs 2 calls)
→ **7. Corrhist** (search-side; the transition item).

☠️ **Three design calls were made the same day** — see `EVAL-V2-REBUILD-LOG.md` 2026-09-20:
- **Tuning objective is STAGED** (absolute → criticality → d7 regret), judged on how much it moves CRITICAL
  positions rather than average MSE. **Blocked on DEFINING "critical" in eval terms.**
- **OvD: the CONCEPT gets a fair shot**, not the v1 implementation. ⚠️ Storm-ownership collision with KS-B
  is still unresolved and blocks item 6.
- **Corrhist is the bridge to search** — and its **attribution method must be built BEFORE** the search lane
  opens, or improvements cannot be credited.

## ★★ RANKED SHORTLIST

| # | item | why it ranks | what would be new |
|---|---|---|---|
| ~~1~~ | ~~**Rook files**~~ ☠️ **DONE 2026-09-20 — REJECTED, stays at 0** | was: built · 5/5 references · §I better 6/6 · closed on STS alone inside the floor · never regret-tested | ✅ **ANSWERED.** Ladder 50/25 · 150/67 · **367/164 (SF11's pawn conversion, 3.7× above anything previously tested)** vs a same-session neutral on the shipped base: **every arm at or below its null**, monotone with dose (−0.4 / −0.7 / −1.6pp), sign replicated on a disjoint 12,000-row set (−0.4pp) — **never positive**. Fires on 53.8%, colour-clean 0/800. Full record: `EVAL-V2-REBUILD-LOG.md` 2026-09-20 |
| **2** | **KS-B shelter, core only** | never built · **4/4 universal** · both blockers stale · a pure COVERAGE addition in the one subsystem whose gap clears the resolution bar | settle OvD-storm ownership; re-derive WEAK:ADJ; **screen before C++** |
| **3** | **Material taper** `EVAL_V2_PAWN_MG≈550` | the **largest §I effect in the whole rebuild**, explicitly recorded UNDECIDED; the only never-gamed large item. ⚠️ margins were just re-swept for a FLAT pawn, so a taper re-couples them | games with `RFP_MARGIN` co-swept — quote eval + margins together |
| **4** | **Corrhist** (search-side) | v1's closure was **STS-only, July harness, a masking q-cache, one coarse keying** — and every search sweep ran at `EVAL_ARM=0`. Ordering blocker now cleared | SF-style 4-way keying under `EVAL_ARM=1`, games-only |
| **5** | **Tempo re-test** | cheap; trigger fired with no re-run | one env ladder on the shipped config. Low prior (SF deleted tempo); if the node-step signature repeats, close for good |
| 6 | **Heat map as an ADDITION** | its retirement note names a re-entry test whose condition is now met; v1 sized it at 1.3pp on a TRUSTED instrument (regret, post-08-14), channels NOT collinear (max r=0.42); how v1's heat map and its consumers worked: `archive/eval/eval-architecture-degeneracy-map.md` §A2 | ⚠️ diagnostic only — as a ship item it violates the one-owner charter |
| 7 | **Connected pawns, RANK-FLAT form** | the exclusivity hypothesis is recorded **UNTESTED**, and the untried form is named in the knob comment. Its "once central exists" trigger is DEAD (central never built) | the rank-flat shape only |
| 8 | **Capgains horizon diagnostic** | not a port — its entry condition is a demonstration **nobody has run** | a v2 horizon-failure corpus; design colour-BLIND |
| 9 | threats · space · OvD-v2 · winnability core · weak-unopposed | each has an unfired named trigger (lazy-eval lane / closed-centre corpus / collinearity gate / `eg_total` / passers) | only once the trigger is actually built — no re-run of the same reads |

---

## ☠️ GENUINELY DEAD — DO NOT REOPEN

- **tier-2b** (33/33) and the **scale pair** (35/35) — tablebase ground truth, zero headroom.
- **KPvK won-case · rule-50 · mate drive · convertibility scale** *as Elo work* — the endgame family has no
  eval-shaped headroom (5 failures / 315, four of them only-move). Architecture / teacher value only.
- **central** (0/5, and our error is *smallest* in contested-centre positions) · **knight pair + openness
  scaling** (0/5) · **rook on 7th** (2/5) · **shelter→danger feedback** (2/4) · **castling MAX** (SF-only).
- **latent_threat** — changed **0 moves in 5,000 positions**; KS-A is its successor.
- **piece_value_boost** — harmful on 6/6 corpora, and it reads capgain-mutated piece values.
- **Kaufman** verbatim + derived cells — three parameterisations harmful across five magnitudes.
  ⚠️ §I-only, but harm-side, so the direction is the trustworthy one. Not worth a games night.
- **Flat bishop pair · `MOB_V2_SAFE` · long diagonal** — measured §I losses with no mechanism story to
  overturn them.

---

## ⚠️ ITEMS WHOSE CLOSURE IS WEAKER THAN IT LOOKS

Recorded here so nobody quotes them as settled:
- ~~**Rook files** — STS alone, entirely inside the floor.~~ ☠️ **SETTLED 2026-09-20: now genuinely closed**
  on two disjoint move-level sets (see the shortlist row). ★ The item that motivated this whole section
  turned out to be a real null — which is a result, not a wasted day: it was the cheapest one to settle, and
  it was blocking a slot in every future regression bundle.
- **Corrhist** — STS + July harness + q-cache masking + `EVAL_ARM=0`.
- **Convertibility / endgame scale** — "−3.3 STS / −3 WAC", June, contamination era, inside the floor.
- **Winnability (v1)** — the first descent "tried it on every pass and selected none. Reported as a clean
  null. It was an artifact" (dead knob).
- **pawn_majority** — contamination-era harness; 0/5 as a standalone anyway.
- **Space (Ethereal linear form)** — INERT inside the ±0.05 §I floor, i.e. unreadable rather than refuted.
  Its named prerequisite (a purpose-built closed-centre corpus) was never built.
- **`LATENT_V2_PCT`** — one unattributed "our LATENT null"; instrument not stated. 0/5 references.
- **Bishop pair** — §I-rejected, but the MOVE read was an unresolved null both corpora.

---

---

# ★★ COMPANION: UNIVERSAL REFERENCE TERMS v2 HAS NEVER BUILT  (contrast, 2026-09-20)

Four engines (SF11 · SF15.1 · Ethereal @0e47e9b · Weiss @c735b8f). ⚠️ **SF11 and SF15.1 are ONE LINEAGE**, so
a "3/4" carrying both SFs is really **two independent designs** — noted per row.

| # | term | support | where it lives in the references | new input needed? | our record |
|---|---|---|---|---|---|
| **1** | **King far from pawns / pawnless flank** | **3/4** (2 designs) | SF `PawnlessFlank S(17,95)` + `−S(0, 16·minPawnDist)` (pawns.cpp); Ethereal `KingPawnFileProximity[8]`, S(36,46)…S(−12,−75) | **none** — king square + pawn bitboard | ☠️ **NEVER TRIED, NEVER CONSIDERED.** No knob, nothing in `eval_v2.cpp`, and **absent from the KS rung's own 14-component audit** |
| **2** | **Minor-piece distance to own king** (`KingProtector` / `KnightInSiberia`) | **3/4** (2 shapes) | SF `S(7,8)`×Chebyshev; Ethereal `KnightInSiberia[4]` S(−9,−6)…S(−47,−19), dead-band ≥4, knights only | none | ⚠️ **DEFERRED ON A HYPOTHESIS THAT IS FALSE IN v2** — "overlaps KS zone defence". **v2's KS-A carries NO defender count at all** (SF's knight-defender is DEFER #11), so the slot it was said to overlap is EMPTY |
| **3** | **Weak pawn on a half-open file** (`WeakUnopposed`) | ★ **4/4 — the only unanimous one** | SF `S(13,27)` on isolated/backward when `!opposed`; Ethereal `PawnBackwards[open][rank]`; Weiss `PawnOpen S(-10,-15)` + `PawnBackOpen S(-28,-12)` | **none — `opposed[]` and `halfOpen[]` already exist in v2** | ⚠️ **DROPPED PRE-BUILD ON A CO-OCCURRENCE ARGUMENT, NEVER MEASURED** ("fires mostly on pawns the passer term will reward, 4.27×"). ☠️ **SF deliberately pays BOTH** `WeakUnopposed` and the passer on the same pawn |
| **4** | **Rook / queen behind a passer** ☠️ **NOT A SMALL BUILD — see the 09-21 line read** | **3/4** (2 designs) | SF: own R/Q behind ⇒ `k += 5`, a rung on the PATH-SAFETY LADDER (`unsafeSquares` / `blockSq` empty / stop-square defended ⇒ k = 35/20/9/0), then × `w = 5r−13`. **Max increment 85, not ~110** (w = 17 at the 7th rank). Enemy behind ⇒ the whole span stays unsafe, so k collapses. Weiss `PassedRookBack S(21,46)` flat, own ROOK only | ☠️ **v2 HAS NO LADDER FOR IT TO JOIN** — `passer_value_mp` has the `w` multiplier but no `unsafeSquares`, no `blockSq`-empty test, no stop-square-defended test. Porting "SF's form" means building the ladder FIRST; attaching the +5 standalone is a THIRD form, neither SF's nor Weiss's | ☠️ **SCHEDULED FOR "RUNG 6", NEVER BUILT.** Rung 6 never reads the passed mask; zero hits for `rook.?behind` in `eval_v2.cpp`. v1's `ROOK_PASSER_OWN/ENEMY` is dead |

### ★★★ THE PATTERN REPEATS — three of four were REASONED away, not measured
- #3 dropped on a **co-occurrence argument**, #2 on an **overlap hypothesis** (false in v2), #4 on
  **scheduling** (the rung shipped without it). Only #1 was never thought of at all.
- ⇒ **#4 is an EIGHTH lapsed trigger**, alongside the seven above. The failure mode is systemic, not
  incidental: items die by reasoning in a design doc and are never revisited as measurements.

### ▶️ CHEAPEST FIRST
☠️ **#3 WeakUnopposed — BUILT AND MEASURED 2026-09-20: MOVE-NULL.** Flat at 49.3 / 49.3 / 50.1 against a
49.8 null across both shapes and a 2× magnitude range, no dose ordering. ★ And the pre-build overlap read
explains it: `P(weak | weak_unopp) = 100%` ⇒ it is a **conditioning of pawns v2 already penalises**, not the
"pure coverage addition" this document called it. ⇒ the **4/4-unanimous argument is now empirically spent**
on the one term where it was strongest. Knobs kept at 0; trigger = the joint retune.
Original framing, kept for the record: **#3 WeakUnopposed** is the standout: **4/4 universal**, inputs
**already computed** in v2's `PawnEntry`, never measured, and the argument that killed it is contradicted by
SF's own design. Then **#1** (needs
nothing but king square + pawns, and was never even considered). **#2** needs its overlap claim re-checked
against v2 rather than v1. **#4** is a multiplier path in SF, not an additive one — port the shape, not the
constant.

### ☠️ SINGLE-LINEAGE — skip per the >=3-of-5 rule (recorded so they are not re-derived)
King-flank attack/defence (2/4) · pinned-pieces-in-kingDanger (2/4 — ⚠️ though `MOB_V2_PIN` has since built
the pin machinery) · shelter castling-MAX (2/4) · Weiss `KingLineDanger` (1/4) · Ethereal `KingDefenders[12]`
(1/4) · closedness-conditioned piece values (1/4; v1 built it, dead code) · `PassedFile` (2/4) ·
Weiss `PassedSquare` (1/4; v2 has exact KPK) · `WeakLever` (2/4) · `RookOnClosedFile` (1/4, **no record hit
at all**) · `PawnDoubled2` (1/4, no record hit) · rook/bishop-on-king-ring · `BishopXRayPawns` ·
`RookOnQueenFile` · Ethereal `RookOnSeventh` · `ThreatOverloadedPieces` · `WeakQueenProtection`.

### ✅ RESOLVED BY LINE READ 2026-09-21 (engine-contrast agent, sources read directly)
- ~~Ethereal's lack of a rook-behind-passer~~ **CONFIRMED** — `evaluatePassed` read in full, no rook/queen
  reference. #4 stands at **3/4**.
- ☠️ **CORRECTION — "exclude shelter pawns attacked by enemy pawns" is 2/4, NOT 3/4.** SF15.1
  (`pawns.cpp:236`) and Weiss do; **SF11 (`pawns.cpp:191`) and Ethereal do NOT** — the SF lineage splits
  internally on it. Any "3/4" claim elsewhere in the record inherits this error.
- ☠️ **CORRECTION — #2's premise is only half true.** "v2's KS-A carries NO defender count" is right as a
  COUNT, but defence already enters KS-A through the `weak` set (`eval_v2.cpp:529`) and the safe-check set
  (`:543`). The KingProtector overlap is **partial, not empty** — a minor beside our king already lowers
  KS-A units. ⚠️ SF pays `KingProtector` anyway AND carries a separate knight-defender term v2 lacks.
- ☠️ **CORRECTION — the "rung 6 collision" (rook-behind × rook-on-open-file) is overstated.** Own rook
  behind our OWN passer is **mutually exclusive** with rook-on-file by construction (our pawn is on the
  file, so it is not own-semi-open). Only the ENEMY-passer case can co-fire.
- ⚠️ **SYMMETRY HAZARD for any shelter port:** Ethereal's `KingShelter` second index is the **ABSOLUTE
  file**, an asymmetric table — a verbatim port fails `_eval_symmetry.py`'s file-mirror check exactly as
  `PawnIsolated` did. SF's `map_to_queenside` tables are symmetric by construction.
- ★ **SF DOUBLE-WIRES SHELTER:** the score seeds `king()` directly AND feeds `kingDanger` as `−6·mg/8`
  (`evaluate.cpp:384`, `:455`). "Build shelter" is really "choose one channel or both" — a design decision,
  not a port.
- Still open: SF15.1's `WeakUnopposed` line was not read directly (only `WeakLever` was) — moot, the term
  measured null on 2026-09-20.
- ⚠️ Ethereal/Weiss were read at GitHub `master`, NOT the register's pinned commits (@0e47e9b / @c735b8f);
  constants may differ from the pins.

---


## ★ REVIVAL ROUND 2026-10-05/07 (C3 doc §20-21a) — every item MEASURED on the depth target + games
| item | outcome | where it goes |
|---|---|---|
| connected pawns (rank-flat form #7 above, and the shipped form) | ✅ SHIPPED 10-04 (CONN_MAG 21 / SUPPORT 99 / EG_RATIO 101; +14.5 ± 7.7) | done |
| threats (all 6 legs, Kaufman-style per-leg fit) | ☠️ CLOSED on a fair test (joint −0.01%; tactical ⇒ search's) | search phase only (threat-aware ordering) |
| material taper · space · long diagonal · reach · latent · placement bundle | null on the depth target (all fire) | final retune at 0 |
| rook files · winnability +PASSED | small (−0.21% / −0.33%) | final retune |
| Kaufman depth re-fit · mobility cells · king protector (C3-c) · KFL+PST pair | gated, NOT shipped (combined 0.9σ / SF 0 / instruments split / instruments split) | ✅ **done: all fitted jointly in the 10-11 structural retune (gen 2: KFL and KPROT switched on, Kaufman cells, C1 mobility, PST) and live in every gen since.** Not open; the 10-29 "re-screen" proposal was stale (found 11-02) |
| heat map | v1-only — never built for v2 | unbuilt |
| tempo | = the STM nuisance (~+8 cp) — not separable here | search phase / final retune |

## ★ POT PHASE (2026-10-13 → 10-19) — parked items and their RE-READ TRIGGERS (POT brief §5-§5o)

| item | state | evidence | re-read trigger |
|---|---|---|---|
| **Minor-ending over-confidence / ONEMINOR cell** (owner 10-19: "keep in mind, may return one day") | SHIPPED in C64 (games +); static WDL says mis-calibrated | WDL: minors-only need scale 1.91 vs 2.82 global (we over-state edges ~1.5×); ONEMINOR=16 raises WDL MSE +14% where it fires; games by start type: one-minor starts pooled z ≈ +2.9 | **the final retune** (fit on SF18 WDL labels, not fixed-formula cp) — and any SF11 minor-ending port (KNPKB / KBPKN). ★ **Earlier trigger, owner 11-30** (at the lone-minor ship): "In later UI games if we keep running into such issues, it may be worth a further investigation" ⇒ if more UI games turn on a minor-ending misread (game 57 is the first: after the lone-minor fix the engine still reads the winning 90.Kg2 at +0.93 where SF18 has +3.90, and it preferred knight moves and a pawn grab to the winning king walks at 66 / 70 / 77), open a focused investigation of the flat minor-ending read then, ahead of the final retune |
| POT race (straight-line), king-path race | PARKED at 0 (code + closure kept) | d10 −60% pawn rows with cells, d12 nothing beyond cells; move test z +1.57 / +0.63 | **search transition**: race + tightened RFP / futility / razoring margins at equal TIME (−22% pawn-ending nodes at d10) |
| Complexity scaler | PARKED (prototype) | d12 −0.41% vs ≥ 2% keep | if a search-side use of "how unresolved" is designed (LMR / time) |
| Middlegame POT (levers by who acts, storm, half-open, majority, space) | PARKED (prototype `_pot_mg_fit.py`) | A −0.46% vs control, t+16/24 ≈ −0.5%, move z −0.77; break features ≈ 0 weight | POT-as-search in the transition (game 7: a pending break pruned / not reached) |
| Preplan E1 (leader cannot create a passer → winnability), M2 (closed-file openability correction, −5.0σ target), M1 in FEEDER form on `transform_critical` / `transform_trap`, M3 (majority → passer mg feeder) | **NEVER-MEASURED** | — | narrow items, judged WHERE THEY FIRE (critical venue) on WDL labels; any time an eval slot opens |
| Learned correction (boosted trees, `_pot_gbm_ceiling.py`) | diagnostic only (owner: a model ⇒ NNUE, not trees) | −10% on fixed-formula cp label (no leakage) → gone on SF18 WDL at small n | queue #82 full-size WDL check; the NN phase (trajectory sets as data) |
| ☠️ Fixed-formula cp → win% labels | INSTRUMENT DEFECT (memory sf-cp-labels-are-material-scaled-use-wdl) | mean 15–16 win% pts from SF18's own WDL | every cross-class accuracy claim, the retune objective |

## ★ SEARCH PHASE (2026-10-27) — parked items and their RE-READ TRIGGERS

| item | state | evidence | re-read trigger |
|---|---|---|---|
| **Corrhist** (`CORR2`, SF-consensus form, 4-way keying; owner 10-27: "it could be a tuning problem if we are just using the tunings of other engines") | **PARKED AGAIN 11-10 after the margins re-sweep** (owner: "its something strong engines have though ... something to come back to. Even with NNUE engines have it"), default off, code kept; lazy eval reads the correction first since ac7ba67, so it is ready to switch on | 10+0.1 vs gen 6.2 TM, 1,000 g each: full weights −8.7 ± 18.4 · half −2.4 ± 19.6 · quarter +7.6 ± 20.0, re-run +3.5 ± 19.2 (#110), pooled ≈ +5.5 ± 14 over 2,000 g (OPTIMIZATION_LOG 10-27). **Re-sweep on gen 7.1 (#189, OPTIMIZATION_LOG 11-10):** quarter weights −0.0 ± 13.5 (2,000 g, nps −2.9%); + `RFP_MARGIN` 500 +6.9 ± 14.5 (1,750 g, nps −2.2%; c2r − c2q +6.9, under the +10 screen); SF18 at equal nodes +3.8 / +1.5 pp, Mediocre +3.5 / +4.5 pp (a shared control that drew low inflates both). Not harmful anywhere, +2σ nowhere. It has only two consumers here (reverse futility, the qsearch stand-pat). **11-13 defect (S4 read, `active/S4-NODE-EVAL-AUDIT-2026-11-13.md` D1, verified in `search_v2.cpp`): the correction is learned only at nodes that do NOT cut** (a beta cutoff returns before the update after the move loop), and not when the best move is a capture, so "eval too low" is almost never taught, against SF's update at every node end. Both CORR2 game reads above carry it (the v2 interior is a one-for-one port, INFERRED for #110 / #189) | **search v2**: once its node-entry static eval feeds the standard consumers (null-move gate, improving, futility, LMR, ProbCut), test `CORR2` on vs off behind its switch on that search, from the quarter weights with a weight sweep, and with that search's margins tuned with it on (the references tuned theirs with it on; Stockfish keeps it alongside NNUE). **First fix D1 (update at cut nodes too, as SF does) behind its own knob**: the parked reads tested a corrector that learns from one side only. Also in the final retune |
| **Threats in eval** (`THREAT_V2_*`; re-opened 10-28 by the owner: "genuine space to grow … compared to SF11 static") | **SHIPPED in gen 6.4 (10-30) at mg 50 / eg 100, with `RFP_MARGIN` 600** (OPTIMIZATION_LOG 10-30); the record below is from when it was a candidate — #114 on gen 6.3: 10+0.1 +38.4 ± 19.7 (mg 50), +31.0 ± 19.1 (mg 0), 60+0.6 +61.4 ± 42.8 (mg 50) | Closed 10-05/07 (per-leg fit, joint −0.01%, "tactical ⇒ search's"), on the cp label since found material-scaled. On SF18 WDL (10-27): static net 0 once scaled, but split by stage (egl −11.8 ± 5.4, mg +30.9 ± 16.4 vs gen 6.2; SF11 leads us egl −58, eg −84); games +7.3 ± 19.9 alone, ≈ 0 on top of ordering (#111). Knobs `THREAT_V2_MG_PCT` / `THREAT_V2_EG_PCT` (−1 = PCT) | **on gen 6.3:** (1) mg/eg pairs on static + d10 WDL per stage vs SF11; stop if none lowers egl without raising mg. (2) per-leg on WDL. (3) best pair 1,000 g at 10+0.1 and 200 g at 60+0.6, then SF18 if positive. Games ≤ 0 or SF18 < −1σ ⇒ parks to the full retune. #115 crank: with RFP_MARGIN 600 mg 50 +73.0 ± 19.3, mg 0 +39.1, RFP 600 alone −27.5 ⇒ candidate C = mg 50 / eg 100 + RFP 600. ▶️ #116: fresh seed, WAC @250k nodes, SF18 @1100 on 2 seeds, 60+0.6, Mediocre, RFP 800 / 400 plateau |
| **Threat ordering** (`THREAT_ORDER_W`) | ✅ SHIPPED gen 6.3 (10-28), W 100 | +20.9 / +21.9 vs gen 6.2 at 10+0.1 (#111, 2 seeds); 60+0.6 +41.9 ± 45.6; SF18 @1100 53.8% vs 50.4%; Mediocre +113 vs gen 6.2's +119 on the same openings (paired −6 ± 37, #112); W50 −15.3, W200 −11.5 vs W100 (#113) | — (re-check W in the full retune) |
| **Learned max positional gain per (piece, from, to)** (IvanHoe `MAX_POS_GAIN` / `AdjustPositionalGain`, Gull 3 `Delta`; found 11-07 in the lazy eval supplement) | NEVER TRIED, nothing built | IvanHoe prunes quiet checks in qsearch and low-depth quiets when `2·depth + MAX_POSITIONAL(m) + value < bound + 40 + 2·cnt`; Gull gates quiet-move generation and orders quiets with it. A move-specific futility margin, learned from full evals | **search v2** (move pruning / ordering), beside the lazy eval call sites. `LAZY-EVAL-RESEARCH-2026-10-30.md` §1b |

## ★ TRANSITION ARC, EVAL LEG (2026-10-30 →) — parked items and their RE-READ TRIGGERS

| item | state | evidence | re-read trigger |
|---|---|---|---|
| **Endgame caps** at SF15.1's values (`POT_V2_WIN_OCBX −42 / OCBX_PC 3, ROOKE −28, QNOQ −27 / QNOQ_MINOR 3, LONEMINOR −64`) | PARKED 10-31, knobs kept at 0 | static eg WDL −5.8% (scaling swap −12.7% → −2.4%); games vs gen 6.4: +13.9 ± 18.9 (#119), −2.8 ± 20.1 (#122), + RFP 500 +7.0 ± 19.1, 60+0.6 −8.7 ± 42.9 (#124); **transition starts +12.9 ± 14.5 (#131), +5.2 ± 13.9 (#132) ⇒ pooled +9.0 ± 10.0 (z 1.77)**; capped-ending starts (`capped.epd`) +9.7 ± 13.4, −1.0 ± 14.0 ⇒ pooled +4.3 ± 9.7 (#134); the two unselected replicates pool to +2.1 ± 9.9, so a few Elo at most where they fire; **owner 11-02: PARKED** (not the narrow-item pool) | **the final retune** (fitted jointly with the scale, on SF18 WDL) · or the scale moved onto the eg leg (§3 item 5). They overlap the damp threshold (both shrink drawish edges): if the damp ships, re-judge the caps on top of it, not on gen 6.4 |
| **Damp-only drawishness threshold** (`WIN_V2=1, WIN_V2_DAMP=1, WIN_V2_PHASE_MAX=0, WIN_V2_SKIP_PAWNEND=1`, SF11 ×4.69) | PARKED 10-31, default off, code kept | static eg WDL −2.9%, symmetry clean; games vs gen 6.4: alone −5.9 ± 19.9 (#124); + RFP 500 +15.3, +20.2 (#124 / #125) but RFP 500 alone +13.6, +10.4 (#125 / #126); **head to head damp + 500 vs 500 −20.9 ± 17.9 (#126)**; transition starts −0.4 ± 13.9 (#131), so null where it fires too | **the final retune** (weights fitted on SF18 WDL with the scale and the caps, not SF11's ×4.69) |
| **Passer prune exemption** `ENABLE_PASSER_PRUNE_EXEMPT=1` (span-checked true passers, landing rank ≥ 5, out of LMP / LMR) | default 0, code kept | UI game 2 move 11: finds Kf1 at d13-15 where shipped never does; eg_critical 928 g +4.5 ± 10.6 (#124); bench +2.9% nodes | **search arc**: judge with the selectivity rework, on a venue built from positions where a passer run decides (UI blunder set) |
| **FIX_LMR_EG** (move-number LMR in light endgames) | FAILED, default 0 | −19.8 ± 12.5 on eg_critical (#120): the light-endgame bypass is a productive bug | **search arc**: test reducing LESS there, not more |
| **Pinned defenders** `KS_V2_PIN_DEF=1` (a pinned own defender attacks only along its pin ray, in KS's private defender map) | PARKED 11-01, default 0, code kept (rebuild only when a non-pawn defender is pinned: result-identical, no bench cost) | games vs gen 6.4, UHO 10+0.1: +2.8 ± 19.0 (#129 `pin`); with `KS_V2_BLOCKERS=0` +0.7 ± 18.7 (#129 `pin_b0`), so BLOCKERS −20 vs 0 is also flat. Both under the +8 replicate bar (owner 11-01); depth-fit refresh and BLOCKERS refit not built | **the final retune** (fit KS with PIN_DEF on, on a refreshed depth-fit base) · or a KS venue built from positions where a pinned defender decides |
| **K+B+N vs K technique** (owner 11-03: "sure", park it) | NEVER BUILT — found 11-03 in a UI test | UI test at 60+0.6, `8/8/8/4k3/8/8/8/1NB1K3 w - - 0 1` (dark bishop) vs SF18 defending: we drove the king to **a8, the wrong (light) corner**, boxed it there for ~35 moves, no mate by move 50 (then, the draw claimable, the engine stopped caring and dropped the bishop). The ordinary eval only pulls the weak king to an edge / any corner. SF handles the ending with a dedicated value: known win + kings close + push to the corner of the BISHOP'S colour (`stockfish_11/src/endgame.cpp` KBNK). Same shape as our tier-2b K+R vs K+minor replacement (`tier2b_value_mp`, `TIER2_V2_MAG`) | **any eval slot** — a narrow item, judged where it fires: 50-100 K+B+N vs K starts (both bishop colours, random squares) vs an SF defender at 60+0.6, **pass = mates within 50 moves** (today 0 / 1); elsewhere only byte-identical (the replacement fires in this ending alone). Rare in games, so little Elo; it also matters as NN-teacher labels |
| **E1: "the leader cannot create a passer" → winnability** (owner's 10-04 / 10-07 item; POT preplan E1; transition close-out 11-10) | PARKED 11-10 on its registered rule, nothing built in the eval; probes kept | Detector = `passer_potential` (empty mask). Venues: the K+P stress set and the game set fire 3 times each (no venue). 7-piece **tablebase**, random K+P with 2-5 pawns (`_e1_tb_study.py`): fires draw 42.6% but the leader still wins 46.0% (non-fires 12.5% / 77.0%), so structure alone throws wins away (king raids). Adding a king race (the defender's king reaches the targets first): seed 11 read 19 / 22 drawn, but the **fresh-seed replication read 62.5% drawn, 17.5% won, 20.0% LOST on 80** (bar: ≥ 85% drawn, ≤ 10% won). Note: the shipped pawn-ending cell (C64) raises the scale ceiling to 2×, so a false edge in a truly drawn K+P ending is amplified | **the focused eval arc**, only with (1) a venue of LOCKED multi-pawn structures like the 10-04 game, labelled by deep SF (beyond tablebase reach), and (2) a king-penetration input (preplan E2). The kings decide K+P endings in ways a static rule cannot see. If that venue shows C64's 2× ceiling over-states drawn rows, test capping it there first |
| **Shelter → danger coupling** `KS_V2_SHELTER_K=12` (SF11's 6/8 in our units: the king-shelter deficit feeds the attack-danger units, a few % of them) | PARKED 11-02, default 0 = byte-identical, code kept | games vs gen 6.4, UHO 10+0.1: −6.3 ± 19.9 (#132 `shelter`, seed 1323, Ptnml 90-82-166-80-82), inside its registered −10 … +15, under the +8 replicate bar | **the final retune** (K fitted jointly with the KS units, on a refreshed depth-fit base) · or a KS venue where a broken shelter decides |

## ★ THE FOCUSED EVAL ARC AFTER SEARCH V2 (owner 2026-11-07)

Owner: "the room left to grow statically isn't that much, so it will likely require another focused targeted arc rather than things here and there ... with stronger search, we can better understand how our eval translates into it, to adjust how the eval operates." So these wait for that arc and are not reopened in the transition. **Trigger for all of them:** search v2 has shipped and play depth at 10+0.1 has risen by about 2 plies or more → re-pass the fit sets at the new play depth, retune on it, then take these on the new base, judged in games.

| item | state | evidence | what to do in the arc |
|---|---|---|---|
| **Scale on the eg leg + pawn ramp to 4 pawns** (`EVAL_V2_PAIR=1`, transition item 5) | NEVER RUN, parked 11-07 | low prior: the endgame caps and the damp-only threshold both gained static accuracy (−5.8%, −2.9%) and no Elo | SF's exact object (scale on the eg leg, gated by material class), small code |
| **Queen vs minor compensation** | live misread, no fix built | [[v2-overvalues-queen-vs-minor-compensation]] | build the move test first, then the term |
| **KR vs K+minor** | live misread, no fix built | reads about +1.5 pawns on an ending that is about 74% drawn ([[kr-vs-kminor-is-74pct-drawn-and-v2-reads-it-as-plus-1-point-5-pawns]]) | note: "stay closed" in the 10-30 list as a tablebase question; reopen only as a static correction |
| **Lone minor against pawns** (the minor's side has no pawns; added 11-12) | ✅ **SHIPPED 11-30 as gen 7.10** (`POT_V2_CAP_LAST 1, POT_V2_WIN_LONEMINOR −64` in the shipped preset); was: live misread, the fix built 10-09 as a knob at 0 | queue #211's Mediocre games (11-12): all 6 time forfeits came from K+B vs K+P with the pawn blockaded (e.g. `8/2k5/2P5/2b5/8/8/8/5K2 w`, `8/7k/5b1P/8/8/8/8/7K w`, ours = the bishop), which v2 reads as +1.9 to +2.1 pawns while it cannot be won bar a helpmate; Mediocre says 0.00 and flags on time. Production scores bare KBvK / KNvK 0, so the zero rule fires only with no pawns left. Side effect in testing: draw adjudication never triggers there, so such games end as wins on the opponent's clock (equal across arms of an A/B, but it inflates absolute scores). ★ **11-29, UI game 57 (gen 7.9 BLITZ vs the chess.com Magnus bot): the misread DECIDED a game.** At 90 (`3b4/8/2N2p2/4p3/4P1P1/4kP2/8/5K2 w - - 19 90`) AlphaUX played 90.Nxd8 (SF18 4 s: Kg2 +3.90, E 1.000 → Nxd8 0.00), giving its f / g pawns for the bishop and reaching K+N+P vs K+2P, then K+N vs K+P (tablebase draw from move 91), read as +1.88 at every depth 21-25 (fresh hash, 3.5 / 10 / 30 s all pick Nxd8). It then refused repetition in the dead draw for 23 moves; the owner resigned on the site (no draw offer against bots). So the defect is not only an end-of-game clock cost: it makes the engine TRADE INTO the class believing it wins. Predicted, not measured: with the rule, the forced e-pawn trade (6-7 plies after Nxd8) reaches the zero inside d23, and Kg2 is chosen. Control: SF11 (this rule, hand-written eval) picks Kg2 already at d18 / 22 / 25, and reads the final K+N vs K+P +0.13. ★ **Owner 11-29:** the misread likely steered the whole ending, not only move 90 (lines ending in a drawn lone-minor position read as winning, so the engine had no reason to avoid them); and drawish is not drawn (as with R+P / B+P endings, some hold and some do not), so the rule must be proved per class. Test plan: a tablebase win-preservation suite for the class (the 09-19 K+R vs K+minor method: positions where entering the class throws the win vs where it is right) and the game-57 ablation at 66 / 70 / 77 / 90 with the rule as a knob. Predictions: 90 flips to Kg2 (high), 77 possible, 66 / 70 unlikely (SF11, which has the rule, still needed d46 / d25 there). Precedent: K+R vs K+minor was misread by +2.1 pawns yet the engine threw 0 wins in 33 chances (move-null), so a misread does not always move the move. ★ **Record check 11-29 (owner: "we did a lot of drawish work"):** SF's one-sided rule was named for KB vs KP / KN vs KP in the slice-1 draw design (09-13, §2c) but not taken into `draw_class` (hard 0 for both sides only; v1's N-vs-P case left undecided); EVAL-NUANCES-VS-GIANTS E3 (10-08) asked "oracle-gated one-sided zero or a cell?" and it was built 10-09 as the winnability cap `POT_V2_WIN_LONEMINOR` in `win_scale_adjust` (leader with no pawns, no rook or queen, at most one minor; −64 = SF's draw; knob 0). It was gamed only inside the four-cap bundle (#119-#134, "Endgame caps" row above, PARKED 11-02), and the capped-ending starts held 7 lone-minor positions of 500 (OPTIMIZATION_LOG 10-31 onset classes) ⇒ its own effect is UNREADABLE, never refuted, and it was never tablebase-checked. Open puzzle: the shipped base already scales this class to f = 27/64 on the eg share, yet game 57 read +1.88. ★ READING, to be ablated (11-29): the shipped `POT_V2_WIN_ONEMINOR` 16 cell (gen 4, C64) ALSO fires here (no rook or queen, at most one minor each, npm > 0) and is added AFTER the caps, so the shipped f is 27 + 16 = 43/64 (the E3 row's 27/64 predates C64), and `LONEMINOR −64` would leave f = 0 + 16 = 16/64, not SF's 0, which was also true in the 10-30 caps games. Why it was not done before: 09-13 built only the two-sided `draw_class` (the one-sided rule had no oracle mode); 10-08 the owner took path (a) "a cell, fitted jointly in the retune, no standalone gate" (10-09) over (b) "oracle sweep then a one-sided zero"; the retune's round 3 fitted on SF cp labels drove the caps to ~0; the 10-30 bundle could not read this class (7 starts of 500) and was parked 11-02 ("a few Elo at most"); the 11-12 row missed the existing knob. ★ **Tablebase check 11-29 evening (owner-approved; `_draw_oracle.py ARM=lone_minor`, cache `diagnostics/ks_sets/tablebase_labels_lone_minor.json`):** 16 classes (N or B against 1-4 pawns, against a minor + 1 pawn, against a minor + 2 pawns); uniform N=100 seed 20261129 + `EDGE=1` same seed + an `EDGE=1` replication (seed 20261130, N=150) on the six 1-3 pawn classes ⇒ 4,100 positions: the lone-minor side WINS 1 (B_v_NPP, DTM 7, `8/n7/B7/8/4p3/8/5K1p/7k w`, SHORT ⇒ tolerated), **LONG 0** ⇒ the hard 0 passes the owner's asymmetric gate on this sampler (⚠️ `EDGE=1` corners either king at random, so about half the corner samples box the pawn side's king). v2 STATIC on the tablebase DRAWS, lone minor's view (sign-corrected: `ai.ev` is Black's view, memory `chessai-ev-is-black-pov`), three runs: N vs P +1.39 / +1.29 / +1.28 (77 / 68 / 70% read ≥ +1 pawn) · B vs P +1.57 / +1.48 / +1.47 (82 / 77 / 75%) · N vs PP +0.5 to +0.7 (31-39%) · B vs PP +0.6 to +0.8 (37-51%) · 3 pawns about 0 (7-19%) · 4 pawns or a minor on the pawn side negative, 0% ⇒ the misread lives against 1-2 pawns, game 57's class. Random placement ⇒ a SIZE, not the engine's verdict. ★ **Ablation (static, one process per setting), game 57's final K+N vs K+P `8/8/4k3/4p3/4K3/8/4N3/8 w`, White's view:** shipped +1.68 · ONEMINOR 0 +1.05 · LONEMINOR −64 +0.62 · both 0.00 (f = 43 / 27 / 16 / 0 of 64) ⇒ the ordering READING above is CONFIRMED and the cap knob is live; phase is 0 in the class (the both-off read is exactly 0). ★ **Giants (engine-contrast agent 11-29; SF read locally, Ethereal / Weiss fetched):** in SF11, SF15.1 and Ethereal the lone-minor draw is a REPLACEMENT no later term raises (SF: all other scaling sits inside `if (sf == SCALE_FACTOR_NORMAL)`, SF11 evaluate.cpp:749, SF15.1 :912; Ethereal: the `SCALE_DRAW` return comes before anything that scales up); strong side = eg sign; no condition on the pawn side; a hard 0 on the eg leg; NO exceptions for the real lone-minor wins (search finds them; for drawish-not-drawn classes the reference form is a small-gradient specialised eval, SF's KNNKP). SF bypasses via exact-key early returns (KBPKB, KBPKN, ...). Weiss has no rule (0.34 of the eg at 0 leader pawns, not E3's 0.50). Ours contradicts its own comment ("SF's class rules REPLACE"): ONEMINOR and the race feed (inert at 0) add after the caps. ★ **Fix written 11-29 (unbuilt):** `POT_V2_CAP_LAST` (default 0; the caps are collected into `cap_f` and, at 1, applied after the cells and the race feed). Arm = `POT_V2_CAP_LAST=1,POT_V2_WIN_LONEMINOR=-64`. Next: build → fingerprints byte-identical at 0 → mirror test → static re-read of game 57 (predict 0) → the game-57 search ablation at 66 / 70 / 77 / 90 (predict 90.Kg2 chosen) → games where it fires. ★ **#309 checks 11-30 01:25-01:40 (`selfplay/_queue_309.sh`, binary `chess_engine_uci_g79lmpgo`; every registered prediction held):** default fingerprints identical (254 / 29,326,311; v1 250 / 35,310,777; game12 d10 9/12 2,255,909; the arm moves WAC d10 by 43 nodes, 254 / 29,326,268, game12 not at all) · mirror test 0 violations on the N=800 corpus AND on the 4,099 tablebase positions of the class, both arms · static (Cython): game 57 from 97.Ng3+ (K+N vs K+P) +1.50 … +1.92 → **0.00**; the K+N+P vs K+2P positions before it unchanged (+1.8 … +4.5) · search (UCI, fresh hash per search): **90. Kg2 at 3.5 / 10 / 30 s (d20 / 22 / 24, +0.93) where the control plays Nxd8 (+1.88 / 1.82 / 1.80)**; 66 Ne3, 70 Kd2, 77 Nh5 unchanged in both (registered: 90 high, 77 possible, 66 / 70 unlikely); the final position at d12: control +183 cp, arm 0 (the liveness gate) · the DTM-7 lone-minor win still found under the arm (mate score 9,999,991, 14,414 nodes; the cap does not fire there: Black leads on material). Kg2 at +0.93 is still far below SF18's +3.90, so the minor-ending read stays flat (defect (b) of game 57, the eval arc's). Games where it fires: 434 starts (one per opening) from 94,710 games of #280-#308 (646 class onsets; `_make_transition_starts.py CLASSES=loneminor WIN=-24,-8 PERSIST=6 CP=30,400`), 868 games at 10+0.1; then UHO self-play 2,000 g (the hygiene read); then the outside judges if not harmful · **lone-minor starts 11-30 01:40-03:20 (868 g at 10+0.1, both colours of each start): arm − ctl +9.6 Elo (95% +3.2 … +16.0), registered −5 … +30, centre +10 — held**; +80 −56 =732, pentanomial [0, 20, 372, 40, 2] from 434 pairs, 0 warnings / stalls / forfeits / unfinished; per searched move the arm used 0.171 s vs 0.207 s at depth 15.5 vs 18.5 with similar nodes (668k vs 633k, nps 3.90M vs 3.06M) — information only, not a matched comparison (the positions differ once a game diverges); not ablated, so no cause is claimed · **UHO self-play 11-30 03:20-09:05 (2,000 g, 10+0.1): +4.9 Elo (95% −5.8 … +15.6), z +0.90, registered −8 … +6 centre 0 — held; NOT HARMFUL (the hygiene bar z > −1), not +2σ**; pentanomial [64, 219, 411, 237, 69] from 1,000 pairs; per move 0.222 vs 0.223 s, depth 12.0 vs 12.2, nodes 340k vs 337k (the depth drop seen in the lone-minor games does not show here); then the outside judges (SF18 + SF1.1, 3 seeds each, ctl and arm) from 09:05 · **outside judges 11-30 09:05-13:42 (250 g per leg, concurrency 3): pooled arm − ctl −0.30 pp ± 3.08 (95%), z −0.19 (1,500 / 1,500 g) ⇒ the hygiene bar is MET** (self-play z +0.90 > −1, outside z −0.19 > −1); SF18 alone 68.1% vs 68.3%, −0.20 pp ± 4.12, z −0.10 (seeds 309111-3: −0.4 / −1.2 / +1.0 pp); SF1.1 @320,000 alone 49.7% vs 50.1%, −0.40 pp ± 4.39, z −0.18 (seeds 309211-3: −1.4 / +1.2 / −1.0 pp); one SF1.1 segfault caught and restarted by the guard (0 gave up); 0 warnings / stalls. Owner 11-30: ship on the hygiene bar if the judges pass ⇒ queue #310 builds gen 7.10 (`chess_engine_uci_g710pgo`, the preset sets `POT_V2_CAP_LAST 1, POT_V2_WIN_LONEMINOR −64`) · **SHIPPED 11-30 14:06 as gen 7.10 (#310)**: every gate equal (default 254 / 29,326,268, knobs off = gen 7.9 254 / 29,326,311, game 57 move 90 → Kg2 at default), installed, Cython rebuilt, mirror test 0 / 800 and 0 / 4,099; pinned bench time 1.019 (layout noise; real play +1.2% nps); OPTIMIZATION_LOG 11-30 14:06 | SF11's generic material rule (no pawns for the stronger side and an edge of at most a minor → scale toward a draw), checked against the tablebase (`_draw_oracle.py`'s method) before it ships, judged where it fires. One-directional: it caps only the side without pawns; the pawn side's eval is untouched. The minor side's real wins (mates where the pawns box in their own king) must be counted by the tablebase with their DTM: short ones search finds under a zero (09-13: every minor-vs-minor false positive was a mate in 1); deep ones, if any, need a gradient instead of a zero (SF's KRKB shape), never a hard 0 (v1's KRB vs KR zero was a TB win in 21) |
| **King stranded in the centre against a piece** (the stuck king and the rook it traps; added 12-01, owner: "yes, add it to the register") | live misread, ONE position, nothing built | Deep Blue − Kasparov 1997 game 6, after 7…h6 (`r1bqkb1r/pp1n1pp1/2p1pn1p/6N1/3P4/3B1N2/PPP2PPP/R1BQK2R w KQkq - 0 8`): gen 7.10 plays 8.Ne4 at every depth to 20 (+0.47, 150 s); SF11 8.Nxe6 at every depth 2-32 (+1.31); SF18 Nxe6 from d2 (+0.95, d30). After 8…Qe7 9.O-O fxe6 (`r1b1kb1r/pp1nq1p1/2p1pn1p/8/3P4/3B1N2/PPP2PPP/R1BQ1RK1 w kq - 0 10`): ours +0.31, SF11 +2.12, SF18 +1.72; we do find 10.Bg6+ (d15). **Not pruning (owner asked, tested 11-30):** LMR off / null + RFP + LMP + futility + razoring off / all off ⇒ same move and scores at equal depth (to d9-15 in 90 s; the default reaches d19 with the same verdict). **Eval:** along SF11's own 16-ply line (10.Bg6+ Kd8 11.Bf4 Nh7 12.Qd3 Ng5 13.Nd2 Nf6 14.Rae1 Nf7 15.c4 Qd7 16.Bg3 Bb4 17.Re2 Rf8) each position at d10: ours 0.00 … +0.83, never climbing; SF11 +1.0 … +3.0 (end +0.39 vs +3.01). SF11's static trace after 10.Bg6+ Kd8 is −0.52 with king safety +1.03 mg and Black's rooks −0.49 (its trapped-rook term, which grows once castling is lost), mobility +0.28, so its value comes from evaluating the positions a short search reaches. Caveats: the sacrifice is double-edged (8.Nxe6 fxe6 slides to 0.00 for SF11 at d32, SF18 +1.18); Deep Blue played it from its book. Scripts were scratch (`deepblue_g6*.py`, not kept). ★ **12-09: SECOND CASE, the trigger has FIRED — UI game 58** (`ui_games.pgn` round 58; gen 7.11 vs SF1.1 at 5+0.6, French Winawer Poisoned Pawn; memory `ui-game-2026-12-09-displaced-king-eval-blind`; owner: "its definitely an eval gap to check out"). 16.Nxf5? (SF18 −1.80; Rb1 / axb4 0.00) Nxc2+ 17.Kd1 exf5 18.Kxc2 pulls White's king to c2 / d3 with queens on; ours reads 0.00 (a perpetual) through d19-20 while SF18 goes −4.11 / −4.75. **Not pruning:** after 19…Bd7 (`r4kr1/pp1b1p1Q/8/3pPp2/q4P1P/P1pK4/6P1/R1B2B1R w - - 3 20`) all pruning off reads d6 +0.03 / d8 0.00 / d10 −0.21 vs shipped +0.30 / +0.46 / −0.14. **The term is KING SAFETY** (`fen_term_dump.py`): ours total −0.43 with king_safety −1.99; SF11-static −7.43 with King safety −12.08 (mg); SF15-classical −5.72 with −8.85; material and the rest agree. **Per depth, 1 thread:** SF1.1 leaves 16.Nxf5 from d14 (ours keeps it to d20), reads 18.Kxc2 −3.70 at d14 (ours 0.00 to d19), and after 19…Bd7 −3.37 / −6.15 at d10 / d14 (ours −0.14 / −2.48); SF11 also finds the earlier win 15.Rb1 (+1.91 SF18) from d10, which ours and SF1.1 miss. Two positions now share the shape (an uncastled king pulled to the centre, queens on, our KS a fraction of SF's). ★ **12-09, THIRD (smaller) CASE + CONTROLS — UI game 60** (round 60; gen 7.11 at 3+2 vs the Chessiverse 'Bobby Fischer' bot, a win). Before 27.Qxd5 (`5rk1/4bppp/p7/1p1pp1P1/6B1/2R1BP2/3QK2P/1q6 w - - 2 27`, White's king on e2, queens on): SF18 Rc1 +0.91, Qxd5 0.00; ours grabbed the pawn (Qxd5 at d10-d14, Rc1 only from d18; the game's 15.5 s search kept Qxd5) while SF1.1 prefers Rc1 from d10 and SF11 from d14; static KS for White's own king ours −0.03 vs SF11 −1.42 / SF15 −0.89. **Controls (the central king was RIGHT):** 21.Kd2, 22.Ke2, 30.Kf1, 34.Ke1 of the same game were SF18's top moves each time — any fix must leave them chosen. Not this item: 18.Bg4 (SF18 Bf1 +1.27 → 0.00) is a deep position (SF1.1 0.00 at d18, SF11 +0.91 only at d33; our static +1.43 with KS +1.73 ≈ SF15 +1.60 / +2.12) | **trigger: more positions where a centralised, uncastled king faces a piece sacrifice** (UI games, the case-study list, a regret-set slice of positions with the king on d/e and castling lost) ⇒ the term-by-term case study first: our breakdown vs SF11's trace on the line's positions (KS for an uncastled central king, lost castling, a trapped rook, development), then the move test, then the term. Not a term on one position |
| **Threat weights and the KS channels in the retune** (added 11-12) | never fitted jointly | the gen 7 retune's fitter reads `v2_features` (mobility, pawns, passers, placement, KS-B, KFL, KPROT, PX, CONN) + PST + piece values; threats (mg 50 / eg 100, a 10-29 grid) and the KS channels are not in it, so the fit tuned around them | add their cells to the deeper retune's fit |
| **How eval translates into search** (new question for the arc) | not measured | owner's reason for waiting: 09-06 crank; threats plus `RFP_MARGIN` 600 about +66 while threats alone added nothing | per term: what changes in pruning, node counts and moves under search v2's margins, not only static error |

Also on that base: the other items above whose trigger names the search arc or the final retune (POT race, shelter coupling, caps, corrhist).

**Reference game (owner 11-07): look at this first.** Gen 7 at BLITZ vs Stockfish at 0.05 s:
[`../archive/games/owner-game-2026-11-07-blitz-vs-sf-q-vs-rn.md`](../archive/games/owner-game-2026-11-07-blitz-vs-sf-q-vs-rn.md).
With queen against rook + knight, 23.Qb7 let e5 go for the queenside pawns, which left all pawns on one wing, a drawn-looking ending
that White had been better in before. The owner wants the engine to "calculate that sort of transformation at move 23 better." It
bears on queen vs minor compensation and on scale on the eg leg. The file lists the checks to run first.

## PROVENANCE
Built by a full sweep of `dev_notes/` + memory on 2026-09-20. Companion docs:
`EVAL-V2-CURRENT-CONFIG.md` (shipped config + decision register) · `EVAL-V2-REBUILD-LOG.md` (the narrative) ·
`our_eval_reference.md` §v2 (the ours↔SF term map) · `INSTRUMENT-MAP.md` §F (what we cannot measure).
