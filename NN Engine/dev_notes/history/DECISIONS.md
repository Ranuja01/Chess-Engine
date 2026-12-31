# Decisions log (oldest first)

Conventions:
- Paths are relative to `NN Engine/dev_notes/`. `OPTIMIZATION_LOG <date>` means the entry with that date in `current/OPTIMIZATION_LOG.md`.
- `memory: <name>` is a note in Claude's project memory (outside the repo). Those notes record the owner's words with a date; quotes below are copied exactly from them, including any "..." or "…" they contain.
- "Owner's words" appears only where a quote is recorded. Dates marked `(approx.)` are the best the sources give.

---

### 2025-05 (approx.): Build a strong hand-written eval first and NNUE later
- **Decision:** after a May 2025 NNUE attempt made out of curiosity, build a strong hand-written eval (HCE) first, so the eval can be the teacher for a future NNUE.
- **Why:** recorded as the "settled framing" for the owner's sequel article; the same pattern as the first article's CNN experiments.
- **Evidence:** memory: owner-writing-sequel-article · memory: the-hce-is-the-nnue-teacher-so-eval-carries-informationally

### 2026-06 (approx.): Proportionate verification for fixes self-play cannot see
- **Decision:** a fix that self-play cannot see (e.g. an endgame draw rule) ships on a verified position fix plus no bench regression, not on a tournament.
- **Owner's words (as recorded):** "a self-play tournament is uninformative for a self-play-invisible fix → ship on verifiable position-fix + no bench regression."
- **Evidence:** memory: eval-v2-rebuild-state (draw-detection note: "the owner set the proportionate-verification gate in JUNE") · `archive/handoffs/HANDOFF.md`

### 2026-06-04: Search efficiency over raw speed with NNUE and SMP last
- **Decision:** treat depth as EBF-bound: work on pruning and eval rather than speed micro-optimisations; PGO deferred to the finish; NNUE and SMP kept as deliberate multipliers for last.
- **Why:** measured EBF ≈ 3.4 at ~d13 with 91.9% first-move cutoffs, so the gap was pruning, not move ordering.
- **Evidence:** OPTIMIZATION_LOG "STRATEGIC — depth is EBF-bound, not nps-bound (2026-06-04, the pivot)"

### 2026-06-06: Build the tuning and validation loop first
- **Decision:** roadmap toward ~3000 pre-NNUE: build SPRT and SPSA on the self-play harness first, then history-aware LMR, continuation history, SEE pruning + LMP, incremental eval, colour symmetry.
- **Why:** strong engines' constants are tuned and SPRT-gated over many games, not hand-picked; the research called the loop "the biggest lever".
- **Evidence:** memory: pre-nnue-strength-roadmap (deep research, 2026-06-06)

### 2026-06-25: King safety is the first eval-structure gap
- **Decision:** eval audit verdict: about 200 Elo below pre-NNUE HCEs; build a king-safety attack-unit model first, then a real Texel loop, then space, imbalance, mobility area and isolated/backward pawns.
- **Evidence:** memory: pre-nnue-strength-roadmap (2026-06-25 addition) · memory: king-safety-design

### 2026-06-27: Gate eval and search changes on timed games not fixed-depth STS
- **Decision:** judge collapse, eval and search changes in timed games (or depth at equal time), not on fixed-depth STS.
- **Why:** the collapse-fix bundle read −77 to −139 on STS but +38.7 ± 27 Elo in timed games (875 games).
- **Evidence:** OPTIMIZATION_LOG "COLLAPSE-ELIMINATION campaign (2026-06-26/27)"

### 2026-07-04: SF11 is the aspiration and SF18 only the arbiter
- **Decision:** Stockfish 11 (classical, hand-written) is the target; SF18 only referees games. Build a fixed-node paired self-play gate, then a joint outcome-Texel retune, then re-adjudicate king safety.
- **Why:** a refit (C1) improved static accuracy and held STS/WAC yet lost about 200 Elo, so the proxies were disconnected from strength. The SF11 reframe is recorded as the owner's ("Reframe (user, correct)").
- **Evidence:** memory: fable-audit-2026-07-04-fixed-nodes-pivot · `archive/planning/fable-audit-2026-07-04.md`

### 2026-07-15: Strategy reset to run every test to significance
- **Decision:** run each change to a real yes/no (SPRT); aim above the noise floor (a joint SPSA block or SMP, not single levers); use a panel of opponents with Mediocre as an absolute anchor.
- **Why:** single-lever hill-climbing in a local optimum, with a test that resolved only ~±15 Elo at 300 games. The realisation is recorded as "user-driven".
- **Evidence:** `archive/planning/strategy-reset-2026-07-15.md`

### 2026-07-30: Weight positional strength above tactical solves
- **Decision:** read STS (positional) far above WAC (tactical).
- **Why:** the owner's reframing: at d10 WAC was 84.7% (near ceiling) while STS trailed SF18 by 24pp, so search arms spent the scarce resource to buy the abundant one.
- **Evidence:** memory: exchange-rate-sts-vs-nodes-and-why-search-loses · OPTIMIZATION_LOG "THE EXCHANGE RATE — why the search lane keeps losing (2026-07-30, owner's reframing)"

### 2026-08-07: Games decide and corpus fit is not an Elo proxy
- **Decision:** no statistic stands in for Elo; games decide.
- **Why:** the best corpus fit ever recorded measured −85.6 Elo in games.
- **Evidence:** OPTIMIZATION_LOG 2026-08-07 "THE BEST CORPUS FIT EVER RECORDED IS −86 ELO" · memory: corpus-fit-is-anti-correlated-with-elo

### 2026-08-28: Re-open lines that were retired too early
- **Decision:** before treating a closed line as dead, ask whether it was refuted or only unreadable; applied first to the king-safety detectors.
- **Why:** attempt #24 solved detection (AUC 0.748 → 0.810) but read worse in play with a phase-structured sign flip, not a null.
- **Owner's words:** "detector gaps being solved then being worse made us stop looking there. Perhaps there's configurations we dismissed too early instead of doubling down on understanding where we went wrong."
- **Evidence:** memory: ks-detector-lane-was-retired-on-a-structured-failure-not-a-null

### 2026-09-02: A replacement must swap the whole system
- **Decision:** a test that replaces an owner subsystem (the root pre-search) must swap the whole system, not switch off the supplier and keep its consumers.
- **Why:** every pre-search-off arm kept root razoring and index-keyed root LMR, a configuration no strong engine runs.
- **Evidence:** memory: presearch-economics-38-percent-of-nodes-returning-2-to-1 (section marked "owner, 2026-09-02")

### 2026-09-09: Hand-written eval first is validated by measurement
- **Decision:** keep the hand-written path; stop screening eval terms one at a time.
- **Why:** SF15-classical's whole eval inside our search was worth +7pp of move choice (3-4 plies), and SF11, purely hand-written, reached ~90% of it; one term would need ~2-2.5pp to be readable.
- **Evidence:** OPTIMIZATION_LOG "2026-09-06→09 — THE EVAL LANE PRICED" · memory: eval-lane-state-2026-09-09

### 2026-09-11: Rebuild the eval from the ground up as v2 beside a frozen v1
- **Decision:** write eval v2 in a new file beside a frozen, byte-identical v1 (switch `EVAL_ARM`); one feature per rung; colour symmetry a gate at every rung. Rung order agreed with the owner: king safety → pawns and passers → central and space → per-piece pass → Kaufman → rook files → corrhist → threats → winnability → capgains → OvD.
- **Why:** bundling, the last escape inside v1, was refuted on 09-10 (components cancelled ~26% of each other), so v1 could not be improved additively.
- **Evidence:** `current/EVAL-V2-REBUILD-LOG.md` (rules; 2026-09-11 step zero) · memory: eval-v2-rebuild-state ("WHY v2 EXISTS"; "Agreed rung order (owner, 2026-09-11)")

### 2026-09-11: Adopt reference methods only when universally superior
- **Decision:** compare against SF, Ethereal and Weiss and move closer in spirit, not as copies, unless every reference does it the same way; never be weaker on purpose to be unique.
- **Owner's words:** "make sure to scrutinize the current system... looking at if now with a clean baseline we can boost our performance while getting closer to SF/ethereal in spirit without being explicit copies (unless its universally superior - in fact keep that as a general rule)"; "Take inspiration from the giants while still being uniquely our own, but within reason. If the giants are doing something that's more or less universally superior, we need not be weaker on purpose just to be unique."
- **Evidence:** memory: adopt-reference-methods-only-if-universally-superior

### 2026-09-12: Measure strength with STS not WAC solve counts
- **Decision:** compare engines with STS; a WAC solve count at fixed depth is not a strength measure.
- **Owner's words:** "WAC at d10 is a bit weird. We were actually beating SF with it despite definitively being inferior. Likely because they cut a lot of nodes. They crushed in STS though, which is probably what we should be measuring with."
- **Evidence:** memory: wac-at-d10-does-not-discriminate-strength

### 2026-09-17: The hand-written eval is the future NNUE's teacher
- **Decision:** search and move generation carry into the NNUE era as code; the eval carries as the training signal, so its correctness (e.g. colour symmetry) matters beyond Elo.
- **Why:** the owner's standing correction, restated 09-17 (made at least twice). v2 measured colour-clean (0 of 4,000), v1 not.
- **Evidence:** memory: the-hce-is-the-nnue-teacher-so-eval-carries-informationally

### 2026-09-27: Texel fitting becomes the eval tuning tool
- **Decision:** Texel fits become the tool for tables, king-safety internals and the final retune, always validated against SF18 as well (self-play overstated the gain ~3×).
- **Why:** the first textbook Texel fit (v2 tapered piece-square tables) won +111 ± 13 in self-play and +38 [+10, +67] vs SF18, the largest eval gain on record.
- **Evidence:** memory: texel-pst-fit-is-the-biggest-eval-win · `archive/eval/EVAL-V2-INVENTORY-2026-09-25.md` §8-11

### 2026-09-27: Be uniquely our own but never nerf ourselves
- **Decision:** read the references, keep what is universal, be our own where the idea is better, and build good single-lineage ideas at weight 0 for the fit and games to price. King safety fires only when danger is real; Claude never hand-loosens a threshold for fire rate, but a principled fit may move one, with games deciding (09-28).
- **Owner's words:** "I do want to be uniquely our own but no need to nerf ourselves." · "not make it loose just so firing rate goes up." · (09-28) "if the SPRT shows good gains, check it translates in real games — not overly cautious, a good balance."
- **Evidence:** memory: unique-where-better-never-self-nerf

### 2026-09-29: The owner's OvD concept is reworked as POT
- **Decision:** OvD, the owner's v1 invention (long-term pressure against defence), gets a fair shot as a new concept, renamed POT (Potential) by the owner: transformation potential in the middlegame, winnability in the endgame. Every POT feature needs an owner distinct from existing terms.
- **Why:** v1's OvD read the heat map, which v2 dropped. The owner credits OvD with taking the engine "from struggling with 1600 bots on chess.com to being competitive with 2000 bots on the same platform."
- **Owner's words:** "I'm not married to the idea, but I'd like to give it a fair shot." (undated, recorded by 10-09) · "don't force it by overlapping things unnecessarily — we may end up with a mess like v1 again." (09-30)
- **Evidence:** memory: ovd-is-the-owners-long-term-pressure-concept · `archive/eval/TEXEL-C3-DETECTORS-DESIGN-2026-09-27.md` §8, §17

### 2026-10-01: The final retune is one fit on a giant diverse corpus
- **Decision:** the end-state eval retune fits everything together on one very large corpus that includes unusual positions; on 10-30 the owner added: start lean and grow only while each step proves itself in games.
- **Owner's words:** "for a final retuning, we may want to create a gigantic corpus, including whacky positions and more, and texel tune them as a huge set when it comes to the entire eval."
- **Evidence:** memory: final-retune-needs-a-giant-diverse-corpus

### 2026-10-02: Recalibrate the SF18 judge near 50 percent
- **Decision:** re-anchor the outside SF18 judge so we score near 50%: SF18 at 400 nodes → 800 (10-02) → 1000 (10-07); re-check after every ship.
- **Why:** v2 had drifted to ~75% against SF18 at 400 nodes, where the weak opponent flipped a material term's sign (Kaufman −29.6 at 400, +18.9 at 800).
- **Evidence:** memory: the-sf18-gauntlet-anchor-drifted-too-weak

### 2026-10-02: Middlegame POT waits until the known terms are tuned
- **Decision:** middlegame POT stays parked; order: material classes → full king-safety tune (shelter/storm) → passers and pawns → threats if needed → re-measure → POT only for a gap no tuned term explains.
- **Why:** POT must only claim what a tuned eval still misses.
- **Evidence:** memory: ovd-is-the-owners-long-term-pressure-concept ("OWNER DECISION 10-02") · `archive/eval/TRIANGULATION-2026-10-02.md`

### 2026-10-04: See one subsystem through before switching
- **Decision:** finish the eval (depth fits, POT design, the giant-corpus retune) before moving to search.
- **Owner's words:** "Its probably best to see through one thing completely unless we hit a complete wall of some sort. Even then, we did before and we revived eval and got 100+ elo from it."
- **Evidence:** memory: see-one-subsystem-through-before-switching · memory: eval-v2-rebuild-state ("ORDER (OWNER, 10-04)")

### 2026-10-07: Static eval must discriminate positions even when search fixes the verdict
- **Decision:** static accuracy in ranking positions against each other matters because pruning and reductions decide from static evals; the final retune gets a static component, endgames weighted.
- **Owner's words:** "most of our issues are fixed by search, that's what it's for, but when judging positions relative to each other, having the utmost accuracy in at least differentiating them is probably key. And this is especially true when tuning features in search that use static evals midway to make judgements."
- **Evidence:** memory: static-discrimination-matters-even-when-search-fixes-the-verdict

### 2026-10-07: Play Mediocre for a rough absolute rating
- **Decision:** play Mediocre 0.5, an engine with a known CCRL rating, for a first absolute strength estimate.
- **Owner's words:** "It's also just for fun since we have an approximate CCRL of that engine known (what I have is its final form, not the original published version)."
- **Evidence:** memory: later-test-vs-mediocre-for-an-absolute-rating

### 2026-10-08: Goal of 3000 single core with the HCE via search v2 and negamax
- **Decision:** goal ~3000 single-core with a hand-written eval. Method "search v2": reference audit, instruments first, one feature at a time, search parameters tuned by games, and a switch to negamax. First rule: re-audit every closed search item against the premise it was closed under.
- **Why:** 3000-class hand-written engines win mainly on search and speed; v2 was then ≈ 2265-2340 CCRL, a gap of ~700.
- **Owner's words:** "No one is looking at code style — keep PLAY style as unique to ourselves as we can while gaining strength."
- **Evidence:** memory: long-term-goal-3000-single-core-hce-via-search-v2

### 2026-10-09: The ship rule uses self-play plus two outside judges
- **Decision:** ship a broad item when self-play ≥ +2σ, SF18 better than −1σ, and a third opponent (Mediocre, ≥ ~200 paired games) is not negative; replaces "ship only when both agree".
- **Why:** SF18 and self-play disagreed for real on well-powered tests; SF18 sees the defensive half, self-play the attacking half.
- **Evidence:** memory: two-fair-instruments-can-genuinely-disagree ("OWNER RULE 2026-10-09")

### 2026-10-16: Narrow items are judged where they fire
- **Decision:** an item that fires in a small slice of games needs component checks, a clearly positive targeted venue where it fires, and "not harmful" in standard games; on 10-18 the owner agreed to pool passed narrow items and test them together; extended to search items on 11-20.
- **Why:** 2,000 games resolve ~±18 Elo, so the broad rule rejects narrow items by construction.
- **Owner's words:** "no rush to resolve things" (10-18)
- **Evidence:** memory: narrow-items-are-judged-where-they-fire

### 2026-10-17: POT gets pre-registered stopping points
- **Decision:** each POT piece gets a pre-registered keep criterion and a time box; a miss parks it (switch at 0, code kept), never deletes it.
- **Why:** the owner's own idea, wanted for uniqueness, may simply not work or be low-yield.
- **Evidence:** memory: pot-may-not-work-use-stopping-points

### 2026-10-19: v2 becomes the engine and the search transition begins
- **Decision:** close the POT phase (pieces beyond the winnability cells parked with re-read triggers); ship gen 4 and make v2 the official engine, with v1 (`EVAL_ARM=0`) frozen as the legacy control; start the search transition with a native UCI binary and fastchess.
- **Why:** v2 gen 4 beat v1 by about +170 to +200 Elo at equal time.
- **Evidence:** OPTIMIZATION_LOG 2026-10-19 · `current/EVAL-V2-REBUILD-LOG.md` (header) · `current/UCI-BINARY-DESIGN-2026-10-19.md` · `current/EVAL-V2-PARKED-REGISTER.md`

### 2026-10-20: Progress is measured against SF11 at equal nodes
- **Decision:** track STS300 at equal nodes against SF11 plus an SF11 time ladder; SF18 games stay the microscope on weaknesses. Goal: playable with SF11, ideally beyond, then the owner's own NNUE.
- **Owner's words:** ("one of the best HCE engines") · "efficient and *accurate* pruning to keep our high-level scores at a fraction of the node cost"
- **Evidence:** memory: sts-at-equal-nodes-vs-sf11-is-the-progress-yardstick · OPTIMIZATION_LOG 2026-10-20

### 2026-10-22: Plain code comments and a release-readiness sweep later
- **Decision:** code comments say what and why in plain words (no emojis, other engines or dates; provenance lives in dev_notes). One sweep when v2 eval and search are settled: comment cleanup and a Windows binary near Linux speed for rating-list submission; until then new code stays portable.
- **Evidence:** memory: code-comments-plain-provenance-in-docs · memory: release-readiness-sweep

### 2026-10-25: The engine's name, AlphaUX, goes into the ids and docs
- **Decision:** call the engine AlphaUX in ids, docs and reports; "NN Engine" is only the folder. UCI id `AlphaUX (v2 gen N)` from gen 6.1. The name itself is years older: the owner chose it long before this project's records and used it in the 2024 article; 10-25 is when it entered these docs and the binary. Name origin (11-06): inspired by AlphaZero; the owner's first game engine was the Connect Four engine AlphaC4.
- **Owner's words:** "you are calling it NN engine, but that was just the name I gave the directory since that's where I started working on the neural networks years ago. The actual name I've given the engine is AlphaUX" · "the UX stands for Unorthodox"
- **Evidence:** memory: engine-name-is-alphaux

### 2026-10-25: Stockfish 1.1 joins the outside opponents
- **Decision:** add Stockfish 1.1 (the 2008 release) as a regular outside opponent, at 3× time odds from 10-26; SF11 is too strong to play for now and stays the yardstick.
- **Owner's words:** "at some point we should try a match against SF1.1 as well to see where we stand compared to it. No need to do that as a separate item, we can keep building, just that we don't always have to play against Mediocre or SF18/19."
- **Evidence:** memory: vary-external-opponents-include-sf11

### 2026-10-27: dev_notes reorganised by status
- **Decision:** split `dev_notes` into `current/` (true as of its date), `active/` (the arc in progress), `reference/` (other engines) and `archive/<topic>/` (provenance), with a generated index of created and last-updated dates.
- **Why:** the owner wants each document's date visible for their own write-ups on GitHub; they are fine with the research being public.
- **Evidence:** memory: dev-notes-layout-and-rules · `README.md`

### 2026-10-30: Go beyond 3000 with the HCE before NNUE
- **Decision:** 3000 was the first ultimate goal; the owner wants to go beyond it with the hand-written eval before considering NNUE. Working estimate then: ~2500 CCRL, unanchored.
- **Owner's words:** ("that's for the future"), about NNUE
- **Evidence:** memory: long-term-goal-3000-single-core-hce-via-search-v2 ("Owner, 10-30")

### 2026-10-30: Time boxes are soft and promising items earn time
- **Decision:** the transition's eval leg gets about 1-2 weeks as a guard against open-ended searching; items showing promise earn more.
- **Owner's words:** "is this just to ensure we aren't searching forever? If so, we can say 1 - 2 weeks within reason yes. But perhaps if we spend time on promising items that increases."
- **Evidence:** memory: time-box-is-soft-promising-items-earn-time

### 2026-11-01: Bundle tests only when the parts stay readable
- **Decision:** bundle candidates into one games test to save time only when each part's contribution stays readable (disjoint parts yes, interacting parts no).
- **Owner's words:** "when reasonable we should look to bundle to save time, but only when it actually makes sense to do so"
- **Evidence:** memory: bundle-to-save-box-time-only-when-the-parts-stay-readable

### 2026-11-04: Retune closes the transition and more eval work follows search
- **Decision:** the big retune closes the transition, then the search arc; after the search arc comes more eval work, then NNUE.
- **Owner's words:** "hoping even after the search arc and other things we try that we can keep pushing the eval before NNUE"
- **Evidence:** memory: long-term-goal-3000-single-core-hce-via-search-v2 ("Owner 11-04") · memory: the-hce-is-the-nnue-teacher-so-eval-carries-informationally

### 2026-11-04: Track bench and NPS for every build
- **Decision:** every production build gets a ledger row (fingerprints, same-session pinned bench, real-play NPS); from 11-12 every ship proposal states NPS, bench and expected Elo.
- **Owner's words:** "lets ensure that the bench and NPS numbers and whatnot are also being tracked." (11-04) · "when looking to ship, give the NPS, and bench results as well as potential elo gain as info" (11-12)
- **Evidence:** memory: track-bench-and-nps-for-every-build · `current/BASELINE_PERF.md`

### 2026-11-05: Build traditional search parts beside the owner designs behind switches
- **Decision:** in search v2, build the traditional designs (TT move and staged move picker, previous-score root ordering) beside the owner's own (move-gen cache with promote-to-front, root pre-search) behind clean switches, never recoding the old ones; games decide. Precedent: `EVAL_ARM`.
- **Why:** every verdict against the traditional alternatives was v1-era and bench-only.
- **Evidence:** memory: search-v2-traditional-beside-ours-with-switches · `active/SEARCH-V2-PLAN-2026-11-10.md` §0

### 2026-11-06: A neutral-in-games accuracy gain is worth taking
- **Decision:** an eval error reduction that stays at least neutral in games is generally worth taking (a lower bar for retunes than +2σ).
- **Owner's words:** "in general though, any error reduction that also continues to show at least neutral in games is probably worth going for. As we spoke of how search will be boosted by static evaluation features as well."
- **Evidence:** memory: accuracy-gain-with-neutral-games-is-worth-taking

### 2026-11-06: SF11 is a reference not a finish line
- **Decision:** beating SF11 stays the aspiration; falling short in places is expected given fishtest's resources. Report leads and gaps; keep pushing within reason.
- **Owner's words:** "highly unlikely that we can defeat them in all arenas" · "I do aspire to beat them though."
- **Evidence:** memory: sf11-is-a-reference-not-a-finish-line

### 2026-11-07: Lazy eval is infrastructure for search v2
- **Decision:** lazy eval is set up for search v2, not judged live-or-die on the old search; a neutral read does not close it. Shipped as gen 7.1 on 11-09.
- **Owner's words:** "lazy eval shouldn't live and die here ... this is sort of an infrastructure setup to see how much we can gain based off of the current search as a setup for search."
- **Evidence:** memory: lazy-eval-is-infrastructure-for-search-v2 · `current/LAZY-EVAL.md`

### 2026-11-07: Eval returns as a focused arc at the new play depth
- **Decision:** depth 10 is the retune's base for now; once search v2 raises play depth by ~2 plies, retune at the new depth as one focused eval arc, which also takes the parked endgame items.
- **Owner's words:** "D10 is probably a sweet spot of positions over time and depth." (11-05) · "the room left to grow statically isn't that much, so it will likely require another focused targeted arc rather than things here and there" (11-07)
- **Evidence:** memory: retune-depth-follows-play-depth · `current/EVAL-V2-PARKED-REGISTER.md`

### 2026-11-10: Search v2 plan with its own history tables and SMP later
- **Decision:** open the search v2 arc: a negamax core with a per-ply stack and its own history tables. Multi-threading (SMP) comes later, like NNUE, but a multi-thread option is required before any public release.
- **Owner's words:** ("we may be revisiting history formulas as well as how the tables are designed and shaped")
- **Evidence:** `active/SEARCH-V2-PLAN-2026-11-10.md` · memory: search-v2-traditional-beside-ours-with-switches ("Owner 11-10")

### 2026-11-11: Search arc fully entered with reference reads per subsystem
- **Decision:** the transition is closed. The search learns from the strongest engines through deep per-subsystem reads (move generator first), each kept for a "best of all worlds" discussion; SF18 stays the games arbiter, SF19 the newest reference on disk. POT is re-read as a search idea before being written off.
- **Owner's words:** "lets give it the proper due diligence before writing it off or benching" (POT)
- **Evidence:** `active/SEARCH-V2-PLAN-2026-11-10.md` §0, §7d · memory: search-reference-reads-per-subsystem

### 2026-11-11: A cheap bare-king technique rule instead of a tablebase
- **Decision:** teach bare-king mates (including bishop + knight) with a cheap eval rule (`MOPUP_V2`), and never resign with a lone king against no pawns. Shipped as gen 7.2.
- **Why:** v2 mated with B+N in 1 of 30 test positions (SF11 29-30); the technique proved to be eval knowledge, not depth.
- **Owner's words:** "adding a tablebase can be done whenever. For now lets have a cheap technique rule. As long as it adds negligible time in general." · "a small addition to not resign in bare endgames probably would help with no otherwise costs"
- **Evidence:** OPTIMIZATION_LOG 2026-11-10 22:51, 2026-11-11 11:10 and 12:27

### 2026-11-12: Pure speed gains are always welcome
- **Decision:** a result-identical speed change is worth taking on identity plus real-play time evidence alone.
- **Owner's words:** "Any pure speed gain is welcome of course (without breaking other things)"
- **Evidence:** memory: pure-speed-gains-are-always-welcome

### 2026-11-13: Keep v1 search for hybrids and phase out by measurement
- **Decision:** keep the v1 search, the pre-search and root razoring in the code for hybrid ideas; an owner subsystem is replaced only part by part on measurement, never wholesale, and removal is the owner's call.
- **Owner's words:** "ensure we keep v1 on record since i may want to investigate hybrid ideas." · "although i am fond of my ideas, im not attached to them ... clear improvements however small in other methods, im ok with going with those"
- **Evidence:** memory: keep-v1-search-for-hybrid-ideas · memory: search-v2-traditional-beside-ours-with-switches · `active/S3-ROOT-AUDIT-2026-11-13.md` §11

### 2026-11-15: Harden the base before new search parts
- **Decision:** before new search parts (S4 node eval, S5 pruning stacks), make the search as fast and correct as possible ("phase H").
- **Why:** gen 7.4's correctness fix D7 (+38.4) was worth more than any new part so far.
- **Owner's words:** "i don't mind making sure we are as fast as can be or as 'correct' before making changes so we're working with a good base."
- **Evidence:** memory: harden-the-base-before-new-search-parts · `active/SEARCH-V2-PLAN-2026-11-10.md` §0b

### 2026-11-17: Judge pruning by what it leaves behind
- **Decision:** judge pruning on what it cuts, not only on EBF, with a regression set of quiet threats from real games; threat-aware RFP stays a needed part (11-18). A neutral true correctness fix stays in the code, off, for the retune.
- **Why:** with RFP off the search found an SF1.1 queen trap at d12 in fewer nodes than the default needed for d16.
- **Owner's words:** "even with our relatively low depth and eval, the engine can see a lot of these things, just that the pruning needs to be more effective in what it leaves behind." · "if its a true correctness fix, it may have a place in the future."
- **Evidence:** memory: pruning-quality-is-what-it-leaves-behind · memory: harden-the-base-before-new-search-parts

### 2026-11-18: Strong per depth first with depth as the scaler
- **Decision:** the engine should be as strong as possible per depth; a real-game miss fixed only by more depth points to a per-depth defect to find.
- **Owner's words:** "It should be as strong as possible per depth, where the depth helps scale."
- **Evidence:** memory: strength-per-depth-first-depth-scales-it

### 2026-11-18: Node-increasing fixes are parked and paired not rejected
- **Decision:** a fix that adds nodes and reads flat or negative alone is parked with a named node-saving partner; small node savers are kept as partners too (11-30).
- **Owner's words:** "node increasing items could have mixed results, simply because they may need to be paired with other node reduction items to fully flourish."
- **Evidence:** memory: node-increasing-fixes-park-and-pair-later · `active/SEARCH-DEFECT-REGISTER-2026-11-18.md`

### 2026-11-18: Every owner UI game is archived by build
- **Decision:** every game the owner plays against the engine is saved with its build, preset and opponent.
- **Owner's words:** "if i give you them you should save them"
- **Evidence:** memory: ui-games-are-archived-by-build · `NN Engine/ui_games/ui_games.pgn`

### 2026-11-19: Stockfish 1.1 replaces Mediocre as the third judge
- **Decision:** retire Mediocre as the third ship judge; node-limited Stockfish 1.1, calibrated near 50%, replaces it. Trial of streamlined judging: self-play first, and the outside judges (SF18 + SF1.1 seeds, pooled z > −1) only if it passes.
- **Why:** at ~92% against Mediocre, 300 games resolved only ±86 Elo.
- **Owner's words:** "we may want to drop mediocre as a judge from now on and use something like SF1.1 since its much closer to our strength and can separate things better"
- **Evidence:** memory: two-fair-instruments-can-genuinely-disagree · memory: vary-external-opponents-include-sf11

### 2026-11-19: Settle forms now and tune constants near the end
- **Decision:** test a mechanism's form once at a sensible value; leave exact constants for a tuning pass near the end unless a large gain is in sight.
- **Owner's words:** "Perhaps we get a fairly strong version, and don't look at fine tuning until nearer to the end."
- **Evidence:** memory: settle-forms-now-tune-constants-near-the-end

### 2026-11-20: Hygiene fixes ship on not harmful
- **Decision:** a fix with a justifiable claim to be cleaner (restores a statable invariant, one right form, no constant) ships on "not harmful" plus the owner's yes; form and constant choices keep the +2σ bar.
- **Owner's words:** "if there is a justifiable reason to say something is cleaner, then i suppose we should go with it. It may if truly cleaner, support future development better."
- **Evidence:** memory: hygiene-fixes-ship-on-not-harmful · `current/JUDGING-SEARCH-IDEAS.md` §4

### 2026-11-20: A dedicated CCRL estimate against Stockfish 1.1
- **Decision:** the rating policy changed: on 11-16 the owner preferred to find out along the way; on 11-20 asked for a dedicated Stockfish 1.1 session at the end of phase H; on 11-28 framed it as a one-off baseline (run as queue #304: gen 7.8 ≈ 2755).
- **Owner's words:** "we can find out naturally as we go" (11-16) · "at some point, perhaps when finishing off this part of the search arc, we should get a CCRL estimate from something like an SF1.1 game session." (11-20) · "its good to have a baseline but afterwards lets get back to real work" (11-28)
- **Evidence:** memory: later-test-vs-mediocre-for-an-absolute-rating · `current/REFERENCE-BENCH-LADDER.md` 2026-11-29

### 2026-11-22: The pre-search may be restructured for a fair off switch
- **Decision:** the root pre-search may be restructured so it switches on and off cleanly; a fair "off" arm supplies every consumer, is re-tuned, and is compared as a finalist after tuning.
- **Owner's words:** "one of the main issues ... it was so ingrained into the engine that turning it off wasn't a fair test"
- **Evidence:** `active/SEARCH-V2-PLAN-2026-11-10.md` §0 (11-22 row) · memory: search-v2-traditional-beside-ours-with-switches · `current/ROOT_SEARCH_MODEL.md`

### 2026-11-23: No reordering just to ship sooner
- **Decision:** a dry spell without ships is fine; the agreed order is not changed only to ship sooner.
- **Owner's words:** "we don't need to move things just to get fast ships. As long as the order is clean and we are being thorough."
- **Evidence:** memory: dont-reorder-for-a-faster-ship

### 2026-11-27: Keep the near-miss guard but cut its cost
- **Decision:** the near-miss re-search (`VERIFY_MARGIN`, from the first sessions) is a guard against skipped important moves; the aim is the same protection at lower cost. Gen 7.9 (11-29) moved the protection into the reduction (`LMR_RED_CAP 2`, `VERIFY_MARGIN 0`).
- **Owner's words:** "If we can have those same protections but much more efficiently, then that could be very useful"
- **Evidence:** memory: near-miss-rule-is-a-guard-keep-the-protection-cut-the-cost · OPTIMIZATION_LOG 2026-11-29 11:30

### 2026-11-29: CCRL top 100 through an own NNUE
- **Decision:** long horizon, about a year out: the CCRL 40/15 top 100, maybe top 10, via the owner's own NNUE at large data scale, with nets trained on own data from the HCE teacher.
- **Owner's words:** "if it is feasible to hit the billions or 'SF' tier, that would be cool… one day (maybe a year from now) I'd like to go up on the CCRL board in the top 100 or maybe even top 10 — ambitious but possible."
- **Evidence:** memory: ccrl-top-100-aspiration (cutoffs on 11-27: #100 3471, #10 3636)

### 2026-11-30: Search parameters get their own tuning pipeline
- **Decision:** build a fast, re-runnable tuning mechanism for search constants, researched and designed first; the tune must pause, resume and save as it goes. The 12-01 plan: block SPSA in games first, an offline label fit second, the normal ship rule last.
- **Owner's words:** "we are definitely going to need some strong tuning mechanism for search parameters so they can keep evolving as we add new things or shift how older items work now; just like in eval"
- **Evidence:** memory: search-params-need-a-texel-like-tuning-pipeline · `active/SEARCH-TUNING-PLAN-2026-12-01.md`

### 2026-12-02: The make and unmake file opens for speed work
- **Decision:** `cpp_bitboard.h` (make/unmake and `update_state`, ~8% of instructions), until then treated as the owner's own file, is opened for result-identical speed work, as long as it never disturbs a running tune or games job.
- **Evidence:** memory: cpp-bitboard-h-open-for-speed-work

### 2026-12-07: HCE goal raised to the 3300 CCRL zone
- **Decision:** the hand-written target rises from ~3000 to the ~3300 CCRL zone, where the strongest pre-NNUE engines sat; still single core; the own-NNUE stage comes after.
- **Owner's words:** "Let's aim for that 3300 zone for handcrafted, along with the other giants of the time."
- **Evidence:** memory: long-term-goal-3000-single-core-hce-via-search-v2

### 2026-12-07: Size a tuning program from its levers
- **Decision:** keep honest predictions for each test, but size a tuning program from its levers (untuned blocks, re-tunes after each structural ship), not from one test's error bar.
- **Why:** eval tuning over v2 beat the forecasts; the first search block tune then read +33.5 against a registered centre of +15.
- **Owner's words:** "I do hope for more Elo gains … kinda like how with eval tuning we squeezed out many dozens more over the course of v2 than you expected."
- **Evidence:** memory: cumulative-tuning-gains-outrun-single-test-forecasts

### 2026-12-09: Order is free and throughput is the aim
- **Decision:** the order of features and tunes is left to Claude; what matters is throughput, with games always running while the next item is designed and verified.
- **Owner's words:** "i don't mind the order but im just trying to optimize"
- **Evidence:** memory: owner-leaves-order-to-me-optimize-throughput

### 2026-12-10: dev_notes is the canonical record and history is kept whole
- **Decision:** `dev_notes` is the single source of truth (one fact in one place); `CLAUDE.md` holds rules and pointers; memory holds how to work plus pointers. History is moved whole into dev_notes, never summarised away, and this `history/` folder keeps decisions and direction for the owner's write-up.
- **Owner's words:** "We don't want to lose important history and lessons learned, or just general direction and history because i also want a log of it to eventually write up. I can't remember literally everything." · "claude having a general understanding of important lessons and methods and whatnot is also important though"
- **Evidence:** memory: docs-are-canonical-memory-points-to-them

### 2026-12-10: A small tune of never-tuned levers runs beside the S4 work
- **Decision:** with S4's knob-only arms used up, the box runs search tune block 2 (five never-tuned levers outside S4's groups: the three aspiration-window constants, `THREAT_ORDER_W`, `PROTECT_MAX_IDX`; two replicated SPSA runs, ~4-5 days) while S4's new parts are coded; S4 screens and games pause the tune and resume it.
- **Owner's words:** "i suppose then we can do that, and of course i bet there will be little tests and things to discuss in the meantime over the next few days"
- **Evidence:** `active/SEARCH-TUNING-PLAN-2026-12-01.md` §5e · `active/S4-NODE-EVAL-AUDIT-2026-11-13.md` (12-10 entries) · queue #326

### 2026-12-31: The network trains on our own data only
- **Decision:** when the network stage comes, its training data is the engine's own: own games, own evaluation and search as the teacher. Other engines are read for ideas, not used as a data source.
- **Why:** the engine should be truly the project's own. The price is known to be possible, not measured: the two engines in the histories that added another engine's data did better with it, in comparisons that were not controlled for size.
- **Owner's words:** "i've always liked the idea that the engine, even when becoming NNUE based is truly our own, even if we are inspired by other engines. So id say yes."
- **Evidence:** `reference/future-2026-12-31/ROADMAP-LATER.md` §5 · `reference/future-2026-12-31/NNUE-ONE-PERSON.md`

### 2026-12-31: A hand-written and a network version side by side (direction, not final)
- **Direction:** keep both evaluations in one engine with a switch, as Stockfish 12 to 15 did with `Use NNUE`. When and how to release stays open.
- **Owner's words:** "I'm thinking we maintain an HCE and NNUE version, kinda like SF15 which can be turned on and off. For the release, well ill think about it when the time comes"
- **Evidence:** `reference/future-2026-12-31/ROADMAP-LATER.md` §5

---

## Not yet covered

Sources this first draft did not mine in detail; entries from them may be missing:
- The 2025 solo work (May 8 – July 10 2025): the git history of that period is its record (memory: owner-writing-sequel-article).
- Individual session handoffs for July–September 2026 (`archive/handoffs/`), beyond the dates cited above.
- `archive/king-safety/`, `archive/pawns/`, `archive/search/`, `archive/speed/`, `archive/collapse/` and most of `archive/eval/` (only cited sections were read).
- `active/owner-cpp-ideas.md` (the owner's idea list) and the `active/` S3, S4 and S5 audit documents.
- Owner ideas recorded as future items without a decision yet: own opening book ("probably at the end of search", memory: custom-opening-book-future), bitboard position storage for NN data (memory: position-storage-as-bitboards-future), the simplification bias (memory: simplification-bias-is-an-opponent-model-idea).
