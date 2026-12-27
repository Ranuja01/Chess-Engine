# Baseline register — check every build against the RIGHT one

> **Moved from Claude's project memory to dev_notes on 2026-12-10** (git-tracked, so it is versioned and backed up).
> The current production build and its fingerprint are also in `BASELINE_PERF.md` "CURRENT ENGINE"; at a ship, update both.
> `[[name]]` links point to notes in Claude's project memory, which is outside the repo.

**Summary line (the memory note's description, as of 2026-12-24):** CURRENT SHIP = GEN 7.15 (2026-12-24) 253 / 18,832,674 (CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0 → gen 7.14 250 / 20,978,963; from there ENABLE_SINGULAR=0 → gen 7.13 254 / 20,379,868 / 3.677; from there HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683 → gen 7.12 253 / 21,484,635 / 3.687; from there RFP_IMPROVING_PCT=0,SV2_NODE_EVAL_ALL=0,CORR2=0 → gen 7.11 252 / 23,695,629 / 3.708; the five tuned search constants off from there → gen 7.10 254 / 29,326,268); full chain in the body. Older head: GEN 7.1 (2026-11-09) 247 / 39,852,210 (gen 7 + lazy eval keep_gate; LAZY_V2=0 → gen 7 246 / 36,509,830; v1 wobbles 35,310,775-778 per run). GEN 7 (2026-11-07) 246 / 36,509,830 (gen 6.7 + retune arm S tables, V2_SHIP_GEN=6 → gen 6.7 251 / 36,859,850). Older head of this line: GEN 6.5 + PGO (2026-11-03) 252 / 36,960,934 / 3.813 (gen 6.4 + seven search correctness fixes FIX_MAX_NULL 1, NULL_NPM_GUARD 2, FIX_MATE_50 1, FIX_HALFMOVE 1, FIX_REP_KEY 1, FIX_KILLER_SPLICE 1, FIX_MATE_GATE 1; all seven =0 → 6.4 249 / 36,991,901). GEN 6.4 + PGO (2026-10-30) 249 / 36,991,901 / 3.903 (gen 6.3 + threats in eval mg 50 / eg 100 + RFP_MARGIN 600; THREAT_V2_PCT=0 RFP_MARGIN=1000 → 6.3 256 / 42,263,170). GEN 6.3 (2026-10-28) 256 / 42,263,170 (gen 6.2 + THREAT_ORDER_W 100; THREAT_ORDER_W=0 → 257 / 46,196,950). PREVIOUS = GEN 6 + PGO (2026-10-24 19:10, 64b4169; production binary = PGO build; #98b st=1 +41.0 ± 30.8, 60+0.6 +79.5 ± 41.2, 0 crashes) 257 / 46,196,950 / 3.922 (speed batches 2-6 + depth-cap crash fix + EVAL_CACHE_FORM 2 + TT 2^22 / eval,q,mg 2^20; V2_SHIP_GEN=5 → 258 / 47,689,586). GEN 5 (2026-10-21) 258 / 47,689,586 / 3.926 (gen 4 + FIX_DRAW_EXIT + FIX_QS_CHECK; V2_SHIP_GEN=4 → 258 / 47,689,413); v1 control 250 / 35,310,778 / 3.784. THE register of engine baselines: exact knob string + exact fingerprint for each, so any build can be checked and any before/after A/B reproduced. CURRENT (2026-08-31, PROTECT_KILLERS shipped) = 250 / 35,310,778 / EBF 3.784 / STS 1796 -- a HARNESS change, so every fingerprint before it is on a contaminated bench and NOT comparable; the engine is unchanged (379a5c3 + a diagnostic-only clear). Pre-fix same build = 251 / 34,318,987 / EBF 3.785 / STS 1795; revert with LMR_SHAPE=0 -> exactly 243 / 31,764,817 / 3.729 / 1703 (the 08-22 SEE-captures baseline). Game-validated +20.7 +/-15.1 over 2800 diverse-UHO games, 7 varied-seed segments.


☠️ **v1's UCI node count WOBBLES RUN TO RUN on one binary (found 11-09, #188): 35,310,775 / 777 / 778.** The untouched gen 7
binary read 777 in one run and 775 in the next; g71pgo 777, 775, 777. The old "flag-combination layout" explanation is wrong
(it is per run, so probably address-dependent behaviour in v1 under ASLR). v2 is exact on every run. Gate v1 as
`250 / 3531077[5-8]`, never one value (an exact v1 gate aborted the gen 7.1 install once).

## 🚨 EVAL v2 (arm 1) FINGERPRINT CHAIN — added 2026-09-17, and it MOVES EVERY TIME A TERM SHIPS
⚠️ The v1 numbers below are the **arm-0 control** (`EVAL_ARM=0`), which must stay `250 / 35,310,778 / EBF 3.784` on every
build — it is the frozen reference, not a v2 baseline. v2's own shipped fingerprint has moved four times:
```
250 / 60,036,572 / 4.043   mobility 600 + exact KPK           (2026-09-14)
250 / 61,352,373 / 4.114   + placement bundle E               (2026-09-15/16, games-confirmed ~+13 Elo)
250 / 59,549,832 / 4.080   + MOB_V2_PIN + MOB_V2_EXCL_LOWRANK (2026-09-17, ~+31 Elo)  <- EVAL-ONLY reference
250 / 49,440,513 / 4.031   + RFP_MARGIN=1000 (2026-09-18, SEARCH knob, free: H1 accepted)
254 / 52,965,774 / 4.003   + retune PASSER_V2_MAG 100, MOB_V2_EG_PCT 125 (2026-09-24, ~+10)
255 / 50,578,535 / 4.018   + Bundle A: WEAKUNOPP_EG 127, REAR_DOUBLED 2, KING_EG_ONLY 1 (2026-09-26, ~+8 pooled)
252 / 49,094,807 / 4.012   + Fit K1p KS knobs (2026-09-29; ≈+22 self-play, +30 vs SF18 @250k)
251 / 49,211,859 / 4.014   + POT winnability eg scale factor POT_V2_WIN (2026-10-01; +14.9 vs SF18 / 4 seeds; self-play ≈0)  
                            (V2_PRESET=shipped POT_V2_WIN=0 reproduces 252 / 49,094,807 exactly)
255 / 47,218,480 / 4.007   + Kaufman fitted cells + joint KS/KS-B depth fit (2026-10-03)  (reproduces via PS_V2_CONN_MAG=0)
254 / 50,622,239 / 4.029   + CONNECTED PAWNS CONN_MAG 21 / SUPPORT 99 / EG_RATIO 101 (2026-10-04, C3 §19e)
                            (old KS knobs + KSB_V2=0 KAUF_V2_MAG=0 via env reproduce 251 / 49,211,859; compiled == file tables)
253 / 18,832,674           ★★★★★ GEN 7.15 = CURRENT SHIP (2026-12-24 03:49, owner's yes of 12-23): gen 7.14 + losing captures get less
                            work, in the shipped preset (CAPT_LOSING_LMR 2, CAPT_LMR_HIST_BAR 16384, SEE_PRUNE_CAPTURE_SLOPE 700,
                            SEE_PRUNE_CAPTURE_GUARD 1); PGO g715, id "AlphaUX (v2 gen 7.15)".
                            CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0 → gen 7.14 250 / 20,978,963 (+ ENABLE_SINGULAR=0 → gen 7.13);
                            SEE_PRUNE_CAPTURE_SLOPE=0 alone → the reduction alone, 257 / 18,792,845; PLY1_V2=1 / SCRATCH_REUSE=2 /
                            EVAL_MAT_CACHE=2 / EvalArm 1 / the plain build the same; game12 d10 9/12 1,231,780; eg60 d10 0/60 3,373,387;
                            Cython == UCI. Pinned bench time 0.923 vs g714 (8 of 8 faster; nps 0.968). #361 +14.7, #362 (40+0.4) +9.4,
                            judges +1.57 pp z +1.08. Backup g714.
                            12-27: speed build g715tt (TT entry of 16 bytes, UCI Hash default 64 = 2^22 entries), every number the same;
                            backup g715.
250 / 20,978,963           ★★★★ GEN 7.14 (2026-12-21 14:53, owner's conditional yes, met by the judges): gen 7.13
                            + S5, the singular package in the shipped preset (ENABLE_SINGULAR 1, SINGULAR_ISO 15, SINGULAR_MARGIN 12,
                            SINGULAR_REST 3; the last three read only with singular on) + the node-savers and ply1-port branches
                            (PLY1_V2 0); PGO g714 (profile pgo_g714), id "AlphaUX (v2 gen 7.14)"; singular counters at the bench:
                            eligible 268112 · gatepass 28084 · fire 13516. ENABLE_SINGULAR=0 → gen 7.13 254 / 20,379,868 (+ gen 7.12's
                            switches → 253 / 21,484,635); PLY1_V2=1 changes nothing either way; SCRATCH_REUSE=2 / EVAL_MAT_CACHE=2 /
                            EvalArm 1 / the plain build g714s the same; game12 d10 6/12 1,429,490; eg60 d10 0/60 3,335,798; Cython ==
                            UCI. SV2_HIST_ALLNODE_GATE=3 (a3) on gen 7.14 → 253 / 21,325,444 (on gen 7.13 it was 251 / 19,802,888).
                            Pinned bench time 1.020 vs g713m (8 of 8 slower; nps 1.006). #358 P +23.5, #359 C (40+0.4) +20.5,
                            judges +2.30 pp z +1.58. Backup g713m.
254 / 20,379,868 / 3.677   ★★★★ GEN 7.13 (2026-12-16 22:57, owner's yes after the judges): gen 7.12 + S3 H1
                            in the shipped preset (HIST_H1 7, STATSCORE_OFFSET 2952, STATSCORE_DIVISOR 4779; the last now also
                            read after the preset); PGO g713pgo, since 12-20 g713m (same play, reads its profile), id "AlphaUX (v2 gen 7.13)";
                            HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683 → gen 7.12 253 / 21,484,635; HIST_H1=0 alone
                            254 / 21,606,397; STATSCORE_DIVISOR=683 alone 252 / 19,396,065; STATSCORE_OFFSET=422 alone 258 /
                            20,385,516; game12 d10 10/12 1,345,605; v1 250 / 35,310,778 (UCI and Cython); Cython == UCI. Pinned
                            bench time 0.955 vs g712 (11 of 11). #349: H +42.6, C (40+0.4) +35.6, judges +2.84 pp z +1.73.
                            Backup g712pgo.
253 / 21,484,635 / 3.687   ★★★★ GEN 7.12 (2026-12-12 18:52, owner's yes after the judges): gen 7.11 + S4 "coie"
                            in the shipped preset (RFP_IMPROVING_PCT 100, SV2_NODE_EVAL_ALL 1, CORR2 1, CORR2_QS 0, CORR2_WP 350,
                            CORR2_WN 400, CORR2_LEARN 7, CORR2_CUT_PCT 40); PGO g712pgo, id "AlphaUX (v2 gen 7.12)";
                            RFP_IMPROVING_PCT=0,SV2_NODE_EVAL_ALL=0,CORR2=0 → gen 7.11 252 / 23,695,629; CORR2=0 alone 251 / 22,371,149
                            (= ie); RFP_IMPROVING_PCT=0 alone 255 / 23,763,176; CORR2_LEARN=0 alone 253 / 22,321,816; game12 d10 9/12
                            1,592,767; v1 250 / 35,310,775 (UCI) / 778 (Cython); Cython == UCI. Pinned bench time 0.928 vs g711 (11 of
                            11). #341: A +22.1, C (40+0.4) +13.9, judges +1.60 pp z +1.03 (SF1.1 +3.60). Backup g711pgo.
252 / 23,695,629 / 3.708   ★★★★ GEN 7.11 (2026-12-09 01:08, owner "yes, ship it as gen 7.11"): gen 7.10 +
                            LMR_FRAC 2 + RFP_MARGIN 570, LMP_BASE 2, STATSCORE_OFFSET 422, HISTORY_BONUS_SCALE 109 in the shipped
                            preset (STATSCORE_OFFSET / LMP_BASE re-read after it); PGO g711pgo, id "AlphaUX (v2 gen 7.11)";
                            LMR_FRAC=0,RFP_MARGIN=600,LMP_BASE=1,STATSCORE_OFFSET=0,HISTORY_BONUS_SCALE=100 → gen 7.10 254 / 29,326,268;
                            STATSCORE_OFFSET=0 alone 249 / 25,703,601; LMP_BASE=1 alone 250 / 23,063,517; game12 d10 8/12 1,873,127;
                            v1 250 / 35,310,775 (UCI) / 778 (Cython); Cython == UCI. Pinned bench time 0.792 vs g710 (11 of 11).
                            #316: A +33.5, C (40+0.4) +32.8, judges +0.07 pp z +0.04. Backup g710pgo.
254 / 29,326,268 / 3.735   ★★★★ GEN 7.10 (2026-11-30 14:06, owner "ship it on the hygiene bar if the judges pass"):
                            gen 7.9 + the lone-minor fix (POT_V2_CAP_LAST 1, POT_V2_WIN_LONEMINOR -64) in the shipped preset; PGO
                            g710pgo, id "AlphaUX (v2 gen 7.10)"; POT_V2_CAP_LAST=0,POT_V2_WIN_LONEMINOR=0 → gen 7.9 254 / 29,326,311;
                            SCRATCH_REUSE=2 / EVAL_MAT_CACHE=2 / explicit EvalArm 1 == default; game12 d10 9/12 2,255,909 (unchanged);
                            v1 250 / 35,310,775 (UCI) / 778 (Cython). Pinned bench time 1.019 vs g79 (layout noise; real play +1.2%
                            nps). #309: self-play +4.9 z +0.90, judges −0.30 pp z −0.19, lone-minor starts +9.6. Backup g79pgo.
254 / 29,326,311 / 3.735   GEN 7.9 (2026-11-29 11:30, owner "nice! We can keep going"): gen 7.8 + S5 Stack D
                            form B (LMR_RED_CAP 2, VERIFY_MARGIN 0) in the shipped preset; PGO g79pgo, id "AlphaUX (v2 gen 7.9)";
                            LMR_RED_CAP=0,VERIFY_MARGIN=16000 → gen 7.8 249 / 36,084,605 / 3.795; SCRATCH_REUSE=2 / EVAL_MAT_CACHE=2 /
                            explicit EvalArm 1 == default; game12 d10 9/12 2,255,909; v1 250 / 35,310,775 (UCI) / 778 (Cython).
                            Pinned bench time 0.906 vs g78 (11 of 11), nps 0.897. #305: +35.9 self-play, judges +4.73 pp z +2.97.
249 / 36,084,605 / 3.795   GEN 7.8 (2026-11-26 13:23, owner "if its looking clean then sure"): gen 7.7 + the
                            hygiene bundle (SV2_FUT_BOUND 1, ROOT_M0_CUT 1, DECAY_FIX 3, QPREC_FIX 3, HYG_FIX 31, PS_SCOUT_FIX 1,
                            PS_TT_PROBE_FIX 1, PS_TT_FLAG_FIX 1, PV_FIX 3) + TM_ITER_CAP 300 / TM_ITER_FLOOR 100 (clock only, invisible
                            in bench); PGO g78pgo, id "AlphaUX (v2 gen 7.8)"; all eleven at 0 → gen 7.7 254 / 35,922,538 / 3.670;
                            SCRATCH_REUSE=2 / EVAL_MAT_CACHE=2 / explicit EvalArm 1 == default; game12 d10 9/12 2,358,041; v1 250 /
                            35,310,777-778. EBF 3.795 is the metric's exit-depth artifact (+0.45% nodes), not pruning.
254 / 35,922,538 / 3.670   GEN 7.7 (2026-11-19 11:07, owner "ship and continue on"): gen 7.6 + ENABLE_QSTANDPAT_SEED
                            + SORT_KEYED 1 (result-identical), PGO g77pgo, id "AlphaUX (v2 gen 7.7)"; ENABLE_QSTANDPAT_SEED=0 → gen 7.6
                            246 / 35,138,434 / 3.698; SORT_KEYED=0 / SCRATCH_REUSE=2 / EVAL_MAT_CACHE=2 / explicit EvalArm 1 == default
                            (EvalArm 1 on g76pgo = the old trap 238 / 66,189,654); game12 d10 7/12 2,412,001; v1 250 / 35,310,778.
                            Cython identical. Backup g76pgo. Queue #278.
246 / 35,138,434 / 3.698   ★★★★ GEN 7.6 (was current until 11-19) (2026-11-17 18:23, owner "ship after C4"): gen 7.5 + SV2_VERIFY_PROMOTE 1
                            (PROMOTE), PGO g76pgo, id "AlphaUX (v2 gen 7.6)"; SV2_VERIFY_PROMOTE=0 → gen 7.5 252 / 35,235,460 / 3.701;
                            EVAL_MAT_CACHE=2 == default; game12 d10 8/12 2,272,158; v1 250 / 35,310,778. Cython identical. Backup g75pgo.
                            C4 on gen 7.6: SV2_HIST_ALLNODE_GATE=1 251 / 35,394,481, =2 246 / 35,138,412.
252 / 35,235,460 / 3.701   ★★★★ GEN 7.5 (was current until 11-17) (2026-11-16 13:57, owner): gen 7.4 + C2c FIX_RESEARCH 1, FIX_MIN_SCOUT 1,
                            FIX_MIN_RD1 1 + eval speed EVAL_MAT_CACHE 1, EVAL_FAST 31 (result-identical), PGO g75pgo, id "AlphaUX (v2 gen
                            7.5)"; FIX_RESEARCH=0,FIX_MIN_SCOUT=0,FIX_MIN_RD1=0 → gen 7.4 250 / 37,320,382 / 3.743; EVAL_MAT_CACHE=2 (verify)
                            == default; game12 d10 8/12 2,445,722. Cython identical. Backup g74pgo.
250 / 37,320,382 / 3.743   ★★★★ GEN 7.4 (was current until 11-16) (2026-11-15 11:26, owner): gen 7.3 + SV2_VERIFY_DEEPER 1 (D7), PGO g74pgo,
                            id "AlphaUX (v2 gen 7.4)"; SV2_VERIFY_DEEPER=0 or SEARCH_ARM=0 → gen 7.3 249 / 37,279,382. Cython identical.
249 / 37,279,382 / 3.758   ★★★★ GEN 7.3 (was current until 11-15) (2026-11-12 15:43, owner; since 11-14 the SEARCH_ARM=1 build g73spgo, same fingerprint, SEARCH_ARM=0 identical): gen 7.2 + SEE_PER_MOVE 3 (a capture's
                            exchange value as the move's own, capture ordering + qsearch filter; gen 7 block of the shipped
                            preset). SEE_PER_MOVE=0 → gen 7.2 247 / 39,861,964 · + MOPUP_V2=0 → gen 7.1 247 / 39,852,210 ·
                            V2_SHIP_GEN=6 → 251 / 36,859,850 · v1 250 / 35,310,778. Production `chess_engine_uci` ==
                            `g73fpgo` since 11-13 11:50 (MOVEGEN_FAST 1 in the preset, result-identical, same fingerprints;
                            prove the default by toggles `MOVEGEN_FAST=1` or cachegrind −5.2% vs MOVEGEN_FAST=0, never by
                            bench); first build `g73pgo` (profile pgo_g73, queue #217), id "AlphaUX (v2 gen 7.3)". Cython identical.
                            ⚠️ Search v2 arms: SEARCH_ARM=1 gives the same; MOVEGEN_FAST=1 / SV2_PRUNE_EARLY=1 the same.
247 / 39,861,964 / 3.762   ★★★★ GEN 7.2 = PREVIOUS SHIP (2026-11-11 12:27, owner "sure"): gen 7.1 + MOPUP_V2 100 (bare-king
                            technique value, gen 7 block of the shipped preset) + no resignation with a lone king vs no pawns.
                            MOPUP_V2=0 → gen 7.1 247 / 39,852,210 exactly · LAZY_V2=0,MOPUP_V2=0 → gen 7 246 / 36,509,830 ·
                            V2_SHIP_GEN=6 → 251 / 36,859,850 · v1 250 / 35,310,778. Production `chess_engine_uci` == `g72pgo`
                            (profile /mnt/e/chess_data/pgo_g72), id "AlphaUX (v2 gen 7.2)", queue #199. Cython identical.
247 / 39,852,210           ★★★★ GEN 7.1 = PREVIOUS SHIP (2026-11-09 12:56, owner): gen 7 + lazy eval keep_gate (LAZY_V2 7,
                            LAZY_V2_KEEP 1, LAZY_V2_GATE 3) set in the shipped preset's gen 7 block. LAZY_V2=0 → gen 7 246 /
                            36,509,830 exactly (also with KEEP=0,GATE=0) · V2_SHIP_GEN=6 → 251 / 36,859,850 · =5 → 258 / 47,689,586
                            · v1 250 / 35,310,775-778 (wobbles per run: ADDRESS-DEPENDENT, v1-only, at WAC #76 via carried cache state; Memcheck clean; ASLR off = 775 always, 11-11 #203 / #205). == keep_gate knobs on chess_engine_uci_lazy3. Production
                            `chess_engine_uci` == `g71pgo` (profile /mnt/e/chess_data/pgo_g71), id "AlphaUX (v2 gen 7.1)", queue #188.
                            A SPEED ship: more bench nodes at depth 10 (+9.2%) but faster per node; compare on time, never nodes.
246 / 36,509,830           ★★★★★ GEN 7 (2026-11-07 10:23 – 11-09, kept as `g7pgo`): gen 6.7 + the big retune's stage 1 tables
                            (arm S) compiled in ship_tables_v5.h (*_SHIP7_*), V2_SHIP_GEN 7 by default + S's piece values.
                            == S's file knobs on gen 6.7 and on gen 7 (compiled == files). V2_SHIP_GEN=6 → gen 6.7 251 /
                            36,859,850 · =5 → 258 / 47,689,586 · v1 250 / 35,310,775 (UCI). `chess_engine_uci` == `g7pgo`
                            (profile /mnt/e/chess_data/pgo_g7), id "AlphaUX (v2 gen 7)", commit 65dab69, queue #175.
                            ☠️ `_retune_export.py` ship_gen()/SHIP_VALUES/ship_kauf know gens ≤ 3 only: set V2_SHIP_GEN=6 for
                            gen-6.7-based work; add gen 7 (ship_tables_v5.h, S's values) before any fit on a gen 7 base.
251 / 36,859,850 / 3.812   ★★★★ GEN 6.7 (2026-11-05 ~10:05 – 11-07, kept as `g67pgo`): gen 6.5 + ENABLE_TT_FLAG_FIX in the shipped
                            preset (re-read after the preset; its start-up read defaults to off, v1 keeps it off), the mate bundle
                            OFF again. Production = `chess_engine_uci_g67pgo` (F15 flags); Cython == UCI. ENABLE_TT_FLAG_FIX=0 → 252 /
                            36,960,934 (gen 6.5) · + mate bundle (FIX_TT_MATE=1,FIX_MDP=1,ENABLE_NULL_MATE_CLAMP=1) → 249 / 38,002,371 ·
                            bundle on, flag fix 0 → 252 / 39,257,155 (gen 6.6) · ENABLE_TT_FLAG_FIX=0 + seven 6.5 fixes at 0 → 249 /
                            36,991,901 (gen 6.4) · V2_SHIP_GEN=5 → 258 / 47,689,586 · v1 250 / 35,310,778 (UCI g67pgo and Cython).
                            Games: flag fix +23.3 ± 13.3 (2,000 g on 6.6), +13.9 (400 g on 6.5), production +24.4 (400 g vs f15pgo);
                            SF18 +0.50 / +0.30 pp; Mediocre 81.7% vs 79.6%.
252 / 39,257,155 / 3.700   ★★★ GEN 6.6 (2026-11-04 18:54, owner: lazy pass; NOT KEPT 11-05, SF18 −3.60 pp z −1.43): gen 6.5 +
                            FIX_TT_MATE 1 + FIX_MDP 1 + ENABLE_NULL_MATE_CLAMP 1 in the shipped preset (the clamp re-read after the
                            preset). Production = `chess_engine_uci_g66pgo` (F15 flags); Cython == UCI. The three at 0 → 252 /
                            36,960,934 (gen 6.5) · + the seven 6.5 fixes at 0 → 249 / 36,991,901 · V2_SHIP_GEN=5 → 258 / 47,689,586 ·
                            v1 250 / 35,310,778 (UCI g66pgo and Cython; the f15pgo build read 35,310,775). Games: −9.0 ± 19.3 vs 6.5.
252 / 36,960,934 / 3.813   ★★★★ GEN 6.5 (2026-11-03): gen 6.4 + seven search correctness fixes
                            (FIX_MAX_NULL 1, NULL_NPM_GUARD 2, FIX_MATE_50 1, FIX_HALFMOVE 1, FIX_REP_KEY 1, FIX_KILLER_SPLICE 1,
                            FIX_MATE_GATE 1), set ONLY in the V2_PRESET=shipped gen-6 block (v1 frozen). FIX_MDP stays 0 (its cut
                            bounds are never stored in the TT: +10.6% bench nodes with it). Production = PGO `chess_engine_uci`
                            (== ☆ `chess_engine_uci_f15pgo` since 11-04 14:15: + F15 hardening OFF (build_uci.sh default, HARDEN=1
                            keeps it), v2 fingerprints identical, ☠️ the UCI binary's v1 EvalArm 0 now reads **250 / 35,310,775**
                            (plain F15 builds 35,310,777; Cython v1 stays 35,310,778) — flag-combination layout + v1 doubles under
                            -Ofast, no single flag; owner: irrelevant for play. Before that
                            == `chess_engine_uci_g65b8pgo` since 11-03 ~21:00: + speed batch 8 SCRATCH_REUSE/PIN_FAST on, same
                            fingerprints; #142: real play 1,346,840 vs 1,295,095 nps (+4.0%), bench +5.3%, match −13.2 (−31.7 … +5.2)
                            = noise: #145 build-identity games 120/120 identical, all counters equal). `g65fpgo` = + speed batch 7 KS_FAST/REP_FILTER/
                            PAWN_HASH, bench 1,196,942 nps pinned, real play +8.8% nps, +12.9 Elo vs the batch-less
                            `chess_engine_uci_g65pgo`), id "AlphaUX (v2 gen 6.5)"; backup of 6.4 = `chess_engine_uci_g64pgo`.
                            Verified on the PGO build: the seven =0 → 6.4 249 / 36,991,901 · + THREAT_V2_PCT=0,RFP_MARGIN=1000 →
                            6.3 256 / 42,263,170 · FIX_MDP=1 → 251 / 40,921,706 · V2_SHIP_GEN=5 → 258 / 47,689,586 · EvalArm 0 →
                            250 / 35,310,778. Cython V2_PRESET=shipped 252 / 36,960,934 / 3.813. Games: +8.7 ± 18.7 vs 6.4 (1,000 g).
249 / 36,991,901 / 3.903   ★★★★ GEN 6.4 (2026-10-30, superseded 11-03): gen 6.3 + threats in eval (THREAT_V2_PCT 100,
                            HANGING 1, KING 1, PAWN_TARGETS 1, MG_PCT 50, EG_PCT 100) + RFP_MARGIN 600, set ONLY in the
                            V2_PRESET=shipped gen-6 block (v1 frozen). Production = PGO `chess_engine_uci` (== `chess_engine_uci_g64pgo`),
                            id "AlphaUX (v2 gen 6.4)"; backup of 6.3 production = `chess_engine_uci_g63pgo`. Verified on the PGO build:
                            `Knobs THREAT_V2_PCT=0,RFP_MARGIN=1000` → 6.3 256 / 42,263,170 · + THREAT_ORDER_W=0 → 6.2 257 / 46,196,950 ·
                            V2_SHIP_GEN=5 → 258 / 47,689,586 · EvalArm 0 → 250 / 35,310,778. Cython V2_PRESET=shipped 249 / 36,991,901 / 3.903.
256 / 42,263,170 / 3.938   ★★★ GEN 6.3 (2026-10-28): gen 6.2 + THREAT_ORDER_W 100, set ONLY in the
                            V2_PRESET=shipped gen-6 block (v1 frozen). Production = PGO `chess_engine_uci` (== `chess_engine_uci_g63pgo`),
                            id "AlphaUX (v2 gen 6.3)"; backup of 6.2 production = `chess_engine_uci_g62pgo`. `Knobs THREAT_ORDER_W=0`
                            restores 6.2 = 257 / 46,196,950 exactly; v1 `EvalArm 0` 250 / 35,310,778 verified on the PGO build.
                            Gen 6.2 (10-27) = 6.1 + TM factors (clock only) ⇒ bench identical to 6.1.
257 / 46,196,950 / 3.922   ★★ GEN 6.1 (2026-10-25, 4dd0d12) = gen 6 + TM_MODE=1 clock rule (clock games only ⇒ bench IDENTICAL;
                            `Knobs TM_MODE=0` also 257 / 46,196,950). Production = PGO `chess_engine_uci`, id "AlphaUX (v2 gen 6.1)";
                            backup of gen 6 production = `chess_engine_uci_gen6`. TM_PARTIAL=1 (step 3, off) also bench-identical.
257 / 46,196,950 / 3.922   ★★ GEN 6 SOURCE (2026-10-24, 5a0a2d1): batch 2-6 speed (result-identical), the depth-cap crash fix
                            (bench-neutral), EVAL_CACHE_FORM 2 (alone at old sizes: 257 / 47,675,623), TT 2^22 + eval/q/mg 2^20.
                            UCI binary == Cython (fp_v2 V2_PRESET=shipped). V2_SHIP_GEN=5 → 258 / 47,689,586 exactly; v1 unchanged.
                            Hash 128 (= default) identical; Knobs TT_LOG2=22 alone at gen-5 code = 257 / 47,685,244 (form 2).
                            PGO build chess_engine_uci_g6pgo identical. Production binary still gen 5 until queue #98b clears.
258 / 47,689,586 / 3.926   ★★ OFFICIAL SHIP = GEN 5 (2026-10-21): gen 4 + search correctness B3 FIX_DRAW_EXIT=1 +
                            C1 FIX_QS_CHECK=1, set ONLY in the V2_PRESET=shipped block (v1 frozen). V2_SHIP_GEN defaults to 5;
                            V2_SHIP_GEN=4 restores gen 4 = 258 / 47,689,413 exactly. Verified on the gen-5 build: UCI binary
                            bench == Cython fp_v2 == 258 / 47,689,586; v1 250 / 35,310,778 / 3.784 unchanged. Same build also
                            carries the empty-move SIGABRT fix (unconditional, byte-identical). Evidence: SEARCH-CORRECTNESS-PLAN.
258 / 47,689,413 / 3.926   GEN 4 (2026-10-19, superseded 10-21 — reachable via V2_SHIP_GEN=4): V2_PRESET=shipped = gen 3 + C64 (POT_V2_WIN_PAWNEND 64 /
                            ONEMINOR 16), V2_SHIP_GEN defaults to 4. `candidate` == shipped (pool empty). V2_SHIP_GEN=3 restores
                            gen 3 = 259 / 47,869,841 / 3.927 exactly (verified on the gen-4 build, v1 still 250 / 35,310,778).
                            10-20 full bench (OPTIMIZATION_LOG 10-20 / BASELINE_PERF §v2): STS300 d10 2115 (v1 1796) · full STS
                            9727/15000 (v1 8746) · WAC LIGHTNING 254 / depth 13.8 (v1 257 / 14.5) · 397k nps pinned (v1 354k).
                            ★ native UCI binary: `printf 'bench\nquit\n' | build_uci/chess_engine_uci` == 258 / 47,689,413 (node-
                            for-node with the Cython path); all FIX_* search knobs default 0 ⇒ unchanged.
259 / 47,869,841 / 3.927   + RETUNE ROUND 2 + V2_VAL piece values, ship gen 3 (2026-10-12; +22.8 / +9 / +7.3 pts)  <- CURRENT OFFICIAL
                            (V2_SHIP_GEN=2 → 256/47,473,313 · V2_SHIP_GEN=1 → 254/50,622,239; compiled == arm_g2v003 files)
256 / 47,473,313 / 3.987   + STRUCTURAL RETUNE, ship gen 2 (2026-10-11; self-play +56.6, SF18 +22, Mediocre +10)
                            (V2_PRESET=shipped V2_SHIP_GEN=1 reproduces 254 / 50,622,239 exactly; compiled == arm_h01t files;
                             symmetry colour 0/4000 + file 0/3170; v1 control unchanged)
249 / 53,405,821 / 3.973   + Texel fit A PST_V2_TAPERED=2 (2026-09-27; +111 self-play, +38 vs SF18)
  ★ All v2 rows from 09-24 on are measured as `V2_PRESET=shipped` (one switch = the whole shipped block).
  ★ Byte-identity references for work in progress: C1_V2_FIT=0 and every KS_V2 balance knob at 0 reproduce the CURRENT row.
  ☠️ `RFP_MARGIN=1000` lives in the v2 ENV BLOCK, never in search_engine.h defaults — the default is shared with
  arm 0, so changing it would alter FROZEN v1 and break its 250 / 35,310,778 / 3.784. v1 keeps 1500.
  ⚠️ It is a SEARCH change, so the EVAL is byte-identical to the row above: running v2 WITHOUT `RFP_MARGIN=1000`
  correctly gives 250 / 59,549,832 / 4.080, and that is NOT a failed build. Use the 59,549,832 row as the
  byte-identity reference for any EVAL change; use 49,440,513 for the shipped config as a whole.
  ★ Reproduced byte-identically across two independent runs (09-17 sweep cell, 09-18 ship check) ⇒ deterministic.
```
★ Note the node count FELL 1.8M (−2.9%) at identical solves when the mobility-area terms shipped — a truer eval buying
cheaper search ([[a-truer-eval-buys-pruning-headroom-the-crank-result]]).

### 🆕 2026-09-20 — v2's MISSING AXES FILLED IN (the register had NO v2 STS at all)
```
STS300 d10       v2 shipped  1854 / 3000 (61.8%)      v1 control  1796 / 3000 (59.9%)   <- v2 +58
NPS (wac_speed, 5 reps, pinned, IDLE box)
                 v2  median 447,021 · max 462,970 · min 417,678 · spread 10.8%
                 NODES_STABLE: yes -- all 5 reps 49,440,513 exactly (workload genuinely fixed)
```
⚠️ **+58 STS SITS INSIDE THE ±150 FLOOR ⇒ NOT A GAIN.** Quote it as "v2 does not regress on STS", nothing more.
★ What it IS good for: **v1 reproduced its registered 1796 EXACTLY**, which validates the bench, and the STS
reading AGREES with games (−9.5 / −3.2 ⇒ level) instead of contradicting them. Two instruments, one story.
★ The register's `NPS 450,201` carried a standing caveat "measured under API load — re-baseline when the cores
free". Re-taken on a genuinely idle box: **median 447,021**, i.e. the caveat cost us ~0.7%. The caveat can be
dropped. ⚠️ Different instrument from the `depth_nps_bench --n 60 PRESET=LIGHTNING` figure — this is
`wac_speed` (MAX_DEPTH=10 LONG_FORMAT), so do NOT compare the two directly; see the preset trap below.

### ★★★★ 2026-09-20 — v2's NODE DEFICIT IS FULLY PAID FOR BY A CHEAPER EVAL. TIME-TO-DEPTH IS EQUAL.
The same-session two-arm NPS reading this register has been owing since 2026-08-09:
```
        nodes         median NPS    max NPS     spread    => TIME to finish WAC d10
v2   49,440,513         447,021     462,970     10.8%          110.6 s
v1   35,310,778         316,122     319,815      7.6%          111.7 s
        +40.0%            +41.4%                                 -1.0%  (INSIDE noise)
```
★★ **v2 searches 40% MORE nodes at 41% HIGHER NPS and finishes in the SAME TIME.** The 1% time gap sits well
inside both arms' spreads; the 41% NPS gap sits far outside them, so the speed difference is real and the
time equality is real.
⇒ ☠️ **THE NODE COUNT WAS NEVER THE RIGHT CURRENCY FOR COMPARING THE ARMS.** v2's larger node count has been
treated throughout the rebuild as a handicap (it motivated the whole margin re-sweep, and `RFP_MARGIN=1000`
was shipped to claw back −17%). At equal TIME the arms are level — which is exactly what 3,000 games said
(−9.5 / −3.2 Elo). Three instruments now agree: **games, STS (1854 vs 1796, inside the floor), and
time-to-depth.**
⚠️ **The cause is an INFERENCE, not a measurement.** Most likely v2 dropped v1's most expensive terms —
capture gains ("latency-heavy") and latent threat ("4-8x heavier than KS") and the heat map — and eval is
~1/3 of node cost. A per-term profile (`PROFILE_EVAL=1`) would settle it; nobody has run one on v2.
★ Corollary worth carrying: a v2-vs-v1 node comparison UNDERSTATES v2, and any future "v2 costs more nodes"
claim must be quoted beside NPS or time, never alone.
⚠️ Instrument note: both arms via `wac_speed` (MAX_DEPTH=10 LONG_FORMAT, 5 reps, pinned, same idle session),
so this is a valid same-session two-arm reading. It is NOT comparable to the `depth_nps_bench` LIGHTNING
figures elsewhere in this register.
☠️ The full knob string for the current one is in `dev_notes/current/EVAL-V2-CURRENT-CONFIG.md` §1 — a fingerprint without its knob
string is meaningless, and v2's string is now ~25 knobs long. ⚠️ Diagnostic PROBES (`space_probe`, `threats_probe`,
`ks_probe`) were added to `eval_v2.cpp`/`ChessAI.pyx` without changing any fingerprint — that is the check that proves they
are not in the search path, and it is worth re-running after adding one.

⚠️ **A fingerprint is only meaningful with its knob string.** Checking a build against the wrong baseline
reads as a regression that is not there.

## 🚨🚨🚨 CURRENT AS OF 2026-08-31 — `PROTECT_KILLERS` SHIPPED
```
DEFAULT (PROTECT_KILLERS=1 PROTECT_MAX_IDX=8), CLEAN harness:
        250 / 35,310,778 / EBF 3.784 / STS 1796          <- USE THIS
```
LMR no longer reduces **killer / counter-moves appearing in the first 8 move-list slots**
(`guard_killer` in `search_engine.cpp`; the knobs existed since 07-xx, commented "stop reducing the moves
most likely to be the critical misses", and had never been enabled).

🏆 **+12.4 ±9.4 Elo over 5,276 diverse-UHO games** — FIVE segments, five seeds (71/113/157/199/241),
**ALL FIVE POSITIVE**: +3.6 / +17.4 / +11.9 / +18.3 / +5.5. CI [+3.0, +21.8], zero excluded.
Bench: WAC 249→250 · STS **1657→1796 (+139)** · nodes +2.76% · **LMR wrong-reductions 1.696%→0.723%
(−57%, 5.4σ)**. Found via the AUC evidence map — `killer_or_countermove` scored 0.750 against the
wrong-reduction label ([[shadow-auc-evidence-map-and-protect-killers]]).
↩️ **Revert with `PROTECT_KILLERS=0`** → reproduces `249 / 34,362,161 / 3.767 / 1657` EXACTLY (verified).

### 🆕 2026-09-03 — TWO MORE BASELINE AXES (the WAC node column can no longer be trusted alone)
```
quiet corpus  (pyrun diagnostics/depth_nps_bench.py --n 60 MAX_DEPTH=10 PRESET=LONG_FORMAT)
        median nodes 249,014        <- THE NODE JUDGE
   same, MAX_DEPTH=12:  median nodes 912,452   => EBF slope 1.914
depth@~1s     (pyrun diagnostics/depth_nps_bench.py --n 60 PRESET=LIGHTNING)
        DEPTH reached median 12, mean 12.2   <- what a change is actually worth in play
```
🚨★★★★ **THE CANONICAL NPS FIGURE NEEDS ITS PRESET, OR IT IS A TRAP.**
```
NPS 450,201 = depth_nps_bench --n 60 PRESET=LIGHTNING, and it is the MEAN (median ~425,000)
              re-verified 2026-09-05: mean 455,422 / 454,296 / 451,846  (idle box, 3 reps)
⚠️ the SAME script at MAX_DEPTH=10 PRESET=LONG_FORMAT reads ~386,000 median -- a DIFFERENT REGIME
```
☠️ Comparing a LONG_FORMAT reading against the LIGHTNING baseline shows a phantom **−14% "regression" at
byte-identical node counts** — i.e. it perfectly mimics the instrumentation-cost signature this check exists
to catch. Nearly reported as real on 2026-09-05. ★ **MATCH THE INSTRUMENT (and the statistic — mean vs
median) BEFORE DIAGNOSING A REGRESSION**, the same rule the movegen arc produced.

☠️ **"Real EBF ≈1.7" IS RETIRED (2026-09-04).** That came from WAC totals; venue-matched on the quiet
corpus the slope is **1.914**. SF11 on the IDENTICAL 60 FENs: **1.452**, 26,265 nodes to d10 (we need
**9.48×** more), and it reaches **depth 15 on our 249,014-node budget** where we reach 10.
🧰 `pyrun diagnostics/_sf_node_bench.py --engine sf11 --n 60`. See
[[the-sf11-gap-is-two-thirds-node-efficiency]].

☠️★★★★ **THE RECORD-BEST CONFIG ON BOTH FIXED-DEPTH SUITES IS A REGRESSION IN PLAY.**
`LMR_PRODUCT_K=400` scores **WAC 256** (best ever; register best was 254) **and STS 1865** (best ever;
previous 1818) — while using **+113% WAC nodes / 2.8× quiet nodes** and reaching **depth 10 vs baseline 12**
at equal time. ⇒ **a config can hold the record on EVERY fixed-depth instrument we own and still be two
plies worse in a real game.** Anyone reading 256/1865 out of this register without the `depth@1s` column
reaches exactly the wrong conclusion. **ALWAYS quote depth@1s beside WAC/STS for a search change.**
See [[lmr-product-schedule-is-fully-saturated-against-the-rem-2-clamp]].
☠️ **WAC's node column reversed SIGN against the quiet corpus on 4 of 6 configs**
([[wac-node-counts-reverse-sign-on-the-quiet-corpus]]). WAC's previously-scored root prefix is 7.4% of the
root list vs **24.6%** on quiet positions, so root/ordering/carried-evidence changes work on a ~3× smaller
population there. ⭐ Validated by `CONT_HIST_PIECE_KEY`: −6.14% WAC but **+10.3% quiet**, and games said
−0.6 ±12.6 over 4,000 — **the games and the quiet corpus agreed; WAC was the outlier.**
⇒ **RECORD ALL SIX NOW** (WAC solves / WAC nodes / EBF / STS / quiet nodes / depth@1s). A node claim on WAC
alone is UNVERIFIED, and the direction of the venue effect is not predictable — measure it per config.
✅ Re-verified 2026-09-03 on the `last_proven` build: `250 / 35,310,778 / 3.784 / STS 1796` exactly.

☠️★★★★ **THE SHIP NEEDED A THIRD EDIT OR IT WOULD HAVE BEEN INERT.**
`search_engine.cpp` had `Config::PROTECT_KILLERS = env_flag("PROTECT_KILLERS", false)` — a **hardcoded
`false` fallback**, not `Config::PROTECT_KILLERS`. Flipping the header default alone would have been
overwritten at init: toggles dump would read 0, fingerprint would not move, and it would have looked like
the change "did nothing". Fixed for both `PROTECT_KILLERS` and `PROTECT_PV`.
★ **When shipping a gated knob, verification is INVERTED — prove the fingerprint MOVES, not that it is
byte-identical.** And grep the `env_*` registration for a hardcoded fallback first.

⚠️ **Every pre-08-31 fingerprint is now non-comparable.** ⚠️ Channel law: re-measure anything that was
judged against the old default — specifically **`CONT_HIST_PIECE_KEY`**, which interacts (it eroded this
guard's STS gain from +139 to +41 in the 2×2 corner).

## 🚨 PRIOR — harness fix — 2026-08-28 — `captureHistory` CLEAR-GAP FIXED (harness, engine UNCHANGED)
```
DEFAULT (LMR_SHAPE=1 LMR_PRODUCT_DIV=64), CLEAN harness incl. captureHistory:
        249 / 34,362,161 / EBF 3.767 / STS 1657          <- USE THIS
same build, PRE-fix (captureHistory carried across FENs):
        251 / 34,318,987 / EBF 3.785 / STS 1795
```
`clearSearchTables` (`search_engine.cpp`) cleared `historyHeuristics`, `moveFrequency`,
`counterMoveHeuristics`, killers/counters, `contHist2` and the caches — but **never `captureHistory`**,
which is live (read in `move_gen.h` under `ENABLE_CAPTURE_HIST`, written at six sites). So **every bench
this project has ever run carried capture ordering across unrelated FENs** — a hole left in the 08-14
contamination fix. One `std::fill` added alongside `moveFrequency`.

↩️ **Revert anchor RE-MEASURED on the clean harness:** `LMR_SHAPE=0` → **249 / 32,596,302 / 3.711 / 1629**
(it no longer reproduces the contaminated `243 / 31,764,817 / 3.729 / 1703` — use the new numbers).

☠️★★★★ **THE CONTAMINATION WAS CARRYING THE SHIPPED CANDIDATE'S FIXED-DEPTH CASE.** Clean-vs-clean the
`LMR_SHAPE` 1-vs-0 gap is **WAC 249 vs 249 (+0, was +8)**, **STS 1657 vs 1629 (+28, was +92)**, nodes
+5.4% (was +8%). The +8/+92 that motivated the calibration sweep was **substantially an artifact of capture
ordering carried across FENs**, and the two arms were contaminated by DIFFERENT amounts (−2/−138 vs
+6/−74) — ⇒ **a shared harness defect does NOT cancel in an A/B.** The ship itself still stands: it was
decided on **2800 games**, and games never call `clearSearchTables`. But the fixed-depth evidence for it was
weaker than recorded, which makes the flat fixed-TIME reading less of an anomaly than §1 of the 08-27
handoff claims. ⚠️ Every `LMR_PRODUCT_DIV` sweep row is on the contaminated bench — **`DIV` may not be
calibrated where we think it is; re-sweep before touching `LMR_PRODUCT_K`.**

☠️ **This is a HARNESS change, not an engine change.** `clearSearchTables` is diagnostic-only; games never
call it, so **no playing strength moved and nothing needs re-validating in games**. But **no fingerprint
recorded before 2026-08-28 is comparable to one recorded after** — same class of break as 08-14.

📏 Effect of removing the contamination: **WAC −2** (inside the ±5-6 floor), **nodes +0.13%** (nil),
**STS −138** (right at the ±150 floor). ⇒ the contamination was mildly FLATTERING the benches, but nowhere
near enough to have overturned any past verdict on its own. Deterministic bench, so −138 is exact — it is
the metric's Elo-correlation that is ±150, not the measurement.

## 🚨 PRIOR — engine ship — 2026-08-27 — LMR PRODUCT SCHEDULE SHIPPED (`379a5c3`)
```
DEFAULT (LMR_SHAPE=1 LMR_PRODUCT_DIV=64), CLEAN harness:
        251 / 34,318,987 / EBF 3.785 / STS 1795          <- USE THIS
```
`reduced_search_depth` now keys reduction on the node's OWN remaining depth and combines it with the move
number MULTIPLICATIVELY (`log(rem) x log(move)`, the classical Stockfish shape) instead of the additive form
that derived its base from the ITERATION depth and applied one constant at every node. The old form
mis-reduced near the horizon — wrong-reduction ~1% at L1-L5 but **4.1% at L6 and 6.2% at L8** (documented in
`search_engine.h`); `log(remaining)` collapses the reduction toward zero down there by itself.

🏆 **+20.7 ±15.1 Elo over 2800 diverse-UHO games** — 7 segments, varied seeds (7/23/41/59/77/93/109),
**6 of 7 positive**, pooled LLR **+2.807** against a ±2.944 bound (never formally crossed).
Per-segment: +28.7 / +29.6 / +24.4 / **−15.6** / +16.5 / +39.3 / +22.6.
★ The one negative segment moved the pool by ~11 Elo on its own — **three consistent segments did not
predict the fourth**, even though those three clustered inside 0.7pp. Tight early clustering is a
coincidence that regresses, not extra evidence.

⚠️ **This is a node-INCREASER (+8%) and fixed-TIME benches read FLAT** (+6 WAC unstable across two passes,
−3 STS). So the gain is NOT depth — mean depth actually falls ~0.2 ply at fixed time. Best available
explanation: fewer catastrophic mis-reductions near the horizon, which costs games but barely moves a
pass/fail tactical suite. ⚠️ Untested story, not a measurement.
⚠️ `LMR_PRODUCT_K=2480` was NEVER swept (only `LMR_PRODUCT_DIV`); the phase modulation and the
deep-endgame disable were deliberately preserved to isolate the form change. Both open.
↩️ **Revert with `LMR_SHAPE=0`** → reproduces `243 / 31,764,817 / 3.729 / 1703` EXACTLY (verified).
Also gated-off/byte-id in this build: `PRESEARCH_OFF_FILL` (see the presearch memories).

## 🚨 PRIOR — 2026-08-22 — SEE-captures + C1 SHIPPED (`f831263`)
```
DEFAULT (SEE-captures bundle), CLEAN harness:   243 / 31,764,817 / EBF 3.729 / STS 1703   <- reachable via LMR_SHAPE=0
```
Defaults now also include `SEE_PRUNE_CAPTURES=1 SEE_PRUNE_CAPTURE_MARGIN=1000 ENABLE_TT_FLAG_FIX=1
ENABLE_NULL_MATE_CLAMP=1` on top of the 08-14 bundle. Game-validated **+18.4 Elo / 2400g diverse UHO,
CI [+6, +31]** ([[fixed-openings-inflate-game-reads-and-maybe-d7]] for why diverse openings were mandatory).
**Nodes −13.3%** (SEE-capture pruning) — that is where the Elo comes from at fixed TIME. ⚠️ **Fixed-depth
WAC and STS BOTH DROPPED** (250→243, 1771→1703) — EXPECTED for a node-reducer: fewer nodes at fixed depth,
but the savings buy depth at fixed time. Do NOT read the drop as a regression; a node-saver understates on
fixed-depth benches ([[balanced-sts-noise-floor-confirmed-by-games]]). No colour-symmetry gate (search, not
eval). ↩️ **Revert** the whole bundle with `SEE_PRUNE_CAPTURES=0 ENABLE_TT_FLAG_FIX=0 ENABLE_NULL_MATE_CLAMP=0`
→ back to the 08-14 fingerprint below. Also gated-off/byte-id in this build: `ENABLE_KS_UNIFIED`, `KS_PHASE_FLOOR`.

## 🚨 PRIOR — 2026-08-14 — OvD bundle SHIPPED (`7743cad`) + diagnostic-harness CONTAMINATION FIXED (pre-SEE-captures)
```
DEFAULT (bundle), CLEAN harness:      250 / 36,651,879 / EBF 3.751 / STS 1771   <- pre-SEE-captures baseline
DEFAULT (bundle), contaminated (old): 250 / 36,831,767 / EBF 3.772 / STS 1670   <- pre-clearSearchTables, DIAG_NO_CLEAR=1
```
⚠️ 2026-08-14: `run_one` now clears the persistent learning tables per position ([[diagnostic-harness-history-contamination]]),
so ALL bench numbers shifted (positional far more than tactical: STS +101/+3.3pp, WAC ~0.5%). Byte-id checks are now on the
CLEAN harness (default). The GAME engine is byte-unchanged (clear is diagnostic-path only) — the +20.8 ship is unaffected.
Every fingerprint BELOW this block was taken on the CONTAMINATED harness — re-measure before using as a clean anchor.
Bundle = defaults now include `OVD_BOUNDED_MODE=2 CENTRAL_BOUNDED_MODE=1 CENTRAL_CAP=150 KS_DEFAWARE_MODE=1` (+20.8 Elo,
[[bundle-ovd-central-defaware1-confirmed-plus20]]). **Pre-bundle baseline still recoverable** by forcing those four back
to `OVD_BOUNDED_MODE=0 CENTRAL_BOUNDED_MODE=0 CENTRAL_CAP=100 KS_DEFAWARE_MODE=0` → exactly `250 / 35,426,396 / EBF 3.800`
(verified 2026-08-14). Mirror/balanced fingerprints below predate the bundle — re-measure before using them as a bundle A/B anchor.

## 🚨 PRIOR — 2026-08-08 (late) — `KING_ZONE_SYM_MODE=2` SHIPPED on top of the 7-fix bundle
```
        250 / 35,426,396 / EBF 3.800 / STS 1631
MIRROR: 245 / 35,727,805 / EBF 3.856 / STS 1741
BALANCED:  tactical 495      positional 3372
```
Defaults, no knobs. ↩️ **`KING_ZONE_SYM_MODE=0` reproduces the previous fingerprint EXACTLY**
(250 / 34,426,396 / EBF 3.723) — verified, so the whole king-zone change is one env value away.
**Every entry below this block is HISTORICAL — do not check a build against them.**

⚠️ **Read the balanced totals, never the orig column.** orig alone read **−146** and mirror **+111**; the
balanced total is **−35**, which is what the pre-ship measurement predicted and is inside the ~140
jaggedness band on a 6000-point suite. A ship decision taken on `sts300` alone would have been rejected.
⚠️ **It is NOT free on nodes: +2.9% orig, +5.5% mirror, EBF 3.723 → 3.800.** Node counts are exact and
deterministic, so unlike the STS delta this cost is real and outside noise. It gives back most of the
7-fix bundle's −2.0%. Priced at REAL EBF ≈1.7 it is small, but do not call the ship "free".

### What it bought (file mirror, N=651)
| | `=0` | `=2` shipped |
|---|---|---|
| violations | 43 (6.6%) | **14 (2.2%)** |
| the 24 mp class (2 × `CHEAP_BISHOP_KING`) | 5 entries | **eliminated** |
| worst | 194 mp | 194 mp |

🚨 **CORRECTION — the file-mirror worst case is 194 mp, NOT 24 and NOT 5.** The 2026-08-08 handoff
recorded "worst 24 → 5 mp"; that was read off the 24 mp class and MISSED a 194 mp outlier sitting above
it **in both arms**. Repro `5k1r/5pp1/8/p3Rp2/3b4/3p2B1/6PP/7K w` (ours +5829, flipped +6023). The
king-zone fix neither causes nor touches it. ▶️ **Live, unexplained, and the best remaining file-mirror
lead** — it fits the standing prediction of one or two more moderate systematic defects.
★ Same shape as the WAC 243/250 error in the same session: **re-read every field of a fingerprint when
you edit any field of it**, and read the worst case off the TOP of the list, not off the class you were
looking for.

### 🧰 2026-08-09 (late) — capgain work is GATED, fingerprint UNCHANGED
Three knobs added; `ENABLE_CAPG_LAZY_PIN` defaults **true** and is byte-identical (verified: the
fingerprint above reproduces exactly). `ENABLE_CAPG_NET_SELECT` and `ENABLE_CAPG_PROMO_CREDIT` default
**off**. ⚠️ If the bundle is ever shipped it changes the eval broadly ⇒ **re-record ALL FOUR suites AND
run `refresh_bank_ours.py`** to relabel the corpus (never fit stale).
Bundle reading vs this baseline: tactical 494 (−1) · positional 3307 (−65) · **WAC nodes 34,330,682
(−3.1%)** · peak NPS 439,067 vs 434,680 same-session (neutral).
See [[capgain-fictional-compensation-and-the-bundle]].

### 🎮 GAME-TESTED 2026-08-09 — the EG clamps are NEUTRAL, lane PARKED, defaults UNCHANGED
`EG_CLAMP_KNIGHT=3950 BISHOP=4200 ROOK=5850 QUEEN=11400` (midgame-equivalent headroom) vs these defaults:

    +455 -450 =295 of 1200 (50.2%)   elo ~ +1.4 ± 23.1   LLR -0.069   INCONCLUSIVE

★★★ **The bench said −59; games said +1.4 ± 23.1.** Independent confirmation of the ~150 balanced-STS
noise floor that the near-inert arm measured (H=2000 barely binds and read −151).
⇒ **|balanced STS| < ~150 is UNRESOLVABLE — never rank candidates inside it.**
☠️ **NEVER-PEEK PROVEN:** at 91 games this same run read **elo ~ −31**. See
[[balanced-sts-noise-floor-confirmed-by-games]].

### 🧱 `EG_CLAMP_KNIGHT/BISHOP/ROOK/QUEEN` are now WIRED (were registered but absent from the eval)
Applied at the end of each `evaluate_*_endgame`, per colour (`std::max(total, -CLAMP)` for white, which
accumulates negative; `std::min` for black) so the clamp bounds magnitude and is mirror-symmetric by
construction. **Default 0 = disabled ⇒ byte-identical**, proven by the `KING_ZONE_SYM_MODE=0` run above
reproducing the old fingerprint to the node.
⚠️ Speed: 4 predictable int-load-and-branch per endgame PIECE, bounded by construction, not by ruler —
the `wac_speed` taken at the time was contaminated by host load (5.4% spread) and was DISCARDED. A
same-session two-arm reading is still owed.

Ships: `KNIGHT_MOB_FIX=1` · `PAWN_SUPPORT_WRAP_FIX=1` · `ROOK_DBLCOUNT_FIX=0` (SYM_UP stays 1) ·
`ROOK_RANKWIN_FIX=1` · `CAPG_INVARIANT_ORDER=1` · `KS_ROUND_FIX=1` · `ROOK_ENEMY_RANKWIN_MODE=2`.

### The bundle is FREE, and tactically POSITIVE
| | old baseline | shipped |
|---|---|---|
| colour-swap violations | **74.5%** | **1.4%** |
| file-mirror worst | 1519 mp | ~~24 mp~~ **194 mp** (see the correction above) |
| balanced positional | 3406 | **3407 (+1)** |
| balanced tactical | 485 | **500 (+15)** |
| nodes | 35,138,590 | **34,426,396 (−2.0%)** |

☠️☠️★★★ **NEVER quote a per-fix cost from a PARTIAL sweep.** As fixes landed the bundle read
**−147 → −142 → −107 → −48 → −172 → +1**. Every intermediate number dissolved, including a −124 that was
written up as a real cost one fix before it vanished. See
[[partial-fix-sets-have-no-meaningful-cost]].
🚨🚨 **RECORD ALL FOUR SUITES.** `sts300` is 177w/123b and `wac` is 190w/110b — both colour-skewed, and
the skewed STS once ranked two candidate fixes BACKWARDS. 🧰 `sts_suite sts300_mirror.epd <tag>` ·
`wac_suite wac_mirror.epd <tag>` ([[sts-is-colour-skewed-mirror-the-suite]]).
### ⚡ SPEED — SAME-SESSION both arms, on the GUARD-FIXED binary
| | pre-sweep | shipped |
|---|---|---|
| nodes (exact, deterministic) | 35,138,590 | **34,426,396 (−2.0%)** |
| peak NPS (peak-of-5, pinned) | 451,595 (spread 7.5%) | 456,765 (spread 0.8%) |
| **time-to-depth** | 77.81 s | **75.37 s (−3.1%)** |
✅ **~2-3% faster to depth, carried by the NODE reduction.** ⚠️ The +1.1% NPS sits inside the pre-sweep
arm's own 7.5% spread ⇒ NPS is UNCHANGED within resolution; do not claim it.

☠️🚨 **AN UNGUARDED `getenv` COST 7.5% PEAK NPS AND BYTE-IDENTITY COULD NOT SEE IT.** A `CAPG_TRACE`
print was added as `if (std::getenv(...))` instead of the house
`if (g_capture_eval_breakdown && std::getenv(...))`. The flag is false in the search path and
short-circuits the getenv away; without it, a linear scan of `environ` ran per applied capture per eval
in the hot loop. Removing it: peak **424,755 → 456,765**, spread **6.7% → 0.8%** (it was inflating
measurement NOISE as well as runtime). Node counts were identical throughout, so it survived a full
re-baseline and was only found when the owner asked about leftover instrumentation.
⇒ **Every earlier speed number in this session measured the instrumentation, not the bundle.**
See [[three-recurring-self-check-failures]].

### 📉 CORPUS ERROR — and why it is blind to this work
`train 228.011 / val 230.105` vs the pre-sweep `228.099 / 230.949` ⇒ **0.4%**. Nine real defects removed
(violations 74.5% → 1.4%, +15 balanced tactical solves) barely moved the fit objective, because the loss
scores each position INDEPENDENTLY and cannot see that the MIRRORED position evaluates wrongly.
★ A whole class of genuine error is structurally invisible to the corpus — a fourth independent reason
to distrust it, alongside the −86 Elo SPRT, val/train 0.99, and the flattening signature.

↩️ The whole bundle is revertible via the env string; the pre-sweep engine is
`243 / 35,138,590 / EBF 3.839 / STS 1755`.

### ⏸️ An 8th fix exists, is CORRECT, and is deliberately NOT shipped
`ENABLE_CAPG_LVA_STATIC` — the capgain gather ranks attackers by `square_values[]` (EVAL MAGNITUDE)
instead of piece TYPE, so a target attacked by both a rook and a pawn resolves differently per
orientation. `_static` is the fix, and it is the same correction `ENABLE_SEE_FIX` already made in
`see()`. It takes violations **1.4% → 0.2%**.
☠️ **But it measures −108 balanced STS, −4 tactical, +1.5% nodes, and it fires on only 0.9% of
positions** — a narrow change with a disproportionate bench cost, most likely because the capgain
constants were fitted around the magnitude-based choice.
★ **Crucially the partial-sweep excuse does NOT apply here**: only 2 positions still violate, and 2
positions cannot produce 108 STS points. Unlike every mid-sweep cost tonight, this one is the
trustworthy kind. ▶️ If it is ever shipped it should be on GAMES, not on a bench veto (STS has been
wrong in this direction: capped threats read −61/−77 and won +45 Elo).

🚨🚨 **RECORD ALL FOUR SUITES FROM NOW ON.** `sts300.epd` is 177w/123b and `wac.epd` is 190w/110b, so
BOTH are colour-skewed and neither can judge a colour change alone — the skewed STS ranked two candidate
fixes **backwards**. Balanced = orig + mirror ([[sts-is-colour-skewed-mirror-the-suite]]).
🧰 `sts_suite <suite> <tag> [KEY=VAL]` and `wac_suite <suite> <tag> [KEY=VAL]`; mirrors are
`suites/sts300_mirror.epd` and `suites/wac_mirror.epd`.

### The trade, stated honestly
| | session start | now |
|---|---|---|
| balanced tactical | 485 | **496 (+11)** |
| balanced positional | 3406 | **3264 (−142)** |
| nodes | 35,138,590 | **34,540,660 (−1.7%)** |
| colour-swap violations | 57.4% | **23.8%** |

★ The −142 is essentially all the pawn-support wrap fix (−105 measured alone, plus interaction). It was
shipped as CORRECTNESS with its cost recorded and **UNEXPLAINED** — the "stale EG_SUPPORT/EG_LATENT"
theory was measured and REFUTED (clamp binds LESS with the fix on, mean structural goes DOWN, and White
is byte-identical in that probe). ⚠️ **Un-shippable back out**: `ENABLE_PAWN_SUPPORT_WRAP_FIX=0` returns
the positional points and the colour bug together. STS has been wrong in this exact direction before
(capped threats: −61/−77 STS, **+45 Elo in games**), so games are the open question here.

⚠️ **CORRECTED 2026-08-08: the solve count is 243, not 250.** The first write-up of this row carried the
PREVIOUS row's 250 across while updating the node count — the two WAC numbers were never re-read
together. Re-measured twice on the same binary: **243 / 35,138,590 / EBF 3.839**, byte-identical both
times, and STS reproduces at 1755. So the colour-symmetry fix cost **−7 WAC solves** alongside its
+70 STS; only the STS half of that trade was recorded at the time.
★ WAC is at ceiling (~84%) and carries far less signal than STS
([[exchange-rate-sts-vs-nodes-and-why-search-loses]]), so this does not overturn the fix — but a
fingerprint is a byte-identity gate, and a wrong digit in it silently converts "reproduced exactly"
into "regressed by 7". **Re-read every field of a fingerprint when you edit any field of it.**

The change is the king-race tempo polarity fix (two sites: `advanced_endgame_eval`'s inline passer block,
and its live V3 successor `passer_king_race_one`). A correctness fix, so byte-identity was broken on
purpose. ★ **It bought +70 STS on its own** (1685 → 1755) — larger than a 63-knob joint descent produced,
and in the opposite direction.
⚠️ **STS 1755 is the number to beat now.** The old 1685 was measured on a different engine; comparing to
it will read a −70 regression as neutral, or neutral as a win.
⚠️ The eval is still colour-asymmetric in **57.4%** of positions, so this fingerprint will move again when
the cleanup continues. Re-record it each time. See [[eval-colour-asymmetry-is-live-and-widespread]].

## ↩️ HISTORICAL — capped static threats (defaults, shipped 2026-08-04, superseded 2026-08-07)
```
(no knobs — this is the default build)
ships: ENABLE_THREATS=1  SCALE_THREATS=75  THREATS_STANDING_ONLY=1  THREAT_PER_TARGET_CAP=800
```
| WAC solves | nodes | EBF | STS d10 | STS d12 |
|---|---|---|---|---|
| **250 / 300** | **35,791,173** | **3.804** | **1685 / 3000** | **1674 / 3000** |

✅ **Verified**: the shipped defaults reproduce the env-knob measurement to the NODE (250 / 35,791,173), so
this is the tested config, not a near-variant.
🏆 Game-validated: **+45.0 ±40.6 Elo, +171 −121 =96 over 388 games, SPRT H1 accepted** vs the 2026-08-01
default ([[threats-per-target-cap-and-hanging-redundancy]]).
🚨🚨 **THE BENCH DISAGREED IN BOTH REGIMES AND WAS WRONG.** STS fell 1746→1685 (d10) **and** 1751→1674
(d12) — reproducibly negative at two depths — while this arm won +45 Elo. ⇒ **A d12-confirmed STS loss is
NOT evidence of weakness**; the second-regime check establishes REPRODUCIBILITY, not correctness. WAC rose
246→250. **Do not "fix" the STS drop** — it is concentrated in the `sts_guard` tier, which is exactly what
the term trades away (repairs the worst-scored positions, taxes the best).
⚠️ Cost: **NPS median-of-3 = 446,218** (451,338 / 446,218 / 431,947; 4.5% spread) vs the prior default's
458,988 ⇒ **−2.8%**, and nodes +2.0% ⇒ ~+5% time-to-depth. Small, and the +45 Elo is already NET of it
(the SPRT was time-controlled). ⚠️ The spread is wider than the prior default's 1.1% — take 3 runs, not 1.

## 📉 IT DID NOT REDUCE COLLAPSES — the gain is elsewhere
200-game `vs_sf 2400` mine on the shipped build vs two pre-ship samples on the same opponent:
| | pre-ship s1 | pre-ship s2 | SHIPPED |
|---|---|---|---|
| score /200 | 89.0 | 90.4 | **95.6 (47.8%)** |
| collapses | 69 | 58 | **66** |
| points forfeited | 61.5 | 48.0 | **58.0** |
| positional / KS | 63/34% | 69/26% | **61/36%** |

★★ **Score rose ~2.6-3.3pp (independent corroboration of the SPRT on a different venue) while the collapse
burden did NOT move** — 58.0 forfeited points sits inside the pre-ship 48.0-61.5 range. ⇒ **the +45 Elo came
from ordinary play, NOT from the collapse channel**, so ~50-60 points per 200 games are still being thrown
away exactly as before and that lane is untouched. ⚠️ This mildly contradicts the corpus profile, which
showed the gain concentrated in the worst-scored decile — **"corpus worst decile" ≠ "games we collapse in".**
↩️ **Revert with `ENABLE_THREATS=0`** ⇒ returns to the 2026-08-01 fingerprint below.

## PREVIOUS — material-fix bundle (superseded 2026-08-04, reachable via `ENABLE_THREATS=0`)
```
(no knobs — this is the default build)
ships: ENABLE_MATERIAL_COUNT_FIX=1  ENABLE_PASSER_V3=1  MOD_KS_REALIZ=128
```
| WAC solves | nodes | EBF | STS |
|---|---|---|---|
| **246 / 300** | **35,089,668** | **3.846** | **1746 / 3000** |

✅ **Verified on the SHIPPED build**: WAC and nodes reproduce the env-knob measurement **exactly**
(246 / 35,089,668 to the node), and STS reproduces to the point — so the defaults are the tested config,
not a near-variant. (That check exists because gravcap's "shipped-constants variant" read **−90 STS**
versus the real thing.)
⚠️ **WAC solves FELL 254 → 246 while STS rose 1629 → 1746.** That is the intended trade, not a regression:
WAC is at ceiling (84.7%) and STS carries the positional gap
([[exchange-rate-sts-vs-nodes-and-why-search-loses]]). **Do not read the WAC drop as a bug.**
🏆 Game-validated: **+36.7 Elo over 503 games, SPRT H1 accepted** ([[ksr-bundle-game-validated-plus37]]).

✅ **NPS median-of-3 = 458,988** (456,361 / 458,988 / 461,341 — 1.1% spread; all three byte-identical at
246 / 35,089,668). Versus the retired default's ~468k that is **−2%**, i.e. the bundle is very slightly
slower per node — far too small to price against +36.7 Elo, but record it so a future speed claim has a
real number to beat.

### Depth-12 companion fingerprint (same build, `MAX_DEPTH=12`)
| | WAC solves | nodes | EBF | STS |
|---|---|---|---|---|
| d10 | 246 | 35,089,668 | 3.846 | **1746** |
| d12 | **261** | **104,930,403** | 3.606 | **1751** |

★★ **Two extra ply buy +15 WAC but only +5 STS.** Depth buys TACTICS and almost no POSITIONAL
understanding on this build ⇒ our STS deficit is **eval-limited, not depth-limited**. That is independent
instrument-level support for the eval lane over the search lane (previously argued only from the
6-for-6 vs 0-for-13 track record). ⚠️ Corollary: **d10 STS cannot see a change that only pays at depth** —
if a candidate is depth-sensitive, re-read it at d12 before believing a flat d10 result.
★ 35.1M → 104.9M nodes over 2 ply = **1.73× per ply**, independently reconfirming the REAL EBF ≈ 1.7 that
[[exchange-rate-sts-vs-nodes-and-why-search-loses]] says to price node savings with — **not** the printed 3.8.

## PREVIOUS — post-gravcap defaults (still reachable, retired 2026-08-01)
```
ENABLE_MATERIAL_COUNT_FIX=0 ENABLE_PASSER_V3=0 MOD_KS_REALIZ=0
```
| WAC solves | nodes | EBF | STS |
|---|---|---|---|
| 254 / 300 | 35,982,407 | 3.820 | 1629 / 3000 |

Clean NPS ~468k (median-of-3). Fire-rate reference at these defaults:
**`lmp_fires = 19,970,133`**, `lmp_exempt_saves = 0`, `hist_prune_fires = 0` (both guards off).

## OLDEST — pre-gravcap (reachable ON TOP of the three knobs above, VERIFIED 2026-07-30)
```
ENABLE_HISTORY_SATURATION=0 ENABLE_HISTORY_MALUS=0 ENABLE_CAPTURE_HIST=0 \
STATSCORE_OFFSET=512 STATSCORE_DIVISOR=1024
```
| WAC solves | nodes | EBF | STS |
|---|---|---|---|
| 249 / 300 | 38,840,709 | 3.934 | 1662 / 3000 |

★ Reproduced **exactly** from the post-gravcap build, so shipping the defaults cost nothing in
reversibility — the whole pre-gravcap engine is one env string away. **Run this check after any change to
the gravity/statScore knobs**; if it stops reproducing, something that should be gated is not.

⚠️ **The five gravcap values are ONE ATOMIC UNIT.** Reverting gravity while leaving
`STATSCORE_OFFSET/DIVISOR` at 0/683 (or vice versa) leaves the shipped statScore-LMR channel reading a
distribution it was never fitted to — worth **−90 STS** in the direction we measured.

## Rule
1. **Every build** ⇒ check against the CURRENT fingerprint with no knobs. A gated feature that changes it
   is not gated.
2. **Any before/after** ⇒ use the knob string above rather than `git checkout`; no rebuild, no risk.
3. **When a new default ships** ⇒ append a row here *in the same session*, and mark the superseded one.
   The old fingerprint becomes **actively misleading**, not merely stale.

Related: [[gravcap-shipped-plus33-elo]], [[byte-identity-does-not-imply-speed-identity]]
(byte-identity guards DECISIONS, not COST — always pair it with an NPS reading).
