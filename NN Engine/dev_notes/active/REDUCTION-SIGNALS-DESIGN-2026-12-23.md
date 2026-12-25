# What the late-move reduction reads: three open signals, counted one by one (2026-12-23)

Status: **the three signals are counted and none holds (§4), so there is no package and a3 stays parked. The count showed what the
cutoff count stands in for: how far the side to move is below alpha, which our reduction does not read. That term met both of its rules (§6) and lost in games: -8.6 Elo (95% -16.6 … -0.6) over 4,000, 12-25 (§7). Every switch stays off.** Branch `red-signals`, every switch off by default. Step 3f of `RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md`.

## 1. The question

A late move's reduction reads the plies left, the move's number, the material and the move's history. Other engines read more. Three
signals were still open on the search map:

| signal | what it says | who uses it | our switch |
|---|---|---|---|
| **beta cutoffs one ply down** | the opponent's replies refute most moves here, so the rest can lose more | SF16 on (more than 3: one ply more) | `LMR_CUTCNT`, `LMR_CUTCNT_RED`, `LMR_CUTCNT_FORM` |
| **the size of the correction** | the static eval is unreliable here, so reduce less | SF17 on, Reckless | `LMR_CORR_W` |
| **credit for the opponent's last quiet on a fail-low** | no reply beat alpha, so the move that led here was good | SF, for years | `HIST_FAILLOW_CREDIT`, `HIST_FAILLOW_PCT` |

Each is small alone, so they are counted one by one, and those that hold are played as **one package with a3** (`SV2_HIST_ALLNODE_GATE=3`,
parked on 12-22: +11.2 in self-play, -2.30 pp outside). a3's re-test trigger is a change to what the reduction reads.

## 2. How they are written

- Both reduction signals enter the `LMR_FRAC` sum in 1/1024 ply, beside the history term. `LMR_RED_CAP` (2 plies) still guards the
  horizon, so an extra ply shows only where depth remains (from about 6 plies left), and a pinned defender is never reduced more.
- The cutoff count has two forms: 0 = since the parent's node began, as the references count; 1 = since this node began. An isolated
  exclusion search does not count.
- The credit writes the butterfly history (bit 1) and the one-ply continuation history (bit 2), only after a quiet, non-null move.

**What makes the third one doubtful here.** At a null-window parent, the move whose child failed low cuts the parent right away and gets
the parent's own cutoff credit. The new credit then mostly doubles that bonus. Where it does add something, a reduced scout beat the bound
and the full-depth search then took it back, the credit goes to a move that was refuted.

## 3. The count

**What there is to win.** In the 12-02 log (gen 7.10), 107 of 43,962 accepted reductions were wrong (0.24%; 0.6% at 3-4 plies left, about
0.1% from 5 up). So a signal that reduces *less* can repair very little unless it finds the wrong ones sharply, and the larger room is in
reducing *more* where it is safe.

**The sample.** The reduction shadow (`-DSV2_SHADOW_LOG`) searches 1 in 16 accepted reductions again with some of the plies restored, on
WAC300, STS300 and game100 at depth 10. It now logs both forms of the cutoff count and the correction's size as they stood when the
reduction was decided. The rate of wrong reductions with the signal is divided by the rate without it, within equal plies left, plies
removed and move-number bands (Mantel-Haenszel), so a signal that only repeats the move number shows nothing. The same run benches the
switches at fixed depth.

**Registered before the build:**

| | expected | range |
|---|---|---|
| more than 3 cutoffs one ply down (form 0): share of the reduced moves | 40% | 15 ... 70% |
| ... wrong reductions, with / without | 0.75 | 0.4 ... 1.2 |
| ... nodes with `LMR_CUTCNT=3` | -1.5% | -5 ... +1% |
| the largest quarter of corrections: wrong reductions, with / without | 1.3 | 0.8 ... 2.0 |
| ... nodes with `LMR_CORR_W=1` | +1% | 0 ... +4% |
| the fail-low credit: nodes with `HIST_FAILLOW_CREDIT=3` | 0% | -2 ... +2% |

**Rules, per signal:**
- **Cutoff count:** the ratio at most 0.70 with its 95% upper bound below 1 (all three sets together), and nodes at least 1% down on two of
  the three sets with no more than 5 solves lost on any.
- **Correction size:** the ratio at least 1.5 with its 95% lower bound above 1.
- **Fail-low credit:** nodes at least 1% down on two of the three sets with no more than 5 solves lost on any.
- The best form of the count is read off once; picking it from this sample flatters it, so its games are the test.
- **One or more hold:** those join a3 as one package, 4,000 games on whatever #361 to #363 leave. **None holds:** the step stops, and a3
  stays parked.

**Limits.** The shadow sees only moves the reduced search called bad, not the extra re-searches a signal causes or saves; the nodes cover
that side. Benches start from empty tables. Wrong reductions from one position are not independent, so the intervals are a little narrow.

## 4. The count (12-23): none of the three holds

Gates passed: 250 / 20,978,963 on both builds, `ENABLE_SINGULAR=0` 254 / 20,379,868. 538,783 samples, 2,633 of them wrong reductions
(0.36% on WAC300, 0.49% on STS300, 0.80% on game100). Log: `E:\chess_data\redsig\count.log`; scripts `count.sh`, `shadow_mh.py`, `gap.py`.

| signal | registered bar | read | verdict |
|---|---|---|---|
| more than 3 cutoffs one ply down | ratio at most 0.70 | **4.98** (95% 4.59 ... 5.40), 2.9 ... 6.7 by set | fails, with the **opposite sign**: our reductions are wrong five times as often there |
| the largest quarter of corrections | ratio at least 1.5 | 1.44 (1.32 ... 1.57), 1.43 / 1.43 / 1.66 by set | fails narrowly; it only asks for more nodes (+0.1 ... +3.1%) |
| fail-low credit, butterfly | nodes at least -1% on two sets | +2.2 / +3.4 / +8.7% | fails |
| fail-low credit, continuation | same | first build: no change at all, because the write never landed. Repaired: +1.4 / +3.1 / +1.8% alone, +2.9 / +6.9 / +5.8% with the butterfly half | fails |

Nodes for `LMR_CUTCNT=3`: +1.9 / -4.3 / -4.5%. That saving is not a reason to play it: it cuts exactly where the reduction is already wrong
most often.

**Why the cutoff count has the opposite sign.** A child that cuts inside its move loop was not refuted by its static eval, so the position
is close to alpha; a hopeless one is refuted without a search. Hold the distance below alpha equal and the count says nothing: the ratio
is **1.00** (0.92 ... 1.09). It was a stand-in. The distance is the signal (alpha less the eval after the move, the mover's view):

| wrong reductions, by distance below alpha | 3-4 plies left | 5-6 | 7+ |
|---|---|---|---|
| at or above alpha | 5.12% | 2.96% | 1.68% |
| 0 - 300 millipawns below | 1.81% | 0.93% | 1.07% |
| 300 - 600 | 0.84% | 0.36% | 0.29% |
| 600 - 1,000 | 0.32% | 0.24% | 0.16% |
| 1,000 - 1,500 | 0.07% | 0.09% | 0.05% |
| 1,500 - 2,200 | 0 | 0.04% | 0.01% |
| 2,200 and more | 0 | 0.00% (1) | 0.00% (1) |

Our reduction does not read it. The S4 audit listed it as missing in November (M3: SF19 adds `3 * clamp(alpha - eval, -64, 96)`), and it was
never built. The summed history hardly separates by comparison (below 0: ratio 0.88).

## 5. The distance below alpha in the reduction: written, registered before its build

`LMR_GAP_W` adds clamp((alpha - eval - `LMR_GAP_C`) x W / 1000, `LMR_GAP_MIN`, `LMR_GAP_MAX`) in 1/1024 ply to the reduction, at null-window
nodes. Far below alpha a late quiet loses up to one ply more; at or above alpha up to half a ply less. The arm: W 1024, C 500, -512 ... +1024.
`LMR_GAP_FORM` 0 reads the node's own corrected eval, which costs nothing; 1 the eval after the move, as counted above.

**What could make it worthless:** far below alpha, the child's reverse futility often returns at once (step 3b's eval half was dropped for
exactly that, 99.7%). So the count also logs what each reduced search costs. The room is where the child is too deep for that cut: a child
with c plies left needs 570 x c.

| | expected | range |
|---|---|---|
| node's own eval at least 1,000 below alpha: wrong reductions, with / without | 0.10 | 0.03 ... 0.30 |
| ... share of the nodes under accepted reductions that lie below them, 5+ plies left | 20% | 5 ... 45% |
| how well the distance ranks wrong reductions (AUC): node's eval / eval after the move | 0.88 / 0.93 | 0.80 ... 0.93 / 0.88 ... 0.96 |
| nodes, the arm on form 0 | -4% | -10 ... +2% |

**Rules.** The first at most 0.30 and the second at least 10%: the arm goes to a ladder and then to games. Form 1 replaces form 0 only if its
AUC is at least 0.03 better. WAC at least 246 and no set more than 5 solves down, or the arm is halved once (W 512) and read again; no
other tuning before games.

**Why the continuation half was silent:** it looked up the move two plies back in `g_searchStack`, which search v2 fills only while the two-ply
continuation table is on (it is off). A trace found 0 of 65,536 credits with such a move. Fixed in 1e08685; the table above has both reads.

## 6. The distance term's count (12-23): both rules hold, and little is saved

536,040 samples, 2,520 wrong. Logs: `E:\chess_data\redsig\count2.log`, `hold3.log`, `hold4.log`; scripts `gap2.py`, `nd.py`.

| | expected (range) | node's own eval (form 0) | eval after the move (form 1) |
|---|---|---|---|
| at least 1,000 below alpha: wrong, with / without | 0.10 (0.03 ... 0.30) | **0.035** (95% 0.029 ... 0.043) | 0.009 (0.007 ... 0.013) |
| share of the nodes below them, 5+ plies left | 20% (5 ... 45) | 43.7% as registered; **20.5%** without each move's own node | 46.5% |
| AUC | 0.88 / 0.93 | 0.861 | **0.907** |
| nodes, WAC300 / STS300 / game100 | -4% (-10 ... +2) | -1.2 / +0.3 / +1.9% | -0.2 / 0.0 / -2.0% |
| solves | WAC at least 246 | -1 / +5 / +1 (WAC 249) | +1 / -2 / -1 (WAC 251) |

- **The registered node measure was flawed:** it counted each reduced move's own node, which no reduction can save. The honest share, 20.5%, still
  clears the 10% bar, but such a search takes 2-3 nodes on average, so there is little to cut. The term moves effort from hopeless moves to
  close ones; it hardly saves any. That is why the nodes stay level and only games can say what it is worth.
- **Form 1 plays**, by the rule (AUC better by 0.046, bar 0.03). Its first bench read +11 ... +15% nodes, which was bookkeeping: an eval call counts
  as a node, and the child asks for the same eval again. Not counted twice, it is level.
- **One rule added after these reads, before any timing:** the rule for the form said nothing about cost. Form 1 has to stay within 1.03 of the
  base's time on the pinned bench, the bar every arm has; if it does not, form 0 takes its place under the same bar.

**Queue #364** (behind #363) plays it for 4,000 games at 10+0.1, after the reduced-depth history skip, each on the base #361 and #362 leave.
Registered: centre +3, band -8 ... +13.

## 7. The games (12-25, queue #364 leg G): harmful

`LMR_GAP_W=1024,LMR_GAP_FORM=1` on gen 7.15's base, 4,000 games at 10+0.1, no forfeits or stalls: **-8.6 Elo (95% -16.6 … -0.6, z -2.11)**,
+1055 -1154 =1791, just outside the band. Depth 13.9 against 14.0, nodes a move -3.9%, nodes a second -3.9%.

- **The signal is real and the form is wrong.** The distance ranks wrong reductions well (AUC 0.907), and moving effort by it still lost. The upper
  bound is close to zero, so "no gain" is certain and "harmful" only just.
- **It bought no depth.** At equal time the arm searched fewer nodes at a slower rate and reached 0.1 ply less. §6 had said that little is saved.
- **Which half costs is not known.** The arm did two things at once: up to a ply more far below alpha, up to half a ply less at or above it.
  The second half alone (`LMR_GAP_MAX=0`) is a node adder and has not been played. **Trigger:** after tuning block 3, if the reduction's own
  constants move toward reducing less; then it plays by itself, not with the first half.
- **Beside #364's other leg** (the history skip, -15.5): two different ways to spend less on late quiets both lost on gen 7.15. That fits a
  search that already skips about as much there as it can afford, but two results do not prove it. Block 3 tunes the constants that would show it.
