# What the late-move reduction reads: three open signals, counted one by one (2026-12-23)

Status: **written, not yet built or counted.** Branch `red-signals`, every switch off by default. Step 3f of
`RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md` (§5; the signals come from §7's open rows).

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
