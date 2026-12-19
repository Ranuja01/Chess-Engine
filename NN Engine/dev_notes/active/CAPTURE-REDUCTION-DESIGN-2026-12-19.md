# Losing captures: reduce the deep ones, search more of the shallow ones (2026-12-19)

Status: research and design, no code. The careful reduction (part B) is approved by the owner, to run after the singular
package. Part A came out of the research; the owner agreed on 12-19 to check it out as B's partner. Found while drawing the search map (`current/SEARCH-MAP.html`):
from 4 plies left a losing capture gets the same depth as the best move, because `lmr_eligible` in `sv2::score_move` excludes
every capture.

## 1. What we do with a losing capture today

| plies left | what happens | knob |
|---|---|---|
| 1-3 | skipped if the exchange loses more than 1 pawn, unless it gives check | `SEE_PRUNE_CAPTURES`, `SEE_PRUNE_CAPTURE_MARGIN 1000`, `SEE_PRUNE_MAX_DEPTH 3` |
| 4 and up | searched at full depth, however much it loses | none |

- The margin and the depth limit were tuned on 08-18, on the old search, by fixed-time depth and the suites. The limit of 3 was
  a peak there, the margin was flat.
- ⚠️ That note calls the margin "structurally unable to prune a real sacrifice". The reverse is true: a real sacrifice loses
  more than a pawn, so it is exactly what the rule skips, unless it gives check.
- **No trial of reducing captures exists** in `dev_notes` (searched by name and by description, 12-19). The old
  `ENABLE_LMR_CAPCHAIN` is something else: it protects quiet moves after captures.

## 2. What other engines do

Read in source on 12-19: Stockfish 11 and 19 and Reckless and Triumviratus on disk; Ethereal, Berserk and Weiss from their
GitHub master / main branches.

| engine | how a capture is reduced | what it skips by exchange value |
|---|---|---|
| Stockfish 11 (hand-written eval) | only at a cut node, when late, when eval + victim is still below alpha, or when the TT hit rate is low; one ply more when late with under 8 left | loses more than 194 × depth, at any depth |
| Stockfish 19 | same formula as quiets; less for a bigger victim and a good capture history | 177 × depth + a history part, at any depth |
| Reckless | same formula, smaller constant (1687 against 2432, in 1/1024 ply), capture history | 7 × depth² + 36 × depth + a history part |
| Triumviratus | same formula with its own capture history; a separate capture offset (`LmrCaptOfs`) was tried and removed as negative | not read |
| Ethereal | 3 plies less capture history; one less if the move gives check | 20 × depth² + a history part, up to depth 10 |
| Berserk | own table; less if it gives check; **never a capture at a PV node** | linear in depth, no limit |
| Weiss | own, smaller table; starts one move later than for quiets | 73 × depth, while the reduced depth is under 7 |

**What they agree on**
1. All seven reduce captures. We are the exception.
2. None of them singles out losing captures **in the reduction**. The move number and the capture history do that work, since
   losing captures are ordered late. Ours are too: their score is the (negative) exchange value plus history.
3. Every skip limit we read **grows with depth**. Ours is flat and stops at 3.
4. Three (Ethereal, Berserk, Triumviratus) reduce a checking move less.

**How much it is worth, by their own comments:** Ethereal gives its capture reduction about **3 Elo**, against about 249 for
the quiet one and about 42 for its exchange skipping. Stockfish 11 gives its exchange skip of captures and checks about 25.
Those are their engines at the time they measured, not ours. They say where the larger half probably is: **the skip rule, not
the reduction.**

**The growing limit, on two typical sacrifices** (each engine's own piece values, history at zero):

| | ours | Stockfish 11 | Stockfish 19 |
|---|---|---|---|
| rook for a knight | skipped at 1-3 plies left | skipped at 1-2 | skipped at 1-2 |
| knight for a pawn (6.Nxf7 in the Alien Gambit) | skipped at 1-3 | skipped at 1-3 | skipped at 1-3 |
| rook for a pawn | skipped at 1-3 | skipped at 1-5 | skipped at 1-6 |

So with 3 plies left we drop exchange sacrifices that both Stockfish versions still look at, and from 4 plies we spend full
depth on hopeless captures that they skip.

Triumviratus also holds an idea of its own, off by default: a side that is behind gets its checks and losing captures reduced
**less**, since a sacrifice is the counterplay a defender has to find.

## 3. Design

Every knob defaults to 0 and leaves production byte-identical.

**B. The careful reduction (approved).** `CAPT_LOSING_LMR 1`: a capture is searched one ply shallower when all of these hold:
- its own exchange value is negative (`see_move`, already computed for ordering), so wins and even trades keep full depth;
- it gives no check and the node is not in check;
- it isn't the first move, and the window is null (Berserk's rule: no capture is reduced at a PV node);
- at least 4 plies are left;
- its capture history is below a bar: a capture that has been working elsewhere is not reduced.

A reduced capture that beats alpha is searched again at full depth, by the rule quiets already use.

**A. The growing skip limit (owner 12-19: check it out, as B's partner).** `SEE_PRUNE_CAPTURE_SLOPE`: the margin becomes slope × plies left in place of the flat
1000, and the depth limit rises with it. At a slope near 850 (Stockfish 19's ratio to its own pawn) an exchange sacrifice is
searched again at 3 plies left, and a rook for a pawn is skipped up to 4.

**A and B are a pair** by the rule we use for singular: one question ("does this capture win the exchange?") with a half that
spends nodes (small sacrifices near the leaves) and a half that saves them (big losers with depth left). Test the package
first, then leave parts out only if it wins.

## 4. Steps, after the singular package

1. **Count** (fixed depth, a counting build): losing captures searched with 4+ plies left, the nodes below them, and how often
   one beats alpha. If they hold under 2% of the nodes, B can save almost nothing: stop B and keep A.
2. **Check the bet:** re-search a sample of the reduced captures at full depth, and count those that would have beaten alpha.
   The bar is our reduced quiet moves, where 0.1-0.6% beat alpha (#353). Well above that, B stops before any games.
3. **Screen** A, B and A + B: bench nodes, pinned time, the equal-work ladder. The tactical suite matters most here, because
   reducing losing checks cost 8-10 of 300 solved.
4. **Games** for the package: 4,000 at 10+0.1 against production, then the usual path.

**Registered now, before any code:** B alone saves 1 … 4% of nodes; A alone moves nodes by −2 … +2%; solved −5 … +2 for B and
−1 … +4 for A; games for the package centre +4, band −6 … +14.
