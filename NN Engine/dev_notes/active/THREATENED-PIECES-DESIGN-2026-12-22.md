# Threatened pieces: cut less where a piece is attacked by a cheaper one, more where none is (2026-12-22)

Status: **counted 12-22 and STOPPED by its own rule (§4): a threatened piece does not mark the wrong cuts. No games.** The code stays on
branch `threat-pair` (from `capt-losing`), off by default, gates passed (250 / 20,978,963; singular off 254 / 20,379,868). Step 3d of
`RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md` (§7, second row).

## 1. The idea and the record

Reverse futility returns at once when the static eval is far enough above beta. The static eval is least to be trusted when a piece of
the side to move is attacked by a cheaper one, since it still counts that piece in full.

- **The spending half alone lost.** `RFP_THREAT_GATE` (no cut at all at such a node) read +163 / +115 on fixed-depth STS1500, but −5.8
  (queen only) and −30.0 (any piece) in self-play, 1,500-1,700 games each: it cost 10% and 25% more nodes on WAC.
- The saving half was never played. Reaching to 8 plies at every node read +19.5 ± 35.8 in July, on the old search, unresolved.
- Since gen 7.12 an improving node cuts one margin step sooner, and since gen 7.11 the step is 570.
- What we know of today's cuts (#327, #328, by improving, gen 7.11): 0.3% wrong overall; near misses hold 97% at improving nodes, and
  98.9-100% at 3-6 plies left in every class.

## 2. As written (search v2, all 0 = byte-identical)

| knob | first value | meaning |
|---|---|---|
| `RFP_THREAT_ADD_PCT` | 100 | threatened: the margin grows by this share of one step |
| `RFP_SAFE_SUB_PCT` | 50 | nothing threatened: the margin shrinks by this share of one step, never below 0 |
| `RFP_SAFE_MAX_DEPTH` | 8 | nothing threatened: the cut reaches this many plies left (6 today) |
| `RFP_THREAT_PIECES` | 2 | 1 = the queen attacked by a pawn, minor or rook; 2 = also a rook attacked by a pawn or minor, a minor by a pawn |

The test reuses `threatened_by_cheaper`. A lazy estimate at a threatened node has to clear the larger margin, so lazy eval stays correct.

## 3. The count

`E:\chess_data\threat_check\count.sh`, fixed depth, between #360 and #361. The verification build searches one cut in 16 again with the
cut skipped, and one near miss in 16 in full; `SV2_RV_CLASS=threat` splits its counts into nothing threatened / a rook or minor / the
queen. A second pass runs with the cut reaching 8 plies, to read the deeper cuts. The same build also splits late-move pruning's band
and the reduced moves by threat, which shows whether the signal is worth anything there.

**Registered before it runs:**

| | expected | range |
|---|---|---|
| cuts made at threatened nodes, share of all cuts | 12% | 5 … 25% |
| wrong cuts, threatened over safe (rates) | 3× | 1.5 … 6× |
| near misses that hold: safe / threatened | 97% / 92% | 95 … 99% / 86 … 96% |
| cuts at 7-8 plies left, safe nodes, wrong | 0.3% | 0 … 1% |
| nodes: add 100 / sub 50 / reach 8 | +4% / −4% / −2% | +1 … +9% / −1 … −8% / 0 … −5% |

**Rules:**
- Threatened cuts wrong less than 1.5 times as often as safe ones on both STS300 and game100: the signal does not separate, the pair stops.
- The narrower margin plays only if safe near misses in the nearest third hold at least 97% (the bar improving passed).
- The deeper reach plays only if safe cuts at 7+ plies are wrong at most 1% of the time.
- The package that remains then plays as one, 4,000 games at 10+0.1, after #361.

## 4. What the count said (12-22 07:16)

"Threatened" = queen, rook or minor attacked by a cheaper piece (`RFP_THREAT_PIECES 2`). Cuts reach 6 plies, as shipped.

| | WAC300 | STS300 | game100 | registered |
|---|---|---|---|---|
| share of the cuts made at threatened nodes | 20.7% | 18.2% | 15.6% | 5 … 25% ✓ |
| wrong cuts, nothing threatened | 0.46% | 0.63% | 0.81% | |
| wrong cuts, threatened | 0.56% | 0.62% | 0.56% | |
| **ratio** | 1.22 | **0.98** | **0.69** | 1.5 … 6 ✗ |
| the same, queen only | 1.63 | 1.55 | 0.92 | |
| near misses that hold, safe / threatened | 95.3 / 94.0% | 96.0 / 94.3% | 94.9 / 94.4% | 95 … 99 ✓ (game100 just under) / 86 … 96 ✓ |
| … in the nearest third of the margin, safe | 97.4% | 98.0% | 97.9% | bar 97% ✓ |

| nodes / solves against off | WAC300 | STS300 | game100 |
|---|---|---|---|
| `RFP_THREAT_ADD_PCT=100` | +4.3% / +4 | +3.9% / +2 | +1.8% / −1 |
| `RFP_SAFE_SUB_PCT=33` | −3.8% / +2 | −0.5% / +4 | −4.9% / +5 |
| `RFP_SAFE_SUB_PCT=50` | −4.9% / +5 | −4.2% / +8 | −4.4% / +12 |
| `RFP_SAFE_MAX_DEPTH=8` | −0.1% / −1 | +0.1% / −3 | −2.4% / +0 |
| all three (100, 50, 8) | −0.9% / +2 | −2.7% / +11 | −3.0% / +9 |

**By the rules:**
- **The pair stops.** The ratio is under 1.5 on both STS300 and game100. Queen only reaches 1.55 on STS300, but 0.92 on the positions
  from our own games.
- **The deeper reach is dropped.** 3 of 140 checked safe cuts at 7-8 plies were wrong (2.1%, all on WAC; bar 1%). That is too few to
  settle the rate, but the reach saves about nothing, so there is nothing to win.
- **The narrower margin passes its own bar, but not because of threats:** the signal it was to be keyed on does no work. What is
  left is a plain question of the margin's size (about half a step less at every depth, measured at the safe nodes, five in six of the cuts). **That is a constant, so it goes to block 3
  of `SEARCH-TUNING-PLAN`** as a flat offset beside `RFP_MARGIN`. A 4-5% node saving alone is below what games resolve.

**One qualification.** Among cuts that clear beta by less than 250, threatened ones are wrong more often on all three sets (4.4 / 2.7%,
3.7 / 2.3%, 2.9 / 2.5%). There is some signal close to the line; on game100 it is within noise (25 wrong of 866). Threatened cuts clear
beta by more on average, which hides it in the total. The registered test was the total, and it stands. `RFP_THREAT_GATE`'s
two losses in games point the same way.

**Late-move pruning and reductions:** no use for the signal there either. Moves in the pruning band raise alpha slightly *less* often
with a piece threatened (0.64 / 0.71%, 0.98 / 1.17%, 1.23 / 1.67%), and reduced moves about equally often.

**Trigger to reopen:** an eval change that alters how threats are priced, or a margin tuned so tight that most cuts sit near the line.
