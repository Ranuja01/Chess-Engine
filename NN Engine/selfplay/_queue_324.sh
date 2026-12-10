#!/bin/bash
# 2026-12-10 ~11:55 (written after #323; nothing here was read from a ply-gate run on gen 7.11),
# queue #324: S4 OPTION 3 — THE NULL-MOVE PLY GATES RELAXED, alone and with the eval gate. A screen, no games.
# Why: the null move starts at ply 3 for the opponent and ply 4 for the root side (NULLMOVE_CURDEPTH_MINI 3 / _MAXI 4, v1 era,
# tuned with the pre-search and razor present). S4-NODE-EVAL-AUDIT §6 reads the gates as standing in for an eval gate, and
# option 3 calls for the 2×2 {eval gate} × {ply gates relaxed}. The gate alone (N1, #319) barely fires on gen 7.11 (−0.03%
# nodes), so only the relaxed arms are new. Existing knobs reach both plies:
#   ply 2 (root side): NULLMOVE_CURDEPTH_MAXI=2 (search v2's gate; MAXI=3 is byte-identical by ply parity).
#   ply 1 (opponent): PLY1_NODE_PRUNE=1 — the null move in minimizer's own ply-1 branch, null-window (non-PV) calls only; ply 1
#     never reaches v2's null code, so NULLMOVE_CURDEPTH_MINI=1 should be byte-identical (checked below as m1).
# Arms, one binary (production g711pgo), Knobs only:
#   ctl   —                                  p2    NULLMOVE_CURDEPTH_MAXI=2
#   p12   + PLY1_NODE_PRUNE=1                p12g  + ENABLE_NULL_EVAL_GATE=1
# Steps: fingerprints (m1 and p1 = PLY1_NODE_PRUNE=1 alone as information), pinned bench x7 on core 5 (four arms rotating),
#   the equal-work ladder (node-limited, diagnostics/uci_ladder.py) for all four.
# REGISTERED (before any run): m1 == default (else my reading of ply 1 is wrong: report, no abort). Counted nodes vs default:
#   p2 −4 … +3%, p12 −6 … +2%, p12g within ±1.5% of p12. Pinned time ratio follows the node ratio within ±2 pp. Ladder,
#   arm − ctl per budget: WAC −5 … +3, STS within ±30. ctl's ladder equals #319's q319_ctl (same binary, node-limited).
#   Games (decided after the screen, not here): an arm earns a 2,000 g A leg if its time ratio ≤ 0.97 and its WAC sum over the
#   three budgets ≥ −6; otherwise it is recorded and parked with option 1's trigger (improving as the null gate's slope).
# Waits for a quiet box (nothing running, no gaming.pause). Stop: touch /mnt/e/chess_data/q324.stop. No timed games here.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
W=/mnt/e/chess_data/q324
B="$ND/build_uci/chess_engine_uci_g711pgo"
PROD="$ND/build_uci/chess_engine_uci"
LOG=/mnt/e/chess_data/q324.log
STOP=/mnt/e/chess_data/q324.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
DEF="solved 252/300 nodes 23695629"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
show() { sed "s/^/[q324]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q324] $(date) stop file before $1 — QUEUE 324 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_32[0-3]" >/dev/null; }
declare -A KN=([ctl]="" [p2]="NULLMOVE_CURDEPTH_MAXI=2" [p12]="NULLMOVE_CURDEPTH_MAXI=2,PLY1_NODE_PRUNE=1"
	[p12g]="NULLMOVE_CURDEPTH_MAXI=2,PLY1_NODE_PRUNE=1,ENABLE_NULL_EVAL_GATE=1" [m1]="NULLMOVE_CURDEPTH_MINI=1" [p1]="PLY1_NODE_PRUNE=1")
ARMS=(ctl p2 p12 p12g)

echo "[q324] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for a quiet box"
until [ ! -e "$GPAUSE" ] && ! busy; do stopped "the start"; sleep 60; done
cmp -s "$B" "$PROD" || { echo "[q324] ☠️ production is not g711pgo — QUEUE 324 ABORTED"; exit 1; }

# ── fingerprints ─────────────────────────────────────────────────────────────────────────────────────────────────────────
a=$(fp "$B" "")
[ "$a" = "$DEF" ] || { echo "[q324] ☠️ default [$a] is not $DEF — QUEUE 324 ABORTED"; exit 1; }
na=$(echo "$a" | grep -oE '[0-9]+$')
echo "[q324] $(date '+%H:%M') fingerprints (default [$a]):"
for x in m1 p1 p2 p12 p12g; do
	f=$(fp "$B" "${KN[$x]}"); n=$(echo "$f" | grep -oE '[0-9]+$')
	echo "[q324]   $x [$f] $(awk -v a=$na -v c=${n:-0} 'BEGIN { printf "%+.2f%% nodes", 100 * (c / a - 1) }')$([ "$f" = "$a" ] && echo ' · byte-identical')"
done
for x in p2 p12 p12g; do
	[ "$(fp "$B" "${KN[$x]}")" != "$a" ] || { echo "[q324] ☠️ $x is byte-identical to the default (a dead knob) — QUEUE 324 ABORTED"; exit 1; }
done

# ── pinned bench ─────────────────────────────────────────────────────────────────────────────────────────────────────────
bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q324]   r$1 $2 $out"
}
bt() { grep -E "^\[q324\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
echo "[q324] $(date '+%H:%M') == pinned bench x7 on core 5, four arms rotating"
for i in $(seq 1 7); do
	stopped "bench round $i"
	busy && echo "[q324] ☠️ another job started — round $i is disturbed"
	for j in 0 1 2 3; do bench_one $i "${ARMS[$(( (i + j) % 4 ))]}"; done
done
for x in "${ARMS[@]}"; do echo "[q324] median $x: $(bt $x | awk '{print $2}' | med) ms over $(bt $x | wc -l) runs"; done
for x in p2 p12 p12g; do echo "[q324] $x / ctl $(ratio $x ctl) (faster in $(faster $x ctl) of 7)"; done

# ── the equal-work ladder ────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the ladder"
echo "[q324] $(date '+%H:%M') equal-work ladder (node-limited; registered arm − ctl per budget: WAC −5 … +3, STS within ±30)"
for x in "${ARMS[@]}"; do
	stopped "the $x ladder"
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label "q324_$x" --knobs "${KN[$x]}" --nodes 25000,100000,249014 2>&1 \
		| grep -E 'score:|FAILED|Error' | show
done
lad() { grep -E "q324_$1 nodes=$2 $3 score" "$LOG" | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
echo "[q324] ladder, arm − ctl at 25k / 100k / 249k:"
for x in p2 p12 p12g; do
	w=""; s=""; ws=0
	for n in 25000 100000 249014; do
		d=$(( $(lad $x $n WAC) - $(lad ctl $n WAC) )); w="$w $(printf '%+d' $d)"; ws=$((ws + d))
		s="$s $(printf '%+d' $(( $(lad $x $n STS300) - $(lad ctl $n STS300) )))"
	done
	echo "[q324]   $x: WAC$w (sum $(printf '%+d' $ws)) · STS$s"
done
echo "[q324] $(date) QUEUE 324 DONE"
