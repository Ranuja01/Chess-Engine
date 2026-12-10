#!/bin/bash
# 2026-12-10 ~12:05 (written after #324; nothing here was read from a pre-search arm on gen 7.11),
# queue #325: TWO WAITING ROOT CANDIDATES ON GEN 7.11 — a screen, no games. ROOT_SEARCH_MODEL §5 has held both since 11-14,
# measured on the older interior (depth-10 Cython screen), with triggers that later interior changes have fired:
#   a3  ENABLE_PRESEARCH_SUBSET=1 — the pre-search searches only the previous iteration's prefix; 11-14: 250 / 2040 / −2.9%
#       quiet nodes (WAC −3.5% nodes), "candidate (fewer nodes, equal accuracy) — the next free games slot".
#   a5  ROOT_PRESEARCH_REDUCTION=2 — the pre-search one ply shallower; 11-14: 243 / 1962 / −22.6% (WAC −13%), "open: fewer
#       nodes, less accuracy — an equal-time read".
# One binary (production g711pgo), Knobs only: fingerprints, pinned bench x7 on core 5 (three arms rotating), the equal-work
# ladder (node-limited, diagnostics/uci_ladder.py) for a3 and a5 (ctl = #324's ladder, same binary: the ladder is
# deterministic — #324's ctl equalled #319's exactly).
# REGISTERED (before any run): counted nodes vs default a3 −1 … −5%, a5 −12 … −28%; pinned time follows nodes within ±3 pp.
#   Ladder, arm − ctl per budget: a3 WAC −3 … +3, STS ±30; a5 WAC −8 … +4, STS ±40.
#   Games (decided after the screen): an arm earns a 2,000 g A leg if time ≤ 0.97, WAC sum ≥ −6 and STS sum ≥ −60.
# Waits for a quiet box (nothing running, no gaming.pause). Stop: touch /mnt/e/chess_data/q325.stop. No timed games here.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
W=/mnt/e/chess_data/q325
B="$ND/build_uci/chess_engine_uci_g711pgo"
PROD="$ND/build_uci/chess_engine_uci"
LOG=/mnt/e/chess_data/q325.log
CTLLOG=/mnt/e/chess_data/q324.log
STOP=/mnt/e/chess_data/q325.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
DEF="solved 252/300 nodes 23695629"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
show() { sed "s/^/[q325]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q325] $(date) stop file before $1 — QUEUE 325 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_32[0-4]" >/dev/null; }
declare -A KN=([ctl]="" [a3]="ENABLE_PRESEARCH_SUBSET=1" [a5]="ROOT_PRESEARCH_REDUCTION=2")
ARMS=(ctl a3 a5)

echo "[q325] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for a quiet box"
until [ ! -e "$GPAUSE" ] && ! busy; do stopped "the start"; sleep 60; done
cmp -s "$B" "$PROD" || { echo "[q325] ☠️ production is not g711pgo — QUEUE 325 ABORTED"; exit 1; }

a=$(fp "$B" "")
[ "$a" = "$DEF" ] || { echo "[q325] ☠️ default [$a] is not $DEF — QUEUE 325 ABORTED"; exit 1; }
na=$(echo "$a" | grep -oE '[0-9]+$')
echo "[q325] $(date '+%H:%M') fingerprints (default [$a]):"
for x in a3 a5; do
	f=$(fp "$B" "${KN[$x]}"); n=$(echo "$f" | grep -oE '[0-9]+$')
	echo "[q325]   $x [$f] $(awk -v a=$na -v c=${n:-0} 'BEGIN { printf "%+.2f%% nodes", 100 * (c / a - 1) }')"
	[ -n "$f" ] && [ "$f" != "$a" ] || { echo "[q325] ☠️ $x is byte-identical to the default (a dead knob) — QUEUE 325 ABORTED"; exit 1; }
done

bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q325]   r$1 $2 $out"
}
bt() { grep -E "^\[q325\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
echo "[q325] $(date '+%H:%M') == pinned bench x7 on core 5, three arms rotating"
for i in $(seq 1 7); do
	stopped "bench round $i"
	busy && echo "[q325] ☠️ another job started — round $i is disturbed"
	for j in 0 1 2; do bench_one $i "${ARMS[$(( (i + j) % 3 ))]}"; done
done
for x in "${ARMS[@]}"; do echo "[q325] median $x: $(bt $x | awk '{print $2}' | med) ms over $(bt $x | wc -l) runs"; done
for x in a3 a5; do echo "[q325] $x / ctl $(ratio $x ctl) (faster in $(faster $x ctl) of 7)"; done

stopped "the ladder"
echo "[q325] $(date '+%H:%M') equal-work ladder (node-limited; ctl from #324's log)"
for x in a3 a5; do
	stopped "the $x ladder"
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label "q325_$x" --knobs "${KN[$x]}" --nodes 25000,100000,249014 2>&1 \
		| grep -E 'score:|FAILED|Error' | show
done
lad() { grep -hE "q32[45]_$1 nodes=$2 $3 score" "$LOG" "$CTLLOG" | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
echo "[q325] ladder, arm − ctl at 25k / 100k / 249k (registered a3 WAC −3 … +3, STS ±30; a5 WAC −8 … +4, STS ±40):"
for x in a3 a5; do
	w=""; s=""; ws=0; ss=0
	for n in 25000 100000 249014; do
		d=$(( $(lad $x $n WAC) - $(lad ctl $n WAC) )); w="$w $(printf '%+d' $d)"; ws=$((ws + d))
		e=$(( $(lad $x $n STS300) - $(lad ctl $n STS300) )); s="$s $(printf '%+d' $e)"; ss=$((ss + e))
	done
	echo "[q325]   $x: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss))"
done
echo "[q325] games bar: time ≤ 0.97, WAC sum ≥ −6, STS sum ≥ −60"
echo "[q325] $(date) QUEUE 325 DONE"
