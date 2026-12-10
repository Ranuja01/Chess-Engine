#!/bin/bash
# 2026-12-10 ~13:15, queue #330: #329's pinned bench AGAIN, ctl vs i100 (RFP_IMPROVING_PCT=100) on chess_engine_uci_rfpi, inside
# one pause of the block 2 tune. #329's timing rounds were disturbed (r5 i100 55,968 ms against ~20,000; r1 ctl 25,131; r6 both
# high) by load outside the queue, so its 0.965 is not a reading. Node counts and the ladder are deterministic and stand.
# 9 rounds, two arms alternating order; the 1-minute load average is logged before each round, and a round whose load
# exceeds 1.5 (the tune is held, so the box should be near 1.0 with the bench itself) is reported as disturbed.
# REGISTERED (from #329's node count, before this run): i100 / ctl 0.95 … 0.995 (nodes −2.42%; a node saver's time follows its
#   nodes within ±2 pp). The games bar stays time ≤ 0.97.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
B="$ND/build_uci/chess_engine_uci_rfpi"
LOG=/mnt/e/chess_data/q330.log
say() { echo "[q330] $(date '+%m-%d %H:%M:%S') $*"; }
declare -A KN=([ctl]="" [i100]="RFP_IMPROVING_PCT=100")
ARMS=(ctl i100)

say "start"
if [ -e "$PAUSE" ] || [ -e /mnt/e/chess_data/gaming.pause ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or a pause file already exists: running as is, touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q330 rfp improving re-bench $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 330 ABORTED"; exit 1; }
	say "tune held; waiting 60 s for the load to settle"
	sleep 60
fi
bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q330]   r$1 $2 $out"
}
bt() { grep -E "^\[q330\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
for i in $(seq 1 9); do
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $i load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for j in 0 1; do bench_one $i "${ARMS[$(( (i + j) % 2 ))]}"; done
done
for x in "${ARMS[@]}"; do say "median $x: $(bt $x | awk '{print $2}' | med) ms over $(bt $x | wc -l) runs"; done
say "i100 / ctl $(ratio i100 ctl) (faster in $(faster i100 ctl) of 9; registered 0.95 … 0.995; games bar ≤ 0.97)"
say "$(date) QUEUE 330 DONE"
