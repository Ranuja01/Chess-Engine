#!/bin/bash
# 2026-12-10 ~19:35, queue #334: S4 OPTION 2's SECOND CONSUMER — LMP_NOTIMP_CUT=50 (late-move pruning's threshold halved at a
# node known not to be improving, SF's form) stacked on ie (RFP_IMPROVING_PCT=100 + SV2_NODE_EVAL_ALL=1, #332 A +8.3, NEUTRAL).
# A screen, no games, in one pause of the block 2 tune. Why: #333 — the moves a halved threshold would prune beat alpha 0.46% of
# the time at not-improving nodes (854,532 band moves a bench) against 2.39% at improving ones (S4-NODE-EVAL-AUDIT 12-10).
# Arms, one plain build chess_engine_uci_rfpl: ctl —; ie (the two knobs); iel = ie + LMP_NOTIMP_CUT=50.
# Gates: default == 252 / 23,695,629; ie == #331's 251 / 22,371,149 (so #329's ctl and #331's i100e1 ladders stand for this
# binary); iel differs from ie. Pinned bench x7 on core 5 (three arms rotating, load logged), then the ladder for iel.
# HOLDS: gaming.pause; the pinned bench and the ladder wait outside 20:50-00:15 unless q334.go (the evening block).
# REGISTERED (before any run): iel vs ie nodes −4 … −15%; iel / ctl time 0.85 … 0.95; ladder iel − ctl per budget WAC −8 … +6,
#   STS ±60. Games bar unchanged (vs ctl): time ≤ 0.97, WAC sum ≥ −6, STS sum ≥ −60; also iel must not be slower than ie.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
B="$ND/build_uci/chess_engine_uci_rfpl"
W=/mnt/e/chess_data/q334
LOG=/mnt/e/chess_data/q334.log
GO=/mnt/e/chess_data/q334.go
GPAUSE=/mnt/e/chess_data/gaming.pause
DEF="solved 252/300 nodes 23695629"
IEFP="solved 251/300 nodes 22371149"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q334] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
declare -A KN=([ctl]="" [ie]="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1" [iel]="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1,LMP_NOTIMP_CUT=50")
ARMS=(ctl ie iel)
evening() { local m; m=$(( 10#$(date +%H) * 60 + 10#$(date +%M) )); [ ! -e "$GO" ] && { [ $m -ge 1250 ] || [ $m -lt 15 ]; }; }
quiet_wait() { local held=0; while [ -e "$GPAUSE" ] || evening; do [ $held = 0 ] && say "held (gaming.pause or the evening block)"; held=1; sleep 60; done; [ $held = 1 ] && say "hold lifted"; return 0; }

say "start"
quiet_wait
if [ -e "$PAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or its pause file already exists: touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q334 lmp notimp screen $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 334 ABORTED"; exit 1; }
	say "tune held"
fi
OUT=chess_engine_uci_rfpl bash selfplay/build_uci.sh > "$W/build.out" 2>&1
[ -x "$B" ] && [ "$B" -nt search_v2.cpp ] && [ "$B" -nt search_engine.h ] || { say "☠️ the build did not produce a fresh binary — QUEUE 334 ABORTED"; tail -5 "$W/build.out"; exit 1; }
a=$(fp ""); e=$(fp "${KN[ie]}"); l=$(fp "${KN[iel]}")
na=$(echo "$a" | grep -oE '[0-9]+$'); ne=$(echo "$e" | grep -oE '[0-9]+$'); nl=$(echo "$l" | grep -oE '[0-9]+$')
say "default [$a] (want $DEF) · ie [$e] (want $IEFP) · iel [$l] $(awk -v a=${na:-1} -v e=${ne:-1} -v c=${nl:-0} 'BEGIN { printf "%+.2f%% nodes vs ie, %+.2f%% vs default", 100 * (c / e - 1), 100 * (c / a - 1) }')"
[ "$a" = "$DEF" ] && [ "$e" = "$IEFP" ] && [ -n "$l" ] && [ "$l" != "$e" ] || { say "☠️ a gate failed — QUEUE 334 ABORTED"; exit 1; }

bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q334]   r$1 $2 $out"
}
bt() { grep -E "^\[q334\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
say "pinned bench x7 on core 5, three arms rotating"
for r in $(seq 1 7); do
	quiet_wait
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for j in 0 1 2; do bench_one $r "${ARMS[$(( (r + j) % 3 ))]}"; done
done
for x in "${ARMS[@]}"; do say "median $x: $(bt $x | awk '{print $2}' | med) ms over $(bt $x | wc -l) runs"; done
for x in ie iel; do say "$x / ctl $(ratio $x ctl) (faster in $(faster $x ctl) of 7)"; done
say "iel / ie $(ratio iel ie) (faster in $(faster iel ie) of 7)"

quiet_wait
say "equal-work ladder for iel (ctl from #329, ie = #331's i100e1)"
"$PY" diagnostics/uci_ladder.py --binary "$B" --label "q334_iel" --knobs "${KN[iel]}" --nodes 25000,100000,249014 2>&1 \
	| grep -E 'score:|FAILED|Error' | sed "s/^/[q334]   /"
lad() { grep -hE "$1 nodes=$2 $3 score" "$LOG" /mnt/e/chess_data/q329.log /mnt/e/chess_data/q331.log | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
say "ladder, arm − ctl at 25k / 100k / 249k:"
for x in q331_i100e1 q334_iel; do
	w=""; s=""; ws=0; ss=0
	for n in 25000 100000 249014; do
		d=$(( $(lad $x $n WAC) - $(lad q329_ctl $n WAC) )); w="$w $(printf '%+d' $d)"; ws=$((ws + d))
		e=$(( $(lad $x $n STS300) - $(lad q329_ctl $n STS300) )); s="$s $(printf '%+d' $e)"; ss=$((ss + e))
	done
	say "  $x: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss))"
done
say "games bar (vs ctl): time ≤ 0.97, WAC sum ≥ −6, STS sum ≥ −60; iel not slower than ie"
say "$(date) QUEUE 334 DONE"
