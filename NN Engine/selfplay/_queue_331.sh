#!/bin/bash
# 2026-12-10 ~13:35, queue #331: S4 OPTION 1 UNDER OPTION 2's FIRST CONSUMER — SV2_NODE_EVAL_ALL (the node-entry eval at every
# node out of check) with and without RFP_IMPROVING_PCT=100. A screen, no games, in one pause of the block 2 tune.
# Why: i100 (#329 / #330) is 2.5% faster (9 / 9) with the ladder WAC +6, STS +77 at equal work, but improving could class only
# 34% of reverse futility's cuts (#327: 65% unknown — no eval two plies back at PV nodes and at remaining depth 7+). An eval at
# every node lets improving speak for most of them (S4-NODE-EVAL-AUDIT 12-10).
# Arms, one plain build chess_engine_uci_rfpe: ctl —; e1 SV2_NODE_EVAL_ALL=1; i100 RFP_IMPROVING_PCT=100; i100e1 both.
# Gates: default == 252 / 23,695,629; i100 == #329's 249 / 23,122,706 (so #329's ctl and i100 ladders stand for this binary:
# the ladder is node-limited and repeats exactly, #329's ctl equalled #324's); e1 and i100e1 differ from their bases.
# Pinned bench x7 on core 5 (four arms rotating, load logged per round), then the ladder for e1 and i100e1.
# REGISTERED (before any run): e1 counted nodes +0.3 … +3% (the extra evals count), time +0 … +3%, ladder WAC −3 … +3 and STS
#   ±30 per budget (no consumer: only cache side effects). i100e1 nodes vs ctl −3 … −9%, time 0.94 … 0.99, ladder WAC −6 … +4,
#   STS ±50 per budget. Games bar unchanged: time ≤ 0.97, WAC sum ≥ −6, STS sum ≥ −60.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
B="$ND/build_uci/chess_engine_uci_rfpe"
W=/mnt/e/chess_data/q331
LOG=/mnt/e/chess_data/q331.log
PLOG=/mnt/e/chess_data/q329.log
DEF="solved 252/300 nodes 23695629"
I100="solved 249/300 nodes 23122706"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q331] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
declare -A KN=([ctl]="" [e1]="SV2_NODE_EVAL_ALL=1" [i100]="RFP_IMPROVING_PCT=100" [i100e1]="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1")
ARMS=(ctl e1 i100 i100e1)

say "start"
if [ -e "$PAUSE" ] || [ -e /mnt/e/chess_data/gaming.pause ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or a pause file already exists: running as is, touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q331 node eval all screen $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 331 ABORTED"; exit 1; }
	say "tune held"
fi
OUT=chess_engine_uci_rfpe bash selfplay/build_uci.sh > "$W/build.out" 2>&1
[ -x "$B" ] && [ "$B" -nt search_v2.cpp ] && [ "$B" -nt search_engine.h ] || { say "☠️ the build did not produce a fresh binary — QUEUE 331 ABORTED"; tail -5 "$W/build.out"; exit 1; }
a=$(fp ""); i=$(fp "${KN[i100]}"); na=$(echo "$a" | grep -oE '[0-9]+$')
say "default [$a] (want $DEF) · i100 [$i] (want $I100)"
[ "$a" = "$DEF" ] && [ "$i" = "$I100" ] || { say "☠️ a gate failed — QUEUE 331 ABORTED"; exit 1; }
for x in e1 i100e1; do
	f=$(fp "${KN[$x]}"); n=$(echo "$f" | grep -oE '[0-9]+$')
	say "  $x [$f] $(awk -v a=$na -v c=${n:-0} 'BEGIN { printf "%+.2f%% nodes vs default", 100 * (c / a - 1) }')"
	[ -n "$f" ] && [ "$f" != "$a" ] && [ "$f" != "$i" ] || { say "☠️ $x equals a base (a dead knob) — QUEUE 331 ABORTED"; exit 1; }
done

bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q331]   r$1 $2 $out"
}
bt() { grep -E "^\[q331\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
say "pinned bench x7 on core 5, four arms rotating"
for r in $(seq 1 7); do
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for j in 0 1 2 3; do bench_one $r "${ARMS[$(( (r + j) % 4 ))]}"; done
done
for x in "${ARMS[@]}"; do say "median $x: $(bt $x | awk '{print $2}' | med) ms over $(bt $x | wc -l) runs"; done
for x in e1 i100 i100e1; do say "$x / ctl $(ratio $x ctl) (faster in $(faster $x ctl) of 7)"; done
say "i100e1 / i100 $(ratio i100e1 i100) (faster in $(faster i100e1 i100) of 7)"

say "equal-work ladder for e1 and i100e1 (ctl and i100 from #329)"
for x in e1 i100e1; do
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label "q331_$x" --knobs "${KN[$x]}" --nodes 25000,100000,249014 2>&1 \
		| grep -E 'score:|FAILED|Error' | sed "s/^/[q331]   /"
done
lad() { grep -hE "q3(29|31)_$1 nodes=$2 $3 score" "$LOG" "$PLOG" | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
say "ladder, arm − ctl at 25k / 100k / 249k:"
for x in e1 i100 i100e1; do
	w=""; s=""; ws=0; ss=0
	for n in 25000 100000 249014; do
		d=$(( $(lad $x $n WAC) - $(lad ctl $n WAC) )); w="$w $(printf '%+d' $d)"; ws=$((ws + d))
		e=$(( $(lad $x $n STS300) - $(lad ctl $n STS300) )); s="$s $(printf '%+d' $e)"; ss=$((ss + e))
	done
	say "  $x: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss))"
done
say "games bar: time ≤ 0.97, WAC sum ≥ −6, STS sum ≥ −60"
say "$(date) QUEUE 331 DONE"
