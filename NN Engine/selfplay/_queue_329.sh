#!/bin/bash
# 2026-12-10 ~13:20, queue #329: S4 OPTION 2's FIRST CONSUMER — RFP_IMPROVING_PCT (an improving node's reverse-futility margin
# loses part of one step). A screen, no games, inside one pause of the block 2 tune (#326, b2_r1; lifted on any exit).
# Why: #328 (12:29) — the nodes one step short of today's bar reach beta 97.3% of the time when improving (97.8% within a third of
# a step; 98.4-99.5% at rd >= 2), 92.6% when not; they would add 14% to the improving cuts (S4-NODE-EVAL-AUDIT 12-10).
# Arms, one plain build chess_engine_uci_rfpi (every arm on it, ctl included): ctl —; i33 RFP_IMPROVING_PCT=33; i100 =100
# (SF's margin × (depth − improving)). Steps: build; gates (default == gen 7.11 252 / 23,695,629; i33 and i100 differ);
# pinned bench x7 on core 5 (three arms rotating); the equal-work ladder (node-limited) for all three on this binary.
# REGISTERED (before any run): counted nodes vs default i33 −1 … −5%, i100 −4 … −12%; pinned time follows nodes within ±2 pp;
#   ladder arm − ctl per budget: i33 WAC −3 … +3, STS ±30; i100 WAC −6 … +3, STS ±40.
#   Games (decided after the screen): an arm earns a 2,000 g A leg if time ≤ 0.97, WAC sum ≥ −6 and STS sum ≥ −60.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
B="$ND/build_uci/chess_engine_uci_rfpi"
W=/mnt/e/chess_data/q329
LOG=/mnt/e/chess_data/q329.log
DEF="solved 252/300 nodes 23695629"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q329] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
declare -A KN=([ctl]="" [i33]="RFP_IMPROVING_PCT=33" [i100]="RFP_IMPROVING_PCT=100")
ARMS=(ctl i33 i100)

say "start"
if [ -e "$PAUSE" ] || [ -e /mnt/e/chess_data/gaming.pause ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or a pause file already exists: running as is, touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q329 rfp improving screen $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 329 ABORTED"; exit 1; }
	say "tune held"
fi
OUT=chess_engine_uci_rfpi bash selfplay/build_uci.sh > "$W/build.out" 2>&1
[ -x "$B" ] && [ "$B" -nt search_v2.cpp ] && [ "$B" -nt search_engine.h ] || { say "☠️ the build did not produce a fresh binary — QUEUE 329 ABORTED"; tail -5 "$W/build.out"; exit 1; }
a=$(fp ""); na=$(echo "$a" | grep -oE '[0-9]+$')
say "default [$a] (want $DEF)"
[ "$a" = "$DEF" ] || { say "☠️ default is not gen 7.11 — QUEUE 329 ABORTED"; exit 1; }
for x in i33 i100; do
	f=$(fp "${KN[$x]}"); n=$(echo "$f" | grep -oE '[0-9]+$')
	say "  $x [$f] $(awk -v a=$na -v c=${n:-0} 'BEGIN { printf "%+.2f%% nodes", 100 * (c / a - 1) }')"
	[ -n "$f" ] && [ "$f" != "$a" ] || { say "☠️ $x is byte-identical to the default (a dead knob) — QUEUE 329 ABORTED"; exit 1; }
done

bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q329]   r$1 $2 $out"
}
bt() { grep -E "^\[q329\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
say "pinned bench x7 on core 5, three arms rotating"
for i in $(seq 1 7); do
	for j in 0 1 2; do bench_one $i "${ARMS[$(( (i + j) % 3 ))]}"; done
done
for x in "${ARMS[@]}"; do say "median $x: $(bt $x | awk '{print $2}' | med) ms over $(bt $x | wc -l) runs"; done
for x in i33 i100; do say "$x / ctl $(ratio $x ctl) (faster in $(faster $x ctl) of 7)"; done

say "equal-work ladder (node-limited; registered i33 WAC −3 … +3, STS ±30; i100 WAC −6 … +3, STS ±40)"
for x in "${ARMS[@]}"; do
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label "q329_$x" --knobs "${KN[$x]}" --nodes 25000,100000,249014 2>&1 \
		| grep -E 'score:|FAILED|Error' | sed "s/^/[q329]   /"
done
lad() { grep -E "q329_$1 nodes=$2 $3 score" "$LOG" | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
say "ladder, arm − ctl at 25k / 100k / 249k:"
for x in i33 i100; do
	w=""; s=""; ws=0; ss=0
	for n in 25000 100000 249014; do
		d=$(( $(lad $x $n WAC) - $(lad ctl $n WAC) )); w="$w $(printf '%+d' $d)"; ws=$((ws + d))
		e=$(( $(lad $x $n STS300) - $(lad ctl $n STS300) )); s="$s $(printf '%+d' $e)"; ss=$((ss + e))
	done
	say "  $x: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss))"
done
say "games bar: time ≤ 0.97, WAC sum ≥ −6, STS sum ≥ −60"
say "$(date) QUEUE 329 DONE"
