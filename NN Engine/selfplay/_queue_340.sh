#!/bin/bash
# 2026-12-11, queue #340: S4 OPTION 4's SCREEN — correction history at reverse futility alone (CORR2_QS=0), with the fixed
# learning. Why: #339 (the probe's equal-cuts measure, two fresh sets of 30 games): at the same number of cuts as the raw
# eval, the correction (full weights, CORR2_LEARN=7, CORR2_CUT_PCT=40) makes 33% / 32% fewer wrong reverse-futility cuts near
# the bar (669 -> 445, 689 -> 470) and 20% / 19% MORE wrong stand-pat cuts (5,341 -> 6,394, 5,195 -> 6,172). #339's rule: one
# decision passes on both sets at >= 5%, so the correction is screened at that decision alone.
# Arms, one plain build chess_engine_uci_corrl:
#   ctl = no knobs; ie = RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1 (S4's finalist, +8.3 neutral);
#   co = CORR2=1,CORR2_QS=0,CORR2_WP=350,CORR2_WN=400,CORR2_LEARN=7,CORR2_CUT_PCT=40;  coie = co + ie.
# Gates: default == 252 / 23,695,629; ie == 251 / 22,371,149; CORR2 at quarter weights == 251 / 24,153,669 (rfpl's read in
#   #337: the new knobs are inert at their defaults); co and coie differ from their bases.
# Pinned bench x7 on core 5 (four arms rotating, load logged), then the equal-work WAC / STS ladder for co and coie.
# REGISTERED (before any run): co nodes -2 ... -10%, time / ctl 0.92 ... 1.01; coie nodes -8 ... -17%, time 0.86 ... 0.97;
#   WAC - ctl -4 ... +7 per budget (the bench and the ladder clear the tables at every position, so they show less of the
#   correction than play does). STS is printed, not judged (INSTRUMENT-MAP §C: +-150 arm against arm).
# GAMES BAR: an arm plays if time / ctl <= 1.00 (co is an accuracy item; coie must also not be slower than ie + 2%) and its
#   WAC sum >= -6. Both pass: coie plays first (the bundle, as the way back agreed), co only if the bundle needs splitting.
# The block 2 tune (#326, b2_r1) is paused for the run (lifted on any exit). HOLD: gaming.pause (checked every round).
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
B="$ND/build_uci/chess_engine_uci_corrl"
W=/mnt/e/chess_data/q340
LOG=/mnt/e/chess_data/q340.log
GPAUSE=/mnt/e/chess_data/gaming.pause
DEF="solved 252/300 nodes 23695629"
IEFP="solved 251/300 nodes 22371149"
QFP="solved 251/300 nodes 24153669"
IE="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1"
CO="CORR2=1,CORR2_QS=0,CORR2_WP=350,CORR2_WN=400,CORR2_LEARN=7,CORR2_CUT_PCT=40"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q340] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*|failed to cut [0-9]+' | tr '\n' ' ' | sed 's/ $//'; }
declare -A KN=([ctl]="" [ie]="$IE" [co]="$CO" [coie]="$IE,$CO")
ARMS=(ctl ie co coie)
quiet_wait() { local held=0; while [ -e "$GPAUSE" ]; do [ $held = 0 ] && say "held (gaming.pause)"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }

say "start"
quiet_wait
if [ -e "$PAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or its pause file already exists: touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q340 correction history screen $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 340 ABORTED"; exit 1; }
	say "tune held"
	sleep 20
fi
OUT=chess_engine_uci_corrl bash selfplay/build_uci.sh > "$W/build.out" 2>&1
[ -x "$B" ] && [ "$B" -nt search_v2.cpp ] && [ "$B" -nt search_engine.cpp ] && [ "$B" -nt search_engine.h ] || { say "☠️ the build did not produce a fresh binary — QUEUE 340 ABORTED"; tail -5 "$W/build.out"; exit 1; }
fp "" > "$W/g_def" & fp "$IE" > "$W/g_ie" & fp "CORR2=1,CORR2_WP=88,CORR2_WN=100" > "$W/g_q" & wait
fp "$CO" > "$W/g_co" & fp "$IE,$CO" > "$W/g_coie" & wait
d=$(cat "$W/g_def"); e=$(cat "$W/g_ie"); q=$(cat "$W/g_q"); c=$(cat "$W/g_co"); x=$(cat "$W/g_coie")
pct() { awk -v a="$(echo "$1" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" -v b="$(echo "$2" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" 'BEGIN { printf "%+.2f%%", 100 * (b / a - 1) }'; }
say "default [$d] (want $DEF) · ie [$e] (want $IEFP) · quarter CORR2 [$q] (want $QFP) · co [$c] ($(pct "$d" "$c") nodes vs ctl) · coie [$x] ($(pct "$d" "$x") vs ctl, $(pct "$e" "$x") vs ie)"
[ "$d" = "$DEF" ] && [ "$e" = "$IEFP" ] && [[ "$q" == "$QFP"* ]] && [[ "$c" == *"failed to cut 0" ]] && [[ "$x" == *"failed to cut 0" ]] && [ "${c%% failed*}" != "$d" ] && [ "${x%% failed*}" != "$e" ] \
	|| { say "☠️ a gate failed — QUEUE 340 ABORTED"; exit 1; }

bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q340]   r$1 $2 $out"
}
bt() { grep -E "^\[q340\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
say "pinned bench x7 on core 5, four arms rotating"
for r in $(seq 1 7); do
	quiet_wait
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for j in 0 1 2 3; do bench_one $r "${ARMS[$(( (r + j) % 4 ))]}"; done
done
for y in "${ARMS[@]}"; do say "median $y: $(bt $y | awk '{print $2}' | med) ms over $(bt $y | wc -l) runs"; done
for y in ie co coie; do say "$y / ctl $(ratio $y ctl) (faster in $(faster $y ctl) of 7)"; done
say "coie / ie $(ratio coie ie) (faster in $(faster coie ie) of 7)"

quiet_wait
say "equal-work ladder for co and coie (ctl from #329, ie = #331's i100e1)"
for y in co coie; do
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label "q340_$y" --knobs "${KN[$y]}" --nodes 25000,100000,249014 > "$W/lad_$y.out" 2>&1 &
done
wait
for y in co coie; do grep -E 'score:|FAILED|Error' "$W/lad_$y.out" | sed "s/^/[q340]   /"; done
lad() { grep -hE "$1 nodes=$2 $3 score" "$LOG" /mnt/e/chess_data/q329.log /mnt/e/chess_data/q331.log | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
say "ladder, arm − ctl at 25k / 100k / 249k:"
for y in q331_i100e1 q340_co q340_coie; do
	w=""; s=""; ws=0; ss=0
	for n in 25000 100000 249014; do
		dd=$(( $(lad $y $n WAC) - $(lad q329_ctl $n WAC) )); w="$w $(printf '%+d' $dd)"; ws=$((ws + dd))
		ee=$(( $(lad $y $n STS300) - $(lad q329_ctl $n STS300) )); s="$s $(printf '%+d' $ee)"; ss=$((ss + ee))
	done
	say "  $y: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss))"
done
say "games bar: time / ctl ≤ 1.00 (coie ≤ ie × 1.02), WAC sum ≥ −6"
say "$(date) QUEUE 340 DONE"
