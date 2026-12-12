#!/bin/bash
# 2026-12-11 (written during the owner's gaming hold; launched to wait for it), queue #343: S5's INTERIOR RAZORING SCREEN, the
# one setting #342's rule allowed: rd 2 only, 4,000 mp below alpha, form 1 (RAZOR_VERIFY: the quiescence result is returned
# only when it fails low). #342: wrong 0.89 / 0.98% on two sets, ~3% of nodes saved (counted on the probe's nested searches,
# so indicative). ⚠️ #342's gate bench: RAZOR_MARGIN=3000 at rd 1-3 solved 230 / 300 against 252 — a large WAC loss at depth 10.
# New knob RAZOR_MIN_RD (default 1; inert while RAZOR_MARGIN is 0). Plain build chess_engine_uci_rzm.
# Arms: ctl; coie (#341's arm); rz = RAZOR_MARGIN=4000,RAZOR_MIN_RD=2,RAZOR_MAX_RD=2; coierz = coie + rz.
# Gates: default == 252 / 23,695,629; coie == 253 / 21,484,635; rz and coierz differ from their bases.
# Pinned bench x7 on core 5 (four arms rotating, load logged), then the equal-work ladder for rz and coierz.
# REGISTERED (before any run): rz bench solved 246 ... 253 (the 3,000-mp, rd 1-3 gate read 230); nodes −0.5 ... −4%; time /
#   ctl 0.96 ... 1.01; WAC − ctl −4 ... +4 per budget; coierz against coie the same.
# RULE: rz rides in the next bundle (games only with it) if rz / ctl <= 1.00, coierz / coie <= 1.00 and the WAC sum >= −6;
#   otherwise it is parked with these numbers.
# HOLDS: #341's C leg is held with q341.pause for the whole run (lifted on any exit); the run waits for gaming.pause to clear.
# The tune stays held by #341.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
B="$ND/build_uci/chess_engine_uci_rzm"
W=/mnt/e/chess_data/q343
LOG=/mnt/e/chess_data/q343.log
GPAUSE=/mnt/e/chess_data/gaming.pause
DEF="solved 252/300 nodes 23695629"
IEFP="solved 251/300 nodes 22371149"
QFP="solved 251/300 nodes 24153669"
IE="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1"
CO="CORR2=1,CORR2_QS=0,CORR2_WP=350,CORR2_WN=400,CORR2_LEARN=7,CORR2_CUT_PCT=40"
RZ="RAZOR_MARGIN=4000,RAZOR_MIN_RD=2,RAZOR_MAX_RD=2"
COFP="solved 253/300 nodes 21484635"
P341=/mnt/e/chess_data/q341.pause
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q343] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*|failed to cut [0-9]+' | tr '\n' ' ' | sed 's/ $//'; }
declare -A KN=([ctl]="" [coie]="$IE,$CO" [rz]="$RZ" [coierz]="$IE,$CO,$RZ")
ARMS=(ctl coie rz coierz)
quiet_wait() { local held=0; while [ -e "$GPAUSE" ]; do [ $held = 0 ] && say "held (gaming.pause)"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }

say "start"
echo "q343 razor screen $(date)" > "$P341"
trap 'rm -f "$P341"; say "q341.pause lifted (#341 C resumes)"' EXIT
say "q341.pause set: #341's C leg stays held until this ends"
quiet_wait
for i in $(seq 1 60); do pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || break; sleep 10; done
pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null && { say "☠️ games are running — QUEUE 343 ABORTED"; exit 1; }
sleep 20
OUT=chess_engine_uci_rzm bash selfplay/build_uci.sh > "$W/build.out" 2>&1
[ -x "$B" ] && [ "$B" -nt search_v2.cpp ] && [ "$B" -nt search_engine.cpp ] && [ "$B" -nt search_engine.h ] || { say "☠️ the build did not produce a fresh binary — QUEUE 343 ABORTED"; tail -5 "$W/build.out"; exit 1; }
fp "" > "$W/g_def" & fp "$IE,$CO" > "$W/g_coie" & fp "$RZ" > "$W/g_rz" & fp "$IE,$CO,$RZ" > "$W/g_coierz" & wait
d=$(cat "$W/g_def"); x=$(cat "$W/g_coie"); r=$(cat "$W/g_rz"); y=$(cat "$W/g_coierz")
pct() { awk -v a="$(echo "$1" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" -v b="$(echo "$2" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" 'BEGIN { printf "%+.2f%%", 100 * (b / a - 1) }'; }
say "default [$d] (want $DEF) · coie [$x] (want $COFP...) · rz [$r] ($(pct "$d" "$r") nodes vs ctl) · coierz [$y] ($(pct "$x" "$y") vs coie)"
[ "$d" = "$DEF" ] && [[ "$x" == "$COFP"* ]] && [ -n "$r" ] && [ "$r" != "$d" ] && [ -n "$y" ] && [ "${y%% failed*}" != "${x%% failed*}" ] 	|| { say "☠️ a gate failed — QUEUE 343 ABORTED"; exit 1; }

bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q343]   r$1 $2 $out"
}
bt() { grep -E "^\[q343\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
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
for y in coie rz coierz; do say "$y / ctl $(ratio $y ctl) (faster in $(faster $y ctl) of 7)"; done
say "coierz / coie $(ratio coierz coie) (faster in $(faster coierz coie) of 7)"

quiet_wait
say "equal-work ladder for rz and coierz (ctl from #329, coie from #340)"
for y in rz coierz; do
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label "q343_$y" --knobs "${KN[$y]}" --nodes 25000,100000,249014 > "$W/lad_$y.out" 2>&1 &
done
wait
for y in rz coierz; do grep -E 'score:|FAILED|Error' "$W/lad_$y.out" | sed "s/^/[q343]   /"; done
lad() { grep -hE "$1 nodes=$2 $3 score" "$LOG" /mnt/e/chess_data/q329.log /mnt/e/chess_data/q340.log | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
say "ladder, arm − ctl at 25k / 100k / 249k:"
for y in q340_coie q343_rz q343_coierz; do
	w=""; s=""; ws=0; ss=0
	for n in 25000 100000 249014; do
		dd=$(( $(lad $y $n WAC) - $(lad q329_ctl $n WAC) )); w="$w $(printf '%+d' $dd)"; ws=$((ws + dd))
		ee=$(( $(lad $y $n STS300) - $(lad q329_ctl $n STS300) )); s="$s $(printf '%+d' $ee)"; ss=$((ss + ee))
	done
	say "  $y: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss))"
done
say "rule: rz rides in the next bundle if rz / ctl ≤ 1.00, coierz / coie ≤ 1.00 and its WAC sum ≥ −6 (both against ctl); otherwise parked"
say "$(date) QUEUE 343 DONE"
