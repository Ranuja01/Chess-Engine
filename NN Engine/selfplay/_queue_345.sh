#!/bin/bash
# 2026-12-12 (written during the owner's gaming hold; NOT launched: it runs after #341, and after #344 if the owner ships coie),
# queue #345: S4 OPTION 2's LMR BIT ON THE NODE-ENTRY EVAL. New knob LMR_NOTIMP_RED (default 0, byte-identical): at a node known
# not to be improving, a move the reduction already reduces loses that many more plies (pin defenders exempt, LMR_RED_CAP still
# bounds it). The v1 form (ENABLE_IMPROVING, surrogate eval) read −7 ± 20 and stays registered as it is.
# Builds: plain chess_engine_uci_lmri; probe chess_engine_uci_lmrv (-DSV2_RFP_VERIFY, stride unset = counting only), whose new
# "lmr class" lines split reduced moves at null-window nodes by improving and count how often the final score beat alpha.
# Arms (plain build, explicit knobs, so the read is the same whether or not gen 7.12 has shipped): coie = #341's arm;
# coiel = coie + LMR_NOTIMP_RED=1.
# Gates: default == production's default bench (gen 7.11 252 / 23,695,629 or gen 7.12 253 / 21,484,635); coie == 253 / 21,484,635;
# coiel differs; the probe build with coie's knobs == 253 / 21,484,635.
# REGISTERED (before any run):
#   probe: reduced moves at not-improving nodes raise alpha at <= 0.6 x the improving class's rate (#333's LMP band read 0.19 x);
#   screen: coiel nodes −4 … −12% vs coie; time / coie 0.92 … 0.99; WAC − coie −5 … +3 per budget; bench solved 248 … 254.
# RULE: coiel goes to games (vs coie, 10+0.1 UHO, 2,000 g) if the probe ratio <= 0.6, time / coie <= 0.99 (faster in >= 5 of 7)
#   and the WAC sum against coie >= −6; otherwise parked with these numbers.
# HOLDS: the block 2 tune's current run (b2_rN.pause, lifted on any exit); waits out gaming.pause before the build and before
# each timed round. Aborts if another queue or games are running.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TLOG=/mnt/e/chess_data/q326.log
PROD="$ND/build_uci/chess_engine_uci"
B="$ND/build_uci/chess_engine_uci_lmri"
V="$ND/build_uci/chess_engine_uci_lmrv"
W=/mnt/e/chess_data/q345
LOG=/mnt/e/chess_data/q345.log
GPAUSE=/mnt/e/chess_data/gaming.pause
G711FP="solved 252/300 nodes 23695629"
COFP="solved 253/300 nodes 21484635"
IE="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1"
CO="CORR2=1,CORR2_QS=0,CORR2_WP=350,CORR2_WN=400,CORR2_LEARN=7,CORR2_CUT_PCT=40"
LR="LMR_NOTIMP_RED=1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q345] $(date '+%m-%d %H:%M:%S') $*"; }
fpb() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*|failed to cut [0-9]+' | tr '\n' ' ' | sed 's/ $//'; }
fp() { fpb "$B" "$1"; }
declare -A KN=([coie]="$IE,$CO" [coiel]="$IE,$CO,$LR")
ARMS=(coie coiel)
quiet_wait() { local held=0; while [ -e "$GPAUSE" ]; do [ $held = 0 ] && say "held (gaming.pause)"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
others() { pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[b]uild_uci.sh|[_]queue_34[0-4]" >/dev/null; }

say "start"
others && { say "☠️ another queue or build is running — QUEUE 345 ABORTED (nothing changed)"; exit 1; }
TT=$(grep -oE 'run b2_r[12] \(seed' "$TLOG" | tail -1 | awk '{print $2}')
TPAUSE=/mnt/e/chess_data/$TT.pause
if [ -z "$TT" ] || [ -e "$TPAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to hold ('$TT'), or its pause file already exists: touching no pause file"
else
	echo "q345 LMR screen $(date)" > "$TPAUSE"
	trap 'rm -f "$TPAUSE"; say "tune pause lifted ($TT)"' EXIT
	say "tune held ($TT)"
fi
quiet_wait
for i in $(seq 1 60); do pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || break; sleep 10; done
pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null && { say "☠️ games are running — QUEUE 345 ABORTED"; exit 1; }
sleep 20

# ── builds and gates ──────────────────────────────────────────────────────────────────────────────────────────────────────
OUT=chess_engine_uci_lmri bash selfplay/build_uci.sh > "$W/build.out" 2>&1
OUT=chess_engine_uci_lmrv EXTRA_FLAGS='-DSV2_RFP_VERIFY' bash selfplay/build_uci.sh > "$W/buildv.out" 2>&1
for x in "$B" "$V"; do
	[ -x "$x" ] && [ "$x" -nt search_v2.cpp ] && [ "$x" -nt search_engine.cpp ] && [ "$x" -nt search_engine.h ] && [ "$x" -nt uci_main.cpp ] \
		|| { say "☠️ the build did not produce a fresh $(basename "$x") — QUEUE 345 ABORTED"; tail -5 "$W/build.out" "$W/buildv.out"; exit 1; }
done
fp "" > "$W/g_def" & fpb "$PROD" "" > "$W/g_prod" & fp "${KN[coie]}" > "$W/g_coie" & fp "${KN[coiel]}" > "$W/g_coiel" & wait
d=$(cat "$W/g_def"); p=$(cat "$W/g_prod"); x=$(cat "$W/g_coie"); y=$(cat "$W/g_coiel")
pct() { awk -v a="$(echo "$1" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" -v b="$(echo "$2" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" 'BEGIN { printf "%+.2f%%", 100 * (b / a - 1) }'; }
say "lmri default [$d] == production [$p] (gen 7.11 or 7.12) · coie [$x] (want $COFP) · coiel [$y] ($(pct "$x" "$y") nodes vs coie)"
[ -n "$d" ] && [ "$d" = "$p" ] && { [ "${d%% failed*}" = "$G711FP" ] || [ "${d%% failed*}" = "$COFP" ]; } && [[ "$x" == "$COFP"* ]] && [ -n "$y" ] && [ "${y%% failed*}" != "${x%% failed*}" ] \
	|| { say "☠️ a gate failed — QUEUE 345 ABORTED"; exit 1; }

# ── the probe: reduced moves by improving class (counting only) ──────────────────────────────────────────────────────────
printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[coie]}" | "$V" 2>&1 | grep -E 'bench: solved|lmr class|lmp band' | sed 's/^info string //' > "$W/probe.txt"
pv=$(grep -oE 'solved [0-9]+/300 nodes [0-9]+' "$W/probe.txt" | head -1)
say "probe build, coie's knobs [$pv] (want $COFP):"
sed 's/^/[q345]   /' "$W/probe.txt"
[ "$pv" = "$COFP" ] || say "☠️ the probe build's fingerprint differs (its counts are not of coie's tree)"
rate() { grep -E "^lmr class $1:" "$W/probe.txt" | grep -oE '\([0-9.]+%\)' | head -1 | tr -d '()%'; }
ri=$(rate improving); rn=$(rate "not improving")
say "probe: raised-alpha rate of reduced moves, not improving ${rn}% / improving ${ri}% = $(awk -v a="$rn" -v b="$ri" 'BEGIN { if (b > 0) printf "%.2f", a / b; else print "n/a" }') (registered <= 0.6)"

# ── pinned bench x7, two arms alternating ────────────────────────────────────────────────────────────────────────────────
bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q345]   r$1 $2 $out"
}
bt() { grep -E "^\[q345\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
say "pinned bench x7 on core 5, two arms alternating"
for r in $(seq 1 7); do
	quiet_wait
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for j in 0 1; do bench_one $r "${ARMS[$(( (r + j) % 2 ))]}"; done
done
for a in "${ARMS[@]}"; do say "median $a: $(bt $a | awk '{print $2}' | med) ms over $(bt $a | wc -l) runs"; done
say "coiel / coie $(ratio coiel coie) (faster in $(faster coiel coie) of 7)"

# ── the equal-work ladder (coie's from #340: the same search, so the same node-limited results) ────────────────────────────
quiet_wait
say "equal-work ladder for coiel (coie from #340)"
"$PY" diagnostics/uci_ladder.py --binary "$B" --label q345_coiel --knobs "${KN[coiel]}" --nodes 25000,100000,249014 > "$W/lad_coiel.out" 2>&1
grep -E 'score:|FAILED|Error' "$W/lad_coiel.out" | sed "s/^/[q345]   /"
lad() { grep -hE "$1 nodes=$2 $3 score" "$LOG" /mnt/e/chess_data/q340.log | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
w=""; s=""; ws=0; ss=0
for n in 25000 100000 249014; do
	dd=$(( $(lad q345_coiel $n WAC) - $(lad q340_coie $n WAC) )); w="$w $(printf '%+d' $dd)"; ws=$((ws + dd))
	ee=$(( $(lad q345_coiel $n STS300) - $(lad q340_coie $n STS300) )); s="$s $(printf '%+d' $ee)"; ss=$((ss + ee))
done
say "ladder, coiel − coie at 25k / 100k / 249k: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss)) (STS300 resolves arm-vs-arm only to ±150)"
say "rule: games if the probe ratio <= 0.6, coiel / coie <= 0.99 (faster in >= 5 of 7) and the WAC sum >= −6; otherwise parked"
say "$(date) QUEUE 345 DONE"
