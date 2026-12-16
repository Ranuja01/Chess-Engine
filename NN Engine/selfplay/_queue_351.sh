#!/bin/bash
# 2026-12-16 (written while #349's leg C played; the owner asked for the box to run into 12-17 night), queue #351:
# THE HISTORY PROGRAM'S H2 SCREEN AND GAMES (dev_notes/active/S3-HISTORY-PROGRAM-2026-12-12.md §9-§11) on h1's base.
# Waits for #350 to end (DONE or ABORTED) and a quiet box.
# Base ("h1") = HIST_H1=7,STATSCORE_OFFSET=2952,STATSCORE_DIVISOR=4779 (#349: +42.6 at 10+0.1), set by knobs on both sides.
# Arms (both on the h1 knobs, CONT_FORM = continuation history in the reference form, piece x to blocks):
#   cf1 = CONT_FORM=1,CF_W2=0,CF_W4=0,CF_W6=0: the 1-ply piece x to key alone (resolved neutral on an older base, −0.6 ±
#         12.6; also the speed item: a 3 MB table against 134 MB)
#   cf  = CONT_FORM=1: plies 2, 4 and 6 at 50% of ply 1 in ordering, ply 2 in the statScore (STATSCORE_CONT2_W 1): the reach
#   Each arm's statScore constants are re-fitted to its own profile by #348's rule (DIV = (P97.5 − P2.5) / 2 / 1.5, OFF =
#   P50 + 422 x DIV / 683), the profile taken under the base's constants.
# Builds: plain chess_engine_uci_h2; probe chess_engine_uci_h2v (-DSV2_RFP_VERIFY); chess_engine_uci_h2asan (address
#   sanitizer, HARDEN=1; a gate for the new table indexing; a failed ASan BUILD only warns).
#  1 gates: h2 default == production (gen 7.12 253 / 21,484,635, or gen 7.13 = h1 if it is installed by then); h2 + the h1
#    knobs == 254 / 20,379,868 (#348); cf1 and cf move the engine and differ from each other; an ASan bench of h1, cf1, cf
#    reports no error (any report ⇒ ABORT).
#  2 the statScore re-fit per arm.
#  3 per arm (h1, cf1, cf): bench solved / nodes; first-move cutoff rate; the late-mover probe on h2v; pinned time x7 rotating;
#    the equal-work ladder for cf1 and cf (h1's = #348's read, the same search: gate 1).
# REGISTERED (12-16, before any build):
#   cf : nodes vs h1 −8 … +6%; first-move cutoffs +0.2 … +1.5 points; time / h1 0.93 … 1.05; WAC − h1 −6 … +6 per budget;
#        late movers (not improving) 0 … 15% lower. Games: centre +6, band −6 … +18.
#   cf1: nodes −4 … +4%; first-move cutoffs −0.5 … +0.5; time / h1 0.96 … 1.01; WAC −5 … +5 per budget. Games: centre +2,
#        band −8 … +12.
# RULES: cf → games unless WAC sum < −10, solved < 246 or time / h1 > 1.08; cf1 → games unless WAC sum < −10, solved < 246
#   or time / h1 > 1.05. Games: leg F (cf vs h1, seeds 351001+) then leg K (cf1 vs h1, 351101+), 10+0.1 UHO, 2,000 g each,
#   both sides on the h2 binary. The reading after them (C, the judges) is a later queue.
# HOLDS: gaming.pause or q351.pause before the builds, each pinned round, the ladder and each games chunk (a guard interrupts
#   running games within ~15 s; finished games are kept). Stop: touch /mnt/e/chess_data/q351.stop. Never edit this file or
#   its binaries while it runs. Resume by relaunching: builds are reused when newer than every source, finished chunks count.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
PROD="$ND/build_uci/chess_engine_uci"
B="$ND/build_uci/chess_engine_uci_h2"
V="$ND/build_uci/chess_engine_uci_h2v"
A="$ND/build_uci/chess_engine_uci_h2asan"
W=/mnt/e/chess_data/q351
GW=/mnt/e/chess_data/r351
LOG=/mnt/e/chess_data/q351.log
L348=/mnt/e/chess_data/q348.log
L350=/mnt/e/chess_data/q350.log
STOP=/mnt/e/chess_data/q351.stop
PAUSE=/mnt/e/chess_data/q351.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 253/300 nodes 21484635"
H1="HIST_H1=7,STATSCORE_OFFSET=2952,STATSCORE_DIVISOR=4779"
H1FP="solved 254/300 nodes 20379868"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q351] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q351]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 351 DONE (relaunch to resume)"; exit 0; }; }
fpb() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1; }
fp() { fpb "$B" "$1"; }
pct() { awk -v a="$(echo "$1" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" -v b="$(echo "$2" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" 'BEGIN { if (a > 0) printf "%+.2f%%", 100 * (b / a - 1); else print "n/a" }'; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_3(4[0-9]|50)" >/dev/null; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }

say "queued; waiting for #350 to end (DONE or ABORTED) and the box to be quiet"
until over 350 "$L350"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
say "start"

# ── 1 builds and gates ───────────────────────────────────────────────────────────────────────────────────────────────────
fresh() { local s; [ -x "$1" ] || return 1; for s in *.cpp *.h; do [ "$1" -nt "$s" ] || return 1; done; return 0; }
quiet_wait "the builds"
fresh "$B" && say "$(basename "$B") is newer than every source: reused" || OUT=chess_engine_uci_h2 bash selfplay/build_uci.sh > "$W/build.out" 2>&1
fresh "$V" && say "$(basename "$V") is newer than every source: reused" || OUT=chess_engine_uci_h2v EXTRA_FLAGS='-DSV2_RFP_VERIFY' bash selfplay/build_uci.sh > "$W/buildv.out" 2>&1
fresh "$A" && say "$(basename "$A") is newer than every source: reused" || HARDEN=1 OUT=chess_engine_uci_h2asan EXTRA_FLAGS='-fsanitize=address -fno-omit-frame-pointer -g' bash selfplay/build_uci.sh > "$W/builda.out" 2>&1
for x in "$B" "$V"; do
	fresh "$x" || { say "☠️ the build did not produce a fresh $(basename "$x") — QUEUE 351 ABORTED"; tail -5 "$W/build.out" "$W/buildv.out" | show; exit 1; }
done
ASAN=1; fresh "$A" || { ASAN=0; say "⚠️ the ASan build failed (a toolchain matter, not the engine's): the ASan gate is skipped"; tail -5 "$W/builda.out" | show; }

CF1_0="$H1,CONT_FORM=1,CF_W2=0,CF_W4=0,CF_W6=0"
CF_0="$H1,CONT_FORM=1"
d=$(fp ""); p=$(fpb "$PROD" ""); h=$(fp "$H1"); c1=$(fp "$CF1_0"); c=$(fp "$CF_0")
say "h2 build default [$d] == production [$p] (gen 7.12 $DEF, or gen 7.13 $H1FP) · h1 knobs [$h] (want $H1FP)"
say "live (before the re-fit): cf1 [$c1] ($(pct "$h" "$c1") vs h1) · cf [$c] ($(pct "$h" "$c") vs h1)"
ok=1
{ [ "$d" = "$DEF" ] || [ "$d" = "$H1FP" ]; } && [ "$p" = "$d" ] && [ "$h" = "$H1FP" ] || ok=0
[ -n "$c1" ] && [ -n "$c" ] && [ "$c1" != "$h" ] && [ "$c" != "$h" ] && [ "$c" != "$c1" ] || ok=0
[ $ok = 1 ] || { say "☠️ a gate failed (byte-identity, a knob that does not move the engine, or a bench that did not finish) — QUEUE 351 ABORTED"; exit 1; }

# ASan stops at its first report. The base runs first: an error there is production's, not H2's, so it is reported and the
# arms' ASan runs are skipped (they would stop at the same place); an error in an arm with a clean base ⇒ ABORT.
asan() {  # arm, knobs → sets NE (reports) and BS (the bench line, empty if it did not finish)
	printf 'setoption name Knobs value %s\nbench\nquit\n' "$2" | ASAN_OPTIONS=detect_leaks=0 timeout 2400 "$A" > "$W/asan_$1.txt" 2>&1
	NE=$(grep -c 'ERROR: AddressSanitizer' "$W/asan_$1.txt"); BS=$(grep -oE 'solved [0-9]+/300 nodes [0-9]+' "$W/asan_$1.txt" | head -1)
	say "ASan bench $1: [$BS] · reports $NE"
}
if [ $ASAN = 1 ]; then
	asan h1 "$H1"
	if [ "$NE" != 0 ] || [ -z "$BS" ]; then
		say "☠️ ASan: a report (or no finished bench) in the BASE, production's search — not H2's; the arms' ASan runs are skipped (report to the owner)"
		grep -A12 'ERROR: AddressSanitizer' "$W/asan_h1.txt" | head -20 | show
	else
		for pair in "cf1|$CF1_0" "cf|$CF_0"; do
			asan "${pair%%|*}" "${pair#*|}"
			[ "$NE" = 0 ] && [ -n "$BS" ] || { say "☠️ ASan: a report or an unfinished bench in ${pair%%|*} with a clean base — QUEUE 351 ABORTED"; grep -A12 'ERROR: AddressSanitizer' "$W/asan_${pair%%|*}.txt" | head -20 | show; exit 1; }
		done
	fi
fi

# ── 2 the statScore re-fit per arm (Debug=true: the binary sends the profile nowhere otherwise) ──────────────────────────────
prof() { printf 'setoption name Debug value true\nsetoption name Knobs value %s\nbench\nquit\n' "$1" | "$B" 2>&1 | grep -E 'P2\.5=' | tail -1; }
q() { echo "$1" | grep -oE "$2=-?[0-9]+" | head -1 | cut -d= -f2; }
refit() {  # profile line → "DIV OFF" (#348's rule), or nothing
	local lo md hi; lo=$(q "$1" 'P2\.5'); md=$(q "$1" 'P50'); hi=$(q "$1" 'P97\.5')
	[ -n "$lo" ] && [ -n "$md" ] && [ -n "$hi" ] || return 1
	awk -v l=$lo -v m=$md -v h=$hi 'BEGIN { d = int((h - l) / 2 / 1.5 + 0.5); if (d < 1) d = 1; printf "%d %d\n", d, m + 422 * d / 683 }'
}
ph=$(prof "$H1,ENABLE_STATSCORE_PROFILE=1"); p1=$(prof "$CF1_0,ENABLE_STATSCORE_PROFILE=1"); pc=$(prof "$CF_0,ENABLE_STATSCORE_PROFILE=1")
say "statScore profile h1 : ${ph:-none}"
say "statScore profile cf1: ${p1:-none}"
say "statScore profile cf : ${pc:-none}"
r1=$(refit "$p1") && rc=$(refit "$pc") || { say "☠️ no statScore profile for an arm — QUEUE 351 ABORTED"; exit 1; }
CF1="HIST_H1=7,STATSCORE_OFFSET=${r1#* },STATSCORE_DIVISOR=${r1% *},CONT_FORM=1,CF_W2=0,CF_W4=0,CF_W6=0"
CF="HIST_H1=7,STATSCORE_OFFSET=${rc#* },STATSCORE_DIVISOR=${rc% *},CONT_FORM=1"
say "arms: cf1 [$CF1] · cf [$CF] (h1: OFFSET 2952, DIVISOR 4779; h1's own profile, re-fitted the same way: $(refit "$ph"))"
declare -A KN=([h1]="$H1" [cf1]="$CF1" [cf]="$CF")
ARMS=(h1 cf1 cf)

# ── 3 reads per arm ──────────────────────────────────────────────────────────────────────────────────────────────────────
declare -A SOLVED
for a in "${ARMS[@]}"; do
	printf 'setoption name Debug value true\nsetoption name Knobs value %s\nbench\nquit\n' "${KN[$a]}" | "$B" > "$W/bench_$a.txt" 2>&1
	bs=$(grep -oE 'solved [0-9]+/300 nodes [0-9]+' "$W/bench_$a.txt" | head -1); SOLVED[$a]=$(echo "$bs" | grep -oE 'solved [0-9]+' | grep -oE '[0-9]+')
	fm=$(grep -E '^\[search\] first_move_cutoff=' "$W/bench_$a.txt" | tail -1 | grep -oE 'first_move_cutoff=[0-9.]+%')
	say "$a: bench [$bs] ($(pct "$H1FP" "$bs") vs h1) · $fm"
	printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[$a]}" | "$V" 2>&1 | grep -E 'lmr class|lmp band' | sed 's/^info string //' > "$W/probe_$a.txt"
	sed "s/^/[q351]   $a /" "$W/probe_$a.txt"
done
[ -n "${SOLVED[cf1]}" ] && [ -n "${SOLVED[cf]}" ] || { say "☠️ an arm's bench did not finish — QUEUE 351 ABORTED"; exit 1; }
rate() { grep -E "^$2:" "$W/probe_$1.txt" | grep -oE '\([0-9.]+%\)' | head -1 | tr -d '()%'; }
for a in cf1 cf; do
	say "late movers $a vs h1 (raised-alpha %): lmp band improving $(rate $a 'lmp band improving') vs $(rate h1 'lmp band improving') · not improving $(rate $a 'lmp band not improving') vs $(rate h1 'lmp band not improving') · reduced, improving $(rate $a 'lmr class improving') vs $(rate h1 'lmr class improving') · reduced, not improving $(rate $a 'lmr class not improving') vs $(rate h1 'lmr class not improving')"
done

bench_one() {  # round, arm
	local out
	out=$(printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[$2]}" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q351]   r$1 $2 $out"
}
bt() { grep -E "^\[q351\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
say "pinned bench x7 on core 5, three arms rotating"
for r in $(seq 1 7); do
	quiet_wait "pinned round $r"
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for j in 0 1 2; do bench_one $r "${ARMS[$(( (r + j) % 3 ))]}"; done
done
for a in "${ARMS[@]}"; do say "median $a: $(bt $a | awk '{print $2}' | med) ms over $(bt $a | wc -l) runs"; done
T1=$(ratio cf1 h1); TC=$(ratio cf h1)
say "cf1 / h1 $T1 (faster in $(faster cf1 h1) of 7) · cf / h1 $TC (faster in $(faster cf h1) of 7)"

quiet_wait "the ladder"
say "equal-work ladder for cf1 and cf (h1 = #348's q348_h1 read, the same search)"
for a in cf1 cf; do
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label q351_$a --knobs "${KN[$a]}" --nodes 25000,100000,249014 > "$W/lad_$a.out" 2>&1
	grep -E 'score:|FAILED|Error' "$W/lad_$a.out" | sed "s/^/[q351]   /"
done
lad() { grep -hE "$1 nodes=$2 $3 score" "$LOG" "$L348" | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
declare -A WSUM
for a in cf1 cf; do
	w=""; s=""; ws=0; ss=0; miss=0
	for n in 25000 100000 249014; do
		x=$(lad q351_$a $n WAC); y=$(lad q348_h1 $n WAC); [ -n "$x" ] && [ -n "$y" ] || { miss=1; continue; }
		dd=$(( x - y )); w="$w $(printf '%+d' $dd)"; ws=$((ws + dd))
		x=$(lad q351_$a $n STS300); y=$(lad q348_h1 $n STS300); [ -n "$x" ] && [ -n "$y" ] || { miss=1; continue; }
		ee=$(( x - y )); s="$s $(printf '%+d' $ee)"; ss=$((ss + ee))
	done
	[ $miss = 1 ] && ws=-999
	WSUM[$a]=$ws
	say "ladder, $a − h1 at 25k / 100k / 249k: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss)) (STS300 resolves arm-vs-arm only to ±150)$([ $miss = 1 ] && echo ' ☠️ a ladder read is missing')"
done

go_ok() {  # arm, time ratio, time bar
	awk -v w=${WSUM[$1]} -v s=${SOLVED[$1]} -v t="$2" -v bar=$3 'BEGIN { exit !(w >= -10 && s >= 246 && t != "" && t + 0 <= bar) }'
}
F_GO=0; K_GO=0
go_ok cf "$TC" 1.08 && F_GO=1
go_ok cf1 "$T1" 1.05 && K_GO=1
say "rules: cf → games $([ $F_GO = 1 ] && echo YES || echo NO) (WAC sum ${WSUM[cf]} ≥ −10, solved ${SOLVED[cf]} ≥ 246, time $TC ≤ 1.08) · cf1 → games $([ $K_GO = 1 ] && echo YES || echo NO) (WAC sum ${WSUM[cf1]} ≥ −10, solved ${SOLVED[cf1]} ≥ 246, time $T1 ≤ 1.05)"

# ── 4 games: cf and cf1 against h1 ───────────────────────────────────────────────────────────────────────────────────────
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
T_SP=0
pre() {  # arm name, knobs
	rm -f /tmp/q351_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$B" name=$1 option.OwnBook=false "option.Knobs=$2" st=0.05 restart=on \
		-engine "cmd=$B" name=h1 option.OwnBook=false "option.Knobs=$H1" st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q351_pre.engine.log level=info engine=true > /tmp/q351_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q351_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q351_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$2" /tmp/q351_pre.engine.log) · h1's $(grep -cF "$H1" /tmp/q351_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q351_pre.log
}
selfplay_leg() {  # leg name, arm name, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 kn=$3 tc=$4 want=$5 sb=$6 n left pairs seed f t seq=0
	say "leg $leg: $arm vs h1 at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$B" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$B" name=h1 option.OwnBook=false "option.Knobs=$H1" tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		say "$leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, arm name, registered text → prints the pooled report; sets LO / HI
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q351] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
}
verdict() {  # leg, lo, hi
	local v="unresolved"
	awk -v l="$2" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && v="a GAIN (lower bound > 0)"
	awk -v h="$3" 'BEGIN { exit !(h != "" && h + 0 < 0) }' && v="HARMFUL (upper bound < 0)"
	say "$1: $v (95% $2 … $3)"
}
if [ $F_GO = 1 ]; then
	pre cf "$CF" || { say "☠️ preflight failed (cf) — QUEUE 351 ABORTED"; exit 1; }
	selfplay_leg F cf "$CF" 10+0.1 2000 351001
	read_leg F cf "centre +6, band −6 … +18"; verdict F "$LO" "$HI"
fi
if [ $K_GO = 1 ]; then
	pre cf1 "$CF1" || { say "☠️ preflight failed (cf1) — QUEUE 351 ABORTED"; exit 1; }
	selfplay_leg K cf1 "$CF1" 10+0.1 2000 351101
	read_leg K cf1 "centre +2, band −8 … +12"; verdict K "$LO" "$HI"
fi
say "knobs: h1 [$H1] · cf1 [$CF1] · cf [$CF]"
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 351 DONE"
