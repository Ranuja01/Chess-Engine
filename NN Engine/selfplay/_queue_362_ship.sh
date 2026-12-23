#!/bin/bash
# 2026-12-23, queue #362S: SHIP GEN 7.15 (losing captures), the form #362 played at 40+0.4, and its speed and mechanism profile.
# Runs between #362 and #363 (#363 and #364 do not start while a script named _queue_362* runs). The owner's yes covers the form that
# does better in #361, provided the longer games do not contradict it.
#   red   losing captures are searched two plies shallower first (branch gen715-red)
#   pkg   the same, plus a skip limit that grows with the plies left and spares checks (branch gen715-pkg)
#  0  The decision, from #362's log: INSTALL when its 1,000 games are complete, their 95% upper bound is not below 0 and their point
#     estimate is not below -5 (#362's registered doubt). Anything else: nothing installs, and it goes back to the owner.
#  1  Builds from the frozen sources of that form (q362s/src_<form>): the training build and its 8 games, the profile build, then a plain
#     build, the order-probe build and the losing-capture counters together.
#  2  Gates, fixed depth, six at a time; any miss stops before anything is replaced.
#  3  Pinned bench x8 on core 5, three arms rotating: old (production, gen 7.14), new, plain.
#  4  Smoke match, new vs old, 40 games at 10+0.1, clean or no install.   5  Install; gen 7.14 stays as chess_engine_uci_g714.
#  6  The Cython module (the UI, the diagnostics): the four changed sources are copied into the main tree if it still holds the files
#     they were branched from, then built and checked. The commit is made by hand afterwards.
#  7  The mechanism profile, gen 7.15 vs gen 7.14 on the probe build: cold (bench) and warm (100 games at 250,000 nodes); the counters.
#  8  Ladder at equal work: gen 7.15 must equal #361's read of the same form in every cell.
# REGISTERED (12-23, before any run of this queue):
#   2: the form's bench; CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0 = gen 7.14, with ENABLE_SINGULAR=0 also gen 7.13.
#   3: new / old time 0.88 ... 0.92, nps new / old 0.98 ... 1.02 (#361 read 0.895 and level on its own profile build).
#   4: nps new / old 0.95 ... 1.03, depth new - old 0.0 ... +0.5.
#   7: first-move cutoff rate within 1 point of gen 7.14, cold and warm (the change acts on late captures, not on the first move).
#   8: equal in all six cells.
# HOLDS: gaming.pause or q362s.pause before each stage and pinned round (a guard interrupts running games within ~15 s; the smoke and
#   warm matches are replayed). Stop: touch /mnt/e/chess_data/q362s.stop. Never edit this file or its sources while it waits or runs.
#   Resume by relaunching: after the install it goes on with stage 6.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
SETS=/mnt/e/chess_data/sv2_speed
PROD="$ND/build_uci/chess_engine_uci"
OLD="$ND/build_uci/chess_engine_uci_g714"
NEW="$ND/build_uci/chess_engine_uci_g715"
PLAYED=/mnt/e/chess_data/q361/src/build_uci/chess_engine_uci_capt   # the binary #361 and #362 played, told apart by knobs
W=/mnt/e/chess_data/q362s
PGOD=/mnt/e/chess_data/pgo_g715
L362=${L362:-/mnt/e/chess_data/q362.log}      # the two inputs of the decision can be replaced to test it (TEST_DECISION=1)
LT=${LT:-/mnt/e/chess_data/q362/L.txt}
STOP=/mnt/e/chess_data/q362s.stop
PAUSE=/mnt/e/chess_data/q362s.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
G714FP="solved 250/300 nodes 20978963"
G713FP="solved 254/300 nodes 20379868"
G712FP="solved 253/300 nodes 21484635"
G712K="HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683"
PKGFP="solved 253/300 nodes 18832674"
REDFP="solved 257/300 nodes 18792845"
RED="CAPT_LOSING_LMR=2,CAPT_LMR_HIST_BAR=16384"
PKG="SEE_PRUNE_CAPTURE_SLOPE=700,SEE_PRUNE_CAPTURE_GUARD=1,$RED"
OFF="CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0"
IDNEW="id name AlphaUX (v2 gen 7.15)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
say() { echo "[q362s] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q362s]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 362S DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 362S ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_361|[_]queue_362\.sh" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
id() { printf 'uci\nquit\n' | "$1" 2>/dev/null | grep '^id name'; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"

# ── 0 the decision ───────────────────────────────────────────────────────────────────────────────────────────────────────
decide() {  # sets ARM (pkg / red / empty), VERDICT (install / ask / none) and WHY
	local n elo hi
	ARM=$(grep -oE 'the form that plays: (pkg|red)' "$L362" | tail -1 | awk '{print $NF}')
	n=$(grep -oE 'leg L pooled \([0-9]+ finished' "$L362" | tail -1 | grep -oE '[0-9]+')
	elo=$(grep -oE 'Elo [+-]?[0-9.]+' "$LT" 2>/dev/null | head -1 | cut -d' ' -f2)
	hi=$(grep -oE '… [+-]?[0-9.]+\)' "$LT" 2>/dev/null | head -1 | sed 's/… //; s/)//')
	VERDICT=none; WHY="neither form passed #361"
	[ -n "$ARM" ] || return
	VERDICT=ask; WHY="$ARM: the 40+0.4 games are incomplete or unread (${n:-0} games, Elo [$elo], upper bound [$hi])"
	[ "${n:-0}" -ge 1000 ] && [ -n "$elo" ] && [ -n "$hi" ] || return
	WHY="$ARM: 40+0.4 Elo $elo, upper bound $hi over $n games"
	awk -v e="$elo" -v h="$hi" 'BEGIN { exit !(h + 0 >= 0 && e + 0 >= -5) }' && VERDICT=install
	return 0
}
if [ "${TEST_DECISION:-0}" = 1 ]; then decide; echo "arm [$ARM] verdict [$VERDICT] why [$WHY]"; exit 0; fi

rm -f "$STOP"
say "queued; waiting for #362 to end and the box to be quiet"
until tail -3 "$L362" | grep -qE "QUEUE 362 (DONE|ABORTED)$"; do stopped "the start"; sleep 60; done   # a stopped #362 ends in "(relaunch to resume)"
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 10; done
T0=$(date +%s); decide
say "start: $WHY → $VERDICT"
[ $VERDICT = install ] || { say "nothing installs, gen 7.14 stays — QUEUE 362S DONE"; exit 0; }
[ $ARM = pkg ] && { KN=$PKG; FP=$PKGFP; } || { KN=$RED; FP=$REDFP; }
SRC=$W/src_$ARM; PLAIN=$SRC/build_uci/g715_plain; OP=$SRC/build_uci/g715_op; LC=$SRC/build_uci/g715_lc
INSTALLED=0
if cmp -s "$PROD" "$NEW" 2>/dev/null; then
	INSTALLED=1; say "production is already gen 7.15 (a relaunch after the install): stages 1-5 are skipped"
else
	cmp -s "$PROD" "$OLD" || abort "production is neither gen 7.14 nor gen 7.15"
fi

if [ $INSTALLED = 0 ]; then
# ── 1 builds ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the builds"; stopped "the builds"
FLAGS="-Ofast -march=native -flto -fopenmp -fno-rtti -std=c++20 -mpopcnt -mbmi2 -I. -I/usr/include/eigen3 -fno-stack-protector -fcf-protection=none -fno-stack-clash-protection -U_FORTIFY_SOURCE -fno-pie -no-pie"   # as build_uci.sh
bld() {  # output name, extra flags (the output path stays relative: GCC nests the profile files under an absolute one)
	( cd "$SRC" && nice -n 19 g++ $FLAGS $2 cpp_bitboard.cpp eval_v2.cpp ThreadPool.cpp search_engine.cpp position.cpp book.cpp uci_main.cpp -o build_uci/$1 -pthread -flto=1 ) > "$W/b_$1$3.log" 2>&1
}
rm -rf "$PGOD"; mkdir -p "$PGOD" "$SRC/build_uci"
G=$SRC/build_uci/g715
bld g715 "-fprofile-generate=$PGOD" _gen || { grep error "$W/b_g715_gen.log" | head -5 | show; abort "the training build failed"; }
"$FC" -engine cmd="$G" name=a option.OwnBook=false st=0.25 -engine cmd="$G" name=b option.OwnBook=false st=0.25 \
	-openings file=$O/openings_uho.epd format=epd order=random -srand 7150 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
np=$(ls "$PGOD" | grep -c gcda)
say "training: $(grep -E '^Games:' "$W/train.log" | tail -1) · profile files $np (want 7)"
[ "$np" -ge 7 ] || abort "the training run wrote $np profile files"
bld g715 "-fprofile-use=$PGOD -fprofile-partial-training -Wmissing-profile" _use || { grep error "$W/b_g715_use.log" | head -5 | show; abort "the profile build failed"; }
[ "$(grep -c 'Wmissing-profile' "$W/b_g715_use.log")" = 0 ] || abort "the profile was not read"
bld g715_plain "" & p1=$!; bld g715_op "-DSV2_ORDER_PROBE -DSV2_RFP_VERIFY" & p2=$!; bld g715_lc "-DSV2_SAVER_COUNT" & p3=$!
wait $p1 || abort "the plain build failed"
PROF=1; wait $p2 || PROF=0; wait $p3 || PROF=0
[ $PROF = 1 ] || say "☠️ a probe build failed — no mechanism profile (the rest still runs)"
cp "$G" "$NEW" && cmp -s "$G" "$NEW" || abort "the new binary could not be copied to build_uci"
say "builds done: gen 7.15 ($ARM, profile), plain, probes $([ $PROF = 1 ] && echo ok || echo FAILED)"

# ── 2 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the gates"; stopped "the gates"
# The knobs go in before any other line: they are read once, when the engine starts up.
fpx() {  # label, binary, uci line before the bench (or empty), bench arguments (or empty)
	printf '%s\nbench%s\nquit\n' "${3:-isready}" "$4" | nice -n 10 "$2" > "$W/g_$1.full" 2>&1
	grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$W/g_$1.full" | head -1 > "$W/g_$1"
}
export -f fpx; export W
K="setoption name Knobs value"
printf '%s\n' "new|$NEW||" "new14|$NEW|$K $OFF|" "new13|$NEW|$K $OFF,ENABLE_SINGULAR=0|" "new12|$NEW|$K $OFF,ENABLE_SINGULAR=0,$G712K|" \
	"newsr|$NEW|$K SCRATCH_REUSE=2|" "newmc|$NEW|$K EVAL_MAT_CACHE=2|" "newea|$NEW|setoption name EvalArm value 1|" \
	"r1off|$NEW|$K $OFF,ENABLE_SINGULAR=0,PLY1_V2=1|" "r1on|$NEW|$K PLY1_V2=1|" "plain|$PLAIN||" \
	"op|$OP||" "op14|$OP|$K $OFF|" "opss|$OP|$K ENABLE_STATSCORE_PROFILE=1|" "lc|$LC||" "lc14|$LC|$K $OFF|" \
	"g12new|$NEW|| $SETS/game12.txt 10" "g12pl|$PLAYED|$K $KN| $SETS/game12.txt 10" \
	"g12n14|$NEW|$K $OFF| $SETS/game12.txt 10" "g12old|$OLD|| $SETS/game12.txt 10" \
	"egnew|$NEW|| $SETS/eg60.txt 10" "egpl|$PLAYED|$K $KN| $SETS/eg60.txt 10" \
	"egn14|$NEW|$K $OFF| $SETS/eg60.txt 10" "egold|$OLD|| $SETS/eg60.txt 10" |
	xargs -d '\n' -P 6 -I{} bash -c 'IFS="|" read -r l b o t <<< "$1"; fpx "$l" "$b" "$o" "$t"' _ {}
g() { cat "$W/g_$1" 2>/dev/null; }
say "new: default [$(g new)] · losing-capture switches off [$(g new14)] · + ENABLE_SINGULAR=0 [$(g new13)] · + gen 7.12's switches [$(g new12)] · SCRATCH_REUSE=2 [$(g newsr)] · EVAL_MAT_CACHE=2 [$(g newmc)] · EvalArm 1 [$(g newea)]"
say "PLY1_V2=1: with the switches and singular off [$(g r1off)] (want gen 7.13) · on the default [$(g r1on)]"
say "plain [$(g plain)] · probe: default [$(g op)] · switches off [$(g op14)] · statScore profile [$(g opss)] · counters: default [$(g lc)] · switches off [$(g lc14)]"
[ "$(g new)" = "$FP" ] || abort "the new default bench is not the one #361 and #362 played"
[ "$(g new14)" = "$G714FP" ] || abort "the switches off do not restore gen 7.14"
[ "$(g new13)" = "$G713FP" ] || abort "ENABLE_SINGULAR=0 does not restore gen 7.13"
[ "$(g new12)" = "$G712FP" ] || abort "gen 7.12's switches do not give gen 7.12"
for x in newsr newmc newea plain; do [ "$(g $x)" = "$(g new)" ] || abort "$x moved the search"; done
[ "$(g r1off)" = "$G713FP" ] || abort "the ply-1 port no longer equals the old branch"
[ "$(g r1on)" = "$(g new)" ] || say "PLY1_V2=1 differs from the default: a note for R2, not a stop (the port is off)"
[ $PROF = 1 ] && { [ "$(g op)" = "$FP" ] && [ "$(g op14)" = "$G714FP" ] && [ "$(g opss)" = "$FP" ] && [ "$(g lc)" = "$FP" ] && [ "$(g lc14)" = "$G714FP" ] || { PROF=0; say "☠️ a probe build moves the search — no mechanism profile"; }; }
echo $PROF > "$W/prof"
for s in g12:game12 eg:eg60; do
	p=${s%%:*}; n=${s#*:}
	say "$n at depth 10: new [$(g ${p}new)] · the binary that played [$(g ${p}pl)] · new, switches off [$(g ${p}n14)] · old [$(g ${p}old)]"
	[ -n "$(g ${p}new)" ] && [ "$(g ${p}new)" = "$(g ${p}pl)" ] || abort "$n: the new build differs from the build that played"
	[ -n "$(g ${p}n14)" ] && [ "$(g ${p}n14)" = "$(g ${p}old)" ] || abort "$n: switches off differs from gen 7.14"
done
[ "$(id "$NEW")" = "$IDNEW" ] || abort "the id line is [$(id "$NEW")]"
say "id: $(id "$NEW")"

# ── 3 pinned bench x8, three arms rotating ───────────────────────────────────────────────────────────────────────────────
PIN=$W/pinned_$T0.txt; : > "$PIN"
declare -A BIN=([old]="$OLD" [new]="$NEW" [plain]="$PLAIN")
ARMS=(old new plain)
bt() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $1, $9}' | sort; }   # "r3 new bench: solved S/300 nodes N time T ms nps X"
bn() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $12}' | med; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
say "pinned bench x8 on core 5, rotating (this launch's rounds only: $PIN)"
for r in $(seq 1 8); do
	quiet_wait "pinned round $r"; stopped "pinned round $r"
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for i in 0 1 2; do
		a=${ARMS[$(( (i + r) % 3 ))]}
		out=$(printf 'bench\nquit\n' | taskset -c 5 "${BIN[$a]}" 2>/dev/null | grep '^bench')
		echo "r$r $a $out" >> "$PIN"; echo "[q362s]   r$r $a $out"
	done
done
for p in "new old" "new plain" "plain old"; do
	set -- $p
	say "$1 / $2 time $(ratio $1 $2) (faster in $(join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}') of $(bt $1 | wc -l))"
done
say "median nps: old $(bn old) · new $(bn new) · plain $(bn plain)"

# ── 4 smoke match ────────────────────────────────────────────────────────────────────────────────────────────────────────
while :; do
	quiet_wait "the smoke match"; stopped "the smoke match"
	rm -f "$W/smoke.pgn"; guard
	nice -n 5 "$FC" -engine "cmd=$NEW" name=new option.OwnBook=false tc=10+0.1 timemargin=250 \
		-engine "cmd=$OLD" name=old option.OwnBook=false tc=10+0.1 timemargin=250 \
		$COMMON -srand 715 -rounds 20 -games 2 -pgnout file=$W/smoke.pgn notation=san nodes=true append=false > "$W/smoke.log" 2>&1
	kill $GUARD 2>/dev/null
	timed_ok && break
done
n=$(finished "$W/smoke.pgn"); wn=$(grep -c 'have option' "$W/smoke.log")
ds=$(grep -ciE 'disconnect|stall|not responsive' "$W/smoke.log"); tf=$(grep -c 'loses on time' "$W/smoke.pgn")
say "smoke: $(grep -E '^Games:' "$W/smoke.log" | tail -1) · finished $n · warnings $wn · disconnects/stalls $ds · time forfeits $tf (40 games say nothing about strength)"
timeout 600 bash "$R" pyrun selfplay/fastchess_report.py "$W/smoke.pgn" --p1 new 2>&1 | sed -n '/per engine/,$p' | show
[ "$n" = 40 ] && [ "$wn" = 0 ] && [ "$ds" = 0 ] && [ "$tf" = 0 ] || abort "the smoke match was not clean — NOT INSTALLED"

# ── 5 install ────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the install"; stopped "the install"
cp "$NEW" "$PROD.new" && cmp -s "$NEW" "$PROD.new" || { rm -f "$PROD.new"; abort "the copy failed — NOT INSTALLED"; }
mv -f "$PROD.new" "$PROD" || { rm -f "$PROD.new"; abort "production is in use and could not be replaced — NOT INSTALLED"; }
f=$(printf 'bench\nquit\n' | "$PROD" 2>/dev/null | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' | head -1)
if cmp -s "$PROD" "$NEW" && [ "$f" = "$FP" ]; then
	say "INSTALLED: production == chess_engine_uci_g715 (gen 7.15, $ARM), bench [$f]; backup chess_engine_uci_g714"
else
	cp "$OLD" "$PROD"; abort "the installed copy failed its check [$f] — the old build was put back"
fi
fi
PROF=$(cat "$W/prof" 2>/dev/null); PROF=${PROF:-0}

# ── 6 the Cython module ──────────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -e "$W/so_ok" ]; then
	quiet_wait "the Cython module"; stopped "the Cython module"
	same=1
	for x in search_engine.cpp search_engine.h search_v2.cpp uci_main.cpp; do cmp -s "$x" "$W/src_base/$x" || cmp -s "$x" "$SRC/$x" || { same=0; say "☠️ $x in the main tree is not the version gen 7.15 was branched from"; }; done
	if [ $same = 1 ]; then
		for x in search_engine.cpp search_engine.h search_v2.cpp uci_main.cpp; do cp "$SRC/$x" "$x"; done
		timeout 1800 bash "$R" build > "$W/b_so.out" 2>&1; SO=$?
		timeout 1800 bash "$R" wac q362s_so V2_PRESET=shipped > "$W/wac_so.out" 2>&1
		say "the Cython module (rc $SO), WAC (want $FP): $(grep -E '^SOLVED|^NODES' "$W/wac_so.out" | tr '\n' ' ')"
		s=${FP#solved }; s=${s%% nodes*}
		if [ $SO = 0 ] && grep -q "Solved $s" "$W/wac_so.out" && grep -q "NODES: ${FP##* }" "$W/wac_so.out"; then touch "$W/so_ok"; else say "☠️ the Cython module is not gen 7.15 (the UI): fix by hand"; fi
	else
		say "☠️ the Cython module was not rebuilt (the UI still plays gen 7.14): fix by hand"
	fi
fi

# ── 7 the mechanism profile ──────────────────────────────────────────────────────────────────────────────────────────────
NAMES=(--name "CAPT_LOSING_LMR=2=gen 7.15" --name "CAPT_LOSING_LMR=0=gen 7.14")
if [ $PROF = 1 ] && [ ! -s "$W/warm_summary.txt" ]; then
	quiet_wait "the profile"; stopped "the profile"
	cold() { printf 'setoption name Debug value true\nsetoption name Knobs value %s\nbench\nquit\n' "$2" | "$OP" > "$W/cold_$1.txt" 2>&1; }
	cold g715 "ENABLE_STATSCORE_PROFILE=1" & p1=$!; cold g714 "$OFF,ENABLE_STATSCORE_PROFILE=1" & p2=$!; wait $p1 $p2
	for a in g715 g714; do
		say "COLD $a: $(grep -oE '^bench: .*' "$W/cold_$a.txt" | head -1)"
		grep -E '^\[search\] first_move_cutoff=' "$W/cold_$a.txt" | tail -1 | grep -oE 'first_move_cutoff=[0-9.]+% \([0-9/]+\)' | sed "s/^/$a /" | show
		grep -E '^\[cutoff_histogram\]' "$W/cold_$a.txt" | tail -1 | sed "s/^/$a /" | show
	done
	for a in lc lc14; do echo "counters $a (lc = gen 7.15, lc14 = gen 7.14):"; grep -hE 'info string (lc |savers)' "$W/g_$a.full"; done | show
	timeout 600 "$PY" diagnostics/_order_profile.py "$W/cold_g715.txt" "$W/cold_g714.txt" "${NAMES[@]}" > "$W/cold_summary.txt" 2>&1
	say "COLD summary:"; show < "$W/cold_summary.txt"
	while :; do
		quiet_wait "the warm profile"; stopped "the warm profile"
		say "WARM: 100 games gen 7.15 vs gen 7.14 on the probe build, 250,000 nodes a move"
		rm -rf "$W/dump"; mkdir -p "$W/dump"; t=$(date +%s); guard
		SV2_ORDER_DUMP="$W/dump" nice -n 5 "$FC" -engine "cmd=$OP" name=g715 option.OwnBook=false "option.Knobs=ENABLE_STATSCORE_PROFILE=1" nodes=250000 \
			-engine "cmd=$OP" name=g714 option.OwnBook=false "option.Knobs=$OFF,ENABLE_STATSCORE_PROFILE=1" nodes=250000 \
			-each tc=inf $COMMON -srand 362901 -rounds 50 -games 2 -pgnout file=$W/warm.pgn notation=san nodes=true append=false > "$W/warm.log" 2>&1
		kill $GUARD 2>/dev/null
		timed_ok && break
	done
	say "warm games: $(grep -E '^Games:' "$W/warm.log" | tail -1) · warnings $(grep -c 'have option' "$W/warm.log") · dumps $(ls "$W/dump" | wc -l) · $(( $(date +%s) - t ))s"
	timeout 600 "$PY" diagnostics/_order_profile.py "$W/dump" "${NAMES[@]}" > "$W/warm_summary.txt" 2>&1
	say "WARM summary:"; show < "$W/warm_summary.txt"
fi

# ── 8 the ladder ─────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the ladder"; stopped "the ladder"
"$PY" diagnostics/uci_ladder.py --binary "$NEW" --label q362s_g715 --nodes 25000,100000,249014 > "$W/lad_g715.out" 2>&1
lad() { grep -hE "^$1 nodes=$2 $3 score" "$4" 2>/dev/null | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
same=0; cells=""
for n in 25000 100000 249014; do for k in WAC STS300; do
	x=$(lad q362s_g715 $n $k "$W/lad_g715.out"); y=$(lad q361_$ARM $n $k /mnt/e/chess_data/q361/lad_$ARM.out)
	cells="$cells $k@$n ${x:-?}/${y:-?}"; [ -n "$x" ] && [ "$x" = "$y" ] && same=$((same + 1))
done; done
say "ladder, gen 7.15 / #361's $ARM:$cells → $same of 6 equal"
say "TIME: total $(hrs $(( $(date +%s) - T0 )))"
say "$(date) QUEUE 362S DONE"
