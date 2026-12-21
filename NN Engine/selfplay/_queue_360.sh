#!/bin/bash
# 2026-12-21 (written ~12:25 while #359's judges played), queue #360: SHIP GEN 7.14 (the singular package), its speed and
# mechanism profile, then C4's history credit (a3) on top of it.
# Owner 12-21 ~12:20: "if it stays ahead like this that we can ship, ... get me the speed profile and whatnot, update the docs
# and keep going on the long run tasks". Launched only after #359's judges were read and passed the ship rule, with #359
# stopped before its leg A (a3 against gen 7.13 would have measured it on the old base), and the main tree fast-forwarded to
# branch gen714: node-savers + ply1-port merged, the package on by default in V2_PRESET=shipped (ENABLE_SINGULAR=0 = gen 7.13).
#  1  Builds, one at a time (build_uci.sh shares one log): the training build, its training run (8 games, as pgo_check),
#     the profile build under the SAME output name (build_uci.sh fails if the profile is not read), a plain build, the order
#     probe build, and the Cython module (the UI and the diagnostics).
#  2  Gates, fixed depth, four at a time; any miss stops before anything is replaced.
#  3  Pinned bench x8 on core 5, four arms rotating: old (production, g713m), new (g714), plain (g714s), a3 (g714 + a3).
#  4  Smoke match, new vs old, 40 games at 10+0.1, clean or no install. 5 Install; g713m stays as the backup.
#  6  The mechanism profile, gen 7.14 vs gen 7.13 on the probe build: cold (bench) and warm (100 games at 250,000 nodes).
#  7  Ladders at equal work: g714 (must equal #358's pkg read exactly) and a3 on g714.
#  8  Leg A: a3 vs gen 7.14 at 10+0.1 UHO, 4,000 g (seeds 360001+), then the judges if z > -1.
# REGISTERED (12-21 ~12:25, before any run of this queue):
#   2: new default 250 / 20,978,963; ENABLE_SINGULAR=0 254 / 20,379,868; with gen 7.12's switches 253 / 21,484,635; PLY1_V2=1 with
#      singular off = gen 7.13 and with it on = the default (the port keeps singular off at ply 1); game12 / eg60 equal ns + pk0.
#   3: new / old time 1.02 ... 1.07, nps new / old 0.95 ... 1.00; new / plain 0.89 ... 0.96; a3 / new 0.95 ... 1.00.
#   4: nps new / old 0.91 ... 0.98, depth new - old 0.0 ... +0.4.
#   6: first-move cutoff rate within ±1.5 points, cold and warm; its warm - cold gap moves under 1 point (the package does not
#      act through the history tables, unlike h1).
#   7: g714's ladder = #358's pkg ladder, every cell; a3 - g714 WAC sum -6 ... +6.     8: A centre +3, band -8 ... +14.
# RULES: A plays unless its WAC sum < -10 or time > 1.03. A hygiene fix: self-play z > -1 sends it to the judges; it ships only
#   on pooled outside z > -1 and the owner's yes. Nothing past the install ships or installs here.
# HOLDS: gaming.pause or q360.pause before each stage, each pinned round, each games chunk and each judge leg (a guard interrupts
#   running games within ~15 s; the smoke and warm matches are replayed, finished self-play games kept). Stop: touch
#   /mnt/e/chess_data/q360.stop. Never edit this file or its binaries while it waits or runs. Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
SETS=/mnt/e/chess_data/sv2_speed
PROD="$ND/build_uci/chess_engine_uci"
OLD="$ND/build_uci/chess_engine_uci_g713m"
NEW="$ND/build_uci/chess_engine_uci_g714"
PLAIN="$ND/build_uci/chess_engine_uci_g714s"
OP="$ND/build_uci/chess_engine_uci_op14"
BNS="/mnt/e/chess_data/wt_node_savers/NN Engine/build_uci/ns"
PGOD=/mnt/e/chess_data/pgo_g714
W=/mnt/e/chess_data/q360
GW=/mnt/e/chess_data/r360
L359=/mnt/e/chess_data/q359.log
L348=/mnt/e/chess_data/q348.log
LPKG=/mnt/e/chess_data/q358/lad_pkg.out
STOP=/mnt/e/chess_data/q360.stop
PAUSE=/mnt/e/chess_data/q360.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G713FP="solved 254/300 nodes 20379868"
G712FP="solved 253/300 nodes 21484635"
G712K="HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683"
G714FP="solved 250/300 nodes 20978963"
PK0="ENABLE_SINGULAR=1,SINGULAR_ISO=15,SINGULAR_MARGIN=12,SINGULAR_REST=3"
A3="SV2_HIST_ALLNODE_GATE=3"
IDNEW="id name AlphaUX (v2 gen 7.14)"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q360] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q360]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 360 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 360 ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_35[0-9]" >/dev/null; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
id() { printf 'uci\nquit\n' | "$1" 2>/dev/null | grep '^id name'; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"

say "queued; waiting for #359 to end and the box to be quiet"
until over 359 "$L359"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s); RUN=$T0
say "start (launch $RUN)"
grep -q "GEN 7.14" search_engine.cpp && grep -qF "${IDNEW#id name }" uci_main.cpp || abort "the sources are not gen 7.14 (fast-forward to gen714 first)"
INSTALLED=0
if cmp -s "$PROD" "$NEW" 2>/dev/null; then
	INSTALLED=1; say "production is already g714 (a relaunch after the install): builds, gates, smoke and install are skipped"
else
	cmp -s "$PROD" "$OLD" || abort "production is neither g713m nor g714"
fi

if [ $INSTALLED = 0 ]; then
# ── 1 builds ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the builds"; stopped "the builds"
rm -rf "$PGOD"; mkdir -p "$PGOD"
OUT=chess_engine_uci_g714 PGO=gen PGO_DIR=$PGOD bash selfplay/build_uci.sh > "$W/b_gen.out" 2>&1 || { tail -5 "$W/b_gen.out" | show; abort "the training build failed"; }
"$FC" -engine cmd="$NEW" name=a option.OwnBook=false st=0.25 -engine cmd="$NEW" name=b option.OwnBook=false st=0.25 \
	-openings file=$O/openings_uho.epd format=epd order=random -srand 7140 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
np=$(ls "$PGOD" | grep -c gcda)
say "training: $(grep -E '^Games:' "$W/train.log" | tail -1) · profile files $np (want 7)"
[ "$np" -ge 7 ] || abort "the training run wrote $np profile files"
OUT=chess_engine_uci_g714 PGO=use PGO_DIR=$PGOD bash selfplay/build_uci.sh > "$W/b_use.out" 2>&1 || { tail -5 "$W/b_use.out" | show; abort "the profile build failed"; }
OUT=chess_engine_uci_g714s bash selfplay/build_uci.sh > "$W/b_plain.out" 2>&1 || { tail -5 "$W/b_plain.out" | show; abort "the plain build failed"; }
PROF=1
OUT=chess_engine_uci_op14 EXTRA_FLAGS='-DSV2_ORDER_PROBE -DSV2_RFP_VERIFY' bash selfplay/build_uci.sh > "$W/b_op.out" 2>&1 \
	|| { PROF=0; say "☠️ the probe build failed — no mechanism profile (the rest still runs)"; tail -5 "$W/b_op.out" | show; }
timeout 1800 bash "$R" build > "$W/b_so.out" 2>&1; SO=$?
say "builds done: g714 (profile), g714s, op14 $([ $PROF = 1 ] && echo ok || echo FAILED), Cython module rc $SO"

# ── 2 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the gates"; stopped "the gates"
fpx() {  # label, binary, uci line before the bench (or empty), bench arguments (or empty)
	printf '%s\nbench%s\nquit\n' "${3:-isready}" "$4" | nice -n 10 "$2" > "$W/g_$1.full" 2>&1
	grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$W/g_$1.full" | head -1 > "$W/g_$1"
}
export -f fpx; export W
K="setoption name Knobs value"
printf '%s\n' "new|$NEW||" "new13|$NEW|$K ENABLE_SINGULAR=0|" "new12|$NEW|$K ENABLE_SINGULAR=0,$G712K|" \
	"newsr|$NEW|$K SCRATCH_REUSE=2|" "newmc|$NEW|$K EVAL_MAT_CACHE=2|" "newea|$NEW|setoption name EvalArm value 1|" \
	"r1off|$NEW|$K ENABLE_SINGULAR=0,PLY1_V2=1|" "r1on|$NEW|$K PLY1_V2=1|" "plain|$PLAIN||" "a3|$NEW|$K $A3|" \
	"op|$OP||" "op13|$OP|$K ENABLE_SINGULAR=0|" "opss|$OP|$K ENABLE_STATSCORE_PROFILE=1|" \
	"g12new|$NEW|| $SETS/game12.txt 10" "g12ns|$BNS|$K $PK0| $SETS/game12.txt 10" \
	"g12n13|$NEW|$K ENABLE_SINGULAR=0| $SETS/game12.txt 10" "g12old|$OLD|| $SETS/game12.txt 10" \
	"egnew|$NEW|| $SETS/eg60.txt 10" "egns|$BNS|$K $PK0| $SETS/eg60.txt 10" \
	"egn13|$NEW|$K ENABLE_SINGULAR=0| $SETS/eg60.txt 10" "egold|$OLD|| $SETS/eg60.txt 10" |
	xargs -d '\n' -P 4 -I{} bash -c 'IFS="|" read -r l b o t <<< "$1"; fpx "$l" "$b" "$o" "$t"' _ {}
g() { cat "$W/g_$1" 2>/dev/null; }
say "new: default [$(g new)] · ENABLE_SINGULAR=0 [$(g new13)] · + gen 7.12's switches [$(g new12)] · SCRATCH_REUSE=2 [$(g newsr)] · EVAL_MAT_CACHE=2 [$(g newmc)] · EvalArm 1 [$(g newea)]"
grep -h 'singular:' "$W/g_new.full" | head -1 | show
say "R1 after the merge: PLY1_V2=1 with singular off [$(g r1off)] (want gen 7.13) · with it on [$(g r1on)] (registered: = default)"
say "plain [$(g plain)] · a3 on g714 [$(g a3)] (new fingerprint) · probe: default [$(g op)] · singular off [$(g op13)] · statScore profile [$(g opss)]"
[ "$(g new)" = "$G714FP" ] || abort "the new default bench is not the package's"
[ "$(g new13)" = "$G713FP" ] || abort "ENABLE_SINGULAR=0 does not restore gen 7.13"
[ "$(g new12)" = "$G712FP" ] || abort "gen 7.12's switches do not give gen 7.12"
for x in newsr newmc newea plain; do [ "$(g $x)" = "$(g new)" ] || abort "$x moved the search"; done
[ "$(g r1off)" = "$G713FP" ] || abort "the ply-1 port no longer equals the old branch after the merge"
[ "$(g r1on)" = "$(g new)" ] || say "☠️ PLY1_V2=1 with singular on differs from the default: a note for R2, not a stop (the port is off)"
[ $PROF = 1 ] && { [ "$(g op)" = "$G714FP" ] && [ "$(g op13)" = "$G713FP" ] && [ "$(g opss)" = "$G714FP" ] || { PROF=0; say "☠️ the probe build moves the search — no mechanism profile"; }; }
for s in g12:game12 eg:eg60; do
	p=${s%%:*}; n=${s#*:}
	say "$n at depth 10: new [$(g ${p}new)] · ns + pk0 [$(g ${p}ns)] · new, singular off [$(g ${p}n13)] · old [$(g ${p}old)]"
	[ -n "$(g ${p}new)" ] && [ "$(g ${p}new)" = "$(g ${p}ns)" ] || abort "$n: the new build differs from the build that played"
	[ -n "$(g ${p}n13)" ] && [ "$(g ${p}n13)" = "$(g ${p}old)" ] || abort "$n: singular off differs from gen 7.13"
done
[ "$(id "$NEW")" = "$IDNEW" ] || abort "the id line is [$(id "$NEW")]"
say "id: $(id "$NEW")"
if [ $SO = 0 ]; then
	timeout 1800 bash "$R" wac q360_so V2_PRESET=shipped > "$W/wac_so.out" 2>&1
	say "the Cython module's WAC (want 250 / 20978963): $(grep -E '^SOLVED|^NODES' "$W/wac_so.out" | tr '\n' ' ')"
	grep -q 'Solved 250/300' "$W/wac_so.out" && grep -q 'NODES: 20978963' "$W/wac_so.out" || say "☠️ the Cython module is not gen 7.14 (the UI): fix by hand"
else
	say "☠️ the Cython module did not build (rc $SO; the UI has no engine until it is rebuilt): $(tail -3 "$W/b_so.out" | tr '\n' ' ')"
fi

# ── 3 pinned bench x8, four arms rotating ────────────────────────────────────────────────────────────────────────────────
PIN=$W/pinned_$RUN.txt; : > "$PIN"
declare -A BIN=([old]="$OLD" [new]="$NEW" [plain]="$PLAIN" [a3]="$NEW")
declare -A KN=([old]="" [new]="" [plain]="" [a3]="$A3")
ARMS=(old new plain a3)
bt() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $1, $9}' | sort; }   # "r3 new bench: solved S/300 nodes N time T ms nps X"
bn() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $12}' | med; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
say "pinned bench x8 on core 5, rotating (this launch's rounds only: $PIN)"
for r in $(seq 1 8); do
	quiet_wait "pinned round $r"; stopped "pinned round $r"
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for i in 0 1 2 3; do
		a=${ARMS[$(( (i + r) % 4 ))]}
		out=$(printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[$a]}" | taskset -c 5 "${BIN[$a]}" 2>/dev/null | grep '^bench')
		echo "r$r $a $out" >> "$PIN"; echo "[q360]   r$r $a $out"
	done
done
for p in "new old" "new plain" "plain old" "a3 new"; do
	set -- $p
	say "$1 / $2 time $(ratio $1 $2) (faster in $(join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}') of $(bt $1 | wc -l))"
done
say "median nps: old $(bn old) · new $(bn new) · plain $(bn plain) · a3 $(bn a3) (the bench nodes: old 20,379,868, new 20,978,963)"
TR=$(ratio a3 new)

# ── 4 smoke match ────────────────────────────────────────────────────────────────────────────────────────────────────────
while :; do
	quiet_wait "the smoke match"; stopped "the smoke match"
	rm -f "$W/smoke.pgn"; guard
	nice -n 5 "$FC" -engine "cmd=$NEW" name=new option.OwnBook=false tc=10+0.1 timemargin=250 \
		-engine "cmd=$OLD" name=old option.OwnBook=false tc=10+0.1 timemargin=250 \
		$COMMON -srand 714 -rounds 20 -games 2 -pgnout file=$W/smoke.pgn notation=san nodes=true append=false > "$W/smoke.log" 2>&1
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
if cmp -s "$PROD" "$NEW" && [ "$f" = "$G714FP" ]; then
	say "INSTALLED: production == chess_engine_uci_g714 (gen 7.14), bench [$f]; backup chess_engine_uci_g713m"
else
	cp "$OLD" "$PROD"; abort "the installed copy failed its check [$f] — the old build was put back"
fi
else
	PROF=1; [ -x "$OP" ] || PROF=0
	TR=$(awk '/ a3 \/ new time / { v = $8 } END { print v }' /mnt/e/chess_data/q360.log 2>/dev/null)   # "[q360] date time a3 / new time R ..."
fi

# ── 6 the mechanism profile ──────────────────────────────────────────────────────────────────────────────────────────────
NAMES=(--name "ENABLE_SINGULAR=1=gen 7.14" --name "ENABLE_SINGULAR=0=gen 7.13")
if [ $PROF = 1 ] && [ ! -s "$W/warm_summary.txt" ]; then
	quiet_wait "the profile"; stopped "the profile"
	say "COLD: bench per arm (Debug, the statScore profile on)"
	for pr in "g714|ENABLE_STATSCORE_PROFILE=1" "g713|ENABLE_SINGULAR=0,ENABLE_STATSCORE_PROFILE=1"; do
		a=${pr%%|*}; k=${pr#*|}
		printf 'setoption name Debug value true\nsetoption name Knobs value %s\nbench\nquit\n' "$k" | "$OP" > "$W/cold_$a.txt" 2>&1
		say "$a: $(grep -oE '^bench: .*' "$W/cold_$a.txt" | head -1)"
		grep -E '^\[search\] first_move_cutoff=' "$W/cold_$a.txt" | tail -1 | grep -oE 'first_move_cutoff=[0-9.]+% \([0-9/]+\)' | sed "s/^/$a /" | show
		grep -E '^\[cutoff_histogram\]' "$W/cold_$a.txt" | tail -1 | sed "s/^/$a /" | show
	done
	timeout 600 "$PY" diagnostics/_order_profile.py "$W/cold_g714.txt" "$W/cold_g713.txt" "${NAMES[@]}" > "$W/cold_summary.txt" 2>&1
	say "COLD summary:"; show < "$W/cold_summary.txt"
	while :; do
		quiet_wait "the warm profile"; stopped "the warm profile"
		say "WARM: 100 games gen 7.14 vs gen 7.13 on the probe build, 250,000 nodes a move"
		rm -rf "$W/dump"; mkdir -p "$W/dump"; t=$(date +%s); guard
		SV2_ORDER_DUMP="$W/dump" nice -n 5 "$FC" -engine "cmd=$OP" name=g714 option.OwnBook=false "option.Knobs=ENABLE_STATSCORE_PROFILE=1" nodes=250000 \
			-engine "cmd=$OP" name=g713 option.OwnBook=false "option.Knobs=ENABLE_SINGULAR=0,ENABLE_STATSCORE_PROFILE=1" nodes=250000 \
			-each tc=inf $COMMON -srand 360901 -rounds 50 -games 2 -pgnout file=$W/warm.pgn notation=san nodes=true append=false > "$W/warm.log" 2>&1
		kill $GUARD 2>/dev/null
		timed_ok && break
	done
	say "warm games: $(grep -E '^Games:' "$W/warm.log" | tail -1) · warnings $(grep -c 'have option' "$W/warm.log") · dumps $(ls "$W/dump" | wc -l) · $(( $(date +%s) - t ))s"
	timeout 600 "$PY" diagnostics/_order_profile.py "$W/dump" "${NAMES[@]}" > "$W/warm_summary.txt" 2>&1
	say "WARM summary:"; show < "$W/warm_summary.txt"
fi

# ── 7 ladders at equal work ──────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -s "$W/lad_a3.out" ]; then
	quiet_wait "the ladders"; stopped "the ladders"
	"$PY" diagnostics/uci_ladder.py --binary "$NEW" --label q360_g714 --nodes 25000,100000,249014 > "$W/lad_g714.out" 2>&1 & p1=$!
	"$PY" diagnostics/uci_ladder.py --binary "$NEW" --label q360_a3 --knobs "$A3" --nodes 25000,100000,249014 > "$W/lad_a3.out" 2>&1 & p2=$!
	wait $p1 $p2
fi
lad() { grep -hE "^$1 nodes=$2 $3 score" "$4" 2>/dev/null | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
same=1; ws=0; ss=0; w=""; s=""; miss=0
for n in 25000 100000 249014; do
	for k in WAC STS300; do
		x=$(lad q360_g714 $n $k "$W/lad_g714.out"); y=$(lad q358_pkg $n $k "$LPKG"); z=$(lad q360_a3 $n $k "$W/lad_a3.out")
		[ -n "$x" ] && [ -n "$y" ] && [ -n "$z" ] || { miss=1; continue; }
		[ "$x" = "$y" ] || same=0
		if [ $k = WAC ]; then w="$w $(printf '%+d' $((z - x)))"; ws=$((ws + z - x)); else s="$s $(printf '%+d' $((z - x)))"; ss=$((ss + z - x)); fi
	done
done
[ $miss = 1 ] && ws=-999
say "ladder: g714 = #358's pkg in every cell: $([ $same = 1 ] && [ $miss = 0 ] && echo yes || echo '☠️ NO')"
say "ladder, a3 − g714 at 25k / 100k / 249k: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss)) (STS300 resolves arm-vs-arm only to ±150)$([ $miss = 1 ] && echo ' ☠️ a ladder read is missing')"
GO_A=0; awk -v w=$ws -v t="$TR" 'BEGIN { exit !(w >= -10 && t != "" && t + 0 <= 1.03) }' && GO_A=1
say "rules: a3 → $([ $GO_A = 1 ] && echo YES || echo NO) (WAC $ws, time $TR; bars −10 / 1.03)"

# ── games: self-play legs ────────────────────────────────────────────────────────────────────────────────────────────────
T_SP=0
pre() {  # arm name, binary, knobs
	rm -f /tmp/q360_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$2" name=$1 option.OwnBook=false "option.Knobs=$3" st=0.05 restart=on \
		-engine "cmd=$2" name=g714 option.OwnBook=false st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q360_pre.engine.log level=info engine=true > /tmp/q360_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q360_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q360_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$3" /tmp/q360_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q360_pre.log && grep -qF "$3" /tmp/q360_pre.engine.log
}
selfplay_leg() {  # leg name, arm name, binary, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 bin=$3 kn=$4 tc=$5 want=$6 sb=$7 n left pairs seed f t seq=0
	say "leg $leg: $arm vs g714 at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$bin" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$bin" name=g714 option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		say "$leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
verdict() {  # leg, arm name, registered text → prints the pooled read; sets Z
	local lo hi v="unresolved"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q360] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
	lo=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	hi=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
	Z=$(awk -v l="$lo" -v h="$hi" 'BEGIN { if (l == "" || h == "" || h + 0 <= l + 0) print ""; else printf "%.2f", ((l + h) / 2) / ((h - l) / 3.92) }')
	awk -v l="$lo" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && v="a GAIN (lower bound > 0)"
	awk -v h="$hi" 'BEGIN { exit !(h != "" && h + 0 < 0) }' && v="HARMFUL (upper bound < 0)"
	say "$1: $v (95% $lo … $hi, z $Z)"
}

# ── games: the judges, node-limited (ours 250,000; SF18 1,100; SF1.1 320,000), 250 g per seed and side ───────────────────
leg_watch() {
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
		say "watchdog: $(basename "$1") unchanged for 15 min ⇒ interrupted (an engine hang)"
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
	done ) & WATCH=$!
}
s11cmd() {  # seed, side
	S11CMD=$SF1
	[ -e "$GOK" ] || return 0
	mkdir -p /tmp/q360_g
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$W/sf11_crashes_s$1_$2.log" > /tmp/q360_g/s$1_$2.sh
	chmod +x /tmp/q360_g/s$1_$2.sh; S11CMD=/tmp/q360_g/s$1_$2.sh
}
jlog() { echo "$O/${1}_q360_s$2_$3.log"; }
jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
row() { grep -E '^Games:' "$3" 2>/dev/null | tail -1 | awk -v s=$1 -v a=$2 '{ gsub(/,/, ""); for (i = 1; i <= NF; i++) { if ($i == "Games:") n = $(i+1); if ($i == "Wins:") w = $(i+1); if ($i == "Losses:") l = $(i+1); if ($i == "Draws:") d = $(i+1) } if (n == 250) print s, a, n, w, l, d }'; }
cmpr() {  # arm, control, rows file, label
	awk -v A=$1 -v B=$2 -v lab="$4" '
		{ if ($2 == A) { hA[$1] = 1; nA[$1] = $3; wA[$1] = $4; dA[$1] = $6 } if ($2 == B) { hB[$1] = 1; nB[$1] = $3; wB[$1] = $4; dB[$1] = $6 } }
		END {
			for (k in hA) if (hB[k]) { na += nA[k]; wa += wA[k]; da += dA[k]; nb += nB[k]; wb += wB[k]; db += dB[k]; seeds++ }
			if (na == 0 || nb == 0) { printf "  %s %-5s - %-5s: no shared seeds\n", lab, A, B; exit }
			sa = (wa + da / 2) / na; va = ((wa + da / 4) / na - sa * sa) / na
			sb = (wb + db / 2) / nb; vb = ((wb + db / 4) / nb - sb * sb) / nb
			d = sa - sb; se = sqrt(va + vb)
			printf "  %s %-5s - %-5s (%d seeds, %d / %d games): %.1f%% vs %.1f%%  %+.2f pp  ± %.2f (95%%)  z %+.2f\n", lab, A, B, seeds, na, nb, 100 * sa, 100 * sb, 100 * d, 196 * se, d / se
		}' $3
}
judges() {  # arm name, binary, knobs, SF18 seed base, SF1.1 seed base
	local arm=$1 bin=$2 kn=$3 b18=$4 b11=$5 L j seed a k opp f t
	say "the judges for $arm"
	for L in g18:1:ctl g18:1:arm s11:1:arm s11:1:ctl g18:2:arm g18:2:ctl s11:2:ctl s11:2:arm g18:3:ctl g18:3:arm s11:3:arm s11:3:ctl; do
		IFS=: read -r j seed a <<< "$L"
		[ $j = g18 ] && seed=$((b18 + seed)) || seed=$((b11 + seed))
		k=""; [ $a = arm ] && { a=$arm; k="option.Knobs=$kn"; }
		while ! jdone $j $seed $a; do
			quiet_wait "judge $j $seed $a"; stopped "judge $j $seed $a"
			case $j in
				g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
				s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
			esac
			f=$(jlog $j $seed $a); : > "$f"; guard; leg_watch "$f"; t=$(date +%s)
			nice -n 5 "$FC" -engine "cmd=$bin" name=ours option.OwnBook=false ${k:+"$k"} nodes=250000 "${opp[@]}" \
				-each tc=inf $COMMON -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
			kill $WATCH $GUARD 2>/dev/null
			say "$j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s"
			timed_ok && break   # an incomplete leg without a hold is an engine fault: it is not replayed, and its seed is left out
		done
	done
	for j in g18 s11; do
		for s in 1 2 3; do for a in ctl $arm; do
			seed=$([ $j = g18 ] && echo $((b18 + s)) || echo $((b11 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > "$W/j_${arm}_$j.txt"
	done
	cat "$W/j_${arm}_g18.txt" "$W/j_${arm}_s11.txt" > "$W/j_${arm}_all.txt"
	echo "[q360] judges for $arm (seed side games W L D; ctl = gen 7.14 on the same binary):"; { sed 's/^/SF18 /' "$W/j_${arm}_g18.txt"; sed 's/^/SF1.1 /' "$W/j_${arm}_s11.txt"; } | show
	{ cmpr $arm ctl "$W/j_${arm}_all.txt" "POOLED"; cmpr $arm ctl "$W/j_${arm}_g18.txt" "SF18  "; cmpr $arm ctl "$W/j_${arm}_s11.txt" "SF1.1 "; } | show
}

# ── 8 history credit in the interior, on gen 7.14 ────────────────────────────────────────────────────────────────────────
if [ $GO_A = 1 ]; then
	pre a3 "$NEW" "$A3" || abort "preflight failed (a3)"
	selfplay_leg A a3 "$NEW" "$A3" 10+0.1 4000 360001
	verdict A a3 "centre +3, band −8 … +14"
	if awk -v z="$Z" 'BEGIN { exit !(z != "" && z + 0 > -1) }'; then
		say "A: not harmful (z $Z > −1): the judges"
		judges a3 "$NEW" "$A3" 360310 360410
	else
		say "A: z $Z ≤ −1 or unread: no judges, parked again"
	fi
fi
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 360 DONE"
