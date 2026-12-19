#!/bin/bash
# 2026-12-19 (written ~18:50 while #357 ran), queue #358: GEN 7.13's READINGS, then THE SINGULAR PACKAGE. Waits for #357 to end
# and a quiet box. Plan: dev_notes/active/RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md section 5 (steps 1 and 3a), design:
# S5-SINGULAR-ISOLATION-DESIGN-2026-12-17.md sections 6-9.
#  A  Readings on production's code, fixed depth, nothing timed (they run side by side):
#     R0 the root counters (pre-search share, where winners come from, razored-then-played) on WAC, STS300, the quiet corpus and
#        the game set, depth 10: #227's reading repeated on gen 7.13. Uses the Cython module as it is (gate: its WAC bench).
#     S1 a per-function instruction profile (cachegrind, game12 at depth 10), as #258 made for gen 7.5. The copy is built from
#        the profile that E:\chess_data\pgo_check recorded, under the SAME output name, so the profile is really read.
#  B  Fixed-depth benches on the node-savers build (wt_node_savers, "ns" / "nsc" = with counters; both checked 12-19):
#     pk  = node TT + singular ISO 15, margin 12, multi-cut and negative extension (bench 251 / 20,690,433)
#     pk0 = the same WITHOUT node TT, because node TT alone read -9.0 (95% -20.7 ... +2.6) in #356
#     c4 / c4k1 / c4k2 = combo4 alone, with losing checks reduced (1), and also skipped (2)
#  C  The package's screen: pinned time x7 against base, the equal-work ladder. Then the ladder for k1, c4, c4k1 (record only).
#  D  Games at 10+0.1 UHO: leg P, the package vs gen 7.13, 4,000 g, seeds 358001+. If #357's hp + cap bundle gained, its
#     40+0.4 leg (G, 1,000 g, seeds 358301+, on #357's binary) plays first.
# REGISTERED (12-19 ~18:50, before any run):
#   A: pre-search share WAC 30 ... 42%, the other sets 15 ... 26%; played move razored at some iteration 50 ... 80%.
#   B: pk0 makes 85 ... 95% of pk's singular tests; its nodes are within 3% of pk's. c4 +18 ... +32% nodes vs base; c4k1 5 ... 14%
#      under c4.
#   C: package time / base 0.99 ... 1.06, WAC sum -8 ... +8. Ladder WAC sums: c4 +8 ... +25, k1 -15 ... 0, c4k1 0 ... +20.
#   D: P centre +6, band -8 ... +20. G centre +9, band -8 ... +24.
# RULES: the package is pk0, unless it makes under 70% of pk's tests (then pk). It plays unless solved < 246, WAC sum < -10 or
#   time / base > 1.10. c4k1 goes to games in a later queue if its WAC sum is >= +6 and no more than 8 under c4's. A gain (95%
#   lower bound > 0) goes to 40+0.4 and the judges in a later queue, then to the owner. Nothing here ships or installs.
# HOLDS: gaming.pause or q358.pause before each stage, each pinned round and each games chunk (a guard interrupts running games
#   within ~15 s; finished games are kept). Stop: touch /mnt/e/chess_data/q358.stop. Never edit this file or its binaries while
#   it waits or runs. The live engine sources must not change until "profile copy built". Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
WT="/mnt/e/chess_data/wt_node_savers/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
PROD="$ND/build_uci/chess_engine_uci"
B="$WT/build_uci/ns"
BC="$WT/build_uci/nsc"
B5="$ND/build_uci/chess_engine_uci_s5"
PROF="$ND/build_uci/chess_engine_uci_g713prof"
PGOD=/mnt/e/chess_data/pgo_check/prof
G12=/mnt/e/chess_data/sv2_speed/game12.txt
GAMECSV=/mnt/e/chess_data/r1a/game_v2_stratum.csv
W=/mnt/e/chess_data/q358
GW=/mnt/e/chess_data/r358
L348=/mnt/e/chess_data/q348.log
L357=/mnt/e/chess_data/q357.log
STOP=/mnt/e/chess_data/q358.stop
PAUSE=/mnt/e/chess_data/q358.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G713FP="solved 254/300 nodes 20379868"
PKFP="solved 251/300 nodes 20690433"
PK0="ENABLE_SINGULAR=1,SINGULAR_ISO=15,SINGULAR_MARGIN=12,SINGULAR_REST=3"
PK="ENABLE_NODE_TT=1,$PK0"
C4="CHECK_EXT_FORM=4,SV2_SINGLE_REPLY_EXT=1,SV2_NULL_THREAT=1"
K1="CHECK_LOSING_LMR=1"
BUN="ENABLE_HIST_PRUNE=1,HIST_PRUNE_FORM=1,HIST_PRUNE_COEF=3000,CAPHIST_QUIET_MALUS=1,CAPTURE_HIST_VICTIM=1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q358] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q358]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 358 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 358 ABORTED"; exit 1; }
fpb() { printf 'setoption name Knobs value %s\nbench\nquit\n' "$2" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1; }
nod() { echo "$1" | grep -oE 'nodes [0-9]+' | head -1 | cut -d' ' -f2; }
pct() { awk -v a="$(nod "$1")" -v b="$(nod "$2")" 'BEGIN { if (a > 0 && b > 0) printf "%+.2f%%", 100 * (b / a - 1); else print "n/a" }'; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_35[0-7]|[p]go_check.sh" >/dev/null; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }

say "queued; waiting for #357 to finish and the box to be quiet"
until over 357 "$L357"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s); RUN=$T0
say "start (launch $RUN)"

# ── B first: the benches are also the gates. Fixed depth, four at a time ─────────────────────────────────────────────────
quiet_wait "the benches"
one() { printf 'setoption name Knobs value %s\nbench\nquit\n' "$3" | nice -n 10 "$2" 2>&1 | grep -E '^bench|singular:' | sed 's/^info string //; s/ time [0-9]* ms.*//' > "$W/b_$1.txt"; }
export -f one; export W
printf '%s\n' "prod|$PROD|" "base|$B|" "s5|$B5|" "pk|$BC|$PK" "pk0|$BC|$PK0" "pk0plain|$B|$PK0" "k1|$B|$K1" "c4|$B|$C4" "c4k1|$B|$C4,$K1" "c4k2|$B|$C4,CHECK_LOSING_LMR=2" |
	xargs -d '\n' -P 4 -I{} bash -c 'IFS="|" read -r l b k <<< "$1"; one "$l" "$b" "$k"' _ {}
rd() { grep -oE 'solved [0-9]+/300 nodes [0-9]+' "$W/b_$1.txt" | head -1; }
tests() { grep -oE 'gatepass [0-9]+' "$W/b_$1.txt" | grep -oE '[0-9]+'; }
for a in prod base s5 pk pk0 pk0plain k1 c4 c4k1 c4k2; do say "$a [$(rd $a)] ($(pct "$(rd base)" "$(rd $a)") vs base)$(grep -h 'singular:' "$W/b_$a.txt" | sed 's/^/ · /')"; done
[ "$(rd prod)" = "$G713FP" ] && [ "$(rd base)" = "$G713FP" ] && [ "$(rd s5)" = "$G713FP" ] || abort "a default bench is not gen 7.13's"
[ "$(rd pk)" = "$PKFP" ] || abort "pk is not the bench of 12-19"
[ -n "$(rd pk0)" ] && [ "$(rd pk0)" = "$(rd pk0plain)" ] && [ "$(rd pk0)" != "$(rd pk)" ] || abort "pk0 differs between the two builds, or equals pk"
tp=$(tests pk); t0=$(tests pk0)
PARM=pk0; PKN="$PK0"
awk -v a="${t0:-0}" -v b="${tp:-1}" 'BEGIN { exit !(a < 0.70 * b) }' && { PARM=pk; PKN="$PK"; }
say "singular tests: pk0 ${t0:-?} of pk's ${tp:-?} ⇒ the package is $PARM [$PKN]"

# ── A readings: fixed work, at most two Cython runs at once ──────────────────────────────────────────────────────────────
stopped "the readings"; quiet_wait "the readings"
if [ -s "$W/cg_annotate.txt" ]; then
	say "the profile exists: not repeated"
else
	if OUT=pgochk_match PGO=use PGO_DIR=$PGOD EXTRA_FLAGS="-g -fno-omit-frame-pointer" nice -n 10 bash selfplay/build_uci.sh > "$W/prof_build.txt" 2>&1; then
		mv build_uci/pgochk_match "$PROF"; say "profile copy built (the live sources are free to edit)"
	else
		say "☠️ the profile copy did not build, S1 is skipped (the live sources are free to edit)"; tail -3 "$W/prof_build.txt" | show; rm -f "$PROF"
	fi
fi
s1() {
	[ -s "$W/cg_annotate.txt" ] && return
	[ -x "$PROF" ] || return
	local f; f=$(fpb "$PROF" "")
	[ "$f" = "$G713FP" ] || { echo "S1 skipped: the profile copy's bench is [$f]" > "$W/s1.txt"; return; }
	printf "bench $G12 10\nquit\n" | nice -n 10 valgrind --tool=cachegrind --cache-sim=yes --branch-sim=yes --cachegrind-out-file="$W/cg.out" "$PROF" > "$W/cg_bench.txt" 2> "$W/cg.log"
	cg_annotate "$W/cg.out" > "$W/cg_annotate.txt" 2>&1
	{ grep -E 'I *refs|D1 *misses|LLd *misses|Mispred' "$W/cg.log" | sed 's/^==[0-9]*== //'; "$PY" diagnostics/_cg_by_function.py "$W/cg_annotate.txt" TOP=40; } > "$W/s1.txt" 2>&1
}
BASE="MAX_DEPTH=10 USE_OPENING_BOOK=0 PRESET=LONG_FORMAT V2_PRESET=shipped"
r0_wac() { bash "$R" wac q358_r0 V2_PRESET=shipped > "$W/wac.out" 2>&1; cp /tmp/wac_q358_r0.err "$W/wac.err"; }
r0_sts() { env $BASE bash "$R" pyrun diagnostics/sts_test.py sts300.epd q358_r0 > "$W/sts.out" 2> "$W/sts.err"; }
r0_quiet() { bash "$R" pyrun diagnostics/depth_nps_bench.py $BASE --n 100 > "$W/quiet.out" 2> "$W/quiet.err"; }
r0_game() { bash "$R" pyrun diagnostics/depth_nps_bench.py $BASE --n 100 --corpus "$GAMECSV" > "$W/game.out" 2> "$W/game.err"; }
say "readings: the root counters (two sets at a time) beside the instruction profile"
s1 & ps=$!
r0_wac & p1=$!; r0_sts & p2=$!; wait $p1 $p2
r0_quiet & p1=$!; r0_game & p2=$!; wait $p1 $p2
wait $ps
say "R0 gate, the Cython module's WAC (want 254 / 20379868): $(grep -E '^SOLVED|^NODES' "$W/wac.out" | tr '\n' ' ')"
for s in wac sts quiet game; do
	e="$W/$s.err"
	tot=$(grep -hoP '\(nodes=\K[0-9]+' "$e" | awk '{s += $1} END {print s + 0}'); pre=$(grep -E '^\[node_split\]' "$e" | tail -1 | grep -oE 'presearch=[0-9]+' | grep -oE '[0-9]+')
	say "R0 $s: nodes $tot, pre-search $(awk -v p="${pre:-0}" -v t="$tot" 'BEGIN { if (t > 0) printf "%.1f%%", 100 * p / t; else print "?" }')"
	grep -hE '^\[root_r1\]|^\[razor_audit\]|^\[aspiration\]|^\[cutoff_histogram\]' "$e" | awk '{k = $1; v[k] = $0} END {for (k in v) print v[k]}' | show
done
show < "$W/s1.txt" 2>/dev/null || say "S1: no profile"

# ── C the package's screen (timed: nothing else runs) ────────────────────────────────────────────────────────────────────
stopped "the screen"
PIN=$W/pinned_$RUN.txt; : > "$PIN"
declare -A KN=([base]="" [pkg]="$PKN" [k1]="$K1" [c4]="$C4" [c4k1]="$C4,$K1")
bench_one() {  # round, arm
	local out
	out=$(printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[$2]}" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "r$1 $2 $out" >> "$PIN"; echo "[q358]   r$1 $2 $out"
}
bt() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $1, $9}' | sort; }   # "r3 pkg bench: solved S/300 nodes N time T ms ..."
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
say "pinned bench x7 on core 5, base and the package in turn (this launch's rounds only: $PIN)"
for r in $(seq 1 7); do
	quiet_wait "pinned round $r"
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	if [ $((r % 2)) = 1 ]; then bench_one $r base; bench_one $r pkg; else bench_one $r pkg; bench_one $r base; fi
done
TR=$(join <(bt pkg) <(bt base) | awk '{print $2 / $3}' | med)
say "package / base $TR (faster in $(join <(bt pkg) <(bt base) | awk '$2 < $3 {n++} END {print n + 0}') of $(bt pkg | wc -l))"
say "equal-work ladder (base = #348's q348_h1 read = gen 7.13's fingerprint)"
lad() { grep -hE "$1 nodes=$2 $3 score" "$W"/lad_*.out "$L348" | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
declare -A WSUM
for a in pkg k1 c4 c4k1; do
	quiet_wait "the $a ladder"; stopped "the $a ladder"
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label q358_$a --knobs "${KN[$a]}" --nodes 25000,100000,249014 > "$W/lad_$a.out" 2>&1
	grep -E 'FAILED|Error' "$W/lad_$a.out" | show
	w=""; s=""; ws=0; ss=0; miss=0
	for n in 25000 100000 249014; do
		for k in WAC STS300; do
			x=$(lad q358_$a $n $k); y=$(lad q348_h1 $n $k)
			[ -n "$x" ] && [ -n "$y" ] || { miss=1; continue; }
			if [ $k = WAC ]; then w="$w $(printf '%+d' $((x - y)))"; ws=$((ws + x - y)); else s="$s $(printf '%+d' $((x - y)))"; ss=$((ss + x - y)); fi
		done
	done
	[ $miss = 1 ] && ws=-999
	WSUM[$a]=$ws
	say "ladder, $a − base at 25k / 100k / 249k: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss)) (STS300 resolves arm-vs-arm only to ±150)$([ $miss = 1 ] && echo ' ☠️ a ladder read is missing')"
done
SV=$(rd $PARM | grep -oE 'solved [0-9]+' | grep -oE '[0-9]+')
GO=0; awk -v w=${WSUM[pkg]} -v s="$SV" -v t="$TR" 'BEGIN { exit !(w >= -10 && s + 0 >= 246 && t != "" && t + 0 <= 1.10) }' && GO=1
say "rules: package → $([ $GO = 1 ] && echo YES || echo NO) (WAC ${WSUM[pkg]}, solved $SV, time $TR; bars −10 / 246 / 1.10)"
c=NO; [ "${WSUM[c4k1]}" -ge 6 ] && [ "${WSUM[c4k1]}" -ge $(( ${WSUM[c4]} - 8 )) ] && c=YES
say "rules: combo4 with losing checks reduced → games in a later queue: $c (WAC c4k1 ${WSUM[c4k1]}, c4 ${WSUM[c4]}, k1 ${WSUM[k1]})"

# ── D games against gen 7.13 ─────────────────────────────────────────────────────────────────────────────────────────────
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
pre() {  # arm name, binary, knobs
	rm -f /tmp/q358_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$2" name=$1 option.OwnBook=false "option.Knobs=$3" st=0.05 restart=on \
		-engine "cmd=$2" name=g713 option.OwnBook=false st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q358_pre.engine.log level=info engine=true > /tmp/q358_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q358_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q358_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$3" /tmp/q358_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q358_pre.log && grep -qF "$3" /tmp/q358_pre.engine.log
}
selfplay_leg() {  # leg name, arm name, binary, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 bin=$3 kn=$4 tc=$5 want=$6 sb=$7 n left pairs seed f t seq=0
	say "leg $leg: $arm vs g713 at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$bin" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$bin" name=g713 option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		say "$leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
verdict() {  # leg, arm name, registered text
	local lo hi v="unresolved"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q358] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
	lo=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	hi=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
	awk -v l="$lo" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && v="a GAIN (lower bound > 0): the next test and the judges, then the owner's yes"
	awk -v h="$hi" 'BEGIN { exit !(h != "" && h + 0 < 0) }' && v="HARMFUL (upper bound < 0)"
	say "$1: $v (95% $lo … $hi)"
}
if grep -qE '^\[q357\] [0-9-]+ [0-9:]+ H: a GAIN' "$L357"; then
	say "#357's bundle gained: its 40+0.4 leg plays first"
	pre bun "$B5" "$BUN" || abort "preflight failed (bun)"
	selfplay_leg G bun "$B5" "$BUN" 40+0.4 1000 358301
	verdict G bun "centre +9, band −8 … +24"
fi
if [ $GO = 1 ]; then
	pre $PARM "$B" "$PKN" || abort "preflight failed ($PARM)"
	selfplay_leg P $PARM "$B" "$PKN" 10+0.1 4000 358001
	verdict P $PARM "centre +6, band −8 … +20"
fi
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 358 DONE"
