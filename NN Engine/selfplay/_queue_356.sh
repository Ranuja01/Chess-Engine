#!/bin/bash
# 2026-12-18 (written ~15:40 during the owner's gaming hold, #355 paused in leg P; owner: "ok" to the plan), queue #356: THE
# OWNER'S TWO TEST POSITIONS, then S5 SINGULAR's first fair read. Waits for #355 to end and a quiet box.
#  A  Case study (memory owner-volatile-meran-test-position, owner-alien-gambit-test), on production gen 7.13:
#     the Meran (Black to move, r1bqkb1r/p2n1ppp/2p1pn2/1p6/3P4/1BN1PN2/PP3PPP/R1BQ1RK1 b kq -) and the Alien Gambit after
#     1.e4 c6 2.d4 d5 3.Nc3 dxe4 4.Nxe4 Nf6 5.Ng5 h6 6.Nxf7 (Black to move). diagnostics/_position_study.py: SF18 top 3 at d24,
#     AlphaUX by depth 10/14/18/22 book off (90 s cap each), and for the Alien line what AlphaUX plays with its book on at
#     each ply. Then 40 games from each position against SF1.1 (both colours, ours 250k nodes vs SF1.1 320k, the judges'
#     pairing; SF1.1 through sf11_guard.py).
#  B  Singular counters on the check build (chess_engine_uci_s5c, -DSV2_SING_CHECK): bench with node TT off / on, singular at
#     SINGULAR_ISO 0 / 3 / 7, the margin 2 (today) and 12 per ply: eligible, gate passes, fires, and how often the exclusion
#     search changed the caller's list (MOVEGEN-AUDIT C1).
#  C  Equal-work screen on chess_engine_uci_s5 (plain): arms nt = ENABLE_NODE_TT=1 (the control singular needs);
#     s7 = nt + ENABLE_SINGULAR=1,SINGULAR_ISO=7,SINGULAR_MARGIN=12; s3 = the same at ISO 3 (SF19's form: its learning kept);
#     s7m2 = s7 at today's margin 2 (record only). Bench nodes, pinned time x7 (this launch's rounds only), the ladder.
#  D  Games, 10+0.1 UHO, 2,000 g each vs gen 7.13 on s5: N (nt, seeds 356001+), S (the singular arm, 356101+).
# The margin 12: SF11's 2 per ply is in its internal units (PawnValueMg 128), about 16 mp per ply; SINGULAR_MARGIN is in
#   ours (pawn = 1000 mp), where 2 is 0.2% of a pawn per ply, five to eight times tighter (S5 audit D4). 12 sits in the
#   8 … 16 band the design names; a form test at one sensible value, the constant waits for tuning.
# REGISTERED (12-18 ~15:40, before any run):
#   B: with node TT on, eligible rises 1.5 … 4x (the node stores its own move); C1 changes the list in 0.05 … 1% of tests;
#      margin 12 fires on 15 … 45% of gate passes (55% at margin 2).
#   C: nt nodes −3 … +3% vs base; s7 nodes +3 … +20% vs nt; WAC − base per budget −4 … +6 for s7; time / base for nt 0.97 … 1.03.
#   D: nt centre 0, band −10 … +10. s7 centre +6, band −10 … +22.
# RULES: nt → games unless solved < 246 or WAC sum < −10. The singular arm: s7, else s3, → games unless solved < 246, WAC sum
#   < −10 or time / base > 1.15 (an extension buys nodes; games judge it at equal time). A gain (95% lower bound > 0) goes to
#   40+0.4 and the judges in a later queue, then to the owner. Nothing here ships.
# HOLDS: gaming.pause or q356.pause before each stage, each pinned round and each games chunk (a guard interrupts running
#   games within ~15 s; finished games are kept). Stop: touch /mnt/e/chess_data/q356.stop. Never edit this file, its binaries
#   or the engine sources while it waits or runs (it builds from the sources on disk at its start). Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
PROD="$ND/build_uci/chess_engine_uci"
B="$ND/build_uci/chess_engine_uci_s5"
BC="$ND/build_uci/chess_engine_uci_s5c"
W=/mnt/e/chess_data/q356
GW=/mnt/e/chess_data/r356
LOG=/mnt/e/chess_data/q356.log
L348=/mnt/e/chess_data/q348.log
L355=/mnt/e/chess_data/q355.log
STOP=/mnt/e/chess_data/q356.stop
PAUSE=/mnt/e/chess_data/q356.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G713FP="solved 254/300 nodes 20379868"
N11=320000
MERAN="r1bqkb1r/p2n1ppp/2p1pn2/1p6/3P4/1BN1PN2/PP3PPP/R1BQ1RK1 b kq - 1 1"
ALIEN="rnbqkb1r/pp2pNp1/2p2n1p/8/3P4/8/PPP2PPP/R1BQKBNR b KQkq - 0 6"
ALIEN_LINE="e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nf6 Ng5 h6 Nxf7"
NT="ENABLE_NODE_TT=1"
S7="$NT,ENABLE_SINGULAR=1,SINGULAR_ISO=7,SINGULAR_MARGIN=12"
S3="$NT,ENABLE_SINGULAR=1,SINGULAR_ISO=3,SINGULAR_MARGIN=12"
S7M2="$NT,ENABLE_SINGULAR=1,SINGULAR_ISO=7"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q356] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q356]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 356 DONE (relaunch to resume)"; exit 0; }; }
fpb() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1; }
pct() { awk -v a="$(echo "$1" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" -v b="$(echo "$2" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" 'BEGIN { if (a > 0) printf "%+.2f%%", 100 * (b / a - 1); else print "n/a" }'; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_35[0-5]" >/dev/null; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }

say "queued; waiting for #355 to end (its DONE or ABORTED line) and the box to be quiet"
until over 355 "$L355"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s); RUN=$T0
say "start (launch $RUN)"

# ── 0 builds and gates ───────────────────────────────────────────────────────────────────────────────────────────────────
fresh() { local s; [ -x "$1" ] || return 1; for s in *.cpp *.h; do [ "$1" -nt "$s" ] || return 1; done; return 0; }
quiet_wait "the builds"
fresh "$B" && say "$(basename "$B") is newer than every source: reused" || OUT=chess_engine_uci_s5 bash selfplay/build_uci.sh > "$W/build.out" 2>&1
fresh "$B" || { say "☠️ the build did not produce a fresh $(basename "$B") — QUEUE 356 ABORTED"; grep -E 'error' "$W/build.out" | head -8 | show; exit 1; }
fresh "$BC" && say "$(basename "$BC") is newer than every source: reused" || OUT=chess_engine_uci_s5c EXTRA_FLAGS='-DSV2_SING_CHECK' bash selfplay/build_uci.sh > "$W/buildc.out" 2>&1
fresh "$BC" || { say "☠️ no check build — QUEUE 356 ABORTED"; grep -E 'error' "$W/buildc.out" | head -8 | show; exit 1; }
d=$(fpb "$B" ""); c=$(fpb "$BC" ""); p=$(fpb "$PROD" "")
say "s5 default [$d] · s5c default [$c] · production [$p] (want $G713FP)"
[ "$d" = "$G713FP" ] && [ "$c" = "$G713FP" ] && [ "$p" = "$G713FP" ] || { say "☠️ a gate failed — QUEUE 356 ABORTED"; exit 1; }
declare -A KN=([base]="" [nt]="$NT" [s7]="$S7" [s3]="$S3" [s7m2]="$S7M2")
declare -A FPA
ok=1
for a in nt s7 s3 s7m2; do
	FPA[$a]=$(fpb "$B" "${KN[$a]}")
	say "$a [${KN[$a]}]: [${FPA[$a]}] ($(pct "$d" "${FPA[$a]}") vs base)"
	[ -n "${FPA[$a]}" ] && [ "${FPA[$a]}" != "$d" ] || { say "☠️ $a does not move the engine (or its bench did not finish)"; ok=0; }
done
[ "${FPA[s7]}" != "${FPA[nt]}" ] || { say "☠️ singular does not move the node-TT engine"; ok=0; }
[ $ok = 1 ] || { say "☠️ a gate failed — QUEUE 356 ABORTED"; exit 1; }

# ── A the owner's two positions (production) ─────────────────────────────────────────────────────────────────────────────
stopped "the case study"; quiet_wait "the case study"
if [ -s "$W/study_meran.txt" ] && [ -s "$W/study_alien.txt" ]; then
	say "case-study analysis ran already: not repeated"
else
	"$PY" diagnostics/_position_study.py Meran "$MERAN" --binary "$PROD" > "$W/study_meran.txt" 2>&1
	"$PY" diagnostics/_position_study.py "Alien Gambit after 6.Nxf7" "$ALIEN" --line "$ALIEN_LINE" --binary "$PROD" > "$W/study_alien.txt" 2>&1
fi
show < "$W/study_meran.txt"; show < "$W/study_alien.txt"
echo "$(echo "$MERAN" | cut -d' ' -f1-4)" > "$W/meran.epd"
echo "$(echo "$ALIEN" | cut -d' ' -f1-4)" > "$W/alien.epd"
s11cmd() {  # tag → S11CMD (SF1.1 through the crash guard when approved)
	S11CMD=$SF1
	[ -e "$GOK" ] || return 0
	mkdir -p /tmp/q356_g
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$W/sf11_crashes_$1.log" > /tmp/q356_g/$1.sh
	chmod +x /tmp/q356_g/$1.sh; S11CMD=/tmp/q356_g/$1.sh
}
for pos in meran alien; do
	f=$GW/case_$pos
	[ "$(finished $f.pgn)" -ge 40 ] && { say "case games $pos: done already"; continue; }
	quiet_wait "the $pos games"; stopped "the $pos games"
	s11cmd $pos; guard
	nice -n 5 "$FC" -engine "cmd=$PROD" name=alphaux option.OwnBook=false nodes=250000 \
		-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11 \
		-each tc=inf -openings file=$W/$pos.epd format=epd order=sequential -repeat -concurrency 3 -recover \
		-rounds 20 -games 2 -srand 356000 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null
	say "case games $pos vs SF1.1: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log)"
done
for pos in meran alien; do
	awk -v p=$pos '/^\[White /{w=$2} /^\[Result /{r=$2; n++; if (r ~ /1\/2/) d++; else if ((r ~ /"1-0/ && w ~ /alphaux/) || (r ~ /"0-1/ && w !~ /alphaux/)) { if (w ~ /alphaux/) ww++; else bw++ } else { if (w ~ /alphaux/) wl++; else bl++ } }
		END { printf "case %s: %d games · AlphaUX as White +%d -%d · as Black +%d -%d · draws %d\n", p, n, ww, wl, bw, bl, d }' $GW/case_$pos.pgn | show
done

# ── B singular counters (check build, fixed depth) ───────────────────────────────────────────────────────────────────────
stopped "the counters"; quiet_wait "the counters"
for k in "" "$NT" "ENABLE_SINGULAR=1" "$NT,ENABLE_SINGULAR=1" "$NT,ENABLE_SINGULAR=1,SINGULAR_ISO=3" "$S7M2" "$S7" "$NT,ENABLE_SINGULAR=1,SINGULAR_MARGIN=12"; do
	printf 'setoption name Knobs value %s\nbench\nquit\n' "$k" | "$BC" 2>&1 | grep -E 'bench:|singular' | sed 's/^info string //; s/time [0-9]* ms nps [0-9]*//' | sed "s/^/[q356]   [${k:-default}] /"
done

# ── C equal-work screen (plain build) ────────────────────────────────────────────────────────────────────────────────────
ARMS=(base nt s7 s3 s7m2)
declare -A SOLVED
for a in "${ARMS[@]}"; do
	bs=$(fpb "$B" "${KN[$a]}"); SOLVED[$a]=$(echo "$bs" | grep -oE 'solved [0-9]+' | grep -oE '[0-9]+')
	[ -n "${SOLVED[$a]}" ] || { say "☠️ $a's bench did not finish — QUEUE 356 ABORTED"; exit 1; }
done
PIN=$W/pinned_$RUN.txt; : > "$PIN"
bench_one() {  # round, arm
	local out
	out=$(printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[$2]}" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "r$1 $2 $out" >> "$PIN"; echo "[q356]   r$1 $2 $out"
}
bt() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $1, $9}' | sort; }   # "r3 nt bench: solved S/300 nodes N time T ms ..."
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
say "pinned bench x7 on core 5, five arms rotating (this launch's rounds only: $PIN)"
for r in $(seq 1 7); do
	quiet_wait "pinned round $r"
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for j in 0 1 2 3 4; do bench_one $r "${ARMS[$(( (r + j) % 5 ))]}"; done
done
declare -A TR
for a in nt s7 s3 s7m2; do TR[$a]=$(ratio $a base); say "$a / base ${TR[$a]} (faster in $(faster $a base) of $(bt $a | wc -l))"; done

quiet_wait "the ladder"
say "equal-work ladder (base = #348's q348_h1 read = gen 7.13's fingerprint)"
for a in nt s7 s3 s7m2; do
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label q356_$a --knobs "${KN[$a]}" --nodes 25000,100000,249014 > "$W/lad_$a.out" 2>&1
	grep -E 'score:|FAILED|Error' "$W/lad_$a.out" | sed "s/^/[q356]   /"
done
lad() { grep -hE "$1 nodes=$2 $3 score" "$LOG" "$L348" | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
declare -A WSUM
for a in nt s7 s3 s7m2; do
	w=""; s=""; ws=0; ss=0; miss=0
	for n in 25000 100000 249014; do
		x=$(lad q356_$a $n WAC); y=$(lad q348_h1 $n WAC); [ -n "$x" ] && [ -n "$y" ] || { miss=1; continue; }
		dd=$(( x - y )); w="$w $(printf '%+d' $dd)"; ws=$((ws + dd))
		x=$(lad q356_$a $n STS300); y=$(lad q348_h1 $n STS300); [ -n "$x" ] && [ -n "$y" ] || { miss=1; continue; }
		ee=$(( x - y )); s="$s $(printf '%+d' $ee)"; ss=$((ss + ee))
	done
	[ $miss = 1 ] && ws=-999
	WSUM[$a]=$ws
	say "ladder, $a − base at 25k / 100k / 249k: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss)) (STS300 resolves arm-vs-arm only to ±150)$([ $miss = 1 ] && echo ' ☠️ a ladder read is missing')"
done
go_ok() {  # arm, time bar
	awk -v w=${WSUM[$1]} -v s=${SOLVED[$1]} -v t="${TR[$1]}" -v bar=$2 'BEGIN { exit !(w >= -10 && s >= 246 && t != "" && t + 0 <= bar) }'
}
N_GO=0; go_ok nt 9 && N_GO=1
SARM=""; go_ok s7 1.15 && SARM=s7; [ -z "$SARM" ] && go_ok s3 1.15 && SARM=s3
say "rules: nt → $([ $N_GO = 1 ] && echo YES || echo NO) (WAC ${WSUM[nt]}, solved ${SOLVED[nt]}) · singular → ${SARM:-NONE} (s7 WAC ${WSUM[s7]}, solved ${SOLVED[s7]}, time ${TR[s7]}; s3 WAC ${WSUM[s3]}, solved ${SOLVED[s3]}, time ${TR[s3]}; bar 1.15)"

# ── D games against gen 7.13 ─────────────────────────────────────────────────────────────────────────────────────────────
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
pre() {  # arm name, knobs
	rm -f /tmp/q356_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$B" name=$1 option.OwnBook=false "option.Knobs=$2" st=0.05 restart=on \
		-engine "cmd=$B" name=g713 option.OwnBook=false st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q356_pre.engine.log level=info engine=true > /tmp/q356_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q356_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q356_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$2" /tmp/q356_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q356_pre.log && grep -qF "$2" /tmp/q356_pre.engine.log
}
selfplay_leg() {  # leg name, arm name, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 kn=$3 tc=$4 want=$5 sb=$6 n left pairs seed f t seq=0
	say "leg $leg: $arm vs g713 at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$B" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$B" name=g713 option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		say "$leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, arm name, registered text → prints the pooled report; sets LO / HI
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q356] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
}
verdict() {  # leg, lo, hi
	local v="unresolved"
	awk -v l="$2" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && v="a GAIN (lower bound > 0): 40+0.4 and the judges next, then the owner's yes"
	awk -v h="$3" 'BEGIN { exit !(h != "" && h + 0 < 0) }' && v="HARMFUL (upper bound < 0)"
	say "$1: $v (95% $2 … $3)"
}
if [ $N_GO = 1 ]; then
	pre nt "$NT" || { say "☠️ preflight failed (nt) — QUEUE 356 ABORTED"; exit 1; }
	selfplay_leg N nt "$NT" 10+0.1 2000 356001
	read_leg N nt "centre 0, band −10 … +10"; verdict N "$LO" "$HI"
fi
if [ -n "$SARM" ]; then
	pre $SARM "${KN[$SARM]}" || { say "☠️ preflight failed ($SARM) — QUEUE 356 ABORTED"; exit 1; }
	selfplay_leg S $SARM "${KN[$SARM]}" 10+0.1 2000 356101
	read_leg S $SARM "centre +6, band −10 … +22"; verdict S "$LO" "$HI"
fi
say "knobs: nt [$NT] · s7 [$S7] · s3 [$S3] · s7m2 [$S7M2]"
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 356 DONE"
