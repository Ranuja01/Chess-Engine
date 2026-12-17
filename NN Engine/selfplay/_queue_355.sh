#!/bin/bash
# 2026-12-17 (written ~12:45 while #353 played; owner: "yes go ahead with item 1"), queue #355: THE HISTORY PROGRAM'S H3 / H4
# SCREEN AND GAMES on gen 7.13 (dev_notes/active/S3-HISTORY-PROGRAM-2026-12-12.md §13). Waits for #353 to end and a quiet box.
# Base = gen 7.13, the production default (no knobs). Arms (knobs new 12-17, default off and byte-identical):
#   hp   = ENABLE_HIST_PRUNE=1,HIST_PRUNE_FORM=1,HIST_PRUNE_COEF=3000: a late quiet whose summed history (butterfly + 1- and 2-ply
#          continuation, the statScore's terms) is below −3000 × rd is pruned at rd 1-4. 3000 = Stockfish's −4107 × depth scaled by
#          the tables' range (three ±16,384 tables against SF's two ±30,000 and one ±8,192, about 6% of the range per ply).
#   hpx  = hp + ENABLE_LMP_HIST_EXEMPT=1,LMP_HIST_EXEMPT=12000: the pair (prune the condemned quiets, spare the proven ones from
#          late-move pruning; memory guard-rescues-aggression: test the pair, not the parts). 12000 ≈ the summed history's warm
#          P97.5 (12,636 in #353's profile).
#   cap  = CAPHIST_QUIET_MALUS=1,CAPTURE_HIST_VICTIM=1: G1 (a quiet cut penalises the captures searched before it) + G2 (capture
#          history keyed by attacker and victim; its table now ages per search like the others).
#   lmp1 = LMP_BASE=1: late-move pruning one move earlier at every depth (thresholds 2 / 5 / 10 / 17 / 26 against 3 / 6 / 11 /
#          18 / 27), since #353's profile found the late movers safer under gen 7.13.
#   Screen-only, bench nodes for the record: hpb (ENABLE_HIST_PRUNE=1 in the old butterfly form, COEF 512, on today's tables),
#   cmal (CAPHIST_QUIET_MALUS=1 alone), cvic (CAPTURE_HIST_VICTIM=1 alone).
# Builds: plain chess_engine_uci_h3 (the games); probe chess_engine_uci_h3v (-DSV2_MOVE_PROBE -DSV2_RFP_VERIFY: prunes by rule and
#   depth, the late movers; falls back to -DSV2_RFP_VERIFY alone if the pair does not build); chess_engine_uci_h3asan (ASan).
#  1 gates: h3 default == production == gen 7.13 254 / 20,379,868; HIST_PRUNE_FORM=1 alone and CAPHIST_QUIET_MALUS=0 == default (a
#    form knob without its switch is inert); every arm and screen-only part moves the engine; ASan on base, hpx and cap clean.
#  2 per arm: bench solved / nodes, first-move cutoffs, prunes by rule and depth, late movers; pinned time x7 rotating (base +
#    four arms); the equal-work ladder (base = #348's q348_h1 read, the same search: gen 7.13's fingerprint).
# REGISTERED (12-17, before any build):
#   hp  : nodes −3 … −12%; time / base 0.90 … 1.00; WAC − base −5 … +5 per budget; history prunes 5 … 50% of the LMP prunes, at
#         every rd 1-4; first-move cutoffs ±0.3. Games (as hpx).
#   hpx : nodes vs hp +0 … +4%. Games: centre +6, band −8 … +20.
#   cap : nodes −1 … −6%; time 0.95 … 1.01; first-move cutoffs +0 … +0.6; WAC −5 … +5. Games: centre +3, band −8 … +14.
#   lmp1: nodes −2 … −6%; time 0.95 … 1.00; WAC −6 … +2. Games: centre +3, band −9 … +15.
#   hpb : moves the engine now (it was inert before the malus); nodes −1 … −8%.
# RULES: hpx → games unless WAC sum < −10, solved < 246 or time / base > 1.02 (a pruning pair must not be slower); if hpx fails and
#   hp passes, hp plays in its place. cap → games unless WAC sum < −10, solved < 246 or time > 1.05. lmp1 → games unless WAC sum
#   < −10, solved < 246 or time > 1.02. Legs, 10+0.1 UHO, 2,000 g each vs gen 7.13 on the h3 binary: P (the pruning arm, seeds
#   355001+), C (cap, 355101+), L (lmp1, 355201+). A gain (95% lower bound > 0) is read at 40+0.4 and by the judges in a later
#   queue, and ships only with the owner's yes.
# HOLDS: gaming.pause or q355.pause before the builds, each pinned round, the ladder and each games chunk (a guard interrupts
#   running games within ~15 s; finished games are kept). Stop: touch /mnt/e/chess_data/q355.stop. Never edit this file or its
#   binaries while it runs. Resume by relaunching: builds are reused when newer than every source, finished chunks count.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
PROD="$ND/build_uci/chess_engine_uci"
B="$ND/build_uci/chess_engine_uci_h3"
V="$ND/build_uci/chess_engine_uci_h3v"
A="$ND/build_uci/chess_engine_uci_h3asan"
W=/mnt/e/chess_data/q355
GW=/mnt/e/chess_data/r355
LOG=/mnt/e/chess_data/q355.log
L348=/mnt/e/chess_data/q348.log
L353=/mnt/e/chess_data/q353.log
STOP=/mnt/e/chess_data/q355.stop
PAUSE=/mnt/e/chess_data/q355.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G713FP="solved 254/300 nodes 20379868"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q355] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q355]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 355 DONE (relaunch to resume)"; exit 0; }; }
fpb() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1; }
fp() { fpb "$B" "$1"; }
pct() { awk -v a="$(echo "$1" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" -v b="$(echo "$2" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" 'BEGIN { if (a > 0) printf "%+.2f%%", 100 * (b / a - 1); else print "n/a" }'; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_35[0-4]" >/dev/null; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }

say "queued; waiting for #353 to end (its DONE or ABORTED line) and the box to be quiet"
until over 353 "$L353"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
say "start"

# ── 1 builds and gates ───────────────────────────────────────────────────────────────────────────────────────────────────
fresh() { local s; [ -x "$1" ] || return 1; for s in *.cpp *.h; do [ "$1" -nt "$s" ] || return 1; done; return 0; }
quiet_wait "the builds"
fresh "$B" && say "$(basename "$B") is newer than every source: reused" || OUT=chess_engine_uci_h3 bash selfplay/build_uci.sh > "$W/build.out" 2>&1
fresh "$B" || { say "☠️ the build did not produce a fresh $(basename "$B") (a compile error in the 12-17 code?) — QUEUE 355 ABORTED"; grep -E 'error' "$W/build.out" | head -8 | show; exit 1; }
PROBE_MOVE=1
fresh "$V" && say "$(basename "$V") is newer than every source: reused" || OUT=chess_engine_uci_h3v EXTRA_FLAGS='-DSV2_MOVE_PROBE -DSV2_RFP_VERIFY' bash selfplay/build_uci.sh > "$W/buildv.out" 2>&1
if ! fresh "$V"; then
	PROBE_MOVE=0; say "⚠️ the probe pair did not build; the late-mover probe alone (no prune counts by rule)"; grep -E 'error' "$W/buildv.out" | head -4 | show
	OUT=chess_engine_uci_h3v EXTRA_FLAGS='-DSV2_RFP_VERIFY' bash selfplay/build_uci.sh > "$W/buildv2.out" 2>&1
	fresh "$V" || { say "☠️ no probe build — QUEUE 355 ABORTED"; exit 1; }
fi
fresh "$A" && say "$(basename "$A") is newer than every source: reused" || HARDEN=1 OUT=chess_engine_uci_h3asan EXTRA_FLAGS='-fsanitize=address -fno-omit-frame-pointer -g' bash selfplay/build_uci.sh > "$W/builda.out" 2>&1
ASAN=1; fresh "$A" || { ASAN=0; say "⚠️ the ASan build failed (a toolchain matter, not the engine's): the ASan gate is skipped"; tail -5 "$W/builda.out" | show; }

HP="ENABLE_HIST_PRUNE=1,HIST_PRUNE_FORM=1,HIST_PRUNE_COEF=3000"
HPX="$HP,ENABLE_LMP_HIST_EXEMPT=1,LMP_HIST_EXEMPT=12000"
CAP="CAPHIST_QUIET_MALUS=1,CAPTURE_HIST_VICTIM=1"
LMP1="LMP_BASE=1"
declare -A KN=([base]="" [hp]="$HP" [hpx]="$HPX" [cap]="$CAP" [lmp1]="$LMP1" [hpb]="ENABLE_HIST_PRUNE=1" [cmal]="CAPHIST_QUIET_MALUS=1" [cvic]="CAPTURE_HIST_VICTIM=1")
d=$(fp ""); p=$(fpb "$PROD" ""); f1=$(fp "HIST_PRUNE_FORM=1"); m0=$(fp "CAPHIST_QUIET_MALUS=0")
say "h3 default [$d] · production [$p] (want $G713FP) · HIST_PRUNE_FORM=1 alone [$f1] · CAPHIST_QUIET_MALUS=0 [$m0] (both == default)"
ok=1
[ "$d" = "$G713FP" ] && [ "$p" = "$d" ] && [ "$f1" = "$d" ] && [ "$m0" = "$d" ] || ok=0
declare -A FPA
for a in hp hpx cap lmp1 hpb cmal cvic; do
	FPA[$a]=$(fp "${KN[$a]}")
	say "$a [${KN[$a]}]: [${FPA[$a]}] ($(pct "$d" "${FPA[$a]}") vs base)"
	if [ -z "${FPA[$a]}" ] || [ "${FPA[$a]}" = "$d" ]; then
		case $a in
			hpb|cmal|cvic) say "⚠️ $a (screen-only, for the record) does not move the engine or did not finish" ;;
			*) say "☠️ $a does not move the engine (or its bench did not finish)"; ok=0 ;;
		esac
	fi
done
# the exemption's threshold sits near the warm P97.5; cold tables rarely reach it, so an unmoved bench is a note, not a failure
[ "${FPA[hp]}" != "${FPA[hpx]}" ] || say "⚠️ the LMP exemption does not move hp in the cold bench (its threshold is a warm-table value); hpx plays as written"
[ $ok = 1 ] || { say "☠️ a gate failed — QUEUE 355 ABORTED"; exit 1; }

asan() {  # arm, knobs → sets NE (reports) and BS (the bench line, empty if it did not finish)
	printf 'setoption name Knobs value %s\nbench\nquit\n' "$2" | ASAN_OPTIONS=detect_leaks=0 timeout 2400 "$A" > "$W/asan_$1.txt" 2>&1
	NE=$(grep -c 'ERROR: AddressSanitizer' "$W/asan_$1.txt"); BS=$(grep -oE 'solved [0-9]+/300 nodes [0-9]+' "$W/asan_$1.txt" | head -1)
	say "ASan bench $1: [$BS] · reports $NE"
}
if [ $ASAN = 1 ]; then
	asan base ""
	if [ "$NE" != 0 ] || [ -z "$BS" ]; then
		say "☠️ ASan: a report (or no finished bench) in the BASE, production's search — not the new code's; the arms' ASan runs are skipped (report to the owner)"
		grep -A12 'ERROR: AddressSanitizer' "$W/asan_base.txt" | head -20 | show
	else
		for a in hpx cap; do
			asan $a "${KN[$a]}"
			[ "$NE" = 0 ] && [ -n "$BS" ] || { say "☠️ ASan: a report or an unfinished bench in $a with a clean base — QUEUE 355 ABORTED"; grep -A12 'ERROR: AddressSanitizer' "$W/asan_$a.txt" | head -20 | show; exit 1; }
		done
	fi
fi

# ── 2 reads per arm ──────────────────────────────────────────────────────────────────────────────────────────────────────
ARMS=(base hp hpx cap lmp1)
declare -A SOLVED
for a in "${ARMS[@]}"; do
	printf 'setoption name Debug value true\nsetoption name Knobs value %s\nbench\nquit\n' "${KN[$a]}" | "$B" > "$W/bench_$a.txt" 2>&1
	bs=$(grep -oE 'solved [0-9]+/300 nodes [0-9]+' "$W/bench_$a.txt" | head -1); SOLVED[$a]=$(echo "$bs" | grep -oE 'solved [0-9]+' | grep -oE '[0-9]+')
	fm=$(grep -E '^\[search\] first_move_cutoff=' "$W/bench_$a.txt" | tail -1 | grep -oE 'first_move_cutoff=[0-9.]+%')
	say "$a: bench [$bs] ($(pct "$G713FP" "$bs") vs base) · $fm"
	printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[$a]}" | "$V" 2>&1 | grep -E 'lmr class|lmp band|sv2probe scored' | sed 's/^info string //' > "$W/probe_$a.txt"
	sed "s/^/[q355]   $a /" "$W/probe_$a.txt"
done
for a in "${ARMS[@]}"; do [ -n "${SOLVED[$a]}" ] || { say "☠️ $a's bench did not finish — QUEUE 355 ABORTED"; exit 1; }; done
rate() { grep -E "^$2:" "$W/probe_$1.txt" | grep -oE '\([0-9.]+%\)' | head -1 | tr -d '()%'; }
for a in hp hpx cap lmp1; do
	say "late movers $a vs base (raised-alpha %): lmp band improving $(rate $a 'lmp band improving') vs $(rate base 'lmp band improving') · not improving $(rate $a 'lmp band not improving') vs $(rate base 'lmp band not improving') · reduced, improving $(rate $a 'lmr class improving') vs $(rate base 'lmr class improving') · reduced, not improving $(rate $a 'lmr class not improving') vs $(rate base 'lmr class not improving')"
done
if [ $PROBE_MOVE = 1 ]; then
	prunes() { grep -oE "$2 [0-9]+ [0-9]+ [0-9]+ [0-9]+" "$W/probe_$1.txt" | head -1 | cut -d' ' -f2-; }
	for a in "${ARMS[@]}"; do say "prunes by rd [1 2 3 4+] $a: lmp [$(prunes $a lmp)] · hist [$(prunes $a hist)] · fut [$(prunes $a fut)]"; done
fi

bench_one() {  # round, arm
	local out
	out=$(printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[$2]}" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q355]   r$1 $2 $out"
}
bt() { grep -E "^\[q355\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
say "pinned bench x7 on core 5, five arms rotating"
for r in $(seq 1 7); do
	quiet_wait "pinned round $r"
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for j in 0 1 2 3 4; do bench_one $r "${ARMS[$(( (r + j) % 5 ))]}"; done
done
for a in "${ARMS[@]}"; do say "median $a: $(bt $a | awk '{print $2}' | med) ms over $(bt $a | wc -l) runs"; done
declare -A TR
for a in hp hpx cap lmp1; do TR[$a]=$(ratio $a base); say "$a / base ${TR[$a]} (faster in $(faster $a base) of 7)"; done

quiet_wait "the ladder"
say "equal-work ladder for the four arms (base = #348's q348_h1 read: h1's knobs on h1's binary = gen 7.13's fingerprint)"
for a in hp hpx cap lmp1; do
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label q355_$a --knobs "${KN[$a]}" --nodes 25000,100000,249014 > "$W/lad_$a.out" 2>&1
	grep -E 'score:|FAILED|Error' "$W/lad_$a.out" | sed "s/^/[q355]   /"
done
lad() { grep -hE "$1 nodes=$2 $3 score" "$LOG" "$L348" | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
declare -A WSUM
for a in hp hpx cap lmp1; do
	w=""; s=""; ws=0; ss=0; miss=0
	for n in 25000 100000 249014; do
		x=$(lad q355_$a $n WAC); y=$(lad q348_h1 $n WAC); [ -n "$x" ] && [ -n "$y" ] || { miss=1; continue; }
		dd=$(( x - y )); w="$w $(printf '%+d' $dd)"; ws=$((ws + dd))
		x=$(lad q355_$a $n STS300); y=$(lad q348_h1 $n STS300); [ -n "$x" ] && [ -n "$y" ] || { miss=1; continue; }
		ee=$(( x - y )); s="$s $(printf '%+d' $ee)"; ss=$((ss + ee))
	done
	[ $miss = 1 ] && ws=-999
	WSUM[$a]=$ws
	say "ladder, $a − base at 25k / 100k / 249k: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss)) (STS300 resolves arm-vs-arm only to ±150)$([ $miss = 1 ] && echo ' ☠️ a ladder read is missing')"
done

go_ok() {  # arm, time bar
	awk -v w=${WSUM[$1]} -v s=${SOLVED[$1]} -v t="${TR[$1]}" -v bar=$2 'BEGIN { exit !(w >= -10 && s >= 246 && t != "" && t + 0 <= bar) }'
}
PARM=""; go_ok hpx 1.02 && PARM=hpx; [ -z "$PARM" ] && go_ok hp 1.02 && PARM=hp
C_GO=0; go_ok cap 1.05 && C_GO=1
L_GO=0; go_ok lmp1 1.02 && L_GO=1
say "rules: pruning pair → games: ${PARM:-NONE} (hpx WAC ${WSUM[hpx]}, solved ${SOLVED[hpx]}, time ${TR[hpx]}; hp WAC ${WSUM[hp]}, solved ${SOLVED[hp]}, time ${TR[hp]}; bar 1.02) · cap → $([ $C_GO = 1 ] && echo YES || echo NO) (WAC ${WSUM[cap]}, solved ${SOLVED[cap]}, time ${TR[cap]} ≤ 1.05) · lmp1 → $([ $L_GO = 1 ] && echo YES || echo NO) (WAC ${WSUM[lmp1]}, solved ${SOLVED[lmp1]}, time ${TR[lmp1]} ≤ 1.02)"

# ── 3 games against gen 7.13 ─────────────────────────────────────────────────────────────────────────────────────────────
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
T_SP=0
pre() {  # arm name, knobs
	rm -f /tmp/q355_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$B" name=$1 option.OwnBook=false "option.Knobs=$2" st=0.05 restart=on \
		-engine "cmd=$B" name=g713 option.OwnBook=false st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q355_pre.engine.log level=info engine=true > /tmp/q355_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q355_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q355_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$2" /tmp/q355_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q355_pre.log && grep -qF "$2" /tmp/q355_pre.engine.log
}
selfplay_leg() {  # leg name, arm name, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 kn=$3 tc=$4 want=$5 sb=$6 n left pairs seed f t seq=0
	say "leg $leg: $arm vs g713 at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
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
	echo "[q355] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
}
verdict() {  # leg, lo, hi
	local v="unresolved"
	awk -v l="$2" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && v="a GAIN (lower bound > 0): 40+0.4 and the judges next, then the owner's yes"
	awk -v h="$3" 'BEGIN { exit !(h != "" && h + 0 < 0) }' && v="HARMFUL (upper bound < 0)"
	say "$1: $v (95% $2 … $3)"
}
if [ -n "$PARM" ]; then
	pre $PARM "${KN[$PARM]}" || { say "☠️ preflight failed ($PARM) — QUEUE 355 ABORTED"; exit 1; }
	selfplay_leg P $PARM "${KN[$PARM]}" 10+0.1 2000 355001
	read_leg P $PARM "centre +6, band −8 … +20"; verdict P "$LO" "$HI"
fi
if [ $C_GO = 1 ]; then
	pre cap "$CAP" || { say "☠️ preflight failed (cap) — QUEUE 355 ABORTED"; exit 1; }
	selfplay_leg C cap "$CAP" 10+0.1 2000 355101
	read_leg C cap "centre +3, band −8 … +14"; verdict C "$LO" "$HI"
fi
if [ $L_GO = 1 ]; then
	pre lmp1 "$LMP1" || { say "☠️ preflight failed (lmp1) — QUEUE 355 ABORTED"; exit 1; }
	selfplay_leg L lmp1 "$LMP1" 10+0.1 2000 355201
	read_leg L lmp1 "centre +3, band −9 … +15"; verdict L "$LO" "$HI"
fi
say "knobs: hp [$HP] · hpx [$HPX] · cap [$CAP] · lmp1 [$LMP1]"
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 355 DONE"
