#!/bin/bash
# 2026-11-25 ~06:40, queue #297: S2-7 + S2-18, the PV fix (PV_FIX=3: bit 1 pvChildReset empties the child's PV row before
# every child search, at the root, at the sv2::score_move entry and in the pre-search; bit 2 the minimizer writes its row
# only for a move above alpha in its own frame, at the ply-1 node and in sv2 negamax) vs gen 7.7, s8pgo. Chained after #296.
# Why (register S2-7, S2-18 and item 22): pv_length was cleared once per root pass, so a child that never wrote its row (a
# TT hit, a draw, a prune, no improvement) handed its parent another subtree's line. In game conditions (cnt8, depth 9) 54%
# of PV copies take a stale row and 30% of completed iterations end with a stale tail in pv_table[0]; that root PV feeds
# moveFrequency (the bonus loop after each iteration), so the fix moves the engine through move ordering only. PV_FIX=1 and
# PV_FIX=3 drive stale copies to 0 exactly (bench and games). WAC d10 248 / 36,044,794 (+0.34%), game12 8/12 2,580,879;
# PV_FIX=3 == PV_FIX=1 in bench (the side rule changes nothing once the rows are reset; it completes the invariant).
# HYGIENE (one right form, no constant; owner 11-20): eligible on self-play z > −1, then the outside judges pooled z > −1;
# it ships only inside the hygiene confirmation bundle, on the owner's yes.
# JUDGING: self-play first; the outside judges run when self-play z > −1 (3 SF18 + 3 SF1.1 seeds pooled, the 11-23 trial
# rule). Holds of timed work play judge legs meanwhile (light: one game at a time while gaming.pause exists); they count
# only if self-play is eligible. gaming.pause or q297.pause holds timed work.
# RESUME MODE: before relaunching after an interruption, copy q297.log to q297_part1.log, move any chunk that did not finish
# to a set-aside folder unread, and write the self-play seconds already played into /mnt/e/chess_data/q297.resume; complete
# chunks are kept, SEQ comes from their files, and q297.resume is removed at DONE.
#  1 Wait for #296; production must be g77pgo; nothing else running. GATES on s8pgo: default 254 / 35,922,538 == g77pgo;
#    PV_FIX=3 == the value the s8 build recorded (WAC 248 / 36,044,794, game12 8/12 2,580,879) and ≠ default; v1 250 /
#    35,310,775-778; game12 default == g77pgo.
#  2 Self-play pv vs gen 7.7, 10+0.1 UHO, 150-pair chunks, seeds 2971+, to 2,000 games.
#  3 IF self-play z > −1: the outside judges, SF18 (1,100 nodes) seeds 297111-3 and SF1.1 (320k) seeds 297211-3, ctl and pv.
# REGISTERED before any game (vs gen 7.7):
#  - self-play −6 … +6, centre 0 (an ordering-only change of either sign: the stale tail is another subtree's line, which
#    can still order well). HYGIENE: eligible if z > −1; z ≤ −1 ⇒ not eligible, parked with a re-test trigger (the
#    confirmation bundle shipped, or a change to how moveFrequency is fed from the PV).
#  - bench WAC d10 +0.34% (recorded); games: nodes per move −1 … +2%, depth −0.1 … +0.05 ply, time per move unchanged.
#  - outside judges at equal nodes: pooled pv − ctl z > −1 (then it joins the confirmation bundle, owner's yes there).
# LIGHT HOLDS (owner 11-21 18:50): while gaming.pause exists or in the evening block, the outside-judge legs play ONE game at
# a time (-concurrency 1), and in the block no leg starts within 100 min of its end. Other holds keep -concurrency 3.
# LEG WATCHDOG (after #289's SF1.1 hang): a judge leg's log unchanged for 15 min while its fastchess runs ⇒ SIGINT that
# fastchess, SIGKILL its engines 60 s later if it is still alive; the leg is then incomplete (replayed once, then given up).
# Stop: touch /mnt/e/chess_data/q297.stop (between steps). Never edit this file or the binaries while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q297
GW=/mnt/e/chess_data/r297
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G77="$ND/build_uci/chess_engine_uci_g77pgo"
NEW="$ND/build_uci/chess_engine_uci_s8pgo"
KS="PV_FIX=3"
QPREV=/mnt/e/chess_data/q296.log
BLOG=/mnt/e/chess_data/build_s8.log
LOG=/mnt/e/chess_data/q297.log
Q279=/mnt/e/chess_data/q279.log
NFILE=/mnt/e/chess_data/sf11_judge_nodes.txt
STOP=/mnt/e/chess_data/q297.stop
PAUSE=/mnt/e/chess_data/q297.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q297.go
RESUME=/mnt/e/chess_data/q297.resume
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
SF18_LEG_MIN=13   # an SF18 leg (250 g) in #274: 12.5-13.5 min
RLEG=0            # no restart=on leg (not a process-history item)
RTARGET=1000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP" "$GO"; mkdir -p "$W" "$GW"   # the pause files are the owner's: never removed here
if [ -e "$RESUME" ]; then SP_PRIOR=$(tr -dc '0-9' < "$RESUME"); else SP_PRIOR=""; rm -f "$GW"/pv_s*.pgn "$GW"/pv_s*.log "$GW"/pvr_s*.pgn "$GW"/pvr_s*.log; fi   # complete outside-judge legs (pre-played during holds) are kept and reused
BASE=""
show() { sed "s/^/[q297]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q297] $(date) stop file before $1 — QUEUE 297 DONE"; exit 0; }; }
kn() { case $1 in ctl) echo "$BASE" ;; pv) echo "${BASE:+$BASE,}$KS" ;; esac; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh" >/dev/null; }
timed_ok() { local t; t=$(date +%s); [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ] && [ "$t" -lt "$CUT" ] && ! { [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
light() { local t; t=$(date +%s); [ -e "$GPAUSE" ] || { [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
late_in_block() { local t; t=$(date +%s); [ ! -e "$GPAUSE" ] && [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ $((GE - t)) -lt 6000 ]; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q297] $(date '+%H:%M') guard: games interrupted" ) & GUARD=$!; }
leg_watch() {  # leg log: unchanged for 15 min while its fastchess runs ⇒ an opponent hang ⇒ SIGINT, then SIGKILL the engines
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
		echo "[q297] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ the leg is interrupted (an engine hang)"
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && { echo "[q297] $(date '+%H:%M') watchdog: fastchess still alive ⇒ SIGKILL its engines"; pkill -9 -P "$p"; }
	done ) & WATCH=$!
}
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
sp_count() { local n=0 f; for f in "$GW/$1"_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
echo "[q297] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #296"
until { grep -qE 'QUEUE 296 (DONE|ABORTED)' "$QPREV" 2>/dev/null || ! pgrep -f "[_]queue_296.sh" >/dev/null; } && ! pgrep -f "[_]build_s8.sh|[_]side_s8_age.sh" >/dev/null; do stopped "the start"; sleep 30; done
sleep 20
cmp -s "$PROD" "$G77" || { echo "[q297] ☠️ production is not g77pgo — QUEUE 297 ABORTED"; exit 1; }
[ -x "$NEW" ] || { echo "[q297] ☠️ $NEW missing — QUEUE 297 ABORTED"; exit 1; }
grep -q 'every s8pgo gate passed — s8pgo usable' "$BLOG" 2>/dev/null || { echo "[q297] ☠️ the s8 build did not pass its gates — QUEUE 297 ABORTED"; exit 1; }
EXP_W=$(grep -E '^\[s8\] +PV_FIX=3:' "$BLOG" | grep -oE 'WAC \[solved [0-9]+/300 nodes [0-9]+' | sed 's/WAC \[//')
EXP_G=$(grep -E '^\[s8\] +PV_FIX=3:' "$BLOG" | grep -oE 'game12 \[solved [0-9]+/[0-9]+ nodes [0-9]+' | sed 's/game12 \[//')
[ -n "$EXP_W" ] && [ -n "$EXP_G" ] || { echo "[q297] ☠️ no recorded s8 liveness value for $KS — QUEUE 297 ABORTED"; exit 1; }
busy && { echo "[q297] ☠️ another job is running — QUEUE 297 ABORTED"; exit 1; }
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q297] $START start"

# ── the base: gen 7.7 ────────────────────────────────────────────────────────────────────
echo "[q297] BASE = gen 7.7 (no knobs): S2-7 + S2-18, the PV fix, against production"
CN=${BASE:+base}; CN=${CN:-g77}
CK=""; [ -n "$BASE" ] && CK="option.Knobs=$BASE"

# ── 1 gates (no rebuild) ─────────────────────────────────────────────────────────────────────────────────────────────────
a=$(fp "$NEW" ""); b=$(fp "$G77" ""); k=$(fp "$NEW" "$KS")
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
ga=$(gfp "$NEW" ""); gb=$(gfp "$G77" ""); gk=$(gfp "$NEW" "$KS")
echo "[q297] s8pgo default [$a] == g77pgo [$b] (254 / 35922538) · $KS [$k] (== the s8 build's $EXP_W) · v1 [$v1] · game12 d10 default [$ga] == g77 [$gb] · $KS [$gk] (== $EXP_G)"
[ "$a" = "solved 254/300 nodes 35922538" ] && [ "$b" = "$a" ] && [ "$k" = "$EXP_W" ] && [ "$k" != "$a" ] \
	&& echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' && [ -n "$ga" ] && [ "$ga" = "$gb" ] \
	&& [ "$gk" = "$EXP_G" ] \
	|| { echo "[q297] ☠️ a gate failed — no games — QUEUE 297 ABORTED"; exit 1; }
echo "[q297] ✅ every gate equal"
rm -f /tmp/q297_pre.engine.log
timeout 180 "$FC" -engine "cmd=$NEW" name=pv option.OwnBook=false "option.Knobs=$(kn pv)" st=0.05 restart=on \
	-engine "cmd=$NEW" name=$CN option.OwnBook=false $CK st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q297_pre.engine.log level=info engine=true > /tmp/q297_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q297_pre.log)
echo "[q297] preflight (restart=on): $(grep -E '^Games:' /tmp/q297_pre.log | tail -1) · warnings $WN · echoes $KS $(grep -cF "$KS" /tmp/q297_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q297_pre.log || { echo "[q297] ☠️ preflight failed — no games — QUEUE 297 ABORTED"; exit 1; }
T_BUILD=$(( $(date +%s) - T0 ))

# SF1.1's node count: an override file, else the #279 rung nearest 50% if it lies in 35-65%
N11=$(cat "$NFILE" 2>/dev/null | tr -dc '0-9')
[ -z "$N11" ] && N11=$(grep -E '^\[q279\] +SF1\.1 +[0-9]+ nodes:' "$Q279" | awk '{ gsub(/%/, "", $7); d = $7 - 50; if (d < 0) d = -d; if (best == "" || d < bd) { best = $3; bd = d; sc = $7 } } END { if (best != "" && sc >= 35 && sc <= 65) print best }')
RUNG_MIN=$(awk -v n="$N11" '$0 ~ "rung SF1.1 nodes=" n " " { split($2, a, ":"); s = a[1] * 60 + a[2] } $0 ~ "[]] [0-9:]+ nodes=" n ":" { split($2, b, ":"); e = b[1] * 60 + b[2] } END { if (s != "" && e != "") print e - s }' "$Q279")
S11_LEG_MIN=$(awk -v r="${RUNG_MIN:-10}" 'BEGIN { printf "%.0f", r * 2.5 }')
echo "[q297] SF1.1 judge: ${N11:-none} nodes (100 g took ${RUNG_MIN:-?} min in #279 ⇒ ~$S11_LEG_MIN min per 250-game leg)"

# ── the outside judges' legs (played while timed work is held, and after a self-play pass) ──────────────────────────────
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
LEGS="g18:1:ctl g18:1:pv s11:1:pv s11:1:ctl g18:2:pv g18:2:ctl s11:2:ctl s11:2:pv g18:3:ctl g18:3:pv s11:3:pv s11:3:ctl"
T_EX=0; T_EXP=0; N_EXP=0; FAILED=" "; TRIED=" "
leg_seed() { case $1 in g18) echo $((297110 + $2)) ;; s11) echo $((297210 + $2)) ;; esac; }
leg_done() { grep -qE '^Games: 250,' "$O/${1}_q297_s$(leg_seed $1 $2)_$3.log" 2>/dev/null; }
next_leg() {  # prints "judge index arm" of the first leg not yet complete and not given up on, or nothing
	local L j s a
	for L in $LEGS; do
		IFS=: read -r j s a <<< "$L"
		[ "$j" = s11 ] && [ -z "$N11" ] && continue
		case "$FAILED" in *" $L "*) continue ;; esac
		leg_done $j $s $a || { echo "$j $s $a"; return; }
	done
}
run_leg() {  # judge, index, arm: plays the leg; a leg that ends incomplete twice is given up on (logged)
	ext_chunk $1 $(leg_seed $1 $2) $3
	leg_done $1 $2 $3 && return 0
	case "$TRIED" in
		*" $1:$2:$3 "*) FAILED="$FAILED$1:$2:$3 "; echo "[q297] ☠️ leg $1 $2 $3 incomplete twice — given up" ;;
		*) TRIED="$TRIED$1:$2:$3 " ;;
	esac
}
ext_chunk() {  # judge (g18 | s11), seed, arm
	local j=$1 seed=$2 a=$3 k f=$O/${1}_q297_s$2_$3.log opp t cj=3
	light && cj=1
	stopped "$j $seed $a"
	k=$(kn $a); [ -n "$k" ] && k="option.Knobs=$k"
	case $j in
		g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
		s11) opp=(-engine "cmd=$SF1" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
	esac
	t=$(date +%s)
	: > "$f"; leg_watch "$f"
	nice -n 5 "$FC" -engine "cmd=$NEW" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
		-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=$O/${j}_q297_s${seed}_$a.pgn notation=san nodes=true append=false > "$f" 2>&1
	kill $WATCH 2>/dev/null
	LEG_S=$(( $(date +%s) - t ))
	echo "[q297] $(date '+%H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' "$f") · ${LEG_S}s · concurrency $cj"
}

# ── 2 self-play first; held time plays outside-judge legs ────────────────────────────────────────────────────────────────
# the next evening block (or the one in progress before 00:15), and the cutoff 10:40 the morning after it
NOW=$(date +%s); GS=$(date -d 'today 20:50' +%s)
[ "$NOW" -lt "$(date -d 'today 00:15' +%s)" ] && GS=$(date -d 'yesterday 20:50' +%s)
GE=$(( GS + 12300 )); CUT=$(( GE + 37500 ))
echo "[q297] $(date '+%H:%M') self-play pv vs ${BASE:-gen 7.7} (no timed work $(date -d @$GS '+%a %H:%M') to $(date -d @$GE '+%a %H:%M') unless q297.go; q297.pause or gaming.pause holds; cutoff $(date -d @$CUT '+%a %H:%M'))"
SEQ=$(ls "$GW"/pv_s*.pgn 2>/dev/null | wc -l); RSEQ=$(ls "$GW"/pvr_s*.pgn 2>/dev/null | wc -l); T_SP=${SP_PRIOR:-0}; T_RS=0; T_WAIT=0
[ -e "$RESUME" ] && echo "[q297] RESUMED: $(sp_count pv) self-play games kept from $SEQ chunk files, $(sp_count pvr) restart-leg games from $RSEQ, ${SP_PRIOR}s of self-play already played (part 1 log q297_part1.log)"
sp_chunk() {  # arm; returns 1 when the arm already has 2,000
	local a=$1 n left pairs seed f t
	n=$(sp_count $a); left=$(( (2000 - n + 1) / 2 )); [ $left -le 0 ] && return 1
	pairs=$(( left < 150 ? left : 150 )); SEQ=$((SEQ + 1)); seed=$((2970 + SEQ)); f=$GW/${a}_s$seed
	echo "[q297] $(date '+%H:%M') self-play $a: $n finished, chunk seed $seed, $pairs pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=$a option.OwnBook=false "option.Knobs=$(kn $a)" tc=10+0.1 timemargin=250 \
		-engine "cmd=$NEW" name=$CN option.OwnBook=false $CK tc=10+0.1 timemargin=250 \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
	echo "[q297] $(date '+%H:%M') $a s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	return 0
}
rs_chunk() {  # arm; the restart=on leg (a fresh process per game for both engines); returns 1 at RTARGET
	local a=$1 n left pairs seed f t
	n=$(sp_count ${a}r); left=$(( (RTARGET - n + 1) / 2 )); [ $left -le 0 ] && return 1
	pairs=$(( left < 150 ? left : 150 )); RSEQ=$((RSEQ + 1)); seed=$((29790 + RSEQ)); f=$GW/${a}r_s$seed
	echo "[q297] $(date '+%H:%M') restart=on leg $a: $n finished, chunk seed $seed, $pairs pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=$a option.OwnBook=false "option.Knobs=$(kn $a)" tc=10+0.1 timemargin=250 restart=on \
		-engine "cmd=$NEW" name=$CN option.OwnBook=false $CK tc=10+0.1 timemargin=250 restart=on \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null; T_RS=$(( T_RS + $(date +%s) - t ))
	echo "[q297] $(date '+%H:%M') $a restart s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	return 0
}
sp_loop() { while timed_ok; do stopped "a self-play chunk"; sp_chunk pv || break; done; }
rs_loop() { while timed_ok; do stopped "a restart-leg chunk"; rs_chunk pv || break; done; }
held() {  # waits out a hold on timed work, playing outside-judge legs meanwhile
	local t L
	t=$(date +%s)
	until timed_ok || [ "$(date +%s)" -ge "$CUT" ]; do
		stopped "the self-play"
		L=$(next_leg)
		late_in_block && L=""
		if [ -n "$L" ]; then
			echo "[q297] $(date '+%H:%M') timed work held ⇒ an outside-judge leg on the free box: $L$(light && echo ' (light: one game at a time)')"
			run_leg $L; T_EXP=$(( T_EXP + LEG_S )); N_EXP=$((N_EXP + 1))
			timed_ok && echo "[q297] $(date '+%H:%M') the hold lifted during that leg; timed games resume now"
		else
			sleep 30
		fi
	done
	T_WAIT=$(( T_WAIT + $(date +%s) - t ))
}
while [ "$(sp_count pv)" -lt 2000 ] && [ "$(date +%s)" -lt "$CUT" ]; do
	held
	sp_loop
done
SPN=$(sp_count pv)
echo "[q297] pooled self-play pv vs ${BASE:-gen 7.7} ($SPN finished):"
timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW/pv"_s*.pgn --p1 pv 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled.txt"
show < "$W/pooled.txt"
LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/pooled.txt" | head -1 | sed 's/(95% //')
HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/pooled.txt" | head -1 | sed 's/… //; s/)//')
if [ "$SPN" -lt 2000 ]; then VERDICT="INCOMPLETE ($SPN of 2,000 by the cutoff)"
elif awk -v l="$LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }'; then VERDICT="PASS"
elif awk -v h="$HI" 'BEGIN { exit !(h != "" && h + 0 < 0) }'; then VERDICT="FAIL"
else VERDICT="NEUTRAL"; fi
echo "[q297] REGISTERED self-play read: $VERDICT (95% $LO … $HI; pass = lower > 0, neutral = within ±2σ → parked, fail = upper < 0)"
Z=$(awk -v l="$LO" -v h="$HI" 'BEGIN { if (l == "" || h == "") print "?"; else printf "%+.2f", ((l + h) / 2) / ((h - l) / 3.92) }')
echo "[q297] HYGIENE read: z $Z (registered −6 … +6, centre 0; eligible if z > −1 ⇒ the outside judges run; it ships only inside the confirmation bundle)"
JUDGE=0; { [ "$VERDICT" = "PASS" ] || { [ "$SPN" -ge 2000 ] && awk -v z="$Z" 'BEGIN { exit !(z != "?" && z + 0 > -1) }'; }; } && JUDGE=1

# ── 2b the restart=on leg (the UI's regime), unless self-play failed ─────────────────────────────────────────────────────
if [ "$RLEG" = 1 ] && [ "$VERDICT" != "FAIL" ] && [ "$SPN" -ge 2000 ]; then
	echo "[q297] $(date '+%H:%M') the restart=on leg: pv vs ${BASE:-gen 7.7}, a fresh process per game, to $RTARGET games"
	while [ "$(sp_count pvr)" -lt "$RTARGET" ] && [ "$(date +%s)" -lt "$CUT" ]; do
		held
		rs_loop
	done
	RSN=$(sp_count pvr)
	echo "[q297] pooled restart=on leg pv vs ${BASE:-gen 7.7} ($RSN finished; registered −5 … +25, centre +8; INFORMATION, ≈ ±19 at 1,000 games):"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW/pvr"_s*.pgn --p1 pv 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled_restart.txt"
	show < "$W/pooled_restart.txt"
else
	echo "[q297] the restart=on leg skipped (self-play $VERDICT)"
fi

# ── 3 the remaining outside-judge legs, only when self-play passes ───────────────────────────────────────────────────────
if [ "$JUDGE" = 1 ]; then
	echo "[q297] $(date '+%H:%M') self-play $VERDICT, z $Z > −1 (hygiene-eligible) ⇒ outside judges: SF18 3 seeds, SF1.1 ${N11:-(not calibrated: skipped)} 3 seeds, ctl and pv ($N_EXP legs already played while timed work was held)"
	L=$(next_leg)
	while [ -n "$L" ]; do run_leg $L; T_EX=$(( T_EX + LEG_S )); L=$(next_leg); done
else
	echo "[q297] self-play $VERDICT ⇒ no further outside-judge legs (self-play z $Z ≤ −1: not hygiene-eligible); $N_EXP legs played while timed work was held are information only"
fi

# ── reads ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
row() {  # seed, arm, log: complete legs only
	grep -E '^Games:' "$3" 2>/dev/null | tail -1 | awk -v s=$1 -v a=$2 '{ gsub(/,/, ""); for (i = 1; i <= NF; i++) { if ($i == "Games:") n = $(i+1); if ($i == "Wins:") w = $(i+1); if ($i == "Losses:") l = $(i+1); if ($i == "Draws:") d = $(i+1) } if (n == 250) print s, a, n, w, l, d }'
}
cmpr() {  # A, B, rows file, label: A - B over the seeds both played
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
for j in g18 s11; do
	for f in $O/${j}_q297_s*_*.log; do [ -e "$f" ] || continue; b=$(basename $f .log); b=${b#${j}_q297_s}; row ${b%%_*} ${b#*_} $f; done > /tmp/q297_$j.txt
done
cat /tmp/q297_g18.txt /tmp/q297_s11.txt > /tmp/q297_ext.txt
if [ -s /tmp/q297_ext.txt ]; then
	if [ "$JUDGE" = 1 ]; then TAG="REGISTERED outside read"; else TAG="outside read, INFORMATION ONLY (self-play $VERDICT)"; fi
	echo "[q297] $(date) per leg (seed arm games W L D; ctl = ${BASE:-gen 7.7}):"; { sed 's/^/SF18 /' /tmp/q297_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q297_s11.txt; } | show
	echo "[q297] $TAG (pooled SF18 + SF1.1: pv - ctl z > -1), and each judge alone:"
	{ cmpr pv ctl /tmp/q297_ext.txt "POOLED"; cmpr pv ctl /tmp/q297_g18.txt "SF18  "; cmpr pv ctl /tmp/q297_s11.txt "SF1.1 "; } | show
fi

# ── the time accounting (owner: "observe if it truly saves time") ────────────────────────────────────────────────────────
TOT=$(( $(date +%s) - T0 ))
OLD_EX=$(( (12 * SF18_LEG_MIN + 6 * S11_LEG_MIN) * 60 ))
echo "[q297] TIME: gates $(hrs $T_BUILD) · self-play $(hrs $T_SP)${SP_PRIOR:+ (incl. ${SP_PRIOR}s before a resume)} · restart=on leg $(hrs $T_RS) · timed work held $(hrs $T_WAIT), of which outside-judge legs $(hrs $T_EXP) ($N_EXP legs) · outside judges after self-play $(hrs $T_EX) · total $(hrs $TOT) (this run's wall only)"
echo "[q297] TIME: the old form's outside judges (6 SF18 seeds + 3 SF1.1 seeds per arm, after self-play) ≈ $(hrs $OLD_EX) at these leg times ⇒ box time this queue spent on judges outside held time $(hrs $T_EX), saved ≈ $(hrs $(( OLD_EX - T_EX )))"
echo "[q297] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
rm -f "$RESUME"
echo "[q297] $(date) QUEUE 297 DONE"
