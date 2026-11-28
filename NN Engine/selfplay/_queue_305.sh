#!/bin/bash
# 2026-11-28 ~18:15, queue #305: S5 STACK D, STAGE 1, the second reduction FORM in games: B vs gen 7.8, on s9pgo (default ==
# g78pgo; #303's configuration: the arm sends Knobs, the control none; harness null #302 -3.8, z -0.68). Waits for #304.
# Order as reported 11-27 21:35: D1 (#303: +2.6, -9.1 … +14.3, NEUTRAL, a finalist), then B, then C1 (DIV 1024 with the
# near-miss rule), then the winner + the +-1 re-search (SV2_RESEARCH_ADJ, built 11-28 in s10), then Stage 2.
# B = LMR_RED_CAP=2 (no reduced scout loses more than 2 plies) + VERIFY_MARGIN=0 (no near-miss re-search). Today's table is
#      saturated (most reduced scouts start at remaining depth <= 1) and the near-miss rule re-searches ~82% of them 2 plies
#      short, so B is today's search without the depth-1 probes: the protection moved into the reduction itself.
# Fixed depth (s9 / s10, WAC d10): B 254 / 29,326,311 (-18.7% nodes; -8.1% time on a quiet box, s9 11-26), game12 9/12 /
#      2,255,909; the corners: VERIFY_MARGIN=0 alone 243 / -40.3%, LMR_RED_CAP=2 alone 253 / +2.1%.
#      The near-miss rescue set (s10, register item 42): of the 11 WAC + 3 game12 positions solved only with the rule, B keeps
#      9 + 2 (D1 8 + 1; a 2-pawn margin 7 + 1).
# A FORM test ⇒ the normal ship rule: self-play lower 95% > 0, then pooled outside z > -1 and SF1.1 not negative, then the
# owner's yes. JUDGING-SEARCH-IDEAS: a non-winner is REGISTERED as a Stack D finalist with its read and a trigger, never dropped.
# JUDGING: self-play first; the outside judges only after a self-play PASS (3 SF18 + 3 SF1.1 seeds pooled; SF1.1 through
# selfplay/sf11_guard.py while /mnt/e/chess_data/sf11_guard/APPROVED exists). Holds of timed work play judge legs meanwhile
# (information only unless self-play passes; one game at a time while gaming.pause exists, in the evening block, or in the
# weekend-day hold).
# HOLDS: gaming.pause or q305.pause; the evening block 20:50-00:15; and WEEKEND DAYTIME 09:00-20:50 (the owner's call: the box
# schedule says weekends on the owner's word). q305.go lifts the evening block and the weekend-day hold.
#  1 Production must be g78pgo; the s9 build passed its gates; nothing else running. GATES on s9pgo: default 249 /
#    36,084,605 == g78pgo; v1 250 / 35,310,775-778; game12 default == g78pgo; the two corners (VERIFY_MARGIN=0,
#    LMR_RED_CAP=2) == their s9 reads and != default; B == its read (WAC and game12).
#  2 Self-play b2 vs gen 7.8, 10+0.1 UHO, 150-pair chunks, seeds 3051+ (fresh), to 2,000 games.
#  3 IF self-play PASSES: the outside judges, SF18 (1,100 nodes) seeds 305111-3 and SF1.1 (320k) seeds 305211-3, ctl and b2.
# REGISTERED before any game (b2 vs gen 7.8):
#  - self-play -15 … +20, centre +3. Why above D1's +2.6: B is the form closest to today's (a flat 2-ply cut, which is
#    what today's search does after its probe), solves 5 more WAC at -18.7% nodes and keeps more of the rescue set than D1.
#    Why it could lose: the probes cost little TIME (#303: D1's -14% nodes bought only +0.1 ply), and the engine's margins
#    were tuned around today's form.
#  - games, per move: nodes -8 … -20% vs the control, NPS within -12 … +2%, depth 0 … +0.3 ply.
#  - outside judges (if run) at equal nodes: pooled b2 - ctl z > -1, centre +0.5.
#  - PASS on all three ⇒ the owner's yes ⇒ B is the Stack D incumbent for C1 / the +-1 re-search to beat.
#    Otherwise nothing ships: B is registered as a finalist, and C1 runs next as planned.
# PARKED items paired with Stack D (re-test on its winner): S2-19 (HYG2_FIX=4), S3-20 (UNDERPROMO_QUIET).
# LIGHT HOLDS, LEG WATCHDOG, RESUME MODE, stall snapshots, .try1 replays: as #300.
# Stop: touch /mnt/e/chess_data/q305.stop (between steps). Never edit this file or the binaries while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q305
GW=/mnt/e/chess_data/r305
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G78="$ND/build_uci/chess_engine_uci_g78pgo"
NEW="$ND/build_uci/chess_engine_uci_s9pgo"
BASE=""
BLOG=/mnt/e/chess_data/build_s9.log
LOG=/mnt/e/chess_data/q305.log
Q279=/mnt/e/chess_data/q279.log
NFILE=/mnt/e/chess_data/sf11_judge_nodes.txt
STOP=/mnt/e/chess_data/q305.stop
PAUSE=/mnt/e/chess_data/q305.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q305.go
RESUME=/mnt/e/chess_data/q305.resume
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
SF18_LEG_MIN=13   # an SF18 leg (250 g) at concurrency 3: 12.5-14 min
RLEG=0            # no restart=on leg
RTARGET=1000
# the live members, each "knobs:solved:nodes" as the s9 build read them (WAC d10 bench); the identity members must == default
UNITS="VERIFY_MARGIN=0:243/300:21533384 LMR_RED_CAP=2:253/300:36838333"
IDUNITS=""
KS="LMR_RED_CAP=2,VERIFY_MARGIN=0"
KS_WAC="solved 254/300 nodes 29326311"
KS_G12="solved 9/12 nodes 2255909"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP" "$GO"; mkdir -p "$W" "$GW"   # the pause files are the owner's: never removed here
if [ -e "$RESUME" ]; then SP_PRIOR=$(tr -dc '0-9' < "$RESUME"); else SP_PRIOR=""; rm -f "$GW"/b2_s*.pgn "$GW"/b2_s*.log "$GW"/b2r_s*.pgn "$GW"/b2r_s*.log; fi
CN=g78
CK=""; [ -n "$BASE" ] && CK="option.Knobs=$BASE"
show() { sed "s/^/[q305]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q305] $(date) stop file before $1 — QUEUE 305 DONE"; exit 0; }; }
kn() { case $1 in ctl) echo "$BASE" ;; b2) echo "${BASE:+$BASE,}$KS" ;; esac; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh" >/dev/null; }
timed_ok() { local t; t=$(date +%s); [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ] && [ "$t" -lt "$CUT" ] && ! { [ "$t" -ge "$DS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
light() { local t; t=$(date +%s); [ -e "$GPAUSE" ] || { [ "$t" -ge "$DS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
late_in_block() { local t; t=$(date +%s); [ ! -e "$GPAUSE" ] && [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ $((GE - t)) -lt 6000 ]; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q305] $(date '+%H:%M') guard: games interrupted" ) & GUARD=$!; }
leg_watch() {  # leg log: unchanged for 15 min while its fastchess runs ⇒ an opponent hang ⇒ SIGINT, then SIGKILL the engines
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
		echo "[q305] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ the leg is interrupted (an engine hang)"
		ps -o pid,ppid,stat,wchan:24,etime,args --forest -s "$(ps -o sid= -p "$p" | tr -d ' ')" > "$W/stall_$(basename "$1" .log)_$(date '+%H%M').txt" 2>&1
		echo "[q305] $(date '+%H:%M') watchdog: process snapshot saved to $W/stall_$(basename "$1" .log)_$(date '+%H%M').txt"
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && { echo "[q305] $(date '+%H:%M') watchdog: fastchess still alive ⇒ SIGKILL its engines"; pkill -9 -P "$p"; }
	done ) & WATCH=$!
}
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
cnt() { local c; c=$(grep -c -- "$1" "$2" 2>/dev/null); echo "${c:-0}"; }
sp_count() { local n=0 f; for f in "$GW/$1"_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
echo "[q305] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #304 to end"
until grep -qE 'QUEUE 304 (DONE|ABORTED)' /mnt/e/chess_data/q304.log 2>/dev/null; do stopped "the start"; sleep 60; done
sleep 5
cmp -s "$PROD" "$G78" || { echo "[q305] ☠️ production is not g78pgo — QUEUE 305 ABORTED"; exit 1; }
[ -x "$NEW" ] || { echo "[q305] ☠️ $NEW missing — QUEUE 305 ABORTED"; exit 1; }
grep -q 'every s9pgo gate passed — s9pgo usable' "$BLOG" 2>/dev/null || { echo "[q305] ☠️ the s9 build did not pass its gates — QUEUE 305 ABORTED"; exit 1; }
busy && { echo "[q305] ☠️ another job is running — QUEUE 305 ABORTED"; exit 1; }
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q305] $START start · both arms = gen 7.8 defaults; the arm b2 adds $KS"

# ── 1 gates (no rebuild) ─────────────────────────────────────────────────────────────────────────────────────────────────
a=$(fp "$NEW" ""); b=$(fp "$G78" "")
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q305] s9pgo default [$a] == g78pgo [$b] (249 / 36084605) · v1 [$v1]"
GATE=1
[ "$a" = "solved 249/300 nodes 36084605" ] && [ "$b" = "$a" ] && echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' || GATE=0
[ -n "$IDUNITS" ] && echo "[q305] identity members (must equal default at fixed depth):"
for u in $IDUNITS; do
	v=$(fp "$NEW" "$u")
	if [ "$v" = "$a" ]; then echo "[q305]   $u [$v] ✓"; else echo "[q305]   $u [$v] ✗"; GATE=0; fi
done
echo "[q305] the 2×2 corners (must equal the s9 build's reads and differ from default):"
for U in $UNITS; do
	IFS=: read -r u s n <<< "$U"
	v=$(fp "$NEW" "$u")
	if [ "$v" = "solved $s nodes $n" ] && [ "$v" != "$a" ]; then echo "[q305]   $u [$v] ✓"; else echo "[q305]   $u [$v] ✗ (s9 read solved $s nodes $n)"; GATE=0; fi
done
k=$(fp "$NEW" "$KS"); ga=$(gfp "$NEW" ""); gb=$(gfp "$G78" ""); gk=$(gfp "$NEW" "$KS")
echo "[q305] B [$k] (== $KS_WAC) · game12 d10 default [$ga] == g78 [$gb] · B [$gk] (== $KS_G12)"
[ "$k" = "$KS_WAC" ] && [ -n "$ga" ] && [ "$ga" = "$gb" ] && [ "$gk" = "$KS_G12" ] || GATE=0
[ "$GATE" = 1 ] || { echo "[q305] ☠️ a gate failed — no games — QUEUE 305 ABORTED"; exit 1; }
echo "[q305] ✅ every gate equal · the arm's knobs: $KS"
rm -f /tmp/q305_pre.engine.log
timeout 180 "$FC" -engine "cmd=$NEW" name=b2 option.OwnBook=false "option.Knobs=$(kn b2)" st=0.05 restart=on \
	-engine "cmd=$NEW" name=$CN option.OwnBook=false $CK st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q305_pre.engine.log level=info engine=true > /tmp/q305_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q305_pre.log)
echo "[q305] preflight (restart=on): $(grep -E '^Games:' /tmp/q305_pre.log | tail -1) · warnings $WN · echoes the bundle $(grep -cF "$KS" /tmp/q305_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q305_pre.log || { echo "[q305] ☠️ preflight failed — no games — QUEUE 305 ABORTED"; exit 1; }
T_BUILD=$(( $(date +%s) - T0 ))

# SF1.1's node count: an override file, else the #279 rung nearest 50% if it lies in 35-65%
N11=$(cat "$NFILE" 2>/dev/null | tr -dc '0-9')
[ -z "$N11" ] && N11=$(grep -E '^\[q279\] +SF1\.1 +[0-9]+ nodes:' "$Q279" | awk '{ gsub(/%/, "", $7); d = $7 - 50; if (d < 0) d = -d; if (best == "" || d < bd) { best = $3; bd = d; sc = $7 } } END { if (best != "" && sc >= 35 && sc <= 65) print best }')
RUNG_MIN=$(awk -v n="$N11" '$0 ~ "rung SF1.1 nodes=" n " " { split($2, a, ":"); s = a[1] * 60 + a[2] } $0 ~ "[]] [0-9:]+ nodes=" n ":" { split($2, b, ":"); e = b[1] * 60 + b[2] } END { if (s != "" && e != "") print e - s }' "$Q279")
S11_LEG_MIN=$(awk -v r="${RUNG_MIN:-10}" 'BEGIN { printf "%.0f", r * 2.5 }')
echo "[q305] SF1.1 judge: ${N11:-none} nodes (100 g took ${RUNG_MIN:-?} min in #279 ⇒ ~$S11_LEG_MIN min per 250-game leg) · crash guard $([ -e "$GOK" ] && echo 'APPROVED now (each leg re-checks)' || echo 'not approved yet (each leg re-checks; raw SF1.1 until then)')"

# ── the outside judges' legs (played while timed work is held, and after a self-play pass) ──────────────────────────────
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
LEGS="g18:1:ctl g18:1:b2 s11:1:b2 s11:1:ctl g18:2:b2 g18:2:ctl s11:2:ctl s11:2:b2 g18:3:ctl g18:3:b2 s11:3:b2 s11:3:ctl"
T_EX=0; T_EXP=0; N_EXP=0; FAILED=" "; TRIED=" "
leg_seed() { case $1 in g18) echo $((305110 + $2)) ;; s11) echo $((305210 + $2)) ;; esac; }
leg_done() { grep -qE '^Games: 250,' "$O/${1}_q305_s$(leg_seed $1 $2)_$3.log" 2>/dev/null; }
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
		*" $1:$2:$3 "*) FAILED="$FAILED$1:$2:$3 "; echo "[q305] ☠️ leg $1 $2 $3 incomplete twice — given up" ;;
		*) TRIED="$TRIED$1:$2:$3 "
		   local base=$O/${1}_q305_s$(leg_seed $1 $2)_$3
		   mv -f "$base.log" "$base.try1.log" 2>/dev/null; mv -f "$base.pgn" "$base.try1.pgn" 2>/dev/null
		   echo "[q305] leg $1 $2 $3 incomplete: its files kept as .try1, replayed once" ;;
	esac
}
s11cmd() {  # seed, arm: sets S11CMD (raw SF1.1, or the crash guard around it once approved) and S11LOG (its crash log)
	S11CMD=$SF1; S11LOG=""
	[ -e "$GOK" ] || return 0
	mkdir -p /tmp/q305_g; S11LOG=$W/sf11_crashes_s$1_$2.log
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q305_g/s$1_$2.sh
	chmod +x /tmp/q305_g/s$1_$2.sh; S11CMD=/tmp/q305_g/s$1_$2.sh
}
ext_chunk() {  # judge (g18 | s11), seed, arm
	local j=$1 seed=$2 a=$3 k f=$O/${1}_q305_s$2_$3.log opp t cj=3 gl=""
	light && cj=1
	stopped "$j $seed $a"
	k=$(kn $a); [ -n "$k" ] && k="option.Knobs=$k"
	case $j in
		g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
		s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
	esac
	t=$(date +%s)
	: > "$f"; leg_watch "$f"
	nice -n 5 "$FC" -engine "cmd=$NEW" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
		-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=$O/${j}_q305_s${seed}_$a.pgn notation=san nodes=true append=false > "$f" 2>&1
	kill $WATCH 2>/dev/null
	LEG_S=$(( $(date +%s) - t ))
	[ "$j" = s11 ] && { [ -n "$S11LOG" ] && gl=" · guarded: $(cnt ' CRASH ' "$S11LOG") crashes caught, $(cnt ' GAVE UP ' "$S11LOG") gave up" || gl=" · raw SF1.1"; }
	echo "[q305] $(date '+%H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' "$f") · ${LEG_S}s · concurrency $cj$gl"
}

# ── 2 self-play first; held time plays outside-judge legs ────────────────────────────────────────────────────────────────
# the next evening block (or the one in progress before 00:15), and the cutoff 10:40 the morning after it
NOW=$(date +%s); GS=$(date -d 'today 20:50' +%s)
[ "$NOW" -lt "$(date -d 'today 00:15' +%s)" ] && GS=$(date -d 'yesterday 20:50' +%s)
GE=$(( GS + 12300 )); CUT=$(( GE + 37500 ))
# the weekend-day hold: 09:00 to the evening block on a Saturday or Sunday (an empty window on a weekday)
DS=$GS; [ "$(date -d @$GS +%u)" -ge 6 ] && DS=$(( GS - 42600 ))
echo "[q305] $(date '+%H:%M') self-play b2 vs gen 7.8 (no timed work $(date -d @$DS '+%a %H:%M') to $(date -d @$GE '+%a %H:%M') unless q305.go; q305.pause or gaming.pause holds; cutoff $(date -d @$CUT '+%a %H:%M'))"
SEQ=$(ls "$GW"/b2_s*.pgn 2>/dev/null | wc -l); RSEQ=$(ls "$GW"/b2r_s*.pgn 2>/dev/null | wc -l); T_SP=${SP_PRIOR:-0}; T_RS=0; T_WAIT=0
[ -e "$RESUME" ] && echo "[q305] RESUMED: $(sp_count b2) self-play games kept from $SEQ chunk files, $(sp_count b2r) restart-leg games from $RSEQ, ${SP_PRIOR}s of self-play already played (part 1 log q305_part1.log)"
sp_chunk() {  # arm; returns 1 when the arm already has 2,000
	local a=$1 n left pairs seed f t
	n=$(sp_count $a); left=$(( (2000 - n + 1) / 2 )); [ $left -le 0 ] && return 1
	pairs=$(( left < 150 ? left : 150 )); SEQ=$((SEQ + 1)); seed=$((3050 + SEQ)); f=$GW/${a}_s$seed
	echo "[q305] $(date '+%H:%M') self-play $a: $n finished, chunk seed $seed, $pairs pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=$a option.OwnBook=false "option.Knobs=$(kn $a)" tc=10+0.1 timemargin=250 \
		-engine "cmd=$NEW" name=$CN option.OwnBook=false $CK tc=10+0.1 timemargin=250 \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
	echo "[q305] $(date '+%H:%M') $a s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	return 0
}
rs_chunk() {  # arm; the restart=on leg (a fresh process per game for both engines); returns 1 at RTARGET
	local a=$1 n left pairs seed f t
	n=$(sp_count ${a}r); left=$(( (RTARGET - n + 1) / 2 )); [ $left -le 0 ] && return 1
	pairs=$(( left < 150 ? left : 150 )); RSEQ=$((RSEQ + 1)); seed=$((30590 + RSEQ)); f=$GW/${a}r_s$seed
	echo "[q305] $(date '+%H:%M') restart=on leg $a: $n finished, chunk seed $seed, $pairs pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=$a option.OwnBook=false "option.Knobs=$(kn $a)" tc=10+0.1 timemargin=250 restart=on \
		-engine "cmd=$NEW" name=$CN option.OwnBook=false $CK tc=10+0.1 timemargin=250 restart=on \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null; T_RS=$(( T_RS + $(date +%s) - t ))
	echo "[q305] $(date '+%H:%M') $a restart s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	return 0
}
sp_loop() { while timed_ok; do stopped "a self-play chunk"; sp_chunk b2 || break; done; }
rs_loop() { while timed_ok; do stopped "a restart-leg chunk"; rs_chunk b2 || break; done; }
held() {  # waits out a hold on timed work, playing outside-judge legs meanwhile
	local t L
	t=$(date +%s)
	until timed_ok || [ "$(date +%s)" -ge "$CUT" ]; do
		stopped "the self-play"
		L=$(next_leg)
		late_in_block && L=""
		if [ -n "$L" ]; then
			echo "[q305] $(date '+%H:%M') timed work held ⇒ an outside-judge leg on the free box: $L$(light && echo ' (light: one game at a time)')"
			run_leg $L; T_EXP=$(( T_EXP + LEG_S )); N_EXP=$((N_EXP + 1))
			timed_ok && echo "[q305] $(date '+%H:%M') the hold lifted during that leg; timed games resume now"
		else
			sleep 30
		fi
	done
	T_WAIT=$(( T_WAIT + $(date +%s) - t ))
}
while [ "$(sp_count b2)" -lt 2000 ] && [ "$(date +%s)" -lt "$CUT" ]; do
	held
	sp_loop
done
SPN=$(sp_count b2)
echo "[q305] pooled self-play b2 vs gen 7.8 ($SPN finished):"
timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW/b2"_s*.pgn --p1 b2 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled.txt"
show < "$W/pooled.txt"
LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/pooled.txt" | head -1 | sed 's/(95% //')
HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/pooled.txt" | head -1 | sed 's/… //; s/)//')
if [ "$SPN" -lt 2000 ]; then VERDICT="INCOMPLETE ($SPN of 2,000 by the cutoff)"
elif awk -v l="$LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }'; then VERDICT="PASS"
elif awk -v h="$HI" 'BEGIN { exit !(h != "" && h + 0 < 0) }'; then VERDICT="FAIL"
else VERDICT="NEUTRAL"; fi
echo "[q305] self-play read: $VERDICT (95% $LO … $HI; pass = lower > 0, neutral = within ±2σ, fail = upper < 0)"
Z=$(awk -v l="$LO" -v h="$HI" 'BEGIN { if (l == "" || h == "") print "?"; else printf "%+.2f", ((l + h) / 2) / ((h - l) / 3.92) }')
echo "[q305] FORM read: z $Z (registered −15 … +20, centre +3; the outside judges run only on a PASS)"
JUDGE=0; [ "$VERDICT" = "PASS" ] && JUDGE=1

# ── 2b the restart=on leg (the UI's regime), unless self-play failed ─────────────────────────────────────────────────────
if [ "$RLEG" = 1 ] && [ "$VERDICT" != "FAIL" ] && [ "$SPN" -ge 2000 ]; then
	echo "[q305] $(date '+%H:%M') the restart=on leg: b2 vs gen 7.8, a fresh process per game, to $RTARGET games"
	while [ "$(sp_count b2r)" -lt "$RTARGET" ] && [ "$(date +%s)" -lt "$CUT" ]; do
		held
		rs_loop
	done
	RSN=$(sp_count b2r)
	echo "[q305] pooled restart=on leg b2 vs gen 7.8 ($RSN finished; INFORMATION):"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW/b2r"_s*.pgn --p1 b2 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled_restart.txt"
	show < "$W/pooled_restart.txt"
else
	echo "[q305] the restart=on leg skipped (RLEG=$RLEG)"
fi

# ── 3 the remaining outside-judge legs, only when self-play is eligible ──────────────────────────────────────────────────
if [ "$JUDGE" = 1 ]; then
	echo "[q305] $(date '+%H:%M') self-play PASS, z $Z ⇒ outside judges: SF18 3 seeds, SF1.1 ${N11:-(not calibrated: skipped)} 3 seeds, ctl and b2 ($N_EXP legs already played while timed work was held)"
	L=$(next_leg)
	while [ -n "$L" ]; do run_leg $L; T_EX=$(( T_EX + LEG_S )); L=$(next_leg); done
else
	echo "[q305] self-play $VERDICT ⇒ no further outside-judge legs (the form rule needs a self-play pass); $N_EXP legs played while timed work was held are information only"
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
	for f in $O/${j}_q305_s*_*.log; do [ -e "$f" ] || continue; b=$(basename $f .log); b=${b#${j}_q305_s}; row ${b%%_*} ${b#*_} $f; done > /tmp/q305_$j.txt
done
cat /tmp/q305_g18.txt /tmp/q305_s11.txt > /tmp/q305_ext.txt
OPZ=""
if [ -s /tmp/q305_ext.txt ]; then
	if [ "$JUDGE" = 1 ]; then TAG="REGISTERED outside read"; else TAG="outside read, INFORMATION ONLY (self-play $VERDICT)"; fi
	echo "[q305] $(date) per leg (seed arm games W L D; ctl = gen 7.8):"; { sed 's/^/SF18 /' /tmp/q305_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q305_s11.txt; } | show
	echo "[q305] $TAG (pooled SF18 + SF1.1: b2 - ctl z > -1, SF1.1 alone not negative), and each judge alone:"
	cmpr b2 ctl /tmp/q305_ext.txt "POOLED" > /tmp/q305_pooled_ext.txt
	{ cat /tmp/q305_pooled_ext.txt; cmpr b2 ctl /tmp/q305_g18.txt "SF18  "; cmpr b2 ctl /tmp/q305_s11.txt "SF1.1 "; } | show
	OPZ=$(grep -oE 'z [+-][0-9.]+$' /tmp/q305_pooled_ext.txt | sed 's/z //')
	S11D=$(cmpr b2 ctl /tmp/q305_s11.txt "SF1.1 " | grep -oE '[+-][0-9.]+ pp' | sed 's/ pp//')
fi
CR=0; GU=0; for f in $W/sf11_crashes_s*.log; do [ -e "$f" ] || continue; CR=$((CR + $(cnt ' CRASH ' "$f"))); GU=$((GU + $(cnt ' GAVE UP ' "$f"))); done
echo "[q305] SF1.1 crash guard over every guarded leg: $CR crashes caught and restarted, $GU gave up (bestmove 0000)"
if [ "$JUDGE" = 1 ] && awk -v z="$OPZ" -v s="$S11D" 'BEGIN { exit !(z != "" && z + 0 > -1 && s != "" && s + 0 >= 0) }'; then
	echo "[q305] ✅ PASSED the form rule (self-play $LO … $HI, outside pooled z $OPZ > −1, SF1.1 $S11D pp ≥ 0) ⇒ the owner's yes ⇒ B becomes the Stack D incumbent ($KS)"
else
	echo "[q305] NOT PASSED (self-play $VERDICT $LO … $HI, outside pooled z ${OPZ:-not run}, SF1.1 ${S11D:-not run} pp) ⇒ nothing ships; B is registered as a Stack D finalist with this read; C1 runs next"
fi

# ── the time accounting ──────────────────────────────────────────────────────────────────────────────────────────────────
TOT=$(( $(date +%s) - T0 ))
OLD_EX=$(( (12 * SF18_LEG_MIN + 6 * S11_LEG_MIN) * 60 ))
echo "[q305] TIME: gates $(hrs $T_BUILD) · self-play $(hrs $T_SP)${SP_PRIOR:+ (incl. ${SP_PRIOR}s before a resume)} · restart=on leg $(hrs $T_RS) · timed work held $(hrs $T_WAIT), of which outside-judge legs $(hrs $T_EXP) ($N_EXP legs) · outside judges after self-play $(hrs $T_EX) · total $(hrs $TOT) (this run's wall only)"
echo "[q305] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
rm -f "$RESUME"
echo "[q305] $(date) QUEUE 305 DONE"
