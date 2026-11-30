#!/bin/bash
# 2026-11-30 ~18:15, queue #312: S5 STACK D, STAGE 2 — the depth-graded reduction S2d (LMR_FRAC=2) vs gen 7.10, in games at
# 10+0.1 AND 40+0.4. OWNER 11-30: "go ahead with S2d games at both time controls" (after "plan a longer time control read").
# Design: dev_notes/active/STACK-D-STAGE2-DESIGN-2026-11-30.md §3b. Sources committed 3ba8922 (all three knobs default 0):
#  - LMR_FRAC 1: the history term in 1/1024 ply summed with the base, rounded once; LMR_FRAC_ROUND 0 sums today's whole-ply
#    delta and must reproduce the default exactly (the code's gate); ROUND 1 = fixed-depth information only.
#  - LMR_FRAC 2 (S2d): a reduced move also loses at least the depth-graded amount (the log product at LMR_FRAC_DIV 1024, SF11's
#    table and SF18's size, x the material scale, less the history fraction, the child keeping a ply, rounded once). The cap
#    (LMR_RED_CAP 2) then guards only where the graded amount is below 2 plies; a late move loses ~3 plies from ~6 remaining,
#    ~5 at 12. The horizon is byte-equal to today (ROUND 0).
# Both arms run on the new build (s11pgo); the control sends no knobs, the arm LMR_FRAC=2.
#  1 wait for #311 (and its judges, if it passed) to end; production == g710pgo; nothing else running; the sources carry
#    Stage 2; the owner's gaming.pause waited out before the build.
#  2 PGO build chess_engine_uci_s11pgo (profile /mnt/e/chess_data/pgo_s11), NOT installed. GATES:
#    - default == production == 254 / 29,326,268; LMR_FRAC=1 (ROUND 0) == default; v1 250 / 35,310,775-778;
#    - game12 d10: default == production == LMR_FRAC=1 (9/12 2,255,909);
#    - S2d live: its WAC differs from default; [toggles] shows LMR_FRAC=2 with the knob and 0 without;
#    - ☠️ TACTICAL VETO (registered): S2d WAC d10 solved >= 246 (default 254), else no games.
#    Information: LMR_FRAC=1,LMR_FRAC_ROUND=1 WAC and game12; S2d game12; the reduction histograms (Debug true,
#    ENABLE_LMR_COUNTERS=1) on game12 for default and S2d, with S2d's count of moves reduced past today's.
#  3 Self-play s2d vs the control, 10+0.1 UHO, 150-pair chunks, seeds 3121+ (fresh), to 2,000 games.
#  4 Self-play s2d vs the control, 40+0.4 UHO, 100-pair chunks, seeds 31251+ (fresh), to 1,000 games.
#  5 IF either reads PASS (lower 95% > 0): the outside judges at equal nodes, SF18 (1,100 nodes) seeds 312111-3 and SF1.1
#    (320k) seeds 312211-3, ctl and s2d. Held time (the evening block, gaming.pause) plays judge legs meanwhile
#    (information unless a self-play read passes; one game at a time while gaming).
# REGISTERED before any game (s2d vs gen 7.10):
#  - fixed depth: WAC d10 nodes -8 … -35% (more reduction where depth remains), solved 246 … 256; game12 information.
#  - 10+0.1: -20 … +25, centre +3. Per move: nodes -3 … -20%, depth +0.1 … +0.8 ply. Why: at ~12 plies the graded amount
#    passes the cap only in the upper part of the tree; the near-miss guard B added stays at the horizon; D1 (graded SF11
#    table everywhere, no cap) read +2.6 vs gen 7.8 while B read +35.9, so how much the deep part adds is open.
#  - 40+0.4: -15 … +35, centre +10. Per move depth +0.2 … +1.0 ply. Scaling (weak, a direction only): the 40+0.4 Elo
#    exceeds the 10+0.1 Elo. The two reads overlap at ±11 / ±16, so only a large gap is readable.
#  - judges (if run) pooled z > -1, centre +0.5.
#  - The form rule: a PASS at either time control, then pooled outside z > -1 and SF1.1 not negative, then the owner's yes.
#    A PASS at 40+0.4 only (10+0.1 neutral or negative) is the owner's call, reported as time-control dependent.
#    Otherwise nothing ships: S2d is registered as a Stack D finalist with both reads; next: Stage 3 (the tuning pipeline,
#    memory search-params-need-a-texel-like-tuning-pipeline), which re-fits the reduction anyway.
# HOLDS: gaming.pause or q312.pause; the evening block 20:50-00:15; the weekend daytime 09:00-20:50. q312.go lifts the evening
# block and the weekend-day hold (the queue clears q312.go when it is launched). CUTOFF: the second evening block after the
# start (Tue 20:50 when started Mon evening); unfinished reads are reported INCOMPLETE (q312.resume continues them).
# LEG WATCHDOG, RESUME MODE, stall snapshots, .try1 replays: as #311.
# Stop: touch /mnt/e/chess_data/q312.stop (between steps). Never edit this file or the binaries while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q312
GW=/mnt/e/chess_data/r312
P=/mnt/e/chess_data/pgo_s11
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G710="$ND/build_uci/chess_engine_uci_g710pgo"
NEW="$ND/build_uci/chess_engine_uci_s11pgo"
CN=g710
BLOG=/mnt/e/chess_data/q311.log
LOG=/mnt/e/chess_data/q312.log
Q279=/mnt/e/chess_data/q279.log
NFILE=/mnt/e/chess_data/sf11_judge_nodes.txt
STOP=/mnt/e/chess_data/q312.stop
PAUSE=/mnt/e/chess_data/q312.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q312.go
RESUME=/mnt/e/chess_data/q312.resume
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
SEH="$ND/search_engine.h"
SV2="$ND/search_v2.cpp"
DEF="solved 254/300 nodes 29326268"
DEF_G12="solved 9/12 nodes 2255909"
KS="LMR_FRAC=2"
VETO_MIN=246
SF18_LEG_MIN=13
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP" "$GO"; mkdir -p "$W" "$GW"   # the pause files are the owner's: never removed here
if [ -e "$RESUME" ]; then SP_PRIOR=$(tr -dc '0-9' < "$RESUME"); else SP_PRIOR=""; rm -f "$GW"/s2d_s*.pgn "$GW"/s2d_s*.log "$GW"/s2dl_s*.pgn "$GW"/s2dl_s*.log; fi
show() { sed "s/^/[q312]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q312] $(date) stop file before $1 — QUEUE 312 DONE"; exit 0; }; }
kn() { case $1 in ctl) echo "" ;; s2d) echo "$KS" ;; esac; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh|[_]queue_311" >/dev/null; }
timed_ok() { local t; t=$(date +%s); [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ] && [ "$t" -lt "$CUT" ] && ! { [ "$t" -ge "$DS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
light() { local t; t=$(date +%s); [ -e "$GPAUSE" ] || { [ "$t" -ge "$DS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
late_in_block() { local t; t=$(date +%s); [ ! -e "$GPAUSE" ] && [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ $((GE - t)) -lt 6000 ]; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q312] $(date '+%H:%M') guard: games interrupted" ) & GUARD=$!; }
leg_watch() {  # leg log: unchanged for 15 min while its fastchess runs ⇒ an opponent hang ⇒ SIGINT, then SIGKILL the engines
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
		echo "[q312] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ the leg is interrupted (an engine hang)"
		ps -o pid,ppid,stat,wchan:24,etime,args --forest -s "$(ps -o sid= -p "$p" | tr -d ' ')" > "$W/stall_$(basename "$1" .log)_$(date '+%H%M').txt" 2>&1
		echo "[q312] $(date '+%H:%M') watchdog: process snapshot saved to $W/stall_$(basename "$1" .log)_$(date '+%H%M').txt"
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && { echo "[q312] $(date '+%H:%M') watchdog: fastchess still alive ⇒ SIGKILL its engines"; pkill -9 -P "$p"; }
	done ) & WATCH=$!
}
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
cnt() { local c; c=$(grep -c -- "$1" "$2" 2>/dev/null); echo "${c:-0}"; }
sp_count() { local n=0 f; for f in "$GW/$1"_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }

# ── 1 wait for #311, then the machine, production and the sources ─────────────────────────────────────────────────────────
echo "[q312] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #311 (the ±1 re-search, and its judges if it passes) to end"
END=$(date -d 'tomorrow 23:00' +%s)
until grep -qE 'QUEUE 311 (DONE|ABORTED)' "$BLOG" 2>/dev/null; do
	stopped "the start"
	[ "$(date +%s)" -gt "$END" ] && { echo "[q312] ☠️ #311 has not ended by Tue 23:00 — QUEUE 312 ABORTED (nothing built)"; exit 1; }
	sleep 60
done
sleep 20
for i in $(seq 1 30); do pgrep -f "[_]queue_311" >/dev/null || break; sleep 20; done
echo "[q312] $(date '+%Y-%m-%d %H:%M:%S') #311 ended: $(grep -E 'PASSED the form rule|NOT PASSED' "$BLOG" | tail -1 | cut -c1-200 | sed 's/^\[q311\] //')"
cmp -s "$PROD" "$G710" || { echo "[q312] ☠️ production is not g710pgo — QUEUE 312 ABORTED (nothing built)"; exit 1; }
busy && { echo "[q312] ☠️ another job is running — QUEUE 312 ABORTED (nothing built)"; exit 1; }
src_ok=1
[ "$(grep -c '^ *inline int LMR_FRAC = 0;' "$SEH")" = 1 ] || { echo "[q312] source check: LMR_FRAC's default 0 not found"; src_ok=0; }
[ "$(grep -c 'lmr_frac_graded_target(depth_limit, cur_depth, i, current_state, h_frac1024)' "$SV2")" = 1 ] || { echo "[q312] source check: the graded call is missing"; src_ok=0; }
[ "$src_ok" = 1 ] || { echo "[q312] ☠️ the sources are not Stage 2 — QUEUE 312 ABORTED (nothing built)"; exit 1; }
[ -e "$GPAUSE" ] && echo "[q312] $(date '+%H:%M') gaming.pause present ⇒ the build waits"
until [ ! -e "$GPAUSE" ]; do stopped "the build"; sleep 60; done

# ── 2 build (not installed), gates ───────────────────────────────────────────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
stopped "the build"
echo "[q312] $(date '+%H:%M') PGO build (Stage 2 sources; production untouched)"
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_s11gen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_s11gen" name=a option.OwnBook=false st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_s11gen" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 7110 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_s11pgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 || { echo "[q312] ☠️ PGO use build failed — QUEUE 312 ABORTED"; grep -iE 'error' "$W/use.out" | head -8 | show; exit 1; }
else
	echo "[q312] ☠️ PGO gen build failed — QUEUE 312 ABORTED"; grep -iE 'error' "$W/gen.out" | head -8 | show; exit 1
fi
echo "[q312] $(date '+%H:%M') UCI build done; training: $(grep -E '^Games:' "$W/train.log" | tail -1)"
GATE=1
a=$(fp "$NEW" ""); b=$(fp "$PROD" ""); f1=$(fp "$NEW" "LMR_FRAC=1"); f1r=$(fp "$NEW" "LMR_FRAC=1,LMR_FRAC_ROUND=1"); s=$(fp "$NEW" "$KS")
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q312] s11pgo default [$a] == production [$b] ($DEF) · LMR_FRAC=1 (ROUND 0) [$f1] (== default) · v1 [$v1]"
[ "$a" = "$DEF" ] && [ "$b" = "$a" ] && [ "$f1" = "$a" ] && echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' || GATE=0
ga=$(gfp "$NEW" ""); gb=$(gfp "$PROD" ""); gf1=$(gfp "$NEW" "LMR_FRAC=1"); gf1r=$(gfp "$NEW" "LMR_FRAC=1,LMR_FRAC_ROUND=1"); gs=$(gfp "$NEW" "$KS")
echo "[q312] game12 d10: default [$ga] == production [$gb] == LMR_FRAC=1 [$gf1] ($DEF_G12)"
[ "$ga" = "$DEF_G12" ] && [ "$gb" = "$ga" ] && [ "$gf1" = "$ga" ] || GATE=0
SN=$(echo "$s" | grep -oE 'nodes [0-9]+' | awk '{print $2}'); SS=$(echo "$s" | grep -oE 'solved [0-9]+' | awk '{print $2}')
echo "[q312] INFORMATION · LMR_FRAC=1,LMR_FRAC_ROUND=1: WAC [$f1r] game12 [$gf1r] · S2d ($KS): WAC [$s] ($(awk -v n="$SN" 'BEGIN { printf "%+.1f%% nodes", (n / 29326268 - 1) * 100 }'); registered -8 … -35%, solved 246 … 256) game12 [$gs]"
[ -n "$s" ] && [ "$s" != "$a" ] || { echo "[q312] S2d's WAC equals the default: the knob is not live"; GATE=0; }
TG0=$(printf "setoption name Debug value true\nbench $G 1\nquit\n" | "$NEW" 2>&1 | grep -m1 '^\[toggles\]')
TG2=$(printf "setoption name Debug value true\nsetoption name Knobs value $KS\nbench $G 1\nquit\n" | "$NEW" 2>&1 | grep -m1 '^\[toggles\]')
echo "$TG0" | grep -qE '(^| )LMR_FRAC=0( |$)' && echo "$TG2" | grep -qE '(^| )LMR_FRAC=2( |$)' && echo "[q312] [toggles] shows LMR_FRAC=0 at default and 2 with the knob" \
	|| { echo "[q312] [toggles] does not show LMR_FRAC as expected"; GATE=0; }
for arm in default s2d; do
	k="ENABLE_LMR_COUNTERS=1"; [ $arm = s2d ] && k="$KS,ENABLE_LMR_COUNTERS=1"
	printf "setoption name Debug value true\nsetoption name Knobs value $k\nbench $G 10\nquit\n" | "$NEW" > "$W/counters_$arm.txt" 2>&1
	echo "[q312] counters, game12 d10, $arm: $(grep '^\[sv2_lmr\]' "$W/counters_$arm.txt" | tail -1 | grep -oE 'r_hist=[0-9/]+ child_rem_hist=[0-9/]+') · $(grep '^\[sv2_lmr_frac\]' "$W/counters_$arm.txt" | tail -1 | sed 's/^\[sv2_lmr_frac\] //')"
done
[ "$GATE" = 1 ] || { echo "[q312] ☠️ a gate failed — no games — QUEUE 312 ABORTED"; exit 1; }
[ -n "$SS" ] && [ "$SS" -ge "$VETO_MIN" ] || { echo "[q312] ☠️ TACTICAL VETO: S2d solves ${SS:-?} WAC at d10 (< $VETO_MIN) — no games; S2d goes back to design — QUEUE 312 DONE"; exit 0; }
echo "[q312] ✅ every gate equal; the veto passed (S2d solves $SS); the arm's knobs: $KS"
rm -f /tmp/q312_pre.engine.log
timeout 180 "$FC" -engine "cmd=$NEW" name=s2d option.OwnBook=false "option.Knobs=$KS" st=0.05 restart=on \
	-engine "cmd=$NEW" name=$CN option.OwnBook=false st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q312_pre.engine.log level=info engine=true > /tmp/q312_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q312_pre.log)
echo "[q312] preflight (restart=on): $(grep -E '^Games:' /tmp/q312_pre.log | tail -1) · warnings $WN · echoes the knob $(grep -cF "$KS" /tmp/q312_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q312_pre.log || { echo "[q312] ☠️ preflight failed — no games — QUEUE 312 ABORTED"; exit 1; }
T_BUILD=$(( $(date +%s) - T0 ))

# SF1.1's node count: an override file, else the #279 rung nearest 50% if it lies in 35-65%
N11=$(cat "$NFILE" 2>/dev/null | tr -dc '0-9')
[ -z "$N11" ] && N11=$(grep -E '^\[q279\] +SF1\.1 +[0-9]+ nodes:' "$Q279" | awk '{ gsub(/%/, "", $7); d = $7 - 50; if (d < 0) d = -d; if (best == "" || d < bd) { best = $3; bd = d; sc = $7 } } END { if (best != "" && sc >= 35 && sc <= 65) print best }')
S11_LEG_MIN=32
echo "[q312] SF1.1 judge: ${N11:-none} nodes · crash guard $([ -e "$GOK" ] && echo 'APPROVED now (each leg re-checks)' || echo 'not approved yet (each leg re-checks; raw SF1.1 until then)')"

# ── the outside judges' legs (played while timed work is held, and after a self-play pass) ──────────────────────────────
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
LEGS="g18:1:ctl g18:1:s2d s11:1:s2d s11:1:ctl g18:2:s2d g18:2:ctl s11:2:ctl s11:2:s2d g18:3:ctl g18:3:s2d s11:3:s2d s11:3:ctl"
T_EX=0; T_EXP=0; N_EXP=0; FAILED=" "; TRIED=" "
leg_seed() { case $1 in g18) echo $((312110 + $2)) ;; s11) echo $((312210 + $2)) ;; esac; }
leg_done() { grep -qE '^Games: 250,' "$O/${1}_q312_s$(leg_seed $1 $2)_$3.log" 2>/dev/null; }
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
		*" $1:$2:$3 "*) FAILED="$FAILED$1:$2:$3 "; echo "[q312] ☠️ leg $1 $2 $3 incomplete twice — given up" ;;
		*) TRIED="$TRIED$1:$2:$3 "
		   local base=$O/${1}_q312_s$(leg_seed $1 $2)_$3
		   mv -f "$base.log" "$base.try1.log" 2>/dev/null; mv -f "$base.pgn" "$base.try1.pgn" 2>/dev/null
		   echo "[q312] leg $1 $2 $3 incomplete: its files kept as .try1, replayed once" ;;
	esac
}
s11cmd() {  # seed, arm: sets S11CMD (raw SF1.1, or the crash guard around it once approved) and S11LOG (its crash log)
	S11CMD=$SF1; S11LOG=""
	[ -e "$GOK" ] || return 0
	mkdir -p /tmp/q312_g; S11LOG=$W/sf11_crashes_s$1_$2.log
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q312_g/s$1_$2.sh
	chmod +x /tmp/q312_g/s$1_$2.sh; S11CMD=/tmp/q312_g/s$1_$2.sh
}
ext_chunk() {  # judge (g18 | s11), seed, arm
	local j=$1 seed=$2 a=$3 k f=$O/${1}_q312_s$2_$3.log opp t cj=3 gl=""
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
		-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=$O/${j}_q312_s${seed}_$a.pgn notation=san nodes=true append=false > "$f" 2>&1
	kill $WATCH 2>/dev/null
	LEG_S=$(( $(date +%s) - t ))
	[ "$j" = s11 ] && { [ -n "$S11LOG" ] && gl=" · guarded: $(cnt ' CRASH ' "$S11LOG") crashes caught, $(cnt ' GAVE UP ' "$S11LOG") gave up" || gl=" · raw SF1.1"; }
	echo "[q312] $(date '+%H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' "$f") · ${LEG_S}s · concurrency $cj$gl"
}

# ── 3 / 4 self-play at both time controls; held time plays outside-judge legs ───────────────────────────────────────────
# the next evening block (or the one in progress before 00:15); the cutoff is the evening block after it
NOW=$(date +%s); GS=$(date -d 'today 20:50' +%s)
[ "$NOW" -lt "$(date -d 'today 00:15' +%s)" ] && GS=$(date -d 'yesterday 20:50' +%s)
GE=$(( GS + 12300 )); CUT=$(( GS + 86400 ))
# the weekend-day hold: 09:00 to the evening block on a Saturday or Sunday (an empty window on a weekday)
DS=$GS; [ "$(date -d @$GS +%u)" -ge 6 ] && DS=$(( GS - 42600 ))
echo "[q312] $(date '+%H:%M') self-play s2d vs gen 7.10, 10+0.1 then 40+0.4 (no timed work $(date -d @$DS '+%a %H:%M') to $(date -d @$GE '+%a %H:%M') unless q312.go; q312.pause or gaming.pause holds; cutoff $(date -d @$CUT '+%a %H:%M'))"
SEQ=$(ls "$GW"/s2d_s*.pgn 2>/dev/null | wc -l); LSEQ=$(ls "$GW"/s2dl_s*.pgn 2>/dev/null | wc -l); T_SP=${SP_PRIOR:-0}; T_LT=0; T_WAIT=0
[ -e "$RESUME" ] && echo "[q312] RESUMED: $(sp_count s2d) games at 10+0.1 kept from $SEQ chunk files, $(sp_count s2dl) at 40+0.4 from $LSEQ, ${SP_PRIOR}s of self-play already played"
sp_chunk() {  # prefix (s2d = 10+0.1, s2dl = 40+0.4); returns 1 when it has its target
	local x=$1 n left pairs seed f t tc target per
	case $x in
		s2d)  tc=10+0.1; target=2000; per=150; SEQ=$((SEQ + 1)); seed=$((3120 + SEQ)) ;;
		s2dl) tc=40+0.4; target=1000; per=100; LSEQ=$((LSEQ + 1)); seed=$((31250 + LSEQ)) ;;
	esac
	n=$(sp_count $x); left=$(( (target - n + 1) / 2 ))
	if [ $left -le 0 ]; then [ $x = s2d ] && SEQ=$((SEQ - 1)) || LSEQ=$((LSEQ - 1)); return 1; fi
	pairs=$(( left < per ? left : per )); f=$GW/${x}_s$seed
	echo "[q312] $(date '+%H:%M') self-play $x ($tc): $n finished, chunk seed $seed, $pairs pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=s2d option.OwnBook=false "option.Knobs=$KS" tc=$tc timemargin=250 \
		-engine "cmd=$NEW" name=$CN option.OwnBook=false tc=$tc timemargin=250 \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null
	[ $x = s2d ] && T_SP=$(( T_SP + $(date +%s) - t )) || T_LT=$(( T_LT + $(date +%s) - t ))
	echo "[q312] $(date '+%H:%M') $x s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	return 0
}
held() {  # waits out a hold on timed work, playing outside-judge legs meanwhile
	local t L
	t=$(date +%s)
	until timed_ok || [ "$(date +%s)" -ge "$CUT" ]; do
		stopped "the self-play"
		L=$(next_leg)
		late_in_block && L=""
		if [ -n "$L" ]; then
			echo "[q312] $(date '+%H:%M') timed work held ⇒ an outside-judge leg on the free box: $L$(light && echo ' (light: one game at a time)')"
			run_leg $L; T_EXP=$(( T_EXP + LEG_S )); N_EXP=$((N_EXP + 1))
			timed_ok && echo "[q312] $(date '+%H:%M') the hold lifted during that leg; timed games resume now"
		else
			sleep 30
		fi
	done
	T_WAIT=$(( T_WAIT + $(date +%s) - t ))
}
read_tc() {  # prefix, label, registered: pooled report and verdict; sets V_<prefix>, LO, HI
	local x=$1 n
	n=$(sp_count $x)
	echo "[q312] pooled self-play s2d vs gen 7.10 at $2 ($n finished; registered $3):"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW/$x"_s*.pgn --p1 s2d 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled_$x.txt"
	show < "$W/pooled_$x.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/pooled_$x.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/pooled_$x.txt" | head -1 | sed 's/… //; s/)//')
	local tgt=2000; [ $x = s2dl ] && tgt=1000
	if [ "$n" -lt "$tgt" ]; then V="INCOMPLETE ($n of $tgt by the cutoff)"
	elif awk -v l="$LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }'; then V="PASS"
	elif awk -v h="$HI" 'BEGIN { exit !(h != "" && h + 0 < 0) }'; then V="FAIL"
	else V="NEUTRAL"; fi
	echo "[q312] self-play read at $2: $V (95% $LO … $HI; pass = lower > 0, neutral = within ±2σ, fail = upper < 0)"
}
while [ "$(sp_count s2d)" -lt 2000 ] && [ "$(date +%s)" -lt "$CUT" ]; do
	held
	while timed_ok; do stopped "a 10+0.1 chunk"; sp_chunk s2d || break; done
done
read_tc s2d "10+0.1" "-20 … +25, centre +3"; VS="$V"; LOS="$LO"; HIS="$HI"
echo "[q312] $(date '+%H:%M') == 40+0.4: s2d vs gen 7.10 to 1,000 games"
while [ "$(sp_count s2dl)" -lt 1000 ] && [ "$(date +%s)" -lt "$CUT" ]; do
	held
	while timed_ok; do stopped "a 40+0.4 chunk"; sp_chunk s2dl || break; done
done
read_tc s2dl "40+0.4" "-15 … +35, centre +10"; VL="$V"; LOL="$LO"; HIL="$HI"
echo "[q312] both reads: 10+0.1 $VS ($LOS … $HIS) · 40+0.4 $VL ($LOL … $HIL) (registered direction, weak: 40+0.4 above 10+0.1)"
JUDGE=0; { [ "$VS" = "PASS" ] || [ "$VL" = "PASS" ]; } && JUDGE=1

# ── 5 the remaining outside-judge legs, only when a self-play read passed ────────────────────────────────────────────────
if [ "$JUDGE" = 1 ]; then
	echo "[q312] $(date '+%H:%M') a self-play PASS ⇒ outside judges: SF18 3 seeds, SF1.1 ${N11:-(not calibrated: skipped)} 3 seeds, ctl and s2d ($N_EXP legs already played while timed work was held)"
	L=$(next_leg)
	while [ -n "$L" ]; do run_leg $L; T_EX=$(( T_EX + LEG_S )); L=$(next_leg); done   # node-limited: one game at a time in a hold
else
	echo "[q312] no self-play PASS ⇒ no further outside-judge legs (the form rule needs a pass); $N_EXP legs played while timed work was held are information only"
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
	for f in $O/${j}_q312_s*_*.log; do [ -e "$f" ] || continue; case "$f" in *.try1.log) continue ;; esac; b=$(basename $f .log); b=${b#${j}_q312_s}; row ${b%%_*} ${b#*_} $f; done > /tmp/q312_$j.txt
done
cat /tmp/q312_g18.txt /tmp/q312_s11.txt > /tmp/q312_ext.txt
OPZ=""
if [ -s /tmp/q312_ext.txt ]; then
	if [ "$JUDGE" = 1 ]; then TAG="REGISTERED outside read"; else TAG="outside read, INFORMATION ONLY (no self-play pass)"; fi
	echo "[q312] $(date) per leg (seed arm games W L D; ctl = gen 7.10):"; { sed 's/^/SF18 /' /tmp/q312_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q312_s11.txt; } | show
	echo "[q312] $TAG (pooled SF18 + SF1.1: s2d - ctl z > -1, SF1.1 alone not negative), and each judge alone:"
	cmpr s2d ctl /tmp/q312_ext.txt "POOLED" > /tmp/q312_pooled_ext.txt
	{ cat /tmp/q312_pooled_ext.txt; cmpr s2d ctl /tmp/q312_g18.txt "SF18  "; cmpr s2d ctl /tmp/q312_s11.txt "SF1.1 "; } | show
	OPZ=$(grep -oE 'z [+-][0-9.]+$' /tmp/q312_pooled_ext.txt | sed 's/z //')
	S11D=$(cmpr s2d ctl /tmp/q312_s11.txt "SF1.1 " | grep -oE '[+-][0-9.]+ pp' | sed 's/ pp//')
fi
CR=0; GU=0; for f in $W/sf11_crashes_s*.log; do [ -e "$f" ] || continue; CR=$((CR + $(cnt ' CRASH ' "$f"))); GU=$((GU + $(cnt ' GAVE UP ' "$f"))); done
echo "[q312] SF1.1 crash guard over every guarded leg: $CR crashes caught and restarted, $GU gave up (bestmove 0000)"
if [ "$JUDGE" = 1 ] && awk -v z="$OPZ" -v s="$S11D" 'BEGIN { exit !(z != "" && z + 0 > -1 && s != "" && s + 0 >= 0) }'; then
	if [ "$VS" = "PASS" ]; then
		echo "[q312] ✅ PASSED the form rule (10+0.1 $LOS … $HIS, 40+0.4 $VL $LOL … $HIL, outside pooled z $OPZ > −1, SF1.1 $S11D pp ≥ 0) ⇒ the owner's yes ⇒ LMR_FRAC 2 joins the shipped preset (a new build)"
	else
		echo "[q312] ✅ PASSED at 40+0.4 only (10+0.1 $VS $LOS … $HIS; 40+0.4 $LOL … $HIL; outside pooled z $OPZ, SF1.1 $S11D pp) ⇒ time-control dependent: the owner's call"
	fi
else
	echo "[q312] NOT PASSED (10+0.1 $VS $LOS … $HIS · 40+0.4 $VL $LOL … $HIL · outside pooled z ${OPZ:-not run}, SF1.1 ${S11D:-not run} pp) ⇒ nothing ships; S2d is registered as a Stack D finalist with both reads; next: Stage 3 (the tuning pipeline)"
fi

# ── the time accounting ──────────────────────────────────────────────────────────────────────────────────────────────────
TOT=$(( $(date +%s) - T0 ))
echo "[q312] TIME: build + gates $(hrs $T_BUILD) · 10+0.1 $(hrs $T_SP)${SP_PRIOR:+ (incl. ${SP_PRIOR}s before a resume)} · 40+0.4 $(hrs $T_LT) · timed work held $(hrs $T_WAIT), of which outside-judge legs $(hrs $T_EXP) ($N_EXP legs) · outside judges after self-play $(hrs $T_EX) · total $(hrs $TOT) (this run's wall only)"
echo "[q312] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
rm -f "$RESUME"
echo "[q312] $(date) QUEUE 312 DONE"
