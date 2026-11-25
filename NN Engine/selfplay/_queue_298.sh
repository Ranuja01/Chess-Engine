#!/bin/bash
# 2026-11-25 ~15:45, queue #298: the HYGIENE CONFIRMATION BUNDLE vs gen 7.7, s8pgo, the TM iteration cap on BOTH arms.
# Chained after #297 and the SF1.1 guard check. Owner 11-25 ~15:40: "yeah sounds good".
# Why (register §10 item 4, items 16-27): under the owner's 11-20 rule a hygiene fix (a statable invariant, one right form,
# no constant) ships on "not harmful"; every item that cleared its own self-play (z > −1) is confirmed TOGETHER against
# production before the ship, because search changes interact. Members and their own reads (all vs gen 7.7):
#   S2-3   SV2_FUT_BOUND=1    a futility-pruned node's fail-soft bound raised to the futility value   #280 +1.4  (z ≈ +0.2)
#   S2-6   ROOT_M0_CUT=1      the root loop's own rule after move 0                                    #283 +1.7  (z ≈ +0.3)
#   S2-5   DECAY_FIX=3        middlegame roots take an explicit decay interval (DECAY_MG 150k)         #290 +6.6  (z ≈ +1.1;
#                             restart=on, the UI regime: +16.0, z ≈ +1.9)
#   S2-2   QPREC_FIX=3        the qsearch rule in check and inside a null subtree                      #292 +5.7  (z ≈ +1.0;
#                             endgame starts z ≈ +1.6)
#   sweep3 HYG_FIX=31         S2-8, S2-11, S2-16, S2-17, S2-32                                         #293 −4.7  (z −0.77)
#   S2-4+10 PS_SCOUT_FIX=1,PS_TT_PROBE_FIX=1,PS_TT_FLAG_FIX=1  the pre-search trio                    #294 +7.5  (z +1.28;
#                             outside pooled z −0.56)
#   S2-7+18 PV_FIX=3          ONLY if #297 cleared both halves (self-play z > −1 AND its registered outside pooled z > −1);
#                             decided from q297.log when this queue starts, and printed.
# Not in it: the mate bundle (parked, z −1.26), S2-29 TT_REPL_FIX=7 (a form item, NEUTRAL, parked), S2-1 CHECK_EXT_FORM.
# BOTH ARMS carry TM_ITER_CAP=300,TM_ITER_FLOOR=100 (owner 11-25: the TM cap goes into gen 7.8 on its own #295 evidence),
# so this read measures the hygiene fixes alone. No counting on either side.
# JUDGING: self-play first; the outside judges when self-play z > −1 (3 SF18 + 3 SF1.1 seeds pooled, the 11-23 trial rule).
# SF1.1 legs go through selfplay/sf11_guard.py (catch-and-restart, every crash counted) ONLY if the file
# /mnt/e/chess_data/sf11_guard/APPROVED exists when the leg starts (written after the guard check is read); else raw SF1.1.
# Holds of timed work play judge legs meanwhile (light: one game at a time while gaming.pause exists); they count only if
# self-play is eligible. gaming.pause or q298.pause holds timed work.
# RESUME MODE: before relaunching after an interruption, copy q298.log to q298_part1.log, move any chunk that did not finish
# to a set-aside folder unread, and write the self-play seconds already played into /mnt/e/chess_data/q298.resume; complete
# chunks are kept, SEQ comes from their files, and q298.resume is removed at DONE.
#  1 Wait for #297 and the guard check; production must be g77pgo; nothing else running. GATES on s8pgo: default 254 /
#    35,922,538 == g77pgo; the TM cap alone == default (no soft limit in bench); EACH member alone == the value its own queue
#    recorded and ≠ default (S2-3 252 / 36,716,126 · S2-6 252 / 36,311,917 · S2-5 254 / 35,954,994 · S2-2 254 / 36,028,614 ·
#    HYG 257 / 35,665,589 · trio 253 / 35,467,310 · PV 248 / 36,044,794); the bundle ≠ default and the bundle + TM cap ==
#    the bundle (its WAC and game12 values are recorded here, new); v1 250 / 35,310,775-778; game12 default == g77pgo.
#  2 Self-play bu vs gen 7.7 (both capped), 10+0.1 UHO, 150-pair chunks, seeds 2981+, to 2,000 games.
#  3 IF self-play z > −1: the outside judges, SF18 (1,100 nodes) seeds 298111-3 and SF1.1 (320k) seeds 298211-3, ctl and bu.
# REGISTERED before any game (bu vs gen 7.7, both with the TM cap):
#  - self-play −4 … +14, centre +6. The members' own point reads sum to ≈ +18 (+ PV), but each was selected on passing
#    (regression to the mean), and three act on the same pruning / root paths (S2-3, S2-6, the trio), where search changes
#    are antagonistic. CONFIRMED half 1 if z > −1.
#  - games: nodes per move −2 … +2%, depth −0.1 … +0.1 ply, time per move unchanged (both arms capped).
#  - outside judges at equal nodes: pooled bu − ctl z > −1, centre +0.5 pp (SF18 leaned +, SF1.1 − on the trio). CONFIRMED
#    half 2 if z > −1.
#  - both halves ⇒ the owner's yes ⇒ the gen 7.8 build (the bundle + the TM cap as defaults). Either half missed ⇒ nothing
#    ships; leave-one-out with a dilution control, HYG_FIX=31 first (the weakest member alone), S2-5's mode 3 vs mode 1
#    match as the backup item.
# LIGHT HOLDS (owner 11-21 18:50): while gaming.pause exists or in the evening block, the outside-judge legs play ONE game at
# a time (-concurrency 1), and in the block no leg starts within 100 min of its end. Other holds keep -concurrency 3.
# LEG WATCHDOG (after #289's SF1.1 hang): a judge leg's log unchanged for 15 min while its fastchess runs ⇒ SIGINT that
# fastchess, SIGKILL its engines 60 s later if it is still alive; the leg is then incomplete (replayed once, then given up).
# Stop: touch /mnt/e/chess_data/q298.stop (between steps). Never edit this file or the binaries while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
GCHK=/mnt/e/chess_data/sf11_guard/check.log
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q298
GW=/mnt/e/chess_data/r298
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G77="$ND/build_uci/chess_engine_uci_g77pgo"
NEW="$ND/build_uci/chess_engine_uci_s8pgo"
BASE="TM_ITER_CAP=300,TM_ITER_FLOOR=100"
QPREV=/mnt/e/chess_data/q297.log
BLOG=/mnt/e/chess_data/build_s8.log
LOG=/mnt/e/chess_data/q298.log
Q279=/mnt/e/chess_data/q279.log
NFILE=/mnt/e/chess_data/sf11_judge_nodes.txt
STOP=/mnt/e/chess_data/q298.stop
PAUSE=/mnt/e/chess_data/q298.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q298.go
RESUME=/mnt/e/chess_data/q298.resume
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
SF18_LEG_MIN=13   # an SF18 leg (250 g) in #274: 12.5-13.5 min
RLEG=0            # no restart=on leg
RTARGET=1000
# the members, each "knobs:solved:nodes" as its own queue recorded it (WAC d10 bench)
UNITS="SV2_FUT_BOUND=1:252/300:36716126 ROOT_M0_CUT=1:252/300:36311917 DECAY_FIX=3:254/300:35954994 QPREC_FIX=3:254/300:36028614 HYG_FIX=31:257/300:35665589 PS_SCOUT_FIX=1,PS_TT_PROBE_FIX=1,PS_TT_FLAG_FIX=1:253/300:35467310"
PVUNIT="PV_FIX=3:248/300:36044794"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP" "$GO"; mkdir -p "$W" "$GW"   # the pause files are the owner's: never removed here
if [ -e "$RESUME" ]; then SP_PRIOR=$(tr -dc '0-9' < "$RESUME"); else SP_PRIOR=""; rm -f "$GW"/bu_s*.pgn "$GW"/bu_s*.log "$GW"/bur_s*.pgn "$GW"/bur_s*.log; fi   # complete outside-judge legs (pre-played during holds) are kept and reused
CN=g77tm
KS=""
show() { sed "s/^/[q298]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q298] $(date) stop file before $1 — QUEUE 298 DONE"; exit 0; }; }
kn() { case $1 in ctl) echo "$BASE" ;; bu) echo "${BASE:+$BASE,}$KS" ;; esac; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh" >/dev/null; }
timed_ok() { local t; t=$(date +%s); [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ] && [ "$t" -lt "$CUT" ] && ! { [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
light() { local t; t=$(date +%s); [ -e "$GPAUSE" ] || { [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
late_in_block() { local t; t=$(date +%s); [ ! -e "$GPAUSE" ] && [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ $((GE - t)) -lt 6000 ]; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q298] $(date '+%H:%M') guard: games interrupted" ) & GUARD=$!; }
leg_watch() {  # leg log: unchanged for 15 min while its fastchess runs ⇒ an opponent hang ⇒ SIGINT, then SIGKILL the engines
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
		echo "[q298] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ the leg is interrupted (an engine hang)"
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && { echo "[q298] $(date '+%H:%M') watchdog: fastchess still alive ⇒ SIGKILL its engines"; pkill -9 -P "$p"; }
	done ) & WATCH=$!
}
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
cnt() { local c; c=$(grep -c -- "$1" "$2" 2>/dev/null); echo "${c:-0}"; }
sp_count() { local n=0 f; for f in "$GW/$1"_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
echo "[q298] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #297 and the SF1.1 guard check"
until { grep -qE 'QUEUE 297 (DONE|ABORTED)' "$QPREV" 2>/dev/null || ! pgrep -f "[_]queue_297.sh" >/dev/null; } \
	&& { grep -qE 'SF11G CHECK DONE|NOT RUN' "$GCHK" 2>/dev/null || ! pgrep -f "[_]side_sf11_guard_check.sh" >/dev/null; } \
	&& ! pgrep -f "[_]build_s8.sh|[_]side_s8_age.sh" >/dev/null; do stopped "the start"; sleep 30; done
sleep 20
cmp -s "$PROD" "$G77" || { echo "[q298] ☠️ production is not g77pgo — QUEUE 298 ABORTED"; exit 1; }
[ -x "$NEW" ] || { echo "[q298] ☠️ $NEW missing — QUEUE 298 ABORTED"; exit 1; }
grep -q 'every s8pgo gate passed — s8pgo usable' "$BLOG" 2>/dev/null || { echo "[q298] ☠️ the s8 build did not pass its gates — QUEUE 298 ABORTED"; exit 1; }
busy && { echo "[q298] ☠️ another job is running — QUEUE 298 ABORTED"; exit 1; }
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q298] $START start"

# ── does S2-7 + S2-18 (PV_FIX=3) join? Only on both of #297's halves ───────────────────────────────────────────────────
PVIN=0; PZ=""; OZ=""
if grep -q 'QUEUE 297 DONE' "$QPREV" 2>/dev/null; then
	PZ=$(grep -oE 'HYGIENE read: z [+-]?[0-9.]+' "$QPREV" | tail -1 | grep -oE '[+-]?[0-9.]+$')
	grep -q 'REGISTERED outside read' "$QPREV" && OZ=$(grep -E '^\[q297\] +POOLED pv ' "$QPREV" | tail -1 | grep -oE 'z [+-][0-9.]+$' | sed 's/z //')
	awk -v a="$PZ" -v b="$OZ" 'BEGIN { exit !(a != "" && b != "" && a + 0 > -1 && b + 0 > -1) }' && PVIN=1
fi
if [ "$PVIN" = 1 ]; then
	UNITS="$UNITS $PVUNIT"
	echo "[q298] S2-7 + S2-18 (PV_FIX=3) JOINS: #297 self-play z $PZ > −1 and its registered outside pooled z $OZ > −1"
else
	echo "[q298] S2-7 + S2-18 (PV_FIX=3) stays OUT: #297 self-play z ${PZ:-?}, registered outside pooled z ${OZ:-(not run)} (both must be > −1)"
fi
echo "[q298] BASE (both arms) = $BASE, the TM iteration cap; the bundle = the base + $(echo $UNITS | wc -w) members"

# ── 1 gates (no rebuild) ─────────────────────────────────────────────────────────────────────────────────────────────────
a=$(fp "$NEW" ""); b=$(fp "$G77" ""); t=$(fp "$NEW" "$BASE")
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q298] s8pgo default [$a] == g77pgo [$b] (254 / 35922538) · the TM cap alone [$t] (== default: no soft limit in bench) · v1 [$v1]"
GATE=1
[ "$a" = "solved 254/300 nodes 35922538" ] && [ "$b" = "$a" ] && [ "$t" = "$a" ] && echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' || GATE=0
echo "[q298] each member alone (must equal its own queue's record and differ from default):"
for U in $UNITS; do
	IFS=: read -r u s n <<< "$U"
	v=$(fp "$NEW" "$u")
	if [ "$v" = "solved $s nodes $n" ] && [ "$v" != "$a" ]; then echo "[q298]   $u [$v] ✓"; else echo "[q298]   $u [$v] ✗ (recorded solved $s nodes $n)"; GATE=0; fi
	KS="${KS:+$KS,}$u"
done
k=$(fp "$NEW" "$KS"); kb=$(fp "$NEW" "$BASE,$KS")
ga=$(gfp "$NEW" ""); gb=$(gfp "$G77" ""); gk=$(gfp "$NEW" "$KS")
echo "[q298] the bundle [$k] (≠ default; recorded here) · bundle + TM cap [$kb] (== the bundle) · game12 d10 default [$ga] == g77 [$gb] · the bundle [$gk]"
[ -n "$k" ] && [ "$k" != "$a" ] && [ "$kb" = "$k" ] && [ -n "$ga" ] && [ "$ga" = "$gb" ] && [ -n "$gk" ] || GATE=0
[ "$GATE" = 1 ] || { echo "[q298] ☠️ a gate failed — no games — QUEUE 298 ABORTED"; exit 1; }
echo "[q298] ✅ every gate equal · bundle knobs: $KS"
rm -f /tmp/q298_pre.engine.log
timeout 180 "$FC" -engine "cmd=$NEW" name=bu option.OwnBook=false "option.Knobs=$(kn bu)" st=0.05 restart=on \
	-engine "cmd=$NEW" name=$CN option.OwnBook=false "option.Knobs=$(kn ctl)" st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q298_pre.engine.log level=info engine=true > /tmp/q298_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q298_pre.log)
echo "[q298] preflight (restart=on): $(grep -E '^Games:' /tmp/q298_pre.log | tail -1) · warnings $WN · echoes the bundle $(grep -cF "$KS" /tmp/q298_pre.engine.log) · echoes the base $(grep -cF "$BASE" /tmp/q298_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q298_pre.log || { echo "[q298] ☠️ preflight failed — no games — QUEUE 298 ABORTED"; exit 1; }
T_BUILD=$(( $(date +%s) - T0 ))

# SF1.1's node count: an override file, else the #279 rung nearest 50% if it lies in 35-65%
N11=$(cat "$NFILE" 2>/dev/null | tr -dc '0-9')
[ -z "$N11" ] && N11=$(grep -E '^\[q279\] +SF1\.1 +[0-9]+ nodes:' "$Q279" | awk '{ gsub(/%/, "", $7); d = $7 - 50; if (d < 0) d = -d; if (best == "" || d < bd) { best = $3; bd = d; sc = $7 } } END { if (best != "" && sc >= 35 && sc <= 65) print best }')
RUNG_MIN=$(awk -v n="$N11" '$0 ~ "rung SF1.1 nodes=" n " " { split($2, a, ":"); s = a[1] * 60 + a[2] } $0 ~ "[]] [0-9:]+ nodes=" n ":" { split($2, b, ":"); e = b[1] * 60 + b[2] } END { if (s != "" && e != "") print e - s }' "$Q279")
S11_LEG_MIN=$(awk -v r="${RUNG_MIN:-10}" 'BEGIN { printf "%.0f", r * 2.5 }')
echo "[q298] SF1.1 judge: ${N11:-none} nodes (100 g took ${RUNG_MIN:-?} min in #279 ⇒ ~$S11_LEG_MIN min per 250-game leg) · crash guard $([ -e "$GOK" ] && echo 'APPROVED now (each leg re-checks)' || echo 'not approved yet (each leg re-checks; raw SF1.1 until then)')"

# ── the outside judges' legs (played while timed work is held, and after a self-play pass) ──────────────────────────────
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
LEGS="g18:1:ctl g18:1:bu s11:1:bu s11:1:ctl g18:2:bu g18:2:ctl s11:2:ctl s11:2:bu g18:3:ctl g18:3:bu s11:3:bu s11:3:ctl"
T_EX=0; T_EXP=0; N_EXP=0; FAILED=" "; TRIED=" "
leg_seed() { case $1 in g18) echo $((298110 + $2)) ;; s11) echo $((298210 + $2)) ;; esac; }
leg_done() { grep -qE '^Games: 250,' "$O/${1}_q298_s$(leg_seed $1 $2)_$3.log" 2>/dev/null; }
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
		*" $1:$2:$3 "*) FAILED="$FAILED$1:$2:$3 "; echo "[q298] ☠️ leg $1 $2 $3 incomplete twice — given up" ;;
		*) TRIED="$TRIED$1:$2:$3 " ;;
	esac
}
s11cmd() {  # seed, arm: sets S11CMD (raw SF1.1, or the crash guard around it once approved) and S11LOG (its crash log)
	S11CMD=$SF1; S11LOG=""
	[ -e "$GOK" ] || return 0
	mkdir -p /tmp/q298_g; S11LOG=$W/sf11_crashes_s$1_$2.log
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q298_g/s$1_$2.sh
	chmod +x /tmp/q298_g/s$1_$2.sh; S11CMD=/tmp/q298_g/s$1_$2.sh
}
ext_chunk() {  # judge (g18 | s11), seed, arm
	local j=$1 seed=$2 a=$3 k f=$O/${1}_q298_s$2_$3.log opp t cj=3 gl=""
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
		-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=$O/${j}_q298_s${seed}_$a.pgn notation=san nodes=true append=false > "$f" 2>&1
	kill $WATCH 2>/dev/null
	LEG_S=$(( $(date +%s) - t ))
	[ "$j" = s11 ] && { [ -n "$S11LOG" ] && gl=" · guarded: $(cnt ' CRASH ' "$S11LOG") crashes caught, $(cnt ' GAVE UP ' "$S11LOG") gave up" || gl=" · raw SF1.1"; }
	echo "[q298] $(date '+%H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' "$f") · ${LEG_S}s · concurrency $cj$gl"
}

# ── 2 self-play first; held time plays outside-judge legs ────────────────────────────────────────────────────────────────
# the next evening block (or the one in progress before 00:15), and the cutoff 10:40 the morning after it
NOW=$(date +%s); GS=$(date -d 'today 20:50' +%s)
[ "$NOW" -lt "$(date -d 'today 00:15' +%s)" ] && GS=$(date -d 'yesterday 20:50' +%s)
GE=$(( GS + 12300 )); CUT=$(( GE + 37500 ))
echo "[q298] $(date '+%H:%M') self-play bu vs gen 7.7 + TM cap (no timed work $(date -d @$GS '+%a %H:%M') to $(date -d @$GE '+%a %H:%M') unless q298.go; q298.pause or gaming.pause holds; cutoff $(date -d @$CUT '+%a %H:%M'))"
SEQ=$(ls "$GW"/bu_s*.pgn 2>/dev/null | wc -l); RSEQ=$(ls "$GW"/bur_s*.pgn 2>/dev/null | wc -l); T_SP=${SP_PRIOR:-0}; T_RS=0; T_WAIT=0
[ -e "$RESUME" ] && echo "[q298] RESUMED: $(sp_count bu) self-play games kept from $SEQ chunk files, $(sp_count bur) restart-leg games from $RSEQ, ${SP_PRIOR}s of self-play already played (part 1 log q298_part1.log)"
sp_chunk() {  # arm; returns 1 when the arm already has 2,000
	local a=$1 n left pairs seed f t
	n=$(sp_count $a); left=$(( (2000 - n + 1) / 2 )); [ $left -le 0 ] && return 1
	pairs=$(( left < 150 ? left : 150 )); SEQ=$((SEQ + 1)); seed=$((2980 + SEQ)); f=$GW/${a}_s$seed
	echo "[q298] $(date '+%H:%M') self-play $a: $n finished, chunk seed $seed, $pairs pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=$a option.OwnBook=false "option.Knobs=$(kn $a)" tc=10+0.1 timemargin=250 \
		-engine "cmd=$NEW" name=$CN option.OwnBook=false "option.Knobs=$(kn ctl)" tc=10+0.1 timemargin=250 \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
	echo "[q298] $(date '+%H:%M') $a s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	return 0
}
rs_chunk() {  # arm; the restart=on leg (a fresh process per game for both engines); returns 1 at RTARGET
	local a=$1 n left pairs seed f t
	n=$(sp_count ${a}r); left=$(( (RTARGET - n + 1) / 2 )); [ $left -le 0 ] && return 1
	pairs=$(( left < 150 ? left : 150 )); RSEQ=$((RSEQ + 1)); seed=$((29890 + RSEQ)); f=$GW/${a}r_s$seed
	echo "[q298] $(date '+%H:%M') restart=on leg $a: $n finished, chunk seed $seed, $pairs pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=$a option.OwnBook=false "option.Knobs=$(kn $a)" tc=10+0.1 timemargin=250 restart=on \
		-engine "cmd=$NEW" name=$CN option.OwnBook=false "option.Knobs=$(kn ctl)" tc=10+0.1 timemargin=250 restart=on \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null; T_RS=$(( T_RS + $(date +%s) - t ))
	echo "[q298] $(date '+%H:%M') $a restart s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	return 0
}
sp_loop() { while timed_ok; do stopped "a self-play chunk"; sp_chunk bu || break; done; }
rs_loop() { while timed_ok; do stopped "a restart-leg chunk"; rs_chunk bu || break; done; }
held() {  # waits out a hold on timed work, playing outside-judge legs meanwhile
	local t L
	t=$(date +%s)
	until timed_ok || [ "$(date +%s)" -ge "$CUT" ]; do
		stopped "the self-play"
		L=$(next_leg)
		late_in_block && L=""
		if [ -n "$L" ]; then
			echo "[q298] $(date '+%H:%M') timed work held ⇒ an outside-judge leg on the free box: $L$(light && echo ' (light: one game at a time)')"
			run_leg $L; T_EXP=$(( T_EXP + LEG_S )); N_EXP=$((N_EXP + 1))
			timed_ok && echo "[q298] $(date '+%H:%M') the hold lifted during that leg; timed games resume now"
		else
			sleep 30
		fi
	done
	T_WAIT=$(( T_WAIT + $(date +%s) - t ))
}
while [ "$(sp_count bu)" -lt 2000 ] && [ "$(date +%s)" -lt "$CUT" ]; do
	held
	sp_loop
done
SPN=$(sp_count bu)
echo "[q298] pooled self-play bu vs gen 7.7 + TM cap ($SPN finished):"
timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW/bu"_s*.pgn --p1 bu 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled.txt"
show < "$W/pooled.txt"
LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/pooled.txt" | head -1 | sed 's/(95% //')
HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/pooled.txt" | head -1 | sed 's/… //; s/)//')
if [ "$SPN" -lt 2000 ]; then VERDICT="INCOMPLETE ($SPN of 2,000 by the cutoff)"
elif awk -v l="$LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }'; then VERDICT="PASS"
elif awk -v h="$HI" 'BEGIN { exit !(h != "" && h + 0 < 0) }'; then VERDICT="FAIL"
else VERDICT="NEUTRAL"; fi
echo "[q298] self-play read: $VERDICT (95% $LO … $HI; pass = lower > 0, neutral = within ±2σ, fail = upper < 0)"
Z=$(awk -v l="$LO" -v h="$HI" 'BEGIN { if (l == "" || h == "") print "?"; else printf "%+.2f", ((l + h) / 2) / ((h - l) / 3.92) }')
echo "[q298] HYGIENE read: z $Z (registered −4 … +14, centre +6; half 1 CONFIRMED if z > −1 ⇒ the outside judges run)"
JUDGE=0; { [ "$VERDICT" = "PASS" ] || { [ "$SPN" -ge 2000 ] && awk -v z="$Z" 'BEGIN { exit !(z != "?" && z + 0 > -1) }'; }; } && JUDGE=1

# ── 2b the restart=on leg (the UI's regime), unless self-play failed ─────────────────────────────────────────────────────
if [ "$RLEG" = 1 ] && [ "$VERDICT" != "FAIL" ] && [ "$SPN" -ge 2000 ]; then
	echo "[q298] $(date '+%H:%M') the restart=on leg: bu vs gen 7.7 + TM cap, a fresh process per game, to $RTARGET games"
	while [ "$(sp_count bur)" -lt "$RTARGET" ] && [ "$(date +%s)" -lt "$CUT" ]; do
		held
		rs_loop
	done
	RSN=$(sp_count bur)
	echo "[q298] pooled restart=on leg bu vs gen 7.7 + TM cap ($RSN finished; INFORMATION):"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW/bur"_s*.pgn --p1 bu 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled_restart.txt"
	show < "$W/pooled_restart.txt"
else
	echo "[q298] the restart=on leg skipped (RLEG=$RLEG)"
fi

# ── 3 the remaining outside-judge legs, only when self-play is eligible ──────────────────────────────────────────────────
if [ "$JUDGE" = 1 ]; then
	echo "[q298] $(date '+%H:%M') self-play $VERDICT, z $Z > −1 (half 1 confirmed) ⇒ outside judges: SF18 3 seeds, SF1.1 ${N11:-(not calibrated: skipped)} 3 seeds, ctl and bu ($N_EXP legs already played while timed work was held)"
	L=$(next_leg)
	while [ -n "$L" ]; do run_leg $L; T_EX=$(( T_EX + LEG_S )); L=$(next_leg); done
else
	echo "[q298] self-play $VERDICT ⇒ no further outside-judge legs (z $Z ≤ −1: half 1 NOT confirmed); $N_EXP legs played while timed work was held are information only"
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
	for f in $O/${j}_q298_s*_*.log; do [ -e "$f" ] || continue; b=$(basename $f .log); b=${b#${j}_q298_s}; row ${b%%_*} ${b#*_} $f; done > /tmp/q298_$j.txt
done
cat /tmp/q298_g18.txt /tmp/q298_s11.txt > /tmp/q298_ext.txt
OPZ=""
if [ -s /tmp/q298_ext.txt ]; then
	if [ "$JUDGE" = 1 ]; then TAG="REGISTERED outside read"; else TAG="outside read, INFORMATION ONLY (self-play $VERDICT)"; fi
	echo "[q298] $(date) per leg (seed arm games W L D; ctl = gen 7.7 + TM cap):"; { sed 's/^/SF18 /' /tmp/q298_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q298_s11.txt; } | show
	echo "[q298] $TAG (pooled SF18 + SF1.1: bu - ctl z > -1), and each judge alone:"
	cmpr bu ctl /tmp/q298_ext.txt "POOLED" > /tmp/q298_pooled_ext.txt
	{ cat /tmp/q298_pooled_ext.txt; cmpr bu ctl /tmp/q298_g18.txt "SF18  "; cmpr bu ctl /tmp/q298_s11.txt "SF1.1 "; } | show
	OPZ=$(grep -oE 'z [+-][0-9.]+$' /tmp/q298_pooled_ext.txt | sed 's/z //')
fi
CR=0; GU=0; for f in $W/sf11_crashes_s*.log; do [ -e "$f" ] || continue; CR=$((CR + $(cnt ' CRASH ' "$f"))); GU=$((GU + $(cnt ' GAVE UP ' "$f"))); done
echo "[q298] SF1.1 crash guard over every guarded leg: $CR crashes caught and restarted, $GU gave up (bestmove 0000)"
if [ "$JUDGE" = 1 ] && awk -v z="$OPZ" 'BEGIN { exit !(z != "" && z + 0 > -1) }'; then
	echo "[q298] ✅ CONFIRMED on both halves (self-play z $Z > −1, outside pooled z $OPZ > −1) ⇒ the owner's yes ⇒ the gen 7.8 build: the bundle ($KS) + the TM cap ($BASE) as defaults"
else
	echo "[q298] ☠️ NOT CONFIRMED (self-play z $Z, outside pooled z ${OPZ:-not run}) ⇒ nothing ships; leave-one-out with a dilution control, HYG_FIX=31 first"
fi

# ── the time accounting ──────────────────────────────────────────────────────────────────────────────────────────────────
TOT=$(( $(date +%s) - T0 ))
OLD_EX=$(( (12 * SF18_LEG_MIN + 6 * S11_LEG_MIN) * 60 ))
echo "[q298] TIME: gates $(hrs $T_BUILD) · self-play $(hrs $T_SP)${SP_PRIOR:+ (incl. ${SP_PRIOR}s before a resume)} · restart=on leg $(hrs $T_RS) · timed work held $(hrs $T_WAIT), of which outside-judge legs $(hrs $T_EXP) ($N_EXP legs) · outside judges after self-play $(hrs $T_EX) · total $(hrs $TOT) (this run's wall only)"
echo "[q298] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
rm -f "$RESUME"
echo "[q298] $(date) QUEUE 298 DONE"
