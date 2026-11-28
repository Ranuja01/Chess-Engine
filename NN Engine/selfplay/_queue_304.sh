#!/bin/bash
# 2026-11-27 ~21:50, queue #304: THE CCRL SESSION, the last item of phase H. Production gen 7.8 (g78pgo) vs Stockfish 1.1 at
# EVEN TIME, both single-thread, for an absolute rating estimate. It waits for #303 (Stack D's D1) to end, then plays.
# Owner 11-20: "we should get a CCRL estimate from something like an SF1.1 game session"; owner 11-27: "i suggested it for
# tomorrow morning because i won't be around then and its a perfect thing to do unattended".
# Design (memory later-test-vs-mediocre-for-an-absolute-rating, 11-20 plan):
#  - SF 1.1 ≈ 2760 CCRL 40/15 (interpolated between SF 1.01 = 2741 ± 22 and SF 1.2 = 2780 ± 17; it has no row of its own).
#  - A BALANCED book, not UHO (UHO widens gaps): fishtest's 8moves_v3.pgn (34,700 openings of 8 moves a side, downloaded
#    11-27 from github.com/official-stockfish/books into /mnt/e/chess_data/books/8moves_v3/), random order, each opening
#    played with both colours.
#  - Leg 1: 60+0.6, 600 g (±~25 Elo), 50-pair chunks, seeds 30401+. Leg 2: 180+1.8, 150 g, the TC trend, 25-pair chunks,
#    seeds 30451+. Concurrency 3 (timed tests are core-bound at ~3 games). Adjudication as every queue (resign 3 moves at
#    1000 cp, draw from move 40 after 8 moves within 10 cp).
#  - SF1.1 through selfplay/sf11_guard.py while /mnt/e/chess_data/sf11_guard/APPROVED exists (its crash log in /tmp, copied
#    to $W after each chunk); Threads 1, Hash 64, Ponder and OwnBook off. Ours: OwnBook off, its defaults (gen 7.8).
#  - Mediocre at time odds is DROPPED as a second anchor: it scores ~90% at even time, and a time-odds conversion would add
#    an error (~±50) as large as the read it is meant to check.
# REGISTERED before any game (ours − SF1.1):
#  - 60+0.6: −50, band −130 … +30. Two anchors disagree: the node-calibrated judge (#279: 46% at 250k vs 320k nodes, a
#    ratio of 0.78; at even time ours / SF1.1 nodes ≈ 1.48M / 1.9M nps = 0.77) implies ≈ −30 at the judges' depth; the
#    Mediocre chain (11-16: ~2640 at 10+0.1) implies ≈ −120. The balanced book pulls both toward 0 (more draws).
#  - 180+1.8 minus 60+0.6: −40 … +40 (150 g cannot resolve a TC trend: ±55).
#  - Draws 35-55% at 60+0.6. Our mean time per move ≥ 0.85 × SF1.1's (the gen 7.8 TM cap uses the clock). 0-2 SF1.1
#    crashes caught. Time forfeits 0-3.
#  - Reported as ours ≈ 2760 + diff, with the anchor (±20), the TC / hardware gap (±50: CCRL 40/15 is ~20 s a move on its
#    reference box, ours ~1.5 s) and the statistical 95% stated separately.
# Holds: gaming.pause or q304.pause holds timed work (games in flight are interrupted, finished ones kept); the evening block
# 20:50 to 00:15 holds unless q304.go; nothing else plays while held. Cutoff: Sunday 14:00 (then it reports what it has).
# RESUME MODE: write anything into /mnt/e/chess_data/q304.resume to keep the games already played (else they are deleted).
# Stop: touch /mnt/e/chess_data/q304.stop (between chunks). Never edit this file or the binaries while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
BOOK=/mnt/e/chess_data/books/8moves_v3/8moves_v3.pgn
PROD="$ND/build_uci/chess_engine_uci"
G78="$ND/build_uci/chess_engine_uci_g78pgo"
W=/mnt/e/chess_data/q304
GW=/mnt/e/chess_data/r304
LOG=/mnt/e/chess_data/q304.log
Q303=/mnt/e/chess_data/q303.log
STOP=/mnt/e/chess_data/q304.stop
PAUSE=/mnt/e/chess_data/q304.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q304.go
RESUME=/mnt/e/chess_data/q304.resume
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
ANCHOR=2760
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW" /tmp/q304_g   # the pause and go files are the owner's: never removed here
show() { sed "s/^/[q304]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q304] $(date) stop file before $1 — QUEUE 304 DONE"; exit 0; }; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
cnt() { local c; c=$(grep -c -- "$1" "$2" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW/$1"_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
echo "[q304] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #303 to end"
until grep -qE 'QUEUE 303 (DONE|ABORTED)' "$Q303" 2>/dev/null; do stopped "the start"; sleep 60; done
sleep 30
busy && { echo "[q304] ☠️ another job is running after #303 ended — QUEUE 304 ABORTED"; exit 1; }
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q304] $START start (#303: $(grep -oE 'QUEUE 303 (DONE|ABORTED)' "$Q303" | tail -1))"

# ── gates ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
cmp -s "$PROD" "$G78" || { echo "[q304] ☠️ production is not g78pgo — QUEUE 304 ABORTED"; exit 1; }
a=$(printf 'bench\nquit\n' | "$PROD" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1)
u=$(printf 'uci\nquit\n' | timeout 20 "$SF1" 2>/dev/null | grep -c uciok)
[ -s "$BOOK" ] && nb=$(grep -c '^\[Event' "$BOOK") || nb=0
echo "[q304] production [$a] (== solved 249/300 nodes 36084605) · SF1.1 uciok $u · book $nb openings · guard $([ -e "$GOK" ] && echo APPROVED || echo 'NOT approved (raw SF1.1)')"
[ "$a" = "solved 249/300 nodes 36084605" ] && [ "$u" = 1 ] && [ "$nb" -gt 30000 ] || { echo "[q304] ☠️ a gate failed — no games — QUEUE 304 ABORTED"; exit 1; }
if [ -e "$RESUME" ]; then echo "[q304] RESUMED: keeping $(leg_count t60) games at 60+0.6 and $(leg_count t180) at 180+1.8"
else rm -f "$GW"/t60_s*.pgn "$GW"/t60_s*.log "$GW"/t180_s*.pgn "$GW"/t180_s*.log; fi
s11cmd() {  # tag: sets S11CMD (raw SF1.1, or the crash guard around it once approved) and S11LOG (its crash log, in /tmp)
	S11CMD=$SF1; S11LOG=""
	[ -e "$GOK" ] || return 0
	S11LOG=/tmp/q304_g/crashes_$1.log
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q304_g/$1.sh
	chmod +x /tmp/q304_g/$1.sh; S11CMD=/tmp/q304_g/$1.sh
}
s11cmd pre
timeout 240 "$FC" -engine "cmd=$PROD" name=alphaux option.OwnBook=false \
	-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Hash=64 option.Ponder=false option.OwnBook=false \
	-each st=0.1 -openings file=$BOOK format=pgn order=random -rounds 1 -games 2 -concurrency 1 > /tmp/q304_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q304_pre.log)
echo "[q304] preflight: $(grep -E '^Games:' /tmp/q304_pre.log | tail -1) · warnings $WN"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q304_pre.log || { echo "[q304] ☠️ preflight failed — no games — QUEUE 304 ABORTED"; exit 1; }

# ── holds: the evening block (the next one, or the one in progress before 00:15), the pause files, the cutoff ─────────────
NOW=$(date +%s); GS=$(date -d 'today 20:50' +%s)
[ "$NOW" -lt "$(date -d 'today 00:15' +%s)" ] && GS=$(date -d 'yesterday 20:50' +%s)
GE=$(( GS + 12300 )); CUT=$(date -d 'sunday 14:00' +%s); [ "$CUT" -le "$NOW" ] && CUT=$(( NOW + 86400 ))
timed_ok() { local t; t=$(date +%s); [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ] && [ "$t" -lt "$CUT" ] && ! { [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q304] $(date '+%H:%M') guard: games interrupted (a hold began)" ) & GUARD=$!; }
watch_chunk() {  # chunk log unchanged for 20 min while its fastchess runs ⇒ a hang ⇒ snapshot, SIGINT, then SIGKILL the engines
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 1200 ] || continue
		echo "[q304] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 20 min ⇒ interrupted (an engine hang)"
		ps -o pid,ppid,stat,wchan:24,etime,args --forest -s "$(ps -o sid= -p "$p" | tr -d ' ')" > "$W/stall_$(basename "$1" .log)_$(date '+%H%M').txt" 2>&1
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && { echo "[q304] $(date '+%H:%M') watchdog: fastchess still alive ⇒ SIGKILL its engines"; pkill -9 -P "$p"; }
	done ) & WATCH=$!
}
echo "[q304] $(date '+%H:%M') holds: no timed work $(date -d @$GS '+%a %H:%M') to $(date -d @$GE '+%a %H:%M') unless q304.go; q304.pause or gaming.pause holds; cutoff $(date -d @$CUT '+%a %H:%M')"

# ── the legs ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
T_PLAY=0; T_WAIT=0; SEQ60=$(ls "$GW"/t60_s*.pgn 2>/dev/null | wc -l); SEQ180=$(ls "$GW"/t180_s*.pgn 2>/dev/null | wc -l)
chunk() {  # leg (t60 | t180), tc, target games, pairs per chunk; returns 1 when the leg has its target
	local lg=$1 tc=$2 target=$3 cp=$4 n left pairs seed f t
	n=$(leg_count $lg); left=$(( (target - n + 1) / 2 )); [ $left -le 0 ] && return 1
	pairs=$(( left < cp ? left : cp ))
	if [ "$lg" = t60 ]; then SEQ60=$((SEQ60 + 1)); seed=$((30400 + SEQ60)); else SEQ180=$((SEQ180 + 1)); seed=$((30450 + SEQ180)); fi
	f=$GW/${lg}_s$seed
	echo "[q304] $(date '+%H:%M') $lg ($tc): $n finished, chunk seed $seed, $pairs pairs"
	s11cmd ${lg}_s$seed
	guard; : > $f.log; watch_chunk $f.log; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$PROD" name=alphaux option.OwnBook=false tc=$tc timemargin=250 \
		-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Hash=64 option.Ponder=false option.OwnBook=false tc=$tc timemargin=250 \
		-openings file=$BOOK format=pgn order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 \
		-draw movenumber=40 movecount=8 score=10 -srand $seed -rounds $pairs -games 2 \
		-pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD $WATCH 2>/dev/null; T_PLAY=$(( T_PLAY + $(date +%s) - t ))
	[ -n "$S11LOG" ] && [ -e "$S11LOG" ] && cp "$S11LOG" "$W/"
	echo "[q304] $(date '+%H:%M') $lg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)$([ -n "$S11LOG" ] && echo " · guarded: $(cnt ' CRASH ' "$S11LOG") crashes caught, $(cnt ' GAVE UP ' "$S11LOG") gave up" || echo ' · raw SF1.1')"
	return 0
}
wait_hold() { local t; t=$(date +%s); until timed_ok || [ "$(date +%s)" -ge "$CUT" ]; do stopped "a chunk (held)"; sleep 30; done; T_WAIT=$(( T_WAIT + $(date +%s) - t )); }
leg() {  # leg, tc, target, pairs per chunk
	local before zero=0
	echo "[q304] $(date '+%H:%M') leg $1: AlphaUX gen 7.8 vs SF1.1 at $2, to $3 games"
	while [ "$(leg_count $1)" -lt "$3" ] && [ "$(date +%s)" -lt "$CUT" ]; do
		timed_ok || { echo "[q304] $(date '+%H:%M') held (pause file or the evening block)"; wait_hold; echo "[q304] $(date '+%H:%M') hold lifted"; continue; }
		stopped "a $1 chunk"
		before=$(leg_count $1)
		chunk "$@" || break
		if [ "$(leg_count $1)" -le "$before" ] && timed_ok; then
			zero=$((zero + 1)); [ $zero -ge 2 ] && { echo "[q304] ☠️ leg $1: two chunks in a row finished no game ⇒ the leg is given up"; break; }
		else zero=0; fi
	done
}
leg t60 60+0.6 600 50
leg t180 180+1.8 150 25

# ── reads ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
read_leg() {  # leg, label
	local n=$(leg_count $1)
	[ "$n" -gt 0 ] || { echo "[q304] $2: no games"; return; }
	echo "[q304] $2 ($n finished):"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW/$1"_s*.pgn --p1 alphaux 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled_$1.txt"
	show < "$W/pooled_$1.txt"
	local e lo hi
	e=$(grep -oE 'Elo [+-]?[0-9.]+' "$W/pooled_$1.txt" | head -1 | sed 's/Elo //')
	lo=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/pooled_$1.txt" | head -1 | sed 's/(95% //')
	hi=$(grep -oE '… [+-]?[0-9.]+\)' "$W/pooled_$1.txt" | head -1 | sed 's/… //; s/)//')
	[ -n "$e" ] && awk -v a=$ANCHOR -v e="$e" -v l="$lo" -v h="$hi" -v lab="$2" 'BEGIN { printf "[q304] ABSOLUTE %s: AlphaUX gen 7.8 ≈ %d CCRL 40/15 (statistical 95%% %d … %d; plus the anchor ±20 and the TC / hardware gap ±50)\n", lab, a + e, a + l, a + h }'
}
read_leg t60 "60+0.6"
read_leg t180 "180+1.8"
CR=0; GU=0; for f in /tmp/q304_g/crashes_*.log; do [ -e "$f" ] || continue; CR=$((CR + $(cnt ' CRASH ' "$f"))); GU=$((GU + $(cnt ' GAVE UP ' "$f"))); done
echo "[q304] SF1.1 crash guard: $CR crashes caught and restarted, $GU gave up (bestmove 0000)"
echo "[q304] registered: 60+0.6 −50 (−130 … +30); 180+1.8 minus 60+0.6 within −40 … +40; draws 35-55%; our time per move ≥ 0.85 × SF1.1's"
TOT=$(( $(date +%s) - T0 ))
echo "[q304] TIME: play $(hrs $T_PLAY) · held $(hrs $T_WAIT) · total $(hrs $TOT) (from #303's end)"
echo "[q304] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
rm -f "$RESUME"
echo "[q304] $(date) QUEUE 304 DONE"
