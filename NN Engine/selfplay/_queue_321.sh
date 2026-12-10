#!/bin/bash
# 2026-12-09 ~13:40, queue #321: THE ABSOLUTE RATING of gen 7.11 (owner 12-09: "run the absolute rating test in the next gap").
# Production gen 7.11 (g711pgo) vs Stockfish 1.1 at EVEN TIME, both single-thread: the 60+0.6 leg of #304 (gen 7.8 = 2755)
# replayed game for game: same book, same seeds 30401-30406, same 50-pair chunks, so gen 7.11 meets gen 7.8's openings and
# the before / after is paired. The 180+1.8 leg is left out (8.5 h for ±47 Elo: it cannot resolve a TC trend).
# The next gap: it waits for #319 (N1) to end AND for #320 (the F1 build / pinned bench) to end, so it never overlaps a
# build or a timing bench (#320 has no time window once #319 is over).
#  - SF 1.1 ≈ 2760 CCRL 40/15 (interpolated between SF 1.01 = 2741 ± 22 and SF 1.2 = 2780 ± 17), the anchor #304 used.
#  - Book: fishtest's 8moves_v3.pgn, random order, each opening with both colours. Concurrency 3. Adjudication as every queue.
#  - SF1.1 through selfplay/sf11_guard.py (APPROVED); Threads 1, Hash 64, Ponder and OwnBook off. Ours: OwnBook off, defaults.
# REGISTERED before any game (ours − SF1.1 at 60+0.6):
#  - +20 (≈ 2780), band −15 … +55. Since gen 7.8 (−4.6 = 2755) the outside judges at equal nodes read gen 7.9 +4.73 pp
#    (≈ +34), gen 7.10 −0.30 pp (≈ −2), gen 7.11 +0.07 pp (≈ 0): ≈ +32 ± 30, shrunk toward 0 for the selection on passing.
#  - Paired with gen 7.8 on the same seeds: +25, band −15 … +65. Draws 25-45% (#304: 30%). Time forfeits 0-3. 0-2 SF1.1
#    crashes caught.
#  - Reported as ours ≈ 2760 + diff, with the anchor (±20), the TC / hardware gap (±50) and the statistical 95% separately.
# Holds: gaming.pause or q321.pause; the evening block 20:50-00:15 and weekend days 09:00-20:50, unless q321.go (games in
# flight are interrupted, finished ones kept). Cutoff 60 h after the start (then it reports what it has).
# Resume after a reboot by relaunching: finished games are counted from their files, nothing is deleted.
# Stop: touch /mnt/e/chess_data/q321.stop (between chunks). Never edit this file or the binaries while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
BOOK=/mnt/e/chess_data/books/8moves_v3/8moves_v3.pgn
ENG="$ND/build_uci/chess_engine_uci_g711pgo"
W=/mnt/e/chess_data/q321
GW=/mnt/e/chess_data/r321
OLD=/mnt/e/chess_data/r304
LOG=/mnt/e/chess_data/q321.log
L319=/mnt/e/chess_data/q319.log
L320=/mnt/e/chess_data/q320.log
STOP=/mnt/e/chess_data/q321.stop
PAUSE=/mnt/e/chess_data/q321.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q321.go
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 252/300 nodes 23695629"
ANCHOR=2760
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW" /tmp/q321_g   # the pause and go files are the owner's: never removed here
show() { sed "s/^/[q321]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q321] $(date) stop file before $1 — QUEUE 321 DONE (relaunch to resume)"; exit 0; }; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[u]ci_ladder.py|[_]queue_31[89]|[_]queue_320" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
cnt() { local c; c=$(grep -c -- "$1" "$2" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW/$1"_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }

# ── 1 wait for the gap, the gates ────────────────────────────────────────────────────────────────────────────────────────
echo "[q321] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #319 (N1) and #320 (F1 build / bench) to end"
until over 319 "$L319" && over 320 "$L320"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s); CUT=$(( T0 + 216000 ))
echo "[q321] $START start (#319: $(grep -oE 'QUEUE 319 (DONE|ABORTED)' "$L319" | tail -1) · #320: $(grep -oE 'QUEUE 320 (DONE|ABORTED)' "$L320" | tail -1))"
a=$(printf 'bench\nquit\n' | "$ENG" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1)
u=$(printf 'uci\nquit\n' | timeout 20 "$SF1" 2>/dev/null | grep -c uciok)
[ -s "$BOOK" ] && nb=$(grep -c '^\[Event' "$BOOK") || nb=0
echo "[q321] g711pgo [$a] (== $DEF) · SF1.1 uciok $u · book $nb openings · guard $([ -e "$GOK" ] && echo APPROVED || echo 'NOT approved (raw SF1.1)') · already finished $(leg_count t60)"
[ "$a" = "$DEF" ] && [ "$u" = 1 ] && [ "$nb" -gt 30000 ] || { echo "[q321] ☠️ a gate failed — no games — QUEUE 321 ABORTED"; exit 1; }
s11cmd() {  # tag: sets S11CMD (raw SF1.1, or the crash guard around it once approved) and S11LOG (its crash log, in /tmp)
	S11CMD=$SF1; S11LOG=""
	[ -e "$GOK" ] || return 0
	S11LOG=/tmp/q321_g/crashes_$1.log
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q321_g/$1.sh
	chmod +x /tmp/q321_g/$1.sh; S11CMD=/tmp/q321_g/$1.sh
}
s11cmd pre
timeout 240 "$FC" -engine "cmd=$ENG" name=alphaux option.OwnBook=false \
	-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Hash=64 option.Ponder=false option.OwnBook=false \
	-each st=0.1 -openings file=$BOOK format=pgn order=random -rounds 1 -games 2 -concurrency 1 > /tmp/q321_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q321_pre.log)
echo "[q321] preflight: $(grep -E '^Games:' /tmp/q321_pre.log | tail -1) · warnings $WN"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q321_pre.log || { echo "[q321] ☠️ preflight failed — no games — QUEUE 321 ABORTED"; exit 1; }

# ── holds ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
timed_ok() {
	local m d
	[ "$(date +%s)" -ge "$CUT" ] && return 1
	[ -e "$PAUSE" ] || [ -e "$GPAUSE" ] && return 1
	[ -e "$GO" ] && return 0
	m=$(( 10#$(date +%H) * 60 + 10#$(date +%M) )); d=$(date +%u)
	[ $m -ge 1250 ] || [ $m -lt 15 ] && return 1                         # the evening block 20:50-00:15
	[ $d -ge 6 ] && [ $m -ge 540 ] && [ $m -lt 1250 ] && return 1        # weekend days 09:00-20:50
	return 0
}
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q321] $(date '+%H:%M') guard: games interrupted (a hold began)" ) & GUARD=$!; }
watch_chunk() {  # chunk log unchanged for 20 min while its fastchess runs ⇒ a hang ⇒ snapshot, SIGINT, then SIGKILL the engines
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 1200 ] || continue
		echo "[q321] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 20 min ⇒ interrupted (an engine hang)"
		ps -o pid,ppid,stat,wchan:24,etime,args --forest -s "$(ps -o sid= -p "$p" | tr -d ' ')" > "$W/stall_$(basename "$1" .log)_$(date '+%H%M').txt" 2>&1
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && { echo "[q321] $(date '+%H:%M') watchdog: fastchess still alive ⇒ SIGKILL its engines"; pkill -9 -P "$p"; }
	done ) & WATCH=$!
}
echo "[q321] $(date '+%H:%M') holds: gaming.pause / q321.pause; the evening block 20:50-00:15 and weekend days 09:00-20:50 unless q321.go; cutoff $(date -d @$CUT '+%a %H:%M')"

# ── the leg ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
old_pts() { grep -E '^Games:' "$OLD/t60_s$1.log" 2>/dev/null | tail -1 | grep -oE 'Points: [0-9.]+ \([0-9.]+ %\)'; }
T_PLAY=0; T_WAIT=0; SEQ=$(ls "$GW"/t60_s*.pgn 2>/dev/null | wc -l)
chunk() {  # tc, target games, pairs per chunk; returns 1 when the leg has its target
	local tc=$1 target=$2 cp=$3 n left pairs seed f t
	n=$(leg_count t60); left=$(( (target - n + 1) / 2 )); [ $left -le 0 ] && return 1
	pairs=$(( left < cp ? left : cp ))
	SEQ=$((SEQ + 1)); seed=$((30400 + SEQ)); f=$GW/t60_s$seed
	echo "[q321] $(date '+%H:%M') t60 ($tc): $n finished, chunk seed $seed, $pairs pairs"
	s11cmd t60_s$seed
	guard; : > $f.log; watch_chunk $f.log; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$ENG" name=alphaux option.OwnBook=false tc=$tc timemargin=250 \
		-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Hash=64 option.Ponder=false option.OwnBook=false tc=$tc timemargin=250 \
		-openings file=$BOOK format=pgn order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 \
		-draw movenumber=40 movecount=8 score=10 -srand $seed -rounds $pairs -games 2 \
		-pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD $WATCH 2>/dev/null; T_PLAY=$(( T_PLAY + $(date +%s) - t ))
	[ -n "$S11LOG" ] && [ -e "$S11LOG" ] && cp "$S11LOG" "$W/"
	echo "[q321] $(date '+%H:%M') t60 s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)$([ -n "$S11LOG" ] && echo " · guarded: $(cnt ' CRASH ' "$S11LOG") crashes caught, $(cnt ' GAVE UP ' "$S11LOG") gave up" || echo ' · raw SF1.1') · gen 7.8 same seed: $(old_pts $seed)"
	return 0
}
wait_hold() { local t; t=$(date +%s); until timed_ok || [ "$(date +%s)" -ge "$CUT" ]; do stopped "a chunk (held)"; sleep 30; done; T_WAIT=$(( T_WAIT + $(date +%s) - t )); }
zero=0
echo "[q321] $(date '+%H:%M') leg t60: AlphaUX gen 7.11 vs SF1.1 at 60+0.6, to 600 games"
while [ "$(leg_count t60)" -lt 600 ] && [ "$(date +%s)" -lt "$CUT" ]; do
	timed_ok || { echo "[q321] $(date '+%m-%d %H:%M') held (pause file, the evening block or a weekend day)"; wait_hold; echo "[q321] $(date '+%m-%d %H:%M') hold lifted"; continue; }
	stopped "a t60 chunk"
	before=$(leg_count t60)
	chunk 60+0.6 600 50 || break
	if [ "$(leg_count t60)" -le "$before" ] && timed_ok; then
		zero=$((zero + 1)); [ $zero -ge 2 ] && { echo "[q321] ☠️ two chunks in a row finished no game ⇒ the leg is given up"; break; }
	else zero=0; fi
done

# ── reads ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
n=$(leg_count t60)
if [ "$n" -gt 0 ]; then
	echo "[q321] 60+0.6 ($n finished):"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/t60_s*.pgn --p1 alphaux 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled_t60.txt"
	show < "$W/pooled_t60.txt"
	e=$(grep -oE 'Elo [+-]?[0-9.]+' "$W/pooled_t60.txt" | head -1 | sed 's/Elo //')
	lo=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/pooled_t60.txt" | head -1 | sed 's/(95% //')
	hi=$(grep -oE '… [+-]?[0-9.]+\)' "$W/pooled_t60.txt" | head -1 | sed 's/… //; s/)//')
	[ -n "$e" ] && awk -v a=$ANCHOR -v e="$e" -v l="$lo" -v h="$hi" 'BEGIN { printf "[q321] ABSOLUTE 60+0.6: AlphaUX gen 7.11 ≈ %d CCRL 40/15 (statistical 95%% %d … %d; plus the anchor ±20 and the TC / hardware gap ±50) · gen 7.8 (#304) ≈ 2755 (2732 … 2778)\n", a + e, a + l, a + h }'
	# paired: complete chunks on seeds gen 7.8 also played whole
	pn=0; pnew=0; pold=0
	for f in "$GW"/t60_s*.pgn; do
		s=$(basename "$f" .pgn | sed 's/t60_s//'); [ "$(finished "$f")" = 100 ] && [ "$(finished "$OLD/t60_s$s.pgn")" = 100 ] || continue
		pnew=$(awk -v a=$pnew -v b="$(grep -E '^Games:' "${f%.pgn}.log" | tail -1 | grep -oE 'Points: [0-9.]+' | sed 's/Points: //')" 'BEGIN { print a + b }')
		pold=$(awk -v a=$pold -v b="$(old_pts $s | grep -oE '^Points: [0-9.]+' | sed 's/Points: //')" 'BEGIN { print a + b }')
		pn=$((pn + 100))
	done
	[ $pn -gt 0 ] && awk -v n=$pn -v a=$pnew -v b=$pold 'function elo(p) { return -400 * log(1 / p - 1) / log(10) } BEGIN { printf "[q321] PAIRED (same seeds, %d games each): gen 7.11 %.2f%% (%+.1f) vs gen 7.8 %.2f%% (%+.1f) ⇒ %+.1f Elo (registered +25, −15 … +65)\n", n, 100 * a / n, elo(a / n), 100 * b / n, elo(b / n), elo(a / n) - elo(b / n) }'
else echo "[q321] no games"; fi
CR=0; GU=0; for f in /tmp/q321_g/crashes_*.log; do [ -e "$f" ] || continue; CR=$((CR + $(cnt ' CRASH ' "$f"))); GU=$((GU + $(cnt ' GAVE UP ' "$f"))); done
echo "[q321] SF1.1 crash guard: $CR crashes caught and restarted, $GU gave up (bestmove 0000)"
echo "[q321] registered: ours − SF1.1 +20 (−15 … +55), i.e. ≈ 2780 (2745 … 2815); paired vs gen 7.8 +25 (−15 … +65); draws 25-45%; time forfeits 0-3"
TOT=$(( $(date +%s) - T0 ))
echo "[q321] TIME: play $(hrs $T_PLAY) · held $(hrs $T_WAIT) · total $(hrs $TOT) (from the start)"
echo "[q321] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q321] $(date) QUEUE 321 DONE"
