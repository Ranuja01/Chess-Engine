#!/bin/bash
# 2026-12-23, #366: THE NEW YEAR ABSOLUTE RATING. Whatever is production when this is launched (about 12-30) against old Stockfish versions
# at 60+0.6, even time, both single-thread, 600 games (300 pairs) an anchor, about 10 hours each. Launched by hand, with the box to itself:
#   FP="253 18832674" bash _queue_366_rating.sh      (FP = production's bench, solved and nodes, from BASELINE_PERF "CURRENT ENGINE")
#   ANCHORS="1.1 1.5.1" by default; add 1.4 when there is time.
# Anchors, CCRL 40/15 (REFERENCE-BENCH-LADDER 12-12): SF 1.1 = 2760 (interpolated, no row of its own), 1.4 = 2866 +-16, 1.5.1 = 2911 +-20.
#  - SF 1.1 on seeds 30401-30406 in chunks of 50 pairs: the same openings gen 7.8 (#304: 2755) and gen 7.11 (#321: 2805) played, so the
#    three generations are paired. It runs through the crash guard; 1.4 and 1.5.1 are the rebuilt binaries #350 checked, used raw.
#  - Book 8moves_v3.pgn, both colours, concurrency 3, adjudication as every queue. Hash 64, Ponder and OwnBook off for the anchors.
# REGISTERED (before any game; production = gen 7.15 or later): vs SF 1.1 +95 (band +55 ... +135); vs 1.5.1 -55 (-100 ... -10); vs 1.4 -10
#   (-55 ... +35). The rating: 2855 (2820 ... 2890). Paired with gen 7.11 on the same seeds: +50 (+10 ... +90).
# READ: each anchor gives its own rating; the headline is their mean, weighted by the statistical error and the anchor's own. The gap to
#   CCRL's time control and hardware (+-50) stays outside every error bar here.
# The binary is copied first, so an install does not change what plays. HOLDS: gaming.pause or q366.pause (running games are interrupted
#   within ~15 s, finished ones kept). Stop: touch /mnt/e/chess_data/q366.stop. Resume by relaunching with the same FP.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
GPY="$ND/selfplay/sf11_guard.py"
BOOK=/mnt/e/chess_data/books/8moves_v3/8moves_v3.pgn
W=/mnt/e/chess_data/q366; GW=/mnt/e/chess_data/r366; ENG=$W/alphaux
STOP=/mnt/e/chess_data/q366.stop; PAUSE=/mnt/e/chess_data/q366.pause; GPAUSE=/mnt/e/chess_data/gaming.pause
declare -A BIN=([1.1]=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1 [1.4]=/mnt/e/chess_data/engines/sf1.4-nalo/stockfish-1.4 [1.5.1]=/mnt/e/chess_data/engines/sf1.5.1-nalo/stockfish-1.5.1)
declare -A RAT=([1.1]=2760 [1.4]=2866 [1.5.1]=2911) ERR=([1.1]=20 [1.4]=16 [1.5.1]=20) SEED=([1.1]=30401 [1.4]=36641 [1.5.1]=36651)   # ERR: 95%
declare -A REG=([1.1]="+95 (+55 … +135)" [1.4]="−10 (−55 … +35)" [1.5.1]="−55 (−100 … −10)")
ANCHORS=${ANCHORS:-1.1 1.5.1}; WANT=${WANT:-600}; TC=${TC:-60+0.6}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW" /tmp/q366_g
say() { echo "[q366] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q366]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 366 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 366 ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[0-5]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/a$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
watch_chunk() {
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 1200 ] || continue
		say "watchdog: $(basename "$1") unchanged for 20 min ⇒ interrupted (an engine hang)"
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
	done ) & WATCH=$!
}
opp() {  # anchor, tag: sets OPP (the fastchess engine arguments), SF 1.1 through the guard
	local c=${BIN[$1]} o; OPP=()
	if [ $1 = 1.1 ]; then
		printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$c" "$W/sf11_crashes_$2.log" > /tmp/q366_g/$2.sh; chmod +x /tmp/q366_g/$2.sh
	fi
	for o in Threads=1 Hash=64 Ponder=false OwnBook=false; do grep -qE "^option name ${o%%=*} type" "$W/uci_$1.txt" && OPP+=("option.$o"); done
	[ $1 = 1.1 ] && c=/tmp/q366_g/$2.sh
	OPP=("cmd=$c" "name=sf$1" "${OPP[@]}")
}

# ── 1 a quiet box, the gates ────────────────────────────────────────────────────────────────────────────────────────────
[ -n "$FP" ] || abort "no FP given"
say "queued; production's bench should be $FP; anchors $ANCHORS at $TC, $WANT games each"
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 20; done
quiet_wait "the gates"; T0=$(date +%s)
[ -x "$ENG" ] || cp "$ND/build_uci/chess_engine_uci" "$ENG"
a=$(printf 'bench\nquit\n' | "$ENG" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1)
id=$(printf 'uci\nquit\n' | "$ENG" 2>/dev/null | grep -m1 '^id name' | sed 's/id name //')
say "$id [$a] · book $(grep -c '^\[Event' "$BOOK") openings"
[ "$a" = "solved ${FP% *}/300 nodes ${FP#* }" ] || abort "the binary is not the build FP names"
for v in $ANCHORS; do
	printf 'uci\nquit\n' | timeout 30 "${BIN[$v]}" > "$W/uci_$v.txt" 2>/dev/null
	grep -q '^uciok' "$W/uci_$v.txt" || abort "SF $v does not answer"
	opp $v pre$v
	timeout 240 "$FC" -engine "cmd=$ENG" name=alphaux option.OwnBook=false -engine "${OPP[@]}" -each st=0.1 \
		-openings file=$BOOK format=pgn order=random -rounds 1 -games 2 -concurrency 1 > /tmp/q366_pre.log 2>&1
	wn=$(grep -c 'have option' /tmp/q366_pre.log)
	say "preflight SF $v [${OPP[*]:2}]: $(grep -E '^Games:' /tmp/q366_pre.log | tail -1) · warnings $wn · already finished $(leg_count $v)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q366_pre.log || abort "preflight failed (SF $v)"
done

# ── 2 the legs ──────────────────────────────────────────────────────────────────────────────────────────────────────────
for v in $ANCHORS; do
	say "leg SF $v (${RAT[$v]}): to $WANT games; registered ours − SF $v ${REG[$v]}"
	seq=0; zero=0
	while [ "$(leg_count $v)" -lt "$WANT" ]; do
		quiet_wait "a chunk vs SF $v"; stopped "a chunk vs SF $v"
		n=$(leg_count $v); left=$(( (WANT - n + 1) / 2 )); pairs=$(( left < 50 ? left : 50 ))
		seed=$(( SEED[$v] + seq )); f=$GW/a${v}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue
		opp $v s$seed; : > $f.log; guard; watch_chunk $f.log; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=alphaux option.OwnBook=false tc=$TC timemargin=250 -engine "${OPP[@]}" tc=$TC timemargin=250 \
			-openings file=$BOOK format=pgn order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 \
			-draw movenumber=40 movecount=8 score=10 -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD $WATCH 2>/dev/null
		say "SF $v s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn) · $(( $(date +%s) - t ))s"
		if [ "$(leg_count $v)" -le "$n" ] && timed_ok; then zero=$((zero + 1)); [ $zero -ge 2 ] && { say "☠️ two chunks in a row finished no game: the leg is given up"; break; }; else zero=0; fi
	done
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/a${v}_s*.pgn --p1 alphaux 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled_$v.txt"
	say "vs SF $v ($(leg_count $v) finished; registered ${REG[$v]}):"; show < "$W/pooled_$v.txt"
done

# ── 3 the rating ────────────────────────────────────────────────────────────────────────────────────────────────────────
for v in $ANCHORS; do
	e=$(grep -oE 'Elo [+-]?[0-9.]+' "$W/pooled_$v.txt" | head -1 | sed 's/Elo //')
	lo=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/pooled_$v.txt" | head -1 | sed 's/(95% //'); hi=$(grep -oE '… [+-]?[0-9.]+\)' "$W/pooled_$v.txt" | head -1 | sed 's/… //; s/)//')
	[ -n "$e" ] && [ -n "$lo" ] && [ -n "$hi" ] && echo "$v ${RAT[$v]} ${ERR[$v]} $e $lo $hi"
done | awk '{ r = $2 + $4; s = ($6 - $5) / 2; t = sqrt(s * s + $3 * $3); w = 1 / (t * t); n += w * r; d += w
	printf "[q366]   vs SF %-5s (%d): %+.1f ⇒ %d (statistical 95%% %d … %d; with the anchor'"'"'s own error ±%d)\n", $1, $2, $4, r, $2 + $5, $2 + $6, t }
	END { if (d) printf "[q366] THE RATING: %d CCRL 40/15 (95%% %d … %d, statistical and anchor errors; the time-control and hardware gap ±50 on top)\n", n / d, n / d - 1 / sqrt(d), n / d + 1 / sqrt(d) }'
# paired with the earlier generations on the same openings against SF 1.1 (whole 100-game chunks only)
pts() { grep -E '^Games:' "$1" 2>/dev/null | tail -1 | grep -oE 'Points: [0-9.]+' | sed 's/Points: //'; }
for old in "7.8 /mnt/e/chess_data/r304" "7.11 /mnt/e/chess_data/r321"; do
	set -- $old; pn=0; a=0; b=0
	for f in "$GW"/a1.1_s*.pgn; do
		[ -e "$f" ] || continue; s=$(basename "$f" .pgn | sed 's/.*_s//')
		[ "$(finished "$f")" = 100 ] && [ "$(finished "$2/t60_s$s.pgn")" = 100 ] || continue
		a=$(awk -v x=$a -v y="$(pts "${f%.pgn}.log")" 'BEGIN { print x + y }'); b=$(awk -v x=$b -v y="$(pts "$2/t60_s$s.log")" 'BEGIN { print x + y }'); pn=$((pn + 100))
	done
	[ $pn -gt 0 ] && awk -v g=$1 -v n=$pn -v a=$a -v b=$b 'function elo(p) { return -400 * log(1 / p - 1) / log(10) } BEGIN { printf "[q366] PAIRED with gen %s (same openings, %d games each): %.1f%% against %.1f%% ⇒ %+.1f Elo\n", g, n, 100 * a / n, 100 * b / n, elo(a / n) - elo(b / n) }'
done
[ -n "$(ls "$W"/sf11_crashes_*.log 2>/dev/null)" ] && say "SF 1.1 crash guard: $(cat "$W"/sf11_crashes_*.log | grep -c ' CRASH ') crashes caught, $(cat "$W"/sf11_crashes_*.log | grep -c ' GAVE UP ') given up"
say "$(date) $(awk -v s=$(( $(date +%s) - T0 )) 'BEGIN { printf "%.2f h", s / 3600 }') QUEUE 366 DONE"
