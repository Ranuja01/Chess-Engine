#!/bin/bash
# 2026-12-31, queue #370: THE YARDSTICK. Production against Berserk 3.2.1 (2021-03-30, plain C, hand-written evaluation, CCRL 40/15 2933), the engine
# whose road from 2933 to 3294 is documented commit by commit (dev_notes/active/research-2026-12-31/BERSERK-HISTORY.md). Not a ship test: it asks
# WHERE we stand against an engine with fewer search parts. dev_notes/active/WORK-LIST-2026-12-31.md, item 2.
#  1 Build, twice from the release's source: as published, and with `go nodes N` added (it knows only depth, movetime and clocks; six lines, off unless asked:
#    /mnt/e/chess_data/engines/berserk-3.2.1/nodes.patch). Gate: BOTH must give the bench of the release's own commits, 13,984,535 nodes.
#  2 Ladders: WAC and STS300 at 25k / 100k / 249k nodes, both engines.
#  3 Leg N: equal nodes, 250,000 a move each, 1,000 games.   4 Leg T: equal time 10+0.1, 1,000 games.   5 Leg R: 60+0.6, 600 games, as #366's rating legs.
# Same book (8moves_v3), adjudication and hash (64) as #366 in all legs.
# REGISTERED (12-31, before any build; ours minus Berserk): N +40 (-20 ... +100), T -40 (-95 ... +15), R -30 (-80 ... +20).
# READ: behind in T and R but level or ahead in N = speed. Behind in N with Berserk the deeper one = our tree. Behind in N at equal depth = our evaluation.
#   Ahead in R = the 2870 estimate was too low (#366's SF 1.1 leg already says about 2904). Both engines count a node at entry, in search and quiescence; the
#   counts are close to the same thing, not identical, so N is read together with the depths.
# Waits for #369. HOLDS: gaming.pause or q370.pause (running games are interrupted within ~15 s, finished ones kept). Stop: touch /mnt/e/chess_data/q370.stop.
#   Resume: relaunch. Never edit this file while it waits or runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
BOOK=/mnt/e/chess_data/books/8moves_v3/8moves_v3.pgn
B=/mnt/e/chess_data/engines/berserk-3.2.1
BSK=$B/berserk-3.2.1-nodes
BENCH=13984535
W=/mnt/e/chess_data/q370; GW=/mnt/e/chess_data/r370; ENG=$W/alphaux
STOP=/mnt/e/chess_data/q370.stop; PAUSE=/mnt/e/chess_data/q370.pause; GPAUSE=/mnt/e/chess_data/gaming.pause
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q370] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q370]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 370 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 370 ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[0-9]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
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

say "queued; waiting for #369 to end and the box to be quiet"
until tail -3 /mnt/e/chess_data/q369.log | grep -qE "QUEUE 369 (DONE|ABORTED)$"; do stopped "the start"; sleep 60; done
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 20; done
quiet_wait "the build"; T0=$(date +%s)

# ── 1 build and gates ───────────────────────────────────────────────────────────────────────────────────────────────────
bnch() { timeout 600 "$1" bench 2>/dev/null | grep -aoE '[0-9]+ nodes' | tail -1 | grep -oE '[0-9]+'; }   # the last line is the total
if [ ! -e "$W/built_ok" ]; then
	for v in orig nodes; do
		( cd "$B/src_$v" && nice -n 10 gcc -std=gnu11 -O3 -flto -march=native -DNDEBUG -DPOPCOUNT -msse3 -mpopcnt *.c -lm -o "$B/berserk-3.2.1-$v" ) > "$W/build_$v.log" 2>&1 ||
			{ grep error "$W/build_$v.log" | head -5; abort "Berserk ($v) does not build"; }
		b=$(bnch "$B/berserk-3.2.1-$v"); say "Berserk 3.2.1 ($v): bench ${b:-nothing}"
		[ "$b" = $BENCH ] || abort "Berserk ($v) does not play as published: bench ${b:-nothing}, expected $BENCH"
	done
	touch "$W/built_ok"
fi
n=$(printf 'position startpos\ngo nodes 100000\n' | { cat; sleep 3; echo quit; } | timeout 30 "$BSK" | tr -d '\0' | grep -E '^info depth' | tail -1 | grep -oE 'nodes +[0-9]+' | grep -oE '[0-9]+')
[ -n "$n" ] && [ "$n" -le 100000 ] || abort "the node limit does not hold: ${n:-no output}"
[ -x "$ENG" ] || cp "$ND/build_uci/chess_engine_uci" "$ENG"
say "$(printf 'uci\nquit\n' | "$ENG" 2>/dev/null | grep -m1 '^id name' | sed 's/id name //') [$(printf 'bench\nquit\n' | "$ENG" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1)]; compare with BASELINE_PERF \"CURRENT ENGINE\""
for lim in "nodes=20000 tc=inf" "st=0.1"; do
	timeout 240 "$FC" -engine "cmd=$ENG" name=alphaux option.OwnBook=false option.Hash=64 -engine "cmd=$BSK" name=berserk option.Hash=64 -each $lim \
		-openings file=$BOOK format=pgn order=random -rounds 1 -games 2 -concurrency 1 > /tmp/q370_pre.log 2>&1
	wn=$(grep -c 'have option' /tmp/q370_pre.log)
	say "preflight [$lim]: $(grep -E '^Games:' /tmp/q370_pre.log | tail -1) · warnings $wn"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q370_pre.log || abort "preflight failed ($lim)"
done

# ── 2 ladders at equal nodes ────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -e "$W/ladders_ok" ]; then
	quiet_wait "the ladders"; stopped "the ladders"
	"$PY" diagnostics/uci_ladder.py --binary "$ENG" --label q370_alphaux --nodes 25000,100000,249014 > "$W/lad_alphaux.out" 2>&1 & p1=$!
	"$PY" diagnostics/uci_ladder.py --binary "$BSK" --label q370_berserk --nodes 25000,100000,249014 > "$W/lad_berserk.out" 2>&1 & p2=$!
	wait $p1 $p2; touch "$W/ladders_ok"
fi
grep -hE '^q370_' "$W"/lad_*.out | show

# ── 3, 4, 5 the legs ────────────────────────────────────────────────────────────────────────────────────────────────────
leg() {  # name, limit, games, pairs a chunk, seed base, registered
	local v=$1 want=$3 seq=0 zero=0 n left pairs seed f t lim=($2)
	say "leg $v ($2): to $want games, $(leg_count $v) already finished; registered ours − Berserk $6"
	while [ "$(leg_count $v)" -lt "$want" ]; do
		quiet_wait "a chunk of $v"; stopped "a chunk of $v"
		n=$(leg_count $v); left=$(( (want - n + 1) / 2 )); pairs=$(( left < $4 ? left : $4 ))
		seed=$(( $5 + seq )); f=$GW/${v}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
		: > $f.log; guard; watch_chunk $f.log; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=alphaux option.OwnBook=false option.Hash=64 "${lim[@]}" -engine "cmd=$BSK" name=berserk option.Hash=64 "${lim[@]}" \
			-openings file=$BOOK format=pgn order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 \
			-draw movenumber=40 movecount=8 score=10 -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD $WATCH 2>/dev/null
		say "$v s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn) · $(( $(date +%s) - t ))s"
		if [ "$(leg_count $v)" -le "$n" ] && timed_ok; then zero=$((zero + 1)); [ $zero -ge 2 ] && { say "☠️ two chunks in a row finished no game: the leg is given up"; break; }; else zero=0; fi
	done
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/${v}_s*.pgn --p1 alphaux 2>&1 | sed -n '/vs the field/,$p' > "$W/$v.txt"
	say "leg $v ($(leg_count $v) finished; registered $6):"; show < "$W/$v.txt"
}
leg N "nodes=250000 tc=inf"          1000 125 370001 "+40 (−20 … +100)"
leg T "tc=10+0.1 timemargin=250"     1000 125 370101 "−40 (−95 … +15)"
leg R "tc=60+0.6 timemargin=250"      600  50 370201 "−30 (−80 … +20)"
say "$(date) $(awk -v s=$(( $(date +%s) - T0 )) 'BEGIN { printf "%.2f h", s / 3600 }') QUEUE 370 DONE"
