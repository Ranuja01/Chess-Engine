#!/bin/bash
# 2026-12-24, queue #363b: NARROWER FORMS OF THE LOSING-CAPTURE RULES, a screen at fixed work (branch capt-narrow). Evidence, forms and
# the rule for what goes to games: dev_notes/active/CAPTURE-REDUCTION-DESIGN-2026-12-19.md section 10. About 40 minutes, nothing timed.
# It starts when #363 ends and holds #364 back until it is done (#364's busy check looks for _queue_36[123]).
#   pkg  gen 7.15: a skip limit of 0.7 pawn per ply left, and the 2-ply reduction.      red  the reduction alone (skip as in gen 7.14).
#   q    pkg, but a losing capture by a queen is never skipped with more than 3 plies left.
#   s    pkg, but nothing is skipped with more than 3 plies left (the reduction still acts there).
#   sk   s, and the reduction is 1 ply instead of 2 for a capture that lands within 2 squares of the enemy king.
#   sg   sk, and also 1 ply for a capture that loses at most a pawn.
#   h    pkg, and a capture's own history moves its skip limit by up to 2 plies' worth either way (Stockfish 19's share).
#  1  Plain build from a frozen copy of the branch.   2 Gates: gen 7.15, `red` and gen 7.14 by knobs.   3 Nodes at depth 10 on three sets.
#  4  The sacrifice test at 250,000 nodes on a NEW sample (seed 2, no puzzle of the first set), base = gen 7.14, then base = pkg.
# REGISTERED (before any run): net against gen 7.14 on near + deep + see, losing: pkg -3.6 pp (-5.0 ... -2.2), red -1.2 (-2.4 ... 0),
#   q -1.5 (-2.7 ... -0.4), s -1.0 (-2.2 ... +0.3), sk -0.4 (-1.6 ... +0.9), sg -0.3 (-1.6 ... +1.0). By a queen: pkg worse than red by
#   10 pp (6 ... 14); by another piece within 1.5 pp of it. Nodes at depth 10 against pkg, the three sets together: q and s +1% (-2 ... +4),
#   sk +2 (-1 ... +6), sg +3 (0 ... +7). h (added while this still waited): net -2.8 (-4.2 ... -1.4), nodes +1% (-2 ... +4).
# HOLDS: gaming.pause or q363b.pause before each job (jobs last about a minute). Stop: touch /mnt/e/chess_data/q363b.stop. Resume: relaunch.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
WT="/mnt/e/chess_data/wt_gen715/NN Engine"
SETS=/mnt/e/chess_data/sv2_speed
export PY=/home/ranuja/anaconda3/bin/python
export W=/mnt/e/chess_data/q363b
export SRC=$W/src BIN=$W/src/build_uci/chess_engine_uci_narrow SET=$W/set3.csv
export STOP=/mnt/e/chess_data/q363b.stop PAUSE=/mnt/e/chess_data/q363b.pause GPAUSE=/mnt/e/chess_data/gaming.pause
SL=12; JOBS=${JOBS:-7}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$SRC/build_uci" "$W/r1"
say() { echo "[q363b] $(date '+%m-%d %H:%M:%S') $*"; }
abort() { say "☠️ $* — QUEUE 363B ABORTED"; exit 1; }
hold() { while [ -e "$PAUSE" ] || [ -e "$GPAUSE" ]; do [ -e "$STOP" ] && break; sleep 15; done; [ -e "$STOP" ] && { say "stopped before $1 — QUEUE 363B DONE (relaunch to resume)"; exit 0; }; return 0; }
declare -A KN=([off]="CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0" [red]="SEE_PRUNE_CAPTURE_SLOPE=0" [pkg]="SEE_PRUNE_CAPTURE_MAX_RD=0"   # pkg: a switch at its default, changes nothing
	[q]="SEE_PRUNE_CAPTURE_GUARD=9" [s]="SEE_PRUNE_CAPTURE_MAX_RD=3" [sk]="SEE_PRUNE_CAPTURE_MAX_RD=3,CAPT_LMR_KING_DIST=2"
	[sg]="SEE_PRUNE_CAPTURE_MAX_RD=3,CAPT_LMR_KING_DIST=2,CAPT_LMR_SMALL_LOSS=1000" [h]="SEE_PRUNE_CAPTURE_HIST=1400")
ARMS="off red pkg q s sk sg h"

say "queued; waiting for #363 to end"
until tail -2 /mnt/e/chess_data/q363.log | grep -qE "QUEUE 363 (DONE|ABORTED)" && ! tail -1 /mnt/e/chess_data/q363.log | grep -q "relaunch to resume"; do
	[ -e "$STOP" ] && { say "stopped before the start — QUEUE 363B DONE (relaunch to resume)"; exit 0; }; sleep 20
done
while pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null; do sleep 20; done
hold "the start"; T0=$(date +%s); say "start"

# ── 1 build ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -x "$BIN" ]; then
	cp "$WT"/*.cpp "$WT"/*.h "$SRC/" || abort "the sources were not copied"
	FLAGS="-Ofast -march=native -flto -fopenmp -fno-rtti -std=c++20 -mpopcnt -mbmi2 -I. -I/usr/include/eigen3 -fno-stack-protector -fcf-protection=none -fno-stack-clash-protection -U_FORTIFY_SOURCE -fno-pie -no-pie"   # as build_uci.sh
	( cd "$SRC" && nice -n 19 g++ $FLAGS cpp_bitboard.cpp eval_v2.cpp ThreadPool.cpp search_engine.cpp position.cpp book.cpp uci_main.cpp -o build_uci/chess_engine_uci_narrow -pthread -flto=1 ) > "$W/build.log" 2>&1 ||
		{ grep error "$W/build.log" | head -5; abort "the build failed"; }
	say "built $BIN"
fi

# ── 2 gates and 3 nodes at depth 10 ──────────────────────────────────────────────────────────────────────────────────────
fpx() {  # arm, set, bench arguments, knobs
	[ -s "$W/n_$1_$2" ] && return 0
	printf 'setoption name Knobs value %s\nbench%s\nquit\n' "$4" "$3" | nice -n 10 "$BIN" > "$W/n_$1_$2.tmp" 2>&1 && mv "$W/n_$1_$2.tmp" "$W/n_$1_$2"
}
export -f fpx
hold "the depth-10 runs"
for a in $ARMS; do for x in "wac|" "sts300| $SETS/sts300.txt 10" "game100| $SETS/game100.txt 10"; do echo "$a|$x|${KN[$a]}"; done; done |
	xargs -d '\n' -P 6 -I{} bash -c 'IFS="|" read -r a x b k <<< "$1"; fpx "$a" "$x" "$b" "$k"' _ {}
bn() { grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$W/n_$1_$2" 2>/dev/null | head -1; }
nod() { bn $1 $2 | awk '{print $NF}'; }
[ "$(bn pkg wac)" = "solved 253/300 nodes 18832674" ] || abort "with the new switches off this is not gen 7.15: [$(bn pkg wac)]"
[ "$(bn red wac)" = "solved 257/300 nodes 18792845" ] || abort "the reduction alone differs from the one that was played: [$(bn red wac)]"
[ "$(bn off wac)" = "solved 250/300 nodes 20978963" ] || abort "both rules off is not gen 7.14: [$(bn off wac)]"
for a in q s sk sg h; do for x in wac sts300 game100; do
	[ -n "$(nod $a $x)" ] || abort "$a gave no result on $x"
	[ "$(nod $a $x)" != "$(nod pkg $x)" ] || say "☠️ $a changes nothing on $x"
done; done
say "gates passed: gen 7.15, the reduction alone and gen 7.14 by knobs"
for a in $ARMS; do
	say "depth 10, $a: $(for x in wac sts300 game100; do printf '%s %s (%s%%) · ' $x "$(bn $a $x | awk '{print $2, $NF}')" "$(awk -v n=$(nod $a $x) -v b=$(nod pkg $x) 'BEGIN { printf "%+.1f", 100 * (n / b - 1) }')"; done)against pkg"
done

# ── 4 the sacrifice test ─────────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -s "$SET" ]; then
	hold "the new set"
	nice -n 10 "$PY" diagnostics/_sacrifice_ab.py MODE=build ZST=/mnt/e/chess_data/puzzles/lichess_db_puzzle.csv.zst OUT="$SET.tmp" SEED=2 EXCLUDE=/mnt/e/chess_data/sac_ab/set2.csv \
		N_DEEP=2400 N_NEAR=1200 N_SPARED=300 N_PLAY=300 2>&1 | sed 's/^/[q363b]   /'
	[ -s "$SET.tmp" ] && mv "$SET.tmp" "$SET" || abort "the set was not written"
fi
job() {  # arm, knobs, slice
	[ -s "$W/r1/$1_$3.csv" ] && return 0
	while [ -e "$PAUSE" ] || [ -e "$GPAUSE" ]; do [ -e "$STOP" ] && return 0; sleep 15; done
	[ -e "$STOP" ] && return 0
	nice -n 10 "$PY" diagnostics/_sacrifice_ab.py MODE=run SET="$SET" BIN="$BIN" OUT="$W/r1/$1_$3.tmp" KNOBS="$2" NODES=250000 SLICE=$3/$4 && mv "$W/r1/$1_$3.tmp" "$W/r1/$1_$3.csv"
}
export -f job
for ((i = 0; i < SL; i++)); do for a in $ARMS; do echo "$a|${KN[$a]}|$i"; done; done |
	xargs -d '\n' -P $JOBS -I{} bash -c 'IFS="|" read -r a k i <<< "$1"; job "$a" "$k" "$i" '$SL _ {}
hold "the report"
n=$(ls "$W"/r1/*.csv 2>/dev/null | wc -l)
[ "$n" = $((8 * SL)) ] || abort "$n of $((8 * SL)) parts written"
rep() { "$PY" diagnostics/_sacrifice_ab.py MODE=report SET="$SET" DIR="$W/r1" "$@" 2>&1 | sed 's/^/[q363b]   /'; }
say "250,000 nodes a position ($(( $(date +%s) - T0 )) s so far), against gen 7.14:"
rep BASE=off ARMS=red,pkg,q,s,sk,sg,h SPLIT=1
say "the same runs, against gen 7.15:"
rep BASE=pkg ARMS=red,q,s,sk,sg,h SPLIT=1
say "$(date) $(( $(date +%s) - T0 )) s QUEUE 363B DONE"
