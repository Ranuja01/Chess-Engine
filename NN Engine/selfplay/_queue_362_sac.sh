#!/bin/bash
# 2026-12-23: DO THE LOSING-CAPTURE RULES NEWLY MISS SACRIFICES? Written to run once the gen 7.15 install stage had ended;
# run by hand before it instead (TEST=1 JOBS=8). About 15 minutes, fixed nodes. The tool and the kinds of positions: diagnostics/_sacrifice_ab.py.
#  1  250,000 nodes a position, about 5,100 positions from Lichess puzzles that give up material (set2.csv, seed 1), on #361's binary: off
#     (gen 7.14), null (gen 7.14 with 5% more nodes: how much moves by itself), red (reduction alone), pkg (reduction + skip).
#  2  What an arm newly gets wrong, again at 1,000,000 nodes: right then = found late, wrong = missed.
# REGISTERED (before any run), on `losing`, where the rules act: deep: pkg newly wrong 3% (1 ... 6), newly right 3% (1 ... 6), red newly wrong
#   2.5% (1 ... 5); see: pkg newly wrong 2.5% (1 ... 5); near: pkg newly wrong 2.5% (1 ... 5), red 2% (1 ... 4). Net of every
#   arm within +-1.5 pp, and `spared` no different. null flips about as many as the arms. At 1,000,000 nodes the arm is right again in at least half of its new misses.
# RULE: this describes, games decide. If pkg loses more than 1.5 pp net at z < -2 on `losing` (near, deep or see) and red does not, the skip half
#   goes back to the owner as a candidate to leave out.
# HOLDS: gaming.pause or q362c.pause before each job (jobs last about 40 s). Stop: touch /mnt/e/chess_data/q362c.stop. Resume: relaunch.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
export BIN=/mnt/e/chess_data/q361/src/build_uci/chess_engine_uci_capt
export W=${W:-/mnt/e/chess_data/sac_ab}
export SET=/mnt/e/chess_data/sac_ab/set2.csv
export STOP=/mnt/e/chess_data/q362c.stop PAUSE=/mnt/e/chess_data/q362c.pause GPAUSE=/mnt/e/chess_data/gaming.pause PY
SL=${SL:-12}; TAKE=${TAKE:-$SL}          # TAKE < SL runs only the first slices (smoke test, with TEST=1)
RED="CAPT_LOSING_LMR=2,CAPT_LMR_HIST_BAR=16384"
PKG="SEE_PRUNE_CAPTURE_SLOPE=700,SEE_PRUNE_CAPTURE_GUARD=1,$RED"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
say() { echo "[q362c] $(date '+%m-%d %H:%M:%S') $*"; }
rm -f "$STOP"; mkdir -p "$W/r1" "$W/r2"
job() {  # output file, knobs, nodes, slice, id file (or -)
	[ -s "$1" ] && return 0
	while [ -e "$PAUSE" ] || [ -e "$GPAUSE" ]; do [ -e "$STOP" ] && return 0; sleep 15; done
	[ -e "$STOP" ] && return 0
	local x=(); [ "$5" = - ] || x=("IDS=$5")
	nice -n 10 "$PY" diagnostics/_sacrifice_ab.py MODE=run SET="$SET" BIN="$BIN" OUT="$1.tmp" KNOBS="$2" NODES=$3 SLICE=$4 "${x[@]}" && mv "$1.tmp" "$1"
}
export -f job
go() { xargs -d '\n' -P ${JOBS:-6} -I{} bash -c 'IFS="|" read -r a b c d e <<< "$1"; job "$a" "$b" "$c" "$d" "$e"' _ {}; }
rep() { "$PY" diagnostics/_sacrifice_ab.py MODE=report SET="$SET" "$@" 2>&1 | sed 's/^/[q362c]   /'; }

if [ -z "$TEST" ]; then
	say "queued; waiting for the install stage to end"
	until tail -3 /mnt/e/chess_data/q362s.log | grep -qE "QUEUE 362S (DONE|ABORTED)"; do [ -e "$STOP" ] && { say "stopped — QUEUE 362C DONE"; exit 0; }; sleep 20; done
fi
while [ -e "$PAUSE" ] || [ -e "$GPAUSE" ]; do [ -e "$STOP" ] && { say "stopped — QUEUE 362C DONE"; exit 0; }; sleep 15; done
T0=$(date +%s); say "start"
if [ ! -s "$SET" ]; then      # about a minute, one core
	nice -n 10 "$PY" diagnostics/_sacrifice_ab.py MODE=build ZST=/mnt/e/chess_data/puzzles/lichess_db_puzzle.csv.zst OUT="$SET.tmp" 2>&1 | sed 's/^/[q362c]   /'
	[ -s "$SET.tmp" ] && mv "$SET.tmp" "$SET" || { say "☠️ the set was not written — QUEUE 362C ABORTED"; exit 1; }
fi
for ((i = 0; i < TAKE; i++)); do
	echo "$W/r1/off_$i.csv||250000|$i/$SL|-"; echo "$W/r1/null_$i.csv||262500|$i/$SL|-"
	echo "$W/r1/red_$i.csv|$RED|250000|$i/$SL|-"; echo "$W/r1/pkg_$i.csv|$PKG|250000|$i/$SL|-"
done | go
n=$(ls "$W"/r1/*.csv 2>/dev/null | wc -l)
[ "$n" = $((4 * TAKE)) ] || { say "☠️ $n of $((4 * TAKE)) parts written — QUEUE 362C ABORTED"; exit 1; }
say "250,000 nodes ($(( $(date +%s) - T0 )) s):"
rm -f "$W"/miss_*.txt
rep DIR="$W/r1" BASE=off ARMS=null,red,pkg MISSES="$W/miss_"
touch "$W/miss_red.txt" "$W/miss_pkg.txt"
for a in red pkg; do
	[ $a = red ] && k=$RED || k=$PKG
	for i in 0 1 2; do echo "$W/r2/${a}_$i.csv|$k|1000000|$i/3|$W/miss_$a.txt"; echo "$W/r2/off${a}_$i.csv||1000000|$i/3|$W/miss_$a.txt"; done
done | go
for a in red pkg; do
	say "1,000,000 nodes, on the $(wc -l < "$W/miss_$a.txt") positions $a newly got wrong (base = gen 7.14 there):"
	rep DIR="$W/r2" BASE=off$a ARMS=$a
done
say "$(date) $(( $(date +%s) - T0 )) s QUEUE 362C DONE"
