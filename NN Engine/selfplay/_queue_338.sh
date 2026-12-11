#!/bin/bash
# 2026-12-11, queue #338: #337 again with the control it lacked. #337's bar (the fitted correction removes >= 2% of the squared
# error, >= 1 point more than CORR2_LEARN=0) passed at 28-30% against 2-3%, but it is void: the search's value reads 0.95 pawn
# above the raw eval on average at these nodes, so any constant passes it (a constant alone takes about half the square), and
# a constant is the margins' business. The probe now takes a constant out per remaining depth and side, its own searches read
# no corrections, and it reads the two decisions themselves: near reverse futility's bar and near a stand-pat, does a larger
# correction mean the search beats beta more often?
# Same games, nodes, stride and weights as #337. Batch 1 (s335001) and batch 2 (s335006): q0 q7 h7 f7 (q / h / f = quarter /
# half / full weights, the digit = CORR2_LEARN).
# REGISTERED (before any run):
#   R1 beyond the constant, the fitted correction takes: q0 0 ... 2%, q7 3 ... 12% of the square.
#   R2 near the reverse-futility bar (-500..0 and 0..500), q7's rate rises from the lowest to the highest correction share by
#      >= 1 point; q0's does not.
# DECISION: CORR2 goes on to a screen if, on BOTH sets, a LEARN=7 arm takes >= 2% beyond the constant AND >= 1 point more than
#   q0, and its rate rises with the correction at both decisions (the two middle bins of each). Otherwise it is re-parked.
# The block 2 tune (#326, b2_r1) is paused for the run (lifted on any exit). HOLD: gaming.pause.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
GPAUSE=/mnt/e/chess_data/gaming.pause
W=/mnt/e/chess_data/q338
P="$ND/build_uci/chess_engine_uci_corrp"
GA=/mnt/e/chess_data/r335/A_s335001.pgn
GB=/mnt/e/chess_data/r335/A_s335006.pgn
DEF="solved 252/300 nodes 23695629"
Q="CORR2=1,CORR2_WP=88,CORR2_WN=100"
H="CORR2=1,CORR2_WP=175,CORR2_WN=200"
F="CORR2=1,CORR2_WP=350,CORR2_WN=400"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q338] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
probe() {  # label, knobs, pgn
	nice -n 5 "$PY" diagnostics/corr_probe.py --binary "$P" --pgn "$3" --label "$1" --knobs "$2" --games 20 --nodes 150000 --stride 400 > "$W/$1.out" 2>&1
	echo "rc=$?" >> "$W/$1.out"
}
show() { for x in "$@"; do sed "s/^/[q338]   /" "$W/$x.out"; done; }

say "start"
while [ -e "$GPAUSE" ]; do sleep 60; done
if [ -e "$PAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or its pause file already exists: touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q338 correction history probe $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 338 ABORTED"; exit 1; }
	say "tune held"
	sleep 20
fi

OUT=chess_engine_uci_corrp EXTRA_FLAGS="-DSV2_CORR_PROBE" bash selfplay/build_uci.sh > "$W/build_p.out" 2>&1
[ -x "$P" ] && [ "$P" -nt search_v2.cpp ] && [ "$P" -nt uci_main.cpp ] && [ "$P" -nt sv2_probe.h ] 	|| { say "☠️ the build did not produce a fresh binary — QUEUE 338 ABORTED"; tail -8 "$W/build_p.out"; exit 1; }
pd=$(fp "$P" "")
say "probe build [$pd] (want $DEF)"
[ "$pd" = "$DEF" ] || { say "☠️ the gate failed — QUEUE 338 ABORTED"; exit 1; }

for set in 1 2; do
	G="$GA"; [ $set = 2 ] && G="$GB"
	say "batch $set ($(basename "$G")): q0 q7 h7 f7"
	probe b${set}_q0 "$Q" "$G" & probe b${set}_q7 "$Q,CORR2_LEARN=7" "$G" & probe b${set}_h7 "$H,CORR2_LEARN=7" "$G" & probe b${set}_f7 "$F,CORR2_LEARN=7" "$G" & wait
	show b${set}_q0 b${set}_q7 b${set}_h7 b${set}_f7
done
say "$(date) QUEUE 338 DONE"
