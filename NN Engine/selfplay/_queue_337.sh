#!/bin/bash
# 2026-12-11 (owner: "go ahead with the next S4 part"), queue #337: S4 OPTION 4, CORRECTION HISTORY (CORR2) — does it predict
# the eval's error, and does fixing what it learns from help? No games. Why now: the parked register's trigger for CORR2 is
# S4's node eval, "first fix D1": the tables learned only from nodes that do not cut, so almost every lesson was "eval too
# high". New knob CORR2_LEARN (default 0, byte-identical): 1 = also a quiet beta cutoff, 2 = a fail-low whatever its
# highest-scoring move, 4 = a fail-low by the bound it returns (SV2_FUT_BOUND, shipped after both CORR2 game tests).
# Two builds: chess_engine_uci_corrl (plain) and chess_engine_uci_corrp (-DSV2_CORR_PROBE, measuring only).
# Gates: corrl default == 252 / 23,695,629; corrl ie == 251 / 22,371,149; CORR2 at quarter weights reads the same on corrl and
#   on rfpl (the learning code moved into one place); CORR2_LEARN=7 differs; corrp with the sampling off == the default.
# Probe (diagnostics/corr_probe.py): 20 real games a run, one side's moves searched in order at 150k nodes so the tables carry
#   over as in play; 1 in 400 of the nodes where reverse futility is tested is searched with a +-2 pawn window at its own
#   depth: error = search value - raw eval, against the correction read just before. Weights q = quarter (88 / 100), h = half
#   (175 / 200), f = full (350 / 400).
#   batch 1 (games from s335001): q0 q1 q3 q7 (the digit = CORR2_LEARN)
#   batch 2 (games from s335006): q0 q7 h7 f7
#   batch 3 (games from s335001): f0 h7 f7, and q7 on ie's base
# REGISTERED (before any run):
#   R1 lessons: LEARN=0 down : up >= 5 : 1; LEARN=1 and above between 1 : 3 and 3 : 1.
#   R2 the fitted correction removes of the squared error (all depths): q0 0 ... 1.5%, q7 1 ... 5%.
#   R3 same sign: q0 50 ... 57%, q7 55 ... 65%.
# DECISION: CORR2 goes on to a screen and games if some LEARN > 0 arm's fitted correction removes >= 2% on BOTH game sets and
#   at least 1 point more than q0 there; its weights start from that fit. Under 1% in every arm = no signal on this eval:
#   re-park CORR2 with that reason. In between: read before deciding.
# The block 2 tune (#326, b2_r1) is paused for the run (lifted on any exit). HOLD: gaming.pause.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
GPAUSE=/mnt/e/chess_data/gaming.pause
W=/mnt/e/chess_data/q337
L="$ND/build_uci/chess_engine_uci_corrl"
P="$ND/build_uci/chess_engine_uci_corrp"
R="$ND/build_uci/chess_engine_uci_rfpl"
GA=/mnt/e/chess_data/r335/A_s335001.pgn
GB=/mnt/e/chess_data/r335/A_s335006.pgn
DEF="solved 252/300 nodes 23695629"
IEFP="solved 251/300 nodes 22371149"
IE="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1"
Q="CORR2=1,CORR2_WP=88,CORR2_WN=100"
H="CORR2=1,CORR2_WP=175,CORR2_WN=200"
F="CORR2=1,CORR2_WP=350,CORR2_WN=400"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q337] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
probe() {  # label, knobs, pgn
	nice -n 5 "$PY" diagnostics/corr_probe.py --binary "$P" --pgn "$3" --label "$1" --knobs "$2" --games 20 --nodes 150000 --stride 400 > "$W/$1.out" 2>&1
	echo "rc=$?" >> "$W/$1.out"
}
show() { for x in "$@"; do sed "s/^/[q337]   /" "$W/$x.out"; done; }

say "start"
while [ -e "$GPAUSE" ]; do sleep 60; done
if [ -e "$PAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or its pause file already exists: touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q337 correction history probe $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 337 ABORTED"; exit 1; }
	say "tune held"
	sleep 20
fi

OUT=chess_engine_uci_corrl bash selfplay/build_uci.sh > "$W/build_l.out" 2>&1
OUT=chess_engine_uci_corrp EXTRA_FLAGS="-DSV2_CORR_PROBE" bash selfplay/build_uci.sh > "$W/build_p.out" 2>&1
for b in "$L" "$P"; do
	[ -x "$b" ] && [ "$b" -nt search_v2.cpp ] && [ "$b" -nt uci_main.cpp ] && [ "$b" -nt search_engine.h ] \
		|| { say "☠️ a build did not produce a fresh binary — QUEUE 337 ABORTED"; tail -8 "$W"/build_?.out; exit 1; }
done
say "built"
fp "$L" "" > "$W/g_def" & fp "$L" "$IE" > "$W/g_ie" & fp "$L" "$Q" > "$W/g_ql" & fp "$R" "$Q" > "$W/g_qr" & wait
fp "$L" "$Q,CORR2_LEARN=7" > "$W/g_q7" & fp "$P" "" > "$W/g_pdef" & fp "$L" "$Q,CORR2_LEARN=1" > "$W/g_q1" & wait
d=$(cat "$W/g_def"); e=$(cat "$W/g_ie"); ql=$(cat "$W/g_ql"); qr=$(cat "$W/g_qr"); q7=$(cat "$W/g_q7"); q1=$(cat "$W/g_q1"); pd=$(cat "$W/g_pdef")
say "default [$d] (want $DEF) · ie [$e] (want $IEFP) · quarter weights [$ql] (rfpl reads [$qr]) · + LEARN=1 [$q1] · + LEARN=7 [$q7] · probe build [$pd] (want $DEF)"
[ "$d" = "$DEF" ] && [ "$e" = "$IEFP" ] && [ -n "$ql" ] && [ "$ql" = "$qr" ] && [ -n "$q7" ] && [ "$q7" != "$ql" ] && [ "$q1" != "$ql" ] && [ "$pd" = "$DEF" ] \
	|| { say "☠️ a gate failed — QUEUE 337 ABORTED"; exit 1; }

say "batch 1 (s335001): q0 q1 q3 q7"
probe b1_q0 "$Q" "$GA" & probe b1_q1 "$Q,CORR2_LEARN=1" "$GA" & probe b1_q3 "$Q,CORR2_LEARN=3" "$GA" & probe b1_q7 "$Q,CORR2_LEARN=7" "$GA" & wait
show b1_q0 b1_q1 b1_q3 b1_q7
say "batch 2 (s335006): q0 q7 h7 f7"
probe b2_q0 "$Q" "$GB" & probe b2_q7 "$Q,CORR2_LEARN=7" "$GB" & probe b2_h7 "$H,CORR2_LEARN=7" "$GB" & probe b2_f7 "$F,CORR2_LEARN=7" "$GB" & wait
show b2_q0 b2_q7 b2_h7 b2_f7
say "batch 3 (s335001): f0 h7 f7, q7 on ie"
probe b3_f0 "$F" "$GA" & probe b3_h7 "$H,CORR2_LEARN=7" "$GA" & probe b3_f7 "$F,CORR2_LEARN=7" "$GA" & probe b3_q7ie "$IE,$Q,CORR2_LEARN=7" "$GA" & wait
show b3_f0 b3_h7 b3_f7 b3_q7ie
say "$(date) QUEUE 337 DONE"
