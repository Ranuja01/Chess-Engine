#!/bin/bash
# 2026-12-11, queue #339: the correction-history probe's deciding measure, on games not used before. #338 (the constant taken
# out) read two ways: across all reverse-futility nodes the ORIGINAL learning predicts the error better (it takes 5.5-6.1%
# of the square at quarter weights, CORR2_LEARN=7 0.8-0.9%, 3.2-3.5% at full weights), but near the two decisions LEARN=7
# separates right cuts from wrong ones better. #338's rule (LEARN=7 at least 1 point above q0) therefore FAILED. What play
# uses is only the decisions, so this run counts them: at the same number of cuts as today, how many cuts does the search
# contradict with the correction (k = 0.5, 1, 2 times the run's weights) against without (k = 0)? Equal cut counts, so a flat
# shift cannot pass.
# Arms: q0 = the original learning at quarter weights (the form both game tests played), f0 = the same at full weights,
#   f7 = CORR2_LEARN=7 at full weights, f7b = f7 with CORR2_CUT_PCT=40 (a cutoff's lesson weighs 40%: in #337-#338 cutoffs
#   taught "too low" about twice as often as fail-lows taught "too high"; Stockfish weighs them 12 against 18).
# Sets: s335002 and s335007, 30 games each, 1 sample in 100.
# REGISTERED (before any run), wrong cuts against the raw eval at the same number of cuts, at the better of k = 0.5 and 1:
#   q0 reverse futility -1 ... -5%, stand-pat 0 ... -3%; f7 -5 ... -15% and -3 ... -10%; f7b at least as good as f7.
# DECISION: an arm goes on to a screen (then games) if on BOTH sets and at BOTH decisions it makes fewer wrong cuts, and the
#   four falls average >= 5%. If only one decision passes (both sets, average >= 5%), the correction is screened at that
#   decision alone. Otherwise CORR2 is re-parked; no more probe rounds.
# The block 2 tune (#326, b2_r1) is paused for the run (lifted on any exit). HOLD: gaming.pause.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
GPAUSE=/mnt/e/chess_data/gaming.pause
W=/mnt/e/chess_data/q339
P="$ND/build_uci/chess_engine_uci_corrp"
GA=/mnt/e/chess_data/r335/A_s335002.pgn
GB=/mnt/e/chess_data/r335/A_s335007.pgn
DEF="solved 252/300 nodes 23695629"
Q="CORR2=1,CORR2_WP=88,CORR2_WN=100"
H="CORR2=1,CORR2_WP=175,CORR2_WN=200"
F="CORR2=1,CORR2_WP=350,CORR2_WN=400"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q339] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
probe() {  # label, knobs, pgn
	nice -n 5 "$PY" diagnostics/corr_probe.py --binary "$P" --pgn "$3" --label "$1" --knobs "$2" --games 30 --nodes 150000 --stride 100 > "$W/$1.out" 2>&1
	echo "rc=$?" >> "$W/$1.out"
}
show() { for x in "$@"; do sed "s/^/[q339]   /" "$W/$x.out"; done; }

say "start"
while [ -e "$GPAUSE" ]; do sleep 60; done
if [ -e "$PAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or its pause file already exists: touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q339 correction history probe $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 339 ABORTED"; exit 1; }
	say "tune held"
	sleep 20
fi

OUT=chess_engine_uci_corrp EXTRA_FLAGS="-DSV2_CORR_PROBE" bash selfplay/build_uci.sh > "$W/build_p.out" 2>&1
[ -x "$P" ] && [ "$P" -nt search_v2.cpp ] && [ "$P" -nt uci_main.cpp ] && [ "$P" -nt sv2_probe.h ] 	|| { say "☠️ the build did not produce a fresh binary — QUEUE 339 ABORTED"; tail -8 "$W/build_p.out"; exit 1; }
pd=$(fp "$P" "")
say "probe build [$pd] (want $DEF)"
[ "$pd" = "$DEF" ] || { say "☠️ the gate failed — QUEUE 339 ABORTED"; exit 1; }

for set in 1 2; do
	G="$GA"; [ $set = 2 ] && G="$GB"
	say "batch $set ($(basename "$G")): q0 f0 f7 f7b"
	probe b${set}_q0 "$Q" "$G" & probe b${set}_f0 "$F" "$G" & probe b${set}_f7 "$F,CORR2_LEARN=7" "$G" & probe b${set}_f7b "$F,CORR2_LEARN=7,CORR2_CUT_PCT=40" "$G" & wait
	show b${set}_q0 b${set}_f0 b${set}_f7 b${set}_f7b
done
say "$(date) QUEUE 339 DONE"
