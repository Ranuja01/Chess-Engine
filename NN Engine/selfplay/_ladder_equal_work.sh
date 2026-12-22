#!/bin/bash
# The equal-work WAC/STS ladder (arc phase A, 2026-12-03): us (gen 7.10, and S2d = LMR_FRAC=2 when the Cython module carries
# it), SF11 and (Windows side, separately) SF1.1, each on wac.epd and sts300.epd at fixed node budgets. Accuracy is judged at
# EQUAL WORK, never at fixed depth (memory pruning-quality-is-what-it-leaves-behind). Node-limited => deterministic, but it
# still pauses the running tune (b1b_r1.pause) so the box is not oversubscribed; the trap lifts the pause on any exit.
# Output: /mnt/e/chess_data/ladder_ew.log. SF1.1 runs from Windows python (diagnostics/sf_ceiling_win.py), not here.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
RUN="$ND/selfplay/overnight_runner.sh"
TT="${TUNE_TAG:-b1b_r1}"            # the running tune's tag (b1b_r2 during run 2)
PAUSE=/mnt/e/chess_data/$TT.pause
LOG=/mnt/e/chess_data/q315.log
BUDGETS="${BUDGETS:-25000 100000 249014}"
say() { echo "[ladder $(date '+%m-%d %H:%M:%S')] $*"; }

if [ -e "$PAUSE" ] || [ -e /mnt/e/chess_data/gaming.pause ] || tail -1 "$LOG" | grep -q 'held by'; then
	# Someone else's hold (a pause, a timer, the evening block): run under it and leave it exactly as found.
	say "tune already held ($(tail -1 "$LOG" | sed 's/.*held by //')); running under that hold, not touching it"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$LOG")   # only a hold logged AFTER this pause counts (a stale "held by" line does not)
	echo "equal-work ladder $(date)" > "$PAUSE"
	say "pausing the tune; waiting for it to hold"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$LOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$LOG" | grep -q "held by $TT.pause" || { say "ABORT: the tune did not report the hold"; exit 1; }
	say "tune held"
fi

if [ -z "$UCI_ONLY" ]; then   # UCI_ONLY=1: skip the Cython and SF11 rows (they do not change between tunes)
# Gate: the Cython module must be gen 7.10 (WAC d10 254 / 29,326,268); S2d runs only if LMR_FRAC reaches it (250 / 24,923,117).
g=$(bash "$RUN" wac ew_gate V2_PRESET=shipped | grep -E '^(SOLVED|NODES)' | tr '\n' ' ')
say "gate gen 7.10: $g (want SOLVED: Solved 254/300 NODES: 29326268)"
echo "$g" | grep -q 'Solved 254/300 NODES: 29326268' || { say "ABORT: the Cython module is not gen 7.10"; exit 1; }
ARMS="g710:"
s=$(bash "$RUN" wac ew_gate_s2d V2_PRESET=shipped LMR_FRAC=2 | grep -E '^(SOLVED|NODES)' | tr '\n' ' ')
say "gate S2d: $s (want SOLVED: Solved 250/300 NODES: 24923117)"
echo "$s" | grep -q 'Solved 250/300 NODES: 24923117' && ARMS="$ARMS s2d:LMR_FRAC=2" || say "S2d skipped: LMR_FRAC does not reach the Cython module"

for N in $BUDGETS; do
	for arm in $ARMS; do
		name=${arm%%:*}; knob=${arm#*:}
		w=$(bash "$RUN" wac "ew_${name}_n$N" V2_PRESET=shipped NODE_LIMIT=$N MAX_DEPTH=64 $knob | grep -E '^(SOLVED|NODES)' | tr '\n' ' ')
		say "us $name nodes=$N WAC: $w"
		t=$(bash "$RUN" sts "ew_${name}_n$N" V2_PRESET=shipped NODE_LIMIT=$N MAX_DEPTH=64 $knob)
		say "us $name nodes=$N $t"
	done
	for suite in wac.epd sts300.epd; do
		r=$("$PY" diagnostics/_sts_reference.py --engine sf11 --epd $suite --nodes $N 2>&1 | grep -E 'score:|nodes/position')
		say "sf11 nodes=$N $suite: $(echo "$r" | tr '\n' ' ')"
	done
done
fi
# UCI-binary arms (diagnostics/uci_ladder.py): any knob set the binary carries, e.g. S2d or a tuned point. Format
# "label|binary|Knobs" separated by spaces; UCI_ARMS=none skips. The binary is only read, never rebuilt, so this is safe
# while a queue uses it (the tune is paused anyway).
UCI_ARMS="${UCI_ARMS:-s2d|chess_engine_uci_s11pgo|LMR_FRAC=2}"
if [ "$UCI_ARMS" != "none" ]; then
	BL=$(echo $BUDGETS | tr ' ' ',')
	for a in $UCI_ARMS; do
		IFS='|' read -r lab bin kn <<< "$a"
		"$PY" diagnostics/uci_ladder.py --binary "build_uci/$bin" --label "$lab" --knobs "$kn" --nodes "$BL" 2>&1 \
			| grep -E 'score:|FAILED|Error' | while read -r l; do say "uci $l"; done
	done
fi
say "DONE"
