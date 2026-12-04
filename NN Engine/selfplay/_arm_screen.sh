#!/bin/bash
# Build a default-off code arm as its own binary, gate it, and read it on the equal-work UCI ladder, inside one pause of the
# running tune (lifted on any exit; an existing pause file is left as found). Never touches production or the tune's binary.
#   bash selfplay/_arm_screen.sh <out-name> <label> <KNOB=V[,KNOB=V]>      e.g. chess_engine_uci_nt nt SV2_NULL_THREAT=1
# Gates: the build's default bench == gen 7.10 (254 / 29,326,268), LMR_FRAC=2 == S2d (250 / 24,923,117), the arm != default.
# TUNE_TAG (default b1b_r1) names the running tune; its log is /mnt/e/chess_data/q315.log.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
OUTN="${1:?out name}"; LAB="${2:?label}"; KN="${3:?knobs}"
TT="${TUNE_TAG:-b1b_r1}"
PAUSE=/mnt/e/chess_data/$TT.pause
LOG=/mnt/e/chess_data/q315.log
B="$ND/build_uci/$OUTN"
say() { echo "[$LAB $(date '+%m-%d %H:%M:%S')] $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }

if [ -e "$PAUSE" ] || [ -e /mnt/e/chess_data/gaming.pause ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or a pause file already exists: running as is, touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$LOG")   # only a hold logged AFTER this pause counts (a stale "held by" line does not)
	echo "$LAB build + screen $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$LOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$LOG" | grep -q "held by $TT.pause" || { say "ABORT: the tune did not report the hold"; exit 1; }
	say "tune held"
fi
OUT=$OUTN bash selfplay/build_uci.sh | tail -2
[ -x "$B" ] && [ "$B" -nt search_v2.cpp ] && [ "$B" -nt search_engine.cpp ] || { say "ABORT: the build did not produce a fresh binary"; exit 1; }
d=$(fp ""); s=$(fp "LMR_FRAC=2"); o=$(fp "$KN")
say "default [$d] (want solved 254/300 nodes 29326268) · S2d [$s] (want solved 250/300 nodes 24923117) · $KN [$o] (must differ)"
[ "$d" = "solved 254/300 nodes 29326268" ] && [ "$s" = "solved 250/300 nodes 24923117" ] && [ -n "$o" ] && [ "$o" != "$d" ] \
	|| { say "ABORT: a gate failed (off is not byte-identical, or the knob is dead)"; exit 1; }
UCI_ONLY=1 UCI_ARMS="$LAB|$OUTN|$KN" bash selfplay/_ladder_equal_work.sh
say "DONE"
