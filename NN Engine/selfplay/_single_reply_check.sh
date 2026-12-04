#!/bin/bash
# Screen 2 of TACTICAL-EFFICIENCY-VS-SF1.1-2026-12-03.md (prediction registered there first): build the single-reply
# extension arm (SV2_SINGLE_REPLY_EXT, default 0) as build_uci/chess_engine_uci_srx, gate it (default == gen 7.10's
# fingerprint, LMR_FRAC=2 == S2d's, on != default), then read it on the equal-work UCI ladder. Pauses the running tune
# for the whole job (build + benches + ladder, ~15 min) and lifts the pause on any exit. Never touches s11pgo / production.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
TT="${TUNE_TAG:-b1b_r1}"
PAUSE=/mnt/e/chess_data/$TT.pause
LOG=/mnt/e/chess_data/q315.log
B="$ND/build_uci/chess_engine_uci_srx"
say() { echo "[srx $(date '+%m-%d %H:%M:%S')] $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }

if [ -e "$PAUSE" ] || [ -e /mnt/e/chess_data/gaming.pause ]; then
	say "a pause file already exists: running under it, not touching it"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	echo "single-reply build + screen $(date)" > "$PAUSE"
	say "pausing the tune"
	for i in $(seq 1 120); do tail -2 "$LOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -2 "$LOG" | grep -q "held by $TT.pause" || { say "ABORT: the tune did not report the hold"; exit 1; }
	say "tune held"
fi
OUT=chess_engine_uci_srx bash selfplay/build_uci.sh | tail -2
[ -x "$B" ] && [ "$B" -nt search_v2.cpp ] || { say "ABORT: the build did not produce a fresh binary"; exit 1; }
d=$(fp ""); s=$(fp "LMR_FRAC=2"); o=$(fp "SV2_SINGLE_REPLY_EXT=1")
say "default [$d] (want solved 254/300 nodes 29326268) · S2d [$s] (want solved 250/300 nodes 24923117) · single reply [$o] (must differ)"
[ "$d" = "solved 254/300 nodes 29326268" ] && [ "$s" = "solved 250/300 nodes 24923117" ] && [ -n "$o" ] && [ "$o" != "$d" ] \
	|| { say "ABORT: a gate failed (off is not byte-identical, or the knob is dead)"; exit 1; }
UCI_ONLY=1 UCI_ARMS="srx|chess_engine_uci_srx|SV2_SINGLE_REPLY_EXT=1" bash selfplay/_ladder_equal_work.sh
say "DONE"
