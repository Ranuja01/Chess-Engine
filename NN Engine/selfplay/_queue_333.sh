#!/bin/bash
# 2026-12-10 ~14:10, queue #333: LATE-MOVE PRUNING'S BAND BY IMPROVING — S4 option 2's second consumer (SF's (3 + d²) / (2 −
# improving) halves the threshold at a node that is not improving; ours, LMP_BASE 2 + LMP_SCALE · rd², is about SF's improving
# threshold everywhere). Counting only, no games: the -DSV2_RFP_VERIFY build now also counts, at null-window nodes, the late
# quiet moves a halved threshold would prune (index in [T / 2, T)), as today's search scores them; "raised" = the score beat
# alpha (a cutoff the halved threshold would lose). By class (improving / not / unknown) and remaining depth.
# Runs after #332 (waits for it to end) in one short pause of the block 2 tune. Build chess_engine_uci_rfpv; gate (stride
# unset == production 252 / 23,695,629); bench twice, stride 0 (no extra searches): default, and SV2_NODE_EVAL_ALL=1 (more
# nodes classed; the base the consumer would sit on, as in #332's ie arm).
# REGISTERED (before any run): band moves raise alpha 1 … 8% overall; the premise of the halving — at equal rd, not-improving
#   band moves raise alpha at ≤ 0.7× the improving class's rate. FALSIFIED if not-improving ≥ improving at most depths.
#   Decision rule for a screen arm (LMP threshold cut at not-improving nodes): not-improving band raises alpha ≤ 3% (with
#   SV2_NODE_EVAL_ALL=1) ⇒ build and screen it on top of #332's ie; above 3% ⇒ not as the next consumer.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
L332=/mnt/e/chess_data/q332.log
B="$ND/build_uci/chess_engine_uci_rfpv"
W=/mnt/e/chess_data/q333
DEF="solved 252/300 nodes 23695629"
mkdir -p "$W"
say() { echo "[q333] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }

say "queued; waiting for #332 to end"
until grep -qE 'QUEUE 332 (DONE|ABORTED)' "$L332" 2>/dev/null && ! pgrep -f "[_]queue_332" >/dev/null; do sleep 60; done
sleep 90   # #332's exit lifts the tune's pause; let the tune take its next point before pausing it again
if [ -e "$PAUSE" ] || [ -e /mnt/e/chess_data/gaming.pause ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or a pause file already exists: running as is, touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q333 lmp band count $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 333 ABORTED"; exit 1; }
	say "tune held"
fi
OUT=chess_engine_uci_rfpv EXTRA_FLAGS=-DSV2_RFP_VERIFY bash selfplay/build_uci.sh > "$W/build.out" 2>&1
[ -x "$B" ] && [ "$B" -nt search_v2.cpp ] && [ "$B" -nt sv2_probe.h ] || { say "☠️ the build did not produce a fresh binary — QUEUE 333 ABORTED"; tail -5 "$W/build.out"; exit 1; }
d=$(fp "")
say "rfpv stride off [$d] (want $DEF)"
[ "$d" = "$DEF" ] || { say "☠️ the verify build is not byte-identical with the check off — QUEUE 333 ABORTED"; exit 1; }
for kn in "" "SV2_NODE_EVAL_ALL=1"; do
	say "bench, counting only, knobs [${kn:-none}]"
	k=""; [ -n "$kn" ] && k="setoption name Knobs value $kn"
	printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -E '^bench|lmp band' | sed "s/^/[q333]   /"
done
say "$(date) QUEUE 333 DONE"
