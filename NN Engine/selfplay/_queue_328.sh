#!/bin/bash
# 2026-12-10 ~13:05, queue #328: REVERSE FUTILITY'S NEAR MISSES, BY IMPROVING — the cuts a margin narrowed for improving nodes
# would ADD (SF's form, margin × (depth − improving)). #327 (12:24) read today's cuts: 0.30% wrong; not-improving 5× improving
# at rd 1 but only 0.8% of cuts; unknown 65% (S4-NODE-EVAL-AUDIT 12-10). A diagnostic, no games, inside one pause of the block 2
# tune (#326, b2_r1; lifted on any exit). Same build as #327 plus the near-miss count (-DSV2_RFP_VERIFY): an eligible node that
# misses the bar by at most one margin step (eval >= beta + margin × (rd − 1)); 1 in SV2_RV_STRIDE runs its own search through a
# nested call and "held" = it reached beta (the added cut would have been right). Split by class, rd, and the deficit in thirds
# of the margin. The cut lines repeat #327 (a replication on a rebuilt binary).
# REGISTERED (before any run): held rate improving 94 … 99%, not improving 80 … 95%, unknown 94 … 99%; held falls as the
#   deficit grows (first third ≥ last third) in every class with ≥ 200 checked. Decision rule for a screen arm
#   (RFP_MARGIN_IMPROVING, to build): improving near misses in the first third of the deficit hold ≥ 97% ⇒ a narrower margin
#   for improving nodes (by a third of a step) is worth a ladder screen; below 97% ⇒ not as a first consumer.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
B="$ND/build_uci/chess_engine_uci_rfpv"
W=/mnt/e/chess_data/q328
DEF="solved 252/300 nodes 23695629"
mkdir -p "$W"
say() { echo "[q328] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }

say "start"
if [ -e "$PAUSE" ] || [ -e /mnt/e/chess_data/gaming.pause ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or a pause file already exists: running as is, touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")   # only a hold logged AFTER this pause counts
	echo "q328 rfp verify $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 328 ABORTED"; exit 1; }
	say "tune held"
fi
OUT=chess_engine_uci_rfpv EXTRA_FLAGS=-DSV2_RFP_VERIFY bash selfplay/build_uci.sh > "$W/build.out" 2>&1
[ -x "$B" ] && [ "$B" -nt search_v2.cpp ] && [ "$B" -nt sv2_probe.h ] || { say "☠️ the build did not produce a fresh binary — QUEUE 328 ABORTED"; tail -5 "$W/build.out"; exit 1; }
d=$(fp "")
say "rfpv stride off [$d] (want $DEF)"
[ "$d" = "$DEF" ] || { say "☠️ the verify build is not byte-identical with the check off — QUEUE 328 ABORTED"; exit 1; }
for st in 16; do
	say "bench at SV2_RV_STRIDE=$st"
	t=$(date +%s)
	printf 'setoption name Knobs value SV2_RV_STRIDE=%s\nbench\nquit\n' $st | "$B" 2>&1 | grep -E '^bench|rfp (verify|near)' | sed "s/^/[q328]   /"
	say "stride $st took $(( $(date +%s) - t )) s"
done
say "$(date) QUEUE 328 DONE"
