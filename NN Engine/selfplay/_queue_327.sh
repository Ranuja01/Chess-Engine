#!/bin/bash
# 2026-12-10 ~12:45, queue #327: REVERSE FUTILITY'S ERROR RATE, BY IMPROVING (S4 option 2's gate; S4-NODE-EVAL-AUDIT §7 and §9b:
# "the error rate per class needs the prune-verification log (not built for v2)"). A diagnostic, no games, inside one pause
# of the block 2 tune (#326, b2_r1; lifted on any exit).
# Build chess_engine_uci_rfpv with -DSV2_RFP_VERIFY (sv2_probe.h Sv2RfpVerify): one reverse-futility cut in SV2_RV_STRIDE is
# also searched with the cut skipped at that node, same window; wrong = that search came back below beta. Split by improving
# (node-entry eval vs two plies back: improving / not / unknown), remaining depth and the eval's clearance over beta + margin.
# Steps: build; gate (stride unset == production 252 / 23,695,629); bench at stride 16 (the summary prints at bench end).
# REGISTERED (before any run): overall wrong rate 0.5 … 4%; it falls with clearance (the < 250 mp bucket highest) and rises
#   with remaining depth. The premise of option 2 bit 2 (a reverse-futility margin by improving): the not-improving class is
#   wrong at ≥ 1.5× the improving class's rate at equal remaining depth. FALSIFIED if not-improving ≤ improving at most depths
#   (then a margin split has nothing to separate, and improving's first consumer is not reverse futility).
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
TT=b2_r1
PAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
B="$ND/build_uci/chess_engine_uci_rfpv"
W=/mnt/e/chess_data/q327
DEF="solved 252/300 nodes 23695629"
mkdir -p "$W"
say() { echo "[q327] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }

say "start"
if [ -e "$PAUSE" ] || [ -e /mnt/e/chess_data/gaming.pause ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or a pause file already exists: running as is, touching no pause file"
else
	trap 'rm -f "$PAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")   # only a hold logged AFTER this pause counts
	echo "q327 rfp verify $(date)" > "$PAUSE"
	say "pausing the tune ($TT)"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 327 ABORTED"; exit 1; }
	say "tune held"
fi
OUT=chess_engine_uci_rfpv EXTRA_FLAGS=-DSV2_RFP_VERIFY bash selfplay/build_uci.sh > "$W/build.out" 2>&1
[ -x "$B" ] && [ "$B" -nt search_v2.cpp ] && [ "$B" -nt sv2_probe.h ] || { say "☠️ the build did not produce a fresh binary — QUEUE 327 ABORTED"; tail -5 "$W/build.out"; exit 1; }
d=$(fp "")
say "rfpv stride off [$d] (want $DEF)"
[ "$d" = "$DEF" ] || { say "☠️ the verify build is not byte-identical with the check off — QUEUE 327 ABORTED"; exit 1; }
for st in 16; do
	say "bench at SV2_RV_STRIDE=$st"
	t=$(date +%s)
	printf 'setoption name Knobs value SV2_RV_STRIDE=%s\nbench\nquit\n' $st | "$B" 2>&1 | grep -E '^bench|rfp verify' | sed "s/^/[q327]   /"
	say "stride $st took $(( $(date +%s) - t )) s"
done
say "$(date) QUEUE 327 DONE"
