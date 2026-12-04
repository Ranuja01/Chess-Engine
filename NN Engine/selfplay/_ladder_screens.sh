#!/bin/bash
# Screen 1 of TACTICAL-EFFICIENCY-VS-SF1.1-2026-12-03.md (predictions registered there first): seven knob arms on gen 7.10
# (s11pgo, no base knobs), each gated on a bench fingerprint that must differ from gen 7.10's (a dead knob is void), then
# read on the equal-work UCI ladder. Node-limited, one process; runs under an existing tune hold (never lifts it).
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
ENG="$ND/build_uci/chess_engine_uci_s11pgo"
DEF="solved 254/300 nodes 29326268"
say() { echo "[screen $(date '+%m-%d %H:%M:%S')] $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$ENG" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
ARMS="ce1|CHECK_EXT_FORM=1 ce4|CHECK_EXT_FORM=4 qchk|ENABLE_QCHECK_MASK=1,ENABLE_QCHECK_DEPTH0=1,QGEN_NOISY_ONLY=0 rfp3|RFP_MAX_DEPTH=3 seep0|SEE_PRUNE_CAPTURES=0 lrc1|LMR_RED_CAP=1 lmp3|LMP_BASE=3"
LIVE=""
for a in $ARMS; do
	IFS='|' read -r lab kn <<< "$a"
	f=$(fp "$kn")
	if [ -z "$f" ] || [ "$f" = "$DEF" ]; then say "$lab $kn: bench [$f] == gen 7.10 ⇒ DEAD, skipped"; continue; fi
	say "$lab $kn: bench [$f] (gen 7.10 $DEF)"
	LIVE="$LIVE $lab|chess_engine_uci_s11pgo|$kn"
done
[ -n "$LIVE" ] || { say "no live arm — nothing to read"; exit 0; }
UCI_ONLY=1 UCI_ARMS="${LIVE# }" bash selfplay/_ladder_equal_work.sh
say "DONE"
