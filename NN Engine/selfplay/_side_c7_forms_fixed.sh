#!/bin/bash
# 2026-11-26 ~13:55: C7's head, fixed depth only (register item 29). The forms of the reduction scheme on gen 7.8 (g78pgo),
# with the existing knobs (no build): today's saturated product table (LMR_PRODUCT_DIV 64) or a graded one (DIV 1024 = SF11's
# divisor; DIV 512 halfway), each with the near-miss rule (VERIFY_MARGIN 16000, today) or without it (0). The fourth form,
# "cap the reduction at 2, no VERIFY" (today minus the depth-1 probes), needs a new knob and waits for a build.
# Per arm: the WAC bench (solved / nodes / time) and game12 d10 with ENABLE_LMR_COUNTERS + Debug (the reduction histograms,
# the near-miss re-search share, the nodes under them). One process per setting, nice 10, one core; not timed work.
# REGISTERED before any run (guesses from the mechanism; misses are recorded, not explained away):
#  - A0 (DIV 64, VERIFY 0): WAC nodes −25 … −45% vs default (the 39% of nodes under near-miss re-searches mostly vanish);
#    WAC solved −3 … −15.
#  - C1 (DIV 1024, VERIFY on): WAC nodes +15 … +60% (small reductions at shallow depth); reduced scouts with r ≥ 3 < 30%;
#    near-miss re-searches < 30% of reduced scouts.
#  - D1 (DIV 1024, VERIFY 0): nodes −5 … −20% vs C1.
#  - C2 / D2 (DIV 512): between DIV 64 and DIV 1024 on every count.
# Log: /mnt/e/chess_data/c7_forms/fixed.log; each arm's stderr kept as <arm>.err.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
B="$ND/build_uci/chess_engine_uci_g78pgo"
G=/mnt/e/chess_data/sv2_speed/game12.txt
W=/mnt/e/chess_data/c7_forms
T=/tmp/c7_forms
LOG=$W/fixed.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W" "$T"
say() { echo "[c7f] $*" | tee -a "$LOG"; }
pgrep -f '[f]astchess.*tc=[0-9]' >/dev/null && { say "☠️ a timed game is running — NOT RUN"; exit 1; }
say "$(date '+%Y-%m-%d %H:%M:%S') start on g78pgo"
arm() {  # name, knobs
	local nm=$1 k=$2 w g
	w=$( { [ -n "$k" ] && echo "setoption name Knobs value $k"; echo bench; echo quit; } | nice -n 10 "$B" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+ time [0-9]+')
	g=$( { echo "setoption name Debug value true"; echo "setoption name Knobs value ${k:+$k,}ENABLE_LMR_COUNTERS=1"; echo "bench $G 10"; echo quit; } \
		| nice -n 10 "$B" 2> "$T/$nm.err" | grep -oE 'solved [0-9]+/12 nodes [0-9]+')
	cp "$T/$nm.err" "$W/$nm.err"
	grep -q '^\[sv2_lmr\]' "$T/$nm.err" || { say "☠️ $nm: no counter line (Debug off?)"; return; }
	say "$nm [${k:-default}] WAC [$w] · game12 [$g]"
	grep -E '^\[sv2_lmr\]' "$T/$nm.err" | tail -1 | sed "s/^/[c7f]   $nm /" | tee -a "$LOG" >/dev/null
	grep -E '^\[sv2_verify\]' "$T/$nm.err" | tail -1 | sed "s/^/[c7f]   $nm /" | tee -a "$LOG" >/dev/null
}
arm A  ""
arm A0 "VERIFY_MARGIN=0"
arm C2 "LMR_PRODUCT_DIV=512"
arm D2 "LMR_PRODUCT_DIV=512,VERIFY_MARGIN=0"
arm C1 "LMR_PRODUCT_DIV=1024"
arm D1 "LMR_PRODUCT_DIV=1024,VERIFY_MARGIN=0"
say "$(date '+%H:%M:%S') C7 FORMS FIXED DONE"
