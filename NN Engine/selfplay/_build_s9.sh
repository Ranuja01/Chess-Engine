#!/bin/bash
# 2026-11-26 ~14:30: the s9 test build — the phase H leftovers and the S5 Stack D cap knob, every new knob default 0:
#   HYG2_FIX 1 (S2-20, the pre-search stops at the stop), 2 (S2-21, a cut-short null search is not the node's result),
#   4 (S2-19, the "deeper" rule sees a TT answer's own depth); ASP_MATE_FULL (S3-1, a mate-range aspiration fail takes the
#   full window at once); UNDERPROMO_QUIET 1 / 2 (S3-20, quiet under-promotions ordered / reduced and pruned as quiets);
#   LMR_RED_CAP (Stack D: no reduced scout loses more than N plies).
# WHEN: no timed game running (refuses otherwise). Light: one compile job (nice 10), training and benches at concurrency 1.
# Output: build_uci/chess_engine_uci_s9pgo (PGO as g78: gen build, 8 training games at st=0.25, use build). Production and
# g78pgo are not touched.
# GATES (s9pgo usable only if all pass): default == g78pgo == 249 / 36,084,605; game12 d10 == g78pgo; v1 250 / 35,310,775-778;
#   the gen 7.7 knobs (all eleven at 0) == 254 / 35,922,538; HYG2_FIX=1 and HYG2_FIX=2 == default at fixed depth (they fire
#   only when a search is stopped); LMR_RED_CAP=2 ≠ default (live).
# REGISTERED before any run (guesses; misses are recorded, not explained away):
#   - HYG2_FIX=4: WAC nodes −1 … +1% (narrow); may equal.
#   - ASP_MATE_FULL=1: WAC nodes −5 … 0% (WAC is mate-rich), solved ±2; game12 equal or within ±1%.
#   - UNDERPROMO_QUIET=1 / 2 / 3: WAC nodes within ±1% each (quiet under-promotions are rare), solved ±1.
#   - LMR_RED_CAP=2: WAC nodes +5 … +25% (the probes' fail-lows by more than 16 pawns are now searched at depth − 2);
#     LMR_RED_CAP=2,VERIFY_MARGIN=0 (Stack D's arm B): nodes −20 … −40% vs default.
#   - REPLAY (node-limited, the stop lands mid-search): g78-like moves under HYG2_FIX=1 and =2 differ from HYG2_FIX=0
#     somewhere in 8 openings × 40 plies at nodes 250000 (the fixes change what later searches inherit); HYG2_FIX=4 too.
# Stop: touch /mnt/e/chess_data/build_s9.stop (before the build starts).
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
P=/mnt/e/chess_data/pgo_s9
W=/mnt/e/chess_data/build_s9
T=/tmp/build_s9
G=/mnt/e/chess_data/sv2_speed/game12.txt
G78="$ND/build_uci/chess_engine_uci_g78pgo"
NEW="$ND/build_uci/chess_engine_uci_s9pgo"
STOP=/mnt/e/chess_data/build_s9.stop
ALLOFF="SV2_FUT_BOUND=0,ROOT_M0_CUT=0,DECAY_FIX=0,QPREC_FIX=0,HYG_FIX=0,PS_SCOUT_FIX=0,PS_TT_PROBE_FIX=0,PS_TT_FLAG_FIX=0,PV_FIX=0,TM_ITER_CAP=0,TM_ITER_FLOOR=0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
mkdir -p "$W" "$T"; rm -f "$STOP"
show() { sed "s/^/[s9]   /"; }
timed_running() { pgrep -f '[f]astchess.*tc=[0-9]' >/dev/null; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+ time [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
sn() { echo "$1" | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+'; }
pct() { awk -v a="$(echo "$1" | grep -oE 'nodes [0-9]+' | grep -oE '[0-9]+')" -v b="$(echo "$2" | grep -oE 'nodes [0-9]+' | grep -oE '[0-9]+')" 'BEGIN { if (a == "" || b == "" || b == 0) print "?"; else printf "%+.2f%%", 100 * (a - b) / b }'; }
# The engine plays itself at a node limit from each opening, one process (TT and histories carry from move to move, as in a
# game), ucinewgame between openings only. Prints the move sequence of every opening, one line each.
replay() {  # binary, knobs, nodes, plies
	local bin="$1" k="$2" line bm moves fen
	coproc ENG { "$bin" 2>/dev/null; }
	local IN=${ENG[1]} OUT=${ENG[0]}
	printf 'uci\nsetoption name OwnBook value false\n%s\nisready\n' "${k:+setoption name Knobs value $k}" >&$IN
	while read -r -t 60 line <&$OUT; do [[ $line == readyok* ]] && break; done
	while read -r fen; do
		printf 'ucinewgame\nisready\n' >&$IN
		while read -r -t 60 line <&$OUT; do [[ $line == readyok* ]] && break; done
		moves=""
		for ((p = 0; p < $4; p++)); do
			printf 'position fen %s%s\ngo nodes %s\n' "$fen" "${moves:+ moves$moves}" "$3" >&$IN
			bm=""
			while read -r -t 120 line <&$OUT; do [[ $line == bestmove* ]] && { bm=${line#bestmove }; bm=${bm%% *}; break; }; done
			{ [ -z "$bm" ] || [ "$bm" = "(none)" ] || [ "$bm" = "0000" ]; } && break
			moves="$moves $bm"
		done
		echo "$moves"
	done < "$T/rp_fens.txt"
	printf 'quit\n' >&$IN; wait "$ENG_PID" 2>/dev/null
}

echo "[s9] $(date '+%Y-%m-%d %H:%M:%S') start"
timed_running && { echo "[s9] ☠️ a timed game is running — BUILD S9 NOT RUN"; exit 1; }
[ -e "$STOP" ] && { echo "[s9] stop file — BUILD S9 NOT RUN"; exit 0; }
T0=$(date +%s)
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_s9gen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_s9gen" name=a option.OwnBook=false st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_s9gen" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 779 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_s9pgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 \
		|| { echo "[s9] ☠️ PGO use build failed — BUILD S9 FAILED"; grep -iE 'error' "$W/use.out" | head -12 | show; exit 1; }
else
	echo "[s9] ☠️ PGO gen build failed — BUILD S9 FAILED"; grep -iE 'error' "$W/gen.out" | head -12 | show; exit 1
fi
echo "[s9] $(date '+%H:%M') build done ($(( ($(date +%s) - T0) / 60 )) min) — the sources are free to edit"

# ── gates ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
a=$(fp "$NEW" ""); b=$(fp "$G78" ""); D=$(sn "$a")
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
ga=$(gfp "$NEW" ""); gb=$(gfp "$G78" "")
off=$(sn "$(fp "$NEW" "$ALLOFF")")
h1=$(sn "$(fp "$NEW" "HYG2_FIX=1")"); h2=$(sn "$(fp "$NEW" "HYG2_FIX=2")")
cap=$(fp "$NEW" "LMR_RED_CAP=2")
echo "[s9] default s9 [$a] · g78pgo [$b] (== 249 / 36084605) · v1 [$v1] · game12 s9 [$ga] == g78 [$gb] · gen 7.7 knobs [$off] (254 / 35922538)"
echo "[s9] HYG2_FIX=1 [$h1] · HYG2_FIX=2 [$h2] (both == default at fixed depth) · LMR_RED_CAP=2 [$cap] (must differ)"
OK=1
[ "$D" = "solved 249/300 nodes 36084605" ] && [ "$(sn "$b")" = "$D" ] && echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' \
	&& [ -n "$ga" ] && [ "$ga" = "$gb" ] && [ "$off" = "solved 254/300 nodes 35922538" ] && [ "$h1" = "$D" ] && [ "$h2" = "$D" ] \
	&& [ -n "$cap" ] && [ "$(sn "$cap")" != "$D" ] || OK=0
if [ "$OK" = 1 ]; then echo "[s9] ✅ every s9pgo gate passed — s9pgo usable"; else echo "[s9] ☠️ an s9pgo gate failed — s9pgo NOT usable"; exit 1; fi

# ── fixed-depth reads (registered in the header) ─────────────────────────────────────────────────────────────────────────
echo "[s9] fixed depth vs default [$D] (WAC nodes % · game12):"
for k in HYG2_FIX=4 ASP_MATE_FULL=1 UNDERPROMO_QUIET=1 UNDERPROMO_QUIET=2 UNDERPROMO_QUIET=3 LMR_RED_CAP=2 "LMR_RED_CAP=2,VERIFY_MARGIN=0" \
	"HYG2_FIX=7,ASP_MATE_FULL=1"; do
	r=$(fp "$NEW" "$k"); g=$(gfp "$NEW" "$k")
	echo "[s9]   $k: WAC [$r] ($(pct "$r" "$a")) · game12 [$g] $([ "$(sn "$r")" = "$D" ] && [ "$g" = "$ga" ] && echo '— SAME as default' || echo '— live')"
done

# ── the node-limited replay (S2-20 / S2-21 fire only when a search is stopped) ───────────────────────────────────────────
head -n 8 "$O/openings_uho.epd" | awk '{ print $1 " " $2 " " $3 " " $4 " 0 1" }' > "$T/rp_fens.txt"
replay "$NEW" "" 250000 40 > "$T/rp_0.txt"
echo "[s9] replay 8 openings × 40 plies at 250k nodes: default $(wc -w < "$T/rp_0.txt") moves"
for k in HYG2_FIX=1 HYG2_FIX=2 HYG2_FIX=4 "HYG2_FIX=7,ASP_MATE_FULL=1"; do
	f="$T/rp_$(echo "$k" | tr -c 'A-Za-z0-9' '_').txt"
	replay "$NEW" "$k" 250000 40 > "$f"
	nd=$(paste -d'|' "$T/rp_0.txt" "$f" | awk -F'|' '$1 != $2 { n++ } END { print n + 0 }')
	first=$(paste -d'|' "$T/rp_0.txt" "$f" | awk -F'|' '$1 != $2 { split($1, a, " "); split($2, b, " "); for (i = 1; i in a || i in b; i++) if (a[i] != b[i]) { print "opening " NR " ply " i; exit } }')
	echo "[s9]   $k: openings whose line differs from default: $nd of 8${first:+ (first: $first)}"
done
cp "$T"/rp_*.txt "$W/" 2>/dev/null
echo "[s9] $(date) BUILD S9 DONE ($(( ($(date +%s) - T0) / 60 )) min)"
