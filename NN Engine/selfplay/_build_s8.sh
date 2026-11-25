#!/bin/bash
# 2026-11-25 ~00:00: the s8 test build — S2-29 `TT_REPL_FIX` and S2-7 / S2-18 `PV_FIX` (search_engine.h beside HYG_FIX), with
# their counters in the counter build (FIXCNT_BUILD: TTSCNT and PVCNT lines with FIX_COUNT_LOG). Every new knob defaults to 0.
# The s7 knobs are unchanged. WHEN: while the owner's gaming.pause holds #295 (or after #295 is DONE), no timed game running.
# While it works it holds #295 with q295.pause (so the owner's "done" cannot restart timed games mid-build) and removes that
# file at the end (unless it was there before). Light: one compile job (nice 10), training and benches at concurrency 1.
# Outputs: build_uci/chess_engine_uci_s8pgo (PGO as s7: gen build, 8 training games at st=0.25, use build) and
# build_uci/chess_engine_uci_cnt8 (plain, -DFIXCNT_BUILD). Production, s7pgo and #295's binaries are not touched.
# GATES (s8pgo usable only if all pass):
#  - default == g77pgo == 254 / 35,922,538; game12 d10 == g77pgo; v1 250 / 35,310,775-778;
#  - s7 knobs reproduce (BUILD-S7 table): HYG_FIX=31 257 / 35,665,589; QPREC_FIX=3 254 / 36,028,614; DECAY_FIX=3
#    254 / 35,954,994; the pre-search trio 253 / 35,467,310; CHECK_EXT_FORM=3 255 / 35,250,045;
#  - cnt8 default bench == 254 / 35,922,538 (the counters count only);
#  - LIVENESS (must differ from the default bench): TT_REPL_FIX 1, 2, 3, 7; PV_FIX 1, 3. TT_REPL_FIX=4 equal BY DESIGN in
#    bench (one search per position, so no entry is from an earlier search); it is read in the replay below. PV_FIX=2 may
#    equal (S2-18 alone reaches pv_table[0] only through rows that are copied): recorded, not a gate.
# COUNTS (cnt8): WAC d10 bench (the TT is cleared per position) at default, PV_FIX=1, PV_FIX=3; and a REPLAY (the engine plays
#  itself at depth 9 for 60 plies from the first 8 UHO openings, one process, no TT clear inside a game, so entries from earlier
#  searches exist) at default, TT_REPL_FIX=7 and PV_FIX=1.
# REGISTERED (before any run; ranges are guesses from the mechanism, misses are recorded, not explained away):
#  - bench nodes vs 35,922,538: TT_REPL_FIX=1 −2 … +2%; =2 −4 … +4%; =3 −4 … +4%; =7 −4 … +4%; PV_FIX=1 live, −3 … +3%;
#    PV_FIX=2 live, −2 … +2%; PV_FIX=3 −3 … +3%.
#  - TTSCNT (bench): kept / same 5 … 30%; kept_near / kept > 50%; kept_exact / kept < 15%; kept_flip / kept 20 … 60%;
#    kept_old 0 (by design). Replay: kept_old / kept 10 … 50%.
#  - PVCNT (default): stale / copies 1 … 20%; iters_stale / iters 10 … 50%; min_faillow_writes > 0 (the S2-18 shape fires).
#    ★ PV_FIX=1: stale == 0 AND iters_stale == 0 exactly, in bench and replay — the fix's self-check. A non-zero count means a
#    path the reset misses: s8pgo stays usable for TT_REPL_FIX, PV_FIX is not ready.
#  - speed: default bench time s8pgo vs g77pgo and s7pgo within ±2% (one sample each, a gaming box: recorded, not a gate).
# Stop: touch /mnt/e/chess_data/build_s8.stop (before the build starts).
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
P=/mnt/e/chess_data/pgo_s8
W=/mnt/e/chess_data/build_s8
T=/tmp/build_s8
G=/mnt/e/chess_data/sv2_speed/game12.txt
G77="$ND/build_uci/chess_engine_uci_g77pgo"
S7="$ND/build_uci/chess_engine_uci_s7pgo"
NEW="$ND/build_uci/chess_engine_uci_s8pgo"
CNT="$ND/build_uci/chess_engine_uci_cnt8"
Q295=/mnt/e/chess_data/q295.log
HOLD=/mnt/e/chess_data/q295.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
STOP=/mnt/e/chess_data/build_s8.stop
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
mkdir -p "$W" "$T"; rm -f "$STOP"
show() { sed "s/^/[s8]   /"; }
timed_running() { pgrep -f '[f]astchess.*tc=[0-9]' >/dev/null; }
q295_done() { grep -qE 'QUEUE 295 (DONE|ABORTED)' "$Q295" 2>/dev/null || ! pgrep -f "[_]queue_295.sh" >/dev/null; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+ time [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
sn() { echo "$1" | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+'; }   # drops the time field
# The counter lines of one bench (cumulative per process: the last line of each kind).
cb() {  # binary, knobs
	local k="FIX_COUNT_LOG=1"; [ -n "$2" ] && k="$2,FIX_COUNT_LOG=1"
	printf 'setoption name Debug value true\nsetoption name Knobs value %s\nbench\nquit\n' "$k" | "$1" > "$T/cb.out" 2>&1
	echo "bench [$(grep -oE 'solved [0-9]+/300 nodes [0-9]+' "$T/cb.out" | head -1)]"
	grep -E '^TTSCNT' "$T/cb.out" | tail -1; grep -E '^PVCNT' "$T/cb.out" | tail -1
}
# The engine plays itself at a fixed depth from each opening in $T/rp_fens.txt, one process, ucinewgame between games only.
replay() {  # binary, knobs, depth, plies
	local bin="$1" k="FIX_COUNT_LOG=1" line bm moves fen games=0 plies=0
	[ -n "$2" ] && k="$2,FIX_COUNT_LOG=1"
	coproc ENG { "$bin" 2> "$T/rp.err"; }
	local IN=${ENG[1]} OUT=${ENG[0]}
	printf 'uci\nsetoption name OwnBook value false\nsetoption name Debug value true\nsetoption name Knobs value %s\nisready\n' "$k" >&$IN
	while read -r -t 60 line <&$OUT; do [[ $line == readyok* ]] && break; done
	while read -r fen; do
		printf 'ucinewgame\nisready\n' >&$IN
		while read -r -t 60 line <&$OUT; do [[ $line == readyok* ]] && break; done
		moves=""; games=$((games + 1))
		for ((p = 0; p < $4; p++)); do
			printf 'position fen %s%s\ngo depth %s\n' "$fen" "${moves:+ moves$moves}" "$3" >&$IN
			bm=""
			while read -r -t 300 line <&$OUT; do [[ $line == bestmove* ]] && { bm=${line#bestmove }; bm=${bm%% *}; break; }; done
			{ [ -z "$bm" ] || [ "$bm" = "(none)" ] || [ "$bm" = "0000" ]; } && break
			moves="$moves $bm"; plies=$((plies + 1))
		done
	done < "$T/rp_fens.txt"
	printf 'quit\n' >&$IN; wait "$ENG_PID" 2>/dev/null
	echo "replay games $games plies $plies"
	grep -E '^TTSCNT' "$T/rp.err" | tail -1; grep -E '^PVCNT' "$T/rp.err" | tail -1
}

echo "[s8] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for gaming.pause (or #295 DONE) with no timed game running"
until { [ -e "$GPAUSE" ] || q295_done; } && ! timed_running; do
	[ -e "$STOP" ] && { echo "[s8] $(date) stop file — BUILD S8 NOT RUN"; exit 0; }
	sleep 30
done
HAD_HOLD=0; [ -e "$HOLD" ] && HAD_HOLD=1
touch "$HOLD"; sleep 20
release() { [ "$HAD_HOLD" = 1 ] || rm -f "$HOLD"; }
timed_running && { echo "[s8] ☠️ a timed game is still running — BUILD S8 NOT RUN"; release; exit 1; }
T0=$(date +%s)
echo "[s8] $(date '+%H:%M') building (q295.pause set: #295 stays held until the counts are done)"

# ── builds ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_s8gen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_s8gen" name=a option.OwnBook=false st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_s8gen" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 781 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_s8pgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 \
		|| { echo "[s8] ☠️ PGO use build failed — BUILD S8 FAILED"; grep -iE 'error' "$W/use.out" | head -12 | show; release; exit 1; }
else
	echo "[s8] ☠️ PGO gen build failed — BUILD S8 FAILED"; grep -iE 'error' "$W/gen.out" | head -12 | show; release; exit 1
fi
OUT=chess_engine_uci_cnt8 EXTRA_FLAGS=-DFIXCNT_BUILD nice -n 10 bash selfplay/build_uci.sh > "$W/cnt.out" 2>&1 \
	|| { echo "[s8] ☠️ counter build failed"; grep -iE 'error' "$W/cnt.out" | head -12 | show; CNT=""; }
echo "[s8] $(date '+%H:%M') builds done ($(( ($(date +%s) - T0) / 60 )) min) — the sources are free to edit"

# ── gates ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
a=$(fp "$NEW" ""); b=$(fp "$G77" ""); s7=$(fp "$S7" "")
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
ga=$(gfp "$NEW" ""); gb=$(gfp "$G77" "")
h31=$(sn "$(fp "$NEW" "HYG_FIX=31")"); q3=$(sn "$(fp "$NEW" "QPREC_FIX=3")"); d3=$(sn "$(fp "$NEW" "DECAY_FIX=3")")
ps3=$(sn "$(fp "$NEW" "PS_SCOUT_FIX=1,PS_TT_PROBE_FIX=1,PS_TT_FLAG_FIX=1")"); cx3=$(sn "$(fp "$NEW" "CHECK_EXT_FORM=3")")
c0=""; [ -n "$CNT" ] && c0=$(sn "$(fp "$CNT" "")")
echo "[s8] default s8 [$a] · g77pgo [$b] · s7pgo [$s7] (== 254 / 35922538; time = the speed read)"
echo "[s8] v1 [$v1] · game12 d10 s8 [$ga] == g77 [$gb] · cnt8 default [$c0]"
echo "[s8] s7 knobs: HYG_FIX=31 [$h31] (257 / 35665589) · QPREC_FIX=3 [$q3] (254 / 36028614) · DECAY_FIX=3 [$d3] (254 / 35954994) · trio [$ps3] (253 / 35467310) · CHECK_EXT_FORM=3 [$cx3] (255 / 35250045)"
OK=1
[ "$(sn "$a")" = "solved 254/300 nodes 35922538" ] && [ "$(sn "$b")" = "$(sn "$a")" ] && echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' \
	&& [ -n "$ga" ] && [ "$ga" = "$gb" ] && [ "$h31" = "solved 257/300 nodes 35665589" ] && [ "$q3" = "solved 254/300 nodes 36028614" ] \
	&& [ "$d3" = "solved 254/300 nodes 35954994" ] && [ "$ps3" = "solved 253/300 nodes 35467310" ] && [ "$cx3" = "solved 255/300 nodes 35250045" ] || OK=0
CNT_OK=1; [ -n "$CNT" ] && [ "$c0" = "solved 254/300 nodes 35922538" ] || CNT_OK=0
D=$(sn "$a")
echo "[s8] liveness (each ≠ default $D unless marked 'by design'):"
for k in TT_REPL_FIX=1 TT_REPL_FIX=2 TT_REPL_FIX=3 TT_REPL_FIX=4 TT_REPL_FIX=7 PV_FIX=1 PV_FIX=2 PV_FIX=3; do
	r=$(sn "$(fp "$NEW" "$k")"); g=$(gfp "$NEW" "$k")
	case $k in TT_REPL_FIX=4) tag="by design may equal" ;; PV_FIX=2) tag="may equal: reaches pv_table[0] only through copied rows" ;; *) tag="must differ" ;; esac
	if [ "$r" = "$D" ]; then st="SAME"; [ "$tag" = "must differ" ] && OK=0; else st="live"; fi
	echo "[s8]   $k: WAC [$r] · game12 [$g] — $st ($tag)"
done
if [ "$OK" = 1 ]; then echo "[s8] ✅ every s8pgo gate passed — s8pgo usable"; else echo "[s8] ☠️ an s8pgo gate failed — s8pgo NOT usable"; fi

# ── counts (cnt8) ────────────────────────────────────────────────────────────────────────────────────────────────────────
if [ "$CNT_OK" = 1 ]; then
	head -n 8 "$O/openings_uho.epd" | awk '{ print $1 " " $2 " " $3 " " $4 " 0 1" }' > "$T/rp_fens.txt"
	for k in "" "PV_FIX=1" "PV_FIX=3"; do echo "[s8] counts bench [${k:-default}]:"; cb "$CNT" "$k" | show; done
	for k in "" "TT_REPL_FIX=7" "PV_FIX=1"; do echo "[s8] counts replay d9 x60 plies [${k:-default}]:"; replay "$CNT" "$k" 9 60 | show; done
else
	echo "[s8] ☠️ cnt8 missing or not count-only (default [$c0]) — no counts"
fi
release
echo "[s8] $(date) q295.pause $([ "$HAD_HOLD" = 1 ] && echo 'left (it was there before)' || echo removed) · BUILD S8 DONE ($(( ($(date +%s) - T0) / 60 )) min)"
