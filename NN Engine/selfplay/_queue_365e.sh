#!/bin/bash
# 2026-12-27, queue #365e: DOES THE NEW ROOT'S GAIN NEED THE CLOCK? Waits for #365d to end and a quiet box.
# #365's leg N: nd (the root without the pre-search) +17.2 Elo (95% +9.1 ... +25.3) against gen 7.15 at 10+0.1. Its judges, which are limited by
# nodes and not by time: SF18 -2.33 pp (z -1.26, a miss), SF1.1 +0.47 pp. Two readings fit that:
#   a  the gain is there at equal nodes too, and SF18 is noise or an effect of the opponent;
#   b  a good part of it comes through the time manager. Its node share and iteration cap read the root's node counts, which change when the
#      pre-search goes, and a node-limited game never uses either. Then our judges cannot see that part.
# This leg plays the same two sides against each other at the judges' own limit, 250,000 nodes a move.
#  1  Gates, fixed depth: #365's base and nd.
#  2  Leg K: nd vs gen 7.15 on #365's binary, nodes=250000 both, UHO, 4,000 games, seeds 365801+. Read once, at the end.
# REGISTERED (before any game): centre +10, band -3 ... +21 (nd needs 12% fewer nodes to depth 10 on game positions).
# READING: a diagnostic, it ships nothing and closes nothing.
#   lower bound > 0        -> reading a: the gain does not depend on the clock. The root goes on to its tune with the judges unchanged.
#   point estimate < +5    -> reading b is the likelier one. The next root candidate is judged on the clock as well, and today's root gets
#                             a time-manager arm of its own, since part of the gain may be had without replacing the root.
#   in between             -> not separated. The two matches' difference resolves only to about +-12.
# HOLDS: gaming.pause or q365e.pause before each stage and games chunk (a guard interrupts running games within ~15 s; finished games are
#   kept). Stop: touch /mnt/e/chess_data/q365e.stop. Never edit this file or its binary while it waits or runs. Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
NEW=/mnt/e/chess_data/q364/src/build_uci/chess_engine_uci_prune   # the binary that played #365
W=/mnt/e/chess_data/q365e
GW=/mnt/e/chess_data/r365e
STOP=/mnt/e/chess_data/q365e.stop
PAUSE=/mnt/e/chess_data/q365e.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G715FP="solved 253/300 nodes 18832674"
ARMFP="solved 258/300 nodes 15209171"
ARM=nd
NODES=250000
# the knob strings of #365, unchanged
BKN="SEE_PRUNE_CAPTURE_SLOPE=700,SEE_PRUNE_CAPTURE_GUARD=1,CAPT_LOSING_LMR=2,CAPT_LMR_HIST_BAR=16384"
RO="ENABLE_ROOT_PRESEARCH=0,ENABLE_ROOT_RAZOR=0,ENABLE_PRESEARCH_OFF_SORT=1,ENABLE_ROOT_TABLE=1,ROOT_TABLE_REPLY_SCORES=1"
KN="$BKN,PLY1_V2=1,PLY1_NODE_PRUNE=3,$RO,PRESEARCH_OFF_SORT_MODE=2,ENABLE_ROOT_ALPHA_DECAY=1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q365e] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q365e]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 365E DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 365E ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[1-5]\.sh|[_]queue_36[45][bcd]\.sh" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/K_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"

say "queued; waiting for #365d to end and the box to be quiet"
until tail -2 /mnt/e/chess_data/q365d.log | grep -qE "QUEUE 365D (DONE|ABORTED)" && ! tail -1 /mnt/e/chess_data/q365d.log | grep -q "relaunch to resume"; do stopped "the start"; sleep 60; done
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 30; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
say "start"

# ── 1 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the gates"; stopped "the gates"
fpx() { printf 'setoption name Knobs value %s\nbench\nquit\n' "$2" | nice -n 10 "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' | head -1 > "$W/g_$1"; }
fpx base "$BKN" & p1=$!; fpx arm "$KN" & p2=$!; wait $p1 $p2
say "gates: #365's base [$(cat "$W/g_base")] · $ARM [$(cat "$W/g_arm")]"
[ "$(cat "$W/g_base")" = "$G715FP" ] || abort "the base is not gen 7.15"
[ "$(cat "$W/g_arm")" = "$ARMFP" ] || abort "$ARM is not the form #365 played"

# ── 2 leg K ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
WANT=4000; seq=0
say "leg K: $ARM vs gen 7.15 at $NODES nodes a move, to $WANT games ($(leg_count) already finished)"
while [ "$(leg_count)" -lt $WANT ]; do
	quiet_wait "a K chunk"; stopped "a K chunk"
	n=$(leg_count); left=$(( (WANT - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
	seed=$(( 365801 + seq )); f=$GW/K_s$seed; seq=$((seq + 1))
	[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
	[ $seq -gt 90 ] && abort "90 chunks without reaching $WANT games"   # 365901+ are #365c's seeds
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=$ARM option.OwnBook=false "option.Knobs=$KN" nodes=$NODES \
		-engine "cmd=$NEW" name=base option.OwnBook=false "option.Knobs=$BKN" nodes=$NODES \
		-each tc=inf $COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null
	say "K s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · unfinished $(grep -c '^\[Result "\*"' $f.pgn) · $(( $(date +%s) - t ))s"
done
timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/K_s*.pgn --p1 $ARM 2>&1 | sed -n '/vs the field/,$p' > "$W/K.txt"
echo "[q365e] leg K pooled ($(leg_count) finished; registered centre +10, band −3 … +21; at 10+0.1 it was +17.2, +9.1 … +25.3):"; show < "$W/K.txt"
say "TIME: total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 365E DONE"
