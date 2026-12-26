#!/bin/bash
# 2026-12-26, queue #365d: THE ROOT WITHOUT THE PRE-SEARCH AT A LONGER TIME CONTROL. Waits for #365c to end and a quiet box.
# #365's leg N plays nd against gen 7.15 at 10+0.1: the pre-search and the root razor off, the root table on, the null move and reverse
# futility also at ply 1, and the moves after a new best root move 2 plies shallower. Design: ROOT-REPLACEMENT-DESIGN-2026-12-23.md.
# A root's worth can change with depth (its shallower tail stops at depth 14), so a form that gained plays 1,000 games at 40+0.4 before it
# is proposed, as gens 7.14 and 7.15 did (#359 leg C, #362).
#  1  Plays only when leg N is a gain (z > 1.96) and passed its judges (pooled z > -1 and SF18 z > -1). Otherwise nothing plays.
#  2  Gates, fixed depth: production, #365's base and nd.
#  3  Leg L: nd vs gen 7.15 on #365's binary, 40+0.4 UHO, 1,000 games, seeds 365701+. Read once, at the end.
# REGISTERED (written with 1,800 of leg N's 4,000 games seen, +16 +-12): centre +8, band -9 ... +25 (1,000 games give about +-15).
# RULES: this leg confirms, it does not decide alone. An upper bound < 0 stops the proposal; a point estimate below -5 is reported as a
#   doubt with the proposal; anything else leaves #365's result standing. Shipping needs the owner's yes. Nothing installs here.
# HOLDS: gaming.pause or q365d.pause before each stage and games chunk (a guard interrupts running games within ~15 s; finished games are
#   kept). Stop: touch /mnt/e/chess_data/q365d.stop. Never edit this file or its binary while it waits or runs. Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
PROD="$ND/build_uci/chess_engine_uci_g715"
NEW=/mnt/e/chess_data/q364/src/build_uci/chess_engine_uci_prune   # the binary that plays #365
L365=/mnt/e/chess_data/q365.log
W=/mnt/e/chess_data/q365d
GW=/mnt/e/chess_data/r365d
STOP=/mnt/e/chess_data/q365d.stop
PAUSE=/mnt/e/chess_data/q365d.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G715FP="solved 253/300 nodes 18832674"
ARMFP="solved 258/300 nodes 15209171"
ARM=nd
# the knob strings of #365, unchanged
BKN="SEE_PRUNE_CAPTURE_SLOPE=700,SEE_PRUNE_CAPTURE_GUARD=1,CAPT_LOSING_LMR=2,CAPT_LMR_HIST_BAR=16384"
RO="ENABLE_ROOT_PRESEARCH=0,ENABLE_ROOT_RAZOR=0,ENABLE_PRESEARCH_OFF_SORT=1,ENABLE_ROOT_TABLE=1,ROOT_TABLE_REPLY_SCORES=1"
KN="$BKN,PLY1_V2=1,PLY1_NODE_PRUNE=3,$RO,PRESEARCH_OFF_SORT_MODE=2,ENABLE_ROOT_ALPHA_DECAY=1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q365d] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q365d]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 365D DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 365D ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[1-5]\.sh|[_]queue_36[45][bc]\.sh" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/L_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"

say "queued; waiting for #365c to end and the box to be quiet"
until tail -2 /mnt/e/chess_data/q365c.log | grep -qE "QUEUE 365C (DONE|ABORTED)" && ! tail -1 /mnt/e/chess_data/q365c.log | grep -q "relaunch to resume"; do stopped "the start"; sleep 60; done
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 30; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
say "start"

# ── 1 did it earn the leg ────────────────────────────────────────────────────────────────────────────────────────────────
# "[q365]     POOLED nd    - ctl   (6 seeds, ...  z -1.55" → -1.55; empty when the judges never played
jz() { grep -E "$1 +$ARM +- ctl" "$L365" | tail -1 | grep -oE 'z [+-][0-9.]+' | tail -1 | cut -c3-; }
ZN=$(grep -E "\] [0-9-]+ [0-9:]+ N: .*\(95% " "$L365" | tail -1 | grep -oE 'z -?[0-9.]+' | tail -1 | cut -c3-)
p=$(jz POOLED); s=$(jz SF18)
say "$ARM in #365: self-play z [$ZN] · judges pooled z [$p] · SF18 z [$s] · SF1.1 z [$(jz 'SF1\.1')]"
awk -v z="$ZN" -v p="$p" -v s="$s" 'BEGIN { exit !(z != "" && p != "" && s != "" && z + 0 > 1.96 && p + 0 > -1 && s + 0 > -1) }' || { say "not a confirmed gain: nothing plays — QUEUE 365D DONE"; exit 0; }

# ── 2 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the gates"; stopped "the gates"
fpx() { printf 'setoption name Knobs value %s\nbench\nquit\n' "$3" | nice -n 10 "$2" 2>/dev/null | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' | head -1 > "$W/g_$1"; }
fpx prod "$PROD" "" & p1=$!; fpx base "$NEW" "$BKN" & p2=$!; fpx arm "$NEW" "$KN" & p3=$!; wait $p1 $p2 $p3
say "gates: gen 7.15 [$(cat "$W/g_prod")] · #365's base [$(cat "$W/g_base")] · $ARM [$(cat "$W/g_arm")]"
[ "$(cat "$W/g_prod")" = "$G715FP" ] && [ "$(cat "$W/g_base")" = "$G715FP" ] || abort "the base is not gen 7.15"
[ "$(cat "$W/g_arm")" = "$ARMFP" ] || abort "$ARM is not the form #365 played"

# ── 3 leg L ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
WANT=1000; seq=0
say "leg L: $ARM vs gen 7.15 at 40+0.4, to $WANT games ($(leg_count) already finished)"
while [ "$(leg_count)" -lt $WANT ]; do
	quiet_wait "an L chunk"; stopped "an L chunk"
	n=$(leg_count); left=$(( (WANT - n + 1) / 2 )); pairs=$(( left < 50 ? left : 50 ))
	seed=$(( 365701 + seq )); f=$GW/L_s$seed; seq=$((seq + 1))
	[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
	[ $seq -gt 200 ] && abort "200 chunks without reaching $WANT games"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=$ARM option.OwnBook=false "option.Knobs=$KN" tc=40+0.4 timemargin=250 \
		-engine "cmd=$NEW" name=base option.OwnBook=false "option.Knobs=$BKN" tc=40+0.4 timemargin=250 \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null
	say "L s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn) · $(( $(date +%s) - t ))s"
done
timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/L_s*.pgn --p1 $ARM 2>&1 | sed -n '/vs the field/,$p' > "$W/L.txt"
echo "[q365d] leg L pooled ($(leg_count) finished; registered centre +8, band −9 … +25):"; show < "$W/L.txt"
say "TIME: total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 365D DONE"
