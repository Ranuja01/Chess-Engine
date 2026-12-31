#!/bin/bash
# 2026-12-30, queue #367b: BLOCK 3's TUNED VALUES AGAINST THEIR START (SEARCH-TUNING-PLAN-2026-12-01 section 5h). Waits for #367 to end.
#  1  The vector: the KNOBS line spsa_agree.py printed at the end of #367 (its rule was fixed on 12-03). Empty = no lever agreed, no games.
#  2  A dry run of the rating queue (#366 with WANT=0): the binary's bench, every anchor answering, two quick games against each.
#  3  Gates: the tune's engine benches as gen 7.15 with the start values, and differently with the vector (else the knobs are not live).
#  4  Leg T: the vector vs the start values, same binary, 10+0.1, UHO, 4,000 games, seeds 367801+. Read once, at the end.
# REGISTERED (before any game; after 644 of run 2's 800 points, where the rule kept RFP_IMPROVING_PCT = 94 alone):
#   that lever alone: centre +1, band -8 ... +10. With one or two more levers: centre +3, band -7 ... +13. (Section 5h, 12-25: +6, -3 ... +18.)
# RULE: a gain needs the 95% lower bound > 0, then the outside judges (a later queue) and the owner's yes. Otherwise today's values stay and
#   the vector is written down for the final tuning pass. Nothing installs here.
# UNTIL "YYYY-MM-DD HH:MM" (optional): no chunk starts later than 35 minutes before it. Finished games are kept; relaunch to go on.
# HOLDS: gaming.pause or q367b.pause (a guard interrupts running games within ~15 s). Stop: touch /mnt/e/chess_data/q367b.stop.
# Never edit this file while it waits or runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
ENG=/mnt/e/chess_data/b3/engine   # the copy both tuning runs played
W=/mnt/e/chess_data/q367b
GW=/mnt/e/chess_data/r367b
LOG=/mnt/e/chess_data/q367.log
STOP=/mnt/e/chess_data/q367b.stop
PAUSE=/mnt/e/chess_data/q367b.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
BASEFP="solved 253/300 nodes 18832674"
BKN="RFP_MARGIN=570,RFP_IMPROVING_PCT=100,LMP_BASE=2,CORR2_CUT_PCT=40,STATSCORE_OFFSET=2952,STATSCORE_DIVISOR=4779,SINGULAR_MARGIN=12,SEE_PRUNE_CAPTURE_SLOPE=700"
WANT=4000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q367b] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q367b]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 367B DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 367B ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[0-5]|[_]queue_367\.sh" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/T_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
fp() { printf 'setoption name Knobs value %s\nbench\nquit\n' "$1" | "$ENG" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1; }
report() { timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/T_s*.pgn --p1 tuned 2>&1 | sed -n '/vs the field/,$p'; }
END=0; [ -n "$UNTIL" ] && { END=$(date -d "$UNTIL" +%s) || abort "UNTIL [$UNTIL] is not a time"; }

say "queued; waiting for #367 to end and the box to be quiet${UNTIL:+; until $UNTIL}"
until tail -3 "$LOG" | grep -qE "QUEUE 367 (DONE|ABORTED|STOPPED)$"; do stopped "the start"; sleep 30; done
tail -3 "$LOG" | grep -q "QUEUE 367 DONE$" || abort "#367 did not finish both runs"
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 10; done

# ── 1 the vector ─────────────────────────────────────────────────────────────────────────────────────────────────────────
VEC=$(grep -oE 'KNOBS=[A-Z0-9_=,]*' "$LOG" | tail -1 | sed 's/^KNOBS=//')
say "the two runs agree on [${VEC:-nothing}]"

# ── 2 the rating queue's dry run ─────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the dry run"
FP=$(echo "$BASEFP" | sed -E 's/solved ([0-9]+)\/300 nodes ([0-9]+)/\1 \2/')
FP="$FP" ANCHORS="1.1 1.5.1 1.4" WANT=0 bash selfplay/_queue_366_rating.sh > "$W/dry366.log" 2>&1
grep -E 'id name|AlphaUX|preflight|ABORTED|QUEUE 366' "$W/dry366.log" | show
grep -q 'QUEUE 366 DONE' "$W/dry366.log" && [ "$(grep -c 'preflight SF' "$W/dry366.log")" = 3 ] && say "the rating queue is ready" || say "☠️ the rating queue's dry run FAILED: see $W/dry366.log"
[ -n "$VEC" ] || { say "no lever agreed: today's values stay, no games — QUEUE 367B DONE"; exit 0; }

# ── 3 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the gates"; stopped "the gates"
KN=$BKN
for kv in ${VEC//,/ }; do
	[[ ",$BKN," == *",${kv%%=*}="* ]] || abort "$kv is not one of the tuned levers"
	KN=$(echo "$KN" | sed -E "s/(^|,)${kv%%=*}=[0-9]+/\1$kv/")
done
a=$(fp "$BKN"); b=$(fp "$KN")
say "gates: start values [$a] · tuned [$b] · tuned knobs $KN"
[ "$a" = "$BASEFP" ] || abort "the start values are not gen 7.15"
[ -n "$b" ] && [ "$b" != "$a" ] || abort "the vector does not change the search"

# ── 4 leg T ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
T0=$(date +%s); seq=0
say "leg T: tuned vs the start values at 10+0.1, to $WANT games ($(leg_count) already finished)"
while [ "$(leg_count)" -lt $WANT ]; do
	quiet_wait "a chunk"; stopped "a chunk"
	[ $END -gt 0 ] && [ $(( $(date +%s) + 2100 )) -gt $END ] && { say "out of time at $(leg_count) games"; break; }
	n=$(leg_count); left=$(( (WANT - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
	seed=$(( 367801 + seq )); f=$GW/T_s$seed; seq=$((seq + 1))
	[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
	[ $seq -gt 90 ] && abort "90 chunks without reaching $WANT games"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$ENG" name=tuned option.OwnBook=false "option.Knobs=$KN" tc=10+0.1 timemargin=250 \
		-engine "cmd=$ENG" name=start option.OwnBook=false "option.Knobs=$BKN" tc=10+0.1 timemargin=250 \
		-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 \
		-draw movenumber=40 movecount=8 score=10 -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null
	say "T s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn) · $(( $(date +%s) - t ))s"
	[ "$(grep -c 'have option' $f.log)" = 0 ] || abort "fastchess did not pass an option on"
done
report > "$W/T.txt"
say "leg T pooled ($(leg_count) finished, tuned = $VEC):"; show < "$W/T.txt"
say "$(date) $(awk -v s=$(( $(date +%s) - T0 )) 'BEGIN { printf "%.2f h", s / 3600 }') QUEUE 367B DONE"
