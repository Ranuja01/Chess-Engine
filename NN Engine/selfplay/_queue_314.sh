#!/bin/bash
# 2026-12-01 ~17:40, queue #314: Q1 — does gen 7.9's change (S5 Stack D form B: LMR_RED_CAP 2, VERIFY_MARGIN 0) hold at
# 40+0.4? OWNER 12-01: run it after the evening's gaming (away Wed morning). Form B shipped on 10+0.1 +35.9 (95% +24.3 … +47.6)
# vs gen 7.8; S2d (#312) faded at 40+0.4, so this checks that the last Elo ship scales. INFORMATION: nothing ships or reverts.
# Both arms on production (gen 7.10, g710pgo): the arm sends no knobs; the control sends LMR_RED_CAP=0,VERIFY_MARGIN=16000
# (form B off = gen 7.8's search on today's engine). Same binary ⇒ no build or layout difference between arms.
#  1 wait for #313 to end; nothing else running; production == g710pgo; default bench 254 / 29,326,268; the control's differs.
#  2 Self-play gen 7.10 vs form-B-off, 40+0.4 UHO, 100-pair chunks, seeds 31451+ (fresh), to 1,000 games.
# REGISTERED: 40+0.4 +5 … +50, centre +25 (a ~30% fade from +35.9 is typical of reduction changes moving to a longer TC);
#   a read whose upper bound is below +10 would say form B mostly does not scale (then: a note for Stage 3's lever list).
# HOLDS: gaming.pause or q314.pause; the evening block 20:50-00:15 (q314.go lifts it). CUTOFF Wed 20:50.
# Stop: touch /mnt/e/chess_data/q314.stop (between chunks). Never edit this file or the binaries while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
GW=/mnt/e/chess_data/r314
W=/mnt/e/chess_data/q314
PROD="$ND/build_uci/chess_engine_uci"
G710="$ND/build_uci/chess_engine_uci_g710pgo"
BLOG=/mnt/e/chess_data/q313.log
STOP=/mnt/e/chess_data/q314.stop
PAUSE=/mnt/e/chess_data/q314.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q314.go
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 254/300 nodes 29326268"
KC="LMR_RED_CAP=0,VERIFY_MARGIN=16000"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP" "$GO"; mkdir -p "$W" "$GW"
show() { sed "s/^/[q314]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q314] $(date) stop file before $1 — QUEUE 314 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[_]queue_31[23]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
sp_count() { local n=0 f; for f in "$GW"/fb_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }

# ── 1 wait for #313, then the checks ─────────────────────────────────────────────────────────────────────────────────────
echo "[q314] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #313 (S2d's outside judges) to end"
END=$(date -d 'tomorrow 12:00' +%s)
until grep -qE 'QUEUE 313 (DONE|ABORTED)' "$BLOG" 2>/dev/null; do
	stopped "the start"
	[ "$(date +%s)" -gt "$END" ] && { echo "[q314] ☠️ #313 has not ended by Wed 12:00 — QUEUE 314 ABORTED"; exit 1; }
	sleep 60
done
for i in $(seq 1 30); do pgrep -f "[_]queue_313" >/dev/null || break; sleep 20; done
echo "[q314] $(date '+%H:%M') #313 ended"
cmp -s "$PROD" "$G710" || { echo "[q314] ☠️ production is not g710pgo — QUEUE 314 ABORTED"; exit 1; }
busy && { echo "[q314] ☠️ another job is running — QUEUE 314 ABORTED"; exit 1; }
a=$(fp "$PROD" ""); c=$(fp "$PROD" "$KC")
echo "[q314] gen 7.10 default [$a] ($DEF) · form B off ($KC) [$c] (must differ)"
[ "$a" = "$DEF" ] && [ -n "$c" ] && [ "$c" != "$a" ] || { echo "[q314] ☠️ a gate failed — QUEUE 314 ABORTED"; exit 1; }
rm -f /tmp/q314_pre.engine.log
timeout 180 "$FC" -engine "cmd=$PROD" name=g710 option.OwnBook=false st=0.05 restart=on \
	-engine "cmd=$PROD" name=fboff option.OwnBook=false "option.Knobs=$KC" st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q314_pre.engine.log level=info engine=true > /tmp/q314_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q314_pre.log)
echo "[q314] preflight: $(grep -E '^Games:' /tmp/q314_pre.log | tail -1) · warnings $WN · echoes the knobs $(grep -cF "$KC" /tmp/q314_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q314_pre.log || { echo "[q314] ☠️ preflight failed — QUEUE 314 ABORTED"; exit 1; }

# ── 2 self-play ──────────────────────────────────────────────────────────────────────────────────────────────────────────
NOW=$(date +%s); GS=$(date -d 'today 20:50' +%s)
[ "$NOW" -lt "$(date -d 'today 00:15' +%s)" ] && GS=$(date -d 'yesterday 20:50' +%s)
GE=$(( GS + 12300 )); CUT=$(( GS + 86400 )); T0=$(date +%s); START=$(date '+%Y-%m-%d %H:%M:%S'); T_SP=0
timed_ok() { local t; t=$(date +%s); [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ] && [ "$t" -lt "$CUT" ] && ! { [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q314] $(date '+%H:%M') guard: games interrupted" ) & GUARD=$!; }
echo "[q314] $(date '+%H:%M') self-play gen 7.10 vs form B off, 40+0.4 (no timed work $(date -d @$GS '+%a %H:%M') to $(date -d @$GE '+%a %H:%M') unless q314.go; gaming.pause / q314.pause hold; cutoff $(date -d @$CUT '+%a %H:%M'))"
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
SEQ=0
while [ "$(sp_count)" -lt 1000 ] && [ "$(date +%s)" -lt "$CUT" ]; do
	until timed_ok || [ "$(date +%s)" -ge "$CUT" ]; do stopped "a chunk"; sleep 30; done
	timed_ok || break
	stopped "a chunk"
	n=$(sp_count); left=$(( (1000 - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
	SEQ=$((SEQ + 1)); seed=$((31450 + SEQ)); f=$GW/fb_s$seed
	echo "[q314] $(date '+%H:%M') $n finished, chunk seed $seed, $pairs pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$PROD" name=g710 option.OwnBook=false tc=40+0.4 timemargin=250 \
		-engine "cmd=$PROD" name=fboff option.OwnBook=false "option.Knobs=$KC" tc=40+0.4 timemargin=250 \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
	echo "[q314] $(date '+%H:%M') s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
done

# ── read ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
n=$(sp_count)
echo "[q314] pooled gen 7.10 vs form B off at 40+0.4 ($n finished; registered +5 … +50, centre +25; 10+0.1 at ship +35.9):"
timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/fb_s*.pgn --p1 g710 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled.txt"
show < "$W/pooled.txt"
LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/pooled.txt" | head -1 | sed 's/(95% //')
HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/pooled.txt" | head -1 | sed 's/… //; s/)//')
if [ "$n" -lt 1000 ]; then V="INCOMPLETE ($n of 1000 by the cutoff)"
elif awk -v l="$LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }'; then V="HOLDS (lower > 0)"
elif awk -v h="$HI" 'BEGIN { exit !(h != "" && h + 0 < 0) }'; then V="REVERSES (upper < 0)"
else V="UNRESOLVED (within ±2σ)"; fi
echo "[q314] form B at 40+0.4: $V (95% $LO … $HI)"
echo "[q314] TIME: self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
echo "[q314] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q314] $(date) QUEUE 314 DONE"
