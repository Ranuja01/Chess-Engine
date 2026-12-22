#!/bin/bash
# 2026-12-22, queue #362: LOSING CAPTURES AT A LONGER TIME CONTROL. Waits for #361 (both legs and their judges) to end and a quiet box.
# #361 tests two forms on gen 7.14 at 10+0.1: pkg (the skip limit that grows with depth, sparing checks, plus the 2-ply reduction)
# and red (the reduction alone). Leg A, pkg: +14.7 (95% +7.1 ... +22.3) over 4,000 games. A reduction can change its worth with depth,
# so the form that would be proposed plays 1,000 games at 40+0.4 against gen 7.14, as gen 7.14's own package did (#359 leg C).
#  1  Picks the form: it must have gained in #361's self-play and passed its judges (pooled z > -1 and SF18 z > -1). If both forms
#     did, the one with the higher self-play score plays. If neither did, nothing plays.
#  2  Gates, fixed depth: production, #361's binary with its switches off, and the form.
#  3  Leg L: the form vs gen 7.14 on #361's binary, 40+0.4 UHO, 1,000 games, seeds 362001+. Read once, at the end.
# REGISTERED (before any run): centre +10, band -7 ... +27 (1,000 games give about +-15).
# RULES: this leg confirms, it does not decide alone. An upper bound < 0 stops the proposal; a point estimate below -5 is reported as a
#   doubt with the proposal; anything else leaves #361's result standing. Shipping needs the owner's yes. Nothing installs here.
# HOLDS: gaming.pause or q362.pause before each stage and games chunk (a guard interrupts running games within ~15 s; finished games are
#   kept). Stop: touch /mnt/e/chess_data/q362.stop. Never edit this file or its binaries while it waits or runs. Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
PROD="$ND/build_uci/chess_engine_uci_g714"
NEW=/mnt/e/chess_data/q361/src/build_uci/chess_engine_uci_capt
L361=/mnt/e/chess_data/q361.log
W=/mnt/e/chess_data/q362
GW=/mnt/e/chess_data/r362
STOP=/mnt/e/chess_data/q362.stop
PAUSE=/mnt/e/chess_data/q362.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G714FP="solved 250/300 nodes 20978963"
PKGFP="solved 253/300 nodes 18832674"
REDFP="solved 257/300 nodes 18792845"
RED="CAPT_LOSING_LMR=2,CAPT_LMR_HIST_BAR=16384"
PKG="SEE_PRUNE_CAPTURE_SLOPE=700,SEE_PRUNE_CAPTURE_GUARD=1,$RED"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q362] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q362]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 362 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 362 ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_361|[h]ist_check/warm.sh" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"

say "queued; waiting for #361 to end and the box to be quiet"
until grep -qE "QUEUE 361 (DONE|ABORTED)" "$L361"; do stopped "the start"; sleep 60; done
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 30; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
say "start"

# ── 1 which form ─────────────────────────────────────────────────────────────────────────────────────────────────────────
# "[q361]     POOLED pkg   - ctl   (6 seeds, ...  z -1.55" → -1.55; empty when the arm's judges never played
jz() { grep -E "$2 +$1 +- ctl" "$L361" | tail -1 | grep -oE 'z [+-][0-9.]+' | tail -1 | cut -c3-; }
elo() { grep -oE 'Elo [+-]?[0-9.]+' "/mnt/e/chess_data/q361/$1.txt" 2>/dev/null | head -1 | cut -d' ' -f2; }
passed() { local p s; p=$(jz $1 POOLED); s=$(jz $1 SF18); awk -v p="$p" -v s="$s" 'BEGIN { exit !(p != "" && s != "" && p + 0 > -1 && s + 0 > -1) }'; }
for a in pkg:A red:B; do n=${a%:*}; say "$n: self-play Elo [$(elo ${a#*:})] · judges pooled z [$(jz $n POOLED)] · SF18 z [$(jz $n SF18)] · SF1.1 z [$(jz $n 'SF1\.1')] → $(passed $n && echo passed || echo 'did not pass')"; done
ARM=""
passed pkg && ARM=pkg
passed red && { [ -z "$ARM" ] || awk -v r="$(elo B)" -v p="$(elo A)" 'BEGIN { exit !(r + 0 > p + 0) }'; } && ARM=red
[ -n "$ARM" ] || { say "neither form passed #361: nothing to confirm — QUEUE 362 DONE"; exit 0; }
[ $ARM = pkg ] && { KN=$PKG; FP=$PKGFP; } || { KN=$RED; FP=$REDFP; }
say "the form that plays: $ARM [$KN]"

# ── 2 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the gates"; stopped "the gates"
fpx() { printf 'setoption name Knobs value %s\nbench\nquit\n' "$3" | nice -n 10 "$2" 2>/dev/null | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' | head -1 > "$W/g_$1"; }
fpx prod "$PROD" "" & p1=$!; fpx off "$NEW" "" & p2=$!; fpx arm "$NEW" "$KN" & p3=$!; wait $p1 $p2 $p3
say "gates: gen 7.14 [$(cat "$W/g_prod")] · #361's binary, switches off [$(cat "$W/g_off")] · $ARM [$(cat "$W/g_arm")]"
[ "$(cat "$W/g_prod")" = "$G714FP" ] && [ "$(cat "$W/g_off")" = "$G714FP" ] || abort "the base is not gen 7.14"
[ "$(cat "$W/g_arm")" = "$FP" ] || abort "$ARM is not the form #361 played"

# ── 3 leg L ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
WANT=1000; seq=0
say "leg L: $ARM vs g714 at 40+0.4, to $WANT games ($(leg_count L_$ARM) already finished)"
while [ "$(leg_count L_$ARM)" -lt $WANT ]; do
	quiet_wait "an L chunk"; stopped "an L chunk"
	n=$(leg_count L_$ARM); left=$(( (WANT - n + 1) / 2 )); pairs=$(( left < 50 ? left : 50 ))
	seed=$(( 362001 + seq )); f=$GW/L_${ARM}_s$seed; seq=$((seq + 1))
	[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
	[ $seq -gt 200 ] && abort "200 chunks without reaching $WANT games"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=$ARM option.OwnBook=false "option.Knobs=$KN" tc=40+0.4 timemargin=250 \
		-engine "cmd=$NEW" name=g714 option.OwnBook=false tc=40+0.4 timemargin=250 \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null
	say "L s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn) · $(( $(date +%s) - t ))s"
done
timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/L_${ARM}_s*.pgn --p1 $ARM 2>&1 | sed -n '/vs the field/,$p' > "$W/L.txt"
echo "[q362] leg L pooled ($(leg_count L_$ARM) finished; registered centre +10, band −7 … +27):"; show < "$W/L.txt"
say "TIME: total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 362 DONE"
