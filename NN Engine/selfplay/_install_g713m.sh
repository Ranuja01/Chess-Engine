#!/bin/bash
# 2026-12-19 (owner: "yes install it once 357 finishes"): install the gen 7.13 build that really reads its training profile.
# Same sources and same play as production, about 7.5% less time (E:\chess_data\pgo_check\run.log, pinned bench x8). Every ship
# since #141 looked for the profile under another name and was built without one; build_uci.sh now fails on that.
#   new = build_uci/chess_engine_uci_g713m      old = production = chess_engine_uci_g713pgo, which stays as the backup
# Runs between #357 and #358: q358.pause holds #358 and is removed when this script exits, however it ends.
# GATES, all before anything is replaced; any miss leaves production untouched:
#   production == the backup, byte for byte · the new build's default bench = gen 7.13's · the gen 7.12 switches give gen 7.12's
#   bench · result-identical switches and an explicit EvalArm 1 change nothing · game12 and eg60 at depth 10 equal the old build's
#   node counts · the id line is the same · a 40-game smoke match at 10+0.1 without a warning, disconnect or time forfeit.
# The smoke match also shows both builds' nps in real play. Registered: new / old nps 1.04 ... 1.11.
# HOLDS: gaming.pause before every step; a hold during the smoke match interrupts it and it is played again.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
BOOK=/mnt/e/chess_data/fastchess/openings_uho.epd
PROD="$ND/build_uci/chess_engine_uci"
OLD="$ND/build_uci/chess_engine_uci_g713pgo"
NEW="$ND/build_uci/chess_engine_uci_g713m"
SETS=/mnt/e/chess_data/sv2_speed
W=/mnt/e/chess_data/install_g713m
L357=/mnt/e/chess_data/q357.log
HOLD=/mnt/e/chess_data/q358.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
G713="solved 254/300 nodes 20379868"
G712="solved 253/300 nodes 21484635"
G712K="HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
mkdir -p "$W"
say() { echo "[inst] $(date '+%m-%d %H:%M:%S') $*"; }
[ -e "$HOLD" ] && { say "q358.pause exists already: not mine to remove, nothing done"; exit 1; }
touch "$HOLD"; trap 'rm -f "$HOLD"; say "q358.pause removed, #358 may go"' EXIT; trap 'exit 1' INT TERM
stop() { say "☠️ $* — NOT INSTALLED, production untouched"; exit 1; }
quiet() { local h=0; while [ -e "$GPAUSE" ]; do [ $h = 0 ] && say "held before $1"; h=1; sleep 15; done; }
playing() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null; }
fp() { printf '%s\nbench%s\nquit\n' "${2:-isready}" "$3" | nice -n 10 "$1" 2>/dev/null | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' | head -1; }
id() { printf 'uci\nquit\n' | "$1" 2>/dev/null | grep '^id name'; }

say "waiting for #357 to end"
until grep -qE "QUEUE 357 (DONE|ABORTED)" "$L357" && ! pgrep -f "[_]queue_357" >/dev/null && ! playing; do sleep 10; done
quiet "the gates"
say "start"

# ── gates ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
[ -x "$NEW" ] && [ -x "$OLD" ] || stop "a binary is missing"
cmp -s "$PROD" "$OLD" || stop "production is not chess_engine_uci_g713pgo"
cmp -s "$NEW" "$OLD" && stop "the new build is the old one"
# fixed depth, nothing timed: four at a time
rm -f "$W"/g_*; export -f fp; export W
printf '%s\n' "a|$NEW||" "b|$NEW|setoption name Knobs value $G712K|" "c|$NEW|setoption name Knobs value SCRATCH_REUSE=2|" \
	"d|$NEW|setoption name Knobs value EVAL_MAT_CACHE=2|" "e|$NEW|setoption name EvalArm value 1|" \
	"game12new|$NEW|| $SETS/game12.txt 10" "game12old|$OLD|| $SETS/game12.txt 10" "eg60new|$NEW|| $SETS/eg60.txt 10" "eg60old|$OLD|| $SETS/eg60.txt 10" |
	xargs -d '\n' -P 4 -I{} bash -c 'IFS="|" read -r l b o t <<< "$1"; fp "$b" "$o" "$t" > "$W/g_$l"' _ {}
g() { cat "$W/g_$1" 2>/dev/null; }
a=$(g a); b=$(g b); c=$(g c); d=$(g d); e=$(g e)
say "new: default [$a] · gen 7.12 switches [$b] · SCRATCH_REUSE=2 [$c] · EVAL_MAT_CACHE=2 [$d] · EvalArm 1 [$e]"
[ "$a" = "$G713" ] && [ "$c" = "$a" ] && [ "$d" = "$a" ] && [ "$e" = "$a" ] || stop "a bench is not gen 7.13's"
[ "$b" = "$G712" ] || stop "the gen 7.12 switches do not give gen 7.12"
for s in game12 eg60; do
	x=$(g ${s}new); y=$(g ${s}old)
	say "$s at depth 10: new [$x] · old [$y]"
	[ -n "$x" ] && [ "$x" = "$y" ] || stop "$s differs"
done
[ -n "$(id "$NEW")" ] && [ "$(id "$NEW")" = "$(id "$OLD")" ] || stop "the id line differs"
say "id: $(id "$NEW")"

# ── smoke match ──────────────────────────────────────────────────────────────────────────────────────────────────────────
while :; do
	quiet "the smoke match"
	rm -f "$W/smoke.pgn"
	( until [ -e "$GPAUSE" ]; do sleep 10; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" ) & gp=$!
	nice -n 5 "$FC" -engine "cmd=$NEW" name=new option.OwnBook=false tc=10+0.1 timemargin=250 \
		-engine "cmd=$OLD" name=old option.OwnBook=false tc=10+0.1 timemargin=250 \
		-openings file=$BOOK format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 \
		-draw movenumber=40 movecount=8 score=10 -srand 713 -rounds 20 -games 2 -pgnout file=$W/smoke.pgn notation=san nodes=true append=false > "$W/smoke.log" 2>&1
	kill $gp 2>/dev/null
	[ -e "$GPAUSE" ] || break
done
n=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$W/smoke.pgn"); wn=$(grep -c 'have option' "$W/smoke.log")
ds=$(grep -ciE 'disconnect|stall|not responsive' "$W/smoke.log"); tf=$(grep -c 'loses on time' "$W/smoke.pgn")
say "smoke: $(grep -E '^Games:' "$W/smoke.log" | tail -1) · finished $n · warnings $wn · disconnects/stalls $ds · time forfeits $tf (40 games say nothing about strength)"
timeout 600 bash "$R" pyrun selfplay/fastchess_report.py "$W/smoke.pgn" --p1 new 2>&1 | sed -n '/per engine/,$p' | sed 's/^/[inst]   /'
[ "$n" = 40 ] && [ "$wn" = 0 ] && [ "$ds" = 0 ] && [ "$tf" = 0 ] || stop "the smoke match was not clean"

# ── install ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet "the install"
cp "$NEW" "$PROD.new" && cmp -s "$NEW" "$PROD.new" || { rm -f "$PROD.new"; stop "the copy failed"; }
mv -f "$PROD.new" "$PROD" || { rm -f "$PROD.new"; stop "production is in use and could not be replaced"; }
f=$(fp "$PROD")
if cmp -s "$PROD" "$NEW" && [ "$f" = "$G713" ]; then
	say "INSTALLED: production == chess_engine_uci_g713m, bench [$f]; backup chess_engine_uci_g713pgo"
else
	cp "$OLD" "$PROD"; say "☠️ the installed copy failed its check [$f] — the old build was put back: $(fp "$PROD")"; exit 1
fi
