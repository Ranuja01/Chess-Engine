#!/bin/bash
# 2026-12-31, queue #371: THE TRUST LOG. Is the static eval wrong in a way that depends on what the eval says the position is made of? Design, rules and
# registered numbers: dev_notes/active/TRUST-LOG-DESIGN-2026-12-31.md. Fixed nodes, no games, about 20 minutes. Measuring build only; production is untouched.
#  1 Build -DSV2_CORR_PROBE from the working tree. Gate: with sampling off it benches as gen 7.15.
#  2 Record: 100 games against SF 1.1 (#366, 60+0.6) and 100 self-play games of gen 7.15 (#365's base side), 150,000 nodes a move, 1 sample in 200, 4 processes.
#  3 Report on each set and on both.
# Waits for #366; #369 waits for this one. HOLDS: gaming.pause or q371.pause before each part. Stop: touch /mnt/e/chess_data/q371.stop. Resume: relaunch.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
W=/mnt/e/chess_data/q371
BIN="$ND/build_uci/chess_engine_uci_trust"
STOP=/mnt/e/chess_data/q371.stop; PAUSE=/mnt/e/chess_data/q371.pause; GPAUSE=/mnt/e/chess_data/gaming.pause
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
say() { echo "[q371] $(date '+%m-%d %H:%M:%S') $*"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 371 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 371 ABORTED"; exit 1; }
quiet_wait() { local held=0; while [ -e "$PAUSE" ] || [ -e "$GPAUSE" ]; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }

say "queued; waiting for #366 to end"
until tail -3 /mnt/e/chess_data/q366.log | grep -qE "QUEUE 366 (DONE|ABORTED)$"; do stopped "the start"; sleep 60; done
q=0; while [ $q -lt 2 ]; do stopped "the start"; if pgrep -f "[f]astchess-linux-x86-64/fastchess" > /dev/null; then q=0; else q=$((q + 1)); fi; sleep 10; done
T0=$(date +%s)
quiet_wait "the build"
OUT=chess_engine_uci_trust EXTRA_FLAGS="-DSV2_CORR_PROBE" bash selfplay/build_uci.sh > "$W/build.out" 2>&1 || { tail -5 "$W/build.out"; abort "the build failed"; }
b=$(printf 'bench\nquit\n' | "$BIN" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1)
say "measuring build [$b]"
[ "$b" = "solved 253/300 nodes 18832674" ] || abort "with sampling off this is not gen 7.15"

rec() {  # set, part, pgn, our name, games to skip
	nice -n 5 "$PY" diagnostics/trust_log.py record --binary "$BIN" --pgn "$3" --name "$4" --skip "$5" --games 25 --tag "$1$2_" --out "$W/$1$2.log" > "$W/$1$2.out" 2>&1 || echo "failed" >> "$W/$1$2.out"
}
quiet_wait "the games against SF 1.1"; stopped "the games against SF 1.1"
if [ ! -e "$W/a_ok" ]; then
	for i in 1 2 3 4; do rec a $i /mnt/e/chess_data/r366/a1.1_s3040$i.pgn alphaux 0 & done; wait; touch "$W/a_ok"
fi
quiet_wait "the self-play games"; stopped "the self-play games"
if [ ! -e "$W/b_ok" ]; then
	for i in 1 2 3 4; do rec b $i /mnt/e/chess_data/r365/N_s36510$i.pgn base 0 & done; wait; touch "$W/b_ok"
fi
cat "$W"/a?.out "$W"/b?.out | sed 's/^/[q371]   /'
grep -l failed "$W"/[ab]?.out > /dev/null 2>&1 && { rm -f "$W/a_ok" "$W/b_ok"; abort "a recording failed"; }
for s in a b; do nice -n 5 "$PY" diagnostics/trust_log.py report "$W"/$s?.log > "$W/report_$s.txt" 2>&1 & done; wait
nice -n 5 "$PY" diagnostics/trust_log.py report "$W"/[ab]?.log > "$W/report_ab.txt" 2>&1 &
nice -n 5 "$PY" diagnostics/trust_log.py report --lazy-too "$W"/[ab]?.log > "$W/report_ab_lazy.txt" 2>&1 & wait
for r in a:"games against SF 1.1" b:"self-play" ab:"both sets" ab_lazy:"both sets, as if a lazy node had a label"; do
	echo "[q371] ═══ ${r#*:}"; sed 's/^/[q371] /' "$W/report_${r%%:*}.txt"
done
say "$(awk -v s=$(( $(date +%s) - T0 )) 'BEGIN { printf "%.2f h", s / 3600 }') $(date) QUEUE 371 DONE"
