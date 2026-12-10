#!/bin/bash
# 2026-12-10 ~00:45 (written while #321 played; nothing here was read from a FUTILITY_PARENT_BOUND run),
# queue #323: WHY F1 IS SLOWER — a pinned-bench diagnosis (no games). #320 (12-10 00:12-00:32): F1 (FUTILITY_PARENT=1000)
# verified (unreached 0) but benched 9.6% SLOWER than off on f1pgo (time ratio 1.096, slower in 11 of 11 rounds) at -0.7%
# counted nodes; the 1.75M pruned moves skip their evals, so the evaluated tree grew ~7%. Suspected cause: under SV2_FUT_BOUND
# (shipped) a node that fails low returns the largest bound any pruned move justified, and F1's bound (eval + margin + 1000)
# sits a pawn nearer alpha than the child test's (child eval + margin), so its fail-low results and TT upper bounds say less.
# One build, chess_engine_uci_f1b (plain -Ofast, not PGO: every arm runs on the same binary), then five arms pinned on core 5,
# 11 rounds, order rotating:
#   ctl    no knobs (gen 7.11)
#   f1     FUTILITY_PARENT=1000 (as #320)
#   f1b    FUTILITY_PARENT=1000,FUTILITY_PARENT_BOUND=1 (the prune counts eval + margin, the child test's form)
#   ctl0   SV2_FUT_BOUND=0
#   f10    FUTILITY_PARENT=1000,SV2_FUT_BOUND=0 (pruned bounds no longer raise the fail-low result)
# REGISTERED (before any run): gates: default 252 / 23,695,629; f1 = #320's 253 / 23,520,282; f1b differs from f1.
#   f1 / ctl 1.06 ... 1.13 (replication). IF the bound is the cause: f1b / ctl 0.93 ... 1.00 and f10 / ctl0 0.93 ... 1.00.
#   Falsified if f1b / ctl >= 1.05 AND f10 / ctl0 >= 1.05: then the extra time is elsewhere (the all-pruned return, the
#   pre-make test's own cost); next a made-move counter.
# Waits for #321 to end and a quiet box (nothing running, no gaming.pause). Stop: touch /mnt/e/chess_data/q323.stop.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
W=/mnt/e/chess_data/q323
B="$ND/build_uci/chess_engine_uci_f1b"
L321=/mnt/e/chess_data/q321.log
LOG=/mnt/e/chess_data/q323.log
STOP=/mnt/e/chess_data/q323.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
DEF="solved 252/300 nodes 23695629"
F1N="solved 253/300 nodes 23520282"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
stopped() { [ -e "$STOP" ] && { echo "[q323] $(date) stop file before $1 — QUEUE 323 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_32[0-2]" >/dev/null; }
declare -A KN=([ctl]="" [f1]="FUTILITY_PARENT=1000" [f1b]="FUTILITY_PARENT=1000,FUTILITY_PARENT_BOUND=1" [ctl0]="SV2_FUT_BOUND=0" [f10]="FUTILITY_PARENT=1000,SV2_FUT_BOUND=0")

echo "[q323] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #321 to end and a quiet box"
until grep -qE 'QUEUE 321 (DONE|ABORTED)' "$L321" 2>/dev/null && ! pgrep -f "[_]queue_321" >/dev/null && [ ! -e "$GPAUSE" ] && ! busy; do stopped "the start"; sleep 60; done

stopped "the build"
OUT=chess_engine_uci_f1b nice -n 10 bash selfplay/build_uci.sh > "$W/build.out" 2>&1 \
	|| { echo "[q323] ☠️ build failed — QUEUE 323 ABORTED"; grep -iE 'error' "$W/build.out" | head -8 | sed 's/^/[q323]   /'; exit 1; }
a=$(fp "$B" ""); f=$(fp "$B" "${KN[f1]}"); fb=$(fp "$B" "${KN[f1b]}")
echo "[q323] $(date '+%H:%M') f1b build: default [$a] (want $DEF) · f1 [$f] (want $F1N) · f1b [$fb] (must differ from f1)"
[ "$a" = "$DEF" ] && [ "$f" = "$F1N" ] && [ -n "$fb" ] && [ "$fb" != "$f" ] || { echo "[q323] ☠️ a gate failed — QUEUE 323 ABORTED"; exit 1; }
for x in ctl0 f10; do echo "[q323]   $x [$(fp "$B" "${KN[$x]}")]"; done

bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q323]   r$1 $2 $out"
}
bt() { grep -E "^\[q323\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
ARMS=(ctl f1 f1b ctl0 f10)
echo "[q323] $(date '+%H:%M') == pinned bench x11 on core 5, five arms rotating"
for i in $(seq 1 11); do
	stopped "bench round $i"
	busy && echo "[q323] ☠️ another job started — round $i is disturbed"
	for j in 0 1 2 3 4; do bench_one $i "${ARMS[$(( (i + j) % 5 ))]}"; done
done
for x in "${ARMS[@]}"; do echo "[q323] median $x: $(bt $x | awk '{print $2}' | med) ms over $(bt $x | wc -l) runs"; done
echo "[q323] f1 / ctl $(ratio f1 ctl) (f1 faster in $(faster f1 ctl) of 11; registered 1.06 … 1.13)"
echo "[q323] f1b / ctl $(ratio f1b ctl) (faster in $(faster f1b ctl) of 11; registered if the bound is the cause 0.93 … 1.00)"
echo "[q323] f10 / ctl0 $(ratio f10 ctl0) (faster in $(faster f10 ctl0) of 11; registered if the bound is the cause 0.93 … 1.00)"
echo "[q323] ctl0 / ctl $(ratio ctl0 ctl) (information: SV2_FUT_BOUND's own time effect on this build)"
echo "[q323] $(date) QUEUE 323 DONE"
