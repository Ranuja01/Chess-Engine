#!/bin/bash
# 2026-11-26 ~13:15, queue #299: GEN 7.8 = gen 7.7 + the phase H hygiene bundle + the TM iteration cap, as defaults.
# OWNER 11-26: "if its looking clean then sure. We can always keep an eye on it as well of course".
# #298 on s8pgo, both arms with TM_ITER_CAP=300,TM_ITER_FLOOR=100: self-play 2,000 g +0.9 (95% −10.9 … +12.7), z +0.15;
# SF18 + SF1.1 at equal nodes pooled +1.60 pp ± 3.15 (z +1.00) over 1,500 g per arm ⇒ CONFIRMED on both halves (hygiene rule).
# The TM cap on its own evidence (#295): short leg −4.3 (z −0.76), long leg z +2.02.
# The sources were edited before this queue (nothing was running): the shipped preset sets SV2_FUT_BOUND 1, ROOT_M0_CUT 1,
# DECAY_FIX 3, QPREC_FIX 3, HYG_FIX 31, PS_SCOUT_FIX 1, PS_TT_PROBE_FIX 1, PS_TT_FLAG_FIX 1, PV_FIX 3, TM_ITER_CAP 300 and
# TM_ITER_FLOOR 100 after SORT_KEYED 1 (every one is read again later at start-up, so 0 restores gen 7.7); the [toggles] dump
# prints the six that it did not print before; the id reads gen 7.8.
#  1 Production must be g77pgo; nothing else running; the sources as described.
#  2 PGO build chess_engine_uci_g78pgo (profile /mnt/e/chess_data/pgo_g78). GATES:
#    - default bench == 249 / 36,084,605 == s8pgo + the bundle + the TM cap (#298's recorded value);
#    - all eleven at 0 == gen 7.7 254 / 35,922,538; SCRATCH_REUSE=2, EVAL_MAT_CACHE=2 and an explicit EvalArm 1 == default;
#    - v1 250 / 35,310,775-778; the id; game12 d10 default == s8pgo + bundle (9/12 2,358,041), all off == g77pgo (7/12
#      2,412,001);
#    - the [toggles] line (Debug true) shows the eleven values (the TM cap cannot be seen in bench: no clock).
#  3 INSTALL (backup = g77pgo, already on disk), Cython rebuild (.so backed up to /mnt/e/chess_data/so_backup_g78) with WAC
#    fingerprints and EBF, then a pinned bench x11 on core 5, g78 / g77 alternating (ledger: time AND nps; bench nodes +0.45%).
#    The pinned bench waits out the evening block and the owner's gaming.pause.
# Stop: touch /mnt/e/chess_data/q299.stop (between steps). Never edit this file, the binaries or the sources while it runs;
# the sources are free after "Cython build done".
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q299
P=/mnt/e/chess_data/pgo_g78
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G77="$ND/build_uci/chess_engine_uci_g77pgo"
S8="$ND/build_uci/chess_engine_uci_s8pgo"
NEW="$ND/build_uci/chess_engine_uci_g78pgo"
BK=/mnt/e/chess_data/so_backup_g78
LOG=/mnt/e/chess_data/q299.log
STOP=/mnt/e/chess_data/q299.stop
GO=/mnt/e/chess_data/q299.go
GPAUSE=/mnt/e/chess_data/gaming.pause
SE="$ND/search_engine.cpp"
UM="$ND/uci_main.cpp"
BUNDLE="SV2_FUT_BOUND=1,ROOT_M0_CUT=1,DECAY_FIX=3,QPREC_FIX=3,HYG_FIX=31,PS_SCOUT_FIX=1,PS_TT_PROBE_FIX=1,PS_TT_FLAG_FIX=1,PV_FIX=3"
TMCAP="TM_ITER_CAP=300,TM_ITER_FLOOR=100"
ALLOFF="SV2_FUT_BOUND=0,ROOT_M0_CUT=0,DECAY_FIX=0,QPREC_FIX=0,HYG_FIX=0,PS_SCOUT_FIX=0,PS_TT_PROBE_FIX=0,PS_TT_FLAG_FIX=0,PV_FIX=0,TM_ITER_CAP=0,TM_ITER_FLOOR=0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP" "$GO"; mkdir -p "$W"
show() { sed "s/^/[q299]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q299] $(date) stop file before $1 — QUEUE 299 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh|[_]queue_29[0-8]" >/dev/null; }
held() { local n; n=$((10#$(date +%H%M))); [ -e "$GPAUSE" ] || { [ ! -e "$GO" ] && { [ $n -ge 2050 ] || [ $n -lt 15 ]; }; }; }

# ── 1 the machine, production and the sources as expected ───────────────────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S')
echo "[q299] $START start"
cmp -s "$PROD" "$G77" || { echo "[q299] ☠️ production is not g77pgo — QUEUE 299 ABORTED (nothing changed)"; exit 1; }
busy && { echo "[q299] ☠️ another job is running — QUEUE 299 ABORTED (nothing changed)"; exit 1; }
src_ok=1
for l in "SV2_FUT_BOUND = 1" "ROOT_M0_CUT = 1" "DECAY_FIX = 3" "QPREC_FIX = 3" "HYG_FIX = 31" "PS_SCOUT_FIX = 1" "PS_TT_PROBE_FIX = 1" \
	"PS_TT_FLAG_FIX = 1" "PV_FIX = 3" "TM_ITER_CAP = 300" "TM_ITER_FLOOR = 100"; do
	[ "$(grep -c "^ *Config::$l;\$" "$SE")" = 1 ] || { echo "[q299] source check: 'Config::$l;' not found exactly once"; src_ok=0; }
done
[ "$(grep -c 'say("id name AlphaUX (v2 gen 7.8)");' "$UM")" = 1 ] || { echo "[q299] source check: the gen 7.8 id is missing"; src_ok=0; }
[ "$src_ok" = 1 ] || { echo "[q299] ☠️ the sources are not the gen 7.8 edit — QUEUE 299 ABORTED (nothing changed)"; exit 1; }

# ── 2 build, gates ───────────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the build"
echo "[q299] $(date '+%H:%M') PGO build"
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_g78gen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_g78gen" name=a option.OwnBook=false st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_g78gen" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 779 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_g78pgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 || { echo "[q299] ☠️ PGO use build failed — QUEUE 299 ABORTED (production untouched)"; grep -iE 'error' "$W/use.out" | head -8 | show; exit 1; }
else
	echo "[q299] ☠️ PGO gen build failed — QUEUE 299 ABORTED (production untouched)"; grep -iE 'error' "$W/gen.out" | head -8 | show; exit 1
fi
echo "[q299] $(date '+%H:%M') UCI build done; training: $(grep -E '^Games:' "$W/train.log" | tail -1)"
ok=1
a=$(fp "$NEW" ""); ks=$(fp "$S8" "$BUNDLE,$TMCAP"); off=$(fp "$NEW" "$ALLOFF"); sr=$(fp "$NEW" "SCRATCH_REUSE=2"); ev=$(fp "$NEW" "EVAL_MAT_CACHE=2")
ea=$(printf 'setoption name EvalArm value 1\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q299] g78pgo default [$a] (want 249 / 36084605) · s8pgo + bundle + TM cap [$ks] · SCRATCH_REUSE=2 check [$sr] · EVAL_MAT_CACHE=2 [$ev] · explicit EvalArm 1 [$ea] (all == default)"
echo "[q299] g78pgo all eleven at 0 [$off] (= gen 7.7, 254 / 35922538)"
[ "$a" = "solved 249/300 nodes 36084605" ] && [ "$ks" = "$a" ] && [ "$sr" = "$a" ] && [ "$ev" = "$a" ] && [ "$ea" = "$a" ] \
	&& [ "$off" = "solved 254/300 nodes 35922538" ] || ok=0
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
ID=$(printf 'uci\nquit\n' | "$NEW" 2>/dev/null | grep -m1 '^id name')
echo "[q299] v1 [$v1] (250 / 35310775-778) · $ID"
echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' || ok=0
echo "$ID" | grep -qF 'AlphaUX (v2 gen 7.8)' || ok=0
ga=$(gfp "$NEW" ""); gk=$(gfp "$S8" "$BUNDLE,$TMCAP"); g0=$(gfp "$NEW" "$ALLOFF"); gb=$(gfp "$G77" "")
echo "[q299] game12 d10: g78 default [$ga] == s8 + bundle [$gk] (9/12 2358041) · g78 all off [$g0] == g77 default [$gb] (7/12 2412001)"
[ -n "$ga" ] && [ "$ga" = "$gk" ] && [ "$ga" = "solved 9/12 nodes 2358041" ] && [ -n "$gb" ] && [ "$g0" = "$gb" ] || ok=0
TG=$(printf "setoption name Debug value true\nbench $G 1\nquit\n" | "$NEW" 2>&1 | grep -m1 '^\[toggles\]')
tg_ok=1
for t in SV2_FUT_BOUND=1 ROOT_M0_CUT=1 DECAY_FIX=3 QPREC_FIX=3 HYG_FIX=31 PS_SCOUT_FIX=1 PS_TT_PROBE_FIX=1 PS_TT_FLAG_FIX=1 PV_FIX=3 TM_ITER_CAP=300 TM_ITER_FLOOR=100; do
	echo "$TG" | grep -qE "(^| )$t( |\$)" || { echo "[q299] [toggles] does not show $t"; tg_ok=0; }
done
echo "[q299] [toggles] at default: $([ "$tg_ok" = 1 ] && echo 'all eleven gen 7.8 values shown' || echo 'MISSING values (above)')"
[ "$tg_ok" = 1 ] || ok=0
[ $ok = 1 ] || { echo "[q299] ☠️ a gate failed — no install (production stays g77pgo) — QUEUE 299 ABORTED"; exit 1; }
echo "[q299] ✅ every gate equal"

# ── 3 install, Cython, pinned bench ──────────────────────────────────────────────────────────────────────────────────────
stopped "the install"
cp "$NEW" "$PROD" && cmp -s "$NEW" "$PROD" || { echo "[q299] ☠️ install copy failed — restoring g77pgo"; cp "$G77" "$PROD"; exit 1; }
echo "[q299] $(date '+%H:%M') INSTALLED: production == g78pgo: bench [$(fp "$PROD" "")] · $(printf 'uci\nquit\n' | "$PROD" 2>/dev/null | grep -m1 '^id name')"
mkdir -p "$BK" && cp ChessAI.*.so "$BK"/ && echo "[q299] pre-7.8 .so backed up to $BK" || { echo "[q299] ☠️ .so backup failed — Cython not rebuilt (UCI is gen 7.8)"; exit 1; }
nice -n 5 bash "$R" build 2>&1 | grep -iE 'error|copying|FAILED' | tail -n 3 | show
ls ChessAI.*.so >/dev/null 2>&1 || { echo "[q299] ☠️ Cython build left no .so — restoring the pre-7.8 .so"; cp "$BK"/ChessAI.*.so .; exit 1; }
bash "$R" wac q299_fp V2_PRESET=shipped > "$W/cy_default.txt" 2>&1
bash "$R" wac q299_fp_77 V2_PRESET=shipped SV2_FUT_BOUND=0 ROOT_M0_CUT=0 DECAY_FIX=0 QPREC_FIX=0 HYG_FIX=0 PS_SCOUT_FIX=0 PS_TT_PROBE_FIX=0 PS_TT_FLAG_FIX=0 PV_FIX=0 TM_ITER_CAP=0 TM_ITER_FLOOR=0 > "$W/cy_77.txt" 2>&1
bash "$R" wac q299_fp_v1 > "$W/cy_v1.txt" 2>&1
echo "[q299] $(date '+%H:%M') Cython build done — the sources are free to edit"
cyr() { grep -E '^SOLVED|^NODES|^EBF' "$1" | tr '\n' ' '; }
echo "[q299] Cython shipped [$(cyr "$W/cy_default.txt")] (want 249 / 36084605) · all off [$(cyr "$W/cy_77.txt")] (gen 7.7 254 / 35922538 / EBF 3.670) · v1 [$(cyr "$W/cy_v1.txt")] (250 / 35310778)"
grep -q 'Solved 249/300' "$W/cy_default.txt" && grep -q '^NODES: 36084605' "$W/cy_default.txt" || echo "[q299] ☠️ the Cython module's shipped fingerprint differs from the UCI binary's — tell the owner (games use the UCI binary)"
until ! held; do stopped "the pinned bench"; sleep 60; done
bench_one() {  # round, arm
	local out b
	case $2 in g78) b="$NEW" ;; g77) b="$G77" ;; esac
	out=$(printf 'bench\nquit\n' | taskset -c 5 "$b" 2>/dev/null | grep '^bench')
	echo "[q299]   r$1 $2 $out"
}
bt() { grep -E "^\[q299\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
bn() { grep -E "^\[q299\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $13}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
busy && echo "[q299] ☠️ another job is running — the pinned bench below is disturbed"
echo "[q299] $(date '+%H:%M') == pinned bench x11 on core 5, g78 / g77 alternating (ledger)"
for i in $(seq 1 11); do
	stopped "bench round $i"
	if [ $((i % 2)) = 1 ]; then o="g78 g77"; else o="g77 g78"; fi
	for x in $o; do bench_one $i $x; done
done
for x in g78 g77; do echo "[q299] median $x: $(bt $x | awk '{print $2}' | med) ms · nps $(bn $x | awk '{print $2}' | med) over $(bt $x | wc -l) runs"; done
echo "[q299] within-round g78 / g77: time median $(join <(bt g78) <(bt g77) | awk '{print $2 / $3}' | med) (g78 faster in $(join <(bt g78) <(bt g77) | awk '$2 < $3 {n++} END {print n + 0}') of 11) · nps median $(join <(bn g78) <(bn g77) | awk '{print $2 / $3}' | med) (bench nodes +0.45%)"
echo "[q299] $(date '+%H:%M') GEN 7.8 SHIPPED"
echo "[q299] $(date) QUEUE 299 DONE"
