#!/bin/bash
# 2026-11-29 ~10:30, queue #307: GEN 7.9 = gen 7.8 + S5 Stack D form B (LMR_RED_CAP 2, VERIFY_MARGIN 0) as defaults.
# OWNER 11-29 (after B's self-play pass and the recommendation to ship it if the judges held): "nice! We can keep going".
# #305 on s9pgo: self-play 2,000 g +35.9 (95% +24.3 … +47.6), z +6.05; the outside judges (3 SF18 + 3 SF1.1 seeds at equal
# nodes) in q305.log ⇒ the form rule PASSED (this queue refuses to run otherwise).
# The sources were edited before this queue (nothing was building): the shipped preset sets LMR_RED_CAP 2 and VERIFY_MARGIN 0
# after the gen 7.8 block (both are read again later at start-up, so LMR_RED_CAP=0,VERIFY_MARGIN=16000 restores gen 7.8); the
# [toggles] dump already prints both; the id reads gen 7.9.
#  1 #305 PASSED and #306 ended; production must be g78pgo; nothing else running; the sources as described.
#  2 PGO build chess_engine_uci_g79pgo (profile /mnt/e/chess_data/pgo_g79). GATES:
#    - default bench == 254 / 29,326,311 == s9pgo + B (#305's gate value);
#    - LMR_RED_CAP=0,VERIFY_MARGIN=16000 == gen 7.8 249 / 36,084,605; SCRATCH_REUSE=2, EVAL_MAT_CACHE=2 and an explicit
#      EvalArm 1 == default;
#    - v1 250 / 35,310,775-778; the id; game12 d10 default == s9pgo + B (9/12 2,255,909), B off == g78pgo (9/12 2,358,041);
#    - the [toggles] line (Debug true) shows LMR_RED_CAP=2 and VERIFY_MARGIN=0.
#  3 INSTALL (backup = g78pgo, already on disk), Cython rebuild (.so backed up to /mnt/e/chess_data/so_backup_g79) with WAC
#    fingerprints and EBF, then a pinned bench x11 on core 5, g79 / g78 alternating (ledger: time AND nps; bench nodes -18.7%).
#    The pinned bench waits out the evening block and the owner's gaming.pause.
# Stop: touch /mnt/e/chess_data/q307.stop (between steps). Never edit this file, the binaries or the sources while it runs;
# the sources are free after "Cython build done".
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q307
P=/mnt/e/chess_data/pgo_g79
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G78="$ND/build_uci/chess_engine_uci_g78pgo"
S9="$ND/build_uci/chess_engine_uci_s9pgo"
NEW="$ND/build_uci/chess_engine_uci_g79pgo"
BK=/mnt/e/chess_data/so_backup_g79
LOG=/mnt/e/chess_data/q307.log
STOP=/mnt/e/chess_data/q307.stop
GO=/mnt/e/chess_data/q307.go
GPAUSE=/mnt/e/chess_data/gaming.pause
SE="$ND/search_engine.cpp"
UM="$ND/uci_main.cpp"
KS="LMR_RED_CAP=2,VERIFY_MARGIN=0"
OFF="LMR_RED_CAP=0,VERIFY_MARGIN=16000"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
show() { sed "s/^/[q307]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q307] $(date) stop file before $1 — QUEUE 307 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh|[_]queue_30[0-6]" >/dev/null; }
held() { local n; n=$((10#$(date +%H%M))); [ -e "$GPAUSE" ] || { [ ! -e "$GO" ] && { [ $n -ge 2050 ] || [ $n -lt 15 ]; }; }; }

# ── 1 the verdict, the machine, production and the sources as expected ─────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S')
echo "[q307] $START start"
grep -q 'QUEUE 305 DONE' /mnt/e/chess_data/q305.log && grep -q '✅ PASSED the form rule' /mnt/e/chess_data/q305.log \
	|| { echo "[q307] ☠️ #305 did not end with a form-rule PASS — QUEUE 307 ABORTED (nothing changed)"; exit 1; }
grep -qE 'QUEUE 306 (DONE|ABORTED)' /mnt/e/chess_data/q306.log || { echo "[q307] ☠️ #306 has not ended — QUEUE 307 ABORTED (nothing changed)"; exit 1; }
cmp -s "$PROD" "$G78" || { echo "[q307] ☠️ production is not g78pgo — QUEUE 307 ABORTED (nothing changed)"; exit 1; }
busy && { echo "[q307] ☠️ another job is running — QUEUE 307 ABORTED (nothing changed)"; exit 1; }
src_ok=1
for l in "LMR_RED_CAP = 2" "VERIFY_MARGIN = 0"; do
	[ "$(grep -c "^ *Config::$l;\$" "$SE")" = 1 ] || { echo "[q307] source check: 'Config::$l;' not found exactly once"; src_ok=0; }
done
grep -q 'JUDGES_PENDING' "$SE" && { echo "[q307] source check: the gen 7.9 comment still lacks the judges' read"; src_ok=0; }
[ "$(grep -c 'say("id name AlphaUX (v2 gen 7.9)");' "$UM")" = 1 ] || { echo "[q307] source check: the gen 7.9 id is missing"; src_ok=0; }
[ "$src_ok" = 1 ] || { echo "[q307] ☠️ the sources are not the gen 7.9 edit — QUEUE 307 ABORTED (nothing changed)"; exit 1; }

# ── 2 build, gates ───────────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the build"
echo "[q307] $(date '+%H:%M') PGO build"
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_g79gen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_g79gen" name=a option.OwnBook=false st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_g79gen" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 799 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_g79pgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 || { echo "[q307] ☠️ PGO use build failed — QUEUE 307 ABORTED (production untouched)"; grep -iE 'error' "$W/use.out" | head -8 | show; exit 1; }
else
	echo "[q307] ☠️ PGO gen build failed — QUEUE 307 ABORTED (production untouched)"; grep -iE 'error' "$W/gen.out" | head -8 | show; exit 1
fi
echo "[q307] $(date '+%H:%M') UCI build done; training: $(grep -E '^Games:' "$W/train.log" | tail -1)"
ok=1
a=$(fp "$NEW" ""); ks=$(fp "$S9" "$KS"); off=$(fp "$NEW" "$OFF"); sr=$(fp "$NEW" "SCRATCH_REUSE=2"); ev=$(fp "$NEW" "EVAL_MAT_CACHE=2")
ea=$(printf 'setoption name EvalArm value 1\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q307] g79pgo default [$a] (want 254 / 29326311) · s9pgo + B [$ks] · SCRATCH_REUSE=2 check [$sr] · EVAL_MAT_CACHE=2 [$ev] · explicit EvalArm 1 [$ea] (all == default)"
echo "[q307] g79pgo with B off [$off] (= gen 7.8, 249 / 36084605)"
[ "$a" = "solved 254/300 nodes 29326311" ] && [ "$ks" = "$a" ] && [ "$sr" = "$a" ] && [ "$ev" = "$a" ] && [ "$ea" = "$a" ] \
	&& [ "$off" = "solved 249/300 nodes 36084605" ] || ok=0
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
ID=$(printf 'uci\nquit\n' | "$NEW" 2>/dev/null | grep -m1 '^id name')
echo "[q307] v1 [$v1] (250 / 35310775-778) · $ID"
echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' || ok=0
echo "$ID" | grep -qF 'AlphaUX (v2 gen 7.9)' || ok=0
ga=$(gfp "$NEW" ""); gk=$(gfp "$S9" "$KS"); g0=$(gfp "$NEW" "$OFF"); gb=$(gfp "$G78" "")
echo "[q307] game12 d10: g79 default [$ga] == s9 + B [$gk] (9/12 2255909) · g79 B off [$g0] == g78 default [$gb] (9/12 2358041)"
[ -n "$ga" ] && [ "$ga" = "$gk" ] && [ "$ga" = "solved 9/12 nodes 2255909" ] && [ -n "$gb" ] && [ "$g0" = "$gb" ] || ok=0
TG=$(printf "setoption name Debug value true\nbench $G 1\nquit\n" | "$NEW" 2>&1 | grep -m1 '^\[toggles\]')
tg_ok=1
for t in LMR_RED_CAP=2 VERIFY_MARGIN=0; do
	echo "$TG" | grep -qE "(^| )$t( |\$)" || { echo "[q307] [toggles] does not show $t"; tg_ok=0; }
done
echo "[q307] [toggles] at default: $([ "$tg_ok" = 1 ] && echo 'both gen 7.9 values shown' || echo 'MISSING values (above)')"
[ "$tg_ok" = 1 ] || ok=0
[ $ok = 1 ] || { echo "[q307] ☠️ a gate failed — no install (production stays g78pgo) — QUEUE 307 ABORTED"; exit 1; }
echo "[q307] ✅ every gate equal"

# ── 3 install, Cython, pinned bench ──────────────────────────────────────────────────────────────────────────────────────
stopped "the install"
cp "$NEW" "$PROD" && cmp -s "$NEW" "$PROD" || { echo "[q307] ☠️ install copy failed — restoring g78pgo"; cp "$G78" "$PROD"; exit 1; }
echo "[q307] $(date '+%H:%M') INSTALLED: production == g79pgo: bench [$(fp "$PROD" "")] · $(printf 'uci\nquit\n' | "$PROD" 2>/dev/null | grep -m1 '^id name')"
mkdir -p "$BK" && cp ChessAI.*.so "$BK"/ && echo "[q307] pre-7.9 .so backed up to $BK" || { echo "[q307] ☠️ .so backup failed — Cython not rebuilt (UCI is gen 7.9)"; exit 1; }
nice -n 5 bash "$R" build 2>&1 | grep -iE 'error|copying|FAILED' | tail -n 3 | show
ls ChessAI.*.so >/dev/null 2>&1 || { echo "[q307] ☠️ Cython build left no .so — restoring the pre-7.9 .so"; cp "$BK"/ChessAI.*.so .; exit 1; }
bash "$R" wac q307_fp V2_PRESET=shipped > "$W/cy_default.txt" 2>&1
bash "$R" wac q307_fp_78 V2_PRESET=shipped LMR_RED_CAP=0 VERIFY_MARGIN=16000 > "$W/cy_78.txt" 2>&1
bash "$R" wac q307_fp_v1 > "$W/cy_v1.txt" 2>&1
echo "[q307] $(date '+%H:%M') Cython build done — the sources are free to edit"
cyr() { grep -E '^SOLVED|^NODES|^EBF' "$1" | tr '\n' ' '; }
echo "[q307] Cython shipped [$(cyr "$W/cy_default.txt")] (want 254 / 29326311) · B off [$(cyr "$W/cy_78.txt")] (gen 7.8 249 / 36084605 / EBF 3.795) · v1 [$(cyr "$W/cy_v1.txt")] (250 / 35310778)"
grep -q 'Solved 254/300' "$W/cy_default.txt" && grep -q '^NODES: 29326311' "$W/cy_default.txt" || echo "[q307] ☠️ the Cython module's shipped fingerprint differs from the UCI binary's — tell the owner (games use the UCI binary)"
until ! held; do stopped "the pinned bench"; sleep 60; done
bench_one() {  # round, arm
	local out b
	case $2 in g79) b="$NEW" ;; g78) b="$G78" ;; esac
	out=$(printf 'bench\nquit\n' | taskset -c 5 "$b" 2>/dev/null | grep '^bench')
	echo "[q307]   r$1 $2 $out"
}
bt() { grep -E "^\[q307\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
bn() { grep -E "^\[q307\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $13}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
busy && echo "[q307] ☠️ another job is running — the pinned bench below is disturbed"
echo "[q307] $(date '+%H:%M') == pinned bench x11 on core 5, g79 / g78 alternating (ledger)"
for i in $(seq 1 11); do
	stopped "bench round $i"
	if [ $((i % 2)) = 1 ]; then o="g79 g78"; else o="g78 g79"; fi
	for x in $o; do bench_one $i $x; done
done
for x in g79 g78; do echo "[q307] median $x: $(bt $x | awk '{print $2}' | med) ms · nps $(bn $x | awk '{print $2}' | med) over $(bt $x | wc -l) runs"; done
echo "[q307] within-round g79 / g78: time median $(join <(bt g79) <(bt g78) | awk '{print $2 / $3}' | med) (g79 faster in $(join <(bt g79) <(bt g78) | awk '$2 < $3 {n++} END {print n + 0}') of 11) · nps median $(join <(bn g79) <(bn g78) | awk '{print $2 / $3}' | med) (bench nodes -18.7%)"
echo "[q307] $(date '+%H:%M') GEN 7.9 SHIPPED"
echo "[q307] $(date) QUEUE 307 DONE"
