#!/bin/bash
# 2026-12-12, queue #344: GEN 7.12 INSTALL = gen 7.11 + "coie" as defaults: reverse futility by improving
# (RFP_IMPROVING_PCT 100, SV2_NODE_EVAL_ALL 1) with correction history at the node-entry eval and not at the stand-pat
# (CORR2 1, CORR2_QS 0, CORR2_WP 350, CORR2_WN 400, CORR2_LEARN 7, CORR2_CUT_PCT 40). Evidence: #341 (A +22.1, 95% +10.7 …
# +33.5; C at 40+0.4 +13.9, 95% -1.7 … +29.6; the judges in q341.log). LAUNCH ONLY AFTER THE OWNER'S YES.
# The sources are edited before this queue: the shipped preset sets the eight after the gen 7.11 block (all eight are read
# after the preset, so RFP_IMPROVING_PCT=0,SV2_NODE_EVAL_ALL=0,CORR2=0 restores gen 7.11); the [toggles] line prints them;
# the id reads gen 7.12.
#  1 #341 ended DONE; production is g711pgo; the sources as described; the block 2 tune (#326, run b2_r1 or b2_r2, on its own
#    copy g711pgo, which the install does not touch) is HELD for this queue (b2_rN.pause, lifted on any exit);
#    gaming.pause waited out.
#  2 PGO build chess_engine_uci_g712pgo (profile /mnt/e/chess_data/pgo_g712). GATES:
#    - default bench == 253 / 21,484,635 == corrl + the eight (#341's coie; a ship shows the default bench CHANGE);
#    - the three switches off == gen 7.11 252 / 23,695,629 == g711pgo default;
#    - each knob still overrides the preset: CORR2=0 == corrl + ie; RFP_IMPROVING_PCT=0 == corrl + the other seven;
#      CORR2_LEARN=0 == corrl + the other seven (each != default);
#    - SCRATCH_REUSE=2, EVAL_MAT_CACHE=2 and an explicit EvalArm 1 == default; v1 250 / 35,310,775-778; the id;
#    - game12 d10: default == corrl + the eight; the switches off == g711pgo default;
#    - the [toggles] line (Debug true) shows the eight values.
#  3 INSTALL (backup = g711pgo, on disk), Cython rebuild (.so backed up to /mnt/e/chess_data/so_backup_g712) with WAC
#    fingerprints, the mirror test at the shipped preset (N=800, want 0; the eval is unchanged), then a pinned bench x11 on
#    core 5, g712 / g711 alternating (ledger: time AND nps). The pinned bench waits out gaming.pause.
# Stop: touch /mnt/e/chess_data/q344.stop (between steps). Never edit this file, the binaries or the sources while it runs;
# the sources are free after "Cython build done".
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q344
P=/mnt/e/chess_data/pgo_g712
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G711="$ND/build_uci/chess_engine_uci_g711pgo"
CORRL="$ND/build_uci/chess_engine_uci_corrl"
NEW="$ND/build_uci/chess_engine_uci_g712pgo"
BK=/mnt/e/chess_data/so_backup_g712
BLOG=/mnt/e/chess_data/q341.log
TLOG=/mnt/e/chess_data/q326.log
LOG=/mnt/e/chess_data/q344.log
STOP=/mnt/e/chess_data/q344.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
SE="$ND/search_engine.cpp"
UM="$ND/uci_main.cpp"
KS="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1,CORR2=1,CORR2_QS=0,CORR2_WP=350,CORR2_WN=400,CORR2_LEARN=7,CORR2_CUT_PCT=40"
OFF="RFP_IMPROVING_PCT=0,SV2_NODE_EVAL_ALL=0,CORR2=0"
IE="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1"
NO_IMP="SV2_NODE_EVAL_ALL=1,CORR2=1,CORR2_QS=0,CORR2_WP=350,CORR2_WN=400,CORR2_LEARN=7,CORR2_CUT_PCT=40"
NO_LEARN="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1,CORR2=1,CORR2_QS=0,CORR2_WP=350,CORR2_WN=400,CORR2_CUT_PCT=40"
WANT="solved 253/300 nodes 21484635"
G711FP="solved 252/300 nodes 23695629"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
show() { sed "s/^/[q344]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q344] $(date) stop file before $1 — QUEUE 344 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
# the held tune's driver (spsa_uci.py) stays alive while held, so it is not "busy"; its games are
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh|[_]queue_341|[_]queue_34[2-3]" >/dev/null; }

# ── 1 #341's end, production, the sources; hold the tune ─────────────────────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S')
echo "[q344] $START start"
grep -q 'QUEUE 341 DONE' "$BLOG" && ! pgrep -f "[_]queue_341" >/dev/null \
	|| { echo "[q344] ☠️ #341 has not ended DONE — QUEUE 344 ABORTED (nothing changed)"; exit 1; }
cmp -s "$PROD" "$G711" || { echo "[q344] ☠️ production is not g711pgo — QUEUE 344 ABORTED (nothing changed)"; exit 1; }
src_ok=1
for l in "RFP_IMPROVING_PCT = 100" "SV2_NODE_EVAL_ALL = 1" "CORR2 = 1" "CORR2_QS = 0" "CORR2_WP = 350" "CORR2_WN = 400" "CORR2_LEARN = 7" "CORR2_CUT_PCT = 40"; do
	[ "$(grep -c "^ *Config::$l;\$" "$SE")" = 1 ] || { echo "[q344] source check: 'Config::$l;' not found exactly once"; src_ok=0; }
done
for v in RFP_IMPROVING_PCT SV2_NODE_EVAL_ALL CORR2 CORR2_QS CORR2_WP CORR2_WN CORR2_LEARN CORR2_CUT_PCT; do
	[ "$(grep -c "Config::$v = env_int(\"$v\", Config::$v);" "$SE")" = 1 ] || { echo "[q344] source check: $v is not read exactly once"; src_ok=0; }
done
[ "$(grep -c 'say("id name AlphaUX (v2 gen 7.12)");' "$UM")" = 1 ] || { echo "[q344] source check: the gen 7.12 id is missing"; src_ok=0; }
[ "$src_ok" = 1 ] || { echo "[q344] ☠️ the sources are not the gen 7.12 edit — QUEUE 344 ABORTED (nothing changed)"; exit 1; }
TT=$(grep -oE 'run b2_r[12] \(seed' "$TLOG" | tail -1 | awk '{print $2}')
TPAUSE=/mnt/e/chess_data/$TT.pause
if [ -z "$TT" ] || [ -e "$TPAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	echo "[q344] no tune to hold ('$TT'), or its pause file already exists: touching no pause file"
else
	trap 'rm -f "$TPAUSE"; echo "[q344] $(date "+%m-%d %H:%M") tune pause lifted ($TT)"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q344 gen 7.12 install $(date)" > "$TPAUSE"
	held=0
	for i in $(seq 1 120); do
		tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && { held=1; break; }
		[ -e "$GPAUSE" ] && tail -n 3 "$TLOG" | grep -q "held by gaming.pause" && { held=1; break; }
		sleep 5
	done
	[ $held = 1 ] || { echo "[q344] ☠️ the tune did not report the hold — QUEUE 344 ABORTED"; exit 1; }
	echo "[q344] $(date '+%m-%d %H:%M') tune held ($TT)"
	sleep 20   # the held tune's fastchess exits before anything else is checked
fi
[ -e "$GPAUSE" ] && echo "[q344] $(date '+%H:%M') gaming.pause present ⇒ the build waits"
until [ ! -e "$GPAUSE" ]; do stopped "the build"; sleep 60; done
busy && { echo "[q344] ☠️ another job is running (with the tune held) — QUEUE 344 ABORTED (nothing changed)"; exit 1; }

# ── 2 build, gates ───────────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the build"
echo "[q344] $(date '+%H:%M') PGO build"
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_g712gen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_g712gen" name=a option.OwnBook=false st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_g712gen" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 7120 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_g712pgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 || { echo "[q344] ☠️ PGO use build failed — QUEUE 344 ABORTED (production untouched)"; grep -iE 'error' "$W/use.out" | head -8 | show; exit 1; }
else
	echo "[q344] ☠️ PGO gen build failed — QUEUE 344 ABORTED (production untouched)"; grep -iE 'error' "$W/gen.out" | head -8 | show; exit 1
fi
echo "[q344] $(date '+%H:%M') UCI build done; training: $(grep -E '^Games:' "$W/train.log" | tail -1)"
ok=1
a=$(fp "$NEW" ""); ks=$(fp "$CORRL" "$KS"); off=$(fp "$NEW" "$OFF"); g11=$(fp "$G711" "")
sr=$(fp "$NEW" "SCRATCH_REUSE=2"); ev=$(fp "$NEW" "EVAL_MAT_CACHE=2")
ea=$(printf 'setoption name EvalArm value 1\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q344] g712pgo default [$a] (want 253 / 21484635) · corrl + the eight [$ks] · SCRATCH_REUSE=2 [$sr] · EVAL_MAT_CACHE=2 [$ev] · explicit EvalArm 1 [$ea] (all == default)"
echo "[q344] g712pgo with the switches off [$off] == g711pgo default [$g11] (= gen 7.11, 252 / 23695629)"
[ "$a" = "$WANT" ] && [ "$ks" = "$a" ] && [ "$sr" = "$a" ] && [ "$ev" = "$a" ] && [ "$ea" = "$a" ] \
	&& [ "$off" = "$G711FP" ] && [ "$g11" = "$off" ] || ok=0
c0=$(fp "$NEW" "CORR2=0"); c0_ref=$(fp "$CORRL" "$IE")
i0=$(fp "$NEW" "RFP_IMPROVING_PCT=0"); i0_ref=$(fp "$CORRL" "$NO_IMP")
l0=$(fp "$NEW" "CORR2_LEARN=0"); l0_ref=$(fp "$CORRL" "$NO_LEARN")
echo "[q344] overrides live: CORR2=0 [$c0] == corrl + ie [$c0_ref] · RFP_IMPROVING_PCT=0 [$i0] == corrl + the other seven [$i0_ref] · CORR2_LEARN=0 [$l0] == corrl + the other seven [$l0_ref] (all != default)"
for pr in "$c0|$c0_ref" "$i0|$i0_ref" "$l0|$l0_ref"; do
	x=${pr%%|*}; y=${pr#*|}
	[ -n "$x" ] && [ "$x" = "$y" ] && [ "$x" != "$a" ] || ok=0
done
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
ID=$(printf 'uci\nquit\n' | "$NEW" 2>/dev/null | grep -m1 '^id name')
echo "[q344] v1 [$v1] (250 / 35310775-778) · $ID"
echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' || ok=0
echo "$ID" | grep -qF 'AlphaUX (v2 gen 7.12)' || ok=0
ga=$(gfp "$NEW" ""); gk=$(gfp "$CORRL" "$KS"); g0=$(gfp "$NEW" "$OFF"); gb=$(gfp "$G711" "")
echo "[q344] game12 d10: g712 default [$ga] == corrl + the eight [$gk] · switches off [$g0] == g711 default [$gb]"
[ -n "$ga" ] && [ "$ga" = "$gk" ] && [ -n "$g0" ] && [ "$gb" = "$g0" ] && [ "$ga" != "$g0" ] || ok=0
TG=$(printf "setoption name Debug value true\nbench $G 1\nquit\n" | "$NEW" 2>&1 | grep -m1 '^\[toggles\]')
tg_ok=1
for t in RFP_IMPROVING_PCT=100 SV2_NODE_EVAL_ALL=1 CORR2=1 CORR2_QS=0 CORR2_WP=350 CORR2_WN=400 CORR2_LEARN=7 CORR2_CUT_PCT=40; do
	echo "$TG" | grep -qE "(^| )$t( |\$)" || { echo "[q344] [toggles] does not show $t"; tg_ok=0; }
done
echo "[q344] [toggles] at default: $([ "$tg_ok" = 1 ] && echo 'the gen 7.12 values shown' || echo 'MISSING values (above)')"
[ "$tg_ok" = 1 ] || ok=0
[ $ok = 1 ] || { echo "[q344] ☠️ a gate failed — no install (production stays g711pgo) — QUEUE 344 ABORTED"; exit 1; }
echo "[q344] ✅ every gate equal"

# ── 3 install, Cython, mirror test, pinned bench ─────────────────────────────────────────────────────────────────────────
stopped "the install"
cp "$NEW" "$PROD" && cmp -s "$NEW" "$PROD" || { echo "[q344] ☠️ install copy failed — restoring g711pgo"; cp "$G711" "$PROD"; exit 1; }
echo "[q344] $(date '+%H:%M') INSTALLED: production == g712pgo: bench [$(fp "$PROD" "")] · $(printf 'uci\nquit\n' | "$PROD" 2>/dev/null | grep -m1 '^id name')"
mkdir -p "$BK" && cp ChessAI.*.so "$BK"/ && echo "[q344] pre-7.12 .so backed up to $BK" || { echo "[q344] ☠️ .so backup failed — Cython not rebuilt (UCI is gen 7.12)"; exit 1; }
nice -n 5 bash "$R" build 2>&1 | grep -iE 'error|copying|FAILED' | tail -n 3 | show
ls ChessAI.*.so >/dev/null 2>&1 || { echo "[q344] ☠️ Cython build left no .so — restoring the pre-7.12 .so"; cp "$BK"/ChessAI.*.so .; exit 1; }
bash "$R" wac q344_fp V2_PRESET=shipped > "$W/cy_default.txt" 2>&1
bash "$R" wac q344_fp_711 V2_PRESET=shipped RFP_IMPROVING_PCT=0 SV2_NODE_EVAL_ALL=0 CORR2=0 > "$W/cy_711.txt" 2>&1
bash "$R" wac q344_fp_v1 > "$W/cy_v1.txt" 2>&1
echo "[q344] $(date '+%H:%M') Cython build done — the sources are free to edit"
cyr() { grep -E '^SOLVED|^NODES|^EBF' "$1" | tr '\n' ' '; }
echo "[q344] Cython shipped [$(cyr "$W/cy_default.txt")] (want 253 / 21484635) · the switches off [$(cyr "$W/cy_711.txt")] (gen 7.11 252 / 23695629 / EBF 3.708) · v1 [$(cyr "$W/cy_v1.txt")] (250 / 35310778)"
grep -q 'Solved 253/300' "$W/cy_default.txt" && grep -q '^NODES: 21484635' "$W/cy_default.txt" || echo "[q344] ☠️ the Cython module's shipped fingerprint differs from the UCI binary's — tell the owner (games use the UCI binary)"
bash "$R" pyrun diagnostics/_eval_symmetry.py N=800 V2_PRESET=shipped > "$W/sym.txt" 2>&1
echo "[q344] mirror test at the shipped preset: corpus N=800 [$(grep -m1 -oE 'tested [0-9]+ +violations [0-9]+ \([0-9.]+%\)' "$W/sym.txt")] (want 0)"
until [ ! -e "$GPAUSE" ]; do stopped "the pinned bench"; sleep 60; done
bench_one() {  # round, arm
	local out b
	case $2 in g712) b="$NEW" ;; g711) b="$G711" ;; esac
	out=$(printf 'bench\nquit\n' | taskset -c 5 "$b" 2>/dev/null | grep '^bench')
	echo "[q344]   r$1 $2 $out"
}
bt() { grep -E "^\[q344\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
bn() { grep -E "^\[q344\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $13}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
busy && echo "[q344] ☠️ another job is running — the pinned bench below is disturbed"
echo "[q344] $(date '+%H:%M') == pinned bench x11 on core 5, g712 / g711 alternating (ledger)"
for i in $(seq 1 11); do
	stopped "bench round $i"
	if [ $((i % 2)) = 1 ]; then o="g712 g711"; else o="g711 g712"; fi
	for x in $o; do bench_one $i $x; done
done
for x in g712 g711; do echo "[q344] median $x: $(bt $x | awk '{print $2}' | med) ms · nps $(bn $x | awk '{print $2}' | med) over $(bt $x | wc -l) runs"; done
echo "[q344] within-round g712 / g711: time median $(join <(bt g712) <(bt g711) | awk '{print $2 / $3}' | med) (g712 faster in $(join <(bt g712) <(bt g711) | awk '$2 < $3 {n++} END {print n + 0}') of 11) · nps median $(join <(bn g712) <(bn g711) | awk '{print $2 / $3}' | med) (bench nodes 21.5 M vs 23.7 M: time is the comparable figure)"
echo "[q344] $(date '+%H:%M') GEN 7.12 SHIPPED"
echo "[q344] $(date) QUEUE 344 DONE"
