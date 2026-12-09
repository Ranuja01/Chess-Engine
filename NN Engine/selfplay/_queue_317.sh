#!/bin/bash
# 2026-12-09 ~00:40, queue #317: GEN 7.11 = gen 7.10 + LMR_FRAC 2 + the block 1B tune (RFP_MARGIN 570, LMP_BASE 2,
# STATSCORE_OFFSET 422, HISTORY_BONUS_SCALE 109) as defaults. OWNER 12-09 ~00:30 (after #316: self-play +33.5 at 10+0.1,
# +32.8 at 40+0.4, SF18 + SF1.1 pooled +0.07 pp z +0.04, every ship clause met): "yes, ship it as gen 7.11".
# The sources were edited before this queue (nothing was building or running): the shipped preset sets the five after the
# gen 7.10 block; STATSCORE_OFFSET and LMP_BASE are read again after the preset (their first reads come before it), so
# LMR_FRAC=0,RFP_MARGIN=600,LMP_BASE=1,STATSCORE_OFFSET=0,HISTORY_BONUS_SCALE=100 restores gen 7.10; the id reads gen 7.11.
#  1 #316 ended DONE; production must be g710pgo; nothing else running; the sources as described; gaming.pause waited out.
#  2 PGO build chess_engine_uci_g711pgo (profile /mnt/e/chess_data/pgo_g711). GATES:
#    - default bench == 252 / 23,695,629 == s11pgo + the five knobs (#316's tuned arm; a ship shows the default bench CHANGE);
#    - the five at their old values == gen 7.10 254 / 29,326,268 == g710pgo default;
#    - each re-read is live through the Knobs option: STATSCORE_OFFSET=0 alone == s11pgo + the other four (and != default),
#      LMP_BASE=1 alone == s11pgo + the other four (and != default);
#    - SCRATCH_REUSE=2, EVAL_MAT_CACHE=2 and an explicit EvalArm 1 == default; v1 250 / 35,310,775-778; the id;
#    - game12 d10: default == s11pgo + the five; knobs off == g710pgo default (9/12 2,255,909);
#    - the [toggles] line (Debug true) shows LMR_FRAC=2 LMP_BASE=2 STATSCORE_OFFSET=422 HISTORY_BONUS_SCALE=109.
#  3 INSTALL (backup = g710pgo, already on disk), Cython rebuild (.so backed up to /mnt/e/chess_data/so_backup_g711) with WAC
#    fingerprints and EBF, the mirror test at the shipped preset (N=800, want 0; the eval is unchanged), then a pinned bench
#    x11 on core 5, g711 / g710 alternating (ledger: time AND nps). The pinned bench waits out gaming.pause.
# Stop: touch /mnt/e/chess_data/q317.stop (between steps). Never edit this file, the binaries or the sources while it runs;
# the sources are free after "Cython build done".
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q317
P=/mnt/e/chess_data/pgo_g711
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G710="$ND/build_uci/chess_engine_uci_g710pgo"
S11="$ND/build_uci/chess_engine_uci_s11pgo"
NEW="$ND/build_uci/chess_engine_uci_g711pgo"
BK=/mnt/e/chess_data/so_backup_g711
BLOG=/mnt/e/chess_data/q316.log
LOG=/mnt/e/chess_data/q317.log
STOP=/mnt/e/chess_data/q317.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
SE="$ND/search_engine.cpp"
UM="$ND/uci_main.cpp"
KS="LMR_FRAC=2,RFP_MARGIN=570,LMP_BASE=2,STATSCORE_OFFSET=422,HISTORY_BONUS_SCALE=109"
OFF="LMR_FRAC=0,RFP_MARGIN=600,LMP_BASE=1,STATSCORE_OFFSET=0,HISTORY_BONUS_SCALE=100"
NO_SO="LMR_FRAC=2,RFP_MARGIN=570,LMP_BASE=2,HISTORY_BONUS_SCALE=109"
NO_LB="LMR_FRAC=2,RFP_MARGIN=570,STATSCORE_OFFSET=422,HISTORY_BONUS_SCALE=109"
WANT="solved 252/300 nodes 23695629"
G710FP="solved 254/300 nodes 29326268"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
show() { sed "s/^/[q317]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q317] $(date) stop file before $1 — QUEUE 317 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_316" >/dev/null; }

# ── 1 #316's end, the machine, production and the sources as expected ──────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S')
echo "[q317] $START start"
grep -q 'QUEUE 316 DONE' "$BLOG" && ! pgrep -f "[_]queue_316" >/dev/null \
	|| { echo "[q317] ☠️ #316 has not ended DONE — QUEUE 317 ABORTED (nothing changed)"; exit 1; }
cmp -s "$PROD" "$G710" || { echo "[q317] ☠️ production is not g710pgo — QUEUE 317 ABORTED (nothing changed)"; exit 1; }
busy && { echo "[q317] ☠️ another job is running — QUEUE 317 ABORTED (nothing changed)"; exit 1; }
src_ok=1
for l in "LMR_FRAC = 2" "RFP_MARGIN = 570" "LMP_BASE = 2" "STATSCORE_OFFSET = 422" "HISTORY_BONUS_SCALE = 109"; do
	[ "$(grep -c "^ *Config::$l;\$" "$SE")" = 1 ] || { echo "[q317] source check: 'Config::$l;' not found exactly once"; src_ok=0; }
done
for v in STATSCORE_OFFSET LMP_BASE; do
	[ "$(grep -c "^ *Config::$v = env_int(\"$v\", Config::$v);\$" "$SE")" = 2 ] || { echo "[q317] source check: $v is not read twice"; src_ok=0; }
done
[ "$(grep -c 'say("id name AlphaUX (v2 gen 7.11)");' "$UM")" = 1 ] || { echo "[q317] source check: the gen 7.11 id is missing"; src_ok=0; }
[ "$src_ok" = 1 ] || { echo "[q317] ☠️ the sources are not the gen 7.11 edit — QUEUE 317 ABORTED (nothing changed)"; exit 1; }
[ -e "$GPAUSE" ] && echo "[q317] $(date '+%H:%M') gaming.pause present ⇒ the build waits"
until [ ! -e "$GPAUSE" ]; do stopped "the build"; sleep 60; done

# ── 2 build, gates ───────────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the build"
echo "[q317] $(date '+%H:%M') PGO build"
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_g711gen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_g711gen" name=a option.OwnBook=false st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_g711gen" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 7110 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_g711pgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 || { echo "[q317] ☠️ PGO use build failed — QUEUE 317 ABORTED (production untouched)"; grep -iE 'error' "$W/use.out" | head -8 | show; exit 1; }
else
	echo "[q317] ☠️ PGO gen build failed — QUEUE 317 ABORTED (production untouched)"; grep -iE 'error' "$W/gen.out" | head -8 | show; exit 1
fi
echo "[q317] $(date '+%H:%M') UCI build done; training: $(grep -E '^Games:' "$W/train.log" | tail -1)"
ok=1
a=$(fp "$NEW" ""); ks=$(fp "$S11" "$KS"); off=$(fp "$NEW" "$OFF"); g10=$(fp "$G710" "")
sr=$(fp "$NEW" "SCRATCH_REUSE=2"); ev=$(fp "$NEW" "EVAL_MAT_CACHE=2")
ea=$(printf 'setoption name EvalArm value 1\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q317] g711pgo default [$a] (want 252 / 23695629) · s11pgo + the five [$ks] · SCRATCH_REUSE=2 [$sr] · EVAL_MAT_CACHE=2 [$ev] · explicit EvalArm 1 [$ea] (all == default)"
echo "[q317] g711pgo with the five at their old values [$off] == g710pgo default [$g10] (= gen 7.10, 254 / 29326268)"
[ "$a" = "$WANT" ] && [ "$ks" = "$a" ] && [ "$sr" = "$a" ] && [ "$ev" = "$a" ] && [ "$ea" = "$a" ] \
	&& [ "$off" = "$G710FP" ] && [ "$g10" = "$off" ] || ok=0
so=$(fp "$NEW" "STATSCORE_OFFSET=0"); so_ref=$(fp "$S11" "$NO_SO")
lb=$(fp "$NEW" "LMP_BASE=1"); lb_ref=$(fp "$S11" "$NO_LB")
echo "[q317] re-reads live: STATSCORE_OFFSET=0 [$so] == s11pgo + the other four [$so_ref] · LMP_BASE=1 [$lb] == s11pgo + the other four [$lb_ref] (both != default)"
[ -n "$so" ] && [ "$so" = "$so_ref" ] && [ "$so" != "$a" ] && [ -n "$lb" ] && [ "$lb" = "$lb_ref" ] && [ "$lb" != "$a" ] || ok=0
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
ID=$(printf 'uci\nquit\n' | "$NEW" 2>/dev/null | grep -m1 '^id name')
echo "[q317] v1 [$v1] (250 / 35310775-778) · $ID"
echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' || ok=0
echo "$ID" | grep -qF 'AlphaUX (v2 gen 7.11)' || ok=0
ga=$(gfp "$NEW" ""); gk=$(gfp "$S11" "$KS"); g0=$(gfp "$NEW" "$OFF"); gb=$(gfp "$G710" "")
echo "[q317] game12 d10: g711 default [$ga] == s11pgo + the five [$gk] · knobs off [$g0] == g710 default [$gb] (9/12 2255909)"
[ -n "$ga" ] && [ "$ga" = "$gk" ] && [ "$g0" = "solved 9/12 nodes 2255909" ] && [ "$gb" = "$g0" ] || ok=0
TG=$(printf "setoption name Debug value true\nbench $G 1\nquit\n" | "$NEW" 2>&1 | grep -m1 '^\[toggles\]')
tg_ok=1
for t in LMR_FRAC=2 LMP_BASE=2 STATSCORE_OFFSET=422 HISTORY_BONUS_SCALE=109; do
	echo "$TG" | grep -qE "(^| )$t( |\$)" || { echo "[q317] [toggles] does not show $t"; tg_ok=0; }
done
echo "[q317] [toggles] at default: $([ "$tg_ok" = 1 ] && echo 'the gen 7.11 values shown' || echo 'MISSING values (above)')"
[ "$tg_ok" = 1 ] || ok=0
[ $ok = 1 ] || { echo "[q317] ☠️ a gate failed — no install (production stays g710pgo) — QUEUE 317 ABORTED"; exit 1; }
echo "[q317] ✅ every gate equal"

# ── 3 install, Cython, mirror test, pinned bench ─────────────────────────────────────────────────────────────────────────
stopped "the install"
cp "$NEW" "$PROD" && cmp -s "$NEW" "$PROD" || { echo "[q317] ☠️ install copy failed — restoring g710pgo"; cp "$G710" "$PROD"; exit 1; }
echo "[q317] $(date '+%H:%M') INSTALLED: production == g711pgo: bench [$(fp "$PROD" "")] · $(printf 'uci\nquit\n' | "$PROD" 2>/dev/null | grep -m1 '^id name')"
mkdir -p "$BK" && cp ChessAI.*.so "$BK"/ && echo "[q317] pre-7.11 .so backed up to $BK" || { echo "[q317] ☠️ .so backup failed — Cython not rebuilt (UCI is gen 7.11)"; exit 1; }
nice -n 5 bash "$R" build 2>&1 | grep -iE 'error|copying|FAILED' | tail -n 3 | show
ls ChessAI.*.so >/dev/null 2>&1 || { echo "[q317] ☠️ Cython build left no .so — restoring the pre-7.11 .so"; cp "$BK"/ChessAI.*.so .; exit 1; }
bash "$R" wac q317_fp V2_PRESET=shipped > "$W/cy_default.txt" 2>&1
bash "$R" wac q317_fp_710 V2_PRESET=shipped LMR_FRAC=0 RFP_MARGIN=600 LMP_BASE=1 STATSCORE_OFFSET=0 HISTORY_BONUS_SCALE=100 > "$W/cy_710.txt" 2>&1
bash "$R" wac q317_fp_v1 > "$W/cy_v1.txt" 2>&1
echo "[q317] $(date '+%H:%M') Cython build done — the sources are free to edit"
cyr() { grep -E '^SOLVED|^NODES|^EBF' "$1" | tr '\n' ' '; }
echo "[q317] Cython shipped [$(cyr "$W/cy_default.txt")] (want 252 / 23695629) · the five at old values [$(cyr "$W/cy_710.txt")] (gen 7.10 254 / 29326268 / EBF 3.735) · v1 [$(cyr "$W/cy_v1.txt")] (250 / 35310778)"
grep -q 'Solved 252/300' "$W/cy_default.txt" && grep -q '^NODES: 23695629' "$W/cy_default.txt" || echo "[q317] ☠️ the Cython module's shipped fingerprint differs from the UCI binary's — tell the owner (games use the UCI binary)"
bash "$R" pyrun diagnostics/_eval_symmetry.py N=800 V2_PRESET=shipped > "$W/sym.txt" 2>&1
echo "[q317] mirror test at the shipped preset: corpus N=800 [$(grep -m1 -oE 'tested [0-9]+ +violations [0-9]+ \([0-9.]+%\)' "$W/sym.txt")] (want 0)"
until [ ! -e "$GPAUSE" ]; do stopped "the pinned bench"; sleep 60; done
bench_one() {  # round, arm
	local out b
	case $2 in g711) b="$NEW" ;; g710) b="$G710" ;; esac
	out=$(printf 'bench\nquit\n' | taskset -c 5 "$b" 2>/dev/null | grep '^bench')
	echo "[q317]   r$1 $2 $out"
}
bt() { grep -E "^\[q317\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
bn() { grep -E "^\[q317\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $13}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
busy && echo "[q317] ☠️ another job is running — the pinned bench below is disturbed"
echo "[q317] $(date '+%H:%M') == pinned bench x11 on core 5, g711 / g710 alternating (ledger)"
for i in $(seq 1 11); do
	stopped "bench round $i"
	if [ $((i % 2)) = 1 ]; then o="g711 g710"; else o="g710 g711"; fi
	for x in $o; do bench_one $i $x; done
done
for x in g711 g710; do echo "[q317] median $x: $(bt $x | awk '{print $2}' | med) ms · nps $(bn $x | awk '{print $2}' | med) over $(bt $x | wc -l) runs"; done
echo "[q317] within-round g711 / g710: time median $(join <(bt g711) <(bt g710) | awk '{print $2 / $3}' | med) (g711 faster in $(join <(bt g711) <(bt g710) | awk '$2 < $3 {n++} END {print n + 0}') of 11) · nps median $(join <(bn g711) <(bn g710) | awk '{print $2 / $3}' | med) (bench nodes 23.7 M vs 29.3 M: time is the comparable figure)"
echo "[q317] $(date '+%H:%M') GEN 7.11 SHIPPED"
echo "[q317] $(date) QUEUE 317 DONE"
