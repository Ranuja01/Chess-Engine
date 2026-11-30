#!/bin/bash
# 2026-11-30 ~09:50, queue #310: GEN 7.10 = gen 7.9 + the lone-minor draw (POT_V2_CAP_LAST 1, POT_V2_WIN_LONEMINOR -64) as
# defaults. OWNER 11-30 (after #309's self-play read): "ship it on the hygiene bar if the judges pass".
# #309 on g79lmpgo: 868 games from lone-minor starts +9.6 (95% +3.2 … +16.0); UHO self-play 2,000 g +4.9 (95% -5.8 … +15.6),
# z +0.90 (not harmful); the outside judges (3 SF18 + 3 SF1.1 seeds, ctl and arm) decide: this queue runs ONLY if q309.log ends
# with "✅ the hygiene bar is MET" (self-play z > -1 AND pooled outside z > -1), otherwise it changes nothing.
# The sources were edited before this queue (nothing was building; #309's sources were free after its Cython build): the shipped
# preset sets POT_V2_CAP_LAST 1 and POT_V2_WIN_LONEMINOR -64 after the gen 7.9 block (both are read again later at start-up, so
# POT_V2_CAP_LAST=0,POT_V2_WIN_LONEMINOR=0 restores gen 7.9); the [toggles] dump already prints both; the id reads gen 7.10.
#  1 wait for #309 to end; its hygiene bar MET; production must be g79pgo; nothing else running; the sources as described;
#    the owner's gaming.pause waited out before the build.
#  2 PGO build chess_engine_uci_g710pgo (profile /mnt/e/chess_data/pgo_g710). GATES:
#    - default bench == 254 / 29,326,268 == g79lmpgo + the two knobs (#309's arm value; a ship shows the default bench CHANGE);
#    - POT_V2_CAP_LAST=0,POT_V2_WIN_LONEMINOR=0 == gen 7.9 254 / 29,326,311; SCRATCH_REUSE=2, EVAL_MAT_CACHE=2 and an explicit
#      EvalArm 1 == default;
#    - v1 250 / 35,310,775-778; the id; game12 d10 default == knobs off == g79pgo (9/12 2,255,909);
#    - the [toggles] line (Debug true) shows POT_V2_CAP_LAST=1 and POT_V2_WIN_LONEMINOR=-64;
#    - LIVE at default: game 57 move 90 at 3.5 s plays Kg2 and the final K+N vs K+P at d12 reads within ±30 cp.
#  3 INSTALL (backup = g79pgo, already on disk), Cython rebuild (.so backed up to /mnt/e/chess_data/so_backup_g710) with WAC
#    fingerprints and EBF, the mirror test at the shipped preset (N=800 + the 4,099 tablebase positions of the class, want 0),
#    then a pinned bench x11 on core 5, g710 / g79 alternating (ledger: time AND nps). The pinned bench waits out the evening
#    block and the owner's gaming.pause.
# Stop: touch /mnt/e/chess_data/q310.stop (between steps). Never edit this file, the binaries or the sources while it runs;
# the sources are free after "Cython build done".
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q310
W9=/mnt/e/chess_data/q309
P=/mnt/e/chess_data/pgo_g710
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G79="$ND/build_uci/chess_engine_uci_g79pgo"
LMB="$ND/build_uci/chess_engine_uci_g79lmpgo"
NEW="$ND/build_uci/chess_engine_uci_g710pgo"
BK=/mnt/e/chess_data/so_backup_g710
BLOG=/mnt/e/chess_data/q309.log
LOG=/mnt/e/chess_data/q310.log
STOP=/mnt/e/chess_data/q310.stop
GO=/mnt/e/chess_data/q310.go
GPAUSE=/mnt/e/chess_data/gaming.pause
SE="$ND/search_engine.cpp"
UM="$ND/uci_main.cpp"
KS="POT_V2_CAP_LAST=1,POT_V2_WIN_LONEMINOR=-64"
OFF="POT_V2_CAP_LAST=0,POT_V2_WIN_LONEMINOR=0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
show() { sed "s/^/[q310]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q310] $(date) stop file before $1 — QUEUE 310 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh|[_]queue_309" >/dev/null; }
held() { local n; n=$((10#$(date +%H%M))); [ -e "$GPAUSE" ] || { [ ! -e "$GO" ] && { [ $n -ge 2050 ] || [ $n -lt 15 ]; }; }; }

# ── 1 #309's verdict, the machine, production and the sources as expected ──────────────────────────────────────────────────
echo "[q310] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #309 (the lone-minor fix's judges) to end"
END=$(date -d 'tomorrow 11:00' +%s)
until grep -qE 'QUEUE 309 (DONE|ABORTED)' "$BLOG" 2>/dev/null; do
	stopped "the start"
	[ "$(date +%s)" -gt "$END" ] && { echo "[q310] ☠️ #309 has not ended by Tue 11:00 — QUEUE 310 ABORTED (nothing changed)"; exit 1; }
	sleep 60
done
sleep 20
for i in $(seq 1 30); do pgrep -f "[_]queue_309" >/dev/null || break; sleep 20; done
START=$(date '+%Y-%m-%d %H:%M:%S')
echo "[q310] $START #309 ended: $(grep -E 'hygiene bar' "$BLOG" | tail -1 | sed 's/^\[q309\] //')"
grep -q 'QUEUE 309 DONE' "$BLOG" && grep -q '✅ the hygiene bar is MET' "$BLOG" \
	|| { echo "[q310] #309 did not end with the hygiene bar MET ⇒ nothing ships; the sources still carry the gen 7.10 edit (revert it) — QUEUE 310 ABORTED (nothing changed)"; exit 1; }
cmp -s "$PROD" "$G79" || { echo "[q310] ☠️ production is not g79pgo — QUEUE 310 ABORTED (nothing changed)"; exit 1; }
busy && { echo "[q310] ☠️ another job is running — QUEUE 310 ABORTED (nothing changed)"; exit 1; }
src_ok=1
for l in "POT_V2_CAP_LAST = 1" "POT_V2_WIN_LONEMINOR = -64"; do
	[ "$(grep -c "^ *Config::$l;\$" "$SE")" = 1 ] || { echo "[q310] source check: 'Config::$l;' not found exactly once"; src_ok=0; }
done
[ "$(grep -c 'say("id name AlphaUX (v2 gen 7.10)");' "$UM")" = 1 ] || { echo "[q310] source check: the gen 7.10 id is missing"; src_ok=0; }
[ "$src_ok" = 1 ] || { echo "[q310] ☠️ the sources are not the gen 7.10 edit — QUEUE 310 ABORTED (nothing changed)"; exit 1; }
[ -e "$GPAUSE" ] && echo "[q310] $(date '+%H:%M') gaming.pause present ⇒ the build waits"
until [ ! -e "$GPAUSE" ]; do stopped "the build"; sleep 60; done

# ── 2 build, gates ───────────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the build"
echo "[q310] $(date '+%H:%M') PGO build"
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_g710gen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_g710gen" name=a option.OwnBook=false st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_g710gen" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 7100 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_g710pgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 || { echo "[q310] ☠️ PGO use build failed — QUEUE 310 ABORTED (production untouched)"; grep -iE 'error' "$W/use.out" | head -8 | show; exit 1; }
else
	echo "[q310] ☠️ PGO gen build failed — QUEUE 310 ABORTED (production untouched)"; grep -iE 'error' "$W/gen.out" | head -8 | show; exit 1
fi
echo "[q310] $(date '+%H:%M') UCI build done; training: $(grep -E '^Games:' "$W/train.log" | tail -1)"
ok=1
a=$(fp "$NEW" ""); ks=$(fp "$LMB" "$KS"); off=$(fp "$NEW" "$OFF"); g9=$(fp "$G79" ""); sr=$(fp "$NEW" "SCRATCH_REUSE=2"); ev=$(fp "$NEW" "EVAL_MAT_CACHE=2")
ea=$(printf 'setoption name EvalArm value 1\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q310] g710pgo default [$a] (want 254 / 29326268) · g79lmpgo + the knobs [$ks] · SCRATCH_REUSE=2 check [$sr] · EVAL_MAT_CACHE=2 [$ev] · explicit EvalArm 1 [$ea] (all == default)"
echo "[q310] g710pgo with the knobs off [$off] == g79pgo default [$g9] (= gen 7.9, 254 / 29326311)"
[ "$a" = "solved 254/300 nodes 29326268" ] && [ "$ks" = "$a" ] && [ "$sr" = "$a" ] && [ "$ev" = "$a" ] && [ "$ea" = "$a" ] \
	&& [ "$off" = "solved 254/300 nodes 29326311" ] && [ "$g9" = "$off" ] || ok=0
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
ID=$(printf 'uci\nquit\n' | "$NEW" 2>/dev/null | grep -m1 '^id name')
echo "[q310] v1 [$v1] (250 / 35310775-778) · $ID"
echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' || ok=0
echo "$ID" | grep -qF 'AlphaUX (v2 gen 7.10)' || ok=0
ga=$(gfp "$NEW" ""); g0=$(gfp "$NEW" "$OFF"); gb=$(gfp "$G79" "")
echo "[q310] game12 d10: g710 default [$ga] · knobs off [$g0] · g79 default [$gb] (all 9/12 2255909)"
[ "$ga" = "solved 9/12 nodes 2255909" ] && [ "$g0" = "$ga" ] && [ "$gb" = "$ga" ] || ok=0
TG=$(printf "setoption name Debug value true\nbench $G 1\nquit\n" | "$NEW" 2>&1 | grep -m1 '^\[toggles\]')
tg_ok=1
for t in POT_V2_CAP_LAST=1 POT_V2_WIN_LONEMINOR=-64; do
	echo "$TG" | grep -qE "(^| )$t( |\$)" || { echo "[q310] [toggles] does not show $t"; tg_ok=0; }
done
echo "[q310] [toggles] at default: $([ "$tg_ok" = 1 ] && echo 'both gen 7.10 values shown' || echo 'MISSING values (above)')"
[ "$tg_ok" = 1 ] || ok=0
bash "$R" pyrun "$W9/g57_search.py" BIN="$NEW" TIMES=3500 MOVES=90 TAG=g710 > "$W/g57_live.txt" 2>&1
show < "$W/g57_live.txt"
M90=$(grep -E '^ *90\.' "$W/g57_live.txt" | grep -oE '3\.5s: [^ ]+' | head -1)
FCP=$(grep -E '^ *final ' "$W/g57_live.txt" | grep -oE 'cp -?[0-9]+' | head -1 | awk '{print $2}')
echo "[q310] LIVE at default: game 57 move 90 [$M90] (want Kg2) · final K+N vs K+P at d12 [cp ${FCP:-?}] (want within ±30)"
[ "$M90" = "3.5s: Kg2" ] && [ -n "$FCP" ] && [ "$FCP" -ge -30 ] && [ "$FCP" -le 30 ] || ok=0
[ $ok = 1 ] || { echo "[q310] ☠️ a gate failed — no install (production stays g79pgo) — QUEUE 310 ABORTED"; exit 1; }
echo "[q310] ✅ every gate equal"

# ── 3 install, Cython, mirror test, pinned bench ─────────────────────────────────────────────────────────────────────────
stopped "the install"
cp "$NEW" "$PROD" && cmp -s "$NEW" "$PROD" || { echo "[q310] ☠️ install copy failed — restoring g79pgo"; cp "$G79" "$PROD"; exit 1; }
echo "[q310] $(date '+%H:%M') INSTALLED: production == g710pgo: bench [$(fp "$PROD" "")] · $(printf 'uci\nquit\n' | "$PROD" 2>/dev/null | grep -m1 '^id name')"
mkdir -p "$BK" && cp ChessAI.*.so "$BK"/ && echo "[q310] pre-7.10 .so backed up to $BK" || { echo "[q310] ☠️ .so backup failed — Cython not rebuilt (UCI is gen 7.10)"; exit 1; }
nice -n 5 bash "$R" build 2>&1 | grep -iE 'error|copying|FAILED' | tail -n 3 | show
ls ChessAI.*.so >/dev/null 2>&1 || { echo "[q310] ☠️ Cython build left no .so — restoring the pre-7.10 .so"; cp "$BK"/ChessAI.*.so .; exit 1; }
bash "$R" wac q310_fp V2_PRESET=shipped > "$W/cy_default.txt" 2>&1
bash "$R" wac q310_fp_79 V2_PRESET=shipped POT_V2_CAP_LAST=0 POT_V2_WIN_LONEMINOR=0 > "$W/cy_79.txt" 2>&1
bash "$R" wac q310_fp_v1 > "$W/cy_v1.txt" 2>&1
echo "[q310] $(date '+%H:%M') Cython build done — the sources are free to edit"
cyr() { grep -E '^SOLVED|^NODES|^EBF' "$1" | tr '\n' ' '; }
echo "[q310] Cython shipped [$(cyr "$W/cy_default.txt")] (want 254 / 29326268) · knobs off [$(cyr "$W/cy_79.txt")] (gen 7.9 254 / 29326311 / EBF 3.735) · v1 [$(cyr "$W/cy_v1.txt")] (250 / 35310778)"
grep -q 'Solved 254/300' "$W/cy_default.txt" && grep -q '^NODES: 29326268' "$W/cy_default.txt" || echo "[q310] ☠️ the Cython module's shipped fingerprint differs from the UCI binary's — tell the owner (games use the UCI binary)"
bash "$R" pyrun diagnostics/_eval_symmetry.py N=800 V2_PRESET=shipped > "$W/sym.txt" 2>&1
bash "$R" pyrun diagnostics/_eval_symmetry.py N=5000 IN="$W9/lm_class.csv" V2_PRESET=shipped > "$W/sym_tb.txt" 2>&1
echo "[q310] mirror test at the shipped preset: corpus N=800 [$(grep -m1 -oE 'tested [0-9]+ +violations [0-9]+ \([0-9.]+%\)' "$W/sym.txt")] · the class (tablebase positions) [$(grep -m1 -oE 'tested [0-9]+ +violations [0-9]+ \([0-9.]+%\)' "$W/sym_tb.txt")] (want 0)"
until ! held; do stopped "the pinned bench"; sleep 60; done
bench_one() {  # round, arm
	local out b
	case $2 in g710) b="$NEW" ;; g79) b="$G79" ;; esac
	out=$(printf 'bench\nquit\n' | taskset -c 5 "$b" 2>/dev/null | grep '^bench')
	echo "[q310]   r$1 $2 $out"
}
bt() { grep -E "^\[q310\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
bn() { grep -E "^\[q310\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $13}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
busy && echo "[q310] ☠️ another job is running — the pinned bench below is disturbed"
echo "[q310] $(date '+%H:%M') == pinned bench x11 on core 5, g710 / g79 alternating (ledger)"
for i in $(seq 1 11); do
	stopped "bench round $i"
	if [ $((i % 2)) = 1 ]; then o="g710 g79"; else o="g79 g710"; fi
	for x in $o; do bench_one $i $x; done
done
for x in g710 g79; do echo "[q310] median $x: $(bt $x | awk '{print $2}' | med) ms · nps $(bn $x | awk '{print $2}' | med) over $(bt $x | wc -l) runs"; done
echo "[q310] within-round g710 / g79: time median $(join <(bt g710) <(bt g79) | awk '{print $2 / $3}' | med) (g710 faster in $(join <(bt g710) <(bt g79) | awk '$2 < $3 {n++} END {print n + 0}') of 11) · nps median $(join <(bn g710) <(bn g79) | awk '{print $2 / $3}' | med) (bench nodes -43 of 29.3 M)"
echo "[q310] $(date '+%H:%M') GEN 7.10 SHIPPED"
echo "[q310] $(date) QUEUE 310 DONE"
