#!/bin/bash
# 2026-12-16, queue #352: GEN 7.13 INSTALL = gen 7.12 + h1 as defaults: history hygiene (HIST_H1 7: gravity on every write
# and credit only when the bound improved, the capped linear bonus, aging per search) with the statScore re-fitted to the
# wider history scale (STATSCORE_OFFSET 422 -> 2952, STATSCORE_DIVISOR 683 -> 4779). Evidence: #349 (H +42.6, 95% +31.3 …
# +54.0; C at 40+0.4 +35.6, 95% +19.7 … +51.5; the judges +2.84 pp pooled, z +1.73). The owner's yes: 12-16 ~22:10.
# The sources are edited before this queue: the shipped preset sets the three after the gen 7.12 block (HIST_H1 is read after
# the preset, STATSCORE_OFFSET and STATSCORE_DIVISOR are read again after it, so HIST_H1=0,STATSCORE_OFFSET=422,
# STATSCORE_DIVISOR=683 restores gen 7.12); the [toggles] line already prints all three; the id reads gen 7.13.
#  1 waits for #350 (it plays the production binary) to end and the box to be quiet; production is g712pgo; the sources as
#    described; #351 is held by q351.pause (set here if missing) so its builds wait for the install; gaming.pause waited out.
#  2 PGO build chess_engine_uci_g713pgo (profile /mnt/e/chess_data/pgo_g713). GATES:
#    - default bench == 254 / 20,379,868 == the h1 binary with the three knobs (#349's h1);
#    - the three switches off == gen 7.12 253 / 21,484,635 == g712pgo default;
#    - each knob still overrides the preset: HIST_H1=0 == h1 binary + the two statScore values; STATSCORE_DIVISOR=683 ==
#      h1 binary + HIST_H1=7,STATSCORE_OFFSET=2952; STATSCORE_OFFSET=422 == h1 binary + HIST_H1=7,STATSCORE_DIVISOR=4779
#      (each != default);
#    - SCRATCH_REUSE=2, EVAL_MAT_CACHE=2 and an explicit EvalArm 1 == default; v1 250 / 35,310,775-778; the id;
#    - game12 d10: default == h1 binary + the three; the switches off == g712pgo default;
#    - the [toggles] line (Debug true) shows the three values.
#  3 INSTALL (backup = g712pgo, on disk), Cython rebuild (.so backed up to /mnt/e/chess_data/so_backup_g713) with WAC
#    fingerprints, the mirror test at the shipped preset (N=800, want 0; the eval is unchanged), then a pinned bench x11 on
#    core 5, g713 / g712 alternating (ledger: time AND nps). On success q351.pause is removed and #351 starts; on any
#    failure it stays (#351 would abort at its gate anyway: its h2 build carries the new defaults, production would not).
# Stop: touch /mnt/e/chess_data/q352.stop (between steps). Never edit this file, the binaries or the sources while it runs;
# the sources are free after "Cython build done".
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q352
P=/mnt/e/chess_data/pgo_g713
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G712="$ND/build_uci/chess_engine_uci_g712pgo"
H1B="$ND/build_uci/chess_engine_uci_h1"
NEW="$ND/build_uci/chess_engine_uci_g713pgo"
BK=/mnt/e/chess_data/so_backup_g713
L350=/mnt/e/chess_data/q350.log
LOG=/mnt/e/chess_data/q352.log
STOP=/mnt/e/chess_data/q352.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
Q351P=/mnt/e/chess_data/q351.pause
SE="$ND/search_engine.cpp"
UM="$ND/uci_main.cpp"
KS="HIST_H1=7,STATSCORE_OFFSET=2952,STATSCORE_DIVISOR=4779"
OFF="HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683"
WANT="solved 254/300 nodes 20379868"
G712FP="solved 253/300 nodes 21484635"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
show() { sed "s/^/[q352]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q352] $(date) stop file before $1 — QUEUE 352 DONE (q351.pause kept)"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_3(4[0-9]|50)" >/dev/null; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }

# ── 1 #350's end, production, the sources, #351 held ────────────────────────────────────────────────────────────────────
echo "[q352] $(date '+%m-%d %H:%M:%S') queued; waiting for #350 to end (DONE or ABORTED) and the box to be quiet"
[ -e "$Q351P" ] || { echo "q352 gen 7.13 install $(date)" > "$Q351P"; echo "[q352] q351.pause was missing: set"; }
until over 350 "$L350"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S')
echo "[q352] $START start"
# #351 cannot pass its "held before the builds" wait while q351.pause exists, and the pause was set before #350 ended
[ -e "$Q351P" ] || { echo "[q352] ☠️ q351.pause vanished — #351 may be building: QUEUE 352 ABORTED (nothing changed)"; exit 1; }
cmp -s "$PROD" "$G712" || { echo "[q352] ☠️ production is not g712pgo — QUEUE 352 ABORTED (nothing changed)"; exit 1; }
[ -x "$H1B" ] || { echo "[q352] ☠️ the h1 reference binary is missing — QUEUE 352 ABORTED (nothing changed)"; exit 1; }
src_ok=1
for l in "HIST_H1 = 7" "STATSCORE_OFFSET = 2952" "STATSCORE_DIVISOR = 4779"; do
	[ "$(grep -c "^ *Config::$l;\$" "$SE")" = 1 ] || { echo "[q352] source check: 'Config::$l;' not found exactly once"; src_ok=0; }
done
[ "$(grep -c 'Config::HIST_H1 = env_int("HIST_H1", Config::HIST_H1);' "$SE")" = 1 ] || { echo "[q352] source check: HIST_H1 is not read exactly once"; src_ok=0; }
for v in STATSCORE_OFFSET STATSCORE_DIVISOR; do
	[ "$(grep -c "Config::$v = env_int(\"$v\", Config::$v);" "$SE")" = 2 ] || { echo "[q352] source check: $v is not read twice (before and after the preset)"; src_ok=0; }
done
[ "$(grep -c 'say("id name AlphaUX (v2 gen 7.13)");' "$UM")" = 1 ] || { echo "[q352] source check: the gen 7.13 id is missing"; src_ok=0; }
[ "$src_ok" = 1 ] || { echo "[q352] ☠️ the sources are not the gen 7.13 edit — QUEUE 352 ABORTED (nothing changed)"; exit 1; }
[ -e "$GPAUSE" ] && echo "[q352] $(date '+%H:%M') gaming.pause present ⇒ the build waits"
until [ ! -e "$GPAUSE" ]; do stopped "the build"; sleep 60; done
busy && { echo "[q352] ☠️ another job is running — QUEUE 352 ABORTED (nothing changed)"; exit 1; }

# ── 2 build, gates ───────────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the build"
echo "[q352] $(date '+%H:%M') PGO build"
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_g713gen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_g713gen" name=a option.OwnBook=false st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_g713gen" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 7130 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_g713pgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 || { echo "[q352] ☠️ PGO use build failed — QUEUE 352 ABORTED (production untouched)"; grep -iE 'error' "$W/use.out" | head -8 | show; exit 1; }
else
	echo "[q352] ☠️ PGO gen build failed — QUEUE 352 ABORTED (production untouched)"; grep -iE 'error' "$W/gen.out" | head -8 | show; exit 1
fi
echo "[q352] $(date '+%H:%M') UCI build done; training: $(grep -E '^Games:' "$W/train.log" | tail -1)"
ok=1
a=$(fp "$NEW" ""); ks=$(fp "$H1B" "$KS"); off=$(fp "$NEW" "$OFF"); g12=$(fp "$G712" "")
sr=$(fp "$NEW" "SCRATCH_REUSE=2"); ev=$(fp "$NEW" "EVAL_MAT_CACHE=2")
ea=$(printf 'setoption name EvalArm value 1\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q352] g713pgo default [$a] (want 254 / 20379868) · h1 + the three [$ks] · SCRATCH_REUSE=2 [$sr] · EVAL_MAT_CACHE=2 [$ev] · explicit EvalArm 1 [$ea] (all == default)"
echo "[q352] g713pgo with the switches off [$off] == g712pgo default [$g12] (= gen 7.12, 253 / 21484635)"
[ "$a" = "$WANT" ] && [ "$ks" = "$a" ] && [ "$sr" = "$a" ] && [ "$ev" = "$a" ] && [ "$ea" = "$a" ] \
	&& [ "$off" = "$G712FP" ] && [ "$g12" = "$off" ] || ok=0
h0=$(fp "$NEW" "HIST_H1=0"); h0_ref=$(fp "$H1B" "STATSCORE_OFFSET=2952,STATSCORE_DIVISOR=4779")
d0=$(fp "$NEW" "STATSCORE_DIVISOR=683"); d0_ref=$(fp "$H1B" "HIST_H1=7,STATSCORE_OFFSET=2952")
o0=$(fp "$NEW" "STATSCORE_OFFSET=422"); o0_ref=$(fp "$H1B" "HIST_H1=7,STATSCORE_DIVISOR=4779")
echo "[q352] overrides live: HIST_H1=0 [$h0] == h1 + the statScore pair [$h0_ref] · STATSCORE_DIVISOR=683 [$d0] == h1 + HIST_H1, OFFSET [$d0_ref] · STATSCORE_OFFSET=422 [$o0] == h1 + HIST_H1, DIVISOR [$o0_ref] (all != default)"
for pr in "$h0|$h0_ref" "$d0|$d0_ref" "$o0|$o0_ref"; do
	x=${pr%%|*}; y=${pr#*|}
	[ -n "$x" ] && [ "$x" = "$y" ] && [ "$x" != "$a" ] || ok=0
done
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
ID=$(printf 'uci\nquit\n' | "$NEW" 2>/dev/null | grep -m1 '^id name')
echo "[q352] v1 [$v1] (250 / 35310775-778) · $ID"
echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' || ok=0
echo "$ID" | grep -qF 'AlphaUX (v2 gen 7.13)' || ok=0
ga=$(gfp "$NEW" ""); gk=$(gfp "$H1B" "$KS"); g0=$(gfp "$NEW" "$OFF"); gb=$(gfp "$G712" "")
echo "[q352] game12 d10: g713 default [$ga] == h1 + the three [$gk] · switches off [$g0] == g712 default [$gb]"
[ -n "$ga" ] && [ "$ga" = "$gk" ] && [ -n "$g0" ] && [ "$gb" = "$g0" ] && [ "$ga" != "$g0" ] || ok=0
TG=$(printf "setoption name Debug value true\nbench $G 1\nquit\n" | "$NEW" 2>&1 | grep -m1 '^\[toggles\]')
tg_ok=1
for t in HIST_H1=7 STATSCORE_OFFSET=2952 STATSCORE_DIVISOR=4779; do
	echo "$TG" | grep -qE "(^| )$t( |\$)" || { echo "[q352] [toggles] does not show $t"; tg_ok=0; }
done
echo "[q352] [toggles] at default: $([ "$tg_ok" = 1 ] && echo 'the gen 7.13 values shown' || echo 'MISSING values (above)')"
[ "$tg_ok" = 1 ] || ok=0
[ $ok = 1 ] || { echo "[q352] ☠️ a gate failed — no install (production stays g712pgo; q351.pause kept) — QUEUE 352 ABORTED"; exit 1; }
echo "[q352] ✅ every gate equal"

# ── 3 install, Cython, mirror test, pinned bench ─────────────────────────────────────────────────────────────────────────
stopped "the install"
cp "$NEW" "$PROD" && cmp -s "$NEW" "$PROD" || { echo "[q352] ☠️ install copy failed — restoring g712pgo"; cp "$G712" "$PROD"; exit 1; }
echo "[q352] $(date '+%H:%M') INSTALLED: production == g713pgo: bench [$(fp "$PROD" "")] · $(printf 'uci\nquit\n' | "$PROD" 2>/dev/null | grep -m1 '^id name')"
mkdir -p "$BK" && cp ChessAI.*.so "$BK"/ && echo "[q352] pre-7.13 .so backed up to $BK" || { echo "[q352] ☠️ .so backup failed — Cython not rebuilt (UCI is gen 7.13)"; exit 1; }
nice -n 5 bash "$R" build 2>&1 | grep -iE 'error|copying|FAILED' | tail -n 3 | show
ls ChessAI.*.so >/dev/null 2>&1 || { echo "[q352] ☠️ Cython build left no .so — restoring the pre-7.13 .so"; cp "$BK"/ChessAI.*.so .; exit 1; }
bash "$R" wac q352_fp V2_PRESET=shipped > "$W/cy_default.txt" 2>&1
bash "$R" wac q352_fp_712 V2_PRESET=shipped HIST_H1=0 STATSCORE_OFFSET=422 STATSCORE_DIVISOR=683 > "$W/cy_712.txt" 2>&1
bash "$R" wac q352_fp_v1 > "$W/cy_v1.txt" 2>&1
echo "[q352] $(date '+%H:%M') Cython build done — the sources are free to edit"
cyr() { grep -E '^SOLVED|^NODES|^EBF' "$1" | tr '\n' ' '; }
echo "[q352] Cython shipped [$(cyr "$W/cy_default.txt")] (want 254 / 20379868) · the switches off [$(cyr "$W/cy_712.txt")] (gen 7.12 253 / 21484635 / EBF 3.687) · v1 [$(cyr "$W/cy_v1.txt")] (250 / 35310778)"
grep -q 'Solved 254/300' "$W/cy_default.txt" && grep -q '^NODES: 20379868' "$W/cy_default.txt" || echo "[q352] ☠️ the Cython module's shipped fingerprint differs from the UCI binary's — tell the owner (games use the UCI binary)"
bash "$R" pyrun diagnostics/_eval_symmetry.py N=800 V2_PRESET=shipped > "$W/sym.txt" 2>&1
echo "[q352] mirror test at the shipped preset: corpus N=800 [$(grep -m1 -oE 'tested [0-9]+ +violations [0-9]+ \([0-9.]+%\)' "$W/sym.txt")] (want 0)"
until [ ! -e "$GPAUSE" ]; do stopped "the pinned bench"; sleep 60; done
bench_one() {  # round, arm
	local out b
	case $2 in g713) b="$NEW" ;; g712) b="$G712" ;; esac
	out=$(printf 'bench\nquit\n' | taskset -c 5 "$b" 2>/dev/null | grep '^bench')
	echo "[q352]   r$1 $2 $out"
}
bt() { grep -E "^\[q352\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
bn() { grep -E "^\[q352\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $13}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
busy && echo "[q352] ☠️ another job is running — the pinned bench below is disturbed"
echo "[q352] $(date '+%H:%M') == pinned bench x11 on core 5, g713 / g712 alternating (ledger)"
for i in $(seq 1 11); do
	stopped "bench round $i"
	if [ $((i % 2)) = 1 ]; then o="g713 g712"; else o="g712 g713"; fi
	for x in $o; do bench_one $i $x; done
done
for x in g713 g712; do echo "[q352] median $x: $(bt $x | awk '{print $2}' | med) ms · nps $(bn $x | awk '{print $2}' | med) over $(bt $x | wc -l) runs"; done
echo "[q352] within-round g713 / g712: time median $(join <(bt g713) <(bt g712) | awk '{print $2 / $3}' | med) (g713 faster in $(join <(bt g713) <(bt g712) | awk '$2 < $3 {n++} END {print n + 0}') of 11) · nps median $(join <(bn g713) <(bn g712) | awk '{print $2 / $3}' | med) (bench nodes 20.4 M vs 21.5 M: time is the comparable figure)"
echo "[q352] $(date '+%H:%M') GEN 7.13 SHIPPED"
rm -f "$Q351P" && echo "[q352] $(date '+%H:%M') q351.pause removed: #351 starts"
echo "[q352] $(date) QUEUE 352 DONE"
