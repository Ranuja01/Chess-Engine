#!/bin/bash
# 2026-12-09 ~12:30 (written while #318 leg C ran and #319 waited; nothing here was read from an F1 run),
# queue #320: F1 BUILD, VERIFY AND SPEED (no games). S4 option 5 (S4-NODE-EVAL-AUDIT §7 / §9b): FUTILITY_PARENT = futility
# decided on the node's own eval before the move is made (sv2::futility_before_make), a speed item. Owner 12-09: "optimize" —
# so the build runs in the first box gap rather than after #319: #319 held by the evening block (or done), #318 done, nobody
# gaming, and early enough to finish before the hold lifts (start by 23:15 on the evening block; 20:00 on a weekend day).
#  1 verify build (-DSV2_PRUNE_VERIFY, not PGO): default bench == 252 / 23,695,629 (F1 off changes nothing); then every
#    pre-make prune is also made and scored the normal way: "unreached" (the normal path never got to its futility test:
#    an eligibility or guard the pre-make test missed) must be 0 at FUTILITY_PARENT 1000, 1000 + the null gate (the
#    node's eval at PV nodes too) and 1 (the most prunes); "kept" = the child-eval test would have kept the move.
#  2 PGO build chess_engine_uci_f1pgo (profile /mnt/e/chess_data/pgo_f1, trained with F1 on in one engine and off in the
#    other); gates: default == 252 / 23,695,629; F1 differs; v1 250 / 35,310,775-778.
#  3 pinned bench x11 on core 5, alternating: f1pgo + FUTILITY_PARENT=1000 · f1pgo default · g711pgo (layout check).
#  4 the equal-work ladder (node-limited) f1 vs ctl on f1pgo — only if it still ends before 23:55.
# REGISTERED (before any F1 run): unreached 0 at every setting; kept / checked ≤ 1% at +1000 (12-02 probe: 0.18% of the
#   parent test's predictions); both builds bench the production fingerprint at default; F1 bench nodes −0 … −8% (the
#   node counter counts evals), solved within ±2; pinned bench time F1 / ctl 0.93 … 0.99, centre 0.96; ladder WAC within
#   ±2 and STS within ±15 per budget.
# Games are not here: they wait for #319's verdict (F1's base is gen 7.11, or gen 7.12 if N1 ships).
# Stop: touch /mnt/e/chess_data/q320.stop. Never edit this file while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q320
P=/mnt/e/chess_data/pgo_f1
G711="$ND/build_uci/chess_engine_uci_g711pgo"
VER="$ND/build_uci/chess_engine_uci_f1v"
NEW="$ND/build_uci/chess_engine_uci_f1pgo"
L318=/mnt/e/chess_data/q318.log
L319=/mnt/e/chess_data/q319.log
LOG=/mnt/e/chess_data/q320.log
STOP=/mnt/e/chess_data/q320.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
DEF="solved 252/300 nodes 23695629"
F1="FUTILITY_PARENT=1000"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
show() { sed "s/^/[q320]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q320] $(date) stop file before $1 — QUEUE 320 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
mins() { echo $(( 10#$(date +%H) * 60 + 10#$(date +%M) )); }
games_running() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[b]uild_uci.sh|[s]psa_uci.py" >/dev/null; }
# A gap: #318 over; #319 over, or past its start and held with time to spare before the hold lifts; nothing running; no gaming.
gap() {
	local m d
	grep -qE 'QUEUE 318 (DONE|ABORTED)' "$L318" 2>/dev/null && ! pgrep -f "[_]queue_318" >/dev/null || return 1
	[ -e "$GPAUSE" ] && return 1
	games_running && return 1
	if grep -qE 'QUEUE 319 (DONE|ABORTED)' "$L319" 2>/dev/null && ! pgrep -f "[_]queue_319" >/dev/null; then return 0; fi
	grep -q 'leg A: ng vs ctl' "$L319" 2>/dev/null && tail -n 1 "$L319" | grep -q ' held' || return 1
	m=$(mins); d=$(date +%u)
	[ $m -ge 1252 ] && [ $m -le 1395 ] && return 0                         # the evening block, starting by 23:15
	[ $d -ge 6 ] && [ $m -ge 545 ] && [ $m -le 1200 ] && return 0         # a weekend-day hold, starting by 20:00
	return 1
}

START=$(date '+%Y-%m-%d %H:%M:%S')
echo "[q320] $START queued; waiting for a box gap (#318 over; #319 over or held with time to spare; nobody gaming)"
until gap; do stopped "the start"; sleep 60; done
echo "[q320] $(date '+%m-%d %H:%M') gap: $(tail -n 1 "$L319" | cut -c1-90)"

# ── 1 verify build ───────────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the verify build"
OUT=chess_engine_uci_f1v EXTRA_FLAGS="-DSV2_PRUNE_VERIFY" nice -n 10 bash selfplay/build_uci.sh > "$W/ver.out" 2>&1 \
	|| { echo "[q320] ☠️ verify build failed — QUEUE 320 ABORTED"; grep -iE 'error' "$W/ver.out" | head -8 | show; exit 1; }
v0=$(fp "$VER" "")
echo "[q320] $(date '+%H:%M') verify build: default [$v0] (want $DEF)"
ok=1; [ "$v0" = "$DEF" ] || ok=0
for k in "$F1" "$F1,ENABLE_NULL_EVAL_GATE=1" "FUTILITY_PARENT=1"; do
	out=$(printf 'setoption name Knobs value %s\nbench\nquit\n' "$k" | "$VER" 2>&1)
	b=$(echo "$out" | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1)
	vl=$(echo "$out" | grep -oE 'futility_parent verify: checked [0-9]+ unreached [0-9]+ kept [0-9]+')
	echo "[q320]   $k: [$b] $vl $(echo "$vl" | awk '{ if ($4 > 0) printf "(kept %.2f%%)", 100 * $8 / $4 }')"
	echo "$vl" | grep -qE 'checked [1-9][0-9]* unreached 0 ' || ok=0
done
[ $ok = 1 ] || { echo "[q320] ☠️ verify failed (a nonzero unreached, no checks, or the default moved) — QUEUE 320 ABORTED: the code needs a look"; exit 1; }
echo "[q320] ✅ verify: every pre-make prune reaches the normal futility test; default unchanged"

# ── 2 PGO build ──────────────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the PGO build"
echo "[q320] $(date '+%H:%M') PGO build"
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_f1gen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_f1gen" name=f1 option.OwnBook=false "option.Knobs=$F1" st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_f1gen" name=ctl option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 3200 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_f1pgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 \
		|| { echo "[q320] ☠️ PGO use build failed — QUEUE 320 ABORTED"; grep -iE 'error' "$W/use.out" | head -8 | show; exit 1; }
else
	echo "[q320] ☠️ PGO gen build failed — QUEUE 320 ABORTED"; grep -iE 'error' "$W/gen.out" | head -8 | show; exit 1
fi
a=$(fp "$NEW" ""); f=$(fp "$NEW" "$F1")
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
na=$(echo "$a" | grep -oE '[0-9]+$'); nf=$(echo "$f" | grep -oE '[0-9]+$')
echo "[q320] $(date '+%H:%M') f1pgo: default [$a] (want $DEF) · F1 [$f] (registered −0 … −8% nodes, solved ±2): $(awk -v a=${na:-1} -v c=${nf:-0} 'BEGIN { printf "%+.1f%% nodes", 100 * (c / a - 1) }') · v1 [$v1] (250 / 35310775-778) · training $(grep -E '^Games:' "$W/train.log" | tail -1)"
[ "$a" = "$DEF" ] && [ -n "$f" ] && [ "$f" != "$a" ] && echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' \
	|| { echo "[q320] ☠️ a gate failed — QUEUE 320 ABORTED"; exit 1; }

# ── 3 pinned bench ───────────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the pinned bench"
bench_one() {  # round, arm
	local out b k=""
	case $2 in f1) b="$NEW"; k="setoption name Knobs value $F1" ;; ctl) b="$NEW" ;; g711) b="$G711" ;; esac
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$b" 2>/dev/null | grep '^bench')
	echo "[q320]   r$1 $2 $out"
}
bt() { grep -E "^\[q320\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
bn() { grep -E "^\[q320\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $13}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
games_running && echo "[q320] ☠️ another job is running — the pinned bench below is disturbed"
echo "[q320] $(date '+%H:%M') == pinned bench x11 on core 5, f1 / ctl / g711 rotating"
for i in $(seq 1 11); do
	stopped "bench round $i"
	case $((i % 3)) in 1) o="f1 ctl g711" ;; 2) o="ctl g711 f1" ;; 0) o="g711 f1 ctl" ;; esac
	for x in $o; do bench_one $i $x; done
done
for x in f1 ctl g711; do echo "[q320] median $x: $(bt $x | awk '{print $2}' | med) ms · nps $(bn $x | awk '{print $2}' | med) over $(bt $x | wc -l) runs"; done
echo "[q320] within-round f1 / ctl: time median $(join <(bt f1) <(bt ctl) | awk '{print $2 / $3}' | med) (f1 faster in $(join <(bt f1) <(bt ctl) | awk '$2 < $3 {n++} END {print n + 0}') of 11; registered 0.93 … 0.99, centre 0.96) · ctl / g711 (layout only, same moves) $(join <(bt ctl) <(bt g711) | awk '{print $2 / $3}' | med)"

# ── 4 the ladder, if it still ends before the hold lifts ─────────────────────────────────────────────────────────────────
m=$(mins)
if grep -qE 'QUEUE 319 (DONE|ABORTED)' "$L319" 2>/dev/null || [ $m -le 1415 ]; then
	echo "[q320] $(date '+%m-%d %H:%M') equal-work ladder (node-limited): ctl and f1 on f1pgo (registered: WAC within ±2, STS within ±15)"
	for arm in "ctl|" "f1|$F1"; do
		IFS='|' read -r lab kn <<< "$arm"
		stopped "the ladder"
		"$PY" diagnostics/uci_ladder.py --binary "$NEW" --label "q320_$lab" --knobs "$kn" --nodes 25000,100000,249014 2>&1 \
			| grep -E 'score:|FAILED|Error' | show
	done
else
	echo "[q320] $(date '+%H:%M') ladder skipped (too close to the end of the hold); run it in the next gap"
fi
echo "[q320] $(date) QUEUE 320 DONE"
