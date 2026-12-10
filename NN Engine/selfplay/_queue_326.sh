#!/bin/bash
# 2026-12-10 ~12:30, queue #326: search tune BLOCK 2 (SEARCH-TUNING-PLAN-2026-12-01 §5e). OWNER 12-10 ~12:25: "i suppose then we
# can do that" — a small tune of five never-tuned levers OUTSIDE S4's groups (reverse futility, null move, futility / LMP, lazy
# eval), so S4 arms screened in tune pauses and this tune do not disturb each other; block 1B's twelve stay at gen 7.11's values
# (they converged with replication on 12-07 and nothing structural has shipped since).
#   ASPIRATION_DELTA 500 [200, 1500] · ASPIRATION_WIDEN_PCT 200 [130, 400] · ASPIRATION_MIN_DEPTH 5 [3, 8] (the root window)
#   THREAT_ORDER_W 100 [0, 300] (threat-aware quiet ordering) · PROTECT_MAX_IDX 8 [3, 16]
# (SEE_EXTEND_MARGIN was the sixth: the first launch's preflight (12:20) found it bench-identical at 300 → 450. Under the shipped
# CHECK_EXT_FORM 0 it is compared with see() values, which move in piece-value steps, so every margin from 200 to 999 acts
# alike: a step switch, not an SPSA lever. Dropped; nothing of that launch was kept, no state.json was written.)
# Two independent SPSA runs (selfplay/spsa_block2.json, selfplay/spsa_uci.py), seeds 1 and 2, 600 points × 8 pairs (9,600 games)
# each at 10+0.1, concurrency 3, on production g711pgo with no base knobs (gen 7.11 as shipped). The driver's preflight requires
# every lever to move the bench. A lever is ESTABLISHED only if both runs move it the same way (memory
# spsa-tuning-needs-replication-not-convergence-stats); the combined vector's verification (2,000 g 10+0.1 vs gen 7.11, 1,000 g
# 40+0.4, the judges) is the NEXT queue, written after reading both runs. Nothing ships from this queue.
# REGISTERED (before any point): most levers end inside ±1 c_end of their start (random-walk ratio |r| < 2); 0-3 trend
#   (|r| >= 2) in both runs the same way; a verified gain, if any, 0 … +10 (secondary levers; block 1B's +33 is not the prior)
#   ⇒ likely NEUTRAL at 2,000 g (±11), then kept as a finalist.
# SAVED PER POINT: a crash or reboot loses at most the point in flight (16 games, ~3 min). TO RESUME, relaunch this same file:
#   wsl.exe -e bash -lc "bash '<ND>/selfplay/_queue_326.sh' >> /mnt/e/chess_data/q326.log 2>&1"
# HOLDS (the driver's): gaming.pause; b2_r1.pause / b2_r2.pause (for S4 screens); 20:50-00:15 unless b2_rN.go; Sat/Sun 09:00-20:50.
# Stop: touch /mnt/e/chess_data/b2_r1.stop (or _r2) — ends after the point in flight. Never edit this file, spsa_uci.py, the spec
# or the binaries while it runs (a screen builds its OWN binary under another name).
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
D=/mnt/e/chess_data/spsa
PROD="$ND/build_uci/chess_engine_uci"
ENG="$ND/build_uci/chess_engine_uci_g711pgo"
SPEC=selfplay/spsa_block2.json
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 252/300 nodes 23695629"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[_]queue_32[0-5]" >/dev/null; }
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)

echo "[q326] $(date '+%Y-%m-%d %H:%M:%S') start (block 2 on gen 7.11, two runs)"
cmp -s "$PROD" "$ENG" || { echo "[q326] ☠️ production is not g711pgo — QUEUE 326 ABORTED"; exit 1; }
busy && { echo "[q326] ☠️ another job is running — QUEUE 326 ABORTED"; exit 1; }
a=$(fp "$ENG" "")
echo "[q326] g711pgo default [$a] (== gen 7.11 $DEF)"
[ "$a" = "$DEF" ] || { echo "[q326] ☠️ the default gate failed — QUEUE 326 ABORTED"; exit 1; }

for seed in 1 2; do
	tag=b2_r$seed
	echo "[q326] $(date '+%m-%d %H:%M') run $tag (seed $seed)"
	$PY selfplay/spsa_uci.py --spec $SPEC --tag $tag --points 600 --pairs 8 --tc 10+0.1 \
		--concurrency 3 --engine "$ENG" --seed $seed --weekend-hold 2>&1 | sed -u "s/^/[q326] /"
	rc=${PIPESTATUS[0]}
	k=$($PY -c "import json; print(json.load(open('$D/$tag/state.json'))['k'])" 2>/dev/null)
	echo "[q326] $(date '+%m-%d %H:%M') $tag exit $rc, k=$k of 600"
	[ "$rc" = 0 ] && [ "$k" = 600 ] || { echo "[q326] ☠️ $tag did not finish (rc $rc, k $k; a stop file, a fault or a refusal) — relaunch this file to resume — QUEUE 326 ABORTED"; exit 1; }
done

echo "[q326] both runs done; per lever: start → run 1 / run 2 final mean (random-walk ratio), same direction?"
$PY - <<EOF | sed "s/^/[q326]   /"
import json
spec = json.load(open("$SPEC"))
c = [json.load(open("$D/b2_r%d/checkpoint_100.json" % s)) for s in (1, 2)]
for i, p in enumerate(spec):
	m = [x["mean"][i] - p["init"] for x in c]; r = [x["trend"][i]["ratio"] for x in c]
	same = "SAME" if m[0] * m[1] > 0 and min(abs(r[0]), abs(r[1])) >= 2 else ("same sign" if m[0] * m[1] > 0 else "-")
	print("%-26s %6g → %8.1f (%+.1f) / %8.1f (%+.1f)  %s" % (p["name"], p["init"], p["init"] + m[0], r[0], p["init"] + m[1], r[1], same))
EOF
echo "[q326] TIME: total $(awk -v s=$(( $(date +%s) - T0 )) 'BEGIN { printf "%.1f h", s / 3600 }')"
echo "[q326] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | sed "s/^/[q326]   /"
echo "[q326] $(date) QUEUE 326 DONE"
