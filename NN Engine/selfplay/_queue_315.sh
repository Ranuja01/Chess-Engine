#!/bin/bash
# 2026-12-02 ~14:50, queue #315: Stage 3's first tune, tier A (SEARCH-TUNING-PLAN-2026-12-01.md §5 / §5a). OWNER 12-02: medium
# budget, block 1B only (gen 7.10 + S2d `LMR_FRAC=2`), tuner first, holds for gaming / the evening block / weekend days.
# Two independent SPSA runs of block 1B (12 levers, selfplay/spsa_block1b.json) with selfplay/spsa_uci.py, seeds 1 and 2,
# 1,000 points × 8 pairs (16,000 games) each at 10+0.1, concurrency 3, with --base LMR_FRAC=2 on #312's build s11pgo (gen 7.10
# + the LMR_FRAC code; production lacks it, so LMR_FRAC=2 there is silently a no-op — this queue's first launch caught that).
# A lever is ESTABLISHED only if both runs move it the same way (memory spsa-tuning-needs-replication-not-convergence-stats);
# the combined vector and its verification (2,000 g 10+0.1 vs gen 7.10 and vs S2d, 1,000 g 40+0.4, the judges) are the
# NEXT queue, written after reading both runs. Nothing ships from this queue.
# REGISTERED: most levers end inside ±1 c_end of their start (random-walk ratio |r| < 2); 0-4 levers trend (|r| >= 2) in
#   both runs the same way; a verified gain, if any, of a few Elo (+2 … +10; ±11 resolves at 2,000 g) ⇒ likely NEUTRAL.
# SAVED PER POINT: a crash, reboot or power cut loses at most the point in flight (16 games, ~3 min). TO RESUME after a reboot,
# relaunch this same file (each run resumes from its state.json; a finished run is skipped):
#   wsl.exe -e bash -lc "bash '<ND>/selfplay/_queue_315.sh' >> /mnt/e/chess_data/q315.log 2>&1"
# HOLDS (the driver's): gaming.pause; b1b_r1.pause / b1b_r2.pause; 20:50-00:15 unless b1b_rN.go; Sat/Sun 09:00-20:50.
# Stop: touch /mnt/e/chess_data/b1b_r1.stop (or _r2) — ends after the point in flight. Never edit this file, spsa_uci.py,
# the spec or the binaries while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
D=/mnt/e/chess_data/spsa
PROD="$ND/build_uci/chess_engine_uci"
G710="$ND/build_uci/chess_engine_uci_g710pgo"
ENG="$ND/build_uci/chess_engine_uci_s11pgo"
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 254/300 nodes 29326268"
BASE="LMR_FRAC=2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[_]queue_31[34]" >/dev/null; }
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)

echo "[q315] $(date '+%Y-%m-%d %H:%M:%S') start (block 1B on gen 7.10 + $BASE, two runs)"
cmp -s "$PROD" "$G710" || { echo "[q315] ☠️ production is not g710pgo — QUEUE 315 ABORTED"; exit 1; }
busy && { echo "[q315] ☠️ another job is running — QUEUE 315 ABORTED"; exit 1; }
a=$(fp "$ENG" ""); b=$(fp "$ENG" "$BASE")
echo "[q315] s11pgo default [$a] (== gen 7.10 $DEF) · base $BASE [$b] (must differ)"
[ "$a" = "$DEF" ] && [ -n "$b" ] && [ "$b" != "$a" ] || { echo "[q315] ☠️ a gate failed — QUEUE 315 ABORTED"; exit 1; }

for seed in 1 2; do
	tag=b1b_r$seed
	echo "[q315] $(date '+%m-%d %H:%M') run $tag (seed $seed)"
	$PY selfplay/spsa_uci.py --spec selfplay/spsa_block1b.json --tag $tag --points 1000 --pairs 8 --tc 10+0.1 \
		--concurrency 3 --engine "$ENG" --base "$BASE" --seed $seed --weekend-hold 2>&1 | sed -u "s/^/[q315] /"
	rc=${PIPESTATUS[0]}
	k=$($PY -c "import json; print(json.load(open('$D/$tag/state.json'))['k'])" 2>/dev/null)
	echo "[q315] $(date '+%m-%d %H:%M') $tag exit $rc, k=$k of 1000"
	[ "$rc" = 0 ] && [ "$k" = 1000 ] || { echo "[q315] ☠️ $tag did not finish (rc $rc, k $k; a stop file, a fault or a refusal) — relaunch this file to resume — QUEUE 315 ABORTED"; exit 1; }
done

echo "[q315] both runs done; per lever: start → run 1 / run 2 final mean (random-walk ratio), same direction?"
$PY - <<EOF | sed "s/^/[q315]   /"
import json
spec = json.load(open("selfplay/spsa_block1b.json"))
c = [json.load(open("$D/b1b_r%d/checkpoint_100.json" % s)) for s in (1, 2)]
for i, p in enumerate(spec):
	m = [x["mean"][i] - p["init"] for x in c]; r = [x["trend"][i]["ratio"] for x in c]
	same = "SAME" if m[0] * m[1] > 0 and min(abs(r[0]), abs(r[1])) >= 2 else ("same sign" if m[0] * m[1] > 0 else "-")
	print("%-26s %6g → %8.1f (%+.1f) / %8.1f (%+.1f)  %s" % (p["name"], p["init"], p["init"] + m[0], r[0], p["init"] + m[1], r[1], same))
EOF
echo "[q315] TIME: total $(awk -v s=$(( $(date +%s) - T0 )) 'BEGIN { printf "%.1f h", s / 3600 }')"
echo "[q315] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | sed "s/^/[q315]   /"
echo "[q315] $(date) QUEUE 315 DONE"
