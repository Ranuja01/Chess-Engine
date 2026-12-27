#!/bin/bash
# 2026-12-25, queue #367: search tune BLOCK 3 (SEARCH-TUNING-PLAN-2026-12-01 section 5h). Eight constants that are live in gen 7.15 and
# were either never tuned in games or tuned for a search that has changed since. Spec: selfplay/spsa_block3.json; every start value is
# the shipped one, so the tune starts from today's engine.
# 12-27: it tunes the root without the pre-search (nd), which gained in self-play twice (#365 +17.2, #365e +20.3) and gets its tune here before its
# next tests (ROOT-REPLACEMENT-DESIGN-2026-12-23 section 7). So BASEK = nd's switches, and a ninth lever joins, the root's own.
#   FP="solved 258/300 nodes 15209171"  BASEK="PLY1_V2=1,PLY1_NODE_PRUNE=3,ENABLE_ROOT_PRESEARCH=0,ENABLE_ROOT_RAZOR=0,ENABLE_PRESEARCH_OFF_SORT=1,
#   ENABLE_ROOT_TABLE=1,ROOT_TABLE_REPLY_SCORES=1,PRESEARCH_OFF_SORT_MODE=2,ENABLE_ROOT_ALPHA_DECAY=1" (one string)
# NOT SELF-CHAINING: it is launched by hand once #365 and #365b have settled which engine it tunes (forms before constants).
#   ENG    the binary to tune (required). It is copied to b3/engine on the first launch and only the copy plays, so both runs tune one
#          engine even if production changes in between.
#   FP     its bench under BASEK, "solved S/300 nodes N" (required).
#   BASEK  knobs both sides carry (optional, the same on every launch).
#   UNTIL  "YYYY-MM-DD HH:MM", when it has to give the box to another match (optional). It stops after the point in flight.
# Two independent runs (seeds 1 and 2), 800 points x 8 pairs (12,800 games) each at 10+0.1, concurrency 3; about 40 h a run. A lever counts
# only when both runs move it the same way (spsa_agree.py on the two). The tuned vector's games against its start (4,000 g, then the judges)
# are the next queue. Nothing ships from here.
# SAVED PER POINT; relaunch the same command to resume. HOLDS: gaming.pause, b3_r1.pause / b3_r2.pause. Stop: touch b3_r1.stop or b3_r2.stop.
# Never edit this file, the spec, spsa_uci.py or the copied binary between the two runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
CTL=/mnt/e/chess_data
W=$CTL/b3
SPEC=selfplay/spsa_block3.json
POINTS=800
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
mkdir -p "$W"
say() { echo "[q367] $(date '+%m-%d %H:%M:%S') $*"; }
abort() { say "☠️ $* — QUEUE 367 ABORTED"; exit 1; }
fp() { local k=""; [ -n "$BASEK" ] && k="setoption name Knobs value $BASEK"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[0-6]" >/dev/null; }

[ -n "$ENG" ] && [ -n "$FP" ] || abort "ENG and FP are required"
busy && abort "another job is running"
if [ -e "$W/engine" ]; then
	cmp -s "$ENG" "$W/engine" || abort "ENG differs from the engine this tune started with ($W/engine)"
	[ "$BASEK" = "$(cat "$W/basek")" ] || abort "BASEK differs from the first launch's"
else
	cp "$ENG" "$W/engine" && printf '%s' "$BASEK" > "$W/basek" || abort "the copy failed"
fi
a=$(fp "$W/engine")
[ "$a" = "$FP" ] || abort "the engine benches [$a], not [$FP]"
say "start: [$a] base knobs [$BASEK]${UNTIL:+, until $UNTIL}"

KEEPER=
if [ -n "$UNTIL" ]; then
	end=$(date -d "$UNTIL" +%s) || abort "UNTIL [$UNTIL] is not a time"
	[ "$end" -gt "$(date +%s)" ] || abort "UNTIL [$UNTIL] is in the past"
	( while [ "$(date +%s)" -lt "$end" ]; do sleep 60; done; touch "$CTL/b3_r1.stop" "$CTL/b3_r2.stop" ) & KEEPER=$!
	trap 'kill $KEEPER 2>/dev/null' EXIT
fi
rm -f "$CTL/b3_r1.stop" "$CTL/b3_r2.stop"

for seed in 1 2; do
	tag=b3_r$seed
	say "run $tag"
	$PY selfplay/spsa_uci.py --spec $SPEC --tag $tag --points $POINTS --pairs 8 --tc 10+0.1 --concurrency 3 \
		--engine "$W/engine" --base "$BASEK" --seed $seed --no-evening-hold 2>&1 | sed -u "s/^/[q367] /"
	rc=${PIPESTATUS[0]}
	k=$($PY -c "import json; print(json.load(open('$CTL/spsa/$tag/state.json'))['k'])" 2>/dev/null)
	say "$tag exit $rc, k=$k of $POINTS"
	[ "$rc" = 0 ] || abort "$tag failed"
	[ "$k" = $POINTS ] || { say "stopped before the end; relaunch the same command to resume — QUEUE 367 STOPPED"; exit 0; }
done
say "both runs done:"
$PY selfplay/spsa_agree.py "$CTL/spsa/b3_r1" "$CTL/spsa/b3_r2" 2>&1 | sed "s/^/[q367]   /"
say "QUEUE 367 DONE"
