#!/bin/bash
# The SPSA driver's acceptance test (selfplay/spsa_uci.py), ~30 min of box. Run only on an idle box.
# Checks: a misspelled knob is refused by the preflight; a real spec passes it; state is saved per point; a rerun resumes;
# a pause mid-point discards and replays the point; a SIGKILL mid-point loses only that point; checkpoints are written;
# the schedule's last c_k equals c_end. Uses tag spsatest (files in /mnt/e/chess_data/spsa/spsatest*, removed at start).
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
D=/mnt/e/chess_data/spsa
T=/tmp/spsatest; mkdir -p $T
cd "$ND" || exit 1
rm -rf $D/spsatest $D/spsatest_bad $D/spsalong; rm -f /mnt/e/chess_data/spsatest.pause /mnt/e/chess_data/spsatest.stop /mnt/e/chess_data/spsalong.pause
cat > $T/spec.json <<'EOF'
[{"name": "RFP_MARGIN", "init": 600, "min": 200, "max": 1200, "c_end": 50},
 {"name": "LMR_RED_CAP", "init": 2, "min": 1, "max": 4, "c_end": 0.5}]
EOF
cat > $T/bad.json <<'EOF'
[{"name": "RFP_MARGN", "init": 600, "min": 200, "max": 1200, "c_end": 50}]
EOF
COMMON="--tc 2+0.02 --pairs 2 --points 6 --no-evening-hold --fast-poll"
ok() { echo "[test] PASS: $1"; }; bad() { echo "[test] FAIL: $1"; FAILS=$((FAILS + 1)); }; FAILS=0
k_of() { $PY -c "import json; print(json.load(open('$D/spsatest/state.json'))['k'])" 2>/dev/null; }

echo "[test] $(date '+%H:%M') T1 misspelled knob"
$PY selfplay/spsa_uci.py --spec $T/bad.json --tag spsatest_bad $COMMON > $T/t1.log 2>&1; rc=$?
[ $rc = 2 ] && grep -q 'IDENTICAL' $T/t1.log && ok "preflight refuses RFP_MARGN (rc $rc)" || bad "T1 rc $rc"; tail -3 $T/t1.log

echo "[test] $(date '+%H:%M') T2 preflight + 2 points"
$PY selfplay/spsa_uci.py --spec $T/spec.json --tag spsatest $COMMON --max-points 2 > $T/t2.log 2>&1
grep 'preflight' $T/t2.log; [ "$(k_of)" = 2 ] && ok "state k=2 after 2 points" || bad "T2 k=$(k_of)"
[ "$(wc -l < $D/spsatest/iters.jsonl)" = 2 ] && ok "2 rows in iters.jsonl" || bad "T2 rows"

echo "[test] $(date '+%H:%M') T3 resume"
$PY selfplay/spsa_uci.py --spec $T/spec.json --tag spsatest $COMMON --max-points 1 > $T/t3.log 2>&1
grep -q 'RESUMED at point 2' $T/t3.log && [ "$(k_of)" = 3 ] && ok "resumed at 2, now k=3" || bad "T3 k=$(k_of)"
$PY selfplay/spsa_uci.py --spec $T/spec.json --tag spsatest --tc 2+0.02 --pairs 4 --points 6 --no-evening-hold --max-points 1 > $T/t3b.log 2>&1
grep -q 'resume refused' $T/t3b.log && ok "a changed setting (pairs) refuses to resume" || bad "T3b"

echo "[test] $(date '+%H:%M') finish spsatest to N=6 (for T6)"
$PY selfplay/spsa_uci.py --spec $T/spec.json --tag spsatest $COMMON > $T/t3c.log 2>&1
grep -q 'DONE: 6 points' $T/t3c.log && ok "finished N=6" || bad "T3c"

# T4/T5 need a point long enough to interrupt: at 2+0.02 a point takes 10-15 s. Tag spsalong plays 10+0.1 (a point
# ~1 min) and skips the preflight (T2 covered it), so the pause / kill at 10 s lands mid-point.
LONG="--tc 10+0.1 --pairs 2 --points 3 --no-evening-hold --fast-poll --skip-preflight"
kl_of() { $PY -c "import json; print(json.load(open('$D/spsalong/state.json'))['k'])" 2>/dev/null; }
echo "[test] $(date '+%H:%M') T4 pause mid-point"
$PY selfplay/spsa_uci.py --spec $T/spec.json --tag spsalong $LONG --max-points 1 > $T/t4.log 2>&1 &
P=$!; sleep 10; touch /mnt/e/chess_data/spsalong.pause; sleep 25; rm -f /mnt/e/chess_data/spsalong.pause; wait $P
grep -q 'interrupted by spsalong.pause' $T/t4.log && grep -q 'hold lifted' $T/t4.log && [ "$(kl_of)" = 1 ] \
	&& ok "pause discarded the point, lifted, replayed (k=1)" || bad "T4 k=$(kl_of)"; grep -E 'interrupted|held|lifted' $T/t4.log

echo "[test] $(date '+%H:%M') T5 SIGKILL mid-point"
$PY selfplay/spsa_uci.py --spec $T/spec.json --tag spsalong $LONG > $T/t5.log 2>&1 &
P=$!; sleep 10; kill -9 $P; pkill -9 -f '[f]astchess-linux-x86-64/fastchess .*spsalong'; sleep 3
pkill -9 -f '[c]hess_engine_uci$' 2>/dev/null
[ "$(kl_of)" = 1 ] && ok "killed mid-point: state still k=1" || bad "T5a k=$(kl_of)"
$PY selfplay/spsa_uci.py --spec $T/spec.json --tag spsalong $LONG > $T/t5b.log 2>&1
grep -q 'RESUMED at point 1' $T/t5b.log && grep -q 'DONE: 3 points' $T/t5b.log && ok "resumed after the kill and finished N=3" || bad "T5b"
[ "$(wc -l < $D/spsalong/iters.jsonl)" = 3 ] && ok "spsalong: 3 rows, the killed point not recorded" || bad "T5c rows"
tail -4 $T/t5b.log

echo "[test] T6 schedule and checkpoints"
$PY - <<EOF
import json
rows = [json.loads(x) for x in open("$D/spsatest/iters.jsonl")]
ks = [r["k"] for r in rows]
print("[test]", "PASS" if ks == list(range(1, 7)) else "FAIL", ": points recorded once each", ks)
last = rows[-1]["ck"]
print("[test]", "PASS" if abs(last[0] - 50) < 1e-3 and abs(last[1] - 0.5) < 1e-3 else "FAIL", ": last c_k == c_end", last)
EOF
ls $D/spsatest/checkpoint_*.json | wc -l | xargs -I{} echo "[test] checkpoints written: {}"
cat $D/spsatest/checkpoint_100.json
echo "[test] $(date '+%H:%M') DONE, $FAILS shell-level failures"
