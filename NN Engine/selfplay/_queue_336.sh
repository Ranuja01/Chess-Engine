#!/bin/bash
# 2026-12-11 (owner: "go ahead with the positional check first"), queue #336: S4's improving arms on a SECOND POSITIONAL RULER.
# #334's STS reads at 249k nodes (ie -68, iel -112) sit inside STS300's +-150 arm-vs-arm resolution (INSTRUMENT-MAP §C), and
# both arms read NEUTRAL in games (#332 ie +8.3, #335 iel +0.7). This asks the regret sets the same question at the same
# budget: when an arm changes our move, is the new move better or worse per SF18 (win% of changed moves, INSTRUMENT-MAP §B)?
# diagnostics/uci_ladder.py's regret mode = _ks_footprint_regret.py's ruler at EQUAL NODES on the binary (the Cython module
# does not carry these knobs). One plain build, chess_engine_uci_rfpl (default == gen 7.11), four arms at 249,014 nodes on
# game_regret_set.csv (15,000) and game_regret_set_v2.csv (11,940):
#   ctl  = no knobs (the base)
#   null = ASPIRATION_DELTA=300 (a move-perturbing arm with no expected strength change: the same session's null band)
#   ie   = RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1
#   iel  = ie + LMP_NOTIMP_CUT=50
# The block 2 tune (#326, b2_r1) is PAUSED for the run (b2_r1.pause, lifted on any exit). Node-limited => deterministic.
# REGISTERED (before any row): null win% 48.5 ... 51.5 on each set; ie and iel each within +-2 pp of null on each set (no
#   positional cost the ruler resolves). A real positional cost = an arm >= 2 pp BELOW null on BOTH sets; then the way back's
#   step 2 (find what is lost: DUMP the worse changed positions) comes before any tune of the form. Otherwise step 3 (a short
#   SPSA of the improving form's constants). ie vs iel (the cut's own effect) is printed too; same reading.
#   Note: at equal nodes iel gets ~9% more time per node than ctl (#334: nodes -16%, time -8%), a slight tilt in its favour.
# Output: /mnt/e/chess_data/q336.log; per-position CSVs in diagnostics/results/uci_ladder_q336_<arm>_<set>_n249014.csv.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
ENG="$ND/build_uci/chess_engine_uci_rfpl"
TT=b2_r1
TPAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
N=249014
SETS="game_regret_set.csv,game_regret_set_v2.csv"
DEF="solved 252/300 nodes 23695629"
IEFP="solved 251/300 nodes 22371149"
IELFP="solved 252/300 nodes 19886735"
K_IE="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1"
K_IEL="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1,LMP_NOTIMP_CUT=50"
K_NULL="ASPIRATION_DELTA=300"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
say() { echo "[q336] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$ENG" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[b]uild_uci.sh|[_]queue_33[2345]" >/dev/null; }
T0=$(date +%s)
say "start"

# ── 1 pause the tune, the gates ─────────────────────────────────────────────────────────────────────────────────────────────
if [ -e "$TPAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to pause, or its pause file already exists: touching no pause file"
else
	trap 'rm -f "$TPAUSE"; say "tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q336 regret ruler $(date)" > "$TPAUSE"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 336 ABORTED"; exit 1; }
	say "tune held ($TT)"
	sleep 20   # the held tune's fastchess exits before anything else is checked
fi
busy && { say "☠️ another job is running (with the tune held) — QUEUE 336 ABORTED"; exit 1; }
d=$(fp ""); e=$(fp "$K_IE"); l=$(fp "$K_IEL"); z=$(fp "$K_NULL")
say "rfpl default [$d] (want $DEF) · ie [$e] (want $IEFP) · iel [$l] (want $IELFP) · null [$z] (must differ)"
[ "$d" = "$DEF" ] && [ "$e" = "$IEFP" ] && [ "$l" = "$IELFP" ] && [ -n "$z" ] && [ "$z" != "$d" ] \
	|| { say "☠️ a gate failed — QUEUE 336 ABORTED"; exit 1; }

# ── 2 four arms in parallel, both sets each ────────────────────────────────────────────────────────────────────────────────
run_arm() {  # label, knobs
	local out=/mnt/e/chess_data/q336_$1.out
	nice -n 5 "$PY" diagnostics/uci_ladder.py --binary "$ENG" --label "q336_$1" --knobs "$2" --nodes $N --epd "$SETS" > "$out" 2>&1
	echo "rc=$?" >> "$out"
}
say "running ctl, null, ie, iel at $N nodes on $SETS (4 processes)"
run_arm ctl "" & P1=$!
run_arm null "$K_NULL" & P2=$!
run_arm ie "$K_IE" & P3=$!
run_arm iel "$K_IEL" & P4=$!
wait $P1 $P2 $P3 $P4
for a in ctl null ie iel; do sed "s/^/[q336]   $a: /" /mnt/e/chess_data/q336_$a.out | grep -vE 'rc=0$'; done
bad=0
for a in ctl null ie iel; do grep -q '^rc=0$' /mnt/e/chess_data/q336_$a.out && ! grep -q 'FAILED' /mnt/e/chess_data/q336_$a.out || bad=1; done
[ $bad = 0 ] || { say "☠️ an arm failed (see above) — no diff; QUEUE 336 ABORTED"; exit 1; }

# ── 3 the reads ────────────────────────────────────────────────────────────────────────────────────────────────────────────
R=diagnostics/results
for s in game_regret_set game_regret_set_v2; do
	say "$s: base ctl; candidates null, ie, iel (registered: null 48.5 … 51.5; ie, iel within ±2 pp of null)"
	"$PY" diagnostics/uci_ladder.py --diff $R/uci_ladder_q336_ctl_${s}_n$N.csv $R/uci_ladder_q336_null_${s}_n$N.csv \
		$R/uci_ladder_q336_ie_${s}_n$N.csv $R/uci_ladder_q336_iel_${s}_n$N.csv 2>&1 | sed 's/^/[q336]   /'
	say "$s: the cut's own effect (base ie, candidate iel)"
	"$PY" diagnostics/uci_ladder.py --diff $R/uci_ladder_q336_ie_${s}_n$N.csv $R/uci_ladder_q336_iel_${s}_n$N.csv 2>&1 \
		| sed 's/^/[q336]   /'
done
say "TIME: $(awk -v s=$(( $(date +%s) - T0 )) 'BEGIN { printf "%.2f h", s / 3600 }')"
say "QUEUE 336 DONE"
