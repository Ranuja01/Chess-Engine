#!/bin/bash
# 2026-12-11 (written during the owner's gaming hold, launched to wait), queue #342: S5's INTERIOR RAZORING measured before any
# game, and the correction probe once more on fresh games. New knobs (search_engine.h, all inert at defaults): RAZOR_MARGIN (0 =
# off), RAZOR_SLOPE, RAZOR_MAX_RD (3), RAZOR_VERIFY (1 = return the quiescence result only when it fails low). The probe build
# (-DSV2_CORR_PROBE) now also reads, at its sampled null-window nodes whose eval is below alpha (rd 1-4), the quiescence
# search and the node's own search on the node's window: by margin below alpha, how often they disagree and what each costs.
# The probe samples only with CORR2 on, so the razor-only arm runs CORR2 at zero weights (it reads nothing, so it searches as
# production does; its tables still learn, which costs time, not moves).
# WAITS for #341's leg A to be read (it holds the box until then). Then: if #341 goes on to its C leg, that leg is held with
# q341.pause while this runs (the tune stays held by #341); if #341 has ended, the tune is paused here as usual.
# Builds (new names, so #341's corrl is never touched): chess_engine_uci_rz (plain), chess_engine_uci_rzp (probe).
# Gates: rz default == 252 / 23,695,629; rz coie == #340's 253 / 21,484,635 (the razor inert); rz RAZOR_MARGIN=3000 differs;
#   rzp default == 252 / 23,695,629.
# Arms (30 games each, 150k nodes, 1 in 100): rz0 = razor read on production's search (CORR2=1,CORR2_WP=0,CORR2_WN=0);
#   rzc = the same reads on coie (its correction lines are a third replication of #339's). Sets s335003 and s335008.
# REGISTERED (before any run; Stockfish 19's margin, 485 + 281 d² of its units, is about 2,300 + 1,350 d² millipawns here):
#   R1 form 1 (RAZOR_VERIFY) wrong <= 1% at margins >= 2,000 at rd 1 and >= 3,000 at rd 2-3; R2 form 0 wrong <= 3% there;
#   R3 at 2,000 at rd 1, 5 ... 25% of the sampled below-alpha nodes are razored; R4 the nodes saved at the safest margin that
#   meets R1 are under 3% of all nodes (our child futility already prunes rd 2-4, so razoring is a small speed item here).
# DECISION: a razor setting goes on to the pinned bench and the ladder (then games) if, on BOTH sets, form 1's wrong rate is
#   <= 1% at its margins and it saves >= 1% of all nodes (saved × 100 / (moves × 150,000)). Otherwise it is parked with its
#   numbers. rzc's correction lines: #339's reverse-futility gain (≈ −30% wrong at equal cuts) should replicate within 5 points.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TT=b2_r1
TPAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
GPAUSE=/mnt/e/chess_data/gaming.pause
L341=/mnt/e/chess_data/q341.log
P341=/mnt/e/chess_data/q341.pause
W=/mnt/e/chess_data/q342
B="$ND/build_uci/chess_engine_uci_rz"
P="$ND/build_uci/chess_engine_uci_rzp"
GA=/mnt/e/chess_data/r335/A_s335003.pgn
GB=/mnt/e/chess_data/r335/A_s335008.pgn
DEF="solved 252/300 nodes 23695629"
COFP="solved 253/300 nodes 21484635"
IE="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1"
CO="CORR2=1,CORR2_QS=0,CORR2_WP=350,CORR2_WN=400,CORR2_LEARN=7,CORR2_CUT_PCT=40"
Z="CORR2=1,CORR2_WP=0,CORR2_WN=0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q342] $(date '+%m-%d %H:%M:%S') $*"; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
probe() {  # label, knobs, pgn
	nice -n 5 "$PY" diagnostics/corr_probe.py --binary "$P" --pgn "$3" --label "$1" --knobs "$2" --games 30 --nodes 150000 --stride 100 > "$W/$1.out" 2>&1
	echo "rc=$?" >> "$W/$1.out"
}
fc_running() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null; }

say "start: waiting for #341's leg A to be read"
until grep -q "leg A pooled" "$L341" 2>/dev/null; do sleep 60; done
sleep 30   # its verdict line follows the pooled read
say "#341's leg A is read: $(grep -E "A passes|A does not pass" "$L341" | tail -1)"
MINE=0
if grep -q "QUEUE 341 DONE" "$L341" || ! grep -q "A passes" "$L341"; then
	# #341 ends after A: wait for it to finish, then hold the tune here
	until grep -q "QUEUE 341 DONE" "$L341"; do sleep 20; done
	sleep 30
	while [ -e "$GPAUSE" ]; do sleep 60; done
	if pgrep -f "[s]psa_uci.py" >/dev/null && [ ! -e "$TPAUSE" ]; then
		trap 'rm -f "$TPAUSE"; say "tune pause lifted"' EXIT
		N0=$(wc -l < "$TLOG")
		echo "q342 razor probe $(date)" > "$TPAUSE"
		for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
		tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { say "☠️ the tune did not report the hold — QUEUE 342 ABORTED"; exit 1; }
		say "tune held"; sleep 20
	fi
else
	# #341 goes on to its C leg: hold that leg between chunks (its guard interrupts a running chunk) while this runs
	echo "q342 razor probe $(date)" > "$P341"
	trap 'rm -f "$P341"; say "q341.pause lifted (its C leg resumes)"' EXIT
	say "q341.pause set; waiting for its games to stop"
	for i in $(seq 1 120); do fc_running || break; sleep 10; done
	fc_running && { say "☠️ #341's games did not stop — QUEUE 342 ABORTED"; exit 1; }
	sleep 20
fi
while [ -e "$GPAUSE" ]; do sleep 60; done
fc_running && { say "☠️ games are running — QUEUE 342 ABORTED"; exit 1; }

OUT=chess_engine_uci_rz bash selfplay/build_uci.sh > "$W/build.out" 2>&1
OUT=chess_engine_uci_rzp EXTRA_FLAGS="-DSV2_CORR_PROBE" bash selfplay/build_uci.sh > "$W/build_p.out" 2>&1
for b in "$B" "$P"; do
	[ -x "$b" ] && [ "$b" -nt search_v2.cpp ] && [ "$b" -nt uci_main.cpp ] && [ "$b" -nt sv2_probe.h ] && [ "$b" -nt search_engine.h ] \
		|| { say "☠️ a build did not produce a fresh binary — QUEUE 342 ABORTED"; tail -8 "$W"/build*.out; exit 1; }
done
fp "$B" "" > "$W/g_def" & fp "$B" "$IE,$CO" > "$W/g_co" & fp "$B" "RAZOR_MARGIN=3000" > "$W/g_rz" & fp "$P" "" > "$W/g_p" & wait
d=$(cat "$W/g_def"); c=$(cat "$W/g_co"); r=$(cat "$W/g_rz"); p=$(cat "$W/g_p")
say "rz default [$d] (want $DEF) · rz coie [$c] (want $COFP) · RAZOR_MARGIN=3000 [$r] (must differ) · probe build [$p] (want $DEF)"
[ "$d" = "$DEF" ] && [ "$c" = "$COFP" ] && [ -n "$r" ] && [ "$r" != "$d" ] && [ "$p" = "$DEF" ] || { say "☠️ a gate failed — QUEUE 342 ABORTED"; exit 1; }

say "probes: rz0 and rzc on s335003 and s335008 (4 processes)"
probe a_rz0 "$Z" "$GA" & probe a_rzc "$IE,$CO" "$GA" & probe b_rz0 "$Z" "$GB" & probe b_rzc "$IE,$CO" "$GB" & wait
for x in a_rz0 b_rz0 a_rzc b_rzc; do grep -E "games,|corr cut|corr razor|NO REPORT|rc=" "$W/$x.out" | sed "s/^/[q342]   /"; done
say "$(date) QUEUE 342 DONE"
