#!/bin/bash
# 2026-12-12 (written during the owner's gaming hold; NOT launched: it runs in a tune pause or after #347),
# queue #348: THE HISTORY PROGRAM'S FIRST SCREEN (dev_notes/active/S3-HISTORY-PROGRAM-2026-12-12.md §4-§7) on gen 7.12:
#   h1  = HIST_H1=7 (the hygiene bundle the owner OK'd as ONE, 12-12: gravity on every write + credit only on an improved
#         bound, the capped linear bonus 384 x rd − 128 up to 3584, per-search aging x 729/1024) with the statScore constants
#         re-fitted to its history scale (below);
#   mf0 = MOVE_FREQ_PCT=0 (the owner's ablation of move frequency, information: kept unless clearly worse).
# Builds: plain chess_engine_uci_h1; probe chess_engine_uci_h1v (-DSV2_RFP_VERIFY, counting only).
#  1 gates: h1 build default == production (gen 7.12, 253 / 21,484,635); MOVE_FREQ_PCT=100 == default; HIST_H1 = 1, 2, 4 and 7
#    each differ (live), MOVE_FREQ_PCT=0 differs.
#  2 the statScore re-fit (the constants are fitted to today's history scale, which bit 2 multiplies ~30x): a bench with
#    HIST_H1=7 and ENABLE_STATSCORE_PROFILE=1 gives P2.5 / P50 / P97.5 of the summed history; DIVISOR_h1 = round((P97.5 −
#    P2.5) / 2 / 1.5) (the rule that gave 683 in July), OFFSET_h1 = P50 + 422 x DIVISOR_h1 / 683 (the tuned offset keeps its
#    share of a divisor). ctl's profile is printed for the record (its 1,024-wide buckets are coarse at today's scale).
#  3 per arm (ctl = gen 7.12, h1, mf0): bench solved / nodes; first-move cutoff rate (the bench's last cumulative
#    "[search] first_move_cutoff" line); the late-mover probe on h1v (lmp band / lmr class raised-alpha rates; owner 12-12:
#    history decides how safely late movers are pruned); pinned time x7, three arms rotating; the equal-work ladder (WAC /
#    STS300 at 25k / 100k / 249k; ctl = #340's coie read, the same search).
# REGISTERED (before any run):
#   h1: first-move cutoff rate +0.5 … +3 points; raised-alpha rates of the lmp band and of reduced moves 5-25% lower (relative);
#       bench nodes −10 … +10% (sign open: better order saves nodes, the re-fitted reductions may spend them); time / ctl 0.93
#       … 1.05; WAC − ctl −6 … +6 per budget; solved 248 … 256.
#   mf0: nodes 0 … +6% (it carries the root PV into every node); first-move cutoffs −0.5 … 0 points; WAC −5 … +3 per budget;
#       time / ctl 0.98 … 1.04.
# RULES: h1 → games vs gen 7.12 (10+0.1, 2,000 g; the bundle is judged "not harmful", owner 12-12) unless it breaks: WAC sum
#   < −10, or solved < 246, or time / ctl > 1.08 (then the parts are read alone first). mf0 → games only if not clearly worse
#   at fixed depth (WAC sum ≥ −6 and time / ctl ≤ 1.02); otherwise move frequency is load-bearing and stays, no games.
# HOLDS: the block 2 tune's current run if it is running (b2_rN.pause, lifted on any exit); waits out gaming.pause before the
# builds and before each timed round. Aborts if another queue or games are running.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
PY=/home/ranuja/anaconda3/bin/python
TLOG=/mnt/e/chess_data/q326.log
PROD="$ND/build_uci/chess_engine_uci"
B="$ND/build_uci/chess_engine_uci_h1"
V="$ND/build_uci/chess_engine_uci_h1v"
W=/mnt/e/chess_data/q348
LOG=/mnt/e/chess_data/q348.log
GPAUSE=/mnt/e/chess_data/gaming.pause
DEF="solved 253/300 nodes 21484635"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
say() { echo "[q348] $(date '+%m-%d %H:%M:%S') $*"; }
fpb() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1; }
fp() { fpb "$B" "$1"; }
quiet_wait() { local held=0; while [ -e "$GPAUSE" ]; do [ $held = 0 ] && say "held (gaming.pause)"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
others() { pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[b]uild_uci.sh|[_]queue_34[0-7]" >/dev/null; }
pct() { awk -v a="$(echo "$1" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" -v b="$(echo "$2" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" 'BEGIN { printf "%+.2f%%", 100 * (b / a - 1) }'; }

say "start"
others && { say "☠️ another queue or build is running — QUEUE 348 ABORTED (nothing changed)"; exit 1; }
TT=$(grep -oE 'run b2_r[12] \(seed' "$TLOG" | tail -1 | awk '{print $2}')
TPAUSE=/mnt/e/chess_data/$TT.pause
if [ -z "$TT" ] || [ -e "$TPAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to hold ('$TT'), or its pause file already exists: touching no pause file"
else
	echo "q348 history screen $(date)" > "$TPAUSE"
	trap 'rm -f "$TPAUSE"; say "tune pause lifted ($TT)"' EXIT
	say "tune held ($TT)"
fi
quiet_wait
for i in $(seq 1 60); do pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || break; sleep 10; done
pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null && { say "☠️ games are running — QUEUE 348 ABORTED"; exit 1; }
sleep 20

# ── 1 builds and gates ───────────────────────────────────────────────────────────────────────────────────────────────────
fresh() { [ -x "$1" ] && [ "$1" -nt search_v2.cpp ] && [ "$1" -nt search_engine.cpp ] && [ "$1" -nt search_engine.h ] && [ "$1" -nt cache_management.h ] && [ "$1" -nt uci_main.cpp ]; }
fresh "$B" && say "$(basename "$B") is newer than every source: reused" || OUT=chess_engine_uci_h1 bash selfplay/build_uci.sh > "$W/build.out" 2>&1
fresh "$V" && say "$(basename "$V") is newer than every source: reused" || OUT=chess_engine_uci_h1v EXTRA_FLAGS='-DSV2_RFP_VERIFY' bash selfplay/build_uci.sh > "$W/buildv.out" 2>&1
for x in "$B" "$V"; do
	[ -x "$x" ] && [ "$x" -nt search_v2.cpp ] && [ "$x" -nt search_engine.cpp ] && [ "$x" -nt search_engine.h ] && [ "$x" -nt cache_management.h ] \
		|| { say "☠️ the build did not produce a fresh $(basename "$x") — QUEUE 348 ABORTED"; tail -5 "$W/build.out" "$W/buildv.out"; exit 1; }
done
d=$(fp ""); p=$(fpb "$PROD" ""); m100=$(fp "MOVE_FREQ_PCT=100")
b1=$(fp "HIST_H1=1"); b2=$(fp "HIST_H1=2"); b4=$(fp "HIST_H1=4"); b7=$(fp "HIST_H1=7"); m0=$(fp "MOVE_FREQ_PCT=0")
say "h1 build default [$d] == production [$p] == $DEF · MOVE_FREQ_PCT=100 [$m100] (== default)"
say "live: HIST_H1=1 [$b1] ($(pct "$d" "$b1")) · =2 [$b2] ($(pct "$d" "$b2")) · =4 [$b4] ($(pct "$d" "$b4")) · =7 [$b7] ($(pct "$d" "$b7")) · MOVE_FREQ_PCT=0 [$m0] ($(pct "$d" "$m0"))"
ok=1
[ "$d" = "$DEF" ] && [ "$p" = "$DEF" ] && [ "$m100" = "$DEF" ] || ok=0
for x in "$b1" "$b2" "$b4" "$b7" "$m0"; do [ -n "$x" ] && [ "$x" != "$d" ] || ok=0; done
[ $ok = 1 ] || { say "☠️ a gate failed (byte-identity at the defaults, or a knob that does not move the engine) — QUEUE 348 ABORTED"; exit 1; }

# ── 2 the statScore re-fit for h1 ────────────────────────────────────────────────────────────────────────────────────────
# Debug=true: the UCI binary sends the engine's diagnostic prints (the profile, the first-move cutoff line) nowhere otherwise
prof() { printf 'setoption name Debug value true\nsetoption name Knobs value %s\nbench\nquit\n' "$1" | "$B" 2>&1 | grep -E 'P2\.5=' | tail -1; }
pc=$(prof "ENABLE_STATSCORE_PROFILE=1"); ph=$(prof "HIST_H1=7,ENABLE_STATSCORE_PROFILE=1")
say "statScore profile ctl: ${pc:-none}"
say "statScore profile h1 : ${ph:-none}"
q() { echo "$1" | grep -oE "$2=-?[0-9]+" | head -1 | cut -d= -f2; }
lo=$(q "$ph" 'P2\.5'); md=$(q "$ph" 'P50'); hi=$(q "$ph" 'P97\.5')
[ -n "$lo" ] && [ -n "$md" ] && [ -n "$hi" ] || { say "☠️ no statScore profile for h1 — QUEUE 348 ABORTED"; exit 1; }
DIVH=$(awk -v l=$lo -v h=$hi 'BEGIN { d = int((h - l) / 2 / 1.5 + 0.5); if (d < 1) d = 1; print d }')
OFFH=$(awk -v m=$md -v d=$DIVH 'BEGIN { printf "%d", m + 422 * d / 683 }')
H1="HIST_H1=7,STATSCORE_OFFSET=$OFFH,STATSCORE_DIVISOR=$DIVH"
say "h1 arm: $H1 (ctl: STATSCORE_OFFSET 422, DIVISOR 683)"
declare -A KN=([ctl]="" [h1]="$H1" [mf0]="MOVE_FREQ_PCT=0")
ARMS=(ctl h1 mf0)

# ── 3 reads per arm ──────────────────────────────────────────────────────────────────────────────────────────────────────
for a in "${ARMS[@]}"; do
	k=""; [ -n "${KN[$a]}" ] && k="setoption name Knobs value ${KN[$a]}"
	printf 'setoption name Debug value true\n%s\nbench\nquit\n' "$k" | "$B" > "$W/bench_$a.txt" 2>&1
	bs=$(grep -oE 'solved [0-9]+/300 nodes [0-9]+' "$W/bench_$a.txt" | head -1)
	fm=$(grep -E '^\[search\] first_move_cutoff=' "$W/bench_$a.txt" | tail -1 | grep -oE 'first_move_cutoff=[0-9.]+%' )
	say "$a: bench [$bs] ($(pct "$DEF" "$bs") vs ctl) · $fm"
	printf '%s\nbench\nquit\n' "$k" | "$V" 2>&1 | grep -E 'lmr class|lmp band' | sed 's/^info string //' > "$W/probe_$a.txt"
	sed "s/^/[q348]   $a /" "$W/probe_$a.txt"
done
rate() { grep -E "^$2:" "$W/probe_$1.txt" | grep -oE '\([0-9.]+%\)' | head -1 | tr -d '()%'; }
for a in h1 mf0; do
	say "late movers $a vs ctl (raised-alpha %): lmp band improving $(rate $a 'lmp band improving') vs $(rate ctl 'lmp band improving') · not improving $(rate $a 'lmp band not improving') vs $(rate ctl 'lmp band not improving') · reduced, improving $(rate $a 'lmr class improving') vs $(rate ctl 'lmr class improving') · reduced, not improving $(rate $a 'lmr class not improving') vs $(rate ctl 'lmr class not improving')"
done

bench_one() {  # round, arm
	local k="" out
	[ -n "${KN[$2]}" ] && k="setoption name Knobs value ${KN[$2]}"
	out=$(printf '%s\nbench\nquit\n' "$k" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "[q348]   r$1 $2 $out"
}
bt() { grep -E "^\[q348\]   r[0-9]+ $1 bench" "$LOG" | awk '{print $2, $10}' | sort; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
faster() { join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}'; }
say "pinned bench x7 on core 5, three arms rotating"
for r in $(seq 1 7); do
	quiet_wait
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for j in 0 1 2; do bench_one $r "${ARMS[$(( (r + j) % 3 ))]}"; done
done
for a in "${ARMS[@]}"; do say "median $a: $(bt $a | awk '{print $2}' | med) ms over $(bt $a | wc -l) runs"; done
say "h1 / ctl $(ratio h1 ctl) (faster in $(faster h1 ctl) of 7) · mf0 / ctl $(ratio mf0 ctl) (faster in $(faster mf0 ctl) of 7)"

quiet_wait
say "equal-work ladder for h1 and mf0 (ctl = #340's coie, the same search)"
for a in h1 mf0; do
	"$PY" diagnostics/uci_ladder.py --binary "$B" --label q348_$a --knobs "${KN[$a]}" --nodes 25000,100000,249014 > "$W/lad_$a.out" 2>&1
	grep -E 'score:|FAILED|Error' "$W/lad_$a.out" | sed "s/^/[q348]   /"
done
lad() { grep -hE "$1 nodes=$2 $3 score" "$LOG" /mnt/e/chess_data/q340.log | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
for a in h1 mf0; do
	w=""; s=""; ws=0; ss=0
	for n in 25000 100000 249014; do
		dd=$(( $(lad q348_$a $n WAC) - $(lad q340_coie $n WAC) )); w="$w $(printf '%+d' $dd)"; ws=$((ws + dd))
		ee=$(( $(lad q348_$a $n STS300) - $(lad q340_coie $n STS300) )); s="$s $(printf '%+d' $ee)"; ss=$((ss + ee))
	done
	say "ladder, $a − ctl at 25k / 100k / 249k: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss)) (STS300 resolves arm-vs-arm only to ±150)"
done
say "rules: h1 → games unless WAC sum < −10, solved < 246 or time / ctl > 1.08; mf0 → games only if WAC sum ≥ −6 and time / ctl ≤ 1.02"
say "$(date) QUEUE 348 DONE"
