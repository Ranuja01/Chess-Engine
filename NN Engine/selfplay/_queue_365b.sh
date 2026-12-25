#!/bin/bash
# 2026-12-24, queue #365b, between #365 and the rating: two short readings, about 45 minutes, no match.
#  A  THE 16-BYTE TT ENTRY (RECONSTRUCTION-LEVERS-PLAN section 2, T1; branch tt-pack). Same search, half the memory. base = gen 7.15 with the
#     bench's search-only time, pack = base + the narrow entry. Two profile builds from frozen sources (q365b/base, q365b/pack).
#     1 builds  2 the same nodes and verdicts, position by position, on four sets  3 time of the searches alone, x8 on core 5, rotating
#     4 the same with three copies at once on cores 3, 5, 7 (three games share the L3 cache in our matches), x4.
#  B  THE PAWN CAP WITH MARGINS THAT SHRINK WITH IT (ENDGAME-PAWN-CAP-DESIGN-2026-12-22.md section 7; branch pawn-ramp), fixed work only.
#     off, cap, capm (cap + CAP_MARGIN_PCT 100) and three controls (no cap, both margins at 95 / 90 / 85%): nodes at depth 10 on four sets and
#     the 134 drawn positions at 250,000 nodes.
# REGISTERED (before any build):
#   A: every node count identical; search time pack / base 0.98 (0.95 ... 1.00) alone, 0.97 (0.93 ... 1.00) three at once.
#   B, against off: endgame set nodes cap +10% (+6 ... +15), capm +2% (-3 ... +6); drawn positions seen cap -9 (-14 ... -3), capm -4 (-10 ... +3).
# RULES: A goes to the owner as a speed ship when every count is identical and both ratios are below 1 with 6 of 8 (alone) and 3 of 4 rounds.
#   B plays only when capm's endgame set is within +3% of off, it sees at least as many drawn positions as cap, and WAC300 solves at least 246.
# HOLDS: gaming.pause or q365b.pause before each step. Stop: touch /mnt/e/chess_data/q365b.stop. Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
export PY=/home/ranuja/anaconda3/bin/python FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess; S=/mnt/e/chess_data/sv2_speed; D=/mnt/e/chess_data/uprep_check
export W=/mnt/e/chess_data/q365b
STOP=$W.stop; PAUSE=$W.pause; GPAUSE=/mnt/e/chess_data/gaming.pause
FP="solved 253/300 nodes 18832674"
CAP="POT_V2_WIN_CAP_P1=-23,POT_V2_WIN_CAP_P2=-16,POT_V2_WIN_CAP_P3=-8,POT_V2_WIN_CAP_P4=-2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W/out"
say() { echo "[q365b] $(date '+%m-%d %H:%M:%S') $*"; }
abort() { say "☠️ $* — QUEUE 365B ABORTED"; exit 1; }
hold() { while [ -e "$PAUSE" ] || [ -e "$GPAUSE" ]; do [ -e "$STOP" ] && break; sleep 15; done; [ -e "$STOP" ] && { say "stopped before $1 — QUEUE 365B DONE (relaunch to resume)"; exit 0; }; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[1-5]\.sh|[_]queue_364b\.sh" >/dev/null; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }

say "queued; waiting for #365 to end and the box to be quiet"
until tail -2 /mnt/e/chess_data/q365.log | grep -qE "QUEUE 365 (DONE|ABORTED)" && ! tail -1 /mnt/e/chess_data/q365.log | grep -q "relaunch to resume"; do hold "the start"; sleep 60; done
q=0; while [ $q -lt 3 ]; do hold "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 20; done
say "start"

# ── builds ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
FLAGS="-Ofast -march=native -flto -fopenmp -fno-rtti -std=c++20 -mpopcnt -mbmi2 -I. -I/usr/include/eigen3 -fno-stack-protector -fcf-protection=none -fno-stack-clash-protection -U_FORTIFY_SOURCE -fno-pie -no-pie"   # as build_uci.sh
bld() {  # folder, log name, extra flags
	( cd "$W/$1" && nice -n 19 g++ $FLAGS $3 cpp_bitboard.cpp eval_v2.cpp ThreadPool.cpp search_engine.cpp position.cpp book.cpp uci_main.cpp -o build_uci/engine -pthread -flto=1 ) > "$W/out/b_$1_$2.log" 2>&1
}
pgo() {  # folder: training build, 8 games of the engine against itself, profile build
	local p=/mnt/e/chess_data/pgo_365b_$1
	rm -rf "$p"; mkdir -p "$p"
	bld $1 gen "-fprofile-generate=$p" || return 1
	"$FC" -engine cmd="$W/$1/build_uci/engine" name=a option.OwnBook=false st=0.25 -engine cmd="$W/$1/build_uci/engine" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 7140 -rounds 4 -games 2 -concurrency 1 > "$W/out/train_$1.log" 2>&1
	[ "$(ls "$p" | grep -c gcda)" -ge 7 ] || return 1
	bld $1 use "-fprofile-use=$p -fprofile-partial-training -Wmissing-profile" || return 1
	[ "$(grep -c 'Wmissing-profile' "$W/out/b_$1_use.log")" = 0 ]
}
if [ ! -e "$W/built_ok" ]; then
	hold "the builds"
	for a in base pack; do pgo $a || abort "the profile build of $a failed"; done
	bld ramp plain "" || abort "the build of ramp failed"
	touch "$W/built_ok"; say "built base, pack (with profiles) and ramp"
fi

# ── fixed depth: A's identity and B's nodes ──────────────────────────────────────────────────────────────────────────────
fpx() {  # label, folder, knobs, bench arguments
	[ -s "$W/out/n_$1" ] && return 0
	printf 'setoption name Knobs value %s\nbench%s\nquit\n' "$3" "$4" | BENCH_PER_POS=1 nice -n 10 "$W/$2/build_uci/engine" > "$W/out/n_$1.tmp" 2>&1 && mv "$W/out/n_$1.tmp" "$W/out/n_$1"
}
export -f fpx
NOP="POT_V2_WIN_CAP_P1=0"   # a switch at its default: changes nothing
declare -A KN=([base]="$NOP" [pack]="$NOP" [off]="$NOP" [cap]="$CAP" [capm]="$CAP,CAP_MARGIN_PCT=100" [m95]="RFP_MARGIN=541,FUTILITY_MARGIN_SCALE=95"
	[m90]="RFP_MARGIN=513,FUTILITY_MARGIN_SCALE=90" [m85]="RFP_MARGIN=484,FUTILITY_MARGIN_SCALE=85")
hold "the depth-10 runs"
for a in base pack off cap capm m95 m90 m85; do
	f=ramp; case $a in base|pack) f=$a; KN[$a]="SEE_PRUNE_CAPTURE_GUARD=1" ;; esac   # the ramp switches do not exist in base and pack
	for x in "wac|" "sts300| $S/sts300.txt 10" "game100| $S/game100.txt 10" "eg60| $S/eg60.txt 10"; do echo "${a}_${x%%|*}|$f|${KN[$a]}|${x#*|}"; done
done | xargs -d '\n' -P 6 -I{} bash -c 'IFS="|" read -r l f k b <<< "$1"; fpx "$l" "$f" "$k" "$b"' _ {}
bn() { grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$W/out/n_$1_$2" 2>/dev/null | head -1; }
nod() { bn $1 $2 | awk '{print $NF}'; }
for a in base pack off; do [ "$(bn $a wac)" = "$FP" ] || abort "$a is not gen 7.15: [$(bn $a wac)]"; done
bad=0; for x in wac sts300 game100 eg60; do
	[ -n "$(nod base $x)" ] && cmp -s <(grep 'bench pos' "$W/out/n_base_$x") <(grep 'bench pos' "$W/out/n_pack_$x") || { bad=1; say "☠️ base and pack part on $x"; }
done
[ $bad = 0 ] && say "A: base and pack agree on every position of the four sets (nodes, move, verdict)"
for a in cap capm m95 m90 m85; do
	say "B, depth 10, $a against off: $(for x in wac sts300 game100 eg60; do printf '%s %s (%s%%) · ' $x "$(bn $a $x | awk '{print $2}')" "$(awk -v n=$(nod $a $x) -v b=$(nod off $x) 'BEGIN { printf "%+.1f", 100 * (n / b - 1) }')"; done)"
done

# ── B: the drawn positions ───────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -s "$W/out/drawn.txt" ]; then
	hold "the drawn positions"
	nice -n 10 timeout 900 "$PY" $D/perpset.py "$W/ramp/build_uci/engine" 250000 "$NOP" "$CAP" "${KN[capm]}" "${KN[m95]}" "${KN[m90]}" "${KN[m85]}" > "$W/out/drawn.tmp" 2>&1 && mv "$W/out/drawn.tmp" "$W/out/drawn.txt"
fi
say "B, the 134 drawn positions at 250,000 nodes:"; sed 's/^/[q365b]   /' "$W/out/drawn.txt" 2>/dev/null

# ── A: time of the searches alone ────────────────────────────────────────────────────────────────────────────────────────
[ $bad = 0 ] || abort "A: no timing for a changed search"
one() { printf 'bench\nquit\n' | taskset -c $2 "$W/$1/build_uci/engine" 2>/dev/null | grep '^bench' | grep -oE 'time [0-9]+|search [0-9]+' | awk '{printf "%s ", $2}'; }   # whole time, search time
T=$W/out/time.txt; : > "$T"
for r in $(seq 1 8); do
	hold "timing round $r"; say "round $r load $(cut -d' ' -f1 /proc/loadavg)"
	for a in $([ $((r % 2)) = 1 ] && echo base pack || echo pack base); do echo "alone $r $a $(one $a 5)" >> "$T"; done
done
for r in 1 2 3 4; do
	hold "three at once, round $r"
	for a in $([ $((r % 2)) = 1 ] && echo base pack || echo pack base); do
		for c in 3 5 7; do echo "three $r $a $(one $a $c)" >> "$T.$c" & done; wait
		cat "$T".[357] | awk '{w += $4; s += $5; k = $1 " " $2 " " $3} END {print k, w / NR, s / NR}' >> "$T"; rm -f "$T".[357]
	done
done
for m in alone three; do for f in 4 5; do
	say "A, $m, $([ $f = 5 ] && echo 'the searches alone' || echo 'the whole bench'): pack / base $(awk -v m=$m -v f=$f '$1 == m {v[$2 " " $3] = $f; n[$2]} END {for (r in n) print v[r " pack"] / v[r " base"]}' "$T" | med) (faster in $(awk -v m=$m -v f=$f '$1 == m {v[$2 " " $3] = $f; n[$2]} END {for (r in n) c += v[r " pack"] < v[r " base"]; print c + 0}' "$T") of $(grep -c "^$m .* base" "$T"))"
done; done
say "$(date) QUEUE 365B DONE"
