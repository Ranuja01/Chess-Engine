#!/bin/bash
# 2027-01-01, queue #374: HOW DEEP THE NULL SEARCH GOES, build and screens only, no games (branch null-depth, 7d4ed8a). Design, tables and forecasts:
# dev_notes/active/NULL-DEPTH-DESIGN-2027-01-01.md. The null search's target stays at ply 9 from iteration 14 on.
#   d1 NULL_DEEP=1 (never more than 5 plies lost)   d2 NULL_DEEP=2 (5, and one more for every 3 plies of remaining depth above 12)
#   n  NULL_NPM_GUARD=3 (a null move with a rook or two minors, whatever the number of pawns)   nd = n + d1
#  1 Build: the match binary and a counting one.   2 Gates: switches off = gen 7.15; d1 and d2 at depth 10 should be the same search.
#  3 Count (depth 18 and 20, 60 middlegames): of the null cuts that lost more than 5 plies, how many fail when searched with 5, by remaining depth.
#  4 Nodes to depth 16 / 18 / 20 (middlegames: base d1 d2; light endings: base n nd).   5 WAC and STS300 at 1M and 2.2M nodes.   6 Five lost positions.
# REGISTERED (before any run): wrong cuts 6% at remaining depth 8 to 12 (2 ... 15), rising with it; nodes to depth 18 d1 +40% (+15 ... +100), d2 a little
#   less; WAC at 2.2M d1 +2 (-5 ... +8); n in light endings: nodes to depth 18 -25% (-50 ... 0).
# RULES: below 3% wrong at every remaining depth = the form is sound and d1, d2 close. WAC down by 10 or more over the two budgets = that arm closes.
#   Otherwise the arm plays; which games, and in what order with #372, is decided after reading this.
# Waits for #370. #372 is held by q372.pause until this file ends. HOLDS: gaming.pause before each stage. Stop: touch /mnt/e/chess_data/q374.stop.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
PY=/home/ranuja/anaconda3/bin/python
W=/mnt/e/chess_data/q374
SRC=$W/src
BIN=$SRC/build_uci/chess_engine_uci_null
AUD=$SRC/build_uci/chess_engine_uci_nullaudit
BSK=/mnt/e/chess_data/engines/berserk-3.2.1/berserk-3.2.1-nodes
SETS=/mnt/e/chess_data/sv2_speed
STOP=/mnt/e/chess_data/q374.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
declare -A ADD=([base]="HIST_PRUNE_FORM=0" [d1]="NULL_DEEP=1" [d2]="NULL_DEEP=2" [n]="NULL_NPM_GUARD=3" [nd]="NULL_NPM_GUARD=3,NULL_DEEP=1" [c]="ENABLE_HISTORY_DECAY=0")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"
say() { echo "[q374] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q374]   /" | cut -c1-330; }
release() { rm -f /mnt/e/chess_data/q372.pause; say "#372 released"; }
trap release EXIT
abort() { say "☠️ $* — QUEUE 374 ABORTED"; exit 1; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 374 DONE (relaunch to resume)"; exit 0; }; }
quiet_wait() { local held=0; while [ -e "$GPAUSE" ]; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; return 0; }

say "queued; waiting for #370 to end"
until tail -3 /mnt/e/chess_data/q370.log 2>/dev/null | grep -qE "QUEUE 370 (DONE|ABORTED)$"; do stopped "the start"; sleep 30; done
sleep 20; T0=$(date +%s)

# ── 1 build (the flags of selfplay/build_uci.sh) ─────────────────────────────────────────────────────────────────────────
if [ ! -e "$W/built_ok" ]; then
	quiet_wait "the build"; stopped "the build"
	FLAGS="-Ofast -march=native -flto -fopenmp -fno-rtti -std=c++20 -mpopcnt -mbmi2 -I. -I/usr/include/eigen3 -fno-stack-protector -fcf-protection=none -fno-stack-clash-protection -U_FORTIFY_SOURCE -fno-pie -no-pie"
	FILES="cpp_bitboard.cpp eval_v2.cpp ThreadPool.cpp search_engine.cpp position.cpp book.cpp uci_main.cpp"
	( cd "$SRC" && nice -n 10 g++ $FLAGS $FILES -o "$BIN" -pthread -flto=1 2> "$W/build_null.log" ) & p1=$!
	( cd "$SRC" && nice -n 10 g++ $FLAGS -DSV2_NULL_AUDIT $FILES -o "$AUD" -pthread -flto=1 2> "$W/build_audit.log" ) & p2=$!
	wait $p1 || { grep error "$W/build_null.log" | head -5 | show; abort "the match binary does not build"; }
	wait $p2 || { grep error "$W/build_audit.log" | head -5 | show; abort "the counting binary does not build"; }
	touch "$W/built_ok"
fi
say "built: $(md5sum "$BIN" | cut -c1-12) $(md5sum "$AUD" | cut -c1-12)"

# one fixed-depth run: binary, arm, set file, depth, output name
fd() { printf 'setoption name Knobs value %s\nbench %s %s\nquit\n' "$2" "$3" "$4" | nice -n 10 "$1" > "$W/$5" 2>&1; }
export -f fd; export W
run6() { xargs -d '\n' -P 6 -I{} bash -c 'IFS="|" read -r b k s d o <<< "$1"; fd "$b" "$k" "$s" "$d" "$o"' _ {}; }
res() { grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$W/$1" | head -1; }
nod() { res "$1" | awk '{print $NF}'; }
pct() { awk -v n="$1" -v b="$2" 'BEGIN { if (n == "" || b == "" || b == 0) print "?"; else printf "%+.1f%%", 100 * (n / b - 1) }'; }

# ── 2 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -e "$W/gates_ok" ]; then
	quiet_wait "the gates"; stopped "the gates"
	for a in base d1 d2 n nd c; do echo "$BIN|${ADD[$a]}|diagnostics/suites/wac_uci.txt|10|g_$a"; done | run6
	[ "$(res g_base)" = "solved 253/300 nodes 18832674" ] || abort "with the switches off this is not gen 7.15: [$(res g_base)]"
	touch "$W/gates_ok"
fi
for a in base d1 d2 n nd c; do say "WAC depth 10, $a: $(res g_$a) ($(pct "$(nod g_$a)" "$(nod g_base)"))"; done

# ── 3 the count ──────────────────────────────────────────────────────────────────────────────────────────────────────────
split -n l/6 -d -a 1 "$W/mid60.txt" "$W/mid_part"
for d in 18 20; do
	if [ ! -e "$W/audit${d}_ok" ]; then
		quiet_wait "the count at depth $d"; stopped "the count at depth $d"
		for p in 0 1 2 3 4 5; do echo "$AUD|${ADD[base]}|$W/mid_part$p|$d|a${d}_$p"; done | run6
		touch "$W/audit${d}_ok"
	fi
	say "depth $d, null cuts that lost more than 5 plies, searched again with 5:"
	grep -h '^\[null_audit\] rd=' "$W"/a${d}_[0-5] | sed 's/[a-z]*=//g' | awk '{n[$2] += $3; w[$2] += $4; f[$2] += $5} END {for (k = 7; k < 32; ++k) if (n[k]) printf "remaining %2d: %6d searched again, %5.1f%% below beta, %5.1f%% by a pawn or more\n", k, n[k], 100 * w[k] / n[k], 100 * f[k] / n[k]}' | show
	say "such cuts in all: $(grep -h 'cuts that lost' "$W"/a${d}_[0-5] | awk '{s += $NF} END {print s}') of $(grep -hoE 'nodes [0-9]+ time' "$W"/a${d}_[0-5] | awk '{s += $2} END {print s}') nodes"
done

# ── 4 nodes to a depth ───────────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -e "$W/depth_ok" ]; then
	quiet_wait "nodes to a depth"; stopped "nodes to a depth"
	for d in 20 18 16; do
		for a in base d1 d2; do echo "$BIN|${ADD[$a]}|$W/mid60.txt|$d|m${d}_$a"; done
		for a in base n nd; do echo "$BIN|${ADD[$a]}|$W/end40.txt|$d|e${d}_$a"; done
	done | run6
	touch "$W/depth_ok"
fi
for d in 16 18 20; do
	say "middlegames to depth $d: base $(nod m${d}_base) · d1 $(pct "$(nod m${d}_d1)" "$(nod m${d}_base)") · d2 $(pct "$(nod m${d}_d2)" "$(nod m${d}_base)")"
	say "light endings to depth $d: base $(nod e${d}_base) · n $(pct "$(nod e${d}_n)" "$(nod e${d}_base)") · nd $(pct "$(nod e${d}_nd)" "$(nod e${d}_base)")"
done

# ── 5 equal nodes at the slow clock's budget ─────────────────────────────────────────────────────────────────────────────
if [ ! -e "$W/ladder_ok" ]; then
	quiet_wait "the ladders"; stopped "the ladders"
	for a in base d1 d2 n nd; do
		nice -n 10 "$PY" diagnostics/uci_ladder.py --binary "$BIN" --label q374_$a --knobs "${ADD[$a]}" --nodes 1000000,2200000 > "$W/lad_$a" 2>&1 &
	done
	nice -n 10 "$PY" diagnostics/uci_ladder.py --binary "$BSK" --label q374_berserk --nodes 1000000,2200000 > "$W/lad_berserk" 2>&1 &
	wait; touch "$W/ladder_ok"
fi
grep -hE '^q374_' "$W"/lad_* | show

# ── 6 five positions from lost games ─────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the five positions"; stopped "the five positions"
for a in base d1 d2; do nice -n 10 "$PY" "$W/four.py" "$BIN" $a "${ADD[$a]}" 12000000 > "$W/four_$a" 2>&1 & done; wait
cat "$W"/four_base "$W"/four_d1 "$W"/four_d2 | show
say "total $(awk -v s=$(( $(date +%s) - T0 )) 'BEGIN { printf "%.0f min", s / 60 }')"
say "$(date) QUEUE 374 DONE"
