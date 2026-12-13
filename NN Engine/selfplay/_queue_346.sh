#!/bin/bash
# 2026-12-12 (written during the owner's gaming hold; NOT launched: it runs when the block 2 tune ends, or in a tune pause),
# queue #346: GATE THREE NEW OUTSIDE ANCHORS for the absolute reads (REFERENCE-BENCH-LADDER 12-12): Stockfish 1.4 (CCRL 40/15
# 2866 ± 16), 1.5.1 (2911 ± 20) and 2.0.1 (3060 ± 19), the 64-bit rows, beside SF1.1 (≈ 2760, no row of its own).
# Sources: 1.4 and 1.5.1 = the official tags sf_1.4 / sf_1.5.1 (github official-stockfish); 2.0.1 = the JA package's src/,
# verified equal to the official sf_2.0.1 tag file for file (12-12). Each is copied to its own build folder and built with its
# own Makefile's gcc target and flags: 1.4 `make CXX=g++`; 1.5.1 `make gcc`; 2.0.1 `make build ARCH=x86-64 COMP=gcc` (the plain
# 64-bit build, no popcnt). If a build fails under today's g++, ONE retry adds -include cstring/cstdlib/cstdio and
# -fpermissive (compatibility only; the code is not changed).
# Gates per anchor: uciok; the id name carries the version; the options it has among Threads / Hash / Ponder / OwnBook are the
# ones fastchess sets (0 "have option" warnings); bench (16 MB, 1 thread, depth 10, its default positions): the node count is
# recorded as its fingerprint.
# CRASH CHECK: 100 games (50 pairs) per anchor against production (gen 7.12, build_uci/chess_engine_uci) at 10+0.1, the
# 8moves book, concurrency 3, the RAW engine (no crash guard), -recover. Counted: disconnects / stalls / crashes, illegal
# moves, time forfeits, unfinished games, warnings; new WSL crash dumps. The scores are information only (100 games ≈ ±70).
# REGISTERED (before any run): all three build (1.4 the likeliest to need the retry); 0 warnings; 0-2 crashes per anchor
#   (SF1.1: about 1 per 2,000 games); our score at 10+0.1 (gen 7.12 ≈ 2815 at 60+0.6): vs 1.4 ~43%, vs 1.5.1 ~37%, vs 2.0.1
#   ~20%, each ± ~10 points at 100 games.
# An anchor that crashes more than twice in its 100 games is usable only through a crash guard (as SF1.1 is): reported, not
# fixed here.
# HOLDS: the block 2 tune's current run if it is still running (b2_rN.pause, lifted on any exit); waits out gaming.pause
# before the builds and before each anchor's games. Stop: touch /mnt/e/chess_data/q346.stop (between anchors).
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
E=/mnt/e/chess_data/engines
PROD="$ND/build_uci/chess_engine_uci"
BOOK=/mnt/e/chess_data/books/8moves_v3/8moves_v3.pgn
TLOG=/mnt/e/chess_data/q326.log
W=/mnt/e/chess_data/q346
LOG=/mnt/e/chess_data/q346.log
STOP=/mnt/e/chess_data/q346.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -f "$STOP"; mkdir -p "$W"
say() { echo "[q346] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q346]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 346 DONE (relaunch to resume)"; exit 0; }; }
quiet_wait() { local held=0; while [ -e "$GPAUSE" ]; do [ $held = 0 ] && say "held (gaming.pause)"; held=1; stopped "$1"; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
others() { pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[b]uild_uci.sh|[_]queue_34[0-57-9]" >/dev/null; }

# ── 1 holds ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
say "start"
others && { say "☠️ another queue or build is running — QUEUE 346 ABORTED (nothing changed)"; exit 1; }
TT=$(grep -oE 'run b2_r[12] \(seed' "$TLOG" | tail -1 | awk '{print $2}')
TPAUSE=/mnt/e/chess_data/$TT.pause
if [ -z "$TT" ] || [ -e "$TPAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	say "no tune to hold ('$TT'), or its pause file already exists: touching no pause file"
else
	trap 'rm -f "$TPAUSE"; say "tune pause lifted ($TT)"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q346 anchor gate $(date)" > "$TPAUSE"
	held=0
	for i in $(seq 1 120); do
		tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && { held=1; break; }
		[ -e "$GPAUSE" ] && tail -n 3 "$TLOG" | grep -q "held by gaming.pause" && { held=1; break; }
		sleep 5
	done
	[ $held = 1 ] || { say "☠️ the tune did not report the hold — QUEUE 346 ABORTED"; exit 1; }
	say "tune held ($TT)"
	sleep 20
fi
quiet_wait "the builds"
for i in $(seq 1 60); do pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || break; sleep 10; done
pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null && { say "☠️ games are running — QUEUE 346 ABORTED"; exit 1; }
MARK=$W/start.marker; : > "$MARK"
pa=$(printf 'bench\nquit\n' | "$PROD" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1)
pid=$(printf 'uci\nquit\n' | "$PROD" 2>/dev/null | grep -m1 '^id name')
say "production [$pa] · $pid"
[ -s "$BOOK" ] || { say "☠️ the book is missing — QUEUE 346 ABORTED"; exit 1; }

# ── 2 build each anchor ──────────────────────────────────────────────────────────────────────────────────────────────────
# version | verified source folder | build folder | make arguments
SPECS=(
	"1.4|$E/sf1.4_official/Stockfish-sf_1.4/src|$E/sf1.4|CXX=g++"
	"1.5.1|$E/sf1.5.1_official/Stockfish-sf_1.5.1/src|$E/sf1.5.1|gcc"
	"2.0.1|$E/stockfish-201-ja/src|$E/sf2.0.1|build ARCH=x86-64 COMP=gcc"
)
COMPAT="-include cstring -include cstdlib -include cstdio -fpermissive"
declare -A BIN
for s in "${SPECS[@]}"; do
	IFS='|' read -r v src bd margs <<< "$s"
	stopped "the build of $v"
	b="$bd/stockfish-$v"
	if [ -x "$b" ]; then say "SF $v: $b exists (a previous launch) — not rebuilt"; BIN[$v]=$b; continue; fi
	[ -e "$bd" ] && { say "☠️ SF $v: $bd exists without a binary — left alone, this anchor skipped"; continue; }
	mkdir -p "$bd" && cp -r "$src"/. "$bd"/ || { say "☠️ SF $v: copying the source failed — skipped"; continue; }
	( cd "$bd" && nice -n 10 make $margs > build.log 2>&1 )
	if [ ! -x "$bd/stockfish" ]; then
		say "SF $v: the plain build failed ($(grep -m1 -iE 'error' "$bd/build.log" | cut -c1-150)); one retry with the compatibility flags"
		( cd "$bd" && make clean > /dev/null 2>&1; nice -n 10 make $margs CPPFLAGS="$COMPAT" > build_compat.log 2>&1 )
	fi
	if [ -x "$bd/stockfish" ]; then
		mv "$bd/stockfish" "$b" && BIN[$v]=$b && say "SF $v built: $b"
	else
		say "☠️ SF $v did not build — skipped:"; grep -iE 'error' "$bd/build_compat.log" 2>/dev/null | head -6 | show
	fi
done

# ── 3 gates and the crash check, per anchor ──────────────────────────────────────────────────────────────────────────────
SUM=()
seed=346001
for v in 1.4 1.5.1 2.0.1; do
	b=${BIN[$v]}; seed=$((seed + 1))
	[ -n "$b" ] || { SUM+=("SF $v: not built"); continue; }
	stopped "SF $v's gates"
	U=$(printf 'uci\nquit\n' | timeout 30 "$b" 2>/dev/null)
	id=$(echo "$U" | grep -m1 '^id name')
	ok=$(echo "$U" | grep -c '^uciok')
	opts=()
	for o in Threads=1 Hash=64 Ponder=false OwnBook=false; do
		echo "$U" | grep -qE "^option name ${o%%=*} type" && opts+=("option.$o")
	done
	bn=$(timeout 600 "$b" bench 16 1 10 default depth 2>&1 | grep -iE 'nodes searched' | grep -oE '[0-9]+' | tail -1)
	say "SF $v: uciok $ok · $id · sets ${opts[*]} · bench depth 10 nodes $bn"
	{ [ "$ok" = 1 ] && echo "$id" | grep -qF "$v"; } || { say "☠️ SF $v: the UCI gate failed — no games"; SUM+=("SF $v: UCI gate failed ($id)"); continue; }
	quiet_wait "SF $v's games"
	tag=sf${v//./}_q346
	t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$PROD" name=alphaux option.OwnBook=false \
		-engine "cmd=$b" name=sf$v "${opts[@]}" \
		-each tc=10+0.1 -openings file=$BOOK format=pgn order=random -srand $seed -rounds 50 -games 2 -repeat -concurrency 3 -recover \
		-resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10 \
		-pgnout file=$W/$tag.pgn notation=san nodes=true append=false > "$W/$tag.log" 2>&1
	g=$(grep -E '^Games:' "$W/$tag.log" | tail -1)
	wn=$(grep -c 'have option' "$W/$tag.log")
	cr=$(grep -ciE 'disconnect|stall|not responsive|crash' "$W/$tag.log")
	il=$(grep -ciE 'illegal' "$W/$tag.log")
	tf=$(grep -c 'loses on time' "$W/$tag.pgn" 2>/dev/null)
	uf=$(grep -c '^\[Result "\*"' "$W/$tag.pgn" 2>/dev/null)
	line="SF $v (bench $bn): $g · warnings $wn · disconnects/crashes $cr · illegal $il · time forfeits ${tf:-0} · unfinished ${uf:-0} · $(( $(date +%s) - t ))s"
	say "$line"; SUM+=("$line")
done

# ── 4 summary ────────────────────────────────────────────────────────────────────────────────────────────────────────────
say "summary (Games lines are from AlphaUX's side; 100 games ≈ ±70 Elo, information only):"
for l in "${SUM[@]}"; do echo "$l" | show; done
say "new WSL crash dumps since the start: $(find "$DUMPS" -newer "$MARK" -type f 2>/dev/null | wc -l)"
find "$DUMPS" -newer "$MARK" -type f 2>/dev/null | head -5 | show
say "rule: an anchor with > 2 crashes in 100 games is used only through the crash guard (selfplay/sf11_guard.py)"
say "$(date) QUEUE 346 DONE"
