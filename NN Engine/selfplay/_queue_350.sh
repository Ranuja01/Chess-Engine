#!/bin/bash
# 2026-12-15 (written while #346 ran; chained after #349), queue #350: REBUILD THE TWO NEW ANCHORS THAT CRASH.
# #346 (12-15 11:13) built Stockfish 1.4 and 1.5.1 under today's g++ without error, but both segfault on their first search:
# bench printed no node count, each 100-game crash check ended within 2 s with no games, and a plain `go depth 9` on 1.4 exits
# 139. SF 2.0.1 is fine. Cause, from both build logs: evaluate.cpp's SafetyTable set-up loop reads SafetyTable[i+1] at i = 99,
# one past the array (g++: "iteration 99 invokes undefined behavior [-Waggressive-loop-optimizations]"); g++ may then drop the
# loop's exit test and the loop writes past the array. In the 2009 binaries that stray read changed nothing (at i = 99 the
# inner loop starts at j = 100 and does not run), so -fno-aggressive-loop-optimizations restores their behaviour; the code
# is not changed.
# Builds go to NEW folders ($E/sf1.4-nalo, $E/sf1.5.1-nalo) from the same verified sources as #346; #346's crashing builds
# stay where they are. Each build log must show the flag in its compile lines (the "iteration 99" warning is counted and
# should be gone; the bench decides).
# Gates and crash check as #346: uciok; the id name carries the version; the options fastchess sets; bench (16 MB, 1 thread,
# depth 10, default positions; run inside the work folder, since these versions write bench.txt to the current folder);
# 100 games (50 pairs) vs production at 10+0.1, the 8moves book, concurrency 3, the RAW engine, -recover. A bench with no
# node count = still crashing: no games for that anchor.
# REGISTERED (before any run): both build; bench prints a node count; 0-2 crashes per anchor; our score (gen 7.12) vs 1.4
#   ~43%, vs 1.5.1 ~37%, ± ~10 points at 100 games (#346's registration). Still crashing ⇒ a second undefined-behaviour
#   site; reported, not chased here.
# WAITS for #349 to end (DONE or ABORTED) and the box to be quiet. HOLDS: gaming.pause before the builds and before each
# anchor's games. Stop: touch /mnt/e/chess_data/q350.stop (between anchors).
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
E=/mnt/e/chess_data/engines
PROD="$ND/build_uci/chess_engine_uci"
BOOK=/mnt/e/chess_data/books/8moves_v3/8moves_v3.pgn
L349=/mnt/e/chess_data/q349.log
W=/mnt/e/chess_data/q350
STOP=/mnt/e/chess_data/q350.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
NALO=-fno-aggressive-loop-optimizations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -f "$STOP"; mkdir -p "$W"
say() { echo "[q350] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q350]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 350 DONE (relaunch to resume)"; exit 0; }; }
quiet_wait() { local held=0; while [ -e "$GPAUSE" ]; do [ $held = 0 ] && say "held (gaming.pause)"; held=1; stopped "$1"; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_34[0-9]" >/dev/null; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }

# ── 1 wait for #349 and a quiet box ──────────────────────────────────────────────────────────────────────────────────────
say "queued; waiting for #349 to end (DONE or ABORTED) and the box to be quiet"
until over 349 "$L349"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
say "start"
quiet_wait "the builds"
MARK=$W/start.marker; : > "$MARK"
pa=$(printf 'bench\nquit\n' | "$PROD" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1)
pid=$(printf 'uci\nquit\n' | "$PROD" 2>/dev/null | grep -m1 '^id name')
say "production [$pa] · $pid"
[ -s "$BOOK" ] || { say "☠️ the book is missing — QUEUE 350 ABORTED"; exit 1; }

# ── 2 build each anchor with the flag ────────────────────────────────────────────────────────────────────────────────────
# version | verified source folder | build folder | make arguments (1.5.1's `gcc` target sets CXX itself, so its flags go
# through GCCFLAGS: the Makefile's own value plus the flag)
SPECS=(
	"1.4|$E/sf1.4_official/Stockfish-sf_1.4/src|$E/sf1.4-nalo|CXX=g++ $NALO"
	"1.5.1|$E/sf1.5.1_official/Stockfish-sf_1.5.1/src|$E/sf1.5.1-nalo|GCCFLAGS=-O3 -msse -DNDEBUG -g -Wall -fno-exceptions -fno-rtti -fno-strict-aliasing $NALO"
)
declare -A BIN
for s in "${SPECS[@]}"; do
	IFS='|' read -r v src bd marg <<< "$s"
	stopped "the build of $v"
	b="$bd/stockfish-$v"
	if [ -x "$b" ]; then say "SF $v: $b exists (a previous launch) — not rebuilt"; BIN[$v]=$b; continue; fi
	[ -e "$bd" ] && { say "☠️ SF $v: $bd exists without a binary — left alone, this anchor skipped"; continue; }
	mkdir -p "$bd" && cp -r "$src"/. "$bd"/ || { say "☠️ SF $v: copying the source failed — skipped"; continue; }
	if [ "$v" = 1.5.1 ]; then
		( cd "$bd" && nice -n 10 make gcc "$marg" > build.log 2>&1 )
	else
		( cd "$bd" && nice -n 10 make "$marg" > build.log 2>&1 )
	fi
	nf=$(grep -c -- "$NALO" "$bd/build.log"); nw=$(grep -c 'iteration 99 invokes undefined behavior' "$bd/build.log")
	if [ -x "$bd/stockfish" ] && [ "$nf" -gt 0 ]; then
		mv "$bd/stockfish" "$b" && BIN[$v]=$b && say "SF $v built: $b (compile lines with the flag: $nf; 'iteration 99' warnings: $nw, expected 0; the bench below decides)"
	else
		say "☠️ SF $v: no usable build (binary $([ -x "$bd/stockfish" ] && echo yes || echo no) · lines with the flag $nf · 'iteration 99' warnings $nw) — skipped:"
		grep -iE 'error' "$bd/build.log" | head -6 | show
	fi
done

# ── 3 gates and the crash check, per anchor ──────────────────────────────────────────────────────────────────────────────
SUM=()
seed=350001
for v in 1.4 1.5.1; do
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
	bn=$(cd "$W" && timeout 600 "$b" bench 16 1 10 default depth 2>&1 | grep -iE 'nodes searched' | grep -oE '[0-9]+' | tail -1)
	say "SF $v: uciok $ok · $id · sets ${opts[*]} · bench depth 10 nodes ${bn:-NONE}"
	{ [ "$ok" = 1 ] && echo "$id" | grep -qF "$v"; } || { say "☠️ SF $v: the UCI gate failed — no games"; SUM+=("SF $v: UCI gate failed ($id)"); continue; }
	[ -n "$bn" ] || { say "☠️ SF $v: bench printed no node count (still crashing) — no games"; SUM+=("SF $v: bench crashed"); continue; }
	quiet_wait "SF $v's games"
	tag=sf${v//./}n_q350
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
	line="SF $v (bench $bn): ${g:-NO GAMES LINE} · warnings $wn · disconnects/crashes $cr · illegal $il · time forfeits ${tf:-0} · unfinished ${uf:-0} · $(( $(date +%s) - t ))s"
	say "$line"; SUM+=("$line")
done

# ── 4 summary ────────────────────────────────────────────────────────────────────────────────────────────────────────────
say "summary (Games lines are from AlphaUX's side; 100 games ≈ ±70 Elo, information only):"
for l in "${SUM[@]}"; do echo "$l" | show; done
say "new WSL crash dumps since the start: $(find "$DUMPS" -newer "$MARK" -type f 2>/dev/null | wc -l)"
find "$DUMPS" -newer "$MARK" -type f 2>/dev/null | head -5 | show
say "rule: an anchor with > 2 crashes in 100 games is used only through the crash guard (selfplay/sf11_guard.py)"
say "$(date) QUEUE 350 DONE"
