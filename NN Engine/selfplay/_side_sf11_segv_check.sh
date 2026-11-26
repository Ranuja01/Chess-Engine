#!/bin/bash
# 2026-11-26 ~13:45: the SF1.1 guard under a REAL crash path (register item 31's follow-up). The first check (11-26 01:05)
# injected SIGKILL, which skips the kernel core dump that WSL captures; all six real SF1.1 crashes were SIGSEGV with a ~100 MB
# dump, and each ended its leg early, while the injected SIGKILL cost raw fastchess one forfeited game only. In #298 the guard
# caught two real SIGSEGVs: one leg finished, the other stalled ~9 min after the catch at 238 / 250 with every slot idle.
# This check sends SIGSEGV (default action: core dump, as a real segfault) to one SF1.1 process at games 10 and 30 of a
# 60-game leg at -concurrency 3 (the queues' setting), raw and guarded. Fixed nodes (ours g78pgo 250k, SF1.1 320k), nice 10.
# Not timed work; refuses to start while a timed game runs.
# REGISTERED before any run:
#  R  raw: fastchess ends the leg early after the first SIGSEGV (the real failure mode). If it recovers instead (as with
#     SIGKILL), the real crashes' leg loss comes from something an injected SIGSEGV does not reproduce: recorded, not explained.
#  G  guarded: all 60 games finish; the crash log holds 2 CRASH lines and 0 GAVE UP; the leg's output never stands still for
#     more than 5 min (no stall). A stall implicates the guard: APPROVED is then removed (SF1.1 legs go back to raw + replay).
# Stall handling: an output unchanged for 5 min ⇒ a process snapshot of fastchess's tree (state, wait channel) is saved, then
# SIGINT fastchess, then SIGKILL the tree. Each leg keeps its own files (nothing is overwritten).
# Log: /mnt/e/chess_data/sf11_guard/segv_check.log.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
G78="$ND/build_uci/chess_engine_uci_g78pgo"
GUARD="$ND/selfplay/sf11_guard.py"
N11=$(tr -dc '0-9' < /mnt/e/chess_data/sf11_judge_nodes.txt 2>/dev/null); N11=${N11:-320000}
T=/tmp/sf11segv
W=/mnt/e/chess_data/sf11_guard/segv
LOG=/mnt/e/chess_data/sf11_guard/segv_check.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -rf "$T"; mkdir -p "$T" "$W"
say() { echo "[segv] $*" | tee -a "$LOG"; }
pgrep -f '[f]astchess.*tc=[0-9]' >/dev/null && { say "☠️ a timed game is running — NOT RUN"; exit 1; }
say "$(date '+%Y-%m-%d %H:%M:%S') start (SF1.1 at $N11 nodes, ours g78pgo at 250000, -concurrency 3, SIGSEGV at games 10 and 30)"
printf '#!/bin/bash\nexec python3 "%s" "%s" "%s"\n' "$GUARD" "$SF1" "$T/crash_G.log" > "$T/guarded.sh"; chmod +x "$T/guarded.sh"

sf_under() {  # pid: the SF1.1 processes below it (children and grandchildren)
	local c
	pgrep -x -P "$1" stockfish-1.1
	for c in $(pgrep -P "$1"); do pgrep -x -P "$c" stockfish-1.1; done
}
leg() {  # name, judge command
	local nm=$1 cmd=$2 FP t=$(date +%s) kg stall=0
	nice -n 10 "$FC" -engine "cmd=$G78" name=ours option.OwnBook=false nodes=250000 \
		-engine "cmd=$cmd" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11 \
		-each tc=inf -openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover \
		-resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10 \
		-srand 2611 -rounds 30 -games 2 -pgnout file=$T/$nm.pgn notation=san append=false > "$T/$nm.out" 2>&1 &
	FP=$!
	( for kg in 10 30; do
		until grep -q "Started game $kg of" "$T/$nm.out" 2>/dev/null || ! kill -0 $FP 2>/dev/null; do sleep 1; done
		kill -0 $FP 2>/dev/null || break
		sleep 3
		v=$(sf_under $FP | head -1)
		[ -n "$v" ] && kill -SEGV "$v" && echo "[segv]   $nm: SIGSEGV to SF1.1 pid $v at game $kg, $(date '+%H:%M:%S')" >> "$LOG"
	  done ) &
	local KP=$!
	while kill -0 $FP 2>/dev/null; do
		sleep 20
		if [ $(( $(date +%s) - $(stat -c %Y "$T/$nm.out" 2>/dev/null || date +%s) )) -gt 300 ]; then
			stall=1
			say "☠️ $nm: output unchanged for 5 min at $(date '+%H:%M:%S') — snapshot, then stop"
			ps -o pid,ppid,stat,wchan:24,etime,cmd --forest -g "$(ps -o sid= -p $FP | tr -d ' ')" > "$W/${nm}_stall_ps.txt" 2>&1
			tail -n 20 "$T/$nm.out" > "$W/${nm}_stall_tail.txt"
			kill -INT $FP; sleep 10
			kill -0 $FP 2>/dev/null && { pkill -KILL -P $FP; kill -KILL $FP; }
			break
		fi
	done
	wait $FP 2>/dev/null; local rc=$?
	kill $KP 2>/dev/null
	cp "$T/$nm.out" "$T/$nm.pgn" "$W/" 2>/dev/null
	say "$nm: fastchess exit $rc · $(grep -E '^Games:' "$T/$nm.out" | tail -1) · finished games in PGN $(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$T/$nm.pgn" 2>/dev/null) of 60 · disconnects/crash lines $(grep -ciE 'disconnect|crash|not responsive' "$T/$nm.out") · stall $stall · $(( $(date +%s) - t )) s"
}
leg R "$SF1"
leg G "$T/guarded.sh"
cp "$T/crash_G.log" "$W/" 2>/dev/null
say "G crash log: $(grep -c ' CRASH ' "$T/crash_G.log" 2>/dev/null) CRASH, $(grep -c ' GAVE UP ' "$T/crash_G.log" 2>/dev/null) GAVE UP (registered: 2 CRASH, 0 GAVE UP, 60 / 60 games, no stall)"
say "new WSL crash dumps during the check: $(find /mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes -maxdepth 1 -name '*stockfish-1.1*' -newer "$T/guarded.sh" 2>/dev/null | wc -l)"
say "$(date '+%H:%M:%S') SEGV CHECK DONE"
