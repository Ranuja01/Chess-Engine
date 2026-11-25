#!/bin/bash
# 2026-11-25: the check of selfplay/sf11_guard.py (the UCI crash guard around the unchanged SF1.1 binary; register item 27)
# before any queue uses it. Fixed nodes, -concurrency 1, nice 10: not timed work, so it may run beside node-limited judge
# legs, never while a TIMED fastchess runs (refuses then). Every fault is injected with SIGKILL on an SF1.1 process that
# descends from THIS script's fastchess or proxy only (other queues' SF1.1 processes are never touched), and SIGKILL leaves no
# WSL crash dump.
#  F  unit: one UCI session through the guard; SF1.1 killed once mid-search ⇒ a bestmove still comes and the crash log has
#     1 CRASH line; then killed 3 times on one go ⇒ "bestmove 0000" and a GAVE UP line.
#  A / C  two raw legs (20 g each, same seed): SF1.1 at fixed nodes must replay identically (else B cannot be read).
#  B  the same leg through the guard: its moves must equal A's (the guard is transparent when nothing crashes).
#  D  raw, 4 g, SF1.1 killed in game 2: what fastchess does today (registered: fastchess itself ends early, as in #293).
#  E  guarded, 4 g, SF1.1 killed in game 2: all 4 games finish, the crash log has 1 CRASH line.
# Log: /mnt/e/chess_data/sf11_guard/check.log.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
G77="$ND/build_uci/chess_engine_uci_g77pgo"
GUARD="$ND/selfplay/sf11_guard.py"
N11=$(tr -dc '0-9' < /mnt/e/chess_data/sf11_judge_nodes.txt 2>/dev/null); N11=${N11:-320000}
T=/tmp/sf11g
W=/mnt/e/chess_data/sf11_guard
LOG=$W/check.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -rf "$T"; mkdir -p "$T" "$W"
say() { echo "[sf11g] $*" | tee -a "$LOG"; }
# Starts only once #297's timed self-play is over (its HYGIENE read, or its end), never in the gap between two chunks.
say "$(date '+%Y-%m-%d %H:%M:%S') queued: waiting for #297's self-play to end"
END=$(( $(date +%s) + 86400 ))
until grep -qE 'HYGIENE read|QUEUE 297 (DONE|ABORTED)' /mnt/e/chess_data/q297.log 2>/dev/null; do
	[ "$(date +%s)" -lt "$END" ] || { say "☠️ #297's self-play did not end within 24 h — NOT RUN"; exit 1; }
	sleep 60
done
sleep 30
pgrep -f '[f]astchess.*tc=[0-9]' >/dev/null && { say "☠️ a timed game is running — NOT RUN"; exit 1; }
say "$(date '+%Y-%m-%d %H:%M:%S') start (SF1.1 at $N11 nodes, ours g77pgo at 250000)"
printf '#!/bin/bash\nexec python3 "%s" "%s" "%s"\n' "$GUARD" "$SF1" "$T/crash_leg.log" > "$T/guarded.sh"; chmod +x "$T/guarded.sh"

# ── F: the unit check (a coprocess speaks UCI to the guard) ─────────────────────────────────────────────────────────────
kids() { pgrep -x -P "$1" stockfish-1.1; }
upto() {  # pattern, seconds: reads the guard's output until a line matches; prints that line
	local l end=$(( $(date +%s) + $2 ))
	while [ "$(date +%s)" -lt "$end" ]; do
		IFS= read -r -t 5 l <&"${P[0]}" || continue
		case "$l" in $1*) echo "$l"; return 0 ;; esac
	done
	return 1
}
unit() {  # kills, log: one go of 30M nodes, SF1.1 killed $1 times (1 s apart)
	local n=$1 lg=$2 i b
	coproc P { exec python3 "$GUARD" "$SF1" "$lg"; }
	local PP=$P_PID
	echo uci >&"${P[1]}"; upto uciok 20 >/dev/null || { echo "no uciok"; return; }
	echo "setoption name Hash value 16" >&"${P[1]}"; echo isready >&"${P[1]}"; upto readyok 20 >/dev/null || { echo "no readyok"; return; }
	echo ucinewgame >&"${P[1]}"; echo "position startpos moves e2e4 e7e5" >&"${P[1]}"; echo "go nodes 30000000" >&"${P[1]}"
	for i in $(seq "$n"); do sleep 1; kill -KILL $(kids $PP) 2>/dev/null; done
	b=$(upto bestmove 180) || b="no bestmove"
	echo quit >&"${P[1]}"; wait $PP 2>/dev/null
	echo "$b · crash log: $(grep -c ' CRASH ' "$lg" 2>/dev/null) CRASH, $(grep -c ' GAVE UP ' "$lg" 2>/dev/null) GAVE UP"
}
say "F1 one kill mid-search: $(unit 1 "$T/f1.log")   (expected: a real bestmove, 1 CRASH, 0 GAVE UP)"
say "F2 three kills on one go: $(unit 3 "$T/f2.log")   (expected: bestmove 0000, 3 CRASH, 1 GAVE UP)"
cp "$T"/f*.log "$W/" 2>/dev/null

# ── A / B / C / D / E: fastchess legs ───────────────────────────────────────────────────────────────────────────────────
leg() {  # name, judge command, rounds, kill-in-game (0 = none)
	local nm=$1 cmd=$2 rounds=$3 kg=$4 FP t=$(date +%s)
	nice -n 10 "$FC" -engine "cmd=$G77" name=ours option.OwnBook=false nodes=250000 \
		-engine "cmd=$cmd" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11 \
		-each tc=inf -openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 1 -recover \
		-resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10 \
		-srand 2701 -rounds "$rounds" -games 2 -pgnout file=$T/$nm.pgn notation=san append=false > "$T/$nm.out" 2>&1 &
	FP=$!
	if [ "$kg" -gt 0 ]; then
		( until grep -q "Started game $kg of" "$T/$nm.out" 2>/dev/null || ! kill -0 $FP 2>/dev/null; do sleep 1; done
		  sleep 3
		  for c in $(pgrep -P $FP); do kids "$c"; done | head -1 | xargs -r kill -KILL   # guarded: SF1.1 under the proxy
		  kids $FP | xargs -r kill -KILL                                                  # raw: SF1.1 under fastchess
		  echo "[sf11g]   $nm: SF1.1 killed in game $kg at $(date '+%H:%M:%S')" >> "$LOG" ) &
	fi
	wait $FP; local rc=$?
	cp "$T/$nm.out" "$T/$nm.pgn" "$W/" 2>/dev/null
	say "$nm: fastchess exit $rc · $(grep -E '^Games:' "$T/$nm.out" | tail -1) · finished games in PGN $(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$T/$nm.pgn" 2>/dev/null) · disconnects $(grep -ciE 'disconnect|crash|not responsive' "$T/$nm.out") · $(( $(date +%s) - t )) s"
}
moves() { grep -v '^\[' "$1" | sed -E 's/\{[^}]*\}//g' | tr -s ' \n' ' '; }
leg A "$SF1" 10 0
leg B "$T/guarded.sh" 10 0
leg C "$SF1" 10 0
[ "$(moves "$T/A.pgn")" = "$(moves "$T/C.pgn")" ] && AC=SAME || AC=DIFFERENT
[ "$(moves "$T/A.pgn")" = "$(moves "$T/B.pgn")" ] && AB=SAME || AB=DIFFERENT
say "determinism raw A vs raw C: $AC · TRANSPARENCY raw A vs guarded B: $AB (crash log during B: $(grep -c ' CRASH ' "$T/crash_leg.log" 2>/dev/null) lines, expected 0)"
rm -f "$T/crash_leg.log"
leg D "$SF1" 2 2
leg E "$T/guarded.sh" 2 2
say "E crash log: $(grep -c ' CRASH ' "$T/crash_leg.log" 2>/dev/null) CRASH (expected 1; E must finish all 4 games)"
cp "$T/crash_leg.log" "$W/crash_E.log" 2>/dev/null
say "$(date '+%H:%M:%S') SF11G CHECK DONE"
