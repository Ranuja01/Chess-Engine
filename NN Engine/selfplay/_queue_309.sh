#!/bin/bash
# 2026-11-30 ~00:45, queue #309: LONE MINOR AGAINST PAWNS, the fix in games. Waits for #308. NOTHING IS INSTALLED: production
# stays g79pgo whatever the reads say; a ship is the owner's call in the morning.
# OWNER 11-29: "do the tablebase check after #308 finishes … this could be something outside of search that's worth quickly
# cleaning up, as it could cost endgame wins in tight scenarios"; 11-30 00:05: "keep things going into the morning".
# THE FIX (eval_v2.cpp win_scale_adjust; register row "Lone minor against pawns"): POT_V2_CAP_LAST=1 applies the material-class
# caps AFTER the confidence cells (a cap is the final word on its class, as in SF11 / SF15.1 / Ethereal, where the lone-minor
# draw is a replacement nothing later raises), with POT_V2_WIN_LONEMINOR=-64 (SF's SCALE_FACTOR_DRAW: a leader with no pawns and
# at most one minor scores 0 on the eg leg). Shipped today: f = 43/64 in the class (the ONEMINOR 16 cell re-raises the cap).
# Tablebase 11-29: 4,100 positions in 16 classes, the lone-minor side wins 1 (DTM 7, short), LONG 0 ⇒ the hard 0 passes.
#  1 #308 ended; production == g79pgo; nothing else running; the source edit present; the starts file built.
#  2 PGO build chess_engine_uci_g79lmpgo (gen 7.9 + the knob, default 0; profile /mnt/e/chess_data/pgo_g79lm). GATES: default
#    bench 254 / 29,326,311 == production; v1 250 / 35,310,775-778; game12 d10 == production (9/12 2,255,909); [toggles] shows
#    POT_V2_CAP_LAST=0; LIVE IN THE BINARY: game 57's final K+N vs K+P (a tablebase draw) at depth 12, control >= +100 cp, arm
#    within +-30 cp. Then game 57's moments 66 / 70 / 77 / 90 at 3.5 / 10 / 30 s, control and arm (fresh hash per search).
#  3 Cython rebuild (.so backed up to /mnt/e/chess_data/so_backup_q309) + WAC fingerprints; the mirror test (N=800 corpus +
#    the 4,100 tablebase positions of the class), control and arm; game 57's static ending read; the DTM-7 short mate under the arm.
#  4 Games WHERE IT FIRES: lm_starts.epd (built 11-30 by _make_transition_starts.py CLASSES=loneminor from the #280-#308
#    self-play and judge games: the position 4-12 moves before a game entered the class and held it 6 plies), arm vs gen 7.9,
#    10+0.1, every start twice (colours swapped), up to 600 starts, 100-start chunks, concurrency 3.
#  5 UHO self-play arm vs gen 7.9 to 2,000 g (10+0.1, 150-pair chunks, seeds 3091+): the hygiene read.
#  6 The outside judges if the self-play read is not harmful (z > -1): SF18 (1,100 nodes) seeds 309111-3 and SF1.1 seeds
#    309211-3, ctl and lm.
# REGISTERED before any game (lm = the arm, vs gen 7.9):
#  - default fingerprints identical (the knob at 0 is byte-identical by construction: no cap fires at shipped knobs).
#  - static: game 57's final reads 0.00 under the arm (shipped +1.68).
#  - mirror test: no new violation (the rule is leader-relative and board-derived).
#  - short mate: still found under the arm (DTM 7).
#  - game 57: 90 flips to Kg2 at all three times (high); 77 to Ne6 possible (low); 66 / 70 unchanged (SF11 needs d46 / d25).
#  - lm starts: arm - ctl -5 … +30 Elo, centre +10 (the arm keeps wins out of the drawn class and steers lost positions into it;
#    many starts are forced into the class either way).
#  - UHO self-play: -8 … +6, centre 0 (fires in under 1% of games; harness null #302 -3.8, z -0.68).
#  - outside judges (if run): pooled z centre 0.
#  - THE BAR (owner's choice in the morning): hygiene (memory hygiene-fixes-ship-on-not-harmful: self-play z > -1 + pooled
#    outside z > -1 + the owner's yes), or, if the owner rules the hard 0 a FORM choice, the normal +2 sigma.
# HOLDS (as #308): gaming.pause or q309.pause; the evening block 20:50-00:15; WEEKEND DAYTIME 09:00-20:50. q309.go lifts the
# evening block and the weekend-day hold. Held time plays outside-judge legs (light: one game at a time while gaming.pause
# exists or in a block). LEG WATCHDOG and stall snapshots as #308.
# RESUME (after a reboot): touch /mnt/e/chess_data/q309.resume and relaunch: the build, the Cython step and the checks are kept
# when their outputs are there, and every finished game is kept.
# Stop: touch /mnt/e/chess_data/q309.stop (between steps). Never edit this file, the binaries or the sources while it runs;
# the sources are free after "Cython build done".
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q309
GW=/mnt/e/chess_data/r309
P=/mnt/e/chess_data/pgo_g79lm
G=/mnt/e/chess_data/sv2_speed/game12.txt
PROD="$ND/build_uci/chess_engine_uci"
G79="$ND/build_uci/chess_engine_uci_g79pgo"
NEW="$ND/build_uci/chess_engine_uci_g79lmpgo"
GEN="$ND/build_uci/chess_engine_uci_g79lmgen"
BK=/mnt/e/chess_data/so_backup_q309
LM=$W/lm_starts.epd
TBJ="$ND/diagnostics/ks_sets/tablebase_labels_lone_minor.json"
BLOG=/mnt/e/chess_data/q308.log
LOG=/mnt/e/chess_data/q309.log
Q279=/mnt/e/chess_data/q279.log
NFILE=/mnt/e/chess_data/sf11_judge_nodes.txt
STOP=/mnt/e/chess_data/q309.stop
PAUSE=/mnt/e/chess_data/q309.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q309.go
RESUME=/mnt/e/chess_data/q309.resume
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
SF18_LEG_MIN=13
KS="POT_V2_CAP_LAST=1,POT_V2_WIN_LONEMINOR=-64"
KSE="POT_V2_CAP_LAST=1 POT_V2_WIN_LONEMINOR=-64"
LMMAX=600
LMCH=100
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP" "$GO"; mkdir -p "$W" "$GW"   # the pause files are the owner's: never removed here
CN=g79
show() { sed "s/^/[q309]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q309] $(date) stop file before $1 — QUEUE 309 DONE"; exit 0; }; }
kn() { case $1 in ctl) echo "" ;; lm) echo "$KS" ;; esac; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh|[_]queue_30[0-8]" >/dev/null; }
timed_ok() { local t; t=$(date +%s); [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ] && [ "$t" -lt "$CUT" ] && ! { [ "$t" -ge "$DS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
light() { local t; t=$(date +%s); [ -e "$GPAUSE" ] || { [ "$t" -ge "$DS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
late_in_block() { local t; t=$(date +%s); [ ! -e "$GPAUSE" ] && [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ $((GE - t)) -lt 6000 ]; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q309] $(date '+%H:%M') guard: games interrupted" ) & GUARD=$!; }
leg_watch() {  # leg log: unchanged for 15 min while its fastchess runs ⇒ an opponent hang ⇒ SIGINT, then SIGKILL the engines
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
		echo "[q309] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ the leg is interrupted (an engine hang)"
		ps -o pid,ppid,stat,wchan:24,etime,args --forest -s "$(ps -o sid= -p "$p" | tr -d ' ')" > "$W/stall_$(basename "$1" .log)_$(date '+%H%M').txt" 2>&1
		echo "[q309] $(date '+%H:%M') watchdog: process snapshot saved to $W/stall_$(basename "$1" .log)_$(date '+%H%M').txt"
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && { echo "[q309] $(date '+%H:%M') watchdog: fastchess still alive ⇒ SIGKILL its engines"; pkill -9 -P "$p"; }
	done ) & WATCH=$!
}
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
cnt() { local c; c=$(grep -c -- "$1" "$2" 2>/dev/null); echo "${c:-0}"; }
sp_count() { local n=0 f; for f in "$GW/$1"_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
abort() { echo "[q309] ☠️ $1 — QUEUE 309 ABORTED (production untouched)"; exit 1; }
echo "[q309] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #308 (C1 vs gen 7.9) to end"
until grep -qE 'QUEUE 308 (DONE|ABORTED)' "$BLOG" 2>/dev/null; do stopped "the start"; sleep 60; done
sleep 20

# ── 1 the machine, production, the sources, the starts ──────────────────────────────────────────────────────────────────
cmp -s "$PROD" "$G79" || abort "production is not g79pgo"
busy && abort "another job is running"
src_ok=1
grep -qF 'if (Config::POT_V2_CAP_LAST && cap_f < f) f = cap_f;' eval_v2.cpp || src_ok=0
grep -qF 'if (!Config::POT_V2_CAP_LAST && cap_f < f) f = cap_f;' eval_v2.cpp || src_ok=0
grep -qF 'inline int POT_V2_CAP_LAST = 0;' search_engine.h || src_ok=0
grep -qF 'env_int("POT_V2_CAP_LAST", Config::POT_V2_CAP_LAST)' search_engine.cpp || src_ok=0
grep -qF '" POT_V2_CAP_LAST=" << Config::POT_V2_CAP_LAST' search_engine.cpp || src_ok=0
[ "$src_ok" = 1 ] || abort "the sources are not the POT_V2_CAP_LAST edit"
NLM=$(grep -c . "$LM" 2>/dev/null); NLM=${NLM:-0}; [ "$NLM" -gt "$LMMAX" ] && NLM=$LMMAX
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q309] $START start · the arm lm = $KS · $NLM lone-minor starts in $LM"
if [ ! -e "$RESUME" ]; then
	if ls "$GW"/*.pgn >/dev/null 2>&1; then d="$GW/old_$(date +%m%d%H%M)"; mkdir -p "$d"; mv "$GW"/*.pgn "$GW"/*.log "$d"/ 2>/dev/null; echo "[q309] earlier r309 games moved to $d"; fi
fi

# ── 2 build, gates, game 57 in the binary ───────────────────────────────────────────────────────────────────────────────
stopped "the build"
if [ -e "$RESUME" ] && [ -x "$NEW" ]; then
	echo "[q309] RESUMED: the g79lmpgo build kept"
else
	echo "[q309] $(date '+%H:%M') PGO build"
	rm -rf "$P"; mkdir -p "$P"
	OUT=chess_engine_uci_g79lmgen PGO=gen PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/gen.out" 2>&1 || { grep -iE 'error' "$W/gen.out" | head -8 | show; abort "PGO gen build failed"; }
	nice -n 10 "$FC" -engine cmd="$GEN" name=a option.OwnBook=false st=0.25 -engine cmd="$GEN" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 799 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_g79lmpgo PGO=use PGO_DIR=$P nice -n 10 bash selfplay/build_uci.sh > "$W/use.out" 2>&1 || { grep -iE 'error' "$W/use.out" | head -8 | show; abort "PGO use build failed"; }
	echo "[q309] $(date '+%H:%M') UCI build done; training: $(grep -E '^Games:' "$W/train.log" | tail -1)"
fi
GATE=1
a=$(fp "$NEW" ""); b=$(fp "$PROD" ""); k=$(fp "$NEW" "$KS")
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q309] g79lmpgo default [$a] == production [$b] (254 / 29326311) · v1 [$v1] (250 / 35310775-778) · arm [$k] (information)"
[ "$a" = "solved 254/300 nodes 29326311" ] && [ "$b" = "$a" ] && echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' || GATE=0
ga=$(gfp "$NEW" ""); gb=$(gfp "$PROD" ""); gk=$(gfp "$NEW" "$KS")
echo "[q309] game12 d10: default [$ga] == production [$gb] (9/12 2255909) · arm [$gk] (information)"
[ "$ga" = "solved 9/12 nodes 2255909" ] && [ "$gb" = "$ga" ] || GATE=0
TG=$(printf "setoption name Debug value true\nbench $G 1\nquit\n" | "$NEW" 2>&1 | grep -m1 '^\[toggles\]')
TK=$(printf "setoption name Knobs value $KS\nsetoption name Debug value true\nbench $G 1\nquit\n" | "$NEW" 2>&1 | grep -m1 '^\[toggles\]')
echo "$TG" | grep -qE '(^| )POT_V2_CAP_LAST=0( |$)' && echo "[q309] [toggles] at default shows POT_V2_CAP_LAST=0" || { echo "[q309] [toggles] at default lacks POT_V2_CAP_LAST=0"; GATE=0; }
echo "[q309] [toggles] with the arm: $(echo "$TK" | grep -oE 'POT_V2_WIN_LONEMINOR=[-0-9]+ POT_V2_CAP_LAST=[0-9]+' || echo 'not shown') (information)"
[ "$GATE" = 1 ] || abort "a fingerprint gate failed — no games"
echo "[q309] ✅ fingerprints equal"
stopped "game 57 in the binary"
echo "[q309] $(date '+%H:%M') game 57 in the binary: control, then the arm (66 / 70 / 77 / 90 at 3.5 / 10 / 30 s, then the final at d12)"
[ -e "$RESUME" ] && [ -s "$W/g57_search_lm.txt" ] || {
	bash "$R" pyrun "$W/g57_search.py" BIN="$NEW" TAG=ctl > "$W/g57_search_ctl.txt" 2>&1
	bash "$R" pyrun "$W/g57_search.py" BIN="$NEW" KNOBS="$KS" TAG=lm > "$W/g57_search_lm.txt" 2>&1
}
show < "$W/g57_search_ctl.txt"; show < "$W/g57_search_lm.txt"
fc() { grep -E '^  final ' "$1" | grep -oE 'cp -?[0-9]+|mate -?[0-9]+' | head -1; }
FCT=$(fc "$W/g57_search_ctl.txt"); FLM=$(fc "$W/g57_search_lm.txt")
echo "[q309] LIVE in the binary? game 57's final (a tablebase draw) at d12: control [$FCT] (want cp >= 50; static +168) · arm [$FLM] (want cp within +-30)"
case "$FCT" in "cp "*) [ "${FCT#cp }" -ge 50 ] || GATE=0 ;; *) GATE=0 ;; esac
case "$FLM" in "cp "*) v=${FLM#cp }; [ "$v" -le 30 ] && [ "$v" -ge -30 ] || GATE=0 ;; *) GATE=0 ;; esac
[ "$GATE" = 1 ] || abort "the arm is not live in the binary (or the control does not misread) — no games"
echo "[q309] ✅ the arm is live in the binary"
T_BUILD=$(( $(date +%s) - T0 ))

# ── 3 Cython, the mirror test, the static read, the short mate ──────────────────────────────────────────────────────────
stopped "the Cython build"
if [ -e "$RESUME" ] && grep -q '^NODES: 29326311' "$W/cy_default.txt" 2>/dev/null; then
	echo "[q309] RESUMED: the Cython build kept"
else
	mkdir -p "$BK" && cp ChessAI.*.so "$BK"/ && echo "[q309] pre-#309 .so backed up to $BK" || abort "the .so backup failed (Cython not rebuilt)"
	nice -n 5 bash "$R" build 2>&1 | grep -iE 'error|copying|FAILED' | tail -n 3 | show
	ls ChessAI.*.so >/dev/null 2>&1 || { cp "$BK"/ChessAI.*.so .; abort "the Cython build left no .so (the backup restored)"; }
	bash "$R" wac q309_fp V2_PRESET=shipped > "$W/cy_default.txt" 2>&1
	bash "$R" wac q309_fp_v1 > "$W/cy_v1.txt" 2>&1
fi
echo "[q309] $(date '+%H:%M') Cython build done — the sources are free to edit"
cyr() { grep -E '^SOLVED|^NODES|^EBF' "$1" | tr '\n' ' '; }
echo "[q309] Cython shipped [$(cyr "$W/cy_default.txt")] (want 254 / 29326311) · v1 [$(cyr "$W/cy_v1.txt")] (250 / 35310778)"
grep -q 'Solved 254/300' "$W/cy_default.txt" && grep -q '^NODES: 29326311' "$W/cy_default.txt" || echo "[q309] ☠️ the Cython module's shipped fingerprint differs from the UCI binary's — the static reads below are suspect (games use the UCI binary)"
[ -s "$W/lm_class.csv" ] || /usr/bin/python3 -c 'import json, sys; print("fen"); [print(k) for k in json.load(open(sys.argv[1]))]' "$TBJ" > "$W/lm_class.csv"
for a in ctl lm; do
	ke=""; [ $a = lm ] && ke="$KSE"
	[ -e "$RESUME" ] && [ -s "$W/sym_tb_$a.txt" ] && continue
	bash "$R" pyrun diagnostics/_eval_symmetry.py N=800 V2_PRESET=shipped $ke > "$W/sym_$a.txt" 2>&1
	bash "$R" pyrun diagnostics/_eval_symmetry.py N=5000 IN="$W/lm_class.csv" V2_PRESET=shipped $ke > "$W/sym_tb_$a.txt" 2>&1
	bash "$R" pyrun "$W/g57_static.py" V2_PRESET=shipped $ke > "$W/g57_static_$a.txt" 2>&1
done
for a in ctl lm; do
	echo "[q309] mirror test $a: corpus N=800 [$(grep -m1 'tested' "$W/sym_$a.txt" | sed 's/^ *//')] · the class (tablebase positions) [$(grep -m1 'tested' "$W/sym_tb_$a.txt" | sed 's/^ *//')]"
done
echo "[q309] game 57 static, final K+N vs K+P (White's view): control [$(grep '^  final' "$W/g57_static_ctl.txt" | grep -oE 'White [-+0-9.]+')] (shipped +1.68) · arm [$(grep '^  final' "$W/g57_static_lm.txt" | grep -oE 'White [-+0-9.]+')] (registered 0.00)"
[ -e "$RESUME" ] && [ -s "$W/short_mate_lm.txt" ] || env V2_PRESET=shipped POT_V2_CAP_LAST=1 POT_V2_WIN_LONEMINOR=-64 FENS="$W/short_mate.fen" MAX_DEPTH=12 \
	bash "$R" pyrun diagnostics/_draw_short_mate_demo.py > "$W/short_mate_lm.txt" 2>&1
echo "[q309] the DTM-7 lone-minor win under the arm: $(grep -E 'mate found in' "$W/short_mate_lm.txt") (registered: found)"
grep -F '8/n7/B7/8/4p3' "$W/short_mate_lm.txt" | show

# ── 4 games where it fires: the lone-minor starts ────────────────────────────────────────────────────────────────────────
NOW=$(date +%s); GS=$(date -d 'today 20:50' +%s)
[ "$NOW" -lt "$(date -d 'today 00:15' +%s)" ] && GS=$(date -d 'yesterday 20:50' +%s)
GE=$(( GS + 12300 )); CUT=$(( GE + 37500 ))
DS=$GS; [ "$(date -d @$GS +%u)" -ge 6 ] && DS=$(( GS - 42600 ))
echo "[q309] $(date '+%H:%M') holds: no timed work $(date -d @$DS '+%a %H:%M') to $(date -d @$GE '+%a %H:%M') unless q309.go; q309.pause or gaming.pause holds; cutoff $(date -d @$CUT '+%a %H:%M')"
N11=$(cat "$NFILE" 2>/dev/null | tr -dc '0-9')
[ -z "$N11" ] && N11=$(grep -E '^\[q279\] +SF1\.1 +[0-9]+ nodes:' "$Q279" | awk '{ gsub(/%/, "", $7); d = $7 - 50; if (d < 0) d = -d; if (best == "" || d < bd) { best = $3; bd = d; sc = $7 } } END { if (best != "" && sc >= 35 && sc <= 65) print best }')
echo "[q309] SF1.1 judge: ${N11:-none} nodes · crash guard $([ -e "$GOK" ] && echo 'APPROVED now (each leg re-checks)' || echo 'not approved (raw SF1.1)')"
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
LMCOMMON="-repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
LEGS="g18:1:ctl g18:1:lm s11:1:lm s11:1:ctl g18:2:lm g18:2:ctl s11:2:ctl s11:2:lm g18:3:ctl g18:3:lm s11:3:lm s11:3:ctl"
T_EX=0; T_EXP=0; N_EXP=0; T_LM=0; T_SP=0; T_WAIT=0; FAILED=" "; TRIED=" "
leg_seed() { case $1 in g18) echo $((309110 + $2)) ;; s11) echo $((309210 + $2)) ;; esac; }
leg_done() { grep -qE '^Games: 250,' "$O/${1}_q309_s$(leg_seed $1 $2)_$3.log" 2>/dev/null; }
next_leg() {
	local L j s a
	for L in $LEGS; do
		IFS=: read -r j s a <<< "$L"
		[ "$j" = s11 ] && [ -z "$N11" ] && continue
		case "$FAILED" in *" $L "*) continue ;; esac
		leg_done $j $s $a || { echo "$j $s $a"; return; }
	done
}
s11cmd() {
	S11CMD=$SF1; S11LOG=""
	[ -e "$GOK" ] || return 0
	mkdir -p /tmp/q309_g; S11LOG=$W/sf11_crashes_s$1_$2.log
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q309_g/s$1_$2.sh
	chmod +x /tmp/q309_g/s$1_$2.sh; S11CMD=/tmp/q309_g/s$1_$2.sh
}
ext_chunk() {  # judge (g18 | s11), seed, arm
	local j=$1 seed=$2 a=$3 k f=$O/${1}_q309_s$2_$3.log opp t cj=3 gl=""
	light && cj=1
	stopped "$j $seed $a"
	k=$(kn $a); [ -n "$k" ] && k="option.Knobs=$k"
	case $j in
		g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
		s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
	esac
	t=$(date +%s)
	: > "$f"; leg_watch "$f"
	nice -n 5 "$FC" -engine "cmd=$NEW" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
		-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=$O/${j}_q309_s${seed}_$a.pgn notation=san nodes=true append=false > "$f" 2>&1
	kill $WATCH 2>/dev/null
	LEG_S=$(( $(date +%s) - t ))
	[ "$j" = s11 ] && { [ -n "$S11LOG" ] && gl=" · guarded: $(cnt ' CRASH ' "$S11LOG") crashes caught, $(cnt ' GAVE UP ' "$S11LOG") gave up" || gl=" · raw SF1.1"; }
	echo "[q309] $(date '+%H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' "$f") · ${LEG_S}s · concurrency $cj$gl"
}
run_leg() {
	ext_chunk $1 $(leg_seed $1 $2) $3
	leg_done $1 $2 $3 && return 0
	case "$TRIED" in
		*" $1:$2:$3 "*) FAILED="$FAILED$1:$2:$3 "; echo "[q309] ☠️ leg $1 $2 $3 incomplete twice — given up" ;;
		*) TRIED="$TRIED$1:$2:$3 "
		   local base=$O/${1}_q309_s$(leg_seed $1 $2)_$3
		   mv -f "$base.log" "$base.try1.log" 2>/dev/null; mv -f "$base.pgn" "$base.try1.pgn" 2>/dev/null
		   echo "[q309] leg $1 $2 $3 incomplete: its files kept as .try1, replayed once" ;;
	esac
}
held() {
	local t L
	t=$(date +%s)
	until timed_ok || [ "$(date +%s)" -ge "$CUT" ]; do
		stopped "a hold"
		L=$(next_leg)
		late_in_block && L=""
		if [ -n "$L" ]; then
			echo "[q309] $(date '+%H:%M') timed work held ⇒ an outside-judge leg on the free box: $L$(light && echo ' (light: one game at a time)')"
			run_leg $L; T_EXP=$(( T_EXP + LEG_S )); N_EXP=$((N_EXP + 1))
			timed_ok && echo "[q309] $(date '+%H:%M') the hold lifted during that leg; timed games resume now"
		else
			sleep 30
		fi
	done
	T_WAIT=$(( T_WAIT + $(date +%s) - t ))
}
NCH=$(( (NLM + LMCH - 1) / LMCH ))
declare -A LMTRY
lm_size() { local s=$(( $1 * LMCH )); [ $(( NLM - s )) -lt $LMCH ] && echo $(( NLM - s )) || echo $LMCH; }
lm_full() { [ "$(finished "$GW/lm_c$1.pgn")" -ge $(( 2 * $(lm_size $1) )) ]; }
lm_left() { local k n=0; for ((k = 0; k < NCH; k++)); do lm_full $k || [ "${LMTRY[$k]:-0}" -ge 2 ] || n=$((n + 1)); done; echo $n; }
lm_count() { local n=0 f; for f in "$GW"/lm_c*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
lm_chunk() {  # chunk index: starts k*LMCH+1 … from its own EPD slice; replayed whole until it finishes, at most twice per run
	local k=$1 n f t
	n=$(lm_size $k); f=$GW/lm_c$k
	lm_full $k && return 0
	[ "${LMTRY[$k]:-0}" -ge 2 ] && return 0
	LMTRY[$k]=$(( ${LMTRY[$k]:-0} + 1 ))
	[ -e "$f.pgn" ] && { mv -f "$f.pgn" "$GW/partial_lm_c${k}_$(date +%H%M).pgn"; mv -f "$f.log" "$GW/partial_lm_c${k}_$(date +%H%M).log" 2>/dev/null; }
	sed -n "$((k * LMCH + 1)),$((k * LMCH + n))p" "$LM" > "$W/lm_c$k.epd"
	echo "[q309] $(date '+%H:%M') lone-minor starts chunk $k: starts $((k * LMCH + 1))-$((k * LMCH + n)), $n pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=lm option.OwnBook=false "option.Knobs=$KS" tc=10+0.1 timemargin=250 \
		-engine "cmd=$NEW" name=$CN option.OwnBook=false tc=10+0.1 timemargin=250 \
		-openings file="$W/lm_c$k.epd" format=epd order=sequential $LMCOMMON -srand $((30900 + k)) -rounds $n -games 2 \
		-pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null; T_LM=$(( T_LM + $(date +%s) - t ))
	echo "[q309] $(date '+%H:%M') lm c$k: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
}
if [ "$NLM" -ge 100 ]; then
	echo "[q309] $(date '+%H:%M') == games where it fires: lm vs gen 7.9 from $NLM lone-minor starts ($NCH chunks of up to $LMCH), each twice"
	while [ "$(lm_left)" -gt 0 ] && [ "$(date +%s)" -lt "$CUT" ]; do
		held
		for ((k = 0; k < NCH; k++)); do timed_ok || break; stopped "a lone-minor chunk"; lm_chunk $k; done
	done
	echo "[q309] pooled lone-minor starts, lm vs gen 7.9 ($(lm_count) finished of $((2 * NLM)); registered -5 … +30, centre +10):"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/lm_c*.pgn --p1 lm 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled_lm.txt"
	show < "$W/pooled_lm.txt"
else
	echo "[q309] ☠️ only $NLM lone-minor starts (< 100) — the where-it-fires venue skipped"
fi

# ── 5 UHO self-play, the hygiene read ───────────────────────────────────────────────────────────────────────────────────
SEQ=$(ls "$GW"/lm_s*.pgn 2>/dev/null | wc -l)
sp_chunk() {
	local a=lm n left pairs seed f t
	n=$(sp_count $a); left=$(( (2000 - n + 1) / 2 )); [ $left -le 0 ] && return 1
	pairs=$(( left < 150 ? left : 150 )); SEQ=$((SEQ + 1)); seed=$((3090 + SEQ)); f=$GW/${a}_s$seed
	echo "[q309] $(date '+%H:%M') self-play $a: $n finished, chunk seed $seed, $pairs pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" -engine "cmd=$NEW" name=$a option.OwnBook=false "option.Knobs=$KS" tc=10+0.1 timemargin=250 \
		-engine "cmd=$NEW" name=$CN option.OwnBook=false tc=10+0.1 timemargin=250 \
		$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
	echo "[q309] $(date '+%H:%M') $a s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	return 0
}
sp_loop() { while timed_ok; do stopped "a self-play chunk"; sp_chunk || break; done; }
echo "[q309] $(date '+%H:%M') == UHO self-play lm vs gen 7.9 to 2,000 games"
while [ "$(sp_count lm)" -lt 2000 ] && [ "$(date +%s)" -lt "$CUT" ]; do
	held
	sp_loop
done
SPN=$(sp_count lm)
echo "[q309] pooled UHO self-play lm vs gen 7.9 ($SPN finished; registered -8 … +6, centre 0):"
timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/lm_s*.pgn --p1 lm 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled.txt"
show < "$W/pooled.txt"
LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/pooled.txt" | head -1 | sed 's/(95% //')
HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/pooled.txt" | head -1 | sed 's/… //; s/)//')
Z=$(awk -v l="$LO" -v h="$HI" 'BEGIN { if (l == "" || h == "") print "?"; else printf "%+.2f", ((l + h) / 2) / ((h - l) / 3.92) }')
if [ "$SPN" -lt 2000 ]; then VERDICT="INCOMPLETE ($SPN of 2,000 by the cutoff)"
elif awk -v z="$Z" 'BEGIN { exit !(z != "?" && z + 0 > -1) }'; then VERDICT="NOT HARMFUL"
else VERDICT="HARMFUL"; fi
echo "[q309] self-play read: $VERDICT (95% $LO … $HI, z $Z; the hygiene bar is z > -1; +2 sigma = lower > 0: $(awk -v l="$LO" 'BEGIN { print (l != "" && l + 0 > 0) ? "yes" : "no" }'))"
JUDGE=0; [ "$VERDICT" = "NOT HARMFUL" ] && JUDGE=1

# ── 6 the outside judges ─────────────────────────────────────────────────────────────────────────────────────────────────
if [ "$JUDGE" = 1 ]; then
	echo "[q309] $(date '+%H:%M') self-play not harmful ⇒ the outside judges: SF18 3 seeds, SF1.1 ${N11:-(not calibrated: skipped)} 3 seeds, ctl and lm ($N_EXP legs already played while timed work was held)"
	L=$(next_leg)
	while [ -n "$L" ] && [ "$(date +%s)" -lt "$CUT" ]; do run_leg $L; T_EX=$(( T_EX + LEG_S )); L=$(next_leg); done
else
	echo "[q309] self-play $VERDICT ⇒ no further outside-judge legs; $N_EXP legs played while timed work was held are information only"
fi
row() {
	grep -E '^Games:' "$3" 2>/dev/null | tail -1 | awk -v s=$1 -v a=$2 '{ gsub(/,/, ""); for (i = 1; i <= NF; i++) { if ($i == "Games:") n = $(i+1); if ($i == "Wins:") w = $(i+1); if ($i == "Losses:") l = $(i+1); if ($i == "Draws:") d = $(i+1) } if (n == 250) print s, a, n, w, l, d }'
}
cmpr() {
	awk -v A=$1 -v B=$2 -v lab="$4" '
		{ if ($2 == A) { hA[$1] = 1; nA[$1] = $3; wA[$1] = $4; dA[$1] = $6 } if ($2 == B) { hB[$1] = 1; nB[$1] = $3; wB[$1] = $4; dB[$1] = $6 } }
		END {
			for (k in hA) if (hB[k]) { na += nA[k]; wa += wA[k]; da += dA[k]; nb += nB[k]; wb += wB[k]; db += dB[k]; seeds++ }
			if (na == 0 || nb == 0) { printf "  %s %-5s - %-5s: no shared seeds\n", lab, A, B; exit }
			sa = (wa + da / 2) / na; va = ((wa + da / 4) / na - sa * sa) / na
			sb = (wb + db / 2) / nb; vb = ((wb + db / 4) / nb - sb * sb) / nb
			d = sa - sb; se = sqrt(va + vb)
			printf "  %s %-5s - %-5s (%d seeds, %d / %d games): %.1f%% vs %.1f%%  %+.2f pp  ± %.2f (95%%)  z %+.2f\n", lab, A, B, seeds, na, nb, 100 * sa, 100 * sb, 100 * d, 196 * se, d / se
		}' $3
}
for j in g18 s11; do
	for f in $O/${j}_q309_s*_*.log; do [ -e "$f" ] || continue; b=$(basename $f .log); b=${b#${j}_q309_s}; row ${b%%_*} ${b#*_} $f; done > /tmp/q309_$j.txt
done
cat /tmp/q309_g18.txt /tmp/q309_s11.txt > /tmp/q309_ext.txt
OPZ=""
if [ -s /tmp/q309_ext.txt ]; then
	echo "[q309] $(date) per leg (seed arm games W L D; ctl = gen 7.9):"; { sed 's/^/SF18 /' /tmp/q309_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q309_s11.txt; } | show
	echo "[q309] outside read (pooled SF18 + SF1.1: lm - ctl z > -1 for the hygiene bar), and each judge alone:"
	cmpr lm ctl /tmp/q309_ext.txt "POOLED" > /tmp/q309_pooled_ext.txt
	{ cat /tmp/q309_pooled_ext.txt; cmpr lm ctl /tmp/q309_g18.txt "SF18  "; cmpr lm ctl /tmp/q309_s11.txt "SF1.1 "; } | show
	OPZ=$(grep -oE 'z [+-][0-9.]+$' /tmp/q309_pooled_ext.txt | sed 's/z //')
fi
CR=0; GU=0; for f in $W/sf11_crashes_s*.log; do [ -e "$f" ] || continue; CR=$((CR + $(cnt ' CRASH ' "$f"))); GU=$((GU + $(cnt ' GAVE UP ' "$f"))); done
echo "[q309] SF1.1 crash guard over every guarded leg: $CR crashes caught and restarted, $GU gave up (bestmove 0000)"
if [ "$JUDGE" = 1 ] && awk -v z="$OPZ" 'BEGIN { exit !(z != "" && z + 0 > -1) }'; then
	echo "[q309] ✅ the hygiene bar is MET (self-play z $Z > -1, outside pooled z $OPZ > -1) ⇒ the owner's yes ⇒ POT_V2_CAP_LAST 1 + POT_V2_WIN_LONEMINOR -64 into the shipped preset (a new build); nothing installed here"
else
	echo "[q309] the hygiene bar NOT met (self-play $VERDICT z $Z, outside pooled z ${OPZ:-not run}) ⇒ nothing ships; the owner decides"
fi
TOT=$(( $(date +%s) - T0 ))
echo "[q309] TIME: build + gates + game 57 $(hrs ${T_BUILD:-0}) · lone-minor starts $(hrs $T_LM) · self-play $(hrs $T_SP) · held $(hrs $T_WAIT), of which judge legs $(hrs $T_EXP) ($N_EXP legs) · judges after self-play $(hrs $T_EX) · total $(hrs $TOT)"
echo "[q309] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
rm -f "$RESUME"
echo "[q309] $(date) QUEUE 309 DONE"
