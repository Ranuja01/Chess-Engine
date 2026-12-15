#!/bin/bash
# 2026-12-15 (written while block 2's run 2 finished; the owner asked for the box to keep running through 12-16), queue #349:
# THE HISTORY PROGRAM'S GAMES (dev_notes/active/S3-HISTORY-PROGRAM-2026-12-12.md §8). Waits for #346 and #347 to end (DONE or
# ABORTED: independent of both). Baseline = gen 7.12: block 2 agreed on no lever (spsa_agree b2_r1 b2_r2, 12-15), so #347 ships
# nothing and the baseline #347 was to set is gen 7.12.
# Binary: build_uci/chess_engine_uci_h1 (#348's plain build) for BOTH sides; at defaults it is gen 7.12's search (gate below).
#   h1  = HIST_H1=7,STATSCORE_OFFSET=2952,STATSCORE_DIVISOR=4779 (the hygiene bundle with the statScore re-fitted, #348)
#   mf0 = MOVE_FREQ_PCT=0 (the owner's ablation of move frequency)
#  1 gates: h1 binary default == gen 7.12 (253 / 21,484,635); h1 == 254 / 20,379,868 and mf0 == 250 / 21,589,006 (#348's
#    fingerprints); preflight 0 "have option" warnings per arm.
#  2 leg H: h1 vs ctl, 10+0.1 UHO, 2,000 g (seeds 349001+).
#    REGISTERED (12-15, before any game): centre +4, band −6 … +14. Basis (#348): time to depth 0.946 (≈ +4 at this TC),
#    first-move cutoffs +1.03 points, WAC ladder +7, late movers in the not-improving classes 13-16% less often raise alpha.
#    RULE (memory hygiene-fixes-ship-on-not-harmful; the owner judged the bundle as ONE, 12-12): z > −1 ⇒ C and the judges,
#    then the owner's yes; z ≤ −1 ⇒ no ship, the bits (1 / 2 / 4) are read alone later. 95% lower bound > 0 = a gain.
#  3 leg M: mf0 vs ctl, 10+0.1 UHO, 2,000 g (seeds 349101+). Information for the owner (move frequency is the owner's term).
#    REGISTERED: centre −1, band −9 … +7 (#348: time 0.999, WAC ladder 0, nodes +0.5%).
#    Meaning: lower bound > 0 ⇒ move frequency costs (removal goes to the owner); upper bound < 0 ⇒ it earns its place;
#    otherwise unresolved, and it stays.
#  4 H not harmful ⇒ C: h1 vs ctl at 40+0.4, 1,000 g (seeds 349201+), then the judges (SF18 @ 1,100 nodes seeds 349311-3,
#    SF1.1 @ 320k through the crash guard seeds 349411-3; ctl and h1, 250 g each, ours at 250,000 nodes; the hygiene rule:
#    pooled z > −1).
#    Order H, M, then C and the judges: M is read before the long C leg, so both 10+0.1 answers come first.
# HOLDS for the timed legs (H, M, C): gaming.pause or q349.pause. The judges are node-limited: under gaming.pause at
# concurrency 1. Stop: touch /mnt/e/chess_data/q349.stop (between chunks). Never edit this file or the binary while it runs.
# Resume after a reboot by relaunching: finished chunks and legs are counted from their files, nothing is replayed.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
GW=/mnt/e/chess_data/r349
W=/mnt/e/chess_data/q349
ENG="$ND/build_uci/chess_engine_uci_h1"
L346=/mnt/e/chess_data/q346.log
L347=/mnt/e/chess_data/q347.log
STOP=/mnt/e/chess_data/q349.stop
PAUSE=/mnt/e/chess_data/q349.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 253/300 nodes 21484635"
H1="HIST_H1=7,STATSCORE_OFFSET=2952,STATSCORE_DIVISOR=4779"
H1FP="solved 254/300 nodes 20379868"
MF0="MOVE_FREQ_PCT=0"
MF0FP="solved 250/300 nodes 21589006"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
show() { sed "s/^/[q349]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q349] $(date) stop file before $1 — QUEUE 349 DONE (relaunch to resume)"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_34[0-8]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }

# ── 1 wait for #346 and #347, the gates ──────────────────────────────────────────────────────────────────────────────────
echo "[q349] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #347 to end (DONE or ABORTED) and #346 not to be running"
until over 347 "$L347" && ! pgrep -f "[_]queue_346" >/dev/null; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q349] $START start"
a=$(fp "$ENG" ""); h=$(fp "$ENG" "$H1"); m=$(fp "$ENG" "$MF0")
echo "[q349] h1 binary default [$a] (want $DEF) · h1 [$h] (want $H1FP) · mf0 [$m] (want $MF0FP)"
[ "$a" = "$DEF" ] && [ "$h" = "$H1FP" ] && [ "$m" = "$MF0FP" ] || { echo "[q349] ☠️ a gate failed — QUEUE 349 ABORTED"; exit 1; }
pre() {  # arm name, knobs
	rm -f /tmp/q349_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$ENG" name=$1 option.OwnBook=false "option.Knobs=$2" st=0.05 restart=on \
		-engine "cmd=$ENG" name=ctl option.OwnBook=false st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q349_pre.engine.log level=info engine=true > /tmp/q349_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q349_pre.log)
	echo "[q349] preflight $1: $(grep -E '^Games:' /tmp/q349_pre.log | tail -1) · warnings $wn · echoes the knob $(grep -cF "$2" /tmp/q349_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q349_pre.log
}
pre h1 "$H1" || { echo "[q349] ☠️ preflight failed — QUEUE 349 ABORTED"; exit 1; }
pre mf0 "$MF0" || { echo "[q349] ☠️ preflight failed — QUEUE 349 ABORTED"; exit 1; }

# ── timed self-play legs ─────────────────────────────────────────────────────────────────────────────────────────────────
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q349] $(date '+%H:%M') guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
selfplay_leg() {  # leg name, arm name, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 kn=$3 tc=$4 want=$5 sb=$6 n left pairs seed f t seq=0 held=0
	echo "[q349] $(date '+%m-%d %H:%M') leg $leg: $arm vs ctl at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		until timed_ok; do stopped "a $leg chunk"; [ $held = 0 ] && echo "[q349] $(date '+%m-%d %H:%M') $leg held"; held=1; sleep 30; done
		held=0; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$ENG" name=ctl option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		echo "[q349] $(date '+%m-%d %H:%M') $leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, arm name, registered text → prints the pooled report; sets LO / HI / Z
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q349] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
	Z=$(awk -v l="$LO" -v h="$HI" 'BEGIN { if (l == "" || h == "" || h + 0 <= l + 0) print ""; else printf "%.2f", ((l + h) / 2) / ((h - l) / 3.92) }')
}

# ── 2 H ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
selfplay_leg H h1 "$H1" 10+0.1 2000 349001
read_leg H h1 "centre +4, band −6 … +14"; H_LO=$LO; H_HI=$HI; H_Z=$Z
H_OK=0
awk -v z="$H_Z" 'BEGIN { exit !(z != "" && z + 0 > -1) }' && H_OK=1
H_READ="z $H_Z ≤ −1 or unread: no ship (the bits are read alone later)"
[ $H_OK = 1 ] && H_READ="not harmful (z $H_Z > −1): C and the judges"
awk -v l="$H_LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && H_READ="$H_READ; a GAIN (lower bound > 0)"
echo "[q349] H: $H_READ (95% $H_LO … $H_HI)"

# ── 3 M ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
selfplay_leg M mf0 "$MF0" 10+0.1 2000 349101
read_leg M mf0 "centre −1, band −9 … +7"; M_LO=$LO; M_HI=$HI
M_READ="unresolved: move frequency stays"
awk -v h="$M_HI" 'BEGIN { exit !(h != "" && h + 0 < 0) }' && M_READ="move frequency EARNS its place (removing it costs)"
awk -v l="$M_LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && M_READ="move frequency COSTS (its removal goes to the owner)"
echo "[q349] M: $M_READ (95% $M_LO … $M_HI)"

# ── 4 C and the judges, only when H is not harmful ──────────────────────────────────────────────────────────────────────
if [ $H_OK = 1 ]; then
	echo "[q349] H not harmful: C and the judges for h1"
	selfplay_leg C h1 "$H1" 40+0.4 1000 349201
	read_leg C h1 "read as H (centre +4, band −6 … +14)"; C_LO=$LO; C_HI=$HI
	leg_watch() {
		( local p
		while sleep 60; do
			p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
			[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
			echo "[q349] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ interrupted (an engine hang)"
			kill -INT "$p"; sleep 60
			kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
		done ) & WATCH=$!
	}
	s11cmd() {
		S11CMD=$SF1; S11LOG=""
		[ -e "$GOK" ] || return 0
		mkdir -p /tmp/q349_g; S11LOG=$W/sf11_crashes_s$1_$2.log
		printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q349_g/s$1_$2.sh
		chmod +x /tmp/q349_g/s$1_$2.sh; S11CMD=/tmp/q349_g/s$1_$2.sh
	}
	jlog() { echo "$O/${1}_q349_s$2_$3.log"; }
	jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
	for L in g18:349311:ctl g18:349311:h1 s11:349411:h1 s11:349411:ctl g18:349312:h1 g18:349312:ctl s11:349412:ctl s11:349412:h1 g18:349313:ctl g18:349313:h1 s11:349413:h1 s11:349413:ctl; do
		IFS=: read -r j seed a <<< "$L"
		jdone $j $seed $a && continue
		stopped "judge $L"
		k=""; [ "$a" = h1 ] && k="option.Knobs=$H1"
		cj=3; [ -e "$GPAUSE" ] && cj=1
		case $j in
			g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
			s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
		esac
		f=$(jlog $j $seed $a); : > "$f"; leg_watch "$f"; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
			-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
		kill $WATCH 2>/dev/null
		echo "[q349] $(date '+%m-%d %H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s · concurrency $cj"
	done
	row() { grep -E '^Games:' "$3" 2>/dev/null | tail -1 | awk -v s=$1 -v a=$2 '{ gsub(/,/, ""); for (i = 1; i <= NF; i++) { if ($i == "Games:") n = $(i+1); if ($i == "Wins:") w = $(i+1); if ($i == "Losses:") l = $(i+1); if ($i == "Draws:") d = $(i+1) } if (n == 250) print s, a, n, w, l, d }'; }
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
		for s in 1 2 3; do for a in ctl h1; do
			seed=$([ $j = g18 ] && echo $((349310 + s)) || echo $((349410 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > /tmp/q349_$j.txt
	done
	cat /tmp/q349_g18.txt /tmp/q349_s11.txt > /tmp/q349_ext.txt
	echo "[q349] judges (seed arm games W L D; ctl = gen 7.12 on the h1 binary): "; { sed 's/^/SF18 /' /tmp/q349_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q349_s11.txt; } | show
	echo "[q349] outside read (the hygiene rule: pooled z > −1; SF18 and SF1.1 shown alone):"
	{ cmpr h1 ctl /tmp/q349_ext.txt "POOLED"; cmpr h1 ctl /tmp/q349_g18.txt "SF18  "; cmpr h1 ctl /tmp/q349_s11.txt "SF1.1 "; } | show
	echo "[q349] C at 40+0.4: 95% $C_LO … $C_HI"
fi
echo "[q349] knobs: h1 [$H1] · mf0 [$MF0]"
echo "[q349] TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
echo "[q349] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q349] $(date) QUEUE 349 DONE"
