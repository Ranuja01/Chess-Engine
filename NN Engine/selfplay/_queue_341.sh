#!/bin/bash
# 2026-12-11, queue #341: S4's STACKED FINALIST IN GAMES — "coie" = the improving form (RFP_IMPROVING_PCT=100 +
# SV2_NODE_EVAL_ALL=1; alone, ie, #332: +8.3, 95% −3.1 … +19.8) plus correction history at reverse futility alone, with the
# fixed learning (CORR2=1, CORR2_QS=0, weights 350 / 400, CORR2_LEARN=7, CORR2_CUT_PCT=40). Why: #339 — at the same number of
# cuts, the correction makes 33% / 32% fewer wrong reverse-futility cuts near the bar on two fresh game sets, and 20% / 19%
# more wrong stand-pat cuts, where the earlier CORR2 games (10-27, 11-10; about level) also used it. Screen #340: bench 253 /
# 21,484,635 (−9.3% nodes vs default, −4.0% vs ie), pinned time 0.921 vs ctl and 0.970 vs ie (7 / 7 each), WAC +7 / +6 / +1.
# The correction alone (co) read time 1.018 and missed its bar (≤ 1.00), so it plays only inside the bundle. Both arms on ONE
# plain build, chess_engine_uci_corrl (default == gen 7.11's fingerprint): ctl = no knobs, coie = all of them.
# The block 2 tune (#326, b2_r1) is PAUSED for this queue's whole run (b2_r1.pause, lifted on any exit).
#  1 pause the tune; gates (default 252 / 23,695,629; coie == #340's 253 / 21,484,635); preflight (0 "have option" warnings).
#  2 A: coie vs ctl, 10+0.1 UHO, 2,000 g (seeds 341001+) — the ship read (rule: 95% lower bound > 0).
#  3 A passes: C: coie vs ctl, 40+0.4, 1,000 g (seeds 341201+), then the judges (SF18 @ 1,100 nodes seeds 341311-3, SF1.1 @
#    320k seeds 341411-3, ctl and coie, 250 g each, ours at 250,000 nodes; ship rule: pooled z > -1, SF18 > -1σ, SF1.1 not
#    negative). A neutral or failing: nothing more; coie stays a finalist.
# REGISTERED (before any coie game): A −2 … +26, centre +11 (ie's measured +8 plus 3% more speed and the fewer wrong cuts; a
#   NEUTRAL A stays possible); depth per move +0.2 … +0.6 vs ctl.
# HOLDS for the timed legs (A, C): gaming.pause or q341.pause. The judges are node-limited: under gaming.pause at concurrency 1.
# Stop: touch /mnt/e/chess_data/q341.stop (between chunks). Never edit this file or the binaries while it runs.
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
GW=/mnt/e/chess_data/r341
W=/mnt/e/chess_data/q341
ENG="$ND/build_uci/chess_engine_uci_corrl"
TT=b2_r1
TPAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
STOP=/mnt/e/chess_data/q341.stop
PAUSE=/mnt/e/chess_data/q341.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 252/300 nodes 23695629"
IEFP="solved 253/300 nodes 21484635"
NG="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1,CORR2=1,CORR2_QS=0,CORR2_WP=350,CORR2_WN=400,CORR2_LEARN=7,CORR2_CUT_PCT=40"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
show() { sed "s/^/[q341]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q341] $(date) stop file before $1 — QUEUE 341 DONE (relaunch to resume)"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[_]queue_33[0-9]|[_]queue_340" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }

# ── 1 pause the tune, the gates ──────────────────────────────────────────────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q341] $START start"
if [ -e "$TPAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	echo "[q341] no tune to pause, or its pause file already exists: touching no pause file"
else
	trap 'rm -f "$TPAUSE"; echo "[q341] $(date "+%m-%d %H:%M") tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q341 coie games $(date)" > "$TPAUSE"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { echo "[q341] ☠️ the tune did not report the hold — QUEUE 341 ABORTED"; exit 1; }
	echo "[q341] $(date '+%m-%d %H:%M') tune held ($TT)"
	sleep 20   # the held tune's fastchess exits before anything else is checked
fi
busy && { echo "[q341] ☠️ another job is running (with the tune held) — QUEUE 341 ABORTED"; exit 1; }
a=$(fp "$ENG" ""); c=$(fp "$ENG" "$NG")
echo "[q341] corrl default [$a] (want $DEF) · coie [$c] (want $IEFP)"
[ "$a" = "$DEF" ] && [ "$c" = "$IEFP" ] || { echo "[q341] ☠️ a gate failed — QUEUE 341 ABORTED"; exit 1; }
rm -f /tmp/q341_pre.engine.log
timeout 180 "$FC" -engine "cmd=$ENG" name=coie option.OwnBook=false "option.Knobs=$NG" st=0.05 restart=on \
	-engine "cmd=$ENG" name=ctl option.OwnBook=false st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q341_pre.engine.log level=info engine=true > /tmp/q341_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q341_pre.log)
echo "[q341] preflight: $(grep -E '^Games:' /tmp/q341_pre.log | tail -1) · warnings $WN · echoes the knob $(grep -cF "$NG" /tmp/q341_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q341_pre.log || { echo "[q341] ☠️ preflight failed — QUEUE 341 ABORTED"; exit 1; }

# ── timed self-play legs ─────────────────────────────────────────────────────────────────────────────────────────────────
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q341] $(date '+%H:%M') guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
selfplay_leg() {  # leg name, tc, games, seed base
	local leg=$1 tc=$2 want=$3 sb=$4 n left pairs seed f t seq=0 held=0
	echo "[q341] $(date '+%m-%d %H:%M') leg $leg: coie vs ctl at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		until timed_ok; do stopped "a $leg chunk"; [ $held = 0 ] && echo "[q341] $(date '+%m-%d %H:%M') $leg held"; held=1; sleep 30; done
		held=0; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=coie option.OwnBook=false "option.Knobs=$NG" tc=$tc timemargin=250 \
			-engine "cmd=$ENG" name=ctl option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		echo "[q341] $(date '+%m-%d %H:%M') $leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, registered text → prints the pooled report; sets LO / HI
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 coie 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q341] leg $1 pooled ($(leg_count $1) finished; registered $2):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
}

# ── 2 A ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
selfplay_leg A 10+0.1 2000 341001
read_leg A "−2 … +26, centre +11"; A_LO=$LO; A_HI=$HI
A_PASS=0
awk -v l="$A_LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && A_PASS=1

# ── 3 C and the judges, only after A passes ─────────────────────────────────────────────────────────────────────────────
if [ $A_PASS = 1 ]; then
	echo "[q341] A passes (95% $A_LO … $A_HI): C and the judges"
	selfplay_leg C 40+0.4 1000 341201
	read_leg C "−2 … +26, centre +11 (registered for A; C read as A)"; C_LO=$LO; C_HI=$HI
	leg_watch() {
		( local p
		while sleep 60; do
			p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
			[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
			echo "[q341] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ interrupted (an engine hang)"
			kill -INT "$p"; sleep 60
			kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
		done ) & WATCH=$!
	}
	s11cmd() {
		S11CMD=$SF1; S11LOG=""
		[ -e "$GOK" ] || return 0
		mkdir -p /tmp/q341_g; S11LOG=$W/sf11_crashes_s$1_$2.log
		printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q341_g/s$1_$2.sh
		chmod +x /tmp/q341_g/s$1_$2.sh; S11CMD=/tmp/q341_g/s$1_$2.sh
	}
	jlog() { echo "$O/${1}_q341_s$2_$3.log"; }
	jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
	for L in g18:341311:ctl g18:341311:coie s11:341411:coie s11:341411:ctl g18:341312:coie g18:341312:ctl s11:341412:ctl s11:341412:coie g18:341313:ctl g18:341313:coie s11:341413:coie s11:341413:ctl; do
		IFS=: read -r j seed a <<< "$L"
		jdone $j $seed $a && continue
		stopped "judge $L"
		k=""; [ "$a" = coie ] && k="option.Knobs=$NG"
		cj=3; [ -e "$GPAUSE" ] && cj=1
		case $j in
			g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
			s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
		esac
		f=$(jlog $j $seed $a); : > "$f"; leg_watch "$f"; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
			-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
		kill $WATCH 2>/dev/null
		echo "[q341] $(date '+%m-%d %H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s · concurrency $cj"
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
		for s in 1 2 3; do for a in ctl coie; do
			seed=$([ $j = g18 ] && echo $((341310 + s)) || echo $((341410 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > /tmp/q341_$j.txt
	done
	cat /tmp/q341_g18.txt /tmp/q341_s11.txt > /tmp/q341_ext.txt
	echo "[q341] judges (seed arm games W L D; ctl = gen 7.11): "; { sed 's/^/SF18 /' /tmp/q341_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q341_s11.txt; } | show
	echo "[q341] outside read (ship rule: pooled z > -1, SF18 > -1σ, SF1.1 not negative):"
	{ cmpr coie ctl /tmp/q341_ext.txt "POOLED"; cmpr coie ctl /tmp/q341_g18.txt "SF18  "; cmpr coie ctl /tmp/q341_s11.txt "SF1.1 "; } | show
	echo "[q341] C at 40+0.4: 95% $C_LO … $C_HI"
else
	echo "[q341] A does not pass (95% $A_LO … $A_HI): no 40+0.4 leg, no judges; coie stays a finalist"
fi
echo "[q341] knob: $NG"
echo "[q341] TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
echo "[q341] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q341] $(date) QUEUE 341 DONE"
