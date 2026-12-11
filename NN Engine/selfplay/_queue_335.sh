#!/bin/bash
# 2026-12-10 ~19:40 (written during #334's ladder; nothing here was read from an iel game),
# queue #335: S4's IMPROVING BUNDLE IN GAMES — "iel" = RFP_IMPROVING_PCT=100 + SV2_NODE_EVAL_ALL=1 + LMP_NOTIMP_CUT=50 (reverse
# futility's margin one step smaller at an improving node; late-move pruning's threshold halved at a node not improving; the
# node-entry eval at every node so improving can class most nodes — SF's two uses of improving). #332 played the first two
# alone (ie): A +8.3 (95% −3.1 … +19.8), NEUTRAL. #333: the moves the halving prunes beat alpha 0.46% of the time at
# not-improving nodes. Screen #334: bench 252 / 19,886,735 (−11.1% nodes vs ie, −16.1% vs default), pinned time 0.919 vs ctl
# (7 / 7), 0.970 vs ie (5 / 7); the ladder in #334's log. Both arms on ONE plain build, chess_engine_uci_rfpl (default == gen
# 7.11's fingerprint): ctl = no knobs, iel = the three.
# The block 2 tune (#326, b2_r1) is PAUSED for this queue's whole run (b2_r1.pause, lifted on any exit).
#  1 pause the tune; gates (default 252 / 23,695,629; iel == #334's 252 / 19,886,735); preflight (0 "have option" warnings).
#  2 A: iel vs ctl, 10+0.1 UHO, 2,000 g (seeds 335001+) — the ship read (rule: 95% lower bound > 0).
#  3 A passes: C: iel vs ctl, 40+0.4, 1,000 g (seeds 335201+), then the judges (SF18 @ 1,100 nodes seeds 335311-3, SF1.1 @ 320k
#    seeds 335411-3, ctl and iel, 250 g each, ours at 250,000 nodes; ship rule: pooled z > -1, SF18 > -1σ, SF1.1 not negative).
#    A neutral or failing: nothing more; iel stays a finalist (S4's later consumers of improving go on top of it).
# REGISTERED (before any iel game): A −2 … +24, centre +11 (ie's measured +8 plus the halving's 3% more speed and its reach;
#   still a node saving well below ~35%, so a NEUTRAL A stays possible); depth per move +0.2 … +0.6 vs ctl.
# HOLDS for the timed legs (A, C): gaming.pause or q335.pause; the evening block 20:50-00:15 and weekend days 09:00-20:50
#   unless q335.go. The judges are node-limited: they run under gaming.pause at concurrency 1.
# Stop: touch /mnt/e/chess_data/q335.stop (between chunks). Never edit this file or the binaries while it runs.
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
GW=/mnt/e/chess_data/r335
W=/mnt/e/chess_data/q335
ENG="$ND/build_uci/chess_engine_uci_rfpl"
TT=b2_r1
TPAUSE=/mnt/e/chess_data/$TT.pause
TLOG=/mnt/e/chess_data/q326.log
STOP=/mnt/e/chess_data/q335.stop
PAUSE=/mnt/e/chess_data/q335.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q335.go
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 252/300 nodes 23695629"
IEFP="solved 252/300 nodes 19886735"
NG="RFP_IMPROVING_PCT=100,SV2_NODE_EVAL_ALL=1,LMP_NOTIMP_CUT=50"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
show() { sed "s/^/[q335]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q335] $(date) stop file before $1 — QUEUE 335 DONE (relaunch to resume)"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[_]queue_33[234]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }

# ── 1 pause the tune, the gates ──────────────────────────────────────────────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q335] $START start"
if [ -e "$TPAUSE" ] || ! pgrep -f "[s]psa_uci.py" >/dev/null; then
	echo "[q335] no tune to pause, or its pause file already exists: touching no pause file"
else
	trap 'rm -f "$TPAUSE"; echo "[q335] $(date "+%m-%d %H:%M") tune pause lifted"' EXIT
	N0=$(wc -l < "$TLOG")
	echo "q335 iel games $(date)" > "$TPAUSE"
	for i in $(seq 1 120); do tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" && break; sleep 5; done
	tail -n +$((N0 + 1)) "$TLOG" | grep -q "held by $TT.pause" || { echo "[q335] ☠️ the tune did not report the hold — QUEUE 335 ABORTED"; exit 1; }
	echo "[q335] $(date '+%m-%d %H:%M') tune held ($TT)"
	sleep 20   # the held tune's fastchess exits before anything else is checked
fi
busy && { echo "[q335] ☠️ another job is running (with the tune held) — QUEUE 335 ABORTED"; exit 1; }
a=$(fp "$ENG" ""); c=$(fp "$ENG" "$NG")
echo "[q335] rfpl default [$a] (want $DEF) · iel [$c] (want $IEFP)"
[ "$a" = "$DEF" ] && [ "$c" = "$IEFP" ] || { echo "[q335] ☠️ a gate failed — QUEUE 335 ABORTED"; exit 1; }
rm -f /tmp/q335_pre.engine.log
timeout 180 "$FC" -engine "cmd=$ENG" name=iel option.OwnBook=false "option.Knobs=$NG" st=0.05 restart=on \
	-engine "cmd=$ENG" name=ctl option.OwnBook=false st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q335_pre.engine.log level=info engine=true > /tmp/q335_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q335_pre.log)
echo "[q335] preflight: $(grep -E '^Games:' /tmp/q335_pre.log | tail -1) · warnings $WN · echoes the knob $(grep -cF "$NG" /tmp/q335_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q335_pre.log || { echo "[q335] ☠️ preflight failed — QUEUE 335 ABORTED"; exit 1; }

# ── timed self-play legs ─────────────────────────────────────────────────────────────────────────────────────────────────
timed_ok() {
	local m d
	[ -e "$PAUSE" ] || [ -e "$GPAUSE" ] && return 1
	[ -e "$GO" ] && return 0
	m=$(( 10#$(date +%H) * 60 + 10#$(date +%M) )); d=$(date +%u)
	[ $m -ge 1250 ] || [ $m -lt 15 ] && return 1                         # the evening block 20:50-00:15
	[ $d -ge 6 ] && [ $m -ge 540 ] && [ $m -lt 1250 ] && return 1        # weekend days 09:00-20:50
	return 0
}
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q335] $(date '+%H:%M') guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
selfplay_leg() {  # leg name, tc, games, seed base
	local leg=$1 tc=$2 want=$3 sb=$4 n left pairs seed f t seq=0 held=0
	echo "[q335] $(date '+%m-%d %H:%M') leg $leg: iel vs ctl at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		until timed_ok; do stopped "a $leg chunk"; [ $held = 0 ] && echo "[q335] $(date '+%m-%d %H:%M') $leg held"; held=1; sleep 30; done
		held=0; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=iel option.OwnBook=false "option.Knobs=$NG" tc=$tc timemargin=250 \
			-engine "cmd=$ENG" name=ctl option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		echo "[q335] $(date '+%m-%d %H:%M') $leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, registered text → prints the pooled report; sets LO / HI
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 iel 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q335] leg $1 pooled ($(leg_count $1) finished; registered $2):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
}

# ── 2 A ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
selfplay_leg A 10+0.1 2000 335001
read_leg A "−2 … +24, centre +11"; A_LO=$LO; A_HI=$HI
A_PASS=0
awk -v l="$A_LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && A_PASS=1

# ── 3 C and the judges, only after A passes ─────────────────────────────────────────────────────────────────────────────
if [ $A_PASS = 1 ]; then
	echo "[q335] A passes (95% $A_LO … $A_HI): C and the judges"
	selfplay_leg C 40+0.4 1000 335201
	read_leg C "−2 … +24, centre +11 (registered for A; C read as A)"; C_LO=$LO; C_HI=$HI
	leg_watch() {
		( local p
		while sleep 60; do
			p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
			[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
			echo "[q335] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ interrupted (an engine hang)"
			kill -INT "$p"; sleep 60
			kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
		done ) & WATCH=$!
	}
	s11cmd() {
		S11CMD=$SF1; S11LOG=""
		[ -e "$GOK" ] || return 0
		mkdir -p /tmp/q335_g; S11LOG=$W/sf11_crashes_s$1_$2.log
		printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q335_g/s$1_$2.sh
		chmod +x /tmp/q335_g/s$1_$2.sh; S11CMD=/tmp/q335_g/s$1_$2.sh
	}
	jlog() { echo "$O/${1}_q335_s$2_$3.log"; }
	jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
	for L in g18:335311:ctl g18:335311:iel s11:335411:iel s11:335411:ctl g18:335312:iel g18:335312:ctl s11:335412:ctl s11:335412:iel g18:335313:ctl g18:335313:iel s11:335413:iel s11:335413:ctl; do
		IFS=: read -r j seed a <<< "$L"
		jdone $j $seed $a && continue
		stopped "judge $L"
		k=""; [ "$a" = iel ] && k="option.Knobs=$NG"
		cj=3; [ -e "$GPAUSE" ] && cj=1
		case $j in
			g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
			s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
		esac
		f=$(jlog $j $seed $a); : > "$f"; leg_watch "$f"; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
			-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
		kill $WATCH 2>/dev/null
		echo "[q335] $(date '+%m-%d %H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s · concurrency $cj"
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
		for s in 1 2 3; do for a in ctl iel; do
			seed=$([ $j = g18 ] && echo $((335310 + s)) || echo $((335410 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > /tmp/q335_$j.txt
	done
	cat /tmp/q335_g18.txt /tmp/q335_s11.txt > /tmp/q335_ext.txt
	echo "[q335] judges (seed arm games W L D; ctl = gen 7.11): "; { sed 's/^/SF18 /' /tmp/q335_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q335_s11.txt; } | show
	echo "[q335] outside read (ship rule: pooled z > -1, SF18 > -1σ, SF1.1 not negative):"
	{ cmpr iel ctl /tmp/q335_ext.txt "POOLED"; cmpr iel ctl /tmp/q335_g18.txt "SF18  "; cmpr iel ctl /tmp/q335_s11.txt "SF1.1 "; } | show
	echo "[q335] C at 40+0.4: 95% $C_LO … $C_HI"
else
	echo "[q335] A does not pass (95% $A_LO … $A_HI): no 40+0.4 leg, no judges; iel stays a finalist (S4 improving consumers go on top)"
fi
echo "[q335] knob: $NG"
echo "[q335] TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
echo "[q335] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q335] $(date) QUEUE 335 DONE"
