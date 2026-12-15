#!/bin/bash
# 2026-12-12 (written during the owner's gaming hold; NOT launched: it waits for #326, the block 2 tune, to end DONE, and for
# #346 if that is running), queue #347: AFTER THE BLOCK 2 TUNE, on gen 7.12 (`chess_engine_uci_g712pgo`, == production).
#  1 gates: production == g712pgo; default 253 / 21,484,635; `CORR2=0` == #344's 251 / 22,371,149; KNOBS = the levers both
#    block 2 runs agree on (selfplay/spsa_agree.py b2_r1 b2_r2, the rule registered 12-03); preflight 0 "have option" warnings.
#  2 leg A, only when KNOBS is non-empty: b2 = gen 7.12 + KNOBS vs ctl = gen 7.12, 10+0.1 UHO, 2,000 g (seeds 347001+).
#    The ship read (95% lower bound > 0). The levers were tuned on gen 7.11; none is in a group S4 changed (plan §5e), so
#    they are read on gen 7.12 directly.
#    REGISTERED (SEARCH-TUNING-PLAN §5e, 12-10, before the runs): a verified gain 0 … +10; likely NEUTRAL at 2,000 g (then the
#    tuned point is a finalist, as block 1B's rule §5c).
#    THE WIDENING LINE SEARCH (owner OK 12-14, written before run 2 ended): when the two runs agree on lowering
#    ASPIRATION_WIDEN_PCT, leg A tests WIDEN_LS = 150 (x1.5 per fail; production 200 = x2) in place of the runs' mean. The mean
#    sits near 190, a step 2,000 g cannot read; the runs' signal is a slope (run 1 at k 600: the higher side −6.6 Elo across
#    about 36 units, z −2.43), so the test takes a step further along it. Stockfish grows its window by 1/3 (x1.33):
#    corroboration only. Any other agreed lever keeps its agreed value.
#    REGISTERED for the line search (12-14, before run 2 ended): centre +4, band −4 … +12 (run 1's slope, linear to 150 ≈ +9,
#    halved for curvature and for a lever picked by its z); 2,000 g resolves about +11 or more, so likely NEUTRAL, then a
#    finalist.
#  3 leg L, the leave-one-out: ie = gen 7.12 + CORR2=0 vs ctl = gen 7.12, 10+0.1 UHO, 2,000 g (seeds 347101+). What does the
#    correction add ON TOP of ie?
#    REGISTERED (12-12, before any game): ie − coie centre −8, band −24 … +8. Basis: coie − ctl +22.1 (#341), ie − ctl +8.3
#    (#332, on gen 7.11): naive −14, shrunk toward 0 because coie was selected on passing; #342 saw no equal-cuts gain from the
#    correction on top of ie; #340: coie 3% faster than ie at fixed depth.
#    Meaning: upper bound < 0 ⇒ the correction adds on top of ie; lower bound > 0 ⇒ it costs on top of ie (CORR2=0 then goes
#    to the owner as a candidate); otherwise unresolved. Block 3 (plan §5f) tunes the correction's weights either way.
#  4 A passes ⇒ C: b2 vs ctl at 40+0.4, 1,000 g (seeds 347201+), then the judges (SF18 @ 1,100 nodes seeds 347311-3, SF1.1 @
#    320k through the crash guard seeds 347411-3; ctl and b2, 250 g each, ours at 250,000 nodes; ship rule: pooled z > -1,
#    SF18 > -1σ, SF1.1 not negative). A neutral or failing: nothing more for b2.
#    Order A, L, then C and the judges: L is read before the long C leg, so block 3 starts with it in hand.
# HOLDS for the timed legs (A, L, C): gaming.pause or q347.pause. The judges are node-limited: under gaming.pause at
# concurrency 1. Stop: touch /mnt/e/chess_data/q347.stop (between chunks). Never edit this file or the binaries while it runs.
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
D=/mnt/e/chess_data/spsa
GW=/mnt/e/chess_data/r347
W=/mnt/e/chess_data/q347
PROD="$ND/build_uci/chess_engine_uci"
ENG="$ND/build_uci/chess_engine_uci_g712pgo"
TLOG=/mnt/e/chess_data/q326.log
L346=/mnt/e/chess_data/q346.log
STOP=/mnt/e/chess_data/q347.stop
PAUSE=/mnt/e/chess_data/q347.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 253/300 nodes 21484635"
IEFP="solved 251/300 nodes 22371149"
IE="CORR2=0"
WIDEN_LS=150
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
show() { sed "s/^/[q347]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q347] $(date) stop file before $1 — QUEUE 347 DONE (relaunch to resume)"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_34[0-6]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }

# ── 1 wait for the tune, the gates ───────────────────────────────────────────────────────────────────────────────────────
echo "[q347] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #326 (the block 2 tune) to end DONE, and for #346 if it runs"
until grep -q 'QUEUE 326 DONE' "$TLOG" && ! pgrep -f "[_]queue_326" >/dev/null; do
	grep -q 'QUEUE 326 ABORTED' "$TLOG" && ! pgrep -f "[_]queue_326" >/dev/null && { echo "[q347] ☠️ #326 ABORTED (not DONE) — QUEUE 347 ABORTED (nothing played)"; exit 1; }
	stopped "the start"; sleep 60
done
until ! pgrep -f "[_]queue_346" >/dev/null; do stopped "the start (#346)"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q347] $START start"
cmp -s "$PROD" "$ENG" || { echo "[q347] ☠️ production is not g712pgo — QUEUE 347 ABORTED"; exit 1; }
AG=$($PY selfplay/spsa_agree.py "$D/b2_r1" "$D/b2_r2" 2>&1)
echo "[q347] spsa_agree b2_r1 b2_r2:"; echo "$AG" | show
KNOBS=$(echo "$AG" | tail -1 | grep -oE '^KNOBS=.*' | sed 's/^KNOBS=//')
AGREED=$KNOBS
WMEAN=$(echo "$KNOBS" | grep -oE '(^|,)ASPIRATION_WIDEN_PCT=[0-9]+' | grep -oE '[0-9]+$')
LS=0
if [ -n "$WMEAN" ] && [ "$WMEAN" -lt 200 ]; then
	KNOBS=$(echo "$KNOBS" | sed -E "s/(^|,)ASPIRATION_WIDEN_PCT=[0-9]+/\1ASPIRATION_WIDEN_PCT=$WIDEN_LS/"); LS=1
	echo "[q347] the widening line search: the runs agree on lowering ASPIRATION_WIDEN_PCT (mean $WMEAN) ⇒ leg A tests $WIDEN_LS"
fi
a=$(fp "$ENG" ""); i=$(fp "$ENG" "$IE")
b=""; [ -n "$KNOBS" ] && b=$(fp "$ENG" "$KNOBS")
echo "[q347] g712pgo default [$a] (want $DEF) · ie ($IE) [$i] (want $IEFP) · b2 [${KNOBS:-none agreed}] [$b]"
[ "$a" = "$DEF" ] && [ "$i" = "$IEFP" ] || { echo "[q347] ☠️ a gate failed — QUEUE 347 ABORTED"; exit 1; }
[ -n "$KNOBS" ] && [ "$b" = "$a" ] && echo "[q347] ⚠️ b2's knobs leave the bench unchanged (bench-inert levers, e.g. the aspiration window at the bench's depths): read on, not a gate"
pre() {  # arm name, knobs
	rm -f /tmp/q347_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$ENG" name=$1 option.OwnBook=false "option.Knobs=$2" st=0.05 restart=on \
		-engine "cmd=$ENG" name=ctl option.OwnBook=false st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q347_pre.engine.log level=info engine=true > /tmp/q347_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q347_pre.log)
	echo "[q347] preflight $1: $(grep -E '^Games:' /tmp/q347_pre.log | tail -1) · warnings $wn · echoes the knob $(grep -cF "$2" /tmp/q347_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q347_pre.log
}
pre ie "$IE" || { echo "[q347] ☠️ preflight failed — QUEUE 347 ABORTED"; exit 1; }
[ -n "$KNOBS" ] && { pre b2 "$KNOBS" || { echo "[q347] ☠️ preflight failed — QUEUE 347 ABORTED"; exit 1; }; }

# ── timed self-play legs ─────────────────────────────────────────────────────────────────────────────────────────────────
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q347] $(date '+%H:%M') guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
selfplay_leg() {  # leg name, arm name, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 kn=$3 tc=$4 want=$5 sb=$6 n left pairs seed f t seq=0 held=0
	echo "[q347] $(date '+%m-%d %H:%M') leg $leg: $arm vs ctl at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		until timed_ok; do stopped "a $leg chunk"; [ $held = 0 ] && echo "[q347] $(date '+%m-%d %H:%M') $leg held"; held=1; sleep 30; done
		held=0; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$ENG" name=ctl option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		echo "[q347] $(date '+%m-%d %H:%M') $leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, arm name, registered text → prints the pooled report; sets LO / HI
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q347] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
}

# ── 2 A ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
A_PASS=0
if [ -n "$KNOBS" ]; then
	selfplay_leg A b2 "$KNOBS" 10+0.1 2000 347001
	if [ $LS = 1 ]; then A_REG="the line search: centre +4, band −4 … +12, likely NEUTRAL at 2,000 g"; else A_REG="0 … +10, likely NEUTRAL at 2,000 g"; fi
	read_leg A b2 "$A_REG"; A_LO=$LO; A_HI=$HI
	awk -v l="$A_LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && A_PASS=1
	echo "[q347] A $([ $A_PASS = 1 ] && echo PASSES || echo 'does not pass: b2 is a finalist') (95% $A_LO … $A_HI)"
else
	echo "[q347] no lever agreed: no leg A (block 2 changes nothing; registered as a possible outcome)"
fi

# ── 3 L, the leave-one-out ───────────────────────────────────────────────────────────────────────────────────────────────
selfplay_leg L ie "$IE" 10+0.1 2000 347101
read_leg L ie "centre −8, band −24 … +8 (ie − coie)"; L_LO=$LO; L_HI=$HI
L_READ="unresolved (the correction's share on top of ie is inside the noise)"
awk -v h="$L_HI" 'BEGIN { exit !(h != "" && h + 0 < 0) }' && L_READ="the correction ADDS on top of ie"
awk -v l="$L_LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && L_READ="the correction COSTS on top of ie (CORR2=0 to the owner as a candidate)"
echo "[q347] L: $L_READ (95% $L_LO … $L_HI)"

# ── 4 C and the judges, only after A passes ─────────────────────────────────────────────────────────────────────────────
if [ $A_PASS = 1 ]; then
	echo "[q347] A passed: C and the judges for b2"
	selfplay_leg C b2 "$KNOBS" 40+0.4 1000 347201
	read_leg C b2 "read as A (0 … +10)"; C_LO=$LO; C_HI=$HI
	leg_watch() {
		( local p
		while sleep 60; do
			p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
			[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
			echo "[q347] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ interrupted (an engine hang)"
			kill -INT "$p"; sleep 60
			kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
		done ) & WATCH=$!
	}
	s11cmd() {
		S11CMD=$SF1; S11LOG=""
		[ -e "$GOK" ] || return 0
		mkdir -p /tmp/q347_g; S11LOG=$W/sf11_crashes_s$1_$2.log
		printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q347_g/s$1_$2.sh
		chmod +x /tmp/q347_g/s$1_$2.sh; S11CMD=/tmp/q347_g/s$1_$2.sh
	}
	jlog() { echo "$O/${1}_q347_s$2_$3.log"; }
	jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
	for L in g18:347311:ctl g18:347311:b2 s11:347411:b2 s11:347411:ctl g18:347312:b2 g18:347312:ctl s11:347412:ctl s11:347412:b2 g18:347313:ctl g18:347313:b2 s11:347413:b2 s11:347413:ctl; do
		IFS=: read -r j seed a <<< "$L"
		jdone $j $seed $a && continue
		stopped "judge $L"
		k=""; [ "$a" = b2 ] && k="option.Knobs=$KNOBS"
		cj=3; [ -e "$GPAUSE" ] && cj=1
		case $j in
			g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
			s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
		esac
		f=$(jlog $j $seed $a); : > "$f"; leg_watch "$f"; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
			-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
		kill $WATCH 2>/dev/null
		echo "[q347] $(date '+%m-%d %H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s · concurrency $cj"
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
		for s in 1 2 3; do for a in ctl b2; do
			seed=$([ $j = g18 ] && echo $((347310 + s)) || echo $((347410 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > /tmp/q347_$j.txt
	done
	cat /tmp/q347_g18.txt /tmp/q347_s11.txt > /tmp/q347_ext.txt
	echo "[q347] judges (seed arm games W L D; ctl = gen 7.12): "; { sed 's/^/SF18 /' /tmp/q347_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q347_s11.txt; } | show
	echo "[q347] outside read (ship rule: pooled z > -1, SF18 > -1σ, SF1.1 not negative):"
	{ cmpr b2 ctl /tmp/q347_ext.txt "POOLED"; cmpr b2 ctl /tmp/q347_g18.txt "SF18  "; cmpr b2 ctl /tmp/q347_s11.txt "SF1.1 "; } | show
	echo "[q347] C at 40+0.4: 95% $C_LO … $C_HI"
fi
echo "[q347] knobs: b2 [${KNOBS:-none}] (agreed by the runs [${AGREED:-none}]) · ie [$IE]"
echo "[q347] TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
echo "[q347] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q347] $(date) QUEUE 347 DONE"
