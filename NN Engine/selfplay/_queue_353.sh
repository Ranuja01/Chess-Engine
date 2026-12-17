#!/bin/bash
# 2026-12-16 (written ~23:00 while #352 installed gen 7.13 and #351 waited; the owner asleep: "keep things going"), queue #353.
# Waits for #351 to end (DONE or ABORTED) and a quiet box. Production must be gen 7.13 (254 / 20,379,868).
#
# 1 GEN 7.13's MECHANISM PROFILE (owner 12-16: "see exactly what ships beyond ebf and nps, for example if first move cutoffs
#   improve or non cutoff branch quiet ordering"). Gen 7.13 against gen 7.12 (its switches off: HIST_H1=0,
#   STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683) on one probe build, chess_engine_uci_op (-DSV2_ORDER_PROBE -DSV2_RFP_VERIFY;
#   counting only, so it must bench 254 / 20,379,868, and 253 / 21,484,635 with the switches off).
#   COLD: `bench` per arm (300 WAC positions, the tables cleared before each) with Debug and ENABLE_STATSCORE_PROFILE=1.
#   WARM: 100 games (50 pairs, UHO) gen 7.13 vs gen 7.12 on the probe build at 250,000 nodes a move (tc=inf, as the judges),
#     each engine process writing its counters when it quits (SV2_ORDER_DUMP). The tables are cleared at each new game only,
#     as in any match.
#   Read with diagnostics/_order_profile.py: nodes by outcome; the cutting move's place, class and (a history-ordered quiet)
#   rank among the quiets searched; the same for an exact node's best move; moves searched / quiets / pruned per node;
#   late movers' raised-alpha rates; the statScore spread. Information only, no rule.
#   REGISTERED (12-16, before any build): first move decides a cut node +0.5 … +3 points for gen 7.13; a history quiet that
#   cuts is first among the searched quiets more often (+2 … +10 points); statScore |s| < 1024 share far lower for gen 7.13
#   (gen 7.12 ~75%); every gen 7.13 − gen 7.12 difference LARGER warm than cold (the screen's cold tables under-predicted the
#   games: #348 registered +4, #349 played +42.6).
# 2 If #351 found a GAIN for an H2 arm (leg F = cf or K = cf1, 95% lower bound > 0; both ⇒ the higher centre): its reads
#   for the ship rule on the h2 binary (built by #351 on gen 7.13's sources): C at 40+0.4 vs gen 7.13, 1,000 g (seeds
#   353201+), then the judges as #349 (ours 250,000 nodes; SF18 1,100 nodes seeds 353311-3; SF1.1 320,000 nodes through the
#   crash guard seeds 353411-3; 250 g per seed and arm). Registered: C inside the arm's #351 band.
# 3 Otherwise: h1's PER-PART CHECK, each part left out of gen 7.13 with the statScore re-fitted to what is left (#348's rule
#   on a cold profile taken under gen 7.13's constants), each vs gen 7.13 at 10+0.1 UHO, 2,000 g, both sides on the
#   production copy g713pgo. A part whose removal GAINS is costing Elo; one whose removal loses earns its place.
#     nb2 = HIST_H1=5 (no capped linear bonus)          centre −20, band −40 … 0   (seeds 353501+)
#     nb4 = HIST_H1=3 (no aging per search)             centre −6,  band −20 … +8  (seeds 353601+)
#     nb1 = HIST_H1=6 (no gravity / improved-bound credit) centre −6, band −20 … +8 (seeds 353701+)
#   (with 2,000 g each read resolves about ±11: a part worth under ~10 reads unresolved.)
#   12-17 10:43 stopped before nb2's first game and relaunched: nb2's profile was zero-width (P2.5 = P50 = P97.5 = 0, as
#   gen 7.12's), and the rule gave DIVISOR 1 / OFFSET 0. A zero-width profile now keeps gen 7.12's 683 / 422, so nb2 =
#   gen 7.12 + bits 1 and 4 (prediction unchanged). nb4 (4437 / 2741) and nb1 (4437 / 2741) are as first fitted.
# HOLDS: gaming.pause or q353.pause hold the timed legs (a guard interrupts running games within ~15 s; finished games are
#   kept); node-limited work (the warm profile, the judges) runs at concurrency 1 under a hold. Stop: touch
#   /mnt/e/chess_data/q353.stop (between steps or chunks). Never edit this file or its binaries while it runs. Resume by
#   relaunching: finished chunks, legs and judge legs are counted from their files.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q353
GW=/mnt/e/chess_data/r353
PROD="$ND/build_uci/chess_engine_uci"
ENG="$ND/build_uci/chess_engine_uci_g713pgo"
OP="$ND/build_uci/chess_engine_uci_op"
H2B="$ND/build_uci/chess_engine_uci_h2"
L351=/mnt/e/chess_data/q351.log
W351=/mnt/e/chess_data/q351
LOG=/mnt/e/chess_data/q353.log
STOP=/mnt/e/chess_data/q353.stop
PAUSE=/mnt/e/chess_data/q353.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G713FP="solved 254/300 nodes 20379868"
G712FP="solved 253/300 nodes 21484635"
OFF="HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q353] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q353]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 353 DONE (relaunch to resume)"; exit 0; }; }
fpb() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_3(4[0-9]|5[0-2])" >/dev/null; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
fresh() { local s; [ -x "$1" ] || return 1; for s in *.cpp *.h; do [ "$1" -nt "$s" ] || return 1; done; return 0; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }

# ── 0 wait for #351 and a quiet box ──────────────────────────────────────────────────────────────────────────────────────
say "queued; waiting for #351 to end (DONE or ABORTED) and the box to be quiet"
until over 351 "$L351"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
say "start"
p=$(fpb "$PROD" ""); e=$(fpb "$ENG" "")
say "production [$p] · g713pgo [$e] (want $G713FP)"
[ "$p" = "$G713FP" ] && [ "$e" = "$G713FP" ] && cmp -s "$PROD" "$ENG" || { say "☠️ production is not gen 7.13 (g713pgo) — QUEUE 353 ABORTED"; exit 1; }

# ── 1 the mechanism profile ──────────────────────────────────────────────────────────────────────────────────────────────
PROF=1
# a relaunch after the profile finished (12-17: stopped to fix nb2's re-fit) goes straight to step 2 or 3
if [ -s "$W/warm_summary.txt" ]; then
	PROF=0; say "the profile ran already ($W/cold_summary.txt, warm_summary.txt): not repeated"
else
	quiet_wait "the profile build"
	fresh "$OP" && say "$(basename "$OP") is newer than every source: reused" \
		|| OUT=chess_engine_uci_op EXTRA_FLAGS='-DSV2_ORDER_PROBE -DSV2_RFP_VERIFY' bash selfplay/build_uci.sh > "$W/build_op.out" 2>&1
	fresh "$OP" || { PROF=0; say "☠️ the probe build failed — no profile (the games below still run)"; tail -5 "$W/build_op.out" | show; }
fi
if [ $PROF = 1 ]; then
	a=$(fpb "$OP" ""); b=$(fpb "$OP" "$OFF"); c=$(fpb "$OP" "ENABLE_STATSCORE_PROFILE=1")
	say "probe build: default [$a] (want $G713FP) · switches off [$b] (want $G712FP) · with the statScore profile [$c] (== default)"
	[ "$a" = "$G713FP" ] && [ "$b" = "$G712FP" ] && [ "$c" = "$a" ] || { PROF=0; say "☠️ the probe build moves the search — no profile (the games below still run)"; }
fi
if [ $PROF = 1 ]; then
	say "COLD: bench per arm (Debug, the statScore profile on)"
	for pr in "g713|ENABLE_STATSCORE_PROFILE=1" "g712|$OFF,ENABLE_STATSCORE_PROFILE=1"; do
		a=${pr%%|*}; k=${pr#*|}
		printf 'setoption name Debug value true\nsetoption name Knobs value %s\nbench\nquit\n' "$k" | "$OP" > "$W/cold_$a.txt" 2>&1
		say "$a: $(grep -oE '^bench: .*' "$W/cold_$a.txt" | head -1)"
		grep -E '^\[search\] first_move_cutoff=' "$W/cold_$a.txt" | tail -1 | grep -oE 'first_move_cutoff=[0-9.]+% \([0-9/]+\)' | sed "s/^/$a /" | show
		grep -E '^\[cutoff_histogram\]' "$W/cold_$a.txt" | tail -1 | sed "s/^/$a /" | show
	done
	timeout 600 "$PY" diagnostics/_order_profile.py "$W/cold_g713.txt" "$W/cold_g712.txt" --name "HIST_H1=7=gen 7.13" --name "HIST_H1=0=gen 7.12" > "$W/cold_summary.txt" 2>&1
	say "COLD summary:"; show < "$W/cold_summary.txt"
	cj=3; [ -e "$GPAUSE" ] || [ -e "$PAUSE" ] && cj=1
	say "WARM: 100 games gen 7.13 vs gen 7.12 on the probe build, 250,000 nodes a move, concurrency $cj"
	rm -rf "$W/dump"; mkdir -p "$W/dump"
	t=$(date +%s)
	SV2_ORDER_DUMP="$W/dump" nice -n 5 "$FC" -engine "cmd=$OP" name=g713 option.OwnBook=false "option.Knobs=ENABLE_STATSCORE_PROFILE=1" nodes=250000 \
		-engine "cmd=$OP" name=g712 option.OwnBook=false "option.Knobs=$OFF,ENABLE_STATSCORE_PROFILE=1" nodes=250000 \
		-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand 353001 -rounds 50 -games 2 \
		-pgnout file=$W/warm.pgn notation=san nodes=true append=false > "$W/warm.log" 2>&1
	say "warm games: $(grep -E '^Games:' "$W/warm.log" | tail -1) · warnings $(grep -c 'have option' "$W/warm.log") · dumps $(ls "$W/dump" | wc -l) · $(( $(date +%s) - t ))s"
	timeout 600 "$PY" diagnostics/_order_profile.py "$W/dump" --name "HIST_H1=7=gen 7.13" --name "HIST_H1=0=gen 7.12" > "$W/warm_summary.txt" 2>&1
	say "WARM summary:"; show < "$W/warm_summary.txt"
fi

# ── shared: preflight, timed legs, reads ─────────────────────────────────────────────────────────────────────────────────
pre() {  # binary, arm name, arm knobs
	rm -f /tmp/q353_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$1" name=$2 option.OwnBook=false "option.Knobs=$3" st=0.05 restart=on \
		-engine "cmd=$1" name=ctl option.OwnBook=false st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q353_pre.engine.log level=info engine=true > /tmp/q353_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q353_pre.log)
	say "preflight $2: $(grep -E '^Games:' /tmp/q353_pre.log | tail -1) · warnings $wn · echoes the knobs $(grep -cF "$3" /tmp/q353_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q353_pre.log && grep -qF "$3" /tmp/q353_pre.engine.log
}
T_SP=0
selfplay_leg() {  # binary, leg name, arm name, arm knobs, tc, games, seed base (ctl = the binary's default)
	local bin=$1 leg=$2 arm=$3 kn=$4 tc=$5 want=$6 sb=$7 n left pairs seed f t seq=0
	say "leg $leg: $arm vs ctl at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$bin" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$bin" name=ctl option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		say "$leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, arm name, registered text → prints the pooled report; sets LO / HI / MID
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q353] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
	MID=$(grep -oE 'Elo [+-]?[0-9.]+' "$W/$1.txt" | head -1 | awk '{print $2}')
}
verdict() {  # leg, lo, hi, what a gain means, what harm means
	local v="unresolved"
	awk -v l="$2" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && v="$4 (lower bound > 0)"
	awk -v h="$3" 'BEGIN { exit !(h != "" && h + 0 < 0) }' && v="$5 (upper bound < 0)"
	say "$1: $v (95% $2 … $3)"
}

# ── 2 H2's follow-up, or 3 the per-part check ───────────────────────────────────────────────────────────────────────────
H2LEG=""; H2MID=-999
for leg in F K; do
	[ -s "$W351/$leg.txt" ] || continue
	lo=$(grep -oE '\(95% [+-]?[0-9.]+' "$W351/$leg.txt" | head -1 | sed 's/(95% //')
	mid=$(grep -oE 'Elo [+-]?[0-9.]+' "$W351/$leg.txt" | head -1 | awk '{print $2}')
	say "#351 leg $leg: Elo ${mid:-?} (95% lower ${lo:-?})"
	awk -v l="$lo" -v m="$mid" -v b="$H2MID" 'BEGIN { exit !(l != "" && l + 0 > 0 && m + 0 > b + 0) }' && { H2LEG=$leg; H2MID=$mid; }
done
if [ -n "$H2LEG" ]; then
	H2ARM=$([ $H2LEG = F ] && echo cf || echo cf1)
	H2KN=$(grep -E 'arms: cf1 \[' "$L351" | tail -1 | grep -oE "(: |· )$H2ARM \[[^]]*\]" | sed -E "s/^(: |· )$H2ARM \[//; s/\]$//")
	say "H2: leg $H2LEG ($H2ARM) is a GAIN at $H2MID ⇒ C and the judges for it · knobs [$H2KN]"
	d=$(fpb "$H2B" ""); x=$(fpb "$H2B" "$H2KN")
	say "h2 binary default [$d] (want $G713FP) · $H2ARM [$x] (!= default)"
	[ -n "$H2KN" ] && [ "$d" = "$G713FP" ] && [ -n "$x" ] && [ "$x" != "$d" ] || { say "☠️ the h2 gate failed — QUEUE 353 ABORTED"; exit 1; }
	pre "$H2B" "$H2ARM" "$H2KN" || { say "☠️ preflight failed — QUEUE 353 ABORTED"; exit 1; }
	selfplay_leg "$H2B" C "$H2ARM" "$H2KN" 40+0.4 1000 353201
	read_leg C "$H2ARM" "inside #351's band for $H2ARM"; verdict C "$LO" "$HI" "a GAIN" "HARMFUL"
	C_LO=$LO; C_HI=$HI
	leg_watch() {  # a leg's log unchanged for 15 min while its fastchess runs ⇒ a process snapshot, then interrupt
		( local p
		while sleep 60; do
			p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
			[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
			ps -eo pid,ppid,stat,wchan:24,etime,time,args --forest > "$W/stall_$(basename "${1%.log}")_$(date +%H%M).txt" 2>&1
			say "watchdog: $(basename "$1") unchanged for 15 min ⇒ process snapshot saved, interrupted (an engine hang)"
			kill -INT "$p"; sleep 60
			kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
		done ) & WATCH=$!
	}
	s11cmd() {
		S11CMD=$SF1
		[ -e "$GOK" ] || return 0
		mkdir -p /tmp/q353_g
		printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$W/sf11_crashes_s$1_$2.log" > /tmp/q353_g/s$1_$2.sh
		chmod +x /tmp/q353_g/s$1_$2.sh; S11CMD=/tmp/q353_g/s$1_$2.sh
	}
	jlog() { echo "$O/${1}_q353_s$2_$3.log"; }
	jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
	for L in g18:353311:ctl g18:353311:$H2ARM s11:353411:$H2ARM s11:353411:ctl g18:353312:$H2ARM g18:353312:ctl s11:353412:ctl s11:353412:$H2ARM g18:353313:ctl g18:353313:$H2ARM s11:353413:$H2ARM s11:353413:ctl; do
		IFS=: read -r j seed a <<< "$L"
		jdone $j $seed $a && continue
		stopped "judge $L"
		k=""; [ "$a" != ctl ] && k="option.Knobs=$H2KN"
		cj=3; [ -e "$GPAUSE" ] || [ -e "$PAUSE" ] && cj=1
		case $j in
			g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
			s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
		esac
		f=$(jlog $j $seed $a); : > "$f"; leg_watch "$f"; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$H2B" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
			-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
		kill $WATCH 2>/dev/null
		say "$j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s · concurrency $cj"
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
		for s in 1 2 3; do for a in ctl $H2ARM; do
			seed=$([ $j = g18 ] && echo $((353310 + s)) || echo $((353410 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > /tmp/q353_$j.txt
	done
	cat /tmp/q353_g18.txt /tmp/q353_s11.txt > /tmp/q353_ext.txt
	say "judges (seed arm games W L D; ctl = gen 7.13 on the h2 binary):"; { sed 's/^/SF18 /' /tmp/q353_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q353_s11.txt; } | show
	say "outside read (the ship rule: pooled z > −1, SF18 > −1σ, SF1.1 not negative):"
	{ cmpr $H2ARM ctl /tmp/q353_ext.txt "POOLED"; cmpr $H2ARM ctl /tmp/q353_g18.txt "SF18  "; cmpr $H2ARM ctl /tmp/q353_s11.txt "SF1.1 "; } | show
	say "C at 40+0.4: 95% $C_LO … $C_HI · #351 leg $H2LEG: $H2MID. The ship is the owner's call."
	say "h1's per-part check did not run (H2's reads took the slot): a later queue"
else
	say "no H2 arm is a GAIN (or #351 played no games) ⇒ h1's per-part check"
	prof() { printf 'setoption name Debug value true\nsetoption name Knobs value %s\nbench\nquit\n' "$1" | "$ENG" 2>&1 | grep -E 'P2\.5=' | tail -1; }
	q() { echo "$1" | grep -oE "$2=-?[0-9]+" | head -1 | cut -d= -f2; }
	refit() {  # profile line → "DIV OFF" (#348's rule), or nothing
		local lo md hi; lo=$(q "$1" 'P2\.5'); md=$(q "$1" 'P50'); hi=$(q "$1" 'P97\.5')
		[ -n "$lo" ] && [ -n "$md" ] && [ -n "$hi" ] || return 1
		# A zero-width profile (every sample in the zero bucket, as gen 7.12's and nb2's are) has no scale to fit: the rule
		# would give DIVISOR 1, which turns any non-zero history into a full-clamp reduction change. Keep gen 7.12's
		# constants, the ones the old bonus scale ran with.
		[ "$lo" = "$hi" ] && { echo "683 422"; return 0; }
		awk -v l=$lo -v m=$md -v h=$hi 'BEGIN { d = int((h - l) / 2 / 1.5 + 0.5); if (d < 1) d = 1; printf "%d %d\n", d, m + 422 * d / 683 }'
	}
	quiet_wait "the re-fit"
	pg=$(prof "ENABLE_STATSCORE_PROFILE=1")
	say "statScore profile gen 7.13: ${pg:-none} ⇒ the rule gives $(refit "$pg") (shipped: DIVISOR 4779, OFFSET 2952)"
	declare -A KN BITS
	BITS=([nb2]=5 [nb4]=3 [nb1]=6)
	for a in nb2 nb4 nb1; do
		pa=$(prof "HIST_H1=${BITS[$a]},ENABLE_STATSCORE_PROFILE=1")
		r=$(refit "$pa") || { say "☠️ no statScore profile for $a — QUEUE 353 ABORTED"; exit 1; }
		KN[$a]="HIST_H1=${BITS[$a]},STATSCORE_OFFSET=${r#* },STATSCORE_DIVISOR=${r% *}"
		x=$(fpb "$ENG" "${KN[$a]}")
		say "$a: profile ${pa:-none} ⇒ [${KN[$a]}] · bench [$x]"
		[ -n "$x" ] && [ "$x" != "$G713FP" ] || { say "☠️ $a does not move the engine — QUEUE 353 ABORTED"; exit 1; }
	done
	for a in nb2 nb4 nb1; do pre "$ENG" $a "${KN[$a]}" || { say "☠️ preflight failed — QUEUE 353 ABORTED"; exit 1; }; done
	declare -A SEEDB REG
	SEEDB=([nb2]=353501 [nb4]=353601 [nb1]=353701)
	REG=([nb2]="centre −20, band −40 … 0" [nb4]="centre −6, band −20 … +8" [nb1]="centre −6, band −20 … +8")
	for a in nb2 nb4 nb1; do
		selfplay_leg "$ENG" $a $a "${KN[$a]}" 10+0.1 2000 ${SEEDB[$a]}
		read_leg $a $a "${REG[$a]}"
		verdict $a "$LO" "$HI" "removing it GAINS: the part COSTS Elo (to the owner)" "the part EARNS its place"
	done
	say "knobs: nb2 [${KN[nb2]}] · nb4 [${KN[nb4]}] · nb1 [${KN[nb1]}]"
fi
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"; find "$DUMPS" -maxdepth 1 -newermt "$START" 2>/dev/null | show
echo "[q353] $(date) QUEUE 353 DONE"
