#!/bin/bash
# 2026-12-09 ~11:40 (written while #318 leg C ran; nothing here was read from a null-gate game on gen 7.11),
# queue #319: N1, THE NULL-MOVE EVAL GATE, ON GEN 7.11. Owner 12-09: "i don't mind the order but im just trying to optimize"
# after I proposed starting Stack E (S4, the node-entry eval and its consumers) before another tune block. N1 is the first
# ready arm (S4-NODE-EVAL-AUDIT §9b): ENABLE_NULL_EVAL_GATE=1 = a null move only where the node's static eval is at or above
# beta (side-to-move frame); it also turns on the node-entry eval at every out-of-check node (+1.6% interior evals, §9b Q1).
# 12-02 counters (gen 7.10 bench set): null moves below beta cut 0.27% of the time (1,436 of 533,970) against 74.6% above;
# the flat gate's bench: gen 7.10 −4.2% nodes, −5 solved; S2d −6.5%, −4 solved. Both arms on ONE binary, production g711pgo:
# ctl = no knobs (gen 7.11), ng = the knob.
#  1 wait for #318 to end; nothing else running; production == g711pgo; default 252 / 23,695,629; ng differs; preflight.
#  L the equal-work ladder (node-limited, diagnostics/uci_ladder.py): ctl and ng at 25k / 100k / 249k — information.
#  2 A: ng vs ctl, 10+0.1 UHO, 2,000 g (seeds 319001+) — the ship read (rule: 95% lower bound > 0).
#  3 A passes: C: ng vs ctl, 40+0.4, 1,000 g (seeds 319201+), then the judges (SF18 @ 1,100 nodes seeds 319311-3, SF1.1 @ 320k
#    seeds 319411-3, ctl and ng, 250 g each, ours at 250,000 nodes; ship rule: pooled z > -1, SF18 > -1σ, SF1.1 not negative).
#    A neutral or failing: nothing more. Unlike #318 no 40+0.4 information leg: a node SAVER is not the depth-sensitive kind
#    the C leg was for, and the box goes to the next S4 arm instead. N1 then stays a finalist; its partner test is the
#    audit's option 3 2×2 (the gate with the per-side null-move ply gates relaxed, since those stood in for an eval gate).
# REGISTERED (before any N1 game or bench on gen 7.11): bench ng / default −4 … −9% nodes; ladder ng − ctl WAC −5 … +2 at each
#   budget, STS within ±30; A −10 … +15, centre +3 (as registered 12-02; a node saving below ~35% reads level in games,
#   memory node-savings-below-35-percent-are-elo-neutral-dont-scale-from-a-bundle); depth per move +0 … +0.2.
# HOLDS for the timed legs (A, C): gaming.pause or q319.pause; the evening block 20:50-00:15 and weekend days 09:00-20:50
#   unless q319.go. The judges and the ladder are node-limited: they run under gaming.pause at concurrency 1.
# Stop: touch /mnt/e/chess_data/q319.stop (between chunks). Never edit this file or the binaries while it runs.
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
GW=/mnt/e/chess_data/r319
W=/mnt/e/chess_data/q319
ENG="$ND/build_uci/chess_engine_uci_g711pgo"
PROD="$ND/build_uci/chess_engine_uci"
BLOG=/mnt/e/chess_data/q318.log
STOP=/mnt/e/chess_data/q319.stop
PAUSE=/mnt/e/chess_data/q319.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q319.go
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 252/300 nodes 23695629"
NG="ENABLE_NULL_EVAL_GATE=1"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
show() { sed "s/^/[q319]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q319] $(date) stop file before $1 — QUEUE 319 DONE (relaunch to resume)"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_31[2-8]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }

# ── 1 wait for #318, the gates ───────────────────────────────────────────────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q319] $START queued; waiting for #318 (combo4 on gen 7.11) to end"
until grep -qE 'QUEUE 318 (DONE|ABORTED)' "$BLOG" 2>/dev/null && ! pgrep -f "[_]queue_318" >/dev/null; do stopped "the start"; sleep 60; done
busy && { echo "[q319] ☠️ another job is running — QUEUE 319 ABORTED"; exit 1; }
cmp -s "$ENG" "$PROD" || { echo "[q319] ☠️ production is not g711pgo — QUEUE 319 ABORTED"; exit 1; }
a=$(fp "$ENG" ""); c=$(fp "$ENG" "$NG")
na=$(echo "$a" | grep -oE '[0-9]+$'); nc=$(echo "$c" | grep -oE '[0-9]+$')
echo "[q319] g711pgo default [$a] ($DEF) · ng [$c] (must differ; registered −4 … −9% nodes): $(awk -v a=${na:-1} -v c=${nc:-0} 'BEGIN { printf "%+.1f%% nodes", 100 * (c / a - 1) }')"
[ "$a" = "$DEF" ] && [ -n "$c" ] && [ "$c" != "$a" ] || { echo "[q319] ☠️ a gate failed — QUEUE 319 ABORTED"; exit 1; }
rm -f /tmp/q319_pre.engine.log
timeout 180 "$FC" -engine "cmd=$ENG" name=ng option.OwnBook=false "option.Knobs=$NG" st=0.05 restart=on \
	-engine "cmd=$ENG" name=ctl option.OwnBook=false st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q319_pre.engine.log level=info engine=true > /tmp/q319_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q319_pre.log)
echo "[q319] preflight: $(grep -E '^Games:' /tmp/q319_pre.log | tail -1) · warnings $WN · echoes the knob $(grep -cF "$NG" /tmp/q319_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q319_pre.log || { echo "[q319] ☠️ preflight failed — QUEUE 319 ABORTED"; exit 1; }

# ── L the equal-work ladder ──────────────────────────────────────────────────────────────────────────────────────────────
stopped "the ladder"
echo "[q319] $(date '+%m-%d %H:%M') equal-work ladder (node-limited): ctl and ng (registered: WAC ng − ctl −5 … +2 at each budget, STS within ±30)"
for arm in "ctl|" "ng|$NG"; do
	IFS='|' read -r lab kn <<< "$arm"
	"$PY" diagnostics/uci_ladder.py --binary "$ENG" --label "q319_$lab" --knobs "$kn" --nodes 25000,100000,249014 2>&1 \
		| grep -E 'score:|FAILED|Error' | show
done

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
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q319] $(date '+%H:%M') guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
selfplay_leg() {  # leg name, tc, games, seed base
	local leg=$1 tc=$2 want=$3 sb=$4 n left pairs seed f t seq=0 held=0
	echo "[q319] $(date '+%m-%d %H:%M') leg $leg: ng vs ctl at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		until timed_ok; do stopped "a $leg chunk"; [ $held = 0 ] && echo "[q319] $(date '+%m-%d %H:%M') $leg held"; held=1; sleep 30; done
		held=0; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=ng option.OwnBook=false "option.Knobs=$NG" tc=$tc timemargin=250 \
			-engine "cmd=$ENG" name=ctl option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		echo "[q319] $(date '+%m-%d %H:%M') $leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, registered text → prints the pooled report; sets LO / HI
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 ng 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q319] leg $1 pooled ($(leg_count $1) finished; registered $2):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
}

# ── 2 A ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
selfplay_leg A 10+0.1 2000 319001
read_leg A "−10 … +15, centre +3"; A_LO=$LO; A_HI=$HI
A_PASS=0
awk -v l="$A_LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && A_PASS=1

# ── 3 C and the judges, only after A passes ─────────────────────────────────────────────────────────────────────────────
if [ $A_PASS = 1 ]; then
	echo "[q319] A passes (95% $A_LO … $A_HI): C and the judges"
	selfplay_leg C 40+0.4 1000 319201
	read_leg C "−10 … +15, centre +3"; C_LO=$LO; C_HI=$HI
	leg_watch() {
		( local p
		while sleep 60; do
			p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
			[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
			echo "[q319] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ interrupted (an engine hang)"
			kill -INT "$p"; sleep 60
			kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
		done ) & WATCH=$!
	}
	s11cmd() {
		S11CMD=$SF1; S11LOG=""
		[ -e "$GOK" ] || return 0
		mkdir -p /tmp/q319_g; S11LOG=$W/sf11_crashes_s$1_$2.log
		printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q319_g/s$1_$2.sh
		chmod +x /tmp/q319_g/s$1_$2.sh; S11CMD=/tmp/q319_g/s$1_$2.sh
	}
	jlog() { echo "$O/${1}_q319_s$2_$3.log"; }
	jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
	for L in g18:319311:ctl g18:319311:ng s11:319411:ng s11:319411:ctl g18:319312:ng g18:319312:ctl s11:319412:ctl s11:319412:ng g18:319313:ctl g18:319313:ng s11:319413:ng s11:319413:ctl; do
		IFS=: read -r j seed a <<< "$L"
		jdone $j $seed $a && continue
		stopped "judge $L"
		k=""; [ "$a" = ng ] && k="option.Knobs=$NG"
		cj=3; [ -e "$GPAUSE" ] && cj=1
		case $j in
			g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
			s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
		esac
		f=$(jlog $j $seed $a); : > "$f"; leg_watch "$f"; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
			-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
		kill $WATCH 2>/dev/null
		echo "[q319] $(date '+%m-%d %H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s · concurrency $cj"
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
		for s in 1 2 3; do for a in ctl ng; do
			seed=$([ $j = g18 ] && echo $((319310 + s)) || echo $((319410 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > /tmp/q319_$j.txt
	done
	cat /tmp/q319_g18.txt /tmp/q319_s11.txt > /tmp/q319_ext.txt
	echo "[q319] judges (seed arm games W L D; ctl = gen 7.11): "; { sed 's/^/SF18 /' /tmp/q319_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q319_s11.txt; } | show
	echo "[q319] outside read (ship rule: pooled z > -1, SF18 > -1σ, SF1.1 not negative):"
	{ cmpr ng ctl /tmp/q319_ext.txt "POOLED"; cmpr ng ctl /tmp/q319_g18.txt "SF18  "; cmpr ng ctl /tmp/q319_s11.txt "SF1.1 "; } | show
	echo "[q319] C at 40+0.4: 95% $C_LO … $C_HI"
else
	echo "[q319] A does not pass (95% $A_LO … $A_HI): no 40+0.4 leg, no judges; N1 stays a finalist (partner: the option 3 2×2)"
fi
echo "[q319] knob: $NG"
echo "[q319] TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
echo "[q319] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q319] $(date) QUEUE 319 DONE"
