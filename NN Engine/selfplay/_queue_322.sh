#!/bin/bash
# 2026-12-10 ~00:10 (written while #320 built and verified F1; nothing here was read from an F1 game),
# queue #322: F1 IN GAMES, ON GEN 7.11. S4 option 5 (S4-NODE-EVAL-AUDIT §7 / §9b): FUTILITY_PARENT=1000 = futility decided on
# the node's own eval before the move is made (sv2::futility_before_make), so a pruned late quiet costs no make, no child eval.
# A SPEED item: it ships on "not harmful" (owner 11-20, hygiene rule), not on +2σ. N1 did not ship (#319: −0.03% nodes, leg A
# not played), so F1's base is gen 7.11. Both arms on ONE binary, f1pgo (#320): ctl = no knobs (gen 7.11's moves), f1 = the knob.
#  1 wait for #321 (the rating test) to end; nothing else running; #320 verified and done; f1pgo default 252 / 23,695,629;
#    F1 differs; preflight (0 warnings, the knob echoed).
#  2 A: f1 vs ctl, 10+0.1 UHO, 2,000 g (seeds 322001+).
#  3 A not harmful (z > −1): the judges (SF18 @ 1,100 nodes seeds 322311-3, SF1.1 @ 320k seeds 322411-3, ctl and f1, 250 g
#    each, ours at 250,000 nodes). Equal nodes hide the speed, so the judges ask only whether F1's prunes cost quality.
#    No 40+0.4 leg: a speed item's gain is a fixed fraction of time at every control, and #320's ladder read the quality.
# REGISTERED (before any F1 game): A f1 − ctl −8 … +12, centre +2 (#320 registered pinned bench time F1 / ctl 0.93 … 0.99,
#   centre 0.96; ~4% time is ~+2-3 Elo at 10+0.1, below this leg's resolution, hence the not-harmful bar); judges pooled
#   f1 − ctl −2 … +2 pp, centre 0. SHIP RULE (hygiene / speed): A z > −1 and pooled judges z > −1, then the owner's yes.
# HOLDS for leg A: gaming.pause or q322.pause; the evening block 20:50-00:15 and weekend days 09:00-20:50 unless q322.go.
#   The judges are node-limited: they run under gaming.pause at concurrency 1.
# Stop: touch /mnt/e/chess_data/q322.stop (between chunks). Never edit this file or the binaries while it runs.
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
GW=/mnt/e/chess_data/r322
W=/mnt/e/chess_data/q322
ENG="$ND/build_uci/chess_engine_uci_f1pgo"
L320=/mnt/e/chess_data/q320.log
L321=/mnt/e/chess_data/q321.log
STOP=/mnt/e/chess_data/q322.stop
PAUSE=/mnt/e/chess_data/q322.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q322.go
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 252/300 nodes 23695629"
F1="FUTILITY_PARENT=1000"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
show() { sed "s/^/[q322]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q322] $(date) stop file before $1 — QUEUE 322 DONE (relaunch to resume)"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_31[89]|[_]queue_32[01]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }

# ── 1 wait for #321, the gates ───────────────────────────────────────────────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q322] $START queued; waiting for #321 (the gen 7.11 rating test) to end"
until grep -qE 'QUEUE 321 (DONE|ABORTED)' "$L321" 2>/dev/null && ! pgrep -f "[_]queue_321" >/dev/null; do stopped "the start"; sleep 60; done
busy && { echo "[q322] ☠️ another job is running — QUEUE 322 ABORTED"; exit 1; }
grep -q '✅ verify' "$L320" && tail -n 1 "$L320" | grep -q 'QUEUE 320 DONE' || { echo "[q322] ☠️ #320 did not verify and finish — QUEUE 322 ABORTED"; exit 1; }
a=$(fp "$ENG" ""); c=$(fp "$ENG" "$F1")
na=$(echo "$a" | grep -oE '[0-9]+$'); nc=$(echo "$c" | grep -oE '[0-9]+$')
echo "[q322] f1pgo default [$a] ($DEF) · f1 [$c] (must differ): $(awk -v a=${na:-1} -v c=${nc:-0} 'BEGIN { printf "%+.1f%% nodes", 100 * (c / a - 1) }')"
[ "$a" = "$DEF" ] && [ -n "$c" ] && [ "$c" != "$a" ] || { echo "[q322] ☠️ a gate failed — QUEUE 322 ABORTED"; exit 1; }
rm -f /tmp/q322_pre.engine.log
timeout 180 "$FC" -engine "cmd=$ENG" name=f1 option.OwnBook=false "option.Knobs=$F1" st=0.05 restart=on \
	-engine "cmd=$ENG" name=ctl option.OwnBook=false st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q322_pre.engine.log level=info engine=true > /tmp/q322_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q322_pre.log)
echo "[q322] preflight: $(grep -E '^Games:' /tmp/q322_pre.log | tail -1) · warnings $WN · echoes the knob $(grep -cF "$F1" /tmp/q322_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q322_pre.log || { echo "[q322] ☠️ preflight failed — QUEUE 322 ABORTED"; exit 1; }

# ── timed self-play leg ──────────────────────────────────────────────────────────────────────────────────────────────────
timed_ok() {
	local m d
	[ -e "$PAUSE" ] || [ -e "$GPAUSE" ] && return 1
	[ -e "$GO" ] && return 0
	m=$(( 10#$(date +%H) * 60 + 10#$(date +%M) )); d=$(date +%u)
	[ $m -ge 1250 ] || [ $m -lt 15 ] && return 1                         # the evening block 20:50-00:15
	[ $d -ge 6 ] && [ $m -ge 540 ] && [ $m -lt 1250 ] && return 1        # weekend days 09:00-20:50
	return 0
}
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q322] $(date '+%H:%M') guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
selfplay_leg() {  # leg name, tc, games, seed base
	local leg=$1 tc=$2 want=$3 sb=$4 n left pairs seed f t seq=0 held=0
	echo "[q322] $(date '+%m-%d %H:%M') leg $leg: f1 vs ctl at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		until timed_ok; do stopped "a $leg chunk"; [ $held = 0 ] && echo "[q322] $(date '+%m-%d %H:%M') $leg held"; held=1; sleep 30; done
		held=0; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=f1 option.OwnBook=false "option.Knobs=$F1" tc=$tc timemargin=250 \
			-engine "cmd=$ENG" name=ctl option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		echo "[q322] $(date '+%m-%d %H:%M') $leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, registered text → prints the pooled report; sets LO / HI
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 f1 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q322] leg $1 pooled ($(leg_count $1) finished; registered $2):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
}

# ── 2 A ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
selfplay_leg A 10+0.1 2000 322001
read_leg A "−8 … +12, centre +2"; A_LO=$LO; A_HI=$HI
A_Z=$(awk -v l="$A_LO" -v h="$A_HI" 'BEGIN { if (l == "" || h == "" || h <= l) print "nan"; else printf "%+.2f", ((l + h) / 2) / ((h - l) / 3.92) }')
A_OK=0
awk -v z="$A_Z" 'BEGIN { exit !(z != "nan" && z + 0 > -1) }' && A_OK=1

# ── 3 the judges, only when A is not harmful ────────────────────────────────────────────────────────────────────────────
if [ $A_OK = 1 ]; then
	echo "[q322] A not harmful (95% $A_LO … $A_HI, z $A_Z > −1): the judges"
	leg_watch() {
		( local p
		while sleep 60; do
			p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
			[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
			echo "[q322] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ interrupted (an engine hang)"
			kill -INT "$p"; sleep 60
			kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
		done ) & WATCH=$!
	}
	s11cmd() {
		S11CMD=$SF1; S11LOG=""
		[ -e "$GOK" ] || return 0
		mkdir -p /tmp/q322_g; S11LOG=$W/sf11_crashes_s$1_$2.log
		printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q322_g/s$1_$2.sh
		chmod +x /tmp/q322_g/s$1_$2.sh; S11CMD=/tmp/q322_g/s$1_$2.sh
	}
	jlog() { echo "$O/${1}_q322_s$2_$3.log"; }
	jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
	for L in g18:322311:ctl g18:322311:f1 s11:322411:f1 s11:322411:ctl g18:322312:f1 g18:322312:ctl s11:322412:ctl s11:322412:f1 g18:322313:ctl g18:322313:f1 s11:322413:f1 s11:322413:ctl; do
		IFS=: read -r j seed a <<< "$L"
		jdone $j $seed $a && continue
		stopped "judge $L"
		k=""; [ "$a" = f1 ] && k="option.Knobs=$F1"
		cj=3; [ -e "$GPAUSE" ] && cj=1
		case $j in
			g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
			s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
		esac
		f=$(jlog $j $seed $a); : > "$f"; leg_watch "$f"; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
			-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
		kill $WATCH 2>/dev/null
		echo "[q322] $(date '+%m-%d %H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s · concurrency $cj"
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
		for s in 1 2 3; do for a in ctl f1; do
			seed=$([ $j = g18 ] && echo $((322310 + s)) || echo $((322410 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > /tmp/q322_$j.txt
	done
	cat /tmp/q322_g18.txt /tmp/q322_s11.txt > /tmp/q322_ext.txt
	echo "[q322] judges (seed arm games W L D; ctl = gen 7.11's moves): "; { sed 's/^/SF18 /' /tmp/q322_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q322_s11.txt; } | show
	echo "[q322] outside read (registered pooled −2 … +2 pp, centre 0; ship rule: pooled z > -1):"
	{ cmpr f1 ctl /tmp/q322_ext.txt "POOLED"; cmpr f1 ctl /tmp/q322_g18.txt "SF18  "; cmpr f1 ctl /tmp/q322_s11.txt "SF1.1 "; } | show
	echo "[q322] A at 10+0.1: 95% $A_LO … $A_HI, z $A_Z"
else
	echo "[q322] A reads harmful or unreadable (95% $A_LO … $A_HI, z $A_Z): no judges; F1 parked with a re-test trigger"
fi
echo "[q322] knob: $F1"
echo "[q322] TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
echo "[q322] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q322] $(date) QUEUE 322 DONE"
