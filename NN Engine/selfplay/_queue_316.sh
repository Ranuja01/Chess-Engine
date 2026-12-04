#!/bin/bash
# 2026-12-03 (written while #315 run 1 was at ~560/1000; nothing here was read from run 2), queue #316: VERIFY block 1B.
# The candidate = S2d (LMR_FRAC=2) + the levers both #315 runs agree on, by the rule fixed in selfplay/spsa_agree.py
# (same sign, each |z| >= 1, pooled |z| >= 2.5, both moved that way, rounded value != start). All arms on one binary,
# s11pgo (#315's), so no build or layout difference: ctl = no knobs (gen 7.10's search), s2d = LMR_FRAC=2, tuned = s2d + T.
#  1 wait for #315 to end DONE; nothing else running; s11pgo default 254 / 29,326,268, S2d 250 / 24,923,117, tuned differs.
#  2 A: tuned vs ctl, 10+0.1 UHO, 2,000 g (seeds 316001+)  — the ship read (rule: >= +2σ, i.e. 95% lower bound > 0).
#    B: tuned vs s2d, 10+0.1, 2,000 g (seeds 316101+)      — information: what the tune added on top of S2d.
#    L: the equal-work ladder for s2d and tuned (diagnostics/uci_ladder.py), the §5b registered prediction.
#  3 only if A passes: C: tuned vs ctl, 40+0.4, 1,000 g (seeds 316201+) — does it scale (form B faded +35.9 → +2.8).
#    J: the judges, SF18 @ 1,100 nodes seeds 316311-3 and SF1.1 @ 320k seeds 316411-3, ctl and tuned, 250 g each,
#       ours at 250,000 nodes (ship rule: SF18 > -1σ, SF1.1 not negative, pooled from 3 + 3 seeds).
# REGISTERED (before run 2): A +5 … +30, centre +15 (S2d alone read +9.0 at 10+0.1 in #312); B 0 … +20, centre +7;
#   C +0 … +25, centre +8; judges pooled z > -1. Ladder: SEARCH-TUNING-PLAN §5b (nodes/depth within ±5% of S2d, WAC at
#   equal nodes +2 … +6 at 25k-100k, STS flat to +40).
# HOLDS for the timed legs (A, B, C): gaming.pause or q316.pause; the evening block 20:50-00:15 and weekend days
#   09:00-20:50 unless q316.go. The judges and the ladder are node-limited: they run under gaming.pause at concurrency 1.
# Stop: touch /mnt/e/chess_data/q316.stop (between chunks). Never edit this file or the binaries while it runs.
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
GW=/mnt/e/chess_data/r316
W=/mnt/e/chess_data/q316
ENG="$ND/build_uci/chess_engine_uci_s11pgo"
BLOG=/mnt/e/chess_data/q315.log
STOP=/mnt/e/chess_data/q316.stop
PAUSE=/mnt/e/chess_data/q316.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q316.go
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 254/300 nodes 29326268"
S2D_FP="solved 250/300 nodes 24923117"
KS="LMR_FRAC=2"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
show() { sed "s/^/[q316]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q316] $(date) stop file before $1 — QUEUE 316 DONE (relaunch to resume)"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_31[2-5]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
cnt() { local c; c=$(grep -c -- "$1" "$2" 2>/dev/null); echo "${c:-0}"; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }

# ── 1 wait for #315, the agreed levers, the gates ────────────────────────────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q316] $START queued; waiting for #315 (block 1B, two runs) to end DONE"
until grep -qE 'QUEUE 315 (DONE|ABORTED)' "$BLOG" 2>/dev/null && ! pgrep -f "[_]queue_315" >/dev/null; do stopped "the start"; sleep 60; done
grep -q 'QUEUE 315 DONE' "$BLOG" || { echo "[q316] ☠️ #315 ended ABORTED (relaunch #315 first) — QUEUE 316 ABORTED"; exit 1; }
busy && { echo "[q316] ☠️ another job is running — QUEUE 316 ABORTED"; exit 1; }
"$PY" selfplay/spsa_agree.py /mnt/e/chess_data/spsa/b1b_r1 /mnt/e/chess_data/spsa/b1b_r2 > "$W/agree.txt" 2>&1
show < "$W/agree.txt"
T=$(grep -oP '^KNOBS=\K.*' "$W/agree.txt")
[ -n "$T" ] || { echo "[q316] the two runs agree on NO lever under the registered rule: nothing to verify — QUEUE 316 DONE"; exit 0; }
TK="$KS,$T"
a=$(fp "$ENG" ""); s=$(fp "$ENG" "$KS"); t=$(fp "$ENG" "$TK")
echo "[q316] s11pgo default [$a] ($DEF) · S2d [$s] ($S2D_FP) · tuned $TK [$t] (must differ from S2d)"
[ "$a" = "$DEF" ] && [ "$s" = "$S2D_FP" ] && [ -n "$t" ] && [ "$t" != "$s" ] || { echo "[q316] ☠️ a gate failed — QUEUE 316 ABORTED"; exit 1; }
echo "$TK" > "$W/tuned_knobs.txt"
rm -f /tmp/q316_pre.engine.log
timeout 180 "$FC" -engine "cmd=$ENG" name=tuned option.OwnBook=false "option.Knobs=$TK" st=0.05 restart=on \
	-engine "cmd=$ENG" name=ctl option.OwnBook=false st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q316_pre.engine.log level=info engine=true > /tmp/q316_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q316_pre.log)
echo "[q316] preflight: $(grep -E '^Games:' /tmp/q316_pre.log | tail -1) · warnings $WN · echoes the knobs $(grep -cF "$TK" /tmp/q316_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q316_pre.log || { echo "[q316] ☠️ preflight failed — QUEUE 316 ABORTED"; exit 1; }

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
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q316] $(date '+%H:%M') guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
selfplay_leg() {  # leg name, opponent knobs ("" = ctl), opponent name, tc, games, seed base
	local leg=$1 ok=$2 on=$3 tc=$4 want=$5 sb=$6 n left pairs seed f t okn="" seq=0 held=0
	[ -n "$ok" ] && okn="option.Knobs=$ok"
	echo "[q316] $(date '+%m-%d %H:%M') leg $leg: tuned vs $on at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		until timed_ok; do stopped "a $leg chunk"; [ $held = 0 ] && echo "[q316] $(date '+%m-%d %H:%M') $leg held"; held=1; sleep 30; done
		held=0; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=tuned option.OwnBook=false "option.Knobs=$TK" tc=$tc timemargin=250 \
			-engine "cmd=$ENG" name=$on option.OwnBook=false $okn tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		echo "[q316] $(date '+%m-%d %H:%M') $leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, registered text → prints the pooled report; sets LO / HI
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 tuned 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q316] leg $1 pooled ($(leg_count $1) finished; registered $2):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
}

# ── 2 A, B and the ladder ────────────────────────────────────────────────────────────────────────────────────────────────
selfplay_leg A "" ctl 10+0.1 2000 316001
read_leg A "+5 … +30, centre +15"; A_LO=$LO; A_HI=$HI
selfplay_leg B "$KS" s2d 10+0.1 2000 316101
read_leg B "0 … +20, centre +7"
stopped "the ladder"
echo "[q316] $(date '+%m-%d %H:%M') equal-work ladder (node-limited): s2d and tuned"
for arm in "s2d|$KS" "tuned|$TK"; do
	IFS='|' read -r lab kn <<< "$arm"
	"$PY" diagnostics/uci_ladder.py --binary "$ENG" --label "q316_$lab" --knobs "$kn" --nodes 25000,100000,249014 2>&1 \
		| grep -E 'score:|FAILED|Error' | show
done

# ── 3 C and the judges, only after A passes ─────────────────────────────────────────────────────────────────────────────
if awk -v l="$A_LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }'; then
	echo "[q316] A passes (95% $A_LO … $A_HI): C and the judges"
	selfplay_leg C "" ctl 40+0.4 1000 316201
	read_leg C "+0 … +25, centre +8"; C_LO=$LO; C_HI=$HI
	leg_watch() {
		( local p
		while sleep 60; do
			p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
			[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
			echo "[q316] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ interrupted (an engine hang)"
			kill -INT "$p"; sleep 60
			kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
		done ) & WATCH=$!
	}
	s11cmd() {
		S11CMD=$SF1; S11LOG=""
		[ -e "$GOK" ] || return 0
		mkdir -p /tmp/q316_g; S11LOG=$W/sf11_crashes_s$1_$2.log
		printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q316_g/s$1_$2.sh
		chmod +x /tmp/q316_g/s$1_$2.sh; S11CMD=/tmp/q316_g/s$1_$2.sh
	}
	jlog() { echo "$O/${1}_q316_s$2_$3.log"; }
	jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
	for L in g18:316311:ctl g18:316311:tuned s11:316411:tuned s11:316411:ctl g18:316312:tuned g18:316312:ctl s11:316412:ctl s11:316412:tuned g18:316313:ctl g18:316313:tuned s11:316413:tuned s11:316413:ctl; do
		IFS=: read -r j seed a <<< "$L"
		jdone $j $seed $a && continue
		stopped "judge $L"
		k=""; [ "$a" = tuned ] && k="option.Knobs=$TK"
		cj=3; [ -e "$GPAUSE" ] && cj=1
		case $j in
			g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
			s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
		esac
		f=$(jlog $j $seed $a); : > "$f"; leg_watch "$f"; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
			-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
		kill $WATCH 2>/dev/null
		echo "[q316] $(date '+%m-%d %H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s · concurrency $cj"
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
		for s in 1 2 3; do for a in ctl tuned; do
			seed=$([ $j = g18 ] && echo $((316310 + s)) || echo $((316410 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > /tmp/q316_$j.txt
	done
	cat /tmp/q316_g18.txt /tmp/q316_s11.txt > /tmp/q316_ext.txt
	echo "[q316] judges (seed arm games W L D; ctl = gen 7.10's search): "; { sed 's/^/SF18 /' /tmp/q316_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q316_s11.txt; } | show
	echo "[q316] outside read (registered pooled z > -1; ship rule SF18 > -1σ, SF1.1 not negative):"
	{ cmpr tuned ctl /tmp/q316_ext.txt "POOLED"; cmpr tuned ctl /tmp/q316_g18.txt "SF18  "; cmpr tuned ctl /tmp/q316_s11.txt "SF1.1 "; } | show
	echo "[q316] C at 40+0.4: 95% $C_LO … $C_HI"
else
	echo "[q316] A does NOT pass (95% $A_LO … $A_HI): no 40+0.4 leg, no judges; the tune's levers go back to the register"
fi
echo "[q316] candidate: $TK"
echo "[q316] TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
echo "[q316] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q316] $(date) QUEUE 316 DONE"
