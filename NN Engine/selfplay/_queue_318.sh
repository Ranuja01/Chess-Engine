#!/bin/bash
# 2026-12-09 ~00:55 (written while #317, the gen 7.11 ship build, ran; nothing here was read from a combo4 game on gen 7.11),
# queue #318: COMBO4 ON GEN 7.11. Owner 12-09 ~00:30: "ship it as gen 7.11 … should we go with our next tasks?" — the plan's next
# item (SEARCH-TUNING-PLAN §5c: "combo4 on the winner"). combo4 = CHECK_EXT_FORM=4 (a checking move is extended when it is a
# discovered check or its own exchange value is not losing), SV2_SINGLE_REPLY_EXT=1 (an in-check single reply one ply deeper),
# SV2_NULL_THREAT=1 (a null fail-low against a mate turns off pruning and LMR in that node). The parts alone were null on the
# equal-work ladder; together on gen 7.10 WAC +6 / +7 / +7 at 25k / 100k / 249k, colour-mirrored +11 / +12 / +4, STS held; a node
# ADDER (+20.6% bench nodes on gen 7.10). Gen 7.11 is a node saver (-4.9% vs S2d), the pairing the register asked for
# (memory node-increasing-fixes-park-and-pair-later). Both arms on ONE binary, production g711pgo: ctl = no knobs (gen 7.11),
# c4 = the three knobs.
#  1 wait for #317 to end with GEN 7.11 SHIPPED; nothing else running; production == g711pgo; default 252 / 23,695,629;
#    c4 differs from default; preflight 0 warnings.
#  L the equal-work ladder (node-limited, diagnostics/uci_ladder.py): ctl and c4 at 25k / 100k / 249k — information.
#  2 A: c4 vs ctl, 10+0.1 UHO, 2,000 g (seeds 318001+) — the ship read (rule: 95% lower bound > 0).
#  3 A passes: C: c4 vs ctl, 40+0.4, 1,000 g (seeds 318201+), then the judges (SF18 @ 1,100 nodes seeds 318311-3, SF1.1 @ 320k
#    seeds 318411-3, ctl and c4, 250 g each, ours at 250,000 nodes; ship rule: pooled z > -1, SF18 > -1σ, SF1.1 not negative).
#    A neutral (95% range spans 0): C only, as information (extensions are depth-sensitive; a neutral 10+0.1 read can hide a
#    40+0.4 gain), no judges; combo4 stays a finalist with its partner trigger. A fails (upper < 0): nothing more.
# REGISTERED (before any combo4 game on gen 7.11): bench c4 / default +12 … +28% nodes; ladder c4 − ctl WAC +3 … +9 at each
#   budget, STS within ±30; A −15 … +20, centre +3; C −10 … +25, centre +6; judges pooled z > −1, SF1.1 centre +1.5 pp (the
#   study's target: SF1.1's tactical efficiency).
# HOLDS for the timed legs (A, C): gaming.pause or q318.pause; the evening block 20:50-00:15 and weekend days 09:00-20:50
#   unless q318.go. The judges and the ladder are node-limited: they run under gaming.pause at concurrency 1.
# Stop: touch /mnt/e/chess_data/q318.stop (between chunks). Never edit this file or the binaries while it runs.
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
GW=/mnt/e/chess_data/r318
W=/mnt/e/chess_data/q318
ENG="$ND/build_uci/chess_engine_uci_g711pgo"
PROD="$ND/build_uci/chess_engine_uci"
BLOG=/mnt/e/chess_data/q317.log
STOP=/mnt/e/chess_data/q318.stop
PAUSE=/mnt/e/chess_data/q318.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q318.go
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 252/300 nodes 23695629"
C4="CHECK_EXT_FORM=4,SV2_SINGLE_REPLY_EXT=1,SV2_NULL_THREAT=1"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
show() { sed "s/^/[q318]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q318] $(date) stop file before $1 — QUEUE 318 DONE (relaunch to resume)"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_31[2-7]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }

# ── 1 wait for #317, the gates ───────────────────────────────────────────────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q318] $START queued; waiting for #317 (the gen 7.11 ship build) to end"
until grep -qE 'QUEUE 317 (DONE|ABORTED)' "$BLOG" 2>/dev/null && ! pgrep -f "[_]queue_317" >/dev/null; do stopped "the start"; sleep 60; done
grep -q 'GEN 7.11 SHIPPED' "$BLOG" || { echo "[q318] ☠️ #317 did not ship gen 7.11 — QUEUE 318 ABORTED"; exit 1; }
busy && { echo "[q318] ☠️ another job is running — QUEUE 318 ABORTED"; exit 1; }
cmp -s "$ENG" "$PROD" || { echo "[q318] ☠️ production is not g711pgo — QUEUE 318 ABORTED"; exit 1; }
a=$(fp "$ENG" ""); c=$(fp "$ENG" "$C4")
na=$(echo "$a" | grep -oE '[0-9]+$'); nc=$(echo "$c" | grep -oE '[0-9]+$')
echo "[q318] g711pgo default [$a] ($DEF) · c4 [$c] (must differ; registered +12 … +28% nodes): $(awk -v a=${na:-1} -v c=${nc:-0} 'BEGIN { printf "%+.1f%% nodes", 100 * (c / a - 1) }')"
[ "$a" = "$DEF" ] && [ -n "$c" ] && [ "$c" != "$a" ] || { echo "[q318] ☠️ a gate failed — QUEUE 318 ABORTED"; exit 1; }
rm -f /tmp/q318_pre.engine.log
timeout 180 "$FC" -engine "cmd=$ENG" name=c4 option.OwnBook=false "option.Knobs=$C4" st=0.05 restart=on \
	-engine "cmd=$ENG" name=ctl option.OwnBook=false st=0.05 restart=on \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
	-log file=/tmp/q318_pre.engine.log level=info engine=true > /tmp/q318_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q318_pre.log)
echo "[q318] preflight: $(grep -E '^Games:' /tmp/q318_pre.log | tail -1) · warnings $WN · echoes the knobs $(grep -cF "$C4" /tmp/q318_pre.engine.log)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q318_pre.log || { echo "[q318] ☠️ preflight failed — QUEUE 318 ABORTED"; exit 1; }

# ── L the equal-work ladder ──────────────────────────────────────────────────────────────────────────────────────────────
stopped "the ladder"
echo "[q318] $(date '+%m-%d %H:%M') equal-work ladder (node-limited): ctl and c4 (registered: WAC c4 − ctl +3 … +9 at each budget, STS within ±30)"
for arm in "ctl|" "c4|$C4"; do
	IFS='|' read -r lab kn <<< "$arm"
	"$PY" diagnostics/uci_ladder.py --binary "$ENG" --label "q318_$lab" --knobs "$kn" --nodes 25000,100000,249014 2>&1 \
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
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q318] $(date '+%H:%M') guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
selfplay_leg() {  # leg name, tc, games, seed base
	local leg=$1 tc=$2 want=$3 sb=$4 n left pairs seed f t seq=0 held=0
	echo "[q318] $(date '+%m-%d %H:%M') leg $leg: c4 vs ctl at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		until timed_ok; do stopped "a $leg chunk"; [ $held = 0 ] && echo "[q318] $(date '+%m-%d %H:%M') $leg held"; held=1; sleep 30; done
		held=0; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -ge 200 ] && continue                    # a whole chunk from a previous launch
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=c4 option.OwnBook=false "option.Knobs=$C4" tc=$tc timemargin=250 \
			-engine "cmd=$ENG" name=ctl option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		echo "[q318] $(date '+%m-%d %H:%M') $leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
read_leg() {  # leg, registered text → prints the pooled report; sets LO / HI
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 c4 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q318] leg $1 pooled ($(leg_count $1) finished; registered $2):"; show < "$W/$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
}

# ── 2 A ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
selfplay_leg A 10+0.1 2000 318001
read_leg A "−15 … +20, centre +3"; A_LO=$LO; A_HI=$HI
A_PASS=0; A_NEUTRAL=0
awk -v l="$A_LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && A_PASS=1
[ $A_PASS = 0 ] && awk -v h="$A_HI" 'BEGIN { exit !(h != "" && h + 0 > 0) }' && A_NEUTRAL=1

# ── 3 C, and the judges only after A passes ─────────────────────────────────────────────────────────────────────────────
if [ $A_PASS = 1 ] || [ $A_NEUTRAL = 1 ]; then
	[ $A_PASS = 1 ] && echo "[q318] A passes (95% $A_LO … $A_HI): C and the judges" \
		|| echo "[q318] A NEUTRAL (95% $A_LO … $A_HI): C as information, no judges"
	selfplay_leg C 40+0.4 1000 318201
	read_leg C "−10 … +25, centre +6"; C_LO=$LO; C_HI=$HI
fi
if [ $A_PASS = 1 ]; then
	leg_watch() {
		( local p
		while sleep 60; do
			p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
			[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
			echo "[q318] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ interrupted (an engine hang)"
			kill -INT "$p"; sleep 60
			kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
		done ) & WATCH=$!
	}
	s11cmd() {
		S11CMD=$SF1; S11LOG=""
		[ -e "$GOK" ] || return 0
		mkdir -p /tmp/q318_g; S11LOG=$W/sf11_crashes_s$1_$2.log
		printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q318_g/s$1_$2.sh
		chmod +x /tmp/q318_g/s$1_$2.sh; S11CMD=/tmp/q318_g/s$1_$2.sh
	}
	jlog() { echo "$O/${1}_q318_s$2_$3.log"; }
	jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
	for L in g18:318311:ctl g18:318311:c4 s11:318411:c4 s11:318411:ctl g18:318312:c4 g18:318312:ctl s11:318412:ctl s11:318412:c4 g18:318313:ctl g18:318313:c4 s11:318413:c4 s11:318413:ctl; do
		IFS=: read -r j seed a <<< "$L"
		jdone $j $seed $a && continue
		stopped "judge $L"
		k=""; [ "$a" = c4 ] && k="option.Knobs=$C4"
		cj=3; [ -e "$GPAUSE" ] && cj=1
		case $j in
			g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
			s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
		esac
		f=$(jlog $j $seed $a); : > "$f"; leg_watch "$f"; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$ENG" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
			-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
		kill $WATCH 2>/dev/null
		echo "[q318] $(date '+%m-%d %H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s · concurrency $cj"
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
		for s in 1 2 3; do for a in ctl c4; do
			seed=$([ $j = g18 ] && echo $((318310 + s)) || echo $((318410 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > /tmp/q318_$j.txt
	done
	cat /tmp/q318_g18.txt /tmp/q318_s11.txt > /tmp/q318_ext.txt
	echo "[q318] judges (seed arm games W L D; ctl = gen 7.11): "; { sed 's/^/SF18 /' /tmp/q318_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q318_s11.txt; } | show
	echo "[q318] outside read (registered pooled z > -1, SF1.1 centre +1.5 pp; ship rule SF18 > -1σ, SF1.1 not negative):"
	{ cmpr c4 ctl /tmp/q318_ext.txt "POOLED"; cmpr c4 ctl /tmp/q318_g18.txt "SF18  "; cmpr c4 ctl /tmp/q318_s11.txt "SF1.1 "; } | show
	echo "[q318] C at 40+0.4: 95% $C_LO … $C_HI"
elif [ $A_NEUTRAL = 1 ]; then
	echo "[q318] A NEUTRAL (95% $A_LO … $A_HI), C 95% $C_LO … $C_HI: no judges; combo4 stays a finalist (node adder) with its partner trigger"
else
	echo "[q318] A FAILS (95% $A_LO … $A_HI): no 40+0.4 leg, no judges; combo4 back to the register with this read"
fi
echo "[q318] knobs: $C4"
echo "[q318] TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
echo "[q318] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q318] $(date) QUEUE 318 DONE"
