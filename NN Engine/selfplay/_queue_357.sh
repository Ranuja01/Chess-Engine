#!/bin/bash
# 2026-12-19 (written ~10:30 while #356 ran; owner: "ok, redo both positions with varied starts after 356"), queue #357:
# THE OWNER'S TWO POSITIONS AGAIN, FROM VARIED STARTS, then THE HP + CAP BUNDLE. Waits for #356 to end and a quiet box.
#  A  #356's 80 case games held 8 (Meran) and 2 (Alien) different games: one start position and fixed nodes on both sides
#     replay themselves. Here: 50 starts per position, 5 plies past it, every move within 0.30 of SF18's best (d16) and the
#     start's score within 0.60 of the first position's (_position_study.py --starts); 100 games each, every start once with
#     each colour, production gen 7.13 at 250k nodes vs SF1.1 at 320k through sf11_guard.py. The games are counted for repeats.
#     Also AlphaUX's score at each start against SF18's: their scales differ, so the RATIO is compared between the positions.
#     Also the Meran line #356's White games all followed, 1...Be7 2.a3 Ba6 3.e4 b4 4.axb4 Bxf1 5.Qxf1 (the exchange for a pawn):
#     SF18 d24 on 3.e4 and on 4.axb4.
#  B  bun = hp + cap on gen 7.13 (#355's arms: history pruning; the quiet malus and the victim-keyed capture history; they use
#     separate tables). Parts, 2,000 g each: hp +6.4 (−5.1 … +18.0), cap +8.9 (−2.4 … +20.1). lmp1 (−1.4) stays out.
#     Binary: #356's chess_engine_uci_s5, whose default is gen 7.13 (checked); nothing is built here.
#     Bench, pinned time x7 against base, the equal-work ladder, then 4,000 g at 10+0.1 UHO, seeds 357001+. 4,000 because the
#     expected size (about +9) is under what 2,000 resolves (±11.5); 4,000 gives about ±8. Read once, at the end.
# REGISTERED (12-19 ~10:30, before any run):
#   A: at most 5 repeated games in 100. Meran: White (either engine) scores 55 … 75%, AlphaUX overall 35 … 60%. Alien: Black
#      (either engine) scores 70 … 95%, AlphaUX overall 35 … 60%. Score ratio AlphaUX / SF18 0.45 … 0.75 at both positions; a
#      Meran ratio like the Alien's means scale, not optimism; one clearly lower means AlphaUX is too optimistic there.
#      SF18 puts 4.axb4 within 0.30 of its best move (so the line is forced by then) and 3.e4 at least 0.30 below its best.
#   B: nodes −1 … −4% vs base; time / base 0.98 … 1.02; WAC sum −6 … +6. Games: centre +9, band −4 … +22.
# RULES: bun → games unless solved < 246, WAC sum < −10 or time / base > 1.03. A gain (95% lower bound > 0) goes to 40+0.4 and
#   the judges in a later queue, then to the owner. Nothing here ships.
# HOLDS: gaming.pause or q357.pause before each stage, each pinned round and each games chunk (a guard interrupts running
#   games within ~15 s; finished bundle games are kept, an interrupted case set is replayed). Stop: touch
#   /mnt/e/chess_data/q357.stop. Never edit this file or its binaries while it waits or runs. Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
PROD="$ND/build_uci/chess_engine_uci"
B="$ND/build_uci/chess_engine_uci_s5"
W=/mnt/e/chess_data/q357
GW=/mnt/e/chess_data/r357
LOG=/mnt/e/chess_data/q357.log
L348=/mnt/e/chess_data/q348.log
L356=/mnt/e/chess_data/q356.log
STOP=/mnt/e/chess_data/q357.stop
PAUSE=/mnt/e/chess_data/q357.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G713FP="solved 254/300 nodes 20379868"
N11=320000
MERAN="r1bqkb1r/p2n1ppp/2p1pn2/1p6/3P4/1BN1PN2/PP3PPP/R1BQ1RK1 b kq - 1 1"
ALIEN="rnbqkb1r/pp2pNp1/2p2n1p/8/3P4/8/PPP2PPP/R1BQKBNR b KQkq - 0 6"
HP="ENABLE_HIST_PRUNE=1,HIST_PRUNE_FORM=1,HIST_PRUNE_COEF=3000"
CAP="CAPHIST_QUIET_MALUS=1,CAPTURE_HIST_VICTIM=1"
BUN="$HP,$CAP"
WANT=4000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q357] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q357]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 357 DONE (relaunch to resume)"; exit 0; }; }
fpb() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1; }
pct() { awk -v a="$(echo "$1" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" -v b="$(echo "$2" | grep -oE 'nodes [0-9]+' | cut -d' ' -f2)" 'BEGIN { if (a > 0) printf "%+.2f%%", 100 * (b / a - 1); else print "n/a" }'; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_35[0-6]" >/dev/null; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }

say "queued; waiting for #356 to finish and the box to be quiet"
until over 356 "$L356"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s); RUN=$T0
say "start (launch $RUN)"

# ── 0 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the gates"
d=$(fpb "$B" ""); p=$(fpb "$PROD" ""); b=$(fpb "$B" "$BUN"); h=$(fpb "$B" "$HP"); c=$(fpb "$B" "$CAP")
say "s5 default [$d] · production [$p] (want $G713FP)"
say "bun [$BUN]: [$b] ($(pct "$d" "$b") vs base) · hp [$h] · cap [$c]"
[ "$d" = "$G713FP" ] && [ "$p" = "$G713FP" ] || { say "☠️ a gate failed — QUEUE 357 ABORTED"; exit 1; }
[ -n "$b" ] && [ "$b" != "$d" ] && [ "$b" != "$h" ] && [ "$b" != "$c" ] || { say "☠️ the bundle is not both parts together — QUEUE 357 ABORTED"; exit 1; }

# ── A the owner's two positions from varied starts (production) ──────────────────────────────────────────────────────────
s11cmd() {  # tag → S11CMD (SF1.1 through the crash guard when approved)
	S11CMD=$SF1
	[ -e "$GOK" ] || return 0
	mkdir -p /tmp/q357_g
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$W/sf11_crashes_$1.log" > /tmp/q357_g/$1.sh
	chmod +x /tmp/q357_g/$1.sh; S11CMD=/tmp/q357_g/$1.sh
}
stopped "the case study"; quiet_wait "the case study"
[ -s "$W/study_e4.txt" ] || "$PY" diagnostics/_position_study.py "Meran, White before 3.e4" "$MERAN" --after "Be7 a3 Ba6" --try e4 --binary "$PROD" > "$W/study_e4.txt" 2>&1
[ -s "$W/study_axb4.txt" ] || "$PY" diagnostics/_position_study.py "Meran, White before 4.axb4" "$MERAN" --after "Be7 a3 Ba6 e4 b4" --try axb4 --binary "$PROD" > "$W/study_axb4.txt" 2>&1
show < "$W/study_e4.txt"; show < "$W/study_axb4.txt"
declare -A ROOT=([meran]="$MERAN" [alien]="$ALIEN")
for pos in meran alien; do
	quiet_wait "the $pos starts"; stopped "the $pos starts"
	if ! grep -q "mean White score" "$W/starts_$pos.txt" 2>/dev/null; then
		"$PY" diagnostics/_position_study.py "$pos" "${ROOT[$pos]}" --starts 50 --out "$W/$pos.epd" --seed 357 --binary "$PROD" > "$W/starts_$pos.txt" 2>&1
	fi
	show < "$W/starts_$pos.txt"
	ns=$(grep -c . "$W/$pos.epd" 2>/dev/null); ns=${ns:-0}
	[ "$ns" -ge 10 ] || { say "☠️ only $ns $pos starts: its games are skipped"; continue; }
	f=$GW/case_$pos
	while [ "$(finished $f.pgn)" -lt $((2 * ns)) ]; do
		quiet_wait "the $pos games"; stopped "the $pos games"
		s11cmd $pos; guard
		nice -n 5 "$FC" -engine "cmd=$PROD" name=alphaux option.OwnBook=false nodes=250000 \
			-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11 \
			-each tc=inf -openings file=$W/$pos.epd format=epd order=sequential -repeat -concurrency 3 -recover \
			-rounds $ns -games 2 -srand 357000 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null
		timed_ok && break
	done
	say "case games $pos vs SF1.1: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log)"
	tr -d '\r' < $f.pgn | awk -v p=$pos '
		function flush_game(   s, n, a, i, c) {
			if (!open) return
			s = m; gsub(/\{[^}]*\}/, "", s); gsub(/[0-9]+\.+/, "", s); gsub(/(1-0|0-1|1\/2-1\/2|\*)/, "", s)
			n = split(s, a, " "); c = fen " " white; for (i = 1; i <= n; i++) c = c " " a[i]
			if (!(c in seen)) { seen[c] = 1; different++ }
			games++; res[white " " result]++; m = ""; open = 0
		}
		/^\[/ { flush_game() }
		/^\[White / { white = ($0 ~ /alphaux/) ? "W" : "B" }
		/^\[Result / { split($0, q, "\""); result = q[2] }
		/^\[FEN / { fen = $0 }
		/^[^\[]/ { m = m " " $0; open = 1 }
		END {
			flush_game()
			printf "case %s: %d games, %d different · AlphaUX as White +%d -%d =%d · as Black +%d -%d =%d\n", p, games, different, res["W 1-0"], res["W 0-1"], res["W 1/2-1/2"], res["B 0-1"], res["B 1-0"], res["B 1/2-1/2"]
		}' | show
done

# ── B the bundle: equal-work screen ──────────────────────────────────────────────────────────────────────────────────────
stopped "the bundle's screen"
PIN=$W/pinned_$RUN.txt; : > "$PIN"
declare -A KN=([base]="" [bun]="$BUN")
bench_one() {  # round, arm
	local out
	out=$(printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[$2]}" | taskset -c 5 "$B" 2>/dev/null | grep '^bench')
	echo "r$1 $2 $out" >> "$PIN"; echo "[q357]   r$1 $2 $out"
}
bt() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $1, $9}' | sort; }   # "r3 bun bench: solved S/300 nodes N time T ms ..."
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
say "pinned bench x7 on core 5, base and bun in turn (this launch's rounds only: $PIN)"
for r in $(seq 1 7); do
	quiet_wait "pinned round $r"
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	if [ $((r % 2)) = 1 ]; then bench_one $r base; bench_one $r bun; else bench_one $r bun; bench_one $r base; fi
done
TR=$(join <(bt bun) <(bt base) | awk '{print $2 / $3}' | med)
say "bun / base $TR (faster in $(join <(bt bun) <(bt base) | awk '$2 < $3 {n++} END {print n + 0}') of $(bt bun | wc -l))"
quiet_wait "the ladder"
"$PY" diagnostics/uci_ladder.py --binary "$B" --label q357_bun --knobs "$BUN" --nodes 25000,100000,249014 > "$W/lad_bun.out" 2>&1
grep -E 'score:|FAILED|Error' "$W/lad_bun.out" | show
lad() { grep -hE "$1 nodes=$2 $3 score" "$W/lad_bun.out" "$L348" | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
w=""; s=""; ws=0; ss=0; miss=0
for n in 25000 100000 249014; do
	for k in WAC STS300; do
		x=$(lad q357_bun $n $k); y=$(lad q348_h1 $n $k)
		[ -n "$x" ] && [ -n "$y" ] || { miss=1; continue; }
		if [ $k = WAC ]; then w="$w $(printf '%+d' $((x - y)))"; ws=$((ws + x - y)); else s="$s $(printf '%+d' $((x - y)))"; ss=$((ss + x - y)); fi
	done
done
[ $miss = 1 ] && ws=-999
say "ladder, bun − base at 25k / 100k / 249k: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss)) (STS300 resolves arm-vs-arm only to ±150)$([ $miss = 1 ] && echo ' ☠️ a ladder read is missing')"
SV=$(echo "$b" | grep -oE 'solved [0-9]+' | grep -oE '[0-9]+')
GO=0; awk -v w=$ws -v s="$SV" -v t="$TR" 'BEGIN { exit !(w >= -10 && s + 0 >= 246 && t != "" && t + 0 <= 1.03) }' && GO=1
say "rules: bun → $([ $GO = 1 ] && echo YES || echo NO) (WAC $ws, solved $SV, time $TR; bars −10 / 246 / 1.03)"

# ── B the bundle: games against gen 7.13 ─────────────────────────────────────────────────────────────────────────────────
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
pre() {  # arm name, knobs
	rm -f /tmp/q357_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$B" name=$1 option.OwnBook=false "option.Knobs=$2" st=0.05 restart=on \
		-engine "cmd=$B" name=g713 option.OwnBook=false st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q357_pre.engine.log level=info engine=true > /tmp/q357_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q357_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q357_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$2" /tmp/q357_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q357_pre.log && grep -qF "$2" /tmp/q357_pre.engine.log
}
selfplay_leg() {  # leg name, arm name, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 kn=$3 tc=$4 want=$5 sb=$6 n left pairs seed f t seq=0
	say "leg $leg: $arm vs g713 at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$B" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$B" name=g713 option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		say "$leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
if [ $GO = 1 ]; then
	pre bun "$BUN" || { say "☠️ preflight failed (bun) — QUEUE 357 ABORTED"; exit 1; }
	selfplay_leg H bun "$BUN" 10+0.1 $WANT 357001
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/H_s*.pgn --p1 bun 2>&1 | sed -n '/vs the field/,$p' > "$W/H.txt"
	echo "[q357] leg H pooled ($(leg_count H) finished; registered centre +9, band −4 … +22):"; show < "$W/H.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/H.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/H.txt" | head -1 | sed 's/… //; s/)//')
	v="unresolved"
	awk -v l="$LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && v="a GAIN (lower bound > 0): 40+0.4 and the judges next, then the owner's yes"
	awk -v h="$HI" 'BEGIN { exit !(h != "" && h + 0 < 0) }' && v="HARMFUL (upper bound < 0)"
	say "H: $v (95% $LO … $HI)"
fi
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 357 DONE"
