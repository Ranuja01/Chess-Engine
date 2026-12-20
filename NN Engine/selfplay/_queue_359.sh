#!/bin/bash
# 2026-12-20 (written ~09:20 while #358 ran), queue #359: R1's TIME CHECK, then HISTORY CREDIT AT THE INTERIOR'S END OF NODE (C4).
# Waits for #358 to end and a quiet box. Nothing is built here. Plan: dev_notes/active/RECONSTRUCTION-LEVERS-PLAN-2026-12-19.md
# section 5 (step 2) and section 9.
#  1  Gates: every binary and arm at its known bench (fixed depth, four at a time).
#  2  Pinned bench x8, four arms rotating on core 5:
#       plain = gen 7.13's plain build (s5) · off / on = the ply-1 port (p1) with PLY1_V2 0 / 1 · a3 = s5 with C4's arm 3
#     on / off and on / plain say whether ply 1 through sv2::negamax costs time; its play is already known to be the same.
#  3  a3's equal-work ladder (base = #348's q348_h1 read = gen 7.13's fingerprint).
#  4  ONLY if #358's singular package gained (P: a GAIN): its 40+0.4 leg, 1,000 g (seeds 359201+), and the judges.
#  5  Leg A: a3 vs gen 7.13, 10+0.1 UHO, 4,000 g (seeds 359001+), then the judges if it is not harmful.
#       a3 = SV2_HIST_ALLNODE_GATE=3. The interior gives its end-of-node history credit raw, also to the best move of a node that
#       failed low. Gen 7.13 fixed both on the root side (HIST_H1 bit 1); a3 gives the interior the same two rules. One arm
#       with both, because that is the form the rest of the engine uses. Bits 1 and 2 alone on gen 7.5 (#262): +6.9, +4.9.
#  6  ONLY if #358 passed combo4 with losing checks reduced to games: leg K, c4k1 vs gen 7.13, 10+0.1, 4,000 g (seeds 359501+).
# REGISTERED (12-20 ~09:20, before any run of this queue; a3's bench, 251 / 19,802,888 = -2.8% nodes, was already known):
#   2: on / off 0.98 ... 1.02; on / plain 0.97 ... 1.03; a3 / plain 0.96 ... 1.00.     3: a3 WAC sum -6 ... +6.
#   4: C centre +6, band -10 ... +22.     5: A centre +3, band -8 ... +14.     6: K centre +4, band -10 ... +18.
# RULES:
#   R1: on / plain <= 1.01 → the port may be merged with its switch off. Above that, look for the cause first.
#   A plays unless its WAC sum < -10 or time > 1.03. It is a hygiene fix, so self-play z > -1 sends it to the judges; it ships
#     only on pooled outside z > -1 and the owner's yes. z <= -1: parked again with its trigger.
#   P and K are form choices: they need a 95% lower bound > 0, then the judges and the owner's yes. Nothing here ships or installs.
# HOLDS: gaming.pause or q359.pause before each stage, each pinned round, each games chunk and each judge leg (a guard interrupts
#   running games within ~15 s; finished self-play games are kept, an interrupted judge leg is replayed). Stop: touch
#   /mnt/e/chess_data/q359.stop. Never edit this file or its binaries while it waits or runs. Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
B5="$ND/build_uci/chess_engine_uci_s5"
BNS="/mnt/e/chess_data/wt_node_savers/NN Engine/build_uci/ns"
BP1="/mnt/e/chess_data/wt_ply1/NN Engine/build_uci/p1"
W=/mnt/e/chess_data/q359
GW=/mnt/e/chess_data/r359
L348=/mnt/e/chess_data/q348.log
L358=/mnt/e/chess_data/q358.log
STOP=/mnt/e/chess_data/q359.stop
PAUSE=/mnt/e/chess_data/q359.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G713FP="solved 254/300 nodes 20379868"
A3="SV2_HIST_ALLNODE_GATE=3"
A3FP="solved 251/300 nodes 19802888"
PK0="ENABLE_SINGULAR=1,SINGULAR_ISO=15,SINGULAR_MARGIN=12,SINGULAR_REST=3"
PK0FP="solved 250/300 nodes 20978963"
C4K1="CHECK_EXT_FORM=4,SV2_SINGLE_REPLY_EXT=1,SV2_NULL_THREAT=1,CHECK_LOSING_LMR=1"
C4K1FP="solved 257/300 nodes 21878356"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q359] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q359]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 359 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 359 ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_35[0-8]" >/dev/null; }
over() { grep -qE "QUEUE $1 (DONE|ABORTED)" "$2" 2>/dev/null && ! pgrep -f "[_]queue_$1" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }

say "queued; waiting for #358 to finish and the box to be quiet"
until over 358 "$L358"; do stopped "the start"; sleep 60; done
sleep 30
until ! busy; do stopped "the start (busy)"; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s); RUN=$T0
say "start (launch $RUN)"

# ── 1 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the gates"
one() { printf 'setoption name Knobs value %s\nbench\nquit\n' "$3" | nice -n 10 "$2" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+' | head -1 > "$W/b_$1.txt"; }
export -f one; export W
printf '%s\n' "s5|$B5|" "a3|$B5|$A3" "off|$BP1|PLY1_V2=0" "on|$BP1|PLY1_V2=1" "ns|$BNS|" "pk0|$BNS|$PK0" "c4k1|$BNS|$C4K1" |
	xargs -d '\n' -P 4 -I{} bash -c 'IFS="|" read -r l b k <<< "$1"; one "$l" "$b" "$k"' _ {}
gate() { local x; x=$(cat "$W/b_$1.txt" 2>/dev/null); say "$1 [$x] (want $2)"; [ "$x" = "$2" ] || abort "the $1 bench is not the known one"; }
for a in s5 off on ns; do gate $a "$G713FP"; done
gate a3 "$A3FP"; gate pk0 "$PK0FP"; gate c4k1 "$C4K1FP"

# ── 2 pinned bench, four arms rotating ───────────────────────────────────────────────────────────────────────────────────
stopped "the pinned bench"
PIN=$W/pinned_$RUN.txt; : > "$PIN"
declare -A BIN=([plain]="$B5" [off]="$BP1" [on]="$BP1" [a3]="$B5")
declare -A KN=([plain]="" [off]="PLY1_V2=0" [on]="PLY1_V2=1" [a3]="$A3")
ARMS=(plain off on a3)
bt() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $1, $9}' | sort; }   # "r3 on bench: solved S/300 nodes N time T ms ..."
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
say "pinned bench x8 on core 5, rotating (this launch's rounds only: $PIN)"
for r in $(seq 1 8); do
	quiet_wait "pinned round $r"; stopped "pinned round $r"
	l=$(cut -d' ' -f1 /proc/loadavg)
	say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
	for i in 0 1 2 3; do
		a=${ARMS[$(( (i + r) % 4 ))]}
		out=$(printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[$a]}" | taskset -c 5 "${BIN[$a]}" 2>/dev/null | grep '^bench')
		echo "r$r $a $out" >> "$PIN"; echo "[q359]   r$r $a $out"
	done
done
for p in "on off" "on plain" "off plain" "a3 plain"; do
	set -- $p
	say "$1 / $2 time $(ratio $1 $2) (faster in $(join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}') of $(bt $1 | wc -l))"
done
TR=$(ratio a3 plain)
say "rules: R1, on / plain $(ratio on plain) → $(awk -v t="$(ratio on plain)" 'BEGIN { print (t != "" && t + 0 <= 1.01) ? "may be merged, switch off" : "find the cause first" }')"

# ── 3 a3's ladder ────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the a3 ladder"; stopped "the a3 ladder"
"$PY" diagnostics/uci_ladder.py --binary "$B5" --label q359_a3 --knobs "$A3" --nodes 25000,100000,249014 > "$W/lad_a3.out" 2>&1
grep -E 'FAILED|Error' "$W/lad_a3.out" | show
lad() { grep -hE "$1 nodes=$2 $3 score" "$W"/lad_*.out "$L348" | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
w=""; s=""; ws=0; ss=0; miss=0
for n in 25000 100000 249014; do
	for k in WAC STS300; do
		x=$(lad q359_a3 $n $k); y=$(lad q348_h1 $n $k)
		[ -n "$x" ] && [ -n "$y" ] || { miss=1; continue; }
		if [ $k = WAC ]; then w="$w $(printf '%+d' $((x - y)))"; ws=$((ws + x - y)); else s="$s $(printf '%+d' $((x - y)))"; ss=$((ss + x - y)); fi
	done
done
[ $miss = 1 ] && ws=-999
say "ladder, a3 − base at 25k / 100k / 249k: WAC$w (sum $(printf '%+d' $ws)) · STS$s (sum $(printf '%+d' $ss)) (STS300 resolves arm-vs-arm only to ±150)$([ $miss = 1 ] && echo ' ☠️ a ladder read is missing')"
GO_A=0; awk -v w=$ws -v t="$TR" 'BEGIN { exit !(w >= -10 && t != "" && t + 0 <= 1.03) }' && GO_A=1
GO_P=0; grep -qE '^\[q358\] [0-9-]+ [0-9:]+ P: a GAIN' "$L358" && GO_P=1
GO_K=0; grep -qE '^\[q358\] .*games in a later queue: YES' "$L358" && GO_K=1
say "rules: a3 → $([ $GO_A = 1 ] && echo YES || echo NO) (WAC $ws, time $TR; bars −10 / 1.03) · #358's package gained: $([ $GO_P = 1 ] && echo YES || echo NO) · c4k1 to games: $([ $GO_K = 1 ] && echo YES || echo NO)"

# ── games: self-play legs ────────────────────────────────────────────────────────────────────────────────────────────────
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
T_SP=0
pre() {  # arm name, binary, knobs
	rm -f /tmp/q359_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$2" name=$1 option.OwnBook=false "option.Knobs=$3" st=0.05 restart=on \
		-engine "cmd=$2" name=g713 option.OwnBook=false st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q359_pre.engine.log level=info engine=true > /tmp/q359_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q359_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q359_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$3" /tmp/q359_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q359_pre.log && grep -qF "$3" /tmp/q359_pre.engine.log
}
selfplay_leg() {  # leg name, arm name, binary, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 bin=$3 kn=$4 tc=$5 want=$6 sb=$7 n left pairs seed f t seq=0
	say "leg $leg: $arm vs g713 at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$bin" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$bin" name=g713 option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		say "$leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
verdict() {  # leg, arm name, registered text → prints the pooled read; sets Z
	local lo hi v="unresolved"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q359] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
	lo=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/$1.txt" | head -1 | sed 's/(95% //')
	hi=$(grep -oE '… [+-]?[0-9.]+\)' "$W/$1.txt" | head -1 | sed 's/… //; s/)//')
	Z=$(awk -v l="$lo" -v h="$hi" 'BEGIN { if (l == "" || h == "" || h + 0 <= l + 0) print ""; else printf "%.2f", ((l + h) / 2) / ((h - l) / 3.92) }')
	awk -v l="$lo" 'BEGIN { exit !(l != "" && l + 0 > 0) }' && v="a GAIN (lower bound > 0)"
	awk -v h="$hi" 'BEGIN { exit !(h != "" && h + 0 < 0) }' && v="HARMFUL (upper bound < 0)"
	say "$1: $v (95% $lo … $hi, z $Z)"
}

# ── games: the judges, node-limited (ours 250,000; SF18 1,100; SF1.1 320,000), 250 g per seed and side ───────────────────
leg_watch() {
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
		say "watchdog: $(basename "$1") unchanged for 15 min ⇒ interrupted (an engine hang)"
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && pkill -9 -P "$p"
	done ) & WATCH=$!
}
s11cmd() {  # seed, side
	S11CMD=$SF1
	[ -e "$GOK" ] || return 0
	mkdir -p /tmp/q359_g
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$W/sf11_crashes_s$1_$2.log" > /tmp/q359_g/s$1_$2.sh
	chmod +x /tmp/q359_g/s$1_$2.sh; S11CMD=/tmp/q359_g/s$1_$2.sh
}
jlog() { echo "$O/${1}_q359_s$2_$3.log"; }
jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2 $3)" 2>/dev/null; }
row() { grep -E '^Games:' "$3" 2>/dev/null | tail -1 | awk -v s=$1 -v a=$2 '{ gsub(/,/, ""); for (i = 1; i <= NF; i++) { if ($i == "Games:") n = $(i+1); if ($i == "Wins:") w = $(i+1); if ($i == "Losses:") l = $(i+1); if ($i == "Draws:") d = $(i+1) } if (n == 250) print s, a, n, w, l, d }'; }
cmpr() {  # arm, control, rows file, label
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
judges() {  # arm name, binary, knobs, SF18 seed base, SF1.1 seed base
	local arm=$1 bin=$2 kn=$3 b18=$4 b11=$5 L j seed a k opp f t
	say "the judges for $arm"
	for L in g18:1:ctl g18:1:arm s11:1:arm s11:1:ctl g18:2:arm g18:2:ctl s11:2:ctl s11:2:arm g18:3:ctl g18:3:arm s11:3:arm s11:3:ctl; do
		IFS=: read -r j seed a <<< "$L"
		[ $j = g18 ] && seed=$((b18 + seed)) || seed=$((b11 + seed))
		k=""; [ $a = arm ] && { a=$arm; k="option.Knobs=$kn"; }
		while ! jdone $j $seed $a; do
			quiet_wait "judge $j $seed $a"; stopped "judge $j $seed $a"
			case $j in
				g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
				s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
			esac
			f=$(jlog $j $seed $a); : > "$f"; guard; leg_watch "$f"; t=$(date +%s)
			nice -n 5 "$FC" -engine "cmd=$bin" name=ours option.OwnBook=false ${k:+"$k"} nodes=250000 "${opp[@]}" \
				-each tc=inf $COMMON -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
			kill $WATCH $GUARD 2>/dev/null
			say "$j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s"
			timed_ok && break   # an incomplete leg without a hold is an engine fault: it is not replayed, and its seed is left out
		done
	done
	for j in g18 s11; do
		for s in 1 2 3; do for a in ctl $arm; do
			seed=$([ $j = g18 ] && echo $((b18 + s)) || echo $((b11 + s))); row $seed $a "$(jlog $j $seed $a)"
		done; done > "$W/j_${arm}_$j.txt"
	done
	cat "$W/j_${arm}_g18.txt" "$W/j_${arm}_s11.txt" > "$W/j_${arm}_all.txt"
	echo "[q359] judges for $arm (seed side games W L D; ctl = gen 7.13 on the same binary):"; { sed 's/^/SF18 /' "$W/j_${arm}_g18.txt"; sed 's/^/SF1.1 /' "$W/j_${arm}_s11.txt"; } | show
	{ cmpr $arm ctl "$W/j_${arm}_all.txt" "POOLED"; cmpr $arm ctl "$W/j_${arm}_g18.txt" "SF18  "; cmpr $arm ctl "$W/j_${arm}_s11.txt" "SF1.1 "; } | show
}

# ── 4 the singular package's next tests ──────────────────────────────────────────────────────────────────────────────────
if [ $GO_P = 1 ]; then
	pre pk0 "$BNS" "$PK0" || abort "preflight failed (pk0)"
	selfplay_leg C pk0 "$BNS" "$PK0" 40+0.4 1000 359201
	verdict C pk0 "centre +6, band −10 … +22"
	judges pk0 "$BNS" "$PK0" 359310 359410
fi

# ── 5 history credit in the interior ─────────────────────────────────────────────────────────────────────────────────────
if [ $GO_A = 1 ]; then
	pre a3 "$B5" "$A3" || abort "preflight failed (a3)"
	selfplay_leg A a3 "$B5" "$A3" 10+0.1 4000 359001
	verdict A a3 "centre +3, band −8 … +14"
	if awk -v z="$Z" 'BEGIN { exit !(z != "" && z + 0 > -1) }'; then
		say "A: not harmful (z $Z > −1): the judges"
		judges a3 "$B5" "$A3" 359610 359710
	else
		say "A: z $Z ≤ −1 or unread: no judges, parked again"
	fi
fi

# ── 6 combo4 with losing checks reduced ──────────────────────────────────────────────────────────────────────────────────
if [ $GO_K = 1 ]; then
	pre c4k1 "$BNS" "$C4K1" || abort "preflight failed (c4k1)"
	selfplay_leg K c4k1 "$BNS" "$C4K1" 10+0.1 4000 359501
	verdict K c4k1 "centre +4, band −10 … +18"
fi
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 359 DONE"
