#!/bin/bash
# 2026-12-31, queue #369: THE STORED SCORE AS A BETTER NODE EVAL, and A GUARD FOR THE IMPROVING STEP (branch tt-eval). Design, bits, bands and
# what each result closes: dev_notes/active/TT-EVAL-DESIGN-2026-12-30.md. Both are switches in one binary, off by default.
#   e1 / e2 / e4 / e8  TT_EVAL one bit at a time: reverse futility, the stand-pat from the q-cache, the stand-pat from the main table, child futility.
#   e11  bits 1 + 2 + 8 (no extra probe).      e15  all four.
#   s15  RFP_IMPROVING_PCT 150 alone.   g2  today's step with the threat guard.   gb  the bolder step WITH the guard (the pair).
#  1 Plain build from a frozen copy.  2 Gates: defaults = gen 7.15 on three sets; every arm changes the search; no lazy estimate settles nothing.
#  3 Counters.  4 Nodes at depth 10.  5 Pinned time x8.  6 Ladders at equal nodes.
#  7 Leg E: e15 or e11 vs base at 10+0.1, 4,000 g (seeds 369001+); on a gain, its judges.   8 Leg G: gb the same (369101+); on a gain, its judges.
# REGISTERED (before any build): leg E centre +5, band -4 ... +14; leg G centre +4, band -5 ... +12. Nodes: the design's sections 4 and 5.
# RULES: leg E plays e15, unless e15 takes more than 1.02 of e11's time and has the lower WAC sum: then e11. A form with a WAC sum < -10 is out.
#   Leg G plays when the guard refuses at least 3% of the cuts the step alone decides, and gb's WAC sum is >= -10. A gain needs the self-play 95% lower
#   bound > 0, then pooled outside z > -1, SF18 > -1 sigma, SF1.1 not negative, and the owner's yes. Level = parked with its partner (the margins).
# 2027-01-01 06:48: the first start stopped at its own gate: the counter run lacked Debug=true, so nothing was printed to read. Repaired and relaunched.
# Waits for #371 (which waits for #366). HOLDS: gaming.pause or q369.pause before each stage, pinned round, games chunk and judge leg (a guard interrupts running games within
#   ~15 s; finished games are kept). Stop: touch /mnt/e/chess_data/q369.stop. Never edit this file or its binary while it waits or runs. Resume: relaunch.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
WT="/mnt/e/chess_data/wt_tteval/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q369
SRC=$W/src
NEW=$SRC/build_uci/chess_engine_uci_tteval
PROD="$ND/build_uci/chess_engine_uci_g715tt"
SETS=/mnt/e/chess_data/sv2_speed
GW=/mnt/e/chess_data/r369
STOP=/mnt/e/chess_data/q369.stop
PAUSE=/mnt/e/chess_data/q369.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
COMMIT=${COMMIT:-335d35f}    # the branch commit this queue was written for
BASE=g715
BKN="HIST_PRUNE_FORM=0"      # a switch at its shipped value: changes nothing
declare -A ADD=([base]="$BKN" [e1]="TT_EVAL=1" [e2]="TT_EVAL=2" [e4]="TT_EVAL=4" [e8]="TT_EVAL=8" [e11]="TT_EVAL=11" [e15]="TT_EVAL=15"
	[s15]="RFP_IMPROVING_PCT=150" [g2]="RFP_IMPROVING_GUARD=2" [gb]="RFP_IMPROVING_PCT=150,RFP_IMPROVING_GUARD=2")
ALL="e1 e2 e4 e8 e11 e15 s15 g2 gb"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW" "$SRC/build_uci"
say() { echo "[q369] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q369]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 369 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 369 ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[0-8]" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"

say "queued; waiting for #371 to end and the box to be quiet"
until tail -3 /mnt/e/chess_data/q371.log 2>/dev/null | grep -qE "QUEUE 371 (DONE|ABORTED)$"; do stopped "the start"; sleep 60; done
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 20; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
say "start"

# ── 1 build ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -x "$NEW" ]; then
	quiet_wait "the build"
	c=$(git -C "$WT" rev-parse --short HEAD 2>/dev/null || cat "$WT/.commit" 2>/dev/null)
	cp "$WT"/*.cpp "$WT"/*.h "$SRC/" || abort "the sources were not copied"
	FLAGS="-Ofast -march=native -flto -fopenmp -fno-rtti -std=c++20 -mpopcnt -mbmi2 -I. -I/usr/include/eigen3 -fno-stack-protector -fcf-protection=none -fno-stack-clash-protection -U_FORTIFY_SOURCE -fno-pie -no-pie"   # as build_uci.sh
	( cd "$SRC" && nice -n 10 g++ $FLAGS cpp_bitboard.cpp eval_v2.cpp ThreadPool.cpp search_engine.cpp position.cpp book.cpp uci_main.cpp -o build_uci/chess_engine_uci_tteval -pthread -flto=4 ) > "$W/build.log" 2>&1 ||
		{ grep error "$W/build.log" | head -5; abort "the build failed"; }
	say "built from ${c:-an unknown commit} (written for $COMMIT)"
fi

# ── 2 gates, 3 counters, 4 nodes at depth 10 ─────────────────────────────────────────────────────────────────────────────
bn() { grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$W/n_$1_$2" 2>/dev/null | head -1; }
nod() { bn $1 $2 | awk '{print $NF}'; }
sumkv() { grep -hE "^\[$1\]" "$W/$2" | tr ' ' '\n' | awk -F= 'NF == 2 { if (!($1 in s)) o[++n] = $1; s[$1] += $2 } END { for (i = 1; i <= n; i++) printf "%s=%d ", o[i], s[o[i]] }'; }   # the engine prints its counters per position
if [ ! -e "$W/gates_ok" ]; then
	quiet_wait "the gates"; stopped "the gates"
	fpx() {  # arm, set, knobs, binary, output
		local t=""; [ $2 = wac ] || t=" $SETS/$2.txt 10"
		local d=""; [ "$5" = c ] && d='setoption name Debug value true\n'      # the counters are printed only with Debug on
		printf "${d}setoption name Knobs value %s\nbench%s\nquit\n" "$3" "$t" | nice -n 10 "$4" > "$W/$5_$1_$2" 2>&1
	}
	export -f fpx; export W SETS
	{ for x in wac sts300 game100; do
		echo "prod|$x|$BKN|$PROD|n"; echo "base|$x|$BKN|$NEW|n"
		for a in $ALL; do echo "$a|$x|${ADD[$a]}|$NEW|n"; done
	done; for a in e15 g2 gb; do echo "$a|game100|ENABLE_LMR_COUNTERS=1,${ADD[$a]}|$NEW|c"; done; } |
		xargs -d '\n' -P 6 -I{} bash -c 'IFS="|" read -r a x k b o <<< "$1"; fpx "$a" "$x" "$k" "$b" "$o"' _ {}
	[ "$(bn base wac)" = "solved 253/300 nodes 18832674" ] || abort "with the switches off this is not gen 7.15: [$(bn base wac)]"
	for x in wac sts300 game100; do
		[ -n "$(nod prod $x)" ] && [ "$(bn base $x)" = "$(bn prod $x)" ] || abort "the switches off change $x: [$(bn base $x)] against production's [$(bn prod $x)]"
		for a in $ALL; do [ -n "$(nod $a $x)" ] || abort "$a gave no result on $x"; done
	done
	for a in $ALL; do n=0; for x in wac sts300 game100; do [ "$(nod $a $x)" = "$(nod base $x)" ] && n=$((n + 1)); done; [ $n -lt 3 ] || abort "$a changes nothing on any set"; done
	l=$(sumkv tt_eval c_e15_game100 | grep -oE 'lazy_nocut=[0-9]+' | grep -oE '[0-9]+$')
	[ "$l" = 0 ] || abort "a lazy estimate settled nothing at ${l:-?} nodes with TT_EVAL=15"
	touch "$W/gates_ok"
fi
say "gates passed: with the switches off, gen 7.15 on all three sets"
say "the stored score, all four places, game100: $(sumkv tt_eval c_e15_game100)"
HELD=$(sumkv imp_guard c_g2_game100 | sed -E 's/asked=([0-9]+) held=([0-9]+).*/\1 \2/' | awk '{ if ($1 > 0) printf "%.1f", 100 * $2 / $1; else print 0 }')
say "the guard: $(sumkv imp_guard c_g2_game100)→ refuses ${HELD:-0}% of the cuts the step alone decides"
for a in base $ALL; do
	say "depth 10, $a: $(for x in wac sts300 game100; do printf '%s %s (%s%%) · ' $x "$(bn $a $x | awk '{print $2, $NF}')" "$(awk -v n=$(nod $a $x) -v b=$(nod base $x) 'BEGIN { printf "%+.1f", 100 * (n / b - 1) }')"; done)"
done

# ── 5 pinned time on game100 x8, rotating ────────────────────────────────────────────────────────────────────────────────
PIN=$W/pinned.txt
ARMS=(base e11 e15 g2 gb)
bt() { grep -E "^r[0-9]+ $1 bench" "$PIN" | sed -E 's/^(r[0-9]+) .* search ([0-9]+) ms.*/\1 \2/' | sort; }   # the searches alone, without clearing the tables
ratio() { join <(bt $1) <(bt $2) | awk '$3 > 0 {print $2 / $3}' | med; }
if [ ! -e "$W/pinned_ok" ]; then
	: > "$PIN"; say "pinned time on game100 at depth 10, x8 on core 5, rotating"
	for r in $(seq 1 8); do
		quiet_wait "pinned round $r"; stopped "pinned round $r"
		l=$(cut -d' ' -f1 /proc/loadavg)
		say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
		for i in 0 1 2 3 4; do
			a=${ARMS[$(( (i + r) % 5 ))]}
			out=$(printf 'setoption name Knobs value %s\nbench %s 10\nquit\n' "${ADD[$a]}" "$SETS/game100.txt" | taskset -c 5 "$NEW" 2>/dev/null | grep '^bench')
			echo "r$r $a $out" >> "$PIN"
		done
	done
	touch "$W/pinned_ok"
fi
grep -q 'search [0-9]* ms' "$PIN" || abort "the bench line has no search time: $(head -1 "$PIN")"
for p in "e11 base" "e15 base" "e15 e11" "g2 base" "gb base"; do
	set -- $p
	say "$1 / $2 time $(ratio $1 $2) (faster in $(join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}') of $(bt $1 | wc -l))"
done

# ── 6 ladders at equal nodes ─────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -e "$W/ladders_ok" ]; then
	quiet_wait "the ladders"; stopped "the ladders"
	for a in base $ALL; do echo "$a|${ADD[$a]}"; done | xargs -d '\n' -P 4 -I{} bash -c 'IFS="|" read -r a k <<< "$1"
		"'$PY'" diagnostics/uci_ladder.py --binary "'$NEW'" --label q369_$a --knobs "$k" --nodes 25000,100000,249014 > "'$W'/lad_$a.out" 2>&1' _ {}
	touch "$W/ladders_ok"
fi
lad() { grep -hE "^q369_$1 nodes=$2 $3 score" "$W/lad_$1.out" 2>/dev/null | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
wsum() {  # arm: prints its ladder against base, sets WS (WAC sum; -999 when a read is missing)
	local n k x z ss=0 w="" s="" miss=0; WS=0
	for n in 25000 100000 249014; do for k in WAC STS300; do
		x=$(lad base $n $k); z=$(lad $1 $n $k)
		[ -n "$x" ] && [ -n "$z" ] || { miss=1; continue; }
		if [ $k = WAC ]; then w="$w $(printf '%+d' $((z - x)))"; WS=$((WS + z - x)); else s="$s $(printf '%+d' $((z - x)))"; ss=$((ss + z - x)); fi
	done; done
	[ $miss = 1 ] && WS=-999
	say "ladder, $1 − base at 25k / 100k / 249k: WAC$w (sum $WS) · STS$s (sum $ss; resolves only to ±150)$([ $miss = 1 ] && echo ' ☠️ a read is missing')"
}
declare -A WSUM; for a in $ALL; do wsum $a; WSUM[$a]=$WS; done
EF=e15
awk -v t="$(ratio e15 e11)" -v a=${WSUM[e15]} -v b=${WSUM[e11]} 'BEGIN { exit !(t + 0 > 1.02 && a + 0 < b + 0) }' && EF=e11
[ ${WSUM[$EF]} -ge -10 ] || { say "$EF is out (WAC sum ${WSUM[$EF]}, bar −10)"; [ $EF = e15 ] && [ ${WSUM[e11]} -ge -10 ] && EF=e11 || EF=; }
GO_G=0; awk -v h="${HELD:-0}" -v w=${WSUM[gb]} 'BEGIN { exit !(h + 0 >= 3 && w + 0 >= -10) }' && GO_G=1
say "to games: leg E ${EF:-none} · leg G $([ $GO_G = 1 ] && echo gb || echo "none (the guard refuses ${HELD:-0}%, WAC sum ${WSUM[gb]})")"

# ── games ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
T_SP=0
pre() {  # arm name, binary, knobs
	rm -f /tmp/q369_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$2" name=$1 option.OwnBook=false "option.Knobs=$3" st=0.05 restart=on \
		-engine "cmd=$2" name=base option.OwnBook=false "option.Knobs=$BKN" st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q369_pre.engine.log level=info engine=true > /tmp/q369_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q369_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q369_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$3" /tmp/q369_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q369_pre.log && grep -qF "$3" /tmp/q369_pre.engine.log
}
selfplay_leg() {  # leg name, arm name, binary, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 bin=$3 kn=$4 tc=$5 want=$6 sb=$7 n left pairs seed f t seq=0
	say "leg $leg: $arm vs base ($BASE) at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$bin" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$bin" name=base option.OwnBook=false "option.Knobs=$BKN" tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		say "$leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
verdict() {  # leg, arm name, registered text → prints the pooled read; sets Z
	local lo hi v="unresolved"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q369] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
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
	mkdir -p /tmp/q369_g
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$W/sf11_crashes_s$1_$2.log" > /tmp/q369_g/s$1_$2.sh
	chmod +x /tmp/q369_g/s$1_$2.sh; S11CMD=/tmp/q369_g/s$1_$2.sh
}
jlog() { echo "$O/${1}_q369_s$2_$3.log"; }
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
		k="option.Knobs=$BKN"; [ $a = arm ] && { a=$arm; k="option.Knobs=$kn"; }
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
	echo "[q369] judges for $arm (seed side games W L D; ctl = the base, $BASE, on the same binary):"; { sed 's/^/SF18 /' "$W/j_${arm}_g18.txt"; sed 's/^/SF1.1 /' "$W/j_${arm}_s11.txt"; } | show
	{ cmpr $arm ctl "$W/j_${arm}_all.txt" "POOLED"; cmpr $arm ctl "$W/j_${arm}_g18.txt" "SF18  "; cmpr $arm ctl "$W/j_${arm}_s11.txt" "SF1.1 "; } | show
}

# ── 5, 6 the legs ────────────────────────────────────────────────────────────────────────────────────────────────────
leg() {  # leg name, arm, seed base, registered text, judge seed bases
	pre $2 "$NEW" "${ADD[$2]}" || abort "preflight failed ($2)"
	selfplay_leg $1 $2 "$NEW" "${ADD[$2]}" 10+0.1 4000 $3
	verdict $1 $2 "$4"
	if awk -v z="$Z" 'BEGIN { exit !(z != "" && z + 0 > 1.96) }'; then
		say "$1: a gain (z $Z): the judges"; judges $2 "$NEW" "${ADD[$2]}" $5 $6
	else
		say "$1: z $Z, not a gain by the rule: no judges"
	fi
}
[ -n "$EF" ] && leg E $EF 369001 "centre +5, band −4 … +14" 369310 369410
[ $GO_G = 1 ] && leg G gb 369101 "centre +4, band −5 … +12" 369510 369610
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 369 DONE"
