#!/bin/bash
# 2026-12-23, queue #365: THE ROOT REPLACEMENT, steps R2 and R3 (RECONSTRUCTION-LEVERS-PLAN §1). Design, arms, predictions and rules:
# dev_notes/active/ROOT-REPLACEMENT-DESIGN-2026-12-23.md. No build: every arm is a set of switches in #364's binary, on #364's base.
#   p3   today's root, with the null move and reverse futility also at ply 1 (through sv2::negamax).
#   n3   the pre-search and the root razor off, the root table on, p3's cuts at ply 1.   n5  n3, its tail sorted by proven scores.
#   nd   n3, and the moves after a new best root move are searched 2 plies shallower.
#  1 Gates, fixed depth (the port alone must give the base's bench).  2 Nodes at depth 10 on WAC300, STS300, game100.
#  3 Pinned time on game100 x8, five arms rotating.  4 Ladders at equal work.
#  5 Leg P: p3 vs base at 10+0.1 UHO, 4,000 g (seeds 365001+); on a gain, its judges.
#  6 Leg N: the best form without the pre-search vs base, the same (seeds 365101+); on a gain, its judges.
# REGISTERED (before any run): leg P centre +3, band -8 ... +13; leg N centre 0, band -13 ... +13 (nd: -18 ... +15). Nodes, time and
#   ladder bands: the design's §3.
# RULES: p3 plays at WAC sum >= -10 and game100 time <= 1.02 of base. Leg N plays n3, or the faster of n5 / nd when it takes <= 0.97 of
#   n3's time; a form with WAC sum < -10 is out. A gain needs the self-play 95% lower bound > 0, then pooled outside z > -1, SF18 > -1
#   sigma, SF1.1 not negative, and the owner's yes. Leg N inside +-2 sigma = a finalist for a short tune. Nothing installs here.
# HOLDS: gaming.pause or q365.pause before each stage, pinned round, games chunk and judge leg (a guard interrupts running games
#   within ~15 s; finished self-play games are kept). Stop: touch /mnt/e/chess_data/q365.stop. Never edit this file or its binary
#   while it waits or runs. Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q365
NEW=/mnt/e/chess_data/q364/src/build_uci/chess_engine_uci_prune   # built, gated and played by #364
SETS=/mnt/e/chess_data/sv2_speed
GW=/mnt/e/chess_data/r365
STOP=/mnt/e/chess_data/q365.stop
PAUSE=/mnt/e/chess_data/q365.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
NONE="HIST_PRUNE_FORM=0"   # a switch at its shipped value: changes nothing
RED="CAPT_LOSING_LMR=2,CAPT_LMR_HIST_BAR=16384"
PKG="SEE_PRUNE_CAPTURE_SLOPE=700,SEE_PRUNE_CAPTURE_GUARD=1,$RED"
RO="ENABLE_ROOT_PRESEARCH=0,ENABLE_ROOT_RAZOR=0,ENABLE_PRESEARCH_OFF_SORT=1,ENABLE_ROOT_TABLE=1,ROOT_TABLE_REPLY_SCORES=1"
P1="PLY1_V2=1,PLY1_NODE_PRUNE=3"
declare -A ADD=([port]="PLY1_V2=1" [p3]="$P1" [n3]="$P1,$RO,PRESEARCH_OFF_SORT_MODE=2" [n5]="$P1,$RO,PRESEARCH_OFF_SORT_MODE=5"
	[nd]="$P1,$RO,PRESEARCH_OFF_SORT_MODE=2,ENABLE_ROOT_ALPHA_DECAY=1")
# the default bench of each base, as #361 and #364 read them
declare -A FPS=([g714]="250 20978963" [red]="257 18792845" [pkg]="253 18832674")
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
say() { echo "[q365] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q365]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 365 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 365 ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[1234]|[h]ist_check/warm.sh" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"

say "queued; waiting for #364 to end and the box to be quiet"
until grep -qE "QUEUE 364 (DONE|ABORTED)" /mnt/e/chess_data/q364.log && ! tail -1 /mnt/e/chess_data/q364.log | grep -q "relaunch to resume"; do stopped "the start"; sleep 60; done
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
say "start"

# ── 0 the base: #364's ───────────────────────────────────────────────────────────────────────────────────────────────────
BASE=$(cat /mnt/e/chess_data/q364/base 2>/dev/null)
[ -e /mnt/e/chess_data/q364/gates_ok ] && [ -x "$NEW" ] || abort "#364 left no checked binary"
case $BASE in g714) BKN=$NONE ;; red) BKN=$RED ;; pkg) BKN=$PKG ;; *) abort "no base" ;; esac
say "the base: $BASE [$BKN]"
for a in port p3 n3 n5 nd; do ADD[$a]="$BKN,${ADD[$a]}"; done; ADD[base]=$BKN      # from here on: each arm's whole knob string

# ── 1 gates and 2 nodes at depth 10 ─────────────────────────────────────────────────────────────────────────────────────
bn() { grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$W/n_$1_$2" 2>/dev/null | head -1; }
nod() { bn $1 $2 | awk '{print $NF}'; }
if [ ! -e "$W/gates_ok" ]; then
	quiet_wait "the gates"; stopped "the gates"
	fpx() {  # arm, set, knobs
		local t=""; [ $2 = wac ] || t=" $SETS/$2.txt 10"
		printf 'setoption name Knobs value %s\nbench%s\nquit\n' "$3" "$t" | nice -n 10 "$NEW" > "$W/n_$1_$2" 2>/dev/null
	}
	export -f fpx; export W NEW SETS
	for a in base port p3 n3 n5 nd; do for x in wac sts300 game100; do echo "$a|$x|${ADD[$a]}"; done; done |
		xargs -d '\n' -P 6 -I{} bash -c 'IFS="|" read -r a x k <<< "$1"; fpx "$a" "$x" "$k"' _ {}
	v=${FPS[$BASE]}
	[ "$(bn base wac)" = "solved ${v% *}/300 nodes ${v#* }" ] || abort "the base's bench is [$(bn base wac)], not ${v}"
	for x in wac sts300 game100; do
		[ -n "$(nod base $x)" ] && [ "$(bn port $x)" = "$(bn base $x)" ] || abort "the port alone changes $x: [$(bn port $x)] against [$(bn base $x)]"
		for a in p3 n3 n5 nd; do [ -n "$(nod $a $x)" ] || abort "$a gave no result on $x"; [ "$(nod $a $x)" != "$(nod base $x)" ] || abort "$a changes nothing on $x"; done
	done
	[ "$(nod n5 game100)" != "$(nod n3 game100)" ] || say "note: n5 plays as n3 on game100 (the sort key makes no difference there)"
	[ "$(nod nd game100)" != "$(nod n3 game100)" ] || say "note: nd plays as n3 on game100 (the shallower tail is not live)"
	touch "$W/gates_ok"
fi
say "gates passed: the port alone gives the base's bench on all three sets"
for a in base p3 n3 n5 nd; do
	say "depth 10, $a: $(for x in wac sts300 game100; do printf '%s %s (%s%%) · ' $x "$(bn $a $x | awk '{print $2, $NF}')" "$(awk -v n=$(nod $a $x) -v b=$(nod base $x) 'BEGIN { printf "%+.1f", 100 * (n / b - 1) }')"; done)"
done

# ── 3 pinned time on game100 x8, five arms rotating ─────────────────────────────────────────────────────────────────────
PIN=$W/pinned.txt
ARMS=(base p3 n3 n5 nd)
bt() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $1, $9}' | sort; }   # "r3 p3 bench: solved S/100 nodes N time T ms nps X"
nps() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $12}' | med; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
if [ ! -e "$W/pinned_ok" ]; then
	: > "$PIN"; say "pinned time on game100 at depth 10, x8 on core 5, rotating"
	for r in $(seq 1 8); do
		quiet_wait "pinned round $r"; stopped "pinned round $r"
		l=$(cut -d' ' -f1 /proc/loadavg)
		say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
		for i in 0 1 2 3 4; do
			a=${ARMS[$(( (i + r) % 5 ))]}
			out=$(printf 'setoption name Knobs value %s\nbench %s 10\nquit\n' "${ADD[$a]}" "$SETS/game100.txt" | taskset -c 5 "$NEW" 2>/dev/null | grep '^bench')
			echo "r$r $a $out" >> "$PIN"; echo "[q365]   r$r $a $out"
		done
	done
	touch "$W/pinned_ok"
fi
for p in "p3 base" "n3 base" "n5 n3" "nd n3" "nd base"; do
	set -- $p
	say "$1 / $2 time $(ratio $1 $2) (faster in $(join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}') of $(bt $1 | wc -l))"
done
say "median nps: $(for a in "${ARMS[@]}"; do printf '%s %s · ' $a "$(nps $a)"; done)"

# ── 4 ladders at equal work ──────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -e "$W/ladders_ok" ]; then
	quiet_wait "the ladders"; stopped "the ladders"
	ld() { "$PY" diagnostics/uci_ladder.py --binary "$NEW" --label q365_$1 --knobs "${ADD[$1]}" --nodes 25000,100000,249014 > "$W/lad_$1.out" 2>&1; }
	ld base & p1=$!; ld p3 & p2=$!; wait $p1 $p2
	ld n3 & p1=$!; ld n5 & p2=$!; ld nd & p3=$!; wait $p1 $p2 $p3
	touch "$W/ladders_ok"
fi
lad() { grep -hE "^q365_$1 nodes=$2 $3 score" "$W/lad_$1.out" 2>/dev/null | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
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
wsum p3; t=$(ratio p3 base); GO_P=0
awk -v w=$WS -v t="$t" 'BEGIN { exit !(w >= -10 && t != "" && t + 0 <= 1.02) }' && GO_P=1
say "p3: WAC sum $WS, time $t → $([ $GO_P = 1 ] && echo PLAYS || echo 'does not play') (bars −10 / 1.02)"
NF=""; best=9
for a in n3 n5 nd; do
	wsum $a; [ $WS -ge -10 ] || { say "$a: out (WAC sum $WS, bar −10)"; continue; }
	t=1; [ $a = n3 ] || t=$(ratio $a n3)
	awk -v a=$a -v t="$t" -v b=$best -v f="$NF" 'BEGIN { exit !(t != "" && (a == "n3" || f == "" || t + 0 <= 0.97) && t + 0 < b) }' && { NF=$a; best=$t; }
done
say "the form without the pre-search: ${NF:-none passes}"

# ── games: self-play legs ────────────────────────────────────────────────────────────────────────────────────────────────
T_SP=0
pre() {  # arm name, binary, knobs
	rm -f /tmp/q365_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$2" name=$1 option.OwnBook=false "option.Knobs=$3" st=0.05 restart=on \
		-engine "cmd=$2" name=base option.OwnBook=false "option.Knobs=$BKN" st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q365_pre.engine.log level=info engine=true > /tmp/q365_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q365_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q365_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$3" /tmp/q365_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q365_pre.log && grep -qF "$3" /tmp/q365_pre.engine.log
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
	echo "[q365] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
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
	mkdir -p /tmp/q365_g
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$W/sf11_crashes_s$1_$2.log" > /tmp/q365_g/s$1_$2.sh
	chmod +x /tmp/q365_g/s$1_$2.sh; S11CMD=/tmp/q365_g/s$1_$2.sh
}
jlog() { echo "$O/${1}_q365_s$2_$3.log"; }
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
	echo "[q365] judges for $arm (seed side games W L D; ctl = the base, $BASE, on the same binary):"; { sed 's/^/SF18 /' "$W/j_${arm}_g18.txt"; sed 's/^/SF1.1 /' "$W/j_${arm}_s11.txt"; } | show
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
[ $GO_P = 1 ] && leg P p3 365001 "centre +3, band −8 … +13" 365310 365410
[ -n "$NF" ] && leg N $NF 365101 "centre 0, band −13 … +13; nd −18 … +15" 365510 365610
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 365 DONE"
