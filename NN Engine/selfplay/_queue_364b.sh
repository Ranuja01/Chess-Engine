#!/bin/bash
# 2026-12-24, queue #364b: THE NARROWER FORM OF THE LOSING-CAPTURE RULES THAT WON #363b's SCREEN, in games against gen 7.15 (branch
# capt-narrow). Evidence and the rule that picked it: dev_notes/active/CAPTURE-REDUCTION-DESIGN-2026-12-19.md section 10.
#   q   gen 7.15, but a losing capture by a queen is never skipped with more than 3 plies left (SEE_PRUNE_CAPTURE_GUARD=9); it is still reduced.
# The arm and the base are one binary, told apart by knobs. The sources are #363b's frozen copy.
#  1  Profile build (training: the arm against the default, 8 games).  2 Gates, fixed depth.
#  3  Pinned bench x8 on core 5, three arms rotating: prod (gen 7.15), off (the new binary, switches off), q.
#  4  Ladders at equal work: off, q.
#  5  Leg A: q vs gen 7.15 at 10+0.1 UHO, 4,000 g (seeds 364201+); its judges when z > -1 (a gain, or a repair that costs nothing).
# REGISTERED (before any run of this queue; the screen's reads are known):
#   3: off / prod time 0.98 ... 1.02; q / off 0.99 ... 1.03.    4: WAC sum against off: -6 ... +8.
#   5: centre +2, band -8 ... +12.
# RULES: the arm plays unless its WAC sum < -10 or its time > 1.03 of off. It replaces gen 7.15's form as a gain when the self-play 95%
#   lower bound > 0, pooled outside z > -1, SF18 > -1 sigma and SF1.1 not negative; as a repair (fewer missed sacrifices) on self-play
#   z > -1 and pooled outside z > -1. Either way with the owner's yes. Nothing installs here.
# ORDER: it waits for #364 to end; #365's busy check (_queue_36[1234]) waits for it.
# HOLDS: gaming.pause or q364b.pause before each stage, pinned round, games chunk and judge leg (a guard interrupts running games
#   within ~15 s; finished self-play games are kept). Stop: touch /mnt/e/chess_data/q364b.stop. Never edit this file or its binaries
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
PROD="$ND/build_uci/chess_engine_uci_g715"
W=/mnt/e/chess_data/q364b
FROM=/mnt/e/chess_data/q363b/src
SRC=$W/src
NEW=$SRC/build_uci/chess_engine_uci_q
PGOD=/mnt/e/chess_data/pgo_364b
GW=/mnt/e/chess_data/r364b
STOP=/mnt/e/chess_data/q364b.stop
PAUSE=/mnt/e/chess_data/q364b.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
G715FP="solved 253/300 nodes 18832674"
G714FP="solved 250/300 nodes 20978963"
ARMFP="solved 253/300 nodes 18884195"
ARM=q
KNOBS="SEE_PRUNE_CAPTURE_GUARD=9"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$SRC/build_uci" "$GW"
say() { echo "[q364b] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q364b]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 364B DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 364B ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[1234]\.sh|[_]queue_363b\.sh|[h]ist_check/warm.sh" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"

say "queued; waiting for #364 to end and the box to be quiet"
until tail -2 /mnt/e/chess_data/q364.log | grep -qE "QUEUE 364 (DONE|ABORTED)" && ! tail -1 /mnt/e/chess_data/q364.log | grep -q "relaunch to resume"; do stopped "the start"; sleep 60; done
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 60; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
say "start"

# ── 1 build ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
FLAGS="-Ofast -march=native -flto -fopenmp -fno-rtti -std=c++20 -mpopcnt -mbmi2 -I. -I/usr/include/eigen3 -fno-stack-protector -fcf-protection=none -fno-stack-clash-protection -U_FORTIFY_SOURCE -fno-pie -no-pie"   # as build_uci.sh
bld() {  # pass name, extra flags (the output path stays relative: GCC nests the profile files under an absolute one)
	( cd "$SRC" && nice -n 19 g++ $FLAGS $2 cpp_bitboard.cpp eval_v2.cpp ThreadPool.cpp search_engine.cpp position.cpp book.cpp uci_main.cpp -o build_uci/chess_engine_uci_q -pthread -flto=1 ) > "$W/b_$1.log" 2>&1
}
if [ ! -e "$W/gates_ok" ]; then
quiet_wait "the build"; stopped "the build"
cp "$FROM"/*.cpp "$FROM"/*.h "$SRC/" || abort "the sources were not copied"
rm -rf "$PGOD"; mkdir -p "$PGOD"
bld gen "-fprofile-generate=$PGOD" || { grep error "$W/b_gen.log" | head -5 | show; abort "the training build failed"; }
"$FC" -engine cmd="$NEW" name=$ARM option.OwnBook=false "option.Knobs=$KNOBS" st=0.25 -engine cmd="$NEW" name=off option.OwnBook=false st=0.25 \
	-openings file=$O/openings_uho.epd format=epd order=random -srand 7140 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
np=$(ls "$PGOD" | grep -c gcda)
say "training: $(grep -E '^Games:' "$W/train.log" | tail -1) · warnings $(grep -c 'have option' "$W/train.log") · profile files $np (want 7)"
[ "$np" -ge 7 ] || abort "the training run wrote $np profile files"
bld use "-fprofile-use=$PGOD -fprofile-partial-training -Wmissing-profile" || { grep error "$W/b_use.log" | head -5 | show; abort "the profile build failed"; }
[ "$(grep -c 'Wmissing-profile' "$W/b_use.log")" = 0 ] || abort "the profile was not read"
say "built $NEW"

# ── 2 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the gates"; stopped "the gates"
fpx() {  # label, knobs
	printf 'setoption name Knobs value %s\nbench\nquit\n' "$2" | nice -n 10 "$NEW" > "$W/g_$1.full" 2>&1
	grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$W/g_$1.full" | head -1 > "$W/g_$1"
}
export -f fpx; export W NEW
printf '%s\n' "off|" "g714|CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0" "arm|$KNOBS" | xargs -d '\n' -P 3 -I{} bash -c 'IFS="|" read -r l k <<< "$1"; fpx "$l" "$k"' _ {}
g() { cat "$W/g_$1" 2>/dev/null; }
say "off [$(g off)] · gen 7.14 by knobs [$(g g714)] · $ARM [$(g arm)]"
[ "$(g off)" = "$G715FP" ] || abort "with the switches off this is not gen 7.15"
[ "$(g g714)" = "$G714FP" ] || abort "both rules off is not gen 7.14"
[ "$(g arm)" = "$ARMFP" ] || abort "$ARM differs from the one that was screened"
touch "$W/gates_ok"
fi

# ── 3 pinned bench x8, three arms rotating ────────────────────────────────────────────────────────────────────────────────
PIN=$W/pinned.txt
declare -A BIN=([prod]="$PROD" [off]="$NEW" [$ARM]="$NEW")
declare -A KN=([prod]="" [off]="" [$ARM]="$KNOBS")
ARMS=(prod off $ARM)
bt() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $1, $9}' | sort; }   # "r3 pkg bench: solved S/300 nodes N time T ms nps X"
bn() { grep -E "^r[0-9]+ $1 bench" "$PIN" | awk '{print $12}' | med; }
ratio() { join <(bt $1) <(bt $2) | awk '{print $2 / $3}' | med; }
if [ ! -e "$W/pinned_ok" ]; then
	: > "$PIN"; say "pinned bench x8 on core 5, rotating"
	for r in $(seq 1 8); do
		quiet_wait "pinned round $r"; stopped "pinned round $r"
		l=$(cut -d' ' -f1 /proc/loadavg)
		say "round $r load $l$(awk -v l=$l 'BEGIN { if (l > 1.5) print "  ☠️ disturbed" }')"
		for i in 0 1 2; do
			a=${ARMS[$(( (i + r) % 3 ))]}
			out=$(printf 'setoption name Knobs value %s\nbench\nquit\n' "${KN[$a]}" | taskset -c 5 "${BIN[$a]}" 2>/dev/null | grep '^bench')
			echo "r$r $a $out" >> "$PIN"; echo "[q364b]   r$r $a $out"
		done
	done
	touch "$W/pinned_ok"
fi
for p in "off prod" "$ARM off"; do
	set -- $p
	say "$1 / $2 time $(ratio $1 $2) (faster in $(join <(bt $1) <(bt $2) | awk '$2 < $3 {n++} END {print n + 0}') of $(bt $1 | wc -l))"
done
say "median nps: prod $(bn prod) · off $(bn off) · $ARM $(bn $ARM)"

# ── 4 ladders at equal work ──────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -e "$W/ladders_ok" ]; then
	quiet_wait "the ladders"; stopped "the ladders"
	"$PY" diagnostics/uci_ladder.py --binary "$NEW" --label q364b_off --nodes 25000,100000,249014 > "$W/lad_off.out" 2>&1 & p1=$!
	"$PY" diagnostics/uci_ladder.py --binary "$NEW" --label q364b_$ARM --knobs "$KNOBS" --nodes 25000,100000,249014 > "$W/lad_$ARM.out" 2>&1 & p2=$!
	wait $p1 $p2; touch "$W/ladders_ok"
fi
lad() { grep -hE "^q364b_$1 nodes=$2 $3 score" "$W/lad_$1.out" 2>/dev/null | head -1 | grep -oE 'score: [0-9]+' | grep -oE '[0-9]+$'; }
goes() {  # arm: prints its ladder against off, sets GO by the rules
	local n k x z ws=0 ss=0 w="" s="" miss=0 t; t=$(ratio $1 off)
	for n in 25000 100000 249014; do for k in WAC STS300; do
		x=$(lad off $n $k); z=$(lad $1 $n $k)
		[ -n "$x" ] && [ -n "$z" ] || { miss=1; continue; }
		if [ $k = WAC ]; then w="$w $(printf '%+d' $((z - x)))"; ws=$((ws + z - x)); else s="$s $(printf '%+d' $((z - x)))"; ss=$((ss + z - x)); fi
	done; done
	[ $miss = 1 ] && ws=-999
	GO=0; awk -v w=$ws -v t="$t" 'BEGIN { exit !(w >= -10 && t != "" && t + 0 <= 1.03) }' && GO=1
	say "ladder, $1 − off at 25k / 100k / 249k: WAC$w (sum $ws) · STS$s (sum $ss; resolves only to ±150)$([ $miss = 1 ] && echo ' ☠️ a read is missing') · time $t → $([ $GO = 1 ] && echo PLAYS || echo 'does not play') (bars −10 / 1.03)"
}
goes $ARM; GO_A=$GO

# ── games: self-play legs ────────────────────────────────────────────────────────────────────────────────────────────────
T_SP=0
pre() {  # arm name, binary, knobs
	rm -f /tmp/q364b_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$2" name=$1 option.OwnBook=false "option.Knobs=$3" st=0.05 restart=on \
		-engine "cmd=$2" name=g715 option.OwnBook=false st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q364b_pre.engine.log level=info engine=true > /tmp/q364b_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q364b_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q364b_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$3" /tmp/q364b_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q364b_pre.log && grep -qF "$3" /tmp/q364b_pre.engine.log
}
selfplay_leg() {  # leg name, arm name, binary, arm knobs, tc, games, seed base
	local leg=$1 arm=$2 bin=$3 kn=$4 tc=$5 want=$6 sb=$7 n left pairs seed f t seq=0
	say "leg $leg: $arm vs g715 at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$bin" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$bin" name=g715 option.OwnBook=false tc=$tc timemargin=250 \
			$COMMON -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		say "$leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
verdict() {  # leg, arm name, registered text → prints the pooled read; sets Z
	local lo hi v="unresolved"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q364b] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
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
	mkdir -p /tmp/q364b_g
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$W/sf11_crashes_s$1_$2.log" > /tmp/q364b_g/s$1_$2.sh
	chmod +x /tmp/q364b_g/s$1_$2.sh; S11CMD=/tmp/q364b_g/s$1_$2.sh
}
jlog() { echo "$O/${1}_q364b_s$2_$3.log"; }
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
	echo "[q364b] judges for $arm (seed side games W L D; ctl = gen 7.15 on the same binary):"; { sed 's/^/SF18 /' "$W/j_${arm}_g18.txt"; sed 's/^/SF1.1 /' "$W/j_${arm}_s11.txt"; } | show
	{ cmpr $arm ctl "$W/j_${arm}_all.txt" "POOLED"; cmpr $arm ctl "$W/j_${arm}_g18.txt" "SF18  "; cmpr $arm ctl "$W/j_${arm}_s11.txt" "SF1.1 "; } | show
}

# ── 5 the leg ────────────────────────────────────────────────────────────────────────────────────────────────────
leg() {  # leg name, arm, knobs, seed base, registered text, judge seed bases
	pre $2 "$NEW" "$3" || abort "preflight failed ($2)"
	selfplay_leg $1 $2 "$NEW" "$3" 10+0.1 4000 $4
	verdict $1 $2 "$5"
	if awk -v z="$Z" 'BEGIN { exit !(z != "" && z + 0 > -1) }'; then
		say "$1: $(awk -v z="$Z" 'BEGIN { print (z + 0 > 1.96) ? "a gain" : "no loss, so it may still replace the form as a repair" }') (z $Z): the judges"; judges $2 "$NEW" "$3" $6 $7
	else
		say "$1: z $Z, neither a gain nor a harmless repair: no judges"
	fi
}
[ $GO_A = 1 ] && leg A $ARM "$KNOBS" 364201 "centre +2, band −8 … +12" 364710 364810
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 364B DONE"
