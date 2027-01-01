#!/bin/bash
# 2027-01-01, queue #372: THE FIFTY-MOVE FADE AND TWO DRAWN ENDINGS (branch r50-fade, 8731442). Design, tables and forecasts:
# dev_notes/active/FADE-AND-ENDINGS-DESIGN-2027-01-01.md. Switches in one binary, off by default.
#   w  R50_FADE_DIV=256 (from clock 7)     s  R50_FADE_DIV=200,R50_FADE_START=0     e  POT_V2_WIN_WRONGB=-64,POT_V2_ONEMINOR_NO_OCB=1
#  1 Gates: switches off = gen 7.15; each arm changes a set that reaches it; no lazy estimate settles nothing.   2 Pinned time x8.
#  3 Legs W and S: 2,000 games each at 10+0.1 against the base from the SAME 1,000 starts with a running clock (running_clock.epd).
#  4 Leg E: 1,756 games from 878 light bishop endings (light.epd).
#  5 Leg F: what qualified, together, 4,000 ordinary games (UHO), then the judges.
# REGISTERED (before any game): W +6 (-6 ... +18), S +8 (-6 ... +22), E +2 (-6 ... +10), F +3 (-5 ... +11). Time: within 1% of the base.
# RULES: of W and S the one with the higher read goes on if its own 95% lower bound > 0; neither = the fade is closed. E goes on at z > -1. F needs the fade;
#   with E alone the judges follow leg E at once (hygiene rule). To the owner: F z > -1, judges pooled z > -1, SF18 > -1 sigma, SF1.1 not negative.
#   The endings need z > -1 in E and in the judges. Nothing is installed by this file.
# Waits for #370. HOLDS: gaming.pause or q372.pause before each stage, pinned round, games chunk and judge leg (a guard interrupts running games within
#   ~15 s; finished games are kept). Stop: touch /mnt/e/chess_data/q372.stop. Never edit this file or its binary while it waits or runs. Resume: relaunch.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
PY=/home/ranuja/anaconda3/bin/python
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q372
SRC=$W/src
NEW=$SRC/build_uci/chess_engine_uci_fade
PROD="$ND/build_uci/chess_engine_uci_g715tt"
SETS=/mnt/e/chess_data/sv2_speed
GW=/mnt/e/chess_data/r372
STOP=/mnt/e/chess_data/q372.stop
PAUSE=/mnt/e/chess_data/q372.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
BASE=g715
BKN="HIST_PRUNE_FORM=0"      # a switch at its shipped value: changes nothing
declare -A ADD=([base]="$BKN" [w]="R50_FADE_DIV=256" [s]="R50_FADE_DIV=200,R50_FADE_START=0" [e]="POT_V2_WIN_WRONGB=-64,POT_V2_ONEMINOR_NO_OCB=1")
STALL=$W/running_clock.epd; LIGHT=$W/light.epd
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W" "$GW"
RULES="-concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
say() { echo "[q372] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q372]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 372 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 372 ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[0-9]|[_]queue_37[01]" >/dev/null; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW"/$1_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
med() { sort -g | awk '{a[NR] = $1} END { if (NR % 2) print a[(NR + 1) / 2]; else print (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"


say "queued; waiting for #370 to end and the box to be quiet"
until tail -3 /mnt/e/chess_data/q370.log 2>/dev/null | grep -qE "QUEUE 370 (DONE|ABORTED)$"; do stopped "the start"; sleep 60; done
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 20; done
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
say "start: $(md5sum "$NEW" | cut -c1-12), $(wc -l < "$STALL") and $(wc -l < "$LIGHT") starts"

# ── 1 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
bn() { grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$W/n_$1_$2" 2>/dev/null | head -1; }
nod() { bn $1 $2 | awk '{print $NF}'; }
sumkv() { grep -hE "^\[$1\]" "$W/$2" | tr ' ' '\n' | awk -F= 'NF == 2 { if (!($1 in s)) o[++n] = $1; s[$1] += $2 } END { for (i = 1; i <= n; i++) printf "%s=%d ", o[i], s[o[i]] }'; }   # the engine prints its counters per position
if [ ! -e "$W/gates_ok" ]; then
	quiet_wait "the gates"; stopped "the gates"
	fpx() {  # arm, set, knobs
		local t=""; [ $2 = wac ] || t=" $SETS/$2.txt 10"
		printf 'setoption name Knobs value %s\nbench%s\nquit\n' "$3" "$t" | nice -n 10 "$NEW" > "$W/n_$1_$2" 2>&1
	}
	export -f fpx; export W SETS NEW
	for x in wac sts300 game100; do for a in base w s e; do echo "$a|$x|${ADD[$a]}"; done; done |
		xargs -d '\n' -P 6 -I{} bash -c 'IFS="|" read -r a x k <<< "$1"; fpx "$a" "$x" "$k"' _ {}
	[ "$(bn base wac)" = "solved 253/300 nodes 18832674" ] || abort "with the switches off this is not gen 7.15: [$(bn base wac)]"
	for a in w s e; do
		[ -n "$(nod $a wac)" ] && [ "$(nod $a wac)" != "$(nod base wac)" ] || abort "$a changes nothing on WAC"
		for x in wac sts300 game100; do grep -q 'failed to cut 0' "$W/n_${a}_$x" || abort "$a on $x: a lazy estimate settled nothing, or no count"; done
	done
	touch "$W/gates_ok"
fi
say "gates passed"
for a in base w s e; do
	say "depth 10, $a: $(for x in wac sts300 game100; do printf '%s %s (%s%%) · ' $x "$(bn $a $x | awk '{print $2, $NF}')" "$(awk -v n=$(nod $a $x) -v b=$(nod base $x) 'BEGIN { printf "%+.1f", 100 * (n / b - 1) }')"; done)"
done

# ── 2 pinned time on game100 x8, rotating ────────────────────────────────────────────────────────────────────────────────
PIN=$W/pinned.txt
ARMS=(base w s e)
bt() { grep -E "^r[0-9]+ $1 bench" "$PIN" | sed -E 's/^(r[0-9]+) .* nodes ([0-9]+) .* search ([0-9]+) ms.*/\1 \2 \3/' | awk '{printf "%s %.6f\n", $1, $3 / $2}' | sort; }   # time a node: the arms search different trees
ratio() { join <(bt $1) <(bt $2) | awk '$3 > 0 {print $2 / $3}' | med; }
if [ ! -e "$W/pinned_ok" ]; then
	: > "$PIN"; say "pinned time on game100 at depth 10, x8 on core 5, rotating"
	for r in $(seq 1 8); do
		quiet_wait "pinned round $r"; stopped "pinned round $r"
		for i in 0 1 2 3; do
			a=${ARMS[$(( (i + r) % 4 ))]}
			echo "r$r $a $(printf 'setoption name Knobs value %s\nbench %s 10\nquit\n' "${ADD[$a]}" "$SETS/game100.txt" | taskset -c 5 "$NEW" 2>/dev/null | grep '^bench')" >> "$PIN"
		done
	done
	touch "$W/pinned_ok"
fi
for a in w s e; do say "$a / base time a node $(ratio $a base)"; done

# ── games ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
T_SP=0
pre() {  # arm name, binary, knobs
	rm -f /tmp/q372_pre.engine.log
	timeout 180 "$FC" -engine "cmd=$2" name=$1 option.OwnBook=false "option.Knobs=$3" st=0.05 restart=on \
		-engine "cmd=$2" name=base option.OwnBook=false "option.Knobs=$BKN" st=0.05 restart=on \
		-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 \
		-log file=/tmp/q372_pre.engine.log level=info engine=true > /tmp/q372_pre.log 2>&1
	local wn; wn=$(grep -c 'have option' /tmp/q372_pre.log)
	say "preflight $1: $(grep -E '^Games:' /tmp/q372_pre.log | tail -1) · warnings $wn · echoes the arm's knobs $(grep -cF "$3" /tmp/q372_pre.engine.log)"
	[ "$wn" = 0 ] && grep -qE '^Games: 2,' /tmp/q372_pre.log && grep -qF "$3" /tmp/q372_pre.engine.log
}
selfplay_leg() {  # leg name, arm name, binary, arm knobs, tc, games, seed base, start file (none = UHO at random)
	local leg=$1 arm=$2 bin=$3 kn=$4 tc=$5 want=$6 sb=$7 file=${8:-} n left open pairs seed f t seq=0
	say "leg $leg: $arm vs base ($BASE) at $tc, to $want games ($(leg_count $leg) already finished)"
	while [ "$(leg_count $leg)" -lt "$want" ]; do
		quiet_wait "a $leg chunk"; stopped "a $leg chunk"
		n=$(leg_count $leg); left=$(( (want - n + 1) / 2 )); pairs=$(( left < 100 ? left : 100 ))
		seed=$(( sb + seq )); f=$GW/${leg}_s$seed; seq=$((seq + 1))
		[ -e "$f.pgn" ] && [ "$(finished "$f.pgn")" -gt 0 ] && continue   # a relaunch keeps every finished game and takes a new seed
		open="-openings file=$O/openings_uho.epd format=epd order=random"
		[ -n "$file" ] && open="-openings file=$file format=epd order=sequential start=$(( n / 2 + 1 ))"      # each start once, both colours
		guard; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$bin" name=$arm option.OwnBook=false "option.Knobs=$kn" tc=$tc timemargin=250 \
			-engine "cmd=$bin" name=base option.OwnBook=false "option.Knobs=$BKN" tc=$tc timemargin=250 \
			$open -repeat $RULES -srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
		kill $GUARD 2>/dev/null; T_SP=$(( T_SP + $(date +%s) - t ))
		say "$leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	done
}
verdict() {  # leg, arm name, registered text → prints the pooled read; sets Z
	local lo hi v="unresolved"
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW"/$1_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/$1.txt"
	echo "[q372] leg $1 pooled ($(leg_count $1) finished; registered $3):"; show < "$W/$1.txt"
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
	mkdir -p /tmp/q372_g
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$W/sf11_crashes_s$1_$2.log" > /tmp/q372_g/s$1_$2.sh
	chmod +x /tmp/q372_g/s$1_$2.sh; S11CMD=/tmp/q372_g/s$1_$2.sh
}
jlog() { echo "$O/${1}_q372_s$2_$3.log"; }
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
	echo "[q372] judges for $arm (seed side games W L D; ctl = the base, $BASE, on the same binary):"; { sed 's/^/SF18 /' "$W/j_${arm}_g18.txt"; sed 's/^/SF1.1 /' "$W/j_${arm}_s11.txt"; } | show
	{ cmpr $arm ctl "$W/j_${arm}_all.txt" "POOLED"; cmpr $arm ctl "$W/j_${arm}_g18.txt" "SF18  "; cmpr $arm ctl "$W/j_${arm}_s11.txt" "SF1.1 "; } | show
}


# ── 3, 4 where they act ──────────────────────────────────────────────────────────────────────────────────────────────────
for a in w s e; do pre $a "$NEW" "${ADD[$a]}" || abort "preflight failed ($a)"; done
mid() { grep -oE 'Elo [+-]?[0-9.]+' "$W/$1.txt" | head -1 | awk '{print $2}'; }
selfplay_leg W w "$NEW" "${ADD[w]}" 10+0.1 2000 372001 "$STALL"; verdict W w "+6, band −6 … +18"; ZW=$Z
selfplay_leg S s "$NEW" "${ADD[s]}" 10+0.1 2000 372101 "$STALL"; verdict S s "+8, band −6 … +22"; ZS=$Z
selfplay_leg E e "$NEW" "${ADD[e]}" 10+0.1 $(( 2 * $(wc -l < "$LIGHT") )) 372201 "$LIGHT"; verdict E e "+2, band −6 … +10"; ZE=$Z
FADE=w; awk -v w="$(mid W)" -v s="$(mid S)" 'BEGIN { exit !(s + 0 > w + 0) }' && FADE=s
ZF=$([ $FADE = w ] && echo "$ZW" || echo "$ZS")
awk -v z="$ZF" 'BEGIN { exit !(z != "" && z + 0 > 1.96) }' || FADE=
ENDS=; awk -v z="$ZE" 'BEGIN { exit !(z != "" && z + 0 > -1) }' && ENDS=e
say "goes on: the fade ${FADE:-no} · the endings ${ENDS:-no}"

# ── 5 together in ordinary games, and the judges ─────────────────────────────────────────────────────────────────────────
if [ -n "$FADE" ]; then
	ADD[f]="${ADD[$FADE]}${ENDS:+,${ADD[e]}}"
	pre f "$NEW" "${ADD[f]}" || abort "preflight failed (f)"
	selfplay_leg F f "$NEW" "${ADD[f]}" 10+0.1 4000 372301; verdict F f "+3, band −5 … +11"
	if awk -v z="$Z" 'BEGIN { exit !(z != "" && z + 0 > -1) }'; then judges f "$NEW" "${ADD[f]}" 372310 372410; else say "F: z $Z, harmful by the rule: no judges"; fi
elif [ -n "$ENDS" ]; then
	judges e "$NEW" "${ADD[e]}" 372310 372410
fi
say "TIME: timed self-play $(hrs $T_SP) · total $(hrs $(( $(date +%s) - T0 )))"
say "new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 372 DONE"
