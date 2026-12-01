#!/bin/bash
# 2026-12-01 ~17:10, queue #313: the outside judges for S2d (LMR_FRAC=2) vs gen 7.10, INFORMATION ONLY. OWNER 12-01 ("go with
# 1 and 2a"): #312 read NEUTRAL at both time controls (10+0.1 +9.0, 40+0.4 +10.1), so the form rule's judges never ran; these
# complete S2d's record as a Stack D finalist for the comparison after Stage 3's tuning. Nothing ships from this queue.
#  1 nothing else running; s11pgo (#312's build, untouched since) still reads 254 / 29,326,268 at default and differs with S2d.
#  2 the #312 legs still missing, same seeds, nodes and file names (so they pool with the three played in held time):
#    SF18 (1,100 nodes) seeds 312111-3 and SF1.1 (320k, through the crash guard) seeds 312211-3, ctl and s2d, 250 g each.
#    Node-limited, so not timing-sensitive: concurrency 3, one game at a time while gaming.pause exists (no evening block).
#  3 the read as #312's: per leg, pooled SF18 + SF1.1 s2d - ctl, each judge alone.
# REGISTERED: pooled z > -1, centre +0.5 (as #312); the one SF18 seed already read +6.2 pp, so the pooled read is expected
# to fall back toward the centre.
# Stop: touch /mnt/e/chess_data/q313.stop (between legs). Never edit this file or the binaries while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
SF1=/mnt/e/chess_data/engines/sf1.1/stockfish-1.1
GPY="$ND/selfplay/sf11_guard.py"
GOK=/mnt/e/chess_data/sf11_guard/APPROVED
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q313
NEW="$ND/build_uci/chess_engine_uci_s11pgo"
STOP=/mnt/e/chess_data/q313.stop
GPAUSE=/mnt/e/chess_data/gaming.pause
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
DEF="solved 254/300 nodes 29326268"
KS="LMR_FRAC=2"
N11=320000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
show() { sed "s/^/[q313]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q313] $(date) stop file before $1 — QUEUE 313 DONE"; exit 0; }; }
kn() { case $1 in ctl) echo "" ;; s2d) echo "$KS" ;; esac; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[b]uild_uci.sh|[_]queue_31[12]" >/dev/null; }
light() { [ -e "$GPAUSE" ]; }
cnt() { local c; c=$(grep -c -- "$1" "$2" 2>/dev/null); echo "${c:-0}"; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
leg_watch() {  # leg log unchanged for 15 min while its fastchess runs ⇒ an opponent hang ⇒ SIGINT, then SIGKILL the engines
	( local p
	while sleep 60; do
		p=$(pgrep -f "[f]astchess-linux-x86-64/fastchess .*file=${1%.log}.pgn" | head -1); [ -n "$p" ] || continue
		[ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || date +%s) )) -gt 900 ] || continue
		echo "[q313] $(date '+%H:%M') watchdog: $(basename "$1") unchanged for 15 min ⇒ the leg is interrupted (an engine hang)"
		kill -INT "$p"; sleep 60
		kill -0 "$p" 2>/dev/null && { echo "[q313] $(date '+%H:%M') watchdog: fastchess still alive ⇒ SIGKILL its engines"; pkill -9 -P "$p"; }
	done ) & WATCH=$!
}

# ── 1 the machine and the build ──────────────────────────────────────────────────────────────────────────────────────────
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q313] $START S2d outside judges (information only)"
busy && { echo "[q313] ☠️ another job is running — QUEUE 313 ABORTED"; exit 1; }
a=$(fp "$NEW" ""); s=$(fp "$NEW" "$KS")
echo "[q313] s11pgo default [$a] ($DEF) · S2d [$s] (must differ)"
[ "$a" = "$DEF" ] && [ -n "$s" ] && [ "$s" != "$a" ] || { echo "[q313] ☠️ the build gate failed — QUEUE 313 ABORTED"; exit 1; }
[ -e "$GOK" ] && echo "[q313] SF1.1 $N11 nodes, crash guard approved" || echo "[q313] SF1.1 $N11 nodes, crash guard NOT approved (raw SF1.1)"

# ── 2 the legs ───────────────────────────────────────────────────────────────────────────────────────────────────────────
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"
LEGS="g18:1:ctl g18:1:s2d s11:1:s2d s11:1:ctl g18:2:s2d g18:2:ctl s11:2:ctl s11:2:s2d g18:3:ctl g18:3:s2d s11:3:s2d s11:3:ctl"
FAILED=" "; TRIED=" "; NL=0
leg_seed() { case $1 in g18) echo $((312110 + $2)) ;; s11) echo $((312210 + $2)) ;; esac; }
leg_done() { grep -qE '^Games: 250,' "$O/${1}_q312_s$(leg_seed $1 $2)_$3.log" 2>/dev/null; }
next_leg() {
	local L j s a
	for L in $LEGS; do
		IFS=: read -r j s a <<< "$L"
		case "$FAILED" in *" $L "*) continue ;; esac
		leg_done $j $s $a || { echo "$j $s $a"; return; }
	done
}
s11cmd() {
	S11CMD=$SF1; S11LOG=""
	[ -e "$GOK" ] || return 0
	mkdir -p /tmp/q313_g; S11LOG=$W/sf11_crashes_s$1_$2.log
	printf '#!/bin/bash\nexec /usr/bin/python3 "%s" "%s" "%s"\n' "$GPY" "$SF1" "$S11LOG" > /tmp/q313_g/s$1_$2.sh
	chmod +x /tmp/q313_g/s$1_$2.sh; S11CMD=/tmp/q313_g/s$1_$2.sh
}
ext_chunk() {  # judge (g18 | s11), seed, arm
	local j=$1 seed=$2 a=$3 k f=$O/${1}_q312_s$2_$3.log opp t cj=3 gl=""
	light && cj=1
	stopped "$j $seed $a"
	k=$(kn $a); [ -n "$k" ] && k="option.Knobs=$k"
	case $j in
		g18) opp=(-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100) ;;
		s11) s11cmd $seed $a; opp=(-engine "cmd=$S11CMD" name=sf1.1 option.Threads=1 option.Ponder=false option.OwnBook=false option.Hash=16 nodes=$N11) ;;
	esac
	t=$(date +%s)
	: > "$f"; leg_watch "$f"
	nice -n 5 "$FC" -engine "cmd=$NEW" name=ours option.OwnBook=false $k nodes=250000 "${opp[@]}" \
		-each tc=inf ${COMMON/-concurrency 3/-concurrency $cj} -srand $seed -rounds 125 -games 2 -pgnout file=$O/${j}_q312_s${seed}_$a.pgn notation=san nodes=true append=false > "$f" 2>&1
	kill $WATCH 2>/dev/null
	LEG_S=$(( $(date +%s) - t ))
	[ "$j" = s11 ] && { [ -n "$S11LOG" ] && gl=" · guarded: $(cnt ' CRASH ' "$S11LOG") crashes caught, $(cnt ' GAVE UP ' "$S11LOG") gave up" || gl=" · raw SF1.1"; }
	echo "[q313] $(date '+%H:%M') $j seed $seed $a: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' "$f") · ${LEG_S}s · concurrency $cj$gl"
}
run_leg() {
	ext_chunk $1 $(leg_seed $1 $2) $3; NL=$((NL + 1))
	leg_done $1 $2 $3 && return 0
	case "$TRIED" in
		*" $1:$2:$3 "*) FAILED="$FAILED$1:$2:$3 "; echo "[q313] ☠️ leg $1 $2 $3 incomplete twice — given up" ;;
		*) TRIED="$TRIED$1:$2:$3 "
		   local base=$O/${1}_q312_s$(leg_seed $1 $2)_$3
		   mv -f "$base.log" "$base.try2.log" 2>/dev/null; mv -f "$base.pgn" "$base.try2.pgn" 2>/dev/null
		   echo "[q313] leg $1 $2 $3 incomplete: its files kept as .try2, replayed once" ;;
	esac
}
echo "[q313] $(date '+%H:%M') legs still to play: $(for L in $LEGS; do IFS=: read -r j s a <<< "$L"; leg_done $j $s $a || printf '%s ' "$L"; done)"
L=$(next_leg)
while [ -n "$L" ]; do stopped "the next leg"; run_leg $L; L=$(next_leg); done

# ── 3 the read ───────────────────────────────────────────────────────────────────────────────────────────────────────────
row() {
	grep -E '^Games:' "$3" 2>/dev/null | tail -1 | awk -v s=$1 -v a=$2 '{ gsub(/,/, ""); for (i = 1; i <= NF; i++) { if ($i == "Games:") n = $(i+1); if ($i == "Wins:") w = $(i+1); if ($i == "Losses:") l = $(i+1); if ($i == "Draws:") d = $(i+1) } if (n == 250) print s, a, n, w, l, d }'
}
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
	for f in $O/${j}_q312_s*_*.log; do [ -e "$f" ] || continue; case "$f" in *.try*.log) continue ;; esac; b=$(basename $f .log); b=${b#${j}_q312_s}; row ${b%%_*} ${b#*_} $f; done > /tmp/q313_$j.txt
done
cat /tmp/q313_g18.txt /tmp/q313_s11.txt > /tmp/q313_ext.txt
echo "[q313] $(date) per leg (seed arm games W L D; ctl = gen 7.10):"; { sed 's/^/SF18 /' /tmp/q313_g18.txt; sed "s/^/SF1.1@$N11 /" /tmp/q313_s11.txt; } | show
echo "[q313] outside read, INFORMATION ONLY (registered pooled z > -1, centre +0.5), and each judge alone:"
{ cmpr s2d ctl /tmp/q313_ext.txt "POOLED"; cmpr s2d ctl /tmp/q313_g18.txt "SF18  "; cmpr s2d ctl /tmp/q313_s11.txt "SF1.1 "; } | show
CR=0; GU=0; for f in $W/sf11_crashes_s*.log /mnt/e/chess_data/q312/sf11_crashes_s*.log; do [ -e "$f" ] || continue; CR=$((CR + $(cnt ' CRASH ' "$f"))); GU=$((GU + $(cnt ' GAVE UP ' "$f"))); done
echo "[q313] SF1.1 crash guard over every guarded leg (#312 and #313): $CR crashes caught and restarted, $GU gave up"
echo "[q313] TIME: $NL legs in $(hrs $(( $(date +%s) - T0 )))"
echo "[q313] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q313] $(date) QUEUE 313 DONE"
