#!/bin/bash
# 2026-12-26, queue #365c: IS `q` REALLY WEAKER AGAINST STOCKFISH 18? Fresh seeds for the one read of #364b that looked bad.
# Evidence and the rule: dev_notes/active/CAPTURE-REDUCTION-DESIGN-2026-12-19.md section 12.
#   q    gen 7.15, but a losing capture by a queen is never skipped with more than 3 plies left (SEE_PRUNE_CAPTURE_GUARD=9)
#   ctl  gen 7.15: the same binary with no knobs. The binary is #364b's profile build, unchanged.
# RUN: SF18 at 1,100 nodes against ours at 250,000, four fresh seeds (365901-365904), 250 games a seed and side, 2,000 games, ~1.6 h.
# REGISTERED (before any of these games): q - ctl centre -1.5 pp, band -5 ... +2.
# RULE: the fresh seeds decide alone; #364b's three are shown beside them, never pooled into the verdict.
#   z > -1   the drop did not repeat: q goes to the owner as the repair it was tested as (fewer missed sacrifices, no proven gain).
#   z <= -1  q is parked, gen 7.15 keeps its form, and the outside judges of the reduction alone (_queue_361.sh) are the next step.
#   No further seeds after this, whichever way it falls. Nothing installs here.
# ORDER: it waits for #365b's end. HOLDS: gaming.pause or q365c.pause before each leg (a guard interrupts a running leg within ~15 s; an
#   interrupted leg is replayed from its start). Stop: touch /mnt/e/chess_data/q365c.stop. Resume by relaunching: finished legs are kept.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
SF18="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"
O=/mnt/e/chess_data/fastchess
BIN=/mnt/e/chess_data/q364b/src/build_uci/chess_engine_uci_q
MD5=5a3192d6b018efa4eebd06448bd0e635
KNOBS="SEE_PRUNE_CAPTURE_GUARD=9"
G715FP="solved 253/300 nodes 18832674"
ARMFP="solved 253/300 nodes 18884195"
W=/mnt/e/chess_data/q365c
STOP=/mnt/e/chess_data/q365c.stop
PAUSE=/mnt/e/chess_data/q365c.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
SEEDS="365901 365902 365903 365904"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
say() { echo "[q365c] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q365c]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 365C DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 365C ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[1-5]\.sh|[_]queue_36[45]b\.sh" >/dev/null; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
COMMON="-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"

say "queued; waiting for #365b to end and the box to be quiet"
until tail -2 /mnt/e/chess_data/q365b.log | grep -qE "QUEUE 365B (DONE|ABORTED)" && ! tail -1 /mnt/e/chess_data/q365b.log | grep -q "relaunch to resume"; do stopped "the start"; sleep 60; done
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 60; done
T0=$(date +%s); say "start"

# ── the binary is the one that played #364b ──────────────────────────────────────────────────────────────────────────────
[ "$(md5sum "$BIN" | cut -d' ' -f1)" = "$MD5" ] || abort "the binary is not #364b's"
fp() { printf 'setoption name Knobs value %s\nbench\nquit\n' "$1" | nice -n 10 "$BIN" 2>/dev/null | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' | head -1; }
quiet_wait "the gates"; stopped "the gates"
a=$(fp ""); b=$(fp "$KNOBS"); say "ctl [$a] · q [$b]"
[ "$a" = "$G715FP" ] || abort "without knobs this is not gen 7.15"
[ "$b" = "$ARMFP" ] || abort "q is not the form that played #364b"

# ── the legs ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
jlog() { echo "$O/g18_q365c_s$1_$2.log"; }
jdone() { grep -qE '^Games: 250,' "$(jlog $1 $2)" 2>/dev/null; }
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
for L in 365901:ctl 365901:q 365902:q 365902:ctl 365903:ctl 365903:q 365904:q 365904:ctl; do
	IFS=: read -r seed arm <<< "$L"
	k=""; [ $arm = q ] && k="option.Knobs=$KNOBS"
	while ! jdone $seed $arm; do
		quiet_wait "seed $seed $arm"; stopped "seed $seed $arm"
		f=$(jlog $seed $arm); : > "$f"; guard; leg_watch "$f"; t=$(date +%s)
		nice -n 5 "$FC" -engine "cmd=$BIN" name=ours option.OwnBook=false ${k:+"$k"} nodes=250000 \
			-engine "cmd=$SF18" name=sf18 option.Threads=1 option.Hash=16 nodes=1100 \
			-each tc=inf $COMMON -srand $seed -rounds 125 -games 2 -pgnout file=${f%.log}.pgn notation=san nodes=true append=false > "$f" 2>&1
		kill $WATCH $GUARD 2>/dev/null
		say "seed $seed $arm: $(grep -E '^Games:' "$f" | tail -1) · warnings $(grep -c 'have option' "$f") · $(( $(date +%s) - t ))s"
		timed_ok && break   # an incomplete leg without a hold is an engine fault: it is not replayed, and its seed is left out
	done
done

# ── the read ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
row() { grep -E '^Games:' "$3" 2>/dev/null | tail -1 | awk -v s=$1 -v a=$2 '{ gsub(/,/, ""); for (i = 1; i <= NF; i++) { if ($i == "Games:") n = $(i+1); if ($i == "Wins:") w = $(i+1); if ($i == "Losses:") l = $(i+1); if ($i == "Draws:") d = $(i+1) } if (n == 250) print s, a, n, w, l, d }'; }
cmpr() {  # rows file, label
	awk -v lab="$2" '
		{ if ($2 == "q") { hA[$1] = 1; nA[$1] = $3; wA[$1] = $4; dA[$1] = $6 } else { hB[$1] = 1; nB[$1] = $3; wB[$1] = $4; dB[$1] = $6 } }
		END {
			for (k in hA) if (hB[k]) { na += nA[k]; wa += wA[k]; da += dA[k]; nb += nB[k]; wb += wB[k]; db += dB[k]; seeds++ }
			if (na == 0) { print lab ": no shared seeds"; exit }
			sa = (wa + da / 2) / na; va = ((wa + da / 4) / na - sa * sa) / na
			sb = (wb + db / 2) / nb; vb = ((wb + db / 4) / nb - sb * sb) / nb
			d = sa - sb; se = sqrt(va + vb)
			printf "%s: q - ctl (%d seeds, %d / %d games): %.1f%% vs %.1f%%  %+.2f pp  ± %.2f (95%%)  z %+.2f\n", lab, seeds, na, nb, 100 * sa, 100 * sb, 100 * d, 196 * se, d / se
		}' "$1"
}
for s in $SEEDS; do for x in ctl q; do row $s $x "$(jlog $s $x)"; done; done > "$W/fresh.txt"
echo "[q365c] SF18, fresh seeds (seed side games W L D; registered centre −1.5 pp, band −5 … +2):"; show < "$W/fresh.txt"
cmpr "$W/fresh.txt" "FRESH (decides)" | tee "$W/fresh_read.txt" | show
cmpr /mnt/e/chess_data/q364b/j_q_g18.txt "#364b (shown only)" | show
Z=$(grep -oE 'z [+-][0-9.]+' "$W/fresh_read.txt" | cut -d' ' -f2)
if [ -z "$Z" ]; then say "no read"
elif awk -v z="$Z" 'BEGIN { exit !(z + 0 > -1) }'; then say "z $Z: the drop did not repeat, so q goes to the owner as a repair"
else say "z $Z: q is parked; next, the judges of the reduction alone (_queue_361.sh)"; fi
say "total $(( ($(date +%s) - T0) / 60 )) min"
say "$(date) QUEUE 365C DONE"
