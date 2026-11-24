#!/bin/bash
# 2026-11-24 ~16:45, queue #295: S2-33(b), the time manager's iteration cap (TM_ITER_CAP=300,TM_ITER_FLOOR=100) vs today's
# clock rule, s7pgo. Design: dev_notes/active/SWEEP3-S2-33-EXPLODING-ITERATION-2026-11-20.md §5.3; knobs:
# BUILD-S7-KNOBS-2026-11-21.md §7. An iteration may run to 3 × the scaled soft limit (never below 1 × the optimum) while
# nothing in it has put the best move in doubt (no fail-low, move 0 not at or below alpha, no new best); past that it is cut as
# the hard limit cuts it. UI game 56 spent 149.6 s on one forced move (46.Kxg6); the cap would have stopped it near 30 s.
# The register's shape (item 5, owner 11-20): "a smaller long-TC run read for the time-per-move distribution, cap fires and
# hard-stop hits", with standard self-play as the not-harmful check. The design's "count-only first" is folded into the long
# leg: its other side runs the count-only form (TM_ITER_CAP=-300), which plays today's moves and counts where the cap WOULD
# have fired, so one leg reads both the armed cap and the unarmed would-fire record.
#  1 Production must be g77pgo; nothing else running. GATES on s7pgo: default 254 / 35,922,538 == g77pgo; both TM forms
#    give the same bench (bench has no soft limit, so the knobs cannot fire there); v1 250 / 35,310,775-778; a 2-game clock
#    preflight must show 0 "have option" warnings, the knob echoes, and TMCNT lines from both counted sides.
#  2 LONG leg (the venue where it fires): cap vs cnt (count only = today's behaviour), 60+0.6 UHO, both sides counted
#    (FIX_COUNT_LOG through Knobs, Debug=true, stderr to /tmp), 50-pair chunks, seeds 29501+, to 300 games.
#  3 SHORT leg (not harmful): cap vs gen 7.7 (g77pgo, uncounted), 10+0.1 UHO, the cap side counted, 150-pair chunks, seeds
#    29601+, to 2,000 games. (The counted side pays a few stderr writes per move: a bias against the cap, if any.)
# REGISTERED before any game:
#  - LIVENESS: the long leg must show cap fires on the cap side or would-fires on the cnt side; 0 of both ⇒ ☠️ the knob is
#    dormant or unwired: knob-audit before reading anything.
#  - long leg: cap fires 1 … 5 per 1,000 moves (central 2); would-fires on the cnt side the same order; of the would-fires,
#    under 20% end with a different move (the doubt conditions remove the fail-low cases); seconds past the cap per
#    would-fire 2 … 4 × the optimum (reported in seconds); the cap side's max think below the cnt side's, its mean time
#    0 … −3%; hard cuts (TMCNT cut=) read for both sides. Elo INFORMATION ONLY (±~35 at 300 games).
#  - short leg: −3 … +3 Elo (centre 0, a safety net); cap fires 1 … 5 per 1,000 moves; time per move unchanged.
#  - NOT a hygiene item (two constants), so no automatic eligibility: the reads go to the owner with this proposal — shippable
#    if the short leg's z > −1, the long leg's z > −1 and under 20% of would-fires changed the move; the constants (300, 100)
#    wait for the end-of-arc tuning pass (owner 11-19). If it ships, C6 / C9's 100-game re-count fires (triage §5 row).
# HOLDS: q295.pause or gaming.pause holds timed work, and the evening block (20:50 to 00:15) unless q295.go; a held chunk is
# cut by SIGINT and its finished games count. Cutoff 10:40 the morning after the next block. No outside-judge legs.
# Stop: touch /mnt/e/chess_data/q295.stop (between chunks). Never edit this file or the binaries while it runs.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
W=/mnt/e/chess_data/q295
GW=/mnt/e/chess_data/r295
T=/tmp/q295
PROD="$ND/build_uci/chess_engine_uci"
G77="$ND/build_uci/chess_engine_uci_g77pgo"
NEW="$ND/build_uci/chess_engine_uci_s7pgo"
KC="TM_ITER_CAP=300,TM_ITER_FLOOR=100"
KN="TM_ITER_CAP=-300,TM_ITER_FLOOR=100"
CL="FIX_COUNT_LOG=1"
BLOG=/mnt/e/chess_data/build_s7.log
QPREV=/mnt/e/chess_data/q294.log
STOP=/mnt/e/chess_data/q295.stop
PAUSE=/mnt/e/chess_data/q295.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
GO=/mnt/e/chess_data/q295.go
DUMPS=/mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes
LONG_N=300
SHORT_N=2000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP" "$GO"; mkdir -p "$W" "$GW" "$T"   # the pause files are the owner's: never removed here
show() { sed "s/^/[q295]   /"; }
stopped() { [ -e "$STOP" ] && { echo "[q295] $(date) stop file before $1 — QUEUE 295 DONE"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+|mismatch.*' | head -1; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[s]ts_test|[t]actical_test|[v]algrind|[_]ks_footprint|[b]uild_uci.sh|[_]queue_29[0-4].sh" >/dev/null; }
timed_ok() { local t; t=$(date +%s); [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ] && [ "$t" -lt "$CUT" ] && ! { [ "$t" -ge "$GS" ] && [ "$t" -lt "$GE" ] && [ ! -e "$GO" ]; }; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && echo "[q295] $(date '+%H:%M') guard: games interrupted" ) & GUARD=$!; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
leg_count() { local n=0 f; for f in "$GW/$1"_s*.pgn; do [ -e "$f" ] && n=$((n + $(finished "$f"))); done; echo $n; }
hrs() { awk -v s=$1 'BEGIN { printf "%.2f h", s / 3600 }'; }
# a counted engine: s7pgo with its stderr appended to one file per process under /tmp (never /mnt)
wrap() { printf '#!/bin/bash\nexec "%s" 2>>"%s/%s_$$_$(date +%%s%%N).log"\n' "$NEW" "$T" "$1" > "$T/wrap_$1.sh"; chmod +x "$T/wrap_$1.sh"; }
# after a chunk: each process's last TMCNT line (its cumulative counts) goes to the summary on E:, the raw logs are removed
harvest() { local f; for f in "$T/$1"_*.log; do [ -e "$f" ] || continue; grep -E '^TMCNT' "$f" | tail -1 >> "$W/tmcnt_$1.txt"; rm -f "$f"; done; }
tmsum() {  # summary file → one line of sums and rates
	awk '{ for (i = 2; i <= NF; i++) { split($i, kv, "="); s[kv[1]] += kv[2] } n++ }
		END { mv = (s["moves"] ? s["moves"] : 1); w = s["cap_would"];
			printf "processes %d · moves %d · hard cuts %d (%.2f / 1,000) · cap fired %d (%.2f / 1,000) · would fire %d (%.2f / 1,000), of them changed the move %d (%.0f%%), seconds past the cap %.1f (%.2f s per would-fire)\n",
				n, s["moves"], s["cut"], 1000 * s["cut"] / mv, s["cap_fired"], 1000 * s["cap_fired"] / mv, w, 1000 * w / mv,
				s["cap_would_changed"], (w ? 100 * s["cap_would_changed"] / w : 0), s["cap_saved_s"], (w ? s["cap_saved_s"] / w : 0) }' "$1" 2>/dev/null
}
echo "[q295] $(date '+%Y-%m-%d %H:%M:%S') queued; waiting for #294 and an idle box"
until { grep -qE 'QUEUE 294 (DONE|ABORTED)' "$QPREV" 2>/dev/null || ! pgrep -f "[_]queue_294.sh" >/dev/null; } && ! busy; do stopped "the start"; sleep 30; done
sleep 10
# A cold-booted WSL VM starts with a stale clock and jumps to the real time within its first minute or so; a jump during
# fastchess's engine start-up fires its uciok timeout at once (11-24: the first launch aborted that way, 10 ms after `uci`).
UP=$(cut -d. -f1 /proc/uptime)
[ "$UP" -lt 180 ] && { echo "[q295] the WSL VM booted ${UP} s ago: waiting $((180 - UP)) s for its clock to settle"; sleep $((180 - UP)); }
cmp -s "$PROD" "$G77" || { echo "[q295] ☠️ production is not g77pgo — QUEUE 295 ABORTED"; exit 1; }
[ -x "$NEW" ] || { echo "[q295] ☠️ $NEW missing — QUEUE 295 ABORTED"; exit 1; }
grep -q 'every gate passed — s7pgo usable' "$BLOG" 2>/dev/null || { echo "[q295] ☠️ the s7 build did not pass its gates — QUEUE 295 ABORTED"; exit 1; }
START=$(date '+%Y-%m-%d %H:%M:%S'); T0=$(date +%s)
echo "[q295] $START start"

# ── 1 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
a=$(fp "$NEW" ""); b=$(fp "$G77" ""); kc=$(fp "$NEW" "$KC"); kn=$(fp "$NEW" "$KN")
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
echo "[q295] s7pgo default [$a] == g77pgo [$b] (254 / 35922538) · $KC [$kc] and $KN [$kn] (== default: no soft limit in bench) · v1 [$v1]"
[ "$a" = "solved 254/300 nodes 35922538" ] && [ "$b" = "$a" ] && [ "$kc" = "$a" ] && [ "$kn" = "$a" ] \
	&& echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' \
	|| { echo "[q295] ☠️ a gate failed — no games — QUEUE 295 ABORTED"; exit 1; }
echo "[q295] ✅ every gate equal"
wrap pre_cap; wrap pre_cnt; wrap long_cap; wrap long_cnt; wrap short_cap
rm -f "$T"/pre_*.log
# No -log engine=true here: with a wrapped engine, fastchess 1.8.2's engine logging fails the uciok handshake at once (11-24,
# both first launches and a by-hand repeat; the same call without -log plays). TMCNT lines on both sides prove the Knobs
# string latched (FIX_COUNT_LOG travels in it with the TM knobs).
timeout 300 "$FC" -engine "cmd=$T/wrap_pre_cap.sh" name=cap option.OwnBook=false option.Debug=true "option.Knobs=$KC,$CL" tc=2+0.02 timemargin=250 \
	-engine "cmd=$T/wrap_pre_cnt.sh" name=cnt option.OwnBook=false option.Debug=true "option.Knobs=$KN,$CL" tc=2+0.02 timemargin=250 \
	-openings file=$O/openings_uho.epd format=epd order=random -rounds 1 -games 2 -concurrency 1 > /tmp/q295_pre.log 2>&1
WN=$(grep -c 'have option' /tmp/q295_pre.log)
TC_CAP=$(cat "$T"/pre_cap_*.log 2>/dev/null | grep -c '^TMCNT'); TC_CNT=$(cat "$T"/pre_cnt_*.log 2>/dev/null | grep -c '^TMCNT')
echo "[q295] preflight (2+0.02): $(grep -E '^Games:' /tmp/q295_pre.log | tail -1) · warnings $WN · TMCNT lines cap $TC_CAP, cnt $TC_CNT (the Knobs string latched)"
[ "$WN" = 0 ] && grep -qE '^Games: 2,' /tmp/q295_pre.log && [ "$TC_CAP" -gt 0 ] && [ "$TC_CNT" -gt 0 ] \
	|| { echo "[q295] ☠️ preflight failed (no games, an option warning, or no TMCNT lines: the count instrument is dead) — QUEUE 295 ABORTED"; exit 1; }
rm -f "$T"/pre_*.log
T_GATES=$(( $(date +%s) - T0 ))

# ── the clock windows: the next evening block (or the one in progress before 00:15), the cutoff 10:40 after it ─────────────
NOW=$(date +%s); GS=$(date -d 'today 20:50' +%s)
[ "$NOW" -lt "$(date -d 'today 00:15' +%s)" ] && GS=$(date -d 'yesterday 20:50' +%s)
GE=$(( GS + 12300 )); CUT=$(( GE + 37500 ))
echo "[q295] no timed work $(date -d @$GS '+%a %H:%M') to $(date -d @$GE '+%a %H:%M') unless q295.go; q295.pause or gaming.pause holds; cutoff $(date -d @$CUT '+%a %H:%M')"
T_LONG=0; T_SHORT=0; T_WAIT=0
wait_timed() { local t; t=$(date +%s); until timed_ok || [ "$(date +%s)" -ge "$CUT" ]; do stopped "$1"; sleep 30; done; T_WAIT=$(( T_WAIT + $(date +%s) - t )); timed_ok; }
chunk() {  # leg (long | short): plays one chunk; returns 1 when the leg has its games
	local leg=$1 n left pairs seed f t tgt cap max e2
	case $leg in
		long) tgt=$LONG_N; max=50; seed=$((29500 + $(ls "$GW"/long_s*.pgn 2>/dev/null | wc -l) + 1))
			e2=(-engine "cmd=$T/wrap_long_cnt.sh" name=cnt option.OwnBook=false option.Debug=true "option.Knobs=$KN,$CL" tc=60+0.6 timemargin=250)
			cap=(-engine "cmd=$T/wrap_long_cap.sh" name=cap option.OwnBook=false option.Debug=true "option.Knobs=$KC,$CL" tc=60+0.6 timemargin=250) ;;
		short) tgt=$SHORT_N; max=150; seed=$((29600 + $(ls "$GW"/short_s*.pgn 2>/dev/null | wc -l) + 1))
			e2=(-engine "cmd=$G77" name=g77 option.OwnBook=false tc=10+0.1 timemargin=250)
			cap=(-engine "cmd=$T/wrap_short_cap.sh" name=cap option.OwnBook=false option.Debug=true "option.Knobs=$KC,$CL" tc=10+0.1 timemargin=250) ;;
	esac
	n=$(leg_count $leg); left=$(( (tgt - n + 1) / 2 )); [ $left -le 0 ] && return 1
	pairs=$(( left < max ? left : max )); f=$GW/${leg}_s$seed
	echo "[q295] $(date '+%H:%M') $leg leg: $n finished, chunk seed $seed, $pairs pairs"
	guard; t=$(date +%s)
	nice -n 5 "$FC" "${cap[@]}" "${e2[@]}" \
		-openings file=$O/openings_uho.epd format=epd order=random -repeat -concurrency 3 -recover -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10 \
		-srand $seed -rounds $pairs -games 2 -pgnout file=$f.pgn notation=san nodes=true append=false > $f.log 2>&1
	kill $GUARD 2>/dev/null
	case $leg in long) T_LONG=$(( T_LONG + $(date +%s) - t )); harvest long_cap; harvest long_cnt ;; short) T_SHORT=$(( T_SHORT + $(date +%s) - t )); harvest short_cap ;; esac
	echo "[q295] $(date '+%H:%M') $leg s$seed: $(grep -E '^Games:' $f.log | tail -1) · warnings $(grep -c 'have option' $f.log) · disconnects/stalls $(grep -ciE 'disconnect|stall|not responsive' $f.log) · time forfeits $(grep -c 'loses on time' $f.pgn) · unfinished $(grep -c '^\[Result "\*"' $f.pgn)"
	return 0
}
run_leg() { while [ "$(leg_count $1)" -lt "$2" ] && [ "$(date +%s)" -lt "$CUT" ]; do wait_timed "the $1 leg" || continue; stopped "a $1 chunk"; chunk $1 || break; done; }
report() {  # leg, p1
	timeout 900 bash "$R" pyrun selfplay/fastchess_report.py "$GW/$1"_s*.pgn --p1 $2 2>&1 | sed -n '/vs the field/,$p' > "$W/pooled_$1.txt"
	show < "$W/pooled_$1.txt"
	LO=$(grep -oE '\(95% [+-]?[0-9.]+' "$W/pooled_$1.txt" | head -1 | sed 's/(95% //')
	HI=$(grep -oE '… [+-]?[0-9.]+\)' "$W/pooled_$1.txt" | head -1 | sed 's/… //; s/)//')
	Z=$(awk -v l="$LO" -v h="$HI" 'BEGIN { if (l == "" || h == "") print "?"; else printf "%+.2f", ((l + h) / 2) / ((h - l) / 3.92) }')
}

# ── 2 the long leg ───────────────────────────────────────────────────────────────────────────────────────────────────────
echo "[q295] $(date '+%H:%M') LONG leg: cap ($KC) vs cnt ($KN, today's moves), 60+0.6, both counted, to $LONG_N games"
run_leg long $LONG_N
LN=$(leg_count long)
echo "[q295] pooled long leg cap vs cnt ($LN finished; Elo INFORMATION ONLY):"
report long cap; ZL=$Z
echo "[q295] long leg z $ZL (proposal: > −1)"
echo "[q295] TMCNT cap side: $(tmsum "$W/tmcnt_long_cap.txt")"
echo "[q295] TMCNT cnt side: $(tmsum "$W/tmcnt_long_cnt.txt")"
FIRED=$(awk '{ for (i = 2; i <= NF; i++) { split($i, kv, "="); if (kv[1] == "cap_fired" || kv[1] == "cap_would") s += kv[2] } } END { print s + 0 }' "$W"/tmcnt_long_*.txt 2>/dev/null)
if [ "${FIRED:-0}" -eq 0 ]; then
	echo "[q295] ☠️ LIVENESS FAILED: no cap fire and no would-fire in $LN long games ⇒ dormant at 60+0.6 or unwired; knob-audit before reading anything"
else
	echo "[q295] ✅ live: $FIRED fires + would-fires in the long leg"
fi
echo "[q295] registered (long): cap fires 1 … 5 per 1,000 moves; would-fires the same order; < 20% of would-fires change the move; cap side max think below the cnt side's, mean time 0 … −3%"

# ── 3 the short leg ──────────────────────────────────────────────────────────────────────────────────────────────────────
stopped "the short leg"
echo "[q295] $(date '+%H:%M') SHORT leg: cap ($KC, counted) vs gen 7.7, 10+0.1, to $SHORT_N games"
run_leg short $SHORT_N
SN=$(leg_count short)
echo "[q295] pooled short leg cap vs gen 7.7 ($SN finished):"
report short cap; ZS=$Z
if [ "$SN" -lt "$SHORT_N" ]; then VERDICT="INCOMPLETE ($SN of $SHORT_N by the cutoff)"
elif awk -v l="$LO" 'BEGIN { exit !(l != "" && l + 0 > 0) }'; then VERDICT="PASS"
elif awk -v h="$HI" 'BEGIN { exit !(h != "" && h + 0 < 0) }'; then VERDICT="FAIL"
else VERDICT="NEUTRAL"; fi
echo "[q295] REGISTERED short-leg read: $VERDICT (95% $LO … $HI), z $ZS (not harmful if > −1; registered −3 … +3, centre 0)"
echo "[q295] TMCNT cap side (short): $(tmsum "$W/tmcnt_short_cap.txt")"
echo "[q295] registered (short): cap fires 1 … 5 per 1,000 moves; time per move unchanged"
echo "[q295] PROPOSAL for the owner (not hygiene: two constants): shippable if short z > −1 (here $ZS), long z > −1 (here $ZL) and < 20% of would-fires changed the move"

TOT=$(( $(date +%s) - T0 ))
echo "[q295] TIME: gates $(hrs $T_GATES) · long leg $(hrs $T_LONG) · short leg $(hrs $T_SHORT) · held $(hrs $T_WAIT) · total $(hrs $TOT)"
echo "[q295] /tmp/q295 left: $(du -sh "$T" 2>/dev/null | cut -f1)"
echo "[q295] new WSL crash dumps since $START:"
find "$DUMPS" -newermt "$START" -name '*.dmp' 2>/dev/null | show
echo "[q295] $(date) QUEUE 295 DONE"
