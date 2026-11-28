#!/bin/bash
# 2026-11-28 evening (owner gaming, #304 held): the near-miss rule's NARROW-MARGIN form at fixed depth on s10pgo, from the
# rescue profile (build_s10b.log: of 2,406,904 near-miss re-searches on WAC d10 only 1,029 end above the bound; 81% of those
# miss by < 1 pawn, where 16% of the re-searches are). VERIFY_MARGIN 500 / 1000 / 2000 / 4000 against today's 16000 and 0:
# solved, nodes, near-miss nodes, rescues, and how many of the rescue set (WAC 11 + game12 3 positions solved with the rule
# and missed without it; and the 5 + 1 the other way) each margin keeps.
# LIGHT: benches one at a time at nice 10; stops if a timed game starts. Node counts and sets are exact; times are not
# readable while the owner games.
# REGISTERED before the run (guesses): margin 1000 keeps 7-11 of the WAC 11 and 2-3 of the game12 3 at nodes −15 … −30%;
# 2000 keeps 9-11 / 3 at −10 … −22%; 500 keeps 4-9 / 1-3 at −20 … −35%; solved within 243-252 for every margin.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
NEW="$ND/build_uci/chess_engine_uci_s10pgo"
G=/mnt/e/chess_data/sv2_speed/game12.txt
T=/tmp/build_s10
W=/mnt/e/chess_data/build_s10
cd "$ND" || exit 1
timed_running() { pgrep -f '[f]astchess.*tc=[0-9]' >/dev/null; }
cb() {  # tag, suite (wac | g12), knobs
	local k="ENABLE_LMR_COUNTERS=1${3:+,$3}" f="$T/$1_$2.txt" cmd="bench"
	[ "$2" = g12 ] && cmd="bench $G 10"
	printf 'setoption name Debug value true\nsetoption name Knobs value %s\n%s\nquit\n' "$k" "$cmd" | BENCH_PER_POS=1 nice -n 10 "$NEW" > "$f" 2>&1
	grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$f" | tail -1
}
okset() { grep -oE 'bench pos [0-9]+ nodes [0-9]+ move [a-z0-9]+ ok' "$1" | awk '{ print $3 }'; }
keeps() { local f="$1"; shift; local n=0; for p in "$@"; do okset "$f" | grep -qx "$p" && n=$((n + 1)); done; echo "$n/$#"; }
vn() { grep -E '^\[sv2_verify\]' "$1" | tail -1 | grep -oE 'nodes_opp/root=[0-9]+/[0-9]+' | grep -oE '[0-9]+/[0-9]+' | awk -F/ '{ print $1 + $2 }'; }
res() { grep -E '^\[sv2_rescue\]' "$1" | tail -1 | grep -oE 'verified=[0-9]+ rescued=[0-9]+'; }
nodes() { echo "$1" | grep -oE 'nodes [0-9]+' | grep -oE '[0-9]+'; }
WAC_R="120 18 204 208 214 22 231 256 284 81 82"; WAC_X="125 189 210 248 90"; G12_R="12 3 6"; G12_X="8"
echo "[mg] $(date '+%Y-%m-%d %H:%M:%S') start"
timed_running && { echo "[mg] ☠️ a timed game is running — NOT RUN"; exit 1; }
base=$(nodes "$(grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' "$T/def_wac.txt" | tail -1)")
for m in 500 1000 2000 4000; do
	timed_running && { echo "[mg] ☠️ a timed game started — STOPPED before margin $m"; exit 1; }
	w=$(cb vm$m wac VERIFY_MARGIN=$m); g=$(cb vm$m g12 VERIFY_MARGIN=$m)
	echo "[mg] VERIFY_MARGIN=$m: WAC [$w] ($(awk -v a="$(nodes "$w")" -v b="$base" 'BEGIN { printf "%+.2f%%", 100 * (a - b) / b }')) · near-miss nodes $(vn "$T/vm${m}_wac.txt") (default $(vn "$T/def_wac.txt")) · $(res "$T/vm${m}_wac.txt")"
	echo "[mg]   keeps WAC rescues $(keeps "$T/vm${m}_wac.txt" $WAC_R), WAC reverse set solved $(keeps "$T/vm${m}_wac.txt" $WAC_X) · game12 [$g] keeps $(keeps "$T/vm${m}_g12.txt" $G12_R), reverse $(keeps "$T/vm${m}_g12.txt" $G12_X)"
done
cp "$T"/vm*.txt "$W/" 2>/dev/null
echo "[mg] $(date) MARGINS DONE"
