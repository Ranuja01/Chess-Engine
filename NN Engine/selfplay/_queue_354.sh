#!/bin/bash
# 2026-12-17 (written ~11:30 on the owner's request for "all the final numbers" of gen 7.13), queue #354: THE PROGRESS CARD.
# Every milestone production binary since gen 6 (and v1 on gen 7.13's binary) on the same box, the same session and one
# pinned core, so time to depth, nodes, EBF and nps compare directly instead of across months:
#   A  the 300-position WAC bench at depth 10 (the v1 and gen 4 fingerprint test), 3 rounds with the order rotated
#   B  time-to-depth curve: the first 60 bench positions at depths 8, 10 and 12, one round
#   C  STS300 and the full 15-theme STS at depth 10 for gen 7.13 (Cython, deterministic; v1 1796 / 8746 and gen 4
#      2115 / 9727 are on record from the same command)
# It pauses #353 through #353's own pause file (its guard interrupts the running chunk; finished games are kept) and
# releases it at the end. Holds: gaming.pause or q354.pause hold the timed parts. Stop: touch /mnt/e/chess_data/q354.stop.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
B="$ND/build_uci"
W=/mnt/e/chess_data/q354
P353=/mnt/e/chess_data/q353.pause
PAUSE=/mnt/e/chess_data/q354.pause
GPAUSE=/mnt/e/chess_data/gaming.pause
STOP=/mnt/e/chess_data/q354.stop
CORE=5
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
say() { echo "[q354] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q354]   /"; }
release() { rm -f "$P353"; say "#353 released"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1"; release; say "QUEUE 354 DONE"; exit 0; }; }
quiet_wait() { local held=0; while [ -e "$PAUSE" ] || [ -e "$GPAUSE" ]; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[s]ts_test|[t]actical_test|[b]uild_uci.sh|[s]psa_uci.py" >/dev/null; }

# label | binary | knobs (the binary's own default when empty; v1 = EvalArm 0)
ARMS=(
	"v1|chess_engine_uci_g713pgo|EVALARM0"
	"gen 6|chess_engine_uci_g6pgo|"
	"gen 6.5|chess_engine_uci_g65pgo|"
	"gen 7|chess_engine_uci_g7pgo|"
	"gen 7.5|chess_engine_uci_g75pgo|"
	"gen 7.9|chess_engine_uci_g79pgo|"
	"gen 7.11|chess_engine_uci_g711pgo|"
	"gen 7.12|chess_engine_uci_g712pgo|"
	"gen 7.13|chess_engine_uci_g713pgo|"
)
benchcmd() {  # arm spec, bench arguments → the bench's info lines (pinned)
	local bin kn pre=""
	bin=$(echo "$1" | cut -d'|' -f2); kn=$(echo "$1" | cut -d'|' -f3)
	[ "$kn" = "EVALARM0" ] && pre="setoption name EvalArm value 0"
	printf '%s\nbench %s\nquit\n' "$pre" "$2" | timeout 900 taskset -c $CORE "$B/$bin" 2>&1 | grep -iE 'solved|ebf'
}

say "start; waiting for #353's next chunk to finish (at most 40 min), then pausing it"
c0=$(grep -cE '^\[q353\] .* (nb[0-9]) s[0-9]+: Games' /mnt/e/chess_data/q353.log); t=$(date +%s)
until [ "$(grep -cE '^\[q353\] .* (nb[0-9]) s[0-9]+: Games' /mnt/e/chess_data/q353.log)" -gt "$c0" ] || [ $(( $(date +%s) - t )) -gt 2400 ]; do stopped "the start"; sleep 2; done
touch "$P353"; say "#353 paused (a chunk that had just started is interrupted; its finished games are kept)"
until ! pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null; do sleep 5; done
sleep 10
until ! busy; do stopped "the start (busy)"; sleep 30; done
say "box quiet"

# ── A: the full bench at depth 10, 3 rounds rotating ──────────────────────────────────────────────────────────────────────
N=${#ARMS[@]}
for r in 1 2 3; do
	quiet_wait "bench round $r"; stopped "bench round $r"
	for i in $(seq 0 $((N - 1))); do
		case $r in 1) j=$i ;; 2) j=$((N - 1 - i)) ;; 3) j=$(((i + N / 2) % N)) ;; esac
		a=${ARMS[$j]}; lab=${a%%|*}
		out=$(benchcmd "$a" "")
		echo "r$r|$lab|$(echo "$out" | tr '\n' ' ')" >> "$W/bench_d10.txt"
		say "r$r $lab: $(echo "$out" | tr '\n' ' ')"
	done
done

# ── B: time to depth on the first 60 positions ───────────────────────────────────────────────────────────────────────────
{ sed -n '1,/^[^#]/p' diagnostics/suites/wac_uci.txt | grep '^#'; grep -v '^#' diagnostics/suites/wac_uci.txt | grep '|' | head -n 60; } > "$W/wac60.txt"
say "time to depth: $(grep -c '|' "$W/wac60.txt") positions at depths 8, 10, 12"
for d in 8 10 12; do
	quiet_wait "depth $d"; stopped "depth $d"
	for a in "${ARMS[@]}"; do
		lab=${a%%|*}
		out=$(benchcmd "$a" "$W/wac60.txt $d")
		echo "d$d|$lab|$(echo "$out" | tr '\n' ' ')" >> "$W/ttd.txt"
		say "d$d $lab: $(echo "$out" | tr '\n' ' ')"
	done
done

# ── C: STS at depth 10 for gen 7.13 (Cython, deterministic) ──────────────────────────────────────────────────────────────
stopped "STS"
say "STS300 d10 gen 7.13: $(bash "$R" sts q354_g713 V2_PRESET=shipped 2>&1 | tail -1)"
say "STS full 15 themes d10 gen 7.13:"; bash "$R" sts_full q354_g713full V2_PRESET=shipped 2>&1 | show

release
echo "[q354] $(date) QUEUE 354 DONE"
