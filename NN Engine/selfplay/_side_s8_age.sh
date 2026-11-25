#!/bin/bash
# 2026-11-25 00:45: the S2-29 / S2-7 counts in game conditions. _build_s8.sh's replay had ONE process play both sides, and the
# UCI layer clears every cache when the side to move changes between searches (uci_main.cpp cmd_go, g_last_side), so its TT
# never carried an entry from an earlier search (kept_old 0 there is the harness, not the engine). Here cnt8 plays cnt8 through
# fastchess at a fixed depth: each process plays one side of a game, so its TT persists across its own moves, as in a match.
# Fixed depth (not timed) and concurrency 1: light, allowed under the owner's gaming.pause. Holds #295 with q295.pause while it
# runs and removes it at the end (unless it was there before). Each engine's stderr goes to /tmp through a wrapper (no -log:
# memory fastchess-log-engine-breaks-wrapped-engines). Counters are cumulative per process: the last line of each log is summed.
# Settings: default; TT_REPL_FIX=7; PV_FIX=1 (★ stale == 0 and iters_stale == 0 exactly, the fix's self-check in games).
# REGISTERED (from _build_s8.sh): kept_old / kept 10 … 50% at default.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
CNT="$ND/build_uci/chess_engine_uci_cnt8"
T=/tmp/s8age
W=/mnt/e/chess_data/build_s8
HOLD=/mnt/e/chess_data/q295.pause
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -rf "$T"; mkdir -p "$T" "$W"
timed_running() { pgrep -f '[f]astchess.*tc=[0-9]' >/dev/null; }
HAD_HOLD=0; [ -e "$HOLD" ] && HAD_HOLD=1
touch "$HOLD"; sleep 5
timed_running && { echo "[s8age] ☠️ a timed game is running — NOT RUN"; [ "$HAD_HOLD" = 1 ] || rm -f "$HOLD"; exit 1; }
echo "[s8age] $(date '+%Y-%m-%d %H:%M:%S') start (q295.pause set)"
printf '#!/bin/bash\nexec "%s" 2>>"%s/e_$$_$(date +%%s%%N).log"\n' "$CNT" "$T" > "$T/wrap.sh"; chmod +x "$T/wrap.sh"
for k in "" "TT_REPL_FIX=7" "PV_FIX=1"; do
	rm -f "$T"/e_*.log
	kn="FIX_COUNT_LOG=1"; [ -n "$k" ] && kn="$k,FIX_COUNT_LOG=1"
	nice -n 10 "$FC" -engine cmd="$T/wrap.sh" name=a option.OwnBook=false option.Debug=true "option.Knobs=$kn" depth=9 \
		-engine cmd="$T/wrap.sh" name=b option.OwnBook=false option.Debug=true "option.Knobs=$kn" depth=9 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 2961 -rounds 4 -games 2 -concurrency 1 -maxmoves 100 \
		> "$T/m.out" 2>&1
	echo "[s8age] [${k:-default}] $(grep -E '^Games:' "$T/m.out" | tail -1) · processes $(ls "$T"/e_*.log 2>/dev/null | wc -l)"
	for f in "$T"/e_*.log; do grep -E '^TTSCNT' "$f" | tail -1; done | awk '{ for (i = 2; i <= NF; i++) { split($i, kv, "="); s[kv[1]] += kv[2] } }
		END { printf "[s8age]   TTSCNT stores %d same %d kept %d (%.2f%% of same) · near %d (%.1f%%) exact %d (%.1f%%) old %d (%.1f%%) flip %d (%.1f%%)\n",
		      s["stores"], s["same"], s["kept"], 100 * s["kept"] / (s["same"] ? s["same"] : 1), s["kept_near"], 100 * s["kept_near"] / (s["kept"] ? s["kept"] : 1),
		      s["kept_exact"], 100 * s["kept_exact"] / (s["kept"] ? s["kept"] : 1), s["kept_old"], 100 * s["kept_old"] / (s["kept"] ? s["kept"] : 1),
		      s["kept_flip"], 100 * s["kept_flip"] / (s["kept"] ? s["kept"] : 1) }'
	for f in "$T"/e_*.log; do grep -E '^PVCNT' "$f" | tail -1; done | awk '{ for (i = 2; i <= NF; i++) { split($i, kv, "="); s[kv[1]] += kv[2] } }
		END { printf "[s8age]   PVCNT copies %d stale %d (%.1f%%) stale_moves %d · iters %d stale %d (%.1f%%) · pv moves %d clean %d (%.1f%%) · min fail-low writes %d, cut no-writes %d\n",
		      s["copies"], s["stale"], 100 * s["stale"] / (s["copies"] ? s["copies"] : 1), s["stale_moves"], s["iters"], s["iters_stale"],
		      100 * s["iters_stale"] / (s["iters"] ? s["iters"] : 1), s["pv_moves"], s["pv_clean_moves"], 100 * s["pv_clean_moves"] / (s["pv_moves"] ? s["pv_moves"] : 1),
		      s["min_faillow_writes"], s["min_cut_nowrite"] }'
	cp "$T/m.out" "$W/age_${k:-default}.out"
done
[ "$HAD_HOLD" = 1 ] || rm -f "$HOLD"
echo "[s8age] $(date '+%H:%M:%S') q295.pause $([ "$HAD_HOLD" = 1 ] && echo left || echo removed) · S8AGE DONE"
