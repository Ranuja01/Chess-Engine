#!/bin/bash
# 2026-11-28 evening (owner gaming, #304 held): the s10 test build — s9 + two S5 Stack D pieces, every new knob default 0:
#   SV2_RESEARCH_ADJ (the SF17 / SF18 ±1: a reduced scout that beat the bound is re-searched one ply deeper when it beat the
#   node's best so far by > SV2_DEEPER_MARGIN 240 + SV2_DEEPER_PER_PLY 10 per remaining ply (bit 1), one ply shallower when
#   by < SV2_SHALLOW_MARGIN 45 (bit 2)), and the near-miss rescue profile ([sv2_rescue], counting only, ENABLE_LMR_COUNTERS):
#   of the near-miss re-searches of reduced scouts, how many end above the bound, by miss size / plies lost / move index /
#   remaining depth / history / threat made / threat escaped / PV node. BENCH_PER_POS now prints each position's move and
#   verdict, so two settings' solved sets can be compared (the rescue SET).
# WHEN: no timed game running (refuses, and stops between benches if one starts). LIGHT, for gaming: one compile job at
# nice 19 (build_uci.sh), training and benches at concurrency 1, nice 10. TIMES ARE NOT READABLE while the owner games —
# node counts and solved sets are deterministic; time reads are redone on a quiet box.
# Output: build_uci/chess_engine_uci_s10pgo (PGO as g78: gen build, 8 training games at st=0.25, use build). Production,
# g78pgo and s9pgo are not touched.
# GATES (s10pgo usable only if all pass): default == g78pgo == 249 / 36,084,605; game12 d10 == g78pgo; v1 250 / 35,310,775-778;
#   the gen 7.7 knobs == 254 / 35,922,538; counters on == counters off (nodes), and s10's [sv2_lmr] / [sv2_verify] lines ==
#   g78pgo's (the profile changed no existing counter); B and D1 == their s9 / g78 reads (254 / 29,326,311 and
#   249 / 30,286,532); SV2_RESEARCH_ADJ=1, =2, =3 ≠ default (live).
# REGISTERED before any run (guesses; misses are recorded, not explained away):
#   - SV2_RESEARCH_ADJ=1 (deeper): WAC nodes +0 … +10%, solved 247-253; deeper fires on 5-30% of full re-searches.
#   - SV2_RESEARCH_ADJ=2 (shallower): WAC nodes −8 … 0%, solved 245-251; most shallower cases are SKIPPED (a 1-ply reduction).
#   - SV2_RESEARCH_ADJ=3: WAC nodes −5 … +6%, solved 246-252.
#   - Rescue profile (default, WAC d10): rescued / verified 2-10%; ≥ 60% of rescues miss by < 500 (half a pawn) while < 35%
#     of all verifies do (⇒ a narrow margin keeps most of the protection); the rescue rate falls with move index.
#   - Rescue SET (default vs VERIFY_MARGIN=0, WAC): solved by default and missed without the rule 8-14 positions; the reverse
#     2-8 (net 6 = 249 − 243). game12: default 9/12, A0 7/12 ⇒ at least 2 rescued.
# Stop: touch /mnt/e/chess_data/build_s10.stop (checked before the build and between benches).
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
P=/mnt/e/chess_data/pgo_s10
W=/mnt/e/chess_data/build_s10
T=/tmp/build_s10
G=/mnt/e/chess_data/sv2_speed/game12.txt
G78="$ND/build_uci/chess_engine_uci_g78pgo"
NEW="$ND/build_uci/chess_engine_uci_s10pgo"
STOP=/mnt/e/chess_data/build_s10.stop
ALLOFF="SV2_FUT_BOUND=0,ROOT_M0_CUT=0,DECAY_FIX=0,QPREC_FIX=0,HYG_FIX=0,PS_SCOUT_FIX=0,PS_TT_PROBE_FIX=0,PS_TT_FLAG_FIX=0,PV_FIX=0,TM_ITER_CAP=0,TM_ITER_FLOOR=0"
B="LMR_RED_CAP=2,VERIFY_MARGIN=0"
D1="LMR_PRODUCT_DIV=1024,VERIFY_MARGIN=0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
mkdir -p "$W" "$T"; rm -f "$STOP"
show() { sed "s/^/[s10]   /"; }
timed_running() { pgrep -f '[f]astchess.*tc=[0-9]' >/dev/null; }
guard() { timed_running && { echo "[s10] ☠️ a timed game started — BUILD S10 STOPPED before $1"; exit 1; }; [ -e "$STOP" ] && { echo "[s10] stop file — BUILD S10 STOPPED before $1"; exit 0; }; }
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | nice -n 10 "$1" 2>&1 | grep -oE 'solved [0-9]+/300 nodes [0-9]+ time [0-9]+|mismatch.*' | head -1; }
gfp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf "%s\nbench $G 10\nquit\n" "$k" | nice -n 10 "$1" 2>&1 | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+|mismatch.*' | head -1; }
sn() { echo "$1" | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+'; }
pct() { awk -v a="$(echo "$1" | grep -oE 'nodes [0-9]+' | grep -oE '[0-9]+')" -v b="$(echo "$2" | grep -oE 'nodes [0-9]+' | grep -oE '[0-9]+')" 'BEGIN { if (a == "" || b == "" || b == 0) print "?"; else printf "%+.2f%%", 100 * (a - b) / b }'; }
# One counted bench: Debug + counters + per-position lines into $T/<tag>_<suite>.txt; prints the summary line.
cb() {  # binary, tag, suite (wac | g12), knobs (may be empty)
	local k="ENABLE_LMR_COUNTERS=1${4:+,$4}" f="$T/$2_$3.txt" cmd="bench"
	[ "$3" = g12 ] && cmd="bench $G 10"
	printf 'setoption name Debug value true\nsetoption name Knobs value %s\n%s\nquit\n' "$k" "$cmd" | BENCH_PER_POS=1 nice -n 10 "$1" > "$f" 2>&1
	grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+( time [0-9]+)?' "$f" | tail -1
}
last() { grep -E "^\[$2\]" "$1" | tail -1; }
# positions where run a is ok and run b misses: "pos (a's move / b's move)"
okmiss() { join -j1 <(grep -oE 'bench pos [0-9]+ nodes [0-9]+ move [a-z0-9]+ (ok|miss)' "$1" | awk '{ print $3, $7, $8 }' | sort -k1,1) \
	<(grep -oE 'bench pos [0-9]+ nodes [0-9]+ move [a-z0-9]+ (ok|miss)' "$2" | awk '{ print $3, $7, $8 }' | sort -k1,1) \
	| awk '$3 == "ok" && $5 == "miss" { printf "%s%s (%s / %s)", (n++ ? ", " : ""), $1, $2, $4 } END { if (!n) printf "none"; printf " [%d]", n }'; }

echo "[s10] $(date '+%Y-%m-%d %H:%M:%S') start"
timed_running && { echo "[s10] ☠️ a timed game is running — BUILD S10 NOT RUN"; exit 1; }
[ -e "$STOP" ] && { echo "[s10] stop file — BUILD S10 NOT RUN"; exit 0; }
T0=$(date +%s)
# SKIP_BUILD=1: reuse the s10pgo already built (the 17:27 build; the sources have not changed since) and rerun the reads.
if [ "${SKIP_BUILD:-0}" = 1 ] && [ -x "$NEW" ]; then
	echo "[s10] SKIP_BUILD: reusing $(basename "$NEW") ($(date -r "$NEW" '+%m-%d %H:%M'))"
else
rm -rf "$P"; mkdir -p "$P"
if OUT=chess_engine_uci_s10gen PGO=gen PGO_DIR=$P bash selfplay/build_uci.sh > "$W/gen.out" 2>&1; then
	guard "the PGO training"
	nice -n 10 "$FC" -engine cmd="$ND/build_uci/chess_engine_uci_s10gen" name=a option.OwnBook=false st=0.25 \
		-engine cmd="$ND/build_uci/chess_engine_uci_s10gen" name=b option.OwnBook=false st=0.25 \
		-openings file=$O/openings_uho.epd format=epd order=random -srand 780 -rounds 4 -games 2 -concurrency 1 > "$W/train.log" 2>&1
	OUT=chess_engine_uci_s10pgo PGO=use PGO_DIR=$P bash selfplay/build_uci.sh > "$W/use.out" 2>&1 \
		|| { echo "[s10] ☠️ PGO use build failed — BUILD S10 FAILED"; grep -iE 'error' "$W/use.out" | head -12 | show; exit 1; }
else
	echo "[s10] ☠️ PGO gen build failed — BUILD S10 FAILED"; grep -iE 'error' "$W/gen.out" | head -12 | show; exit 1
fi
echo "[s10] $(date '+%H:%M') build done ($(( ($(date +%s) - T0) / 60 )) min) — the sources are free to edit"
fi

# ── gates ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
guard "the gates"
a=$(fp "$NEW" ""); b=$(fp "$G78" ""); D=$(sn "$a")
v1=$(printf 'setoption name EvalArm value 0\nbench\nquit\n' | nice -n 10 "$NEW" 2>/dev/null | grep -oE 'solved [0-9]+/300 nodes [0-9]+')
ga=$(gfp "$NEW" ""); gb=$(gfp "$G78" "")
off=$(sn "$(fp "$NEW" "$ALLOFF")")
guard "the counter gate"
c10=$(sn "$(cb "$NEW" def wac "")"); c78=$(sn "$(cb "$G78" g78 wac "")")
same_ctr=1
for tag in sv2_lmr sv2_verify; do [ "$(last "$T/def_wac.txt" $tag)" = "$(last "$T/g78_wac.txt" $tag)" ] && [ -n "$(last "$T/def_wac.txt" $tag)" ] || same_ctr=0; done
guard "the arm gates"
rb=$(sn "$(fp "$NEW" "$B")"); rd=$(sn "$(fp "$NEW" "$D1")")
j1=$(sn "$(fp "$NEW" SV2_RESEARCH_ADJ=1)"); j2=$(sn "$(fp "$NEW" SV2_RESEARCH_ADJ=2)"); j3=$(sn "$(fp "$NEW" SV2_RESEARCH_ADJ=3)")
echo "[s10] default s10 [$a] · g78pgo [$b] (== 249 / 36084605) · v1 [$v1] · game12 s10 [$ga] == g78 [$gb] · gen 7.7 knobs [$off] (254 / 35922538)"
echo "[s10] counters on: s10 [$c10] · g78 [$c78] (both == default) · s10's [sv2_lmr] / [sv2_verify] == g78's: $([ $same_ctr = 1 ] && echo yes || echo NO)"
echo "[s10] B [$rb] (== solved 254/300 nodes 29326311) · D1 [$rd] (== solved 249/300 nodes 30286532)"
echo "[s10] SV2_RESEARCH_ADJ=1 [$j1] · =2 [$j2] · =3 [$j3] (each must differ from default)"
OK=1
[ "$D" = "solved 249/300 nodes 36084605" ] && [ "$(sn "$b")" = "$D" ] && echo "$v1" | grep -qE 'solved 250/300 nodes 3531077[5-8]' \
	&& [ -n "$ga" ] && [ "$ga" = "$gb" ] && [ "$off" = "solved 254/300 nodes 35922538" ] && [ "$c10" = "$D" ] && [ "$c78" = "$D" ] \
	&& [ $same_ctr = 1 ] && [ "$rb" = "solved 254/300 nodes 29326311" ] && [ "$rd" = "solved 249/300 nodes 30286532" ] \
	&& [ -n "$j1" ] && [ "$j1" != "$D" ] && [ -n "$j2" ] && [ "$j2" != "$D" ] && [ -n "$j3" ] && [ "$j3" != "$D" ] || OK=0
if [ "$OK" = 1 ]; then echo "[s10] ✅ every s10pgo gate passed — s10pgo usable"; else echo "[s10] ☠️ an s10pgo gate failed — s10pgo NOT usable"; exit 1; fi

# ── the rescue profile and the rescue set (default vs VERIFY_MARGIN=0), WAC and game12 at d10 ─────────────────────────────
guard "the rescue reads"
echo "[s10] default WAC d10 counters:"
for tag in sv2_lmr sv2_verify sv2_rescue; do last "$T/def_wac.txt" $tag | show; done
cb "$NEW" def g12 "" > /dev/null; cb "$NEW" a0 wac VERIFY_MARGIN=0 > /dev/null; cb "$NEW" a0 g12 VERIFY_MARGIN=0 > /dev/null
echo "[s10] default game12 d10 counters:"; last "$T/def_g12.txt" sv2_rescue | show
echo "[s10] rescue set WAC: default ok, VERIFY_MARGIN=0 misses: $(okmiss "$T/def_wac.txt" "$T/a0_wac.txt")"
echo "[s10]                 VERIFY_MARGIN=0 ok, default misses: $(okmiss "$T/a0_wac.txt" "$T/def_wac.txt")"
echo "[s10] rescue set game12: default ok, VERIFY_MARGIN=0 misses: $(okmiss "$T/def_g12.txt" "$T/a0_g12.txt") · the reverse: $(okmiss "$T/a0_g12.txt" "$T/def_g12.txt")"

# ── the ±1 re-search at fixed depth, on default, B and D1 (registered in the header) ───────────────────────────────────────
echo "[s10] fixed depth vs default [$a] (WAC · nodes % · game12 · [sv2_resadj]):"
for arm in "" "$B" "$D1"; do
	for adj in 0 1 2 3; do
		[ -z "$arm" ] && [ $adj = 0 ] && continue
		guard "an ADJ read"
		k="${arm:+$arm,}SV2_RESEARCH_ADJ=$adj"; [ $adj = 0 ] && k="$arm"
		tag=$(echo "$k" | tr -c 'A-Za-z0-9' '_')
		r=$(cb "$NEW" "$tag" wac "$k"); g=$(sn "$(cb "$NEW" "$tag" g12 "$k")")
		echo "[s10]   $k: WAC [$r] ($(pct "$r" "$a")) · game12 [$g] · $(last "$T/${tag}_wac.txt" sv2_resadj)"
		[ $adj = 0 ] && echo "[s10]     vs default, solved by default only: $(okmiss "$T/def_wac.txt" "$T/${tag}_wac.txt") · by $k only: $(okmiss "$T/${tag}_wac.txt" "$T/def_wac.txt")"
	done
done
cp "$T"/*.txt "$W/" 2>/dev/null
echo "[s10] $(date) BUILD S10 DONE ($(( ($(date +%s) - T0) / 60 )) min)"
