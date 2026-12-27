#!/bin/bash
# 2026-12-27, queue #368: INSTALL THE 16-BYTE TT ENTRY (branch tt-pack), a speed change that plays the same moves, so the engine stays gen 7.15.
# NOT SELF-CHAINING: launched by hand, only after the owner's yes. It waits for a quiet box.
# Evidence (#365b): every node count, move and verdict equal on four sets at depth 10; time of the searches alone 0.991 of gen 7.15 with one
# copy running (faster in 6 of 8 rounds) and 0.943 with three at once (4 of 4). What installs is the very binary that was timed there.
#  1  Gates, fixed depth: the bench; the switches off = gen 7.14; game12 and eg60 equal to production; the id line.
#  2  Warm tables: #365b cleared every table before each position, a game does not. 20 games of the engine against itself at 100,000 nodes
#     a move must be the same games, move for move, with the old and with the new binary. A second run of the old one shows that the games repeat.
#  3  Smoke match, new vs old, 40 games at 10+0.1, clean or no install.   4  Install; the old build stays as chess_engine_uci_g715.
#  5  The Cython module (the UI, the diagnostics): the four changed sources go into the main tree if it still holds the files they were
#     branched from, then it is built and checked. The commit is made by hand afterwards.
# HOLDS: gaming.pause or q368.pause before each stage. Stop: touch /mnt/e/chess_data/q368.stop. Resume by relaunching.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
R="$ND/selfplay/overnight_runner.sh"
FC=/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess
O=/mnt/e/chess_data/fastchess
SETS=/mnt/e/chess_data/sv2_speed
PROD="$ND/build_uci/chess_engine_uci"
OLD="$ND/build_uci/chess_engine_uci_g715"
NEW="$ND/build_uci/chess_engine_uci_g715tt"
SRC=/mnt/e/chess_data/q365b/pack            # the frozen sources of branch tt-pack
TIMED=$SRC/build_uci/engine                 # the binary #365b timed
FILES="cache_management.h search_engine.cpp search_v2.cpp uci_main.cpp"
FORK=/mnt/e/chess_data/q368/src_base        # those files as they were in 8a88dbe, the commit tt-pack was branched from
W=/mnt/e/chess_data/q368
STOP=$W.stop; PAUSE=$W.pause; GPAUSE=/mnt/e/chess_data/gaming.pause
FP="solved 253/300 nodes 18832674"
G714FP="solved 250/300 nodes 20978963"
OFF="CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ND" || exit 1
rm -f "$STOP"; mkdir -p "$W"
say() { echo "[q368] $(date '+%m-%d %H:%M:%S') $*"; }
show() { sed "s/^/[q368]   /"; }
stopped() { [ -e "$STOP" ] && { say "stop file before $1 — QUEUE 368 DONE (relaunch to resume)"; exit 0; }; }
abort() { say "☠️ $* — QUEUE 368 ABORTED"; exit 1; }
timed_ok() { [ ! -e "$PAUSE" ] && [ ! -e "$GPAUSE" ]; }
quiet_wait() { local held=0; until timed_ok; do stopped "$1"; [ $held = 0 ] && say "held before $1"; held=1; sleep 30; done; [ $held = 1 ] && say "hold lifted"; return 0; }
busy() { pgrep -f "[f]astchess-linux-x86-64/fastchess" >/dev/null || pgrep -f "[u]ci_ladder.py|[b]uild_uci.sh|[s]psa_uci.py|[_]queue_36[0-7]" >/dev/null; }
finished() { local c; c=$(grep -cE '^\[Result "(1-0|0-1|1/2-1/2)"\]' "$1" 2>/dev/null); echo "${c:-0}"; }
guard() { ( until ! timed_ok; do sleep 15; done; pkill -INT -f "[f]astchess-linux-x86-64/fastchess" && say "guard: games interrupted by a hold" ) & GUARD=$!; }
BOOK="-openings file=$O/openings_uho.epd format=epd order=random -repeat"
ADJ="-resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10"

say "waiting for a quiet box"
q=0; while [ $q -lt 3 ]; do stopped "the start"; if busy; then q=0; else q=$((q + 1)); fi; sleep 10; done
say "start"
INSTALLED=0
if [ -e "$NEW" ] && cmp -s "$PROD" "$NEW"; then
	INSTALLED=1; say "production is already the new build (a relaunch after the install): stages 1-4 are skipped"
else
	cmp -s "$PROD" "$OLD" || abort "production is not gen 7.15 as installed on 12-24"
	cp "$TIMED" "$NEW" && cmp -s "$TIMED" "$NEW" || abort "the new binary could not be copied to build_uci"
fi

if [ $INSTALLED = 0 ]; then
# ── 1 gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the gates"; stopped "the gates"
fpx() {  # label, binary, uci line before the bench, bench arguments
	printf '%s\nbench%s\nquit\n' "${3:-isready}" "$4" | nice -n 10 "$2" 2>/dev/null | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' | head -1 > "$W/g_$1"
}
export -f fpx; export W
printf '%s\n' "new|$NEW||" "new14|$NEW|setoption name Knobs value $OFF|" "g12new|$NEW|| $SETS/game12.txt 10" "g12old|$OLD|| $SETS/game12.txt 10" \
	"egnew|$NEW|| $SETS/eg60.txt 10" "egold|$OLD|| $SETS/eg60.txt 10" |
	xargs -d '\n' -P 6 -I{} bash -c 'IFS="|" read -r l b o t <<< "$1"; fpx "$l" "$b" "$o" "$t"' _ {}
g() { cat "$W/g_$1" 2>/dev/null; }
say "new [$(g new)] · switches off [$(g new14)] · game12 new [$(g g12new)] old [$(g g12old)] · eg60 new [$(g egnew)] old [$(g egold)]"
[ "$(g new)" = "$FP" ] || abort "the new build does not give gen 7.15's bench"
[ "$(g new14)" = "$G714FP" ] || abort "the switches off do not restore gen 7.14"
for p in g12 eg; do [ -n "$(g ${p}new)" ] && [ "$(g ${p}new)" = "$(g ${p}old)" ] || abort "the $p set differs from production"; done
n=$(printf 'uci\nquit\n' | "$NEW" 2>/dev/null | grep '^id name'); o=$(printf 'uci\nquit\n' | "$OLD" 2>/dev/null | grep '^id name')
[ -n "$n" ] && [ "$n" = "$o" ] || abort "the id line is [$n], production says [$o]"

# ── 2 the same games from warm tables ────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the identity games"; stopped "the identity games"
same_games() {  # label, binary
	rm -f "$W/id_$1.pgn"
	nice -n 5 "$FC" -engine "cmd=$2" name=a option.OwnBook=false nodes=100000 -engine "cmd=$2" name=b option.OwnBook=false nodes=100000 -each tc=inf \
		$BOOK -concurrency 1 $ADJ -srand 368 -rounds 10 -games 2 -pgnout file=$W/id_$1.pgn notation=san append=false > "$W/id_$1.log" 2>&1
	# the moves and results only: tags and comments hold dates and times
	grep -v '^\[' "$W/id_$1.pgn" | tr '\n' ' ' | sed 's/{[^}]*}//g' | tr -s ' ' '\n' > "$W/id_$1.txt"
}
same_games old1 "$OLD" & p1=$!; same_games old2 "$OLD" & p2=$!; same_games new "$NEW" & p3=$!; wait $p1 $p2 $p3
for a in old1 old2 new; do [ "$(finished "$W/id_$a.pgn")" = 20 ] || abort "the identity games of $a did not finish ($(finished "$W/id_$a.pgn") of 20)"; done
cmp -s "$W/id_old1.txt" "$W/id_old2.txt" || abort "the old build does not repeat its own games: this check cannot judge"
cmp -s "$W/id_old1.txt" "$W/id_new.txt" || abort "with warm tables the new build plays other moves"
say "20 games at 100,000 nodes a move: the same games, move for move ($(wc -l < "$W/id_new.txt") tokens), old twice and new"

# ── 3 smoke match ────────────────────────────────────────────────────────────────────────────────────────────────────────
while :; do
	quiet_wait "the smoke match"; stopped "the smoke match"
	rm -f "$W/smoke.pgn"; guard
	nice -n 5 "$FC" -engine "cmd=$NEW" name=new option.OwnBook=false tc=10+0.1 timemargin=250 -engine "cmd=$OLD" name=old option.OwnBook=false tc=10+0.1 timemargin=250 \
		$BOOK -concurrency 3 -recover $ADJ -srand 369 -rounds 20 -games 2 -pgnout file=$W/smoke.pgn notation=san nodes=true append=false > "$W/smoke.log" 2>&1
	kill $GUARD 2>/dev/null
	timed_ok && break
done
n=$(finished "$W/smoke.pgn"); wn=$(grep -c 'have option' "$W/smoke.log")
ds=$(grep -ciE 'disconnect|stall|not responsive' "$W/smoke.log"); tf=$(grep -c 'loses on time' "$W/smoke.pgn")
say "smoke: $(grep -E '^Games:' "$W/smoke.log" | tail -1) · finished $n · warnings $wn · disconnects/stalls $ds · time forfeits $tf (40 games say nothing about strength)"
timeout 600 bash "$R" pyrun selfplay/fastchess_report.py "$W/smoke.pgn" --p1 new 2>&1 | sed -n '/per engine/,$p' | show
[ "$n" = 40 ] && [ "$wn" = 0 ] && [ "$ds" = 0 ] && [ "$tf" = 0 ] || abort "the smoke match was not clean — NOT INSTALLED"

# ── 4 install ────────────────────────────────────────────────────────────────────────────────────────────────────────────
quiet_wait "the install"; stopped "the install"
cp "$NEW" "$PROD.new" && cmp -s "$NEW" "$PROD.new" || { rm -f "$PROD.new"; abort "the copy failed — NOT INSTALLED"; }
mv -f "$PROD.new" "$PROD" || { rm -f "$PROD.new"; abort "production is in use and could not be replaced — NOT INSTALLED"; }
f=$(printf 'bench\nquit\n' | "$PROD" 2>/dev/null | grep -oE 'solved [0-9]+/[0-9]+ nodes [0-9]+' | head -1)
if cmp -s "$PROD" "$NEW" && [ "$f" = "$FP" ]; then
	say "INSTALLED: production == chess_engine_uci_g715tt (gen 7.15, 16-byte TT entry), bench [$f]; backup chess_engine_uci_g715"
else
	cp "$OLD" "$PROD"; abort "the installed copy failed its check [$f] — the old build was put back"
fi
fi

# ── 5 the Cython module ──────────────────────────────────────────────────────────────────────────────────────────────────
if [ ! -e "$W/so_ok" ]; then
	quiet_wait "the Cython module"; stopped "the Cython module"
	same=1
	for x in $FILES; do
		diff -q --strip-trailing-cr "$FORK/$x" "$x" >/dev/null || cmp -s "$x" "$SRC/$x" || { same=0; say "☠️ $x in the main tree is not the version tt-pack was branched from"; }
	done
	[ $same = 1 ] || abort "the build is installed, but the Cython module was not rebuilt (the UI still has the old entry, with the same moves): by hand"
	for x in $FILES; do cp "$SRC/$x" "$x"; done
	timeout 1800 bash "$R" build > "$W/b_so.out" 2>&1; SO=$?
	timeout 1800 bash "$R" wac q368_so V2_PRESET=shipped > "$W/wac_so.out" 2>&1
	say "the Cython module (rc $SO), WAC (want $FP): $(grep -E '^SOLVED|^NODES' "$W/wac_so.out" | tr '\n' ' ')"
	s=${FP#solved }; s=${s%% nodes*}
	[ $SO = 0 ] && grep -q "Solved $s" "$W/wac_so.out" && grep -q "NODES: ${FP##* }" "$W/wac_so.out" || abort "the build is installed, but the Cython module is not gen 7.15 (the UI): fix by hand"
	touch "$W/so_ok"
fi
say "new WSL crash dumps today:"; find /mnt/c/Users/Kumodth/AppData/Local/Temp/wsl-crashes -newermt "$(date +%F)" -name '*.dmp' 2>/dev/null | show
say "$(date) QUEUE 368 DONE"
