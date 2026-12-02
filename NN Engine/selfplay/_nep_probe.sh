#!/bin/bash
# S4 option 0 (S4-NODE-EVAL-AUDIT-2026-11-13.md §7): build the node-entry-eval probe (-DSV2_NODE_EVAL_PROBE), check it benches
# the production fingerprints (gen 7.10, and S2d with LMR_FRAC=2), and print its counters. Fixed work: pause any timed queue first.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
cd "$ND" || exit 1
OUT=chess_engine_uci_nep EXTRA_FLAGS='-DSV2_NODE_EVAL_PROBE' bash selfplay/build_uci.sh | tail -3 || exit 1
B="$ND/build_uci/chess_engine_uci_nep"
run() { local k=""; [ -n "$1" ] && k="setoption name Knobs value $1"; printf '%s\nbench\nquit\n' "$k" | "$B" 2>&1 | grep -E 'bench: solved|nep ' | sed 's/^info string //'; }
echo "[nep] gen 7.10 (want solved 254/300 nodes 29326268):"; run ""
echo "[nep] S2d LMR_FRAC=2 (want solved 250/300 nodes 24923117):"; run "LMR_FRAC=2"
