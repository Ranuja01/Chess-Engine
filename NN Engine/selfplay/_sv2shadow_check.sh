#!/bin/bash
# The v2 reduction shadow's build check (sv2_probe.h, -DSV2_SHADOW_LOG): off, the logging build must bench the production
# fingerprint (default and with LMR_FRAC=2); on (SV2_SHADOW_N=64), it must write well-formed labelled lines.
ND="/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/Chess-Engine/NN Engine"
B="$ND/build_uci/chess_engine_uci_sv2shadow"
D=/mnt/e/chess_data/shadow_check
rm -rf $D; mkdir -p $D
fp() { local k=""; [ -n "$2" ] && k="setoption name Knobs value $2"; printf '%s\nbench\nquit\n' "$k" | "$1" 2>&1 | grep -E 'solved [0-9]+/300 nodes [0-9]+|sv2shadow' | sed 's/^info string //'; }
echo "[shchk] off, default:     $(fp "$B" "" | tr '\n' ' ')  (want solved 254/300 nodes 29326268)"
echo "[shchk] off, LMR_FRAC=2:  $(fp "$B" "LMR_FRAC=2" | tr '\n' ' ')  (want solved 250/300 nodes 24923117)"
echo "[shchk] on N=64, S2d:     $(SV2_SHADOW_DIR=$D fp "$B" "LMR_FRAC=2,SV2_SHADOW_N=64" | tr '\n' ' ')"
f=$(ls $D/sv2shadow_*.txt 2>/dev/null | head -1)
echo "[shchk] file $f: $(grep -vc '^#' "$f") lines; header: $(head -1 "$f")"
echo "[shchk] first two:"; grep -v '^#' "$f" | head -2 | cut -c1-260
/home/ranuja/anaconda3/bin/python - "$f" <<'EOF'
import sys, collections
rows = [dict(kv.split("=", 1) for kv in l.split()) for l in open(sys.argv[1]) if not l.startswith("#")]
n = len(rows); lab = sum(int(r["lab"]) for r in rows)
print("[shchk] rows %d, raised %d (%.1f%%), fields per row %s" % (n, lab, 100.0 * lab / max(n, 1), sorted(set(len(r) for r in rows))))
by = collections.defaultdict(lambda: [0, 0])
for r in rows:
	b = by[(int(r["r"]), int(r["k"]))]; b[0] += 1; b[1] += int(r["lab"])
print("[shchk] (r, k restored): n raised% ->", " ".join("%s:%d/%.0f%%" % (key, v[0], 100.0 * v[1] / v[0]) for key, v in sorted(by.items())))
bad = [r for r in rows if not (1 <= int(r["k"]) <= int(r["r"])) or int(r["sc"]) > int(r["a"])]
print("[shchk] rows with k outside 1..r or a scout above alpha:", len(bad))
EOF
