"""
The ordering profile's summary, for a search ship's mechanism profile (builds with -DSV2_ORDER_PROBE; sv2_probe.h).

Sums the op_* counter lines of each arm and prints the arms side by side: where nodes cut and on what, how the quiet moves
were ranked when one decided a node, how much a node that failed low searched and pruned, how often late movers raised
alpha, and how spread the statScore was.

Inputs: files holding op_* lines, either a bench's output (the lines arrive as "info string op_...") or the dumps a probe
build writes when it quits (SV2_ORDER_DUMP=<dir>, one file per engine process). A file's arm is its op_tag line (the knob
values that matter), so one folder of match dumps splits into its arms by itself. Folders are read non-recursively.

Usage:
    python diagnostics/_order_profile.py <file or folder> [...] [--name "HIST_H1=7 =gen 7.13" ...]
--name maps a substring of an op_tag line to a short arm name (first match wins); unmatched arms keep their tag.

@author: Ranuja Pinnaduwage
"""
import os
import sys

OUTCOMES = ["cut", "exact", "low"]
BANDS = ["rd 1-2", "rd 3-5", "rd 6+"]
BUCKETS = ["0", "1", "2", "3-4", "5-9", "10+"]
CLASSES = ["tt", "capture", "promo", "killer", "counter", "quiet"]
LATE = ["improving", "not improving", "unknown"]
# array name -> shape (row-major, as the probe writes it)
SHAPES = {
    "op_nodes": (3, 3), "op_searched": (3, 3), "op_quiets": (3, 3), "op_pruned": (3, 3),
    "op_best_idx": (2, 3, 6), "op_best_class": (2, 3, 6), "op_best_qrank": (2, 3, 6),
    "op_lmp_searched": (3, 6), "op_lmp_raised": (3, 6), "op_lmr_searched": (3, 6, 3), "op_lmr_raised": (3, 6, 3),
}


def size(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def at(flat, shape, *idx):
    """The element of a row-major flat list at idx."""
    k = 0
    for d, i in zip(shape, idx):
        k = k * d + i
    return flat[k]


def files_of(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += [os.path.join(p, f) for f in sorted(os.listdir(p)) if os.path.isfile(os.path.join(p, f))]
        else:
            out.append(p)
    return out


def read(path):
    """-> (tag, {array: flat list}, [statScore rows]) from one file, or None if it holds no op_* lines."""
    tag, arrays, ss = None, {}, []
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("info string "):
                line = line[len("info string "):]
            if not line.startswith("op_"):
                continue
            name, _, rest = line.partition(" ")
            if name == "op_tag":
                tag = rest.strip()
            elif name == "op_statscore":
                ss.append([int(x) for x in rest.split()])
            elif name in SHAPES:
                vals = [int(x) for x in rest.split()]
                if len(vals) == size(SHAPES[name]):
                    arrays[name] = vals
    if tag is None and not arrays:
        return None
    return tag or "(untagged)", arrays, ss


def pct(a, b):
    return f"{100.0 * a / b:5.1f}%" if b else "   n/a"


def ratio(a, b):
    return f"{a / b:6.2f}" if b else "   n/a"


def main(argv):
    names, paths = [], []
    i = 0
    while i < len(argv):
        if argv[i] == "--name" and i + 1 < len(argv):
            sub, _, short = argv[i + 1].rpartition("=")
            names.append((sub, short))
            i += 2
        else:
            paths.append(argv[i])
            i += 1
    if not paths:
        print(__doc__)
        return 1
    arms = {}   # name -> {"files": n, "arrays": {name: summed flat}, "ss": [rows]}
    for p in files_of(paths):
        r = read(p)
        if r is None:
            continue
        tag, arrays, ss = r
        name = next((short for sub, short in names if sub in tag), tag)
        arm = arms.setdefault(name, {"files": 0, "arrays": {}, "ss": []})
        arm["files"] += 1
        arm["ss"] += ss
        for k, v in arrays.items():
            cur = arm["arrays"].setdefault(k, [0] * len(v))
            arm["arrays"][k] = [x + y for x, y in zip(cur, v)]
    if not arms:
        print("no op_* lines found")
        return 1
    order = list(arms)
    width = max(20, max(len(n) for n in order))

    def row(label, cells):
        # two spaces before every cell keep a cell wider than the column (the work triples, the statScore line) apart
        print(f"  {label:<44}" + "".join(f"  {c:>{width}}" for c in cells))

    print("arms: " + " · ".join(f"{n} ({arms[n]['files']} file(s))" for n in order))
    A = {n: arms[n]["arrays"] for n in order}

    def get(n, name):
        return A[n].get(name, [0] * size(SHAPES[name]))

    # 1 nodes by outcome
    print("\n1. Nodes that ran the move loop, by outcome (share of all)")
    row("", order)
    for o in range(3):
        cells = []
        for n in order:
            nd = get(n, "op_nodes")
            tot = sum(nd)
            cells.append(pct(sum(at(nd, (3, 3), o, b) for b in range(3)), tot))
        row(OUTCOMES[o], cells)
    row("nodes (total)", [str(sum(get(n, "op_nodes"))) for n in order])

    # 2 the deciding move: place, class, quiet rank (cut nodes, then exact nodes)
    for o, title in ((0, "2. Cut nodes: the cutting move"), (1, "3. Exact nodes (raised alpha, no cut): the best move")):
        print(f"\n{title}")
        row("", order)
        tot = {n: sum(at(get(n, "op_best_idx"), (2, 3, 6), o, b, k) for b in range(3) for k in range(6)) for n in order}
        for k in range(6):
            row(f"place {BUCKETS[k]}", [pct(sum(at(get(n, "op_best_idx"), (2, 3, 6), o, b, k) for b in range(3)), tot[n]) for n in order])
        for c in range(6):
            row(f"class {CLASSES[c]}", [pct(sum(at(get(n, "op_best_class"), (2, 3, 6), o, b, c) for b in range(3)), tot[n]) for n in order])
        qt = {n: sum(at(get(n, "op_best_qrank"), (2, 3, 6), o, b, k) for b in range(3) for k in range(6)) for n in order}
        for k in range(6):
            row(f"history quiet, rank among searched quiets {BUCKETS[k]}",
                [pct(sum(at(get(n, "op_best_qrank"), (2, 3, 6), o, b, k) for b in range(3)), qt[n]) for n in order])
        row("history quiets deciding (count)", [str(qt[n]) for n in order])
        for b in range(3):
            row(f"first move decides, {BANDS[b]}",
                [pct(at(get(n, "op_best_idx"), (2, 3, 6), o, b, 0), sum(at(get(n, "op_best_idx"), (2, 3, 6), o, b, k) for k in range(6))) for n in order])

    # 4 work per node
    print("\n4. Work per node: moves searched / quiets searched / moves pruned (means)")
    row("", order)
    for o in range(3):
        for b in range(3):
            cells = []
            for n in order:
                nd = at(get(n, "op_nodes"), (3, 3), o, b)
                cells.append(f"{ratio(at(get(n, 'op_searched'), (3, 3), o, b), nd).strip()} / "
                             f"{ratio(at(get(n, 'op_quiets'), (3, 3), o, b), nd).strip()} / "
                             f"{ratio(at(get(n, 'op_pruned'), (3, 3), o, b), nd).strip()}")
            row(f"{OUTCOMES[o]}, {BANDS[b]}", cells)

    # 5 late movers (verify builds only)
    if any("op_lmr_searched" in A[n] for n in order):
        print("\n5. Late movers at null-window nodes: raised alpha / searched")
        row("", order)
        for c in range(3):
            row(f"lmp band, {LATE[c]}", [pct(sum(at(get(n, "op_lmp_raised"), (3, 6), c, r) for r in range(6)),
                                             sum(at(get(n, "op_lmp_searched"), (3, 6), c, r) for r in range(6))) for n in order])
        for c in range(3):
            row(f"reduced (lmr), {LATE[c]}", [pct(sum(at(get(n, "op_lmr_raised"), (3, 6, 3), c, r, k) for r in range(6) for k in range(3)),
                                                  sum(at(get(n, "op_lmr_searched"), (3, 6, 3), c, r, k) for r in range(6) for k in range(3)))
                                              for n in order])
        row("reduced moves (count)", [str(sum(get(n, "op_lmr_searched"))) for n in order])

    # 6 statScore spread (needs ENABLE_STATSCORE_PROFILE=1); several files ⇒ sample-weighted means of each percentile
    if any(arms[n]["ss"] for n in order):
        print("\n6. statScore at the reduction (needs ENABLE_STATSCORE_PROFILE=1): samples, |s| < 1024 share, P2.5 / P50 / P97.5")
        row("", order)
        cells1, cells2 = [], []
        for n in order:
            rows = [r for r in arms[n]["ss"] if len(r) == 5 and r[0] > 0]
            tot = sum(r[0] for r in rows)
            if not tot:
                cells1.append("n/a"); cells2.append("n/a"); continue
            near = sum(r[1] for r in rows)
            p = [sum(r[0] * r[j] for r in rows) / tot for j in (2, 3, 4)]
            cells1.append(f"{tot} · {pct(near, tot).strip()}")
            cells2.append(" / ".join(f"{x:.0f}" for x in p))
        row("samples · near zero", cells1)
        row("P2.5 / P50 / P97.5" + (" (weighted)" if any(len(arms[n]["ss"]) > 1 for n in order) else ""), cells2)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
