# -*- coding: utf-8 -*-
"""How often does a search change newly miss a sacrifice? Paired, at equal nodes, on Lichess puzzles whose solution gives up material.

The skip and the reduction of losing captures act on every move but the root's own (ply 0): ply 1 has its own node code but scores its
moves with sv2::score_move like the rest. So the test needs positions where the sacrifice comes later than the first move. Lichess
guarantees that every solver move is the only good one. Four kinds:
  near   the opponent can sacrifice right after the move (ply 1): does the engine avoid the move that allows it?
  deep   the sacrifice is the solver's SECOND move (ply 2): does the engine play the first move, which only works because of it?
  see    the same puzzle one move earlier, the other side to move (the sacrifice at ply 3): does it play the move that allows it?
  play   the sacrifice is the first move (ply 0): does the engine play it? No rule acts on that move itself, only on later ones.
Classes: `losing` = a capture that loses the exchange and gives no check: the rules act on it. `spared` = a sacrifice they leave alone (a
quiet move that leaves a piece to be taken, or a check). `spared` is the control inside the test.

  MODE=build   ZST=<lichess_db_puzzle.csv.zst> OUT=<set.csv> [N_DEEP=1200 N_NEAR=1200 N_SPARED=400 N_PLAY=400 MINRATING=1800 MAXRATING=3000 SEED=1]
  MODE=run     SET=<set.csv> BIN=<uci binary> OUT=<csv> [KNOBS=A=1,B=2] [NODES=250000] [SLICE=i/n] [IDS=<file of kind/id lines>]
  MODE=report  SET=<set.csv> DIR=<folder> BASE=off ARMS=null,red,pkg [MISSES=<prefix>]   (reads <folder>/<arm>_*.csv)

Every position starts from a new game (cleared tables). A flip is not a defect by itself: any change of the tree flips some positions, so
read an arm against the neutral arm (the same engine with 5% more nodes). `newly wrong` against `newly right` is the signal, z is McNemar's.
MISSES writes the positions an arm newly gets wrong, for a second run with more nodes: found then = late, still wrong = missed.
"""
import csv
import glob
import io
import math
import os
import random
import sys

THIS = os.path.dirname(os.path.abspath(__file__))
KV = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
sys.path.insert(0, THIS)
sys.argv = sys.argv[:1]      # _critical_mine parses the command line on import
import chess
import chess.engine


def build():
	import zstandard
	from _critical_mine import see
	lo, hi = int(KV.get("MINRATING", 1800)), int(KV.get("MAXRATING", 3000))
	want = {("deep", "losing"): int(KV.get("N_DEEP", 1200)), ("deep", "spared"): int(KV.get("N_SPARED", 400)), ("play", "losing"): int(KV.get("N_PLAY", 400)),
			("near", "losing"): int(KV.get("N_NEAR", 1200)), ("near", "spared"): int(KV.get("N_SPARED", 400))}     # last: the samples above stay the same
	pool, scanned = {k: [] for k in want}, 0

	def kind_of(b, m):       # None = not a sacrifice
		if see(b, m) >= 0:
			return None
		return "losing" if b.is_capture(m) and not b.gives_check(m) else "spared"
	with open(KV["ZST"], "rb") as fh:
		rd = csv.reader(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8", errors="replace"))
		next(rd)
		for row in rd:
			themes = row[7].split()
			if "sacrifice" not in themes or not lo <= int(row[3]) <= hi or any("mate" in t.lower() for t in themes):
				continue
			scanned += 1
			mv = [chess.Move.from_uci(m) for m in row[2].split()]
			b = chess.Board(row[1])
			replies = b.legal_moves.count()
			b.push(mv[0])
			start, k = b.fen(), kind_of(b, mv[1])
			if k and replies >= 5:   # with fewer legal moves the setup move is close to forced: no `near` (or `see`) position
				pool[("near", k)].append((row[0], row[1], mv[0].uci(), None, None, row[3]))
			if k == "losing":
				pool[("play", k)].append((row[0], start, mv[1].uci(), None, None, row[3]))
			elif k is None and len(mv) >= 4:
				b.push(mv[1])
				b.push(mv[2])
				k = kind_of(b, mv[3])
				if k:
					pool[("deep", k)].append((row[0], start, mv[1].uci(), row[1] if replies >= 5 else None, mv[0].uci(), row[3]))
	print("sacrifice puzzles %d · pool" % scanned, {"/".join(k): len(v) for k, v in pool.items()})
	rng, rows = random.Random(int(KV.get("SEED", 1))), []
	for (kind, cls), v in pool.items():
		v.sort()
		for pid, start, first, before, setup, rating in rng.sample(v, min(want[(kind, cls)], len(v))):
			rows.append((kind, pid, cls, start, first, rating))
			if before:
				rows.append(("see", pid, cls, before, setup, rating))
	rows.sort(key=lambda r: (r[1], r[0]))     # by puzzle id: every slice holds the same mix
	with open(KV["OUT"], "w", newline="") as f:
		w = csv.writer(f)
		w.writerow(("kind", "id", "cls", "fen", "move", "rating"))
		w.writerows(rows)
	n = {}
	for r in rows:
		n["/".join((r[0], r[2]))] = n.get("/".join((r[0], r[2])), 0) + 1
	print("written %d" % len(rows), n)


def load_set():
	with open(KV["SET"], newline="") as f:
		return list(csv.DictReader(f))


def run():
	rows = load_set()
	if "IDS" in KV:
		keep = set(open(KV["IDS"]).read().split())
		rows = [r for r in rows if r["kind"] + "/" + r["id"] in keep]
	i, n = (int(x) for x in KV.get("SLICE", "0/1").split("/"))
	rows, nodes = rows[i::n], int(KV.get("NODES", 250000))
	eng = chess.engine.SimpleEngine.popen_uci(KV["BIN"])
	try:
		if KV.get("KNOBS"):
			eng.configure({"Knobs": KV["KNOBS"]})
		eng.configure({k: v for k, v in (("Preset", "LONG_FORMAT"), ("OwnBook", False)) if k in eng.options})   # as uci_ladder.py
		out = []
		for g, r in enumerate(rows):
			res = eng.play(chess.Board(r["fen"]), chess.engine.Limit(nodes=nodes), game=g)
			out.append((r["kind"], r["id"], res.move.uci()))
	finally:
		eng.quit()
	with open(KV["OUT"], "w", newline="") as f:
		w = csv.writer(f)
		w.writerow(("kind", "id", "played"))
		w.writerows(out)


def report():
	rows = load_set()

	def arm(a):
		d = {}
		for p in sorted(glob.glob(os.path.join(KV["DIR"], a + "_*.csv"))):
			with open(p, newline="") as f:
				for r in csv.DictReader(f):
					d[(r["kind"], r["id"])] = r["played"]
		return d
	base = arm(KV["BASE"])
	right = lambda r, d: (d[(r["kind"], r["id"])] == r["move"]) == (r["kind"] not in ("near", "see"))   # these two: right = avoids the move that allows it
	for kind, text in (("near", "avoids the move that allows it"), ("deep", "plays the move that prepares it"), ("see", "avoids the move that allows it"), ("play", "plays the sacrifice")):
		for cls in ("losing", "spared"):
			rs = [r for r in rows if r["kind"] == kind and r["cls"] == cls and (kind, r["id"]) in base]
			if not rs:
				continue
			print("%s, %s (%d positions): %s %s %.1f%%" % (kind, cls, len(rs), KV["BASE"], text, 100.0 * sum(right(r, base) for r in rs) / len(rs)))
			for a in KV["ARMS"].split(","):
				d = arm(a)
				if any((kind, r["id"]) not in d for r in rs):
					print("  %-5s incomplete" % a)
					continue
				lost = [r for r in rs if right(r, base) and not right(r, d)]
				won = [r for r in rs if not right(r, base) and right(r, d)]
				t = len(lost) + len(won)
				print("  %-5s newly wrong %3d (%.1f%%) · newly right %3d (%.1f%%) · net %+.1f pp · z %+.2f · other move in %d"
					  % (a, len(lost), 100.0 * len(lost) / len(rs), len(won), 100.0 * len(won) / len(rs), 100.0 * (len(won) - len(lost)) / len(rs),
						 (len(won) - len(lost)) / math.sqrt(t) if t else 0.0, sum(base[(kind, r["id"])] != d[(kind, r["id"])] for r in rs)))
				if KV.get("MISSES"):
					with open(KV["MISSES"] + a + ".txt", "a") as f:
						f.writelines("%s/%s\n" % (kind, r["id"]) for r in lost)


{"build": build, "run": run, "report": report}[KV["MODE"]]()
