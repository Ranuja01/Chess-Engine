# -*- coding: utf-8 -*-
"""Live signal read for an SPSA run (spsa_uci.py): is each lever's drift real, or noise?

At every point SPSA flips each lever up or down at random and plays the two sides against each other. If a lever does not
matter, its flip is independent of the result, so (w - l) * flip averages to zero. Per lever this prints:
  z     = mean((w-l)*flip) / its standard error   (|z| > 2 is unlikely by chance; with 12 levers expect ~0.5 such by luck)
  elo   = the Elo of the side holding the HIGHER value of this lever, at the run's own test step (c_k), all else random
  theta = the lever's current value (start in brackets)
Read-only; safe while the run is going. Windows or WSL python:
  python selfplay/spsa_progress.py E:/chess_data/spsa/b1b_r1 [last=N]
"""
import json
import math
import os
import sys


def load_run(out):
	"""(state, rows) for one spsa_uci.py run directory; a half-written last line is skipped."""
	with open(os.path.join(out, "state.json")) as f:
		st = json.load(f)
	rows = []
	with open(os.path.join(out, "iters.jsonl")) as f:
		for line in f:
			try:
				rows.append(json.loads(line))
			except ValueError:
				pass
	return st, rows


def lever_z(rows, i):
	"""(z, mean) of (w - l) * flip for lever i: zero mean if the lever does not matter."""
	n = len(rows)
	x = [(r["w"] - r["l"]) * r["flip"][i] for r in rows]
	m = sum(x) / n
	var = sum((v - m) ** 2 for v in x) / (n - 1)
	return (m / math.sqrt(var / n) if var > 0 else 0.0), m


def main():
	out = sys.argv[1]
	last = 0
	for a in sys.argv[2:]:
		if a.startswith("last="):
			last = int(a[5:])
	st, rows = load_run(out)
	if last:
		rows = rows[-last:]
	names, theta0, theta = st["names"], st["theta0"], st["theta"]
	n = len(rows)
	if n < 10:
		print("only %d points" % n)
		return
	games = sum(r["w"] + r["l"] + r["d"] for r in rows) / float(n)
	w = sum(r["w"] for r in rows)
	l = sum(r["l"] for r in rows)
	d = sum(r["d"] for r in rows)
	print("%s: %d points read (k %d..%d), %d games; plus vs minus +%d -%d =%d (should hover at 50%%)"
		  % (os.path.basename(out.rstrip("/\\")), n, rows[0]["k"], rows[-1]["k"], w + l + d, w, l, d))
	print("%-26s %7s %8s %20s %9s" % ("lever", "z", "elo/c_k", "theta (start)", "c_k now"))
	flagged = 0
	for i, name in enumerate(names):
		z, m = lever_z(rows, i)
		s = 0.5 + m / (2.0 * games)          # score of the higher-valued side
		s = min(max(s, 1e-6), 1 - 1e-6)
		elo = -400.0 * math.log10(1.0 / s - 1.0)
		mark = "  <==" if abs(z) >= 2 else ""
		flagged += abs(z) >= 2
		print("%-26s %+7.2f %+8.1f %11.2f (%6g) %9.3f%s"
			  % (name, z, elo, theta[i], theta0[i], rows[-1]["ck"][i], mark))
	print("\n%d of %d levers at |z| >= 2 (about %.1f expected by chance alone)"
		  % (flagged, len(names), 0.0455 * len(names)))
	print("z > 0: raising the lever wins; z < 0: lowering it wins. A real lever keeps its sign in run 2.")


if __name__ == "__main__":
	main()
