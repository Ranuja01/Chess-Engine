# -*- coding: utf-8 -*-
"""Pick the levers two replicated SPSA runs AGREE on, by a rule fixed before run 2 was read (registered 2026-12-03 in
SEARCH-TUNING-PLAN §5b), and print the Knobs string the verification queue tests.

A lever is KEPT when all of these hold:
  1. both runs' flip-vs-result z (spsa_progress.lever_z) have the same sign, and each |z| >= 1.0;
  2. the pooled z, (z1 + z2) / sqrt(2), has |z| >= 2.5;
  3. both runs' end values moved from the start in that same direction;
  4. the value tested, the mean of the two end values rounded to the knob's integer, differs from the start.
A run's END VALUE is the mean of theta over its last 15% of points (SEARCH-TUNING-PLAN §2's baked vector, the same as the
run's checkpoint_100.json), not the last point's theta, which carries the last few steps' noise. (#316, block 1B, read the
last point's theta; the gap was far below one c_k.)
Every other lever stays at its start value. Memory spsa-tuning-needs-replication-not-convergence-stats: replication,
not one run's convergence, is the evidence.

  python selfplay/spsa_agree.py /mnt/e/chess_data/spsa/b1b_r1 /mnt/e/chess_data/spsa/b1b_r2
Last line: KNOBS=<NAME=V,NAME=V> (empty when nothing agrees).
"""
import math
import sys

from spsa_progress import load_run, lever_z

Z_EACH = 1.0
Z_POOLED = 2.5
TAIL_FRAC = 0.15


def tail_mean(rows, i):
	"""The mean of lever i's theta over the last TAIL_FRAC of a run's points."""
	m = max(1, int(round(len(rows) * TAIL_FRAC)))
	tail = rows[-m:]
	return sum(r["theta"][i] for r in tail) / len(tail)


def main():
	(s1, r1), (s2, r2) = load_run(sys.argv[1]), load_run(sys.argv[2])
	names = s1["names"]
	assert names == s2["names"] and s1["theta0"] == s2["theta0"], "the two runs are not replicas of one spec"
	start = s1["theta0"]
	print("run 1: %d points, run 2: %d points (rule: same sign, each |z| >= %.1f, pooled |z| >= %.1f, both moved that way,"
		  " rounded value != start)" % (len(r1), len(r2), Z_EACH, Z_POOLED))
	print("%-26s %7s %7s %7s %9s %9s %7s  %s" % ("lever", "z1", "z2", "pooled", "end 1", "end 2", "test", "verdict"))
	keep = []
	for i, n in enumerate(names):
		z1, _ = lever_z(r1, i)
		z2, _ = lever_z(r2, i)
		zp = (z1 + z2) / math.sqrt(2)
		t1, t2, t0 = tail_mean(r1, i), tail_mean(r2, i), start[i]
		val = int(round((t1 + t2) / 2))
		sgn = 1 if zp > 0 else -1
		why = []
		if z1 * z2 <= 0:
			why.append("signs differ")
		if min(abs(z1), abs(z2)) < Z_EACH:
			why.append("a run below |z| %.1f" % Z_EACH)
		if abs(zp) < Z_POOLED:
			why.append("pooled below %.1f" % Z_POOLED)
		if (t1 - t0) * sgn <= 0 or (t2 - t0) * sgn <= 0:
			why.append("a run moved the other way")
		if val == int(round(t0)):
			why.append("rounds back to the start")
		verdict = "KEEP" if not why else "drop: " + "; ".join(why)
		if not why:
			keep.append("%s=%d" % (n, val))
		print("%-26s %+7.2f %+7.2f %+7.2f %9.2f %9.2f %7d  %s" % (n, z1, z2, zp, t1, t2, val, verdict))
	print("KNOBS=" + ",".join(keep))


if __name__ == "__main__":
	main()
