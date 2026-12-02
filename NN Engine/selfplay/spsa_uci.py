#!/usr/bin/env python3
"""
SPSA tuning of search knobs in GAMES, through fastchess and the native UCI binary.

@author: Ranuja Pinnaduwage

Design: dev_notes/active/SEARCH-TUNING-PLAN-2026-12-01.md (tier A). One iteration ("point") plays `--pairs` game pairs of
theta + c_k*flip against theta - c_k*flip (same binary, knobs through the UCI option `Knobs`, the only knob path fastchess
honours), then moves theta along the measured gradient.

Schedule = OpenBench / fishtest (`OpenBench/spsa_utils.py`), with N = the planned number of points fixed up front:
    c   = c_end * N^gamma                  a   = r_end * c_end^2 * (A + N)^alpha,  A = A_ratio * N
    c_k = c / k^gamma                       R_k = a / (A + k)^alpha / c_k^2
    theta_i += R_k * c_k * (W - L) * flip_i               (W, L from the plus side's view, over the point's games)
so c_k reaches c_end on the last planned point (the older selfplay/spsa.py used its `c` as the FIRST step, the defect
Triumviratus reported). Integer knobs: c_k >= 0.5 and stochastic rounding of the perturbed values.

Saved gradually, pausable, resumable (owner 11-30):
  - after every point: one JSON line appended to <out>/iters.jsonl and <out>/state.json rewritten atomically;
  - a hold (gaming.pause, <tag>.pause, the evening block 20:50-00:15 unless <tag>.go, optionally weekend days) is checked
    before each point; one that starts mid-point SIGINTs fastchess within 15 s and the point is discarded and replayed;
  - rerunning the same command resumes from state.json (the spec, seed and N must match);
  - every 10% of N a checkpoint vector (the mean of the last 15% of points so far) goes to <out>/checkpoint_XX.json;
  - <tag>.stop ends the run cleanly after the point in flight.
Read-outs (never ship signals): per-knob displacement / random-walk ratio and the running means.

Spec JSON: [{"name": "RFP_MARGIN", "init": 600, "min": 200, "max": 1200, "c_end": 50, "int": true}, ...]
  (r_end defaults to --r-end; "int" defaults to true.)

Example:
  python selfplay/spsa_uci.py --spec selfplay/spsa_block1.json --tag block1 --points 2500 --pairs 8 --tc 10+0.1
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time

ND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FC = "/mnt/e/chess_data/engines/fastchess/fastchess-linux-x86-64/fastchess"
OPENINGS = "/mnt/e/chess_data/fastchess/openings_uho.epd"
ENGINE = os.path.join(ND, "build_uci", "chess_engine_uci")
CTL = "/mnt/e/chess_data"
GPAUSE = os.path.join(CTL, "gaming.pause")
EVENING = (20 * 60 + 50, 15)          # 20:50 -> 00:15, minutes after midnight
WEEKEND_DAY = (9 * 60, 20 * 60 + 50)  # 09:00 -> 20:50 on Saturday / Sunday (only with --weekend-hold)


def log(msg):
	print("[spsa %s] %s" % (dt.datetime.now().strftime("%m-%d %H:%M:%S"), msg), flush=True)


def atomic_json(path, obj):
	tmp = path + ".tmp"
	with open(tmp, "w") as f:
		json.dump(obj, f, indent=1)
		f.flush()
		os.fsync(f.fileno())
	os.replace(tmp, path)


def rng_for(seed, k, salt):
	"""Deterministic per-point randomness: the same (seed, k) gives the same flips and roundings after a resume."""
	h = hashlib.sha256(("%d:%d:%s" % (seed, k, salt)).encode()).digest()
	return random.Random(int.from_bytes(h[:8], "little"))


class Holds:
	def __init__(self, tag, evening, weekend):
		self.tag_pause = os.path.join(CTL, "%s.pause" % tag)
		self.tag_go = os.path.join(CTL, "%s.go" % tag)
		self.stop = os.path.join(CTL, "%s.stop" % tag)
		self.evening = evening
		self.weekend = weekend

	def reason(self):
		"""None when timed games may run, else why not."""
		if os.path.exists(GPAUSE):
			return "gaming.pause"
		if os.path.exists(self.tag_pause):
			return os.path.basename(self.tag_pause)
		if os.path.exists(self.tag_go):
			return None
		now = dt.datetime.now()
		m = now.hour * 60 + now.minute
		if self.evening and (m >= EVENING[0] or m < EVENING[1]):
			return "the evening block"
		if self.weekend and now.isoweekday() >= 6 and WEEKEND_DAY[0] <= m < WEEKEND_DAY[1]:
			return "the weekend-day hold"
		return None

	def stopped(self):
		return os.path.exists(self.stop)


def knob_string(base, names, values):
	parts = [base] if base else []
	parts += ["%s=%d" % (n, v) for n, v in zip(names, values)]
	return ",".join(parts)


def perturb(spec, theta, ck, flips, rnd):
	"""theta +/- c_k*flip, clamped, integers by stochastic rounding (one shared draw per knob so plus and minus stay
	symmetric about theta)."""
	plus, minus = [], []
	for p, t, c, f in zip(spec, theta, ck, flips):
		hi, lo = t + c * f, t - c * f
		if p.get("int", True):
			u = rnd.random()
			hi, lo = math.floor(hi + u), math.floor(lo + u)
		plus.append(min(max(hi, p["min"]), p["max"]))
		minus.append(min(max(lo, p["min"]), p["max"]))
	return plus, minus


def score_pgn(path, plus_name):
	"""W, L, D for plus_name, and the count of unfinished games."""
	w = l = d = unf = 0
	white = black = None
	with open(path, errors="replace") as f:
		for line in f:
			if line.startswith("[White "):
				white = line.split('"')[1]
			elif line.startswith("[Black "):
				black = line.split('"')[1]
			elif line.startswith("[Result "):
				r = line.split('"')[1]
				if r == "*":
					unf += 1
					continue
				s = 1.0 if r == "1-0" else 0.0 if r == "0-1" else 0.5
				if black == plus_name:
					s = 1.0 - s
				elif white != plus_name:
					continue
				if s == 1.0:
					w += 1
				elif s == 0.0:
					l += 1
				else:
					d += 1
	return w, l, d, unf


def play_point(args, holds, k, plus_k, minus_k, workdir):
	"""Plays one point; returns (W, L, D) for the plus side, or None if a hold or a fault interrupted it."""
	pgn = os.path.join(workdir, "point.pgn")
	flog = os.path.join(workdir, "point.log")
	for p in (pgn, flog):
		if os.path.exists(p):
			os.remove(p)
	srand = args.seed * 1000003 + k
	cmd = [FC,
		"-engine", "cmd=%s" % args.engine, "name=plus", "option.OwnBook=false", "option.Knobs=%s" % plus_k,
		"-engine", "cmd=%s" % args.engine, "name=minus", "option.OwnBook=false", "option.Knobs=%s" % minus_k,
		"-each", "tc=%s" % args.tc, "timemargin=250",
		"-openings", "file=%s" % args.openings, "format=epd", "order=random", "-repeat",
		"-concurrency", str(args.concurrency), "-recover",
		"-resign", "movecount=3", "score=1000", "-draw", "movenumber=40", "movecount=8", "score=10",
		"-srand", str(srand), "-rounds", str(args.pairs), "-games", "2",
		"-pgnout", "file=%s" % pgn, "notation=san", "append=false"]
	with open(flog, "w") as out:
		proc = subprocess.Popen(["nice", "-n", "5"] + cmd, stdout=out, stderr=subprocess.STDOUT)
		interrupted = None
		while proc.poll() is None:
			time.sleep(5 if args.fast_poll else 15)
			why = holds.reason()
			if why:
				interrupted = why
				proc.send_signal(signal.SIGINT)
				try:
					proc.wait(timeout=60)
				except subprocess.TimeoutExpired:
					proc.kill()
				break
	if interrupted:
		log("point %d interrupted by %s: discarded, replayed after the hold" % (k, interrupted))
		return None
	with open(flog, errors="replace") as f:
		text = f.read()
	warn = len(re.findall(r"have option", text))
	if warn:
		log("☠️ fastchess reports %d 'doesn't have option' warnings: a knob name is wrong. Stopping." % warn)
		sys.exit(2)
	if not os.path.exists(pgn):
		log("point %d: no PGN (fastchess exit %s): discarded" % (k, proc.returncode))
		return None
	w, l, d, unf = score_pgn(pgn, "plus")
	if w + l + d != 2 * args.pairs or unf:
		log("point %d: %d of %d games finished (%d unfinished): discarded" % (k, w + l + d, 2 * args.pairs, unf))
		return None
	return w, l, d


def bench(engine, knobs):
	"""The engine's bench fingerprint ('solved S/300 nodes N') under the given knobs."""
	pre = "setoption name Knobs value %s\n" % knobs if knobs else ""
	r = subprocess.run([engine], input=pre + "bench\nquit\n", capture_output=True, text=True, timeout=900)
	m = re.search(r"solved \d+/\d+ nodes \d+", r.stdout + r.stderr)
	return m.group(0) if m else None


def preflight(args, spec, names, theta):
	"""Each knob moved by 2*c_end (toward the wider side of its range) must change the bench fingerprint: the Knobs
	channel ignores an unknown name silently, so an identical bench means a misspelled, dead or unreached knob.
	--allow-identical NAME,NAME accepts named knobs the bench positions cannot reach (deep-only levers)."""
	allow = set(x for x in args.allow_identical.split(",") if x)
	base_vals = [int(round(t)) if p.get("int", True) else t for p, t in zip(spec, theta)]
	ref = bench(args.engine, knob_string(args.base, names, base_vals))
	log("preflight: bench at theta [%s]" % ref)
	if not ref:
		log("☠️ preflight: no bench output")
		sys.exit(2)
	bad = []
	for i, p in enumerate(spec):
		up, down = p["max"] - theta[i], theta[i] - p["min"]
		v = theta[i] + (1 if up >= down else -1) * 2 * p["c_end"]
		v = min(max(v, p["min"]), p["max"])
		vals = base_vals[:]
		vals[i] = int(round(v)) if p.get("int", True) else v
		fp = bench(args.engine, knob_string(args.base, names, vals))
		same = fp == ref
		log("preflight: %-28s %s -> %s  [%s]%s" % (p["name"], base_vals[i], vals[i], fp, "  IDENTICAL" if same else ""))
		if same and p["name"] not in allow:
			bad.append(p["name"])
	if bad:
		log("☠️ preflight: bench identical for %s (misspelled, dead at these settings, or unreached by bench);"
			" fix the spec or pass --allow-identical" % ",".join(bad))
		sys.exit(2)


def repair_iters(iters_path, k_done):
	"""state.json is the authority. A power cut can leave iters.jsonl with a half-written last line, or with a row for the
	point after state's k (row written, state not yet replaced): keep only whole rows for points 1..k_done, once each."""
	if not os.path.exists(iters_path):
		return
	keep, dropped = {}, 0
	with open(iters_path, errors="replace") as f:
		for line in f:
			try:
				r = json.loads(line)
			except ValueError:
				dropped += 1
				continue
			if 1 <= r.get("k", 0) <= k_done:
				keep[r["k"]] = line if line.endswith("\n") else line + "\n"
			else:
				dropped += 1
	if dropped or len(keep) != k_done:
		tmp = iters_path + ".tmp"
		with open(tmp, "w") as f:
			f.writelines(keep[k] for k in sorted(keep))
			f.flush()
			os.fsync(f.fileno())
		os.replace(tmp, iters_path)
		log("iters.jsonl repaired: %d rows kept, %d dropped%s" % (len(keep), dropped,
			"" if len(keep) == k_done else " (☠️ %d of %d points have no row)" % (k_done - len(keep), k_done)))


def checkpoint_mean(iters_path, spec, frac=0.15):
	rows = []
	if os.path.exists(iters_path):
		with open(iters_path) as f:
			rows = [json.loads(x) for x in f if x.strip()]
	if not rows:
		return None, 0
	m = max(1, int(round(len(rows) * frac)))
	tail = rows[-m:]
	mean = [sum(r["theta"][i] for r in tail) / m for i in range(len(spec))]
	return mean, m


def trend(iters_path, spec, theta0):
	"""Per knob: net displacement / (rms step * sqrt(n)); a random walk scores ~1 in magnitude."""
	rows = []
	if os.path.exists(iters_path):
		with open(iters_path) as f:
			rows = [json.loads(x) for x in f if x.strip()]
	out = []
	for i, p in enumerate(spec):
		steps = [r["step"][i] for r in rows]
		n = len(steps)
		rms = math.sqrt(sum(s * s for s in steps) / n) if n else 0.0
		disp = (rows[-1]["theta"][i] - theta0[i]) if rows else 0.0
		out.append((p["name"], disp, disp / (rms * math.sqrt(n)) if rms > 0 else 0.0))
	return out


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--spec", required=True)
	ap.add_argument("--tag", required=True, help="run name; files go to /mnt/e/chess_data/spsa/<tag>/")
	ap.add_argument("--points", type=int, required=True, help="planned number of points N (fixes the schedule)")
	ap.add_argument("--pairs", type=int, default=8, help="game pairs per point")
	ap.add_argument("--tc", default="10+0.1")
	ap.add_argument("--concurrency", type=int, default=3)
	ap.add_argument("--engine", default=ENGINE)
	ap.add_argument("--openings", default=OPENINGS)
	ap.add_argument("--base", default="", help="knobs applied to both sides (NAME=V,NAME=V)")
	ap.add_argument("--seed", type=int, default=1)
	ap.add_argument("--r-end", type=float, default=0.002)
	ap.add_argument("--alpha", type=float, default=0.602)
	ap.add_argument("--gamma", type=float, default=0.101)
	ap.add_argument("--a-ratio", type=float, default=0.1)
	ap.add_argument("--no-evening-hold", action="store_true")
	ap.add_argument("--weekend-hold", action="store_true")
	ap.add_argument("--max-points", type=int, default=0, help="stop after this many points in THIS invocation (tests)")
	ap.add_argument("--fast-poll", action="store_true", help="poll holds every 5 s (tests)")
	ap.add_argument("--skip-preflight", action="store_true", help="skip the bench liveness check (tests only)")
	ap.add_argument("--allow-identical", default="", help="knobs allowed an identical preflight bench (NAME,NAME)")
	args = ap.parse_args()

	with open(args.spec) as f:
		spec = json.load(f)
	names = [p["name"] for p in spec]
	for p in spec:
		assert p["min"] <= p["init"] <= p["max"], p
		assert p["c_end"] > 0, p
	out = os.path.join(CTL, "spsa", args.tag)
	os.makedirs(out, exist_ok=True)
	state_path = os.path.join(out, "state.json")
	iters_path = os.path.join(out, "iters.jsonl")
	spec_hash = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]

	N = args.points
	A = args.a_ratio * N
	c_glob = [p["c_end"] * N ** args.gamma for p in spec]
	a_glob = [p.get("r_end", args.r_end) * p["c_end"] ** 2 * (A + N) ** args.alpha for p in spec]

	if os.path.exists(state_path):
		with open(state_path) as f:
			st = json.load(f)
		for key, want in (("spec_hash", spec_hash), ("seed", args.seed), ("points", N), ("pairs", args.pairs),
						  ("tc", args.tc), ("base", args.base)):
			if st.get(key) != want:
				log("resume refused: state.json has %s=%r, this call %r" % (key, st.get(key), want))
				sys.exit(2)
		theta, k_done, games = st["theta"], st["k"], st["games"]
		log("RESUMED at point %d of %d (%d games so far) theta=%s" % (k_done, N, games, theta))
		repair_iters(iters_path, k_done)
	else:
		theta, k_done, games = [float(p["init"]) for p in spec], 0, 0
		st = {"spec_hash": spec_hash, "seed": args.seed, "points": N, "pairs": args.pairs, "tc": args.tc,
			  "base": args.base, "names": names, "theta0": theta[:], "started": dt.datetime.now().isoformat()}
		log("NEW run %s: %d knobs, N=%d points x %d pairs at %s (%d games planned), seed %d" %
			(args.tag, len(spec), N, args.pairs, args.tc, N * args.pairs * 2, args.seed))
		if not args.skip_preflight:
			preflight(args, spec, names, theta)
	theta0 = st["theta0"]
	holds = Holds(args.tag, not args.no_evening_hold, args.weekend_hold)
	ran = 0
	faults = 0
	held_since = None

	while k_done < N:
		if holds.stopped():
			log("stop file: ending after point %d" % k_done)
			break
		why = holds.reason()
		if why:
			if held_since is None:
				held_since = time.time()
				log("held by %s" % why)
			time.sleep(30)
			continue
		if held_since is not None:
			log("hold lifted after %.1f min" % ((time.time() - held_since) / 60))
			held_since = None

		k = k_done + 1
		rnd = rng_for(args.seed, k, "flip")
		flips = [1 if rnd.random() < 0.5 else -1 for _ in spec]
		ck = []
		for p, c in zip(spec, c_glob):
			v = c / k ** args.gamma
			if p.get("int", True):
				v = max(v, 0.5)
			ck.append(v)
		plus, minus = perturb(spec, theta, ck, flips, rng_for(args.seed, k, "round"))
		t0 = time.time()
		res = play_point(args, holds, k, knob_string(args.base, names, plus), knob_string(args.base, names, minus),
						 out)
		if res is None:
			if holds.reason() is None:
				faults += 1
				if faults >= 3:
					log("☠️ three points in a row failed without a hold: stopping (resume with the same command)")
					sys.exit(3)
			continue
		faults = 0
		w, l, d = res
		step = []
		for i, p in enumerate(spec):
			Rk = a_glob[i] / (A + k) ** args.alpha / ck[i] ** 2
			s = Rk * ck[i] * (w - l) * flips[i]
			new = min(max(theta[i] + s, p["min"]), p["max"])
			step.append(new - theta[i])
			theta[i] = new
		k_done, games = k, games + w + l + d
		row = {"k": k, "time": dt.datetime.now().isoformat(timespec="seconds"), "secs": round(time.time() - t0),
			   "ck": [round(x, 4) for x in ck], "flip": flips, "plus": plus, "minus": minus,
			   "w": w, "l": l, "d": d, "step": step, "theta": theta[:]}
		with open(iters_path, "a") as f:
			f.write(json.dumps(row) + "\n")
			f.flush()
			os.fsync(f.fileno())
		st.update({"theta": theta, "k": k_done, "games": games, "updated": row["time"]})
		atomic_json(state_path, st)
		log("point %d/%d: +%d -%d =%d (%ds) theta=%s" %
			(k, N, w, l, d, row["secs"], ",".join("%s=%.2f" % (n, t) for n, t in zip(names, theta))))
		tenth = max(1, N // 10)
		if k % tenth == 0 or k == N:
			mean, m = checkpoint_mean(iters_path, spec)
			cp = {"k": k, "games": games, "mean_of_last": m, "mean": mean,
				  "knobs": knob_string("", names, [int(round(x)) for x in mean]),
				  "trend": [{"name": n, "disp": round(dd, 2), "ratio": round(r, 2)} for n, dd, r in trend(iters_path, spec, theta0)]}
			atomic_json(os.path.join(out, "checkpoint_%03d.json" % (100 * k // N)), cp)
			log("checkpoint %d%%: %s" % (100 * k // N, cp["knobs"]))
		ran += 1
		if args.max_points and ran >= args.max_points:
			log("--max-points %d reached: exiting (resume with the same command)" % args.max_points)
			break

	if k_done >= N:
		log("DONE: %d points, %d games; final mean in checkpoint_100.json" % (k_done, games))
	for n, dd, r in trend(iters_path, spec, theta0):
		log("  trend %-28s displacement %+8.2f  / random walk %+5.2f" % (n, dd, r))


if __name__ == "__main__":
	main()
