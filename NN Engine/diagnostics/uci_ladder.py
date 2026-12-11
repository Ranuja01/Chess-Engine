# -*- coding: utf-8 -*-
"""Equal-work WAC / STS ladder arm for OUR UCI binary (`go nodes N`), so any knob set the binary carries can be read on
the same ladder as SF11 / SF1.1 (REFERENCE-BENCH-LADDER 2026-12-03).

Why a UCI arm: the Cython module the runner's `wac` / `sts` subs load does not carry every search knob (it predates
`LMR_FRAC`, so S2d and the block 1B tune cannot be read there). The binary takes knobs through the declared `Knobs`
option, and `go nodes N` sets Config::NODE_LIMIT, which the search checks at every node (exact, no overshoot).

Each position starts from `ucinewgame` (caches and tables cleared), matching the Cython harness, which clears the search
tables per position (CLAUDE.md, diagnostic-harness contamination). Scoring is the same as _sts_reference.py: STS c8/c9
points, WAC one point for any bm. Deterministic at a node limit, one process, hash fixed by the binary.

  python diagnostics/uci_ladder.py --binary build_uci/chess_engine_uci_s11pgo --label s2d --knobs LMR_FRAC=2 \
      --nodes 25000,100000,249014 [--epd wac.epd,sts300.epd] [--limit 5]
⚠️ nodes/pos is from the last `info` line, i.e. the last COMPLETED iteration, so it reads below the budget when the
final iteration is cut; the move is the full-budget move (5/5 identical to the Cython ladder's moves at 25k, 12-03).
Prints one line per (suite, budget): "<label> nodes=N <SUITE> score: X/Y (p%)  nodes/pos M  knobs ..." and writes
diagnostics/results/uci_ladder_<label>_<suite>_n<N>.csv.

Regret sets (2026-12-11): an `--epd` entry ending in .csv is read from diagnostics/ks_sets/ (game_regret_set.csv, _v2) and
each move is scored by SF18 win%-regret, winpct(best) - winpct(our move), exactly as _ks_footprint_regret.py's worker does
(a move outside the multi-PV list costs the worst listed move - 30 cp). This is that tool's ruler at EQUAL NODES on the
binary, for search knobs the Cython module does not carry. Compare arms on the positions where their moves differ with
  python diagnostics/uci_ladder.py --diff <base csv> <cand csv> [<cand csv> ...]
which prints changed / reg_base / reg_cand / better / worse / win% (the share of changed moves that are better: read it
against a neutral arm from the same run, never against 50; INSTRUMENT-MAP §B), split by phase bucket, phase_score and
criticality like the original.
"""
import argparse
import csv
import math
import os
import sys

THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS)
import chess
import chess.engine


MISS_CP = 30   # a move outside the multi-PV list scores the worst listed move minus this (as _ks_footprint_regret.py)


def _winpct(cp):
	return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def regret_row(fen, uci, mm, best_cp):
	"""(regret, phase_score, criticality) of our move; SF cp are White's view (as _ks_footprint_regret.py)."""
	stm_white = fen.split()[1] == 'w'
	our_cp = mm.get(uci)
	if our_cp is None:
		our_cp = (min(mm.values()) - MISS_CP) if stm_white else (max(mm.values()) + MISS_CP)
	bw = _winpct(best_cp) if stm_white else 100.0 - _winpct(best_cp)
	ow = _winpct(our_cp) if stm_white else 100.0 - _winpct(our_cp)
	bd = fen.split()[0]
	ph = min(24, 4 * (bd.count('q') + bd.count('Q')) + 2 * (bd.count('r') + bd.count('R'))
			 + sum(bd.count(c) for c in 'nbNB'))
	vals = sorted(mm.values(), reverse=stm_white)
	crit = abs(_winpct(vals[0]) - _winpct(vals[1])) if len(vals) >= 2 else 0.0
	return max(0.0, bw - ow), 128 * (24 - ph) // 24, crit


def load_regret_set(path):
	"""[(fen, {uci: cp}, best_cp, phase_bucket)] from a multi-PV regret set, in file order."""
	out = []
	with open(path, newline='') as f:
		for r in csv.DictReader(f):
			try:
				best_cp = float(r['best_cp'])
				mm = {}
				for pair in (r.get('moves') or '').split(';'):
					if ':' in pair:
						u, c = pair.rsplit(':', 1)
						mm[u] = float(c)
			except (KeyError, ValueError):
				continue
			if mm:
				out.append((r['fen'], mm, best_cp, r.get('phase_bucket', '?')))
	return out


def diff(paths):
	"""Changed-move comparison of per-position regret CSVs written by this script: the first is the base."""
	def load(p):
		with open(p, newline='') as f:
			return {r['fen']: r for r in csv.DictReader(f)}
	base = load(paths[0])
	print("base %s  positions %d" % (os.path.basename(paths[0]), len(base)))
	print("  %-44s %7s %7s %10s %10s %9s  %6s/%-6s %6s" % ("candidate / split", "changed", "%chg", "reg_base", "reg_cand",
																 "delta", "bett", "wors", "win%"))

	def psb(v):
		return ("ps1_mid_far (<=53)" if v <= 53 else "ps2_mid_EDGE (58-64)" if v <= 64
				else "ps3_end_EDGE (69-74)" if v <= 74 else "ps4_end_far (>=80)")

	def crb(v):
		return ("cr1_benign (<3%)" if v < 3 else "cr2_minor (3-8%)" if v < 8
				else "cr3_moderate (8-20%)" if v < 20 else "cr4_CRITICAL (>20%)")

	for p in paths[1:]:
		cand = load(p)
		shared = [f for f in base if f in cand]
		changed = [f for f in shared if base[f]['move'] != cand[f]['move']]

		def line(name, fs, tot):
			if not fs:
				print("  %-44s %7d" % (name, 0))
				return
			rb = sum(float(base[f]['score']) for f in fs) / len(fs)
			rc = sum(float(cand[f]['score']) for f in fs) / len(fs)
			b = sum(1 for f in fs if float(cand[f]['score']) < float(base[f]['score']) - 1e-9)
			w = sum(1 for f in fs if float(cand[f]['score']) > float(base[f]['score']) + 1e-9)
			print("  %-44s %7d %6.1f%% %10.4f %10.4f %+9.4f  %6d/%-6d %5.1f%%"
				  % (name, len(fs), 100.0 * len(fs) / max(1, tot), rb, rc, rc - rb, b, w, 100.0 * b / max(1, b + w)))

		line(os.path.basename(p), changed, len(shared))
		for key, fn in (('id', str), ('ps', lambda v: psb(int(v))), ('crit', lambda v: crb(float(v)))):
			groups = {}
			for f in shared:
				groups.setdefault(fn(base[f][key]), []).append(f)
			for g in sorted(groups):
				line("    ." + g, [f for f in groups[g] if base[f]['move'] != cand[f]['move']], len(groups[g]))


def load_positions(path):
	"""[(fen, {uci: pts}, max, id)] for STS (c8/c9) or WAC (bm), via the loaders our own harnesses use."""
	if os.path.basename(path).lower().startswith('wac'):
		out = []
		with open(path) as f:
			for line in f:
				line = line.strip()
				if not line or line.startswith('#'):
					continue
				b = chess.Board()
				try:
					ops = b.set_epd(line)
				except Exception:
					continue
				bm = ops.get('bm')
				if bm:
					out.append((b.fen(), {m.uci(): 1 for m in bm}, 1, ops.get('id', '')))
		return out
	from sts_test import load_sts_epd
	return [(fen, sm, mx, pid) for (fen, sm, mx, _theme, pid) in load_sts_epd(path)]


def main():
	if len(sys.argv) > 1 and sys.argv[1] == '--diff':
		if len(sys.argv) < 4:
			raise SystemExit("--diff <base csv> <cand csv> [<cand csv> ...]")
		diff(sys.argv[2:])
		return
	ap = argparse.ArgumentParser()
	ap.add_argument('--binary', required=True)
	ap.add_argument('--label', required=True)
	ap.add_argument('--knobs', default='', help='NAME=V,NAME=V through the Knobs option (the declared channel)')
	ap.add_argument('--nodes', default='25000,100000,249014')
	ap.add_argument('--epd', default='wac.epd,sts300.epd')
	ap.add_argument('--limit', type=int, default=0, help='first N positions only (smoke test)')
	args = ap.parse_args()

	eng = chess.engine.SimpleEngine.popen_uci(args.binary)
	try:
		if args.knobs:
			if 'Knobs' not in eng.options:
				raise SystemExit("binary has no Knobs option")
			eng.configure({'Knobs': args.knobs})
		# LONG_FORMAT is the preset the Cython ladder rows and the `bench` command use; no book.
		eng.configure({k: v for k, v in (('Preset', 'LONG_FORMAT'), ('OwnBook', False)) if k in eng.options})
		os.makedirs(os.path.join(THIS, 'results'), exist_ok=True)
		game = 0
		for suite in args.epd.split(','):
			regret = suite.endswith('.csv')   # a multi-PV regret set: score = win%-regret, lower is better
			if regret:
				positions = load_regret_set(os.path.join(THIS, 'ks_sets', suite))
			else:
				positions = load_positions(os.path.join(THIS, 'suites', suite))
			if args.limit:
				positions = positions[:args.limit]
			for n in (int(x) for x in args.nodes.split(',')):
				total = mx_total = nodes_sum = 0
				failed = 0
				rows = []
				for idx, (fen, sm, mx, pid) in enumerate(positions):
					game += 1   # a new `game` key makes python-chess send ucinewgame before this search
					try:
						res = eng.play(chess.Board(fen), chess.engine.Limit(nodes=n), game=game,
									   info=chess.engine.INFO_BASIC)
					except chess.engine.EngineError:
						failed += 1
						continue
					uci = res.move.uci() if res.move else ''
					nd = (res.info or {}).get('nodes', 0)
					nodes_sum += nd
					if regret:   # sm = {uci: cp}, mx = best cp, pid = phase bucket
						reg, ps, crit = regret_row(fen, uci, sm, mx)
						total += reg
						rows.append({'idx': idx, 'id': pid, 'move': uci, 'score': '%.6f' % reg, 'max': '',
									 'nodes': nd, 'fen': fen, 'ps': ps, 'crit': '%.4f' % crit})
						continue
					pts = sm.get(uci, 0)
					total += pts
					mx_total += mx
					rows.append({'idx': idx, 'id': pid, 'move': uci, 'score': pts, 'max': mx, 'nodes': nd, 'fen': fen})
				name = os.path.splitext(suite)[0]
				with open(os.path.join(THIS, 'results', 'uci_ladder_%s_%s_n%d.csv' % (args.label, name, n)), 'w',
						  newline='') as f:
					fields = ['idx', 'id', 'move', 'score', 'max', 'nodes', 'fen'] + (['ps', 'crit'] if regret else [])
					w = csv.DictWriter(f, fieldnames=fields)
					w.writeheader()
					w.writerows(rows)
				warn = ('   FAILED on %d -- DO NOT USE' % failed) if failed else ''
				if regret:
					print("%s nodes=%d %s mean regret: %.4f over %d  nodes/pos %.0f  knobs %s%s"
						  % (args.label, n, name.upper(), total / max(1, len(rows)), len(rows),
							 nodes_sum / float(max(1, len(rows))), args.knobs or '(none)', warn), flush=True)
					continue
				print("%s nodes=%d %s score: %d/%d (%.1f%%)  nodes/pos %.0f  knobs %s%s"
					  % (args.label, n, name.upper(), total, mx_total, 100.0 * total / max(1, mx_total),
						 nodes_sum / float(max(1, len(rows))), args.knobs or '(none)', warn), flush=True)
	finally:
		eng.quit()


if __name__ == '__main__':
	main()
