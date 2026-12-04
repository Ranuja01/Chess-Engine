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
"""
import argparse
import csv
import os
import sys

THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS)
import chess
import chess.engine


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
					pts = sm.get(uci, 0)
					total += pts
					mx_total += mx
					nodes_sum += nd
					rows.append({'idx': idx, 'id': pid, 'move': uci, 'score': pts, 'max': mx, 'nodes': nd, 'fen': fen})
				name = os.path.splitext(suite)[0]
				with open(os.path.join(THIS, 'results', 'uci_ladder_%s_%s_n%d.csv' % (args.label, name, n)), 'w',
						  newline='') as f:
					w = csv.DictWriter(f, fieldnames=['idx', 'id', 'move', 'score', 'max', 'nodes', 'fen'])
					w.writeheader()
					w.writerows(rows)
				warn = ('   FAILED on %d -- DO NOT USE' % failed) if failed else ''
				print("%s nodes=%d %s score: %d/%d (%.1f%%)  nodes/pos %.0f  knobs %s%s"
					  % (args.label, n, name.upper(), total, mx_total, 100.0 * total / max(1, mx_total),
						 nodes_sum / float(max(1, len(rows))), args.knobs or '(none)', warn), flush=True)
	finally:
		eng.quit()


if __name__ == '__main__':
	main()
