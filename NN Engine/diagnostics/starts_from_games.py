# -*- coding: utf-8 -*-
"""Starting positions from our own match games, for a change that acts only in some kind of position (no engine).

  python diagnostics/starts_from_games.py --kind stalled --want 1000 --seed 372 --out E:/chess_data/q372/stalled.epd "E:/chess_data/r36*/*_s*.pgn"

  stalled        the fifty-move clock between --clock A B, and our score between --lead A B pawns for either side
  light_bishops  the first position of a game with bishops only, at most one a side and at least one on the board, score at least --lead A

One position a game at most and one an opening pair, so that the starts are independent. A position counts only if one of OUR engines searched it
(its score is the one read). The line is a FEN with both counters: fastchess 1.8.2 keeps the clock of an EPD start (checked 2027-01-01).
⚠️ Starts chosen by a score are positions where that score was read: an arm is compared with the base on the SAME starts, never with level.

@author: Ranuja Pinnaduwage
"""
import argparse
import glob
import os
import random
import sys
from collections import Counter
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'selfplay'))
from score_vs_result import OTHERS, material


def fits(b, score, a):
	import chess
	if a.kind == 'stalled':
		return a.clock[0] <= b.halfmove_clock <= a.clock[1] and a.lead[0] <= abs(score) <= a.lead[1]
	w, bl = chess.popcount(b.bishops & b.occupied_co[True]), chess.popcount(b.bishops & b.occupied_co[False])
	return not (b.knights | b.rooks | b.queens) and 1 <= w + bl and w <= 1 and bl <= 1 and a.lead[0] <= abs(score) <= a.lead[1]


def read(job):
	import chess.pgn
	from fastchess_report import COMMENT, opening_key
	path, a = job
	rng, out = random.Random(os.path.basename(path)), []
	with open(path, encoding='utf-8', errors='replace') as f:
		while True:
			g = chess.pgn.read_game(f)
			if g is None:
				return out
			b, here = g.board(), []
			for node in g.mainline():
				m = COMMENT.match(node.comment or '')
				s = m.group('score') if m else None
				if s and 'M' not in s and not OTHERS.match(g.headers['White' if b.turn else 'Black']) and fits(b, float(s), a):
					lead = b.turn if float(s) > 0 else not b.turn
					here.append((b.fen(), material(b, lead), abs(float(s)), b.halfmove_clock, g.headers.get('Result')))
					if a.kind != 'stalled':
						break
				b.push(node.move)
			if here:
				out.append((opening_key(g), rng.choice(here)))


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument('pgn', nargs='+')
	ap.add_argument('--kind', choices=('stalled', 'light_bishops'), required=True)
	ap.add_argument('--clock', type=int, nargs=2, default=(10, 40))
	ap.add_argument('--lead', type=float, nargs=2, default=(0.7, 3.0))
	ap.add_argument('--want', type=int, default=1000)
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--jobs', type=int, default=2)
	ap.add_argument('--out', required=True)
	a = ap.parse_args()
	files = sorted(p for x in a.pgn for p in glob.glob(x))
	with Pool(a.jobs) as pool:
		got = [x for part in pool.map(read, [(p, a) for p in files], chunksize=1) for x in part]
	rng = random.Random(a.seed)
	rng.shuffle(got)
	seen, board, take = set(), set(), []
	for key, x in got:
		men = x[0].split(' ')[0]
		if key not in seen and men not in board:
			seen.add(key)
			board.add(men)
			take.append(x)
	print(f'{len(files)} files, {len(got)} games with such a position, {len(take)} after one an opening pair; {min(len(take), a.want)} written')
	take = take[:a.want]
	with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
		f.writelines(x[0] + '\n' for x in take)
	n = max(len(take), 1)
	print(f'mean lead {sum(x[2] for x in take) / n:.2f}, mean clock {sum(x[3] for x in take) / n:.1f}, drawn in the source games {100 * sum(x[4] == "1/2-1/2" for x in take) / n:.0f}%')
	for text, k in Counter(x[1] for x in take).most_common(12):
		print(f'{k:5d}  {text}')


if __name__ == '__main__':
	main()
