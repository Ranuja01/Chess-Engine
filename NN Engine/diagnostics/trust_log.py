# -*- coding: utf-8 -*-
"""The trust log: is our static eval wrong in a way that depends on what the eval says the position is made of?
(dev_notes/active/TRUST-LOG-DESIGN-2026-12-31.md; idea 4a-1 of research-2026-12-31.)

  record   replays one side's moves of real games through a `-DSV2_CORR_PROBE` build (warm tables, fixed nodes a move) with
           SV2_TRUST_LOG set: at one in --stride of the nodes where reverse futility is tested, the node's own depth is searched on a
           wide window, and a line is written with the static eval, the correction history's change, the margin, beta, that search's
           value, the king-safety counts and the FEN.
  report   groups the error (search value - eval - correction, less its mean at that remaining depth) by labels and asks two things:
             1  how much of the error's variance a label's class means explain on games they were not fitted on;
             2  THE DECISION: at the same number of reverse-futility cuts as today, how many cuts does the search contradict when the
                eval is shifted by the class mean (A), when the margin is scaled by the class spread (B), or both.
           and prints the classes themselves: where the eval is too high or too low, and where it is unreliable.
  selftest the report on made-up logs: a planted class error must be found, and a log without one must read level.

  python diagnostics/trust_log.py record --binary build_uci/chess_engine_uci_trust --pgn games.pgn --name alphaux --out a.log
  python diagnostics/trust_log.py report a.log [b.log ...]

Every class value used on a game was fitted without that game (five folds by game), and the ranges are from resampling whole games.
Labels are from the side to move's view, because the error is. A lazy node has no label in play (the lazy exit comes before king
safety), so by default a label changes nothing there: --lazy-too shows what it would be worth if it did.
Controls printed beside every label: `random` (as many classes, no meaning) and `material` (what any material table could do).

@author: Ranuja Pinnaduwage
"""
import argparse
import array
import os
import subprocess
import sys

import numpy as np

CLAMP = 2000        # millipawns either side of the eval, the probe's own window
FOLDS = 5
SHRINK = 200        # a class mean counts as if this many average samples were added
BOOT = 400
ONSET_STEPS = (0, 450, 850)   # units over the onset: none / to 450 / to 850 / above


# ── record ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def record(a):
	import chess
	import chess.pgn
	env = dict(os.environ, SV2_CP_STRIDE=str(a.stride), SV2_TRUST_LOG=a.out)
	proc = subprocess.Popen([a.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)

	def send(line):
		proc.stdin.write(line + '\n')
		proc.stdin.flush()

	def read_until(prefix):
		for line in proc.stdout:
			if line.startswith(prefix):
				return
		raise RuntimeError(f'the engine exited (code {proc.poll()}) before "{prefix}"')

	send('uci')
	read_until('uciok')
	send('setoption name OwnBook value false')
	if a.knobs:
		send(f'setoption name Knobs value {a.knobs}')
	send('isready')
	read_until('readyok')
	games = moves = seen = 0
	with open(a.pgn, encoding='utf-8', errors='replace') as f:
		while games < a.games:
			game = chess.pgn.read_game(f)
			if game is None:
				break
			seen += 1
			if seen <= a.skip:
				continue
			white, black = game.headers.get('White'), game.headers.get('Black')
			if a.name and white != black:
				if a.name not in (white, black):
					raise SystemExit(f'game {seen}: neither side is {a.name} ({white} - {black})')
				side = chess.WHITE if white == a.name else chess.BLACK
			else:   # self-play: the sides in turn
				side = chess.WHITE if seen % 2 else chess.BLACK
			board = game.board()
			start, played = f'fen {board.fen()}', []
			send('ucinewgame')
			send(f'trustmark {a.tag}{seen}')
			for move in game.mainline_moves():
				if board.turn == side:
					send(f'position {start}' + (' moves ' + ' '.join(played) if played else ''))
					send(f'go nodes {a.nodes}')
					read_until('bestmove')
					moves += 1
				board.push(move)
				played.append(move.uci())
			games += 1
	send('quit')
	proc.wait(timeout=60)
	print(f'{a.out}: {games} games, {moves} moves at {a.nodes} nodes, 1 sample in {a.stride}, {os.path.getsize(a.out) / 1e6:.0f} MB')


# ── read ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def load(paths):
	"""Arrays: num[n, 7] = rd lazy raw corr margin beta value, ks[n, 44], board[n, 13] = 6 white + 6 black piece counts and the side to
	move (1 = White), more[n, 2] = opposite bishops, pawns on one flank only; game[n]."""
	num, ks, brd, more, game = (array.array('i') for _ in range(5))   # flat, so a million lines stay small
	g, bad = -1, 0
	for path in paths:
		with open(path, encoding='ascii', errors='replace') as f:
			for line in f:
				if line.startswith('G '):
					g += 1
					continue
				p = line.split('|')
				if len(p) != 3 or not line.startswith('N ') or g < 0:
					bad += 1
					continue
				a, b, fen = p[0].split()[1:], p[1].split(), p[2].split()
				if len(a) != 7 or len(b) != 44 or len(fen) < 2:
					bad += 1
					continue
				pl = fen[0]
				num.extend(map(int, a))
				ks.extend(map(int, b))
				brd.extend([pl.count(c) for c in 'PNBRQKpnbrqk'])
				brd.append(fen[1] == 'w')
				more.extend(shape(pl))
				game.append(g)
	if bad:
		print(f'{bad} lines were not readable and are left out (a cut-off last line is normal)')
	flat = lambda x, k: np.frombuffer(x, dtype=np.int32).reshape(-1, k) if len(x) else np.zeros((0, k), dtype=np.int32)
	return flat(num, 7), flat(ks, 44), flat(brd, 13), flat(more, 2), flat(game, 1)[:, 0]


def shape(placement):
	"""(one bishop each on opposite colours, all pawns on one flank)."""
	bishops, west, east = {'B': [], 'b': []}, 0, 0
	for r, row in enumerate(placement.split('/')):
		x = 0
		for c in row:
			if c.isdigit():
				x += int(c)
				continue
			if c in 'Bb':
				bishops[c].append((r + x) & 1)
			elif c in 'Pp':
				if x < 4:
					west = 1
				else:
					east = 1
			x += 1
	ocb = len(bishops['B']) == 1 and len(bishops['b']) == 1 and bishops['B'][0] != bishops['b'][0]
	return [int(ocb), int(west + east < 2)]


# ── labels ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
CELL_NAMES = ['pieces on', 'one minor each', 'pawn ending', 'opposite bishops only', 'lone minor, no pawns']


def labels(num, ks, brd, more):
	"""name -> (class of every sample, names of the classes)."""
	n = len(num)
	stm_w = brd[:, 12] == 1
	own, opp = np.where(stm_w, 0, 1), np.where(stm_w, 1, 0)
	at = np.arange(n)
	units = lambda k: np.searchsorted(np.array(ONSET_STEPS), ks[at, 10 + k], side='left')   # 0 .. 3
	way = lambda k: (ks[at, 8 + k] > 0).astype(np.int64)                                   # a safe check exists
	ow, op, ow_way, op_way = units(own), units(opp), way(own), way(opp)
	w, b = brd[:, :6], brd[:, 6:12]
	lead_w = (num[:, 2] >= 0) == stm_w                          # the leader by the eval, as White or not
	lead = np.where(lead_w[:, None], w, b)
	pawns = np.clip(lead[:, 0], 1, 4) - 1                       # 0-1, 2, 3, 4 or more
	queens = ((w[:, 4] + b[:, 4]) > 0).astype(np.int64)
	npm = 3 * (w[:, 1] + w[:, 2] + b[:, 1] + b[:, 2]) + 5 * (w[:, 3] + b[:, 3]) + 9 * (w[:, 4] + b[:, 4])
	stage = np.digitize(npm, [14, 30, 46])                      # 0 = few pieces .. 3 = most
	wm, bm = w[:, 1] + w[:, 2], b[:, 1] + b[:, 2]
	heavy = w[:, 3] + w[:, 4] + b[:, 3] + b[:, 4]
	cell = np.zeros(n, dtype=np.int64)
	cell[(heavy == 0) & (wm <= 1) & (bm <= 1)] = 1
	cell[npm == 0] = 2
	cell[(heavy == 0) & (more[:, 0] == 1) & (wm == 1) & (bm == 1)] = 3
	cell[(lead[:, 0] == 0) & (lead[:, 3] + lead[:, 4] == 0) & (lead[:, 1] + lead[:, 2] <= 1)] = 4
	ahead = (num[:, 2] >= 0).astype(np.int64)
	u = ['calm', 'some', 'high', 'very high']
	pn = ['0-1 pawns', '2 pawns', '3 pawns', '4+ pawns']
	king = lambda who: [f'{who} king {x}{y}' for x in u for y in ('', ' + safe check')]
	out = {
		'own king': (ow * 2 + ow_way, king('own')),
		'other king': (op * 2 + op_way, king('other')),
		'ending class': (cell * 4 + pawns, [f'{c}, leader {p}' for c in CELL_NAMES for p in pn]),
		'material': (((stage * 4 + pawns) * 2 + queens) * 2 + ahead, None),
		'kings': (((ow * 2 + ow_way) * 4 + op) * 2 + op_way, None),
	}
	k = out['kings'][0]
	out['signature'] = ((((k * 5 + cell) * 4 + pawns) * 2 + queens) * 2 + ahead, None)
	rng = np.random.default_rng(1)
	out['random'] = (rng.integers(0, max(2, len(np.unique(out['signature'][0]))), n), None)
	return out


# ── fits ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def fold_of(game):
	ids = np.unique(game)
	f = np.random.default_rng(7).permutation(len(ids)) % FOLDS
	return f[np.searchsorted(ids, game)]


def crossfit(cls, e, fold):
	"""The class mean and the class spread for every sample, from the other folds; spread as a ratio to the overall one."""
	k = int(cls.max()) + 1
	mean, ratio = np.zeros(len(e)), np.ones(len(e))
	for f in range(FOLDS):
		tr, te = fold != f, fold == f
		c, x = cls[tr], e[tr]
		m0, v0 = x.mean(), x.var()
		n = np.bincount(c, minlength=k)
		m = (np.bincount(c, x, k) + SHRINK * m0) / (n + SHRINK)
		v = (np.bincount(c, (x - m[c]) ** 2, k) + SHRINK * v0) / (n + SHRINK)
		mean[te], ratio[te] = m[cls[te]] - m0, np.sqrt(v[cls[te]] / v0)
	return mean, ratio


def at_equal_cuts(score, bar, cuts):
	"""The `cuts` samples furthest over their bar."""
	over = score - bar
	kept = np.zeros(len(over), dtype=bool)
	kept[np.argpartition(-over, cuts - 1)[:cuts]] = True
	return kept


def report(paths, lazy_too):
	num, ks, brd, more, game = load(paths)
	n = len(num)
	if n < 1000:
		raise SystemExit(f'only {n} samples')
	rd, lazy, raw, corr, margin, beta, value = (num[:, i].astype(float) for i in range(7))
	ids, gi = np.unique(game, return_inverse=True)
	y = np.clip(value - raw, -CLAMP, CLAMP) - corr
	e = y.copy()
	for r in np.unique(rd):   # the mean at each remaining depth is the margins' business
		e[rd == r] -= e[rd == r].mean()
	score, bar, wrong = raw + corr, beta + margin, value < beta
	cuts = int((score >= bar).sum())
	if cuts < 100:
		raise SystemExit(f'only {cuts} cuts')
	base = at_equal_cuts(score, bar, cuts)
	bw = np.bincount(gi, (base & wrong).astype(float), len(ids))
	print(f'{n} samples from {len(ids)} games; lazy {100 * lazy.mean():.0f}%; the error beyond its mean at each depth: spread {e.std():.0f} mp')
	print(f'today: {cuts} cuts ({100 * cuts / n:.0f}% of the samples), {int(bw.sum())} contradicted by the search ({100 * bw.sum() / cuts:.2f}%); lazy among the cuts {100 * lazy[base].mean():.0f}%')
	fold, lab = fold_of(game), labels(num, ks, brd, more)
	reach = np.ones(n) if lazy_too else 1 - lazy
	draws = np.random.default_rng(3).integers(0, len(ids), (BOOT, len(ids)))
	print('\nlabel          classes  explains   wrong cuts at the same number of cuts, against today (95% range over games)')
	print('                        (held out)  A: eval + class mean      B: margin x class spread   A and B')
	for name in ('random', 'material', 'own king', 'other king', 'kings', 'ending class', 'signature'):
		cls = np.unique(lab[name][0], return_inverse=True)[1]
		mean, ratio = crossfit(cls, e, fold)
		r2 = 1 - ((e - mean) ** 2).sum() / (e ** 2).sum()
		cells = []
		for a, b in ((1, 0), (0, 1), (1, 1)):
			new = at_equal_cuts(score + a * mean * reach, beta + margin * (1 + b * (ratio - 1) * reach), cuts)
			nw = np.bincount(gi, (new & wrong).astype(float), len(ids))
			d = 100 * (nw.sum() / max(1, bw.sum()) - 1)
			bs = 100 * (nw[draws].sum(1) / np.maximum(1, bw[draws].sum(1)) - 1)
			cells.append(f'{d:+6.1f}% ({np.percentile(bs, 2.5):+.1f} … {np.percentile(bs, 97.5):+.1f})')
		print(f'{name:14s} {cls.max() + 1:6d}  {100 * r2:7.2f}%   ' + '   '.join(f'{c:24s}' for c in cells))
	print('\nThe classes (error = the search says more than the eval, millipawns, less the mean at that depth; too few = under 500 samples)')
	print(f'{"":46s}{"samples":>9s} {"games":>6s} {"error":>7s} {"± 95%":>7s} {"spread":>7s} {"worst 10%":>10s} {"wrong of its cuts":>18s}')
	for name in ('own king', 'other king', 'ending class'):
		cls, names = lab[name]
		for c in range(len(names)):
			m = cls == c
			k = int(m.sum())
			if k < 500:
				continue
			per = np.bincount(gi[m], e[m], len(ids))
			cnt = np.bincount(gi[m], minlength=len(ids))
			mu = e[m].mean()
			se = np.sqrt(((per - mu * cnt) ** 2).sum()) / k   # whole games as the unit
			cm = m & base
			print(f'{names[c]:46s}{k:9d} {int((cnt > 0).sum()):6d} {mu:+7.0f} {1.96 * se:7.0f} {e[m].std():7.0f} {np.percentile(e[m], 10):+10.0f} '
				  f'{(100 * wrong[cm].mean() if cm.any() else 0):10.2f}% of {int(cm.sum())}')


# ── selftest ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def selftest():
	import tempfile
	fens = ['r1bq1rk1/ppp2ppp/2np1n2/4p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8', '4k3/2p2p2/3b4/8/8/3N4/2P2P2/4K3 w - - 0 40',
			'8/2p2k2/8/8/8/8/2P1PK2/8 b - - 0 50', '3r2k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 30']
	for planted in (0, 1):
		rng = np.random.default_rng(5 + planted)
		with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False, encoding='ascii') as f:
			for g in range(60):
				f.write(f'G t{g}\n')
				for _ in range(1500):
					q = int(rng.integers(0, len(fens)))
					units = int(rng.choice([0, 300, 700, 1200])) if q == 0 else 0
					rd = int(rng.integers(1, 6))
					raw = int(rng.normal(0, 2500))
					beta = raw - int(rng.normal(600 * rd, 1500))
					err = rng.normal(900, 700) if planted else rng.normal(500, 1300)   # the plain log needs wrong cuts of its own
					if planted:   # own king in high danger: the eval is 0.6 pawn too high, and twice as unreliable
						if units >= 700:
							err = rng.normal(300, 1400)
					ks = [0] * 44
					ks[10] = units
					f.write(f'N {rd} 0 {raw} 0 {600 * rd} {beta} {int(raw + err)} | ' + ' '.join(map(str, ks)) + f' | {fens[q]}\n')
			path = f.name
		print(f'\n══ made-up log, {"with a planted class error (own king, high units)" if planted else "no class error: every row must read level"} ══')
		report([path], False)
		os.unlink(path)


def main():
	ap = argparse.ArgumentParser()
	sub = ap.add_subparsers(dest='cmd', required=True)
	r = sub.add_parser('record')
	r.add_argument('--binary', required=True)
	r.add_argument('--pgn', required=True)
	r.add_argument('--out', required=True)
	r.add_argument('--name', default='', help='our name in the PGN; without it, or in self-play, the sides are taken in turn')
	r.add_argument('--tag', default='g')
	r.add_argument('--knobs', default='')
	r.add_argument('--skip', type=int, default=0, help='games to pass over first (to split one PGN over several processes)')
	r.add_argument('--games', type=int, default=25)
	r.add_argument('--nodes', type=int, default=150000)
	r.add_argument('--stride', type=int, default=200)
	p = sub.add_parser('report')
	p.add_argument('logs', nargs='+')
	p.add_argument('--lazy-too', action='store_true')
	sub.add_parser('selftest')
	a = ap.parse_args()
	if a.cmd == 'record':
		record(a)
	elif a.cmd == 'report':
		report(a.logs, a.lazy_too)
	else:
		selftest()


if __name__ == '__main__':
	sys.stdout.reconfigure(encoding='utf-8')
	main()
