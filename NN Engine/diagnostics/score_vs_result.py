# -*- coding: utf-8 -*-
"""Our search's score against the real result, per KIND of position, from the match games we already have (no engine, no labels).

  read     walks fastchess PGNs, keeps one in --stride of the positions one of OUR engines searched, and writes its score, the
           game's result and what kind of position it was to an .npz.
  report   asks where the score and the results disagree:
             WHO HAS IT   a feature one side has (the bishop pair, a stuck king): how many centipawns the score is short for that side
             HOW SURE     a kind both sides share (rook endings, a locked centre): what a score there is worth against the usual
             BY THE CLOCK how a score's worth fades with the moves since the last capture or pawn move
             PLAINLY      what +1.00 is worth in each kind, against a middlegame score (HOW SURE compares inside a stage, this does not)
           beside a baseline that already knows the score, the stage of the game, the colour and the opponent's strength.
  stalled  the drawn games in which one of our engines read a clear lead while the fifty-move clock ran: which material, with an example.
           A short list of endings we take for won. Some are dead draws we do not know, some are wins we cannot make.
  selftest made-up games whose scores are exactly right except for two planted errors: both must be found, all else must read level.

  python diagnostics/score_vs_result.py read --out E:/chess_data/svr/a.npz --set self=E:/chess_data/r365/N_*.pgn --set sf11=E:/chess_data/r366/a1.1_*.pgn
  python diagnostics/score_vs_result.py report E:/chess_data/svr/a.npz
  python diagnostics/score_vs_result.py stalled --jobs 3 "E:/chess_data/r366/a1.*_s*.pgn"

How to read it. A label is worth following only if it is clear pooled (|z| >= 3: about 25 labels are tried), has the same sign in every
set, and survives beside the other labels (`with the others`). The ranges treat the two games of an opening as one unit, since the
positions of a game share one result. It says WHERE we are wrong, not why, and the eval and the search are not told apart.
How it lies. In self-play both sides share a blind spot, so an advantage neither side can use reads as no advantage: a set against other
engines belongs beside it. Matches end a won game at 10 pawns (three moves) and a level one at 0.10 (eight moves after move 40), by the
engines' own scores: harmless inside --cap, but do NOT drop the last moves of games, that would select positions by how the game ended.

@author: Ranuja Pinnaduwage
"""
import argparse
import glob
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'selfplay'))

RESULT = {'1-0': 1.0, '0-1': 0.0, '1/2-1/2': 0.5}
OTHERS = re.compile(r'^(sf|stockfish|berserk|weiss|ethereal|mediocre)', re.I)   # engines whose scores are not ours
STAGES = ['few pieces', 'ending', 'middlegame', 'most pieces on']
SIGNED = ['bishop pair', 'more passed pawns', 'a passed pawn on the 6th or 7th', 'rook against a minor', 'queen against pieces',
		  'a piece against pawns', 'ahead in material', 'more isolated pawns', 'king in the centre, cannot castle', 'king off its two home ranks']
SHARED = ['queens off', 'pawn ending', 'rook ending', 'minor piece ending', 'rook and minor ending', 'queen ending', 'opposite bishops only',
		  'pawns on one flank', 'centre in tension', 'centre locked', 'centre cleared', 'centre open', 'kings on opposite wings',
		  'fifty-move count over 20']


# ── reading games ────────────────────────────────────────────────────────────────────────────────────────────────────────
def centre(b):
	"""The centre's class, by the definitions of _position_class.py (which cannot be imported: it runs and writes its files)."""
	import chess
	wp, bp = b.pawns & b.occupied_co[chess.WHITE], b.pawns & b.occupied_co[chess.BLACK]
	de = chess.BB_FILE_D | chess.BB_FILE_E

	def hits(pawns, c):
		m = 0
		for sq in chess.scan_forward(pawns):
			m |= chess.BB_PAWN_ATTACKS[c][sq]
		return m

	contact = (hits(wp, chess.WHITE) & bp | hits(bp, chess.BLACK) & wp) & de
	contact |= hits(wp & de, chess.WHITE) & bp | hits(bp & de, chess.BLACK) & wp
	open_files = sum(not b.pawns & f for f in chess.BB_FILES)
	if contact:
		return 'centre_tension'
	if open_files <= 1 and chess.popcount(wp & bp >> 8 & (de | chess.BB_FILE_C | chess.BB_FILE_F)) >= 2:
		return 'centre_locked'
	if not b.pawns & de:
		return 'centre_cleared'
	return 'centre_open' if open_files >= 2 and chess.popcount(b.pawns) <= 10 else 'other'


def kinds(b):
	"""(stage, SIGNED as +1 White has it / -1 Black has it / 0, SHARED as 0/1) of one position."""
	import chess
	W, B = chess.WHITE, chess.BLACK
	occ = b.occupied_co
	cnt = lambda bb, c: chess.popcount(bb & occ[c])
	n, bi, r, q, p = [(cnt(x, W), cnt(x, B)) for x in (b.knights, b.bishops, b.rooks, b.queens, b.pawns)]
	minor = (n[0] + bi[0], n[1] + bi[1])
	npm = [3 * minor[c] + 5 * r[c] + 9 * q[c] for c in (0, 1)]
	stage = sum(npm[0] + npm[1] >= x for x in (14, 30, 46))
	sign = lambda w, bl: int(w > bl) - int(w < bl)

	passed, far, isolated = [0, 0], [0, 0], [0, 0]
	for side, c in enumerate((W, B)):
		own, foe = b.pawns & occ[c], b.pawns & occ[not c]
		for sq in chess.scan_forward(own):
			f, rk = chess.square_file(sq), chess.square_rank(sq)
			near = chess.BB_FILES[f] | (chess.BB_FILES[f - 1] if f else 0) | (chess.BB_FILES[f + 1] if f < 7 else 0)
			ahead = 0
			for x in (range(rk + 1, 8) if c == W else range(0, rk)):
				ahead |= chess.BB_RANKS[x]
			if not foe & near & ahead:
				passed[side] += 1
				far[side] |= (rk if c == W else 7 - rk) >= 5
			isolated[side] += not own & near & ~chess.BB_FILES[f]

	dm, dr, dq = minor[0] - minor[1], r[0] - r[1], q[0] - q[1]
	dp = p[0] - p[1]
	stuck, astray, wing = [0, 0], [0, 0], [0, 0]
	for side, c in enumerate((W, B)):
		k = b.king(c)
		f, rk = chess.square_file(k), chess.square_rank(k) if c == W else 7 - chess.square_rank(k)
		pieces_on = q[1 - side] > 0 and npm[1 - side] >= 15     # the other side still has a queen and company
		stuck[side] = int(pieces_on and rk <= 1 and 3 <= f <= 5 and not b.has_castling_rights(c))
		astray[side] = int(pieces_on and rk >= 2)
		wing[side] = -1 if f <= 2 else 1 if f >= 6 else 0
	signed = [
		sign(bi[0] >= 2, bi[1] >= 2),
		sign(passed[0], passed[1]),
		sign(far[0], far[1]),
		sign(dr, 0) if dr * dm < 0 and not dq else 0,
		sign(dq, 0) if dq and dq * (5 * dr + 3 * dm) < 0 else 0,
		sign(dm, 0) if dm * dp < 0 and not dr and not dq else 0,
		sign(npm[0] + p[0], npm[1] + p[1]),
		sign(isolated[0], isolated[1]),
		sign(stuck[0], stuck[1]),
		sign(astray[0], astray[1]),
	]
	queens, rooks, minors = sum(q) > 0, sum(r) > 0, sum(minor) > 0
	cls = centre(b)
	light = lambda c: bool(b.bishops & occ[c] & chess.BB_LIGHT_SQUARES)
	west = b.pawns & (chess.BB_FILE_A | chess.BB_FILE_B | chess.BB_FILE_C | chess.BB_FILE_D)
	shared = [
		not queens,
		not queens and not rooks and not minors,
		rooks and not queens and not minors,
		minors and not queens and not rooks,
		rooks and minors and not queens and sum(npm) <= 26,
		queens and not rooks and not minors,
		not queens and not rooks and bi == (1, 1) and n == (0, 0) and light(W) != light(B),
		b.pawns != 0 and (west == 0 or west == b.pawns),
		cls == 'centre_tension', cls == 'centre_locked', cls == 'centre_cleared', cls == 'centre_open',
		queens and wing[0] * wing[1] < 0,
		b.halfmove_clock > 20,
	]
	return stage, signed, [int(bool(x)) for x in shared]


def read_file(job):
	import chess.pgn
	from fastchess_report import COMMENT, opening_key
	path, stride, cap, skip = job
	rows, games, bad = [], 0, 0
	with open(path, encoding='utf-8', errors='replace') as f:
		while True:
			g = chess.pgn.read_game(f)
			if g is None:
				break
			y = RESULT.get(g.headers.get('Result'))
			if y is None:
				bad += 1
				continue
			names = (g.headers['White'], g.headers['Black'])
			ours = [not OTHERS.match(x) for x in names]
			edge = ours[0] - ours[1]                              # +1 / -1: White / Black is ours and the other is not
			key, seen = opening_key(g), 0
			b = g.board()
			for i, node in enumerate(g.mainline()):
				m = COMMENT.match(node.comment or '')
				white = b.turn
				s = m.group('score') if m else None
				if s and 'M' not in s and i >= skip and ours[0 if white else 1] and not b.is_check():
					cp = 100 * float(s) * (1 if white else -1)
					if abs(cp) <= cap:
						seen += 1
						if (seen + games) % stride == 0:
							stage, signed, shared = kinds(b)
							rows.append((games, key, edge, y, cp, stage, signed, shared, b.halfmove_clock))
				b.push(node.move)
			games += 1
	return path, games, bad, rows


def read(a):
	jobs, set_of, names = [], {}, []
	for item in a.set:
		name, _, pattern = item.partition('=')
		files = sorted(glob.glob(pattern))
		if not files:
			raise SystemExit(f'no files match {pattern}')
		names.append(name)
		for p in files:
			jobs.append((p, a.stride, a.cap, a.skip))
			set_of[p] = len(names) - 1
	col = {k: [] for k in ('set', 'unit', 'game', 'edge', 'y', 'cp', 'stage', 'signed', 'shared', 'clock')}
	units, ngames = {}, 0
	with Pool(a.jobs) as pool:
		for path, games, bad, rows in pool.imap(read_file, jobs):
			print(f'{os.path.basename(path)}: {games} games, {len(rows)} positions' + (f', {bad} without a result' if bad else ''), flush=True)
			for g, key, edge, y, cp, stage, signed, shared, clock in rows:
				for k, v in zip(col, (set_of[path], units.setdefault((path, key), len(units)), ngames + g, edge, y, cp, stage, signed, shared, clock)):
					col[k].append(v)
			ngames += games
	os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
	np.savez_compressed(a.out, names=np.array(names), **{k: np.array(v) for k, v in col.items()})
	print(f'{len(col["y"])} positions from {ngames} games -> {a.out}')


def material(b, lead):
	"""'B+1 v +1': the pieces and the number of pawns of the side that leads, then of the other."""
	import chess

	def side(c):
		o = b.occupied_co[c]
		return ''.join(x * chess.popcount(bb & o) for x, bb in zip('QRBN', (b.queens, b.rooks, b.bishops, b.knights))) + f'+{chess.popcount(b.pawns & o)}'

	text = f'{side(lead)} v {side(not lead)}'
	w, bl = b.bishops & b.occupied_co[chess.WHITE], b.bishops & b.occupied_co[chess.BLACK]
	if not (b.knights | b.rooks | b.queens) and chess.popcount(w) == chess.popcount(bl) == 1:
		text += ' opposite' if bool(w & chess.BB_LIGHT_SQUARES) != bool(bl & chess.BB_LIGHT_SQUARES) else ' same colour'
	return text


def stalled_file(job):
	import chess.pgn
	from fastchess_report import COMMENT
	path, lead, clock = job
	found, games = [], 0
	with open(path, encoding='utf-8', errors='replace') as f:
		while True:
			g = chess.pgn.read_game(f)
			if g is None:
				return games, found
			games += 1
			if g.headers.get('Result') != '1/2-1/2':
				continue
			b = g.board()
			for node in g.mainline():
				m = COMMENT.match(node.comment or '')
				s = m.group('score') if m else None
				if s and 'M' not in s and b.halfmove_clock >= clock and abs(float(s)) >= lead and not OTHERS.match(g.headers['White' if b.turn else 'Black']):
					found.append((material(b, b.turn if float(s) > 0 else not b.turn), abs(float(s)), b.fen()))
					break
				b.push(node.move)


def stalled(a):
	files = sorted(p for x in a.pgn for p in glob.glob(x))
	with Pool(a.jobs) as pool:
		got = pool.map(stalled_file, [(p, a.lead, a.clock) for p in files], chunksize=1)
	games, by = sum(n for n, _ in got), {}
	for _, found in got:
		for text, score, fen in found:
			by.setdefault(text, []).append((score, fen))
	total = sum(len(v) for v in by.values())
	print(f'{games} games; drawn after we read {a.lead:.2f} or more at clock {a.clock} or more: {total} ({100 * total / max(games, 1):.1f} per 100)')
	for text, v in sorted(by.items(), key=lambda t: -len(t[1]))[:a.top]:
		print(f'{len(v):4d}  {text:28s} mean {sum(x for x, _ in v) / len(v):.2f}   {v[0][1]}')


# ── the fit ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def fit(X, y, unit):
	"""Logistic regression of the result (0, 1/2, 1) on X; the errors come from whole units, not single positions."""
	w = np.zeros(X.shape[1])
	for _ in range(30):
		p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
		H = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1])
		step = np.linalg.solve(H, X.T @ (y - p))
		w += step
		if np.abs(step).max() < 1e-8:
			break
	U = np.zeros((unit.max() + 1, X.shape[1]))
	np.add.at(U, unit, X * (y - p)[:, None])
	Hi = np.linalg.inv(H)
	return w, np.sqrt(np.maximum(np.diag(Hi @ (U.T @ U) @ Hi), 0))


def baseline(d):
	"""Per set: the colour, our strength against that opponent, and what a pawn of score is worth at each stage."""
	cols, slope_at = [], []
	pawns = d['cp'] / 100.0
	for s in np.unique(d['set']):
		m = (d['set'] == s).astype(float)
		cols.append(m)
		if (d['edge'] * m).any():
			cols.append(d['edge'] * m)
		for st in range(len(STAGES)):
			c = m * (d['stage'] == st)
			if c.any():
				slope_at.append((s, st, len(cols)))
				cols.append(c * pawns)
	return np.stack(cols, 1), slope_at


def measure(d, least):
	"""name -> (kind, positions, games, value, its error) for every label with enough games; alone and with the others."""
	X, slope_at = baseline(d)
	unit = np.unique(d['unit'], return_inverse=True)[1]
	w0, _ = fit(X, d['y'], unit)
	worth = np.zeros(len(d['y']))                                 # what a pawn is worth at each position (log odds)
	for s, st, c in slope_at:
		worth[(d['set'] == s) & (d['stage'] == st)] = w0[c]
	labels = []
	for kind, names, table in (('who', SIGNED, d['signed']), ('sure', SHARED, d['shared'])):
		for j, name in enumerate(names):
			on = table[:, j] != 0
			games = len(np.unique(d['game'][on]))
			if games < least:
				continue
			col = table[:, j].astype(float) * (1 if kind == 'who' else d['cp'] / 100.0)
			unit_worth = worth[on].mean()                         # turns log odds into pawns, or into a share of the usual worth
			labels.append((name, kind, int(on.sum()), games, col, unit_worth))
	out = {}
	if not labels:
		return out, w0, slope_at
	wj, ej = fit(np.column_stack([X] + [x[4] for x in labels]), d['y'], unit)
	for i, (name, kind, n, games, col, u) in enumerate(labels):
		w, e = fit(np.column_stack([X, col]), d['y'], unit)
		k = X.shape[1] + i
		out[name] = (kind, n, games, w[-1] / u, e[-1] / u, wj[k] / u, ej[k] / u)
	return out, w0, slope_at


CLOCK = [0, 5, 10, 15, 21, 31, 41, 61]                         # first half-move of each step


def by_the_clock(d, names):
	"""A score's worth at each step of the fifty-move clock, as a share of its worth just after a capture or a pawn move."""
	print('\nBY THE CLOCK: what a score is worth, as a share of the same score at clock 0-4 (± 95%), by half-moves since a capture or a pawn move')
	step = np.searchsorted(CLOCK, d['clock'], 'right') - 1
	head = [f'{a}-{b - 1}' for a, b in zip(CLOCK, CLOCK[1:])] + [f'{CLOCK[-1]}+']
	print(f'{"":24s}' + ''.join(f'{x:>14s}' for x in head))
	few = d['stage'] <= 1
	cuts = [('all', few | True), ('few pieces, ending', few), ('middlegame and up', ~few), ('ahead by under 1.50', np.abs(d['cp']) < 150),
			('ahead by 1.50 and up', np.abs(d['cp']) >= 150)] + [(x, d['set'] == i) for i, x in enumerate(names)]
	for title, m in cuts:
		e = {k: v[m] for k, v in d.items()}
		X, slope_at = baseline(e)
		st, pawns = step[m], e['cp'] / 100.0
		steps = [k for k in range(1, len(CLOCK)) if len(np.unique(e['game'][st == k])) >= 150]
		unit = np.unique(e['unit'], return_inverse=True)[1]
		w, err = fit(np.column_stack([X] + [pawns * (st == k) for k in steps]), e['y'], unit)
		worth = np.zeros(len(pawns))
		for s, g, c in slope_at:
			worth[(e['set'] == s) & (e['stage'] == g)] = w[c]
		out = ['100%'] + ['-'] * (len(CLOCK) - 1)
		for i, k in enumerate(steps):
			u = worth[st == k].mean()
			out[k] = f'{100 + 100 * w[X.shape[1] + i] / u:.0f}% ±{196 * err[X.shape[1] + i] / u:.0f}'
		print(f'{title:24s}' + ''.join(f'{x:>14s}' for x in out))
	print(f'{"positions":24s}' + ''.join(f'{(step == k).sum():14d}' for k in range(len(CLOCK))))


def plainly(d, least):
	"""The worth of +1.00 in each kind on its own, as a share of a middlegame score's; with and without a running clock."""
	pawns = d['cp'] / 100.0

	def slope(m):
		if len(np.unique(d['game'][m])) < least:
			return None
		X = [(d['set'] == s)[m].astype(float) for s in np.unique(d['set'][m])]
		X += [x * d['edge'][m] for x in list(X) if (x * d['edge'][m]).any()]
		w, e = fit(np.column_stack(X + [pawns[m]]), d['y'][m], np.unique(d['unit'][m], return_inverse=True)[1])
		return w[-1], e[-1]

	mid = slope(d['stage'] == 2)[0]
	early = d['clock'] <= 20
	print(f'\nPLAINLY: what a score is worth against a middlegame score (there +1.00 = {100 / (1 + np.exp(-mid)):.0f}%), ± 95%')
	print(f'{"":28s}{"all":>14s}{"clock to 20":>14s}{"clock over 20":>15s}')
	rows = [(STAGES[g], d['stage'] == g) for g in range(len(STAGES))]
	rows += [(f'{STAGES[g]}, queens {q}', (d['stage'] == g) & ((d['shared'][:, 0] == 1) == (q == 'off'))) for g in range(3) for q in ('on', 'off')]
	rows += [(x, d['shared'][:, j] == 1) for j, x in enumerate(SHARED) if x != 'fifty-move count over 20']
	for title, m in rows:
		cells = [slope(k) for k in (m, m & early, m & ~early)]
		print(f'{title:28s}' + ''.join(f'{"-" if c is None else f"{100 * c[0] / mid:.0f}% ±{196 * c[1] / mid:.0f}":>{w}s}' for c, w in zip(cells, (14, 14, 15))))


def report(d, names, least):
	ng = len(np.unique(d['game']))
	print(f'{len(d["y"])} positions from {ng} games: ' + ', '.join(
		f'{x} {len(np.unique(d["game"][d["set"] == i]))}' for i, x in enumerate(names)))
	pooled, w0, slope_at = measure(d, least)
	parts = []
	if len(names) > 1:
		for i in range(len(names)):
			m = d['set'] == i
			parts.append(measure({k: v[m] for k, v in d.items()}, least)[0])
	print('\nWhat a score of +1.00 is worth (expected result, before the opponent\'s strength):')
	for i, x in enumerate(names):
		print(f'  {x:14s}' + ' · '.join(f'{STAGES[st]} {100 / (1 + np.exp(-w0[c])):.0f}%' for s, st, c in slope_at if s == i))
	for kind, title, scale, unit in (('who', 'WHO HAS IT: the score is short by this much for the side that has it (centipawns; minus = the score is too high for it)', 100, 'cp'),
									 ('sure', 'HOW SURE: a score here is worth this much more or less than the usual at its stage (percent; minus = the score promises too much)', 100, '%')):
		print('\n' + title)
		print(f'{"":36s}{"positions":>10s}{"games":>7s}{"alone":>8s}{"± 95%":>7s}{"z":>6s}{"with the others":>17s}{"z":>6s}' + ''.join(f'{x + " (z)":>16s}' for x in names[:len(parts)]))
		rows = [(k, v) for k, v in pooled.items() if v[0] == kind]
		for k, (_, n, games, v, e, vj, ej) in sorted(rows, key=lambda r: -abs(r[1][3] / r[1][4])):
			per = []
			for p in parts:
				per.append(f'{scale * p[k][3]:+.0f} ({p[k][3] / p[k][4]:+.1f})' if k in p else '-')
			follow = abs(v / e) >= 3 and abs(vj / ej) >= 2 and all(k not in p or p[k][3] * v > 0 for p in parts)
			print(f'{k:36s}{n:10d}{games:7d}{scale * v:+8.0f}{scale * 1.96 * e:7.0f}{v / e:+6.1f}{scale * vj:+17.0f}{vj / ej:+6.1f}'
				  + ''.join(f'{x:>16s}' for x in per) + ('   <- follow' if follow else ''))
	if 'clock' in d:
		by_the_clock(d, names)
		plainly(d, least)
	return pooled


# ── selftest ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def made_up(rng, games, plies, planted):
	"""Games whose true winning chance is a fair walk to the result, so the score is exactly right unless an error is planted."""
	t = np.arange(plies) / plies
	walk = np.cumsum(rng.normal(0, np.sqrt(1 / plies), (games, plies + 1)), 1)
	y = (walk[:, -1] > 0).astype(float)
	from math import erf
	phi = np.vectorize(lambda x: 0.5 * (1 + erf(x / 2 ** 0.5)))
	p = np.clip(phi(walk[:, :-1] / np.sqrt(1 - t)), 1e-6, 1 - 1e-6)
	cp = 100 * np.log(p / (1 - p))                                 # one pawn = one unit of log odds
	signed = np.repeat(rng.integers(-1, 2, (games, 1, len(SIGNED))), plies, 1)
	shared = np.repeat(rng.integers(0, 2, (games, 1, len(SHARED))), plies, 1)
	if planted:
		cp = cp - 40 * signed[:, :, 0]                             # blind to 40 centipawns of the first feature
		cp = np.where(shared[:, :, 0] == 1, cp / 0.7, cp)          # scores 1/0.7 times too large in the first kind
	d = dict(set=np.zeros(games * plies, int), unit=np.repeat(np.arange(games), plies), game=np.repeat(np.arange(games), plies),
			 edge=np.zeros(games * plies, int), y=np.repeat(y, plies), cp=cp.ravel(), stage=np.tile((t * 4).astype(int), games),
			 signed=signed.reshape(-1, len(SIGNED)), shared=shared.reshape(-1, len(SHARED)))
	keep = np.abs(d['cp']) <= 600
	return {k: v[keep] for k, v in d.items()}


def selftest():
	rng = np.random.default_rng(5)
	got = report(made_up(rng, 4000, 24, True), ['made up'], 100)
	a, b = got[SIGNED[0]], got[SHARED[0]]
	ok = abs(100 * a[3] - 40) < 3 * 100 * a[4] and a[3] / a[4] > 4 and abs(100 * b[3] + 30) < 3 * 100 * b[4] and b[3] / b[4] < -4
	print(f'\nplanted +40 cp: read {100 * a[3]:+.0f}; planted -30%: read {100 * b[3]:+.0f}: {"found" if ok else "NOT FOUND"}')
	z = []
	for _ in range(12):
		z += [v[3] / v[4] for v in measure(made_up(rng, 1000, 24, False), 100)[0].values()]
	z = np.array(z)
	level = 0.85 < z.std() < 1.15 and abs(z.mean()) < 0.2
	print(f'nothing planted, {len(z)} readings: z mean {z.mean():+.2f}, spread {z.std():.2f} (should be 0 and 1), beyond 3: {(abs(z) > 3).sum()}: {"level" if level else "NOT LEVEL"}')
	import chess
	for fen in ('r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/2N2N2/PPP2PPP/R1BQ1RK1 w - - 0 9', '8/5k2/4b3/2p5/2P1P3/3BK3/8/8 b - - 24 60',
				'1q4r1/1p1k1p1p/1Q2pBp1/1PRn4/3P4/7P/5PP1/6K1 w - - 7 32'):
		b = chess.Board(fen)
		s, si, sh = kinds(b)
		s2, si2, sh2 = kinds(b.mirror())
		ok &= s == s2 and si == [-x for x in si2] and sh == sh2
		print(fen, '|', STAGES[s], '|', [(SIGNED[i], x) for i, x in enumerate(si) if x], [SHARED[i] for i, x in enumerate(sh) if x])
	print('selftest', 'passed' if ok and level else 'FAILED')
	return 0 if ok and level else 1


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest='cmd', required=True)
	r = sub.add_parser('read')
	r.add_argument('--set', action='append', required=True, metavar='NAME=GLOB')
	r.add_argument('--out', required=True)
	r.add_argument('--stride', type=int, default=4, help='keep one in this many searched positions')
	r.add_argument('--cap', type=float, default=600, help='leave out scores beyond this many centipawns')
	r.add_argument('--skip', type=int, default=8, help='leave out this many first plies')
	r.add_argument('--jobs', type=int, default=1, help='files read at once (1 while timed games run)')
	p = sub.add_parser('report')
	p.add_argument('npz')
	p.add_argument('--least', type=int, default=200, help='leave out labels seen in fewer games')
	t = sub.add_parser('stalled')
	t.add_argument('pgn', nargs='+')
	t.add_argument('--lead', type=float, default=2.0)
	t.add_argument('--clock', type=int, default=30)
	t.add_argument('--top', type=int, default=25)
	t.add_argument('--jobs', type=int, default=1)
	sub.add_parser('selftest')
	a = ap.parse_args()
	if a.cmd == 'read':
		return read(a)
	if a.cmd == 'selftest':
		return selftest()
	if a.cmd == 'stalled':
		return stalled(a)
	z = np.load(a.npz)
	report({k: z[k] for k in z.files if k != 'names'}, list(z['names']), a.least)


if __name__ == '__main__':
	sys.exit(main())
