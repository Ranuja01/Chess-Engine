# -*- coding: utf-8 -*-
"""When a game turned, whose score moved first: ours or the opponent's? Read from match games in which BOTH engines print their score.

  read      walks the fastchess PGNs of one match and writes every searched move (the mover's own score, depth, kind of position, FEN) to an .npz.
  report    puts both engines on one scale (each engine's score -> the expected result for US, fitted per match and stage), finds for every decided
            game the ply from which each engine's expectation stays past a line, and compares the two plies: overall, by stage, depth and kind.
  show      prints the moves around the turn of the games picked for reading (the largest gaps), with both opinions side by side.
  selftest  made-up games where we lag 8 plies in one kind of position and the opponent's pawn is 1.5 of ours: the lag must be found there only.

  python diagnostics/who_saw_it_first.py read --pgn "E:/chess_data/r366/a1.1_s*.pgn" --out E:/chess_data/svr/who_a1.1.npz
  python diagnostics/who_saw_it_first.py report E:/chess_data/svr/who_a1.1.npz E:/chess_data/svr/who_a1.5.1.npz
  python diagnostics/who_saw_it_first.py show E:/chess_data/svr/who_a1.1.npz E:/chess_data/svr/who_a1.5.1.npz

How to read it. gap = the ply we saw it minus the ply they saw it (plus = they were first; always odd, +-1 is "together"). The winner may
simply see a result first, so the number that counts is `late` = (mean gap in lost games + mean gap in won games) / 2: the plies we are
behind whichever way the game goes. Ranges draw the opening pairs again as whole units.
How it lies. (1) The fit is made on the same games it is used on, and a score that is too hopeful in one kind of position is NOT corrected
there: that is the point, but it also means a kind with an unusual draw rate shifts both engines. (2) A game is adjudicated by the scores
themselves, so the last plies are not free evidence. (3) "Seen for good" lets one late wobble move the ply a long way; the "first time"
rule errs the other way; read both. (4) It says who was first, not who was right to be: a pessimist is "first" in every game it loses.
The won games are the control for that. (5) Depths of two engines are not the same unit; only the difference from the usual is read.

@author: Ranuja Pinnaduwage
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'selfplay'))
from score_vs_result import RESULT, STAGES, SIGNED, SHARED, kinds, fit   # noqa: E402

CAP, KNOT = 8.0, 1.5        # scores are cut at CAP pawns (a mate counts as CAP); the curve has one slope below KNOT and one above
LINE, OTHER_LINES = 1.5, (1.0, 2.0)   # how far past the match's base (log odds) an opinion must be to count as "seen"
CUT, CLEAR = 24, 6          # gaps are cut at CUT plies for means; CLEAR plies or more is "clearly first"
DRAWS = 300                 # how often the opening pairs are drawn again for a range


def logit(p):
	return np.log(p / (1 - p))


def sigmoid(x):
	return 1 / (1 + np.exp(-x))


# ── reading games ────────────────────────────────────────────────────────────────────────────────────────────────────────
def read(a):
	"""One row per searched move of either engine. Signed kinds are turned to OUR side: +1 we have it, -1 they have it."""
	import chess
	import chess.pgn
	from fastchess_report import COMMENT, opening_key
	files = sorted(glob.glob(a.pgn))
	if not files:
		raise SystemExit(f'no files match {a.pgn}')
	rows = {k: [] for k in ('g', 'ply', 'us', 's', 'depth', 'stage', 'signed', 'shared', 'fen', 'san')}
	games = {k: [] for k in ('gy', 'gwhite', 'gunit', 'gname')}
	units, left_out = {}, 0
	for path in files:
		seed = os.path.splitext(os.path.basename(path))[0]
		with open(path, encoding='utf-8', errors='replace') as f:
			while True:
				g = chess.pgn.read_game(f)
				if g is None:
					break
				res = RESULT.get(g.headers.get('Result'))
				ours = [g.headers.get(x, '').lower().startswith('alphaux') for x in ('White', 'Black')]
				if res is None or sum(ours) != 1:               # an unfinished game, or not one of our matches
					left_out += 1
					continue
				gi, white = len(games['gy']), ours[0]
				games['gy'].append(res if white else 1 - res)
				games['gwhite'].append(int(white))
				games['gunit'].append(units.setdefault((path, opening_key(g)), len(units)))
				games['gname'].append(f'{seed} round {g.headers.get("Round", "?")}')
				b, flip = g.board(), 1 if white else -1
				for i, node in enumerate(g.mainline()):
					m = COMMENT.match(node.comment or '')
					if m and m.group('score') and int(m.group('depth')) > 0:
						sc = m.group('score')
						val = (-CAP if sc.startswith('-') else CAP) if 'M' in sc else float(sc)
						stage, signed, shared = kinds(b)
						for k, v in zip(rows, (gi, i, int((b.turn == chess.WHITE) == white), val, int(m.group('depth')), stage,
											   [flip * x for x in signed], shared, b.fen(), b.san(node.move))):
							rows[k].append(v)
					b.push(node.move)
		print(f'{seed}: {len(games["gy"])} games so far', flush=True)
	os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
	np.savez_compressed(a.out, **{k: np.array(v) for k, v in {**rows, **games}.items()})
	print(f'{len(rows["g"])} searched moves from {len(games["gy"])} games ({left_out} left out) -> {a.out}')


# ── one scale: each engine's score -> the expected result for us ─────────────────────────────────────────────────────────
def design(s, stage, white, stages):
	"""Per stage a level and two slopes (below and above KNOT pawns), plus our colour. s is the score from OUR side."""
	s = np.clip(s, -CAP, CAP)
	lo = np.clip(s, -KNOT, KNOT)
	cols = [white]
	for st in stages:
		m = (stage == st).astype(float)
		cols += [m, m * lo, m * (s - lo)]
	return np.stack(cols, 1)


def opinions(M):
	"""Adds to a match: E (the mover's expectation of OUR result), Eus / Ethem (each engine's standing opinion at every row), the curves,
	the first and last row of every game, and the depth difference against the usual."""
	us = M['us'].astype(bool)
	g = M['g']
	y, white = M['gy'][g], M['gwhite'][g].astype(float)
	ours = np.where(us, M['s'], -M['s'])
	M['stages'] = [st for st in range(len(STAGES)) if (M['stage'] == st).sum() >= 50]
	M['E'], M['curve'] = np.full(len(g), np.nan), {}
	for who, rows in (('us', us), ('them', ~us)):
		rows = rows & np.isin(M['stage'], M['stages'])
		w, _ = fit(design(ours[rows], M['stage'][rows], white[rows], M['stages']), y[rows], M['gunit'][g][rows])
		M['E'][rows] = sigmoid(design(ours[rows], M['stage'][rows], white[rows], M['stages']) @ w)
		M['curve'][who] = w
	# the other engine's opinion stands from its last move: the row before, if that row is the same game and the other mover
	ok = np.r_[False, (g[1:] == g[:-1]) & (us[1:] != us[:-1])]
	before = lambda x: np.where(ok, np.r_[np.nan, x[:-1]], np.nan)
	other, depth_other = before(M['E']), before(M['depth'].astype(float))
	M['Eus'], M['Ethem'] = np.where(us, M['E'], other), np.where(us, other, M['E'])
	dd = np.where(us, M['depth'] - depth_other, depth_other - M['depth'])
	M['usual'] = {st: np.nanmedian(dd[M['stage'] == st]) for st in M['stages']}
	M['rel'] = dd - np.array([M['usual'].get(st, np.nan) for st in M['stage']])
	M['first'] = np.searchsorted(g, np.arange(len(M['gy'])))
	M['last'] = np.searchsorted(g, np.arange(len(M['gy'])), side='right')
	M['base'] = logit(M['gy'].mean())
	return M


def seen(E, ply, line, down, rule):
	"""The ply from which an engine's opinions are past the line: for good ('good'), or for the first time ('first'). nan = never."""
	hit = (E <= line) if down else (E >= line)
	if not len(hit) or not hit.any():
		return np.nan
	if rule == 'first':
		return ply[np.argmax(hit)]
	if not hit[-1]:
		return np.nan
	miss = np.nonzero(~hit)[0]
	return ply[miss[-1] + 1] if len(miss) else ply[0]


def game_table(matches, d, rule, least_depth=0):
	"""One line per game over all matches: when each engine saw the result, the gap, and what the position was at the moment
	(the ply the first of the two saw it). Opinions from a search shallower than least_depth are passed over (the one before stands)."""
	T = {k: [] for k in ('match', 'gi', 'unit', 'y', 'tus', 'tthem', 'row', 'stage', 'rel', 'signed', 'shared', 'other')}
	unit0 = 0
	for mi, M in enumerate(matches):
		us = M['us'].astype(bool)
		lo, hi = sigmoid(M['base'] - d), sigmoid(M['base'] + d)
		for gi in range(len(M['gy'])):
			a, b = M['first'][gi], M['last'][gi]
			y = M['gy'][gi]
			t = [np.nan, np.nan]
			if y != 0.5:
				for k, rows in enumerate((us[a:b], ~us[a:b])):
					e = M['E'][a:b][rows]
					fine = np.isfinite(e) & (M['depth'][a:b][rows] >= least_depth)
					t[k] = seen(e[fine], M['ply'][a:b][rows][fine], hi if y == 1 else lo, y == 0, rule)
			row = -1
			if np.isfinite(t[0]) and np.isfinite(t[1]):
				row = a + int(np.nonzero(M['ply'][a:b] == min(t))[0][0])
			# the later engine's standing opinion at the moment
			late = np.nan if row < 0 else (M['Eus'][row] if t[0] > t[1] else M['Ethem'][row])
			vals = (mi, gi, unit0 + M['gunit'][gi], y, t[0], t[1], row,
					M['stage'][row] if row >= 0 else -1, M['rel'][row] if row >= 0 else np.nan,
					M['signed'][row] if row >= 0 else np.zeros(len(SIGNED), int), M['shared'][row] if row >= 0 else np.zeros(len(SHARED), int), late)
			for k, v in zip(T, vals):
				T[k].append(v)
		unit0 += M['gunit'].max() + 1
	T = {k: np.array(v) for k, v in T.items()}
	T['gap'] = T['tus'] - T['tthem']
	return T


def label_masks(stage, signed, shared, rel):
	"""Every label tried, as (name, which lines have it). Works on games (at their moment) and on single positions alike."""
	out = [(f'stage: {STAGES[i]}', stage == i) for i in range(len(STAGES))]
	out += [('queens on', (shared[:, 0] == 0) & (stage >= 0)), ('queens off', shared[:, 0] == 1)]
	out += [('we are 2+ shallower than usual', rel <= -2), ('depth as usual', np.abs(rel) < 2), ('we are 2+ deeper than usual', rel >= 2)]
	for j, name in enumerate(SIGNED):
		out += [(f'we: {name}', signed[:, j] > 0), (f'they: {name}', signed[:, j] < 0)]
	out += [(name, shared[:, j] == 1) for j, name in enumerate(SHARED) if j]
	return out


# ── ranges over opening pairs ────────────────────────────────────────────────────────────────────────────────────────────
def redraws(unit, rng):
	"""DRAWS lists of game numbers, each made by drawing the opening pairs again with replacement."""
	order = np.argsort(unit, kind='stable')
	groups = np.split(order, np.nonzero(np.diff(unit[order]))[0] + 1)
	return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(DRAWS)]


def late_of(gap, y, mask):
	"""(lost games, their mean gap, won games, their mean gap, late, winner first) among the games of mask that both engines saw."""
	c = np.clip(gap, -CUT, CUT)
	lost, won = mask & (y == 0) & np.isfinite(gap), mask & (y == 1) & np.isfinite(gap)
	if not lost.any() or not won.any():
		return lost.sum(), c[lost].mean() if lost.any() else np.nan, won.sum(), c[won].mean() if won.any() else np.nan, np.nan, np.nan
	l, w = c[lost].mean(), c[won].mean()
	return lost.sum(), l, won.sum(), w, (l + w) / 2, (l - w) / 2


def late_range(gap, y, mask, again):
	c = np.clip(gap, -CUT, CUT)
	lost, won = mask & (y == 0) & np.isfinite(gap), mask & (y == 1) & np.isfinite(gap)
	vals = []
	for idx in again:
		l, w = c[idx][lost[idx]], c[idx][won[idx]]
		if len(l) and len(w):
			vals.append((l.mean() + w.mean()) / 2)
	return np.percentile(vals, [2.5, 97.5]) if len(vals) > DRAWS / 2 else (np.nan, np.nan)


def ratio_range(top, bottom, again):
	"""Range of sum(top) / sum(bottom) over games, the pairs drawn again."""
	vals = [top[idx].sum() / max(bottom[idx].sum(), 1) for idx in again]
	return np.percentile(vals, [2.5, 97.5])


# ── report ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def show_fit(M, name):
	print(f'\n── {name}: {len(M["gy"])} games, we scored {100 * M["gy"].mean():.1f}% '
		  f'(won {int((M["gy"] == 1).sum())}, drawn {int((M["gy"] == 0.5).sum())}, lost {int((M["gy"] == 0).sum())}); '
		  f'lines for "seen" at {LINE}: lost {100 * sigmoid(M["base"] - LINE):.0f}%, won {100 * sigmoid(M["base"] + LINE):.0f}%')
	print('   expected result for US (%) at a score from OUR side, colour averaged; and what one pawn is worth near 0 (log odds)')
	grid = np.array([-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0])
	print(f'   {"":18s}{"":6s}' + ''.join(f'{x:+7.1f}' for x in grid) + '   slope<1.5  slope>1.5  usual depth (ours - theirs)')
	for st in M['stages']:
		for who in ('us', 'them'):
			w = M['curve'][who]
			k = 1 + 3 * M['stages'].index(st)
			e = sigmoid(design(grid, np.full(len(grid), st), np.full(len(grid), 0.5), M['stages']) @ w)
			print(f'   {STAGES[st]:18s}{who:6s}' + ''.join(f'{100 * x:7.0f}' for x in e) + f'{w[k + 1]:11.2f}{w[k + 2]:11.2f}'
				  + (f'{M["usual"][st]:+8.0f}' if who == 'us' else ''))
	us = M['us'].astype(bool)
	y = M['gy'][M['g']]
	print('   middle depth of a move, ours / theirs: ' + ' · '.join(
		f'{STAGES[st]} {np.median(M["depth"][us & (M["stage"] == st)]):.0f} / {np.median(M["depth"][~us & (M["stage"] == st)]):.0f}' for st in M['stages']))
	print('   does the fit hold? positions by expected result: fitted % / real % (positions)')
	edges = [0, 0.1, 0.25, 0.4, 0.6, 0.75, 0.9, 1.0001]
	for who, rows in (('us', us), ('them', ~us)):
		cells = []
		for a, b in zip(edges, edges[1:]):
			m = rows & (M['E'] >= a) & (M['E'] < b)
			cells.append(f'{100 * M["E"][m].mean():.0f}/{100 * y[m].mean():.0f} ({m.sum()})' if m.any() else '-')
		print(f'   {who:6s}' + '  '.join(cells))


def overall(matches, names, rng):
	print('\n══ WHO SAW IT FIRST (gap = our ply - their ply; plus = they first; late = what we are behind either way; plies) ══')
	print(f'{"rule":22s}{"match":12s}{"lost":>5s}{"both":>5s}{"gap":>7s}{"med":>5s}{"they+6":>7s}{"we+6":>6s}  {"won":>4s}{"both":>5s}{"gap":>7s}{"med":>5s}'
		  f'{"they+6":>7s}{"we+6":>6s}{"late":>8s}{"95% range":>16s}{"winner first":>14s}')
	tables = {}
	for rule, d in [('good', LINE), ('good', OTHER_LINES[0]), ('good', OTHER_LINES[1]), ('first', LINE), ('first', OTHER_LINES[0]), ('first', OTHER_LINES[1])]:
		T = game_table(matches, d, rule)
		tables[(rule, d)] = T
		again = redraws(T['unit'], rng)
		for mi, name in list(enumerate(names)) + [(-1, 'both')]:
			m = (T['match'] == mi) if mi >= 0 else np.ones(len(T['y']), bool)
			nl, l, nw, w, late, first = late_of(T['gap'], T['y'], m)
			lo, hi = late_range(T['gap'], T['y'], m, again)
			cell = []
			for res in (0, 1):
				k = m & (T['y'] == res)
				gk = T['gap'][k & np.isfinite(T['gap'])]
				cell.append(f'{k.sum():5d}{len(gk):5d}{(l if res == 0 else w):+7.1f}{np.median(gk):+5.0f}{100 * (gk >= CLEAR).mean():6.0f}%{100 * (gk <= -CLEAR).mean():5.0f}%')
			print(f'{rule + " " + str(d):22s}{name:12s}{cell[0]}  {cell[1][1:]}{late:+8.1f}{f"[{lo:+.1f}, {hi:+.1f}]":>16s}{first:+14.1f}')
	# added after reading the games: a late move searched to depth 3 carries a score that undoes "for good" by itself
	D = game_table(matches, LINE, 'good', 6)
	again = redraws(D['unit'], rng)
	print('The main rule again without opinions from searches under depth 6 (added after the reading, see the report):')
	for name, mask in [('ALL', np.ones(len(D['y']), bool))] + label_masks(D['stage'], D['signed'], D['shared'], D['rel'])[:6]:
		nl, l, nw, w, late, first = late_of(D['gap'], D['y'], mask)
		lo, hi = late_range(D['gap'], D['y'], mask, again)
		per = [late_of(D['gap'], D['y'], mask & (D['match'] == mi))[4] for mi in range(len(names))]
		print(f'   {name:26s}lost {nl:4d} gap {l:+5.1f}   won {nw:4d} gap {w:+5.1f}   late {late:+5.1f} [{lo:+.1f}, {hi:+.1f}]   ' + ' · '.join(f'{x} {v:+.1f}' for x, v in zip(names, per)))
	T = tables[('good', LINE)]
	print('\nGames that only one engine saw (main rule): ', end='')
	for res, word in ((0, 'lost'), (1, 'won')):
		k = T['y'] == res
		print(f'{word}: only we {int((k & np.isfinite(T["tus"]) & ~np.isfinite(T["tthem"])).sum())}, only they '
			  f'{int((k & ~np.isfinite(T["tus"]) & np.isfinite(T["tthem"])).sum())}, neither {int((k & ~np.isfinite(T["tus"]) & ~np.isfinite(T["tthem"])).sum())}; ', end='')
	print('\nThe later engine\'s own expectation at the moment the first one saw it (main rule, mean, % for us):')
	for res, word in ((0, 'lost'), (1, 'won')):
		for sign, who in ((1, 'they first'), (-1, 'we first')):
			k = (T['y'] == res) & (np.sign(T['gap']) == sign) & (np.abs(T['gap']) >= CLEAR)
			print(f'   {word}, {who} by {CLEAR}+ plies: {int(k.sum())} games, the later engine stood at {100 * np.nanmean(T["other"][k]) if k.any() else np.nan:.0f}%')
	return tables


def paths(matches, T):
	"""Mean opinion of each engine around the moment, lost and won games apart: the picture behind the gap."""
	print('\n══ BOTH OPINIONS AROUND THE MOMENT (main rule; mean expected result for us, %; plies from the moment) ══')
	offs = [-16, -12, -8, -4, -2, 0, 2, 4, 8, 12]
	print(f'{"":26s}' + ''.join(f'{x:+7d}' for x in offs))
	for res, word in ((0, 'lost'), (1, 'won')):
		for who in ('Eus', 'Ethem'):
			line = []
			for o in offs:
				vals = []
				for mi, gi, row in zip(T['match'], T['gi'], T['row']):
					M = matches[mi]
					if row >= 0 and M['gy'][gi] == res and M['first'][gi] <= row + o < M['last'][gi]:
						vals.append(M[who][row + o])
				line.append(np.nanmean(vals) if vals else np.nan)
			print(f'{word + " games, " + ("we" if who == "Eus" else "they"):26s}' + ''.join(f'{100 * x:7.0f}' for x in line))


def splits(matches, names, tables, rng):
	T, A = tables[('good', LINE)], tables[('first', LINE)]
	again_T, again_A = redraws(T['unit'], rng), redraws(A['unit'], rng)
	# every position of every game: whose expectation was nearer the result (squared error, ours minus theirs)
	P = {k: np.concatenate([M[k] for M in matches]) for k in ('stage', 'signed', 'shared', 'rel', 'Eus', 'Ethem')}
	off = np.cumsum([0] + [len(M['gy']) for M in matches])
	pg = np.concatenate([M['g'] + off[i] for i, M in enumerate(matches)])
	py = np.concatenate([M['gy'][M['g']] for M in matches])
	both = np.isfinite(P['Eus']) & np.isfinite(P['Ethem'])
	worse = np.where(both, (P['Eus'] - py) ** 2 - (P['Ethem'] - py) ** 2, 0.0)
	ng = off[-1]
	masks_T = label_masks(T['stage'], T['signed'], T['shared'], T['rel'])
	masks_A = dict(label_masks(A['stage'], A['signed'], A['shared'], A['rel']))
	masks_P = dict(label_masks(P['stage'], P['signed'], P['shared'], P['rel']))
	print(f'\n══ BY KIND OF POSITION AT THE MOMENT ({len(masks_T)} labels tried; gaps in plies; error = squared error of the expectation over ALL positions '
		  f'of the kind, ours - theirs, x1000, plus = we were further from the result) ══')
	print(f'{"":38s}{"lost":>5s}{"gap":>7s}{"won":>5s}{"gap":>7s}{"late":>7s}{"95% range":>15s}' + ''.join(f'{x[:9]:>10s}' for x in names)
		  + f'{"first-time":>12s}{"95% range":>15s}{"error":>8s}{"95% range":>15s}{"games":>7s}')
	for name, mask in [('ALL', np.ones(len(T['y']), bool))] + masks_T:
		nl, l, nw, w, late, _ = late_of(T['gap'], T['y'], mask)
		lo, hi = late_range(T['gap'], T['y'], mask, again_T)
		per = [late_of(T['gap'], T['y'], mask & (T['match'] == mi))[4] for mi in range(len(names))]
		ma = masks_A.get(name, np.ones(len(A['y']), bool))
		alt = late_of(A['gap'], A['y'], ma)[4]
		alo, ahi = late_range(A['gap'], A['y'], ma, again_A)
		mp = (masks_P[name] if name in masks_P else np.ones(len(py), bool)) & both
		top, bottom = np.bincount(pg, worse * mp, ng), np.bincount(pg, mp.astype(float), ng)
		err = 1000 * top.sum() / max(bottom.sum(), 1)
		elo, ehi = 1000 * ratio_range(top, bottom, again_T)
		flag = ''
		if min(nl, nw) >= 10 and np.isfinite(lo) and np.isfinite(alo):
			same = all(np.isfinite(x) and x * late > 0 for x in per)
			if lo > 0 and alo > 0 and same:
				flag = '   <- we are late'
			if hi < 0 and ahi < 0 and same:
				flag = '   <- we are early'
		fmt = lambda x: f'{x:+.1f}' if np.isfinite(x) else '-'
		print(f'{name:38s}{nl:5d}{fmt(l):>7s}{nw:5d}{fmt(w):>7s}{fmt(late):>7s}{f"[{fmt(lo)}, {fmt(hi)}]":>15s}' + ''.join(f'{fmt(x):>10s}' for x in per)
			  + f'{fmt(alt):>12s}{f"[{fmt(alo)}, {fmt(ahi)}]":>15s}{err:+8.1f}{f"[{elo:+.1f}, {ehi:+.1f}]":>15s}{int((bottom > 0).sum()):7d}{flag}')
	print('\nThe same error by how the game ended (all positions; x1000):')
	for mi, name in list(enumerate(names)) + [(-1, 'both')]:
		inm = np.ones(len(py), bool) if mi < 0 else (pg >= off[mi]) & (pg < off[mi + 1])
		cells = []
		for res, word in ((0, 'lost'), (0.5, 'drawn'), (1, 'won'), (None, 'all')):
			m = both & inm & ((py == res) if res is not None else True)
			top, bottom = np.bincount(pg, worse * m, ng), np.bincount(pg, m.astype(float), ng)
			lo, hi = 1000 * ratio_range(top, bottom, again_T)
			cells.append(f'{word} {1000 * top.sum() / max(bottom.sum(), 1):+.1f} [{lo:+.1f}, {hi:+.1f}]')
		print(f'   {name:12s}' + '   '.join(cells))
	print('\nDepth inside the stages with few pieces (late, main rule; lost / won games):')
	for word, inside in (('few pieces', T['stage'] == 0), ('ending', T['stage'] == 1), ('queens off', T['shared'][:, 0] == 1)):
		cells = []
		for name, mask in masks_T[6:9]:
			nl, l, nw, w, late, _ = late_of(T['gap'], T['y'], mask & inside)
			cells.append(f'{name}: {late:+.1f} ({nl} / {nw})')
		print(f'   {word:12s}' + '   '.join(cells))
	fine = np.isfinite(T['gap']) & np.isfinite(T['rel'])
	print('\nIs it depth? Gap against the depth difference at the moment (ours - theirs, against the usual), main rule:')
	for res, word in ((0, 'lost'), (1, 'won')):
		k = fine & (T['y'] == res)
		r = np.corrcoef(T['rel'][k], np.clip(T['gap'][k], -CUT, CUT))[0, 1] if k.sum() > 5 else np.nan
		first, we = k & (T['gap'] >= CLEAR), k & (T['gap'] <= -CLEAR)
		print(f'   {word}: correlation {r:+.2f} over {int(k.sum())} games; mean depth difference where they were clearly first {T["rel"][first].mean():+.2f} '
			  f'({int(first.sum())}), where we were {T["rel"][we].mean():+.2f} ({int(we.sum())}), the rest {T["rel"][k & ~first & ~we].mean():+.2f}')


def sure_and_right(matches, names):
	"""Positions where the mover's own score is 4 pawns or more and the mover went on to win: what did the other engine's last score say?
	Added after reading the games, so it is a count of something already seen, not a test."""
	print('\n══ ONE ENGINE IS SURE (its own score +4.00 or more) AND WINS: THE OTHER ENGINE\'S LAST SCORE, turned to the winner\'s side ══')
	print(f'{"":10s}{"":18s}{"THEY are sure, we lose: OUR score":>40s}{"":22s}{"WE are sure, we win: THEIR score":>40s}')
	print(f'{"":10s}{"stage":18s}' + f'{"positions":>10s}{"middle":>8s}{"under 3":>9s}{"under 1.5":>10s}{"is 0.00":>9s}{"depth<6":>9s}   ' * 2)
	for M, name in zip(matches, names):
		us, g = M['us'].astype(bool), M['g']
		ok = np.r_[False, (g[1:] == g[:-1]) & (us[1:] != us[:-1])]
		other = -np.r_[0.0, M['s'][:-1]]
		shallow = np.r_[0, M['depth'][:-1]] < 6
		y = M['gy'][g]
		for st in M['stages']:
			cells = []
			for mine in (False, True):
				m = ok & (us == mine) & (M['s'] >= 4) & (y == (1.0 if mine else 0.0)) & (M['stage'] == st)
				o = other[m]
				cells.append(f'{m.sum():10d}{np.median(o):+8.2f}{100 * (o < 3).mean():8.0f}%{100 * (o < 1.5).mean():9.0f}%{100 * (o == 0).mean():8.1f}%{100 * shallow[m].mean():8.1f}%' if m.sum() > 20 else f'{m.sum():10d}' + ' ' * 44)
			print(f'{name:10s}{STAGES[st]:18s}' + '   '.join(cells))


def run3(hit):
	"""Index of the first of three hits in a row, or -1."""
	r = hit[:-2] & hit[1:-1] & hit[2:] if len(hit) >= 3 else np.zeros(0, bool)
	return int(np.argmax(r)) if r.any() else -1


def draws(matches, names):
	print('\n══ DRAWS THAT ONE ENGINE BELIEVED DECIDED (its expectation past the line on three of its moves in a row; main line) ══')
	print(f'{"":12s}{"draws":>6s}   {"WE believed":>12s}{"THEY believed":>15s}{"both":>6s}      of the first kind: queens off / rook ending / opposite bishops / ending or fewer')
	for M, name in zip(matches, names):
		us = M['us'].astype(bool)
		lo, hi = sigmoid(M['base'] - LINE), sigmoid(M['base'] + LINE)
		for word, test in (('won for us', lambda e: e >= hi), ('lost for us', lambda e: e <= lo)):
			got = {True: {}, False: {}}
			for gi in np.nonzero(M['gy'] == 0.5)[0]:
				a, b = M['first'][gi], M['last'][gi]
				for mine in (True, False):
					rows = a + np.nonzero((us[a:b] == mine) & np.isfinite(M['E'][a:b]))[0]
					k = run3(test(M['E'][rows]))
					if k >= 0:
						got[mine][gi] = rows[k]
			bothn = len(set(got[True]) & set(got[False]))
			kinds_of = lambda d: ' / '.join(f'{sum(int(f(r)) for r in d.values())}' for f in (
				lambda r: M['shared'][r, 0], lambda r: M['shared'][r, 2], lambda r: M['shared'][r, 6], lambda r: M['stage'][r] <= 1))
			print(f'{name:12s}{int((M["gy"] == 0.5).sum()):6d}   {word:12s} we {len(got[True]):3d} ({kinds_of(got[True])})   they {len(got[False]):3d} ({kinds_of(got[False])})   both {bothn}')


def picks(matches, T):
	"""The games read by eye: the 15 lost games where we were latest and the 5 won games where the other side was latest."""
	fine = np.isfinite(T['gap'])
	lost = [i for i in np.argsort(-T['gap'], kind='stable') if fine[i] and T['y'][i] == 0][:15]
	won = [i for i in np.argsort(T['gap'], kind='stable') if fine[i] and T['y'][i] == 1][:5]
	return lost + won


def show(matches, names, T, around):
	us_word = {True: 'we', False: 'they'}
	for n, i in enumerate(picks(matches, T)):
		M, gi, row = matches[T['match'][i]], T['gi'][i], T['row'][i]
		a, b = M['first'][gi], M['last'][gi]
		plies = M['ply'][a:b]
		late_row = a + int(np.nonzero(plies == max(T['tus'][i], T['tthem'][i]))[0][0])
		print(f'\n#{n + 1} {names[T["match"][i]]} {M["gname"][gi]} · we are {"White" if M["gwhite"][gi] else "Black"} · result for us {M["gy"][gi]} · '
			  f'gap {T["gap"][i]:+.0f} plies (we saw it at ply {T["tus"][i]:.0f}, they at {T["tthem"][i]:.0f}) · depth difference against the usual {M["rel"][row]:+.0f}')
		keep = sorted(set(range(max(a, row - around), min(b, row + around + 1))) | set(range(max(a, late_row - 2), min(b, late_row + 2))))
		for r in keep:
			mark = ' <- the moment' if r == row else ' <- the later engine sees it' if r == late_row else ''
			move = M['fen'][r].split()
			print(f'   ply {M["ply"][r]:3d} {move[5]:>3s}{"." if move[1] == "w" else "...":3s}{M["san"][r]:8s}{us_word[bool(M["us"][r])]:5s}{M["s"][r]:+7.2f}/{M["depth"][r]:<3d}'
				  f' E we {100 * M["Eus"][r]:3.0f}% they {100 * M["Ethem"][r]:3.0f}%{mark}' + (f'   {M["fen"][r]}' if mark or (r - row) % 4 == 0 else ''))


def load(paths_):
	matches, names = [], []
	for p in paths_:
		z = np.load(p)
		matches.append(opinions({k: z[k] for k in z.files}))
		names.append(os.path.splitext(os.path.basename(p))[0].replace('who_', ''))
	return matches, names


def report(a):
	matches, names = load(a.npz)
	rng = np.random.default_rng(7)
	for M, name in zip(matches, names):
		show_fit(M, name)
	tables = overall(matches, names, rng)
	paths(matches, tables[('good', LINE)])
	splits(matches, names, tables, rng)
	draws(matches, names)
	sure_and_right(matches, names)
	T = tables[('good', LINE)]
	print('\n══ THE GAMES TO READ (15 lost with the largest gap, then 5 won with the most negative gap; details with `show`) ══')
	for n, i in enumerate(picks(matches, T)):
		M, row = matches[T['match'][i]], T['row'][i]
		print(f'#{n + 1:<3d}{names[T["match"][i]]:8s}{M["gname"][T["gi"][i]]:28s}gap {T["gap"][i]:+4.0f}  moment ply {M["ply"][row]:3d}  {STAGES[M["stage"][row]]:16s}{M["fen"][row]}')


# ── selftest ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def made_up(rng, games=800, plies=100, lag=8):
	"""Games that turn at a known ply. Both engines read the same truth; the opponent's pawn is 1.5 of ours; in games of one kind
	(the third shared label) we read the truth `lag` plies late. Draws carry a false alarm, so a small score decides nothing."""
	rows = {k: [] for k in ('g', 'ply', 'us', 's', 'depth', 'stage', 'signed', 'shared')}
	gy, gwhite, kind = [], [], []
	for gi in range(games):
		y = rng.choice([0.0, 0.5, 1.0], p=[0.4, 0.2, 0.4])
		white, slow, turn = int(rng.integers(0, 2)), int(rng.integers(0, 2)), int(rng.integers(30, 60))
		p = np.arange(-lag, plies)
		if y == 0.5:
			truth = 1.2 * rng.choice([-1, 1]) * np.clip(1 - np.abs(p - turn - 12) / 12, 0, 1)
		else:
			truth = (2 * y - 1) * np.clip(0.4 * (p - turn), 0, 6)
		for i in range(plies):
			mine = (i % 2 == 0) == bool(white)
			z = truth[i + lag - (lag if slow and mine else 0)]
			score = (z if mine else -1.5 * z) + rng.normal(0, 0.2 if mine else 0.3)
			shared = [0] * len(SHARED)
			shared[2] = slow
			for k, v in zip(rows, (gi, i, int(mine), score, 15, 2, [0] * len(SIGNED), shared)):
				rows[k].append(v)
		gy.append(y)
		gwhite.append(white)
		kind.append(slow)
	M = {k: np.array(v) for k, v in rows.items()}
	M.update(gy=np.array(gy), gwhite=np.array(gwhite), gunit=np.arange(games) // 2)
	return opinions(M), np.array(kind, bool)


def selftest():
	rng = np.random.default_rng(3)
	M, slow = made_up(rng)
	ok = True
	for rule in ('good', 'first'):
		T = game_table([M], LINE, rule)
		again = redraws(T['unit'], rng)
		for word, mask, want in (('the slow kind', slow, 8), ('the rest', ~slow, 0)):
			nl, l, nw, w, late, first = late_of(T['gap'], T['y'], mask)
			lo, hi = late_range(T['gap'], T['y'], mask, again)
			good = abs(late - want) <= 2 and abs(first) <= 2
			ok &= good
			print(f'{rule:6s}{word:14s}planted {want:+d} plies: lost {nl} gap {l:+.1f}, won {nw} gap {w:+.1f}, late {late:+.1f} [{lo:+.1f}, {hi:+.1f}], '
				  f'winner first {first:+.1f}: {"found" if good else "NOT FOUND"}')
	# the two scales: at the same truth both engines must state the same expectation, although their pawns differ
	at = lambda who, s: sigmoid(design(np.array([s]), np.array([2]), np.array([0.5]), M['stages']) @ M['curve'][who])[0]
	mine, theirs = at('us', 0.8), at('them', 1.2)
	same = abs(mine - theirs) < 0.08
	ok &= same
	print(f'the same truth, our score +0.80 and their 1.5 times larger pawn: we expect {100 * mine:.0f}%, they {100 * theirs:.0f}% (must agree within 8): {"found" if same else "NOT FOUND"}')
	e = seen(np.array([0.5, 0.2, 0.6, 0.2, 0.1]), np.arange(5), 0.25, True, 'good'), seen(np.array([0.5, 0.2, 0.6, 0.2, 0.1]), np.arange(5), 0.25, True, 'first')
	ok &= e == (3, 1) and np.isnan(seen(np.array([0.5, 0.2, 0.6]), np.arange(3), 0.25, True, 'good'))
	print(f'"seen" on a made-up line: for good at ply {e[0]} (3), first at ply {e[1]} (1)')
	print('selftest', 'passed' if ok else 'FAILED')
	return 0 if ok else 1


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest='cmd', required=True)
	r = sub.add_parser('read')
	r.add_argument('--pgn', required=True, help='the PGN files of ONE match (a glob)')
	r.add_argument('--out', required=True)
	for word in ('report', 'show'):
		p = sub.add_parser(word)
		p.add_argument('npz', nargs='+', help='one .npz per match')
		p.add_argument('--around', type=int, default=8, help='show: plies printed on each side of the moment')
	sub.add_parser('selftest')
	a = ap.parse_args()
	if a.cmd == 'read':
		return read(a)
	if a.cmd == 'selftest':
		return selftest()
	if a.cmd == 'report':
		return report(a)
	matches, names = load(a.npz)
	show(matches, names, game_table(matches, LINE, 'good'), a.around)


if __name__ == '__main__':
	sys.exit(main())
