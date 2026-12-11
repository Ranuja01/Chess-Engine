# -*- coding: utf-8 -*-
"""Correction history's accuracy over real game sequences (S4 option 4, dev_notes/active/S4-NODE-EVAL-AUDIT-2026-11-13.md).

Replays games from a PGN through a `-DSV2_CORR_PROBE` build of the UCI binary: one side's moves are searched in order at a
fixed node count, in one process per run with `ucinewgame` only between games, so the correction tables carry over from
move to move as they do in play (the WAC `bench` clears them at every position). The build samples the nodes where reverse
futility is tested, searches each at its own remaining depth with a wide window, and compares the result with the static
eval and with the correction (sv2_probe.h); this script prints its report.

  python diagnostics/corr_probe.py --binary build_uci/chess_engine_uci_corrp --pgn /mnt/e/chess_data/r335/A_s335001.pgn \
      --label q0 --knobs CORR2=1,CORR2_WP=88,CORR2_WN=100 [--games 12] [--nodes 150000] [--stride 400]

Read it as: "a constant takes X%" = the part of the error any flat shift would remove (the margins' business: about a pawn
at these nodes, so it is large and means nothing); "beyond it" = what the tables predict after that: their correlation with
the error, the CORR2_WP / CORR2_WN that fit, and the share those take. "cut" lines, the
ones that decide: near a reverse-futility or stand-pat decision, how many of the cuts the search contradicts, at the same
number of cuts for every k (k = 0.0 is the raw eval; a useful correction has fewer wrong cuts there), then the wrong cuts
and all cuts at today's bar.
"razor" lines (interior razoring, RAZOR_MARGIN): at each margin below alpha, the nodes razoring would hand to the quiescence
search, how often the node's own search disagrees with it (form 0: either way; form 1, RAZOR_VERIFY: the quiescence search
failed low and the search did not), and what the quiescence search costs as a share of the search it replaces.
⚠️ The weights a run is given change what its tables learn (the residual is taken from the corrected eval), so a weight
read off one run must be run again at that weight. ⚠️ The extra searches write the TT and the history tables: a measuring
build, not the engine's own play.

@author: Ranuja Pinnaduwage
"""
import argparse
import os
import subprocess

import chess.pgn


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--binary', required=True)
	ap.add_argument('--pgn', required=True)
	ap.add_argument('--label', required=True)
	ap.add_argument('--knobs', default='')
	ap.add_argument('--games', type=int, default=12)
	ap.add_argument('--nodes', type=int, default=150000)
	ap.add_argument('--stride', type=int, default=400)
	a = ap.parse_args()

	env = dict(os.environ, SV2_CP_STRIDE=str(a.stride))
	proc = subprocess.Popen([a.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
							text=True, bufsize=1, env=env)

	def send(line):
		proc.stdin.write(line + '\n')
		proc.stdin.flush()

	def read_until(prefix):
		lines = []
		for line in proc.stdout:
			line = line.rstrip('\n')
			if line.startswith(prefix):
				return lines
			lines.append(line)
		raise RuntimeError(f'the engine exited (code {proc.poll()}) before "{prefix}"')

	send('uci')
	read_until('uciok')
	send('setoption name OwnBook value false')
	if a.knobs:
		send(f'setoption name Knobs value {a.knobs}')
	send('isready')
	read_until('readyok')

	games = moves = 0
	with open(a.pgn, encoding='utf-8', errors='replace') as f:
		while games < a.games:
			game = chess.pgn.read_game(f)
			if game is None:
				break
			side = chess.WHITE if games % 2 == 0 else chess.BLACK
			board = game.board()
			start = f'fen {board.fen()}'
			played = []
			send('ucinewgame')
			for move in game.mainline_moves():
				if board.turn == side:
					send(f'position {start}' + (' moves ' + ' '.join(played) if played else ''))
					send(f'go nodes {a.nodes}')
					read_until('bestmove')
					moves += 1
				board.push(move)
				played.append(move.uci())
			games += 1

	send('corrprobe')
	send('isready')
	report = [l for l in read_until('readyok') if l.startswith('info string corr')]
	send('quit')
	proc.wait(timeout=60)
	print(f'{a.label}: {games} games, {moves} moves at {a.nodes} nodes, stride {a.stride}, knobs {a.knobs or "(none)"}')
	if not report:
		print(f'{a.label}: NO REPORT (is this a -DSV2_CORR_PROBE build?)')
	for line in report:
		print(f'{a.label} {line[len("info string "):]}')


if __name__ == '__main__':
	main()
