"""A single-position case study (owner's test positions: the Meran, the Alien Gambit; queue #356).

For one position: SF18's top three at depth 24; AlphaUX's move, score, time and nodes at rising depths with its book off
(a fresh process per depth, capped in time); and, for a move line, what AlphaUX plays at each position of it with the book
on (marked when the move came from the book).

usage: python diagnostics/_position_study.py <label> <fen> [--line "e4 c6 d4 ..."] [--depths 10,14,18,22] [--cap 90]
           [--binary build_uci/chess_engine_uci] [--sf-depth 24] [--after "Be7 a3"] [--try axb4]
           [--starts 50 --out starts.epd [--plies 5] [--window 30] [--drift 60] [--walk-depth 16] [--seed 1]]
--line is read from the standard start position, in SAN; every position of it is probed with the book on.
--after plays SAN moves from <fen> first; --try adds SF18's score for one move, which may be outside its top three.
--starts writes N different positions a few plies past <fen> instead of studying it. Two engines at fixed nodes replay the
same game from one position, so games need varied starts. Every move on the way is within --window centipawns of SF18's best,
and the end position's score is within --drift of the first one's. It then compares AlphaUX's score at each start (250k
nodes) with SF18's. The two centipawn scales differ, so read the ratio between positions, not the gap.
"""
import argparse
import random
import statistics
import subprocess

import chess
import chess.engine

SF18 = "/mnt/c/Users/Kumodth/OneDrive/Desktop/Programming/Chess Engine/stockfish_18_linux/stockfish-ubuntu-x86-64-avx2"


def fmt(score, pov):
	s = score.pov(pov)
	return ("#%d" % s.mate()) if s.is_mate() else "%+.2f" % (s.score() / 100)


def book_probe(binary, board):
	"""AlphaUX's move with its book on (a short search when the book has nothing); returns (uci move, from_book)."""
	moves = " ".join(m.uci() for m in board.move_stack)
	cmd = "uci\nsetoption name OwnBook value true\nisready\nposition startpos%s\ngo movetime 300\n" % (" moves " + moves if moves else "")
	p = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
	p.stdin.write(cmd)
	p.stdin.flush()
	from_book, best = False, None
	for line in p.stdout:
		if "info string book move" in line:
			from_book = True
		if line.startswith("bestmove"):
			best = line.split()[1]
			break
	p.stdin.write("quit\n")
	p.stdin.flush()
	p.wait(timeout=10)
	return best, from_book


def varied_starts(a, root):
	"""Random walks from root through moves SF18 rates close to best; writes the distinct end positions to a.out."""
	sf = chess.engine.SimpleEngine.popen_uci(SF18)
	sf.configure({"Threads": 1, "Hash": 128})
	cache = {}

	def moves_near_best(b):
		"""(moves within the window, White's score of the position in centipawns)"""
		key = b.epd()
		if key not in cache:
			infos = sf.analyse(b, chess.engine.Limit(depth=a.walk_depth), multipv=5)
			cp = [i["score"].pov(b.turn).score(mate_score=10000) for i in infos]
			near = [i["pv"][0] for i, c in zip(infos, cp) if cp[0] - c <= a.window]
			cache[key] = (near, cp[0] if b.turn else -cp[0])
		return cache[key]

	rng = random.Random(a.seed)
	root_cp = moves_near_best(root)[1]
	starts, walks = {}, 0
	while len(starts) < a.starts and walks < 40 * a.starts:
		walks += 1
		b = root.copy()
		for _ in range(a.plies):
			if b.is_game_over():
				break
			b.push(rng.choice(moves_near_best(b)[0]))
		if b.is_game_over() or b.epd() in starts:
			continue
		cp = moves_near_best(b)[1]
		if abs(cp - root_cp) <= a.drift:
			starts[b.epd()] = (b, cp)
	sf.quit()
	with open(a.out, "w") as f:
		f.writelines(e + "\n" for e in starts)
	print("== %s: %d starts from %d walks (%d plies, window %d, SF18 d%d, White's score at the first position %+.2f)" %
	      (a.label, len(starts), walks, a.plies, a.window, a.walk_depth, root_cp / 100), flush=True)

	aux = chess.engine.SimpleEngine.popen_uci(a.binary)
	aux.configure({"OwnBook": False})
	ours, theirs = [], []
	for b, cp in starts.values():
		r = aux.analyse(b, chess.engine.Limit(nodes=250000), game=object())
		ours.append(r["score"].white().score(mate_score=10000))
		theirs.append(cp)
		line = root.variation_san(b.move_stack[len(root.move_stack):])
		print("  White: SF18 %+6.2f  AlphaUX %+6.2f  %s" % (cp / 100, ours[-1] / 100, line), flush=True)
	aux.quit()
	if ours:
		mo, mt = statistics.mean(ours), statistics.mean(theirs)
		print("  mean White score: AlphaUX %+.2f, SF18 %+.2f, ratio %s" % (mo / 100, mt / 100, "%.2f" % (mo / mt) if mt else "n/a"))


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("label")
	ap.add_argument("fen")
	ap.add_argument("--line", default="")
	ap.add_argument("--depths", default="10,14,18,22")
	ap.add_argument("--cap", type=float, default=90.0)
	ap.add_argument("--binary", default="build_uci/chess_engine_uci")
	ap.add_argument("--sf-depth", type=int, default=24)
	ap.add_argument("--after", default="")
	ap.add_argument("--try", dest="try_move", default="")
	ap.add_argument("--starts", type=int, default=0)
	ap.add_argument("--out", default="")
	ap.add_argument("--plies", type=int, default=5)
	ap.add_argument("--window", type=int, default=30)
	ap.add_argument("--drift", type=int, default=60)
	ap.add_argument("--walk-depth", type=int, default=16)
	ap.add_argument("--seed", type=int, default=1)
	a = ap.parse_args()

	b = chess.Board(a.fen)
	for san in a.after.split():
		b.push_san(san)
	if a.starts:
		if not a.out:
			ap.error("--starts needs --out")
		varied_starts(a, b)
		return
	pov = b.turn
	print("== %s (%s to move): %s" % (a.label, "White" if pov else "Black", b.fen()))
	sf = chess.engine.SimpleEngine.popen_uci(SF18)
	sf.configure({"Threads": 1, "Hash": 128})
	for i in sf.analyse(b, chess.engine.Limit(depth=a.sf_depth), multipv=3):
		print("  SF18 d%-3d    %-6s %7s  %s" % (a.sf_depth, b.san(i["pv"][0]), fmt(i["score"], pov), b.variation_san(i["pv"][:10])), flush=True)
	if a.try_move:
		i = sf.analyse(b, chess.engine.Limit(depth=a.sf_depth), root_moves=[b.parse_san(a.try_move)])
		print("  SF18 d%-3d    %-6s %7s  %s  <- the move asked about" % (a.sf_depth, a.try_move, fmt(i["score"], pov),
		      b.variation_san(i["pv"][:10])), flush=True)
	sf.quit()
	for d in [int(x) for x in a.depths.split(",")]:
		aux = chess.engine.SimpleEngine.popen_uci(a.binary)
		aux.configure({"OwnBook": False})
		r = aux.analyse(b, chess.engine.Limit(depth=d, time=a.cap), info=chess.engine.INFO_ALL)
		aux.quit()
		pv = r.get("pv", [])
		print("  AlphaUX d%-3d reached d%-3s %-6s %7s  %5.1fs %6.1fM nodes  %s" % (d, r.get("depth"), b.san(pv[0]) if pv else "?",
		      fmt(r["score"], pov), r.get("time", 0), r.get("nodes", 0) / 1e6, b.variation_san(pv[:10]) if pv else ""), flush=True)

	if a.line:
		print("  book line check (AlphaUX, book on, at each position of: %s)" % a.line)
		lb = chess.Board()
		for san in a.line.split():
			mv, bk = book_probe(a.binary, lb)
			ours = lb.san(chess.Move.from_uci(mv)) if mv else "?"
			expect = lb.san(lb.parse_san(san))
			print("    %3d%s %-6s line %-6s %s%s" % (lb.fullmove_number, "." if lb.turn else "...", ours, expect,
			      "book" if bk else "search", "" if ours == expect else "  <- leaves the line"), flush=True)
			lb.push_san(san)


if __name__ == "__main__":
	main()
