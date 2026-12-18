"""A single-position case study (owner's test positions: the Meran, the Alien Gambit; queue #356).

For one position: SF18's top three at depth 24; AlphaUX's move, score, time and nodes at rising depths with its book off
(a fresh process per depth, capped in time); and, for a move line, what AlphaUX plays at each position of it with the book
on (marked when the move came from the book).

usage: python diagnostics/_position_study.py <label> <fen> [--line "e4 c6 d4 ..."] [--depths 10,14,18,22] [--cap 90]
           [--binary build_uci/chess_engine_uci] [--sf-depth 24]
--line is read from the standard start position, in SAN; every position of it is probed with the book on.
"""
import argparse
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


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("label")
	ap.add_argument("fen")
	ap.add_argument("--line", default="")
	ap.add_argument("--depths", default="10,14,18,22")
	ap.add_argument("--cap", type=float, default=90.0)
	ap.add_argument("--binary", default="build_uci/chess_engine_uci")
	ap.add_argument("--sf-depth", type=int, default=24)
	a = ap.parse_args()

	b = chess.Board(a.fen)
	pov = b.turn
	print("== %s (%s to move): %s" % (a.label, "White" if pov else "Black", a.fen))
	sf = chess.engine.SimpleEngine.popen_uci(SF18)
	sf.configure({"Threads": 1, "Hash": 128})
	for i in sf.analyse(b, chess.engine.Limit(depth=a.sf_depth), multipv=3):
		print("  SF18 d%-3d    %-6s %7s  %s" % (a.sf_depth, b.san(i["pv"][0]), fmt(i["score"], pov), b.variation_san(i["pv"][:10])), flush=True)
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
