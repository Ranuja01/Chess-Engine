#!/usr/bin/env python3
"""
UCI crash guard for an outside judge engine (written for Stockfish 1.1).

Stockfish 1.1 (2008) segfaults about once per 2,000 judge games, in Position::see()'s least-valuable-attacker loop
(dev_notes/active/SEARCH-DEFECT-REGISTER-2026-11-18.md, items 19 and 27). When it does, fastchess itself dies writing to the
dead pipe, so -recover never runs and the whole leg is lost.

This proxy sits between fastchess and the UNCHANGED engine binary and forwards every line unchanged in both directions, so
a game without a crash is played exactly as without the proxy. If the engine dies while it should be alive, the proxy
starts it again, replays the session silently (uci, the setoption lines, isready, ucinewgame, the last position), re-sends
what fastchess is still waiting for (a pending isready, a pending go with its clock times reduced by the time already
spent), and appends one line per crash to the crash log. The re-searched move comes from a fresh process (empty hash), so
it can differ from the move the crashed process would have played. After MAX_RETRIES crashes on the same go the proxy
answers `bestmove 0000` (fastchess scores the illegal move as a loss for the judge, and the leg goes on) and keeps a fresh
engine for the next game; that is logged as GAVE UP.

usage: sf11_guard.py <engine binary> [crash log, default /tmp/sf11_guard/crashes.log]
Counting: one line per crash in the crash log ("CRASH ...", "GAVE UP ...", "RESTART FAILED ..."); a queue reads the count.
"""
import ctypes
import os
import re
import select
import signal
import subprocess
import sys
import time

MAX_RETRIES = 2          # crashes on one go before the proxy answers bestmove 0000
HANDSHAKE_S = 10.0       # seconds a restarted engine gets for uciok / readyok
RESTART_ATTEMPTS = 3     # failed restarts in a row before the proxy gives up on the session


def write_all(fd, data):
	while data:
		n = os.write(fd, data)
		data = data[n:]


def die_with_parent():
	# the engine dies with the proxy (a leg watchdog SIGKILLs fastchess's children, i.e. this proxy)
	try:
		ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
	except Exception:
		pass


class Guard:
	def __init__(self, engine, log_path):
		self.engine = engine
		self.log_path = log_path
		self.options = []        # setoption lines from fastchess, in order
		self.uci_done = False    # fastchess's own uci handshake has completed (uciok forwarded)
		self.in_game = False     # a ucinewgame has been sent
		self.position = None     # the last position line
		self.go = None           # the pending go line (no bestmove yet)
		self.go_t = 0.0          # when fastchess sent it
		self.isready = 0         # isready lines not yet answered
		self.quitting = False
		self.retries = 0         # crashes on the pending go
		self.child = None
		self.out_buf = b""       # engine output not yet split into lines
		self.start()

	# ── the engine process ───────────────────────────────────────────────────────────────────────────────────────────
	def start(self):
		if self.child is not None:
			for p in (self.child.stdin, self.child.stdout):
				try:
					p.close()
				except Exception:
					pass
		self.child = subprocess.Popen([self.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
									  preexec_fn=die_with_parent)
		self.out_buf = b""

	def to_engine(self, line):
		try:
			write_all(self.child.stdin.fileno(), line)
			return True
		except (BrokenPipeError, OSError):
			return False

	def log(self, what, rc=None):
		if rc is None:
			name = ""
		elif rc < 0:
			try:
				name = " " + signal.Signals(-rc).name
			except ValueError:
				name = " signal %d" % -rc
		else:
			name = " exit %d" % rc
		go = self.go.decode(errors="replace").strip() if self.go else ""
		pos = self.position.decode(errors="replace").strip() if self.position else ""
		line = "%s %s proxy %d engine %d%s retry %d go [%s] position [%s]\n" % (
			time.strftime("%Y-%m-%d %H:%M:%S"), what, os.getpid(), self.child.pid, name, self.retries, go, pos)
		try:
			os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
			with open(self.log_path, "a") as f:
				f.write(line)
		except OSError:
			pass

	# ── a crash: restart and replay ──────────────────────────────────────────────────────────────────────────────────
	def crashed(self):
		rc = self.child.poll()
		if rc is None:                   # a write failed while the process still exists: finish it
			self.child.kill()
			rc = self.child.wait()
		if self.quitting:
			sys.exit(0)
		if self.go is not None:
			self.retries += 1
		self.log("CRASH", rc)
		if self.go is not None and self.retries > MAX_RETRIES:
			self.log("GAVE UP")
			self.go = None
			self.retries = 0
			write_all(1, b"bestmove 0000\n")
		for _ in range(RESTART_ATTEMPTS):
			self.start()
			if self.replay():
				return
			rc = self.child.poll()
			if rc is None:
				self.child.kill()
				rc = self.child.wait()
			self.log("RESTART FAILED", rc)
		sys.exit("sf11_guard: the engine cannot be restarted")

	def wait_for(self, target):
		# discards the engine's output up to and including the target line; what follows stays in out_buf
		fd = self.child.stdout.fileno()
		buf, self.out_buf = self.out_buf, b""
		deadline = time.monotonic() + HANDSHAKE_S
		while True:
			while b"\n" in buf:
				line, buf = buf.split(b"\n", 1)
				if line.strip() == target:
					self.out_buf = buf
					return True
			left = deadline - time.monotonic()
			if left <= 0:
				return False
			r, _, _ = select.select([fd], [], [], left)
			if not r:
				continue
			data = os.read(fd, 65536)
			if not data:
				return False
			buf += data

	def adjusted_go(self):
		spent = int((time.monotonic() - self.go_t) * 1000)
		s = self.go.decode(errors="replace")
		s = re.sub(r"\b(wtime|btime|movetime) (\d+)", lambda m: "%s %d" % (m.group(1), max(1, int(m.group(2)) - spent)), s)
		return s.encode()

	def replay(self):
		if not self.uci_done:            # fastchess is still waiting for its own uciok: let this one through
			return self.to_engine(b"uci\n")
		if not (self.to_engine(b"uci\n") and self.wait_for(b"uciok")):
			return False
		for o in self.options:
			if not self.to_engine(o):
				return False
		if not (self.to_engine(b"isready\n") and self.wait_for(b"readyok")):
			return False
		if self.in_game and not self.to_engine(b"ucinewgame\n"):
			return False
		if self.position is not None and not self.to_engine(self.position):
			return False
		for _ in range(self.isready):
			if not self.to_engine(b"isready\n"):
				return False
		if self.go is not None and not self.to_engine(self.adjusted_go()):
			return False
		return True

	# ── the two directions ───────────────────────────────────────────────────────────────────────────────────────────
	def from_gui(self, line):
		s = line.strip()
		tok = s.split(b" ", 1)[0] if s else b""
		if tok == b"setoption":
			self.options.append(line)
		elif tok == b"ucinewgame":
			self.in_game = True
		elif tok == b"position":
			self.position = line
		elif tok == b"go":
			self.go = line
			self.go_t = time.monotonic()
			self.retries = 0
		elif tok == b"isready":
			self.isready += 1
		elif tok == b"quit":
			self.quitting = True
		if not self.to_engine(line):
			self.crashed()

	def from_engine(self, line):
		s = line.strip()
		if s.startswith(b"bestmove"):
			self.go = None
			self.retries = 0
		elif s == b"readyok":
			self.isready = max(0, self.isready - 1)
		elif s == b"uciok":
			self.uci_done = True
		write_all(1, line)

	def run(self):
		gui_buf = b""
		while True:
			efd = self.child.stdout.fileno()
			r, _, _ = select.select([0, efd], [], [])
			if efd in r:
				data = os.read(efd, 65536)
				if not data:                     # the engine's output closed: it quit or died
					self.child.wait()
					if self.quitting:
						return 0
					self.out_buf = b""
					self.crashed()
					continue
				self.out_buf += data
				while b"\n" in self.out_buf:
					line, self.out_buf = self.out_buf.split(b"\n", 1)
					self.from_engine(line + b"\n")
			if 0 in r:
				data = os.read(0, 65536)
				if not data:                     # fastchess closed our input: stop the engine and leave
					self.quitting = True
					self.to_engine(b"quit\n")
					try:
						self.child.wait(timeout=2)
					except subprocess.TimeoutExpired:
						self.child.kill()
					return 0
				gui_buf += data
				while b"\n" in gui_buf:
					line, gui_buf = gui_buf.split(b"\n", 1)
					self.from_gui(line + b"\n")


def main():
	if len(sys.argv) < 2:
		sys.exit(__doc__)
	g = Guard(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "/tmp/sf11_guard/crashes.log")

	def stop(signum, frame):
		try:
			g.child.kill()
		except Exception:
			pass
		sys.exit(0)

	signal.signal(signal.SIGTERM, stop)
	signal.signal(signal.SIGINT, stop)
	sys.exit(g.run())


if __name__ == "__main__":
	main()
