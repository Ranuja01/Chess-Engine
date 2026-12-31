/*
 * search_v2.cpp — search v2 (SEARCH_ARM=1), the negamax form of the search. Frames and plan: search_v2.h.
 *
 * #included by search_engine.cpp at its end, NOT compiled on its own: it calls that file's file-scope helpers and reads
 * its tables. Do not add it to setupAI.py or selfplay/build_uci.sh.
 *
 * Stage S1 is a one-for-one port: every behaviour knob of today's search is read here the same way, so the two searches
 * visit the same nodes under any setting. Pure diagnostics (probes, logs, counters that change nothing) are not ported.
 *
 * @author: Ranuja Pinnaduwage
 */

// VS Code's IntelliSense (which defines __INTELLISENSE__; compilers do not) parses an open file on its own, where nothing
// from search_engine.cpp is declared. Opened directly, this file hands the parser search_engine.cpp instead, which includes
// this file back at its end with the guard set, so the body below is parsed in its real context. Compilers skip to #else.
#if defined(__INTELLISENSE__) && !defined(SV2_INTELLISENSE_HOST)
#define SV2_INTELLISENSE_HOST
#include "search_engine.cpp"
#else

#include "sv2_probe.h"
#ifdef SV2_CORR_PROBE
#include "eval_v2.h"   // ks_probe, for the trust log
#endif
#ifdef SV2_SHADOW_LOG
#include <unistd.h>
#endif

#ifdef SV2_ORDER_PROBE
// The ordering profile's counters as op_* lines (sv2_probe.h; read by diagnostics/_order_profile.py): a tag with the knobs that
// tell the arms apart, each array flattened row-major, the late movers' counters in a verify build, and the statScore spread
// when ENABLE_STATSCORE_PROFILE collected it (samples, those within one 1,024-wide bucket of zero, P2.5, P50, P97.5).
std::string sv2_order_text()
{
	std::string t = "op_tag HIST_H1=" + std::to_string(Config::HIST_H1) + " STATSCORE_OFFSET=" + std::to_string((long)Config::STATSCORE_OFFSET) +
	                " STATSCORE_DIVISOR=" + std::to_string((long)Config::STATSCORE_DIVISOR) + " CONT_FORM=" + std::to_string(Config::CONT_FORM) +
	                " ENABLE_SINGULAR=" + std::to_string((int)Config::ENABLE_SINGULAR) + " CAPT_LOSING_LMR=" + std::to_string(Config::CAPT_LOSING_LMR) +
	                " SEE_PRUNE_CAPTURE_SLOPE=" + std::to_string(Config::SEE_PRUNE_CAPTURE_SLOPE) + "\n";
	auto put = [&t](const char *name, const long long *v, int n) {
		t += name;
		for (int k = 0; k < n; ++k)
			t += " " + std::to_string(v[k]);
		t += "\n";
	};
	const Sv2OrderProbe &p = g_sv2_op;
	put("op_nodes", &p.nodes[0][0], 9);
	put("op_searched", &p.searched[0][0], 9);
	put("op_quiets", &p.quiets[0][0], 9);
	put("op_pruned", &p.pruned[0][0], 9);
	put("op_best_idx", &p.best_idx[0][0][0], 2 * 3 * SV2_OP_BUCKETS);
	put("op_best_class", &p.best_class[0][0][0], 2 * 3 * SV2_OP_CLASSES);
	put("op_best_qrank", &p.best_qrank[0][0][0], 2 * 3 * SV2_OP_BUCKETS);
#ifdef SV2_RFP_VERIFY
	put("op_lmp_searched", &g_sv2_lb.searched[0][0], 3 * 6);
	put("op_lmp_raised", &g_sv2_lb.raised[0][0], 3 * 6);
	put("op_lmr_searched", &g_sv2_lr.searched[0][0][0], 3 * 6 * 3);
	put("op_lmr_raised", &g_sv2_lr.raised[0][0][0], 3 * 6 * 3);
#endif
	if (g_ss.n > 0)
		t += "op_statscore " + std::to_string(g_ss.n) + " " + std::to_string(g_ss.hist[SS_HALF - 1] + g_ss.hist[SS_HALF]) + " " +
		     std::to_string(statscore_percentile(0.025)) + " " + std::to_string(statscore_percentile(0.5)) + " " +
		     std::to_string(statscore_percentile(0.975)) + "\n";
	return t;
}
#endif

namespace sv2
{
#ifdef SV2_MOVE_PROBE
	// S3 step 0: remaining-depth bucket 1, 2, 3, 4+ of a pruned move.
	static inline int probe_rd(int rd) { return std::min(std::max(rd, 1), 4) - 1; }
#endif

	// SINGULAR_ISO LIST: per ply, the buffer swapped in while that ply's exclusion search runs. It keeps its capacity across
	// tests, so the swap allocates nothing once warm.
	static std::vector<Move> g_sing_spare[MAX_PLY];

#ifdef SV2_SING_CHECK
	// After an exclusion search with SINGULAR_ISO LIST off, how the caller's list changed (sv2_probe.h Sv2SingCheck): `before`
	// is a copy taken before the call, `data_before` its buffer address, `i` the caller's index.
	static void sv2_sing_check(const std::vector<Move> &before, const Move *data_before, const std::vector<Move> &after, size_t i)
	{
		++g_sv2_sc.tests;
		g_sv2_sc.realloc += after.data() != data_before;
		if (after == before)
			return;
		++g_sv2_sc.changed;
		g_sv2_sc.at_index += i >= after.size() || i >= before.size() || !(after[i] == before[i]);
		// The searched part [0, i] as a set: a move in it now that was not in it before is one the loop skips, and its
		// counterpart is searched twice.
		bool prefix = after.size() <= i || before.size() <= i;
		for (size_t a = 0; a <= i && !prefix; ++a)
		{
			bool found = false;
			for (size_t b = 0; b <= i && !found; ++b)
				found = after[a] == before[b];
			prefix = !found;
		}
		g_sv2_sc.prefix += prefix;
	}
#endif

	// Reduction and null-move counters (ENABLE_LMR_COUNTERS; counting only, no node changes). Histograms are indexed 0-7, the
	// last bucket holding 7 and above. Side index 1 = the root side to move, 0 = the opponent. Node type 1 = a window wider
	// than null (PV), 0 = a null window.
	static long g_lmr_r_hist[8];          // plies removed from a reduced (do_lmr) move's scout
	static long g_lmr_child_rem_hist[8];  // the reduced child's remaining depth at entry
	static long g_lmr_scouts[2];          // reduced scouts, by side
	static long g_lmr_pvs_research[2];    // ... searched again at full depth (PVS)
	static long g_lmr_verify_research[2]; // ... searched again by the near-miss rule (VERIFY)
	static long g_null_rem_hist[8];       // the null child's remaining depth at entry
	static long g_null_tries[2];          // null moves tried, by node type
	static long g_null_cuts[2];           // ... that cut
	static long g_verify_nodes[2];        // nodes under near-miss (VERIFY) re-searches, outermost only, by the outermost's side
	static long g_verify_unreduced[2];    // near-miss re-searches of a move whose first search was NOT reduced (already full depth)
	static long g_fh_accepted[2];         // reduced scouts that beat the node's bound for the side to move, kept without a re-search
	static int g_verify_nest = 0;         // open near-miss re-searches on the current path
	static bool g_static_cut = false;     // the last child returned through reverse futility (SV2_STATIC_CUT_STORE) or multi-cut
	static int g_sv2_node_best = 0;       // the node's best score so far, handed to score_move (SV2_RESEARCH_ADJ reads it)
	static int g_sv2_node_eval[MAX_PLY + 2];   // RFP_IMPROVING_PCT: each node's exact node-entry eval by ply (root frame), or NO_STATIC_EVAL
	// Each node's improving state by ply, for the consumers in score_move: 0 unknown (also plies 0-1, which are not v2 nodes and
	// never write it), 1 improving, 2 not improving. Written at every v2 node while RFP_IMPROVING_PCT, LMP_NOTIMP_CUT or
	// LMR_NOTIMP_RED is on.
	static int g_sv2_node_imp[MAX_PLY + 2];

	// Late-move pruning's move-count threshold at remaining depth rd for the node at ply cur_depth; LMP_NOTIMP_CUT removes that
	// percentage of it at a node known not to be improving.
	static inline int lmp_threshold(int rd, int cur_depth)
	{
		const int t = Config::LMP_BASE + Config::LMP_SCALE * rd * rd;
		if (Config::LMP_NOTIMP_CUT && cur_depth < MAX_PLY + 2 && g_sv2_node_imp[cur_depth] == 2)
			return t - t * Config::LMP_NOTIMP_CUT / 100;
		return t;
	}
	static long g_resadj[3];              // SV2_RESEARCH_ADJ: re-searches made one ply deeper, one shallower, skipped (shallower ≤ scout)
	static long g_lmr_frac_deeper[2];     // LMR_FRAC 2: reduced moves the depth-graded amount reduced past today's, by node type
	static inline int hist_bucket(int v) { return std::min(std::max(v, 0), 7); }

#ifdef SV2_SHADOW_LOG
	// The v2 reduction shadow's sampler (sv2_probe.h): 1 in SV2_SHADOW_N eligible scouts, none inside a shadow.
	static bool sv2_shadow_fire()
	{
		Sv2Shadow &g = g_sv2_shadow;
		if (g.in)
			return false;
		if (g.n < 0)
		{
			const char *e = std::getenv("SV2_SHADOW_N");
			g.n = e ? std::max(0, std::atoi(e)) : 0;
		}
		if (g.n == 0)
			return false;
		++g.eligible;
		if (g.eligible % g.n != 0)
			return false;
		if (g.fp == nullptr)
		{
			const char *d = std::getenv("SV2_SHADOW_DIR");
			const std::string path = std::string(d ? d : "/mnt/e/chess_data/shadow") + "/sv2shadow_" + std::to_string(getpid()) + ".txt";
			g.fp = std::fopen(path.c_str(), "a");
			if (g.fp == nullptr)
			{
				g.n = 0;   // no file, no logging: the search goes on unshadowed
				return false;
			}
			g.rng ^= (uint64_t)getpid() * 0x2545F4914F6CDD1Dull;
			std::fprintf(g.fp, "# SV2SHADOW pid=%d N=%d LMR_FRAC=%d LMR_FRAC_DIV=%d LMR_RED_CAP=%d STATSCORE_DIVISOR=%d STATSCORE_OFFSET=%d\n",
			             (int)getpid(), g.n, Config::LMR_FRAC, Config::LMR_FRAC_DIV, Config::LMR_RED_CAP, Config::STATSCORE_DIVISOR,
			             (int)Config::STATSCORE_OFFSET);
		}
		++g.fired;
		return true;
	}

	// SV2_SHADOW_CAPT=1: sample only the reduced captures (CAPT_LOSING_LMR), which are a small share of all reduced scouts.
	static bool sv2_shadow_wants(bool capture_move)
	{
		static const bool captures_only = [] { const char *e = std::getenv("SV2_SHADOW_CAPT"); return e && std::atoi(e) != 0; }();
		return capture_move || !captures_only;
	}

	static inline uint64_t sv2_shadow_rand()
	{
		uint64_t &x = g_sv2_shadow.rng;   // xorshift64
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		return x;
	}
#endif

#ifdef SV2_NODE_EVAL_PROBE
	// S4 option 0 (sv2_probe.h): each interior node's node-entry eval on the current path, root frame, NO_STATIC_EVAL when the
	// node has none. Every interior node writes its own ply at entry, so the ancestors' slots are this path's.
	static int g_nep_eval[MAX_PLY + 2];
#endif

	// Near-miss (VERIFY) rescue profile (ENABLE_LMR_COUNTERS; counting only). Every near-miss re-search of a reduced scout is
	// recorded in [0]; those whose final score beat the node's bound — a move the reduced fail-low alone would have dismissed —
	// also in [1]. Buckets: miss = the scout's distance below the bound (< 50, 200, 500, 1000, 2000, 4000, 8000, more; pawn =
	// 1000); red = plies the scout lost; idx = move index (1, 2, 3, 4-5, 6-9, 10-15, 16-24, 25+); rem = the node's remaining
	// depth; hist = butterfly history (< -8192, -1024, 0, = 0, < 1024, 8192, more, and one spare).
	struct RescueProfile
	{
		long n[2];
		long miss[2][8], red[2][8], idx[2][8], rem[2][8], hist[2][8];
		long threat[2];      // the move leaves an enemy piece attacked by a cheaper one that was not before
		long escape[2];      // the move ends every such attack on the mover's own pieces
		long pv[2];          // in a node with a window wider than null
		long crossed;        // the near-miss re-search itself crossed the bound (before any promotion)
		long overturned;     // ... and SV2_VERIFY_PROMOTE's full-depth search took the cross back
	};
	static RescueProfile g_rescue;
	static inline int miss_bucket(int m)
	{
		static constexpr int EDGES[7] = {50, 200, 500, 1000, 2000, 4000, 8000};
		int b = 0;
		while (b < 7 && m >= EDGES[b])
			++b;
		return b;
	}
	static inline int idx_bucket(int i) { return i <= 3 ? std::max(i - 1, 0) : i <= 5 ? 3 : i <= 9 ? 4 : i <= 15 ? 5 : i <= 24 ? 6 : 7; }
	static inline int history_bucket(int h)
	{
		return h < -8192 ? 0 : h < -1024 ? 1 : h < 0 ? 2 : h == 0 ? 3 : h < 1024 ? 4 : h < 8192 ? 5 : 6;
	}
	static inline void print_row(const char *name, const long (&row)[2][8])
	{
		std::cerr << " " << name << "=";
		for (int k = 0; k < 8; ++k)
			std::cerr << (k ? "/" : "") << row[0][k] << ":" << row[1][k];
	}
	// Whether the parent writes a child's result to the TT, and at what remaining depth, when the child returned through reverse
	// futility (SV2_STATIC_CUT_STORE 1: no write; 2: written at depth 1; 3: one ply shallower than searched).
	static inline bool static_cut_writes(bool static_cut) { return !static_cut || Config::SV2_STATIC_CUT_STORE >= 2; }
	static inline int static_cut_depth(bool static_cut, int rd)
	{
		return !static_cut ? rd : (Config::SV2_STATIC_CUT_STORE == 3 ? rd - 1 : 1);
	}

	/* RFP_THREAT_GATE: whether the side to move has a piece attacked by a cheaper enemy piece, the case where a static eval far
	   above beta can hide a piece that is about to be lost (a queen chased by rooks with no safe square left). queens_only:
	   the queen attacked by a pawn, minor or rook; otherwise also a rook attacked by a pawn or minor and a minor attacked by
	   a pawn. Attack sets as the threat-aware move ordering builds them. */
	static inline bool threatened_by_cheaper(const BoardState &st, bool queens_only)
	{
		const bool us = st.turn, them = !st.turn;
		const uint64_t occ = st.occupied, theirs = st.occupied_colour[them], ours = st.occupied_colour[us];
		uint64_t b, by_pawn = 0;
		for (b = st.pawns & theirs; b; b &= b - 1)
			by_pawn |= BB_PAWN_ATTACKS[them][__builtin_ctzll(b)];
		uint64_t by_minor = by_pawn;
		for (b = st.knights & theirs; b; b &= b - 1)
			by_minor |= BB_KNIGHT_ATTACKS[__builtin_ctzll(b)];
		for (b = st.bishops & theirs; b; b &= b - 1)
		{
			const int sq = __builtin_ctzll(b);
			by_minor |= BB_DIAG_ATTACKS[sq][BB_DIAG_MASKS[sq] & occ];
		}
		uint64_t by_rook = by_minor;
		for (b = st.rooks & theirs; b; b &= b - 1)
		{
			const int sq = __builtin_ctzll(b);
			by_rook |= BB_RANK_ATTACKS[sq][BB_RANK_MASKS[sq] & occ] | BB_FILE_ATTACKS[sq][BB_FILE_MASKS[sq] & occ];
		}
		if (st.queens & ours & by_rook)
			return true;
		if (queens_only)
			return false;
		return (st.rooks & ours & by_minor) || ((st.knights | st.bishops) & ours & by_pawn);
	}

	void print_counters()
	{
		std::cerr << "[sv2_lmr] r_hist=";
		for (int k = 0; k < 8; ++k)
			std::cerr << (k ? "/" : "") << g_lmr_r_hist[k];
		std::cerr << " child_rem_hist=";
		for (int k = 0; k < 8; ++k)
			std::cerr << (k ? "/" : "") << g_lmr_child_rem_hist[k];
		std::cerr << " scouts_opp/root=" << g_lmr_scouts[0] << "/" << g_lmr_scouts[1]
		          << " pvs_research=" << g_lmr_pvs_research[0] << "/" << g_lmr_pvs_research[1]
		          << " verify_research=" << g_lmr_verify_research[0] << "/" << g_lmr_verify_research[1] << std::endl;
		std::cerr << "[sv2_null] child_rem_hist=";
		for (int k = 0; k < 8; ++k)
			std::cerr << (k ? "/" : "") << g_null_rem_hist[k];
		std::cerr << " tries_null/pv=" << g_null_tries[0] << "/" << g_null_tries[1]
		          << " cuts_null/pv=" << g_null_cuts[0] << "/" << g_null_cuts[1] << std::endl;
		std::cerr << "[sv2_verify] nodes_opp/root=" << g_verify_nodes[0] << "/" << g_verify_nodes[1]
		          << " unreduced_opp/root=" << g_verify_unreduced[0] << "/" << g_verify_unreduced[1]
		          << " fh_accepted_opp/root=" << g_fh_accepted[0] << "/" << g_fh_accepted[1] << std::endl;
		// all:rescued per bucket
		std::cerr << "[sv2_rescue] verified=" << g_rescue.n[0] << " rescued=" << g_rescue.n[1] << " crossed=" << g_rescue.crossed
		          << " overturned=" << g_rescue.overturned;
		print_row("miss", g_rescue.miss);
		print_row("red", g_rescue.red);
		print_row("idx", g_rescue.idx);
		print_row("rem", g_rescue.rem);
		print_row("hist", g_rescue.hist);
		std::cerr << " threat=" << g_rescue.threat[0] << ":" << g_rescue.threat[1] << " escape=" << g_rescue.escape[0] << ":" << g_rescue.escape[1]
		          << " pv=" << g_rescue.pv[0] << ":" << g_rescue.pv[1] << std::endl;
		std::cerr << "[sv2_resadj] deeper=" << g_resadj[0] << " shallower=" << g_resadj[1] << " skipped=" << g_resadj[2] << std::endl;
		std::cerr << "[sv2_lmr_frac] graded_past_today_opp/root=" << g_lmr_frac_deeper[0] << "/" << g_lmr_frac_deeper[1] << std::endl;
	}

	// Mate scores keep today's form: MATE - plies from the game start, so a shorter mate scores higher.
	static constexpr int MATE = 9999999;

	// The score of the side to move being checkmated, built as today's search builds it (the mated side's colour, then the
	// root-side flip) and converted to the side-to-move frame.
	static inline int mated_score(const BoardState &st, int plies, int s)
	{
		int eval = st.turn ? MATE - plies : -MATE + plies;
		if (Config::side_to_play)
			eval = -eval;
		return s * eval;
	}

	// ── Lazy generation (Config::SV2_LAZY_GEN) ───────────────────────────────────────────────────────────────────────────
	/*
	 * Phase 2: the node's full list. Today's generated list, with phase 1's moves first in the order they were searched, so
	 * every move keeps today's index (on a first visit today's list starts with exactly those captures); stored in the move
	 * cache as the node's complete list.
	 */
	static void lazy_phase2(std::vector<BoardState> &state_history, uint64_t zobrist, int ply, Move previous_move, std::vector<Move> &list, size_t phase1)
	{
		const BoardState &cs = state_history.back();
		thread_local std::vector<Move> full;
		full.clear();
		generateLegalMovesReordered(full, cs.castling_rights, ~0ULL, ~0ULL, cs.occupied, cs.occupied_colour[true], cs.occupied_colour[!cs.turn],
		                            cs.occupied_colour[cs.turn], cs.pawns, cs.knights, cs.bishops, cs.rooks, cs.queens, cs.kings, cs.ep_square, cs.turn,
		                            ply, previous_move);
		list.resize(phase1);
		for (const Move &m : full)
			if (std::find(list.begin(), list.begin() + phase1, m) == list.begin() + phase1)
				list.push_back(m);
		addToMoveGenCache(zobrist, list, cs.castling_rights, cs.ep_square);
	}

	/*
	 * Phase 1: the node's list as far as it exists. A complete cached list goes through today's builder (phase1 stays
	 * SIZE_MAX: nothing to add). Otherwise the list is the leading good-tier captures (score >= MG_CAPTURE_TIER) in today's
	 * order, from the cache when an earlier visit cut on them, or from the noisy-only generator; a newly generated phase 1
	 * is cached marked "quiets pending", so a revisit is still a cache hit. Mode 2 runs phase 2 at once.
	 */
	static std::vector<Move> &lazy_phase1(std::vector<BoardState> &state_history, uint64_t zobrist, int ply, Move previous_move, size_t &phase1)
	{
		const BoardState &cs = state_history.back();
		const int cached = moveGenCacheState(zobrist, cs.castling_rights, cs.ep_square);
		if (cached == 1)
			return buildMoveListFromReordered(state_history, zobrist, ply, previous_move);
		std::vector<Move> &list = g_moveBuf[ply];
		if (cached == 2)
		{
			fillMoveGenCache(zobrist, cs.castling_rights, cs.ep_square, list);
			phase1 = list.size();
			return list;
		}
		int lead = 0;
		list.clear();
		generateLegalMovesReordered(list, cs.castling_rights, ~0ULL, ~0ULL, cs.occupied, cs.occupied_colour[true], cs.occupied_colour[!cs.turn],
		                            cs.occupied_colour[cs.turn], cs.pawns, cs.knights, cs.bishops, cs.rooks, cs.queens, cs.kings, cs.ep_square, cs.turn,
		                            ply, previous_move, true, &lead);
		list.resize(lead);
		if (Config::SV2_LAZY_GEN == 2 || lead == 0)
		{
			lazy_phase2(state_history, zobrist, ply, previous_move, list, (size_t)lead);
			return list;
		}
		phase1 = (size_t)lead;
		addToMoveGenCache(zobrist, list, cs.castling_rights, cs.ep_square);
		markMoveGenCacheQuietsPending(zobrist, cs.castling_rights, cs.ep_square);
		return list;
	}

	// ── Root-frame access to the shared tables ─────────────────────────────────────────────────────────────────────────
	// A window (a, b) in the frame of a node whose side to move is (or is not) the root side, as the root-frame window.
#ifdef SV2_CORR_PROBE
	// One line of the trust log (sv2_trust_file): "N rd lazy raw corr margin beta value | 44 king-safety counts | FEN". Scores are
	// the side to move's view in millipawns: raw = the full static eval, corr = the correction history's change, margin = the
	// reverse-futility margin asked at this node, value = what its own search says. The counts are ks_probe's first 44 (pairs, the
	// white king's first; 10-11 are the scored units, 36-43 the safe checks by piece type).
	static void trust_log_line(std::FILE *f, const BoardState &st, int rd, bool lazy, int raw, int corr, int margin, int beta, int value)
	{
		long long ks[70] = {};
		uint64_t pawns = st.pawns, knights = st.knights, bishops = st.bishops, rooks = st.rooks, queens = st.queens, kings = st.kings,
		         occupied = st.occupied, white = st.occupied_colour[true], black = st.occupied_colour[false], promoted = st.promoted,
		         castling = st.castling_rights;
		int ep = st.ep_square;
		ks_probe(pawns, knights, bishops, rooks, queens, kings, white, black, ks);
		std::fprintf(f, "N %d %d %d %d %d %d %d |", rd, (int)lazy, raw, corr, margin, beta, value);
		for (int i = 0; i < 44; ++i)
			std::fprintf(f, " %lld", ks[i]);
		std::fprintf(f, " | %s\n", create_fen(pawns, knights, bishops, rooks, queens, kings, occupied, white, black, promoted, castling, ep, st.turn).c_str());
	}
#endif

	template <bool RootSide> static inline int root_lo(int a, int b) { return RootSide ? a : -b; }
	template <bool RootSide> static inline int root_hi(int a, int b) { return RootSide ? b : -a; }

	// The TT bound flag of a score against a window, both in this node's frame, decided in the root frame as the TT stores it.
	template <bool RootSide>
	static inline TTFlag root_flag(int score, int a, int b)
	{
		const int sc = RootSide ? score : -score;
		return sc <= root_lo<RootSide>(a, b) ? TTFlag::UPPERBOUND : sc >= root_hi<RootSide>(a, b) ? TTFlag::LOWERBOUND : TTFlag::EXACT;
	}

	// Store a child's search result (this node's frame) with a stored window (this node's frame) and a flag.
	template <bool RootSide>
	static inline void tt_store(uint64_t zobrist, size_t plies, int score, int depth, TTFlag flag, int a, int b, const BoardState &child)
	{
		addToSearchEvalCache(zobrist, plies, RootSide ? score : -score, depth, flag, root_lo<RootSide>(a, b), root_hi<RootSide>(a, b),
		                     child.castling_rights, child.ep_square);
	}

	// Try a child's TT entry against a window in this node's frame; on a hit, score is set in this node's frame.
	template <bool RootSide>
	static inline void tt_use(TTEntry &entry, int &score, bool &using_tt, int a, int b, int &num_iterations, int halfmove_clock, int plies)
	{
		int sc = 0;
		use_tt_entry(entry, sc, using_tt, root_lo<RootSide>(a, b), root_hi<RootSide>(a, b), num_iterations, RootSide, false, halfmove_clock, plies);
		if (using_tt)
			score = RootSide ? sc : -sc;
	}

	/*
	 * A child search in this node's frame: the child (the position after `move`, already made) is searched to depth_limit with
	 * this node's window (a, b), and its result comes back in this node's frame.
	 */
	template <bool RootSide>
	static inline int child_search(int cur_depth, int depth_limit, int a, int b, const TimePoint &t0, std::vector<BoardState> &state_history,
	                               std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, Move move, int &num_iterations, bool capture_move,
	                               bool is_in_null_search)
	{
		return -negamax<!RootSide>(cur_depth + 1, depth_limit, -b, -a, t0, state_history, position_count, zobrist, move, num_iterations, capture_move,
		                           false, is_in_null_search);
	}

	/*
	 * The q-search at a horizon node (today's get_q_search_eval): searches, then stores the result in the q-cache with its
	 * bound against the window, both in the root frame. An abort value or a path-dependent draw (a bare 0 on a repetition) is
	 * not stored under QCACHE_SOUND_STORE.
	 */
	template <bool RootSide>
	static inline int qsearch_entry(int alpha, int beta, int cur_depth, const TimePoint &t0, std::vector<BoardState> &state_history, const BoardState &current_state,
	                                std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, Move prev_move, int &num_iterations)
	{
		if (Config::ENABLE_LMR_COUNTERS)
			g_qroot_lazy = false;
		const int result = qsearch(alpha, beta, cur_depth, 0, t0, state_history, position_count, zobrist, prev_move, num_iterations, RootSide);
		const int root_result = RootSide ? result : -result;
		const TTFlag flag = root_flag<RootSide>(result, alpha, beta);
		const bool unsound_store = Config::QCACHE_SOUND_STORE && (time_up.load(std::memory_order_relaxed) ||
		                                                          (root_result == 0 && is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, current_state)));
		if (!Config::DISABLE_QCACHE && !unsound_store)
		{
			if (Config::ENABLE_LMR_COUNTERS)   // S2-9 (count only)
			{
				++g_qstore;
				g_lazy_qstore += g_qroot_lazy;
			}
			addToQCache(zobrist, root_result, flag, current_state.castling_rights, current_state.ep_square);
		}
		return result;
	}

	// History after a quiet move's cutoff: killer, counter move, butterfly / continuation (1 and 2 plies) / piece-continuation
	// bonus, the threat history, and the malus on the quiets searched before it.
	static inline void quiet_cutoff_history(const BoardState &cs, const Move &move, const Move &previous_move, int cur_depth, int depth_limit,
	                                        std::vector<Move> &searched_quiets)
	{
		storeKillerMove(cur_depth, move);
		counterMoves[previous_move.from_square][previous_move.to_square] = move;
		const int b = hist_bonus(depth_limit - cur_depth);
		const Move p2 = (cur_depth >= 2) ? g_searchStack[cur_depth - 2] : Move{};
		const bool p2v = Config::ENABLE_CONT_HIST_2PLY && p2.from_square != p2.to_square;
		if (Config::ENABLE_HISTORY_SATURATION)
		{
			hist_update(historyHeuristics[cs.turn][move.from_square][move.to_square], b);
			hist_update(cmh_ref(cs.turn, previous_move, move, cs), b);
			if (p2v)
				hist_update(ch2_ref(cs.turn, p2, move, cs), b / Config::CONT2_GRAVITY_DIV);
			if (Config::ENABLE_PIECE_CONTHIST)
				hist_update(pieceContHist[cs.turn][pcont_ctx_key(previous_move, cs)][pcont_ent_key(move, cs)], b);
		}
		else
		{
			historyHeuristics[cs.turn][move.from_square][move.to_square] += b;
			cmh_ref(cs.turn, previous_move, move, cs) += 4 * b;
			if (p2v)
				ch2_ref(cs.turn, p2, move, cs) += 4 * b;
			if (Config::ENABLE_PIECE_CONTHIST)
				pieceContHist[cs.turn][pcont_ctx_key(previous_move, cs)][pcont_ent_key(move, cs)] += 4 * b;
		}
		threat_hist_on_cutoff(cs, move, searched_quiets, b, Config::ENABLE_HISTORY_SATURATION, Config::MALUS_DIV, Config::ENABLE_HISTORY_MALUS);
		// CONT_FORM: plies 2, 4 and 6 of the reference-form table (ply 1 went through cmh_ref above), always saturating
		if (Config::CONT_FORM)
		{
			cf_more_update(cs.turn, cur_depth, pcont_ent_key(move, cs), b);
			if (Config::ENABLE_HISTORY_MALUS)
				for (const Move &q : searched_quiets)
					if (!(q == move))
						cf_more_update(cs.turn, cur_depth, pcont_ent_key(q, cs), -b / Config::MALUS_DIV);
		}
		if (Config::ENABLE_HISTORY_MALUS)
		{
			for (const Move &q : searched_quiets)
			{
				if (q == move)
					continue;
				if (Config::ENABLE_HISTORY_SATURATION)
				{
					hist_update(historyHeuristics[cs.turn][q.from_square][q.to_square], -b / Config::MALUS_DIV);
					hist_update(cmh_ref(cs.turn, previous_move, q, cs), -b / Config::MALUS_DIV);
					if (p2v)
						hist_update(ch2_ref(cs.turn, p2, q, cs), -b / Config::CONT2_GRAVITY_DIV / Config::MALUS_DIV);
					if (Config::ENABLE_PIECE_CONTHIST)
						hist_update(pieceContHist[cs.turn][pcont_ctx_key(previous_move, cs)][pcont_ent_key(q, cs)], -b / Config::MALUS_DIV);
				}
				else
				{
					historyHeuristics[cs.turn][q.from_square][q.to_square] -= b / Config::MALUS_DIV;
					cmh_ref(cs.turn, previous_move, q, cs) -= 4 * b / Config::MALUS_DIV;
					if (p2v)
						ch2_ref(cs.turn, p2, q, cs) -= 4 * b / Config::MALUS_DIV;
					if (Config::ENABLE_PIECE_CONTHIST)
						pieceContHist[cs.turn][pcont_ctx_key(previous_move, cs)][pcont_ent_key(q, cs)] -= 4 * b / Config::MALUS_DIV;
				}
			}
		}
	}

	// Capture history after a capture's cutoff (ENABLE_CAPTURE_HIST), with the malus on the captures searched before it.
	static inline void capture_cutoff_history(const BoardState &cs, const Move &move, int cur_depth, int depth_limit, std::vector<Move> &searched_captures)
	{
		const int b = hist_bonus(depth_limit - cur_depth);
		if (Config::ENABLE_HISTORY_SATURATION)
			hist_update(capture_hist_ref(cs.turn, move.from_square, move.to_square, cs), b);
		else
			capture_hist_ref(cs.turn, move.from_square, move.to_square, cs) += b;
		if (Config::ENABLE_HISTORY_MALUS)
		{
			for (const Move &q : searched_captures)
			{
				if (q == move)
					continue;
				if (Config::ENABLE_HISTORY_SATURATION)
					hist_update(capture_hist_ref(cs.turn, q.from_square, q.to_square, cs), -b / Config::MALUS_DIV);
				else
					capture_hist_ref(cs.turn, q.from_square, q.to_square, cs) -= b / Config::MALUS_DIV;
			}
		}
	}

	// CAPHIST_QUIET_MALUS: after a quiet move's cutoff, the captures searched before it take the capture-history malus they
	// would take had a capture cut (the reference engines penalise every capture searched before the best move).
	static inline void capture_malus_on_quiet_cut(const BoardState &cs, int cur_depth, int depth_limit, const std::vector<Move> &searched_captures)
	{
		const int m = hist_bonus(depth_limit - cur_depth) / Config::MALUS_DIV;
		for (const Move &q : searched_captures)
		{
			if (Config::ENABLE_HISTORY_SATURATION)
				hist_update(capture_hist_ref(cs.turn, q.from_square, q.to_square, cs), -m);
			else
				capture_hist_ref(cs.turn, q.from_square, q.to_square, cs) -= m;
		}
	}

	// use_tt_entry's cut test without its side effect (the node count): would this child entry decide the move?
	static inline bool tt_entry_cuts(const TTEntry &entry, int root_alpha, int root_beta, int halfmove_clock, int plies)
	{
		if (Config::FIX_TT_R50 && halfmove_clock >= 90)
			return false;
		const int stored = tt_score_from_entry(entry.score, plies);
		return entry.flag() == TTFlag::EXACT || (entry.flag() == TTFlag::LOWERBOUND && stored >= root_beta) ||
		       (entry.flag() == TTFlag::UPPERBOUND && stored <= root_alpha);
	}

	template <bool RootSide>
	static inline bool child_reaches_late_path(int alpha, int beta, int rd, const Move &move, std::unordered_map<uint64_t, int> &position_count,
	                                           uint64_t child_zobrist, const BoardState &cs, int plies);

	// The history the LMP exemption and history pruning read (HIST_PRUNE_FORM): the butterfly entry, or the quiet's summed
	// history. cs is the position the move is played from.
	static inline long prune_history(const Move &move, const Move &previous_move, const BoardState &cs, int ply)
	{
		return Config::HIST_PRUNE_FORM ? quiet_history_sum(move, previous_move, cs, ply)
		                               : (long)historyHeuristics[cs.turn][move.from_square][move.to_square];
	}

	/*
	 * Late-move pruning decided before the move is made (SV2_PRUNE_EARLY). True only when score_move, given the made move,
	 * would return its pruned sentinel through late-move pruning: every test that comes before it there gives the same
	 * answer here (the child is not a repetition or fifty-move draw, its TT entry does not decide the move, it is not the
	 * first move or a full-window move, it gives no check), and the LMR eligibility, guards and the LMP condition hold. The
	 * child's key, castling rights, en passant square and halfmove clock are built from the move as update_state and
	 * make_move build them. Any case that needs the child position itself (castling, a pawn near the fifty-move limit, the
	 * passer knobs) returns false and the caller makes the move as usual.
	 */
	template <bool RootSide>
	static inline bool lmp_before_make(int alpha, int beta, int i, int cur_depth, int depth_limit, bool capture_move, bool currently_in_check,
	                                   const Move &move, const Move &previous_move, std::unordered_map<uint64_t, int> &position_count,
	                                   uint64_t child_zobrist, const BoardState &cs, int plies, int best_score)
	{
		// UNDERPROMO_QUIET bit UNDERPROMO_REDUCE (S3-20): a quiet under-promotion may be pruned as a quiet move.
		const bool quiet_kind = move.promotion == 1 || ((Config::UNDERPROMO_QUIET & Config::UNDERPROMO_REDUCE) && move.promotion < QUEEN);
		if (capture_move || !quiet_kind || currently_in_check || i == 0 || !Config::ENABLE_LMR || !Config::ENABLE_LMP)
			return false;
		const int rd = depth_limit - cur_depth;
		if (rd < 1 || rd > Config::LMP_MAX_DEPTH || i < lmp_threshold(rd, cur_depth))
			return false;
		const bool full_window_rd1 = RootSide ? (Config::FIX_MIN_RD1 == 2) : (Config::FIX_MIN_RD1 != 1);
		if (full_window_rd1 && rd == 1)
			return false;
		if (Config::PE_PASSER_EXT > 0 || Config::ENABLE_PASSER_PRUNE_EXEMPT || Config::PROTECT_TT_DEPTH)
			return false;
		// LMR guards, the capture-chain gates, the verification window, the pruning gates, the history exemption
		if (Config::PROTECT_PV && (beta - alpha > 1) && i <= Config::PROTECT_MAX_IDX)
			return false;
		if (Config::PROTECT_KILLERS && i <= Config::PROTECT_MAX_IDX &&
		    (killerMoves[cur_depth][0] == move || killerMoves[cur_depth][1] == move || counterMoves[previous_move.from_square][previous_move.to_square] == move))
			return false;
		if (Config::ENABLE_LMR_CAPCHAIN && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH)
			return false;
		if (g_verify_no_reduce_until >= 0 && cur_depth <= g_verify_no_reduce_until)
			return false;
		if ((Config::PE_PRUNE_GATE && pe_pawns_only(cs)) || (Config::FIX_MATE_GATE && best_score <= -9000000))
			return false;
		if (Config::ENABLE_LMP_HIST_EXEMPT && prune_history(move, previous_move, cs, cur_depth) >= Config::LMP_HIST_EXEMPT)
			return false;
		return child_reaches_late_path<RootSide>(alpha, beta, rd, move, position_count, child_zobrist, cs, plies);
	}

	/*
	 * Futility decided before the move is made (FUTILITY_PARENT): true when score_move, given the made move, would reach its
	 * child-eval futility test (the LMR eligibility and guards, late-move pruning not reached, no history or SEE prune, the
	 * futility depth window, no relevant pin in the child) and the node's own eval + that test's margin + FUTILITY_PARENT is
	 * below alpha. node_eval is the node's static eval in the root frame; bound receives the value the caller counts as the
	 * move's futility value, below alpha: the node's eval + the two margins, or + the test's margin only under
	 * FUTILITY_PARENT_BOUND. Any case that needs
	 * the child position itself, or a knob this test does not model, returns false and the move is made as usual.
	 */
	template <bool RootSide>
	static inline bool futility_before_make(int alpha, int beta, int i, int cur_depth, int depth_limit, bool capture_move, bool currently_in_check,
	                                        const Move &move, const Move &previous_move, std::unordered_map<uint64_t, int> &position_count,
	                                        uint64_t child_zobrist, const BoardState &cs, int plies, int best_score, int node_eval, int &bound)
	{
		constexpr int s = RootSide ? 1 : -1;
		if (capture_move || move.promotion != 1 || currently_in_check || i == 0 || !Config::ENABLE_LMR || !Config::ENABLE_FUTILITY)
			return false;
		const int rd = depth_limit - cur_depth;
		if (rd < 2 || rd > 4 || depth_limit < 5 || !(RootSide || cur_depth > 1))
			return false;
		const int value = s * node_eval + FUTILITY_MARGINS_EFF[rd - 1];
		if (value + Config::FUTILITY_PARENT >= alpha)
			return false;
		bound = Config::FUTILITY_PARENT_BOUND ? value : value + Config::FUTILITY_PARENT;
		// Late-move pruning, history pruning and SEE pruning come before futility in score_move: a move one of them could
		// take, or an exemption this test does not model, goes the normal way.
		if (Config::ENABLE_LMP && rd <= Config::LMP_MAX_DEPTH && i >= lmp_threshold(rd, cur_depth))
			return false;
		if (Config::ENABLE_HIST_PRUNE || Config::ENABLE_SEE_PRUNE || Config::PE_PASSER_EXT > 0 || Config::ENABLE_PASSER_PRUNE_EXEMPT ||
		    Config::PROTECT_TT_DEPTH || Config::PIN_FAST != 1)
			return false;
		// LMR guards, the capture-chain gate, the verification window, the pruning gates
		if (Config::PROTECT_PV && (beta - alpha > 1) && i <= Config::PROTECT_MAX_IDX)
			return false;
		if (Config::PROTECT_KILLERS && i <= Config::PROTECT_MAX_IDX &&
		    (killerMoves[cur_depth][0] == move || killerMoves[cur_depth][1] == move || counterMoves[previous_move.from_square][previous_move.to_square] == move))
			return false;
		if (Config::ENABLE_LMR_CAPCHAIN && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH)
			return false;
		if (g_verify_no_reduce_until >= 0 && cur_depth <= g_verify_no_reduce_until)
			return false;
		if ((Config::PE_PRUNE_GATE && pe_pawns_only(cs)) || (Config::FIX_MATE_GATE && best_score <= -9000000))
			return false;
		// The pin rule reads the child's pieces only: a quiet, non-promoting, non-castling move shifts one piece.
		const uint64_t from_bb = BB_SQUARES[move.from_square], to_bb = BB_SQUARES[move.to_square], ft = from_bb | to_bb;
		BoardState child = cs;
		child.occupied ^= ft;
		child.occupied_colour[cs.turn] ^= ft;
		for (uint64_t *bb : {&child.pawns, &child.knights, &child.bishops, &child.rooks, &child.queens, &child.kings})
			if (*bb & from_bb)
				*bb ^= ft;
		if (relevant_pin_exists_fast(child))
			return false;
		return child_reaches_late_path<RootSide>(alpha, beta, rd, move, position_count, child_zobrist, cs, plies);
	}

	/*
	 * The child-side tests a pre-make prune shares (lmp_before_make, futility_before_make): the move is not castling and gives
	 * no check, and the child, with its key, castling rights, en passant square and halfmove clock built as update_state and
	 * make_move build them, is not a repetition or a fifty-move draw and has no TT entry that would decide the move first. So
	 * score_move, given the made move, would reach its late-move path. Anything that needs the child position itself returns
	 * false.
	 */
	template <bool RootSide>
	static inline bool child_reaches_late_path(int alpha, int beta, int rd, const Move &move, std::unordered_map<uint64_t, int> &position_count,
	                                           uint64_t child_zobrist, const BoardState &cs, int plies)
	{
		const uint64_t from_bb = BB_SQUARES[move.from_square];
		const bool is_pawn = (cs.pawns & from_bb) != 0;
		const bool is_king = (cs.kings & from_bb) != 0;
		if (is_king && std::abs((int)(move.to_square & 7) - (int)(move.from_square & 7)) == 2)
			return false;   // castling: the rook moves too
		if (moveGivesCheckFast(cs, move))
			return false;   // a checking move goes the normal way (it may be extended; CHECK_LOSING_LMR may reduce it)
		// The child, as update_state and make_move build it
		uint64_t child_castling = cs.castling_rights & ~BB_SQUARES[move.to_square] & ~from_bb;
		if (is_king && !(cs.promoted & from_bb))
			child_castling &= cs.turn ? ~BB_RANK_1 : ~BB_RANK_8;
		int child_ep = -1;
		if (is_pawn)
		{
			const int diff = (int)move.to_square - (int)move.from_square;
			if (diff == 16 && (move.from_square >> 3) == 1)
				child_ep = move.from_square + 8;
			else if (diff == -16 && (move.from_square >> 3) == 6)
				child_ep = move.from_square - 8;
		}
		const int child_halfmove = (Config::FIX_HALFMOVE && is_pawn) ? 0 : cs.halfmove_clock + 1;
		if (child_halfmove >= 100)
			return false;   // the fifty-move test needs the child position
		// Repetition, with the child counted on the path exactly as make_move counts it
		const uint64_t rep_key = repetition_key(child_zobrist, child_castling, child_ep);
		bool rep;
		if (Config::REP_STACK && g_rep_in_search)
		{
			g_rep_path[g_rep_len++] = RepPathEntry{rep_key, is_pawn};
			rep = is_repetition_key(position_count, rep_key, Config::REPETITION_THRESHOLD);
			--g_rep_len;
		}
		else
		{
			position_count[rep_key]++;
			rep = is_repetition_key(position_count, rep_key, Config::REPETITION_THRESHOLD);
			if (--position_count[rep_key] == 0)
				position_count.erase(rep_key);
		}
		if (rep)
			return false;
		// A child TT entry that would decide the move first
		const TTEntry *entry = accessSearchEvalCache(child_zobrist, child_castling, child_ep);
		if (entry != nullptr && entry->depth >= rd && tt_entry_cuts(*entry, root_lo<RootSide>(alpha, beta), root_hi<RootSide>(alpha, beta), child_halfmove, plies + 1))
			return false;
		return true;
	}

	// What the ply-1 form of negamax exchanges with the root (set by reply_node; one ply-1 node is open at a time). A file-scope
	// record rather than parameters, so the interior's calls carry nothing for it.
	struct Ply1Exchange
	{
		std::vector<int> *scores;    // the carried reply scores, root frame
		std::vector<Move> *moves;    // the carried reply list; sorted in place and searched in that order
		RootScore *out;              // what goes back to the root: the list searched and its new scores
		std::vector<int> searched;   // this search's scores, root frame, one per move searched
	};
	static Ply1Exchange g_ply1{};

	/*
	 * An interior node below the root's children (today's maximizer, and the minimizer's non-root branch). In order: the time
	 * check, mate-distance bounds (FIX_MDP), the horizon (q-search or static eval), the node-entry eval (improving, RFP / null
	 * gate, lazy), reverse futility, null move, IIR, ProbCut, the singular probe, then the move loop (singular extension,
	 * score_move, OTV, the cutoff with its history updates and node TT store), and the no-legal-move and history / correction
	 * updates at the end. Scores and windows in the side-to-move frame.
	 *
	 * Ply1 is the reply node of a root move (reply_node). It differs where the old ply-1 branch did: a draw test at entry, the
	 * root's carried reply list and the scores handed back, no node-level cut, extension or pre-make prune (PLY1_NODE_PRUNE
	 * turns on reverse futility and the null move), and less learning at its exits. Each difference is marked by Ply1 below.
	 */
	template <bool RootSide, bool Ply1>
	int negamax(int cur_depth, int depth_limit, int alpha, int beta, const TimePoint &t0, std::vector<BoardState> &state_history,
	           std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, Move previous_move, int &num_iterations,
	           bool last_move_was_capture, bool last_move_was_null_move, bool is_in_null_search)
	{
		static_assert(!Ply1 || !RootSide, "the reply to a root move is never the root side's node");
		constexpr int s = RootSide ? 1 : -1;
		constexpr int side_bit = RootSide ? 1 : 0;   // the corrections' maximizer flag
		// Today's two node functions update the capture chain at different points of node entry; the order is kept (it
		// matters only on a time abort or a mate-distance return).
		if constexpr (RootSide)
			g_captureChain[cur_depth] = last_move_was_capture ? g_captureChain[cur_depth - 1] + 1 : std::max(0, g_captureChain[cur_depth - 1] - 1);

		if (time_up.load(std::memory_order_relaxed))
			return 0;
		else if (Config::NODE_LIMIT > 0 && num_iterations >= Config::NODE_LIMIT)
		{
			time_up.store(true, std::memory_order_relaxed);
			return 0;
		}
		else if (nodes_since_time_check++ >= Config::TIME_CHECK_NODES)
		{
			nodes_since_time_check = 0;
			if (search_clock_expired(t0))   // the hard limit, or TM_ITER_CAP's iteration cap
				time_up.store(true, std::memory_order_relaxed);
		}

		const int g = static_cast<int>(state_history.size());
		// FIX_MDP: when the mate-distance bounds alone settle the window, return the bound.
		if (Config::FIX_MDP && (RootSide || cur_depth > 1))
		{
			if (alpha >= MATE - (g + 1))
				return alpha;
			if (beta <= -MATE + g)
				return beta;
		}
		if constexpr (!RootSide)
			g_captureChain[cur_depth] = last_move_was_capture ? g_captureChain[cur_depth - 1] + 1 : std::max(0, g_captureChain[cur_depth - 1] - 1);

		BoardState current_state = state_history.back();
		if (Config::CONT_FORM)
			cf_push_incoming(cur_depth, previous_move, current_state);
		if (cur_depth >= depth_limit)
		{
			if (Config::ENABLE_LMR_COUNTERS)
				++g_hz_total;
			// An endgame-rooted search (use_q_precautions) takes the static eval at a horizon whose line target is below
			// QPREC_MIN_TARGET. QPREC_FIX (S2-2) sends some of those horizons to qsearch; its tests run only on this rare branch.
			bool static_leaf = use_q_precautions.load(std::memory_order_relaxed) && depth_limit < Config::QPREC_MIN_TARGET;
			if (static_leaf && Config::QPREC_FIX)
			{
				if ((Config::QPREC_FIX & Config::QPREC_OFF) || ((Config::QPREC_FIX & Config::QPREC_ITER) && g_iter_depth >= Config::QPREC_MIN_TARGET) ||
				    ((Config::QPREC_FIX & Config::QPREC_NULL) && is_in_null_search))
					static_leaf = false;
				else if ((Config::QPREC_FIX & Config::QPREC_IN_CHECK) &&
				         is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops,
				                  current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]))
					static_leaf = false;
			}
#ifdef SV2_CORR_PROBE
			// The correction's accuracy at a stand-pat decision (sv2_probe.h): two plies searched at beta, against the raw eval.
			if (Config::CORR2 && g_sv2_cp_depth == 0 && sv2_cp_stride() > 0 && beta > -9000000 && beta < 9000000 && ++g_sv2_cp.seen_q % sv2_cp_stride() == 0 &&
			    !is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops,
			              current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]))
			{
				const int raw = s * eval_by_mode(Config::QSTANDPAT_EVAL_MODE, state_history, zobrist, num_iterations);
				if (std::abs(raw - beta) <= SV2_CP_BINS / 2 * SV2_CP_BIN)
				{
					const int corr = corr2_stm(current_state, corr2_slots(current_state));
					int probe_nodes = 0;
					++g_sv2_cp_depth;
					const int value = negamax<RootSide>(cur_depth, depth_limit + 2, beta - 1, beta, t0, state_history, position_count, zobrist, previous_move,
					                                    probe_nodes, last_move_was_capture, last_move_was_null_move, true);
					--g_sv2_cp_depth;
					if (!time_up.load(std::memory_order_relaxed))
						g_sv2_cp.cut(1, raw - beta, value >= beta, corr);
				}
			}
#endif
			if (USE_Q_SEARCH && !static_leaf)
				return qsearch_entry<RootSide>(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, previous_move, num_iterations);
			// S2-2 (count only): a horizon that takes the static eval instead of the qsearch
			if (Config::ENABLE_LMR_COUNTERS)
			{
				++g_hz_static;
				g_hz_static_null += is_in_null_search;
				g_hz_static_check += is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops,
				                              current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]);
			}
			return s * get_board_evaluation(state_history, zobrist, num_iterations);
		}

		increment_node_count_with_decay(num_iterations);
		const uint64_t cur_hash = zobrist;
		const int no_move_score = -MATE + g;   // the best score before any move improves on it
		int best_score = no_move_score;
		const int alpha_orig = alpha, beta_orig = beta;
		Move best_move;
		bool all_moves_pruned = true;
		bool using_fp = false;
		int best_early_eval = no_move_score;
		int best_fut_bound = no_move_score;   // SV2_FUT_BOUND: the largest bound a futility prune justified (eval + margin)
		if constexpr (Ply1)
		{
			// No parent score_move tested this position for a draw. The root reads the reply list of every root move, so each
			// return from here on leaves one in out.
			if (is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, current_state) || fifty_move_draw(current_state))
			{
				++g_draw_empty_ply1_min;
				if (!g_ply1.moves->empty())
					g_ply1.out->second_moves = *g_ply1.moves;
				else
					g_ply1.out->second_moves = buildMoveListFromReordered(state_history, zobrist, cur_depth, previous_move);
				is_draw = true;
				return 0;
			}
			ascending_sort(*g_ply1.scores, *g_ply1.moves);   // root frame: the lowest is this side's best
			g_ply1.out->second_moves = *g_ply1.moves;
		}
		const bool currently_in_check = is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops,
		                                         current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]);
		if (!Ply1 && Config::ENABLE_IMPROVING && cur_depth < MAX_PLY)
			g_evalStack[cur_depth] = (!currently_in_check && (depth_limit - cur_depth) <= Config::IMPROVING_EVAL_WINDOW)
			                             ? static_eval_for_improving(state_history, zobrist)
			                             : NO_STATIC_EVAL;

		// Node-entry static eval for RFP and the null-move gate, in the ROOT frame (NO_STATIC_EVAL when not computed): the
		// corrected value, and the raw one the correction update at node exit reuses.
		int rfp_eval = NO_STATIC_EVAL;
		int rfp_raw_eval = NO_STATIC_EVAL;
		bool rfp_lazy = false;   // the node-entry eval is a lazy estimate (it then always cuts by reverse futility)
		const bool rfp_want_eval = !currently_in_check && (!Ply1 || Config::PLY1_NODE_PRUNE) &&
		                           ((Config::ENABLE_RFP && (beta - alpha) == 1 && (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH &&
		                             (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH) ||
		                            Config::ENABLE_NULL_EVAL_GATE || Config::SV2_NODE_EVAL_ALL);
		// RFP_THREAT_GATE: no reverse futility while the side to move has a piece attacked by a cheaper one (1: the queen only;
		// 2: any piece). Such a node also skips the lazy eval, so its static eval stays exact for the rest of the node.
		const bool rfp_threat = Config::RFP_THREAT_GATE && rfp_want_eval && Config::ENABLE_RFP && (beta - alpha) == 1 &&
		                        (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH &&
		                        threatened_by_cheaper(current_state, Config::RFP_THREAT_GATE == 1);
		if (rfp_want_eval)
		{
			// Lazy eval (LAZY_V2 bit 2), only where the reverse-futility prune is checked. The corrections are read first, so
			// a lazy exit is decided on the corrected value.
			const bool lazy_rfp = (Config::LAZY_V2 & 2) && Config::ENABLE_RFP && (!Ply1 || (Config::PLY1_NODE_PRUNE & 2)) && (beta - alpha) == 1 && beta > -9000000 && beta < 9000000 &&
			                      (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH &&
			                      !rfp_threat;
			const int corr_ch = Config::ENABLE_CORR_HIST ? corrhist_correction(current_state, side_bit) : 0;
			const int corr_c2 = Config::CORR2 ? corr2_root(current_state, side_bit) : 0;
			if (lazy_rfp)
				lazy_request(RootSide, s * (beta + Config::RFP_MARGIN * (depth_limit - cur_depth)) - corr_ch - corr_c2, LAZY_SITE_RFP);
			rfp_raw_eval = eval_by_mode(Config::RFP_EVAL_MODE, state_history, zobrist, num_iterations);
			if (lazy_rfp)
				lazy_request_end();
			rfp_lazy = lazy_rfp && g_lazy_fired;
			rfp_eval = rfp_raw_eval + corr_ch + corr_c2;
			if (lazy_rfp && g_lazy_fired && s * rfp_eval - Config::RFP_MARGIN * (depth_limit - cur_depth) < beta)
				++g_lazy_nocut;
		}
		// RFP_IMPROVING_PCT: an improving node (its exact eval better for the side to move than two plies back) cuts with part
		// of one margin step less. A lazy estimate never counts as improving: lazy eval answered against the full margin's bound.
		int rfp_margin = Config::RFP_MARGIN * (depth_limit - cur_depth);
		if ((Config::RFP_IMPROVING_PCT || Config::LMP_NOTIMP_CUT || Config::LMR_NOTIMP_RED) && cur_depth < MAX_PLY + 2)
		{
			g_sv2_node_eval[cur_depth] = rfp_lazy ? NO_STATIC_EVAL : rfp_eval;
			// plies 0 and 1 are not search v2 nodes, so the first ply with a v2 node two plies back is 4
			const int back = cur_depth >= 4 ? g_sv2_node_eval[cur_depth - 2] : NO_STATIC_EVAL;
			const bool known = !rfp_lazy && rfp_eval != NO_STATIC_EVAL && back != NO_STATIC_EVAL;
			const bool improving = known && (RootSide ? rfp_eval > back : rfp_eval < back);
			g_sv2_node_imp[cur_depth] = !known ? 0 : (improving ? 1 : 2);
			if (improving)
				rfp_margin -= Config::RFP_MARGIN * Config::RFP_IMPROVING_PCT / 100;
		}
#ifdef SV2_RFP_VERIFY
		g_sv2_rv_eval[cur_depth & (SV2_RV_SLOTS - 1)] = rfp_eval;
		const bool rv_skip_here = g_sv2_rv_skip == cur_depth;   // this node is a verification search: no reverse futility here
		if (rv_skip_here)
			g_sv2_rv_skip = -1;
		// improving on the node-entry eval two plies back; plies 0 and 1 are not v2 nodes, so cur_depth 2-3 read unknown
		auto rv_class = [&]() {
			const int back = cur_depth >= 4 ? g_sv2_rv_eval[(cur_depth - 2) & (SV2_RV_SLOTS - 1)] : NO_STATIC_EVAL;
			return back == NO_STATIC_EVAL ? 2 : ((RootSide ? rfp_eval > back : rfp_eval < back) ? 0 : 1);
		};
#else
		constexpr bool rv_skip_here = false;
#endif
#ifdef SV2_NODE_EVAL_PROBE
		{
			Sv2NodeEvalProbe &p = g_sv2_nep;
			const int rdp = sv2_nep_rd(depth_limit - cur_depth);
			const int pv = (beta - alpha) > 1;
			++p.nodes[pv][currently_in_check][rdp];
			if (!currently_in_check && rfp_eval != NO_STATIC_EVAL)
				++p.with_eval[pv][rdp];
			if (cur_depth < MAX_PLY + 2)
				g_nep_eval[cur_depth] = rfp_eval;
			// improving as the references define it, on this eval two plies back (ply 0, the root, keeps none)
			if (Config::ENABLE_RFP && rfp_eval != NO_STATIC_EVAL && (beta - alpha) == 1 && beta > -9000000 && beta < 9000000 &&
			    (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH && !rfp_threat)
			{
				const int back = (cur_depth >= 3 && cur_depth < MAX_PLY + 2) ? g_nep_eval[cur_depth - 2] : NO_STATIC_EVAL;
				const int cls = back == NO_STATIC_EVAL ? 2 : ((RootSide ? rfp_eval > back : rfp_eval < back) ? 0 : 1);
				++p.rfp_test[cls];
				p.rfp_fire[cls] += (s * rfp_eval - Config::RFP_MARGIN * (depth_limit - cur_depth) >= beta);
			}
		}
#endif

#ifdef SV2_CORR_PROBE
		// The correction's accuracy at the nodes reverse futility tests (sv2_probe.h): the node's error as its own search sees it.
		if (Config::CORR2 && g_sv2_cp_depth == 0 && rfp_eval != NO_STATIC_EVAL && (beta - alpha) == 1 && beta > -9000000 && beta < 9000000 &&
		    (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH)
		{
			const int stride = sv2_cp_stride();
			if (stride > 0 && ++g_sv2_cp.seen % stride == 0)
			{
				const int rd = depth_limit - cur_depth;
				const Corr2Slots slots = corr2_slots(current_state);
				const int t = current_state.turn;
				const double pawn = g_corr2_pawn[t][slots.pawn] / (double)CORR2_LIMIT;
				const double pieces = (g_corr2_npw[t][slots.white] + g_corr2_npb[t][slots.black]) / (double)CORR2_LIMIT;
				// a lazy node-entry eval is a bound: the error is measured from the full one
				const int raw = s * (rfp_lazy ? eval_by_mode(Config::RFP_EVAL_MODE, state_history, zobrist, num_iterations) : rfp_raw_eval);
				int probe_nodes = 0;
				++g_sv2_cp_depth;
				const int value = negamax<RootSide>(cur_depth, depth_limit, raw - SV2_CP_WINDOW, raw + SV2_CP_WINDOW, t0, state_history, position_count, zobrist,
				                                    previous_move, probe_nodes, last_move_was_capture, last_move_was_null_move, true);
				--g_sv2_cp_depth;
				if (!time_up.load(std::memory_order_relaxed))
				{
					Sv2CorrProbe &q = g_sv2_cp;
					const int r = rd <= 1 ? 0 : (rd <= 3 ? 1 : 2);
					const double y = std::max(-SV2_CP_WINDOW, std::min(SV2_CP_WINDOW, value - raw));
					++q.n[r][side_bit];
					q.y[r][side_bit] += y, q.yy[r][side_bit] += y * y;
					q.p[r][side_bit] += pawn, q.pp[r][side_bit] += pawn * pawn, q.py[r][side_bit] += pawn * y;
					q.w[r][side_bit] += pieces, q.ww[r][side_bit] += pieces * pieces, q.wy[r][side_bit] += pieces * y;
					q.pw[r][side_bit] += pawn * pieces;
					q.cut(0, raw - rfp_margin - beta, value >= beta, Config::CORR2_WP * pawn + Config::CORR2_WN * pieces);
					if (std::FILE *const log = sv2_trust_file())
						trust_log_line(log, current_state, rd, rfp_lazy, raw, (int)std::lround(Config::CORR2_WP * pawn + Config::CORR2_WN * pieces),
						               rfp_margin, beta, value);
				}
				// Razoring's question at the same node, when its eval is below alpha: does the quiescence search fail low where the
				// node's own search on its own window does?
				if (raw < alpha && rd <= SV2_CP_RAZOR_RD && !time_up.load(std::memory_order_relaxed))
				{
					int q_nodes = 0, t_nodes = 0;
					++g_sv2_cp_depth;
					const int qv = qsearch_entry<RootSide>(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, previous_move, q_nodes);
					const int tv = negamax<RootSide>(cur_depth, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, previous_move, t_nodes,
					                                 last_move_was_capture, last_move_was_null_move, true);
					--g_sv2_cp_depth;
					if (!time_up.load(std::memory_order_relaxed))
						g_sv2_cp.razor(rd, alpha - raw, qv <= alpha, tv <= alpha, q_nodes, t_nodes);
				}
			}
		}
#endif

		// Reverse futility (static null move): far enough above beta, a quiet move is assumed to hold. Not in an exclusion search
		// under SINGULAR_ISO STATIC, whose question is whether another move holds.
		const bool iso_static = Config::ENABLE_SINGULAR && (Config::SINGULAR_ISO & Config::SING_ISO_STATIC) &&
		                        g_excluded_move[cur_depth].from_square != g_excluded_move[cur_depth].to_square;
		if (Config::ENABLE_RFP && !iso_static && rfp_eval != NO_STATIC_EVAL && (beta - alpha) == 1 && beta > -9000000 && beta < 9000000 &&
		    (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH &&
		    s * rfp_eval - rfp_margin >= beta && !rfp_threat && !rv_skip_here && (!Ply1 || (Config::PLY1_NODE_PRUNE & 2)))
		{
			if constexpr (Ply1)
				++g_ply1_rfp_cuts;
#ifdef SV2_RFP_VERIFY
			if (g_sv2_rv_depth > 0)
				++g_sv2_rv.nested;
			else
			{
				const int cls = rv_class();
				const int rdi = std::min(depth_limit - cur_depth, 7) - 1;
				const int clear = s * rfp_eval - Config::RFP_MARGIN * (depth_limit - cur_depth) - beta;
				const int ci = clear < 250 ? 0 : (clear < 1000 ? 1 : 2);
				++g_sv2_rv.cuts[cls][rdi][ci];
				const int stride = sv2_rv_stride();
				if (stride > 0 && ++g_sv2_rv.seen % stride == 0)
				{
					++g_sv2_rv_depth;
					g_sv2_rv_skip = cur_depth;
					const int value = negamax<RootSide>(cur_depth, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, previous_move,
					                                    num_iterations, last_move_was_capture, last_move_was_null_move, is_in_null_search);
					g_sv2_rv_skip = -1;
					--g_sv2_rv_depth;
					if (!time_up.load(std::memory_order_relaxed))
					{
						++g_sv2_rv.checked[cls][rdi][ci];
						g_sv2_rv.wrong[cls][rdi][ci] += value < beta;
					}
				}
			}
#endif
			if (Config::SV2_STATIC_CUT_STORE)
				g_static_cut = true;
#ifdef SV2_SAVER_COUNT
			g_sv2_saver.rfp_ply = cur_depth;
#endif
			// S2-9 (count only): with LAZY_V2 bit 2 every RFP return had its eval requested lazily, so g_lazy_fired is this node's
			if (Config::ENABLE_LMR_COUNTERS)
			{
				++g_rfp_ret;
				g_rfp_lazy_ret += ((Config::LAZY_V2 & 2) && g_lazy_fired);
			}
			// LAZY_FAIL_HARD (S2-9): a lazy estimate proved the cut, not its size. 1 returns beta; 2 returns what the exit proved,
			// the estimate less the margin it cleared its bound by (never below beta).
			if (Config::LAZY_FAIL_HARD && rfp_lazy)
				return Config::LAZY_FAIL_HARD == 2 ? std::max(beta, s * rfp_eval - g_lazy_margin) : beta;
			if (Config::RFP_RETURN_BLEND > 0)   // the returned score pulled toward the bound
				return (Config::RFP_RETURN_BLEND * beta + (100 - Config::RFP_RETURN_BLEND) * (s * rfp_eval)) / 100;
			return s * rfp_eval;
		}
#ifdef SV2_RFP_VERIFY
		// Near misses: an eligible node the cut missed by at most one margin step (eval >= beta + margin * (rd - 1)), the cuts a
		// margin narrowed by one step would add. A sampled one runs its own search through a nested call (which samples nothing)
		// and returns that value; "held" = it reached beta, so the added cut would have been right.
		if (Config::ENABLE_RFP && rfp_eval != NO_STATIC_EVAL && (beta - alpha) == 1 && beta > -9000000 && beta < 9000000 &&
		    (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH && !rfp_threat &&
		    !rv_skip_here && g_sv2_rv_depth == 0 && Config::RFP_MARGIN > 0)
		{
			const int rd = depth_limit - cur_depth;
			const int deficit = beta - (s * rfp_eval - Config::RFP_MARGIN * rd);   // > 0: the bar was missed by this much
			if (deficit > 0 && deficit <= Config::RFP_MARGIN)
			{
				if (rfp_lazy)
					++g_sv2_rv.near_lazy;   // an estimate, not the eval: its distance to the bar is not known
				else
				{
					const int cls = rv_class();
					const int rdi = std::min(rd, 7) - 1;
					const int di = deficit * 3 <= Config::RFP_MARGIN ? 0 : (deficit * 3 <= 2 * Config::RFP_MARGIN ? 1 : 2);
					++g_sv2_rv.near[cls][rdi][di];
					const int stride = sv2_rv_stride();
					if (stride > 0 && ++g_sv2_rv.near_seen % stride == 0)
					{
						++g_sv2_rv_depth;
						const int value = negamax<RootSide>(cur_depth, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, previous_move,
						                                    num_iterations, last_move_was_capture, last_move_was_null_move, is_in_null_search);
						--g_sv2_rv_depth;
						if (!time_up.load(std::memory_order_relaxed))
						{
							++g_sv2_rv.near_checked[cls][rdi][di];
							g_sv2_rv.near_held[cls][rdi][di] += value >= beta;
						}
						return value;
					}
				}
			}
		}
#endif

		// Razoring: far enough below alpha at a null-window node, the quiescence search decides (RAZOR_MARGIN, search_engine.h). Only
		// on an exact eval: a lazy estimate is a bound, and a node holding one has already cut.
		if (!Ply1 && Config::RAZOR_MARGIN > 0 && rfp_eval != NO_STATIC_EVAL && !rfp_lazy && (beta - alpha) == 1 && alpha > -9000000 && alpha < 9000000 &&
		    (depth_limit - cur_depth) >= Config::RAZOR_MIN_RD && (depth_limit - cur_depth) <= Config::RAZOR_MAX_RD &&
		    s * rfp_eval < alpha - Config::RAZOR_MARGIN - Config::RAZOR_SLOPE * (depth_limit - cur_depth) * (depth_limit - cur_depth))
		{
			const int q = qsearch_entry<RootSide>(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, previous_move, num_iterations);
			if (time_up.load(std::memory_order_relaxed))
				return 0;
			if (!Config::RAZOR_VERIFY || q <= alpha)
				return q;
		}

		// This node is the exclusion search of a singular test (the same position and ply, the TT move excluded). SINGULAR_ISO
		// GATES / LEARN say which of the calling node's shared parts it leaves alone.
		const bool excluding = Config::ENABLE_SINGULAR && (g_excluded_move[cur_depth].from_square != g_excluded_move[cur_depth].to_square);
		const bool iso_gates = excluding && (Config::SINGULAR_ISO & Config::SING_ISO_GATES);
		const bool iso_learn = excluding && (Config::SINGULAR_ISO & Config::SING_ISO_LEARN);

		// Null move. The depth gate has one knob per side (NULLMOVE_CURDEPTH_MAXI / _MINI). FIX_NULL_LOSS_BETA (S2-14): not
		// against a losing-mate beta, where a reduced null search would only "prove" the side is not mated within its horizon.
		// Not in an isolated exclusion search: a null cut would say "not singular" for a reason unrelated to the other moves.
		const int null_min_depth = RootSide ? Config::NULLMOVE_CURDEPTH_MAXI : Config::NULLMOVE_CURDEPTH_MINI;
		// At ply 1 the null move needs PLY1_NODE_PRUNE bit 1 and a null window, in place of the ply gate.
		const bool null_here = Ply1 ? ((Config::PLY1_NODE_PRUNE & 1) && (beta - alpha) == 1 && beta > -9000000 && beta < 9000000) : cur_depth >= null_min_depth;
		bool mate_threat = false;   // SV2_NULL_THREAT: passing loses to a mate, so no move here is pruned or reduced
		if (Config::ENABLE_NULLMOVE && !iso_gates && null_here && depth_limit >= 5 && !last_move_was_capture && !last_move_was_null_move &&
		    !currently_in_check && !isUnsafeForNullMovePruning(current_state) && (!Config::ENABLE_NULL_EVAL_GATE || s * rfp_eval >= beta) &&
		    !(Config::FIX_NULL_LOSS_BETA && beta <= -9000000))
		{
			if constexpr (Ply1)
				++g_ply1_null_tries;
			// The null search reuses this history slot: keep this node's lazy-eval record and put it back (LAZY_V2_KEEP).
			const LazyPly lazy_keep = g_lazy_ply[g & 2047];
			// HYG_FIX bit HYG_REP_NULL (S2-11): repetition scans inside the null search start at this point of the path.
			const int rep_null_floor = g_rep_null_floor;
			if (Config::HYG_FIX & Config::HYG_REP_NULL)
				g_rep_null_floor = g_rep_len;
			state_history.back().turn = !state_history.back().turn;
			const int cur_ep_square = state_history.back().ep_square;
			state_history.back().ep_square = -1;
			updateZobristHashForNullMove(zobrist);

			int reduced_depth = depth_reduction(depth_limit);
			reduced_depth -= Config::NULLMOVE_EXTRA;
			if (depth_limit >= 10)
				reduced_depth -= 1;
			if (Config::ENABLE_NULLMOVE_EVAL_R && rfp_eval != NO_STATIC_EVAL)
			{
				const int extra_R = std::min((s * rfp_eval - beta) / Config::NULLMOVE_R_DIV, Config::NULLMOVE_R_CAP);
				if (extra_R > 0)
					reduced_depth -= extra_R;
			}
			if (Config::NULLMOVE_PROGRESSIVE)
			{
				const int base_depth = depth_limit - g_check_extensions;   // the iteration depth without check extensions
				if (base_depth >= 12)
					reduced_depth -= 1;
				if (base_depth >= 14)
					reduced_depth -= 1;
			}
			TTEntry *entry = accessSearchEvalCache(zobrist, state_history.back().castling_rights, state_history.back().ep_square);
			int null_move_score = 0;
			bool null_tt = false;
			if (entry != nullptr && entry->depth >= (reduced_depth - cur_depth) && entry->flag() == TTFlag::EXACT)
			{
				null_move_score = s * tt_score_from_entry(entry->score, g);
				null_tt = true;
				increment_node_count_with_decay(num_iterations);
			}
			if (Config::ENABLE_LMR_COUNTERS)
			{
				++g_null_tries[beta - alpha > 1];
				++g_null_rem_hist[hist_bucket(reduced_depth - cur_depth - 1)];
			}
#ifdef SV2_NODE_EVAL_PROBE
			const int nep_cls = rfp_eval == NO_STATIC_EVAL ? 2 : (s * rfp_eval >= beta ? 0 : 1);
			++g_sv2_nep.null_tried[nep_cls];
#endif
			if (!null_tt)
			{
				Move dummy_move;
				if (Config::ENABLE_CONT_HIST_2PLY && cur_depth < MAX_PLY)
					g_searchStack[cur_depth] = dummy_move;   // a null move breaks the 2-ply continuation chain
				// A4: the null search probes (beta - 1, beta), as the cut below tests beta; the maximizer probes (alpha, alpha + 1)
				// unless FIX_MAX_NULL (the same at non-PV nodes).
				const int na = (!RootSide || Config::FIX_MAX_NULL) ? beta - 1 : alpha;
				null_move_score = -negamax<!RootSide>(cur_depth + 1, reduced_depth, -(na + 1), -na, t0, state_history, position_count, zobrist, dummy_move,
				                                     num_iterations, false, true, true);
				g_static_cut = false;   // a reverse-futility return inside the null search is not this node's
			}
			state_history.back().turn = !state_history.back().turn;
			state_history.back().ep_square = cur_ep_square;
			zobrist = cur_hash;
			g_rep_null_floor = rep_null_floor;
			if (Config::LAZY_V2_KEEP)
				g_lazy_ply[g & 2047] = lazy_keep;
			// HYG2_FIX bit HYG2_NULL_TIME (S2-21): a null search cut short by the stop returns a partial value; it must not
			// become this node's result (the parent would store it). 0 is the stop's value everywhere (the TT refuses it).
			if ((Config::HYG2_FIX & Config::HYG2_NULL_TIME) && time_up.load(std::memory_order_relaxed))
				return 0;
			if (null_move_score >= beta)
			{
#ifdef SV2_NODE_EVAL_PROBE
				++g_sv2_nep.null_cut[nep_cls];
#endif
				if constexpr (Ply1)
					++g_ply1_null_cuts;
				if (Config::ENABLE_LMR_COUNTERS)
					++g_null_cuts[beta - alpha > 1];
				if (Config::ENABLE_NULL_MATE_CLAMP && null_move_score >= 9000000)
					return beta;   // an unproven mate returns the bound
				return null_move_score;
			}
			// The null search's refutation is a mate against this side (Stockfish 1.1's mate threat): every move is "dangerous".
			mate_threat = Config::SV2_NULL_THREAT && null_move_score <= -9000000;
		}

		// IIR: one ply less on a first visit (no cached move list) with depth to spare; not in an isolated exclusion search,
		// whose depth the singular test sets.
		if (!Ply1 && Config::ENABLE_IIR && !iso_gates && !currently_in_check && (depth_limit - cur_depth) >= Config::IIR_MIN_DEPTH &&
		    !moveGenCacheHasMoves(zobrist, current_state.castling_rights, current_state.ep_square))
			depth_limit -= 1;

#ifdef SV2_MOVE_PROBE
		const bool probe_hit = moveGenCacheHasMoves(zobrist, current_state.castling_rights, current_state.ep_square);
#endif
		// Lazy generation: phase1 = the length of a list whose quiet moves are not generated yet (SIZE_MAX = complete).
		size_t phase1 = SIZE_MAX;
		const bool lazy = !Ply1 && Config::SV2_LAZY_GEN && !currently_in_check && cur_depth < MOVE_POOL_PLIES && !Config::ENABLE_PROBCUT && !Config::ENABLE_SINGULAR &&
		                  !Config::ENABLE_TT_MOVE;
		std::vector<Move> &moves_list = Ply1   ? *g_ply1.moves
		                                : lazy ? lazy_phase1(state_history, zobrist, cur_depth, previous_move, phase1)
		                                       : buildMoveListFromReordered(state_history, zobrist, cur_depth, previous_move);
#ifdef SV2_MOVE_PROBE
		// The probe's remembered move for this position (written at this node's cutoff or best-move exit on an earlier visit).
		const uint64_t probe_key = make_move_cache_key(zobrist, current_state.castling_rights, current_state.ep_square);
		Sv2ProbeSlot &probe_slot = g_sv2_probe_slots[probe_key & ((1u << SV2_PROBE_BITS) - 1)];
		const Move probe_rem_move(probe_slot.from, probe_slot.to, probe_slot.promo);
		int probe_rem_idx = -1;
		if (probe_slot.key == probe_key)
			for (size_t k = 0; k < moves_list.size(); ++k)
				if (moves_list[k] == probe_rem_move)
				{
					probe_rem_idx = (int)k;
					break;
				}
		++g_sv2_probe.lists;
		g_sv2_probe.lists_hit += probe_hit;
		g_sv2_probe.moves_main += (long long)moves_list.size();
		// Lazy generation's payoff (S3 picker option B): on a generated list (cache miss), the leading run of captures and
		// promotions, and the quiet moves behind it; a cutoff inside that run would have needed no quiet generation at all.
		int probe_noisy_lead = 0;
		long long probe_quiets = 0;
		if (!probe_hit)
		{
			const uint64_t opp = current_state.occupied_colour[!current_state.turn];
			bool lead = true;
			for (const Move &m : moves_list)
			{
				const bool noisy = m.promotion != 1 || (BB_SQUARES[m.to_square] & opp) ||
				                   (m.to_square == current_state.ep_square && (current_state.pawns & BB_SQUARES[m.from_square]));
				if (lead && noisy)
					++probe_noisy_lead;
				else
					lead = false;
				probe_quiets += !noisy;
			}
			g_sv2_probe.miss_moves += (long long)moves_list.size();
			g_sv2_probe.miss_quiets += probe_quiets;
			g_sv2_probe.miss_noisy_lead += probe_noisy_lead;
			g_sv2_probe.miss_no_noisy += (probe_noisy_lead == 0);
		}
		if (probe_rem_idx >= 0)
		{
			if (probe_hit)
			{
				++g_sv2_probe.rem_hit_have;
				g_sv2_probe.rem_hit_head += (probe_rem_idx == 0);
			}
			else
			{
				++g_sv2_probe.rem_miss_have;
				g_sv2_probe.rem_miss_at0 += (probe_rem_idx == 0);
			}
		}
#endif
		MalusList malus_quiets, malus_captures;   // history-gravity malus lists (empty when the malus is off)
		std::vector<Move> &searched_quiets = malus_quiets.v, &searched_captures = malus_captures.v;

		// OTV's reference: the node's own static eval, when RFP / the null gate did not compute it.
		if (!Ply1 && Config::ENABLE_OTV && rfp_eval == NO_STATIC_EVAL && !g_in_verify && !currently_in_check && (!Config::OTV_PV_ONLY || (beta - alpha) > 1) &&
		    (depth_limit - cur_depth) >= Config::OTV_MIN_REMAINING)
			rfp_eval = eval_by_mode(Config::RFP_EVAL_MODE, state_history, zobrist, num_iterations);

		// ProbCut: at a non-PV node, a good capture or promotion that holds a null window PROBCUT_MARGIN above beta at reduced
		// depth cuts the node.
		if (!Ply1 && Config::ENABLE_PROBCUT && !g_in_verify && !currently_in_check && (beta - alpha) == 1 && (depth_limit - cur_depth) >= Config::PROBCUT_MIN_DEPTH &&
		    alpha > -9000000 && alpha < 9000000 && beta > -9000000 && beta < 9000000)
		{
			const int probcut_beta = beta + Config::PROBCUT_MARGIN;
			int probcut_tried = 0;
			for (size_t i = 0; i < moves_list.size() && probcut_tried < Config::PROBCUT_CANDIDATES; ++i)
			{
				Move &move = moves_list[i];
				if (iso_gates && move == g_excluded_move[cur_depth])   // the excluded move must not cut the search that excludes it
					continue;
				const bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
				const bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);
				if (!(capture_move || move.promotion != 1))
					continue;
				if (see(move.to_square, current_state.turn, current_state) < 0)
					continue;
				++probcut_tried;
				updateZobristHashForMove(zobrist, move.from_square, move.to_square, capture_move, current_state.pawns, current_state.knights, current_state.bishops,
				                         current_state.rooks, current_state.queens, current_state.kings, current_state.occupied_colour[true], current_state.occupied_colour[false],
				                         move.promotion);
				make_move(state_history, position_count, move, zobrist, capture_move);
				const bool prev_no_store = g_no_tt_store;
				if (Config::ENABLE_PROBCUT_NO_TT_STORE)
					g_no_tt_store = true;
				const int probcut_score = -negamax<!RootSide>(cur_depth + 1, depth_limit - Config::PROBCUT_DEPTH_REDUCTION, -probcut_beta, -probcut_beta + 1, t0,
				                                             state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
				g_no_tt_store = prev_no_store;
				unmake_move(state_history, position_count, zobrist);
				zobrist = cur_hash;
				if (time_up.load(std::memory_order_relaxed))
					return 0;
				if (probcut_score >= probcut_beta && probcut_score < 9000000)
					return probcut_score;
			}
		}

		// Singular probe (read-only): the node's TT move with its score (this node's frame), depth and bound.
		Move tt_move;
		int tt_score = 0, tt_depth = -1;
		TTFlag tt_flag = TTFlag::EXACT;
		bool have_tt = false;
		if (!Ply1 && Config::ENABLE_SINGULAR && !excluding)
		{
			TTEntry *node_tt = accessSearchEvalCache(zobrist, current_state.castling_rights, current_state.ep_square);
			if (node_tt != nullptr)
			{
				tt_move = node_tt->move;
				tt_score = s * tt_score_from_entry(node_tt->score, g);
				tt_depth = node_tt->depth;
				tt_flag = node_tt->flag();
				have_tt = true;
			}
			if (have_tt && tt_move.from_square != tt_move.to_square)
				++g_sing_eligible;
#ifdef SV2_SAVER_COUNT
			if (have_tt && tt_move.from_square != tt_move.to_square)
			{
				const int rem = depth_limit - cur_depth;
				if (rem < Config::SINGULAR_MIN_DEPTH)
					++g_sv2_saver.drop_rem;
				else if (tt_depth < rem - 3)
					++g_sv2_saver.drop_depth;
				else if (tt_flag != (RootSide ? TTFlag::LOWERBOUND : TTFlag::UPPERBOUND))
					++g_sv2_saver.drop_bound;
			}
#endif
		}
		// A fail-high in this node's frame: a root-frame lower bound for the maximizer, an upper bound for the minimizer.
		constexpr TTFlag tt_fail_high = RootSide ? TTFlag::LOWERBOUND : TTFlag::UPPERBOUND;

		// Teaches the correction tables from this node's result (its own frame, never a mate score), against the raw node-entry
		// eval, or a fresh one where the node computed none.
		auto learn_correction = [&](int value) {
#ifdef SV2_CORR_PROBE
			if (g_sv2_cp_depth > 0)
				return;
#endif
			int se;
			if (rfp_raw_eval != NO_STATIC_EVAL)
			{
				se = rfp_raw_eval;
				g_corrhist_eval_reused++;
			}
			else
			{
				se = eval_by_mode(Config::RFP_EVAL_MODE, state_history, zobrist, num_iterations);
				g_corrhist_eval_computed++;
			}
			const int root_value = s * value;
			const int ra = root_lo<RootSide>(alpha_orig, beta_orig), rb = root_hi<RootSide>(alpha_orig, beta_orig);
			if (Config::ENABLE_CORR_HIST)
				corrhist_update(current_state, side_bit, se, root_value);
			if (Config::CORR2)
				corr2_update(current_state, side_bit, se, root_value, depth_limit - cur_depth, ra, rb);
			if (Config::ENABLE_CORRHIST_LOG)
				corrhist_log(current_state, side_bit, se, root_value, depth_limit - cur_depth, ra, rb);
		};

		if (!Ply1 && Config::ENABLE_KILLER_CHILD_CLEAR && cur_depth + 1 < MAX_PLY)
		{
			killerMoves[cur_depth + 1][0] = Move{};
			killerMoves[cur_depth + 1][1] = Move{};
		}
		// Single-reply extension: in check with one legal reply (the list in check is complete and legal), that reply is
		// searched one ply deeper under the check extension's per-path cap.
		const int reply_extra = (!Ply1 && Config::SV2_SINGLE_REPLY_EXT && currently_in_check && moves_list.size() == 1 &&
		                         g_check_extensions < Config::CHECK_EXTENSION && depth_limit + 2 < MAX_PLY) ? 1 : 0;
#ifdef SV2_ORDER_PROBE
		// The ordering profile (sv2_probe.h): this node's moves searched, quiet and history-ordered quiet among them, pruned, and
		// the move that decided it (place, class, rank among the history-ordered quiets searched before it).
		int op_searched = 0, op_quiets = 0, op_hq = 0, op_pruned = 0, op_best_i = -1, op_best_class = 0, op_best_qrank = -1;
		const int op_band = sv2_op_band(depth_limit - cur_depth);
		auto op_class = [&](const Move &m) { return (have_tt && m == tt_move) ? 0 : 1 + cutoff_move_class(m, current_state, cur_depth, previous_move); };
#endif
		for (size_t i = 0;; ++i)
		{
			if (i == phase1)   // phase 1's captures did not cut: the quiet moves now (lazy generation)
			{
				lazy_phase2(state_history, cur_hash, cur_depth, previous_move, moves_list, phase1);
				phase1 = SIZE_MAX;
			}
			if (i >= moves_list.size())
				break;
			Move &move = moves_list[i];
			if (excluding && move == g_excluded_move[cur_depth])
				continue;
			if (Ply1 && dbg_bad_move("reply_node", (int)i, move, current_state))   // CHESS_DEBUG_INVARIANTS: a carried list that lost its root move
				continue;
			using_fp = false;
			const bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
			const bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

			// Singular extension: the TT move (a fail-high) is extended one ply when a half-depth exclusion search of the
			// other moves cannot reach its score less SINGULAR_MARGIN per ply. When they can, SINGULAR_REST may end the node
			// (multi-cut) or search the TT move shallower (a negative value here).
			int singular_extra = 0;
			if (Config::ENABLE_SINGULAR && !excluding && have_tt && !currently_in_check && move == tt_move && tt_move.from_square != tt_move.to_square &&
			    (depth_limit - cur_depth) >= Config::SINGULAR_MIN_DEPTH && tt_depth >= (depth_limit - cur_depth) - 3 && tt_score > -9000000 && tt_score < 9000000 &&
			    tt_flag == tt_fail_high && g_singular_extensions < Config::SINGULAR_MAX_EXT)
			{
				++g_sing_gatepass;
				const int rem = depth_limit - cur_depth;
				const int sb = tt_score - Config::SINGULAR_MARGIN * rem;
				// SINGULAR_ISO LIST: the exclusion search runs at this ply and refills this ply's move buffer, which this loop
				// iterates and `move` refers into. Swapping the buffer with a spare gives the inner search its own list and leaves
				// this one, and the reference, untouched. The improving-eval slot and the lazy-eval record it rewrites are put
				// back as well.
				const bool iso_list = (Config::SINGULAR_ISO & Config::SING_ISO_LIST) && cur_depth < MAX_PLY;
				int eval_keep = NO_STATIC_EVAL;
				LazyPly lazy_keep{};
				if (iso_list)
				{
					moves_list.swap(g_sing_spare[cur_depth]);
					eval_keep = g_evalStack[cur_depth];
					lazy_keep = g_lazy_ply[g & 2047];
				}
#ifdef SV2_SING_CHECK
				const std::vector<Move> sc_before = iso_list ? std::vector<Move>{} : moves_list;
				const Move *const sc_data = moves_list.data();
#endif
				g_excluded_move[cur_depth] = move;
				int v;
				{
#ifdef SV2_SAVER_COUNT
					Sv2NodeSpan span(true, g_sv2_saver.sing_nodes, g_sv2_saver.sing_open, num_iterations);
					g_sv2_saver.rfp_ply = -1;
#endif
					v = negamax<RootSide>(cur_depth, cur_depth + rem / 2, sb - 1, sb, t0, state_history, position_count, zobrist, previous_move, num_iterations,
					                      last_move_was_capture, false, is_in_null_search);
				}
				g_excluded_move[cur_depth] = Move();
				if (iso_list)
				{
					moves_list.swap(g_sing_spare[cur_depth]);
					g_evalStack[cur_depth] = eval_keep;
					g_lazy_ply[g & 2047] = lazy_keep;
				}
#ifdef SV2_SING_CHECK
				if (!iso_list)
					sv2_sing_check(sc_before, sc_data, moves_list, i);
#endif
				if (v < sb)
				{
					++g_sing_fire;
					singular_extra = 1;
				}
				else
				{
					// Neither use applies to a mate bound: half the depth proves nothing about a mate.
					const bool plain_beta = beta > -9000000 && beta < 9000000;
					const bool others_cut = plain_beta && v >= beta && v < 9000000 && cur_depth >= Config::SINGULAR_MULTICUT_MIN_PLY;
					const bool tt_over_beta = plain_beta && tt_score >= beta;
#ifdef SV2_SAVER_COUNT
					++(others_cut ? g_sv2_saver.multicut : tt_over_beta ? g_sv2_saver.negative : g_sv2_saver.neither);
					g_sv2_saver.multicut_static += others_cut && g_sv2_saver.rfp_ply == cur_depth;
#endif
					if ((Config::SINGULAR_REST & Config::SING_REST_MULTICUT) && others_cut)
					{
						// A search cut short by the stop returns 0, which is no verdict; it must not become this node's result.
						if (time_up.load(std::memory_order_relaxed))
							return 0;
						// Read by the parent as "not searched to its depth": it does not store the value (static_cut_writes).
						g_static_cut = true;
						return v;
					}
					if ((Config::SINGULAR_REST & Config::SING_REST_NEGATIVE) && tt_over_beta)
						singular_extra = -std::min(Config::SINGULAR_NEG_EXT, rem - 1);
				}
			}

			// Late-move pruning before the move is made: what the loop below does after a pruned return, without the move.
			if (!Ply1 && Config::SV2_PRUNE_EARLY && singular_extra == 0 && !mate_threat)
			{
				uint64_t child_zobrist = zobrist;
				updateZobristHashForMove(child_zobrist, move.from_square, move.to_square, capture_move, current_state.pawns, current_state.knights, current_state.bishops,
				                         current_state.rooks, current_state.queens, current_state.kings, current_state.occupied_colour[true], current_state.occupied_colour[false],
				                         move.promotion);
				if (lmp_before_make<RootSide>(alpha, beta, (int)i, cur_depth, depth_limit, capture_move, currently_in_check, move, previous_move, position_count,
				                              child_zobrist, current_state, g, best_score))
				{
#ifdef SV2_PRUNE_VERIFY
					// The normal path must agree: the made move comes back as the pruned sentinel.
					{
						make_move(state_history, position_count, move, child_zobrist, capture_move);
						bool fp = false;
						g_best_mated = best_score <= -9000000;
						g_mate_threat = mate_threat;
						g_sv2_node_best = best_score;
						const int vs = score_move<RootSide>(alpha, beta, alpha_orig, beta_orig, (int)i, cur_depth, depth_limit, capture_move, currently_in_check, move,
						                                    previous_move, position_count, child_zobrist, t0, state_history, current_state, fp, num_iterations, is_in_null_search);
						unmake_move(state_history, position_count, child_zobrist);
						++g_sv2_prune_checked;
						g_sv2_prune_mismatch += (vs != -MATE || fp);
					}
#endif
					g_best_mated = best_score <= -9000000;
					g_mate_threat = mate_threat;
					if (Config::ENABLE_CONT_HIST_2PLY && cur_depth < MAX_PLY)
						g_searchStack[cur_depth] = move;
					if (Config::ENABLE_HISTORY_MALUS && !Config::SV2_MALUS_SEARCHED_ONLY)
						searched_quiets.push_back(move);
					all_moves_pruned = false;
#ifdef SV2_ORDER_PROBE
					++op_pruned;
#endif
					if (time_up.load(std::memory_order_relaxed))
						return 0;
					continue;
				}
			}

			// Futility on this node's own eval before the move is made: what the loop below does after a futility return, with the
			// prune's bound as the move's value. Not on a lazy node-entry eval (a bound, not a value).
			if (!Ply1 && Config::FUTILITY_PARENT > 0 && singular_extra == 0 && !mate_threat && rfp_eval != NO_STATIC_EVAL && !rfp_lazy)
			{
				uint64_t child_zobrist = zobrist;
				updateZobristHashForMove(child_zobrist, move.from_square, move.to_square, capture_move, current_state.pawns, current_state.knights, current_state.bishops,
				                         current_state.rooks, current_state.queens, current_state.kings, current_state.occupied_colour[true], current_state.occupied_colour[false],
				                         move.promotion);
				int fut_bound = 0;
				if (futility_before_make<RootSide>(alpha, beta, (int)i, cur_depth, depth_limit, capture_move, currently_in_check, move, previous_move, position_count,
				                                   child_zobrist, current_state, g, best_score, rfp_eval, fut_bound))
				{
#ifdef SV2_PRUNE_VERIFY
					// The normal path must reach its futility test with this move (its child-eval test may keep the move: the extra
					// prunes the parent test makes by design).
					{
						make_move(state_history, position_count, move, child_zobrist, capture_move);
						bool fp = false;
						g_best_mated = best_score <= -9000000;
						g_mate_threat = mate_threat;
						g_sv2_node_best = best_score;
						bool &reached = g_sv2_fut_reached[cur_depth & (SV2_FUT_SLOTS - 1)];
						reached = false;
						score_move<RootSide>(alpha, beta, alpha_orig, beta_orig, (int)i, cur_depth, depth_limit, capture_move, currently_in_check, move,
						                     previous_move, position_count, child_zobrist, t0, state_history, current_state, fp, num_iterations, is_in_null_search);
						unmake_move(state_history, position_count, child_zobrist);
						++g_sv2_fpar_checked;
						g_sv2_fpar_unreached += !reached;
						g_sv2_fpar_kept += reached && !fp;
					}
#endif
					if (Config::ENABLE_CONT_HIST_2PLY && cur_depth < MAX_PLY)
						g_searchStack[cur_depth] = move;
					if (Config::ENABLE_HISTORY_MALUS && !Config::SV2_MALUS_SEARCHED_ONLY)
						searched_quiets.push_back(move);
					best_early_eval = std::max(best_early_eval, fut_bound);
					if (Config::SV2_FUT_BOUND)
						best_fut_bound = std::max(best_fut_bound, fut_bound);
#ifdef SV2_ORDER_PROBE
					++op_pruned;
#endif
					continue;
				}
			}

			updateZobristHashForMove(zobrist, move.from_square, move.to_square, capture_move, current_state.pawns, current_state.knights, current_state.bishops,
			                         current_state.rooks, current_state.queens, current_state.kings, current_state.occupied_colour[true], current_state.occupied_colour[false],
			                         move.promotion);
			make_move(state_history, position_count, move, zobrist, capture_move);
			int score;
#ifdef SV2_RFP_VERIFY
			g_sv2_lmp_band[cur_depth & (SV2_RV_SLOTS - 1)] = false;   // score_move sets it when it reaches late-move pruning's band
			g_sv2_lmr_cut[cur_depth & (SV2_RV_SLOTS - 1)] = 0;        // ... and this when it reduces the move
#endif
			{
				SingularExtensionGuard seg(singular_extra > 0);   // bounds a chain of singular extensions by SINGULAR_MAX_EXT
				CheckExtensionGuard reg(reply_extra > 0);         // a single reply counts against CHECK_EXTENSION's path cap
				g_best_mated = best_score <= -9000000;
				g_mate_threat = mate_threat;
				g_sv2_node_best = best_score;
				score = score_move<RootSide>(alpha, beta, alpha_orig, beta_orig, (int)i, cur_depth, depth_limit + singular_extra + reply_extra, capture_move,
				                             currently_in_check, move,
				                             previous_move, position_count, zobrist, t0, state_history, current_state, using_fp, num_iterations, is_in_null_search);
			}
#ifdef SV2_SAVER_COUNT
			sv2_lc_result(cur_depth, score > alpha);
#endif
			// SV2_MALUS_SEARCHED_ONLY: a move pruned (the -MATE sentinel) or futility-cut was never searched.
			if (Config::ENABLE_HISTORY_MALUS && (Ply1 || !(Config::SV2_MALUS_SEARCHED_ONLY && (using_fp || score == -MATE))))
				(capture_move ? searched_captures : searched_quiets).push_back(move);
			if (using_fp)
			{
#ifdef SV2_ORDER_PROBE
				++op_pruned;
#endif
				best_early_eval = std::max(best_early_eval, score);
				if (Config::SV2_FUT_BOUND)
					best_fut_bound = std::max(best_fut_bound, g_sv2_fut_bound);
				unmake_move(state_history, position_count, zobrist);
				zobrist = cur_hash;
				continue;
			}
			all_moves_pruned = false;

			// OTV: a child about to become the best that overshoots the node's own static eval by OTV_MARGIN is searched again
			// with reductions off for its first OTV_PLIES plies.
			if (!Ply1 && Config::ENABLE_OTV && !g_in_verify && g_verify_count < Config::OTV_PATH_CAP && rfp_eval != NO_STATIC_EVAL && score > best_score &&
			    (!Config::OTV_PV_ONLY || (beta - alpha) > 1) && (depth_limit - cur_depth) >= Config::OTV_MIN_REMAINING && (score - s * rfp_eval) > Config::OTV_MARGIN)
			{
				VerifyGuard vg(cur_depth, Config::OTV_PLIES);
				g_best_mated = best_score <= -9000000;
				g_mate_threat = mate_threat;
				g_sv2_node_best = best_score;
				score = score_move<RootSide>(alpha, beta, alpha_orig, beta_orig, (int)i, cur_depth, depth_limit, capture_move, currently_in_check, move,
				                             previous_move, position_count, zobrist, t0, state_history, current_state, using_fp, num_iterations, is_in_null_search);
			}
			unmake_move(state_history, position_count, zobrist);
			if (time_up.load(std::memory_order_relaxed))
				return 0;
			zobrist = cur_hash;
			if constexpr (Ply1)
				g_ply1.searched.push_back(-score);   // root frame, the order of the next search of this reply list
#ifdef SV2_ORDER_PROBE
			int op_cls = 0;
			if (score == -MATE)   // score_move's pruned sentinel: never searched
				++op_pruned;
			else
			{
				op_cls = op_class(move);
				++op_searched;
				op_quiets += !capture_move;
				op_hq += op_cls == SV2_OP_HQUIET;
			}
#endif
#ifdef SV2_RFP_VERIFY
			if (g_sv2_lmp_band[cur_depth & (SV2_RV_SLOTS - 1)] && (beta - alpha) == 1 && g_sv2_rv_depth == 0)
			{
				const int lb_cls = rv_class();
				const int lb_rd = std::min(depth_limit - cur_depth, 6) - 1;
				++g_sv2_lb.searched[lb_cls][lb_rd];
				g_sv2_lb.raised[lb_cls][lb_rd] += score > alpha;
			}
			if (const int lr_cut = g_sv2_lmr_cut[cur_depth & (SV2_RV_SLOTS - 1)]; lr_cut > 0 && (beta - alpha) == 1 && g_sv2_rv_depth == 0)
			{
				const int lr_cls = rv_class();
				const int lr_rd = std::min(depth_limit - cur_depth, 6) - 1;
				const int lr_r = std::min(lr_cut, 3) - 1;
				++g_sv2_lr.searched[lr_cls][lr_rd][lr_r];
				g_sv2_lr.raised[lr_cls][lr_rd][lr_r] += score > alpha;
			}
#endif

			if (score > best_score)
			{
				best_score = score;
				best_move = move;
#ifdef SV2_ORDER_PROBE
				op_best_i = (int)i;
				op_best_class = op_cls;
				op_best_qrank = op_hq - 1;   // meaningful for a history-ordered quiet only (counted above)
#endif
				// The PV is updated on a move above alpha in this node's frame (in-window or a cutoff, SF's rule). Today's minimizer
				// instead writes below beta (every non-cutoff improving move, its fail-lows included); PV_FIX bit PV_FIX_SIDES (S2-18)
				// gives both sides the maximizer's rule.
				if (!is_in_null_search)
				{
					if (!RootSide)
						PVCNT_MIN(score < beta && score <= alpha, score >= beta);
					if ((RootSide || (Config::PV_FIX & Config::PV_FIX_SIDES)) ? score > alpha : score < beta)
						updatePV(move, cur_depth);
				}
			}
			alpha = std::max(alpha, best_score);
			if (beta <= alpha)
			{
#ifdef SV2_ORDER_PROBE
				if (!excluding)
					sv2_op_node(0, op_band, op_searched, op_quiets, op_pruned, op_best_i, op_best_class, op_best_qrank);
#endif
#ifdef SV2_MOVE_PROBE
				{
					const int b = i == 0 ? 0 : i == 1 ? 1 : i == 2 ? 2 : i <= 4 ? 3 : i <= 9 ? 4 : 5;
					(probe_hit ? g_sv2_probe.cut_hit : g_sv2_probe.cut_miss)[b]++;
					if (!probe_hit && (int)i < probe_noisy_lead)
					{
						++g_sv2_probe.miss_cut_in_noisy;
						g_sv2_probe.miss_quiets_unneeded += probe_quiets;
					}
					if (!probe_hit && probe_rem_idx >= 0)
					{
						++g_sv2_probe.rem_miss_cut_any;
						if (move == probe_rem_move)
						{
							++g_sv2_probe.rem_miss_cut;
							g_sv2_probe.rem_miss_cut_at0 += (i == 0);
						}
					}
					probe_slot = Sv2ProbeSlot{probe_key, move.from_square, move.to_square, move.promotion};
				}
#endif
				++g_fh_total;
				if (i == 0)
					++g_fh_first;
				g_cutoff_histogram[i < 3 ? (int)i : (i < 8 ? 3 : 4)]++;
				if constexpr (Ply1)
					g_ply1.out->second_scores = g_ply1.searched;
				// The cutoff move onto the node's own TT entry (singular's and TT-move ordering's move), not while excluding.
				if (!Ply1 && (Config::ENABLE_SINGULAR || Config::ENABLE_TT_MOVE) && !excluding)
				{
					TTEntry *node_entry = accessSearchEvalCache(zobrist, current_state.castling_rights, current_state.ep_square);
					if (node_entry != nullptr)
						node_entry->move = move;
				}
				// An isolated exclusion search (SINGULAR_ISO GATES) leaves the position's cached order as the real node set it.
				if (!Ply1 && i != 0 && !iso_gates)
				{
					updateMoveCacheForBetaCutoff(zobrist, current_state.castling_rights, current_state.ep_square, move, moves_list, state_history);
					if (phase1 != SIZE_MAX)   // a cut on phase 1's captures: the cached list is still capture-only
						markMoveGenCacheQuietsPending(zobrist, current_state.castling_rights, current_state.ep_square);
				}
				// SINGULAR_ISO LEARN: a search without the node's best move teaches no ordering.
				if (!iso_learn)
				{
					if (!capture_move)
					{
						quiet_cutoff_history(current_state, move, previous_move, cur_depth, depth_limit, searched_quiets);
						if (!Ply1 && Config::CAPHIST_QUIET_MALUS && Config::ENABLE_CAPTURE_HIST && Config::ENABLE_HISTORY_MALUS)
							capture_malus_on_quiet_cut(current_state, cur_depth, depth_limit, searched_captures);
					}
					else if (Config::ENABLE_CAPTURE_HIST)
						capture_cutoff_history(current_state, move, cur_depth, depth_limit, searched_captures);
				}
				if (!Ply1 && Config::CORR2 && (Config::CORR2_LEARN & Config::CORR2_LEARN_CUT) && !capture_move && !currently_in_check && !excluding &&
				    std::abs(best_score) < 9000000)
					learn_correction(best_score);
				if constexpr (!Ply1)
					store_node_tt(zobrist, current_state, state_history, s * best_score, cur_depth, depth_limit, root_lo<RootSide>(alpha_orig, beta_orig),
					              root_hi<RootSide>(alpha_orig, beta_orig), best_move);
				return best_score;
			}
		}

		if constexpr (Ply1)
			g_ply1.out->second_scores = g_ply1.searched;

		// No move improved on the start value: checkmate, stalemate, or every move futility-pruned.
		if (best_score == no_move_score)
		{
			if (is_checkmate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn],
			                 current_state.occupied_colour[current_state.turn], current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks,
			                 current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
				return best_score;
			else if (is_stalemate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn],
			                      current_state.occupied_colour[current_state.turn], current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks,
			                      current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
				return 0;
			else if (Ply1 || all_moves_pruned)
				return best_early_eval;
		}

#ifdef SV2_ORDER_PROBE
		if (!excluding)
			sv2_op_node(best_score > alpha_orig ? 1 : 2, op_band, op_searched, op_quiets, op_pruned, op_best_i, op_best_class, op_best_qrank);
#endif
#ifdef SV2_MOVE_PROBE
		(probe_hit ? g_sv2_probe.nocut_hit : g_sv2_probe.nocut_miss)++;
		if (best_score > alpha_orig && best_move.from_square != best_move.to_square)
			probe_slot = Sv2ProbeSlot{probe_key, best_move.from_square, best_move.to_square, best_move.promotion};
#endif
		const bool best_en_passant = is_en_passant(best_move.from_square, best_move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
		const bool best_capture = is_capture(best_move.from_square, best_move.to_square, current_state.occupied_colour[!current_state.turn], best_en_passant);
		if (Ply1 && !best_capture)
		{
			// The root side's end-of-node credit (HIST_H1 bit 1): a best move that improved the bound, through the saturating
			// update, or today's raw add.
			int &exit_hist = historyHeuristics[current_state.turn][best_move.from_square][best_move.to_square];
			if (!(Config::HIST_H1 & 1))
				exit_hist += (depth_limit - cur_depth);
			else if (best_score > alpha_orig)
				hist_update(exit_hist, hist_bonus(depth_limit - cur_depth));
		}
		if (!Ply1 && !best_capture && !iso_learn)
		{
			// SV2_HIST_ALLNODE_GATE bit 1: only a node whose best move beat alpha earns the bonus. Bit 2: the bonus goes through
			// the gravity bound (hist_update) like every cutoff write, instead of a raw add that can pass MAX_HISTORY.
			if (!(Config::SV2_HIST_ALLNODE_GATE & 1) || best_score > alpha_orig)
			{
				int &exit_hist = historyHeuristics[current_state.turn][best_move.from_square][best_move.to_square];
				if (Config::SV2_HIST_ALLNODE_GATE & 2)
					hist_update(exit_hist, depth_limit - cur_depth);
				else
					exit_hist += (depth_limit - cur_depth);
			}
		}
		// A fail-low's highest-scoring move proved nothing, so under CORR2_LEARN_LOW a capture there does not block the lesson.
		// An isolated exclusion search (SINGULAR_ISO LEARN) teaches nothing: its value lacks the node's best move.
		if ((Config::ENABLE_CORR_HIST || Config::ENABLE_CORRHIST_LOG || Config::CORR2) && !iso_learn && std::abs(best_score) < 9000000 && !currently_in_check &&
		    (!best_capture || (!Ply1 && (Config::CORR2_LEARN & Config::CORR2_LEARN_LOW) && best_score <= alpha_orig)))
		{
			const bool with_pruned = (Config::CORR2_LEARN & Config::CORR2_LEARN_BOUND) && Config::SV2_FUT_BOUND;
			learn_correction(with_pruned ? std::max(best_score, best_fut_bound) : best_score);
		}
		// S2-3 (count only): a futility-pruned move whose own value exceeds the bound this node returns
		if (Config::ENABLE_LMR_COUNTERS && best_early_eval != no_move_score)
		{
			++g_fut_exit;
			if (best_early_eval > best_score && std::abs(best_score) < 9000000)
			{
				++g_fut_gap;
				g_fut_gap_sum += best_early_eval - best_score;
			}
		}
		// SV2_FUT_BOUND (S2-3): the fail-low bound includes what the pruned moves can be worth. Each pruned bound is below the
		// alpha it was pruned against, and a node that pruned and still failed low never raised alpha, so the result stays a
		// fail low. History and correction history above have already read the searched best.
		if (Config::SV2_FUT_BOUND && best_fut_bound > best_score && std::abs(best_score) < 9000000)
			best_score = best_fut_bound;
		store_node_tt(zobrist, current_state, state_history, s * best_score, cur_depth, depth_limit, root_lo<RootSide>(alpha_orig, beta_orig),
		              root_hi<RootSide>(alpha_orig, beta_orig), best_move);
		return best_score;
	}

	int reply_node(int depth_limit, int alpha, int beta, const TimePoint &t0, std::vector<int> &reply_scores, std::vector<Move> &reply_moves, RootScore &out,
	               std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, Move root_move,
	               int &num_iterations, bool last_move_was_capture, bool last_move_was_null_move, bool is_in_null_search)
	{
		g_ply1.scores = &reply_scores;
		g_ply1.moves = &reply_moves;
		g_ply1.out = &out;
		g_ply1.searched.clear();
		return negamax<false, true>(1, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, root_move, num_iterations, last_move_was_capture,
		                            last_move_was_null_move, is_in_null_search);
	}

	/*
	 * Score one move of an interior node (today's get_score_for_maximizer / get_score_for_minimizer): the move is already made.
	 * Repetition and fifty-move draws, the check and passed-pawn extensions, the TT, then either a full-window search (the
	 * first move, or remaining depth 1 per A3) or the late-move path: LMR eligibility and its guards, LMP, history / SEE
	 * pruning, futility, the reduction, the scout, and the re-search rules (A1 / VERIFY). Scores and windows in this node's
	 * frame; a pruned move returns -MATE (never the new best, never a false cutoff).
	 */
	template <bool RootSide>
	int score_move(int alpha, int beta, int alpha_orig, int beta_orig, int i, int cur_depth, int depth_limit, bool capture_move, bool currently_in_check,
	               Move move, Move previous_move, std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, const TimePoint &t0,
	               std::vector<BoardState> &state_history, BoardState current_state, bool &using_fp, int &num_iterations, bool is_in_null_search)
	{
		constexpr int s = RootSide ? 1 : -1;
#ifdef SV2_MOVE_PROBE
		++g_sv2_probe.scored;
#endif
		pvChildReset(cur_depth);   // before any return below: the child's PV row (PV_FIX bit PV_FIX_RESET, S2-7)
		if (Config::ENABLE_CONT_HIST_2PLY && cur_depth < MAX_PLY)
			g_searchStack[cur_depth] = move;   // this node's move, for the 2-ply continuation key
		bool using_tt = false;
		int score = 0;
		const bool best_mated = Config::FIX_MATE_GATE && g_best_mated;   // read before anything below can recurse
		const bool mate_threat = g_mate_threat;                          // likewise (set only when SV2_NULL_THREAT is on)
		const int node_best = g_sv2_node_best;                            // likewise
		BoardState updated_state = state_history.back();
		if (is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, updated_state) || fifty_move_draw(updated_state))
		{
			FIXCNT_FIFTY(updated_state);
			return 0;
		}

		// Check extension (capped per path by CHECK_EXTENSION, dropped for a check CHECK_EXT_FORM's rule rejects), else the
		// passed-pawn push extension (same per-path counter).
		bool extend = false;
		if (Config::CHECK_EXTENSION > 0 && g_check_extensions < Config::CHECK_EXTENSION && depth_limit + 2 < MAX_PLY)
		{
			extend = is_check(updated_state.turn, updated_state.occupied, updated_state.queens | updated_state.rooks, updated_state.queens | updated_state.bishops,
			                  updated_state.kings, updated_state.knights, updated_state.pawns, updated_state.occupied_colour[!updated_state.turn]);
			if (Config::ENABLE_LMR_COUNTERS)
				g_cx_checks += extend;   // S2-1 (count only)
			if (extend && Config::SEE_EXTEND_MARGIN < Config::SEE_EXTEND_DISABLED && !check_extension_applies(move, current_state, updated_state))
			{
				extend = false;
				if (Config::ENABLE_LMR_COUNTERS)   // S2-1 (count only)
				{
					++g_cx_drop;
					g_cx_drop_noatt += !attackersMask(updated_state.turn, move.to_square, updated_state.occupied, updated_state.queens | updated_state.rooks,
					                                  updated_state.queens | updated_state.bishops, updated_state.kings, updated_state.knights, updated_state.pawns,
					                                  updated_state.occupied_colour[updated_state.turn]);
				}
			}
		}
		if (!extend && Config::PE_PASSER_EXT > 0 && g_check_extensions < Config::PE_PASSER_EXT && depth_limit + 2 < MAX_PLY &&
		    pe_passer_push(move, current_state, updated_state, cur_depth))
		{
			extend = true;
			++g_pe_passer_ext;
		}
		CheckExtensionGuard ceg(extend);
		if (extend)
			depth_limit++;
		const int plies = static_cast<int>(state_history.size());

		TTEntry *entry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
		tt_visits++;
		if (entry != nullptr)
		{
			tt_probes++;
			if (entry->depth >= (depth_limit - cur_depth))
				tt_use<RootSide>(*entry, score, using_tt, alpha, beta, num_iterations, updated_state.halfmove_clock, plies);
		}
		if (using_tt)
		{
			tt_hits++;
			return score;
		}

		// A3: the minimizer also searches every move full-window at remaining depth 1 (FIX_MIN_RD1 = 1 drops that; = 2 adds it
		// to the maximizer too).
		const bool full_window_rd1 = RootSide ? (Config::FIX_MIN_RD1 == 2) : (Config::FIX_MIN_RD1 != 1);
		if (i == 0 || (full_window_rd1 && (depth_limit - cur_depth) == 1))
		{
			g_static_cut = false;
			score = child_search<RootSide>(cur_depth, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, is_in_null_search);
			const bool static_cut = g_static_cut;
			g_static_cut = false;
			if (cur_depth < depth_limit - 1 && static_cut_writes(static_cut))
				tt_store<RootSide>(zobrist, state_history.size(), score, static_cut_depth(static_cut, depth_limit - cur_depth),
				                   root_flag<RootSide>(score, alpha_orig, beta_orig), alpha_orig, beta_orig, updated_state);
			return score;
		}

		const bool move_is_check = is_check(updated_state.turn, updated_state.occupied, updated_state.queens | updated_state.rooks, updated_state.queens | updated_state.bishops,
		                                    updated_state.kings, updated_state.knights, updated_state.pawns, updated_state.occupied_colour[!updated_state.turn]);
		// UNDERPROMO_QUIET bit UNDERPROMO_REDUCE (S3-20): a quiet under-promotion may be reduced as a quiet move.
		const bool quiet_kind = move.promotion == 1 || ((Config::UNDERPROMO_QUIET & Config::UNDERPROMO_REDUCE) && move.promotion < QUEEN);
		// CHECK_LOSING_LMR: a quiet check that loses the checking piece is reduced like another late quiet move.
		int check_loss = 0;
#ifdef SV2_SAVER_COUNT
		const bool size_check = true;
#else
		const bool size_check = Config::CHECK_LOSING_LMR > 0;
#endif
		if (size_check && move_is_check && !extend && !capture_move && !currently_in_check && quiet_kind)
			check_loss = quiet_check_loss(move, updated_state);
		const bool losing_check = Config::CHECK_LOSING_LMR > 0 && check_loss > Config::SEE_EXTEND_MARGIN;
#ifdef SV2_SAVER_COUNT
		const bool count_losing = check_loss > Config::SEE_EXTEND_MARGIN;
		g_sv2_saver.checks += move_is_check && !capture_move && !currently_in_check && quiet_kind;
		g_sv2_saver.losing += count_losing;
		Sv2NodeSpan losing_span(count_losing, g_sv2_saver.losing_nodes, g_sv2_saver.losing_open, num_iterations);
#endif
		const bool lmr_eligible = Config::ENABLE_LMR && (i != 0 && !capture_move && (!move_is_check || losing_check) && !currently_in_check && quiet_kind);
		const bool guard_pv = Config::PROTECT_PV && (beta - alpha > 1) && i <= Config::PROTECT_MAX_IDX;
		const bool guard_killer = Config::PROTECT_KILLERS && i <= Config::PROTECT_MAX_IDX &&
		                          (killerMoves[cur_depth][0] == move || killerMoves[cur_depth][1] == move || counterMoves[previous_move.from_square][previous_move.to_square] == move);
		const bool guard_capchain = Config::ENABLE_LMR_CAPCHAIN && Config::CAPCHAIN_REDUCE_LESS == 0 && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH;
		// TT-depth exemption: the child is already resolved to at least the depth about to be spent.
		bool guard_ttdepth = false;
		if (Config::PROTECT_TT_DEPTH && lmr_eligible)
		{
			const TTEntry *tte_g = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
			if (tte_g != nullptr && tte_g->depth >= (depth_limit - cur_depth) + Config::TT_GUARD_DEPTH_MARGIN)
			{
				guard_ttdepth = true;
				g_tt_depth_guard_fires++;
			}
		}
		const bool base_lmr = lmr_eligible && !guard_pv && !guard_killer && !guard_capchain && !guard_ttdepth;
		// Passed-pawn exemption: an advanced push of a true passer (no enemy pawn in its forward span) is not reduced or pruned.
		bool passer_exempt = false;
		if (Config::ENABLE_PASSER_PRUNE_EXEMPT && base_lmr && (updated_state.pawns & (1ULL << move.to_square)))
		{
			const int from_rank = move.from_square >> 3;
			const int to_rank = move.to_square >> 3;
			const int adv = (to_rank > from_rank) ? to_rank : (7 - to_rank);
			if (adv >= Config::PASSER_EXEMPT_ADV)
			{
				const bool mover_white = (to_rank > from_rank);
				const uint64_t enemy_pawns = updated_state.pawns & updated_state.occupied_colour[!mover_white];
				const uint64_t span = mover_white ? passed_span_white[move.to_square] : passed_span_black[move.to_square];
				if ((enemy_pawns & span) == 0)
				{
					passer_exempt = true;
					g_passer_exempt_fires++;
				}
			}
		}
		bool do_lmr = base_lmr && !passer_exempt;
		do_lmr = do_lmr && !(g_verify_no_reduce_until >= 0 && cur_depth <= g_verify_no_reduce_until);
		do_lmr = do_lmr && !mate_threat;   // SV2_NULL_THREAT: under a mate threat no move is reduced
		if (Config::ENABLE_LMR_COUNTERS && do_lmr)
			g_lmr_applied++;

		// With only pawns left (PE_PRUNE_GATE), once the best line is mated (FIX_MATE_GATE), or under the null search's mate
		// threat (SV2_NULL_THREAT), no shallow pruning; LMR stays except under the threat (above).
		const bool pe_gate = Config::PE_PRUNE_GATE && pe_pawns_only(current_state);
		if (pe_gate)
			++g_pe_prune_gated;
		const int rd = depth_limit - cur_depth;

		// CHECK_LOSING_LMR 2: a losing check is pruned where a losing capture is (below), and by nothing else.
		if (Config::CHECK_LOSING_LMR >= 2 && losing_check && do_lmr && !pe_gate && !best_mated && !mate_threat && rd >= 1 &&
		    rd <= Config::SEE_PRUNE_MAX_DEPTH && check_loss > Config::SEE_PRUNE_CAPTURE_MARGIN)
			return -MATE;
		const bool prune_gate = pe_gate || best_mated || mate_threat || losing_check;

		// Late-move pruning (forcing moves are never do_lmr, so never pruned; a losing check only as above).
		if (Config::ENABLE_LMP && do_lmr && !prune_gate && !(Config::ENABLE_LMR_CAPCHAIN && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH))
		{
			const bool lmp_reached = rd >= 1 && rd <= Config::LMP_MAX_DEPTH && (int)i >= lmp_threshold(rd, cur_depth);
			const bool lmp_exempt = Config::ENABLE_LMP_HIST_EXEMPT && prune_history(move, previous_move, current_state, cur_depth) >= Config::LMP_HIST_EXEMPT;
#ifdef SV2_RFP_VERIFY
			g_sv2_lmp_band[cur_depth & (SV2_RV_SLOTS - 1)] = !lmp_reached && !lmp_exempt && rd >= 1 && rd <= Config::LMP_MAX_DEPTH &&
			                                                   2 * (int)i >= Config::LMP_BASE + Config::LMP_SCALE * rd * rd;
#endif
			if (lmp_reached && !lmp_exempt)
			{
#ifdef SV2_MOVE_PROBE
				++g_sv2_probe.pruned_lmp[probe_rd(rd)];
#endif
				return -MATE;
			}
		}
		// History pruning of a late quiet with very negative history (butterfly, or summed under HIST_PRUNE_FORM 1).
		if (Config::ENABLE_HIST_PRUNE && do_lmr && !prune_gate && rd >= 1 && rd <= Config::HIST_PRUNE_MAX_DEPTH &&
		    prune_history(move, previous_move, current_state, cur_depth) < -(long)Config::HIST_PRUNE_COEF * rd)
		{
#ifdef SV2_MOVE_PROBE
			++g_sv2_probe.pruned_hist[probe_rd(rd)];
#endif
			return -MATE;
		}
		// SEE pruning of a quiet whose moved piece the recapture wins.
		if (Config::ENABLE_SEE_PRUNE && do_lmr && !prune_gate && rd >= 1 && rd <= Config::SEE_PRUNE_MAX_DEPTH &&
		    see(move.to_square, updated_state.turn, updated_state) > Config::SEE_PRUNE_MARGIN)
		{
#ifdef SV2_MOVE_PROBE
			++g_sv2_probe.pruned_see[probe_rd(rd)];
#endif
			return -MATE;
		}
		// SEE pruning of a losing capture; an extended checking capture is exempt. SEE_PRUNE_CAPTURE_SLOPE: the loss allowed
		// grows with the remaining depth, and no depth limit applies.
		if (Config::SEE_PRUNE_CAPTURES && capture_move && !currently_in_check && !extend && !prune_gate && rd >= 1 &&
		    (Config::SEE_PRUNE_CAPTURE_SLOPE > 0
		         ? capture_beyond_slope(move, current_state, rd, move_is_check, (beta - alpha) > 1)
		         : rd <= Config::SEE_PRUNE_MAX_DEPTH &&
		               ((Config::SEE_PER_MOVE & 4) ? see_move(move.from_square, move.to_square, current_state.turn, current_state)
		                                           : see(move.to_square, current_state.turn, current_state)) < -Config::SEE_PRUNE_CAPTURE_MARGIN))
		{
#ifdef SV2_MOVE_PROBE
			++g_sv2_probe.pruned_seec[probe_rd(rd)];
#endif
#ifdef SV2_SAVER_COUNT
			g_sv2_lc.skip(rd, capture_loss(move, current_state), move_is_check);
#endif
			return -MATE;
		}
#ifdef SV2_SAVER_COUNT
		const int lc_loss = (capture_move && !currently_in_check && !extend) ? capture_loss(move, current_state) : 0;
		Sv2LcSpan lc_span(cur_depth, rd, lc_loss, lc_loss > 0 ? capture_hist_ref(current_state.turn, move.from_square, move.to_square, current_state) : 0,
		                  move_is_check, (beta - alpha) > 1, !prune_gate, num_iterations);
#endif

		// The scout window. A2: the minimizer scouts at the root-frame (alpha, alpha + 1), which in its own frame is (beta - 1,
		// beta), unless FIX_MIN_SCOUT.
		const int sa = (RootSide || Config::FIX_MIN_SCOUT) ? alpha : beta - 1;
		const int sb = sa + 1;
		bool was_reduced = false;
		int first_depth = depth_limit;   // depth of this move's first search (the reduced scout's when reduced)
#ifdef SV2_SHADOW_LOG
		int sh_scout_depth = depth_limit;   // the reduced scout's depth, its history fraction, and whether the TT answered it
		int sh_hf = 0;
		bool sh_scout_tt = false;
#endif
		if (do_lmr)
		{
			const bool is_in_relavent_pin = relevant_pin(state_history);
			if ((RootSide || cur_depth > 1) && rd <= 4 && rd > 1 && depth_limit >= 5 && !is_in_relavent_pin && !losing_check)
			{
				// Futility of the child, on its static eval. Lazy eval (LAZY_V2 bit 4) may answer the eval early.
				const int fut_margin = FUTILITY_MARGINS_EFF[depth_limit - cur_depth - 1];
#ifdef SV2_PRUNE_VERIFY
				g_sv2_fut_reached[cur_depth & (SV2_FUT_SLOTS - 1)] = Config::ENABLE_FUTILITY && !prune_gate;   // the test below is made
#endif
				const bool lazy_fut = (Config::LAZY_V2 & 4) && Config::ENABLE_FUTILITY && !prune_gate && !((Config::LAZY_V2_GUARDS & 2) && beta - alpha > 1);
				if (lazy_fut)
					lazy_request(!RootSide, s * (alpha - fut_margin - 1), LAZY_SITE_FUT);
				const int early_score = s * eval_by_mode(Config::FUTILITY_EVAL_MODE, state_history, zobrist, num_iterations);
				if (lazy_fut)
					lazy_request_end();
				if (Config::ENABLE_PRUNE_LOG)
					g_futility_evals++;
#ifdef SV2_NODE_EVAL_PROBE
				{
					// would a test on this node's own eval, before the move is made, have pruned the same moves?
					Sv2NodeEvalProbe &p = g_sv2_nep;
					const bool child_prunes = Config::ENABLE_FUTILITY && !prune_gate && early_score + fut_margin < alpha;
					++p.fut_tests;
					p.fut_prunes += child_prunes;
					const int pe = cur_depth < MAX_PLY + 2 ? g_nep_eval[cur_depth] : NO_STATIC_EVAL;
					if (pe != NO_STATIC_EVAL)
					{
						++p.fut_parent_known;
						for (int m = 0; m < 4; ++m)
							++p.fut_pred[m][child_prunes][s * pe + fut_margin + SV2_NEP_EXTRA[m] < alpha];
					}
				}
#endif
				if (Config::ENABLE_FUTILITY && !prune_gate && early_score + fut_margin < alpha)
				{
					if (Config::ENABLE_PRUNE_LOG)
						g_futility_fires++;
#ifdef SV2_MOVE_PROBE
					++g_sv2_probe.pruned_fut[probe_rd(rd)];
#endif
					using_fp = true;
					// read by the caller right after this return (SV2_FUT_BOUND); a lazy estimate proved only eval + margin < alpha
					g_sv2_fut_bound = (Config::LAZY_FAIL_HARD && lazy_fut && g_lazy_fired) ? alpha - 1 : early_score + fut_margin;
					return early_score;
				}
			}
			int reduced_depth = reduced_search_depth(depth_limit, cur_depth, is_in_relavent_pin, i, current_state);
			const bool base_reduced = reduced_depth < depth_limit;   // LMR_NOTIMP_RED only deepens a reduction the base already makes
			int h_frac1024 = 0;   // LMR_FRAC: the history term in 1/1024 ply (positive = reduce less), after its extra and the pin rule
			if (Config::ENABLE_HISTORY_LMR)
			{
				constexpr int NO_FRAC = -(1 << 30);   // outside the clamped range: the tiered path wrote no fraction
				int hist_frac = NO_FRAC;
				int hist_delta = history_lmr_delta(move, previous_move, current_state, cur_depth, Config::LMR_FRAC ? &hist_frac : nullptr);
				const int extra = (hist_delta < 0 && Config::HISTORY_LMR_SCALE > 0)
				                      ? std::min((depth_limit - cur_depth) / Config::HISTORY_LMR_SCALE, Config::HISTORY_LMR_SCALE_CAP)
				                      : 0;
				hist_delta -= extra;
				if (hist_delta < 0 && is_in_relavent_pin)
					hist_delta = 0;   // only reduce-less may touch a pin defender
				if (Config::LMR_FRAC)
				{
					// Stage 2: the history term as a fraction of a ply, its extra under today's trigger, summed with the base in
					// 1/1024 ply and rounded once to the nearest ply. LMR_FRAC_ROUND 0 sums today's whole-ply delta instead, which
					// reproduces LMR_FRAC 0 exactly.
					h_frac1024 = (hist_frac == NO_FRAC) ? 1024 * hist_delta : hist_frac - 1024 * extra;
					if (h_frac1024 < 0 && is_in_relavent_pin)
						h_frac1024 = 0;
					const int h1024 = Config::LMR_FRAC_ROUND ? h_frac1024 : 1024 * hist_delta;
					const int r1024 = 1024 * (depth_limit - reduced_depth) - h1024;   // plies removed
					const int r = (r1024 >= 0) ? (r1024 + 512) / 1024 : -((511 - r1024) / 1024);
					reduced_depth = std::clamp(depth_limit - r, 2, depth_limit);
				}
				else
					reduced_depth = std::clamp(reduced_depth + hist_delta, 2, depth_limit);
			}
			if (Config::ENABLE_IMPROVING)
			{
				// g_evalStack is in the root frame: a higher value improves the maximizer, a lower one the minimizer.
				bool improving = true;
				if (cur_depth >= 2 && g_evalStack[cur_depth] != NO_STATIC_EVAL && g_evalStack[cur_depth - 2] != NO_STATIC_EVAL)
					improving = RootSide ? g_evalStack[cur_depth] > g_evalStack[cur_depth - 2] - Config::IMPROVING_DELTA_MARGIN
					                     : g_evalStack[cur_depth] < g_evalStack[cur_depth - 2] + Config::IMPROVING_DELTA_MARGIN;
				if (!improving)
					reduced_depth = std::clamp(reduced_depth - Config::IMPROVING_REDUCTION, 2, depth_limit);
			}
			// LMR_NOTIMP_RED: at a node known not to be improving on the node-entry eval, a reduced move loses more plies
			if (Config::LMR_NOTIMP_RED && base_reduced && !is_in_relavent_pin && cur_depth < MAX_PLY + 2 && g_sv2_node_imp[cur_depth] == 2)
				reduced_depth = std::clamp(reduced_depth - Config::LMR_NOTIMP_RED, 2, depth_limit);
			if (Config::ENABLE_LMR_CAPCHAIN && Config::CAPCHAIN_REDUCE_LESS > 0 && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH)
				reduced_depth = std::min(reduced_depth + Config::CAPCHAIN_REDUCE_LESS, depth_limit);
			if (Config::LMR_MIN_REM > 0 && (depth_limit - cur_depth - 1) < Config::LMR_MIN_REM)
				reduced_depth = depth_limit;
			if (Config::LMR_REM_FLOOR_PCT > 0)
			{
				const int rem = depth_limit - cur_depth - 1;
				if (rem > 0)
				{
					const int floor_depth = cur_depth + 1 + (rem * Config::LMR_REM_FLOOR_PCT) / 100;
					if (reduced_depth < floor_depth)
						reduced_depth = std::min(floor_depth, depth_limit);
				}
			}
			// LMR_RED_CAP (S5 Stack D): no reduced scout loses more than LMR_RED_CAP plies, after every adjustment.
			if (Config::LMR_RED_CAP > 0)
				reduced_depth = std::max(reduced_depth, depth_limit - Config::LMR_RED_CAP);
			// LMR_FRAC 2 (Stage 2, the depth-graded arm): the cap guards the horizon only; a move also loses at least the
			// depth-graded amount, which passes the cap only where depth remains (from about 6 plies left for a late move).
			if (Config::LMR_FRAC >= 2 && !(Config::LMR_MIN_REM > 0 && (depth_limit - cur_depth - 1) < Config::LMR_MIN_REM))
			{
				const int graded = std::max(2, lmr_frac_graded_target(depth_limit, cur_depth, i, current_state, h_frac1024));
				if (Config::ENABLE_LMR_COUNTERS && graded < reduced_depth)
					++g_lmr_frac_deeper[RootSide ? 1 : 0];
				reduced_depth = std::min(reduced_depth, graded);
			}
			was_reduced = reduced_depth < depth_limit;
			first_depth = reduced_depth;
#ifdef SV2_RFP_VERIFY
			g_sv2_lmr_cut[cur_depth & (SV2_RV_SLOTS - 1)] = depth_limit - reduced_depth;
#endif
#ifdef SV2_SHADOW_LOG
			sh_scout_depth = reduced_depth;
			sh_hf = h_frac1024;
#endif
			if (Config::ENABLE_LMR_COUNTERS)
			{
				++g_lmr_r_hist[hist_bucket(depth_limit - reduced_depth)];
				++g_lmr_child_rem_hist[hist_bucket(reduced_depth - cur_depth - 1)];
				if (was_reduced)
					++g_lmr_scouts[RootSide ? 1 : 0];
			}
			TTEntry *rentry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
			if (rentry != nullptr)
			{
				tt_probes++;
				if (rentry->depth >= (reduced_depth - cur_depth))
					tt_use<RootSide>(*rentry, score, using_tt, sa, sb, num_iterations, updated_state.halfmove_clock, plies);
				// HYG2_FIX bit HYG2_TT_DEEPER (S2-19): a TT answer to the scout is as deep as its entry (an entry of depth d
				// answers a search to cur_depth + d), so the "deeper" rule compares the near-miss depth with that.
				if ((Config::HYG2_FIX & Config::HYG2_TT_DEEPER) && using_tt)
					first_depth = std::min(depth_limit, std::max(first_depth, cur_depth + static_cast<int>(rentry->depth)));
			}
#ifdef SV2_SHADOW_LOG
			sh_scout_tt = using_tt;
#endif
			if (!using_tt)
			{
				g_static_cut = false;
				score = child_search<RootSide>(cur_depth, reduced_depth, sa, sb, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, is_in_null_search);
				const bool static_cut = g_static_cut;
				g_static_cut = false;
				if (cur_depth < reduced_depth - 1 && static_cut_writes(static_cut))
				{
					const TTFlag flag = root_flag<RootSide>(score, sa, sb);
					if (flag != TTFlag::EXACT)
						tt_store<RootSide>(zobrist, state_history.size(), score, static_cut_depth(static_cut, reduced_depth - cur_depth), flag, sa, sb, updated_state);
				}
			}
			else
				tt_hits++;
		}
		else
		{
			// CAPT_LOSING_LMR: a losing capture is scouted shallower; the re-search rules below treat it as any reduced move.
			if (Config::CAPT_LOSING_LMR > 0 && capture_move && !currently_in_check && !move_is_check && !extend && (beta - alpha) == 1 &&
			    rd >= Config::CAPT_LMR_MIN_RD && !mate_threat && !(g_verify_no_reduce_until >= 0 && cur_depth <= g_verify_no_reduce_until) &&
			    capture_hist_ref(current_state.turn, move.from_square, move.to_square, current_state) <= Config::CAPT_LMR_HIST_BAR &&
			    capture_loss(move, current_state) > 0)
			{
				was_reduced = true;
				first_depth = depth_limit - Config::CAPT_LOSING_LMR;
#ifdef SV2_SAVER_COUNT
				++g_sv2_lc.reduced;
#endif
			}
			TTEntry *sentry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
			if (sentry != nullptr)
			{
				tt_probes++;
				if (sentry->depth >= (first_depth - cur_depth))
					tt_use<RootSide>(*sentry, score, using_tt, sa, sb, num_iterations, updated_state.halfmove_clock, plies);
			}
#ifdef SV2_SHADOW_LOG
			sh_scout_depth = first_depth;
			sh_scout_tt = using_tt;
#endif
			if (!using_tt)
			{
				g_static_cut = false;
				score = child_search<RootSide>(cur_depth, first_depth, sa, sb, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, is_in_null_search);
				const bool static_cut = g_static_cut;
				g_static_cut = false;
				if (cur_depth < first_depth - 1 && static_cut_writes(static_cut))
				{
					const TTFlag flag = root_flag<RootSide>(score, sa, sb);
					if (flag != TTFlag::EXACT)
						tt_store<RootSide>(zobrist, state_history.size(), score, static_cut_depth(static_cut, first_depth - cur_depth), flag, sa, sb, updated_state);
				}
			}
			else
				tt_hits++;
		}

		// The re-search rules, decided in the root frame exactly as today (A1 / VERIFY differ by side).
		const int rs = s * score, ra = root_lo<RootSide>(alpha, beta), rb = root_hi<RootSide>(alpha, beta);
		bool research;
		if constexpr (RootSide)
			research = (rs > ra && rs < rb) || (Config::FIX_RESEARCH && was_reduced && rs >= rb) ||
			           (Config::VERIFY_MARGIN > 0 && do_lmr && rs <= ra && (ra - rs) < Config::VERIFY_MARGIN);
		else
			research = (rs > ra && rs < rb) ||
			           (Config::FIX_RESEARCH ? ((was_reduced && rs <= ra) || (Config::VERIFY_MARGIN > 0 && do_lmr && rs >= rb && (rs - rb) < Config::VERIFY_MARGIN))
			                                 : (Config::VERIFY_MARGIN > 0 && do_lmr && rs <= ra && (ra - rs) < Config::VERIFY_MARGIN));
		// A near-miss (VERIFY) re-search runs VERIFY_RESEARCH_REDUCTION plies short; a PVS re-search at full depth.
		const bool full = RootSide ? (Config::FIX_RESEARCH ? (rs > ra) : (rs > ra && rs < rb))
		                           : (Config::FIX_RESEARCH ? (rs < rb) : (rs > ra && rs < rb));
		// SV2_VERIFY_DEEPER: never let a near-miss re-search replace a score with a shallower one.
		// = 2 also skips one at the first search's depth when the window is the scout's (an exact repeat).
		if (research && !full && Config::SV2_VERIFY_DEEPER)
		{
			const int vd = std::max(cur_depth + 1, depth_limit - Config::VERIFY_RESEARCH_REDUCTION);
			if (vd < first_depth || (Config::SV2_VERIFY_DEEPER >= 2 && vd == first_depth && alpha == sa && beta == sb))
				research = false;
		}
		// SV2_RESEARCH_ADJ (S5 Stack D, the SF17 / SF18 form): a reduced scout that beat the bound is re-searched one ply deeper
		// when it beat the node's best so far clearly (bit 1), one ply shallower when barely (bit 2). A shallower re-search no
		// deeper than the scout, on the scout's own window, would repeat it, so it is skipped and the scout's score stands.
		int research_adj = 0;
		if (Config::SV2_RESEARCH_ADJ && research && full && was_reduced && std::abs(score) < 9000000 && std::abs(node_best) < 9000000)
		{
			const int gain = score - node_best;   // this node's frame
			if ((Config::SV2_RESEARCH_ADJ & 1) && depth_limit + 2 < MAX_PLY &&
			    gain > Config::SV2_DEEPER_MARGIN + Config::SV2_DEEPER_PER_PLY * (depth_limit - cur_depth - 1))
				research_adj = 1;
			else if ((Config::SV2_RESEARCH_ADJ & 2) && gain < Config::SV2_SHALLOW_MARGIN)
			{
				research_adj = -1;
				if (depth_limit - 1 <= first_depth && alpha == sa && beta == sb)
					research = false;
			}
			if (Config::ENABLE_LMR_COUNTERS && research_adj != 0)
				++g_resadj[!research ? 2 : (research_adj > 0 ? 0 : 1)];
		}
		if (Config::ENABLE_LMR_COUNTERS && was_reduced && !research && (RootSide ? rs >= rb : rs <= ra))
			++g_fh_accepted[RootSide ? 1 : 0];
#ifdef SV2_SHADOW_LOG
		// The v2 reduction shadow (sv2_probe.h). A reduced scout that failed low on its own window and stands without a
		// re-search is the reduction's unseen miss: sampled ones are searched again with 1 .. r of the r removed plies restored
		// (uniform), on the scout's window. Label raised = that search beats the scout's bound. Every other field is known when
		// the reduction is decided (no hindsight), except sc (the scout's score) and sct (the TT answered it), kept for the
		// re-search side. The shadow's nodes are kept out of num_iterations so node limits and time checks see the normal tree.
		if (was_reduced && !research && score <= sa && !time_up.load(std::memory_order_relaxed) && sv2_shadow_wants(capture_move) && sv2_shadow_fire())
		{
			Sv2Shadow &g = g_sv2_shadow;
			const int r = depth_limit - sh_scout_depth;
			const int k = 1 + (int)(sv2_shadow_rand() % (uint64_t)r);
			int sh_iter = num_iterations;
			const bool saved_static_cut = g_static_cut;
			const int cev = s * eval_by_mode(Config::FUTILITY_EVAL_MODE, state_history, zobrist, sh_iter);
			g.in = true;
			const int sv = child_search<RootSide>(cur_depth, sh_scout_depth + k, sa, sb, t0, state_history, position_count, zobrist, move, sh_iter,
			                                      capture_move, is_in_null_search);
			g.in = false;
			g_static_cut = saved_static_cut;
			if (time_up.load(std::memory_order_relaxed))
				++g.discarded;   // an aborted shadow's score is not a verdict
			else
			{
				const int raised = sv > sa;
				const int hist = historyHeuristics[current_state.turn][move.from_square][move.to_square];
				const int cmh = (previous_move.from_square != previous_move.to_square) ? cmh_get(current_state.turn, previous_move, move, current_state) : 0;
				int ch2 = 0;
				if (cur_depth >= 2)
				{
					const Move p2 = g_searchStack[cur_depth - 2];
					if (p2.from_square != p2.to_square)
						ch2 = ch2_ref(current_state.turn, p2, move, current_state);
				}
				const int kc = (cur_depth < MAX_PLY && (killerMoves[cur_depth][0] == move || killerMoves[cur_depth][1] == move)) ||
				               counterMoves[previous_move.from_square][previous_move.to_square] == move;
				const int sps = staticPlacementScore(current_state.turn, move.from_square, move.to_square, current_state.pawns, current_state.knights,
				                                     current_state.bishops, current_state.rooks, current_state.queens);
				const BoardState &cs = current_state;
				std::fprintf(g.fp,
				             "lab=%d sv=%d sc=%d a=%d b=%d pv=%d rsd=%d ply=%d rd=%d r=%d k=%d i=%d hist=%d ss=%ld cmh=%d ch2=%d kc=%d hf=%d cev=%d "
				             "ns=%d cc=%d sps=%d sct=%d fr=%d to=%d bp=%llu bn=%llu bbi=%llu br=%llu bq=%llu bk=%llu bw=%llu bb=%llu tu=%d z=%llu\n",
				             raised, sv, score, alpha, beta, (beta - alpha) > 1, RootSide ? 1 : 0, cur_depth, depth_limit - cur_depth, r, k, i, hist,
				             shadow_statscore(move, previous_move, cs, cur_depth), cmh, ch2, kc, sh_hf, cev, (int)is_in_null_search,
				             cur_depth < MAX_PLY ? g_captureChain[cur_depth] : 0, sps, (int)sh_scout_tt, (int)move.from_square, (int)move.to_square,
				             (unsigned long long)cs.pawns, (unsigned long long)cs.knights, (unsigned long long)cs.bishops, (unsigned long long)cs.rooks,
				             (unsigned long long)cs.queens, (unsigned long long)cs.kings, (unsigned long long)cs.occupied_colour[1],
				             (unsigned long long)cs.occupied_colour[0], (int)cs.turn, (unsigned long long)zobrist);
				std::fflush(g.fp);
				++g.written;
				g.raised += raised;
			}
		}
#endif
		if (research)
		{
#ifdef SV2_SAVER_COUNT
			g_sv2_lc.researched += was_reduced && capture_move;
#endif
			if (Config::ENABLE_LMR_COUNTERS && do_lmr)
				g_lmr_researches++;
			if (Config::ENABLE_LMR_COUNTERS && was_reduced)
				++(full ? g_lmr_pvs_research : g_lmr_verify_research)[RootSide ? 1 : 0];
			const bool count_verify = Config::ENABLE_LMR_COUNTERS && !full;
			if (count_verify && !was_reduced)
				++g_verify_unreduced[RootSide ? 1 : 0];
			const int verify_nodes_before = num_iterations;
			if (count_verify)
				++g_verify_nest;
			int research_depth = full ? depth_limit + research_adj : std::max(cur_depth + 1, depth_limit - Config::VERIFY_RESEARCH_REDUCTION);
			const int scout_score = score;
			g_static_cut = false;
			score = child_search<RootSide>(cur_depth, research_depth, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, is_in_null_search);
			bool static_cut = g_static_cut;
			g_static_cut = false;
			if (count_verify && --g_verify_nest == 0)
				g_verify_nodes[RootSide ? 1 : 0] += num_iterations - verify_nodes_before;
			const bool verify_crossed = score > alpha;   // the near-miss re-search's own verdict, before any promotion
			// SV2_VERIFY_PROMOTE: a shallower near-miss re-search that moved the result across a bound (relative to the first
			// search's outcome) is settled by one search at full depth.
			if (Config::SV2_VERIFY_PROMOTE && !full && research_depth < depth_limit)
			{
				const int rs2 = s * score;
				const int side1 = rs <= ra ? -1 : (rs >= rb ? 1 : 0);
				const int side2 = rs2 <= ra ? -1 : (rs2 >= rb ? 1 : 0);
				if (side1 != side2 && !time_up.load(std::memory_order_relaxed))
				{
					research_depth = depth_limit;
					score = child_search<RootSide>(cur_depth, research_depth, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, is_in_null_search);
					static_cut = g_static_cut;
					g_static_cut = false;
				}
			}
			// The rescue profile: a reduced scout's near-miss fail-low (this node's frame), and whether the final score beat
			// the bound.
			if (count_verify && was_reduced && scout_score <= alpha && !time_up.load(std::memory_order_relaxed))
			{
				const int r = score > alpha ? 1 : 0;
				BoardState before = current_state, after = updated_state;
				before.turn = !before.turn;   // the opponent's pieces before the move
				after.turn = !after.turn;     // the mover's pieces after it
				const bool threat = threatened_by_cheaper(updated_state, false) && !threatened_by_cheaper(before, false);
				const bool escape = threatened_by_cheaper(current_state, false) && !threatened_by_cheaper(after, false);
				const int h = historyHeuristics[current_state.turn][move.from_square][move.to_square];
				for (int k = 0; k <= r; ++k)
				{
					++g_rescue.n[k];
					++g_rescue.miss[k][miss_bucket(alpha - scout_score)];
					++g_rescue.red[k][hist_bucket(depth_limit - first_depth)];
					++g_rescue.idx[k][idx_bucket(i)];
					++g_rescue.rem[k][hist_bucket(depth_limit - cur_depth)];
					++g_rescue.hist[k][history_bucket(h)];
					g_rescue.threat[k] += threat;
					g_rescue.escape[k] += escape;
					g_rescue.pv[k] += (beta - alpha) > 1;
				}
				g_rescue.crossed += verify_crossed;
				g_rescue.overturned += verify_crossed && !r;
			}
			if (cur_depth < research_depth - 1 && static_cut_writes(static_cut))
			{
				// ENABLE_TT_FLAG_FIX: flag against the window actually searched (the drifted one), not the node's entry window.
				const TTFlag flag = Config::ENABLE_TT_FLAG_FIX ? root_flag<RootSide>(score, alpha, beta) : root_flag<RootSide>(score, alpha_orig, beta_orig);
				tt_store<RootSide>(zobrist, state_history.size(), score, static_cut_depth(static_cut, research_depth - cur_depth), flag, alpha_orig, beta_orig, updated_state);
			}
		}
		return score;
	}

	/*
	 * Quiescence search (today's qSearch). Fail-hard stand pat, captures and promotions from buildNoisyMoveList, every
	 * evasion when in check, delta pruning (whole node, or per capture with ENABLE_QDELTA_PERMOVE), the q-cache probe at
	 * every node, and the lazy-eval request on the stand-pat eval. alpha / beta and the result are side-to-move scores.
	 */
	int qsearch(int alpha, int beta, int cur_depth, int q_depth, const TimePoint &t0, std::vector<BoardState> &state_history,
	            std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, Move prev_move, int &num_iterations,
	            bool root_side)
	{
		const int s = root_side ? 1 : -1;
		qsearchVisits++;
		// HYG_FIX bit HYG_Q_FIFTY (S2-17): the fifty-move rule as well (every q-ply but an evasion resets the clock, so inside
		// qsearch only an evasion can reach it).
		if (is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, state_history.back()) ||
		    ((Config::HYG_FIX & Config::HYG_Q_FIFTY) && fifty_move_draw(state_history.back())))
			return 0;
		if (time_up.load(std::memory_order_relaxed))
			return 0;
		else if (Config::NODE_LIMIT > 0 && num_iterations >= Config::NODE_LIMIT)
		{
			time_up.store(true, std::memory_order_relaxed);
			return 0;
		}
		else if (nodes_since_time_check++ >= Config::TIME_CHECK_NODES)
		{
			nodes_since_time_check = 0;
			if (search_clock_expired(t0))   // the hard limit, or TM_ITER_CAP's iteration cap
				time_up.store(true, std::memory_order_relaxed);
		}

		if (q_depth >= Config::MAX_QDEPTH)
		{
			// A checkmated position at the q-depth cap scores as mate, not as a static eval.
			if (Config::FIX_QS_CHECK)
			{
				const BoardState &hs = state_history.back();
				if (is_check(hs.turn, hs.occupied, hs.queens | hs.rooks, hs.queens | hs.bishops, hs.kings, hs.knights, hs.pawns, hs.occupied_colour[!hs.turn]) &&
				    buildMoveListFromReordered(state_history, zobrist, cur_depth + q_depth, prev_move).empty())
				{
					++g_fixcnt_qsmate;
					return mated_score(hs, static_cast<int>(state_history.size()), s);
				}
			}
			int horizon_eval = eval_by_mode(Config::QSTANDPAT_EVAL_MODE, state_history, zobrist, num_iterations);
			if (Config::ENABLE_CORR_HIST && Config::ENABLE_CORRHIST_QSEARCH)
				horizon_eval += corrhist_correction(state_history.back(), root_side ? 1 : 0);
			if (Config::CORR2 && Config::CORR2_QS)
				horizon_eval += corr2_root(state_history.back(), root_side ? 1 : 0);
			return s * horizon_eval;
		}

		BoardState current_state = state_history.back();
		// CONT_FORM: q-nodes record their incoming move too, so deeper q-plies' evasion ordering reads this path's contexts
		if (Config::CONT_FORM)
			cf_push_incoming(cur_depth + q_depth, prev_move, current_state);
		increment_node_count_with_decay(num_iterations);
		int cache_result;
		// The q-cache holds root-frame scores: probe with the root-frame window.
		if (!Config::DISABLE_QCACHE && probeQCache(zobrist, current_state.castling_rights, current_state.ep_square,
		                                           root_side ? alpha : -beta, root_side ? beta : -alpha, cache_result))
			return s * cache_result;

		const int move_num = static_cast<int>(state_history.size());
		const uint64_t cur_hash = zobrist;
		const bool currently_in_check = is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops,
		                                         current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]);

		if (currently_in_check)
		{
			std::vector<Move> &moves_list = buildMoveListFromReordered(state_history, zobrist, cur_depth + q_depth, prev_move);
			if (moves_list.empty())
			{
				if (is_stalemate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn],
				                 current_state.occupied_colour[current_state.turn], current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks,
				                 current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
					return 0;
				return mated_score(current_state, move_num, s);
			}
			int best = -MATE + move_num;
			for (size_t i = 0; i < moves_list.size(); ++i)
			{
				Move &move = moves_list[i];
				const bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
				const bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);
				updateZobristHashForMove(zobrist, move.from_square, move.to_square, capture_move, current_state.pawns, current_state.knights, current_state.bishops,
				                         current_state.rooks, current_state.queens, current_state.kings, current_state.occupied_colour[true], current_state.occupied_colour[false],
				                         move.promotion);
				make_move(state_history, position_count, move, zobrist, capture_move);
				const int score = -qsearch(-beta, -alpha, cur_depth, q_depth + 1, t0, state_history, position_count, zobrist, move, num_iterations, !root_side);
				unmake_move(state_history, position_count, zobrist);
				zobrist = cur_hash;
				if (score > best)
					best = score;
				if (best > alpha)
					alpha = best;
				if (best >= beta)
					return best;
			}
			return best;
		}

		// Lazy eval (LAZY_V2 bit 1): the stand-pat cutoff may take the eval's estimate. The request is in the root frame:
		// the maximizer asks about its beta, the minimizer about its alpha, both net of the corrections read first.
		const bool lazy_qs = (Config::LAZY_V2 & 1) && !((Config::LAZY_V2_GUARDS & 2) && beta - alpha > 1);
		const int qcorr_ch = (Config::ENABLE_CORR_HIST && Config::ENABLE_CORRHIST_QSEARCH) ? corrhist_correction(current_state, root_side ? 1 : 0) : 0;
		const int qcorr_c2 = (Config::CORR2 && Config::CORR2_QS) ? corr2_root(current_state, root_side ? 1 : 0) : 0;
		if (lazy_qs)
			lazy_request(root_side, s * beta - qcorr_ch - qcorr_c2, LAZY_SITE_QS);
		const int raw_eval = eval_by_mode(Config::QSTANDPAT_EVAL_MODE, state_history, zobrist, num_iterations);
		if (lazy_qs)
			lazy_request_end();
		const int static_eval = s * (raw_eval + qcorr_ch + qcorr_c2);
		if (lazy_qs && g_lazy_fired && static_eval < beta)
			++g_lazy_nocut;

		if (static_eval >= beta)
		{
			if (Config::ENABLE_LMR_COUNTERS && q_depth == 0)
				g_qroot_lazy = lazy_qs && g_lazy_fired;   // S2-9 (count only)
			// LAZY_FAIL_HARD (S2-9): a lazy stand-pat estimate proved the cut, not its size. 1 returns beta (the q-cache then
			// stores beta); 2 returns the estimate less the margin it cleared its bound by (never below beta).
			if (Config::LAZY_FAIL_HARD && lazy_qs && g_lazy_fired)
				return Config::LAZY_FAIL_HARD == 2 ? std::max(beta, static_eval - g_lazy_margin) : beta;
			return static_eval;   // fail-hard stand pat
		}
		const int alpha_entry = alpha;   // for the q_short counters below
		if (static_eval > alpha)
			alpha = static_eval;
		if (Config::ENABLE_QDELTA && !Config::ENABLE_QDELTA_PERMOVE && static_eval < alpha - Config::DELTA_MARGIN)
			return static_eval;   // delta pruning, whole node

		int best = Config::ENABLE_QSTANDPAT_SEED ? static_eval : -MATE + move_num;
		std::vector<Move> &moves_list = buildNoisyMoveList(zobrist, state_history, cur_depth + q_depth, q_depth, prev_move);
#ifdef SV2_MOVE_PROBE
		++g_sv2_probe.q_lists;
		g_sv2_probe.q_moves += (long long)moves_list.size();
#endif
		for (size_t i = 0; i < moves_list.size(); ++i)
		{
			Move &move = moves_list[i];
			// HYG_FIX bit HYG_Q_UNDERPROMO (S2-32): of the four promotions only the queen and the knight are searched (a rook or
			// bishop is never worth more than the queen here; the knight can give a check the queen cannot).
			if (move.promotion == BISHOP || move.promotion == ROOK)
			{
				if (Config::ENABLE_LMR_COUNTERS)
					++g_q_underpromo;   // S2-32 (count only)
				if (Config::HYG_FIX & Config::HYG_Q_UNDERPROMO)
					continue;
			}
			const bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
			const bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

			// Per-capture delta pruning: skip a capture only when winning the victim plus the margin cannot reach alpha.
			// Promotions (promotion > 1) and en passant are exempt, and under HYG_FIX bit HYG_DELTA_CHECK (S2-8) a capture that
			// gives check.
			if (Config::ENABLE_QDELTA_PERMOVE && Config::ENABLE_QDELTA && capture_move && !en_passant_move && move.promotion <= 1)
			{
				const int victim = get_value_at(move.to_square, current_state);
				const int pm_margin = Config::QDELTA_PERMOVE_MARGIN > 0 ? Config::QDELTA_PERMOVE_MARGIN : Config::DELTA_MARGIN;
				++g_qdelta_permove_seen;
				if (static_eval + pm_margin + victim <= alpha)
				{
					const bool exempt_checks = (Config::HYG_FIX & Config::HYG_DELTA_CHECK) != 0;
					const bool gives_check = (exempt_checks || Config::ENABLE_LMR_COUNTERS) && moveGivesCheckFast(current_state, move);
					if (Config::ENABLE_LMR_COUNTERS)
						g_qdelta_check += gives_check;   // S2-8 (count only)
					if (!(exempt_checks && gives_check))
					{
						++g_qdelta_permove_fires;
						if (Config::ENABLE_QSTANDPAT_SEED && static_eval + pm_margin + victim > best)
							best = static_eval + pm_margin + victim;
						continue;
					}
				}
			}

			updateZobristHashForMove(zobrist, move.from_square, move.to_square, capture_move, current_state.pawns, current_state.knights, current_state.bishops,
			                         current_state.rooks, current_state.queens, current_state.kings, current_state.occupied_colour[true], current_state.occupied_colour[false],
			                         move.promotion);
			make_move(state_history, position_count, move, zobrist, capture_move);
			const int score = -qsearch(-beta, -alpha, cur_depth, q_depth + 1, t0, state_history, position_count, zobrist, move, num_iterations, !root_side);
			unmake_move(state_history, position_count, zobrist);
			zobrist = cur_hash;
			if (score > best)
				best = score;
			if (best > alpha)
				alpha = best;
			if (best >= beta)
			{
				++g_q_fh_total;
				if (i == 0)
					++g_q_fh_first;
				g_q_cut_idx_sum += (long)i;
				return best;
			}
		}
		if (moves_list.empty())
			return static_eval;
		if (best == -MATE + move_num)
			++g_q_phantom;
		else if (static_eval > alpha_entry && best < static_eval)
		{
			++g_q_short;
			g_q_short_flip += (best <= alpha_entry);
		}
		return best;
	}
}

#endif   // __INTELLISENSE__ host (top of file)
