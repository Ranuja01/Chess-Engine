/*
 * sv2_probe.h — S3 step 0 counters (dev_notes/active/S3-MOVE-SOURCE-DESIGN-2026-11-11.md §6, the move-generator audit's §7):
 * what today's move source does on the search v2 path, measured before any arm is built. Compiled only with
 * -DSV2_MOVE_PROBE; the probe reads the search's state and keeps one side table of its own, so a probe build must still
 * bench 247 / 39,861,964. `bench` prints the summary.
 *
 * @author: Ranuja Pinnaduwage
 */
#pragma once

#ifdef SV2_PRUNE_VERIFY
// SV2_PRUNE_EARLY's check (-DSV2_PRUNE_VERIFY): every early prune is also made and scored the normal way; a mismatch is a
// prune the normal path would not have made. Must stay 0, and the build must still bench the production fingerprint.
inline long long g_sv2_prune_checked = 0, g_sv2_prune_mismatch = 0;
// FUTILITY_PARENT's check: every pre-make futility prune is also made and scored the normal way. "unreached" = the normal
// path never got to its futility test (an eligibility or guard the pre-make test missed; must stay 0); "kept" = it got there
// and its child-eval test did not prune (the extra prunes the parent test makes by design).
inline long long g_sv2_fpar_checked = 0, g_sv2_fpar_unreached = 0, g_sv2_fpar_kept = 0;
// Set by score_move on reaching its futility test, one slot per node ply: a kept move is searched on, and the plies below
// write their own slots, so the checking node still reads its own move's answer once score_move returns.
inline constexpr int SV2_FUT_SLOTS = 256;
inline bool g_sv2_fut_reached[SV2_FUT_SLOTS] = {};
#endif

#ifdef SV2_RFP_VERIFY
// Reverse futility's error rate (-DSV2_RFP_VERIFY; S4 option 2's gate, dev_notes/active/S4-NODE-EVAL-AUDIT-2026-11-13.md §7):
// one cut in SV2_RV_STRIDE (env, read once; unset or 0 = off) is also searched with the cut skipped at that node, on the same
// window, and counted wrong when that search's value falls below beta. Split by improving (the node-entry eval against the
// same eval two plies back: 0 improving, 1 not, 2 unknown), remaining depth (index rd - 1; 7+ shares the last slot) and how far
// the eval cleared beta + margin (0: under 250 mp, 1: under 1000, 2: more). Cuts inside a verification search are not sampled.
// A verification build only: the extra searches write the TT and the history tables, so with the stride on it plays
// differently from the engine it measures; with it off it must bench the production fingerprint.
#include <cstdlib>

struct Sv2RfpVerify
{
	long long cuts[3][7][3] = {};      // every cut outside a verification search [class][rd][clearance]
	long long checked[3][7][3] = {};   // ... sampled and searched to the end (not cut by time)
	long long wrong[3][7][3] = {};     // ... whose search came back below beta
	long long nested = 0;              // cuts inside a verification search
	long long seen = 0;                // the sampling counter
	// Near misses: nodes the cut misses by at most one margin step (eval >= beta + margin * (rd - 1)), the cuts a margin
	// narrowed by one step would add. A sampled one is searched as usual (through a nested call) and "held" = its value
	// reached beta, so the added cut would have been right. [class][rd][deficit: up to 1/3, 2/3, 3/3 of the margin]
	long long near[3][7][3] = {};
	long long near_checked[3][7][3] = {};
	long long near_held[3][7][3] = {};
	long long near_lazy = 0;           // near-miss candidates skipped: the eval was a lazy estimate
	long long near_seen = 0;
};
inline Sv2RfpVerify g_sv2_rv{};
// Late-move pruning's band (same build, counting only): at a null-window node, a late quiet move that late-move pruning would
// take if its threshold were halved (index in [threshold / 2, threshold): SF's (3 + d²) / (2 − improving) halves it at a node
// that is not improving) is counted as today's search scores it; "raised" = its score beat alpha, a cutoff the halved
// threshold would lose. [class as above][rd 1..5, 6+]
struct Sv2LmpBand
{
	long long searched[3][6] = {};
	long long raised[3][6] = {};
};
inline Sv2LmpBand g_sv2_lb{};
// Late-move reduction by improving (same build, counting only; LMR_NOTIMP_RED's question): at a null-window node, a move the
// reduction reduced, counted as today's search scores it (re-searches included); "raised" = its final score beat alpha. A class
// whose reduced moves rarely raise alpha loses little from a deeper reduction. [class as above][rd 1..5, 6+][plies removed 1, 2, 3+]
struct Sv2LmrClass
{
	long long searched[3][6][3] = {};
	long long raised[3][6][3] = {};
};
inline Sv2LmrClass g_sv2_lr{};
inline constexpr int SV2_RV_SLOTS = 256;
inline int g_sv2_lmr_cut[SV2_RV_SLOTS] = {};     // set by score_move: plies this ply's move was reduced by (0 = not reduced)
inline int g_sv2_rv_eval[SV2_RV_SLOTS] = {};   // the node-entry eval per ply, written at every v2 interior node
inline int g_sv2_rv_skip = -1;                  // the ply whose next node entry skips the cut (the verification search)
inline int g_sv2_rv_depth = 0;                  // > 0 inside a verification search
inline bool g_sv2_lmp_band[SV2_RV_SLOTS] = {};   // set by score_move: this ply's move is in late-move pruning's band
inline int sv2_rv_stride()
{
	static const int n = [] { const char *e = std::getenv("SV2_RV_STRIDE"); return e ? std::atoi(e) : 0; }();
	return n;
}
#endif

#ifdef SV2_CORR_PROBE
// Correction history's accuracy (-DSV2_CORR_PROBE; S4 option 4, dev_notes/active/S4-NODE-EVAL-AUDIT-2026-11-13.md §7). At one in
// SV2_CP_STRIDE (env; unset or 0 = off) of the nodes where reverse futility is tested, the node's own remaining depth is
// searched with a window SV2_CP_WINDOW either side of its static eval: y = that search's value less the raw eval, the error a
// correction should predict, clamped to the window. At one in as many horizon nodes near a stand-pat decision, two plies are
// searched on a null window at beta. The tables are read before those searches, which read no corrections and teach none, so
// every arm is measured against the same uncorrected search. Everything is from the side to move's view.
// The sums give the least-squares weight of each table after a constant per group is taken out: the search's value is about
// a pawn above the static eval on average at these nodes, and a constant is the margins' business, not the correction's.
// A measuring build only: the extra searches write the TT and the history tables.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

inline constexpr int SV2_CP_WINDOW = 2000;   // millipawns
inline constexpr int SV2_CP_BIN = 25;        // the width of a cut bin, millipawns
inline constexpr int SV2_CP_BINS = 80;       // a pawn either side of the bar
inline constexpr double SV2_CP_K[4] = {0.0, 0.5, 1.0, 2.0};
inline constexpr int SV2_CP_RAZOR_RD = 4;     // razoring is read at remaining depth 1-4
inline constexpr int SV2_CP_RAZOR_BIN = 250;  // millipawns below alpha
inline constexpr int SV2_CP_RAZOR_BINS = 24;  // the last bin holds 5,750 and more
struct Sv2CorrProbe
{
	// [remaining depth 1, 2-3, 4-6][the side to move is the root side]
	long long n[3][2] = {};
	double y[3][2] = {}, yy[3][2] = {};                                                    // the error and its square
	double p[3][2] = {}, pp[3][2] = {}, w[3][2] = {}, ww[3][2] = {}, pw[3][2] = {};        // pawn entry, sum of the two non-pawn entries (full = 1)
	double py[3][2] = {}, wy[3][2] = {};
	// The two static cuts, near their bar: [reverse futility, stand-pat][k][eval + k times the correction, less the bar, in bins
	// of SV2_CP_BIN]: nodes, and nodes where the search did beat beta. Counting the bins from the top gives, for any number of
	// cuts, how many are wrong, so each k is compared with the raw eval (k = 0) at the same number of cuts: a flat shift of the
	// margin cannot look like an improvement.
	long long cut_n[2][4][SV2_CP_BINS] = {}, cut_held[2][4][SV2_CP_BINS] = {};
	// Razoring at the same sampled nodes whose eval is below alpha: [remaining depth 1..SV2_CP_RAZOR_RD][alpha less the raw eval,
	// in bins of SV2_CP_RAZOR_BIN]: nodes; the quiescence search failed low; the node's own search failed low; both; and the
	// nodes each of the two searches spent.
	long long rz_n[SV2_CP_RAZOR_RD][SV2_CP_RAZOR_BINS] = {}, rz_qlow[SV2_CP_RAZOR_RD][SV2_CP_RAZOR_BINS] = {};
	long long rz_tlow[SV2_CP_RAZOR_RD][SV2_CP_RAZOR_BINS] = {}, rz_both[SV2_CP_RAZOR_RD][SV2_CP_RAZOR_BINS] = {};
	long long rz_qnodes[SV2_CP_RAZOR_RD][SV2_CP_RAZOR_BINS] = {}, rz_tnodes[SV2_CP_RAZOR_RD][SV2_CP_RAZOR_BINS] = {};
	// what the tables are taught: [cutoff, exact, fail-low], [up, down]; and lessons the bound rule refused
	long long taught[3][2] = {}, refused[3] = {};
	long long seen = 0, seen_q = 0;

	void razor(int rd, int below, bool q_low, bool t_low, int q_nodes, int t_nodes)
	{
		const int r = rd - 1, b = std::min(below / SV2_CP_RAZOR_BIN, SV2_CP_RAZOR_BINS - 1);
		++rz_n[r][b];
		rz_qlow[r][b] += q_low, rz_tlow[r][b] += t_low, rz_both[r][b] += q_low && t_low;
		rz_qnodes[r][b] += q_nodes, rz_tnodes[r][b] += t_nodes;
	}
	// One node near a static cut: over = its raw eval less the bar, corr = its correction (millipawns).
	void cut(int site, int over, bool held, double corr)
	{
		const int half = SV2_CP_BINS / 2 * SV2_CP_BIN;
		if (over < -half || over >= half)
			return;
		for (int k = 0; k < 4; ++k)
		{
			const int at = (int)std::floor((over + SV2_CP_K[k] * corr + half) / SV2_CP_BIN);
			const int b = at < 0 ? 0 : (at >= SV2_CP_BINS ? SV2_CP_BINS - 1 : at);
			++cut_n[site][k][b];
			cut_held[site][k][b] += held;
		}
	}
};
inline Sv2CorrProbe g_sv2_cp{};
inline int g_sv2_cp_depth = 0;   // > 0 inside a probe search
inline int sv2_cp_stride()
{
	static const int n = [] { const char *e = std::getenv("SV2_CP_STRIDE"); return e ? std::atoi(e) : 0; }();
	return n;
}
// The trust log (SV2_TRUST_LOG = a file; unset = off): one line per sampled reverse-futility node, so the error of the eval can be
// grouped by what the eval says the position is made of (diagnostics/trust_log.py, dev_notes/active/TRUST-LOG-DESIGN-2026-12-31.md).
inline std::FILE *sv2_trust_file()
{
	static std::FILE *const f = [] { const char *e = std::getenv("SV2_TRUST_LOG"); return e && *e ? std::fopen(e, "w") : nullptr; }();
	return f;
}
#endif

#ifdef SV2_SEE_VERIFY
// see_move's check (-DSV2_SEE_VERIFY): where the moving piece is the side's least valuable attacker, see_move must equal see.
inline long long g_sv2_see_checked = 0, g_sv2_see_mismatch = 0;
#endif

#ifdef MOVEGEN_FAST_VERIFY
// MOVEGEN_FAST's check (-DMOVEGEN_FAST_VERIFY): every fast piece-type pass is also run the normal way; a mismatch is a list
// (or an order) that differs from today's. Must stay 0, and the build must still bench the production fingerprint.
inline long long g_mgf_checked = 0, g_mgf_mismatch = 0;
#endif

#ifdef SV2_SING_CHECK
// The exclusion search's effect on the move list its caller iterates (-DSV2_SING_CHECK; counted with SINGULAR_ISO bit 1
// off, MOVEGEN-AUDIT C1): tests; lists changed at all; the searched part [0, i] changed as a set (a move is then skipped or
// searched twice); the move at the caller's index changed; the buffer reallocated (the caller's reference left dangling).
struct Sv2SingCheck
{
	long long tests = 0, changed = 0, prefix = 0, at_index = 0, realloc = 0;
};
inline Sv2SingCheck g_sv2_sc{};
#endif

#ifdef SV2_SAVER_COUNT
// How much the node savers could act on (-DSV2_SAVER_COUNT, counting only: the tree is unchanged). Singular: what stops a
// node with a TT move from being tested (remaining depth, then the entry's depth, then its bound); the tests that did not
// extend, split by what SINGULAR_REST would do with them; the nodes inside exclusion searches. Checks: quiet checks after the
// first move, those that lose their piece (quiet_check_loss above SEE_EXTEND_MARGIN), and the nodes spent under those.
struct Sv2SaverCount
{
	long long drop_rem = 0, drop_depth = 0, drop_bound = 0;
	long long multicut = 0, negative = 0, neither = 0, sing_nodes = 0;
	long long multicut_static = 0;   // of multicut: the exclusion search returned through reverse futility, no move searched
	int rfp_ply = -1;                // the ply of the last reverse-futility return
	long long checks = 0, losing = 0, losing_nodes = 0;
	int sing_open = 0, losing_open = 0;   // open spans, so nested ones are not counted twice
};
inline Sv2SaverCount g_sv2_saver{};

// Adds the nodes searched during its lifetime to `sum`, for the outermost span only.
struct Sv2NodeSpan
{
	long long &sum;
	int &open;
	const int &nodes;
	const int start;
	const bool on;
	Sv2NodeSpan(bool active, long long &total, int &open_count, const int &node_count)
	    : sum(total), open(open_count), nodes(node_count), start(node_count), on(active)
	{
		open += on;
	}
	~Sv2NodeSpan()
	{
		if (on && --open == 0)
			sum += nodes - start;
	}
};

// Captures that lose their exchange (capture_loss > 0), after the first move and with the node not in check: what a growing
// skip limit (SEE_PRUNE_CAPTURE_SLOPE) and a one-ply reduction (CAPT_LOSING_LMR) could act on
// (dev_notes/active/CAPTURE-REDUCTION-DESIGN-2026-12-19.md §4). By remaining depth (1 … 7, 8+) and by the loss: up to a pawn,
// a rook for a minor, a minor for a pawn, a rook for a pawn, more. "raised" = the final score beat alpha.
inline constexpr int SV2_LC_RD = 8;
inline constexpr int SV2_LC_BANDS = 5;
inline constexpr int SV2_LC_BAND_TOP[SV2_LC_BANDS - 1] = {1000, 2000, 3000, 4500};   // millipawns
inline constexpr int SV2_LC_SLOPES = 2;
inline constexpr int SV2_LC_SLOPE[SV2_LC_SLOPES] = {700, 850};   // the slopes sized
inline constexpr int SV2_LC_DEEP = 4;                            // remaining depth from which CAPT_LOSING_LMR acts
inline constexpr int SV2_LC_SLOTS = 256;
inline int sv2_lc_rd(int rd) { return rd < 1 ? 0 : (rd > SV2_LC_RD ? SV2_LC_RD - 1 : rd - 1); }
inline int sv2_lc_band(int loss)
{
	int b = 0;
	while (b < SV2_LC_BANDS - 1 && loss > SV2_LC_BAND_TOP[b])
		++b;
	return b;
}
struct Sv2LosingCaptures
{
	// null window, no check given: searched today, those that raised alpha, the nodes under them (outermost only)
	long long n[SV2_LC_RD][SV2_LC_BANDS] = {}, raised[SV2_LC_RD][SV2_LC_BANDS] = {}, nodes[SV2_LC_RD][SV2_LC_BANDS] = {};
	long long skipped[SV2_LC_RD][SV2_LC_BANDS] = {};                   // skipped by the running rule, every window
	long long skipped_checks[SV2_LC_RD] = {}, checks[SV2_LC_RD] = {};   // ... that gave check; searched ones that give check
	long long pv = 0;                                                  // searched at a full window (not in n)
	long long hist_n[3] = {}, hist_raised[3] = {};                     // n from SV2_LC_DEEP plies left, by capture history < 0, 0, > 0
	// per slope: searched today but beyond the slope's limit (every window), and skipped today but within it
	long long slope_n[SV2_LC_SLOPES][SV2_LC_RD] = {}, slope_raised[SV2_LC_SLOPES][SV2_LC_RD] = {}, slope_nodes[SV2_LC_SLOPES][SV2_LC_RD] = {};
	long long slope_back[SV2_LC_SLOPES][SV2_LC_RD] = {};
	long long reduced = 0, researched = 0;   // CAPT_LOSING_LMR's reductions, and those searched again
	int open = 0, slope_open[SV2_LC_SLOPES] = {};
	void skip(int rd, int loss, bool check)
	{
		const int r = sv2_lc_rd(rd);
		++skipped[r][sv2_lc_band(loss)];
		skipped_checks[r] += check;
		for (int k = 0; k < SV2_LC_SLOPES; ++k)
			slope_back[k][r] += loss <= SV2_LC_SLOPE[k] * rd;
	}
};
inline Sv2LosingCaptures g_sv2_lc{};
// The open capture of each ply, left by score_move for the move loop, which knows whether the score beat alpha.
struct Sv2LcMark
{
	int rd = -1, band = 0, hist = -1;   // rd -1 = not counted
	bool plain = false, slope[SV2_LC_SLOPES] = {};
};
inline Sv2LcMark g_sv2_lc_mark[SV2_LC_SLOTS] = {};
struct Sv2LcSpan
{
	Sv2LcMark m;
	const int &nodes;
	const int start;
	Sv2LcSpan(int ply, int rd, int loss, int hist, bool check, bool pv, bool prunable, const int &node_count) : nodes(node_count), start(node_count)
	{
		if (loss > 0)
		{
			Sv2LosingCaptures &c = g_sv2_lc;
			m.rd = sv2_lc_rd(rd);
			m.band = sv2_lc_band(loss);
			m.plain = !check && !pv;
			c.pv += pv;
			c.checks[m.rd] += check;
			if (m.plain)
			{
				++c.n[m.rd][m.band];
				++c.open;
				if (rd >= SV2_LC_DEEP)
					++c.hist_n[m.hist = hist < 0 ? 0 : (hist == 0 ? 1 : 2)];
			}
			for (int k = 0; k < SV2_LC_SLOPES; ++k)
				if ((m.slope[k] = prunable && loss > SV2_LC_SLOPE[k] * rd))
				{
					++c.slope_n[k][m.rd];
					++c.slope_open[k];
				}
		}
		g_sv2_lc_mark[ply & (SV2_LC_SLOTS - 1)] = m;
	}
	~Sv2LcSpan()
	{
		Sv2LosingCaptures &c = g_sv2_lc;
		if (m.plain && --c.open == 0)
			c.nodes[m.rd][m.band] += nodes - start;
		for (int k = 0; k < SV2_LC_SLOPES; ++k)
			if (m.slope[k] && --c.slope_open[k] == 0)
				c.slope_nodes[k][m.rd] += nodes - start;
	}
};
// After every score_move of the move loop: the result of the capture it marked, if any.
inline void sv2_lc_result(int ply, bool beat_alpha)
{
	Sv2LcMark &m = g_sv2_lc_mark[ply & (SV2_LC_SLOTS - 1)];
	if (m.rd >= 0 && beat_alpha)
	{
		Sv2LosingCaptures &c = g_sv2_lc;
		c.raised[m.rd][m.band] += m.plain;
		if (m.hist >= 0)
			++c.hist_raised[m.hist];
		for (int k = 0; k < SV2_LC_SLOPES; ++k)
			c.slope_raised[k][m.rd] += m.slope[k];
	}
	m = Sv2LcMark{};
}
#endif

#ifdef SV2_SHADOW_LOG
// The v2 reduction shadow (-DSV2_SHADOW_LOG; tier B of dev_notes/active/SEARCH-TUNING-PLAN-2026-12-01.md §4): a reduced scout
// that failed low and was accepted without a re-search is, 1 in SV2_SHADOW_N times, searched again at a smaller reduction, and
// one labelled line goes to SV2_SHADOW_DIR/sv2shadow_<pid>.txt. A logging build only: the shadow searches write the TT and the
// history tables, so a logging build plays slightly differently from the engine it logs, and it never ships. With
// SV2_SHADOW_N unset or 0 it must bench the production fingerprint.
#include <cstdint>
#include <cstdio>

struct Sv2Shadow
{
	int n = -1;                // SV2_SHADOW_N, read at the first eligible scout (after any Knobs); 0 = off
	bool in = false;           // a shadow search is open (shadows never nest)
	long long eligible = 0;    // reduced scouts that failed low and were accepted (outside shadows)
	long long fired = 0, written = 0, raised = 0, discarded = 0;   // sampled; logged; label 1; dropped on time-up
	uint64_t rng = 0x9E3779B97F4A7C15ull;
	std::FILE *fp = nullptr;
};
inline Sv2Shadow g_sv2_shadow{};
#endif

#ifdef SV2_NODE_EVAL_PROBE
// S4 option 0 (dev_notes/active/S4-NODE-EVAL-AUDIT-2026-11-13.md §7): what a node-entry eval would cost and which consumers it
// would inform, counted on today's search (-DSV2_NODE_EVAL_PROBE). Counting only, from values the search already computes,
// so a probe build must bench the production fingerprint. `bench` prints the summary. rd index 0..7 = remaining depth 1..7, 8+.
struct Sv2NodeEvalProbe
{
	long long nodes[2][2][8] = {};    // interior nodes [pv][in check][rd]
	long long with_eval[2][8] = {};   // ... out of check that hold a node-entry eval today [pv][rd]
	// the null move by the node's eval: 0 = eval >= beta, 1 = eval < beta, 2 = no eval at this node
	long long null_tried[3] = {}, null_cut[3] = {};
	// reverse futility tests (everything but the margin passed) and fires, by improving on the same eval two plies back:
	// 0 = improving, 1 = not improving, 2 = unknown (no eval two plies back)
	long long rfp_test[3] = {}, rfp_fire[3] = {};
	// child futility (rd 2..4) against a parent-eval pre-test: parent eval + child margin + extra[m] < alpha
	long long fut_tests = 0, fut_prunes = 0, fut_parent_known = 0;
	long long fut_pred[4][2][2] = {};   // [extra m][child prunes][parent predicts a prune], parent eval known only
};
inline Sv2NodeEvalProbe g_sv2_nep{};
inline constexpr int SV2_NEP_EXTRA[4] = {0, 500, 1000, 2000};   // millipawns over the child margin
inline int sv2_nep_rd(int rd) { return rd < 1 ? 0 : (rd > 8 ? 7 : rd - 1); }
#endif

#ifdef SV2_ORDER_PROBE
// The ordering profile (-DSV2_ORDER_PROBE; a search ship's mechanism profile, read by diagnostics/_order_profile.py): how the
// move order meets the search at v2 interior nodes that run the move loop (not inside a singular exclusion search). Counting
// only, from values the search already has, so a probe build must bench the production fingerprint.
// Node outcome: 0 cut (a move reached beta), 1 exact (raised alpha, no cut), 2 low (nothing raised alpha). Remaining depth
// band: 0 = 1-2, 1 = 3-5, 2 = 6+. Place bucket (0, 1, 2, 3-4, 5-9, 10+): the deciding move's index in the list, and for a
// history-ordered quiet (class 5) its rank among the history-ordered quiets the node searched before it (pruned moves are
// not counted). Class: 0 the TT move, 1 capture, 2 promotion, 3 killer, 4 counter-move, 5 other quiet (history-ordered).
// `bench` prints the counters; with SV2_ORDER_DUMP=<dir> the process also writes them to <dir>/order_<pid>.txt when it
// quits, so a match gives the profile with warm tables.
#include <string>

inline constexpr int SV2_OP_BUCKETS = 6;
inline constexpr int SV2_OP_CLASSES = 6;
inline constexpr int SV2_OP_HQUIET = 5;   // the history-ordered quiet class
inline int sv2_op_bucket(int i) { return i <= 2 ? i : (i <= 4 ? 3 : (i <= 9 ? 4 : 5)); }
inline int sv2_op_band(int rd) { return rd <= 2 ? 0 : (rd <= 5 ? 1 : 2); }
struct Sv2OrderProbe
{
	long long nodes[3][3] = {};                               // [outcome][band]
	long long searched[3][3] = {}, quiets[3][3] = {};         // moves searched, and the quiet ones among them, summed
	long long pruned[3][3] = {};                              // moves pruned before the make or returned unsearched, summed
	long long best_idx[2][3][SV2_OP_BUCKETS] = {};            // the cutting move / an exact node's best move [cut, exact][band][place]
	long long best_class[2][3][SV2_OP_CLASSES] = {};          // ... its class
	long long best_qrank[2][3][SV2_OP_BUCKETS] = {};          // ... a history-ordered quiet's rank among those searched before it
};
inline Sv2OrderProbe g_sv2_op{};
inline void sv2_op_node(int outcome, int band, int searched, int quiets, int pruned, int best_i, int best_class, int best_qrank)
{
	Sv2OrderProbe &p = g_sv2_op;
	++p.nodes[outcome][band];
	p.searched[outcome][band] += searched;
	p.quiets[outcome][band] += quiets;
	p.pruned[outcome][band] += pruned;
	if (outcome < 2 && best_i >= 0)
	{
		++p.best_idx[outcome][band][sv2_op_bucket(best_i)];
		++p.best_class[outcome][band][best_class];
		if (best_class == SV2_OP_HQUIET && best_qrank >= 0)
			++p.best_qrank[outcome][band][sv2_op_bucket(best_qrank)];
	}
}
// The counters as op_* lines (search_engine.cpp: it also reads the knobs for the op_tag line and the statScore profile).
std::string sv2_order_text();
#endif

#ifdef SV2_MOVE_PROBE
#include <cstdint>

struct Sv2MoveProbe
{
	// interior nodes (v2 negamax) that build a move list, by move-cache state at the build
	long long lists = 0, lists_hit = 0;
	long long moves_main = 0;              // moves in those lists
	// cutoff index histogram, by cache state: buckets 0, 1, 2, 3-4, 5-9, 10+; plus nodes with no cutoff
	long long cut_hit[6] = {}, cut_miss[6] = {}, nocut_hit = 0, nocut_miss = 0;
	// a remembered move (the probe's own table: the cutoff move, or the best move of a node that raised alpha, by position)
	long long rem_miss_have = 0;           // cache-miss nodes where a remembered move exists and is in the list
	long long rem_miss_at0 = 0;            // ... and today's sort already put it first
	long long rem_miss_cut = 0;            // ... and the node cut on it
	long long rem_miss_cut_at0 = 0;        // ... cut on it and it was first
	long long rem_miss_cut_any = 0;        // cache-miss nodes with a remembered move that cut at all
	long long rem_hit_have = 0, rem_hit_head = 0;   // cache-hit nodes with a remembered move; ... equal to the cached head
	// moves made only to be pruned (score_move returns after make_move): calls, and prunes by remaining depth 1, 2, 3, 4+
	long long scored = 0, pruned_lmp[4] = {}, pruned_hist[4] = {}, pruned_see[4] = {}, pruned_seec[4] = {}, pruned_fut[4] = {};
	// qsearch lists (buildNoisyMoveList) and their moves
	long long q_lists = 0, q_moves = 0;
	// the scorer's exchange branch (victim cheaper than attacker): captures, and those where a cheaper piece of ours also
	// attacks the square, so the per-square exchange value describes that piece's capture, not this one (audit C3)
	long long see_branch = 0, see_cheaper_attacker = 0;
	// full lists sorted by the generator, and those where a non-capture sorts above a good-tier capture (option B)
	long long sorted_lists = 0, quiet_above_good_capture = 0;
	// lazy generation's payoff, on generated (cache-miss) interior lists: moves, quiet moves, the leading run of captures and
	// promotions (summed), lists with no such run, cutoffs inside the run, and the quiet moves those cutoff lists held
	long long miss_moves = 0, miss_quiets = 0, miss_noisy_lead = 0, miss_no_noisy = 0, miss_cut_in_noisy = 0, miss_quiets_unneeded = 0;
};
inline Sv2MoveProbe g_sv2_probe{};

// The probe's remembered-move table: 2^22 slots of (key, move), last writer wins.
struct Sv2ProbeSlot { uint64_t key; uint8_t from, to, promo; };
inline constexpr int SV2_PROBE_BITS = 22;   // the TT's capacity (2^22), so a miss here is not an artefact of a small table
inline Sv2ProbeSlot g_sv2_probe_slots[1u << SV2_PROBE_BITS] = {};
#endif
