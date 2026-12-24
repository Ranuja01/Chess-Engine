#include "cpp_bitboard.h"
#include "search_engine.h"
#include "move_gen.h"
#include "cache_management.h"
#include "eval_v2.h"
#include "search_v2.h"

#include <vector>
#include <array>
#include <chrono>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <unordered_set>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <unistd.h>
#include <sys/wait.h>

// ---------------------------------------------------------------------------------------------------
// SF-ORACLE STATIC EVAL -- experiment only, gated on Config::ENABLE_ORACLE_EVAL (off = byte-identical,
// no process is spawned and no FEN is ever built).
//
// WHY. Every search-side lane is closed (margins, LMR magnitude, node type, futility calibration,
// presearch removal) and the measured gap is tree size: SF11 reaches depth 15 on the node budget where we
// reach 10, venue-matched EBF 1.914 vs 1.452. The standing theory is that our margins are sized for our
// eval noise, so a truer eval would buy pruning headroom -- but that link has only ever been ARGUED. This
// substitutes a REFERENCE engine's evaluation into OUR search so the question can be measured directly,
// in the IMPROVING direction, with a real structured eval rather than injected white noise.
//
// ⚠️ SIGN/SCALE IS THE FAILURE MODE. SF's `eval` reports PAWNS, White-POV. Ours is MILLIPAWNS, ABSOLUTE
// Black-positive, with the side_to_play flip applied by the caller AFTER this. Hence ours = -(sf * 1000).
// Reversed, the experiment still runs and still produces plausible numbers -- it is simply inverted. This
// engine has an 11-defect history of exactly that class, so the mirror-symmetry check on the oracle path
// is a HARD GATE before any number from here is quoted.
// ⚠️ SF refuses to evaluate when the side to move is IN CHECK (~7% of eval calls in a real search). Those
// fall back to OUR eval and are COUNTED -- an uncounted fallback would silently mix two eval systems at
// precisely the tactical nodes where evaluation matters most.
// Engine binary comes from the ORACLE_ENGINE_PATH environment variable.
// ---------------------------------------------------------------------------------------------------
namespace Oracle
{
    static FILE *g_in = nullptr;   // read from child
    static FILE *g_out = nullptr;  // write to child
    static pid_t g_pid = -1;
    static bool g_tried = false;
    static std::unordered_map<uint64_t, int> g_memo;   // zobrist -> our-convention millipawns
    long g_calls = 0, g_hits = 0, g_fallbacks = 0, g_fails = 0;

    // Launch the reference engine once and complete the UCI handshake. Returns false if unavailable, in
    // which case every call falls back to our own eval (and is counted).
    static bool start()
    {
        if (g_tried)
            return g_pid > 0;
        g_tried = true;
        const char *path = std::getenv("ORACLE_ENGINE_PATH");
        if (!path || !*path)
            return false;

        int to_child[2], from_child[2];
        if (pipe(to_child) != 0 || pipe(from_child) != 0)
            return false;
        pid_t pid = fork();
        if (pid < 0)
            return false;
        if (pid == 0)
        {
            dup2(to_child[0], STDIN_FILENO);
            dup2(from_child[1], STDOUT_FILENO);
            close(to_child[1]);
            close(from_child[0]);
            execl(path, path, (char *)nullptr);
            _exit(127);
        }
        close(to_child[0]);
        close(from_child[1]);
        g_pid = pid;
        g_out = fdopen(to_child[1], "w");
        g_in = fdopen(from_child[0], "r");
        if (!g_in || !g_out)
            return false;

        char line[8192];
        std::fputs("uci\n", g_out);
        std::fflush(g_out);
        while (std::fgets(line, sizeof line, g_in))
            if (std::strncmp(line, "uciok", 5) == 0)
                break;
        // SF15/SF18 need NNUE switched off to expose the CLASSICAL (hand-written) eval, which is the
        // ceiling relevant to an HCE roadmap. SF11 has no net and ignores this.
        if (Config::ORACLE_CLASSICAL)
        {
            std::fputs("setoption name Use NNUE value false\n", g_out);
            std::fflush(g_out);
        }
        return true;
    }

    // One static eval, in PAWNS White-POV. Synchronises on `isready`/`readyok` so the pipe can never be
    // left holding unread output -- a desynchronised reader returns the PREVIOUS position's score, which
    // is fast, plausible, and wrong (this exact bug appeared in the Python latency prototype).
    static bool eval_pawns(const std::string &fen, double &out)
    {
        std::fprintf(g_out, "position fen %s\neval\nisready\n", fen.c_str());
        std::fflush(g_out);
        char line[8192];
        bool got = false;
        double val = 0.0;
        while (std::fgets(line, sizeof line, g_in))
        {
            if (std::strncmp(line, "readyok", 7) == 0)
                break;
            // ⚠️ SF11 prints "Total evaluation: 0.34 (white side)" WITH a colon; SF15/SF18 print
            // "Final evaluation       +0.25 (white side)" WITHOUT one. Requiring the colon made every
            // SF15 query fail and fall back to OUR eval -- and the arms then came out byte-identical to
            // the control, which is exactly what a silent 100% fallback looks like. Match the label only,
            // then scan forward to the first sign/digit.
            // For the CLASSICAL arm prefer SF15/18's own "Classical evaluation" line: it reports the
            // hand-written eval directly and does not depend on `setoption Use NNUE false` having taken
            // effect. SF11 has no such line and falls through to "Total evaluation".
            const char *p = nullptr;
            if (Config::ORACLE_CLASSICAL)
                p = std::strstr(line, "Classical evaluation");
            if (!p)
                p = std::strstr(line, "Total evaluation");
            if (!p && !Config::ORACLE_CLASSICAL)
                p = std::strstr(line, "Final evaluation");
            if (p)
            {
                if (std::strstr(p, "none"))   // "none (in check)" -- SF declines to evaluate
                    continue;
                const char *c = p;
                while (*c && *c != '+' && *c != '-' && !(*c >= '0' && *c <= '9'))
                    ++c;
                if (*c)
                {
                    val = std::atof(c);
                    got = true;
                }
            }
        }
        out = val;
        return got;
    }
} // namespace Oracle

std::atomic<bool> time_up;
// UCI front end hooks (2026-10-19; dev_notes/current/UCI-BINARY-DESIGN-2026-10-19.md §3). Both inert in the Cython path:
// g_uci_stop stays false, g_iter_callback stays null.
std::atomic<bool> g_uci_stop{false};
IterCallback g_iter_callback = nullptr;
std::atomic<bool> use_q_precautions;
std::atomic<bool> is_draw;

// How often each correctness-fix site is reached (printed with FIX_COUNT_LOG): nodes created at halfmove clock 100,
// repetition hits, iterations meeting the draw-exit condition, checkmates caught at the q-depth cap.
long g_fixcnt_fifty = 0, g_fixcnt_rep = 0, g_fixcnt_drawexit = 0, g_fixcnt_qsmate = 0;
long g_fixcnt_depthcap = 0;   // iterative deepening stopped by the per-ply table bound (MAX_PLY - 4), not by time

// Side to move is checkmated. Cache-free (no move-gen cache read or write), so calling it cannot change the search.
static inline bool is_mated_uncached(const BoardState &s)
{
    return is_check(s.turn, s.occupied, s.queens | s.rooks, s.queens | s.bishops, s.kings, s.knights, s.pawns, s.occupied_colour[!s.turn]) &&
           !has_any_legal_move(s.castling_rights, ~0ULL, ~0ULL, s.occupied, s.occupied_colour[true], s.occupied_colour[!s.turn],
                               s.occupied_colour[s.turn], s.pawns, s.knights, s.bishops, s.rooks, s.queens, s.kings, s.ep_square, s.turn);
}

// The 50-move rule draws this position. With FIX_MATE_50 a checkmate on the 100th half-move is not a draw: the caller's normal
// search path then finds no legal move and scores the mate.
static inline bool fifty_move_draw(const BoardState &s)
{
    return s.halfmove_clock >= 100 && !(Config::FIX_MATE_50 && is_mated_uncached(s));
}

// Mate gate (FIX_MATE_GATE): set by the move loops just before each get_score_for_* call when every move the node has searched
// is mated (or none has been searched); read once at the callee's entry, before it can recurse.
static bool g_best_mated = false;

// Fire counts for the open correctness items (dev_notes/archive/search/SEARCH-CORRECTNESS-ITEMS-2026-11-02.md). Compiled only into a
// counter build (EXTRA_FLAGS=-DFIXCNT_BUILD), so the production binary is unchanged; printed with FIX_COUNT_LOG. Counting only:
// the build's bench must equal the production bench.
#ifdef FIXCNT_BUILD
long g_cnt_nodes = 0, g_cnt_mdp = 0;               // interior nodes; nodes the mate-distance bounds alone would cut
long g_cnt_prunes = 0, g_cnt_prunes_mated = 0;     // move-loop prunes; prunes taken while the node's best is still mated / unset
long g_cnt_splice_hits = 0, g_cnt_splice_swaps = 0, g_cnt_splice_cap = 0; // cache hits spliced; killer/counter swaps; swaps that displace a capture
long g_cnt_tt_cuts = 0, g_cnt_tt_pv = 0, g_cnt_tt_r50 = 0; // TT cutoffs; taken with a PV window; taken at halfmove clock >= 90
long g_cnt_fifty_mated = 0;                        // 50-move draws scored on a position where the side to move is checkmated
int g_cnt_clock = 0;                               // halfmove clock of the position on top of the search stack

static inline void fixcntSplice(const Move &displaced, const BoardState &s)
{
    ++g_cnt_splice_swaps;
    bool ep = is_en_passant(displaced.from_square, displaced.to_square, s.ep_square, s.occupied, s.pawns);
    g_cnt_splice_cap += is_capture(displaced.from_square, displaced.to_square, s.occupied_colour[!s.turn], ep);
}

static inline void fixcntFifty(const BoardState &s)
{
    if (s.halfmove_clock >= 100 && is_mated_uncached(s))
        ++g_cnt_fifty_mated;
}

#define FIXCNT_NODE(mdp_cut) (++g_cnt_nodes, g_cnt_mdp += (mdp_cut))
#define FIXCNT_PRUNE(pruned, best_mated) do { if (pruned) { ++g_cnt_prunes; g_cnt_prunes_mated += (best_mated); } } while (0)
#define FIXCNT_SPLICE_HIT() (++g_cnt_splice_hits)
#define FIXCNT_SPLICE(displaced, s) fixcntSplice(displaced, s)
#define FIXCNT_TT_CUT(a, b) (++g_cnt_tt_cuts, g_cnt_tt_pv += ((b) - (a)) > 1, g_cnt_tt_r50 += g_cnt_clock >= 90)
#define FIXCNT_FIFTY(s) fixcntFifty(s)
#define FIXCNT_CLOCK(c) (g_cnt_clock = (c))
#else
#define FIXCNT_NODE(mdp_cut) ((void)0)
#define FIXCNT_PRUNE(pruned, best_mated) ((void)0)
#define FIXCNT_SPLICE_HIT() ((void)0)
#define FIXCNT_SPLICE(displaced, s) ((void)0)
#define FIXCNT_TT_CUT(a, b) ((void)0)
#define FIXCNT_FIFTY(s) ((void)0)
#define FIXCNT_CLOCK(c) ((void)0)
#endif
// Time-manager accounting (printed with FIX_COUNT_LOG): seconds per move in total and in an iteration the clock cut short (its
// result is discarded), moves with a cut iteration, and cut iterations whose best-so-far move differs from the move played.
// Search-path repetition stack (Config::REP_STACK). Each entry is a position reached inside the current search and whether the
// move into it was a capture or pawn move: no position before such a move can equal one after it, so a scan stops there.
struct RepPathEntry
{
    uint64_t key;
    bool irreversible;
};
static constexpr int REP_PATH_MAX = 1024;
static RepPathEntry g_rep_path[REP_PATH_MAX];
static int g_rep_len = 0;
// Config::HYG_FIX bit HYG_REP_NULL (S2-11): the path length at the innermost null move on the current path (-1 = none). A
// repetition scan inside a null-move search counts only the entries from there on, since a cycle through the null move is
// not a line either side can play.
static int g_rep_null_floor = -1;
static bool g_rep_in_search = false;   // true between the start of get_engine_move's search and its final make_move
// Config::REP_FILTER: a 4096-bit filter of the repetition keys position_count holds at the root (it does not change during the
// search). A clear bit means the key is not in the map, so is_repetition skips the hash lookup for almost every node.
static uint64_t g_rep_filter[64];
static inline bool rep_filter_has(uint64_t key) { return (g_rep_filter[key >> 58] >> ((key >> 52) & 63)) & 1; }

// Config::SCRATCH_REUSE: the history-malus lists a node fills while it searches come from a pool taken in nesting order -- a
// node takes the next free list on entry and gives it back when it returns -- so their storage is reused rather than
// allocated per node, and a nested search of the same node (the singular exclusion search) still gets lists of its own.
// Past the pool's end, or with the knob off, a list owns its storage as before.
static constexpr int MALUS_POOL = 2 * MOVE_POOL_PLIES + 16;
static std::vector<Move> g_malus_pool[MALUS_POOL];
static int g_malus_top = 0;
struct MalusList
{
    const bool pooled;
    std::vector<Move> own;
    std::vector<Move> &v;
    MalusList() : pooled(Config::SCRATCH_REUSE && g_malus_top < MALUS_POOL), v(pooled ? g_malus_pool[g_malus_top++] : own) { v.clear(); }
    ~MalusList()
    {
        if (pooled)
            --g_malus_top;
    }
    MalusList(const MalusList &) = delete;
    MalusList &operator=(const MalusList &) = delete;
};

// QGEN_VERIFY: qsearch move lists compared, and those whose noisy-only build differed from the full list's noisy subset.
long g_qgen_verify_lists = 0, g_qgen_verify_mismatch = 0;
double g_tm_total_s = 0, g_tm_wasted_s = 0;
long g_tm_moves = 0, g_tm_cut = 0, g_tm_cut_differs = 0;
long g_tm_partial_used = 0, g_tm_partial_differs = 0;   // cut iterations whose result was played (TM_PARTIAL), and how
                                                        // many of those changed the move
long g_asp_keep_used = 0, g_asp_keep_differs = 0;       // cut iterations that played the fail-high pass's move
                                                        // (ASP_KEEP_FAILHIGH), and how many of those changed the move
long g_root_clock_m0 = 0, g_root_clock_later = 0;       // root passes ended by the root's own clock check with time_up
                                                        // unset (after move 0 / after a later move): the driver then
                                                        // treats the pass as complete, and g_tm_cut does not count it
// The last root pass (one alpha_beta call): whether any root move's search completed in it, the best completed move and
// its score, and the alpha the pass started with.
bool g_rp_valid = false;
Move g_rp_move;
int g_rp_score = 0, g_rp_alpha_entry = 0;
// Nodes spent under each root move's main search during the current search (all iterations; the pre-search excluded), and
// their sum: the inputs of the TM_SCALE node-share factor. g_tm_scale multiplies the soft limit (1 = unscaled).
long long g_root_move_nodes[64][64];
long long g_root_main_nodes = 0;
double g_tm_scale = 1.0;
static inline void root_nodes_add(const Move &m, long long n)
{
    g_root_move_nodes[m.from_square][m.to_square] += n;
    g_root_main_nodes += n;
}
// Config::TM_ITER_CAP (S2-33b): the time (seconds since the search started) the running iteration may reach while nothing in
// it has put the best move in doubt; TM_CAP_OFF = only the hard limit. g_tm_cap_cross_s = when the count-only form first
// crossed it in this iteration (-1 = not crossed). Cumulative, printed on the TMCNT line: iterations the cap cut, iterations
// it would have cut (count only), of those the ones whose own result changed the move, and the seconds they ran past it.
static constexpr double TM_CAP_OFF = 1e18;
static double g_tm_iter_limit_s = TM_CAP_OFF;
static double g_tm_cap_cross_s = -1.0;
long g_tm_cap_fired = 0, g_tm_cap_would = 0, g_tm_cap_would_changed = 0;
double g_tm_cap_saved_s = 0;
// Whether the search clock has run out at an in-node clock test: the hard limit, or the iteration cap while it is armed.
static inline bool search_clock_expired(const TimePoint &t0)
{
    const double el = std::chrono::duration<double>(Clock::now() - t0).count();
    if (el >= Config::ACTIVE->TIME_LIMIT)
        return true;
    if (el < g_tm_iter_limit_s)
        return false;
    if (Config::TM_ITER_CAP > 0)
    {
        ++g_tm_cap_fired;
        return true;
    }
    if (g_tm_cap_cross_s < 0)
        g_tm_cap_cross_s = el;   // count only: the first crossing of this iteration; the search goes on
    return false;
}

// Per-node counters, written and read only by the search thread. Plain integers on purpose: an increment of a
// std::atomic is a locked instruction on x86 even with relaxed ordering, and these run several times per node.
int nodes_since_time_check;

long long eval_visits;
long long eval_cache_hits;

long long move_gen_visits;
long long move_gen_cache_hits;

long long tt_visits;
long long tt_probes;
long long tt_hits;

std::atomic<int> nodes;

long long qsearchVisits;

Move pv_table[MAX_PLY][MAX_PLY];
int pv_length[MAX_PLY];

// S2-7 / S2-18 counts (counter build only; printed as PVCNT with FIX_COUNT_LOG). A row is "written" once updatePV fills it after
// its last reset point (pvChildReset); a copy from an unwritten, non-empty row is a stale copy. g_pv_stale_from[d] is the first
// index of row d that came from a stale copy (-1 = none), so a completed iteration can count how much of pv_table[0] is stale.
#ifdef FIXCNT_BUILD
bool g_pv_written[MAX_PLY] = {};
int g_pv_stale_from[MAX_PLY] = {};
long g_cnt_pv_copies = 0, g_cnt_pv_stale = 0, g_cnt_pv_stale_moves = 0, g_cnt_pv_iters = 0, g_cnt_pv_iters_stale = 0,
     g_cnt_pv_moves = 0, g_cnt_pv_clean_moves = 0, g_cnt_pv_min_faillow = 0, g_cnt_pv_min_cut_nowrite = 0;
#define PVCNT_CLEAR() (std::fill(g_pv_written, g_pv_written + MAX_PLY, false), std::fill(g_pv_stale_from, g_pv_stale_from + MAX_PLY, -1))
#define PVCNT_MIN(faillow_write, cut_nowrite) (g_cnt_pv_min_faillow += (faillow_write), g_cnt_pv_min_cut_nowrite += (cut_nowrite))
#else
#define PVCNT_CLEAR() ((void)0)
#define PVCNT_MIN(faillow_write, cut_nowrite) ((void)0)
#endif

// The PV row a child at ply cur_depth + 1 writes is emptied before that child is searched (PV_FIX bit PV_FIX_RESET, S2-7), so a
// child that returns without writing it cannot pass its parent a line another subtree left there.
static inline void pvChildReset(int cur_depth)
{
    if (cur_depth + 1 >= MAX_PLY)
        return;
#ifdef FIXCNT_BUILD
    g_pv_written[cur_depth + 1] = false;
#endif
    if (Config::PV_FIX & Config::PV_FIX_RESET)
        pv_length[cur_depth + 1] = 0;
}

// Derived node type per ply for the accuracy map: 0 = PV, 1 = CUT, 2 = ALL. Written ONLY under
// Config::ENABLE_CUTNODE_PROBE at minimizer/maximizer entry, read only by log_shadow_event, so the default
// build never touches it. See ENABLE_CUTNODE_PROBE in search_engine.h for why a 3-state is needed.
int g_node_type[MAX_PLY] = {};

// Deterministic per-position eval perturbation, in millipawns, for the margin-sensitivity experiment.
// THE QUESTION: does the OPTIMAL pruning margin widen as eval error grows? The project's central theory is
// that our margins are ~2.5x SF11's because they are sized for OUR eval noise (corpus error 245.5 vs 95.3),
// and that a truer eval would therefore buy pruning headroom -- but that causal link has never been
// measured, only argued from one bundle. Sweeping RFP_MARGIN at several sigmas tests it directly: if the
// optimum moves with sigma, the chain is causal and its SLOPE prices the whole eval lane; if it does not
// move, the chain is wrong and the 30M-barrier story needs rewriting.
// ⚠️ Keyed on the ZOBRIST so a position always receives the SAME offset. Per-call randomness would be a
// different (and incoherent) experiment: it would break the eval cache's consistency and make the search
// disagree with itself about the same position.
// ⚠️ Unbiased Gaussian-ish noise is a FIRST-ORDER proxy -- real eval error is structured, not white.
inline int eval_noise(uint64_t zob, int sigma)
{
    uint64_t h = zob * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 32;
    // Sum of 4 uniforms ~ approximately normal (CLT is plenty here); centred, then scaled to sigma.
    int s = 0;
    for (int k = 0; k < 4; ++k)
        s += (int)((h >> (k * 12)) & 0xFFF) - 2048;
    return (int)(((long long)s * sigma) / 4096);
}

// Classify this node from its entry window and its parent's type, and record it. is_pv is the ORIGINAL
// window at entry (a narrowed alpha later in the loop must not be mistaken for a null window).
inline void note_node_type(int ply, int alpha, int beta)
{
    if (ply < 0 || ply >= MAX_PLY)
        return;
    if ((beta - alpha) > 1)          // PV: full window
        g_node_type[ply] = 0;
    else if (ply == 0)
        g_node_type[ply] = 1;
    else                              // child of PV or of ALL is a CUT node; child of CUT is an ALL node
        g_node_type[ply] = (g_node_type[ply - 1] == 1) ? 2 : 1;
}

// Read a boolean search-ablation toggle from the environment. "0" disables;
// unset or any non-"0" value keeps the supplied default. Used to flip pruning
// mechanisms off at runtime for the eval-vs-search diagnostic without recompiling.
static bool env_flag(const char *name, bool dflt)
{
    const char *v = std::getenv(name);
    return v ? !(v[0] == '0' && v[1] == '\0') : dflt;
}

// Read an integer search-tuning parameter from the environment (e.g. a margin).
static int env_int(const char *name, int dflt)
{
    const char *v = std::getenv(name);
    return v ? std::atoi(v) : dflt;
}

// --- Debug instrumentation (gated by Config::DEBUG_INVARIANTS; default off = byte-identical) --------
// These hunt the move-ordering corruption: SearchData's four parallel arrays must stay equal-length and
// index-corresponding, and every Move handed to make_move must be pseudo-legal. When the flag is off
// both are no-ops. See dev_notes/archive/search/CRASH_INVESTIGATION_PLAYBOOK.md.

// Log a SearchData length invariant violation. The grouped scores vector makes the old three-way drift
// structurally impossible; the only remaining rule is that the searched-score list never outruns the
// full move list (alpha_beta reads moves_list[i] for i < scores.size()). Cheap: two size() reads.
static inline void dbg_searchdata(const char *where, const SearchData &d)
{
    if (!Config::DEBUG_INVARIANTS)
        return;
    size_t m = d.moves_list.size(), s = d.scores.size();
    if (s > m)
        std::cerr << "[INV] " << where << " scores/moves = " << s << " " << m << std::endl;
}

// Return true (and log) if `move` is NOT pseudo-legal in `st` (square index out of range, or no
// friendly piece on the from-square). Callers skip the move when this fires, so a debug run logs every
// bad move and finishes instead of throwing in update_state.
static inline bool dbg_bad_move(const char *where, int i, const Move &move, const BoardState &st)
{
    if (!Config::DEBUG_INVARIANTS)
        return false;
    bool bad = move.from_square >= 64 || move.to_square >= 64 ||
               !(BB_SQUARES[move.from_square] & st.occupied_colour[st.turn]);
    if (!bad)
        return false;
    // create_fen takes mutable references; copy into locals so we never touch the real board state.
    uint64_t pawns = st.pawns, knights = st.knights, bishops = st.bishops, rooks = st.rooks,
             queens = st.queens, kings = st.kings, occupied = st.occupied,
             ow = st.occupied_colour[true], ob = st.occupied_colour[false], promoted = st.promoted,
             castling = st.castling_rights;
    int ep = st.ep_square;
    std::cerr << "[BADMOVE] " << where << " i=" << i << " move=" << (int)move.from_square << "->"
              << (int)move.to_square << " fen="
              << create_fen(pawns, knights, bishops, rooks, queens, kings, occupied, ow, ob, promoted,
                            castling, ep, st.turn)
              << std::endl;
    return true;
}

// Prune-verification diagnostic (Config::ENABLE_PRUNE_LOG, default off => byte-identical). Emits one stderr
// [PRUNEFIRE] record per sampled pruning fire for the offline verify+discriminator harness: the pruning site,
// the alpha/beta window + remaining depth (rd), the static eval the prune returned, a cheap (material+PST)
// eval for the eval-instability detector, and the FEN. Recording only; copies the board masks into locals
// (create_fen takes mutable refs) so the real board state is never touched -- same guard as dbg_bad_move.
static inline void log_prune_fire(const char *prune_id, const BoardState &st, int alpha, int beta, int rd,
                                  int static_eval, int cheap)
{
    static long seen = 0;
    if ((seen++ % std::max(1, Config::PRUNE_LOG_STRIDE)) != 0)
        return;
    uint64_t pawns = st.pawns, knights = st.knights, bishops = st.bishops, rooks = st.rooks,
             queens = st.queens, kings = st.kings, occupied = st.occupied,
             ow = st.occupied_colour[true], ob = st.occupied_colour[false], promoted = st.promoted,
             castling = st.castling_rights;
    int ep = st.ep_square;
    std::cerr << "[PRUNEFIRE] id=" << prune_id << " a=" << alpha << " b=" << beta << " rd=" << rd
              << " seval=" << static_eval << " cheap=" << cheap
              << " fen=" << create_fen(pawns, knights, bishops, rooks, queens, kings, occupied, ow, ob, promoted, castling, ep, st.turn)
              << std::endl;
}

// Correction-history SIGNAL logger (Config::ENABLE_CORRHIST_LOG, default off => byte-identical). Emits one
// stderr [CORRLOG] record per sampled update-eligible node: pawn-structure key, maxbit (1 = maximizer / root-
// side node, 0 = minimizer), the node-entry static eval (root-relative RFP frame), the node's backed-up best
// score (same frame), and remaining depth. staticEval and bestScore share the fixed root-relative frame, so
// (best - seval) is the correction-history training residual with NO sign flip. Recording only.
// Emits, per sampled record:
//   [CORRLOG] pawn minor major nonPawnW nonPawnB maxbit seval best rd failtype
// failtype classifies the backed-up score against the node's ORIGINAL window: 2 = fail-high
// (best >= beta_orig), 1 = fail-low (best <= alpha_orig), 0 = exact (inside the window). It is logged
// because a fail-soft bound is not the same observation as an exact score -- Weiss excludes the
// uninformative ones from the learning stream, and this column lets the offline gate measure what those
// guards would buy BEFORE we adopt them. The alternative structural keys let the same gate price
// multi-keying without allocating a single extra table. All computed AFTER the stride check.
static inline void corrhist_log(const BoardState &st, int maxbit, int static_eval, int best_score, int rd,
                                int alpha_orig, int beta_orig)
{
    static long seen = 0;
    if ((seen++ % std::max(1, Config::CORRHIST_LOG_STRIDE)) != 0)
        return;
    uint64_t ow = st.occupied_colour[true], ob = st.occupied_colour[false];
    uint64_t pk = generatePawnKey(st.pawns, ow, ob);
    uint64_t mnk = generateMinorKey(st.knights, st.bishops, ow, ob);
    uint64_t mjk = generateMajorKey(st.rooks, st.queens, ow, ob);
    uint64_t npw = generateNonPawnKey(st.knights, st.bishops, st.rooks, st.queens, st.kings, ow, true);
    uint64_t npb = generateNonPawnKey(st.knights, st.bishops, st.rooks, st.queens, st.kings, ob, false);
    int failtype = (best_score >= beta_orig) ? 2 : ((best_score <= alpha_orig) ? 1 : 0);
    std::cerr << "[CORRLOG] " << pk << ' ' << mnk << ' ' << mjk << ' ' << npw << ' ' << npb << ' '
              << maxbit << ' ' << static_eval << ' ' << best_score << ' ' << rd << ' ' << failtype
              << std::endl;
}

// Correction-history EVAL-CALL accounting (Config::ENABLE_CORRHIST_LOG / ENABLE_CORR_HIST only, so the
// default build never touches these). The corrhist update site needs the node's RAW node-entry static eval;
// when the node already computed one for RFP/the null gate we REUSE it instead of calling eval_by_mode a
// second time. These count which path was taken so the throughput cost of the mechanism is EXACTLY countable
// rather than estimated -- node/eval counts are exact, NPS is not.
static long g_corrhist_eval_reused = 0;   // node-entry eval was available and reused (no second eval)
static long g_corrhist_eval_computed = 0; // no node-entry eval existed (rfp_want_eval false) => fresh eval

// FUTILITY accounting. The eval at the futility site is computed BEFORE the ENABLE_FUTILITY test, so the
// full static eval of the CHILD position is paid on every late quiet that reaches the gate whether or not
// the prune can fire -- guaranteed cost, conditional benefit. These count the two separately so the
// fire RATE (benefit) can be priced against the eval count (cost) instead of assumed. Counted on the TAKEN
// branch; printed only under Config::ENABLE_PRUNE_LOG so the default build's output is unchanged.
static long g_futility_evals = 0; // child static evals paid at the futility gate
static long g_futility_fires = 0; // times the prune actually fired

// Effective futility margins = FUTILITY_MARGINS scaled by FUTILITY_MARGIN_SCALE, computed ONCE at init.
// ⚠️ The scale MUST NOT be applied in the gate itself: that put a global load + multiply + integer DIVIDE
// on a path taken ~13M times per WAC suite. Precomputing keeps the hot gate a plain array index, so the
// knob costs nothing when unused. Same reason the counters below are flag-gated -- instrumentation that
// runs on the default path shows up as an NPS regression and gets misread as a failing candidate.
int FUTILITY_MARGINS_EFF[4] = {200, 450, 650, 950};

// Late-move reduction in plies for [remaining depth][move number], the classical Stockfish schedule
// log(remaining) x log(move number). Built once at init because both logs are position-independent;
// only read when Config::LMR_SHAPE == 1, so mode 0 stays byte-identical.
int LMR_PRODUCT_RED[64][64] = {};
// The same log product in 1/1024 ply at LMR_FRAC_DIV's scale (LMR_FRAC 2's depth-graded reduction), built at start-up.
int LMR_FRAC_RED[64][64] = {};

// The active preset's DEPTH_REDUCTION entry for a depth. The table has 64 entries; past its end the reduction continues
// its last step (reduced depth = depth - (63 - table[63])), so an index of 64 or more can never read past the array.
// Searches deeper than the table were reading whatever memory followed it (a segfault in 10-22..10-24 games).
static inline int depth_reduction(int depth)
{
    const auto &t = Config::ACTIVE->DEPTH_REDUCTION;
    if (depth < 0)
        return t[0];
    if (depth < (int)t.size())
        return t[depth];
    return t.back() + (depth - ((int)t.size() - 1));
}

// Correction-history index for a position: pawn-structure key folded into the table (power-of-two mask).
static inline int corrhist_idx(const BoardState &st)
{
    return (int)(generatePawnKey(st.pawns, st.occupied_colour[true], st.occupied_colour[false]) & (CORR_SIZE - 1));
}
// The signed correction (millipawns) to ADD to the node-entry static eval, in the fixed root-relative frame.
static inline int corrhist_correction(const BoardState &st, int maxbit)
{
    return (pawnCorrHist[maxbit][corrhist_idx(st)] * Config::CORR_W) / Config::CORR_DIV;
}
// Learn: nudge the per-key EMA of the residual (bestScore - rawStaticEval) toward this node's observation.
static inline void corrhist_update(const BoardState &st, int maxbit, int static_eval, int best_score)
{
    int &e = pawnCorrHist[maxbit][corrhist_idx(st)];
    e += (best_score - static_eval - e) >> Config::CORR_SHIFT;
    if (e > Config::CORR_MAX)
        e = Config::CORR_MAX;
    else if (e < -Config::CORR_MAX)
        e = -Config::CORR_MAX;
}

// Correction history, consensus form (Config::CORR2). Entries are relative to the side to move and indexed by its real
// colour, so they mean the same thing whichever colour the root is; the search's root frame is applied only on the way in
// and out (maxbit = 1 when the side to move is the root side).
constexpr int CORR2_SIZE = 16384;
constexpr int CORR2_LIMIT = 1024;
static int16_t g_corr2_pawn[2][CORR2_SIZE], g_corr2_npw[2][CORR2_SIZE], g_corr2_npb[2][CORR2_SIZE];
// Diagnostics (cumulative per process; printed with the FIXCNT line): reads, reads whose pawn slot is non-zero, updates,
// updates refused by the bound guard, and reverse-futility / stand-pat decisions the correction changed.
static long g_corr2_reads = 0, g_corr2_reads_set = 0, g_corr2_updates = 0, g_corr2_rejected = 0;
static long g_corr2_rfp_seen = 0, g_corr2_rfp_flips = 0, g_corr2_sp_seen = 0, g_corr2_sp_flips = 0;
// Size of the correction at each read, |mp|: sum for the mean, and counts below 50 / 100 / 200 / 400 / 800 / above.
static long long g_corr2_abs_sum = 0;
static long g_corr2_size_hist[6] = {};

struct Corr2Slots
{
    int pawn, white, black;
};
static inline Corr2Slots corr2_slots(const BoardState &st)
{
    if (Config::CORR2_GLOBAL)
        return {0, 0, 0};
    const uint64_t mask = CORR2_SIZE - 1;
    return {(int)(generatePawnKey(st.pawns, st.occupied_colour[true], st.occupied_colour[false]) & mask),
            (int)(generateNonPawnKey(st.knights, st.bishops, st.rooks, st.queens, st.kings, st.occupied_colour[true], true) & mask),
            (int)(generateNonPawnKey(st.knights, st.bishops, st.rooks, st.queens, st.kings, st.occupied_colour[false], false) & mask)};
}
// The correction in millipawns, relative to the side to move.
static inline int corr2_stm(const BoardState &st, const Corr2Slots &s)
{
    const int t = st.turn;
    return (Config::CORR2_WP * g_corr2_pawn[t][s.pawn] + Config::CORR2_WN * (g_corr2_npw[t][s.white] + g_corr2_npb[t][s.black])) /
           CORR2_LIMIT;
}
// The correction to add to a static eval in the search's root frame (counted as a read).
static inline int corr2_root(const BoardState &st, int maxbit)
{
#ifdef SV2_CORR_PROBE
    if (g_sv2_cp_depth > 0)
        return 0;   // a probe search is the uncorrected engine
#endif
    const Corr2Slots s = corr2_slots(st);
    ++g_corr2_reads;
    g_corr2_reads_set += g_corr2_pawn[st.turn][s.pawn] != 0;
    const int v = corr2_stm(st, s);
    const int a = std::abs(v);
    g_corr2_abs_sum += a;
    ++g_corr2_size_hist[a < 50 ? 0 : a < 100 ? 1 : a < 200 ? 2 : a < 400 ? 3 : a < 800 ? 4 : 5];
    return maxbit ? v : -v;
}
static inline void corr2_gravity(int16_t &e, int bonus)
{
    e = (int16_t)(e + bonus - e * std::abs(bonus) / CORR2_LIMIT);
}
// Learn from a node's result. raw_eval: the uncorrected static eval, best: the node's score, both in the root frame;
// rd: remaining depth. A lower bound (best >= beta) may only raise the correction, an upper bound (best <= alpha) only
// lower it.
static inline void corr2_update(const BoardState &st, int maxbit, int raw_eval, int best, int rd, int alpha_orig, int beta_orig)
{
    const Corr2Slots s = corr2_slots(st);
    const int corr_root = maxbit ? corr2_stm(st, s) : -corr2_stm(st, s);
    const int se_corr = raw_eval + corr_root;
#ifdef SV2_CORR_PROBE
    // this node's result for the side to move: 0 a cutoff (the search's window is the root side's), 1 exact, 2 a fail-low
    const int cp_cls = (maxbit ? best >= beta_orig : best <= alpha_orig) ? 0 : ((maxbit ? best <= alpha_orig : best >= beta_orig) ? 2 : 1);
#endif
    if ((best >= beta_orig && best <= se_corr) || (best <= alpha_orig && best >= se_corr))
    {
        ++g_corr2_rejected;
#ifdef SV2_CORR_PROBE
        ++g_sv2_cp.refused[cp_cls];
#endif
        return;
    }
    const int resid_stm = maxbit ? best - se_corr : se_corr - best;
#ifdef SV2_CORR_PROBE
    ++g_sv2_cp.taught[cp_cls][resid_stm < 0];
#endif
    int bonus = std::max(-CORR2_LIMIT / 4, std::min(CORR2_LIMIT / 4, resid_stm * std::max(1, rd) / Config::CORR2_BDIV));
    if (maxbit ? best >= beta_orig : best <= alpha_orig)   // a cutoff for the side to move
        bonus = bonus * Config::CORR2_CUT_PCT / 100;
    const int t = st.turn;
    corr2_gravity(g_corr2_pawn[t][s.pawn], bonus);
    corr2_gravity(g_corr2_npw[t][s.white], bonus);
    corr2_gravity(g_corr2_npb[t][s.black], bonus);
    ++g_corr2_updates;
}

// Bound flag for the root / preliminary-ordering TT stores. A fail-soft score is only EXACT when
// it lands strictly inside the search window; at or past a bound it is an UPPER/LOWER bound. The
// root stores historically hardcoded EXACT (sound only under the infinite window); this computes
// the honest flag when Config::HONEST_ROOT_TT is on (required for aspiration windows) and falls
// back to EXACT otherwise so the default build is byte-identical.
static inline TTFlag root_tt_flag(int score, int alpha, int beta)
{
    if (!Config::HONEST_ROOT_TT)
        return TTFlag::EXACT;
    if (score <= alpha)
        return TTFlag::UPPERBOUND;
    if (score >= beta)
        return TTFlag::LOWERBOUND;
    return TTFlag::EXACT;
}

// Number of check/forcing extensions on the current root-to-leaf search path. The search
// is single-threaded depth-first, so a file-scope counter tracks the path correctly; the
// RAII guard keeps the increment/decrement balanced across every return path.
static int g_check_extensions = 0;
struct CheckExtensionGuard
{
    bool active;
    explicit CheckExtensionGuard(bool a) : active(a)
    {
        if (active)
            ++g_check_extensions;
    }
    ~CheckExtensionGuard()
    {
        if (active)
            --g_check_extensions;
    }
};

/*
 * Whether a move that gives check earns the check extension (Config::CHECK_EXT_FORM, S2-1). `after` is the position with
 * the move made (the checked side to move), `before` the position it was made from. Form 0 is the SEE filter as it has run
 * since June: see() on the moved piece's square from the checked side, which reads a piece nothing attacks at its full
 * value, so such a checker is never extended. The other forms ask the safety question directly.
 */
static inline bool check_extension_applies(const Move &move, const BoardState &before, const BoardState &after)
{
    const bool them = after.turn;
    const uint8_t to = move.to_square;
    if (Config::CHECK_EXT_FORM == 0)
        return see(to, them, after) <= Config::SEE_EXTEND_MARGIN;

    const uint64_t qr = after.queens | after.rooks, qb = after.queens | after.bishops;
    const uint64_t to_bb = BB_SQUARES[to];
    const uint8_t king = 63 - __builtin_clzll(after.kings & after.occupied_colour[them]);
    const uint64_t checkers = attackersMask(!them, king, after.occupied, qr, qb, after.kings, after.knights, after.pawns,
                                            after.occupied_colour[!them]);
    const bool direct = (checkers & to_bb) != 0;          // the moved piece gives check
    const bool other_checker = (checkers & ~to_bb) != 0;  // a discovered or double check, or castling's rook
    if (Config::CHECK_EXT_FORM == 4)
        return other_checker || see_move(move.from_square, to, !them, before) >= -Config::SEE_EXTEND_MARGIN;

    // The exchange on the moved piece's square, from the checked side: nothing to win when nothing attacks it.
    const uint64_t attackers = attackersMask(them, to, after.occupied, qr, qb, after.kings, after.knights, after.pawns,
                                             after.occupied_colour[them]);
    const bool holds = attackers == 0 || see(to, them, after) <= Config::SEE_EXTEND_MARGIN;
    const bool contact = (BB_KING_ATTACKS[king] & to_bb) != 0;
    switch (Config::CHECK_EXT_FORM)
    {
    case 1:
        return other_checker || holds;
    case 2:
        return direct && contact && holds;
    default:   // 3 (the start-up read keeps the knob within 0 … CHECK_EXT_FORM_MAX)
        return (direct && other_checker) || (direct && (contact || (after.knights & to_bb) != 0) && holds);
    }
}

/*
 * What a quiet move that gives check loses on its own square (CHECK_LOSING_LMR): the exchange there from the checked side,
 * `after` being the position with the move made. 0 when nothing attacks the moved piece (see() would read such a piece at its
 * full value) and when another piece gives check too (a discovered or double check, castling's rook): taking the moved piece
 * then does not answer the check.
 */
static inline int quiet_check_loss(const Move &move, const BoardState &after)
{
    const bool them = after.turn;
    const uint8_t to = move.to_square;
    const uint64_t qr = after.queens | after.rooks, qb = after.queens | after.bishops;
    const uint64_t attackers = attackersMask(them, to, after.occupied, qr, qb, after.kings, after.knights, after.pawns,
                                             after.occupied_colour[them]);
    if (attackers == 0)
        return 0;
    const uint8_t king = 63 - __builtin_clzll(after.kings & after.occupied_colour[them]);
    const uint64_t checkers = attackersMask(!them, king, after.occupied, qr, qb, after.kings, after.knights, after.pawns,
                                            after.occupied_colour[!them]);
    if ((checkers & ~BB_SQUARES[to]) != 0)
        return 0;
    return std::max(0, see(to, them, after));
}

/*
 * What a capture loses by its own exchange (see_move) from the position it is made in; 0 when it does not lose. A pawn, or a
 * piece that takes one worth at least as much, never loses, so neither needs the exchange. The pawn rule also covers en
 * passant, whose victim is not on the target square.
 */
static inline int capture_loss(const Move &move, const BoardState &before)
{
    if ((before.pawns & BB_SQUARES[move.from_square]) != 0 || get_value_at(move.to_square, before) >= get_value_at(move.from_square, before))
        return 0;
    return std::max(0, -see_move(move.from_square, move.to_square, before.turn, before));
}

/* Whether SEE_PRUNE_CAPTURE_SLOPE skips a capture with `rd` plies left (its guards: SEE_PRUNE_CAPTURE_GUARD). */
static inline bool capture_beyond_slope(const Move &move, const BoardState &before, int rd, bool gives_check, bool full_window)
{
    const int guard = Config::SEE_PRUNE_CAPTURE_GUARD;
    if (rd > Config::SEE_PRUNE_MAX_DEPTH &&
        (((guard & Config::CAPT_GUARD_CHECK) && gives_check) || ((guard & Config::CAPT_GUARD_PV) && full_window)))
        return false;
    int allowed = Config::SEE_PRUNE_CAPTURE_SLOPE * rd;
    if (guard & Config::CAPT_GUARD_FLOOR)
        allowed = std::max(allowed, Config::SEE_PRUNE_CAPTURE_MARGIN);
    return capture_loss(move, before) > allowed;
}

// Per-path count of active singular extensions. Singular does not go through CheckExtensionGuard, so
// without its own counter a forced line of singular TT-moves could extend without bound (each singular
// move re-arms the next); this caps the depth of a pure singular chain independently of check extensions.
static int g_singular_extensions = 0;
struct SingularExtensionGuard
{
    bool active;
    explicit SingularExtensionGuard(bool a) : active(a)
    {
        if (active)
            ++g_singular_extensions;
    }
    ~SingularExtensionGuard()
    {
        if (active)
            --g_singular_extensions;
    }
};

// Optimism-triggered verification (OTV) path state. Single-threaded depth-first search, so
// file-scope counters track the current root-to-leaf path; the RAII guard keeps them balanced
// across every return path (cf. CheckExtensionGuard). g_verify_no_reduce_until = the deepest
// cur_depth at which reductions stay OFF inside an active verification window (-1 = inactive, so
// the do_lmr guards are inert and the default build is byte-identical). g_verify_count = OTV
// re-searches on the current path (the OTV_PATH_CAP budget). g_in_verify = inside a verification
// subtree (suppresses nested OTV so a confirmed tactic re-triggering at every ply cannot loop).
static int g_verify_no_reduce_until = -1;
static int g_verify_count = 0;
static bool g_in_verify = false;
// Cumulative OTV re-searches across the process (diagnostic only; never affects search). Only bumped
// when a verification actually fires, so it stays 0 in the default (ENABLE_OTV off) build.
static long g_otv_fires = 0;
struct VerifyGuard
{
    int prev_until;
    bool prev_in;
    VerifyGuard(int cur_depth, int plies)
    {
        prev_until = g_verify_no_reduce_until;
        prev_in = g_in_verify;
        g_verify_no_reduce_until = cur_depth + plies;
        g_in_verify = true;
        ++g_verify_count;
        ++g_otv_fires;
    }
    ~VerifyGuard()
    {
        g_verify_no_reduce_until = prev_until;
        g_in_verify = prev_in;
        --g_verify_count;
    }
};

// Aspiration-window diagnostics (cumulative across the process; printed to stderr per move when
// ASPIRATION_DELTA > 0, so the last line of a single-process suite run = suite totals). g_asp_windows
// counts aspirated iterations; g_asp_fails counts window failures that triggered a widen or the
// full-window fallback; g_asp_fallbacks counts iterations that exhausted MAX_WIDENINGS and dropped to
// the full window. Lets the DELTA sweep read the fail rate directly instead of inferring it.
static long g_asp_windows = 0;
static long g_asp_fails = 0;
static long g_asp_fallbacks = 0;
// Move-ordering quality (observability only; never affects search). Of all beta cutoffs in the main
// alternating-search loops, the fraction landing on the first-ordered move (i==0): strong engines ~90-95%.
// Cumulative across a run, like the aspiration counters above.
static long g_fh_total = 0;
static long g_fh_first = 0;
// Beta-cutoff move-index histogram (diagnostic): buckets 0, 1, 2, 3-7, 8+. Decides whether EBF headroom
// is in pruning (mass at 0-2) or secondary move ordering (mass at 8+). Cumulative across the run.
static long g_cutoff_histogram[5] = {0, 0, 0, 0, 0};

#ifdef EVAL_PROFILE
// Staged-generation sizing. A node that cuts on its first move still pays for every move the
// generator produced, so the gap between the moves GENERATED and the moves actually EXAMINED bounds
// what a lazy/staged generator could avoid. gen_* counts only true cache MISSES, since a move-gen
// cache hit already costs no generation -- the cache is therefore part of the baseline, not part of
// the prize. Compiled out entirely without -DEVAL_PROFILE so the shipped build cannot pay for it.
static long g_mg_gen_calls = 0;
static long g_mg_gen_moves = 0;
static long g_mg_seen_nodes = 0;
static long g_mg_seen_moves = 0;
#define MG_COUNT(stmt) stmt
#else
#define MG_COUNT(stmt) do {} while (0)
#endif

// Diagnostic (Config::ENABLE_CUTOFF_CLASS, default off): classify each beta-cutoff move so we can see WHAT the
// late-rank tail cutoffs actually are (already-LMP-exempt classes = capture/promo/killer/counter, vs plain
// quiets that tighter ordering could let a prune reach). Checks are folded into 'quiet' (a minor, conservative
// overcount — it under-states how many exempt tail cutoffs exist, so it never over-states the LMP unlock).
// Recording only; never alters the search.
enum
{
    CUTCLASS_CAPTURE = 0,
    CUTCLASS_PROMO,
    CUTCLASS_KILLER,
    CUTCLASS_COUNTER,
    CUTCLASS_QUIET,
    CUTCLASS_N
};
static long g_cutoff_class_hist[CUTCLASS_N][5] = {};
static inline int cutoff_move_class(const Move &m, const BoardState &st, int ply, const Move &prev)
{
    if (st.occupied_colour[!st.turn] & (1ULL << m.to_square))
        return CUTCLASS_CAPTURE;
    if (m.promotion > 1)
        return CUTCLASS_PROMO; // promotion==1 is the "no promotion" sentinel here
    if (ply >= 0 && ply < MAX_PLY &&
        ((killerMoves[ply][0].from_square == m.from_square && killerMoves[ply][0].to_square == m.to_square) ||
         (killerMoves[ply][1].from_square == m.from_square && killerMoves[ply][1].to_square == m.to_square)))
        return CUTCLASS_KILLER;
    const Move &cm = counterMoves[prev.from_square][prev.to_square];
    if (cm.from_square == m.from_square && cm.to_square == m.to_square)
        return CUTCLASS_COUNTER;
    return CUTCLASS_QUIET;
}
// Passed-pawn LMP/LMR exemption fires (diagnostic): how often an otherwise-reducible advanced pawn push
// was exempted from pruning/reduction. Cumulative across the run; printed beside the histogram.
static long g_passer_exempt_fires = 0;
// Pawn-ending search rules (Config::NULL_NPM_GUARD / PE_PRUNE_GATE / PE_PASSER_EXT; POT brief §5.1). Fire counters:
// null_refused = null moves the npm guard refused that the legacy count rule would have allowed (and vice versa for
// null_allowed); prune_gated = prunes skipped because the mover had only pawns; passer_ext = extensions granted.
static long g_pe_null_refused = 0, g_pe_null_allowed = 0, g_pe_prune_gated = 0, g_pe_passer_ext = 0;

// The mover has no non-pawn material (SF11 `!pos.non_pawn_material(us)`).
static inline bool pe_pawns_only(const BoardState &s)
{
    return (s.occupied_colour[s.turn] & ~(s.pawns | s.kings)) == 0;
}

// SF11 search.cpp:1078-1081: the killer-slot-0 move is an advanced push (from relative rank >= 5) of a pawn that is
// passed after the push. `before` = the mover's position, `after` = the child.
static inline bool pe_passer_push(const Move &move, const BoardState &before, const BoardState &after, int cur_depth)
{
    if (move.promotion != 1 || !(after.pawns & (1ULL << move.to_square)) || !(killerMoves[cur_depth][0] == move))
        return false;
    const bool white = before.turn;
    const int from_rank = move.from_square >> 3;
    if ((white ? from_rank : 7 - from_rank) < 4)
        return false;
    const uint64_t enemy_pawns = after.pawns & after.occupied_colour[!white];
    const uint64_t span = white ? passed_span_white[move.to_square] : passed_span_black[move.to_square];
    return (enemy_pawns & span) == 0;
}
// LMR bet accounting, to settle WHY a reduction guard can REDUCE node count. A reduction is a bet:
// win => only the reduced search is paid; lose => the reduced search is thrown away AND the full
// re-search is paid, so a wrong reduction costs MORE than never reducing. If a guard that declines
// bad bets saves nodes, `researches` must fall roughly in step with the guard's fire count.
// `applied` is also the denominator the guard's breadth needs -- it was previously only ESTIMATED
// from the shadow sampler, which disagreed with the fire count by ~6x.
// ⚠️ Gated on ENABLE_LMR_COUNTERS at the INCREMENT, not just the print: these sit in the per-move helpers
// and run millions of times per search, so an unconditional load-add-store costs more than a
// predicted-false branch. Byte-identity CANNOT see that cost -- node counts stay identical while NPS
// moves (an unguarded getenv in a hot loop once cost 7.5% peak NPS at unchanged node counts), so any
// probe on a per-move path needs a wac_speed re-check before its numbers are trusted.
static long g_lmr_applied = 0;
static long g_lmr_researches = 0;
// LMR reductions skipped because the node's TT entry was already deep enough (PROTECT_TT_DEPTH).
// Counted so the guard's BREADTH is measured directly rather than inferred: the accuracy map put it at
// 13.8% of reductions, far wider than the killer guard, and guard cost scales with breadth.
static long g_tt_depth_guard_fires = 0;
// Root depth decays taken (ENABLE_ROOT_ALPHA_DECAY). Counted because the mechanism's whole value is how
// OFTEN a root move improves alpha -- if move 0 almost always does it and nothing else ever does, the
// tail is decayed exactly once per iteration and the saving is bounded by that.
static long g_root_alpha_decays = 0;
// Per-move qsearch futility fire count. Its predecessor was believed inert with no counter to prove it;
// never claim a prune's behaviour again without one.
static long g_qdelta_permove_fires = 0;
static long g_qdelta_permove_seen = 0; // block REACHED (capture, non-ep, non-promo)
// Search v2 qsearch nodes that returned the mated sentinel although not in check: every capture was delta-pruned and no
// stand-pat seed (ENABLE_QSTANDPAT_SEED) replaced the sentinel, so the parent reads a mate. Counted per search (reset with
// qsearchVisits) to size the defect.
static long g_q_phantom = 0;
// The same qsearch's other sentinel case: the stand-pat raised alpha (it was inside the window), every capture searched
// scored below it, and the node returned the best capture's score, below its own stand-pat (q_short). q_short_flip is the
// subset that returned at or below the entry alpha: a fail low the stand-pat contradicts, which the parent reads as a fail
// high. Both read 0 with ENABLE_QSTANDPAT_SEED. Per search, like g_q_phantom.
static long g_q_short = 0, g_q_short_flip = 0;
// Count-only sizing of the 2026-11-18 sweep's findings (dev_notes/active/SEARCH-DEFECT-REGISTER-2026-11-18.md). Per search,
// reset with qsearchVisits, printed on the [sweep2] stats line; none of them changes a search decision. Those on per-node or
// per-move paths count only under Config::ENABLE_LMR_COUNTERS (they read 0 otherwise); the per-search ones always count.
static long g_cx_checks = 0, g_cx_drop = 0, g_cx_drop_noatt = 0;   // S2-1: checking moves the extension could take, those the
                                                                  // SEE filter dropped, and of those the ones whose checker no
                                                                  // enemy piece attacks (see() then reads the checker's value)
static long g_hz_total = 0, g_hz_static = 0, g_hz_static_check = 0, g_hz_static_null = 0;   // S2-2: search v2 horizon nodes,
                                                                  // those returning the static eval (no qsearch), of which in
                                                                  // check / inside a null-move search
static long g_fut_exit = 0, g_fut_gap = 0;                        // S2-3: no-cut exits with a futility-pruned move, and those
static long long g_fut_gap_sum = 0;                               // whose pruned value exceeds the returned best (gap summed)
static int g_sv2_fut_bound = 0;                                   // SV2_FUT_BOUND: the bound a futility prune justifies (the
                                                                  // child's eval + the margin, node frame), set by score_move
                                                                  // just before it returns a pruned move to its caller
static long g_ps_store = 0, g_ps_exact_mislabel = 0;              // S2-4: pre_minimizer's TT stores, and EXACT ones whose score
                                                                  // reached the current beta (a lower bound)
static long g_rfp_ret = 0, g_rfp_lazy_ret = 0;                    // S2-9 / S2-26: reverse-futility returns, of which a lazy estimate
static long g_qstore = 0, g_lazy_qstore = 0;                      // S2-9: q-cache stores, of which a lazy stand-pat estimate
static bool g_qroot_lazy = false;                                 // set when the q-root returned through a lazy stand-pat cut
static long g_root_pass = 0, g_root_m0_fh = 0;                    // S2-6: root passes, and those whose move 0 reached beta
static long g_decay_stale = 0;                                    // S2-5: 1 when a non-endgame root runs with a raised DECAY_INTERVAL
static long g_id_mate_stop = 0;                                   // S2-24: iterative deepening stopped on a mate-range score
static long g_qdelta_check = 0;                                   // S2-8: qsearch delta prunes of a capture that gives check
                                                                  // (under HYG_FIX bit 1: the captures searched instead)
static long g_q_underpromo = 0;                                   // S2-32: bishop and rook promotions reached in qsearch's
                                                                  // noisy loop (the children HYG_FIX bit 16 removes)
static int g_iter_depth = 0;                                      // the running iteration's nominal depth (QPREC_FIX bit 4)
// Quietness probe (ENABLE_QUIET_PROBE, diagnostic): how quiet are the positions qsearch RETURNS a static
// eval from? tension = g_capg_tension (SEE>=0 captures both sides); tension>0 = "active" = pending captures.
// horizon = forced stop at MAX_QDEPTH (high active here = qsearch under-resolves); standpat = fail-hi/lo
// cutoff; quiet = no captures existed; searched = a capture improved the score. Byte-identical off.
static long g_qterm_horizon = 0, g_qterm_horizon_active = 0, g_qterm_horizon_tsum = 0;
static long g_qterm_standpat = 0, g_qterm_standpat_active = 0, g_qterm_standpat_tsum = 0;
static long g_qterm_quiet = 0, g_qterm_searched = 0, g_qterm_searched_active = 0, g_qterm_searched_tsum = 0;
// Bug (a): 'return best' with a non-empty move list where best fell SHORT of the stand-pat the mover could
// have taken (max: best < static_eval; min: best > static_eval). SF seeds bestValue=static_eval; we don't,
// so these returns are provably-wrong in-window values. bug_b = all-noisy-pruned => best stayed at ±mate.
static long g_qbug_short = 0, g_qbug_short_gap = 0, g_qbug_fakemate = 0;
// Main-search bug sizing (fable audit 2026-08-18): null-move returning an UNPROVEN mate score (the null line
// contains a pass, so a mate found there is not a proof; SF clamps it to the bound). Root-adjacent hits
// (cur_depth<=2) are the dangerous subset -- a phantom +mate freezes iterative deepening (get_engine_move
// :2509), a phantom -mate can RESIGN (:2522). g_tt_exact_mislabel: a fail-soft re-search stored TT-EXACT.
static long g_null_unproven_mate = 0, g_null_unproven_mate_root = 0, g_tt_exact_mislabel = 0;
// Quiet moves dropped from the noisy list past the first q-ply under ENABLE_QCHECK_DEPTH0. The flag was
// read as inert from a byte-identical fingerprint alone; this makes the branch's reachability observable.
static long g_qcheck_d0_skipped = 0;
// TT-move ordering promotions actually performed. The predecessor read a table with no write site and was
// mistaken for a tested feature; this counter is what distinguishes "ran and did nothing" from "never ran".
static long g_tt_move_promotions = 0;
// Quiet checks actually admitted to the qsearch noisy list, at any q-ply, and those rejected by the
// safety filter. The pair gives the filter's selectivity directly.
static long g_q_quiet_checks_added = 0;
static long g_q_quiet_checks_unsafe = 0;
// Checks found by the full detector that the mask arm would have missed -- i.e. discoveries. Proves the
// capability increment is real instead of assuming the fuller test found something.
static long g_q_discovered_checks = 0;
// Direct checks the mask arm found but the full detector did NOT. Must stay at zero: the mask sees a strict
// subset of what the full test sees, so any hit here is a defect in moveGivesCheckFast.
static long g_q_checks_missed = 0;
// Node-exit TT stores actually performed (ENABLE_NODE_TT). The point of the feature is to fill
// TTEntry::move on a node's FIRST visit, so this must be large where the old cutoff-site write was 36.
static long g_node_tt_stores = 0;
// Nodes spent inside the root pre-search (reorder_legal_moves), cumulative. Against the total and the
// qsearch count this splits our per-depth node cost into main search / qsearch / pre-search, which is the
// question the SF depth race raised: we need ~62x SF's nodes for the same nominal depth, and ~18x of that
// is already present at shallow depth, so it is a fixed overhead rather than a growth-rate problem.
static long g_presearch_nodes = 0;
// Root moves whose ply-1 reply list is left EMPTY by a draw detected at cur_depth == 1. Both producers of a
// RootScore return before filling it: minimizer's repetition/50-move return (out_entry) and pre_minimizer's
// (pre_moves_list). alpha_beta then indexes scores[i].second_moves for every root move with no guard, so an
// empty list is a latent defect masked only by the draw re-firing identically on the next iteration.
static long g_draw_empty_ply1_min = 0;
static long g_draw_empty_ply1_pre = 0;
// Violations of reorder_legal_moves' documented contract that `scores` comes back full-length. Its two
// time-up bailouts return the PREVIOUS table, whose scores can be short (razor break) or empty (first
// iteration), while alpha_beta indexes scores[i] once per root move. Counted before deciding whether a
// repair is needed at all.
static long g_root_scores_short = 0;
// Tail handling (PRESEARCH_TAIL_MODE): root moves past prev_len + PRESEARCH_CHUNK. g_tail_* count how many
// were served each way, and g_razor_fires tracks the root-razor break -- the synthesised top_score used by
// mode 2 feeds `alpha - scores[i].top_score > razor_threshold` directly, so the razor rate is the first
// place a bad fill value shows up.
static long g_tail_full = 0;
static long g_tail_reduced = 0;
static long g_tail_heuristic = 0;
static long g_razor_fires = 0;
// Root moves the pre-search skipped because the previous iteration already scored them
// (ENABLE_PRESEARCH_SUBSET). Their pre-search RootScore is discarded by descending_sort_wrapper regardless.
static long g_prefix_skipped = 0;

// Root-razor SOUNDNESS audit. Within one iteration the razor can only discard low-scoring moves (the list
// is score-sorted), so a same-iteration check is vacuous. The real question is across iterations: if
// iteration k razors from index i onward, does iteration k+1 then pick a move that sat at index >= i in
// iteration k's ordering? That is the razor throwing away the eventual winner. Reset per position.
static std::vector<Move> g_prev_root_list;
static int g_prev_razor_idx = -1;
static long g_razor_audit_iters = 0;   // iterations preceded by a razoring iteration (denominator)
static long g_razor_cut_winner = 0;    // ... whose chosen move had been razored away
static long g_razor_cut_depth_sum = 0; // how far past the razor point the winner sat
// Root counters for the pre-search question (does its information add to what the main search already knows?);
// counting only, no node changes. Score sources of a root entry: 0 = index 0, 1 = a main-search value, 2 = a
// pre-search value (RootScore::from_presearch), 3 = a synthetic fill (index >= synthetic_from).
static long g_r1_iters = 0;                      // resolved iterations
static long g_r1_best_changed = 0;               // ... whose best move differs from the previous resolved iteration's
static long g_r1_best_src[4] = {0, 0, 0, 0};     // ... by the source of the winning entry's score
static long g_r1_searched_src[4] = {0, 0, 0, 0}; // root moves after index 0 searched by the main loop, by source
static long g_r1_raised_src[4] = {0, 0, 0, 0};   // ... of which raised alpha
static int g_r1_last_best_src = 0;               // source of the current pass's best move
static long g_r1_searches = 0;                   // searches (get_engine_move calls)
static long g_r1_razor_final = 0;                // ... whose move played had been razored away in one of its iterations
static std::vector<Move> g_r1_razored;           // root moves razored away during the current search
static long g_r1_asp_nodes = 0;                  // nodes inside aspiration-window passes
static long g_r1_asp_fail_nodes = 0;             // ... inside passes that failed and were searched again
static long g_r1_asp_fail_presearch = 0;         // ... of which the pre-search spent
static long g_r1_late_nodes = 0;                 // nodes under root moves after index 0 (main loop)
static long g_r1_late_faillow_nodes = 0;         // ... under those that failed low (did not beat the alpha they started on)
static long g_ply1_rfp_cuts = 0;                 // PLY1_NODE_PRUNE: reverse-futility returns at the reply node of a root move
static long g_ply1_null_tries = 0;               // ... null moves tried there
static long g_ply1_null_cuts = 0;                // ... and those that cut
static inline int r1_source(const SearchData &d, size_t i)
{
    if (i == 0)
        return 0;
    if (i >= d.synthetic_from)
        return 3;
    return (i < d.scores.size() && d.scores[i].from_presearch) ? 2 : 1;
}
// Root LMR activity: moves given a reduced scout, and how many of those beat alpha and forced the
// full-depth re-search. A high re-search rate means the reduction is too aggressive to be paying for itself.
static long g_root_lmr_reduced = 0;
static long g_root_lmr_researches = 0;
// Reductions declined because the move was the previous iteration's best (SF's best_move_count exemption).
// Counts the branch that ACTS, so g_root_lmr_reduced must fall by exactly this when the knob is enabled.
static long g_root_lmr_exempt = 0;
// Near-miss verifies of reduced root scouts (ROOT_LMR_VERIFY_MARGIN), and how many of them then beat alpha: each of those is
// a root move the reduction alone would have dismissed.
static long g_root_lmr_verifies = 0;
static long g_root_lmr_verify_rescued = 0;

// NOTE: the 2026-07-30 diagnostic counters ([prune_pair], [lmr_remdepth], [lmr_guards], [corrhist_q],
// [qcache_hygiene], [qcache_hits]) are deliberately NOT in this tree. They cost ~15% NPS at byte-identical
// node counts via code layout under -Ofast -flto, not via executing the increments. Rebuild them from
// git history (see the 2026-07-30 commits) when a diagnosis needs them, and never time that build.

// Root-table coverage: how many entries the table carried, and how many of those held a score a search
// actually proved. verified/slots is the headline mechanism number -- ~34% on the push_back path (only
// searched moves get an entry), and expected near 100% once the table is pre-sized and kept.
static long g_root_table_slots = 0;
static long g_root_table_verified = 0;
static long g_root_table_has_real = 0;
// Razor decisions the recency guard declined: the entry existed but was a sentinel or too stale to prune on.
static long g_root_razor_stale_skips = 0;
// Hybrid razoring outcomes: hopeless moves still discarded vs suspect moves demoted to a reduced search.
// Counted on the branch that ACTS, so reduced+skipped must equal the razor fires under the hybrid path.
static long g_razor_hybrid_skipped = 0;
static long g_razor_hybrid_reduced = 0;
// Stale-but-suspect moves demoted from a full-depth search to a reduced one (ROOT_STALE_TO_LMR).
static long g_razor_stale_reduced = 0;

/*
    Writes one root move's result into its persistent table slot.

    SF stores a real value only when the move is the first searched or beats alpha; everything else becomes
    -VALUE_INFINITE, a marker for "unproven this iteration" that keeps its prior position under a stable
    sort and is never pruned on. The reply lists are search products either way, so they transfer even when
    the score does not -- an entry with an empty second_moves would be indexed unguarded by the next
    iteration.
*/
inline void root_table_store(RootScore &slot, int score, RootScore &&searched, bool proven, int searched_depth)
{
    if (!searched.second_moves.empty())
        slot.second_moves = std::move(searched.second_moves);
    if (!searched.second_scores.empty())
        slot.second_scores = std::move(searched.second_scores);

    // A fail-low score is MEASURED -- a real fail-soft value from a real search -- even though it proves
    // only an upper bound. The line razoring must respect is measured vs FABRICATED, not proven vs
    // unproven: the collapse cases all came from pruning on a fill value nothing ever searched. SF can
    // discard its fail-lows because it never razors at the root; we do, so the value is kept here and the
    // sort below still treats the move as unproven.
    slot.last_real = score;
    slot.last_real_depth = searched_depth;
    slot.age = 0;

    if (proven)
    {
        // SF's sort semantics: a real value only when the move is first or beat alpha, so that fail-lows
        // sink to the sentinel block and keep their prior relative order under the stable sort.
        slot.top_score = score;
        slot.verified = true;
        // The most recent PROVEN value, surviving iterations in which the move only failed low. This is
        // what `last_real`'s comment describes but does not deliver: `last_real` is written above on every
        // store, so for an unproven move it holds a fail-soft BOUND measured against that attempt's alpha,
        // and ordering on it makes the root order a function of the aspiration widening history.
        // `prev_score` is clean but resets to the sentinel every call, so it is too sparse to order by.
        // This field is both persistent AND proof-only, which is what a revival key needs to be.
        slot.last_proven = score;
        slot.last_proven_depth = searched_depth;
        ++g_root_table_verified;
    }
    else
    {
        slot.top_score = ROOT_SCORE_UNPROVEN;
        slot.verified = false;
    }
}

/*
    Records the razor-soundness comparison on every alpha_beta exit. The comparison must run at EXIT (the
    chosen move is not known before then), and alpha_beta has eight returns, so a scope guard is used rather
    than instrumenting each one -- a missed return would bias the audit toward the completed case.
*/
struct RootRazorAudit
{
    const Move &best;
    const std::vector<Move> &cur_list;
    const int &razor_idx;
    ~RootRazorAudit()
    {
        if (g_prev_razor_idx >= 0 && !g_prev_root_list.empty())
        {
            ++g_razor_audit_iters;
            for (size_t k = 0; k < g_prev_root_list.size(); ++k)
            {
                if (g_prev_root_list[k].from_square == best.from_square && g_prev_root_list[k].to_square == best.to_square && g_prev_root_list[k].promotion == best.promotion)
                {
                    if (static_cast<int>(k) >= g_prev_razor_idx)
                    {
                        ++g_razor_cut_winner;
                        g_razor_cut_depth_sum += static_cast<int>(k) - g_prev_razor_idx;
                    }
                    break;
                }
            }
        }
        g_prev_root_list = cur_list;
        g_prev_razor_idx = razor_idx;
    }
};
// Phase-A qsearch ordering quality (diagnostic, cumulative across a run, like g_fh_*): cutoffs in the
// NOT-IN-CHECK qsearch loop, the fraction on the first noisy move (qfmc), and the summed cutoff move-index
// (qcut = avg index). Low qfmc / high qcut ⇒ a SEE re-sort of the noisy list should help.
static long g_q_fh_total = 0;
static long g_q_fh_first = 0;
static long g_q_cut_idx_sum = 0;

// ===================== LMR-miss profiler (diagnostic) =====================
// Localizes WHERE late-move reductions drop winning moves. Side-effect-free:
// it only reads the existing reduced-scout result (no shadow searches, so no
// cache writes), and the whole thing is gated on Config::LMR_PROFILE — when off
// the search is byte-identical. A move is "dropped" when its reduced scout
// fails low (score <= alpha): the get_score_* helpers re-search only the open
// interval (alpha, beta), so a fail-low keeps the reduced value and is never
// verified. "margin" = how far below alpha it landed (small = a near-miss).
// Counters accumulate across the whole process (static => zero-initialized);
// the last position's stderr dump is therefore the whole-suite aggregate.

static Move g_profile_bm{255, 255, 255}; // PROFILE_BM target (from+to matched), sentinel = none

namespace
{
    constexpr int LP_LVL = 24;            // tree-level (cur_depth) cap
    constexpr int LP_MV = 48;             // move-number cap
    constexpr int LP_IT = 32;             // iterative-deepening iteration (depth_limit) cap
    constexpr int LP_CLOSE_MARGIN = 1000; // a pawn: fail-lows closer than this are near-misses

    struct LmrProfile
    {
        long reductions = 0, faillow = 0, failhigh = 0, faillow_close = 0;
        long red_lvl_mv[LP_LVL][LP_MV] = {};   // denominator by (tree level, move number)
        long low_lvl_mv[LP_LVL][LP_MV] = {};   // fail-low (drop) by (tree level, move number)
        long close_lvl_mv[LP_LVL][LP_MV] = {}; // near-miss subset
        long red_it_lvl[LP_IT][LP_LVL] = {};   // denominator by (ID iteration, tree level)
        long low_it_lvl[LP_IT][LP_LVL] = {};   // fail-low by (ID iteration, tree level)
        long low_hist[4] = {};                 // dropped move's history tier: 0:<=0 1:<4k 2:<32k 3:>=32k
        long low_pv = 0, low_nonpv = 0;        // dropped at PV (full-window) vs scout node
        long low_killer = 0;                   // dropped move was a killer/counter
        long low_piece[7] = {};                // dropped move's moving piece type (1=P..6=K)
        long low_phase[4] = {};                // game-phase bucket of the drop
        long bm_dropped = 0;                   // top-level (cur_depth==0) fail-low of the PROFILE_BM move
        long red_redux_sum = 0;                // sum of reduction plies over fail-lows (avg reduction when dropped)
    };
    LmrProfile g_lmr;

    // statScore distribution profile (diagnostic only, gated on ENABLE_STATSCORE_PROFILE): a coarse
    // histogram of the raw continuous statScore, used offline to derive our own OFFSET (median) and
    // DIVISOR (P95 spread) for the continuous statScore-LMR channel. Bucketed linearly so percentiles
    // are a cumulative walk; out-of-range samples clamp to the end buckets (counted separately).
    constexpr int SS_BUCKETS = 512;
    constexpr long SS_BUCKET_W = 1024;       // statScore units per bucket (percentile resolution)
    constexpr long SS_HALF = SS_BUCKETS / 2; // zero-centered: bucket b covers [(b-HALF)*W, (b-HALF+1)*W)
    struct StatScoreProfile
    {
        long hist[SS_BUCKETS] = {};
        long n = 0, clamped_lo = 0, clamped_hi = 0;
        long long sum = 0;
        long minv = (1L << 62), maxv = -(1L << 62);
    };
    StatScoreProfile g_ss;

    inline void statscore_profile_record(long s)
    {
        g_ss.n++;
        g_ss.sum += s;
        if (s < g_ss.minv)
            g_ss.minv = s;
        if (s > g_ss.maxv)
            g_ss.maxv = s;
        long idx = s / SS_BUCKET_W + SS_HALF;
        if (idx < 0)
        {
            g_ss.clamped_lo++;
            idx = 0;
        }
        else if (idx >= SS_BUCKETS)
        {
            g_ss.clamped_hi++;
            idx = SS_BUCKETS - 1;
        }
        g_ss.hist[idx]++;
    }

    // Lower-edge statScore value at cumulative fraction `frac` of the samples (percentile).
    inline long statscore_percentile(double frac)
    {
        if (g_ss.n == 0)
            return 0;
        long target = (long)(frac * g_ss.n);
        long cum = 0;
        for (int b = 0; b < SS_BUCKETS; ++b)
        {
            cum += g_ss.hist[b];
            if (cum >= target)
                return (b - SS_HALF) * SS_BUCKET_W;
        }
        return (SS_BUCKETS - SS_HALF) * SS_BUCKET_W;
    }

    // Prune-shadow wrong-prune tallies (diagnostic; gated on ENABLE_PRUNE_SHADOW). "enter" = the shadow
    // search of a pruned move would have entered the node's window (a wrong prune); "cut" = it would have
    // caused a cutoff (a strong wrong prune). Sampler is a deterministic 1-in-SHADOW_N counter, suppressed
    // during a shadow search (g_in_shadow) so shadows never nest.
    static constexpr int SHADOW_LVL = 16; // tree-level buckets for the LMR shadow breakdown

    struct ShadowProfile
    {
        long lmp_seen = 0, lmp_enter = 0, lmp_cut = 0;
        long fut_seen = 0, fut_enter = 0, fut_cut = 0;
        // LMR shadows: a move the search REDUCED and then DROPPED (no re-search) is re-run at full
        // depth and full window. "wrong" = the full-depth result would have improved this node's
        // bound, i.e. the reduction buried a move that mattered. Unlike the LMR-miss profiler (which
        // only reports that a reduced move failed to improve the bound -- the normal case for a late
        // move) this is an actual correctness measure.
        // [0] = maximizer node, [1] = minimizer node -- the wrong-rate spikes at some levels but not
        // their neighbours, so the two node types are tracked apart.
        long lmr_seen = 0, lmr_wrong = 0;
        long lmr_seen_lvl[2][SHADOW_LVL] = {{0}}, lmr_wrong_lvl[2][SHADOW_LVL] = {{0}};
        long sampler = 0;
    };
    ShadowProfile g_shadow;
    bool g_in_shadow = false;

    inline bool shadow_fire()
    {
        if (g_in_shadow || Config::SHADOW_N <= 0)
            return false;
        return (++g_shadow.sampler % Config::SHADOW_N) == 0;
    }

    // Emit one labelled shadow event for the offline discrimination pass. `ent`/`cut` are the outcome
    // labels; the remaining fields are the signals that WERE available when the prune decision was made,
    // so a guard built from them is implementable at the decision site (no hindsight features).
    // The SHIPPED statScore sum, recomputed for logging so the discriminator can compare the COMBINED
    // score against its individual parts -- if a part beats the sum, the weights are misallocated.
    inline long shadow_statscore(const Move &move, const Move &previousMove, const BoardState &cs, int ply)
    {
        long ss = (long)Config::STATSCORE_MAIN_W * historyHeuristics[cs.turn][move.from_square][move.to_square];
        if (previousMove.from_square != previousMove.to_square)
            ss += (long)Config::STATSCORE_CONT1_W * cmh_get(cs.turn, previousMove, move, cs);
        if (ply >= 2)
        {
            Move p2 = g_searchStack[ply - 2];
            if (p2.from_square != p2.to_square)
                ss += (long)Config::STATSCORE_CONT2_W * ch2_ref(cs.turn, p2, move, cs);
        }
        return ss;
    }

    inline void log_shadow_event(const char *kind, int ent, int cut, int i, int rd, int hist,
                                 int alpha, int beta, int sv, const Move &move, const Move &previousMove,
                                 const BoardState &cs, int ply, int aow, int bow, int cap, int chk, int nullsrch,
                                 uint64_t zob, const BoardState &child_state)
    {
        long ss  = shadow_statscore(move, previousMove, cs, ply);
        int  cmh = (previousMove.from_square != previousMove.to_square)
                       ? cmh_get(cs.turn, previousMove, move, cs) : 0;
        int  ch2 = 0;
        if (ply >= 2)
        {
            Move p2 = g_searchStack[ply - 2];
            if (p2.from_square != p2.to_square)
                ch2 = ch2_ref(cs.turn, p2, move, cs);
        }
        int kc = (ply < MAX_PLY && (killerMoves[ply][0] == move || killerMoves[ply][1] == move)) ||
                 (counterMoves[previousMove.from_square][previousMove.to_square] == move);
        int cchain = (ply >= 0 && ply < MAX_PLY) ? g_captureChain[ply] : 0;
        // Static placement delta -- the SAME table move ordering uses. Logged because it is defined for
        // every move regardless of search history, so it is the natural complement to the history family
        // in the statScore~0 population where those markers are blind.
        int sps = staticPlacementScore(cs.turn, move.from_square, move.to_square,
                                       cs.pawns, cs.knights, cs.bishops, cs.rooks, cs.queens);
        // Transposition-table markers for THIS node -- the family every strong engine keys its reduce-less
        // terms on (SF18 ttPv/ttMove/ttDepth, Obsidian and Caissa `r -= (ttDepth >= depth)`). They are logged
        // rather than assumed useful: our accuracy map has never scored them, because ttm in particular is
        // only ever populated when ENABLE_NODE_TT fills TTEntry::move.
        // ⚠️ Probed at the DECISION point, not at node entry: a child's store can evict this node's slot
        // mid-loop, so tth is a conservative (under-reporting) read of what the table held on arrival. That
        // matches the file's no-hindsight rule -- a guard built here would probe at the same place.
        // ⚠️ ttd/tts are raw; the eval is ABSOLUTE (Black-positive), so any direction taken on tts must be
        // derived per-side offline. ttdge is a depth comparison and carries no sign.
        // `zob` is the CHILD's key, so the castling/ep half of the cache key must come from the CHILD too
        // (make_move_cache_key XORs both in). Keying it on `cs` -- the parent, which is what the history
        // lookups above correctly use -- silently missed on every move that alters castling or the ep
        // square, and produced the ~7.6% hit rate that the first TT-marker AUC pass was measured on.
        const TTEntry *tte = accessSearchEvalCache(zob, child_state.castling_rights, child_state.ep_square);
        int tth   = (tte != nullptr);
        int ttdge = (tte != nullptr && tte->depth >= rd);
        int ttm   = (tte != nullptr && tte->move.from_square != tte->move.to_square);
        int ttd   = (tte != nullptr) ? tte->depth : -1;
        int tts   = (tte != nullptr) ? tte->score : 0;
        // Derived node type (0=PV, 1=CUT, 2=ALL) for THIS node. `cn` is the cut-node indicator SF's biggest
        // reduce-more terms key on; `an` is the all-node twin. Distinct from `cut` above, which is the shadow
        // search's LABEL (did it actually cut off), not a node classification.
        int ntype = (ply >= 0 && ply < MAX_PLY && Config::ENABLE_CUTNODE_PROBE) ? g_node_type[ply] : -1;
        int cn = (ntype == 1);
        int an = (ntype == 2);
        std::cerr << "[SHADOWEV] kind=" << kind << " ent=" << ent << " cut=" << cut
                  << " cn=" << cn << " an=" << an << " nt=" << ntype
                  << " i=" << i << " rd=" << rd << " hist=" << hist
                  << " a=" << alpha << " b=" << beta << " sv=" << sv
                  << " ss=" << ss << " cmh=" << cmh << " ch2=" << ch2 << " kc=" << kc
                  << " ply=" << ply << " aow=" << aow << " bow=" << bow
                  << " cap=" << cap << " chk=" << chk << " ns=" << nullsrch
                  << " cc=" << cchain << " sps=" << sps << " asps=" << (sps < 0 ? -sps : sps)
                  << " tth=" << tth << " ttdge=" << ttdge << " ttm=" << ttm
                  << " ttd=" << ttd << " tts=" << tts
                  // the node's board and the move, so position features (the POT markers of _pot_shadow.py) can be
                  // computed offline: python-chess square order, bw / bb = White / Black occupancy, tu 1 = White to move
                  << " fr=" << (int)move.from_square << " to=" << (int)move.to_square
                  << " bp=" << cs.pawns << " bn=" << cs.knights << " bbi=" << cs.bishops << " br=" << cs.rooks
                  << " bq=" << cs.queens << " bk=" << cs.kings << " bw=" << cs.occupied_colour[1] << " bb=" << cs.occupied_colour[0]
                  << " tu=" << (int)cs.turn << std::endl;
    }

    // Record a shadow result. minimizer: entered window if shadow < beta, cutoff if shadow <= alpha.
    // maximizer (mirror): entered if shadow > alpha, cutoff if shadow >= beta.
    inline void shadow_record(bool is_lmp, bool minimizer, int shadow, int alpha, int beta,
                              int i, int rd, int hist, const Move &move, const Move &previousMove,
                              const BoardState &cs, int ply, int aow, int bow, int cap, int chk, int ns,
                              uint64_t zob, const BoardState &child_state)
    {
        bool entered = minimizer ? (shadow < beta) : (shadow > alpha);
        bool cut = minimizer ? (shadow <= alpha) : (shadow >= beta);
        if (Config::ENABLE_SHADOW_EVENTS)
            log_shadow_event(is_lmp ? "LMP" : "FUT", entered, cut, i, rd, hist, alpha, beta, shadow,
                             move, previousMove, cs, ply, aow, bow, cap, chk, ns, zob, child_state);
        if (is_lmp)
        {
            g_shadow.lmp_seen++;
            if (entered)
                g_shadow.lmp_enter++;
            if (cut)
                g_shadow.lmp_cut++;
        }
        else
        {
            g_shadow.fut_seen++;
            if (entered)
                g_shadow.fut_enter++;
            if (cut)
                g_shadow.fut_cut++;
        }
    }

    // Record one LMR shadow: `full` is the full-depth, full-window value of a move the search reduced
    // and then dropped. Same bound sense as shadow_record -- the reduction was WRONG when the honest
    // search would have improved the node's bound.
    inline void lmr_shadow_record(bool minimizer, int full, int alpha, int beta, int cur_depth,
                                  int i, int rd, int hist, const Move &move, const Move &previousMove,
                                  const BoardState &cs, int aow, int bow, int cap, int chk, int ns,
                                  uint64_t zob, const BoardState &child_state)
    {
        bool wrong = minimizer ? (full < beta) : (full > alpha);
        if (Config::ENABLE_SHADOW_EVENTS)
            log_shadow_event("LMR", wrong, 0, i, rd, hist, alpha, beta, full,
                             move, previousMove, cs, cur_depth, aow, bow, cap, chk, ns, zob, child_state);
        int lvl = cur_depth < SHADOW_LVL ? (cur_depth < 0 ? 0 : cur_depth) : SHADOW_LVL - 1;
        int side = minimizer ? 1 : 0;
        g_shadow.lmr_seen++;
        g_shadow.lmr_seen_lvl[side][lvl]++;
        if (wrong)
        {
            g_shadow.lmr_wrong++;
            g_shadow.lmr_wrong_lvl[side][lvl]++;
        }
    }

    // Line tracer (diagnostic; test C of the POT due diligence). TRACE_TARGETS names a file of boards, one per line:
    // "k pawns knights bishops rooks queens kings white black turn" (python-chess square order, turn 1 = White to move),
    // each the position after move k of a reference line. It is read at the start of every search. Where a child the
    // search makes equals one of them, one [TRACE] record on stderr says how the move into it was treated: ordering
    // index, remaining depth, prune kind or reduction, re-search. No file = g_trace_on false = no record, no change.
    struct TraceBoard
    {
        uint64_t bb[8];
        bool turn;
        int k;
    };
    std::vector<TraceBoard> g_trace_boards;
    bool g_trace_on = false;
    int g_trace_iter = 0;   // the iterative-deepening depth being searched, for the records
    inline void trace_load()
    {
        g_trace_boards.clear();
        g_trace_on = false;
        const char *path = std::getenv("TRACE_TARGETS");
        if (!path || !*path)
            return;
        FILE *f = std::fopen(path, "r");
        if (!f)
            return;
        TraceBoard t;
        int turn = 0;
        unsigned long long v[8];
        while (std::fscanf(f, "%d %llu %llu %llu %llu %llu %llu %llu %llu %d", &t.k, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &turn) == 10)
        {
            for (int j = 0; j < 8; ++j)
                t.bb[j] = v[j];
            t.turn = turn != 0;
            g_trace_boards.push_back(t);
        }
        std::fclose(f);
        g_trace_on = !g_trace_boards.empty();
    }
    inline int trace_match(const BoardState &s)
    {
        for (const TraceBoard &t : g_trace_boards)
            if (s.turn == t.turn && s.pawns == t.bb[0] && s.knights == t.bb[1] && s.bishops == t.bb[2] && s.rooks == t.bb[3] &&
                s.queens == t.bb[4] && s.kings == t.bb[5] && s.occupied_colour[1] == t.bb[6] && s.occupied_colour[0] == t.bb[7])
                return t.k;
        return -1;
    }
    // One record per visit, printed when the move's handler returns (so after its subtree). kind: first (full window,
    // first move), scout (null window, not reduced), reduced, LMP / HIST / SEE / SEEC / FUT (pruned), tt (cut by the
    // table on arrival), rep (repetition or fifty-move draw).
    struct TraceRec
    {
        int k = -1, ply = 0, dl = 0, i = 0, red = 0, research = 0, tt = 0, ext = 0, alpha = 0, beta = 0, score = 0;
        int nullsrch = 0, inshadow = 0, cap = 0, it = 0;
        bool side_max = false;
        const char *kind = "?";
        ~TraceRec()
        {
            if (k >= 0)
                std::cerr << "[TRACE] k=" << k << " it=" << it << " side=" << (side_max ? "max" : "min") << " ply=" << ply << " dl=" << dl
                          << " rd=" << (dl - ply) << " i=" << i << " kind=" << kind << " red=" << red << " rs=" << research
                          << " tt=" << tt << " ext=" << ext << " cap=" << cap << " ns=" << nullsrch << " sh=" << inshadow
                          << " a=" << alpha << " b=" << beta << " sc=" << score << "\n";
        }
    };

    // Cutoff-calibration logger (diagnostic; ENABLE_CUTCAL_LOG). At each quiet beta-cutoff the labels are
    // known for free: the cutting quiet CUT, the tried-and-failed quiets (searched_quiets) FAILED. Bucket
    // both by their statScore (same sum the shipped statScore-LMR reads) to build P(cut | statScore) and the
    // 0-bucket composition -- does statScore=0 hold a large tried-and-failed population with low P(cut) that
    // malus could separate from never-tried? That is the measure-first gate for reviving gravity/malus.
    struct CutCalProfile
    {
        long cut[SS_BUCKETS] = {}, fail[SS_BUCKETS] = {};
        long tf_cut[4] = {}, tf_fail[4] = {};
    };
    CutCalProfile g_cutcal;
    long g_tf_count[2][64][64] = {}; // per-search tried-and-failed count per (side,from,to); reset each get_engine_move

    // Decoupled cut-rate table (Config::ENABLE_QCUT): gravity-bounded signed history read ONLY by
    // statScore-LMR, never by ordering. Reset per search. qcut_update = the standard gravity form,
    // parameterized bound so QCUT stays independent of the ordering tables' MAX_HISTORY.
    int g_qcut[2][64][64] = {};
    inline void qcut_update(int &h, int delta, int bound)
    {
        if (delta > bound)
            delta = bound;
        else if (delta < -bound)
            delta = -bound;
        int ad = delta < 0 ? -delta : delta;
        h += delta - h * ad / bound;
    }

    inline long cutcal_statscore(const Move &m, const Move &pm, const Move &p2, bool turn, const BoardState &st)
    {
        long s = historyHeuristics[turn][m.from_square][m.to_square];
        if (pm.from_square != pm.to_square)
            s += cmh_get(turn, pm, m, st);
        if (p2.from_square != p2.to_square)
            s += ch2_ref(turn, p2, m, st);
        return s;
    }

    inline void cutcal_record(long statScore, bool cut)
    {
        long idx = statScore / SS_BUCKET_W + SS_HALF;
        if (idx < 0)
            idx = 0;
        else if (idx >= SS_BUCKETS)
            idx = SS_BUCKETS - 1;
        if (cut)
            g_cutcal.cut[idx]++;
        else
            g_cutcal.fail[idx]++;
    }

    inline int lmr_phase_bucket(const BoardState &s)
    {
        int phase = 4 * __builtin_popcountll(s.queens) + 2 * __builtin_popcountll(s.rooks) + __builtin_popcountll(s.bishops | s.knights);
        int phase_score = 128 * (MAX_PHASE - phase) / MAX_PHASE; // 0..128 (higher = less material)
        if (phase_score <= 24)
            return 0; // opening/heavy
        if (phase_score <= 64)
            return 1; // midgame
        if (phase_score <= 96)
            return 2; // endgame
        return 3;     // deep endgame
    }

    inline int lmr_hist_tier(int h)
    {
        if (h <= 0)
            return 0;
        if (h < 4000)
            return 1;
        if (h < 32000)
            return 2;
        return 3;
    }
}

// Record one reduced move: always counts the reduction (denominator); if the
// reduced scout fails low (dropped) records where/how-close/which-kind.
static inline void lmr_profile_event(int depth_limit, int cur_depth, int move_number,
                                     int alpha, int beta, int score, int reduced_depth,
                                     const Move &move, const BoardState &cs, const Move &prevMove,
                                     bool at_minimizer)
{
    int lvl = cur_depth < LP_LVL ? cur_depth : LP_LVL - 1;
    int mv = move_number < LP_MV ? move_number : LP_MV - 1;
    int it = depth_limit < LP_IT ? depth_limit : LP_IT - 1;
    if (lvl < 0)
        lvl = 0;
    if (mv < 0)
        mv = 0;
    if (it < 0)
        it = 0;

    g_lmr.reductions++;
    g_lmr.red_lvl_mv[lvl][mv]++;
    g_lmr.red_it_lvl[it][lvl]++;

    bool research = (score > alpha && score < beta);
    if (research)
        return; // verified at full depth — not a drop

    // The drop/cutoff sense is side-dependent (this engine is non-negamax, with separate
    // minimizer/maximizer). At a MIN node the bound tightened is beta, so score <= alpha
    // drives beta <= alpha = a beta CUTOFF (harmless); the move that merely fails to improve
    // the min is the one at score >= beta. At a MAX node the senses are the other way round.
    // Scoring both sides with the maximizer test counted min-node cutoffs as drops and made
    // the by-level drop-rate alternate ~95%/~8% purely as an artifact.
    bool cutoff = at_minimizer ? (score <= alpha) : (score >= beta);
    if (cutoff)
    {
        g_lmr.failhigh++; // a cutoff, harmless
        return;
    }

    // The reduced move did not improve this node's bound: the DROP case, where a win can be lost.
    g_lmr.faillow++;
    g_lmr.low_lvl_mv[lvl][mv]++;
    g_lmr.low_it_lvl[it][lvl]++;
    g_lmr.red_redux_sum += (depth_limit - reduced_depth);

    int margin = alpha - score; // >= 0; small = near-miss
    if (margin < LP_CLOSE_MARGIN)
    {
        g_lmr.faillow_close++;
        g_lmr.close_lvl_mv[lvl][mv]++;
    }

    g_lmr.low_hist[lmr_hist_tier(historyHeuristics[cs.turn][move.from_square][move.to_square])]++;
    if (beta - alpha > 1)
        g_lmr.low_pv++;
    else
        g_lmr.low_nonpv++;
    if (killerMoves[lvl][0] == move || killerMoves[lvl][1] == move ||
        counterMoves[prevMove.from_square][prevMove.to_square] == move)
        g_lmr.low_killer++;

    uint64_t fb = 1ULL << move.from_square;
    int pt = (cs.pawns & fb) ? 1 : (cs.knights & fb) ? 2
                               : (cs.bishops & fb)   ? 3
                               : (cs.rooks & fb)     ? 4
                               : (cs.queens & fb)    ? 5
                                                     : 6;
    g_lmr.low_piece[pt]++;
    g_lmr.low_phase[lmr_phase_bucket(cs)]++;

    if (cur_depth == 0 && move.from_square == g_profile_bm.from_square && move.to_square == g_profile_bm.to_square)
        g_lmr.bm_dropped++;
}

// History-aware LMR adjustment, in plies, SIGNED:
//   > 0  "reduce-less" — a known-good late quiet (killer/counter, or a real history track record,
//        tier >= 2 == history >= 4000) is searched closer to (never beyond) full depth.
//   < 0  "reduce-more" — a never-cut quiet (tier 0 == history exactly 0 == has never produced a beta
//        cutoff) is pruned harder. This is the EBF-saving half (the Stockfish "history further
//        reduction"); gated separately by HISTORY_LMR_MORE_CAP (0 = reduce-less only).
// Coarse categorical signals only (not absolute thresholds), so it is robust to the unbounded/uneven
// history magnitudes. The caller clamps r to [2, depth_limit] and gates the whole thing on
// Config::ENABLE_HISTORY_LMR so the off-path stays byte-identical.
// Non-counting static eval for the improving heuristic: probe the eval cache, else compute
// placement_and_piece_eval directly WITHOUT incrementing the node counter (so ENABLE_IMPROVING does
// not inflate search-node counts). Only called for non-in-check nodes, so checkmate handling is skipped.
/*
	Eval-cache key, arm-aware. Returns `zobrist` unchanged on the default arm, so arm 0 is byte-identical.

	TWO PROBLEMS, one fix. (1) evalCacheNew is keyed on the zobrist ALONE, validated by a full-key compare,
	and is NEVER cleared for the life of the process (cache_management.h:647-668) -- so two eval arms sharing
	a process would serve each other's values. That cannot happen today because the arm latches once at init
	and every harness forks per arm, which is exactly why it is the kind of invariant that gets broken later
	by a change that looks unrelated. (2) ☠️ generateZobristHash (cache_management.h:370) hashes pieces and
	side-to-move ONLY -- no castling rights, no en passant. That is sound for v1, which reads neither, but v2
	is expected to read the castling rights plumbed in on 2026-09-09, and the moment it does, two genuinely
	different positions collide on a full-key match and return each other's eval. No crash, no warning, just
	position-dependent wrong numbers.

	⚠️ EVAL CACHE ONLY. The search TT and qcache keys are NOT touched: generateZobristHash also drives
	repetition detection via position_count, and its mask is constexpr in the hottest path, so widening it
	would move three subsystems at once. We reuse make_move_cache_key (cache_management.h:758), which the
	movegen cache already uses to mix exactly castling + ep.

	Cost on arm 0: one predicted compare, no hashing.
*/
static constexpr uint64_t EVAL_ARM_SALT = 0x9E3779B97F4A7C15ULL;

static inline uint64_t eval_cache_key(uint64_t zobrist, uint64_t castling_rights, int ep_square)
{
    // ☠️ ARM 2 USES V1's KEY, and the reason is subtler than "it returns v1's value" -- it is that THE
    // EVAL'S GLOBAL SIDE EFFECTS ARE LOAD-BEARING AND A CACHE HIT SKIPS THEM. placement_and_piece_eval_v1
    // republishes the file-scope board state (pawns/occupied/pieceTypeLookUp/attack_bitmasks/square_values
    // ...) every call; get_board_evaluation returns EARLY on a cache hit and never runs it, so downstream
    // readers see the PREVIOUS position's globals. Changing the key changes the hit/miss pattern, which
    // changes WHEN those globals are refreshed, which changes search -- deterministically, with no eval
    // VALUE ever differing. Measured 2026-09-11: arm 2 on the mixed key read 249 / 35,328,099 twice,
    // against baseline 250 / 35,310,778, while _eval_arm_purity.py showed 0/1500 value divergences.
    // ⇒ Any arm that must reproduce v1's BEHAVIOUR must reproduce v1's KEY, not merely v1's value.
    if (__builtin_expect(Config::EVAL_ARM == 0 || Config::EVAL_ARM == 2, 1))
        return zobrist;
    return make_move_cache_key(zobrist, castling_rights, ep_square)
           ^ (EVAL_ARM_SALT * (uint64_t)Config::EVAL_ARM);
}

// ── LAZY EVAL, the search side (Config::LAZY_V2; LazyReq in eval_v2.h) ────────────────────────────────────────────────
// Each eval on the search path records its positional part (full - cheap) by ply, with a key of the position's bitboards; the
// eval of a child reads its parent's record only when that key matches the position one ply back in its own history. A cache hit
// reads the positional part from its eval cache entry. Recorded only while LAZY_V2 is on.
struct LazyPly { uint64_t skey; int pos; };
static LazyPly g_lazy_ply[2048];
long long g_lazy_asks = 0, g_lazy_fires = 0;   // evals computed with a lazy request, and those that returned lazily
long long g_lazy_asks_parent = 0;               // asks with the parent's positional part known
long long g_lazy_site_asks[3] = {0, 0, 0}, g_lazy_site_fires[3] = {0, 0, 0};   // by site: stand-pat, reverse futility, futility
enum { LAZY_SITE_QS = 0, LAZY_SITE_RFP = 1, LAZY_SITE_FUT = 2 };
static int g_lazy_site_id = LAZY_SITE_QS;

static inline uint64_t lazy_skey(const BoardState &s)
{
    uint64_t h = s.pawns * 0x9E3779B97F4A7C15ULL;
    h ^= (s.knights + 0x632BE59BD9B4E019ULL) * 0xC2B2AE3D27D4EB4FULL;  h = (h << 17) | (h >> 47);
    h ^= (s.bishops + 0x85EBCA77C2B2AE63ULL) * 0x165667B19E3779F9ULL; h = (h << 17) | (h >> 47);
    h ^= (s.rooks + 0x27D4EB2F165667C5ULL) * 0x9E3779B97F4A7C15ULL;   h = (h << 17) | (h >> 47);
    h ^= (s.queens + 0x94D049BB133111EBULL) * 0xC2B2AE3D27D4EB4FULL;  h = (h << 17) | (h >> 47);
    h ^= (s.kings + 0xBF58476D1CE4E5B9ULL) * 0x165667B19E3779F9ULL;   h = (h << 17) | (h >> 47);
    h ^= (s.occupied_colour[true] + 0xD6E8FEB86659FD93ULL) * 0x9E3779B97F4A7C15ULL;
    return h ^ (uint64_t)s.turn ^ ((uint64_t)s.castling_rights << 1) ^ ((uint64_t)(s.ep_square + 1) << 9);
}

static inline void lazy_record(const std::vector<BoardState> &h, int pos)
{
    if (pos == LAZY_POS_NA && Config::LAZY_V2_KEEP)
        return;   // LAZY_V2_KEEP: a record is read only when its key matches, so the one already in the slot stays correct
    g_lazy_ply[h.size() & 2047] = LazyPly{lazy_skey(h.back()), pos};
}

static inline int lazy_parent_pos(const std::vector<BoardState> &h)
{
    const size_t n = h.size();
    if (n < 2) return LAZY_POS_NA;
    const LazyPly &pp = g_lazy_ply[(n - 1) & 2047];
    return (pp.pos != LAZY_POS_NA && pp.skey == lazy_skey(h[n - 2])) ? pp.pos : LAZY_POS_NA;
}

// A site that cuts or prunes once the eval reaches `need` (up) or falls to `need` (!up), in the search frame (root side
// positive), lets the eval return its estimate when that clears `need` by the margin. Set immediately before the eval call and
// cleared immediately after, with no return in between. A site that adds a correction to the eval (correction history) reads it
// first and passes `need` minus the correction, so the exit decides on the corrected value and every lazy return cuts.
// LAZY_V2_GATE: true when the move that led to the position at the end of h bars the lazy exit. The tests match the probe's
// split (lazy_probe_move_type): a null move leaves the side to move equal to the position one ply back; a capture removes an
// enemy piece; a promotion (the mover's pawn count drops) is not a capture here.
long long g_lazy_gated = 0;   // asks refused by the gate
long long g_lazy_nocut = 0;   // lazy returns the site then did not cut or prune with; must stay 0
static inline bool lazy_gated(const std::vector<BoardState> &h)
{
    const size_t n = h.size();
    if (n < 2) return false;
    const BoardState &p = h[n - 2], &c = h[n - 1];
    if (p.turn == c.turn) return Config::LAZY_V2_GATE & 2;
    if (!(Config::LAZY_V2_GATE & 1)) return false;
    const bool m = p.turn;   // the side that moved
    if (!(p.occupied_colour[!m] & ~c.occupied_colour[!m])) return false;
    return __builtin_popcountll(c.pawns & c.occupied_colour[m]) >= __builtin_popcountll(p.pawns & p.occupied_colour[m]);
}

static inline void lazy_request(bool up, int need, int site)
{
    const bool flip = Config::side_to_play;   // the search frame is the Black-positive eval negated when the root side is White
    g_lazy_req.active = true;
    g_lazy_req.above = (up != flip);
    g_lazy_req.bound = flip ? -need : need;
    g_lazy_req.scale = site == LAZY_SITE_QS ? Config::LAZY_V2_S_QS : site == LAZY_SITE_RFP ? Config::LAZY_V2_S_RFP : Config::LAZY_V2_S_FUT;
    g_lazy_site_id = site;
    g_lazy_fired = false;   // so the site can tell afterwards whether this eval returned lazily (a cache hit or a gated ask does not set it)
}

static inline void lazy_request_end()
{
    g_lazy_req.active = false;
}

#ifdef LAZY_PROBE
// LAZY EVAL PROBE, the search side (diagnostic build only; see LazyProbe in eval_v2.h and dev_notes/archive/speed/LAZY-EVAL-RESEARCH-
// 2026-10-30.md). A static-eval site sets g_lazy_site before asking for an eval; the eval's cache-miss path calls lazy_probe_log,
// which writes a sampled CSV row: the site and its window in the search frame (root side positive), the eval's stages
// (Black-positive) and the guard features. A cache hit is not logged: it costs nothing, so a lazy exit cannot save anything there.
// Env: LAZY_PROBE_OUT = output path (unset = no log) · LAZY_PROBE_EVERY = keep 1 position in N by zobrist (default 8).
struct LazySite { int site, alpha, beta, depth_left, margin; bool maximizing; };
enum { LZ_OTHER = 0, LZ_QS = 1, LZ_QHORIZON = 2, LZ_RFP = 3, LZ_FUTILITY = 4, LZ_IMPROVING = 5 };
static LazySite g_lazy_site{LZ_OTHER, 0, 0, 0, 0, false};
static FILE *g_lazy_out = nullptr;
static bool g_lazy_init = false;
static unsigned g_lazy_every = 8;
#define LAZY_SITE(s, a, b, d, mg, mx) (g_lazy_site = LazySite{(s), (a), (b), (d), (mg), (mx)})
#define LAZY_SITE_END() (g_lazy_site.site = LZ_OTHER)

// Step 0b, the parent's positional part (IvanHoe's estimate: this position's cheap part + its parent's full - cheap). Every eval
// call records its positional part per ply, cache hits included (looked up in a side table filled by the misses), with a key of the
// position's bitboards; a child reads its parent's record only when that key matches the position one ply back in its history.
static constexpr int LZ_SIDE_BITS = 22;
static constexpr int LZ_NA = -999999999;
struct LzSide { uint64_t key; int pos; };
struct LzPly { uint64_t skey; int pos; };
static LzSide g_lz_side[1 << LZ_SIDE_BITS];
static LzPly g_lz_ply[2048];

static inline uint64_t lz_skey(const BoardState &s)
{
    return lazy_skey(s);
}

static inline int lz_parent_pos(const std::vector<BoardState> &h)
{
    const size_t n = h.size();
    if (n < 2) return LZ_NA;
    const LzPly &pp = g_lz_ply[(n - 1) & 2047];
    return (pp.pos != LZ_NA && pp.skey == lz_skey(h[n - 2])) ? pp.pos : LZ_NA;
}

// A cache hit: no eval body ran, so take the positional part from the side table (LZ_NA if it was overwritten). With
// LAZY_V2_KEEP an unknown value leaves the slot's older record in place, as the search side does.
static void lazy_probe_hit(const std::vector<BoardState> &h, uint64_t ckey)
{
    const LzSide &e = g_lz_side[(ckey * 0x9E3779B97F4A7C15ULL) >> (64 - LZ_SIDE_BITS)];
    if (e.key != ckey && Config::LAZY_V2_KEEP) return;
    g_lz_ply[h.size() & 2047] = LzPly{lz_skey(h.back()), e.key == ckey ? e.pos : LZ_NA};
}

// The move that led to the position at the end of h, for the context split (11-08): -1 root, 0 quiet piece move, 1 pawn move,
// 2 pawn push to the 6th / 7th rank, 3 king move or castling, 4 pawn captured, 5 piece captured, 6 promotion, 7 null move (the
// side to move flipped in place, so it matches the position one ply back). *kz = a capture within 2 squares of either king.
static int lazy_probe_move_type(const std::vector<BoardState> &h, int *kz)
{
    *kz = 0;
    const size_t n = h.size();
    if (n < 2) return -1;
    const BoardState &p = h[n - 2], &c = h[n - 1];
    if (p.turn == c.turn) return 7;
    const bool m = p.turn;   // the side that moved
    const uint64_t victim = p.occupied_colour[!m] & ~c.occupied_colour[!m];
    const uint64_t my_pawns_p = p.pawns & p.occupied_colour[m], my_pawns_c = c.pawns & c.occupied_colour[m];
    if (__builtin_popcountll(my_pawns_c) < __builtin_popcountll(my_pawns_p))   // the mover's own pawns vanish only by promoting
        return 6;
    if (victim)
    {
        const int vs = __builtin_ctzll(victim);
        const uint64_t ks = c.kings;
        for (uint64_t k = ks; k; k &= k - 1)
        {
            const int s = __builtin_ctzll(k);
            const int df = (s & 7) - (vs & 7), dr = (s >> 3) - (vs >> 3);
            if (df >= -2 && df <= 2 && dr >= -2 && dr <= 2) *kz = 1;
        }
        return (p.pawns & victim) ? 4 : 5;
    }
    if ((p.kings & p.occupied_colour[m]) != (c.kings & c.occupied_colour[m])) return 3;
    const uint64_t pushed = my_pawns_c & ~my_pawns_p;
    if (pushed) return (pushed & (m ? 0x00FFFF0000000000ULL : 0x0000000000FFFF00ULL)) ? 2 : 1;
    return 0;
}

static void lazy_probe_log(const std::vector<BoardState> &h, uint64_t zobrist, uint64_t ckey, int ply, int ret)
{
    LazyProbe &p = g_lazy_probe;
    if (!p.fresh) return;
    p.fresh = false;
    const int pos = p.special ? LZ_NA : p.total - p.cheap;   // Black-positive
    g_lz_side[(ckey * 0x9E3779B97F4A7C15ULL) >> (64 - LZ_SIDE_BITS)] = LzSide{ckey, pos};
    const int parent_pos = lz_parent_pos(h);
    if (pos != LZ_NA || !Config::LAZY_V2_KEEP)
        g_lz_ply[h.size() & 2047] = LzPly{lz_skey(h.back()), pos};
    int kz = 0;
    const int mv = lazy_probe_move_type(h, &kz);
    if (!g_lazy_init)
    {
        g_lazy_init = true;
        if (const char *e = std::getenv("LAZY_PROBE_EVERY")) g_lazy_every = (unsigned)std::max(1, std::atoi(e));
        const char *path = std::getenv("LAZY_PROBE_OUT");
        if (path && *path && (g_lazy_out = std::fopen(path, "w")))
            std::fputs("site,max,alpha,beta,depth_left,margin,stp,ply,ret,special,cheap,mob,space,threats,ks,pawns,passers,rookfile,"
                       "placement,c3,px,tempo,win,total,npm_w,npm_b,mat_w,mat_b,phase,ksu_w,ksu_b,q_w,q_b,minors_w,minors_b,"
                       "rooks_w,rooks_b,pawns_w,pawns_b,advp_w,advp_b,near_wk,near_bk,turn,parent_pos,mv,kz\n", g_lazy_out);
    }
    if (!g_lazy_out || ((zobrist * 0x9E3779B97F4A7C15ULL) >> 40) % g_lazy_every != 0) return;
    const LazySite &s = g_lazy_site;
    std::fprintf(g_lazy_out, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,"
                             "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
                 s.site, (int)s.maximizing, s.alpha, s.beta, s.depth_left, s.margin, (int)Config::side_to_play, ply, ret, p.special,
                 p.cheap, p.mob, p.space, p.threats, p.ks, p.pawns, p.passers, p.rookfile, p.placement, p.c3, p.px, p.tempo, p.win,
                 p.total, p.npm_w, p.npm_b, p.mat_w, p.mat_b, p.phase256, p.ksu_w, p.ksu_b, p.q_w, p.q_b, p.minors_w, p.minors_b,
                 p.rooks_w, p.rooks_b, p.pawns_w, p.pawns_b, p.advp_w, p.advp_b, p.near_wk, p.near_bk, (int)p.turn, parent_pos, mv, kz);
}
#else
#define LAZY_SITE(s, a, b, d, mg, mx) ((void)0)
#define LAZY_SITE_END() ((void)0)
#endif

inline int static_eval_for_improving(std::vector<BoardState> &state_history, uint64_t zobrist)
{
    BoardState cs = state_history.back();
    // Cheap surrogate (material + PST): improving needs only the trend SIGN, not an accurate value, so skip
    // the full eval's expensive machinery. Does NOT touch the full eval cache -- mixing full and cheap values
    // across the two compared plies would corrupt the trend, so the cheap path is self-contained.
    if (Config::IMPROVING_CHEAP)
    {
        int total = cheap_eval(cs.pawns, cs.knights, cs.bishops, cs.rooks, cs.queens, cs.kings,
                               cs.occupied_colour[true], cs.occupied_colour[false]);
        if (Config::side_to_play)
            total = -total;
        return total;
    }
    int cached;
    if (accessCacheNew(eval_cache_key(zobrist, cs.castling_rights, cs.ep_square), cached))
    {
#ifdef LAZY_PROBE
        lazy_probe_hit(state_history, eval_cache_key(zobrist, cs.castling_rights, cs.ep_square));
#endif
        // EVAL_CACHE_FORM 1/2 (v2): the cache holds the fixed Black-positive value (see get_board_evaluation).
        if (Config::EVAL_ARM == 1 && Config::EVAL_CACHE_FORM != 0 && Config::side_to_play)
            return -cached;
        return cached;
    }
    int moveNum = static_cast<int>(state_history.size());
    int total = placement_and_piece_eval(moveNum, cs.turn, cs.pawns, cs.knights, cs.bishops, cs.rooks,
                                         cs.queens, cs.kings, cs.occupied_colour[true], cs.occupied_colour[false], cs.occupied,
                                         cs.castling_rights);
    // Match get_board_evaluation's Config::side_to_play flip so this (miss) path agrees in sign with
    // the cache-hit path above, which returns the already-flipped stored value. Without this the
    // improving comparison mixes flipped and unflipped evals when side_to_play is true.
    if (Config::side_to_play)
        total = -total;
#ifdef LAZY_PROBE
    LAZY_SITE(LZ_IMPROVING, 0, 0, 0, 0, false);
    lazy_probe_log(state_history, zobrist, eval_cache_key(zobrist, cs.castling_rights, cs.ep_square), moveNum, total);
    LAZY_SITE_END();
#endif
    return total;
}

// Eval-mode dispatch for the quiescent decision sites (futility, qsearch stand-pat/horizon).
// mode 0 = full get_board_evaluation (byte-identical); 1 = cheap (material+PST surrogate); 2 = light
// (full eval minus the heavy dynamic terms, uncached via g_eval_light). Default mode 0 everywhere.
inline int eval_by_mode(int mode, std::vector<BoardState> &state_history, uint64_t zobrist, int &num_iterations)
{
    if (mode == 1)
    {
        BoardState cs = state_history.back();
        int t = cheap_eval(cs.pawns, cs.knights, cs.bishops, cs.rooks, cs.queens, cs.kings,
                           cs.occupied_colour[true], cs.occupied_colour[false]);
        return Config::side_to_play ? -t : t;
    }
    if (mode == 2)
    {
        g_eval_light = true;
        int t = get_board_evaluation(state_history, zobrist, num_iterations);
        g_eval_light = false;
        return t;
    }
    return get_board_evaluation(state_history, zobrist, num_iterations);
}

// A quiet's summed history: the butterfly entry and the 1-ply and 2-ply continuation entries, with the weights the
// reduction's statScore gives them (history_lmr_delta below adds the same three, then its own extra terms and offset).
// HIST_PRUNE_FORM 1 keys history pruning and the LMP history exemption on it.
inline long quiet_history_sum(const Move &move, const Move &previousMove, const BoardState &cs, int ply)
{
    long s = (long)Config::STATSCORE_MAIN_W * historyHeuristics[cs.turn][move.from_square][move.to_square];
    if (previousMove.from_square != previousMove.to_square)
        s += (long)Config::STATSCORE_CONT1_W * cmh_get(cs.turn, previousMove, move, cs);
    if (Config::CONT_FORM)
        s += (long)Config::STATSCORE_CONT2_W * cf_ply(cs.turn, ply, 2, pcont_ent_key(move, cs));
    else if (ply >= 2)
    {
        const Move p2 = g_searchStack[ply - 2];
        if (p2.from_square != p2.to_square)
            s += (long)Config::STATSCORE_CONT2_W * ch2_ref(cs.turn, p2, move, cs);
    }
    return s;
}

inline int history_lmr_delta(const Move &move, const Move &previousMove, const BoardState &cs, int ply, int *frac1024 = nullptr)
{
    // frac1024 (LMR_FRAC): when given, the statScore path also writes the same delta in 1/1024 ply, unrounded; the tiered
    // path leaves it untouched (its delta is whole plies by construction).
    // Continuous statScore channel: a graded, two-sided generalization of the tiered logic below. Sum the
    // history tables into one statScore and map it smoothly to a signed reduction delta (positive =
    // reduce-less, negative = reduce-more). Env-gated; off = the tiered path runs unchanged (byte-identical).
    if (Config::ENABLE_STATSCORE_LMR)
    {
        long statScore = (long)Config::STATSCORE_MAIN_W * historyHeuristics[cs.turn][move.from_square][move.to_square];
        if (previousMove.from_square != previousMove.to_square)
            statScore += (long)Config::STATSCORE_CONT1_W *
                         cmh_get(cs.turn, previousMove, move, cs);
        if (Config::CONT_FORM)
            statScore += (long)Config::STATSCORE_CONT2_W * cf_ply(cs.turn, ply, 2, pcont_ent_key(move, cs));
        else if (ply >= 2)
        {
            Move p2 = g_searchStack[ply - 2];
            if (p2.from_square != p2.to_square)
                statScore += (long)Config::STATSCORE_CONT2_W *
                             ch2_ref(cs.turn, p2, move, cs);
        }
        if (Config::ENABLE_QCUT)
            statScore += (long)Config::QCUT_LAMBDA * g_qcut[cs.turn][move.from_square][move.to_square] / 256;
        if (Config::ENABLE_STATSCORE_PROFILE)
            statscore_profile_record(statScore);
        int delta = (int)((statScore - Config::STATSCORE_OFFSET) / Config::STATSCORE_DIVISOR);
        // Structural overlay (independent knob): a killer at this ply or the counter to the previous move
        // gets extra reduce-less on top of the continuous delta. 0 = pure-continuous.
        const bool structural = Config::STATSCORE_KILLER_BONUS > 0 &&
                                (killerMoves[ply][0] == move || killerMoves[ply][1] == move ||
                                 counterMoves[previousMove.from_square][previousMove.to_square] == move);
        if (structural)
            delta += Config::STATSCORE_KILLER_BONUS;
        if (frac1024 != nullptr)
        {
            long f = (statScore - Config::STATSCORE_OFFSET) * 1024 / Config::STATSCORE_DIVISOR;
            if (structural)
                f += 1024L * Config::STATSCORE_KILLER_BONUS;
            *frac1024 = static_cast<int>(std::clamp(f, -1024L * Config::STATSCORE_CLAMP, 1024L * Config::STATSCORE_CLAMP));
        }
        return std::clamp(delta, -Config::STATSCORE_CLAMP, Config::STATSCORE_CLAMP);
    }

    int tier = lmr_hist_tier(historyHeuristics[cs.turn][move.from_square][move.to_square]);

    int reduce_less = 0;
    // A killer at this ply, or the counter to the previous move: an empirically cutoff-causing quiet.
    if (killerMoves[ply][0] == move || killerMoves[ply][1] == move ||
        counterMoves[previousMove.from_square][previousMove.to_square] == move)
        reduce_less += 1;
    // A real history track record (not a one-off).
    if (tier >= 2)
        reduce_less += 1;

    if (reduce_less > 0)
        return std::min(reduce_less, Config::HISTORY_LMR_CAP);

    // No positive signal: a never-cut quiet (history == 0) is reduced more -- UNLESS continuation
    // history says it's a contextually-good reply to previousMove (a strong 1-ply continuation score),
    // in which case we cancel the extra reduction (back to base, never deeper). Env-gated, default off.
    if (tier == 0)
    {
        if (Config::ENABLE_CONT_HIST && previousMove.from_square != previousMove.to_square &&
            cmh_get(cs.turn, previousMove, move, cs) >= Config::CONT_HIST_LMR_THRESH)
            return 0;
        // A strong 2-ply continuation (move 2 plies back x this move) also rescues a tier-0 quiet
        // from reduce-more. Gated; reuses the 1-ply threshold.
        if (Config::ENABLE_CONT_HIST_2PLY && ply >= 2)
        {
            Move p2 = g_searchStack[ply - 2];
            if (p2.from_square != p2.to_square &&
                ch2_ref(cs.turn, p2, move, cs) >= Config::CONT_HIST_LMR_THRESH)
                return 0;
        }
        return -Config::HISTORY_LMR_MORE_CAP;
    }

    return 0;
}

// Dump the cumulative profile to stderr (kept off the captured stdout). Compact;
// read the LAST position's dump for the whole-suite picture.
static void lmr_profile_dump()
{
    std::cerr << "\n===== LMR-miss profile (cumulative) =====\n";
    std::cerr << "reductions=" << g_lmr.reductions
              << "  fail-low(drop)=" << g_lmr.faillow
              << "  near-miss(<1p)=" << g_lmr.faillow_close
              << "  fail-high(cut)=" << g_lmr.failhigh;
    if (g_lmr.reductions)
        std::cerr << "  drop-rate=" << (100.0 * g_lmr.faillow / g_lmr.reductions) << "%";
    if (g_lmr.faillow)
        std::cerr << "  avg-reduction-when-dropped=" << (double)g_lmr.red_redux_sum / g_lmr.faillow << " ply";
    std::cerr << "\n";

    std::cerr << "drop-rate by tree-level (cur_depth): level reductions faillow near rate%\n";
    for (int l = 0; l < LP_LVL; ++l)
    {
        long r = 0, f = 0, c = 0;
        for (int m = 0; m < LP_MV; ++m)
        {
            r += g_lmr.red_lvl_mv[l][m];
            f += g_lmr.low_lvl_mv[l][m];
            c += g_lmr.close_lvl_mv[l][m];
        }
        if (r)
            std::cerr << "  L" << l << ": " << r << " " << f << " " << c
                      << " " << (100.0 * f / r) << "%\n";
    }

    std::cerr << "drop-rate by move-number: movenum reductions faillow near rate%\n";
    for (int m = 0; m < LP_MV; ++m)
    {
        long r = 0, f = 0, c = 0;
        for (int l = 0; l < LP_LVL; ++l)
        {
            r += g_lmr.red_lvl_mv[l][m];
            f += g_lmr.low_lvl_mv[l][m];
            c += g_lmr.close_lvl_mv[l][m];
        }
        if (r)
            std::cerr << "  #" << m << ": " << r << " " << f << " " << c
                      << " " << (100.0 * f / r) << "%\n";
    }

    std::cerr << "fail-low by ID-iteration (depth_limit): iter faillow / reductions\n";
    for (int i = 0; i < LP_IT; ++i)
    {
        long r = 0, f = 0;
        for (int l = 0; l < LP_LVL; ++l)
        {
            r += g_lmr.red_it_lvl[i][l];
            f += g_lmr.low_it_lvl[i][l];
        }
        if (r)
            std::cerr << "  d" << i << ": " << f << " / " << r << "\n";
    }

    std::cerr << "dropped-move history tier:  <=0:" << g_lmr.low_hist[0]
              << "  <4k:" << g_lmr.low_hist[1]
              << "  <32k:" << g_lmr.low_hist[2]
              << "  >=32k:" << g_lmr.low_hist[3] << "\n";
    std::cerr << "dropped at PV-node:" << g_lmr.low_pv << "  scout-node:" << g_lmr.low_nonpv
              << "  killer/counter:" << g_lmr.low_killer << "\n";
    std::cerr << "dropped piece (P/N/B/R/Q/K): " << g_lmr.low_piece[1] << "/" << g_lmr.low_piece[2]
              << "/" << g_lmr.low_piece[3] << "/" << g_lmr.low_piece[4] << "/"
              << g_lmr.low_piece[5] << "/" << g_lmr.low_piece[6] << "\n";
    std::cerr << "dropped phase (open/mid/end/deep): " << g_lmr.low_phase[0] << "/" << g_lmr.low_phase[1]
              << "/" << g_lmr.low_phase[2] << "/" << g_lmr.low_phase[3] << "\n";
    if (g_profile_bm.from_square != 255)
        std::cerr << "PROFILE_BM dropped at top level: " << g_lmr.bm_dropped << " time(s)\n";
    std::cerr << "=========================================\n";
}

// Dump the statScore distribution (diagnostic; gated on ENABLE_STATSCORE_PROFILE). Read the median (P50)
// as STATSCORE_OFFSET and DIVISOR ~= round((P97.5 - P2.5)/2 / 1.5) to seed the continuous channel.
static void statscore_profile_dump()
{
    std::cerr << "\n===== statScore profile =====\n";
    std::cerr << "n=" << g_ss.n;
    if (g_ss.n)
    {
        std::cerr << "  mean=" << (double)g_ss.sum / g_ss.n
                  << "  min=" << g_ss.minv << "  max=" << g_ss.maxv
                  << "  P2.5=" << statscore_percentile(0.025)
                  << "  P50=" << statscore_percentile(0.5)
                  << "  P97.5=" << statscore_percentile(0.975)
                  << "  clamped(lo/hi)=" << g_ss.clamped_lo << "/" << g_ss.clamped_hi;
        long p50 = statscore_percentile(0.5);
        long spread = (statscore_percentile(0.975) - statscore_percentile(0.025)) / 2;
        std::cerr << "\nsuggest: STATSCORE_OFFSET=" << p50
                  << " STATSCORE_DIVISOR=" << (long)(spread / 1.5 + 0.5);
    }
    std::cerr << "\n=============================\n";
}

// Dump per-mechanism wrong-prune rates (diagnostic; gated on ENABLE_PRUNE_SHADOW). "enter%" = fraction of
// sampled pruned moves that would have entered the node window; "cut%" = fraction that would have cut.
static void shadow_profile_dump()
{
    std::cerr << "\n===== prune-shadow wrong-prune rates (1/" << Config::SHADOW_N << " sampled) =====\n";
    if (g_shadow.lmp_seen)
        std::cerr << "LMP:      sampled=" << g_shadow.lmp_seen
                  << "  enter=" << g_shadow.lmp_enter << " (" << (100.0 * g_shadow.lmp_enter / g_shadow.lmp_seen) << "%)"
                  << "  cut=" << g_shadow.lmp_cut << " (" << (100.0 * g_shadow.lmp_cut / g_shadow.lmp_seen) << "%)\n";
    if (g_shadow.fut_seen)
        std::cerr << "Futility: sampled=" << g_shadow.fut_seen
                  << "  enter=" << g_shadow.fut_enter << " (" << (100.0 * g_shadow.fut_enter / g_shadow.fut_seen) << "%)"
                  << "  cut=" << g_shadow.fut_cut << " (" << (100.0 * g_shadow.fut_cut / g_shadow.fut_seen) << "%)\n";
    if (g_shadow.lmr_seen)
    {
        std::cerr << "LMR-drop: sampled=" << g_shadow.lmr_seen
                  << "  wrong=" << g_shadow.lmr_wrong
                  << " (" << (100.0 * g_shadow.lmr_wrong / g_shadow.lmr_seen) << "%)\n";
        std::cerr << "  by tree-level (cur_depth) x node type: level  MAX(sampled wrong rate%)  MIN(sampled wrong rate%)\n";
        for (int l = 0; l < SHADOW_LVL; ++l)
        {
            long smax = g_shadow.lmr_seen_lvl[0][l], wmax = g_shadow.lmr_wrong_lvl[0][l];
            long smin = g_shadow.lmr_seen_lvl[1][l], wmin = g_shadow.lmr_wrong_lvl[1][l];
            if (!smax && !smin)
                continue;
            std::cerr << "    L" << l << ":  max " << smax << " " << wmax << " "
                      << (smax ? 100.0 * wmax / smax : 0.0) << "%   min " << smin << " " << wmin << " "
                      << (smin ? 100.0 * wmin / smin : 0.0) << "%\n";
        }
    }
    std::cerr << "=========================================================\n";
}

// Dump the reliability curve P(cut | statScore) + the 0-bucket composition (diagnostic; ENABLE_CUTCAL_LOG).
// If the [0,1024) band holds a large low-P(cut) fail population, malus (which would push those repeated
// failures negative) has calibration information the current non-negative history cannot express.
static void cutcal_profile_dump()
{
    long tc = 0, tf = 0;
    for (int b = 0; b < SS_BUCKETS; ++b)
    {
        tc += g_cutcal.cut[b];
        tf += g_cutcal.fail[b];
    }
    long n = tc + tf;
    std::cerr << "\n===== cutoff-calibration  P(cut | statScore) =====\n";
    std::cerr << "samples=" << n << "  cut=" << tc << "  fail=" << tf
              << "  overall_P(cut)=" << (n ? (double)tc / n : 0.0) << "\n";
    const long thr[6] = {0, 1024, 2048, 4096, 8192, 16384};
    long bcut[6] = {}, bfail[6] = {}, negc = 0, negf = 0;
    for (int b = 0; b < SS_BUCKETS; ++b)
    {
        long edge = (long)(b - SS_HALF) * SS_BUCKET_W;
        if (edge < 0)
        {
            negc += g_cutcal.cut[b];
            negf += g_cutcal.fail[b];
            continue;
        }
        int band = 0;
        for (int k = 0; k < 6; ++k)
            if (edge >= thr[k])
                band = k;
        bcut[band] += g_cutcal.cut[b];
        bfail[band] += g_cutcal.fail[b];
    }
    if (negc + negf)
        std::cerr << "  statScore<0      : n=" << (negc + negf) << "  P(cut)=" << (double)negc / (negc + negf) << "\n";
    for (int k = 0; k < 6; ++k)
    {
        long bn = bcut[k] + bfail[k];
        if (bn)
            std::cerr << "  statScore>=" << thr[k] << "\t: n=" << bn << "  P(cut)=" << (double)bcut[k] / bn << "\n";
    }
    long zc = g_cutcal.cut[SS_HALF], zf = g_cutcal.fail[SS_HALF];
    std::cerr << "0-bucket [0,1024): cut=" << zc << " fail=" << zf
              << "  P(cut)=" << ((zc + zf) ? (double)zc / (zc + zf) : 0.0)
              << "   (this fail count = tried-and-failed reading ~0 = malus's target; "
              << (tf ? 100.0 * zf / tf : 0.0) << "% of ALL fails)\n";
    std::cerr << "0-bucket split by tried-fail count -- the malus test (does more-failed => lower P(cut)?):\n";
    for (int t = 0; t < 4; ++t)
    {
        long bn = g_cutcal.tf_cut[t] + g_cutcal.tf_fail[t];
        if (bn)
            std::cerr << "  tf=" << t << (t == 3 ? "+" : "") << "\t: n=" << bn
                      << "  P(cut)=" << (double)g_cutcal.tf_cut[t] / bn << "\n";
    }
    std::cerr << "=================================================\n";
}

void initialize_engine(std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count, uint64_t pawns, uint64_t knights, uint64_t bishops, uint64_t rooks, uint64_t queens, uint64_t kings, uint64_t occupied, uint64_t occupied_white, uint64_t occupied_black, uint64_t promoted, uint64_t castling_rights, int ep_square, int halfmove_clock, int fullmove_number, bool turn, bool side_to_play)
{

    BoardState initialState(
        pawns,
        knights,
        bishops,
        rooks,
        queens,
        kings,
        occupied_white,
        occupied_black,
        occupied,
        promoted,
        turn,
        castling_rights,
        ep_square,
        halfmove_clock,
        fullmove_number);

    state_history.push_back(initialState);

    uint64_t zobrist = generateZobristHash(initialState.pawns, initialState.knights, initialState.bishops, initialState.rooks, initialState.queens, initialState.kings, initialState.occupied_colour[true], initialState.occupied_colour[false], initialState.turn);
    position_count[repetition_key(zobrist, castling_rights, ep_square)]++;

    Config::side_to_play = side_to_play;

    // Load search-ablation toggles from the environment once per process (a fresh
    // ChessAI is built per position in the test harness, so guard against repeating
    // the parse/echo). Echo to stderr so the captured stdout stays clean for parsing.
    static bool toggles_loaded = false;
    if (!toggles_loaded)
    {
        Config::ENABLE_LMR = env_flag("ENABLE_LMR", true);
        Config::ENABLE_FUTILITY = env_flag("ENABLE_FUTILITY", true);
        Config::FUTILITY_MARGIN_SCALE = env_int("FUTILITY_MARGIN_SCALE", Config::FUTILITY_MARGIN_SCALE);
        for (int i = 0; i < 4; ++i)
            FUTILITY_MARGINS_EFF[i] = (FUTILITY_MARGINS[i] * Config::FUTILITY_MARGIN_SCALE) / 100;
        Config::LMR_SHAPE = env_int("LMR_SHAPE", Config::LMR_SHAPE);
        Config::LMR_PRODUCT_K = env_int("LMR_PRODUCT_K", Config::LMR_PRODUCT_K);
        Config::LMR_PRODUCT_DIV = env_int("LMR_PRODUCT_DIV", Config::LMR_PRODUCT_DIV);
        {
            // reductions[i] = (K/100) * ln(i); the schedule is the product of the two, divided down.
            // Index 0 and 1 give ln <= 0, so the first moves and the horizon reduce by nothing.
            double reductions[64];
            for (int i = 0; i < 64; ++i)
                reductions[i] = (i < 2) ? 0.0 : (Config::LMR_PRODUCT_K / 100.0) * std::log((double)i);
            int div = std::max(1, Config::LMR_PRODUCT_DIV);
            for (int d = 0; d < 64; ++d)
                for (int m = 0; m < 64; ++m)
                    LMR_PRODUCT_RED[d][m] = (int)((reductions[d] * reductions[m]) / div);
        }
        Config::ENABLE_RAZORING = env_flag("ENABLE_RAZORING", true);
        Config::ROOT_RAZOR_CONTINUE = env_flag("ROOT_RAZOR_CONTINUE", false);
        Config::RAZOR_BASE_FIRST = env_int("RAZOR_BASE_FIRST", Config::RAZOR_BASE_FIRST);
        Config::RAZOR_FLOOR_FIRST = env_int("RAZOR_FLOOR_FIRST", Config::RAZOR_FLOOR_FIRST);
        Config::RAZOR_BASE = env_int("RAZOR_BASE", Config::RAZOR_BASE);
        Config::RAZOR_FLOOR = env_int("RAZOR_FLOOR", Config::RAZOR_FLOOR);
        Config::RAZOR_DECAY_PCT = env_int("RAZOR_DECAY_PCT", Config::RAZOR_DECAY_PCT);
        Config::RESIGN_THRESHOLD = env_int("RESIGN_THRESHOLD", Config::RESIGN_THRESHOLD);
        Config::ENABLE_TT_STORE_DRAW = env_flag("ENABLE_TT_STORE_DRAW", false);
        Config::ENABLE_NULLMOVE = env_flag("ENABLE_NULLMOVE", true);
        Config::NULLMOVE_PROGRESSIVE = env_flag("NULLMOVE_PROGRESSIVE", Config::NULLMOVE_PROGRESSIVE);
        Config::NULLMOVE_EXTRA = env_int("NULLMOVE_EXTRA", Config::NULLMOVE_EXTRA);
        Config::ENABLE_QDELTA = env_flag("ENABLE_QDELTA", true);
        Config::ENABLE_QUIET_PROBE = env_flag("ENABLE_QUIET_PROBE", false);
        Config::ENABLE_QSTANDPAT_SEED = env_flag("ENABLE_QSTANDPAT_SEED", false);
        Config::ENABLE_TT_FLAG_FIX = env_flag("ENABLE_TT_FLAG_FIX", false);
        Config::ENABLE_NULL_MATE_CLAMP = env_flag("ENABLE_NULL_MATE_CLAMP", false);
        Config::DELTA_MARGIN = env_int("DELTA_MARGIN", Config::DELTA_MARGIN);
        Config::MAX_QDEPTH = env_int("MAX_QDEPTH", Config::MAX_QDEPTH);
        Config::LMR_PROFILE = env_flag("LMR_PROFILE", false);
        Config::LMR_REM_FLOOR_PCT = env_int("LMR_REM_FLOOR_PCT", Config::LMR_REM_FLOOR_PCT);
        Config::LMR_MIN_REM = env_int("LMR_MIN_REM", Config::LMR_MIN_REM);
        Config::ENABLE_LMR_REMDEPTH = env_flag("ENABLE_LMR_REMDEPTH", Config::ENABLE_LMR_REMDEPTH);
        Config::LMR_REMDEPTH_SCALE = env_int("LMR_REMDEPTH_SCALE", Config::LMR_REMDEPTH_SCALE);
        Config::PROTECT_KILLERS = env_flag("PROTECT_KILLERS", Config::PROTECT_KILLERS);
        Config::PROTECT_PV = env_flag("PROTECT_PV", Config::PROTECT_PV);
        Config::PROTECT_MAX_IDX = env_int("PROTECT_MAX_IDX", Config::PROTECT_MAX_IDX);
        Config::PROTECT_TT_DEPTH = env_flag("PROTECT_TT_DEPTH", Config::PROTECT_TT_DEPTH);
        Config::ENABLE_LMR_COUNTERS = env_flag("ENABLE_LMR_COUNTERS", Config::ENABLE_LMR_COUNTERS);
        Config::TT_GUARD_DEPTH_MARGIN = env_int("TT_GUARD_DEPTH_MARGIN", Config::TT_GUARD_DEPTH_MARGIN);
        // History-aware LMR (default off = byte-identical). CAP = plies removed for good quiets;
        // MORE_CAP = plies added for never-cut quiets (0 = reduce-less only, the prior behavior).
        Config::ENABLE_HISTORY_LMR = env_flag("ENABLE_HISTORY_LMR", Config::ENABLE_HISTORY_LMR);
        Config::HISTORY_LMR_CAP = env_int("HISTORY_LMR_CAP", Config::HISTORY_LMR_CAP);
        Config::HISTORY_LMR_MORE_CAP = env_int("HISTORY_LMR_MORE_CAP", Config::HISTORY_LMR_MORE_CAP);
        Config::HISTORY_LMR_SCALE = env_int("HISTORY_LMR_SCALE", Config::HISTORY_LMR_SCALE);
        Config::HISTORY_LMR_SCALE_CAP = env_int("HISTORY_LMR_SCALE_CAP", Config::HISTORY_LMR_SCALE_CAP);
        // Continuous statScore-LMR (default off = byte-identical; the tiered path above runs unchanged).
        Config::ENABLE_STATSCORE_LMR = env_flag("ENABLE_STATSCORE_LMR", Config::ENABLE_STATSCORE_LMR);
        Config::STATSCORE_OFFSET = env_int("STATSCORE_OFFSET", Config::STATSCORE_OFFSET);
        Config::STATSCORE_DIVISOR = env_int("STATSCORE_DIVISOR", Config::STATSCORE_DIVISOR);
        if (Config::STATSCORE_DIVISOR < 1)
            Config::STATSCORE_DIVISOR = 1;
        Config::STATSCORE_CLAMP = env_int("STATSCORE_CLAMP", Config::STATSCORE_CLAMP);
        Config::STATSCORE_MAIN_W = env_int("STATSCORE_MAIN_W", Config::STATSCORE_MAIN_W);
        Config::STATSCORE_CONT1_W = env_int("STATSCORE_CONT1_W", Config::STATSCORE_CONT1_W);
        Config::STATSCORE_CONT2_W = env_int("STATSCORE_CONT2_W", Config::STATSCORE_CONT2_W);
        Config::STATSCORE_KILLER_BONUS = env_int("STATSCORE_KILLER_BONUS", Config::STATSCORE_KILLER_BONUS);
        Config::ENABLE_STATSCORE_PROFILE = env_flag("ENABLE_STATSCORE_PROFILE", Config::ENABLE_STATSCORE_PROFILE);
        Config::ENABLE_PRUNE_SHADOW = env_flag("ENABLE_PRUNE_SHADOW", Config::ENABLE_PRUNE_SHADOW);
        Config::ENABLE_SHADOW_EVENTS = env_flag("ENABLE_SHADOW_EVENTS", Config::ENABLE_SHADOW_EVENTS);
        Config::SHADOW_N = env_int("SHADOW_N", Config::SHADOW_N);
        Config::ENABLE_CUTCAL_LOG = env_flag("ENABLE_CUTCAL_LOG", Config::ENABLE_CUTCAL_LOG);
        Config::ENABLE_QCUT = env_flag("ENABLE_QCUT", Config::ENABLE_QCUT);
        Config::QCUT_LAMBDA = env_int("QCUT_LAMBDA", Config::QCUT_LAMBDA);
        Config::QCUT_MAX = env_int("QCUT_MAX", Config::QCUT_MAX);
        if (Config::QCUT_MAX < 1)
            Config::QCUT_MAX = 1;
        Config::QCUT_MALUS_DIV = env_int("QCUT_MALUS_DIV", Config::QCUT_MALUS_DIV);
        if (Config::QCUT_MALUS_DIV < 1)
            Config::QCUT_MALUS_DIV = 1;
        Config::ENABLE_LMR_CAPCHAIN = env_flag("ENABLE_LMR_CAPCHAIN", Config::ENABLE_LMR_CAPCHAIN);
        Config::CAPCHAIN_REDUCE_LESS = env_int("CAPCHAIN_REDUCE_LESS", Config::CAPCHAIN_REDUCE_LESS);
        Config::CAPCHAIN_RUN_THRESH = env_int("CAPCHAIN_RUN_THRESH", Config::CAPCHAIN_RUN_THRESH);
        Config::ENABLE_LMP = env_flag("ENABLE_LMP", Config::ENABLE_LMP);
        Config::ROOT_PRESEARCH_REDUCTION = env_int("ROOT_PRESEARCH_REDUCTION", Config::ROOT_PRESEARCH_REDUCTION);
        Config::ENABLE_ROOT_LMR = env_flag("ENABLE_ROOT_LMR", Config::ENABLE_ROOT_LMR);
        Config::ROOT_LMR_MIN_IDX = env_int("ROOT_LMR_MIN_IDX", Config::ROOT_LMR_MIN_IDX);
        Config::ROOT_LMR_BASE = env_int("ROOT_LMR_BASE", Config::ROOT_LMR_BASE);
        Config::ROOT_LMR_DIV = env_int("ROOT_LMR_DIV", Config::ROOT_LMR_DIV);
        Config::ROOT_LMR_EXEMPT_BEST = env_flag("ROOT_LMR_EXEMPT_BEST", Config::ROOT_LMR_EXEMPT_BEST);
        Config::ROOT_LMR_VERIFY_MARGIN = env_int("ROOT_LMR_VERIFY_MARGIN", Config::ROOT_LMR_VERIFY_MARGIN);
        Config::ROOT_LMR_VERIFY_RED = env_int("ROOT_LMR_VERIFY_RED", Config::ROOT_LMR_VERIFY_RED);
        Config::ENABLE_ROOT_TABLE = env_flag("ENABLE_ROOT_TABLE", Config::ENABLE_ROOT_TABLE);
        Config::ROOT_TABLE_REPLY_SCORES = env_flag("ROOT_TABLE_REPLY_SCORES", Config::ROOT_TABLE_REPLY_SCORES);
        Config::PLY1_NODE_PRUNE = env_int("PLY1_NODE_PRUNE", Config::PLY1_NODE_PRUNE);
        Config::PLY1_V2 = env_int("PLY1_V2", Config::PLY1_V2);
        Config::ROOT_RAZOR_MAX_AGE = env_int("ROOT_RAZOR_MAX_AGE", Config::ROOT_RAZOR_MAX_AGE);
        if (Config::ROOT_RAZOR_MAX_AGE < 0)
            Config::ROOT_RAZOR_MAX_AGE = 0;
        Config::ROOT_SORT_L2_LASTREAL = env_flag("ROOT_SORT_L2_LASTREAL", Config::ROOT_SORT_L2_LASTREAL);
        Config::ROOT_SORT_L1_LASTREAL = env_flag("ROOT_SORT_L1_LASTREAL", Config::ROOT_SORT_L1_LASTREAL);
        Config::ROOT_RAZOR_TO_LMR = env_flag("ROOT_RAZOR_TO_LMR", Config::ROOT_RAZOR_TO_LMR);
        Config::ROOT_RAZOR_SKIP_MARGIN = env_int("ROOT_RAZOR_SKIP_MARGIN", Config::ROOT_RAZOR_SKIP_MARGIN);
        Config::ROOT_RAZOR_LMR_BASE = env_int("ROOT_RAZOR_LMR_BASE", Config::ROOT_RAZOR_LMR_BASE);
        Config::ROOT_RAZOR_LMR_DIV = env_int("ROOT_RAZOR_LMR_DIV", Config::ROOT_RAZOR_LMR_DIV);
        Config::ROOT_RAZOR_REDUCE = env_flag("ROOT_RAZOR_REDUCE", Config::ROOT_RAZOR_REDUCE);
        if (Config::ROOT_RAZOR_LMR_DIV < 1)
            Config::ROOT_RAZOR_LMR_DIV = 1;
        Config::ROOT_RAZOR_MAX_DEPTH_DEFICIT = env_int("ROOT_RAZOR_MAX_DEPTH_DEFICIT", Config::ROOT_RAZOR_MAX_DEPTH_DEFICIT);
        Config::ROOT_STALE_TO_LMR = env_flag("ROOT_STALE_TO_LMR", Config::ROOT_STALE_TO_LMR);
        Config::ROOT_STALE_LMR_BASE = env_int("ROOT_STALE_LMR_BASE", Config::ROOT_STALE_LMR_BASE);
        Config::ROOT_STALE_LMR_DIV = env_int("ROOT_STALE_LMR_DIV", Config::ROOT_STALE_LMR_DIV);
        if (Config::ROOT_STALE_LMR_DIV < 1)
            Config::ROOT_STALE_LMR_DIV = 1;
        Config::ENABLE_ROOT_RAZOR = env_flag("ENABLE_ROOT_RAZOR", Config::ENABLE_ROOT_RAZOR);
        Config::PRESEARCH_OFF_FROM_DEPTH = env_int("PRESEARCH_OFF_FROM_DEPTH", Config::PRESEARCH_OFF_FROM_DEPTH);
        Config::ENABLE_PRESEARCH_SUBSET = env_flag("ENABLE_PRESEARCH_SUBSET", Config::ENABLE_PRESEARCH_SUBSET);
        Config::PRESEARCH_SUBSET_ALPHA_MARGIN = env_int("PRESEARCH_SUBSET_ALPHA_MARGIN", Config::PRESEARCH_SUBSET_ALPHA_MARGIN);
        Config::PRESEARCH_TAIL_MODE = env_int("PRESEARCH_TAIL_MODE", Config::PRESEARCH_TAIL_MODE);
        Config::PRESEARCH_CHUNK = env_int("PRESEARCH_CHUNK", Config::PRESEARCH_CHUNK);
        Config::PRESEARCH_TAIL_REDUCTION = env_int("PRESEARCH_TAIL_REDUCTION", Config::PRESEARCH_TAIL_REDUCTION);
        Config::ENABLE_ROOT_PRESEARCH = env_flag("ENABLE_ROOT_PRESEARCH", Config::ENABLE_ROOT_PRESEARCH);
        Config::PRESEARCH_OFF_FILL = env_int("PRESEARCH_OFF_FILL", Config::PRESEARCH_OFF_FILL);
        Config::ENABLE_PRESEARCH_OFF_SORT = env_flag("ENABLE_PRESEARCH_OFF_SORT", Config::ENABLE_PRESEARCH_OFF_SORT);
        Config::PRESEARCH_OFF_SORT_MODE = env_int("PRESEARCH_OFF_SORT_MODE", Config::PRESEARCH_OFF_SORT_MODE);
        Config::ENABLE_ROOT_BEST_REQUIRES_ALPHA = env_flag("ENABLE_ROOT_BEST_REQUIRES_ALPHA", Config::ENABLE_ROOT_BEST_REQUIRES_ALPHA);
        Config::ENABLE_KILLER_CHILD_CLEAR = env_flag("ENABLE_KILLER_CHILD_CLEAR", Config::ENABLE_KILLER_CHILD_CLEAR);
        Config::ENABLE_ROOT_ALPHA_DECAY = env_flag("ENABLE_ROOT_ALPHA_DECAY", Config::ENABLE_ROOT_ALPHA_DECAY);
        Config::ROOT_ALPHA_DECAY_PLIES = env_int("ROOT_ALPHA_DECAY_PLIES", Config::ROOT_ALPHA_DECAY_PLIES);
        Config::ROOT_ALPHA_DECAY_MAX_DEPTH = env_int("ROOT_ALPHA_DECAY_MAX_DEPTH", Config::ROOT_ALPHA_DECAY_MAX_DEPTH);
        Config::ENABLE_SEE_PRUNE = env_flag("ENABLE_SEE_PRUNE", Config::ENABLE_SEE_PRUNE);
        Config::SEE_PRUNE_MARGIN = env_int("SEE_PRUNE_MARGIN", Config::SEE_PRUNE_MARGIN);
        Config::SEE_PRUNE_MAX_DEPTH = env_int("SEE_PRUNE_MAX_DEPTH", Config::SEE_PRUNE_MAX_DEPTH);
        Config::SEE_PRUNE_CAPTURES = env_flag("SEE_PRUNE_CAPTURES", Config::SEE_PRUNE_CAPTURES);
        Config::SEE_PRUNE_CAPTURE_MARGIN = env_int("SEE_PRUNE_CAPTURE_MARGIN", Config::SEE_PRUNE_CAPTURE_MARGIN);
        Config::LMP_MAX_DEPTH = env_int("LMP_MAX_DEPTH", Config::LMP_MAX_DEPTH);
        Config::LMP_BASE = env_int("LMP_BASE", Config::LMP_BASE);
        Config::LMP_SCALE = env_int("LMP_SCALE", Config::LMP_SCALE);
        Config::ENABLE_LMP_HIST_EXEMPT = env_flag("ENABLE_LMP_HIST_EXEMPT", Config::ENABLE_LMP_HIST_EXEMPT);
        Config::LMP_HIST_EXEMPT = env_int("LMP_HIST_EXEMPT", Config::LMP_HIST_EXEMPT);
        Config::ENABLE_HIST_PRUNE = env_flag("ENABLE_HIST_PRUNE", Config::ENABLE_HIST_PRUNE);
        Config::HIST_PRUNE_COEF = env_int("HIST_PRUNE_COEF", Config::HIST_PRUNE_COEF);
        Config::HIST_PRUNE_MAX_DEPTH = env_int("HIST_PRUNE_MAX_DEPTH", Config::HIST_PRUNE_MAX_DEPTH);
        Config::HIST_PRUNE_FORM = env_int("HIST_PRUNE_FORM", Config::HIST_PRUNE_FORM);
        Config::CAPHIST_QUIET_MALUS = env_int("CAPHIST_QUIET_MALUS", Config::CAPHIST_QUIET_MALUS);
        Config::ENABLE_LAZY_RESORT = env_flag("ENABLE_LAZY_RESORT", Config::ENABLE_LAZY_RESORT);
        Config::PROMOTE_TOP_K = env_int("PROMOTE_TOP_K", Config::PROMOTE_TOP_K);
        Config::RESORT_AFTER_REUSES = env_int("RESORT_AFTER_REUSES", Config::RESORT_AFTER_REUSES);
        Config::LAZY_RESORT_MIN_CUTOFF_IDX = env_int("LAZY_RESORT_MIN_CUTOFF_IDX", Config::LAZY_RESORT_MIN_CUTOFF_IDX);
        Config::ENABLE_PASSER_PRUNE_EXEMPT = env_flag("ENABLE_PASSER_PRUNE_EXEMPT", Config::ENABLE_PASSER_PRUNE_EXEMPT);
        Config::PASSER_EXEMPT_ADV = env_int("PASSER_EXEMPT_ADV", Config::PASSER_EXEMPT_ADV);
        Config::ENABLE_MATE_DRIVE_SCALE = env_flag("ENABLE_MATE_DRIVE_SCALE", Config::ENABLE_MATE_DRIVE_SCALE);
        Config::ENABLE_ENDGAME_SCALE = env_flag("ENABLE_ENDGAME_SCALE", Config::ENABLE_ENDGAME_SCALE);
        Config::SCALE_PASSED_PAWN = env_int("SCALE_PASSED_PAWN", Config::SCALE_PASSED_PAWN);
        Config::SCALE_LATENT_THREAT = env_int("SCALE_LATENT_THREAT", Config::SCALE_LATENT_THREAT);
        Config::ENABLE_THREATS = env_flag("ENABLE_THREATS", Config::ENABLE_THREATS);
        Config::SCALE_THREATS = env_int("SCALE_THREATS", Config::SCALE_THREATS);
        Config::THREATS_STANDING_ONLY = env_flag("THREATS_STANDING_ONLY", Config::THREATS_STANDING_ONLY);
        Config::THREAT_ATT2_PROTECT = env_flag("THREAT_ATT2_PROTECT", Config::THREAT_ATT2_PROTECT);
        Config::THREAT_MINOR_ON_DEFENDED = env_flag("THREAT_MINOR_ON_DEFENDED", Config::THREAT_MINOR_ON_DEFENDED);
        Config::THREAT_SAFE_PAWN_REQUIRE_SAFE = env_flag("THREAT_SAFE_PAWN_REQUIRE_SAFE", Config::THREAT_SAFE_PAWN_REQUIRE_SAFE);
        Config::KS_MOB_EDGE = env_int("KS_MOB_EDGE", Config::KS_MOB_EDGE);
        Config::ENABLE_ROOK_LATENT_RAY_FIX = env_flag("ENABLE_ROOK_LATENT_RAY_FIX", Config::ENABLE_ROOK_LATENT_RAY_FIX);
        Config::ENABLE_CAPG_ROOK_SQVAL = env_flag("ENABLE_CAPG_ROOK_SQVAL", Config::ENABLE_CAPG_ROOK_SQVAL);
        Config::THREAT_PER_TARGET_CAP = env_int("THREAT_PER_TARGET_CAP", Config::THREAT_PER_TARGET_CAP);
        Config::THREAT_SAFE_PAWN = env_int("THREAT_SAFE_PAWN", Config::THREAT_SAFE_PAWN);
        Config::THREATS_QUIET_PCT = env_int("THREATS_QUIET_PCT", Config::THREATS_QUIET_PCT);
        Config::THREATS_TENSION_LO = env_int("THREATS_TENSION_LO", Config::THREATS_TENSION_LO);
        Config::THREATS_TENSION_HI = env_int("THREATS_TENSION_HI", Config::THREATS_TENSION_HI);
        Config::SCALE_CENTRAL = env_int("SCALE_CENTRAL", Config::SCALE_CENTRAL);
        Config::SCALE_CAPTURE_GAINS = env_int("SCALE_CAPTURE_GAINS", Config::SCALE_CAPTURE_GAINS);
        Config::ENABLE_CAPG_COND = env_flag("ENABLE_CAPG_COND", Config::ENABLE_CAPG_COND);
        Config::CAPG_TENSION_LO = env_int("CAPG_TENSION_LO", Config::CAPG_TENSION_LO);
        Config::CAPG_TENSION_HI = env_int("CAPG_TENSION_HI", Config::CAPG_TENSION_HI);
        Config::CAPG_LO_SCALE = env_int("CAPG_LO_SCALE", Config::CAPG_LO_SCALE);
        Config::CAPG_HI_SCALE = env_int("CAPG_HI_SCALE", Config::CAPG_HI_SCALE);
        Config::ENABLE_CAPG_REALIZ = env_flag("ENABLE_CAPG_REALIZ", Config::ENABLE_CAPG_REALIZ);
        Config::ENABLE_CAPG_PIN = env_flag("ENABLE_CAPG_PIN", Config::ENABLE_CAPG_PIN);
        Config::ENABLE_CAPG_TEMPO = env_flag("ENABLE_CAPG_TEMPO", Config::ENABLE_CAPG_TEMPO);
        Config::ENABLE_CAPG_LAZY_PIN = env_flag("ENABLE_CAPG_LAZY_PIN", Config::ENABLE_CAPG_LAZY_PIN);
        Config::ENABLE_CAPG_NET_SELECT = env_flag("ENABLE_CAPG_NET_SELECT", Config::ENABLE_CAPG_NET_SELECT);
        Config::ENABLE_CAPG_PROMO_CREDIT = env_flag("ENABLE_CAPG_PROMO_CREDIT", Config::ENABLE_CAPG_PROMO_CREDIT);
        Config::PP_OPP_PAWN_PEN = env_int("PP_OPP_PAWN_PEN", Config::PP_OPP_PAWN_PEN);
        Config::PP_BLOCKADE_PEN = env_int("PP_BLOCKADE_PEN", Config::PP_BLOCKADE_PEN);
        Config::PP_UNBLOCKED = env_int("PP_UNBLOCKED", Config::PP_UNBLOCKED);
        Config::PP_DIAG_SUPPORT = env_int("PP_DIAG_SUPPORT", Config::PP_DIAG_SUPPORT);
        Config::PP_FILE_CLEAR = env_int("PP_FILE_CLEAR", Config::PP_FILE_CLEAR);
        Config::PP_HORIZ_SUPPORT = env_int("PP_HORIZ_SUPPORT", Config::PP_HORIZ_SUPPORT);
        Config::PAWN_MAJORITY_MAG_MG = env_int("PAWN_MAJORITY_MAG_MG", Config::PAWN_MAJORITY_MAG_MG);
        Config::PAWN_MAJORITY_MAG_EG = env_int("PAWN_MAJORITY_MAG_EG", Config::PAWN_MAJORITY_MAG_EG);
        Config::PAWN_MAJORITY_ADV_K = env_int("PAWN_MAJORITY_ADV_K", Config::PAWN_MAJORITY_ADV_K);
        Config::PAWN_MAJORITY_OUTSIDE_K = env_int("PAWN_MAJORITY_OUTSIDE_K", Config::PAWN_MAJORITY_OUTSIDE_K);
        Config::PAWN_MAJORITY_BLOCKADE_K = env_int("PAWN_MAJORITY_BLOCKADE_K", Config::PAWN_MAJORITY_BLOCKADE_K);
        Config::ISOLATED_PAWN_PEN = env_int("ISOLATED_PAWN_PEN", Config::ISOLATED_PAWN_PEN);
        Config::BACKWARD_PAWN_PEN = env_int("BACKWARD_PAWN_PEN", Config::BACKWARD_PAWN_PEN);
        Config::OUTPOST_KNIGHT = env_int("OUTPOST_KNIGHT", Config::OUTPOST_KNIGHT);
        Config::OUTPOST_BISHOP = env_int("OUTPOST_BISHOP", Config::OUTPOST_BISHOP);
        Config::SPACE_MAG = env_int("SPACE_MAG", Config::SPACE_MAG);
        Config::SPACE_KNIGHT_MAG = env_int("SPACE_KNIGHT_MAG", Config::SPACE_KNIGHT_MAG);
        Config::SPACE_PHASE_MAX = env_int("SPACE_PHASE_MAX", Config::SPACE_PHASE_MAX);
        Config::SCALE_PLACE_PAWN = env_int("SCALE_PLACE_PAWN", Config::SCALE_PLACE_PAWN);
        Config::SCALE_PLACE_KNIGHT = env_int("SCALE_PLACE_KNIGHT", Config::SCALE_PLACE_KNIGHT);
        Config::SCALE_PLACE_BISHOP = env_int("SCALE_PLACE_BISHOP", Config::SCALE_PLACE_BISHOP);
        Config::SCALE_PLACE_QUEEN = env_int("SCALE_PLACE_QUEEN", Config::SCALE_PLACE_QUEEN);
        Config::SCALE_PLACE_KING_EG = env_int("SCALE_PLACE_KING_EG", Config::SCALE_PLACE_KING_EG);
        // Must be read before rebuild_scaled_placement() below, which bakes it into the working tables.
        Config::QUEEN_PST_FILE_SYM_MODE = env_int("QUEEN_PST_FILE_SYM_MODE", Config::QUEEN_PST_FILE_SYM_MODE);
        Config::CENTER_INNER_MULT = env_int("CENTER_INNER_MULT", Config::CENTER_INNER_MULT);
        Config::CENTER_OUTER_MULT = env_int("CENTER_OUTER_MULT", Config::CENTER_OUTER_MULT);
        Config::IMBALANCE_SCALE = env_int("IMBALANCE_SCALE", Config::IMBALANCE_SCALE);
        Config::OVD_BOUNDED_MODE = env_int("OVD_BOUNDED_MODE", Config::OVD_BOUNDED_MODE);
        Config::OVD_CAP = env_int("OVD_CAP", Config::OVD_CAP);
        Config::OVD_KNEE = env_int("OVD_KNEE", Config::OVD_KNEE);
        Config::OVD_DENOM_FLOOR = env_int("OVD_DENOM_FLOOR", Config::OVD_DENOM_FLOOR);
        Config::CENTRAL_BOUNDED_MODE = env_int("CENTRAL_BOUNDED_MODE", Config::CENTRAL_BOUNDED_MODE);
        Config::CENTRAL_CAP = env_int("CENTRAL_CAP", Config::CENTRAL_CAP);
        Config::CENTRAL_KNEE = env_int("CENTRAL_KNEE", Config::CENTRAL_KNEE);
        Config::BISHOP_PAIR_BONUS = env_int("BISHOP_PAIR_BONUS", Config::BISHOP_PAIR_BONUS);
        Config::KNIGHT_PAIR_BONUS = env_int("KNIGHT_PAIR_BONUS", Config::KNIGHT_PAIR_BONUS);
        Config::ROOK_OPEN_BASE = env_int("ROOK_OPEN_BASE", Config::ROOK_OPEN_BASE);
        Config::ROOK_OPEN_CAP = env_int("ROOK_OPEN_CAP", Config::ROOK_OPEN_CAP);
        Config::ROOK_7TH = env_int("ROOK_7TH", Config::ROOK_7TH);
        Config::ROOK_CONNECTED = env_int("ROOK_CONNECTED", Config::ROOK_CONNECTED);
        Config::ROOK_SEMI = env_int("ROOK_SEMI", Config::ROOK_SEMI);
        Config::ROOK_PASSER_OWN = env_int("ROOK_PASSER_OWN", Config::ROOK_PASSER_OWN);
        Config::ROOK_PASSER_ENEMY = env_int("ROOK_PASSER_ENEMY", Config::ROOK_PASSER_ENEMY);
        Config::ROOK_OWN_PAWN_BASE = env_int("ROOK_OWN_PAWN_BASE", Config::ROOK_OWN_PAWN_BASE);
        Config::ROOK_OWN_PAWN_RAMP = env_int("ROOK_OWN_PAWN_RAMP", Config::ROOK_OWN_PAWN_RAMP);
        Config::ROOK_ENEMY_PAWN_PEN = env_int("ROOK_ENEMY_PAWN_PEN", Config::ROOK_ENEMY_PAWN_PEN);
        Config::ROOK_MINOR_BLOCK = env_int("ROOK_MINOR_BLOCK", Config::ROOK_MINOR_BLOCK);
        Config::ROOK_ROOK_BLOCK = env_int("ROOK_ROOK_BLOCK", Config::ROOK_ROOK_BLOCK);
        Config::ROOK_SEMI_CONNECTED = env_int("ROOK_SEMI_CONNECTED", Config::ROOK_SEMI_CONNECTED);
        Config::ENABLE_ROOK_TENSION_COND = env_flag("ENABLE_ROOK_TENSION_COND", Config::ENABLE_ROOK_TENSION_COND);
        Config::ROOK_COND_TENSION_LO = env_int("ROOK_COND_TENSION_LO", Config::ROOK_COND_TENSION_LO);
        Config::ROOK_COND_TENSION_HI = env_int("ROOK_COND_TENSION_HI", Config::ROOK_COND_TENSION_HI);
        Config::ROOK_COND_QUIET_SCALE = env_int("ROOK_COND_QUIET_SCALE", Config::ROOK_COND_QUIET_SCALE);
        Config::SCALE_PAWN_RANK = env_int("SCALE_PAWN_RANK", Config::SCALE_PAWN_RANK);
        Config::SCALE_PASSED_RANK = env_int("SCALE_PASSED_RANK", Config::SCALE_PASSED_RANK);
        Config::SCALE_ENDGAME_RANK = env_int("SCALE_ENDGAME_RANK", Config::SCALE_ENDGAME_RANK);
        // Per-rank pawn-table scales, ranks 2..7 (indices 1..6; 0 and 7 are unreachable squares for a pawn).
        // Names are RANK_DEF_R2..R7 / RANK_PSD_R2..R7 / RANK_EG_R2..R7 so each is an ordinary KNOB=VAL the
        // fit harness can sweep individually alongside every other eval knob.
        for (int i = 1; i <= 6; ++i) {
            char nm[24];
            std::snprintf(nm, sizeof nm, "RANK_DEF_R%d", i + 1);
            Config::RANK_DEF_PCT[i] = env_int(nm, Config::RANK_DEF_PCT[i]);
            std::snprintf(nm, sizeof nm, "RANK_PSD_R%d", i + 1);
            Config::RANK_PSD_PCT[i] = env_int(nm, Config::RANK_PSD_PCT[i]);
            std::snprintf(nm, sizeof nm, "RANK_EG_R%d", i + 1);
            Config::RANK_EG_PCT[i] = env_int(nm, Config::RANK_EG_PCT[i]);
        }
        // Per-file chain/wall scales. CHAIN_F_A..H index files 0..7; WALL_F_A..H map to the wall array's
        // live entries 1..8 (it is indexed [x] and [x+2], so 0 and 9/10 are padding).
        for (int i = 0; i < 8; ++i) {
            char nm[24];
            std::snprintf(nm, sizeof nm, "CHAIN_F_%c", 'A' + i);
            Config::CHAIN_F_PCT[i] = env_int(nm, Config::CHAIN_F_PCT[i]);
            std::snprintf(nm, sizeof nm, "WALL_F_%c", 'A' + i);
            Config::WALL_F_PCT[i + 1] = env_int(nm, Config::WALL_F_PCT[i + 1]);
        }
        // Per-rank structural sensitivity, one curve per PHASE (the two evaluators are independent).
        for (int i = 1; i <= 6; ++i) {
            char nm[24];
            std::snprintf(nm, sizeof nm, "STRUCT_R_MG_R%d", i + 1);
            Config::STRUCT_R_MG_PCT[i] = env_int(nm, Config::STRUCT_R_MG_PCT[i]);
            std::snprintf(nm, sizeof nm, "STRUCT_R_EG_R%d", i + 1);
            Config::STRUCT_R_EG_PCT[i] = env_int(nm, Config::STRUCT_R_EG_PCT[i]);
        }
        Config::STRUCT_OPPOSED_MG_PCT = env_int("STRUCT_OPPOSED_MG_PCT", Config::STRUCT_OPPOSED_MG_PCT);
        Config::STRUCT_OPPOSED_EG_PCT = env_int("STRUCT_OPPOSED_EG_PCT", Config::STRUCT_OPPOSED_EG_PCT);
        Config::PAWN_CLAMP_MID = env_int("PAWN_CLAMP_MID", Config::PAWN_CLAMP_MID);
        Config::PAWN_CLAMP_EG  = env_int("PAWN_CLAMP_EG",  Config::PAWN_CLAMP_EG);
        Config::EG_PHALANX = env_int("EG_PHALANX", Config::EG_PHALANX);
        Config::EG_SUPPORT = env_int("EG_SUPPORT", Config::EG_SUPPORT);
        Config::EG_DEFEND  = env_int("EG_DEFEND",  Config::EG_DEFEND);
        Config::EG_LATENT  = env_int("EG_LATENT",  Config::EG_LATENT);
        Config::EG_EXIST_KNIGHT = env_int("EG_EXIST_KNIGHT", Config::EG_EXIST_KNIGHT);
        Config::EG_EXIST_BISHOP = env_int("EG_EXIST_BISHOP", Config::EG_EXIST_BISHOP);
        Config::EG_EXIST_ROOK   = env_int("EG_EXIST_ROOK",   Config::EG_EXIST_ROOK);
        Config::EG_EXIST_QUEEN  = env_int("EG_EXIST_QUEEN",  Config::EG_EXIST_QUEEN);
        Config::MG_CLAMP_KNIGHT   = env_int("MG_CLAMP_KNIGHT",   Config::MG_CLAMP_KNIGHT);
        Config::MG_CLAMP_BISHOP_A = env_int("MG_CLAMP_BISHOP_A", Config::MG_CLAMP_BISHOP_A);
        Config::MG_CLAMP_BISHOP_B = env_int("MG_CLAMP_BISHOP_B", Config::MG_CLAMP_BISHOP_B);
        Config::EG_CLAMP_KNIGHT = env_int("EG_CLAMP_KNIGHT", Config::EG_CLAMP_KNIGHT);
        Config::EG_CLAMP_BISHOP = env_int("EG_CLAMP_BISHOP", Config::EG_CLAMP_BISHOP);
        Config::EG_CLAMP_ROOK   = env_int("EG_CLAMP_ROOK",   Config::EG_CLAMP_ROOK);
        Config::EG_CLAMP_QUEEN  = env_int("EG_CLAMP_QUEEN",  Config::EG_CLAMP_QUEEN);
        Config::ENABLE_WINNABILITY = env_flag("ENABLE_WINNABILITY", Config::ENABLE_WINNABILITY);
        Config::WINNAB_PASSED     = env_int("WINNAB_PASSED",     Config::WINNAB_PASSED);
        Config::WINNAB_PAWNS      = env_int("WINNAB_PAWNS",      Config::WINNAB_PAWNS);
        Config::WINNAB_OUTFLANK   = env_int("WINNAB_OUTFLANK",   Config::WINNAB_OUTFLANK);
        Config::WINNAB_FLANKS     = env_int("WINNAB_FLANKS",     Config::WINNAB_FLANKS);
        Config::WINNAB_INFILT     = env_int("WINNAB_INFILT",     Config::WINNAB_INFILT);
        Config::WINNAB_NO_NPM     = env_int("WINNAB_NO_NPM",     Config::WINNAB_NO_NPM);
        Config::WINNAB_UNWINNABLE = env_int("WINNAB_UNWINNABLE", Config::WINNAB_UNWINNABLE);
        Config::WINNAB_TENSION    = env_int("WINNAB_TENSION",    Config::WINNAB_TENSION);
        Config::WINNAB_BASE       = env_int("WINNAB_BASE",       Config::WINNAB_BASE);
        Config::WINNAB_MG_OFFSET  = env_int("WINNAB_MG_OFFSET",  Config::WINNAB_MG_OFFSET);
        Config::WINNAB_SCALE      = env_int("WINNAB_SCALE",      Config::WINNAB_SCALE);
        Config::ENABLE_CLOSEDNESS = env_flag("ENABLE_CLOSEDNESS", Config::ENABLE_CLOSEDNESS);
        for (int i = 0; i < 9; i++){
            char nm[24];
            snprintf(nm, sizeof(nm), "CLOSED_N%d", i);
            Config::CLOSED_N[i] = env_int(nm, Config::CLOSED_N[i]);
            snprintf(nm, sizeof(nm), "CLOSED_R%d", i);
            Config::CLOSED_R[i] = env_int(nm, Config::CLOSED_R[i]);
            snprintf(nm, sizeof(nm), "CLOSED_B%d", i);
            Config::CLOSED_B_PCT[i] = env_int(nm, Config::CLOSED_B_PCT[i]);
        }
        Config::PHASE_BLEND_LO    = env_int("PHASE_BLEND_LO",    Config::PHASE_BLEND_LO);
        Config::PHASE_BLEND_RANGE = env_int("PHASE_BLEND_RANGE", Config::PHASE_BLEND_RANGE);
        Config::PPS_OWN_BLOCK    = env_int("PPS_OWN_BLOCK",    Config::PPS_OWN_BLOCK);
        Config::PPS_ENEMY_BLOCK  = env_int("PPS_ENEMY_BLOCK",  Config::PPS_ENEMY_BLOCK);
        Config::PPS_OWN_ATTACK   = env_int("PPS_OWN_ATTACK",   Config::PPS_OWN_ATTACK);
        Config::PPS_ENEMY_ATTACK = env_int("PPS_ENEMY_ATTACK", Config::PPS_ENEMY_ATTACK);
        Config::ENABLE_PASSER_DEFER_ON_FLAG = env_flag("ENABLE_PASSER_DEFER_ON_FLAG", Config::ENABLE_PASSER_DEFER_ON_FLAG);
        Config::PASSER_R_MAX = env_int("PASSER_R_MAX", Config::PASSER_R_MAX);
        Config::ENABLE_PAWN_OBSTRUCTION_BLEND = env_flag("ENABLE_PAWN_OBSTRUCTION_BLEND", Config::ENABLE_PAWN_OBSTRUCTION_BLEND);
        Config::PAWN_OBS_LO = env_int("PAWN_OBS_LO", Config::PAWN_OBS_LO);
        Config::PAWN_OBS_HI = env_int("PAWN_OBS_HI", Config::PAWN_OBS_HI);
        Config::PAWN_OBS_LO_EG = env_int("PAWN_OBS_LO_EG", Config::PAWN_OBS_LO_EG);
        Config::PAWN_OBS_HI_EG = env_int("PAWN_OBS_HI_EG", Config::PAWN_OBS_HI_EG);
        Config::SCALE_PAWN_WALL = env_int("SCALE_PAWN_WALL", Config::SCALE_PAWN_WALL);
        Config::SCALE_PAWN_CHAIN = env_int("SCALE_PAWN_CHAIN", Config::SCALE_PAWN_CHAIN);
        Config::BISHOP_MOB_PAWN_ATTACK = env_int("BISHOP_MOB_PAWN_ATTACK", Config::BISHOP_MOB_PAWN_ATTACK);
        Config::BISHOP_MOB_SECONDARY = env_int("BISHOP_MOB_SECONDARY", Config::BISHOP_MOB_SECONDARY);
        Config::THREAT_ATTACK_MULT = env_int("THREAT_ATTACK_MULT", Config::THREAT_ATTACK_MULT);
        Config::THREAT_PRESENCE_MULT = env_int("THREAT_PRESENCE_MULT", Config::THREAT_PRESENCE_MULT);
        Config::THREAT_PAWN = env_int("THREAT_PAWN", Config::THREAT_PAWN);
        Config::THREAT_KNIGHT = env_int("THREAT_KNIGHT", Config::THREAT_KNIGHT);
        Config::THREAT_BISHOP = env_int("THREAT_BISHOP", Config::THREAT_BISHOP);
        Config::THREAT_ROOK = env_int("THREAT_ROOK", Config::THREAT_ROOK);
        Config::THREAT_QUEEN = env_int("THREAT_QUEEN", Config::THREAT_QUEEN);
        Config::SCALE_ATTACK_LAYER = env_int("SCALE_ATTACK_LAYER", Config::SCALE_ATTACK_LAYER);
        Config::ATTACK_OPEN_MULT = env_int("ATTACK_OPEN_MULT", Config::ATTACK_OPEN_MULT);
        Config::KING_SAFETY_MAG = env_int("KING_SAFETY_MAG", Config::KING_SAFETY_MAG);
        Config::ENABLE_KS_REPLACE_LT = env_flag("ENABLE_KS_REPLACE_LT", Config::ENABLE_KS_REPLACE_LT);
        Config::KS_CONSOLIDATE = env_flag("KS_CONSOLIDATE", Config::KS_CONSOLIDATE);
        Config::ENABLE_KS_V2 = env_flag("ENABLE_KS_V2", Config::ENABLE_KS_V2);
        Config::KS_SHELTER_FULL = env_int("KS_SHELTER_FULL", Config::KS_SHELTER_FULL);
        Config::KS_SHELTER_PARTIAL = env_int("KS_SHELTER_PARTIAL", Config::KS_SHELTER_PARTIAL);
        Config::KS_SHELTER_MAG = env_int("KS_SHELTER_MAG", Config::KS_SHELTER_MAG);
        Config::KS_LIGHT_MAG = env_int("KS_LIGHT_MAG", Config::KS_LIGHT_MAG);
        Config::KS_ATT_KNIGHT = env_int("KS_ATT_KNIGHT", Config::KS_ATT_KNIGHT);
        Config::KS_ATT_BISHOP = env_int("KS_ATT_BISHOP", Config::KS_ATT_BISHOP);
        Config::KS_ATT_ROOK = env_int("KS_ATT_ROOK", Config::KS_ATT_ROOK);
        Config::KS_ATT_QUEEN = env_int("KS_ATT_QUEEN", Config::KS_ATT_QUEEN);
        Config::KS_ATTACK_COUNT = env_int("KS_ATTACK_COUNT", Config::KS_ATTACK_COUNT);
        Config::KS_MIN_ATTACKERS = env_int("KS_MIN_ATTACKERS", Config::KS_MIN_ATTACKERS);
        Config::ENABLE_KS_RING_GATE = env_flag("ENABLE_KS_RING_GATE", Config::ENABLE_KS_RING_GATE);
        Config::KS_ATT_PRODUCT = env_int("KS_ATT_PRODUCT", Config::KS_ATT_PRODUCT);
        Config::KS_COORD_GATE_MODE = env_int("KS_COORD_GATE_MODE", Config::KS_COORD_GATE_MODE);
        Config::KS_COORD_DIVISOR = env_int("KS_COORD_DIVISOR", Config::KS_COORD_DIVISOR);
        Config::KS_ACCUM_MODE = env_int("KS_ACCUM_MODE", Config::KS_ACCUM_MODE);
        Config::KS_NQ_SUP = env_int("KS_NQ_SUP", Config::KS_NQ_SUP);
        Config::KS_WIN_SUP = env_int("KS_WIN_SUP", Config::KS_WIN_SUP);
        Config::KS_ACCUM_THRESH = env_int("KS_ACCUM_THRESH", Config::KS_ACCUM_THRESH);
        Config::KS_ACCUM_LIN = env_int("KS_ACCUM_LIN", Config::KS_ACCUM_LIN);
        Config::KS_ACCUM_SQUARE = env_int("KS_ACCUM_SQUARE", Config::KS_ACCUM_SQUARE);
        Config::KS_ACCUM_DIV = env_int("KS_ACCUM_DIV", Config::KS_ACCUM_DIV);
        Config::KS_EXTEND_EG = env_int("KS_EXTEND_EG", Config::KS_EXTEND_EG);
        Config::ENABLE_KS_UNIFIED = env_flag("ENABLE_KS_UNIFIED", Config::ENABLE_KS_UNIFIED);
        Config::KS_EG_MAT_GATE = env_int("KS_EG_MAT_GATE", Config::KS_EG_MAT_GATE);
        Config::KS_EG_MAT_LO = env_int("KS_EG_MAT_LO", Config::KS_EG_MAT_LO);
        Config::KS_EG_MAT_HI = env_int("KS_EG_MAT_HI", Config::KS_EG_MAT_HI);
        Config::KS_EG_MAT_FLOOR = env_int("KS_EG_MAT_FLOOR", Config::KS_EG_MAT_FLOOR);
        Config::KS_OVERLOAD = env_int("KS_OVERLOAD", Config::KS_OVERLOAD);
        Config::KS_DEFAWARE_MODE = env_int("KS_DEFAWARE_MODE", Config::KS_DEFAWARE_MODE);
        Config::KS_DEFAWARE_COUNT_SHR = env_int("KS_DEFAWARE_COUNT_SHR", Config::KS_DEFAWARE_COUNT_SHR);
        Config::ENABLE_KS_WEAK_ATT2 = env_flag("ENABLE_KS_WEAK_ATT2", Config::ENABLE_KS_WEAK_ATT2);
        Config::KS_SQC_MODE = env_int("KS_SQC_MODE", Config::KS_SQC_MODE);
        Config::KS_PIN_MODE = env_int("KS_PIN_MODE", Config::KS_PIN_MODE);
        Config::KS_WEAK_VAL_MODE = env_int("KS_WEAK_VAL_MODE", Config::KS_WEAK_VAL_MODE);
        Config::KS_FLANK_MODE = env_int("KS_FLANK_MODE", Config::KS_FLANK_MODE);
        Config::KS_FLANK = env_int("KS_FLANK", Config::KS_FLANK);
        Config::KS_WEAK = env_int("KS_WEAK", Config::KS_WEAK);
        Config::KS_SAFE_CHECK = env_int("KS_SAFE_CHECK", Config::KS_SAFE_CHECK);
        Config::KS_SAFE_CHECK_DEF = env_int("KS_SAFE_CHECK_DEF", Config::KS_SAFE_CHECK_DEF);
        Config::ENABLE_KS_CHECK_V2 = env_flag("ENABLE_KS_CHECK_V2", Config::ENABLE_KS_CHECK_V2);
        Config::KS_CHK_QUEEN = env_int("KS_CHK_QUEEN", Config::KS_CHK_QUEEN);
        Config::KS_CHK_ROOK = env_int("KS_CHK_ROOK", Config::KS_CHK_ROOK);
        Config::KS_CHK_BISHOP = env_int("KS_CHK_BISHOP", Config::KS_CHK_BISHOP);
        Config::KS_CHK_KNIGHT = env_int("KS_CHK_KNIGHT", Config::KS_CHK_KNIGHT);
        Config::KS_CHK_MULTI = env_int("KS_CHK_MULTI", Config::KS_CHK_MULTI);
        Config::ENABLE_KS_AIM = env_flag("ENABLE_KS_AIM", Config::ENABLE_KS_AIM);
        Config::KS_AIM_BISHOP = env_int("KS_AIM_BISHOP", Config::KS_AIM_BISHOP);
        Config::KS_AIM_ROOK = env_int("KS_AIM_ROOK", Config::KS_AIM_ROOK);
        Config::KS_AIM_QUEEN = env_int("KS_AIM_QUEEN", Config::KS_AIM_QUEEN);
        Config::KS_DEF_MAG = env_int("KS_DEF_MAG", Config::KS_DEF_MAG);
        Config::KS_STORM = env_int("KS_STORM", Config::KS_STORM);
        Config::KS_OPEN_FILE = env_int("KS_OPEN_FILE", Config::KS_OPEN_FILE);
        Config::KS_BATTERY = env_int("KS_BATTERY", Config::KS_BATTERY);
        Config::KS_ZONE2 = env_int("KS_ZONE2", Config::KS_ZONE2);
        Config::ENABLE_KS_ZONE_CLAMP = env_flag("ENABLE_KS_ZONE_CLAMP", Config::ENABLE_KS_ZONE_CLAMP);
        Config::KS_ONSET_MODE = env_int("KS_ONSET_MODE", Config::KS_ONSET_MODE);
        Config::KS_PIN_ATT = env_int("KS_PIN_ATT", Config::KS_PIN_ATT);
        Config::KS_ADJACENCY = env_int("KS_ADJACENCY", Config::KS_ADJACENCY);
        Config::CAPG_KS_DAMP = env_int("CAPG_KS_DAMP", Config::CAPG_KS_DAMP);
        Config::CAPG_KS_DAMP_PIVOT = env_int("CAPG_KS_DAMP_PIVOT", Config::CAPG_KS_DAMP_PIVOT);
        Config::KS_SQPRUNE_MODE = env_int("KS_SQPRUNE_MODE", Config::KS_SQPRUNE_MODE);
        Config::KS_ZONE_NORM = env_int("KS_ZONE_NORM", Config::KS_ZONE_NORM);
        Config::KS_ZONE_ATTACK_PCT = env_int("KS_ZONE_ATTACK_PCT", Config::KS_ZONE_ATTACK_PCT);
        Config::KS_CLAMP_SHELTER = env_int("KS_CLAMP_SHELTER", Config::KS_CLAMP_SHELTER);
        Config::KS_DYN = env_int("KS_DYN", Config::KS_DYN);
        Config::KS_DYN_PIVOT = env_int("KS_DYN_PIVOT", Config::KS_DYN_PIVOT);
        Config::KS_DYN_SHIFT = env_int("KS_DYN_SHIFT", Config::KS_DYN_SHIFT);
        Config::KS_SHIELD = env_int("KS_SHIELD", Config::KS_SHIELD);
        Config::KS_DEFENDER = env_int("KS_DEFENDER", Config::KS_DEFENDER);
        Config::KS_INTERACT = env_int("KS_INTERACT", Config::KS_INTERACT);
        Config::KS_DIVISOR = env_int("KS_DIVISOR", Config::KS_DIVISOR);
        Config::KS_KNEE = env_int("KS_KNEE", Config::KS_KNEE);
        Config::KS_CAP = env_int("KS_CAP", Config::KS_CAP);
        Config::KS_FLOOR = env_int("KS_FLOOR", Config::KS_FLOOR);
        Config::KS_PHASE_FULL = env_int("KS_PHASE_FULL", Config::KS_PHASE_FULL);
        Config::KS_PHASE_ZERO = env_int("KS_PHASE_ZERO", Config::KS_PHASE_ZERO);
        Config::KS_PHASE_FLOOR = env_int("KS_PHASE_FLOOR", Config::KS_PHASE_FLOOR);
        Config::KS_NO_QUEEN = env_int("KS_NO_QUEEN", Config::KS_NO_QUEEN);
        Config::ENABLE_KS_SF_WEAK = env_flag("ENABLE_KS_SF_WEAK", Config::ENABLE_KS_SF_WEAK);
        Config::ENABLE_KS_SF_SAFECHECK = env_flag("ENABLE_KS_SF_SAFECHECK", Config::ENABLE_KS_SF_SAFECHECK);
        Config::REALIZ_MAT_K = env_int("REALIZ_MAT_K", Config::REALIZ_MAT_K);
        Config::REALIZ_MAT_THRESH = env_int("REALIZ_MAT_THRESH", Config::REALIZ_MAT_THRESH);
        Config::REALIZ_PHASE_K = env_int("REALIZ_PHASE_K", Config::REALIZ_PHASE_K);
        Config::REALIZ_FLOOR = env_int("REALIZ_FLOOR", Config::REALIZ_FLOOR);
        Config::PASSER_BLOCK_ADV = env_int("PASSER_BLOCK_ADV", Config::PASSER_BLOCK_ADV);
        Config::PASSER_ENEMY_CREDIT_PCT = env_int("PASSER_ENEMY_CREDIT_PCT", Config::PASSER_ENEMY_CREDIT_PCT);
        Config::ENABLE_PASSER_DANGER = env_flag("ENABLE_PASSER_DANGER", Config::ENABLE_PASSER_DANGER);
        Config::PASSER_DANGER_BASE1 = env_int("PASSER_DANGER_BASE1", Config::PASSER_DANGER_BASE1);
        Config::PASSER_DANGER_BASE2 = env_int("PASSER_DANGER_BASE2", Config::PASSER_DANGER_BASE2);
        Config::PASSER_DANGER_BASE3 = env_int("PASSER_DANGER_BASE3", Config::PASSER_DANGER_BASE3);
        Config::PASSER_DANGER_D2 = env_int("PASSER_DANGER_D2", Config::PASSER_DANGER_D2);
        Config::PASSER_DANGER_D4 = env_int("PASSER_DANGER_D4", Config::PASSER_DANGER_D4);
        Config::PASSER_CONTEST_STOP = env_int("PASSER_CONTEST_STOP", Config::PASSER_CONTEST_STOP);
        Config::PASSER_CONTEST_PATH = env_int("PASSER_CONTEST_PATH", Config::PASSER_CONTEST_PATH);
        Config::PASSER_REAR_ENEMY = env_int("PASSER_REAR_ENEMY", Config::PASSER_REAR_ENEMY);
        Config::PASSER_REAR_OWN = env_int("PASSER_REAR_OWN", Config::PASSER_REAR_OWN);
        Config::PASSER_KING_FAR = env_int("PASSER_KING_FAR", Config::PASSER_KING_FAR);
        Config::PASSER_KING_HELP = env_int("PASSER_KING_HELP", Config::PASSER_KING_HELP);
        Config::PASSER_MAG_SCALE = env_int("PASSER_MAG_SCALE", Config::PASSER_MAG_SCALE);
        Config::PASSER_R_CAP = env_int("PASSER_R_CAP", Config::PASSER_R_CAP);
        Config::PASSER_R_FLOOR = env_int("PASSER_R_FLOOR", Config::PASSER_R_FLOOR);
        Config::PASSER_RFLOOR_R5 = env_int("PASSER_RFLOOR_R5", Config::PASSER_RFLOOR_R5);
        Config::PASSER_RFLOOR_R6 = env_int("PASSER_RFLOOR_R6", Config::PASSER_RFLOOR_R6);
        Config::PASSER_RESID_PCT = env_int("PASSER_RESID_PCT", Config::PASSER_RESID_PCT);
        Config::ENABLE_PASSER_ORD_FLOOR = env_flag("ENABLE_PASSER_ORD_FLOOR", Config::ENABLE_PASSER_ORD_FLOOR);
        Config::ENABLE_KS_DEBUG = env_flag("ENABLE_KS_DEBUG", Config::ENABLE_KS_DEBUG);
        Config::ENABLE_PASSER_KRACE_MG = env_flag("ENABLE_PASSER_KRACE_MG", Config::ENABLE_PASSER_KRACE_MG);
        Config::PASSER_KRACE_MG_PCT = env_int("PASSER_KRACE_MG_PCT", Config::PASSER_KRACE_MG_PCT);
        Config::ENABLE_PASSER_V2 = env_flag("ENABLE_PASSER_V2", Config::ENABLE_PASSER_V2);
        Config::ENABLE_PASSER_V3 = env_flag("ENABLE_PASSER_V3", Config::ENABLE_PASSER_V3);
        Config::ENABLE_PASSER_DETECT_SF = env_flag("ENABLE_PASSER_DETECT_SF", Config::ENABLE_PASSER_DETECT_SF);
        Config::PASSER_CANDIDATE_DOCK = env_int("PASSER_CANDIDATE_DOCK", Config::PASSER_CANDIDATE_DOCK);
        Config::CAPG_PAWN_RANK_CLAMP = env_int("CAPG_PAWN_RANK_CLAMP", Config::CAPG_PAWN_RANK_CLAMP);
        Config::ENABLE_KAUFMAN_IMBALANCE = env_flag("ENABLE_KAUFMAN_IMBALANCE", Config::ENABLE_KAUFMAN_IMBALANCE);
        Config::KAUFMAN_SCALE = env_int("KAUFMAN_SCALE", Config::KAUFMAN_SCALE);
        Config::ENABLE_PASSER_BLOCKADE_QUALITY = env_flag("ENABLE_PASSER_BLOCKADE_QUALITY", Config::ENABLE_PASSER_BLOCKADE_QUALITY);
        Config::PASSER_CONTEST_PCT = env_int("PASSER_CONTEST_PCT", Config::PASSER_CONTEST_PCT);
        Config::PASSER_KRACE_MAG = env_int("PASSER_KRACE_MAG", Config::PASSER_KRACE_MAG);
        Config::PV_BOOST_MAG = env_int("PV_BOOST_MAG", Config::PV_BOOST_MAG);
        Config::PV_BOOST_TRIGGER = env_int("PV_BOOST_TRIGGER", Config::PV_BOOST_TRIGGER);
        Config::PV_BOOST_PHASE_K = env_int("PV_BOOST_PHASE_K", Config::PV_BOOST_PHASE_K);
        Config::MOD_FLOOR = env_int("MOD_FLOOR", Config::MOD_FLOOR);
        Config::MOD_CEIL = env_int("MOD_CEIL", Config::MOD_CEIL);
        Config::MOD_MAT_PAWNS = env_int("MOD_MAT_PAWNS", Config::MOD_MAT_PAWNS);
        Config::MOD_MAT_OPPB = env_int("MOD_MAT_OPPB", Config::MOD_MAT_OPPB);
        Config::MOD_LT_BACKING = env_int("MOD_LT_BACKING", Config::MOD_LT_BACKING);
        Config::MOD_PAIR_OPEN = env_int("MOD_PAIR_OPEN", Config::MOD_PAIR_OPEN);
        Config::MOD_KS_BACKING = env_int("MOD_KS_BACKING", Config::MOD_KS_BACKING);
        Config::MOD_KS_CONTROL = env_int("MOD_KS_CONTROL", Config::MOD_KS_CONTROL);
        Config::MOD_KS_REALIZ = env_int("MOD_KS_REALIZ", Config::MOD_KS_REALIZ);
        Config::KS_REALIZ_FLOOR = env_int("KS_REALIZ_FLOOR", Config::KS_REALIZ_FLOOR);
        Config::MOD_PVBOOST_COMP = env_int("MOD_PVBOOST_COMP", Config::MOD_PVBOOST_COMP);
        Config::MOD_PVBOOST_MOB = env_int("MOD_PVBOOST_MOB", Config::MOD_PVBOOST_MOB);
        Config::MOD_PIECES_LEVEL = env_int("MOD_PIECES_LEVEL", Config::MOD_PIECES_LEVEL);
        Config::MOD_PIECES_MAT_THRESH = env_int("MOD_PIECES_MAT_THRESH", Config::MOD_PIECES_MAT_THRESH);
        Config::MOD_PIECES_FLOOR = env_int("MOD_PIECES_FLOOR", Config::MOD_PIECES_FLOOR);
        Config::MOD_PIECES_CONTROL = env_int("MOD_PIECES_CONTROL", Config::MOD_PIECES_CONTROL);
        Config::MOD_PIECES_DEFEND = env_int("MOD_PIECES_DEFEND", Config::MOD_PIECES_DEFEND);
        Config::MOD_PIECES_DEFEND_THRESH = env_int("MOD_PIECES_DEFEND_THRESH", Config::MOD_PIECES_DEFEND_THRESH);
        Config::ENABLE_NPEDGE_DAMP = env_flag("ENABLE_NPEDGE_DAMP", Config::ENABLE_NPEDGE_DAMP);
        Config::NPEDGE_DAMP_LO = env_int("NPEDGE_DAMP_LO", Config::NPEDGE_DAMP_LO);
        Config::NPEDGE_DAMP_HI = env_int("NPEDGE_DAMP_HI", Config::NPEDGE_DAMP_HI);
        Config::NPEDGE_DAMP_MAX = env_int("NPEDGE_DAMP_MAX", Config::NPEDGE_DAMP_MAX);
        Config::NPEDGE_DAMP_TQUIET = env_int("NPEDGE_DAMP_TQUIET", Config::NPEDGE_DAMP_TQUIET);
        Config::ENABLE_NPEDGE_DAMP_EG = env_flag("ENABLE_NPEDGE_DAMP_EG", Config::ENABLE_NPEDGE_DAMP_EG);
        Config::NPEDGE_EG_PIECE_FLOOR = env_int("NPEDGE_EG_PIECE_FLOOR", Config::NPEDGE_EG_PIECE_FLOOR);
        Config::ENABLE_MOBILITY = env_flag("ENABLE_MOBILITY", Config::ENABLE_MOBILITY);
        Config::MOBILITY_SCALE = env_int("MOBILITY_SCALE", Config::MOBILITY_SCALE);
        rebuild_scaled_placement();   // rebuild scaled placement working arrays once from the loaded SCALE_PLACE_* knobs (no per-read division in eval)
        rebuild_scaled_pawn_tables(); // rebuild scaled pawn-structure working arrays from the loaded SCALE_PAWN_* knobs (no per-read division in eval)
        rebuild_ks_tables();          // rebuild the king-safety non-linear danger table + phase-taper from the loaded KS_* knobs (no per-eval division)
        Config::ENABLE_CHEAP_BISHOP_COMPLEX = env_flag("ENABLE_CHEAP_BISHOP_COMPLEX", Config::ENABLE_CHEAP_BISHOP_COMPLEX);
        Config::CHEAP_BISHOP_BLOCK = env_int("CHEAP_BISHOP_BLOCK", Config::CHEAP_BISHOP_BLOCK);
        Config::CHEAP_BISHOP_MOB = env_int("CHEAP_BISHOP_MOB", Config::CHEAP_BISHOP_MOB);
        Config::CHEAP_BISHOP_FWD = env_int("CHEAP_BISHOP_FWD", Config::CHEAP_BISHOP_FWD);
        Config::CHEAP_BISHOP_KING = env_int("CHEAP_BISHOP_KING", Config::CHEAP_BISHOP_KING);
        Config::ENABLE_PIECE_MOBILITY = env_flag("ENABLE_PIECE_MOBILITY", Config::ENABLE_PIECE_MOBILITY);
        Config::SCALE_MOBILITY = env_int("SCALE_MOBILITY", Config::SCALE_MOBILITY);
        Config::ENABLE_CHEAP_ROOK_MOBILITY = env_flag("ENABLE_CHEAP_ROOK_MOBILITY", Config::ENABLE_CHEAP_ROOK_MOBILITY);
        Config::CHEAP_ROOK_MOB = env_int("CHEAP_ROOK_MOB", Config::CHEAP_ROOK_MOB);
        Config::CHEAP_ROOK_FWD = env_int("CHEAP_ROOK_FWD", Config::CHEAP_ROOK_FWD);
        Config::ENABLE_CHEAP_QUEEN_MOBILITY = env_flag("ENABLE_CHEAP_QUEEN_MOBILITY", Config::ENABLE_CHEAP_QUEEN_MOBILITY);
        Config::CHEAP_QUEEN_MOB_MG = env_int("CHEAP_QUEEN_MOB_MG", Config::CHEAP_QUEEN_MOB_MG);
        Config::QUEEN_MOB_SAFE_MG = env_int("QUEEN_MOB_SAFE_MG", Config::QUEEN_MOB_SAFE_MG);
        Config::CHEAP_QUEEN_MOB_EG = env_int("CHEAP_QUEEN_MOB_EG", Config::CHEAP_QUEEN_MOB_EG);
        Config::ENABLE_CHEAP_KNIGHT_MOBILITY = env_flag("ENABLE_CHEAP_KNIGHT_MOBILITY", Config::ENABLE_CHEAP_KNIGHT_MOBILITY);
        Config::CHEAP_KNIGHT_MOB = env_int("CHEAP_KNIGHT_MOB", Config::CHEAP_KNIGHT_MOB);
        // Full per-piece mobility REPLACES the cheap rook/knight/queen surrogates (avoid double-counting mobility).
        if (Config::ENABLE_PIECE_MOBILITY)
        {
            Config::ENABLE_CHEAP_ROOK_MOBILITY = false;
            Config::ENABLE_CHEAP_QUEEN_MOBILITY = false;
            Config::ENABLE_CHEAP_KNIGHT_MOBILITY = false;
        }
        Config::ENABLE_ATTACK_LAYER_CACHE = env_flag("ENABLE_ATTACK_LAYER_CACHE", Config::ENABLE_ATTACK_LAYER_CACHE);
        Config::ENABLE_ATTACK_LAYER_CACHE_MIDGAME = env_flag("ENABLE_ATTACK_LAYER_CACHE_MIDGAME", Config::ENABLE_ATTACK_LAYER_CACHE_MIDGAME);
        Config::ENABLE_SEE_FIX = env_flag("ENABLE_SEE_FIX", Config::ENABLE_SEE_FIX);
        Config::ENABLE_SEE_INCREMENTAL = env_flag("ENABLE_SEE_INCREMENTAL", Config::ENABLE_SEE_INCREMENTAL);
        Config::FUTILITY_EVAL_MODE = env_int("FUTILITY_EVAL_MODE", Config::FUTILITY_EVAL_MODE);
        Config::QSTANDPAT_EVAL_MODE = env_int("QSTANDPAT_EVAL_MODE", Config::QSTANDPAT_EVAL_MODE);
        Config::QDELTA_PERMOVE_MARGIN = env_int("QDELTA_PERMOVE_MARGIN", Config::QDELTA_PERMOVE_MARGIN);
        Config::ENABLE_QDELTA_PERMOVE = env_flag("ENABLE_QDELTA_PERMOVE", Config::ENABLE_QDELTA_PERMOVE);
        // ── V2_PRESET=shipped: the whole shipped eval-v2 configuration behind ONE switch ─────────────────
        // ☠️ Why this exists: v2's shipped config is an env BLOCK, not a set of defaults, so EVAL_ARM=1 on its own
        // silently yields a SKELETON -- MOB_V2_MAG=0 (mobility, v2's largest term, OFF), DRAW_V2_CLASS off,
        // KS_V2_ONSET=0, KS_V2_NO_QUEEN/KS_V2_CHK_Q at 873/780. The owner played exactly that in the UI and lost to
        // SF1.1 a knight up (2026-09-23); those games said nothing about v2.
        // ★ The preset only seeds the values; every knob is read from the environment AFTER this block, so an
        // explicit KEY=VAL still overrides (V2_PRESET=shipped PASSER_V2_MAG=80 works as expected).
        // ⚠️ Opt-in, never a default: RFP_MARGIN=1000 is part of v2's ship and must NOT reach the frozen v1 control,
        // whose default stays untouched. Absent / empty V2_PRESET = today's behaviour, byte-identical.
        // ⚠️ Mirror of `V2=` in selfplay/overnight_runner.sh and §1 of dev_notes/current/EVAL-V2-CURRENT-CONFIG.md --
        // update all three together when a v2 ship changes.
        if (const char *preset = std::getenv("V2_PRESET"); preset && *preset)
        {
            const bool cand = std::strcmp(preset, "candidate") == 0;
            if (std::strcmp(preset, "shipped") == 0 || cand)
            {
                Config::EVAL_ARM = 1;
                Config::KS_V2_ZONE_SF = 1;   Config::KS_V2_XRAY = 1;     Config::KS_V2_COORD = 256;
                // KS re-priced by Texel Fit K1p, KS part only (shipped 2026-09-29; C3 doc §9a-9b): +30 [+3, +59] vs
                // SF18 @250k nodes, ≈ +22 self-play over 3,768 games. Onset kept at 450 (owner rule). Previously
                // WEAK 57 · ADJ 61 · NO_QUEEN 321 · CHK Q/R/B/N 126/122/80/152 · HALF 600 · balance channels all 0.
                // ── FULL KS TUNE step 2 (shipped 2026-10-03; C3 doc §18l/§18o/§18q): KS attack knobs + KS-B shelter/storm
                // fitted JOINTLY on the DEPTH target (SF18 d14 vs our d10 search; `_ks_depth_fit.py` KS_LAMBDA=1e-2).
                // Calibrated SF18@800 +6.0 over 2,000 paired (3/4 seeds +), self-play +17.7 ± 17.9 (≈ +11.7 ± 6.3 combined).
                // Previous (Fit K, 09-29): W N/B/R/Q 31/31/47/78 · COORD 256 · WEAK 64 · ADJ 50 · CHK Q/R/B/N 260/193/141/189
                // · NO_QUEEN 402 · MAX 4000 · HALF 646 · EG 100 · ADJ_INST −12 · UNSAFE 19 · BLOCKERS 0 · FLANK_ATT 11 ·
                // FLANK_ATT2 −1 · KNIGHT_DEF 15 · CONTEST_EXCESS 14 · CONTEST_SQ 30 · CONTEST_SQ_Q 19 · KSB off. ONSET kept 450.
                Config::KS_V2_W_N = 37;      Config::KS_V2_W_B = 40;     Config::KS_V2_W_R = 31;     Config::KS_V2_W_Q = 61;
                Config::KS_V2_COORD = 243;
                Config::KS_V2_WEAK = 78;     Config::KS_V2_ADJ = 49;     Config::KS_V2_NO_QUEEN = 252;
                Config::KS_V2_CHK_Q = 247;   Config::KS_V2_CHK_R = 249;  Config::KS_V2_CHK_B = 155;
                Config::KS_V2_CHK_N = 165;   Config::KS_V2_MAX = 5315;   Config::KS_V2_HALF = 772;
                Config::KS_V2_ONSET = 450;   Config::KS_V2_EG_PCT = 66;
                Config::KS_V2_ADJ_INST = -14;  Config::KS_V2_UNSAFE = 30;       Config::KS_V2_FLANK_ATT = 21;
                Config::KS_V2_FLANK_ATT2 = -3; Config::KS_V2_KNIGHT_DEF = 24;   Config::KS_V2_CONTEST_EXCESS = 11;
                Config::KS_V2_CONTEST_SQ = 39; Config::KS_V2_CONTEST_SQ_Q = 16; Config::KS_V2_BLOCKERS = -20;
                Config::KS_V2_FLANK_DEF = 0;
                Config::KSB_V2 = 1;          // compiled shipped cells (ship_tables_v2.h) unless KSB_V2_FILE is given
                // ── Kaufman census imbalance, Texel-fitted cells (shipped 2026-10-03; C3 doc §18c/§18m/§18p): calibrated
                // SF18@800 +13.1 over 2,000 paired, self-play +11.8 ± 17.9 (≈ +12.5 ± 6.4 combined). Owns the bishop pair
                // (KAUF_V2_PAIR = 1; BPAIR_V2_MAG stays 0). Compiled cells unless KAUF_V2_FILE is given.
                Config::KAUF_V2_MAG = 1000;  Config::KAUF_V2_FORM = 3;   Config::KAUF_V2_PAIR = 1;
                Config::PS_V2_MAG = 100;     Config::PASSER_V2_MAG = 100;
                Config::DRAW_V2_CLASS = true;  Config::DRAW_V2_KPK_EXACT = true;
                Config::MOB_V2_MAG = 600;    Config::MOB_V2_EG_PCT = 125;
                Config::MOB_V2_PIN = true;   Config::MOB_V2_EXCL_LOWRANK = true;
                Config::OUTPOST_V2_PCT = 100;
                Config::BADB_V2_PCT = 100;   Config::BADB_V2_FORM = 1;
                Config::TRAPROOK_V2_PCT = 10;
                Config::WEAKQ_V2_PCT = 25;
                Config::BEHIND_V2_PCT = 25;  Config::BEHIND_V2_FORM = 1;
                Config::PS_V2_WEAKUNOPP_EG = 127;  Config::PS_V2_REAR_DOUBLED = 2;
                // ── CONNECTED PAWNS (shipped 2026-10-04; C3 doc §19e): the SF11-shaped connected term, off since 09-12
                // (§I corpus MSE, "harmful at every magnitude" — right term, ~5× too big), fitted on the DEPTH target
                // (`_conn_depth_fit.py` KNOBS). SF18@800 +20 ± 15 over 1,000 paired · self-play +12.5 ± 17.9 (95%) ⇒
                // ≈ +14.5 ± 7.7 combined. Previously CONN_MAG 0 (SUPPORT 164, EG_RATIO 60 inert).
                Config::PS_V2_CONN_MAG = 21; Config::PS_V2_SUPPORT = 99;  Config::PS_V2_EG_RATIO = 101;
                Config::PST_V2_KING_EG_ONLY = 1;
                Config::PST_V2_TAPERED = 2;
                Config::RFP_MARGIN = 1000;
                // POT (Potential) — "OvD reworked", the owner's v1 long-term-pressure invention — endgame leg: WINNABILITY
                // as the reference engines' multiplicative eg SCALE FACTOR (shipped 2026-10-01; C3 doc §16-16c). vs SF18
                // @250k: +14.9 Elo [+3.4, +26.7] over 2,000 paired games, 4/4 fresh seeds positive; self-play ≈ −2 ± 10
                // (no harm). Fitted on SF18 labels: f = clamp(64 − 37 + 34·leader pawns − 80·[OCB only], 0, 64)/64.
                Config::POT_V2_WIN = 1;
                Config::POT_V2_WIN_BASE = -37;  Config::POT_V2_WIN_SP = 34;  Config::POT_V2_WIN_OCB = -80;
                // ── SHIP GEN 2 — the STRUCTURAL RETUNE (shipped 2026-10-11; queues #50-#52): one hybrid fit (static win% on
                // quiet SF18 d14 labels + the depth target on 137k d10 rows, λ 0.1) of C1 (mobility, pawn structure, passers,
                // placement), KS-B, KFL, KPROT, PX, CONN, Kaufman cells and PST, compiled in ship_tables_v3.h. Self-play @50k
                // +56.6 ± 17.9 (2,000 g) · SF18 @1000 pooled +22 ± 14 (2 seeds × 500) · Mediocre @1 s +10 ± 30 (200 g).
                // V2_SHIP_GEN=1 restores the 10-04 ship exactly (254 / 50,622,239).
                // ── SHIP GEN 3 — retune ROUND 2 on the gen-2 base (shipped 2026-10-12; queues #56-#58): hybrid λ 0.03 with explicit
                // per-phase PIECE VALUES (V2_VAL_*, PST means pinned) — material moved out of the Kaufman products. Tables in
                // ship_tables_v4.h. vs gen 2: self-play +22.8 ± 17.9 (2,000 g) · SF18 @1000 pooled 53.85% vs 52.5% (≈ +9 ± 14)
                // · Mediocre @1 s 51.8% vs 44.5% (200 g). V2_SHIP_GEN=2 restores gen 2 exactly (256 / 47,473,313).
                // ── SHIP GEN 4 — gen 3 + C64 (shipped 2026-10-19, owner's lazy-ship rule: not harmful anywhere, positive where it
                // fires): winnability class cells, pure pawn endings PAWNEND 64, one-minor endings ONEMINOR 16. Depth (own pawn
                // rows) d10 169.9 → 75.6, d12 141.3 → 61.1; games: critical +15.4 ± 26.3, balanced +11.9 / timed +13.3, standard
                // −0.3 ± 17.9, SF18 @1100 −0.25 pts; split by start type both cells pooled z ≈ +2.9 (POT brief §5o). No cycle cost.
                // V2_SHIP_GEN=3 restores gen 3 exactly (259 / 47,869,841).
                // ── SHIP GEN 5 — gen 4 + two search CORRECTNESS fixes (shipped 2026-10-21, owner: ship on pure correctness):
                // B3 FIX_DRAW_EXIT (iterative deepening no longer quits on a 0 score with a repetition in view — at depth 3 it
                // abandoned a won queen) and C1 FIX_QS_CHECK (a checkmate at the q-depth cap scores as mate, not a static eval).
                // No harm shown: the bundle containing both −3 ± 31 (400 g, st=1). Fire counts: B3 in ~1/2 of endgame-critical and
                // ~1/6 of general games, C1 in ~1/4-1/3 (SEARCH-CORRECTNESS-PLAN). Search knobs, so set ONLY here — v1 stays frozen.
                // V2_SHIP_GEN=4 restores gen 4 exactly (258 / 47,689,413).
                // ── GEN 6 (2026-10-24): normal-engine table sizes (set with the table sizing below: TT 2^22, eval / q / move-gen
                // 2^20) and EVAL_CACHE_FORM 2 (the eval cache holds the fixed Black-positive value, so a cached value is right for
                // either side; checkmate scores are not cached). Bench 257 / 47,675,623 at the old sizes; see the register.
                // V2_SHIP_GEN=5 restores gen 5 exactly (258 / 47,689,586).
                // ── GEN 6.3 (2026-10-28): threat-aware quiet ordering THREAT_ORDER_W 100 (10+0.1 +21 twice / 60+0.6 +41.9 self-play,
                // SF18 @1100 53.8% vs 50.4%, Mediocre flat; W 50 and W 200 both below W 100). A search knob, so set only here.
                // THREAT_ORDER_W=0 restores gen 6.2 exactly (257 / 46,196,950).
                // ── GEN 6.4: threats in the eval (middlegame half at 50%, endgame half at full weight) with the static-eval
                // pruning margin tightened to 600; the more accurate eval is what makes the tighter margin safe. Evidence:
                // OPTIMIZATION_LOG, ship checks for candidate C. THREAT_V2_PCT=0 RFP_MARGIN=1000 restores gen 6.3 exactly
                // (256 / 42,263,170).
                // ── GEN 6.5: search correctness fixes, each and the bundle not harmful in games (OPTIMIZATION_LOG, queues
                // #137-#140): the maximizer's null move searches (beta-1, beta); no null move for a side with only pawns
                // (alongside the count rule); a mate on the 100th half-move scores as mate; pawn moves reset the halfmove
                // clock; repetitions are keyed with castling rights and the ep square; killers and the counter move go after
                // the captures instead of being swapped over them; no move-loop pruning while every move so far is mated.
                // All seven at 0 restore gen 6.4 exactly (249 / 36,991,901).
                // ── GEN 6.6 (not kept): mate scores made correct, as one bundle: the TT stores mates as the distance from the
                // stored position; mate-distance pruning, whose cut bounds are remembered; and an unproven mate returned by the
                // null-move cutoff becomes the bound. Not harmful in self-play but below the bar against the outside opponent
                // (OPTIMIZATION_LOG), so it is off here; FIX_TT_MATE=1 FIX_MDP=1 ENABLE_NULL_MATE_CLAMP=1 turn it back on.
                // ── GEN 6.7: gen 6.5 + the TT bound flag of a PVS re-search computed against the window actually searched
                // (a self-play gain, neutral against the outside opponents). Its start-up read defaults to off, so only this
                // preset turns it on; v1 keeps it off. ENABLE_TT_FLAG_FIX=0 restores gen 6.5 exactly (252 / 36,960,934).
                // ── GEN 7: the big retune, stage 1. One hybrid fit of every v2 table (C1, KS-B, KFL, KPROT, PX, CONN, Kaufman
                // cells, PST) and the piece values on 1.19M rows, with the stress slices at half weight; tables compiled in
                // ship_tables_v5.h. Timed self-play +16.0 (+6.2 … +25.8) over 4,000 games, not harmful against the outside
                // opponents (OPTIMIZATION_LOG). V2_SHIP_GEN=6 restores gen 6.7 exactly (251 / 36,859,850).
                Config::V2_SHIP_GEN = env_int("V2_SHIP_GEN", 7);
                if (Config::V2_SHIP_GEN >= 2){
                    Config::C1_V2_FIT = 1;  Config::KFL_V2 = 1;  Config::KPROT_V2 = 1;  Config::PX_V2 = 1;  Config::CONN_V2 = 1;
                }
                if (Config::V2_SHIP_GEN >= 3){
                    // index 1 N · 2 B · 3 R · 4 Q (mp deltas on values[]); the pawn's mg leg is EVAL_V2_PAWN_MG
                    Config::V2_VAL_MG[1] = 17;   Config::V2_VAL_MG[2] = 10;   Config::V2_VAL_MG[3] = -136; Config::V2_VAL_MG[4] = -3;
                    Config::V2_VAL_EG[1] = -70;  Config::V2_VAL_EG[2] = -64;  Config::V2_VAL_EG[3] = 127;  Config::V2_VAL_EG[4] = -68;
                    Config::EVAL_V2_PAWN_MG = 999;
                }
                if (Config::V2_SHIP_GEN >= 4){
                    Config::POT_V2_WIN_PAWNEND = 64;
                    Config::POT_V2_WIN_ONEMINOR = 16;
                }
                if (Config::V2_SHIP_GEN >= 5){
                    Config::FIX_DRAW_EXIT = 1;
                    Config::FIX_QS_CHECK = 1;
                }
                if (Config::V2_SHIP_GEN >= 6){
                    Config::EVAL_CACHE_FORM = 2;
                    Config::THREAT_ORDER_W = 100;
                    Config::THREAT_V2_PCT = 100;  Config::THREAT_V2_MG_PCT = 50;  Config::THREAT_V2_EG_PCT = 100;
                    Config::THREAT_V2_HANGING = 1;  Config::THREAT_V2_KING = 1;  Config::THREAT_V2_PAWN_TARGETS = 1;
                    Config::RFP_MARGIN = 600;
                    Config::FIX_MAX_NULL = 1;  Config::NULL_NPM_GUARD = 2;  Config::FIX_MATE_50 = 1;  Config::FIX_HALFMOVE = 1;
                    Config::FIX_REP_KEY = 1;  Config::FIX_KILLER_SPLICE = 1;  Config::FIX_MATE_GATE = 1;
                    Config::ENABLE_TT_FLAG_FIX = true;
                }
                if (Config::V2_SHIP_GEN >= 7){
                    // the refitted piece values (same layout as gen 3's: mp deltas on values[], the pawn's mg leg separate)
                    Config::V2_VAL_MG[1] = 1;    Config::V2_VAL_MG[2] = 11;   Config::V2_VAL_MG[3] = -128; Config::V2_VAL_MG[4] = -36;
                    Config::V2_VAL_EG[1] = -45;  Config::V2_VAL_EG[2] = -91;  Config::V2_VAL_EG[3] = 135;  Config::V2_VAL_EG[4] = -83;
                    Config::EVAL_V2_PAWN_MG = 1021;
                    // ── GEN 7.1: lazy eval at the stand-pat cutoff, reverse futility and the futility of a child, with the per-ply
                    // records kept across the null move and no lazy exit after a capture or a null move. A speed change: timed
                    // self-play not harmful (+12.9 over 2,000 games), Mediocre not negative (OPTIMIZATION_LOG). Set before the
                    // start-up reads, so LAZY_V2=0 restores gen 7 exactly (246 / 36,509,830).
                    Config::LAZY_V2 = 7;  Config::LAZY_V2_KEEP = 1;  Config::LAZY_V2_GATE = 3;
                    // ── GEN 7.2: the bare-king technique value at SF15.1's scale. K+B+N vs K mated 30 / 30 at 1M nodes (was 1),
                    // two bishops 30 / 30 at 100k (was 15); +0.0009% instructions elsewhere (OPTIMIZATION_LOG). Set before the
                    // start-up read, so MOPUP_V2=0 restores gen 7.1 exactly (247 / 39,852,210).
                    Config::MOPUP_V2 = 100;
                    // ── GEN 7.3: the exchange value of a capture as the move's own (see_move), not the square's, in capture
                    // ordering and the qsearch filter. Self-play +12.7 (95% +1.2 … +24.2) over 2,800 games, SF18 at equal nodes
                    // +2.60 pp (z +1.56), Mediocre +2.33 pp (OPTIMIZATION_LOG). Set before the start-up read, so SEE_PER_MOVE=0
                    // restores gen 7.2 exactly (247 / 39,861,964).
                    Config::SEE_PER_MOVE = 3;
                    // Move generation through processMaskPairsFast: the same list in the same order, about 3.5% less time to
                    // depth (BASELINE_PERF). Set before the start-up read, so MOVEGEN_FAST=0 restores the previous path.
                    Config::MOVEGEN_FAST = 1;
                    // Search v2's negamax interior (search_v2.cpp): the same nodes as the previous interior at fixed depth, about
                    // 3% less time to depth. Set before the start-up read, so SEARCH_ARM=0 restores the previous interior.
                    Config::SEARCH_ARM = 1;
                    // ── GEN 7.4: a near-miss re-search shallower than the move's first search is skipped, so the shallower
                    // score no longer replaces the deeper one (search v2 only). Self-play +38.4 (95% +25.3 … +51.6) over 2,001
                    // games, SF18 at equal nodes +0.20 pp (z +0.12), Mediocre +1.33 pp (OPTIMIZATION_LOG). Set before the
                    // start-up read, so SV2_VERIFY_DEEPER=0 restores gen 7.3 exactly (249 / 37,279,382).
                    Config::SV2_VERIFY_DEEPER = 1;
                    // Eval speed: the piece-count part of the eval cached per exact material, the king-pawn distance from rings,
                    // direct C3 calls, the attack build per piece type, PX skipping a side with no passer, and the placement
                    // detector skipping the counts the C1 values never read. The same score for every position (bench unchanged,
                    // 250 / 37,320,382); 4.7% less bench time for batches 1-2 (BASELINE_PERF). Set before the start-up read, so
                    // EVAL_MAT_CACHE=0,EVAL_FAST=0 restores the previous code paths.
                    Config::EVAL_MAT_CACHE = 1;
                    Config::EVAL_FAST = 31;
                    // ── GEN 7.5: the two halves of the search made symmetric. A reduced move that beats the node's bound is
                    // re-searched at full depth on both sides (A1), the minimizer scouts at its own bound (A2), and the
                    // minimizer-only full window at remaining depth 1 is dropped (A3). Self-play +76.4 (95% +64.4 … +88.6) over
                    // 2,000 games, SF18 at equal nodes +9.63 pp (z +6.07), Mediocre +7.00 pp (OPTIMIZATION_LOG). Set before the
                    // start-up read, so FIX_RESEARCH=0,FIX_MIN_SCOUT=0,FIX_MIN_RD1=0 restores gen 7.4 (250 / 37,320,382).
                    Config::FIX_RESEARCH = 1;
                    Config::FIX_MIN_SCOUT = 1;
                    Config::FIX_MIN_RD1 = 1;
                    // ── GEN 7.6: a shallower near-miss re-search that moves the result to the other side of the node's bound
                    // is settled by one search at full depth, so a shallower result never decides the move alone. Self-play
                    // vs gen 7.5 +18.1 (95% +6.3 … +30.0) over 2,001 games, SF18 at equal nodes +1.40 pp (z +0.90), Mediocre
                    // +1.17 pp (OPTIMIZATION_LOG). Set before the start-up read, so SV2_VERIFY_PROMOTE=0 restores gen 7.5.
                    Config::SV2_VERIFY_PROMOTE = 1;
                    // ── GEN 7.7: qsearch seeds its best score with the stand-pat eval, so a node whose captures are all
                    // pruned returns the eval instead of the mated sentinel (which handed the parent a mate-sized fail-high on
                    // 5-10% of qsearch visits). Self-play vs gen 7.6 +21.9 (95% +10.4 … +33.5) over 2,000 games, SF18 at equal
                    // nodes +3.50 pp (z +2.26), Mediocre −0.50 pp (z −0.27) (OPTIMIZATION_LOG). Read again after the preset,
                    // so ENABLE_QSTANDPAT_SEED=0 restores gen 7.6 (246 / 35,138,434).
                    Config::ENABLE_QSTANDPAT_SEED = true;
                    // Move-ordering sort on unique 64-bit keys (score, then build order) with a compare-exchange network and
                    // branch-free merges: exactly the stable sort's order, so the same moves; 1.1% less pinned bench time
                    // (BASELINE_PERF). Set before the start-up read, so SORT_KEYED=0 restores the previous sort.
                    Config::SORT_KEYED = 1;
                    // ── GEN 7.8: the phase H correctness fixes, each restoring a statable invariant, confirmed together as
                    // not harmful (hygiene rule, JUDGING-SEARCH-IDEAS §4). The futility fail-soft bound is the futility value
                    // (S2-3); the root loop cuts after move 0 by its own rule (S2-6); middlegame roots take an explicit history
                    // decay interval (S2-5); an in-check horizon takes qsearch (S2-2); the sweep-3 set (S2-8, S2-11, S2-16,
                    // S2-17, S2-32); the pre-search scouts at its own bound and stores honest flags (S2-4, S2-10); stale PV rows
                    // are cleared (S2-7, S2-18). Plus the time manager's iteration cap (S2-33b): an iteration in which nothing
                    // has put the best move in doubt stops at 3x the scaled optimum. Bundle vs gen 7.7 (both with the cap):
                    // self-play +0.9 (95% -10.9 … +12.7) over 2,000 games, SF18 + SF1.1 at equal nodes +1.60 pp (z +1.00)
                    // (OPTIMIZATION_LOG, #298). Set before the start-up reads, so all of these at 0 restore gen 7.7 exactly
                    // (254 / 35,922,538).
                    Config::SV2_FUT_BOUND = 1;
                    Config::ROOT_M0_CUT = 1;
                    Config::DECAY_FIX = 3;
                    Config::QPREC_FIX = 3;
                    Config::HYG_FIX = 31;
                    Config::PS_SCOUT_FIX = 1;
                    Config::PS_TT_PROBE_FIX = 1;
                    Config::PS_TT_FLAG_FIX = 1;
                    Config::PV_FIX = 3;
                    Config::TM_ITER_CAP = 300;
                    Config::TM_ITER_FLOOR = 100;
                    // ── GEN 7.9: the reduction carries the guard (S5 Stack D, form B). No reduced scout loses more than 2
                    // plies, and a reduced move that fails low is trusted, with no near-miss re-search: the protection the
                    // near-miss rule gave (it re-searched ~82% of reduced scouts) moves into the reduction itself. At WAC d10
                    // it keeps 9 of the 11 positions only the rule solved, at -18.7% nodes. vs gen 7.8: self-play +35.9
                    // (95% +24.3 … +47.6) over 2,000 games; SF18 + SF1.1 at equal nodes +4.73 pp (z +2.97), each judge
                    // +4.73 pp (OPTIMIZATION_LOG, #305). Set before the start-up
                    // reads, so LMR_RED_CAP=0,VERIFY_MARGIN=16000 restores gen 7.8 exactly (249 / 36,084,605).
                    Config::LMR_RED_CAP = 2;
                    Config::VERIFY_MARGIN = 0;
                    // ── GEN 7.10: a lone minor against pawns is a draw. When the side ahead has no pawns, no rook or queen and
                    // at most one minor, its winnability factor is 0 (the rule SF11 and Ethereal apply as a replacement), and the
                    // cap acts after the confidence cells, so the ONEMINOR cell no longer raises it again (it had left 43 / 64 of
                    // the eval standing). Tablebase check: 4,100 positions of the class, one real win (a mate in 7, still found
                    // under the cap). vs gen 7.9: 868 games from lone-minor starts +9.6 (95% +3.2 … +16.0); UHO self-play +4.9
                    // (95% -5.8 … +15.6) over 2,000 games; the outside judges not harmful; shipped on the hygiene bar
                    // (OPTIMIZATION_LOG, #309). Set before the start-up reads, so POT_V2_CAP_LAST=0,POT_V2_WIN_LONEMINOR=0
                    // restores gen 7.9 exactly (254 / 29,326,311).
                    Config::POT_V2_CAP_LAST = 1;
                    Config::POT_V2_WIN_LONEMINOR = -64;
                    // ── GEN 7.11: the depth-graded reduction (LMR_FRAC 2) with the search constants tuned jointly on top of
                    // it. A quiet move with no history record reduces more (the statScore re-centre), late-move pruning starts
                    // one move later, history learns a little faster and the reverse-futility margin is slightly tighter; the
                    // tree is about 5% smaller per ply than with the reduction alone. Evidence: OPTIMIZATION_LOG (#316). Set
                    // before the start-up reads (STATSCORE_OFFSET and LMP_BASE are read again after the preset), so
                    // LMR_FRAC=0,RFP_MARGIN=600,LMP_BASE=1,STATSCORE_OFFSET=0,HISTORY_BONUS_SCALE=100 restores gen 7.10 exactly.
                    Config::LMR_FRAC = 2;
                    Config::RFP_MARGIN = 570;
                    Config::LMP_BASE = 2;
                    Config::STATSCORE_OFFSET = 422;
                    Config::HISTORY_BONUS_SCALE = 109;
                    // ── GEN 7.12: reverse futility by improving, with correction history (S4 "coie"). The static eval is
                    // computed at every node out of check, so "improving" (better for the side to move than two plies ago) is
                    // defined everywhere, and an improving node cuts one margin step earlier. The node-entry eval is nudged by
                    // correction history (pawn, white non-pawn and black non-pawn tables) with the fixed learning: quiet
                    // cutoffs, every fail-low, the pruned-move bound, a cutoff's lesson at 40%; not at the stand-pat, where it
                    // made a fifth more wrong cuts (#339). vs gen 7.11: self-play +22.1 (95% +10.7 … +33.5) over 2,001 games;
                    // 40+0.4 +13.9 (95% -1.7 … +29.6); SF18 + SF1.1 at equal nodes +1.6 pp pooled (z +1.03; SF18 -0.4,
                    // SF1.1 +3.6) (OPTIMIZATION_LOG, #341). Set before the start-up reads, so
                    // RFP_IMPROVING_PCT=0,SV2_NODE_EVAL_ALL=0,CORR2=0 restores gen 7.11 exactly (252 / 23,695,629).
                    Config::RFP_IMPROVING_PCT = 100;
                    Config::SV2_NODE_EVAL_ALL = 1;
                    Config::CORR2 = 1;
                    Config::CORR2_QS = 0;
                    Config::CORR2_WP = 350;
                    Config::CORR2_WN = 400;
                    Config::CORR2_LEARN = 7;
                    Config::CORR2_CUT_PCT = 40;
                    // ── GEN 7.13: history hygiene (S3 H1). Every history write is a gravity update and a node credits its
                    // quiet moves only when it raised its bound (bit 1); the cutoff bonus is a capped linear function of depth
                    // (bit 2); the butterfly and capture tables age once per search (bit 4). The tables now spread to about
                    // +-7,000 instead of sitting near zero, so the statScore centre and slope are re-fitted from its profile
                    // (offset 422 -> 2952, divisor 683 -> 4779). vs gen 7.12: self-play +42.6 (95% +31.3 … +54.0) over 2,000
                    // games; 40+0.4 +35.6 (95% +19.7 … +51.5); SF18 + SF1.1 at fixed nodes +2.84 pp pooled (z +1.73)
                    // (OPTIMIZATION_LOG, #349). Set before the start-up reads (all three are read again after the preset), so
                    // HIST_H1=0,STATSCORE_OFFSET=422,STATSCORE_DIVISOR=683 restores gen 7.12 exactly (253 / 21,484,635).
                    Config::HIST_H1 = 7;
                    Config::STATSCORE_OFFSET = 2952;
                    Config::STATSCORE_DIVISOR = 4779;
                    // ── GEN 7.14: the singular extension with its exclusion search isolated and its two node savers (S5). The
                    // stored move is searched one ply deeper when no other move reaches the stored score minus 12 a ply in a
                    // half-depth search without it. That search leaves the caller's list, gates and tables alone (ISO 15). A test
                    // that does not extend is used: when another move also reaches beta the node returns (multi-cut), and when
                    // the stored score is at or above beta the stored move is searched SINGULAR_NEG_EXT (2) plies shallower
                    // (negative extension).
                    // vs gen 7.13: self-play +23.5 (95% +15.6 … +31.4) over 4,000 games; 40+0.4 +20.5 (95% +5.2 … +35.9);
                    // SF18 +2.6 pp (z +1.35), SF1.1 +2.0 pp (z +0.94) over 750 games each (OPTIMIZATION_LOG, #358 / #359).
                    // Set before the start-up reads, so ENABLE_SINGULAR=0 restores gen 7.13 exactly (254 / 20,379,868).
                    Config::ENABLE_SINGULAR = true;
                    Config::SINGULAR_ISO = 15;
                    Config::SINGULAR_MARGIN = 12;
                    Config::SINGULAR_REST = 3;
                    // ── GEN 7.15: losing captures get less work. A capture that loses its own exchange (capture_loss) is searched two
                    // plies shallower first, from 4 plies left at null-window nodes, unless it is the first move, gives check or answers
                    // one; it is searched again at full depth when it beats alpha. Such captures held 12-17% of the nodes and beat alpha
                    // about once in 200. The capture-history bar is at the table's own limit, so it never holds a reduction back.
                    // Set before the start-up reads, so CAPT_LOSING_LMR=0,SEE_PRUNE_CAPTURE_SLOPE=0 restores gen 7.14 exactly
                    // (250 / 20,978,963). +14.7 over 4,000 games at 10+0.1, +9.4 over 1,001 at 40+0.4: OPTIMIZATION_LOG 12-24.
                    Config::CAPT_LOSING_LMR = 2;
                    Config::CAPT_LMR_HIST_BAR = 16384;
                    // A capture is skipped when its exchange loses more than 0.7 pawn for each ply left (it was more than a pawn at 1-3
                    // plies left): small sacrifices are searched again near the leaves, large losses are skipped deeper. Past 3 plies left
                    // a capture that gives check is never skipped (without that, 11 of 300 WAC positions are lost).
                    Config::SEE_PRUNE_CAPTURE_SLOPE = 700;
                    Config::SEE_PRUNE_CAPTURE_GUARD = Config::CAPT_GUARD_CHECK;
                }
                // ── V2_PRESET=candidate (2026-10-18, owner's "LAZY SHIP"): the DEVELOPMENT BASE = the official ship + items that
                // are NOT HARMFUL and positive where they fire but not yet proven alone (narrow-item pool). New items are tested on
                // top of it and every bundle contains it. ☠️ REVOKE an item the moment any test shows it harmful.
                // Pool EMPTY since 2026-10-19 (C64 moved into gen 4) ⇒ candidate == shipped until the next item enters.
                if (cand){
                }
            }
            else
                std::cerr << "☠️ V2_PRESET=" << preset << " is unknown (expected: shipped | candidate) -- ignored." << std::endl;
        }
        Config::V2_SHIP_GEN = env_int("V2_SHIP_GEN", Config::V2_SHIP_GEN);
        // read again after the preset so the environment can still turn the shipped value off (the first read is above)
        Config::ENABLE_NULL_MATE_CLAMP = env_flag("ENABLE_NULL_MATE_CLAMP", Config::ENABLE_NULL_MATE_CLAMP);
        Config::ENABLE_TT_FLAG_FIX = env_flag("ENABLE_TT_FLAG_FIX", Config::ENABLE_TT_FLAG_FIX);
        Config::ENABLE_QSTANDPAT_SEED = env_flag("ENABLE_QSTANDPAT_SEED", Config::ENABLE_QSTANDPAT_SEED);
        Config::ENABLE_RFP = env_flag("ENABLE_RFP", Config::ENABLE_RFP);
        Config::RFP_MARGIN = env_int("RFP_MARGIN", Config::RFP_MARGIN);
        // all three first read before the preset; read again so the environment can still override the shipped value
        Config::STATSCORE_OFFSET = env_int("STATSCORE_OFFSET", Config::STATSCORE_OFFSET);
        Config::STATSCORE_DIVISOR = env_int("STATSCORE_DIVISOR", Config::STATSCORE_DIVISOR);
        if (Config::STATSCORE_DIVISOR < 1)
            Config::STATSCORE_DIVISOR = 1;
        Config::LMP_BASE = env_int("LMP_BASE", Config::LMP_BASE);
        Config::NULL_NPM_GUARD = env_int("NULL_NPM_GUARD", Config::NULL_NPM_GUARD);
        Config::NULL_NPM_MIN = env_int("NULL_NPM_MIN", Config::NULL_NPM_MIN);
        Config::PE_PRUNE_GATE = env_flag("PE_PRUNE_GATE", Config::PE_PRUNE_GATE);
        Config::PE_PASSER_EXT = env_int("PE_PASSER_EXT", Config::PE_PASSER_EXT);
        Config::RFP_MIN_DEPTH = env_int("RFP_MIN_DEPTH", Config::RFP_MIN_DEPTH);
        Config::RFP_MAX_DEPTH = env_int("RFP_MAX_DEPTH", Config::RFP_MAX_DEPTH);
        Config::RFP_EVAL_MODE = env_int("RFP_EVAL_MODE", Config::RFP_EVAL_MODE);
        Config::RFP_RETURN_BLEND = env_int("RFP_RETURN_BLEND", Config::RFP_RETURN_BLEND);
        Config::RAZOR_MARGIN = env_int("RAZOR_MARGIN", Config::RAZOR_MARGIN);
        Config::RAZOR_SLOPE = env_int("RAZOR_SLOPE", Config::RAZOR_SLOPE);
        Config::RAZOR_MIN_RD = env_int("RAZOR_MIN_RD", Config::RAZOR_MIN_RD);
        Config::RAZOR_MAX_RD = env_int("RAZOR_MAX_RD", Config::RAZOR_MAX_RD);
        Config::RAZOR_VERIFY = env_int("RAZOR_VERIFY", Config::RAZOR_VERIFY);
        Config::RFP_IMPROVING_PCT = env_int("RFP_IMPROVING_PCT", Config::RFP_IMPROVING_PCT);
        Config::SV2_NODE_EVAL_ALL = env_int("SV2_NODE_EVAL_ALL", Config::SV2_NODE_EVAL_ALL);
        Config::LMP_NOTIMP_CUT = env_int("LMP_NOTIMP_CUT", Config::LMP_NOTIMP_CUT);
        Config::LMR_NOTIMP_RED = env_int("LMR_NOTIMP_RED", Config::LMR_NOTIMP_RED);
        Config::ENABLE_NULL_EVAL_GATE = env_flag("ENABLE_NULL_EVAL_GATE", Config::ENABLE_NULL_EVAL_GATE);
        Config::ENABLE_PROBCUT = env_flag("ENABLE_PROBCUT", Config::ENABLE_PROBCUT);
        Config::PROBCUT_MARGIN = env_int("PROBCUT_MARGIN", Config::PROBCUT_MARGIN);
        Config::PROBCUT_MIN_DEPTH = env_int("PROBCUT_MIN_DEPTH", Config::PROBCUT_MIN_DEPTH);
        Config::PROBCUT_DEPTH_REDUCTION = env_int("PROBCUT_DEPTH_REDUCTION", Config::PROBCUT_DEPTH_REDUCTION);
        Config::PROBCUT_CANDIDATES = env_int("PROBCUT_CANDIDATES", Config::PROBCUT_CANDIDATES);
        Config::ENABLE_PROBCUT_NO_TT_STORE = env_flag("ENABLE_PROBCUT_NO_TT_STORE", Config::ENABLE_PROBCUT_NO_TT_STORE);
        Config::ENABLE_SINGULAR = env_flag("ENABLE_SINGULAR", Config::ENABLE_SINGULAR);
        Config::SINGULAR_MARGIN = env_int("SINGULAR_MARGIN", Config::SINGULAR_MARGIN);
        Config::SINGULAR_MIN_DEPTH = env_int("SINGULAR_MIN_DEPTH", Config::SINGULAR_MIN_DEPTH);
        Config::SINGULAR_MAX_EXT = env_int("SINGULAR_MAX_EXT", Config::SINGULAR_MAX_EXT);
        Config::SINGULAR_ISO = env_int("SINGULAR_ISO", Config::SINGULAR_ISO);
        Config::SINGULAR_REST = env_int("SINGULAR_REST", Config::SINGULAR_REST);
        if (Config::SINGULAR_REST < 0 || Config::SINGULAR_REST > Config::SING_REST_MAX){
            std::cerr << "☠️ SINGULAR_REST must be 0-" << Config::SING_REST_MAX << " -- restoring 0.\n";
            Config::SINGULAR_REST = 0;
        }
        Config::SINGULAR_NEG_EXT = std::max(1, env_int("SINGULAR_NEG_EXT", Config::SINGULAR_NEG_EXT));
        Config::SEE_PRUNE_CAPTURE_SLOPE = env_int("SEE_PRUNE_CAPTURE_SLOPE", Config::SEE_PRUNE_CAPTURE_SLOPE);
        Config::SEE_PRUNE_CAPTURE_GUARD = env_int("SEE_PRUNE_CAPTURE_GUARD", Config::SEE_PRUNE_CAPTURE_GUARD);
        Config::CAPT_LOSING_LMR = env_int("CAPT_LOSING_LMR", Config::CAPT_LOSING_LMR);
        if (Config::CAPT_LOSING_LMR < 0 || Config::CAPT_LOSING_LMR > Config::CAPT_LOSING_LMR_MAX){
            std::cerr << "☠️ CAPT_LOSING_LMR must be 0-" << Config::CAPT_LOSING_LMR_MAX << " -- restoring 0.\n";
            Config::CAPT_LOSING_LMR = 0;
        }
        Config::CAPT_LMR_MIN_RD = std::max(Config::CAPT_LMR_MIN_RD_FLOOR, env_int("CAPT_LMR_MIN_RD", Config::CAPT_LMR_MIN_RD));
        Config::CAPT_LMR_HIST_BAR = env_int("CAPT_LMR_HIST_BAR", Config::CAPT_LMR_HIST_BAR);
        Config::ENABLE_CUTNODE_PROBE = env_flag("ENABLE_CUTNODE_PROBE", Config::ENABLE_CUTNODE_PROBE);
        Config::EVAL_NOISE_SIGMA = env_int("EVAL_NOISE_SIGMA", Config::EVAL_NOISE_SIGMA);
        Config::ENABLE_ORACLE_EVAL = env_flag("ENABLE_ORACLE_EVAL", Config::ENABLE_ORACLE_EVAL);
        Config::ORACLE_CLASSICAL = env_flag("ORACLE_CLASSICAL", Config::ORACLE_CLASSICAL);
        Config::ORACLE_SCALE = env_int("ORACLE_SCALE", Config::ORACLE_SCALE);

        Config::EVAL_ARM = env_int("EVAL_ARM", Config::EVAL_ARM);
        Config::EVAL_V2_RUNG = env_int("EVAL_V2_RUNG", Config::EVAL_V2_RUNG);
        Config::EVAL_V2_PAWN_MG = env_int("EVAL_V2_PAWN_MG", Config::EVAL_V2_PAWN_MG);
        Config::KS_V2_MAX = env_int("KS_V2_MAX", Config::KS_V2_MAX);
        Config::KS_V2_HALF = env_int("KS_V2_HALF", Config::KS_V2_HALF);
        Config::KS_V2_COORD = env_int("KS_V2_COORD", Config::KS_V2_COORD);
        Config::KS_V2_ATT_PROFILE = env_int("KS_V2_ATT_PROFILE", Config::KS_V2_ATT_PROFILE);
        Config::KS_V2_WEAK = env_int("KS_V2_WEAK", Config::KS_V2_WEAK);
        Config::KS_V2_ADJ = env_int("KS_V2_ADJ", Config::KS_V2_ADJ);
        Config::KS_V2_CHK_Q = env_int("KS_V2_CHK_Q", Config::KS_V2_CHK_Q);
        Config::KS_V2_CHK_R = env_int("KS_V2_CHK_R", Config::KS_V2_CHK_R);
        Config::KS_V2_CHK_B = env_int("KS_V2_CHK_B", Config::KS_V2_CHK_B);
        Config::KS_V2_CHK_N = env_int("KS_V2_CHK_N", Config::KS_V2_CHK_N);
        Config::KS_V2_NO_QUEEN = env_int("KS_V2_NO_QUEEN", Config::KS_V2_NO_QUEEN);
        Config::KS_V2_CHK_PROFILE = env_int("KS_V2_CHK_PROFILE", Config::KS_V2_CHK_PROFILE);
        Config::KS_V2_CHK_COUNT = env_int("KS_V2_CHK_COUNT", Config::KS_V2_CHK_COUNT);
        Config::KS_V2_ONSET = env_int("KS_V2_ONSET", Config::KS_V2_ONSET);
        Config::KS_V2_ZONE_SF = env_int("KS_V2_ZONE_SF", Config::KS_V2_ZONE_SF);
        Config::KS_V2_XRAY = env_int("KS_V2_XRAY", Config::KS_V2_XRAY);
        Config::KS_V2_PAWN_ATT = env_int("KS_V2_PAWN_ATT", Config::KS_V2_PAWN_ATT);
        // ── rung 2a: pawn structure (eval v2) ──────────────────────────────────────────────────
        Config::PS_V2_MAG = env_int("PS_V2_MAG", Config::PS_V2_MAG);
        Config::PS_V2_CONN_FORM = env_int("PS_V2_CONN_FORM", Config::PS_V2_CONN_FORM);
        Config::PS_V2_CONN_MAG = env_int("PS_V2_CONN_MAG", Config::PS_V2_CONN_MAG);
        Config::PS_V2_CONN_EXCL = env_int("PS_V2_CONN_EXCL", Config::PS_V2_CONN_EXCL);
        Config::PS_V2_FILE_TILT = env_int("PS_V2_FILE_TILT", Config::PS_V2_FILE_TILT);
        Config::PS_V2_TILT_MIN_RANK = env_int("PS_V2_TILT_MIN_RANK", Config::PS_V2_TILT_MIN_RANK);
        Config::PS_V2_SUPPORT = env_int("PS_V2_SUPPORT", Config::PS_V2_SUPPORT);
        Config::PS_V2_CONN_FLAT = env_int("PS_V2_CONN_FLAT", Config::PS_V2_CONN_FLAT);
        Config::PS_V2_EG_RATIO = env_int("PS_V2_EG_RATIO", Config::PS_V2_EG_RATIO);
        Config::PS_V2_DOUBLED_MG = env_int("PS_V2_DOUBLED_MG", Config::PS_V2_DOUBLED_MG);
        Config::PS_V2_DOUBLED_EG = env_int("PS_V2_DOUBLED_EG", Config::PS_V2_DOUBLED_EG);
        Config::PS_V2_ISOLATED_MG = env_int("PS_V2_ISOLATED_MG", Config::PS_V2_ISOLATED_MG);
        Config::PS_V2_ISOLATED_EG = env_int("PS_V2_ISOLATED_EG", Config::PS_V2_ISOLATED_EG);
        Config::PS_V2_BACKWARD_MG = env_int("PS_V2_BACKWARD_MG", Config::PS_V2_BACKWARD_MG);
        Config::PS_V2_BACKWARD_EG = env_int("PS_V2_BACKWARD_EG", Config::PS_V2_BACKWARD_EG);
        Config::PS_V2_WEAKUNOPP_MG = env_int("PS_V2_WEAKUNOPP_MG", Config::PS_V2_WEAKUNOPP_MG);
        Config::PS_V2_WEAKUNOPP_EG = env_int("PS_V2_WEAKUNOPP_EG", Config::PS_V2_WEAKUNOPP_EG);
        // ── rung 2b: passed pawns ──────────────────────────────────────────────────────────────
        Config::PASSER_V2_MAG = env_int("PASSER_V2_MAG", Config::PASSER_V2_MAG);
        Config::PASSER_V2_MIN_RANK = env_int("PASSER_V2_MIN_RANK", Config::PASSER_V2_MIN_RANK);
        Config::PASSER_V2_KING_THEM = env_int("PASSER_V2_KING_THEM", Config::PASSER_V2_KING_THEM);
        Config::PASSER_V2_KING_US = env_int("PASSER_V2_KING_US", Config::PASSER_V2_KING_US);
        Config::PASSER_V2_CAND_PCT = env_int("PASSER_V2_CAND_PCT", Config::PASSER_V2_CAND_PCT);
        Config::PASSER_V2_MG_PCT = env_int("PASSER_V2_MG_PCT", Config::PASSER_V2_MG_PCT);
        Config::PASSER_V2_EG_PCT = env_int("PASSER_V2_EG_PCT", Config::PASSER_V2_EG_PCT);
        Config::PASSER_V2_PATH_PCT = env_int("PASSER_V2_PATH_PCT", Config::PASSER_V2_PATH_PCT);
        Config::PST_V2_KING_EG_ONLY = env_int("PST_V2_KING_EG_ONLY", Config::PST_V2_KING_EG_ONLY);
        Config::PST_V2_TAPERED = env_int("PST_V2_TAPERED", Config::PST_V2_TAPERED);
        Config::PST_V2_ZERO = env_int("PST_V2_ZERO", Config::PST_V2_ZERO);
        v2_pst_init();   // after rebuild_scaled_placement(): the defaults are copied from the final placement layer
        Config::KS_V2_EG_PCT = env_int("KS_V2_EG_PCT", Config::KS_V2_EG_PCT);
        Config::PS_V2_REAR_DOUBLED = env_int("PS_V2_REAR_DOUBLED", Config::PS_V2_REAR_DOUBLED);
        Config::EVAL_V2_PAIR = env_int("EVAL_V2_PAIR", Config::EVAL_V2_PAIR);
        Config::TEMPO_V2_MG = env_int("TEMPO_V2_MG", Config::TEMPO_V2_MG);
        Config::TEMPO_V2_EG = env_int("TEMPO_V2_EG", Config::TEMPO_V2_EG);
        Config::DRAW_V2_CLASS = env_flag("DRAW_V2_CLASS", Config::DRAW_V2_CLASS);
        Config::DRAW_V2_KPK = env_flag("DRAW_V2_KPK", Config::DRAW_V2_KPK);
        Config::DRAW_V2_KPK_EXACT = env_flag("DRAW_V2_KPK_EXACT", Config::DRAW_V2_KPK_EXACT);
        // ── slice 2: mobility + rook files ─────────────────────────────────────────────────────
        Config::MOB_V2_MAG = env_int("MOB_V2_MAG", Config::MOB_V2_MAG);
        Config::MOB_V2_EXCL_QUEEN = env_flag("MOB_V2_EXCL_QUEEN", Config::MOB_V2_EXCL_QUEEN);
        Config::MOB_V2_EXCL_LOWRANK = env_flag("MOB_V2_EXCL_LOWRANK", Config::MOB_V2_EXCL_LOWRANK);
        Config::MOB_V2_TABLE = env_int("MOB_V2_TABLE", Config::MOB_V2_TABLE);
        Config::MOB_V2_EG_PCT = env_int("MOB_V2_EG_PCT", Config::MOB_V2_EG_PCT);
        Config::MOB_V2_PIN = env_flag("MOB_V2_PIN", Config::MOB_V2_PIN);
        Config::MOB_V2_SAFE = env_int("MOB_V2_SAFE", Config::MOB_V2_SAFE);
        if (Config::MOB_V2_SAFE < 0 || Config::MOB_V2_SAFE > 2){
            std::cerr << "☠️ MOB_V2_SAFE must be 0-2 -- restoring 0.\n";
            Config::MOB_V2_SAFE = 0;
        }
        if (Config::MOB_V2_TABLE < 0 || Config::MOB_V2_TABLE > 3){
            std::cerr << "☠️ MOB_V2_TABLE must be 0-3 -- restoring 0 (SF11).\n";
            Config::MOB_V2_TABLE = 0;
        }
        if (Config::MOB_V2_EG_PCT < 0){
            std::cerr << "☠️ MOB_V2_EG_PCT must be >= 0 -- restoring 100.\n";
            Config::MOB_V2_EG_PCT = 100;
        }
        Config::ROOKFILE_V2_OPEN = env_int("ROOKFILE_V2_OPEN", Config::ROOKFILE_V2_OPEN);
        Config::ROOKFILE_V2_SEMI = env_int("ROOKFILE_V2_SEMI", Config::ROOKFILE_V2_SEMI);
        Config::OUTPOST_V2_PCT = env_int("OUTPOST_V2_PCT", Config::OUTPOST_V2_PCT);
        Config::REACH_V2_PCT = env_int("REACH_V2_PCT", Config::REACH_V2_PCT);
        Config::BEHIND_V2_PCT = env_int("BEHIND_V2_PCT", Config::BEHIND_V2_PCT);
        Config::BEHIND_V2_FORM = env_int("BEHIND_V2_FORM", Config::BEHIND_V2_FORM);
        Config::BADB_V2_PCT = env_int("BADB_V2_PCT", Config::BADB_V2_PCT);
        Config::LONGDIAG_V2_PCT = env_int("LONGDIAG_V2_PCT", Config::LONGDIAG_V2_PCT);
        Config::TRAPROOK_V2_PCT = env_int("TRAPROOK_V2_PCT", Config::TRAPROOK_V2_PCT);
        Config::WEAKQ_V2_PCT = env_int("WEAKQ_V2_PCT", Config::WEAKQ_V2_PCT);
        Config::OUTPOST_V2_FORM = env_int("OUTPOST_V2_FORM", Config::OUTPOST_V2_FORM);
        Config::BADB_V2_FORM = env_int("BADB_V2_FORM", Config::BADB_V2_FORM);
        Config::TRAPROOK_V2_FORM = env_int("TRAPROOK_V2_FORM", Config::TRAPROOK_V2_FORM);
        Config::LATENT_V2_PCT = env_int("LATENT_V2_PCT", Config::LATENT_V2_PCT);
        // ── slice 3: bishop pair ───────────────────────────────────────────────────────────────
        Config::BPAIR_V2_MAG = env_int("BPAIR_V2_MAG", Config::BPAIR_V2_MAG);
        Config::BPAIR_V2_FORM = env_int("BPAIR_V2_FORM", Config::BPAIR_V2_FORM);
        if (Config::BPAIR_V2_MAG < 0){
            std::cerr << "☠️ BPAIR_V2_MAG must be >= 0 (it is a millipawn value) -- restoring 0.\n";
            Config::BPAIR_V2_MAG = 0;
        }
        if (Config::BPAIR_V2_FORM < 0 || Config::BPAIR_V2_FORM > 2){
            std::cerr << "☠️ BPAIR_V2_FORM must be 0-2 -- restoring 0 (flat).\n";
            Config::BPAIR_V2_FORM = 0;
        }
        // ── slice 3: Kaufman / polynomial material imbalance ───────────────────────────────────
        Config::KAUF_V2_MAG = env_int("KAUF_V2_MAG", Config::KAUF_V2_MAG);
        Config::MCL_V2 = env_int("MCL_V2", Config::MCL_V2);
        Config::MCL_V2_Q0 = env_int("MCL_V2_Q0", Config::MCL_V2_Q0);
        Config::MCL_V2_QR = env_int("MCL_V2_QR", Config::MCL_V2_QR);
        Config::MCL_V2_QM = env_int("MCL_V2_QM", Config::MCL_V2_QM);
        Config::MCL_V2_QP = env_int("MCL_V2_QP", Config::MCL_V2_QP);
        Config::MCL_V2_R2M = env_int("MCL_V2_R2M", Config::MCL_V2_R2M);
        Config::MCL_V2_MP0 = env_int("MCL_V2_MP0", Config::MCL_V2_MP0);
        Config::MCL_V2_MPP = env_int("MCL_V2_MPP", Config::MCL_V2_MPP);
        Config::MCL_V2_PAIR = env_int("MCL_V2_PAIR", Config::MCL_V2_PAIR);
        Config::KAUF_V2_PAIR = env_int("KAUF_V2_PAIR", Config::KAUF_V2_PAIR);
        if (Config::KAUF_V2_MAG < 0){
            std::cerr << "☠️ KAUF_V2_MAG must be >= 0 (1000 == SF's own scale in our millipawns) -- restoring 0.\n";
            Config::KAUF_V2_MAG = 0;
        }
        if (Config::KAUF_V2_PAIR < 0 || Config::KAUF_V2_PAIR > 1){
            std::cerr << "☠️ KAUF_V2_PAIR must be 0 or 1 -- restoring 1 (Kaufman owns the pair, as SF does).\n";
            Config::KAUF_V2_PAIR = 1;
        }
        Config::KAUF_V2_FORM = env_int("KAUF_V2_FORM", Config::KAUF_V2_FORM);
        if (Config::KAUF_V2_FORM < 0 || Config::KAUF_V2_FORM > 3){
            std::cerr << "☠️ KAUF_V2_FORM must be 0 (SF11 verbatim), 1 (v1 fitted, DIAGNOSTIC), 2 (derived "
                         "per-piece value-ratio rescale) or 3 (Texel-fitted cells from KAUF_V2_FILE) -- restoring 0.\n";
            Config::KAUF_V2_FORM = 0;
        }
        Config::TIER2_V2_MAG = env_int("TIER2_V2_MAG", Config::TIER2_V2_MAG);
        if (Config::TIER2_V2_MAG < 0){
            std::cerr << "☠️ TIER2_V2_MAG must be >= 0 (a PERCENT of SF's scale; 100 == SF's own) -- restoring 0.\n";
            Config::TIER2_V2_MAG = 0;
        }
        Config::MOPUP_V2 = env_int("MOPUP_V2", Config::MOPUP_V2);
        if (Config::MOPUP_V2 < 0){
            std::cerr << "☠️ MOPUP_V2 must be >= 0 (a PERCENT of SF's scale; 100 == SF's own) -- restoring 0.\n";
            Config::MOPUP_V2 = 0;
        }
        if (Config::KAUF_V2_MAG > 0 && Config::KAUF_V2_FORM == 1)
            std::cerr << "⚠️ KAUF_V2_FORM=1 uses v1's FITTED tables -- DIAGNOSTIC ONLY, not a ship candidate.\n";
        // ⚠️ Double-pay guard: SF prices the bishop pair ONLY inside the imbalance matrix. If both owners are
        // live the pair is paid twice, which is the one-owner-per-concept violation this rebuild exists to avoid.
        if (Config::KAUF_V2_MAG > 0 && Config::KAUF_V2_PAIR != 0 && Config::BPAIR_V2_MAG > 0)
            std::cerr << "⚠️ KAUF_V2_PAIR=1 AND BPAIR_V2_MAG>0: the bishop pair is being paid TWICE. "
                         "Set one of them to 0 (SF prices the pair only inside the imbalance matrix).\n";
        // ── slice 3: space ─────────────────────────────────────────────────────────────────────
        Config::SPACE_V2_MAG = env_int("SPACE_V2_MAG", Config::SPACE_V2_MAG);
        Config::SPACE_V2_REGION = env_int("SPACE_V2_REGION", Config::SPACE_V2_REGION);
        Config::SPACE_V2_SAFE = env_int("SPACE_V2_SAFE", Config::SPACE_V2_SAFE);
        Config::SPACE_V2_WEIGHT = env_int("SPACE_V2_WEIGHT", Config::SPACE_V2_WEIGHT);
        Config::SPACE_V2_BEHIND = env_flag("SPACE_V2_BEHIND", Config::SPACE_V2_BEHIND);
        Config::SPACE_V2_GATE_PCT = env_int("SPACE_V2_GATE_PCT", Config::SPACE_V2_GATE_PCT);
        if (Config::SPACE_V2_MAG < 0){
            std::cerr << "☠️ SPACE_V2_MAG must be >= 0 -- restoring 0.\n";
            Config::SPACE_V2_MAG = 0;
        }
        if (Config::SPACE_V2_REGION < 0 || Config::SPACE_V2_REGION > 1){
            std::cerr << "☠️ SPACE_V2_REGION must be 0-1 -- restoring 0 (SF own camp).\n";
            Config::SPACE_V2_REGION = 0;
        }
        if (Config::SPACE_V2_SAFE < 0 || Config::SPACE_V2_SAFE > 1){
            std::cerr << "☠️ SPACE_V2_SAFE must be 0-1 -- restoring 0 (SF pawn-attack safety).\n";
            Config::SPACE_V2_SAFE = 0;
        }
        if (Config::SPACE_V2_WEIGHT < 0 || Config::SPACE_V2_WEIGHT > 1){
            std::cerr << "☠️ SPACE_V2_WEIGHT must be 0-1 -- restoring 0 (SF11 quadratic).\n";
            Config::SPACE_V2_WEIGHT = 0;
        }
        if (Config::SPACE_V2_GATE_PCT < 0 || Config::SPACE_V2_GATE_PCT > 100){
            std::cerr << "☠️ SPACE_V2_GATE_PCT must be 0-100 -- restoring 74 (SF11).\n";
            Config::SPACE_V2_GATE_PCT = 74;
        }
        // ── slice 3: threats ──────────────────────────────────────────────────────────────────
        Config::THREAT_V2_PCT = env_int("THREAT_V2_PCT", Config::THREAT_V2_PCT);
        Config::THREAT_V2_MG_PCT = env_int("THREAT_V2_MG_PCT", Config::THREAT_V2_MG_PCT);
        Config::THREAT_V2_EG_PCT = env_int("THREAT_V2_EG_PCT", Config::THREAT_V2_EG_PCT);
        Config::THREAT_V2_GATE = env_int("THREAT_V2_GATE", Config::THREAT_V2_GATE);
        Config::THREAT_V2_HANGING = env_flag("THREAT_V2_HANGING", Config::THREAT_V2_HANGING);
        Config::THREAT_V2_RESTRICT = env_flag("THREAT_V2_RESTRICT", Config::THREAT_V2_RESTRICT);
        Config::THREAT_V2_KING = env_flag("THREAT_V2_KING", Config::THREAT_V2_KING);
        Config::THREAT_V2_PAWN_TARGETS = env_flag("THREAT_V2_PAWN_TARGETS", Config::THREAT_V2_PAWN_TARGETS);
        Config::THREAT_V2_PUSH = env_flag("THREAT_V2_PUSH", Config::THREAT_V2_PUSH);
        if (Config::THREAT_V2_PCT < 0){
            std::cerr << "☠️ THREAT_V2_PCT must be >= 0 -- restoring 0.\n";
            Config::THREAT_V2_PCT = 0;
        }
        if (Config::THREAT_V2_GATE < 0 || Config::THREAT_V2_GATE > 1){
            std::cerr << "☠️ THREAT_V2_GATE must be 0-1 -- restoring 0 (SF stronglyProtected).\n";
            Config::THREAT_V2_GATE = 0;
        }
        if (Config::MOB_V2_MAG < 0){
            std::cerr << "☠️ MOB_V2_MAG must be >= 0 (it is a table RANGE) -- restoring 0.\n";
            Config::MOB_V2_MAG = 0;
        }
        if (Config::PASSER_V2_MIN_RANK < 0 || Config::PASSER_V2_MIN_RANK > 7){
            std::cerr << "☠️ PASSER_V2_MIN_RANK must be 0..7 -- restoring 3." << std::endl;
            Config::PASSER_V2_MIN_RANK = 3;
        }
        // ☠️ Range-check the two that index tables: PS_CONN_FILE_256 and PS_CONN_RANK_MP are 8 entries and
        // the rank compare is `r >= PS_V2_TILT_MIN_RANK`, so a negative value would tilt every rank and a
        // value > 7 would silently disable the tilt while the toggles line still advertised it.
        if (Config::PS_V2_TILT_MIN_RANK < 0 || Config::PS_V2_TILT_MIN_RANK > 7){
            std::cerr << "☠️ PS_V2_TILT_MIN_RANK must be 0..7 -- restoring 5.\n";
            Config::PS_V2_TILT_MIN_RANK = 5;
        }
        if (Config::PS_V2_CONN_FORM < 0 || Config::PS_V2_CONN_FORM > 2){
            std::cerr << "☠️ PS_V2_CONN_FORM must be 0 (2D), 1 (rank-only) or 2 (reserved) -- restoring 0.\n";
            Config::PS_V2_CONN_FORM = 0;
        }
        if (Config::KS_V2_HALF < 1){
            std::cerr << "☠️ KS_V2_HALF must be >= 1 (it is a denominator) -- restoring 900." << std::endl;
            Config::KS_V2_HALF = 900;
        }
        Config::EVAL_V2_PIECE_MG_PCT = env_int("EVAL_V2_PIECE_MG_PCT", Config::EVAL_V2_PIECE_MG_PCT);
        {
            static const char *VAL_NAMES[6] = {"", "N", "B", "R", "Q", ""};
            for (int t = 1; t <= 4; ++t){
                const std::string mg = std::string("V2_VAL_") + VAL_NAMES[t] + "_MG", eg = std::string("V2_VAL_") + VAL_NAMES[t] + "_EG";
                Config::V2_VAL_MG[t] = env_int(mg.c_str(), Config::V2_VAL_MG[t]);
                Config::V2_VAL_EG[t] = env_int(eg.c_str(), Config::V2_VAL_EG[t]);
            }
        }
        Config::EVAL_V2_MG_LIMIT = env_int("EVAL_V2_MG_LIMIT", Config::EVAL_V2_MG_LIMIT);
        Config::EVAL_V2_EG_LIMIT = env_int("EVAL_V2_EG_LIMIT", Config::EVAL_V2_EG_LIMIT);
        if (Config::EVAL_V2_MG_LIMIT <= Config::EVAL_V2_EG_LIMIT){
            std::cerr << "☠️ EVAL_V2_MG_LIMIT (" << Config::EVAL_V2_MG_LIMIT << ") must exceed EVAL_V2_EG_LIMIT ("
                      << Config::EVAL_V2_EG_LIMIT << ") -- phase would divide by <=0. Restoring defaults." << std::endl;
            Config::EVAL_V2_MG_LIMIT = 40000;
            Config::EVAL_V2_EG_LIMIT = 10000;
        }
        // ☠️ env_int is std::atoi, so a typo'd value (EVAL_ARM=one, EVAL_ARM=true) yields 0 SILENTLY and the
        // run measures the shipped eval while the log claims otherwise. Refuse quietly-wrong input loudly.
        if (Config::EVAL_ARM < 0 || Config::EVAL_ARM > 2){
            std::cerr << "☠️ EVAL_ARM=" << Config::EVAL_ARM << " invalid (expected 0|1|2) -- forced to 0 (v1)" << std::endl;
            Config::EVAL_ARM = 0;
        }
        Config::KS_V2_ATT_XRAY = env_int("KS_V2_ATT_XRAY", Config::KS_V2_ATT_XRAY);
        Config::KS_V2_PIN_DEF = env_int("KS_V2_PIN_DEF", Config::KS_V2_PIN_DEF);
        Config::KS_V2_GATE = env_int("KS_V2_GATE", Config::KS_V2_GATE);
        Config::KS_V2_DEFAWARE = env_int("KS_V2_DEFAWARE", Config::KS_V2_DEFAWARE);
        Config::KS_V2_ADJ_INST = env_int("KS_V2_ADJ_INST", Config::KS_V2_ADJ_INST);
        Config::KS_V2_UNSAFE = env_int("KS_V2_UNSAFE", Config::KS_V2_UNSAFE);
        Config::KS_V2_BLOCKERS = env_int("KS_V2_BLOCKERS", Config::KS_V2_BLOCKERS);
        Config::KS_V2_FLANK_ATT = env_int("KS_V2_FLANK_ATT", Config::KS_V2_FLANK_ATT);
        Config::KS_V2_FLANK_ATT2 = env_int("KS_V2_FLANK_ATT2", Config::KS_V2_FLANK_ATT2);
        Config::KS_V2_FLANK_DEF = env_int("KS_V2_FLANK_DEF", Config::KS_V2_FLANK_DEF);
        Config::KS_V2_KNIGHT_DEF = env_int("KS_V2_KNIGHT_DEF", Config::KS_V2_KNIGHT_DEF);
        Config::KS_V2_CONTEST_EXCESS = env_int("KS_V2_CONTEST_EXCESS", Config::KS_V2_CONTEST_EXCESS);
        Config::KS_V2_CONTEST_SQ = env_int("KS_V2_CONTEST_SQ", Config::KS_V2_CONTEST_SQ);
        Config::KS_V2_CONTEST_SQ_Q = env_int("KS_V2_CONTEST_SQ_Q", Config::KS_V2_CONTEST_SQ_Q);
        Config::KS_V2_SHELTER_K = env_int("KS_V2_SHELTER_K", Config::KS_V2_SHELTER_K);
        Config::C1_V2_FIT = env_int("C1_V2_FIT", Config::C1_V2_FIT);
        v2_c1_init();   // after every v2 knob: the fitted values start from the live constants
        Config::KSB_V2 = env_int("KSB_V2", Config::KSB_V2);
        Config::KSB_V2_CASTLE = env_int("KSB_V2_CASTLE", Config::KSB_V2_CASTLE);
        Config::KFL_V2 = env_int("KFL_V2", Config::KFL_V2);
        Config::KPROT_V2 = env_int("KPROT_V2", Config::KPROT_V2);
        Config::PX_V2 = env_int("PX_V2", Config::PX_V2);
        Config::WIN_V2 = env_int("WIN_V2", Config::WIN_V2);
        Config::WIN_V2_PASSED = env_int("WIN_V2_PASSED", Config::WIN_V2_PASSED);
        Config::WIN_V2_PAWNS = env_int("WIN_V2_PAWNS", Config::WIN_V2_PAWNS);
        Config::WIN_V2_OUTFLANK = env_int("WIN_V2_OUTFLANK", Config::WIN_V2_OUTFLANK);
        Config::WIN_V2_INFILT = env_int("WIN_V2_INFILT", Config::WIN_V2_INFILT);
        Config::WIN_V2_FLANKS = env_int("WIN_V2_FLANKS", Config::WIN_V2_FLANKS);
        Config::WIN_V2_PAWN_END = env_int("WIN_V2_PAWN_END", Config::WIN_V2_PAWN_END);
        Config::WIN_V2_UNWIN = env_int("WIN_V2_UNWIN", Config::WIN_V2_UNWIN);
        Config::WIN_V2_BASE = env_int("WIN_V2_BASE", Config::WIN_V2_BASE);
        Config::WIN_V2_CAP = env_int("WIN_V2_CAP", Config::WIN_V2_CAP);
        Config::WIN_V2_DAMP = env_int("WIN_V2_DAMP", Config::WIN_V2_DAMP);
        Config::WIN_V2_PHASE_MAX = env_int("WIN_V2_PHASE_MAX", Config::WIN_V2_PHASE_MAX);
        Config::WIN_V2_SKIP_PAWNEND = env_int("WIN_V2_SKIP_PAWNEND", Config::WIN_V2_SKIP_PAWNEND);
        Config::POT_V2_WIN = env_int("POT_V2_WIN", Config::POT_V2_WIN);
        Config::POT_V2_WIN_BASE = env_int("POT_V2_WIN_BASE", Config::POT_V2_WIN_BASE);
        Config::POT_V2_WIN_SP = env_int("POT_V2_WIN_SP", Config::POT_V2_WIN_SP);
        Config::POT_V2_WIN_ONEFLANK = env_int("POT_V2_WIN_ONEFLANK", Config::POT_V2_WIN_ONEFLANK);
        Config::POT_V2_WIN_OCB = env_int("POT_V2_WIN_OCB", Config::POT_V2_WIN_OCB);
        Config::POT_V2_WIN_PASSED = env_int("POT_V2_WIN_PASSED", Config::POT_V2_WIN_PASSED);
        Config::CONN_V2 = env_int("CONN_V2", Config::CONN_V2);
        Config::POT_V2_WIN_OCBX = env_int("POT_V2_WIN_OCBX", Config::POT_V2_WIN_OCBX);
        Config::POT_V2_WIN_OCBX_PC = env_int("POT_V2_WIN_OCBX_PC", Config::POT_V2_WIN_OCBX_PC);
        Config::POT_V2_WIN_ROOKE = env_int("POT_V2_WIN_ROOKE", Config::POT_V2_WIN_ROOKE);
        Config::POT_V2_WIN_QNOQ = env_int("POT_V2_WIN_QNOQ", Config::POT_V2_WIN_QNOQ);
        Config::POT_V2_WIN_QNOQ_MINOR = env_int("POT_V2_WIN_QNOQ_MINOR", Config::POT_V2_WIN_QNOQ_MINOR);
        Config::POT_V2_WIN_LONEMINOR = env_int("POT_V2_WIN_LONEMINOR", Config::POT_V2_WIN_LONEMINOR);
        Config::POT_V2_CAP_LAST = env_int("POT_V2_CAP_LAST", Config::POT_V2_CAP_LAST);
        Config::POT_V2_WIN_PAWNEND = env_int("POT_V2_WIN_PAWNEND", Config::POT_V2_WIN_PAWNEND);
        Config::POT_V2_WIN_ONEMINOR = env_int("POT_V2_WIN_ONEMINOR", Config::POT_V2_WIN_ONEMINOR);
        Config::POT_V2_RACE = env_int("POT_V2_RACE", Config::POT_V2_RACE);
        Config::POT_V2_RACE_W_BEST = env_int("POT_V2_RACE_W_BEST", Config::POT_V2_RACE_W_BEST);
        Config::POT_V2_RACE_W_SECOND = env_int("POT_V2_RACE_W_SECOND", Config::POT_V2_RACE_W_SECOND);
        Config::POT_V2_RACE_W_PROMO = env_int("POT_V2_RACE_W_PROMO", Config::POT_V2_RACE_W_PROMO);
        Config::POT_V2_RACE_W_BREAK = env_int("POT_V2_RACE_W_BREAK", Config::POT_V2_RACE_W_BREAK);
        Config::POT_V2_RACE_W_DECISIVE = env_int("POT_V2_RACE_W_DECISIVE", Config::POT_V2_RACE_W_DECISIVE);
        Config::POT_V2_RACE_W_OVER = env_int("POT_V2_RACE_W_OVER", Config::POT_V2_RACE_W_OVER);
        Config::POT_V2_RACE_W_TEMPI = env_int("POT_V2_RACE_W_TEMPI", Config::POT_V2_RACE_W_TEMPI);
        Config::POT_V2_RACE_W_STM = env_int("POT_V2_RACE_W_STM", Config::POT_V2_RACE_W_STM);
        Config::POT_V2_WIN_RACE = env_int("POT_V2_WIN_RACE", Config::POT_V2_WIN_RACE);
        Config::KS_V2_W_N = env_int("KS_V2_W_N", Config::KS_V2_W_N);
        Config::KS_V2_W_B = env_int("KS_V2_W_B", Config::KS_V2_W_B);
        Config::KS_V2_W_R = env_int("KS_V2_W_R", Config::KS_V2_W_R);
        Config::KS_V2_W_Q = env_int("KS_V2_W_Q", Config::KS_V2_W_Q);
        v2_c3_init();
        if (Config::ENABLE_ORACLE_EVAL && Config::EVAL_ARM != 0)
            std::cerr << "☠️ ENABLE_ORACLE_EVAL with EVAL_ARM=" << Config::EVAL_ARM
                      << " is unsupported: the oracle intercepts BEFORE the arm dispatch, so v2 never runs." << std::endl;
        Config::ENABLE_IIR = env_flag("ENABLE_IIR", Config::ENABLE_IIR);
        Config::IIR_MIN_DEPTH = env_int("IIR_MIN_DEPTH", Config::IIR_MIN_DEPTH);
        Config::ENABLE_SIMPL_BIAS = env_flag("ENABLE_SIMPL_BIAS", Config::ENABLE_SIMPL_BIAS);
        Config::SIMPL_AHEAD_THRESH = env_int("SIMPL_AHEAD_THRESH", Config::SIMPL_AHEAD_THRESH);
        Config::SIMPL_MARGIN = env_int("SIMPL_MARGIN", Config::SIMPL_MARGIN);
        Config::ENABLE_PRUNE_LOG = env_flag("ENABLE_PRUNE_LOG", Config::ENABLE_PRUNE_LOG);
        Config::PRUNE_LOG_STRIDE = env_int("PRUNE_LOG_STRIDE", Config::PRUNE_LOG_STRIDE);
        Config::ENABLE_CORRHIST_LOG = env_flag("ENABLE_CORRHIST_LOG", Config::ENABLE_CORRHIST_LOG);
        Config::CORRHIST_LOG_STRIDE = env_int("CORRHIST_LOG_STRIDE", Config::CORRHIST_LOG_STRIDE);
        Config::ENABLE_CORR_HIST = env_flag("ENABLE_CORR_HIST", Config::ENABLE_CORR_HIST);
        Config::ENABLE_CORRHIST_QSEARCH = env_flag("ENABLE_CORRHIST_QSEARCH", Config::ENABLE_CORRHIST_QSEARCH);
        Config::DISABLE_QCACHE = env_flag("DISABLE_QCACHE", Config::DISABLE_QCACHE);
        Config::QCACHE_SOUND_STORE = env_flag("QCACHE_SOUND_STORE", Config::QCACHE_SOUND_STORE);
        Config::QCACHE_EXACT_ONLY = env_flag("QCACHE_EXACT_ONLY", Config::QCACHE_EXACT_ONLY);
        Config::ENABLE_MATERIAL_COUNT_FIX = env_flag("ENABLE_MATERIAL_COUNT_FIX", Config::ENABLE_MATERIAL_COUNT_FIX);
        Config::PIECEVAL_RECOMPUTE_LATE = env_flag("PIECEVAL_RECOMPUTE_LATE", Config::PIECEVAL_RECOMPUTE_LATE);
        Config::CORR_SHIFT = env_int("CORR_SHIFT", Config::CORR_SHIFT);
        Config::CORR_MAX = env_int("CORR_MAX", Config::CORR_MAX);
        Config::CORR_W = env_int("CORR_W", Config::CORR_W);
        Config::CORR_DIV = env_int("CORR_DIV", Config::CORR_DIV);
        if (Config::CORR_DIV < 1)
            Config::CORR_DIV = 1;
        Config::ENABLE_CUTOFF_CLASS = env_flag("ENABLE_CUTOFF_CLASS", Config::ENABLE_CUTOFF_CLASS);
        Config::ENABLE_PIECE_CONTHIST = env_flag("ENABLE_PIECE_CONTHIST", Config::ENABLE_PIECE_CONTHIST);
        Config::PIECE_CONTHIST_SHIFT = env_int("PIECE_CONTHIST_SHIFT", Config::PIECE_CONTHIST_SHIFT);
        Config::ENABLE_THREAT_HIST = env_flag("ENABLE_THREAT_HIST", Config::ENABLE_THREAT_HIST);
        Config::THREAT_HIST_SHIFT = env_int("THREAT_HIST_SHIFT", Config::THREAT_HIST_SHIFT);
        Config::ENABLE_NULLMOVE_EVAL_R = env_flag("ENABLE_NULLMOVE_EVAL_R", Config::ENABLE_NULLMOVE_EVAL_R);
        Config::NULLMOVE_R_DIV = env_int("NULLMOVE_R_DIV", Config::NULLMOVE_R_DIV);
        if (Config::NULLMOVE_R_DIV < 1)
            Config::NULLMOVE_R_DIV = 1;
        Config::NULLMOVE_R_CAP = env_int("NULLMOVE_R_CAP", Config::NULLMOVE_R_CAP);
        Config::ENABLE_QCHECK_DEPTH0 = env_flag("ENABLE_QCHECK_DEPTH0", Config::ENABLE_QCHECK_DEPTH0);
        Config::ENABLE_QCHECK_SAFE = env_flag("ENABLE_QCHECK_SAFE", Config::ENABLE_QCHECK_SAFE);
        Config::QCHECK_SAFE_LEVEL = env_int("QCHECK_SAFE_LEVEL", Config::QCHECK_SAFE_LEVEL);
        Config::ENABLE_QCHECK_FULL = env_flag("ENABLE_QCHECK_FULL", Config::ENABLE_QCHECK_FULL);
        Config::ENABLE_QCHECK_MASK_COMPARE = env_flag("ENABLE_QCHECK_MASK_COMPARE", Config::ENABLE_QCHECK_MASK_COMPARE);
        Config::ENABLE_NODE_TT = env_flag("ENABLE_NODE_TT", Config::ENABLE_NODE_TT);
        Config::ENABLE_ROOT_SORT_SPLIT = env_flag("ENABLE_ROOT_SORT_SPLIT", Config::ENABLE_ROOT_SORT_SPLIT);
        Config::ENABLE_ITER_LOG = env_flag("ENABLE_ITER_LOG", Config::ENABLE_ITER_LOG);
        Config::ENABLE_STATIC_ORDER = env_flag("ENABLE_STATIC_ORDER", Config::ENABLE_STATIC_ORDER);
        Config::STATIC_ORDER_MODE = env_int("STATIC_ORDER_MODE", Config::STATIC_ORDER_MODE);
        Config::STATIC_ORDER_WEIGHT = env_int("STATIC_ORDER_WEIGHT", Config::STATIC_ORDER_WEIGHT);
        Config::STATIC_ORDER_HIST_MAX = env_int("STATIC_ORDER_HIST_MAX", Config::STATIC_ORDER_HIST_MAX);
        Config::STATIC_ORDER_PIECES = env_int("STATIC_ORDER_PIECES", Config::STATIC_ORDER_PIECES);
        Config::STATIC_ORDER_KING_EG_ONLY = env_flag("STATIC_ORDER_KING_EG_ONLY", Config::STATIC_ORDER_KING_EG_ONLY);
        Config::ENABLE_QCHECK_MASK = env_flag("ENABLE_QCHECK_MASK", Config::ENABLE_QCHECK_MASK);
        Config::ENABLE_RP_KPK_DRAW = env_flag("ENABLE_RP_KPK_DRAW", Config::ENABLE_RP_KPK_DRAW);
        Config::ENABLE_CAPGAIN_PAWN_FIX = env_flag("ENABLE_CAPGAIN_PAWN_FIX", Config::ENABLE_CAPGAIN_PAWN_FIX);
        Config::ENABLE_ROOK_DBLCOUNT_FIX = env_flag("ENABLE_ROOK_DBLCOUNT_FIX", Config::ENABLE_ROOK_DBLCOUNT_FIX);
        Config::ENABLE_KNIGHT_MOB_FIX = env_flag("ENABLE_KNIGHT_MOB_FIX", Config::ENABLE_KNIGHT_MOB_FIX);
        Config::ENABLE_KNIGHT_MOB_SYM_UP = env_flag("ENABLE_KNIGHT_MOB_SYM_UP", Config::ENABLE_KNIGHT_MOB_SYM_UP);
        Config::ENABLE_PAWN_SUPPORT_WRAP_FIX = env_flag("ENABLE_PAWN_SUPPORT_WRAP_FIX", Config::ENABLE_PAWN_SUPPORT_WRAP_FIX);
        Config::ENABLE_CAPG_INVARIANT_ORDER = env_flag("ENABLE_CAPG_INVARIANT_ORDER", Config::ENABLE_CAPG_INVARIANT_ORDER);
        Config::ENABLE_CAPG_LVA_STATIC = env_flag("ENABLE_CAPG_LVA_STATIC", Config::ENABLE_CAPG_LVA_STATIC);
        Config::ENABLE_CAPG_FILE_INVARIANT_TIEBREAK = env_flag("ENABLE_CAPG_FILE_INVARIANT_TIEBREAK", Config::ENABLE_CAPG_FILE_INVARIANT_TIEBREAK);
        Config::ENABLE_BISHOP_FWD_RANK_FIX = env_flag("ENABLE_BISHOP_FWD_RANK_FIX", Config::ENABLE_BISHOP_FWD_RANK_FIX);
        Config::KING_ZONE_SYM_MODE = env_int("KING_ZONE_SYM_MODE", Config::KING_ZONE_SYM_MODE);
        Config::ENABLE_CAPG_EVADE_POLARITY_FIX = env_flag("ENABLE_CAPG_EVADE_POLARITY_FIX", Config::ENABLE_CAPG_EVADE_POLARITY_FIX);
        Config::ENABLE_KS_ROUND_FIX = env_flag("ENABLE_KS_ROUND_FIX", Config::ENABLE_KS_ROUND_FIX);
        Config::ROOK_ENEMY_RANKWIN_MODE = env_int("ROOK_ENEMY_RANKWIN_MODE", Config::ROOK_ENEMY_RANKWIN_MODE);
        Config::ENABLE_ROOK_DBLCOUNT_SYM_UP = env_flag("ENABLE_ROOK_DBLCOUNT_SYM_UP", Config::ENABLE_ROOK_DBLCOUNT_SYM_UP);
        Config::ENABLE_ROOK_ENDGAME_CAP = env_flag("ENABLE_ROOK_ENDGAME_CAP", Config::ENABLE_ROOK_ENDGAME_CAP);
        Config::ROOK_ENDGAME_CAP = env_int("ROOK_ENDGAME_CAP", Config::ROOK_ENDGAME_CAP);
        Config::ENABLE_ROOK_RANKWIN_FIX = env_flag("ENABLE_ROOK_RANKWIN_FIX", Config::ENABLE_ROOK_RANKWIN_FIX);
        Config::ENABLE_QPREC_PHASE_GATE = env_flag("ENABLE_QPREC_PHASE_GATE", Config::ENABLE_QPREC_PHASE_GATE);
        Config::QPREC_FIX = env_int("QPREC_FIX", Config::QPREC_FIX);
        Config::ENABLE_TT_DEPTH_FIX = env_flag("ENABLE_TT_DEPTH_FIX", Config::ENABLE_TT_DEPTH_FIX);
        Config::NULLMOVE_CURDEPTH_MINI = env_int("NULLMOVE_CURDEPTH_MINI", Config::NULLMOVE_CURDEPTH_MINI);
        Config::NULLMOVE_CURDEPTH_MAXI = env_int("NULLMOVE_CURDEPTH_MAXI", Config::NULLMOVE_CURDEPTH_MAXI);
        Config::ENABLE_CONT_HIST = env_flag("ENABLE_CONT_HIST", Config::ENABLE_CONT_HIST);
        Config::CONT_HIST_LMR_THRESH = env_int("CONT_HIST_LMR_THRESH", Config::CONT_HIST_LMR_THRESH);
        Config::ENABLE_CONT_HIST_2PLY = env_flag("ENABLE_CONT_HIST_2PLY", Config::ENABLE_CONT_HIST_2PLY);
        Config::ENABLE_CAPTURE_HIST = env_flag("ENABLE_CAPTURE_HIST", Config::ENABLE_CAPTURE_HIST);
        Config::CAPTURE_HIST_VICTIM = env_int("CAPTURE_HIST_VICTIM", Config::CAPTURE_HIST_VICTIM);
        Config::CONT_HIST_PIECE_KEY = env_int("CONT_HIST_PIECE_KEY", Config::CONT_HIST_PIECE_KEY);
        Config::CONT_FORM = env_int("CONT_FORM", Config::CONT_FORM);
        Config::CF_W2 = env_int("CF_W2", Config::CF_W2);
        Config::CF_W4 = env_int("CF_W4", Config::CF_W4);
        Config::CF_W6 = env_int("CF_W6", Config::CF_W6);
        Config::ENABLE_CHECK_ORDER = env_flag("ENABLE_CHECK_ORDER", Config::ENABLE_CHECK_ORDER);
        Config::ENABLE_TT_MOVE = env_flag("ENABLE_TT_MOVE", Config::ENABLE_TT_MOVE);
        Config::TT_MOVE_POLICY = env_int("TT_MOVE_POLICY", Config::TT_MOVE_POLICY);
        Config::CHECK_ORDER_BONUS = env_int("CHECK_ORDER_BONUS", Config::CHECK_ORDER_BONUS);
        Config::THREAT_ORDER_W = env_int("THREAT_ORDER_W", Config::THREAT_ORDER_W);
        if (Config::THREAT_ORDER_W < 0){
            std::cerr << "☠️ THREAT_ORDER_W must be >= 0 -- restoring 0.\n";
            Config::THREAT_ORDER_W = 0;
        }
        Config::ENABLE_HISTORY_SATURATION = env_flag("ENABLE_HISTORY_SATURATION", Config::ENABLE_HISTORY_SATURATION);
        Config::ENABLE_HISTORY_MALUS = env_flag("ENABLE_HISTORY_MALUS", Config::ENABLE_HISTORY_MALUS);
        Config::ENABLE_IMPROVING = env_flag("ENABLE_IMPROVING", Config::ENABLE_IMPROVING);
        Config::IMPROVING_EVAL_WINDOW = env_int("IMPROVING_EVAL_WINDOW", Config::IMPROVING_EVAL_WINDOW);
        Config::IMPROVING_CHEAP = env_flag("IMPROVING_CHEAP", Config::IMPROVING_CHEAP);
        Config::IMPROVING_REDUCTION = env_int("IMPROVING_REDUCTION", Config::IMPROVING_REDUCTION);
        Config::IMPROVING_DELTA_MARGIN = env_int("IMPROVING_DELTA_MARGIN", Config::IMPROVING_DELTA_MARGIN);
        Config::MAX_HISTORY = env_int("MAX_HISTORY", Config::MAX_HISTORY);
        Config::CONT2_GRAVITY_DIV = env_int("CONT2_GRAVITY_DIV", Config::CONT2_GRAVITY_DIV);
        if (Config::CONT2_GRAVITY_DIV < 1)
            Config::CONT2_GRAVITY_DIV = 1;
        Config::ENABLE_HISTORY_DECAY = env_flag("ENABLE_HISTORY_DECAY", Config::ENABLE_HISTORY_DECAY);
        Config::DECAY_FIX = env_int("DECAY_FIX", Config::DECAY_FIX);
        Config::DECAY_MG = env_int("DECAY_MG", Config::DECAY_MG);
        if (Config::DECAY_MG < 1){
            std::cerr << "☠️ DECAY_MG must be >= 1 -- restoring " << Config::DECAY_INTERVAL_BASE << ".\n";
            Config::DECAY_MG = Config::DECAY_INTERVAL_BASE;
        }
        Config::MALUS_DIV = env_int("MALUS_DIV", Config::MALUS_DIV);
        if (Config::MALUS_DIV < 1)
            Config::MALUS_DIV = 1;
        // Fall back to the header defaults (the blitz-validated VERIFY keeper) so the
        // built-in value is the single source of truth; an env var still overrides it
        // (e.g. VERIFY_MARGIN=0 to recover the old search for the d10 control).
        Config::VERIFY_MARGIN = env_int("VERIFY_MARGIN", Config::VERIFY_MARGIN);
        // Search correctness fixes (2026-10-19), all default 0 = today's behaviour
        Config::FIX_HALFMOVE = env_int("FIX_HALFMOVE", Config::FIX_HALFMOVE);
        Config::FIX_REP_KEY = env_int("FIX_REP_KEY", Config::FIX_REP_KEY);
        Config::FIX_DRAW_EXIT = env_int("FIX_DRAW_EXIT", Config::FIX_DRAW_EXIT);
        Config::FIX_QS_CHECK = env_int("FIX_QS_CHECK", Config::FIX_QS_CHECK);
        Config::FIX_LMR_EG = env_int("FIX_LMR_EG", Config::FIX_LMR_EG);
        if (Config::FIX_LMR_EG < 0){
            std::cerr << "☠️ FIX_LMR_EG must be >= 0 -- restoring 0.\n";
            Config::FIX_LMR_EG = 0;
        }
        Config::QGEN_NOISY_ONLY = env_int("QGEN_NOISY_ONLY", Config::QGEN_NOISY_ONLY);
        Config::QGEN_VERIFY = env_int("QGEN_VERIFY", Config::QGEN_VERIFY);
        Config::KS_FAST = env_int("KS_FAST", Config::KS_FAST);
        Config::KS_VERIFY = env_int("KS_VERIFY", Config::KS_VERIFY);
        Config::PAWN_HASH = env_int("PAWN_HASH", Config::PAWN_HASH);
        Config::EVAL_MAT_CACHE = env_int("EVAL_MAT_CACHE", Config::EVAL_MAT_CACHE);
        Config::EVAL_FAST = env_int("EVAL_FAST", Config::EVAL_FAST);
        Config::SCRATCH_REUSE = env_int("SCRATCH_REUSE", Config::SCRATCH_REUSE);
        Config::SORT_KEYED = env_int("SORT_KEYED", Config::SORT_KEYED);
        Config::RFP_THREAT_GATE = env_int("RFP_THREAT_GATE", Config::RFP_THREAT_GATE);
        Config::PIN_FAST = env_int("PIN_FAST", Config::PIN_FAST);
        g_mate_quick_verify = env_int("MATE_TEST_VERIFY", 0) != 0;
        Config::REP_STACK = env_int("REP_STACK", Config::REP_STACK);
        Config::REP_FILTER = env_int("REP_FILTER", Config::REP_FILTER);
        Config::FIX_MAX_NULL = env_int("FIX_MAX_NULL", Config::FIX_MAX_NULL);
        Config::FIX_MIN_RD1 = env_int("FIX_MIN_RD1", Config::FIX_MIN_RD1);
        Config::FIX_MIN_SCOUT = env_int("FIX_MIN_SCOUT", Config::FIX_MIN_SCOUT);
        Config::FIX_RESEARCH = env_int("FIX_RESEARCH", Config::FIX_RESEARCH);
        Config::FIX_MDP = env_int("FIX_MDP", Config::FIX_MDP);
        Config::FIX_MATE_GATE = env_int("FIX_MATE_GATE", Config::FIX_MATE_GATE);
        Config::FIX_MATE_50 = env_int("FIX_MATE_50", Config::FIX_MATE_50);
        Config::FIX_TT_R50 = env_int("FIX_TT_R50", Config::FIX_TT_R50);
        Config::FIX_KILLER_SPLICE = env_int("FIX_KILLER_SPLICE", Config::FIX_KILLER_SPLICE);
        Config::FIX_TT_MATE = env_int("FIX_TT_MATE", Config::FIX_TT_MATE);
        Config::FIX_NULL_LOSS_BETA = env_int("FIX_NULL_LOSS_BETA", Config::FIX_NULL_LOSS_BETA);
        Config::HYG_FIX = env_int("HYG_FIX", Config::HYG_FIX);
        Config::TT_REPL_FIX = env_int("TT_REPL_FIX", Config::TT_REPL_FIX);
        Config::PV_FIX = env_int("PV_FIX", Config::PV_FIX);
        Config::HYG2_FIX = env_int("HYG2_FIX", Config::HYG2_FIX);
        Config::ASP_MATE_FULL = env_int("ASP_MATE_FULL", Config::ASP_MATE_FULL);
        Config::UNDERPROMO_QUIET = env_int("UNDERPROMO_QUIET", Config::UNDERPROMO_QUIET);
        Config::LMR_RED_CAP = env_int("LMR_RED_CAP", Config::LMR_RED_CAP);
        Config::LMR_FRAC = env_int("LMR_FRAC", Config::LMR_FRAC);
        Config::LMR_FRAC_ROUND = env_int("LMR_FRAC_ROUND", Config::LMR_FRAC_ROUND);
        Config::LMR_FRAC_DIV = env_int("LMR_FRAC_DIV", Config::LMR_FRAC_DIV);
        {
            // reductions[i] = (K/100) * ln(i), as for LMR_PRODUCT_RED; here the product is kept in 1/1024 ply.
            double reductions[64];
            for (int i = 0; i < 64; ++i)
                reductions[i] = (i < 2) ? 0.0 : (Config::LMR_PRODUCT_K / 100.0) * std::log((double)i);
            const int div = std::max(1, Config::LMR_FRAC_DIV);
            for (int d = 0; d < 64; ++d)
                for (int m = 0; m < 64; ++m)
                    LMR_FRAC_RED[d][m] = (int)(reductions[d] * reductions[m] * 1024.0 / div);
        }
        Config::SV2_RESEARCH_ADJ = env_int("SV2_RESEARCH_ADJ", Config::SV2_RESEARCH_ADJ);
        Config::SV2_DEEPER_MARGIN = env_int("SV2_DEEPER_MARGIN", Config::SV2_DEEPER_MARGIN);
        Config::SV2_DEEPER_PER_PLY = env_int("SV2_DEEPER_PER_PLY", Config::SV2_DEEPER_PER_PLY);
        Config::SV2_SHALLOW_MARGIN = env_int("SV2_SHALLOW_MARGIN", Config::SV2_SHALLOW_MARGIN);
        Config::VERIFY_RESEARCH_REDUCTION = env_int("VERIFY_RESEARCH_REDUCTION", Config::VERIFY_RESEARCH_REDUCTION);
        Config::SV2_VERIFY_DEEPER = env_int("SV2_VERIFY_DEEPER", Config::SV2_VERIFY_DEEPER);
        Config::SV2_VERIFY_PROMOTE = env_int("SV2_VERIFY_PROMOTE", Config::SV2_VERIFY_PROMOTE);
        Config::SV2_STATIC_CUT_STORE = env_int("SV2_STATIC_CUT_STORE", Config::SV2_STATIC_CUT_STORE);
        Config::SV2_HIST_ALLNODE_GATE = env_int("SV2_HIST_ALLNODE_GATE", Config::SV2_HIST_ALLNODE_GATE);
        Config::SV2_MALUS_SEARCHED_ONLY = env_int("SV2_MALUS_SEARCHED_ONLY", Config::SV2_MALUS_SEARCHED_ONLY);
        Config::ASP_KEEP_FAILHIGH = env_int("ASP_KEEP_FAILHIGH", Config::ASP_KEEP_FAILHIGH);
        Config::SV2_FUT_BOUND = env_int("SV2_FUT_BOUND", Config::SV2_FUT_BOUND);
        Config::ROOT_M0_CUT = env_int("ROOT_M0_CUT", Config::ROOT_M0_CUT);
        Config::PS_TT_FLAG_FIX = env_int("PS_TT_FLAG_FIX", Config::PS_TT_FLAG_FIX);
        Config::PS_SCOUT_FIX = env_int("PS_SCOUT_FIX", Config::PS_SCOUT_FIX);
        Config::PS_TT_PROBE_FIX = env_int("PS_TT_PROBE_FIX", Config::PS_TT_PROBE_FIX);
        Config::LAZY_FAIL_HARD = env_int("LAZY_FAIL_HARD", Config::LAZY_FAIL_HARD);
        // Optimism-triggered verification (default off = byte-identical).
        Config::ENABLE_OTV = env_flag("ENABLE_OTV", Config::ENABLE_OTV);
        Config::OTV_MARGIN = env_int("OTV_MARGIN", Config::OTV_MARGIN);
        Config::OTV_PLIES = env_int("OTV_PLIES", Config::OTV_PLIES);
        Config::OTV_PATH_CAP = env_int("OTV_PATH_CAP", Config::OTV_PATH_CAP);
        Config::OTV_PV_ONLY = env_flag("OTV_PV_ONLY", Config::OTV_PV_ONLY);
        Config::OTV_MIN_REMAINING = env_int("OTV_MIN_REMAINING", Config::OTV_MIN_REMAINING);
        // Iterative-deepening depth cap; default 64 is normal play (a preset governs
        // the depth reached). The cap is literal: MAX_DEPTH=10 searches to depth 10.
        Config::MAX_ITERATIVE_DEPTH = env_int("MAX_DEPTH", Config::MAX_ITERATIVE_DEPTH);
        // Fixed-node search cap for low-variance mid-funnel self-play (0 = off, clock-bound).
        Config::NODE_LIMIT = env_int("NODE_LIMIT", Config::NODE_LIMIT);
        // In-search repetition-draw threshold (default 2 = first repetition on the path).
        Config::REPETITION_THRESHOLD = env_int("REPETITION_THRESHOLD", Config::REPETITION_THRESHOLD);
        // Check/forcing extension depth (per-path cap); 0 = off.
        Config::CHECK_EXTENSION = env_int("CHECK_EXTENSION", Config::CHECK_EXTENSION);
        // SEE filter on the check extension; default disabled (extend all checks).
        Config::SEE_EXTEND_MARGIN = env_int("SEE_EXTEND_MARGIN", Config::SEE_EXTEND_MARGIN);
        Config::CHECK_LOSING_LMR = env_int("CHECK_LOSING_LMR", Config::CHECK_LOSING_LMR);
        if (Config::CHECK_LOSING_LMR < 0 || Config::CHECK_LOSING_LMR > Config::CHECK_LOSING_LMR_MAX){
            std::cerr << "☠️ CHECK_LOSING_LMR must be 0-" << Config::CHECK_LOSING_LMR_MAX << " -- restoring 0.\n";
            Config::CHECK_LOSING_LMR = 0;
        }
        Config::CHECK_EXT_FORM = env_int("CHECK_EXT_FORM", Config::CHECK_EXT_FORM);
        if (Config::CHECK_EXT_FORM < 0 || Config::CHECK_EXT_FORM > Config::CHECK_EXT_FORM_MAX){
            std::cerr << "☠️ CHECK_EXT_FORM must be 0-" << Config::CHECK_EXT_FORM_MAX << " -- restoring 0.\n";
            Config::CHECK_EXT_FORM = 0;
        }
        Config::SV2_SINGLE_REPLY_EXT = env_int("SV2_SINGLE_REPLY_EXT", Config::SV2_SINGLE_REPLY_EXT);
        Config::SV2_NULL_THREAT = env_int("SV2_NULL_THREAT", Config::SV2_NULL_THREAT);
        Config::LIGHT_GAP_PROBE = env_flag("LIGHT_GAP_PROBE", Config::LIGHT_GAP_PROBE);
        Config::SEE_COUNT = env_flag("SEE_COUNT", Config::SEE_COUNT);
        Config::ENABLE_SEE_CACHE = env_flag("ENABLE_SEE_CACHE", Config::ENABLE_SEE_CACHE);
        Config::ENABLE_QSEE_RESORT = env_flag("ENABLE_QSEE_RESORT", Config::ENABLE_QSEE_RESORT);
        Config::LMR_EXTRA = env_int("LMR_EXTRA", Config::LMR_EXTRA);
        Config::HISTORY_BONUS_SCALE = env_int("HISTORY_BONUS_SCALE", Config::HISTORY_BONUS_SCALE);
        Config::HIST_H1 = env_int("HIST_H1", Config::HIST_H1);
        Config::HIST_BONUS_C1 = env_int("HIST_BONUS_C1", Config::HIST_BONUS_C1);
        Config::HIST_BONUS_C0 = env_int("HIST_BONUS_C0", Config::HIST_BONUS_C0);
        Config::HIST_BONUS_CAP = env_int("HIST_BONUS_CAP", Config::HIST_BONUS_CAP);
        Config::HIST_AGE = env_int("HIST_AGE", Config::HIST_AGE);
        // Honest root/preliminary TT bound flags (default off = hardcoded EXACT); required for
        // sound aspiration windows.
        Config::HONEST_ROOT_TT = env_flag("HONEST_ROOT_TT", Config::HONEST_ROOT_TT);
        // Aspiration windows: initial half-width (0 = off), first depth, resize count and growth %.
        Config::ASPIRATION_DELTA = env_int("ASPIRATION_DELTA", Config::ASPIRATION_DELTA);
        Config::ASPIRATION_MIN_DEPTH = env_int("ASPIRATION_MIN_DEPTH", Config::ASPIRATION_MIN_DEPTH);
        Config::ASPIRATION_MAX_WIDENINGS = env_int("ASPIRATION_MAX_WIDENINGS", Config::ASPIRATION_MAX_WIDENINGS);
        Config::ASPIRATION_WIDEN_PCT = env_int("ASPIRATION_WIDEN_PCT", Config::ASPIRATION_WIDEN_PCT);
        Config::ASPIRATION_RECENTER = env_int("ASPIRATION_RECENTER", Config::ASPIRATION_RECENTER);
        // Main TT associativity (1 = direct-mapped = byte-identical); must be a power of two that
        // divides TT_CACHE_SIZE, so clamp anything else back to direct-mapped.
        Config::TT_WAYS = env_int("TT_WAYS", Config::TT_WAYS);
        if (Config::TT_WAYS != 1 && Config::TT_WAYS != 2 && Config::TT_WAYS != 4 && Config::TT_WAYS != 8)
            Config::TT_WAYS = 1;
        Config::ENABLE_TT_PREFETCH = env_flag("ENABLE_TT_PREFETCH", Config::ENABLE_TT_PREFETCH);
        Config::PREFETCH_TABLES = env_int("PREFETCH_TABLES", Config::PREFETCH_TABLES);
        Config::PREFETCH_EARLY = env_int("PREFETCH_EARLY", Config::PREFETCH_EARLY);
        Config::HIST_DIRTY_GATE = env_int("HIST_DIRTY_GATE", Config::HIST_DIRTY_GATE);
        Config::MF_PRESENCE = env_int("MF_PRESENCE", Config::MF_PRESENCE);
        Config::MOVE_FREQ_PCT = env_int("MOVE_FREQ_PCT", Config::MOVE_FREQ_PCT);
        Config::TM_MODE = env_int("TM_MODE", Config::TM_MODE);
        Config::TM_PARTIAL = env_int("TM_PARTIAL", Config::TM_PARTIAL);
        Config::LAZY_V2 = env_int("LAZY_V2", Config::LAZY_V2);
        Config::LAZY_V2_M = env_int("LAZY_V2_M", Config::LAZY_V2_M);
        Config::LAZY_V2_M_CHEAP = env_int("LAZY_V2_M_CHEAP", Config::LAZY_V2_M_CHEAP);
        Config::LAZY_V2_GUARDS = env_int("LAZY_V2_GUARDS", Config::LAZY_V2_GUARDS);
        Config::LAZY_V2_S_QS = env_int("LAZY_V2_S_QS", Config::LAZY_V2_S_QS);
        Config::LAZY_V2_S_RFP = env_int("LAZY_V2_S_RFP", Config::LAZY_V2_S_RFP);
        Config::LAZY_V2_S_FUT = env_int("LAZY_V2_S_FUT", Config::LAZY_V2_S_FUT);
        Config::LAZY_V2_KEEP = env_int("LAZY_V2_KEEP", Config::LAZY_V2_KEEP);
        Config::SEARCH_ARM = env_int("SEARCH_ARM", Config::SEARCH_ARM);
        Config::SV2_PRUNE_EARLY = env_int("SV2_PRUNE_EARLY", Config::SV2_PRUNE_EARLY);
        Config::FUTILITY_PARENT = env_int("FUTILITY_PARENT", Config::FUTILITY_PARENT);
        Config::FUTILITY_PARENT_BOUND = env_int("FUTILITY_PARENT_BOUND", Config::FUTILITY_PARENT_BOUND);
        Config::SEE_PER_MOVE = env_int("SEE_PER_MOVE", Config::SEE_PER_MOVE);
        Config::MOVEGEN_FAST = env_int("MOVEGEN_FAST", Config::MOVEGEN_FAST);
        Config::SV2_LAZY_GEN = env_int("SV2_LAZY_GEN", Config::SV2_LAZY_GEN);
        Config::LAZY_V2_GATE = env_int("LAZY_V2_GATE", Config::LAZY_V2_GATE);
        Config::TM_SCALE = env_int("TM_SCALE", Config::TM_SCALE);
        Config::TM_NORM = env_int("TM_NORM", Config::TM_NORM);
        Config::TM_OPT_PLY = env_int("TM_OPT_PLY", Config::TM_OPT_PLY);
        Config::TM_START = env_int("TM_START", Config::TM_START);
        Config::CORR2 = env_int("CORR2", Config::CORR2);
        Config::CORR2_QS = env_int("CORR2_QS", Config::CORR2_QS);
        Config::CORR2_WP = env_int("CORR2_WP", Config::CORR2_WP);
        Config::CORR2_WN = env_int("CORR2_WN", Config::CORR2_WN);
        Config::CORR2_BDIV = std::max(1, env_int("CORR2_BDIV", Config::CORR2_BDIV));
        Config::CORR2_GLOBAL = env_int("CORR2_GLOBAL", Config::CORR2_GLOBAL);
        Config::CORR2_LEARN = env_int("CORR2_LEARN", Config::CORR2_LEARN);
        Config::CORR2_CUT_PCT = env_int("CORR2_CUT_PCT", Config::CORR2_CUT_PCT);
        Config::TM_SINGLE = env_int("TM_SINGLE", Config::TM_SINGLE);
        Config::TM_LOWCLOCK = env_int("TM_LOWCLOCK", Config::TM_LOWCLOCK);
        Config::TM_ITER_CAP = env_int("TM_ITER_CAP", Config::TM_ITER_CAP);
        Config::TM_ITER_FLOOR = env_int("TM_ITER_FLOOR", Config::TM_ITER_FLOOR);
        Config::EVAL_CACHE_FORM = env_int("EVAL_CACHE_FORM", Config::EVAL_CACHE_FORM);
        // Table sizes, once per process, after the presets: v2 gen 6 sizes its tables for a normal engine footprint (TT 2^22 =
        // 128 MB, eval / q / move-gen caches 2^20; ≈ 1.23 GB → ≈ 0.25 GB per process; queue #96 arms A/B no harm). Set as
        // environment defaults that never overwrite a value already given (Knobs, UCI Hash), which initTableSizes then reads.
        // v1 and earlier v2 gens keep the old sizes.
        if (Config::EVAL_ARM == 1 && Config::V2_SHIP_GEN >= 6)
        {
            setenv("TT_LOG2", "22", 0);
            setenv("EVAL_LOG2", "20", 0);
            setenv("QCACHE_LOG2", "20", 0);
            setenv("MGCACHE_LOG2", "20", 0);
        }
        initTableSizes();
        // Debug-only: validate the SearchData parallel-array invariant + move legality and LOG (not
        // crash) on violation. Default off = byte-identical; used only to hunt the move-ordering
        // corruption (see dev_notes/archive/search/CRASH_INVESTIGATION_PLAYBOOK.md).
        Config::DEBUG_INVARIANTS = env_flag("CHESS_DEBUG_INVARIANTS", Config::DEBUG_INVARIANTS);
        // Select the time-control preset at runtime; absent ⇒ keep the compile-time
        // default (LONG_FORMAT), so the default build is unchanged.
        const char *preset = std::getenv("PRESET");
        if (preset)
        {
            if (std::strcmp(preset, "LIGHTNING") == 0)
                Config::ACTIVE = &Configs::LIGHTNING;
            else if (std::strcmp(preset, "BLITZ") == 0)
                Config::ACTIVE = &Configs::BLITZ;
            else if (std::strcmp(preset, "STANDARD") == 0)
                Config::ACTIVE = &Configs::STANDARD;
            else if (std::strcmp(preset, "LONG_FORMAT") == 0)
                Config::ACTIVE = &Configs::LONG_FORMAT;
        }
        // Optional: a known best move (UCI) to flag if LMR drops it at the top level.
        const char *bm = std::getenv("PROFILE_BM");
        if (bm && bm[0] >= 'a' && bm[0] <= 'h' && bm[1] >= '1' && bm[1] <= '8' &&
            bm[2] >= 'a' && bm[2] <= 'h' && bm[3] >= '1' && bm[3] <= '8')
        {
            g_profile_bm.from_square = (uint8_t)((bm[1] - '1') * 8 + (bm[0] - 'a'));
            g_profile_bm.to_square = (uint8_t)((bm[3] - '1') * 8 + (bm[2] - 'a'));
        }
        toggles_loaded = true;
        const char *active_preset =
            Config::ACTIVE == &Configs::LIGHTNING     ? "LIGHTNING"
            : Config::ACTIVE == &Configs::BLITZ       ? "BLITZ"
            : Config::ACTIVE == &Configs::STANDARD    ? "STANDARD"
            : Config::ACTIVE == &Configs::LONG_FORMAT ? "LONG_FORMAT"
                                                      : "custom";
        // ⚠️ EVAL_ARM leads the dump deliberately: it decides WHICH EVAL produced every number that
        // follows, and a grepped or truncated stderr must still answer that question.
        std::cerr << "[toggles] EVAL_ARM=" << Config::EVAL_ARM
                  << " SEARCH_ARM=" << Config::SEARCH_ARM
                  << " MOVEGEN_FAST=" << Config::MOVEGEN_FAST
                  << " SV2_LAZY_GEN=" << Config::SV2_LAZY_GEN
                  << " EVAL_V2_RUNG=" << Config::EVAL_V2_RUNG
                  << " EVAL_V2_PAWN_MG=" << Config::EVAL_V2_PAWN_MG
                  << " PASSER_V2_MAG=" << Config::PASSER_V2_MAG
                  // ☠️ The path-safety ladder silently needs the SHARED ATTACK BUILD, which runs only if
                  // one of KS / mobility / space / threats is on. A diagnostic arm that disables those
                  // would set PATH_PCT and measure nothing, so the dump states the dependency's state
                  // rather than the knob alone (toggles-dump-advertises-dead-knobs).
                  << " PASSER_V2_PATH_PCT=" << Config::PASSER_V2_PATH_PCT
                  << (Config::PASSER_V2_PATH_PCT != 0
                      && !(Config::KS_V2_MAX > 0 || Config::MOB_V2_MAG > 0
                           || Config::SPACE_V2_MAG > 0 || Config::THREAT_V2_PCT > 0)
                      ? "(INERT:no-attack-build)" : "")
                  << " PST_V2_KING_EG_ONLY=" << Config::PST_V2_KING_EG_ONLY
                  << " PST_V2_TAPERED=" << Config::PST_V2_TAPERED
                  << " PST_V2_ZERO=" << Config::PST_V2_ZERO
                  << " C1_V2_FIT=" << Config::C1_V2_FIT
                  << " KS_V2_ATT_XRAY=" << Config::KS_V2_ATT_XRAY << " KS_V2_PIN_DEF=" << Config::KS_V2_PIN_DEF
                  << " KS_V2_GATE=" << Config::KS_V2_GATE << " KS_V2_DEFAWARE=" << Config::KS_V2_DEFAWARE
                  << " KS_V2_ADJ_INST=" << Config::KS_V2_ADJ_INST << " KS_V2_UNSAFE=" << Config::KS_V2_UNSAFE
                  << " KS_V2_BLOCKERS=" << Config::KS_V2_BLOCKERS << " KS_V2_FLANK_ATT=" << Config::KS_V2_FLANK_ATT
                  << " KS_V2_FLANK_ATT2=" << Config::KS_V2_FLANK_ATT2 << " KS_V2_FLANK_DEF=" << Config::KS_V2_FLANK_DEF
                  << " KS_V2_KNIGHT_DEF=" << Config::KS_V2_KNIGHT_DEF
                  << " KS_V2_CONTEST_EXCESS=" << Config::KS_V2_CONTEST_EXCESS
                  << " KS_V2_CONTEST_SQ=" << Config::KS_V2_CONTEST_SQ << " KS_V2_CONTEST_SQ_Q=" << Config::KS_V2_CONTEST_SQ_Q
                  << " KS_V2_SHELTER_K=" << Config::KS_V2_SHELTER_K
                  << " KSB_V2=" << Config::KSB_V2 << " KSB_V2_CASTLE=" << Config::KSB_V2_CASTLE
                  << " KFL_V2=" << Config::KFL_V2 << " KPROT_V2=" << Config::KPROT_V2 << " PX_V2=" << Config::PX_V2
                  << " WIN_V2=" << Config::WIN_V2 << " WIN_V2_PASSED=" << Config::WIN_V2_PASSED
                  << " WIN_V2_PAWNS=" << Config::WIN_V2_PAWNS << " WIN_V2_OUTFLANK=" << Config::WIN_V2_OUTFLANK
                  << " WIN_V2_INFILT=" << Config::WIN_V2_INFILT << " WIN_V2_FLANKS=" << Config::WIN_V2_FLANKS
                  << " WIN_V2_PAWN_END=" << Config::WIN_V2_PAWN_END << " WIN_V2_UNWIN=" << Config::WIN_V2_UNWIN
                  << " WIN_V2_BASE=" << Config::WIN_V2_BASE << " WIN_V2_CAP=" << Config::WIN_V2_CAP
                  << " WIN_V2_DAMP=" << Config::WIN_V2_DAMP << " WIN_V2_PHASE_MAX=" << Config::WIN_V2_PHASE_MAX
                  << " WIN_V2_SKIP_PAWNEND=" << Config::WIN_V2_SKIP_PAWNEND
                  << " POT_V2_WIN=" << Config::POT_V2_WIN << " POT_V2_WIN_BASE=" << Config::POT_V2_WIN_BASE
                  << " POT_V2_WIN_SP=" << Config::POT_V2_WIN_SP << " POT_V2_WIN_ONEFLANK=" << Config::POT_V2_WIN_ONEFLANK
                  << " POT_V2_WIN_OCB=" << Config::POT_V2_WIN_OCB << " POT_V2_WIN_PASSED=" << Config::POT_V2_WIN_PASSED
                  << " POT_V2_WIN_OCBX=" << Config::POT_V2_WIN_OCBX << " POT_V2_WIN_OCBX_PC=" << Config::POT_V2_WIN_OCBX_PC
                  << " POT_V2_WIN_ROOKE=" << Config::POT_V2_WIN_ROOKE << " POT_V2_WIN_QNOQ=" << Config::POT_V2_WIN_QNOQ
                  << " POT_V2_WIN_QNOQ_MINOR=" << Config::POT_V2_WIN_QNOQ_MINOR
                  << " POT_V2_WIN_LONEMINOR=" << Config::POT_V2_WIN_LONEMINOR << " POT_V2_CAP_LAST=" << Config::POT_V2_CAP_LAST
                  << " POT_V2_WIN_PAWNEND=" << Config::POT_V2_WIN_PAWNEND << " POT_V2_WIN_ONEMINOR=" << Config::POT_V2_WIN_ONEMINOR
                  << " POT_V2_RACE=" << Config::POT_V2_RACE << " POT_V2_RACE_W=" << Config::POT_V2_RACE_W_BEST << "/"
                  << Config::POT_V2_RACE_W_SECOND << "/" << Config::POT_V2_RACE_W_PROMO << "/" << Config::POT_V2_RACE_W_BREAK << "/"
                  << Config::POT_V2_RACE_W_DECISIVE << "/" << Config::POT_V2_RACE_W_OVER << "/" << Config::POT_V2_RACE_W_TEMPI << "/"
                  << Config::POT_V2_RACE_W_STM << " POT_V2_WIN_RACE=" << Config::POT_V2_WIN_RACE << " CONN_V2=" << Config::CONN_V2 << " V2_SHIP_GEN=" << Config::V2_SHIP_GEN
                  << " V2_VAL_MG=" << Config::V2_VAL_MG[1] << "/" << Config::V2_VAL_MG[2] << "/" << Config::V2_VAL_MG[3] << "/" << Config::V2_VAL_MG[4]
                  << " V2_VAL_EG=" << Config::V2_VAL_EG[1] << "/" << Config::V2_VAL_EG[2] << "/" << Config::V2_VAL_EG[3] << "/" << Config::V2_VAL_EG[4]
                  << " MCL_V2=" << Config::MCL_V2 << " MCL_V2_Q0=" << Config::MCL_V2_Q0 << " MCL_V2_QR=" << Config::MCL_V2_QR
                  << " MCL_V2_QM=" << Config::MCL_V2_QM << " MCL_V2_QP=" << Config::MCL_V2_QP
                  << " MCL_V2_R2M=" << Config::MCL_V2_R2M << " MCL_V2_MP0=" << Config::MCL_V2_MP0
                  << " MCL_V2_MPP=" << Config::MCL_V2_MPP << " MCL_V2_PAIR=" << Config::MCL_V2_PAIR
                  << " KS_V2_W_N=" << Config::KS_V2_W_N << " KS_V2_W_B=" << Config::KS_V2_W_B
                  << " KS_V2_W_R=" << Config::KS_V2_W_R << " KS_V2_W_Q=" << Config::KS_V2_W_Q
                  << " PST_V2_FILE=" << (std::getenv("PST_V2_FILE") ? std::getenv("PST_V2_FILE") : "")
                  << " KS_V2_EG_PCT=" << Config::KS_V2_EG_PCT
                  << " PS_V2_REAR_DOUBLED=" << Config::PS_V2_REAR_DOUBLED
                  << " EVAL_V2_PAIR=" << Config::EVAL_V2_PAIR
                  << " PS_V2_WEAKUNOPP_MG=" << Config::PS_V2_WEAKUNOPP_MG
                  << " PS_V2_WEAKUNOPP_EG=" << Config::PS_V2_WEAKUNOPP_EG
                  << " TEMPO_V2_MG=" << Config::TEMPO_V2_MG
                  << " TEMPO_V2_EG=" << Config::TEMPO_V2_EG
                  << " DRAW_V2_CLASS=" << Config::DRAW_V2_CLASS
                  << " DRAW_V2_KPK=" << Config::DRAW_V2_KPK
                  << " DRAW_V2_KPK_EXACT=" << Config::DRAW_V2_KPK_EXACT
                  << " MOB_V2_MAG=" << Config::MOB_V2_MAG
                  << " MOB_V2_EXCL_QUEEN=" << Config::MOB_V2_EXCL_QUEEN
                  << " MOB_V2_EXCL_LOWRANK=" << Config::MOB_V2_EXCL_LOWRANK
                  << " MOB_V2_TABLE=" << Config::MOB_V2_TABLE
                  << " MOB_V2_EG_PCT=" << Config::MOB_V2_EG_PCT
                  << " MOB_V2_PIN=" << Config::MOB_V2_PIN
                  << " MOB_V2_SAFE=" << Config::MOB_V2_SAFE
                  << " BPAIR_V2_MAG=" << Config::BPAIR_V2_MAG
                  << " BPAIR_V2_FORM=" << Config::BPAIR_V2_FORM
                  << " KAUF_V2_MAG=" << Config::KAUF_V2_MAG
                  << " KAUF_V2_PAIR=" << Config::KAUF_V2_PAIR
                  << " KAUF_V2_FORM=" << Config::KAUF_V2_FORM
                  << " TIER2_V2_MAG=" << Config::TIER2_V2_MAG
                  << " MOPUP_V2=" << Config::MOPUP_V2
                  << " SPACE_V2_MAG=" << Config::SPACE_V2_MAG
                  << " SPACE_V2_REGION=" << Config::SPACE_V2_REGION
                  << " SPACE_V2_SAFE=" << Config::SPACE_V2_SAFE
                  << " SPACE_V2_WEIGHT=" << Config::SPACE_V2_WEIGHT
                  << " SPACE_V2_BEHIND=" << Config::SPACE_V2_BEHIND
                  << " SPACE_V2_GATE_PCT=" << Config::SPACE_V2_GATE_PCT
                  << " THREAT_V2_PCT=" << Config::THREAT_V2_PCT
                  << " THREAT_V2_MG_PCT=" << Config::THREAT_V2_MG_PCT
                  << " THREAT_V2_EG_PCT=" << Config::THREAT_V2_EG_PCT
                  << " THREAT_V2_GATE=" << Config::THREAT_V2_GATE
                  << " THREAT_V2_HANGING=" << Config::THREAT_V2_HANGING
                  << " THREAT_V2_RESTRICT=" << Config::THREAT_V2_RESTRICT
                  << " THREAT_V2_KING=" << Config::THREAT_V2_KING
                  << " THREAT_V2_PAWN_TARGETS=" << Config::THREAT_V2_PAWN_TARGETS
                  << " THREAT_V2_PUSH=" << Config::THREAT_V2_PUSH
                  << " ROOKFILE_V2_OPEN=" << Config::ROOKFILE_V2_OPEN
                  << " ROOKFILE_V2_SEMI=" << Config::ROOKFILE_V2_SEMI
                  << " OUTPOST_V2_PCT=" << Config::OUTPOST_V2_PCT
                  << " REACH_V2_PCT=" << Config::REACH_V2_PCT
                  << " BEHIND_V2_PCT=" << Config::BEHIND_V2_PCT
                  << " BEHIND_V2_FORM=" << Config::BEHIND_V2_FORM
                  << " BADB_V2_PCT=" << Config::BADB_V2_PCT
                  << " LONGDIAG_V2_PCT=" << Config::LONGDIAG_V2_PCT
                  << " TRAPROOK_V2_PCT=" << Config::TRAPROOK_V2_PCT
                  << " WEAKQ_V2_PCT=" << Config::WEAKQ_V2_PCT
                  << " OUTPOST_V2_FORM=" << Config::OUTPOST_V2_FORM
                  << " BADB_V2_FORM=" << Config::BADB_V2_FORM
                  << " TRAPROOK_V2_FORM=" << Config::TRAPROOK_V2_FORM
                  << " LATENT_V2_PCT=" << Config::LATENT_V2_PCT
                  << " PS_V2_MAG=" << Config::PS_V2_MAG
                  << " PS_V2_CONN_FORM=" << Config::PS_V2_CONN_FORM
                  << " PS_V2_FILE_TILT=" << Config::PS_V2_FILE_TILT
                  << " KS_V2_MAX=" << Config::KS_V2_MAX
                  << " KS_V2_HALF=" << Config::KS_V2_HALF
                  << " KS_V2_COORD=" << Config::KS_V2_COORD
                  << " KS_V2_CHK_PROFILE=" << Config::KS_V2_CHK_PROFILE
                  << " KS_V2_ATT_PROFILE=" << Config::KS_V2_ATT_PROFILE
                  << " LMR=" << Config::ENABLE_LMR
                  << " FUTILITY=" << Config::ENABLE_FUTILITY
                  << " RAZORING=" << Config::ENABLE_RAZORING
                  << " ROOT_RAZOR_CONTINUE=" << Config::ROOT_RAZOR_CONTINUE
                  << " RAZOR_BASE=" << Config::RAZOR_BASE
                  << " RAZOR_FLOOR=" << Config::RAZOR_FLOOR
                  << " RAZOR_DECAY_PCT=" << Config::RAZOR_DECAY_PCT
                  << " NULLMOVE=" << Config::ENABLE_NULLMOVE
                  << " NULLMOVE_PROGRESSIVE=" << Config::NULLMOVE_PROGRESSIVE
                  << " NULLMOVE_EXTRA=" << Config::NULLMOVE_EXTRA
                  << " ENABLE_PROBCUT=" << Config::ENABLE_PROBCUT
                  << " PROBCUT_MARGIN=" << Config::PROBCUT_MARGIN
                  << " PROBCUT_MIN_DEPTH=" << Config::PROBCUT_MIN_DEPTH
                  << " PROBCUT_DEPTH_REDUCTION=" << Config::PROBCUT_DEPTH_REDUCTION
                  << " PROBCUT_CANDIDATES=" << Config::PROBCUT_CANDIDATES
                  << " ENABLE_PROBCUT_NO_TT_STORE=" << Config::ENABLE_PROBCUT_NO_TT_STORE
                  << " ENABLE_IIR=" << Config::ENABLE_IIR
                  << " IIR_MIN_DEPTH=" << Config::IIR_MIN_DEPTH
                  << " ENABLE_SIMPL_BIAS=" << Config::ENABLE_SIMPL_BIAS
                  << " SIMPL_AHEAD_THRESH=" << Config::SIMPL_AHEAD_THRESH
                  << " SIMPL_MARGIN=" << Config::SIMPL_MARGIN
                  << " ENABLE_PRUNE_LOG=" << Config::ENABLE_PRUNE_LOG
                  << " PRUNE_LOG_STRIDE=" << Config::PRUNE_LOG_STRIDE
                  << " ENABLE_CORRHIST_LOG=" << Config::ENABLE_CORRHIST_LOG
                  << " CORRHIST_LOG_STRIDE=" << Config::CORRHIST_LOG_STRIDE
                  << " ENABLE_CORR_HIST=" << Config::ENABLE_CORR_HIST
                  << " CORR_SHIFT=" << Config::CORR_SHIFT << " CORR_MAX=" << Config::CORR_MAX
                  << " CORR_W=" << Config::CORR_W << " CORR_DIV=" << Config::CORR_DIV
                  << " ENABLE_CUTOFF_CLASS=" << Config::ENABLE_CUTOFF_CLASS
                  << " ENABLE_PIECE_CONTHIST=" << Config::ENABLE_PIECE_CONTHIST
                  << " PIECE_CONTHIST_SHIFT=" << Config::PIECE_CONTHIST_SHIFT
                  << " ENABLE_THREAT_HIST=" << Config::ENABLE_THREAT_HIST
                  << " THREAT_HIST_SHIFT=" << Config::THREAT_HIST_SHIFT
                  << " ENABLE_SINGULAR=" << Config::ENABLE_SINGULAR
                  << " SINGULAR_MARGIN=" << Config::SINGULAR_MARGIN
                  << " SINGULAR_MIN_DEPTH=" << Config::SINGULAR_MIN_DEPTH
                  << " SINGULAR_MAX_EXT=" << Config::SINGULAR_MAX_EXT
                  << " SINGULAR_ISO=" << Config::SINGULAR_ISO
                  << " SINGULAR_REST=" << Config::SINGULAR_REST
                  << " SINGULAR_NEG_EXT=" << Config::SINGULAR_NEG_EXT
                  << " ENABLE_NULLMOVE_EVAL_R=" << Config::ENABLE_NULLMOVE_EVAL_R
                  << " NULLMOVE_R_DIV=" << Config::NULLMOVE_R_DIV
                  << " NULLMOVE_R_CAP=" << Config::NULLMOVE_R_CAP
                  << " QDELTA=" << Config::ENABLE_QDELTA
                  << " DELTA_MARGIN=" << Config::DELTA_MARGIN
                  << " MAX_QDEPTH=" << Config::MAX_QDEPTH
                  << " LMR_PROFILE=" << Config::LMR_PROFILE
                  << " PROTECT_KILLERS=" << Config::PROTECT_KILLERS
                  << " PROTECT_PV=" << Config::PROTECT_PV
                  << " PROTECT_MAX_IDX=" << Config::PROTECT_MAX_IDX
                  << " PROTECT_TT_DEPTH=" << Config::PROTECT_TT_DEPTH
                  << " TT_GUARD_DEPTH_MARGIN=" << Config::TT_GUARD_DEPTH_MARGIN
                  << " ENABLE_HISTORY_LMR=" << Config::ENABLE_HISTORY_LMR
                  << " HISTORY_LMR_CAP=" << Config::HISTORY_LMR_CAP
                  << " HISTORY_LMR_MORE_CAP=" << Config::HISTORY_LMR_MORE_CAP
                  << " HISTORY_LMR_SCALE=" << Config::HISTORY_LMR_SCALE
                  << " HISTORY_LMR_SCALE_CAP=" << Config::HISTORY_LMR_SCALE_CAP
                  << " ENABLE_STATSCORE_LMR=" << Config::ENABLE_STATSCORE_LMR
                  << " STATSCORE_OFFSET=" << Config::STATSCORE_OFFSET
                  << " STATSCORE_DIVISOR=" << Config::STATSCORE_DIVISOR
                  << " STATSCORE_CLAMP=" << Config::STATSCORE_CLAMP
                  << " STATSCORE_MAIN_W=" << Config::STATSCORE_MAIN_W
                  << " STATSCORE_CONT1_W=" << Config::STATSCORE_CONT1_W
                  << " STATSCORE_CONT2_W=" << Config::STATSCORE_CONT2_W
                  << " STATSCORE_KILLER_BONUS=" << Config::STATSCORE_KILLER_BONUS
                  << " ENABLE_STATSCORE_PROFILE=" << Config::ENABLE_STATSCORE_PROFILE
                  << " ENABLE_PRUNE_SHADOW=" << Config::ENABLE_PRUNE_SHADOW
                  << " SHADOW_N=" << Config::SHADOW_N
                  << " ENABLE_CUTCAL_LOG=" << Config::ENABLE_CUTCAL_LOG
                  << " ENABLE_QCUT=" << Config::ENABLE_QCUT
                  << " QCUT_LAMBDA=" << Config::QCUT_LAMBDA
                  << " QCUT_MAX=" << Config::QCUT_MAX
                  << " QCUT_MALUS_DIV=" << Config::QCUT_MALUS_DIV
                  << " ENABLE_LMR_CAPCHAIN=" << Config::ENABLE_LMR_CAPCHAIN
                  << " CAPCHAIN_REDUCE_LESS=" << Config::CAPCHAIN_REDUCE_LESS
                  << " CAPCHAIN_RUN_THRESH=" << Config::CAPCHAIN_RUN_THRESH
                  << " ENABLE_LMP=" << Config::ENABLE_LMP
                  << " NULL_NPM_GUARD=" << Config::NULL_NPM_GUARD
                  << " NULL_NPM_MIN=" << Config::NULL_NPM_MIN
                  << " PE_PRUNE_GATE=" << Config::PE_PRUNE_GATE
                  << " PE_PASSER_EXT=" << Config::PE_PASSER_EXT
                  << " ENABLE_SEE_PRUNE=" << Config::ENABLE_SEE_PRUNE
                  << " SEE_PRUNE_MARGIN=" << Config::SEE_PRUNE_MARGIN
                  << " SEE_PRUNE_MAX_DEPTH=" << Config::SEE_PRUNE_MAX_DEPTH
                  << " SEE_PRUNE_CAPTURE_SLOPE=" << Config::SEE_PRUNE_CAPTURE_SLOPE
                  << " SEE_PRUNE_CAPTURE_GUARD=" << Config::SEE_PRUNE_CAPTURE_GUARD
                  << " CAPT_LOSING_LMR=" << Config::CAPT_LOSING_LMR
                  << " CAPT_LMR_MIN_RD=" << Config::CAPT_LMR_MIN_RD
                  << " CAPT_LMR_HIST_BAR=" << Config::CAPT_LMR_HIST_BAR
                  << " LMP_MAX_DEPTH=" << Config::LMP_MAX_DEPTH
                  << " LMP_BASE=" << Config::LMP_BASE
                  << " LMP_SCALE=" << Config::LMP_SCALE
                  << " ENABLE_LMP_HIST_EXEMPT=" << Config::ENABLE_LMP_HIST_EXEMPT
                  << " LMP_HIST_EXEMPT=" << Config::LMP_HIST_EXEMPT
                  << " ENABLE_HIST_PRUNE=" << Config::ENABLE_HIST_PRUNE
                  << " HIST_PRUNE_COEF=" << Config::HIST_PRUNE_COEF
                  << " HIST_PRUNE_MAX_DEPTH=" << Config::HIST_PRUNE_MAX_DEPTH
                  << " HIST_PRUNE_FORM=" << Config::HIST_PRUNE_FORM
                  << " CAPHIST_QUIET_MALUS=" << Config::CAPHIST_QUIET_MALUS
                  << " ENABLE_LAZY_RESORT=" << Config::ENABLE_LAZY_RESORT
                  << " PROMOTE_TOP_K=" << Config::PROMOTE_TOP_K
                  << " RESORT_AFTER_REUSES=" << Config::RESORT_AFTER_REUSES
                  << " LAZY_RESORT_MIN_CUTOFF_IDX=" << Config::LAZY_RESORT_MIN_CUTOFF_IDX
                  << " ENABLE_PASSER_PRUNE_EXEMPT=" << Config::ENABLE_PASSER_PRUNE_EXEMPT
                  << " PASSER_EXEMPT_ADV=" << Config::PASSER_EXEMPT_ADV
                  << " ENABLE_MATE_DRIVE_SCALE=" << Config::ENABLE_MATE_DRIVE_SCALE
                  << " ENABLE_ENDGAME_SCALE=" << Config::ENABLE_ENDGAME_SCALE
                  << " SCALE_PASSED_PAWN=" << Config::SCALE_PASSED_PAWN
                  << " SCALE_LATENT_THREAT=" << Config::SCALE_LATENT_THREAT
                  << " ENABLE_THREATS=" << Config::ENABLE_THREATS
                  << " SCALE_THREATS=" << Config::SCALE_THREATS
                  << " THREATS_STANDING_ONLY=" << Config::THREATS_STANDING_ONLY
                  << " THREAT_ATT2_PROTECT=" << Config::THREAT_ATT2_PROTECT
                  << " THREAT_MINOR_ON_DEFENDED=" << Config::THREAT_MINOR_ON_DEFENDED
                  << " THREAT_SAFE_PAWN_REQUIRE_SAFE=" << Config::THREAT_SAFE_PAWN_REQUIRE_SAFE
                  << " SCALE_CENTRAL=" << Config::SCALE_CENTRAL
                  << " SCALE_CAPTURE_GAINS=" << Config::SCALE_CAPTURE_GAINS
                  << " PP_OPP_PAWN_PEN=" << Config::PP_OPP_PAWN_PEN
                  << " PP_BLOCKADE_PEN=" << Config::PP_BLOCKADE_PEN
                  << " PP_UNBLOCKED=" << Config::PP_UNBLOCKED
                  << " PP_DIAG_SUPPORT=" << Config::PP_DIAG_SUPPORT
                  << " PP_FILE_CLEAR=" << Config::PP_FILE_CLEAR
                  << " PP_HORIZ_SUPPORT=" << Config::PP_HORIZ_SUPPORT
                  << " SCALE_PLACE_PAWN=" << Config::SCALE_PLACE_PAWN
                  << " SCALE_PLACE_KNIGHT=" << Config::SCALE_PLACE_KNIGHT
                  << " SCALE_PLACE_BISHOP=" << Config::SCALE_PLACE_BISHOP
                  << " SCALE_PLACE_QUEEN=" << Config::SCALE_PLACE_QUEEN
                  << " SCALE_PLACE_KING_EG=" << Config::SCALE_PLACE_KING_EG
                  << " CENTER_INNER_MULT=" << Config::CENTER_INNER_MULT
                  << " CENTER_OUTER_MULT=" << Config::CENTER_OUTER_MULT
                  << " IMBALANCE_SCALE=" << Config::IMBALANCE_SCALE
                  << " OVD_BOUNDED_MODE=" << Config::OVD_BOUNDED_MODE
                  << " OVD_CAP=" << Config::OVD_CAP
                  << " OVD_KNEE=" << Config::OVD_KNEE
                  << " OVD_DENOM_FLOOR=" << Config::OVD_DENOM_FLOOR
                  << " CENTRAL_BOUNDED_MODE=" << Config::CENTRAL_BOUNDED_MODE
                  << " CENTRAL_CAP=" << Config::CENTRAL_CAP
                  << " CENTRAL_KNEE=" << Config::CENTRAL_KNEE
                  << " BISHOP_PAIR_BONUS=" << Config::BISHOP_PAIR_BONUS
                  << " KNIGHT_PAIR_BONUS=" << Config::KNIGHT_PAIR_BONUS
                  << " ROOK_OPEN_BASE=" << Config::ROOK_OPEN_BASE
                  << " ROOK_OPEN_CAP=" << Config::ROOK_OPEN_CAP
                  << " ROOK_7TH=" << Config::ROOK_7TH
                  << " ROOK_CONNECTED=" << Config::ROOK_CONNECTED
                  << " ROOK_SEMI=" << Config::ROOK_SEMI
                  << " ROOK_PASSER_OWN=" << Config::ROOK_PASSER_OWN
                  << " ROOK_PASSER_ENEMY=" << Config::ROOK_PASSER_ENEMY
                  << " ROOK_OWN_PAWN_BASE=" << Config::ROOK_OWN_PAWN_BASE
                  << " ROOK_OWN_PAWN_RAMP=" << Config::ROOK_OWN_PAWN_RAMP
                  << " ROOK_ENEMY_PAWN_PEN=" << Config::ROOK_ENEMY_PAWN_PEN
                  << " ROOK_MINOR_BLOCK=" << Config::ROOK_MINOR_BLOCK
                  << " ROOK_ROOK_BLOCK=" << Config::ROOK_ROOK_BLOCK
                  << " ROOK_SEMI_CONNECTED=" << Config::ROOK_SEMI_CONNECTED
                  << " SCALE_PAWN_RANK=" << Config::SCALE_PAWN_RANK
                  << " SCALE_PASSED_RANK=" << Config::SCALE_PASSED_RANK
                  << " SCALE_ENDGAME_RANK=" << Config::SCALE_ENDGAME_RANK
                  << " ENABLE_PAWN_OBSTRUCTION_BLEND=" << Config::ENABLE_PAWN_OBSTRUCTION_BLEND
                  << " PAWN_OBS_LO=" << Config::PAWN_OBS_LO
                  << " PAWN_OBS_HI=" << Config::PAWN_OBS_HI
                  << " PAWN_OBS_LO_EG=" << Config::PAWN_OBS_LO_EG
                  << " PAWN_OBS_HI_EG=" << Config::PAWN_OBS_HI_EG
                  << " PAWN_CLAMP_MID=" << Config::PAWN_CLAMP_MID
                  << " PAWN_CLAMP_EG=" << Config::PAWN_CLAMP_EG
                  << " EG_PHALANX=" << Config::EG_PHALANX
                  << " EG_SUPPORT=" << Config::EG_SUPPORT
                  << " EG_DEFEND=" << Config::EG_DEFEND
                  << " EG_LATENT=" << Config::EG_LATENT
                  << " EG_EXIST_KNIGHT=" << Config::EG_EXIST_KNIGHT
                  << " EG_EXIST_BISHOP=" << Config::EG_EXIST_BISHOP
                  << " EG_EXIST_ROOK=" << Config::EG_EXIST_ROOK
                  << " EG_EXIST_QUEEN=" << Config::EG_EXIST_QUEEN
                  << " MG_CLAMP_KNIGHT=" << Config::MG_CLAMP_KNIGHT
                  << " MG_CLAMP_BISHOP_A=" << Config::MG_CLAMP_BISHOP_A
                  << " MG_CLAMP_BISHOP_B=" << Config::MG_CLAMP_BISHOP_B
                  << " EG_CLAMP_KNIGHT=" << Config::EG_CLAMP_KNIGHT
                  << " EG_CLAMP_BISHOP=" << Config::EG_CLAMP_BISHOP
                  << " EG_CLAMP_ROOK=" << Config::EG_CLAMP_ROOK
                  << " EG_CLAMP_QUEEN=" << Config::EG_CLAMP_QUEEN
                  << " ENABLE_WINNABILITY=" << Config::ENABLE_WINNABILITY
                  << " WINNAB_PASSED=" << Config::WINNAB_PASSED
                  << " WINNAB_PAWNS=" << Config::WINNAB_PAWNS
                  << " WINNAB_OUTFLANK=" << Config::WINNAB_OUTFLANK
                  << " WINNAB_FLANKS=" << Config::WINNAB_FLANKS
                  << " WINNAB_INFILT=" << Config::WINNAB_INFILT
                  << " WINNAB_NO_NPM=" << Config::WINNAB_NO_NPM
                  << " WINNAB_UNWINNABLE=" << Config::WINNAB_UNWINNABLE
                  << " WINNAB_TENSION=" << Config::WINNAB_TENSION
                  << " WINNAB_BASE=" << Config::WINNAB_BASE
                  << " WINNAB_MG_OFFSET=" << Config::WINNAB_MG_OFFSET
                  << " WINNAB_SCALE=" << Config::WINNAB_SCALE
                  << " ENABLE_CLOSEDNESS=" << Config::ENABLE_CLOSEDNESS
                  << " CLOSED_N4=" << Config::CLOSED_N[4]
                  << " CLOSED_R4=" << Config::CLOSED_R[4]
                  << " CLOSED_B4=" << Config::CLOSED_B_PCT[4]
                  << " PHASE_BLEND_LO=" << Config::PHASE_BLEND_LO
                  << " PHASE_BLEND_RANGE=" << Config::PHASE_BLEND_RANGE
                  << " STRUCT_OPPOSED_MG_PCT=" << Config::STRUCT_OPPOSED_MG_PCT
                  << " STRUCT_OPPOSED_EG_PCT=" << Config::STRUCT_OPPOSED_EG_PCT
                  << " ENABLE_PASSER_DEFER_ON_FLAG=" << Config::ENABLE_PASSER_DEFER_ON_FLAG
                  << " PASSER_R_MAX=" << Config::PASSER_R_MAX
                  << " PPS_OWN_BLOCK=" << Config::PPS_OWN_BLOCK
                  << " PPS_ENEMY_BLOCK=" << Config::PPS_ENEMY_BLOCK
                  << " PPS_OWN_ATTACK=" << Config::PPS_OWN_ATTACK
                  << " PPS_ENEMY_ATTACK=" << Config::PPS_ENEMY_ATTACK
                  << " SCALE_PAWN_WALL=" << Config::SCALE_PAWN_WALL
                  << " SCALE_PAWN_CHAIN=" << Config::SCALE_PAWN_CHAIN
                  << " BISHOP_MOB_PAWN_ATTACK=" << Config::BISHOP_MOB_PAWN_ATTACK
                  << " BISHOP_MOB_SECONDARY=" << Config::BISHOP_MOB_SECONDARY
                  << " THREAT_ATTACK_MULT=" << Config::THREAT_ATTACK_MULT
                  << " THREAT_PRESENCE_MULT=" << Config::THREAT_PRESENCE_MULT
                  << " THREAT_PAWN=" << Config::THREAT_PAWN
                  << " THREAT_KNIGHT=" << Config::THREAT_KNIGHT
                  << " THREAT_BISHOP=" << Config::THREAT_BISHOP
                  << " THREAT_ROOK=" << Config::THREAT_ROOK
                  << " THREAT_QUEEN=" << Config::THREAT_QUEEN
                  << " SCALE_ATTACK_LAYER=" << Config::SCALE_ATTACK_LAYER
                  << " REALIZ_MAT_K=" << Config::REALIZ_MAT_K
                  << " REALIZ_MAT_THRESH=" << Config::REALIZ_MAT_THRESH
                  << " REALIZ_PHASE_K=" << Config::REALIZ_PHASE_K
                  << " REALIZ_FLOOR=" << Config::REALIZ_FLOOR
                  << " PASSER_BLOCK_ADV=" << Config::PASSER_BLOCK_ADV
                  << " PASSER_ENEMY_CREDIT_PCT=" << Config::PASSER_ENEMY_CREDIT_PCT
                  << " ENABLE_PASSER_DANGER=" << Config::ENABLE_PASSER_DANGER
                  << " PASSER_DANGER_BASE1=" << Config::PASSER_DANGER_BASE1
                  << " PASSER_DANGER_D2=" << Config::PASSER_DANGER_D2
                  << " PASSER_DANGER_D4=" << Config::PASSER_DANGER_D4
                  << " PASSER_CONTEST_STOP=" << Config::PASSER_CONTEST_STOP
                  << " PASSER_CONTEST_PATH=" << Config::PASSER_CONTEST_PATH
                  << " PASSER_REAR_ENEMY=" << Config::PASSER_REAR_ENEMY
                  << " PASSER_REAR_OWN=" << Config::PASSER_REAR_OWN
                  << " PASSER_KING_FAR=" << Config::PASSER_KING_FAR
                  << " PASSER_KING_HELP=" << Config::PASSER_KING_HELP
                  << " PASSER_MAG_SCALE=" << Config::PASSER_MAG_SCALE
                  << " PASSER_R_CAP=" << Config::PASSER_R_CAP
                  << " PASSER_R_FLOOR=" << Config::PASSER_R_FLOOR
                  << " ENABLE_PASSER_KRACE_MG=" << Config::ENABLE_PASSER_KRACE_MG
                  << " PASSER_KRACE_MG_PCT=" << Config::PASSER_KRACE_MG_PCT
                  << " ENABLE_PASSER_V2=" << Config::ENABLE_PASSER_V2
                  << " ENABLE_PASSER_V3=" << Config::ENABLE_PASSER_V3
                  << " ENABLE_PASSER_DETECT_SF=" << Config::ENABLE_PASSER_DETECT_SF
                  << " PASSER_CANDIDATE_DOCK=" << Config::PASSER_CANDIDATE_DOCK
                  << " ENABLE_KAUFMAN_IMBALANCE=" << Config::ENABLE_KAUFMAN_IMBALANCE
                  << " KAUFMAN_SCALE=" << Config::KAUFMAN_SCALE
                  << " ENABLE_KS_AIM=" << Config::ENABLE_KS_AIM
                  << " KS_AIM_BISHOP=" << Config::KS_AIM_BISHOP
                  << " KS_AIM_ROOK=" << Config::KS_AIM_ROOK
                  << " KS_AIM_QUEEN=" << Config::KS_AIM_QUEEN
                  << " KS_MIN_ATTACKERS=" << Config::KS_MIN_ATTACKERS
                  << " ENABLE_KS_RING_GATE=" << Config::ENABLE_KS_RING_GATE
                  << " KS_ATT_PRODUCT=" << Config::KS_ATT_PRODUCT
                  << " KS_COORD_GATE_MODE=" << Config::KS_COORD_GATE_MODE
                  << " KS_COORD_DIVISOR=" << Config::KS_COORD_DIVISOR
                  << " KS_ACCUM_MODE=" << Config::KS_ACCUM_MODE
                  << " KS_NQ_SUP=" << Config::KS_NQ_SUP
                  << " KS_WIN_SUP=" << Config::KS_WIN_SUP
                  << " KS_ACCUM_THRESH=" << Config::KS_ACCUM_THRESH
                  << " KS_ACCUM_LIN=" << Config::KS_ACCUM_LIN
                  << " KS_ACCUM_SQUARE=" << Config::KS_ACCUM_SQUARE
                  << " KS_ACCUM_DIV=" << Config::KS_ACCUM_DIV
                  << " ENABLE_KS_UNIFIED=" << Config::ENABLE_KS_UNIFIED
                  << " KS_PHASE_FLOOR=" << Config::KS_PHASE_FLOOR
                  << " KS_EG_MAT_GATE=" << Config::KS_EG_MAT_GATE
                  << " KS_EG_MAT_HI=" << Config::KS_EG_MAT_HI
                  << " KS_EG_MAT_FLOOR=" << Config::KS_EG_MAT_FLOOR
                  << " KS_OVERLOAD=" << Config::KS_OVERLOAD
                  << " KS_DEFAWARE_MODE=" << Config::KS_DEFAWARE_MODE
                  << " KS_DEFAWARE_COUNT_SHR=" << Config::KS_DEFAWARE_COUNT_SHR
                  << " ENABLE_KS_WEAK_ATT2=" << Config::ENABLE_KS_WEAK_ATT2
                  << " KS_SQC_MODE=" << Config::KS_SQC_MODE
                  << " KS_SQPRUNE_MODE=" << Config::KS_SQPRUNE_MODE
                  << " CAPG_KS_DAMP=" << Config::CAPG_KS_DAMP
                  << " CAPG_KS_DAMP_PIVOT=" << Config::CAPG_KS_DAMP_PIVOT
                  << " KS_ONSET_MODE=" << Config::KS_ONSET_MODE
                  << " KS_PIN_ATT=" << Config::KS_PIN_ATT
                  << " KS_ADJACENCY=" << Config::KS_ADJACENCY
                  << " KS_PIN_MODE=" << Config::KS_PIN_MODE
                  << " KS_WEAK_VAL_MODE=" << Config::KS_WEAK_VAL_MODE
                  << " KS_FLANK_MODE=" << Config::KS_FLANK_MODE
                  << " KS_FLANK=" << Config::KS_FLANK
                  << " ENABLE_PASSER_BLOCKADE_QUALITY=" << Config::ENABLE_PASSER_BLOCKADE_QUALITY
                  << " PASSER_CONTEST_PCT=" << Config::PASSER_CONTEST_PCT
                  << " PASSER_KRACE_MAG=" << Config::PASSER_KRACE_MAG
                  << " PV_BOOST_MAG=" << Config::PV_BOOST_MAG
                  << " PV_BOOST_TRIGGER=" << Config::PV_BOOST_TRIGGER
                  << " PV_BOOST_PHASE_K=" << Config::PV_BOOST_PHASE_K
                  << " MOD_FLOOR=" << Config::MOD_FLOOR
                  << " MOD_CEIL=" << Config::MOD_CEIL
                  << " MOD_MAT_PAWNS=" << Config::MOD_MAT_PAWNS
                  << " MOD_MAT_OPPB=" << Config::MOD_MAT_OPPB
                  << " MOD_LT_BACKING=" << Config::MOD_LT_BACKING
                  << " MOD_PAIR_OPEN=" << Config::MOD_PAIR_OPEN
                  << " MOD_KS_BACKING=" << Config::MOD_KS_BACKING
                  << " MOD_KS_CONTROL=" << Config::MOD_KS_CONTROL
                  << " MOD_KS_REALIZ=" << Config::MOD_KS_REALIZ
                  << " KS_REALIZ_FLOOR=" << Config::KS_REALIZ_FLOOR
                  << " KS_CONSOLIDATE=" << Config::KS_CONSOLIDATE
                  << " ENABLE_KS_V2=" << Config::ENABLE_KS_V2
                  << " KS_SHELTER_FULL=" << Config::KS_SHELTER_FULL
                  << " KS_SHELTER_PARTIAL=" << Config::KS_SHELTER_PARTIAL
                  << " KS_SHELTER_MAG=" << Config::KS_SHELTER_MAG
                  << " MOD_PIECES_LEVEL=" << Config::MOD_PIECES_LEVEL
                  << " MOD_PIECES_MAT_THRESH=" << Config::MOD_PIECES_MAT_THRESH
                  << " MOD_PIECES_FLOOR=" << Config::MOD_PIECES_FLOOR
                  << " MOD_PIECES_CONTROL=" << Config::MOD_PIECES_CONTROL
                  << " ENABLE_NPEDGE_DAMP=" << Config::ENABLE_NPEDGE_DAMP
                  << " NPEDGE_DAMP_LO=" << Config::NPEDGE_DAMP_LO
                  << " NPEDGE_DAMP_HI=" << Config::NPEDGE_DAMP_HI
                  << " NPEDGE_DAMP_MAX=" << Config::NPEDGE_DAMP_MAX
                  << " NPEDGE_DAMP_TQUIET=" << Config::NPEDGE_DAMP_TQUIET
                  << " ENABLE_NPEDGE_DAMP_EG=" << Config::ENABLE_NPEDGE_DAMP_EG
                  << " NPEDGE_EG_PIECE_FLOOR=" << Config::NPEDGE_EG_PIECE_FLOOR
                  << " ENABLE_MOBILITY=" << Config::ENABLE_MOBILITY
                  << " MOBILITY_SCALE=" << Config::MOBILITY_SCALE
                  << " ENABLE_CHEAP_BISHOP_COMPLEX=" << Config::ENABLE_CHEAP_BISHOP_COMPLEX
                  << " CHEAP_BISHOP_BLOCK=" << Config::CHEAP_BISHOP_BLOCK
                  << " CHEAP_BISHOP_MOB=" << Config::CHEAP_BISHOP_MOB
                  << " CHEAP_BISHOP_FWD=" << Config::CHEAP_BISHOP_FWD
                  << " CHEAP_BISHOP_KING=" << Config::CHEAP_BISHOP_KING
                  << " ENABLE_CHEAP_ROOK_MOBILITY=" << Config::ENABLE_CHEAP_ROOK_MOBILITY
                  << " CHEAP_ROOK_MOB=" << Config::CHEAP_ROOK_MOB
                  << " CHEAP_ROOK_FWD=" << Config::CHEAP_ROOK_FWD
                  << " ENABLE_CHEAP_QUEEN_MOBILITY=" << Config::ENABLE_CHEAP_QUEEN_MOBILITY
                  << " CHEAP_QUEEN_MOB_MG=" << Config::CHEAP_QUEEN_MOB_MG
                  << " QUEEN_MOB_SAFE_MG=" << Config::QUEEN_MOB_SAFE_MG
                  << " QUEEN_PST_FILE_SYM_MODE=" << Config::QUEEN_PST_FILE_SYM_MODE
                  << " ENABLE_CAPG_NET_SELECT=" << Config::ENABLE_CAPG_NET_SELECT
                  << " ENABLE_CAPG_PROMO_CREDIT=" << Config::ENABLE_CAPG_PROMO_CREDIT
                  << " ENABLE_CAPG_LAZY_PIN=" << Config::ENABLE_CAPG_LAZY_PIN
                  << " CHEAP_QUEEN_MOB_EG=" << Config::CHEAP_QUEEN_MOB_EG
                  << " ENABLE_CHEAP_KNIGHT_MOBILITY=" << Config::ENABLE_CHEAP_KNIGHT_MOBILITY
                  << " CHEAP_KNIGHT_MOB=" << Config::CHEAP_KNIGHT_MOB
                  << " ENABLE_ATTACK_LAYER_CACHE=" << Config::ENABLE_ATTACK_LAYER_CACHE
                  << " ENABLE_ATTACK_LAYER_CACHE_MIDGAME=" << Config::ENABLE_ATTACK_LAYER_CACHE_MIDGAME
                  << " ENABLE_SEE_FIX=" << Config::ENABLE_SEE_FIX
                  << " ENABLE_SEE_INCREMENTAL=" << Config::ENABLE_SEE_INCREMENTAL
                  << " FUTILITY_EVAL_MODE=" << Config::FUTILITY_EVAL_MODE
                  << " QSTANDPAT_EVAL_MODE=" << Config::QSTANDPAT_EVAL_MODE
                  << " ENABLE_RP_KPK_DRAW=" << Config::ENABLE_RP_KPK_DRAW
                  << " ENABLE_CAPGAIN_PAWN_FIX=" << Config::ENABLE_CAPGAIN_PAWN_FIX
                  << " ENABLE_ROOK_DBLCOUNT_FIX=" << Config::ENABLE_ROOK_DBLCOUNT_FIX
                  << " ENABLE_KNIGHT_MOB_FIX=" << Config::ENABLE_KNIGHT_MOB_FIX
                  << " ENABLE_KNIGHT_MOB_SYM_UP=" << Config::ENABLE_KNIGHT_MOB_SYM_UP
                  << " ENABLE_PAWN_SUPPORT_WRAP_FIX=" << Config::ENABLE_PAWN_SUPPORT_WRAP_FIX
                  << " ENABLE_CAPG_INVARIANT_ORDER=" << Config::ENABLE_CAPG_INVARIANT_ORDER
                  << " ENABLE_CAPG_FILE_INVARIANT_TIEBREAK=" << Config::ENABLE_CAPG_FILE_INVARIANT_TIEBREAK
                  << " ENABLE_ROOK_DBLCOUNT_SYM_UP=" << Config::ENABLE_ROOK_DBLCOUNT_SYM_UP
                  << " ENABLE_ROOK_ENDGAME_CAP=" << Config::ENABLE_ROOK_ENDGAME_CAP
                  << " ROOK_ENDGAME_CAP=" << Config::ROOK_ENDGAME_CAP
                  << " ENABLE_ROOK_RANKWIN_FIX=" << Config::ENABLE_ROOK_RANKWIN_FIX
                  << " ENABLE_QPREC_PHASE_GATE=" << Config::ENABLE_QPREC_PHASE_GATE
                  << " QPREC_FIX=" << Config::QPREC_FIX
                  << " ENABLE_TT_DEPTH_FIX=" << Config::ENABLE_TT_DEPTH_FIX
                  << " NULLMOVE_CURDEPTH_MINI=" << Config::NULLMOVE_CURDEPTH_MINI
                  << " PLY1_NODE_PRUNE=" << Config::PLY1_NODE_PRUNE << " PLY1_V2=" << Config::PLY1_V2
                  << " ROOT_TABLE_REPLY_SCORES=" << Config::ROOT_TABLE_REPLY_SCORES
                  << " NULLMOVE_CURDEPTH_MAXI=" << Config::NULLMOVE_CURDEPTH_MAXI
                  << " ENABLE_QCHECK_DEPTH0=" << Config::ENABLE_QCHECK_DEPTH0
                  << " ENABLE_QCHECK_MASK=" << Config::ENABLE_QCHECK_MASK
                  << " ENABLE_QCHECK_SAFE=" << Config::ENABLE_QCHECK_SAFE
                  << " QCHECK_SAFE_LEVEL=" << Config::QCHECK_SAFE_LEVEL
                  << " ENABLE_QCHECK_FULL=" << Config::ENABLE_QCHECK_FULL
                  << " ENABLE_QCHECK_MASK_COMPARE=" << Config::ENABLE_QCHECK_MASK_COMPARE
                  << " ENABLE_NODE_TT=" << Config::ENABLE_NODE_TT
                  << " ENABLE_ROOT_SORT_SPLIT=" << Config::ENABLE_ROOT_SORT_SPLIT
                  << " ENABLE_ROOT_LMR=" << Config::ENABLE_ROOT_LMR
                  << " ROOT_LMR_MIN_IDX=" << Config::ROOT_LMR_MIN_IDX
                  << " ROOT_LMR_BASE=" << Config::ROOT_LMR_BASE
                  << " ROOT_LMR_DIV=" << Config::ROOT_LMR_DIV
                  << " ROOT_LMR_EXEMPT_BEST=" << Config::ROOT_LMR_EXEMPT_BEST
                  << " ROOT_LMR_VERIFY_MARGIN=" << Config::ROOT_LMR_VERIFY_MARGIN
                  << " ROOT_LMR_VERIFY_RED=" << Config::ROOT_LMR_VERIFY_RED
                  << " ENABLE_ROOT_TABLE=" << Config::ENABLE_ROOT_TABLE
                  << " ROOT_RAZOR_MAX_AGE=" << Config::ROOT_RAZOR_MAX_AGE
                  << " ROOT_SORT_L2_LASTREAL=" << Config::ROOT_SORT_L2_LASTREAL
                  << " ROOT_SORT_L1_LASTREAL=" << Config::ROOT_SORT_L1_LASTREAL
                  << " ROOT_RAZOR_TO_LMR=" << Config::ROOT_RAZOR_TO_LMR
                  << " ROOT_RAZOR_SKIP_MARGIN=" << Config::ROOT_RAZOR_SKIP_MARGIN
                  << " ROOT_RAZOR_LMR_BASE=" << Config::ROOT_RAZOR_LMR_BASE
                  << " ROOT_RAZOR_LMR_DIV=" << Config::ROOT_RAZOR_LMR_DIV
                  << " ROOT_RAZOR_REDUCE=" << Config::ROOT_RAZOR_REDUCE
                  << " ASPIRATION_RECENTER=" << Config::ASPIRATION_RECENTER
                  << " ROOT_RAZOR_MAX_DEPTH_DEFICIT=" << Config::ROOT_RAZOR_MAX_DEPTH_DEFICIT
                  << " ENABLE_ROOT_RAZOR=" << Config::ENABLE_ROOT_RAZOR
                  << " PRESEARCH_OFF_FROM_DEPTH=" << Config::PRESEARCH_OFF_FROM_DEPTH
                  << " ENABLE_PRESEARCH_SUBSET=" << Config::ENABLE_PRESEARCH_SUBSET
                  << " PRESEARCH_TAIL_MODE=" << Config::PRESEARCH_TAIL_MODE
                  << " PRESEARCH_CHUNK=" << Config::PRESEARCH_CHUNK
                  << " PRESEARCH_TAIL_REDUCTION=" << Config::PRESEARCH_TAIL_REDUCTION
                  << " ENABLE_STATIC_ORDER=" << Config::ENABLE_STATIC_ORDER
                  << " STATIC_ORDER_MODE=" << Config::STATIC_ORDER_MODE
                  << " STATIC_ORDER_WEIGHT=" << Config::STATIC_ORDER_WEIGHT
                  << " STATIC_ORDER_HIST_MAX=" << Config::STATIC_ORDER_HIST_MAX
                  << " STATIC_ORDER_PIECES=" << Config::STATIC_ORDER_PIECES
                  << " STATIC_ORDER_KING_EG_ONLY=" << Config::STATIC_ORDER_KING_EG_ONLY
                  << " ENABLE_TT_MOVE=" << Config::ENABLE_TT_MOVE
                  << " TT_MOVE_POLICY=" << Config::TT_MOVE_POLICY
                  << " ENABLE_CONT_HIST=" << Config::ENABLE_CONT_HIST
                  << " CONT_HIST_LMR_THRESH=" << Config::CONT_HIST_LMR_THRESH
                  << " ENABLE_CONT_HIST_2PLY=" << Config::ENABLE_CONT_HIST_2PLY
                  << " ENABLE_CAPTURE_HIST=" << Config::ENABLE_CAPTURE_HIST
                  << " CAPTURE_HIST_VICTIM=" << Config::CAPTURE_HIST_VICTIM
                  << " CONT_HIST_PIECE_KEY=" << Config::CONT_HIST_PIECE_KEY
                  << " CONT_FORM=" << Config::CONT_FORM << " CF_W=" << Config::CF_W2 << "/" << Config::CF_W4 << "/" << Config::CF_W6
                  << " ENABLE_CHECK_ORDER=" << Config::ENABLE_CHECK_ORDER
                  << " THREAT_ORDER_W=" << Config::THREAT_ORDER_W
                  << " ENABLE_HISTORY_SATURATION=" << Config::ENABLE_HISTORY_SATURATION
                  << " ENABLE_HISTORY_MALUS=" << Config::ENABLE_HISTORY_MALUS
                  << " ENABLE_IMPROVING=" << Config::ENABLE_IMPROVING
                  << " IMPROVING_CHEAP=" << Config::IMPROVING_CHEAP
                  << " IMPROVING_REDUCTION=" << Config::IMPROVING_REDUCTION
                  << " IMPROVING_DELTA_MARGIN=" << Config::IMPROVING_DELTA_MARGIN
                  << " IMPROVING_EVAL_WINDOW=" << Config::IMPROVING_EVAL_WINDOW
                  << " MAX_HISTORY=" << Config::MAX_HISTORY
                  << " CONT2_GRAVITY_DIV=" << Config::CONT2_GRAVITY_DIV
                  << " ENABLE_HISTORY_DECAY=" << Config::ENABLE_HISTORY_DECAY
                  << " DECAY_FIX=" << Config::DECAY_FIX << " DECAY_MG=" << Config::DECAY_MG
                  << " MALUS_DIV=" << Config::MALUS_DIV
                  << " VERIFY_MARGIN=" << Config::VERIFY_MARGIN
                  << " FIX_HALFMOVE=" << Config::FIX_HALFMOVE << " FIX_REP_KEY=" << Config::FIX_REP_KEY
                  << " FIX_DRAW_EXIT=" << Config::FIX_DRAW_EXIT << " FIX_QS_CHECK=" << Config::FIX_QS_CHECK
                  << " FIX_LMR_EG=" << Config::FIX_LMR_EG
                  << " FIX_MAX_NULL=" << Config::FIX_MAX_NULL << " FIX_MIN_RD1=" << Config::FIX_MIN_RD1
                  << " FIX_MIN_SCOUT=" << Config::FIX_MIN_SCOUT << " FIX_RESEARCH=" << Config::FIX_RESEARCH
                  << " FIX_MDP=" << Config::FIX_MDP << " FIX_MATE_GATE=" << Config::FIX_MATE_GATE
                  << " FIX_MATE_50=" << Config::FIX_MATE_50 << " FIX_TT_R50=" << Config::FIX_TT_R50
                  << " FIX_KILLER_SPLICE=" << Config::FIX_KILLER_SPLICE << " FIX_TT_MATE=" << Config::FIX_TT_MATE
                  << " FIX_NULL_LOSS_BETA=" << Config::FIX_NULL_LOSS_BETA << " HYG_FIX=" << Config::HYG_FIX
                  << " TT_REPL_FIX=" << Config::TT_REPL_FIX << " PV_FIX=" << Config::PV_FIX
                  << " SV2_FUT_BOUND=" << Config::SV2_FUT_BOUND << " ROOT_M0_CUT=" << Config::ROOT_M0_CUT
                  << " PS_SCOUT_FIX=" << Config::PS_SCOUT_FIX << " PS_TT_PROBE_FIX=" << Config::PS_TT_PROBE_FIX
                  << " PS_TT_FLAG_FIX=" << Config::PS_TT_FLAG_FIX
                  << " TM_ITER_CAP=" << Config::TM_ITER_CAP << " TM_ITER_FLOOR=" << Config::TM_ITER_FLOOR
                  << " HYG2_FIX=" << Config::HYG2_FIX << " ASP_MATE_FULL=" << Config::ASP_MATE_FULL
                  << " UNDERPROMO_QUIET=" << Config::UNDERPROMO_QUIET << " LMR_RED_CAP=" << Config::LMR_RED_CAP
                  << " LMR_FRAC=" << Config::LMR_FRAC << " LMR_FRAC_ROUND=" << Config::LMR_FRAC_ROUND
                  << " LMR_FRAC_DIV=" << Config::LMR_FRAC_DIV
                  << " SV2_RESEARCH_ADJ=" << Config::SV2_RESEARCH_ADJ << " SV2_DEEPER_MARGIN=" << Config::SV2_DEEPER_MARGIN
                  << " SV2_DEEPER_PER_PLY=" << Config::SV2_DEEPER_PER_PLY << " SV2_SHALLOW_MARGIN=" << Config::SV2_SHALLOW_MARGIN
                  << " VERIFY_RESEARCH_REDUCTION=" << Config::VERIFY_RESEARCH_REDUCTION
                  << " ENABLE_OTV=" << Config::ENABLE_OTV
                  << " OTV_MARGIN=" << Config::OTV_MARGIN
                  << " OTV_PLIES=" << Config::OTV_PLIES
                  << " OTV_PATH_CAP=" << Config::OTV_PATH_CAP
                  << " OTV_PV_ONLY=" << Config::OTV_PV_ONLY
                  << " OTV_MIN_REMAINING=" << Config::OTV_MIN_REMAINING
                  << " PRESET=" << active_preset
                  << " MAX_DEPTH=" << Config::MAX_ITERATIVE_DEPTH
                  << " NODE_LIMIT=" << Config::NODE_LIMIT
                  << " REPETITION_THRESHOLD=" << Config::REPETITION_THRESHOLD
                  << " CHECK_EXTENSION=" << Config::CHECK_EXTENSION
                  << " SEE_EXTEND_MARGIN=" << Config::SEE_EXTEND_MARGIN
                  << " CHECK_EXT_FORM=" << Config::CHECK_EXT_FORM
                  << " CHECK_LOSING_LMR=" << Config::CHECK_LOSING_LMR
                  << " LIGHT_GAP_PROBE=" << Config::LIGHT_GAP_PROBE
                  << " SEE_COUNT=" << Config::SEE_COUNT
                  << " ENABLE_SEE_CACHE=" << Config::ENABLE_SEE_CACHE
                  << " ENABLE_QSEE_RESORT=" << Config::ENABLE_QSEE_RESORT
                  << " LMR_EXTRA=" << Config::LMR_EXTRA
                  << " LMR_SHAPE=" << Config::LMR_SHAPE
                  << " LMR_PRODUCT_K=" << Config::LMR_PRODUCT_K
                  << " LMR_PRODUCT_DIV=" << Config::LMR_PRODUCT_DIV
                  << " HISTORY_BONUS_SCALE=" << Config::HISTORY_BONUS_SCALE
                  << " RFP_IMPROVING_PCT=" << Config::RFP_IMPROVING_PCT << " SV2_NODE_EVAL_ALL=" << Config::SV2_NODE_EVAL_ALL
                  << " CORR2=" << Config::CORR2 << " CORR2_QS=" << Config::CORR2_QS
                  << " CORR2_WP=" << Config::CORR2_WP << " CORR2_WN=" << Config::CORR2_WN
                  << " CORR2_LEARN=" << Config::CORR2_LEARN << " CORR2_CUT_PCT=" << Config::CORR2_CUT_PCT
                  << " HIST_H1=" << Config::HIST_H1 << " HIST_BONUS=" << Config::HIST_BONUS_C1 << "/" << Config::HIST_BONUS_C0
                  << "/" << Config::HIST_BONUS_CAP << " HIST_AGE=" << Config::HIST_AGE << " MOVE_FREQ_PCT=" << Config::MOVE_FREQ_PCT
                  << " HONEST_ROOT_TT=" << Config::HONEST_ROOT_TT
                  << " ASPIRATION_DELTA=" << Config::ASPIRATION_DELTA
                  << " ASPIRATION_MIN_DEPTH=" << Config::ASPIRATION_MIN_DEPTH
                  << " ASPIRATION_MAX_WIDENINGS=" << Config::ASPIRATION_MAX_WIDENINGS
                  << " ASPIRATION_WIDEN_PCT=" << Config::ASPIRATION_WIDEN_PCT
                  << " TT_WAYS=" << Config::TT_WAYS
                  << " DEBUG_INVARIANTS=" << Config::DEBUG_INVARIANTS << std::endl;
    }
}

void set_current_state(std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count, uint64_t pawns, uint64_t knights, uint64_t bishops, uint64_t rooks, uint64_t queens, uint64_t kings, uint64_t occupied, uint64_t occupied_white, uint64_t occupied_black, uint64_t promoted, uint64_t castling_rights, int ep_square, int halfmove_clock, int fullmove_number, bool turn)
{

    BoardState initialState(
        pawns,
        knights,
        bishops,
        rooks,
        queens,
        kings,
        occupied_white,
        occupied_black,
        occupied,
        promoted,
        turn,
        castling_rights,
        ep_square,
        halfmove_clock,
        fullmove_number);

    state_history.push_back(initialState);

    uint64_t zobrist = generateZobristHash(initialState.pawns, initialState.knights, initialState.bishops, initialState.rooks, initialState.queens, initialState.kings, initialState.occupied_colour[true], initialState.occupied_colour[false], initialState.turn);
    position_count[repetition_key(zobrist, castling_rights, ep_square)]++;
}

// Software prefetch of the child position's slots in the tables its search may read, issued together so their memory
// latencies overlap (Config::PREFETCH_TABLES bits: 1 TT, 2 q-cache, 4 eval cache, 8 move-gen cache). Each index mirrors
// its probe (accessSearchEvalCache, probeQCache, accessCacheNew via eval_cache_key, the move-gen cache). A hint only,
// so results are unchanged.
static inline void prefetch_child_tables(uint64_t zobrist, uint64_t castling_rights, int ep_square)
{
    const int t = Config::PREFETCH_TABLES;
    const uint64_t key = make_move_cache_key(zobrist, castling_rights, ep_square);
    if (t & 1)
    {
        const size_t idx = (Config::TT_WAYS <= 1) ? (key & g_tt_mask) : (key & (g_tt_size / Config::TT_WAYS - 1)) * Config::TT_WAYS;
        __builtin_prefetch(&searchEvalCache[idx], 0, 3);
    }
    if (t & 2)
        __builtin_prefetch(&quiesceEvalCache[key & g_q_mask], 0, 3);
    if (t & 4)
        __builtin_prefetch(&evalCacheNew[eval_cache_key(zobrist, castling_rights, ep_square) & g_eval_mask], 0, 3);
    if (t & 8)
        __builtin_prefetch(&moveGenCache[key & g_mg_mask], 0, 3);
}

inline void make_move(std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count, Move move, uint64_t zobrist, bool capture_move)
{
    PROF_BLOCK(PROF_MAKEUNMAKE);
    ++g_see_gen; // new position -> invalidate the per-position SEE cache (O(1))

    const BoardState &current = state_history.back();

    uint64_t pawns = current.pawns;
    uint64_t knights = current.knights;
    uint64_t bishops = current.bishops;
    uint64_t rooks = current.rooks;
    uint64_t queens = current.queens;
    uint64_t kings = current.kings;

    uint64_t occupied_white = current.occupied_colour[true];
    uint64_t occupied_black = current.occupied_colour[false];
    uint64_t occupied = current.occupied;

    uint64_t promoted = current.promoted;

    bool turn = current.turn;
    uint64_t castling_rights = current.castling_rights;

    int ep_square = current.ep_square;
    int halfmove_clock = current.halfmove_clock;
    int fullmove_number = current.fullmove_number;
    /* std::cout << "BEFORE: "<< std::endl;
    std::cout << occupied << " | " << occupied_white<< " | " << occupied_black << std::endl; */
    update_state(
        move.to_square,
        move.from_square,
        pawns,
        knights,
        bishops,
        rooks,
        queens,
        kings,
        occupied,
        occupied_white,
        occupied_black,
        promoted,
        castling_rights,
        ep_square,
        move.promotion,
        turn);

    /* std::cout << occupied << " | " << occupied_white<< " | " << occupied_black << std::endl;
    std::cout << "AFTER: "<< std::endl; */
    // PREFETCH_EARLY: the child's key, castling rights and ep square are final here, so its table slots can be requested
    // before the clock / repetition / history work below instead of after it, giving the loads longer to arrive.
    if (Config::PREFETCH_EARLY && Config::PREFETCH_TABLES)
        prefetch_child_tables(zobrist, castling_rights, ep_square);
    // halfmove_clock += 1
    //  Reset the halfmove clock if the move is a pawn move or capture
    // B1 (FIX_HALFMOVE): `pawns` is POST-move here (update_state above moved the pawn off from_square), so the legacy test
    // never sees a pawn move; current.pawns is the pre-move board (state_history is untouched until the emplace below).
    if (capture_move || (BB_SQUARES[move.from_square] & (Config::FIX_HALFMOVE ? current.pawns : pawns)))
    {
        halfmove_clock = 0;
    }
    else
    {
        halfmove_clock += 1;
    }

    if (halfmove_clock == 100)
        ++g_fixcnt_fifty;
    FIXCNT_CLOCK(halfmove_clock);

    if (!turn)
        fullmove_number += 1;

    // ep_square = -1;
    turn = !turn;

    const uint64_t rep_key = repetition_key(zobrist, castling_rights, ep_square);   // child's rights / ep (post-move)
    if (Config::REP_STACK && g_rep_in_search)   // path depth is far below REP_PATH_MAX (search depth and qsearch are capped)
        g_rep_path[g_rep_len++] = RepPathEntry{rep_key, capture_move || (BB_SQUARES[move.from_square] & current.pawns) != 0};
    else
        position_count[rep_key]++;
    // Construct the new state directly in the history vector; a named temporary + push_back would
    // copy the ~100-byte BoardState an extra time (lvalue push_back cannot elide the copy).
    state_history.emplace_back(
        pawns,
        knights,
        bishops,
        rooks,
        queens,
        kings,
        occupied_white,
        occupied_black,
        occupied,
        promoted,
        turn,
        castling_rights,
        ep_square,
        halfmove_clock,
        fullmove_number);

    // Prefetch the child node's TT slot now that its key (zobrist) and cache-key inputs (child
    // castling_rights / ep_square, already updated above) are known, hiding the probe's DRAM latency
    // behind the make/return work before get_score_*() reads it. Pure hint -> byte-identical.
    if (Config::ENABLE_TT_PREFETCH)
        prefetchSearchEvalCache(zobrist, castling_rights, ep_square);
    if (Config::PREFETCH_TABLES && !Config::PREFETCH_EARLY)
        prefetch_child_tables(zobrist, castling_rights, ep_square);
}

inline void unmake_move(std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist_key)
{
    PROF_BLOCK(PROF_MAKEUNMAKE);
    ++g_see_gen; // restored position -> invalidate the per-position SEE cache (O(1))

    if (Config::REP_STACK && g_rep_in_search)
    {
        state_history.pop_back();
        FIXCNT_CLOCK(state_history.back().halfmove_clock);
        --g_rep_len;
        return;
    }

    // Uncount the position being left under the key make_move counted it with (the child's rights / ep)
    const uint64_t rep_key = repetition_key(zobrist_key, state_history.back().castling_rights, state_history.back().ep_square);
    state_history.pop_back();
    FIXCNT_CLOCK(state_history.back().halfmove_clock);

    if (--position_count[rep_key] == 0)
    {
        position_count.erase(rep_key); // Clean up to save space
    }
}

inline void update_cache(int num_plies)
{
    // 2026-10-19: this only PRINTS cache stats (eviction is commented out below), yet printMoveGenCacheStats walks all
    // ~8.4M move-gen entries every move — tens of ms, occasionally ~0.3 s, spent BEFORE search_start_time, i.e. outside the
    // time budget (9 time forfeits in the first fastchess st=1 match). PRINT_CACHE_STATS=0 skips it (the UCI binary does);
    // default 1 keeps the Cython path's behaviour. Timing only — search results unchanged.
    if (!Config::PRINT_CACHE_STATS)
        return;

    printCacheStats();

    /*
    // Code segment to control cache size
    if(num_plies < 30){
        if (cacheSize > 8000000)
            evictOldEntries(cacheSize - 8000000);
    }else if(num_plies < 50){
        if (cacheSize > 16000000)
            evictOldEntries(cacheSize - 16000000);
    }else if(num_plies < 75){
        if (cacheSize > 32000000)
            evictOldEntries(cacheSize - 32000000);
    }else{
        if (cacheSize > 64000000)
            evictOldEntries(cacheSize - 64000000);
    }
    */
    std::cout << std::endl;

    printSearchEvalCacheStats();

    std::cout << std::endl;

    printQCacheStats();

    std::cout << std::endl;

    printMoveGenCacheStats();

    /*
    // Code segment to control cache size
    if(num_plies < 30){
        if (cacheSize > 400000)
            evictOldMoveGenEntries(cacheSize - 400000);
    }else if(num_plies < 50){
        if (cacheSize > 800000)
            evictOldMoveGenEntries(cacheSize - 800000);
    }else if(num_plies < 75){
        if (cacheSize > 12000000)
            evictOldMoveGenEntries(cacheSize - 12000000);
    }else{
        if (cacheSize > 20000000)
            evictOldMoveGenEntries(cacheSize - 20000000);
    }
    */
}

// See search_engine.h. DIAGNOSTIC-ONLY clear of the persistent learning tables + caches, so an in-process
// bench (fresh ChessAI per FEN, but the C++ globals are file-scope) judges each position from a neutral
// state. get_engine_move resets only per-ply scratch (killers/counters/stacks); the history family and TT
// persist and would otherwise carry ordering bias from unrelated prior positions.
void clearSearchTables()
{
	std::fill(&historyHeuristics[0][0][0],     &historyHeuristics[0][0][0]     + 2LL * 64 * 64,     0);
	std::fill(&moveFrequency[0][0][0],         &moveFrequency[0][0][0]         + 2LL * 64 * 64,     0);
	std::fill(&g_mf_present[0][0],             &g_mf_present[0][0]             + 2LL * 64,          0);
	std::fill(&captureHistory[0][0][0],        &captureHistory[0][0][0]        + 2LL * 64 * 64,     0);
	std::fill(&captureHistoryV[0][0][0][0],    &captureHistoryV[0][0][0][0]    + 2LL * 7 * 7 * 64,  0);
	if (Config::CONT_FORM)
		std::fill(&contHistF[0][0][0], &contHistF[0][0][0] + 2LL * CF_CTX * CF_ENT, 0);
	else if (Config::CONT_HIST_PIECE_KEY)
		std::fill(&counterMoveHeuristicsP[0][0][0], &counterMoveHeuristicsP[0][0][0] + 2LL * PCONT_DIM * PCONT_DIM, 0);
	else
		clearCounterMoveHeuristics();
	std::fill(&killerMoves[0][0],  &killerMoves[0][0]  + 64 * 2,  Move{});
	std::fill(&counterMoves[0][0], &counterMoves[0][0] + 64 * 64, Move{});
	if (Config::ENABLE_CONT_HIST_2PLY)
		{ if (Config::CONT_HIST_PIECE_KEY)
			std::fill(&contHist2P[0][0][0], &contHist2P[0][0][0] + 2LL * PCONT_DIM * PCONT_DIM, 0);
		else
			std::fill(&contHist2[0][0][0], &contHist2[0][0][0] + 2LL * 4096 * 4096, 0); }
	if (Config::ENABLE_PIECE_CONTHIST)
		std::fill(&pieceContHist[0][0][0], &pieceContHist[0][0][0] + 2LL * PCONT_DIM * PCONT_DIM, 0);
	if (Config::ENABLE_THREAT_HIST)
		std::fill(&threatHist[0][0][0][0][0], &threatHist[0][0][0][0][0] + 2LL * 2 * 2 * 64 * 64, 0);
	if (Config::ENABLE_CORR_HIST)
		std::fill(&pawnCorrHist[0][0], &pawnCorrHist[0][0] + 2LL * CORR_SIZE, 0);
	if (Config::CORR2)
	{
		std::fill(&g_corr2_pawn[0][0], &g_corr2_pawn[0][0] + 2LL * CORR2_SIZE, (int16_t)0);
		std::fill(&g_corr2_npw[0][0], &g_corr2_npw[0][0] + 2LL * CORR2_SIZE, (int16_t)0);
		std::fill(&g_corr2_npb[0][0], &g_corr2_npb[0][0] + 2LL * CORR2_SIZE, (int16_t)0);
	}
	std::fill(searchEvalCache.begin(),  searchEvalCache.end(),  TTEntry{});
	std::fill(quiesceEvalCache.begin(), quiesceEvalCache.end(), QTTEntry{});
}

// clearSearchTables + the caches it leaves alone (eval cache, move-gen cache). Used by the UCI front end on `ucinewgame`
// and whenever the side it searches for changes: evalCacheNew and the TT hold side_to_play-relative values (2026-10-19
// audit). clearSearchTables itself is unchanged because diagnostics rely on its current behaviour.
void clearAllCaches()
{
	clearSearchTables();
	std::fill(evalCacheNew.begin(), evalCacheNew.end(), EvalEntry{});
	std::fill(moveGenCache.begin(), moveGenCache.end(), MoveEntry{});
	// The oracle memo is unbounded and search positions almost never repeat across games, so a new game empties it.
	Oracle::g_memo.clear();
	// DECAY_FIX 2 (S2-5): a new game starts from the base history decay interval, as a fresh process does.
	if (Config::DECAY_FIX == 2)
		Config::DECAY_INTERVAL = Config::DECAY_INTERVAL_BASE;
}

// Repetition counts as of the root of the current search (FIX_REP_KEY bit 2 only): the game history before the root.
static std::unordered_map<uint64_t, int> g_pre_root_counts;

MoveData get_engine_move(std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count)
{
    trace_load(); // diagnostic line tracer (TRACE_TARGETS); no file = off
#ifdef EVAL_PROFILE
    eval_profile_reset(); // accumulate PROF scopes across this one search, dump at the end
    // ★ THE DENOMINATOR for "what fraction of a node is eval?" (2026-09-20). ⚠️ Deliberately NOT a
    // ProfScope: eval_profile_dump() below runs INSIDE this function, so an RAII guard opened here would
    // still be alive at dump time and SEARCH_ROOT would print 0 -- a plausible-looking zero.
    // ⚠️ And never scope minimizer/maximizer/qSearch instead: they recurse, so a nested RAII scope would
    // count the same cycles once per level.
    const uint64_t _prof_root_start = __rdtsc();
#endif

    update_cache(static_cast<int>(state_history.size()));
    ++g_tt_gen;   // a new search: TT entries stored before this point are an earlier search's (TT_REPL_FIX bit TT_REPL_AGE)
    std::fill(&killerMoves[0][0], &killerMoves[0][0] + 64 * 2, Move{});
    std::fill(&counterMoves[0][0], &counterMoves[0][0] + 64 * 64, Move{});
    std::fill(&g_searchStack[0], &g_searchStack[0] + MAX_PLY, Move{});
    if (Config::CONT_FORM)
        std::fill(&g_searchPiece[0], &g_searchPiece[0] + MAX_PLY, (uint8_t)0);
    if (Config::ENABLE_CUTCAL_LOG)
        std::fill(&g_tf_count[0][0][0], &g_tf_count[0][0][0] + 2 * 64 * 64, 0L);
    if (Config::ENABLE_QCUT)
        std::fill(&g_qcut[0][0][0], &g_qcut[0][0][0] + 2 * 64 * 64, 0);
    std::fill(&g_evalStack[0], &g_evalStack[0] + MAX_PLY, NO_STATIC_EVAL);
    std::fill(&g_captureChain[0], &g_captureChain[0] + MAX_PLY, 0);
    /* std::fill(&pv_table[0][0], &pv_table[0][0] + MAX_PLY * MAX_PLY, Move{});
    std::fill(pv_length, pv_length + MAX_PLY, 0); */

    time_up = false;   // a UCI `stop` is applied by the front end after the FIRST completed iteration (g_iter_callback), never
                       // here: alpha_beta's first pass cannot be interrupted safely (it has no move list yet)
    use_q_precautions = false;
    is_draw = false;
    std::fill(&g_root_move_nodes[0][0], &g_root_move_nodes[0][0] + 64 * 64, 0LL);
    g_root_main_nodes = 0;
    g_tm_scale = 1.0;

    nodes_since_time_check = 0;

    eval_visits = 0;
    eval_cache_hits = 0;

    move_gen_visits = 0;
    move_gen_cache_hits = 0;

    g_qterm_horizon = g_qterm_horizon_active = g_qterm_horizon_tsum = 0;
    g_qterm_standpat = g_qterm_standpat_active = g_qterm_standpat_tsum = 0;
    g_qterm_quiet = g_qterm_searched = g_qterm_searched_active = g_qterm_searched_tsum = 0;
    g_qbug_short = g_qbug_short_gap = g_qbug_fakemate = 0;
    g_null_unproven_mate = g_null_unproven_mate_root = g_tt_exact_mislabel = 0;

    tt_visits = 0;
    tt_probes = 0;
    tt_hits = 0;

    qsearchVisits = 0;
    g_q_phantom = 0;   // per search, like qsearchVisits (the stats line prints both)
    g_q_short = 0;
    g_q_short_flip = 0;
    g_cx_checks = g_cx_drop = g_cx_drop_noatt = 0;
    g_hz_total = g_hz_static = g_hz_static_check = g_hz_static_null = 0;
    g_fut_exit = g_fut_gap = 0;
    g_fut_gap_sum = 0;
    g_ps_store = g_ps_exact_mislabel = 0;
    g_rfp_ret = g_rfp_lazy_ret = g_qstore = g_lazy_qstore = 0;
    g_root_pass = g_root_m0_fh = 0;
    g_id_mate_stop = 0;
    g_qdelta_check = g_q_underpromo = 0;

    if (Config::FIX_REP_KEY & 2)
        g_pre_root_counts = position_count;   // the game's counts at the root, root included
    if (Config::REP_FILTER)
    {
        std::memset(g_rep_filter, 0, sizeof g_rep_filter);
        for (const auto &kv : position_count)
            if (kv.second > 0)
                g_rep_filter[kv.first >> 58] |= 1ULL << ((kv.first >> 52) & 63);
    }
    g_rep_len = 0;
    g_rep_null_floor = -1;
    g_malus_top = 0;
    g_rep_in_search = true;   // until the final make_move: search-path positions go on the stack, not into position_count

    BoardState current = state_history.back();

    int phase = 0;
    phase += 4 * __builtin_popcountll(current.queens);
    phase += 2 * __builtin_popcountll(current.rooks);
    phase += 1 * __builtin_popcountll(current.bishops | current.knights);

    int phase_score = 128 * (MAX_PHASE - phase) / MAX_PHASE; // 0 to

    static const int s_decay_base = Config::DECAY_INTERVAL;   // the interval before any search changed it (count only)
    // DECAY_FIX 1 (S2-5): every search starts from the base interval, so a root with phase >= 13 no longer runs with the
    // value the last endgame-rooted search wrote.
    if (Config::DECAY_FIX == 1)
        Config::DECAY_INTERVAL = Config::DECAY_INTERVAL_BASE;
    if (phase_score > 117)
    {
        Config::DECAY_INTERVAL = 200000;
        use_q_precautions = true;
    }
    else if (phase_score >= 96)
    {
        Config::DECAY_INTERVAL = 150000;
        use_q_precautions = true;
    }
    else if (phase_score >= 64)
    {
        Config::DECAY_INTERVAL = 125000;
    }
    else if (Config::DECAY_FIX == 3)
    {
        Config::DECAY_INTERVAL = Config::DECAY_MG;   // DECAY_FIX 3: a root with phase >= 13 takes the stated middlegame value
    }
    if (!Config::ENABLE_QPREC_PHASE_GATE)
        use_q_precautions = true;
    g_decay_stale = (phase_score < 64 && Config::DECAY_INTERVAL != s_decay_base);
    uint64_t zobrist = generateZobristHash(current.pawns, current.knights, current.bishops, current.rooks, current.queens, current.kings, current.occupied_colour[true], current.occupied_colour[false], current.turn);

    Move move(0, 0, 0);

    int depth_limit = 3;
    int num_iterations = 0;
    int alpha = -9999998;
    int beta = 9999999;

    SearchData preliminary_search_data;
    // The razor audit compares consecutive iterations of the SAME search; carrying state across positions
    // would compare a move list against an unrelated one.
    g_prev_root_list.clear();
    g_prev_razor_idx = -1;
    g_r1_razored.clear();
    TimePoint search_start_time = Clock::now();
    TimePoint t0 = Clock::now();

    decayMoveFrequency();
    if (Config::HIST_H1 & 4)
        ageHistoryPerSearch();
    g_iter_depth = depth_limit;
    g_tm_iter_limit_s = TM_CAP_OFF;   // the first iteration is never capped
    g_tm_cap_cross_s = -1.0;
    int score = alpha_beta(alpha, beta, 0, depth_limit, state_history, position_count, zobrist, search_start_time, preliminary_search_data, move, num_iterations);
    double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();

    // Best move/score from the last FULLY searched iteration. A deeper iteration that the
    // clock cuts short must not replace it: a timed-out iteration falls back to the head of
    // the move list, which is stale (and can be a refuted move) when a prior iteration
    // changed its mind. Refreshed only on a completed iteration below.
    Move completed_move = move;
    int completed_score = score;
    // Inputs of the TM_SCALE factors: consecutive completed iterations with the same best move, and each completed
    // iteration's score (side to move's view, millipawns).
    int tm_stability = 0;
    std::vector<int> tm_iter_scores{completed_score};
    static const bool tm_log = std::getenv("FIX_COUNT_LOG") != nullptr;
    if (g_iter_callback && !time_up.load(std::memory_order_relaxed)) // UCI `info` for the initial search too (a mate found
        g_iter_callback(depth_limit, score, static_cast<long long>(num_iterations), pv_table[0], pv_length[0], // here ends the loop
                        static_cast<int>(state_history.size()));                                              // before it runs)

    // The depth-cap guard is checked first so it short-circuits before the MOVE_TIMES[depth_limit]
    // read: the cap is now literal (search up to depth_limit == MAX_ITERATIVE_DEPTH), and at the
    // boundary depth_limit can equal the cap, where reading MOVE_TIMES[cap] would be out of bounds.
    // The per-ply tables (killers, PV, search and eval stacks) hold MAX_PLY entries and a search at depth d reaches ply d
    // and beyond, so iterative deepening also stops at MAX_PLY - 4 (extensions are capped at MAX_PLY - 2).
    const int id_depth_cap = std::min(Config::MAX_ITERATIVE_DEPTH, MAX_PLY - 4);
    // Whether another iteration may start: under a soft limit, while the total time since the search started is within
    // it; otherwise while the last iteration alone took at most the preset's share for this depth.
    auto may_start_iteration = [&](double last_iteration_s) {
        if (Config::TM_SOFT_LIMIT >= 0)
        {
            const double spent = std::chrono::duration<double>(Clock::now() - search_start_time).count();
            const double predicted_next = Config::TM_START * last_iteration_s / 100.0;
            return spent + predicted_next <= Config::TM_SOFT_LIMIT * g_tm_scale;
        }
        return last_iteration_s <= Config::ACTIVE->MOVE_TIMES[depth_limit];
    };
    while (depth_limit < id_depth_cap && may_start_iteration(elapsed) && score < 9000000 && !time_up)
    {

        if (is_draw && score == 0)
        {
            ++g_fixcnt_drawexit;
            if (!Config::FIX_DRAW_EXIT)
                break;
        }
        is_draw = false;
        int x1 = (move.from_square & 7) + 1;
        int y1 = (move.from_square >> 3) + 1;

        int x2 = (move.to_square & 7) + 1;
        int y2 = (move.to_square >> 3) + 1;

        // Resigns, except with a lone king against no pawns: the opponent must still find the mate (bare-king values such
        // as MOPUP_V2's K+B+N vs K drive pass the threshold in positions many opponents cannot convert)
        const bool bare_king_defence = !current.pawns && !(current.occupied_colour[current.turn] & ~current.kings);
        if (score <= Config::RESIGN_THRESHOLD && !bare_king_defence)
        {
            g_rep_in_search = false;
            MoveData defaultMove(-1, -1, -1, -1, -1, score, 0);
            return defaultMove;
        }

        depth_limit++;
        g_trace_iter = depth_limit;
        g_iter_depth = depth_limit;
        if (depth_limit == id_depth_cap && id_depth_cap < Config::MAX_ITERATIVE_DEPTH)
            ++g_fixcnt_depthcap;   // this search reached the table bound and would have gone deeper before

        std::cout << x1 << " " << y1 << " " << x2 << " " << y2 << std::endl;
        std::cout << std::endl;
        std::cout << "SEARCHING DEPTH: " << depth_limit << std::endl;

        t0 = Clock::now();
        // TM_ITER_CAP (S2-33b): the time this iteration may reach while nothing in it has put the best move in doubt (the
        // doubt sites set it back to TM_CAP_OFF), and the move it starts from, for the count-only form's "changed" count.
        g_tm_iter_limit_s = TM_CAP_OFF;
        g_tm_cap_cross_s = -1.0;
        if (Config::TM_ITER_CAP != 0 && Config::TM_SOFT_LIMIT > 0)
            g_tm_iter_limit_s = std::max(Config::TM_ITER_FLOOR / 100.0 * Config::TM_SOFT_LIMIT,
                                         std::abs(Config::TM_ITER_CAP) / 100.0 * Config::TM_SOFT_LIMIT * g_tm_scale);
        const Move iter_start_move = completed_move;

        if (depth_limit >= 13 && (depth_limit - 3) % 5 == 0)
            decayMoveFrequency();

        // Aspiration windows: from ASPIRATION_MIN_DEPTH up, search a narrow window centred on the
        // previous iteration's score and widen only the failing side (x ASPIRATION_WIDEN_PCT each
        // resize) up to ASPIRATION_MAX_WIDENINGS times before falling back to the full window. This
        // wins cutoffs/depth but is only sound with honest root TT bounds (HONEST_ROOT_TT). A near-
        // mate previous score is skipped (the next score can jump far). DELTA 0 = off: the single
        // full-window call in the else branch is byte-identical to the old behavior.
        int prev_score = score;
        // ASP_KEEP_FAILHIGH: the move of this depth's last completed fail-high pass (a lower bound above the previous score).
        bool asp_fh_valid = false;
        Move asp_fh_move = move;
        int asp_fh_score = 0;
        if (Config::ASPIRATION_DELTA > 0 && depth_limit >= Config::ASPIRATION_MIN_DEPTH && prev_score < 9000000 && prev_score > -9000000)
        {
            ++g_asp_windows;
            int lo = Config::ASPIRATION_DELTA;
            int hi = Config::ASPIRATION_DELTA;
            int alpha_win = prev_score - lo;
            int beta_win = prev_score + hi;
            for (int attempt = 0;; ++attempt)
            {
                const int r1_nodes_before = num_iterations;
                const long r1_pre_before = g_presearch_nodes;
                score = alpha_beta(alpha_win, beta_win, 0, depth_limit, state_history, position_count, zobrist, search_start_time, preliminary_search_data, move, num_iterations);
                g_r1_asp_nodes += num_iterations - r1_nodes_before;

                // A timed-out search is unresolved; the completed_move guard below refuses it.
                if (time_up.load(std::memory_order_relaxed))
                    break;

                // Resolved strictly inside the window: the score is exact, accept it.
                if (alpha_win < score && score < beta_win)
                    break;

                // Reached only when the window failed (not in-window, not timed out).
                ++g_asp_fails;
                if (score <= alpha_win)
                    g_tm_iter_limit_s = TM_CAP_OFF;   // TM_ITER_CAP: a fail-low puts the best move in doubt
                if (Config::ASP_KEEP_FAILHIGH && score >= beta_win && score < 9000000)
                {
                    asp_fh_valid = true;
                    asp_fh_move = move;
                    asp_fh_score = score;
                }
                g_r1_asp_fail_nodes += num_iterations - r1_nodes_before;
                g_r1_asp_fail_presearch += g_presearch_nodes - r1_pre_before;

                // ASP_MATE_FULL (S3-1): no widening around the previous score can hold a mate-range value, so a mate-range
                // fail takes the full window now instead of re-running the pre-search once per resize.
                if (Config::ASP_MATE_FULL && (score >= 9000000 || score <= -9000000))
                    attempt = std::max(attempt, Config::ASPIRATION_MAX_WIDENINGS);

                // Out of resizes: take the full window once, which always resolves.
                if (attempt >= Config::ASPIRATION_MAX_WIDENINGS)
                {
                    ++g_asp_fallbacks;
                    alpha_win = -9999998;
                    beta_win = 9999999;
                    const int r1_fallback_before = num_iterations;
                    score = alpha_beta(alpha_win, beta_win, 0, depth_limit, state_history, position_count, zobrist, search_start_time, preliminary_search_data, move, num_iterations);
                    g_r1_asp_nodes += num_iterations - r1_fallback_before;
                    break;
                }

                // Widen only the side that failed; the other stays tight to keep its cutoffs.
                if (score <= alpha_win)
                {
                    lo = lo * Config::ASPIRATION_WIDEN_PCT / 100;
                    if (Config::ASPIRATION_RECENTER && score > -9000000)
                    {
                        // A fail-low's fail-soft score is an upper bound on the value: open the window below it.
                        if (Config::ASPIRATION_RECENTER == 2)
                            beta_win = alpha_win + (beta_win - alpha_win) / 2;
                        alpha_win = std::max(score - lo, -9999998);
                    }
                    else
                        alpha_win = prev_score - lo;
                }
                else
                {
                    hi = hi * Config::ASPIRATION_WIDEN_PCT / 100;
                    if (Config::ASPIRATION_RECENTER && score < 9000000)
                        beta_win = std::min(score + hi, 9999999); // a fail-high's score is a lower bound: open above it
                    else
                        beta_win = prev_score + hi;
                }
            }
        }
        else
        {
            score = alpha_beta(alpha, beta, 0, depth_limit, state_history, position_count, zobrist, search_start_time, preliminary_search_data, move, num_iterations);
        }

        if (time_up.load(std::memory_order_relaxed))
        {
            g_tm_wasted_s += std::chrono::duration<double>(Clock::now() - t0).count();
            ++g_tm_cut;
            g_tm_cut_differs += (move.from_square != completed_move.from_square || move.to_square != completed_move.to_square ||
                                 move.promotion != completed_move.promotion);
            // The cut pass's best completed move counts as this depth's result when it scored above the pass's alpha: a
            // fail-low pass (nothing above alpha) or a pass cut before move 0 finished keeps the completed iteration's move.
            if (Config::TM_PARTIAL && g_rp_valid && g_rp_score > g_rp_alpha_entry)
            {
                ++g_tm_partial_used;
                const bool differs = g_rp_move.from_square != completed_move.from_square || g_rp_move.to_square != completed_move.to_square ||
                                     g_rp_move.promotion != completed_move.promotion;
                g_tm_partial_differs += differs;
                if (differs)   // squares 0-63 (a1 = 0); for judging the two moves offline
                    std::cerr << "PARTIAL_DIFF depth=" << depth_limit << " completed=" << (int)completed_move.from_square << "-"
                              << (int)completed_move.to_square << "-" << (int)completed_move.promotion << " adopted="
                              << (int)g_rp_move.from_square << "-" << (int)g_rp_move.to_square << "-" << (int)g_rp_move.promotion
                              << std::endl;
                completed_move = g_rp_move;
                completed_score = g_rp_score;
            }
            else if (asp_fh_valid)
            {
                ++g_asp_keep_used;
                g_asp_keep_differs += (asp_fh_move.from_square != completed_move.from_square || asp_fh_move.to_square != completed_move.to_square ||
                                       asp_fh_move.promotion != completed_move.promotion);
                completed_move = asp_fh_move;
                completed_score = asp_fh_score;
            }
        }

        // Only adopt this iteration's result if it ran to completion; a timed-out
        // iteration's move/score are unreliable (see completed_move above).
        if (!time_up.load(std::memory_order_relaxed))
        {
            const bool same_best = move.from_square == completed_move.from_square && move.to_square == completed_move.to_square &&
                                   move.promotion == completed_move.promotion;
            completed_move = move;
            completed_score = score;
            ++g_r1_iters;
            ++g_r1_best_src[g_r1_last_best_src];
            if (!same_best)
                ++g_r1_best_changed;
            tm_stability = same_best ? std::min(10, tm_stability + 1) : 0;
            tm_iter_scores.push_back(score);
            if ((Config::TM_SCALE || tm_log) && depth_limit >= 5)
            {
                const size_t k = tm_iter_scores.size() - 1;
                const bool scores_real = k >= 3 && std::abs(tm_iter_scores[k - 3]) < 9000000 && std::abs(score) < 9000000;
                const int drop3 = scores_real ? tm_iter_scores[k - 3] - score : 0;
                const long long best_nodes = g_root_move_nodes[move.from_square][move.to_square];
                const double share = g_root_main_nodes > 0 ? (double)best_nodes / g_root_main_nodes : 1.0;
                const double f_nodes = std::max(0.563, 0.4499 + 2.2669 * (1.0 - share));
                const double f_stab = 1.311 - 0.0533 * tm_stability;
                const double f_drop = std::min(1.6561, std::max(0.5028, 0.1127 + 0.00262 * std::max(0, drop3)));
                if (Config::TM_SCALE)
                {
                    double s = 1.0;
                    if (Config::TM_SCALE & 1) s *= f_nodes;
                    if (Config::TM_SCALE & 2) s *= f_stab;
                    if (Config::TM_SCALE & 4) s *= f_drop;
                    g_tm_scale = s * Config::TM_NORM / 100.0;
                }
                if (tm_log)
                    std::cerr << "TMITER d=" << depth_limit
                              << " t=" << std::chrono::duration<double>(Clock::now() - search_start_time).count()
                              << " share=" << share << " share_all=" << (num_iterations > 0 ? (double)best_nodes / num_iterations : 1.0)
                              << " stab=" << tm_stability << " drop3=" << drop3 << " fn=" << f_nodes << " fs=" << f_stab
                              << " fd=" << f_drop << std::endl;
            }
            if (g_iter_callback) // UCI `info` line per completed iteration (null in the Cython path)
                g_iter_callback(depth_limit, score, static_cast<long long>(num_iterations), pv_table[0], pv_length[0],
                                static_cast<int>(state_history.size()));
        }
        // TM_ITER_CAP count-only form: the cap would have cut this iteration and played iter_start_move.
        if (g_tm_cap_cross_s >= 0)
        {
            ++g_tm_cap_would;
            g_tm_cap_saved_s += std::chrono::duration<double>(Clock::now() - search_start_time).count() - g_tm_cap_cross_s;
            g_tm_cap_would_changed += !(completed_move == iter_start_move);
        }

#ifdef FIXCNT_BUILD
        {   // S2-7 count: how much of the PV that feeds moveFrequency below came from a stale row
            const int sf = g_pv_stale_from[0];
            const bool stale = sf >= 0 && sf < pv_length[0];
            ++g_cnt_pv_iters;
            g_cnt_pv_moves += pv_length[0];
            g_cnt_pv_iters_stale += stale;
            g_cnt_pv_clean_moves += stale ? sf : pv_length[0];
        }
#endif
        bool side = current.turn;
        for (int i = 0; i < pv_length[0]; i++)
        {

            Move move = pv_table[0][i];

            int bonus = (((depth_limit - 1) * (depth_limit - 1)) * (pv_length[0] - i) * (pv_length[0] - i));
            moveFrequency[side][move.from_square][move.to_square] += bonus;
            g_mf_present[side][move.from_square] |= 1ULL << move.to_square;   // see mf_get

            if (depth_limit >= 9)
            {
                std::cout
                    << "(" << ((move.from_square & 7) + 1) << ","
                    << ((move.from_square >> 3) + 1) << ") -> ("
                    << ((move.to_square & 7) + 1) << ","
                    << ((move.to_square >> 3) + 1) << ") | ";
            }
            side = !side;
        }
        if (depth_limit >= 9)
        {
            std::cout << std::endl;
        }

        elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
        std::cout << "ELAPSED: " << elapsed << std::endl;

        // Per-iteration cumulative node count. The headline "ebf" figure is
        // pow(cumulative_nodes, 1/depth_limit) over a counter that also absorbs the pre-search, aspiration
        // re-searches, qsearch and TT-hit bookkeeping, with depth_limit taken at loop exit -- so it is not
        // nodes(d)/nodes(d-1) and is not comparable to the figures other engines publish. Differencing this
        // line across iterations recovers the real per-iteration growth.
        if (Config::ENABLE_ITER_LOG)
            std::cerr << "[iter] d=" << depth_limit << " cum_nodes=" << num_iterations << std::endl;
    }

    // Commit the last fully-searched iteration's choice, never a move from an iteration
    // the clock cut short mid-reorder.
    move = completed_move;
    score = completed_score;
    ++g_r1_searches;
    for (const Move &m : g_r1_razored)
        if (m == completed_move)
        {
            ++g_r1_razor_final;
            break;
        }
    g_tm_total_s += std::chrono::duration<double>(Clock::now() - search_start_time).count();
    ++g_tm_moves;

    // Cumulative aspiration diagnostics; the last line of a single-process suite run = suite totals.
    // Oracle accounting. The fallback rate is part of every oracle result, not a footnote: a run where 7%
    // of evals silently came from OUR eval is a MIXED-eval measurement, and it is mixed exactly at
    // in-check (tactical) nodes.
    if (Config::ENABLE_ORACLE_EVAL)
        std::cerr << "[oracle] calls=" << Oracle::g_calls
                  << " memo_hits=" << Oracle::g_hits
                  << " unique=" << Oracle::g_memo.size()
                  << " fallbacks=" << Oracle::g_fallbacks
                  << " parse_fails=" << Oracle::g_fails
                  << " fallback_pct="
                  << (Oracle::g_calls + Oracle::g_hits > 0
                          ? (100.0 * Oracle::g_fallbacks / (double)(Oracle::g_calls + Oracle::g_hits))
                          : 0.0)
                  << std::endl;

    if (Config::ASPIRATION_DELTA > 0)
        std::cerr << "[aspiration] windows=" << g_asp_windows
                  << " fails=" << g_asp_fails
                  << " fallbacks=" << g_asp_fallbacks << std::endl;

    // Move-ordering quality (cumulative first-move-cutoff rate) + this-move effective branching factor.
    if (g_fh_total > 0)
        std::cerr << "[search] first_move_cutoff=" << (100.0 * g_fh_first / g_fh_total) << "% ("
                  << g_fh_first << "/" << g_fh_total << ")  ebf="
                  << ((depth_limit > 0 && num_iterations > 0) ? std::pow((double)num_iterations, 1.0 / depth_limit) : 0.0)
                  << " (nodes=" << num_iterations << " qnodes=" << qsearchVisits << " d=" << depth_limit << ")"
                  << " see=" << see_calls
                  << " seehit=" << ((g_see_hits + g_see_miss) > 0 ? (100.0 * g_see_hits / (g_see_hits + g_see_miss)) : 0.0) << "%"
                  << " qfmc=" << (g_q_fh_total > 0 ? (100.0 * g_q_fh_first / g_q_fh_total) : 0.0)
                  << "% (" << g_q_fh_first << "/" << g_q_fh_total << ")"
                  << " qcut=" << (g_q_fh_total > 0 ? ((double)g_q_cut_idx_sum / g_q_fh_total) : 0.0) << std::endl;
    if (g_fh_total > 0)
#ifdef EVAL_PROFILE
        std::cerr << "[movegen_use] gen_calls=" << g_mg_gen_calls
                  << " gen_moves=" << g_mg_gen_moves
                  << " loop_nodes=" << g_mg_seen_nodes
                  << " seen_moves=" << g_mg_seen_moves << std::endl;
#endif
        std::cerr << "[cutoff_histogram] m0=" << g_cutoff_histogram[0] << " m1=" << g_cutoff_histogram[1]
                  << " m2=" << g_cutoff_histogram[2] << " m3-7=" << g_cutoff_histogram[3]
                  << " m8+=" << g_cutoff_histogram[4] << std::endl;
    if (Config::ENABLE_CUTOFF_CLASS)
    {
        static const char *cc[] = {"cap", "promo", "killer", "counter", "quiet"};
        std::cerr << "[cutoff_class] (m0/m1/m2/m3-7/m8+ per class)";
        for (int c = 0; c < CUTCLASS_N; ++c)
            std::cerr << "  " << cc[c] << "=" << g_cutoff_class_hist[c][0] << "/" << g_cutoff_class_hist[c][1]
                      << "/" << g_cutoff_class_hist[c][2] << "/" << g_cutoff_class_hist[c][3] << "/"
                      << g_cutoff_class_hist[c][4];
        std::cerr << std::endl;
    }
    g_id_mate_stop = (score >= 9000000);   // S2-24: the search ended on a mate-range score (iterative deepening stops on one)
    std::cerr << "[passer_exempt] fires=" << g_passer_exempt_fires
              << "  [qdelta_permove] seen=" << g_qdelta_permove_seen << " fires=" << g_qdelta_permove_fires
              << " q_phantom=" << g_q_phantom << " q_short=" << g_q_short << " q_short_flip=" << g_q_short_flip
              << " qnodes=" << qsearchVisits << std::endl;
    std::cerr << "[sweep2] cx_checks=" << g_cx_checks << " cx_drop=" << g_cx_drop << " cx_drop_noatt=" << g_cx_drop_noatt
              << " hz_total=" << g_hz_total << " hz_static=" << g_hz_static << " hz_static_check=" << g_hz_static_check
              << " hz_static_null=" << g_hz_static_null << " fut_exit=" << g_fut_exit << " fut_gap=" << g_fut_gap
              << " fut_gap_sum=" << g_fut_gap_sum << " ps_store=" << g_ps_store << " ps_exact_mislabel=" << g_ps_exact_mislabel
              << " rfp_ret=" << g_rfp_ret << " rfp_lazy_ret=" << g_rfp_lazy_ret << " qstore=" << g_qstore
              << " lazy_qstore=" << g_lazy_qstore << " root_pass=" << g_root_pass << " root_m0_fh=" << g_root_m0_fh
              << " decay_stale=" << g_decay_stale << " id_mate_stop=" << g_id_mate_stop
              << " qprec=" << (use_q_precautions.load(std::memory_order_relaxed) ? 1 : 0)
              << " decay_interval=" << Config::DECAY_INTERVAL << " qdelta_check=" << g_qdelta_check
              << " q_underpromo=" << g_q_underpromo << std::endl;
    if (Config::NULL_NPM_GUARD || Config::PE_PRUNE_GATE || Config::PE_PASSER_EXT)
        std::cerr << "[pe_rules] null_refused=" << g_pe_null_refused << " null_allowed=" << g_pe_null_allowed
                  << " prune_gated=" << g_pe_prune_gated << " passer_ext=" << g_pe_passer_ext << std::endl;
    // Futility cost/benefit: evals = full CHILD static evals paid at the gate (unconditional, before the
    // ENABLE_FUTILITY test); fires = times the prune actually returned. A low rate means we are paying a
    // per-move eval for nearly nothing, which is what a parent-eval (SF-style) futility would recover.
    std::cerr << "[futility] evals=" << g_futility_evals << " fires=" << g_futility_fires
              << " fire_rate=" << (g_futility_evals ? (100.0 * g_futility_fires / g_futility_evals) : 0.0)
              << "%" << std::endl;
    if (Config::ENABLE_QUIET_PROBE) {
        long term_tot = g_qterm_horizon + g_qterm_standpat + g_qterm_quiet + g_qterm_searched;
        std::cerr << "[qquiet] terminals=" << term_tot
                  << " horizon=" << g_qterm_horizon << " (active=" << g_qterm_horizon_active
                  << " meanT=" << (g_qterm_horizon ? (double)g_qterm_horizon_tsum / g_qterm_horizon : 0.0) << ")"
                  << " standpat=" << g_qterm_standpat << " (active=" << g_qterm_standpat_active
                  << " meanT=" << (g_qterm_standpat ? (double)g_qterm_standpat_tsum / g_qterm_standpat : 0.0) << ")"
                  << " quiet=" << g_qterm_quiet
                  << " searched=" << g_qterm_searched << " (active=" << g_qterm_searched_active
                  << " meanT=" << (g_qterm_searched ? (double)g_qterm_searched_tsum / g_qterm_searched : 0.0) << ")"
                  << "  horizon%=" << (term_tot ? 100.0 * g_qterm_horizon / term_tot : 0.0)
                  << " horizon_active%=" << (g_qterm_horizon ? 100.0 * g_qterm_horizon_active / g_qterm_horizon : 0.0)
                  << std::endl;
        std::cerr << "[qbug] searched_returns=" << g_qterm_searched
                  << " short_of_standpat=" << g_qbug_short << " (meanGap=" << (g_qbug_short ? (double)g_qbug_short_gap / g_qbug_short : 0.0) << ")"
                  << " fake_mate=" << g_qbug_fakemate << std::endl;
        std::cerr << "[searchbug] null_unproven_mate=" << g_null_unproven_mate
                  << " (root_adjacent=" << g_null_unproven_mate_root << ")"
                  << " tt_exact_mislabel=" << g_tt_exact_mislabel << std::endl;
    }
    std::cerr << "[qcheck] quiet_checks_added=" << g_q_quiet_checks_added
              << " unsafe_rejected=" << g_q_quiet_checks_unsafe
              << " discovered=" << g_q_discovered_checks
              << " missed=" << g_q_checks_missed
              << " d0_quiets_skipped=" << g_qcheck_d0_skipped << std::endl;
    if (Config::QGEN_VERIFY)
        std::cerr << "[qgen_verify] lists=" << g_qgen_verify_lists << " mismatches=" << g_qgen_verify_mismatch << std::endl;
    if (g_mate_quick_verify)
        std::cerr << "[mate_verify] quick_yes=" << g_mate_quick_checked << " wrong=" << g_mate_quick_wrong << std::endl;
    std::cerr << "[node_split] total=" << num_iterations
              << " qnodes=" << qsearchVisits
              << " presearch=" << g_presearch_nodes << std::endl;
    std::cerr << "[draw_empty_ply1] minimizer=" << g_draw_empty_ply1_min
              << " pre_minimizer=" << g_draw_empty_ply1_pre
              << " root_scores_short=" << g_root_scores_short << std::endl;
    std::cerr << "[tail_mode] mode=" << Config::PRESEARCH_TAIL_MODE
              << " chunk=" << Config::PRESEARCH_CHUNK
              << " full=" << g_tail_full
              << " reduced=" << g_tail_reduced
              << " heuristic=" << g_tail_heuristic
              << " razor_fires=" << g_razor_fires
              << " prefix_skipped=" << g_prefix_skipped << std::endl;
    std::cerr << "[razor_audit] iters_after_razor=" << g_razor_audit_iters
              << " winner_was_razored=" << g_razor_cut_winner
              << " pct=" << (g_razor_audit_iters > 0 ? (100.0 * g_razor_cut_winner / g_razor_audit_iters) : 0.0) << "%"
              << " avg_depth_past_razor=" << (g_razor_cut_winner > 0 ? (1.0 * g_razor_cut_depth_sum / g_razor_cut_winner) : 0.0)
              << std::endl;
    std::cerr << "[root_r1] iters=" << g_r1_iters << " best_changed=" << g_r1_best_changed
              << " best_src_idx0/main/pre/synth=" << g_r1_best_src[0] << "/" << g_r1_best_src[1] << "/" << g_r1_best_src[2] << "/" << g_r1_best_src[3]
              << " searched_main/pre/synth=" << g_r1_searched_src[1] << "/" << g_r1_searched_src[2] << "/" << g_r1_searched_src[3]
              << " raised_main/pre/synth=" << g_r1_raised_src[1] << "/" << g_r1_raised_src[2] << "/" << g_r1_raised_src[3]
              << " searches=" << g_r1_searches << " played_was_razored=" << g_r1_razor_final
              << " asp_nodes=" << g_r1_asp_nodes << " asp_fail_nodes=" << g_r1_asp_fail_nodes
              << " asp_fail_presearch=" << g_r1_asp_fail_presearch
              << " late_nodes=" << g_r1_late_nodes << " late_faillow_nodes=" << g_r1_late_faillow_nodes
              << " ply1_rfp_cuts=" << g_ply1_rfp_cuts << " ply1_null=" << g_ply1_null_cuts << "/" << g_ply1_null_tries << std::endl;
    std::cerr << "[root_table] slots=" << g_root_table_slots
              << " has_real=" << g_root_table_has_real
              << " evidence_pct=" << (g_root_table_slots > 0 ? (100.0 * g_root_table_has_real / g_root_table_slots) : 0.0)
              << " proven_this_iter=" << g_root_table_verified
              << " razor_stale_skips=" << g_root_razor_stale_skips
              << " hybrid_reduced=" << g_razor_hybrid_reduced
              << " hybrid_skipped=" << g_razor_hybrid_skipped
              << " stale_reduced=" << g_razor_stale_reduced << std::endl;
    std::cerr << "[root_lmr] reduced=" << g_root_lmr_reduced
              << " exempt_best=" << g_root_lmr_exempt
              << " researches=" << g_root_lmr_researches
              << " research_pct=" << (g_root_lmr_reduced > 0 ? (100.0 * g_root_lmr_researches / g_root_lmr_reduced) : 0.0)
              << "% verifies=" << g_root_lmr_verifies << " verify_rescued=" << g_root_lmr_verify_rescued << std::endl;
    if (Config::ENABLE_NODE_TT)
        std::cerr << "[node_tt] stores=" << g_node_tt_stores << std::endl;
    if (Config::PROTECT_TT_DEPTH)
        std::cerr << "[tt_depth_guard] fires=" << g_tt_depth_guard_fires << std::endl;
    if (Config::ENABLE_ROOT_ALPHA_DECAY)
        std::cerr << "[root_decay] fires=" << g_root_alpha_decays << std::endl;
    if (Config::ENABLE_LMR_COUNTERS)
    {
        std::cerr << "[lmr_bets] applied=" << g_lmr_applied
                  << " researches=" << g_lmr_researches
                  << " lost_pct=" << (g_lmr_applied > 0 ? (100.0 * g_lmr_researches / g_lmr_applied) : 0.0)
                  << std::endl;
        sv2::print_counters();
    }
    if (Config::ENABLE_STATIC_ORDER)
        std::cerr << "[static_order] eligible=" << g_static_order_eligible
                  << " fires=" << g_static_order_fires
                  << " fire_pct=" << (g_static_order_eligible > 0 ? (100.0 * g_static_order_fires / g_static_order_eligible) : 0.0)
                  << "%" << std::endl;
    if (Config::ENABLE_TT_MOVE)
        std::cerr << "[tt_move] policy=" << Config::TT_MOVE_POLICY
                  << " promotions=" << g_tt_move_promotions << std::endl;
    if (Config::ENABLE_OTV)
        std::cerr << "[otv] fires=" << g_otv_fires
                  << " per_cutoff=" << (g_fh_total > 0 ? (100.0 * g_otv_fires / g_fh_total) : 0.0) << "%" << std::endl;
    if (Config::ENABLE_SINGULAR)
        std::cerr << "[singular] eligible=" << g_sing_eligible << " gatepass=" << g_sing_gatepass
                  << " fire=" << g_sing_fire
                  << " fire_per_eligible=" << (g_sing_eligible > 0 ? (100.0 * g_sing_fire / g_sing_eligible) : 0.0) << "%" << std::endl;

    // A node or time limit that lands inside the first (depth-3) pass leaves no searched move: alpha_beta returns before
    // any root move list exists and `move` keeps its empty initial value, which make_move below rejects (SIGABRT). Seen
    // at 30k nodes in multi-queen pawn races where the first pass costs ~50k. Play the first ordered legal move instead.
    if (move.from_square == move.to_square)
    {
        std::vector<Move> &fallback = buildMoveListFromReordered(state_history, zobrist, 0, Move{});
        if (!fallback.empty())
            move = fallback[0];
    }

    int x1 = (move.from_square & 7) + 1;
    int y1 = (move.from_square >> 3) + 1;

    int x2 = (move.to_square & 7) + 1;
    int y2 = (move.to_square >> 3) + 1;

    std::cout << x1 << " " << y1 << " " << x2 << " " << y2 << std::endl;
    std::cout << std::endl;

    MoveData chosenMove(x1, y1, x2, y2, move.promotion, score, num_iterations);

    BoardState current_state = state_history.back();

    bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

    // Acquire the zobrist hash for the new position if the given move was made
    bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

    // Assuming `updateZobristHashForMove` is defined elsewhere and works similarly
    updateZobristHashForMove(
        zobrist,
        move.from_square,
        move.to_square,
        capture_move,
        current_state.pawns,
        current_state.knights,
        current_state.bishops,
        current_state.rooks,
        current_state.queens,
        current_state.kings,
        current_state.occupied_colour[true],
        current_state.occupied_colour[false],
        move.promotion);

    g_rep_in_search = false;   // the move actually played is game history: it goes into position_count
    make_move(state_history, position_count, move, zobrist, capture_move);

    std::cout << "EVAL CACHE VISITS: " << eval_visits << std::endl;
    std::cout << "EVAL CACHE HITS: " << eval_cache_hits << std::endl;

    std::cout << "MOVE GEN CACHE VISITS: " << move_gen_visits << std::endl;
    std::cout << "MOVE GEN CACHE HITS: " << move_gen_cache_hits << std::endl;

    std::cout << "TT VISITS: " << tt_visits << std::endl;
    std::cout << "TT PROBES: " << tt_probes << std::endl;
    std::cout << "TT HITS: " << tt_hits << std::endl;

    std::cout << "Q SEARCH VISITS: " << qsearchVisits << std::endl;

    if (Config::LIGHT_GAP_PROBE)
        std::cout << "LIGHT_GAP n=" << g_lge_n
                  << " h=" << g_lge_hist[0] << "," << g_lge_hist[1] << "," << g_lge_hist[2] << ","
                  << g_lge_hist[3] << "," << g_lge_hist[4] << "," << g_lge_hist[5] << "," << g_lge_hist[6]
                  << " cap=" << g_lge_abs_capture << " pas=" << g_lge_abs_passed
                  << " lat=" << g_lge_abs_latent << " adv=" << g_lge_abs_adv << std::endl;

    if (Config::LMR_PROFILE)
        lmr_profile_dump();

    if (Config::ENABLE_STATSCORE_PROFILE)
        statscore_profile_dump();

    if (Config::ENABLE_PRUNE_SHADOW)
        shadow_profile_dump();

    if (Config::ENABLE_CUTCAL_LOG)
        cutcal_profile_dump();

    // Corrhist eval-call accounting: how many update-site evals were served by reusing the node-entry eval
    // vs computed fresh. "computed" is the mechanism's true extra-eval cost (nodes where the search would
    // not otherwise have evaluated at all); reused ones are free. Exact counts, not an NPS estimate.
    if (Config::ENABLE_CORR_HIST || Config::ENABLE_CORRHIST_LOG)
        std::cout << "CORRHIST EVALS: reused=" << g_corrhist_eval_reused
                  << " computed=" << g_corrhist_eval_computed
                  << " total=" << (g_corrhist_eval_reused + g_corrhist_eval_computed) << std::endl;

    // Fire counts of the correctness-fix sites, cumulative per process (diagnostic; stderr keeps UCI stdout clean)
    static const bool fix_count_log = std::getenv("FIX_COUNT_LOG") != nullptr;
    if (fix_count_log)
        std::cerr << "FIXCNT fifty=" << g_fixcnt_fifty << " rep=" << g_fixcnt_rep << " drawexit=" << g_fixcnt_drawexit
                  << " qsmate=" << g_fixcnt_qsmate << " depthcap=" << g_fixcnt_depthcap << std::endl
                  << "TMCNT moves=" << g_tm_moves << " total_s=" << g_tm_total_s << " wasted_s=" << g_tm_wasted_s
                  << " cut=" << g_tm_cut << " cut_differs=" << g_tm_cut_differs
                  << " partial_used=" << g_tm_partial_used << " partial_differs=" << g_tm_partial_differs
                  << " asp_keep_used=" << g_asp_keep_used << " asp_keep_differs=" << g_asp_keep_differs
                  << " root_clock_m0=" << g_root_clock_m0 << " root_clock_later=" << g_root_clock_later
                  << " cap_fired=" << g_tm_cap_fired << " cap_would=" << g_tm_cap_would
                  << " cap_would_changed=" << g_tm_cap_would_changed << " cap_saved_s=" << g_tm_cap_saved_s << std::endl;
#ifdef FIXCNT_BUILD
    if (fix_count_log)
        std::cerr << "ITEMCNT nodes=" << g_cnt_nodes << " mdp=" << g_cnt_mdp << " prunes=" << g_cnt_prunes
                  << " prunes_mated=" << g_cnt_prunes_mated << " splice_hits=" << g_cnt_splice_hits
                  << " splice_swaps=" << g_cnt_splice_swaps << " splice_cap=" << g_cnt_splice_cap
                  << " tt_cuts=" << g_cnt_tt_cuts << " tt_pv=" << g_cnt_tt_pv << " tt_r50=" << g_cnt_tt_r50
                  << " fifty_mated=" << g_cnt_fifty_mated << std::endl
                  << "TTSCNT stores=" << g_cnt_tts_store << " same=" << g_cnt_tts_same << " kept=" << g_cnt_tts_kept
                  << " kept_exact=" << g_cnt_tts_kept_exact << " kept_near=" << g_cnt_tts_kept_near
                  << " kept_old=" << g_cnt_tts_kept_old << " kept_flip=" << g_cnt_tts_kept_flip << std::endl
                  << "PVCNT copies=" << g_cnt_pv_copies << " stale=" << g_cnt_pv_stale << " stale_moves=" << g_cnt_pv_stale_moves
                  << " iters=" << g_cnt_pv_iters << " iters_stale=" << g_cnt_pv_iters_stale << " pv_moves=" << g_cnt_pv_moves
                  << " pv_clean_moves=" << g_cnt_pv_clean_moves << " min_faillow_writes=" << g_cnt_pv_min_faillow
                  << " min_cut_nowrite=" << g_cnt_pv_min_cut_nowrite << std::endl;
#endif
    if (fix_count_log && Config::CORR2)
        std::cerr << "CORR2CNT reads=" << g_corr2_reads << " reads_set=" << g_corr2_reads_set << " updates=" << g_corr2_updates
                  << " rejected=" << g_corr2_rejected << " rfp_seen=" << g_corr2_rfp_seen << " rfp_flips=" << g_corr2_rfp_flips
                  << " sp_seen=" << g_corr2_sp_seen << " sp_flips=" << g_corr2_sp_flips
                  << " evals_reused=" << g_corrhist_eval_reused << " evals_computed=" << g_corrhist_eval_computed
                  << " abs_sum=" << g_corr2_abs_sum << " size_hist=" << g_corr2_size_hist[0] << "/" << g_corr2_size_hist[1] << "/"
                  << g_corr2_size_hist[2] << "/" << g_corr2_size_hist[3] << "/" << g_corr2_size_hist[4] << "/" << g_corr2_size_hist[5]
                  << std::endl;

#ifdef EVAL_PROFILE
    g_prof_cycles[PROF_SEARCH_ROOT] += __rdtsc() - _prof_root_start;
    g_prof_calls[PROF_SEARCH_ROOT]  += 1;
    eval_profile_dump("search"); // whole-search cycle breakdown (eval terms + MOVEGEN/MAKEUNMAKE/TT_PROBE)
#endif
    return chosenMove;
}

int alpha_beta(int alpha, int beta, int cur_depth, int depth_limit, std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, const TimePoint &t0, SearchData &previous_search_data, Move &best_move, int &num_iterations)
{

    int best_score = -99999999;
    int score;

    BoardState current_state = state_history.back();

    uint64_t cur_hash = zobrist;

    std::fill(&pv_table[0][0], &pv_table[0][0] + MAX_PLY * MAX_PLY, Move{});
    std::fill(pv_length, pv_length + MAX_PLY, 0);

    // Cost of the root pre-search, measured rather than estimated: the node counter is shared, so the
    // difference across the call is exactly what reorder_legal_moves spent. Charged on every aspiration
    // widening too, since alpha_beta is re-entered for each.
    int presearch_nodes_before = num_iterations;
    SearchData current_search_data = reorder_legal_moves(alpha, beta, depth_limit, t0, zobrist, previous_search_data, state_history, position_count, num_iterations);
    g_presearch_nodes += (long)(num_iterations - presearch_nodes_before);

    if (current_search_data.scores.size() < current_search_data.moves_list.size())
        ++g_root_scores_short;

    int root_razor_idx = -1;
    RootRazorAudit root_razor_audit{best_move, current_search_data.moves_list, root_razor_idx};
    // Alpha as this call entered, before move 0 raises it. Root LMR delays reductions by one move while
    // nothing has beaten it, which is SF's (rootNode && bestValue < alpha) term.
    const int root_alpha_entry = alpha;
    // The previous iteration's chosen root move. best_move is an in/out parameter carried across every
    // iterative-deepening pass and every aspiration retry, so on entry it still holds the last winner --
    // but the loop below overwrites it, hence the snapshot here. Approximates SF's
    // `best_move_count(move) == 0` term, which exempts a recently-best root move from reduction.
    const Move root_prev_best = best_move;
    g_rp_valid = false;
    g_rp_alpha_entry = alpha;

    std::fill(&pv_table[0][0], &pv_table[0][0] + MAX_PLY * MAX_PLY, Move{});
    std::fill(pv_length, pv_length + MAX_PLY, 0);
    PVCNT_CLEAR();

    if (time_up.load(std::memory_order_relaxed))
    {
        std::cout << "TIME LIMIT EXCEEDED" << std::endl;
        if (current_search_data.moves_list.empty()) // first pass interrupted before any move list exists (2026-10-19:
            return 0;                               // a UCI stop / tiny clock crashed here on moves_list[0]); best_move untouched
        best_move = current_search_data.moves_list[0];
        best_score = current_search_data.scores[0].top_score;
        return best_score;
    }
    int razor_threshold;
    if (previous_search_data.moves_list.empty())
    {
        razor_threshold = std::max(static_cast<int>(Config::RAZOR_BASE_FIRST * std::pow(Config::RAZOR_DECAY_PCT / 100.0, depth_limit - 4)), Config::RAZOR_FLOOR_FIRST);
    }
    else
    {
        razor_threshold = std::max(static_cast<int>(Config::RAZOR_BASE * std::pow(Config::RAZOR_DECAY_PCT / 100.0, depth_limit - 4)), Config::RAZOR_FLOOR);
    }
    // std::cout << "BBB" << std::endl;

    previous_search_data.moves_list.clear();
    previous_search_data.scores.clear();

    // Define the number of moves, the best move index and the current index
    int num_legal_moves = static_cast<int>(current_search_data.moves_list.size());
    int best_move_index = -1;

    /* // Define the depth that should be used
    int depth_usage = 0;

    // Define variables to hold information on repeating moves
    bool repetition_flag = false;
    Move repetition_move;
    int repetition_score = 0;
    int repetition_index = 0; */

    if (depth_limit >= 13)
    {
        std::cout << "Num Moves: " << num_legal_moves << std::endl;
    }

    /* if (depth_limit >= 24) {
        std::cout << "AAAA: " << num_legal_moves << std::endl;
    } */

    bool en_passant_move = is_en_passant(current_search_data.moves_list[0].from_square, current_search_data.moves_list[0].to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

    // Acquire the zobrist hash for the new position if the given move was made
    bool capture_move = is_capture(current_search_data.moves_list[0].from_square, current_search_data.moves_list[0].to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

    // Assuming `updateZobristHashForMove` is defined elsewhere and works similarly
    updateZobristHashForMove(
        zobrist,
        current_search_data.moves_list[0].from_square,
        current_search_data.moves_list[0].to_square,
        capture_move,
        current_state.pawns,
        current_state.knights,
        current_state.bishops,
        current_state.rooks,
        current_state.queens,
        current_state.kings,
        current_state.occupied_colour[true],
        current_state.occupied_colour[false],
        current_search_data.moves_list[0].promotion);

    // std::cout <<"BBB" << std::endl;
    make_move(state_history, position_count, current_search_data.moves_list[0], zobrist, capture_move);
    /* if (depth_limit >= 24) {
        std::cout << "BBB: " << num_legal_moves << std::endl;
    } */
    // std::cout <<"CCC"<< std::endl;
    RootScore entry;
    const int root_nodes_before0 = num_iterations;
    pvChildReset(cur_depth);
    score = minimizer(cur_depth + 1, depth_limit, alpha, beta, t0, current_search_data.scores[0].second_scores, current_search_data.scores[0].second_moves, entry, state_history, position_count, zobrist, current_search_data.moves_list[0], num_iterations, capture_move, false, false);
    root_nodes_add(current_search_data.moves_list[0], num_iterations - root_nodes_before0);

    // std::cout <<"DDDD"<< std::endl;
    /* if(is_repetition(position_count, zobrist, 2)){
        repetition_flag = true;
        repetition_move = current_search_data.moves_list[0];
        repetition_score = score;
        repetition_index = 0;
        score = -100000000;
    } */
    /* if (depth_limit >= 24) {
        std::cout << "CCCC: " << num_legal_moves << std::endl;
    } */
    BoardState updated_state = state_history.back();
    // std::vector<Move> line(pv_table[cur_depth + 1], pv_table[cur_depth + 1] + pv_length[cur_depth + 1]);
    addToSearchEvalCache(zobrist, state_history.size(), score, depth_limit, root_tt_flag(score, alpha, beta), alpha, beta /* , line */, updated_state.castling_rights, updated_state.ep_square);
    unmake_move(state_history, position_count, zobrist);
    // std::cout <<"CC" << std::endl;
    /* if (depth_limit >= 24) {
        std::cout << "DDDD: " << num_legal_moves << std::endl;
    } */
    zobrist = cur_hash;

    if (depth_limit >= 13)
    {
        // top_score carries ROOT_SCORE_UNPROVEN for any move not PROVEN this iteration (SF's rule), so it
        // cannot answer "what carried forward?". last_real/depth/age are the revival evidence the tiered
        // sort and the razor actually read, and are printed alongside it.
        std::cout << 0 << " "
                  << score << " "
                  << current_search_data.scores[0].top_score << " "
                  << "lr=" << current_search_data.scores[0].last_real
                  << "@d" << current_search_data.scores[0].last_real_depth
                  << " age=" << current_search_data.scores[0].age
                  << " v=" << current_search_data.scores[0].verified << " "
                  << "(" << ((current_search_data.moves_list[0].from_square & 7) + 1) << ","
                  << ((current_search_data.moves_list[0].from_square >> 3) + 1) << ") -> ("
                  << ((current_search_data.moves_list[0].to_square & 7) + 1) << ","
                  << ((current_search_data.moves_list[0].to_square >> 3) + 1) << ")"
                  << std::endl;
    }

    best_move = current_search_data.moves_list[0];
    best_score = score;
    best_move_index = 0;
    g_r1_last_best_src = 0;

    // Simplification-bias bookkeeping: does the current best root move trade a non-pawn piece?
    uint64_t simpl_best_to = 1ULL << current_search_data.moves_list[0].to_square;
    bool best_is_simpl = capture_move && (simpl_best_to & current_state.occupied_colour[!current_state.turn]) && !(simpl_best_to & current_state.pawns);

    if (score > alpha)
        updatePV(current_search_data.moves_list[0], cur_depth);

    alpha = std::max(alpha, best_score);
    if (best_score <= root_alpha_entry)
        g_tm_iter_limit_s = TM_CAP_OFF;   // TM_ITER_CAP: move 0 (the previous best) failed low, so the best move is in doubt
    ++g_root_pass;
    g_root_m0_fh += (alpha >= beta);   // S2-6 (count only): the loop below still searches move 1

    if (time_up.load(std::memory_order_relaxed))
    {
        std::cout << "TIME LIMIT EXCEEDED" << std::endl;
        best_move = current_search_data.moves_list[0];
        best_score = current_search_data.scores[0].top_score;
        return best_score;
    }
    // Move 0's search completed uncut.
    g_rp_valid = true;
    g_rp_move = best_move;
    g_rp_score = best_score;

    if (alpha - current_search_data.scores[0].top_score > razor_threshold)
        razor_threshold += alpha - current_search_data.scores[0].top_score;

    previous_search_data.moves_list = current_search_data.moves_list;
    if (Config::ENABLE_ROOT_TABLE)
    {
        // Size the table to the FULL root list before the loop runs. Every move gets an entry up front,
        // so each of alpha_beta's eight exits leaves a complete, index-consistent table instead of a
        // truncated stump -- the invariant becomes structural rather than a convention six sites uphold.
        // Entries start unproven and inherit their incoming score as the second-level sort key.
        size_t n_root = previous_search_data.moves_list.size();
        previous_search_data.scores.assign(n_root, RootScore{});
        for (size_t k = 0; k < n_root; ++k)
        {
            RootScore &slot = previous_search_data.scores[k];
            bool had = k < current_search_data.scores.size();
            slot.prev_score = had ? current_search_data.scores[k].top_score : ROOT_SCORE_UNPROVEN;
            slot.top_score = ROOT_SCORE_UNPROVEN;
            slot.verified = false;
            // The last proven value survives an iteration that only failed low; only its age advances.
            slot.last_real = had ? current_search_data.scores[k].last_real : ROOT_SCORE_UNPROVEN;
            slot.last_real_depth = had ? current_search_data.scores[k].last_real_depth : 0;
            // The proven-only twin inherits the same way, so a move keeps the last score a search actually
            // PROVED for it however many iterations ago -- the revival evidence mode 5 orders on.
            slot.last_proven = had ? current_search_data.scores[k].last_proven : ROOT_SCORE_UNPROVEN;
            slot.last_proven_depth = had ? current_search_data.scores[k].last_proven_depth : 0;
            slot.age = (had && current_search_data.scores[k].age < ROOT_AGE_NEVER)
                           ? current_search_data.scores[k].age + 1
                           : ROOT_AGE_NEVER;
            // Keep a legal reply list on every entry: alpha_beta indexes second_moves unguarded. With
            // ROOT_TABLE_REPLY_SCORES the reply scores come too, so a move the pass did not reach can still put
            // its refutation first (ply 1 sorts the list by them).
            if (had)
            {
                slot.second_moves = current_search_data.scores[k].second_moves;
                if (Config::ROOT_TABLE_REPLY_SCORES)
                    slot.second_scores = current_search_data.scores[k].second_scores;
            }

            // Evidence coverage: does this move have ANY proven score behind it, at any age? This is the
            // number the lane is about -- the push_back table could only answer yes for moves searched in
            // the immediately preceding iteration.
            ++g_root_table_slots;
            if (slot.last_real != ROOT_SCORE_UNPROVEN)
                ++g_root_table_has_real;
        }
        root_table_store(previous_search_data.scores[0], score, std::move(entry), true, depth_limit);
    }
    else
    {
        entry.top_score = score;
        previous_search_data.scores.push_back(std::move(entry));
    }

    // ROOT_M0_CUT (S2-6): move 0 already reached beta, so the pass fails high here, the same exit the loop takes for any
    // later move (move 0's entry is stored above, the rest of the table stays unproven).
    if (Config::ROOT_M0_CUT && beta <= alpha)
    {
        if (depth_limit >= 13)
        {
            std::cout << std::endl;
            std::cout << "Best: " << best_move_index << std::endl;
        }
        return best_score;
    }

    if (std::chrono::duration<double>(Clock::now() - t0).count() >= Config::ACTIVE->TIME_LIMIT)
    {
        g_root_clock_m0 += !time_up.load(std::memory_order_relaxed);
        return score;
    }

    for (size_t i = 1; i < current_search_data.moves_list.size(); ++i)
    {
        Move &move = current_search_data.moves_list[i];

        // Plies removed because the razor judged this move suspect rather than hopeless (hybrid path).
        // Combines with the index-keyed root LMR reduction below; the deeper of the two wins.
        int razor_r = 0;

        // Razoring
        if (i < current_search_data.scores.size())
        {
            // Under the table a fail-low entry carries a sentinel in top_score, so the razor must read the
            // last PROVEN value instead -- differencing against the sentinel would clear any threshold and
            // prune the whole tail on a number nothing measured.
            int razor_ref = Config::ENABLE_ROOT_TABLE ? current_search_data.scores[i].last_real
                                                      : current_search_data.scores[i].top_score;
            int score_diff = alpha - razor_ref;
            // int best_diff = current_search_data.scores[0].top_score - current_search_data.scores[i].top_score;

            // Never razor on a synthetic score: an unsearched move has NO score, which is not the same as a
            // score of zero. Pruning on a value nothing measured is what collapsed the pre-search-off path
            // to 57/300 -- with a winning alpha, `alpha - 0` clears the razor margin on move 1 and the root
            // loop abandons everything after it.
            // Under the table, "may I prune this?" is answered by the entry's own provenance rather than by
            // a positional cutoff: a sentinel or a stale score is skipped, never razored. This is what makes
            // ROOT_RAZOR_CONTINUE sound -- previously it wrote a sentinel that the NEXT iteration's razor
            // read back as a real score, which is why it collapsed to 92/300.
            bool razorable = i < current_search_data.synthetic_from;
            if (Config::ENABLE_ROOT_TABLE)
            {
                // Evidence test: a real score, recent enough, AND searched deep enough. The depth clause
                // matters once reductions can write the table -- a score from a heavily reduced search is
                // weak evidence, and treating it as full-depth is the "shallower overrides deeper" fault.
                razorable = current_search_data.scores[i].last_real != ROOT_SCORE_UNPROVEN && current_search_data.scores[i].age <= Config::ROOT_RAZOR_MAX_AGE && current_search_data.scores[i].last_real_depth >= depth_limit - Config::ROOT_RAZOR_MAX_DEPTH_DEFICIT;
                if (!razorable && Config::ENABLE_RAZORING && Config::ENABLE_ROOT_RAZOR && (score_diff > razor_threshold) && (alpha < 9000000))
                {
                    ++g_root_razor_stale_skips;
                    // This move looks bad but the evidence is too stale or too shallow to prune on. Paying
                    // full depth for it is what makes the table expensive; reduce instead, and let the
                    // re-search promote it if the reduction was wrong. The only branch here that removes
                    // work rather than adding it.
                    if (Config::ROOT_STALE_TO_LMR)
                    {
                        razor_r = Config::ROOT_STALE_LMR_BASE + (score_diff - razor_threshold) / std::max(1, Config::ROOT_STALE_LMR_DIV);
                        razor_r = std::min(razor_r, depth_limit - 2);
                        if (razor_r < 0)
                            razor_r = 0;
                        if (razor_r > 0)
                            ++g_razor_stale_reduced;
                    }
                }
            }
            if (razorable && Config::ENABLE_RAZORING && Config::ENABLE_ROOT_RAZOR && (score_diff > razor_threshold) && (alpha < 9000000))
            {
                ++g_razor_fires;
                if (root_razor_idx < 0)
                    root_razor_idx = static_cast<int>(i);
                if (Config::ENABLE_ROOT_TABLE && Config::ROOT_RAZOR_TO_LMR)
                {
                    // Hybrid: skip only the hopeless, reduce the merely suspect. The razor's own deficit is
                    // the reduction signal -- a MEASURED quantity, unlike the list index root LMR keys on,
                    // which carries no score information inside the sentinel block.
                    int over = score_diff - razor_threshold;
                    if (Config::ROOT_RAZOR_SKIP_MARGIN > 0 && over > Config::ROOT_RAZOR_SKIP_MARGIN)
                    {
                        ++g_razor_hybrid_skipped;
                        g_r1_razored.push_back(move);
                        continue;
                    }
                    razor_r = Config::ROOT_RAZOR_LMR_BASE + over / std::max(1, Config::ROOT_RAZOR_LMR_DIV);
                    razor_r = std::min(razor_r, depth_limit - 2);
                    if (razor_r < 0)
                        razor_r = 0;
                    if (razor_r > 0)
                        ++g_razor_hybrid_reduced;
                }
                else if (Config::ENABLE_ROOT_TABLE)
                {
                    // The slot already holds ROOT_SCORE_UNPROVEN with an inherited reply list and an aged
                    // counter, so razoring needs no write at all -- skipping the move simply leaves it
                    // unproven for this iteration. Nothing desyncs because the table is pre-sized.
                    g_r1_razored.push_back(move);
                    continue;
                }
                else if (Config::ROOT_RAZOR_REDUCE)
                {
                    // Reduce instead of skip, without the root table: the razor's own deficit sets the plies removed
                    // (the hybrid's base and divisor), and a reduced scout that beats alpha is searched again at full
                    // depth below. The rest of the list is searched rather than abandoned.
                    int over = score_diff - razor_threshold;
                    razor_r = Config::ROOT_RAZOR_LMR_BASE + over / std::max(1, Config::ROOT_RAZOR_LMR_DIV);
                    razor_r = std::min(razor_r, depth_limit - 2);
                    if (razor_r < 0)
                        razor_r = 0;
                    if (razor_r > 0)
                        ++g_razor_hybrid_reduced;
                }
                else if (Config::ROOT_RAZOR_CONTINUE)
                {
                    g_r1_razored.push_back(move);
                    // Push a FRESH entry: scores must stay parallel with moves_list (skipping the push
                    // desyncs them and aborts), and every entry must carry a non-empty legal reply list
                    // because alpha_beta indexes second_moves unguarded -- reusing the loop's `entry` here
                    // would push a moved-from husk with an empty list. SF's analogue: a root move that does
                    // not beat alpha is stored as -VALUE_INFINITE, a sentinel for "unproven this iteration",
                    // never a measured value, and keeps its prior position under a stable sort.
                    RootScore razored;
                    razored.top_score = -9999998;
                    razored.second_moves = current_search_data.scores[i].second_moves;
                    previous_search_data.scores.push_back(std::move(razored));
                    continue; // skip only this stale-low move; keep searching later moves
                }
                else
                {
                    for (size_t j = i; j < current_search_data.moves_list.size(); ++j)
                        g_r1_razored.push_back(current_search_data.moves_list[j]);
                    break; // default: abandon all remaining root moves (byte-identical)
                }
                // The hybrid and ROOT_RAZOR_REDUCE paths reach here: razor_r is set and the move is searched reduced below.
            }
        }

        // Alpha as this move's search begins. A scout that fails low proves only "not better than alpha",
        // which is a bound rather than this move's value, so SF refuses to store it -- the table records a
        // real score only when the search beat this threshold.
        const int alpha_before_move = alpha;

        bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

        // Acquire the zobrist hash for the new position if the given move was made
        bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

        updateZobristHashForMove(
            zobrist,
            move.from_square,
            move.to_square,
            capture_move,
            current_state.pawns,
            current_state.knights,
            current_state.bishops,
            current_state.rooks,
            current_state.queens,
            current_state.kings,
            current_state.occupied_colour[true],
            current_state.occupied_colour[false],
            move.promotion);

        // DEBUG (log-only): confirm the PARENT move is legal here. If this stays silent while
        // minimizer (searching second_level_moves_list[i] just below) logs a [BADMOVE], the corruption
        // is the second_level list losing correspondence with moves_list, not moves_list itself.
        dbg_bad_move("alpha_beta_parent", (int)i, move, current_state);
        make_move(state_history, position_count, move, zobrist, capture_move);
        // std::cout <<"EEE" << std::endl;
        const int root_nodes_before = num_iterations;
        RootScore entry;
        // Root LMR: reduce the null-window scout for late root moves instead of abandoning them. Eligibility
        // starts one move later while nothing has beaten the entry alpha, mirroring SF's
        // `moveCount > 1 + rootNode + (rootNode && bestValue < alpha)`. A reduced scout that beats alpha is
        // re-searched at FULL depth below, so a reduction can never by itself decide a root move.
        int root_r = 0;
        // Never reduce a move we have not measured. SF reduces by index in a list where EVERY root move
        // carries a real score, so every reduction rests on evidence. When our table is incomplete the
        // unscored moves are ordered by move_gen, which measures WORSE than arbitrary at the root -- so
        // reducing them is reducing at random, and a good move that fails low at reduced depth is lost.
        // Same rule as the razor guard: act on measurement, never on its absence.
        // A move that was best last iteration has the strongest evidence in the table of being best again,
        // so reducing it risks losing the very move the search is most likely to want. SF exempts it
        // outright; we approximate with the immediately preceding iteration's winner.
        bool root_lmr_exempt = Config::ROOT_LMR_EXEMPT_BEST && move.from_square == root_prev_best.from_square && move.to_square == root_prev_best.to_square && move.promotion == root_prev_best.promotion;
        if (Config::ENABLE_ROOT_LMR && depth_limit >= 3 && i < current_search_data.synthetic_from && !root_lmr_exempt)
        {
            int first_reduced = Config::ROOT_LMR_MIN_IDX + (best_score <= root_alpha_entry ? 1 : 0);
            if (static_cast<int>(i) >= first_reduced)
            {
                root_r = Config::ROOT_LMR_BASE + (static_cast<int>(i) - first_reduced) / std::max(1, Config::ROOT_LMR_DIV);
                root_r = std::min(root_r, depth_limit - 2);
                if (root_r < 0)
                    root_r = 0;
            }
        }
        else if (root_lmr_exempt && Config::ENABLE_ROOT_LMR && depth_limit >= 3 && i < current_search_data.synthetic_from && static_cast<int>(i) >= Config::ROOT_LMR_MIN_IDX + (best_score <= root_alpha_entry ? 1 : 0))
        {
            // Count only reductions the exemption actually declined. Below first_reduced the move would
            // not have been reduced anyway, so counting those would overstate the exemption's reach.
            ++g_root_lmr_exempt;
        }
        // The razor's score-deficit reduction and the index-keyed one measure different things; take the
        // deeper rather than summing, so the two cannot compound into an unsound reduction.
        if (razor_r > root_r)
            root_r = razor_r;
        if (root_r > 0)
            ++g_root_lmr_reduced;

        // Depth this move's kept score actually came from. Starts at the reduced depth and is promoted to
        // full whenever a re-search supersedes the scout, so the table never records a shallow value as
        // though it were deep.
        int searched_depth = depth_limit - root_r;

        pvChildReset(cur_depth);
        score = minimizer(cur_depth + 1, depth_limit - root_r, alpha, alpha + 1, t0, current_search_data.scores[i].second_scores, current_search_data.scores[i].second_moves, entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, false);

        // Near-miss verify (ROOT_LMR_VERIFY_MARGIN): a reduced scout that fails low by less than the margin is looked at
        // again, deeper than the scout, before the move is dismissed. Same null window; the fail-low score is an upper
        // bound, so a wide miss is a move at least that much worse at the scout's depth.
        if (root_r > 0 && Config::ROOT_LMR_VERIFY_MARGIN > 0 && score <= alpha &&
            static_cast<long long>(alpha) - score < Config::ROOT_LMR_VERIFY_MARGIN)
        {
            const int verify_depth = depth_limit - std::max(0, Config::ROOT_LMR_VERIFY_RED);
            if (verify_depth > searched_depth)
            {
                ++g_root_lmr_verifies;
                searched_depth = verify_depth;
                entry = RootScore{};
                pvChildReset(cur_depth);
                score = minimizer(cur_depth + 1, verify_depth, alpha, alpha + 1, t0, current_search_data.scores[i].second_scores, current_search_data.scores[i].second_moves, entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, false);
                if (score > alpha)
                    ++g_root_lmr_verify_rescued;
            }
        }

        // A reduced scout that beats alpha is unreliable -- redo it at full depth before deciding anything. A full-depth
        // verify above already is that search.
        if (root_r > 0 && score > alpha && searched_depth < depth_limit)
        {
            ++g_root_lmr_researches;
            searched_depth = depth_limit;
            entry = RootScore{};
            pvChildReset(cur_depth);
            score = minimizer(cur_depth + 1, depth_limit, alpha, alpha + 1, t0, current_search_data.scores[i].second_scores, current_search_data.scores[i].second_moves, entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, false);
        }

        // std::cout <<"FFF" << std::endl;
        //  If the score is within the window, re-search with full window. Discard the scout's entry first
        //  (this replaces the old second_level pop_backs) so the kept entry reflects the full-window search.
        if (alpha < score && score < beta)
        {
            searched_depth = depth_limit;
            entry = RootScore{};
            pvChildReset(cur_depth);
            score = minimizer(cur_depth + 1, depth_limit, alpha, beta, t0, current_search_data.scores[i].second_scores, current_search_data.scores[i].second_moves, entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, false);
        }

        /* if(is_repetition(position_count, zobrist, 2)){
            repetition_flag = true;
            repetition_move = move;
            repetition_score = score;
            repetition_index = i;
            score = -100000001;
        } */
        updated_state = state_history.back();
        // std::vector<Move> line(pv_table[cur_depth + 1], pv_table[cur_depth + 1] + pv_length[cur_depth + 1]);
        addToSearchEvalCache(zobrist, state_history.size(), score, searched_depth, root_tt_flag(score, alpha, beta), alpha, beta /* , line */, updated_state.castling_rights, updated_state.ep_square);
        unmake_move(state_history, position_count, zobrist);
        root_nodes_add(move, num_iterations - root_nodes_before);

        if (time_up.load(std::memory_order_relaxed))
        {
            std::cout << "TIME LIMIT EXCEEDED" << std::endl;

            /* if (alpha < current_search_data.scores[0].top_score){
                best_move = current_search_data.moves_list[0];
                best_score = current_search_data.scores[0].top_score;
            } */
            return best_score;
        }

        const int r1_src = r1_source(current_search_data, i);
        ++g_r1_searched_src[r1_src];
        if (score > alpha_before_move)
            ++g_r1_raised_src[r1_src];
        g_r1_late_nodes += num_iterations - root_nodes_before;
        if (score <= alpha_before_move)
            g_r1_late_faillow_nodes += num_iterations - root_nodes_before;

        zobrist = cur_hash;
        if (Config::ENABLE_ROOT_TABLE)
            root_table_store(previous_search_data.scores[i], score, std::move(entry), score > alpha_before_move, searched_depth);
        else
        {
            entry.top_score = score;
            previous_search_data.scores.push_back(std::move(entry));
        }

        if (depth_limit >= 13)
        {
            std::cout << i << " "
                      << score << " "
                      << current_search_data.scores[i].top_score << " "
                      << "lr=" << current_search_data.scores[i].last_real
                      << "@d" << current_search_data.scores[i].last_real_depth
                      << " age=" << current_search_data.scores[i].age
                      << " v=" << current_search_data.scores[i].verified
                      << (i < current_search_data.synthetic_from ? " REAL " : " SYNTH ")
                      << "(" << ((move.from_square & 7) + 1) << ","
                      << ((move.from_square >> 3) + 1) << ") -> ("
                      << ((move.to_square & 7) + 1) << ","
                      << ((move.to_square >> 3) + 1) << ")"
                      << std::endl;
        }

        // Check if the current move's score is better than the existing best move
        uint64_t simpl_move_to = 1ULL << move.to_square;
        bool move_is_simpl = capture_move && (simpl_move_to & current_state.occupied_colour[!current_state.turn]) && !(simpl_move_to & current_state.pawns);
        // On a fail-low pass alpha stays at the window bound while best_score sits below it, so
        // `score > best_score` alone lets a move that never beat alpha take best_move on bound evidence.
        // Move 0 always sets it, so a fail-low pass still returns a legal move to widen around.
        bool best_beats_alpha = !Config::ENABLE_ROOT_BEST_REQUIRES_ALPHA || i == 0 || score > alpha;
        if (score > best_score && best_beats_alpha)
        {
            best_move = move;
            best_score = score;
            best_move_index = i;
            g_r1_last_best_src = r1_src;
            best_is_simpl = move_is_simpl;
            g_rp_move = move;   // reached only after this move's search completed uncut (the time check above)
            g_rp_score = score;

            if (score > alpha)
            {
                updatePV(move, cur_depth);
                g_tm_iter_limit_s = TM_CAP_OFF;   // TM_ITER_CAP: a new best move is being established
                // Once a root move has proved an improvement, the remaining moves only have to BEAT it --
                // a cheaper question than measuring each exactly. Shortening the rest of the loop is SF's
                // answer to an expensive root tail (SF18 search.cpp:1379-1381, no rootNode guard) and is
                // keyed on the improvement itself, so a move is never reduced for merely sitting late in
                // the list. The tail is still SEARCHED, only shallower.
                if (Config::ENABLE_ROOT_ALPHA_DECAY && depth_limit > 2 &&
                    depth_limit < Config::ROOT_ALPHA_DECAY_MAX_DEPTH &&
                    score > -9000000 && score < 9000000)
                {
                    depth_limit -= Config::ROOT_ALPHA_DECAY_PLIES;
                    if (depth_limit < cur_depth + 2)
                        depth_limit = cur_depth + 2;
                    ++g_root_alpha_decays;
                }
            }
        }
        else if (Config::ENABLE_SIMPL_BIAS && score >= best_score - Config::SIMPL_MARGIN && best_score > Config::SIMPL_AHEAD_THRESH && best_score < 9000000 // clearly ahead, not a mate score
                 && move_is_simpl && !best_is_simpl)
        {
            // Clearly ahead and this move trades a non-pawn piece at no score cost: prefer simplifying.
            best_move = move;
            best_move_index = i;
            g_r1_last_best_src = r1_src;
            best_is_simpl = true;
        }

        alpha = std::max(alpha, best_score);

        // Check for a beta cutoff
        if (beta <= alpha)
        {
            if (depth_limit >= 13)
            {
                std::cout << std::endl;
                std::cout << "Best: " << best_move_index << std::endl;
            }

            // Fail-soft: return the actual score that exceeded beta. (A killer/history update on the
            // cutoff was originally placed after this return -- dead, and near-useless at the root
            // anyway, since root cutoffs are rare and ply-0 killers are not read in root ordering.)
            return best_score;
        }

        if (std::chrono::duration<double>(Clock::now() - t0).count() >= Config::ACTIVE->TIME_LIMIT)
        {
            if (depth_limit >= 13)
            {
                std::cout << std::endl;
                std::cout << "TIME LIMIT EXCEEDED" << std::endl;
                std::cout << "Best: " << best_move_index << std::endl;
            }
            g_root_clock_later += !time_up.load(std::memory_order_relaxed);
            return best_score;
        }
    }

    if (cur_depth == 0)
    {
        /* if (repetition_flag) {
            if (alpha < repetition_score) {
                if (alpha <= -500) {
                    best_move = repetition_move;
                    previous_search_data.top_level_preliminary_scores[repetition_index] = repetition_score;
                    best_score = 0;
                }
            }
        } */

        if (depth_limit >= 13)
        {
            std::cout << std::endl;
            std::cout << "Best: " << best_move_index << std::endl;
        }

        return best_score;
    }
    return best_score;
}

/*
    Stores THIS node's own search result, including its best move, under its own key.

    Every other store in the engine runs in the PARENT's frame -- keyed on the child's zobrist, with depth
    `depth_limit - cur_depth` measured from the parent. That is why TTEntry::move cannot be filled on a first
    visit: at the parent's store site the child's best move is out of scope. Singular extension probes for
    exactly that move at node entry, so it is starved by construction rather than by tuning.

    ⚠️ Depth deliberately reproduces the parent-frame convention (the node's own remaining PLUS ONE) instead
    of the node's own remaining. Probes compare against that same parent-frame expression, so a store using
    the node's own frame would sit one short and would SILENTLY never produce a hit.

    Skipped while a singular exclusion search is running at this ply, so the re-search cannot overwrite the
    node's real entry -- the same rule the existing cutoff-site move write already applies.

    Parameters:
        zobrist, current_state - this node's position
        score                  - the value being returned
        cur_depth, depth_limit - this node's own frame
        alpha_orig, beta_orig  - the node's entry window, for the bound flag
        best_move              - the move being credited; a null move is not stored
*/
inline void store_node_tt(uint64_t zobrist, const BoardState &current_state, std::vector<BoardState> &state_history,
                          int score, int cur_depth, int depth_limit, int alpha_orig, int beta_orig, const Move &best_move)
{
    if (!Config::ENABLE_NODE_TT)
        return;
    if (best_move.from_square == best_move.to_square)
        return;
    if (cur_depth >= 0 && cur_depth < MAX_PLY &&
        g_excluded_move[cur_depth].from_square != g_excluded_move[cur_depth].to_square)
        return;

    TTFlag flag = (score <= alpha_orig)  ? TTFlag::UPPERBOUND
                  : (score >= beta_orig) ? TTFlag::LOWERBOUND
                                         : TTFlag::EXACT;
    ++g_node_tt_stores;
    addToSearchEvalCache(zobrist, state_history.size(), score, depth_limit - cur_depth + 1, flag,
                         alpha_orig, beta_orig, current_state.castling_rights, current_state.ep_square, best_move);
}

inline int get_score_for_minimizer(int alpha, int beta, int alpha_orig, int beta_orig, int i, int cur_depth, int depth_limit, bool capture_move, bool currently_in_check, Move move, Move previousMove, [[maybe_unused]] bool last_move_was_capture,
                                   std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, const TimePoint &t0, std::vector<BoardState> &state_history, BoardState current_state,
                                   bool &using_fp, int &num_iterations, bool is_in_null_search, bool &is_exact_hit)
{
    if (Config::ENABLE_CONT_HIST_2PLY && cur_depth < MAX_PLY)
        g_searchStack[cur_depth] = move; // record this node's move for the 2-ply continuation key
    bool using_tt = false;
    int score = 0;
    const bool best_mated = Config::FIX_MATE_GATE && g_best_mated; // read before anything below can recurse
    BoardState updated_state = state_history.back();
    TraceRec tr;
    if (g_trace_on && (tr.k = trace_match(updated_state)) >= 0)
    {
        tr.side_max = false; tr.ply = cur_depth; tr.dl = depth_limit; tr.i = i; tr.alpha = alpha; tr.beta = beta;
        tr.nullsrch = is_in_null_search; tr.inshadow = g_in_shadow; tr.cap = capture_move; tr.it = g_trace_iter;
    }
    if (is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, updated_state) || fifty_move_draw(updated_state))
    {
        FIXCNT_FIFTY(updated_state);
        score = 0;
        tr.kind = "rep";
    }
    else
    {
        // Check / forcing extension: a move that gives check searches one ply deeper,
        // bounded to CHECK_EXTENSION plies per path. Bumping the local depth_limit here
        // propagates to every child search and TT store below. Gated on CHECK_EXTENSION,
        // so the default build computes no extra is_check and is byte-identical.
        bool extend = false;
        if (Config::CHECK_EXTENSION > 0 && g_check_extensions < Config::CHECK_EXTENSION && depth_limit + 2 < MAX_PLY)
        {
            extend = is_check(updated_state.turn, updated_state.occupied, updated_state.queens | updated_state.rooks, updated_state.queens | updated_state.bishops, updated_state.kings, updated_state.knights, updated_state.pawns, updated_state.occupied_colour[!updated_state.turn]);
            // SEE filter: drop the extension for a check CHECK_EXT_FORM's rule rejects (check_extension_applies;
            // form 0 drops a checker the opponent can win for more than SEE_EXTEND_MARGIN, and one nothing attacks).
            // It runs only on the checking-move minority, and only when the filter is enabled.
            if (extend && Config::SEE_EXTEND_MARGIN < Config::SEE_EXTEND_DISABLED &&
                !check_extension_applies(move, current_state, updated_state))
                extend = false;
        }
        // SF11 passed-pawn push extension (Config::PE_PASSER_EXT = its per-path cap, shared counter with checks).
        if (!extend && Config::PE_PASSER_EXT > 0 && g_check_extensions < Config::PE_PASSER_EXT && depth_limit + 2 < MAX_PLY &&
            pe_passer_push(move, current_state, updated_state, cur_depth))
        {
            extend = true;
            ++g_pe_passer_ext;
        }
        CheckExtensionGuard ceg(extend);
        if (extend)
            depth_limit++;
        tr.ext = extend;
        tr.dl = depth_limit;

        TTEntry *entry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
        tt_visits++;
        if (entry != nullptr)
        {
            // TTEntry entry = entry_opt.value();
            tt_probes++;
            if (entry->depth >= (depth_limit - cur_depth) /* && (depth_limit - cur_depth) >= 5 */)
            {
                use_tt_entry(*entry, score, using_tt, alpha, beta, num_iterations, false, true, updated_state.halfmove_clock, static_cast<int>(state_history.size()));
                /* if (using_tt && entry.flag == TTFlag::EXACT && entry.pv_length > 0 && score > alpha && !is_in_null_search) {
                    for (int j = 0; j < entry.pv_length; ++j) {
                        pv_table[cur_depth + 1][j] = entry.pv[j];
                    }
                    pv_length[cur_depth + 1] = entry.pv_length;
                }                              */
            }
        }

        if (!using_tt)
        {
            // A3 (FIX_MIN_RD1): the `rd == 1` clause exists on the minimizer side only (the maximizer helper tests i == 0),
            // so at the frontier the opponent searched every move full-window while ours were LMP / SEE pruned.
            // FIX_MIN_RD1 = 1: drop it here · = 2: the OTHER direction, keep it here AND add it to the maximizer helper
            if (i == 0 || (Config::FIX_MIN_RD1 != 1 && (depth_limit - cur_depth) == 1))
            {
                // Full window search for first move
                if (!using_tt)
                {
                    tr.kind = "first";
                    score = maximizer(cur_depth + 1, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                    if (cur_depth < depth_limit - 1)
                    {
                        TTFlag flag;
                        if (score <= alpha_orig)
                        {
                            flag = TTFlag::UPPERBOUND;
                        }
                        else if (score >= beta_orig)
                        {
                            flag = TTFlag::LOWERBOUND;
                        }
                        else
                        {
                            flag = TTFlag::EXACT;
                        }
                        // std::vector<Move> line(pv_table[cur_depth + 1], pv_table[cur_depth + 1] + pv_length[cur_depth + 1]);
                        addToSearchEvalCache(zobrist, state_history.size(), score, depth_limit - cur_depth, flag, alpha_orig, beta_orig /* , line */, updated_state.castling_rights, updated_state.ep_square);
                    }
                }
            }
            else
            {
                // LMR flag can still be computed here as you do
                bool move_is_check = is_check(updated_state.turn, updated_state.occupied, updated_state.queens | updated_state.rooks, updated_state.queens | updated_state.bishops, updated_state.kings, updated_state.knights, updated_state.pawns, updated_state.occupied_colour[!updated_state.turn]);
                bool lmr_eligible = Config::ENABLE_LMR && (i != 0 && !capture_move && !move_is_check && !currently_in_check && move.promotion == 1 /* && !relevant_pin_exists(state_history, false) */);
                bool guard_pv = Config::PROTECT_PV && (beta - alpha > 1) && i <= Config::PROTECT_MAX_IDX;
                bool guard_killer = Config::PROTECT_KILLERS && i <= Config::PROTECT_MAX_IDX && (killerMoves[cur_depth][0] == move || killerMoves[cur_depth][1] == move || counterMoves[previousMove.from_square][previousMove.to_square] == move);
                bool guard_capchain = Config::ENABLE_LMR_CAPCHAIN && Config::CAPCHAIN_REDUCE_LESS == 0 && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH;
                // TT-depth exemption: this node is already resolved to at least the depth we are about to
                // spend, so reducing here discards a move the table says deserves an honest look. Marker
                // measured on our own accuracy map at AUC 0.6275 +/- 0.021 against the wrong-reduction
                // label (LMR-specific; LMP and futility are null), direction matching SF18's ttDepth term.
                bool guard_ttdepth = false;
                if (Config::PROTECT_TT_DEPTH && lmr_eligible)
                {
                    // Key on `updated_state`, not `current_state`: `zobrist` here is already the CHILD's key,
                    // and make_move_cache_key XORs castling rights and the ep square into it. Probing with the
                    // parent's rights misses on every move that changes them -- any double push, king/rook
                    // move, or rook capture -- which is a silent under-fire, not an error. Every other probe
                    // in this function uses updated_state; this one was the outlier.
                    const TTEntry *tte_g = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
                    if (tte_g != nullptr && tte_g->depth >= (depth_limit - cur_depth) + Config::TT_GUARD_DEPTH_MARGIN)
                    {
                        guard_ttdepth = true;
                        g_tt_depth_guard_fires++;
                    }
                }
                bool base_lmr = lmr_eligible && !guard_pv && !guard_killer && !guard_capchain && !guard_ttdepth;
                // Passed-pawn exemption: an otherwise-reducible ADVANCED pawn push (the moved piece landed as a
                // pawn; advancement toward promotion inferred from the push direction) is kept un-pruned/un-reduced,
                // so a slow passer march stays above the LMP/LMR horizon. Folding it into do_lmr covers the LMP,
                // LMR-reduction and VERIFY re-search gates at once. Move-level; default off = byte-identical.
                bool passer_exempt = false;
                if (Config::ENABLE_PASSER_PRUNE_EXEMPT && base_lmr && (updated_state.pawns & (1ULL << move.to_square)))
                {
                    int from_rank = move.from_square >> 3;
                    int to_rank = move.to_square >> 3;
                    int adv = (to_rank > from_rank) ? to_rank : (7 - to_rank); // ranks advanced toward the mover's promotion
                    if (adv >= Config::PASSER_EXEMPT_ADV)
                    {
                        // Only exempt a TRUE passed pawn: no enemy pawn in the 3-file forward span ahead of
                        // the landing square. The rank check alone exempted every advanced push (over-fire);
                        // the span test restricts it to pawns that actually have a clear run to promotion.
                        bool mover_white = (to_rank > from_rank);
                        uint64_t enemy_pawns = updated_state.pawns & updated_state.occupied_colour[!mover_white]; // [0]=black,[1]=white
                        uint64_t span = mover_white ? passed_span_white[move.to_square] : passed_span_black[move.to_square];
                        if ((enemy_pawns & span) == 0)
                        {
                            passer_exempt = true;
                            g_passer_exempt_fires++;
                        }
                    }
                }
                bool do_lmr = base_lmr && !passer_exempt;
                // Inside an OTV verification window, keep reductions off for the first OTV_PLIES plies of the
                // re-searched subtree so the buried refutation is examined at honest depth. Inert (no-op) while
                // g_verify_no_reduce_until < 0 -- always so in the default build -> byte-identical.
                do_lmr = do_lmr && !(g_verify_no_reduce_until >= 0 && cur_depth <= g_verify_no_reduce_until);
                if (Config::ENABLE_LMR_COUNTERS && do_lmr)
                    g_lmr_applied++;

                // SF11 step-13 gate: with only pawns the mover is in zugzwang territory, so no shallow pruning
                // (LMP / history / SEE / futility); LMR still applies. Off = byte-identical.
                const bool pe_gate = Config::PE_PRUNE_GATE && pe_pawns_only(current_state);
                if (pe_gate)
                    ++g_pe_prune_gated;
                const bool prune_gate = pe_gate || best_mated;
                // Late-move pruning: at low remaining depth, skip late quiet moves. do_lmr eligibility
                // already excludes captures, checks, promotions, killers/counter and in-check, so a forcing
                // move is never pruned. Early return is safe — the caller unmakes the move (like futility).
                if (Config::ENABLE_LMP && do_lmr && !prune_gate && !(Config::ENABLE_LMR_CAPCHAIN && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH))
                {
                    int rd = depth_limit - cur_depth;
                    bool lmp_reached = rd >= 1 && rd <= Config::LMP_MAX_DEPTH && (int)i >= Config::LMP_BASE + Config::LMP_SCALE * rd * rd;
                    bool lmp_exempt = Config::ENABLE_LMP_HIST_EXEMPT && historyHeuristics[current_state.turn][move.from_square][move.to_square] >= Config::LMP_HIST_EXEMPT;
                    if (lmp_reached && !lmp_exempt)
                    {
                        if (Config::ENABLE_PRUNE_SHADOW && shadow_fire())
                        {
                            g_in_shadow = true;
                            int shadow = maximizer(cur_depth + 1, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                            g_in_shadow = false;
                            shadow_record(true, true, shadow, alpha, beta, (int)i, rd, historyHeuristics[current_state.turn][move.from_square][move.to_square], move, previousMove, current_state, cur_depth, alpha_orig, beta_orig, (int)capture_move, (int)currently_in_check, (int)is_in_null_search, zobrist, updated_state);
                        }
                        tr.kind = "LMP";
                        return 9999999; // non-improving sentinel for the minimizer (never the new min, no false cutoff)
                    }
                }

                // History pruning: skip a late quiet the ordering strongly condemns (very negative butterfly
                // history) at low remaining depth. Reads the existing from×to table; default off = byte-identical.
                if (Config::ENABLE_HIST_PRUNE && do_lmr && !prune_gate)
                {
                    int rd_hp = depth_limit - cur_depth;
                    if (rd_hp >= 1 && rd_hp <= Config::HIST_PRUNE_MAX_DEPTH &&
                        historyHeuristics[current_state.turn][move.from_square][move.to_square] < -Config::HIST_PRUNE_COEF * rd_hp)
                    {
                        tr.kind = "HIST";
                        return 9999999;
                    }
                }

                // SEE pruning: at low remaining depth, skip a quiet whose moved piece can be profitably
                // captured by the immediate recapture (post-move see() from the opponent's side). do_lmr
                // already excludes captures/checks/promotions/killers/in-check. Default off = byte-identical.
                if (Config::ENABLE_SEE_PRUNE && do_lmr && !prune_gate)
                {
                    int rd_see = depth_limit - cur_depth;
                    if (rd_see >= 1 && rd_see <= Config::SEE_PRUNE_MAX_DEPTH &&
                        see(move.to_square, updated_state.turn, updated_state) > Config::SEE_PRUNE_MARGIN)
                    {
                        tr.kind = "SEE";
                        return 9999999;
                    }
                }

                // SEE pruning of losing captures: a capture whose static exchange loses material (pre-move
                // see() from the mover's side) is skipped at low remaining depth. Captures bypass do_lmr; a
                // checking capture (extend) is never pruned. Default off = byte-identical.
                if (Config::SEE_PRUNE_CAPTURES && capture_move && !currently_in_check && !extend && !prune_gate)
                {
                    int rd_cap = depth_limit - cur_depth;
                    if (rd_cap >= 1 && rd_cap <= Config::SEE_PRUNE_MAX_DEPTH &&
                        see(move.to_square, current_state.turn, current_state) < -Config::SEE_PRUNE_CAPTURE_MARGIN)
                    {
                        tr.kind = "SEEC";
                        return 9999999;
                    }
                }

                // Null window search with LMR applied inside
                // A1/A2 (2026-10-19 correctness fixes, default off): scout bounds + whether the scout was really reduced
                const int sa = Config::FIX_MIN_SCOUT ? beta - 1 : alpha;   // A2: a MIN node scouts at its bound, beta
                const int sb = sa + 1;
                bool was_reduced = false;
                if (do_lmr)
                {
                    bool is_in_relavent_pin = relevant_pin(state_history);
                    if (cur_depth > 1 && (depth_limit - cur_depth) <= 4 && (depth_limit - cur_depth) > 1 && depth_limit >= 5 && !is_in_relavent_pin)
                    {
                        // Lazy eval (LAZY_V2 bit 4): only when the futility prune below is checked; it returns at once on the value.
                        const bool lazy_fut = (Config::LAZY_V2 & 4) && Config::ENABLE_FUTILITY && !prune_gate &&
                                              !((Config::LAZY_V2_GUARDS & 2) && beta - alpha > 1);
                        if (lazy_fut)
                            lazy_request(true, beta + FUTILITY_MARGINS_EFF[depth_limit - cur_depth - 1] + 1, LAZY_SITE_FUT);
                        LAZY_SITE(LZ_FUTILITY, alpha, beta, depth_limit - cur_depth, FUTILITY_MARGINS_EFF[depth_limit - cur_depth - 1], false);
                        int early_score = eval_by_mode(Config::FUTILITY_EVAL_MODE, state_history, zobrist, num_iterations);
                        LAZY_SITE_END();
                        if (lazy_fut)
                            lazy_request_end();
                        // int early_score = get_q_search_eval(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, previousMove, num_iterations, false);
                        if (Config::ENABLE_PRUNE_LOG) g_futility_evals++;

                        if (Config::ENABLE_FUTILITY && !prune_gate &&
                            (early_score - FUTILITY_MARGINS_EFF[depth_limit - cur_depth - 1] > beta))
                        {
                            if (Config::ENABLE_PRUNE_LOG) g_futility_fires++;
                            if (Config::ENABLE_PRUNE_SHADOW && shadow_fire())
                            {
                                g_in_shadow = true;
                                int shadow = maximizer(cur_depth + 1, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                                g_in_shadow = false;
                                shadow_record(false, true, shadow, alpha, beta, (int)i, depth_limit - cur_depth, historyHeuristics[current_state.turn][move.from_square][move.to_square], move, previousMove, current_state, cur_depth, alpha_orig, beta_orig, (int)capture_move, (int)currently_in_check, (int)is_in_null_search, zobrist, updated_state);
                            }
                            tr.kind = "FUT";
                            tr.score = early_score;
                            using_fp = true;
                            return early_score;
                        }
                    }
                    int reduced_depth = reduced_search_depth(depth_limit, cur_depth, is_in_relavent_pin, i, current_state);
                    if (Config::ENABLE_HISTORY_LMR)
                    {
                        int hist_delta = history_lmr_delta(move, previousMove, current_state, cur_depth);
                        // History-scaled reduce-more: a quiet history_lmr_delta already flagged for extra
                        // reduction (tier-0, not killer/counter/cont-hist-rescued) is reduced FURTHER at
                        // deeper nodes (more remaining depth = the cheap/safe place to prune harder),
                        // scaled by HISTORY_LMR_SCALE (0 = off = byte-identical) and capped.
                        if (hist_delta < 0 && Config::HISTORY_LMR_SCALE > 0)
                            hist_delta -= std::min((depth_limit - cur_depth) / Config::HISTORY_LMR_SCALE, Config::HISTORY_LMR_SCALE_CAP);
                        if (hist_delta < 0 && is_in_relavent_pin)
                            hist_delta = 0; // keep the pin-defender protection; only reduce-LESS may touch pins
                        reduced_depth = std::clamp(reduced_depth + hist_delta, 2, depth_limit);
                    }
                    if (Config::ENABLE_IMPROVING)
                    {
                        bool improving = true;
                        if (cur_depth >= 2 && g_evalStack[cur_depth] != NO_STATIC_EVAL && g_evalStack[cur_depth - 2] != NO_STATIC_EVAL)
                            improving = g_evalStack[cur_depth] < g_evalStack[cur_depth - 2] + Config::IMPROVING_DELTA_MARGIN; // minimizer: a lower eval is improving for the side to move
                        if (!improving)
                            reduced_depth = std::clamp(reduced_depth - Config::IMPROVING_REDUCTION, 2, depth_limit);
                    }
                    // Capture-chain reduce-LESS: resolving a capture sequence -> search the quiet move
                    // closer to full depth so a forcing line is not buried by the reduction.
                    if (Config::ENABLE_LMR_CAPCHAIN && Config::CAPCHAIN_REDUCE_LESS > 0 && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH)
                        reduced_depth = std::min(reduced_depth + Config::CAPCHAIN_REDUCE_LESS, depth_limit);
                    // Where only a ply or two remains, a constant ply-reduction truncates the child
                    // straight into qsearch; search it honestly instead (see LMR_MIN_REM).
                    if (Config::LMR_MIN_REM > 0 && (depth_limit - cur_depth - 1) < Config::LMR_MIN_REM)
                        reduced_depth = depth_limit;
                    // Keep a share of the child's remaining depth so a constant ply-reduction cannot
                    // truncate a deep node straight into qsearch (see LMR_REM_FLOOR_PCT).
                    if (Config::LMR_REM_FLOOR_PCT > 0)
                    {
                        int rem = depth_limit - cur_depth - 1;
                        if (rem > 0)
                        {
                            int floor_depth = cur_depth + 1 + (rem * Config::LMR_REM_FLOOR_PCT) / 100;
                            if (reduced_depth < floor_depth)
                                reduced_depth = std::min(floor_depth, depth_limit);
                        }
                    }
                    was_reduced = reduced_depth < depth_limit;
                    tr.kind = was_reduced ? "reduced" : "scout";
                    tr.red = depth_limit - reduced_depth;
                    TTEntry *entry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
                    if (entry != nullptr)
                    {
                        // TTEntry entry = entry_opt.value();
                        tt_probes++;
                        if (entry->depth >= (reduced_depth - cur_depth))
                        {
                            /* if (entry.flag == TTFlag::EXACT){
                                score = entry.score;
                                using_tt = true;
                                increment_node_count_with_decay(num_iterations);
                            } */
                            use_tt_entry(*entry, score, using_tt, sa, sb, num_iterations, false, false, updated_state.halfmove_clock, static_cast<int>(state_history.size()));
                        }
                    }
                    if (!using_tt)
                    {
                        score = maximizer(cur_depth + 1, reduced_depth, sa, sb, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                        if (Config::LMR_PROFILE)
                            lmr_profile_event(depth_limit, cur_depth, i, alpha, beta, score, reduced_depth, move, current_state, previousMove, true);
                        if (cur_depth < reduced_depth - 1)
                        {
                            TTFlag flag;
                            if (score <= sa)
                            {
                                flag = TTFlag::UPPERBOUND;
                                addToSearchEvalCache(zobrist, state_history.size(), score, reduced_depth - cur_depth, flag, sa, sb, updated_state.castling_rights, updated_state.ep_square);
                            }
                            else if (score >= sb)
                            {
                                flag = TTFlag::LOWERBOUND;
                                addToSearchEvalCache(zobrist, state_history.size(), score, reduced_depth - cur_depth, flag, sa, sb, updated_state.castling_rights, updated_state.ep_square);
                            }
                        }
                    }
                    else
                    {
                        tt_hits++;
                        tr.tt = 1;
                    }
                }
                else
                {
                    tr.kind = "scout";

                    TTEntry *entry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
                    if (entry != nullptr)
                    {
                        // TTEntry entry = entry_opt.value();
                        tt_probes++;
                        if (entry->depth >= (depth_limit - cur_depth))
                        {
                            /* if (entry.flag == TTFlag::EXACT){
                                score = entry.score;
                                using_tt = true;
                                increment_node_count_with_decay(num_iterations);
                            } */
                            use_tt_entry(*entry, score, using_tt, sa, sb, num_iterations, false, false, updated_state.halfmove_clock, static_cast<int>(state_history.size()));
                        }
                    }
                    if (!using_tt)
                    {
                        score = maximizer(cur_depth + 1, depth_limit, sa, sb, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                        if (cur_depth < depth_limit - 1)
                        {
                            TTFlag flag;
                            if (score <= sa)
                            {
                                flag = TTFlag::UPPERBOUND;
                                addToSearchEvalCache(zobrist, state_history.size(), score, depth_limit - cur_depth, flag, sa, sb, updated_state.castling_rights, updated_state.ep_square);
                            }
                            else if (score >= sb)
                            {
                                flag = TTFlag::LOWERBOUND;
                                addToSearchEvalCache(zobrist, state_history.size(), score, depth_limit - cur_depth, flag, sa, sb, updated_state.castling_rights, updated_state.ep_square);
                            }
                        }
                    }
                    else
                    {
                        tt_hits++;
                        tr.tt = 1;
                    }
                }

                // If score is promising, re-search full window without reduction.
                // VERIFY_MARGIN also re-searches a reduced move that fails low by only
                // a small margin (a near-miss the reduction may have wrongly buried).
                // A1 (FIX_RESEARCH): MIN mirror — a REDUCED move that beats the min bound (score <= alpha) is re-searched at
                // full depth; VERIFY near-misses are the PESSIMISTIC side for min (score >= beta). Legacy text below when off.
                if ((score > alpha && score < beta) ||
                    (Config::FIX_RESEARCH ? ((was_reduced && score <= alpha) ||
                                             (Config::VERIFY_MARGIN > 0 && do_lmr && score >= beta && (score - beta) < Config::VERIFY_MARGIN))
                                          : (Config::VERIFY_MARGIN > 0 && do_lmr && score <= alpha && (alpha - score) < Config::VERIFY_MARGIN)))
                {
                    // Only a re-search that FOLLOWS a reduction is a lost bet; a PVS re-search at an
                    // unreduced node would have happened regardless and is not the guard's business.
                    if (Config::ENABLE_LMR_COUNTERS && do_lmr)
                        g_lmr_researches++;
                    using_tt = false;
                    tr.research = 1;

                    if (!using_tt)
                    {
                        // Graduated verification: a near-miss (verify) re-search runs at a
                        // shallow depth_limit - VERIFY_RESEARCH_REDUCTION; the normal PVS
                        // re-search stays at full depth.
                        int research_depth = (Config::FIX_RESEARCH ? (score < beta) : (score > alpha && score < beta)) ? depth_limit : std::max(cur_depth + 1, depth_limit - Config::VERIFY_RESEARCH_REDUCTION);
                        score = maximizer(cur_depth + 1, research_depth, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                        if (cur_depth < research_depth - 1)
                        {
                            // The re-search actually ran on the DRIFTED (alpha,beta) -- earlier sibling cutoffs
                            // raised alpha / lowered beta below the node's entry window. A fail-soft score that
                            // lands outside the drifted window is only a BOUND, but the legacy flag is computed
                            // vs (alpha_orig,beta_orig) and can mislabel it EXACT (later trusted unconditionally).
                            // ENABLE_TT_FLAG_FIX flags vs the window actually searched. Off = legacy = byte-id.
                            const int fa = Config::ENABLE_TT_FLAG_FIX ? alpha : alpha_orig;
                            const int fb = Config::ENABLE_TT_FLAG_FIX ? beta  : beta_orig;
                            TTFlag flag = (score <= fa) ? TTFlag::UPPERBOUND
                                        : (score >= fb) ? TTFlag::LOWERBOUND
                                        :                 TTFlag::EXACT;
                            if (Config::ENABLE_QUIET_PROBE && flag == TTFlag::EXACT && (score <= alpha || score >= beta)) ++g_tt_exact_mislabel;
                            // std::vector<Move> line(pv_table[cur_depth + 1], pv_table[cur_depth + 1] + pv_length[cur_depth + 1]);
                            addToSearchEvalCache(zobrist, state_history.size(), score, research_depth - cur_depth, flag, alpha_orig, beta_orig /* , line */, updated_state.castling_rights, updated_state.ep_square);
                        }
                    }
                }
                else if (Config::ENABLE_PRUNE_SHADOW && do_lmr && shadow_fire())
                {
                    // This move was REDUCED and then accepted without any verification re-search.
                    // Re-run it honestly (full depth, full window) and record whether the reduction
                    // buried a move that would have improved this node's bound.
                    g_in_shadow = true;
                    int full = maximizer(cur_depth + 1, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                    g_in_shadow = false;
                    lmr_shadow_record(true, full, alpha, beta, cur_depth, (int)i, depth_limit - cur_depth, historyHeuristics[current_state.turn][move.from_square][move.to_square], move, previousMove, current_state, alpha_orig, beta_orig, (int)capture_move, (int)currently_in_check, (int)is_in_null_search, zobrist, updated_state);
                }
            }
        }
        else
        {
            tt_hits++;
            tr.kind = "tt";
        }
    }
    tr.score = score;
    return score;
}

inline int get_score_for_maximizer(int alpha, int beta, int alpha_orig, int beta_orig, int i, int cur_depth, int depth_limit, bool capture_move, bool currently_in_check, Move move, Move previousMove, [[maybe_unused]] bool last_move_was_capture,
                                   std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, const TimePoint &t0, std::vector<BoardState> &state_history, BoardState current_state,
                                   bool &using_fp, int &num_iterations, bool is_in_null_search, bool &is_exact_hit)
{
    if (Config::ENABLE_CONT_HIST_2PLY && cur_depth < MAX_PLY)
        g_searchStack[cur_depth] = move; // record this node's move for the 2-ply continuation key
    bool using_tt = false;
    int score = 0;
    const bool best_mated = Config::FIX_MATE_GATE && g_best_mated; // read before anything below can recurse
    std::vector<int> dummy_ints;
    std::vector<Move> dummy_moves;
    RootScore dummy_entry;
    BoardState updated_state = state_history.back();
    TraceRec tr;
    if (g_trace_on && (tr.k = trace_match(updated_state)) >= 0)
    {
        tr.side_max = true; tr.ply = cur_depth; tr.dl = depth_limit; tr.i = i; tr.alpha = alpha; tr.beta = beta;
        tr.nullsrch = is_in_null_search; tr.inshadow = g_in_shadow; tr.cap = capture_move; tr.it = g_trace_iter;
    }
    if (is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, updated_state) || fifty_move_draw(updated_state))
    {
        FIXCNT_FIFTY(updated_state);
        score = 0;
        tr.kind = "rep";
    }
    else
    {
        // Check / forcing extension: a move that gives check searches one ply deeper,
        // bounded to CHECK_EXTENSION plies per path. Bumping the local depth_limit here
        // propagates to every child search and TT store below. Gated on CHECK_EXTENSION,
        // so the default build computes no extra is_check and is byte-identical.
        bool extend = false;
        if (Config::CHECK_EXTENSION > 0 && g_check_extensions < Config::CHECK_EXTENSION && depth_limit + 2 < MAX_PLY)
        {
            extend = is_check(updated_state.turn, updated_state.occupied, updated_state.queens | updated_state.rooks, updated_state.queens | updated_state.bishops, updated_state.kings, updated_state.knights, updated_state.pawns, updated_state.occupied_colour[!updated_state.turn]);
            // SEE filter: drop the extension for a check CHECK_EXT_FORM's rule rejects (check_extension_applies;
            // form 0 drops a checker the opponent can win for more than SEE_EXTEND_MARGIN, and one nothing attacks).
            // It runs only on the checking-move minority, and only when the filter is enabled.
            if (extend && Config::SEE_EXTEND_MARGIN < Config::SEE_EXTEND_DISABLED &&
                !check_extension_applies(move, current_state, updated_state))
                extend = false;
        }
        // SF11 passed-pawn push extension (Config::PE_PASSER_EXT = its per-path cap, shared counter with checks).
        if (!extend && Config::PE_PASSER_EXT > 0 && g_check_extensions < Config::PE_PASSER_EXT && depth_limit + 2 < MAX_PLY &&
            pe_passer_push(move, current_state, updated_state, cur_depth))
        {
            extend = true;
            ++g_pe_passer_ext;
        }
        CheckExtensionGuard ceg(extend);
        if (extend)
            depth_limit++;
        tr.ext = extend;
        tr.dl = depth_limit;

        TTEntry *entry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
        tt_visits++;
        if (entry != nullptr)
        {
            // TTEntry entry = entry_opt.value();
            tt_probes++;
            if (entry->depth >= (depth_limit - cur_depth) /* && (depth_limit - cur_depth) >= 5 */)
            {
                use_tt_entry(*entry, score, using_tt, alpha, beta, num_iterations, true, true, updated_state.halfmove_clock, static_cast<int>(state_history.size()));
                /* if (using_tt && entry.flag == TTFlag::EXACT && entry.pv_length > 0 && score > alpha && !is_in_null_search) {
                    for (int j = 0; j < entry.pv_length; ++j) {
                        pv_table[cur_depth + 1][j] = entry.pv[j];
                    }
                    pv_length[cur_depth + 1] = entry.pv_length;
                } */
            }
        }

        if (!using_tt)
        {
            // A3 other direction (FIX_MIN_RD1 = 2): full window at remaining depth 1 on the maximizer side too
            if (i == 0 || (Config::FIX_MIN_RD1 == 2 && (depth_limit - cur_depth) == 1))
            {
                // Full window search for first move
                if (!using_tt)
                {
                    tr.kind = "first";
                    score = minimizer(cur_depth + 1, depth_limit, alpha, beta, t0, dummy_ints, dummy_moves, dummy_entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                    if (cur_depth < depth_limit - 1)
                    {
                        TTFlag flag;
                        if (score <= alpha_orig)
                        {
                            flag = TTFlag::UPPERBOUND;
                        }
                        else if (score >= beta_orig)
                        {
                            flag = TTFlag::LOWERBOUND;
                        }
                        else
                        {
                            flag = TTFlag::EXACT;
                        }
                        // std::vector<Move> line(pv_table[cur_depth + 1], pv_table[cur_depth + 1] + pv_length[cur_depth + 1]);
                        addToSearchEvalCache(zobrist, state_history.size(), score, depth_limit - cur_depth, flag, alpha_orig, beta_orig /* , line */, updated_state.castling_rights, updated_state.ep_square);
                    }
                }
            }
            else
            {
                // LMR flag can still be computed here as you do
                bool move_is_check = is_check(updated_state.turn, updated_state.occupied, updated_state.queens | updated_state.rooks, updated_state.queens | updated_state.bishops, updated_state.kings, updated_state.knights, updated_state.pawns, updated_state.occupied_colour[!updated_state.turn]);
                bool lmr_eligible = Config::ENABLE_LMR && (i != 0 && !capture_move && !move_is_check && !currently_in_check && move.promotion == 1 /* && !relevant_pin_exists(state_history, false) */);
                bool guard_pv = Config::PROTECT_PV && (beta - alpha > 1) && i <= Config::PROTECT_MAX_IDX;
                bool guard_killer = Config::PROTECT_KILLERS && i <= Config::PROTECT_MAX_IDX && (killerMoves[cur_depth][0] == move || killerMoves[cur_depth][1] == move || counterMoves[previousMove.from_square][previousMove.to_square] == move);
                bool guard_capchain = Config::ENABLE_LMR_CAPCHAIN && Config::CAPCHAIN_REDUCE_LESS == 0 && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH;
                // TT-depth exemption: this node is already resolved to at least the depth we are about to
                // spend, so reducing here discards a move the table says deserves an honest look. Marker
                // measured on our own accuracy map at AUC 0.6275 +/- 0.021 against the wrong-reduction
                // label (LMR-specific; LMP and futility are null), direction matching SF18's ttDepth term.
                bool guard_ttdepth = false;
                if (Config::PROTECT_TT_DEPTH && lmr_eligible)
                {
                    // Key on `updated_state`, not `current_state`: `zobrist` here is already the CHILD's key,
                    // and make_move_cache_key XORs castling rights and the ep square into it. Probing with the
                    // parent's rights misses on every move that changes them -- any double push, king/rook
                    // move, or rook capture -- which is a silent under-fire, not an error. Every other probe
                    // in this function uses updated_state; this one was the outlier.
                    const TTEntry *tte_g = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
                    if (tte_g != nullptr && tte_g->depth >= (depth_limit - cur_depth) + Config::TT_GUARD_DEPTH_MARGIN)
                    {
                        guard_ttdepth = true;
                        g_tt_depth_guard_fires++;
                    }
                }
                bool base_lmr = lmr_eligible && !guard_pv && !guard_killer && !guard_capchain && !guard_ttdepth;
                // Passed-pawn exemption: an otherwise-reducible ADVANCED pawn push (the moved piece landed as a
                // pawn; advancement toward promotion inferred from the push direction) is kept un-pruned/un-reduced,
                // so a slow passer march stays above the LMP/LMR horizon. Folding it into do_lmr covers the LMP,
                // LMR-reduction and VERIFY re-search gates at once. Move-level; default off = byte-identical.
                bool passer_exempt = false;
                if (Config::ENABLE_PASSER_PRUNE_EXEMPT && base_lmr && (updated_state.pawns & (1ULL << move.to_square)))
                {
                    int from_rank = move.from_square >> 3;
                    int to_rank = move.to_square >> 3;
                    int adv = (to_rank > from_rank) ? to_rank : (7 - to_rank); // ranks advanced toward the mover's promotion
                    if (adv >= Config::PASSER_EXEMPT_ADV)
                    {
                        // Only exempt a TRUE passed pawn: no enemy pawn in the 3-file forward span ahead of
                        // the landing square. The rank check alone exempted every advanced push (over-fire);
                        // the span test restricts it to pawns that actually have a clear run to promotion.
                        bool mover_white = (to_rank > from_rank);
                        uint64_t enemy_pawns = updated_state.pawns & updated_state.occupied_colour[!mover_white]; // [0]=black,[1]=white
                        uint64_t span = mover_white ? passed_span_white[move.to_square] : passed_span_black[move.to_square];
                        if ((enemy_pawns & span) == 0)
                        {
                            passer_exempt = true;
                            g_passer_exempt_fires++;
                        }
                    }
                }
                bool do_lmr = base_lmr && !passer_exempt;
                // Inside an OTV verification window, keep reductions off for the first OTV_PLIES plies of the
                // re-searched subtree so the buried refutation is examined at honest depth. Inert (no-op) while
                // g_verify_no_reduce_until < 0 -- always so in the default build -> byte-identical.
                do_lmr = do_lmr && !(g_verify_no_reduce_until >= 0 && cur_depth <= g_verify_no_reduce_until);
                if (Config::ENABLE_LMR_COUNTERS && do_lmr)
                    g_lmr_applied++;

                // SF11 step-13 gate: with only pawns the mover is in zugzwang territory, so no shallow pruning
                // (LMP / history / SEE / futility); LMR still applies. Off = byte-identical.
                const bool pe_gate = Config::PE_PRUNE_GATE && pe_pawns_only(current_state);
                if (pe_gate)
                    ++g_pe_prune_gated;
                const bool prune_gate = pe_gate || best_mated;
                // Late-move pruning: at low remaining depth, skip late quiet moves. do_lmr eligibility
                // already excludes captures, checks, promotions, killers/counter and in-check, so a forcing
                // move is never pruned. Early return is safe — the caller unmakes the move (like futility).
                if (Config::ENABLE_LMP && do_lmr && !prune_gate && !(Config::ENABLE_LMR_CAPCHAIN && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH))
                {
                    int rd = depth_limit - cur_depth;
                    bool lmp_reached = rd >= 1 && rd <= Config::LMP_MAX_DEPTH && (int)i >= Config::LMP_BASE + Config::LMP_SCALE * rd * rd;
                    bool lmp_exempt = Config::ENABLE_LMP_HIST_EXEMPT && historyHeuristics[current_state.turn][move.from_square][move.to_square] >= Config::LMP_HIST_EXEMPT;
                    if (lmp_reached && !lmp_exempt)
                    {
                        if (Config::ENABLE_PRUNE_SHADOW && shadow_fire())
                        {
                            g_in_shadow = true;
                            int shadow = minimizer(cur_depth + 1, depth_limit, alpha, beta, t0, dummy_ints, dummy_moves, dummy_entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                            g_in_shadow = false;
                            shadow_record(true, false, shadow, alpha, beta, (int)i, rd, historyHeuristics[current_state.turn][move.from_square][move.to_square], move, previousMove, current_state, cur_depth, alpha_orig, beta_orig, (int)capture_move, (int)currently_in_check, (int)is_in_null_search, zobrist, updated_state);
                        }
                        tr.kind = "LMP";
                        return -9999999; // non-improving sentinel for the maximizer (never the new max, no false cutoff)
                    }
                }

                // History pruning: skip a late quiet the ordering strongly condemns (very negative butterfly
                // history) at low remaining depth. Reads the existing from×to table; default off = byte-identical.
                if (Config::ENABLE_HIST_PRUNE && do_lmr && !prune_gate)
                {
                    int rd_hp = depth_limit - cur_depth;
                    if (rd_hp >= 1 && rd_hp <= Config::HIST_PRUNE_MAX_DEPTH &&
                        historyHeuristics[current_state.turn][move.from_square][move.to_square] < -Config::HIST_PRUNE_COEF * rd_hp)
                    {
                        tr.kind = "HIST";
                        return -9999999;
                    }
                }

                // SEE pruning: at low remaining depth, skip a quiet whose moved piece can be profitably
                // captured by the immediate recapture (post-move see() from the opponent's side). do_lmr
                // already excludes captures/checks/promotions/killers/in-check. Default off = byte-identical.
                if (Config::ENABLE_SEE_PRUNE && do_lmr && !prune_gate)
                {
                    int rd_see = depth_limit - cur_depth;
                    if (rd_see >= 1 && rd_see <= Config::SEE_PRUNE_MAX_DEPTH &&
                        see(move.to_square, updated_state.turn, updated_state) > Config::SEE_PRUNE_MARGIN)
                    {
                        tr.kind = "SEE";
                        return -9999999;
                    }
                }

                // SEE pruning of losing captures: a capture whose static exchange loses material (pre-move
                // see() from the mover's side) is skipped at low remaining depth. Captures bypass do_lmr; a
                // checking capture (extend) is never pruned. Default off = byte-identical.
                if (Config::SEE_PRUNE_CAPTURES && capture_move && !currently_in_check && !extend && !prune_gate)
                {
                    int rd_cap = depth_limit - cur_depth;
                    if (rd_cap >= 1 && rd_cap <= Config::SEE_PRUNE_MAX_DEPTH &&
                        see(move.to_square, current_state.turn, current_state) < -Config::SEE_PRUNE_CAPTURE_MARGIN)
                    {
                        tr.kind = "SEEC";
                        return -9999999;
                    }
                }

                // Null window search with LMR applied inside
                // A1/A2 (2026-10-19 correctness fixes, default off): scout bounds + whether the scout was really reduced
                const int sa = alpha;                                       // max node: (alpha, alpha+1) is already right
                const int sb = sa + 1;
                bool was_reduced = false;
                if (do_lmr)
                {
                    bool is_in_relavent_pin = relevant_pin(state_history);
                    if ((depth_limit - cur_depth) <= 4 && (depth_limit - cur_depth) > 1 && depth_limit >= 5 && !is_in_relavent_pin)
                    {
                        // Lazy eval (LAZY_V2 bit 4): only when the futility prune below is checked; it returns at once on the value.
                        const bool lazy_fut = (Config::LAZY_V2 & 4) && Config::ENABLE_FUTILITY && !prune_gate &&
                                              !((Config::LAZY_V2_GUARDS & 2) && beta - alpha > 1);
                        if (lazy_fut)
                            lazy_request(false, alpha - FUTILITY_MARGINS_EFF[depth_limit - cur_depth - 1] - 1, LAZY_SITE_FUT);
                        LAZY_SITE(LZ_FUTILITY, alpha, beta, depth_limit - cur_depth, FUTILITY_MARGINS_EFF[depth_limit - cur_depth - 1], true);
                        int early_score = eval_by_mode(Config::FUTILITY_EVAL_MODE, state_history, zobrist, num_iterations);
                        LAZY_SITE_END();
                        if (lazy_fut)
                            lazy_request_end();
                        // int early_score = get_q_search_eval(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, previousMove, num_iterations, true);
                        if (Config::ENABLE_PRUNE_LOG) g_futility_evals++;
                        if (Config::ENABLE_FUTILITY && !prune_gate &&
                            (early_score + FUTILITY_MARGINS_EFF[depth_limit - cur_depth - 1] < alpha))
                        {
                            if (Config::ENABLE_PRUNE_LOG) g_futility_fires++;
                            if (Config::ENABLE_PRUNE_SHADOW && shadow_fire())
                            {
                                g_in_shadow = true;
                                int shadow = minimizer(cur_depth + 1, depth_limit, alpha, beta, t0, dummy_ints, dummy_moves, dummy_entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                                g_in_shadow = false;
                                shadow_record(false, false, shadow, alpha, beta, (int)i, depth_limit - cur_depth, historyHeuristics[current_state.turn][move.from_square][move.to_square], move, previousMove, current_state, cur_depth, alpha_orig, beta_orig, (int)capture_move, (int)currently_in_check, (int)is_in_null_search, zobrist, updated_state);
                            }
                            tr.kind = "FUT";
                            tr.score = early_score;
                            using_fp = true;
                            return early_score;
                        }
                    }
                    int reduced_depth = reduced_search_depth(depth_limit, cur_depth, is_in_relavent_pin, i, current_state);
                    if (Config::ENABLE_HISTORY_LMR)
                    {
                        int hist_delta = history_lmr_delta(move, previousMove, current_state, cur_depth);
                        // History-scaled reduce-more: a quiet history_lmr_delta already flagged for extra
                        // reduction (tier-0, not killer/counter/cont-hist-rescued) is reduced FURTHER at
                        // deeper nodes (more remaining depth = the cheap/safe place to prune harder),
                        // scaled by HISTORY_LMR_SCALE (0 = off = byte-identical) and capped.
                        if (hist_delta < 0 && Config::HISTORY_LMR_SCALE > 0)
                            hist_delta -= std::min((depth_limit - cur_depth) / Config::HISTORY_LMR_SCALE, Config::HISTORY_LMR_SCALE_CAP);
                        if (hist_delta < 0 && is_in_relavent_pin)
                            hist_delta = 0; // keep the pin-defender protection; only reduce-LESS may touch pins
                        reduced_depth = std::clamp(reduced_depth + hist_delta, 2, depth_limit);
                    }
                    if (Config::ENABLE_IMPROVING)
                    {
                        bool improving = true;
                        if (cur_depth >= 2 && g_evalStack[cur_depth] != NO_STATIC_EVAL && g_evalStack[cur_depth - 2] != NO_STATIC_EVAL)
                            improving = g_evalStack[cur_depth] > g_evalStack[cur_depth - 2] - Config::IMPROVING_DELTA_MARGIN; // maximizer: a higher eval is improving for the side to move
                        if (!improving)
                            reduced_depth = std::clamp(reduced_depth - Config::IMPROVING_REDUCTION, 2, depth_limit);
                    }
                    // Capture-chain reduce-LESS: resolving a capture sequence -> search the quiet move
                    // closer to full depth so a forcing line is not buried by the reduction.
                    if (Config::ENABLE_LMR_CAPCHAIN && Config::CAPCHAIN_REDUCE_LESS > 0 && g_captureChain[cur_depth] >= Config::CAPCHAIN_RUN_THRESH)
                        reduced_depth = std::min(reduced_depth + Config::CAPCHAIN_REDUCE_LESS, depth_limit);
                    // Where only a ply or two remains, a constant ply-reduction truncates the child
                    // straight into qsearch; search it honestly instead (see LMR_MIN_REM).
                    if (Config::LMR_MIN_REM > 0 && (depth_limit - cur_depth - 1) < Config::LMR_MIN_REM)
                        reduced_depth = depth_limit;
                    // Keep a share of the child's remaining depth so a constant ply-reduction cannot
                    // truncate a deep node straight into qsearch (see LMR_REM_FLOOR_PCT).
                    if (Config::LMR_REM_FLOOR_PCT > 0)
                    {
                        int rem = depth_limit - cur_depth - 1;
                        if (rem > 0)
                        {
                            int floor_depth = cur_depth + 1 + (rem * Config::LMR_REM_FLOOR_PCT) / 100;
                            if (reduced_depth < floor_depth)
                                reduced_depth = std::min(floor_depth, depth_limit);
                        }
                    }
                    was_reduced = reduced_depth < depth_limit;
                    tr.kind = was_reduced ? "reduced" : "scout";
                    tr.red = depth_limit - reduced_depth;
                    TTEntry *entry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
                    if (entry != nullptr)
                    {
                        // TTEntry entry = entry_opt.value();
                        tt_probes++;
                        if (entry->depth >= (reduced_depth - cur_depth))
                        {
                            /* if (entry.flag == TTFlag::EXACT){
                                score = entry.score;
                                using_tt = true;
                                increment_node_count_with_decay(num_iterations);
                            } */
                            use_tt_entry(*entry, score, using_tt, alpha, alpha + 1, num_iterations, false, false, updated_state.halfmove_clock, static_cast<int>(state_history.size()));
                        }
                    }
                    if (!using_tt)
                    {

                        score = minimizer(cur_depth + 1, reduced_depth, alpha, alpha + 1, t0, dummy_ints, dummy_moves, dummy_entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                        if (Config::LMR_PROFILE)
                            lmr_profile_event(depth_limit, cur_depth, i, alpha, beta, score, reduced_depth, move, current_state, previousMove, false);
                        if (cur_depth < reduced_depth - 1)
                        {
                            TTFlag flag;
                            if (score <= alpha)
                            {
                                flag = TTFlag::UPPERBOUND;
                                addToSearchEvalCache(zobrist, state_history.size(), score, reduced_depth - cur_depth, flag, alpha, alpha + 1, updated_state.castling_rights, updated_state.ep_square);
                            }
                            else if (score >= alpha + 1)
                            {
                                flag = TTFlag::LOWERBOUND;
                                addToSearchEvalCache(zobrist, state_history.size(), score, reduced_depth - cur_depth, flag, alpha, alpha + 1, updated_state.castling_rights, updated_state.ep_square);
                            }
                        }
                    }
                    else
                    {
                        tt_hits++;
                        tr.tt = 1;
                    }
                }
                else
                {
                    tr.kind = "scout";

                    TTEntry *entry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
                    if (entry != nullptr)
                    {
                        // TTEntry entry = entry_opt.value();
                        tt_probes++;
                        if (entry->depth >= (depth_limit - cur_depth))
                        {
                            /* if (entry.flag == TTFlag::EXACT){
                                score = entry.score;
                                using_tt = true;
                                increment_node_count_with_decay(num_iterations);
                            } */
                            use_tt_entry(*entry, score, using_tt, alpha, alpha + 1, num_iterations, false, false, updated_state.halfmove_clock, static_cast<int>(state_history.size()));
                        }
                    }
                    if (!using_tt)
                    {
                        score = minimizer(cur_depth + 1, depth_limit, alpha, alpha + 1, t0, dummy_ints, dummy_moves, dummy_entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                        if (cur_depth < depth_limit - 1)
                        {
                            TTFlag flag;
                            if (score <= alpha)
                            {
                                flag = TTFlag::UPPERBOUND;
                                addToSearchEvalCache(zobrist, state_history.size(), score, depth_limit - cur_depth, flag, alpha, alpha + 1, updated_state.castling_rights, updated_state.ep_square);
                            }
                            else if (score >= alpha + 1)
                            {
                                flag = TTFlag::LOWERBOUND;
                                addToSearchEvalCache(zobrist, state_history.size(), score, depth_limit - cur_depth, flag, alpha, alpha + 1, updated_state.castling_rights, updated_state.ep_square);
                            }
                        }
                    }
                    else
                    {
                        tt_hits++;
                        tr.tt = 1;
                    }
                }

                // If score is promising, re-search full window without reduction.
                // VERIFY_MARGIN also re-searches a reduced move that fails low by only
                // a small margin (a near-miss the reduction may have wrongly buried).
                // A1 (FIX_RESEARCH): a REDUCED move that beats the max bound (score >= beta) is re-searched at full depth
                // instead of being accepted as a cutoff unverified. Legacy text below when off.
                if ((score > alpha && score < beta) ||
                    (Config::FIX_RESEARCH && was_reduced && score >= beta) ||
                    (Config::VERIFY_MARGIN > 0 && do_lmr && score <= alpha && (alpha - score) < Config::VERIFY_MARGIN))
                {
                    // Only a re-search that FOLLOWS a reduction is a lost bet; a PVS re-search at an
                    // unreduced node would have happened regardless and is not the guard's business.
                    if (Config::ENABLE_LMR_COUNTERS && do_lmr)
                        g_lmr_researches++;
                    using_tt = false;
                    tr.research = 1;

                    if (!using_tt)
                    {
                        // Graduated verification: a near-miss (verify) re-search runs at a
                        // shallow depth_limit - VERIFY_RESEARCH_REDUCTION; the normal PVS
                        // re-search stays at full depth.
                        int research_depth = (Config::FIX_RESEARCH ? (score > alpha) : (score > alpha && score < beta)) ? depth_limit : std::max(cur_depth + 1, depth_limit - Config::VERIFY_RESEARCH_REDUCTION);
                        score = minimizer(cur_depth + 1, research_depth, alpha, beta, t0, dummy_ints, dummy_moves, dummy_entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                        if (cur_depth < research_depth - 1)
                        {
                            // The re-search actually ran on the DRIFTED (alpha,beta) -- earlier sibling cutoffs
                            // raised alpha / lowered beta below the node's entry window. A fail-soft score that
                            // lands outside the drifted window is only a BOUND, but the legacy flag is computed
                            // vs (alpha_orig,beta_orig) and can mislabel it EXACT (later trusted unconditionally).
                            // ENABLE_TT_FLAG_FIX flags vs the window actually searched. Off = legacy = byte-id.
                            const int fa = Config::ENABLE_TT_FLAG_FIX ? alpha : alpha_orig;
                            const int fb = Config::ENABLE_TT_FLAG_FIX ? beta  : beta_orig;
                            TTFlag flag = (score <= fa) ? TTFlag::UPPERBOUND
                                        : (score >= fb) ? TTFlag::LOWERBOUND
                                        :                 TTFlag::EXACT;
                            if (Config::ENABLE_QUIET_PROBE && flag == TTFlag::EXACT && (score <= alpha || score >= beta)) ++g_tt_exact_mislabel;
                            // std::vector<Move> line(pv_table[cur_depth + 1], pv_table[cur_depth + 1] + pv_length[cur_depth + 1]);
                            addToSearchEvalCache(zobrist, state_history.size(), score, research_depth - cur_depth, flag, alpha_orig, beta_orig /* , line */, updated_state.castling_rights, updated_state.ep_square);
                        }
                    }
                }
                else if (Config::ENABLE_PRUNE_SHADOW && do_lmr && shadow_fire())
                {
                    // Mirror of the minimizer's LMR shadow: a reduced move accepted without a
                    // verification re-search is re-run at full depth/full window to see whether the
                    // reduction buried a move that would have improved this node's bound.
                    g_in_shadow = true;
                    int full = minimizer(cur_depth + 1, depth_limit, alpha, beta, t0, dummy_ints, dummy_moves, dummy_entry, state_history, position_count, zobrist, move, num_iterations, capture_move, false, is_in_null_search);
                    g_in_shadow = false;
                    lmr_shadow_record(false, full, alpha, beta, cur_depth, (int)i, depth_limit - cur_depth, historyHeuristics[current_state.turn][move.from_square][move.to_square], move, previousMove, current_state, alpha_orig, beta_orig, (int)capture_move, (int)currently_in_check, (int)is_in_null_search, zobrist, updated_state);
                }
            }
        }
        else
        {
            tt_hits++;
            tr.kind = "tt";
        }

        /* if (!using_tt){
            if(cur_depth < depth_limit - 1){
                TTFlag flag;
                if (score <= alpha_orig) {
                    flag = TTFlag::UPPERBOUND;
                } else if (score >= beta_orig) {
                    flag = TTFlag::LOWERBOUND;
                } else {
                    flag = TTFlag::EXACT;
                }
                addToSearchEvalCache(zobrist, state_history.size(), TTEntry(score, depth_limit - cur_depth, flag, alpha_orig, beta_orig), updated_state.castling_rights, updated_state.ep_square);
            }
        }   */
    }
    tr.score = score;
    return score;
}

int minimizer(int cur_depth, int depth_limit, int alpha, int beta, const TimePoint &t0, std::vector<int> second_level_preliminary_scores, std::vector<Move> second_level_moves_list,
              RootScore &out_entry, std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, Move previousMove,
              int &num_iterations, bool last_move_was_capture, bool last_move_was_null_move, bool is_in_null_search)
{
    // PLY1_V2: the reply node of a root move in search v2's form (its frame is the side to move's, hence the signs)
    if (Config::PLY1_V2 && Config::SEARCH_ARM && cur_depth == 1)
        return -sv2::reply_node(depth_limit, -beta, -alpha, t0, second_level_preliminary_scores, second_level_moves_list, out_entry, state_history, position_count,
                                zobrist, previousMove, num_iterations, last_move_was_capture, last_move_was_null_move, is_in_null_search);

    const int beta_in = beta;   // HIST_H1 bit 1: the end-of-node history credit needs the bound the node was searched with
    // Classify this node for the accuracy map before the window is narrowed by the move loop.
    if (Config::ENABLE_CUTNODE_PROBE)
        note_node_type(cur_depth, alpha, beta);

    if (time_up.load(std::memory_order_relaxed))
    {
        return 0;
    }
    else if (Config::NODE_LIMIT > 0 && num_iterations >= Config::NODE_LIMIT)
    {
        time_up.store(true, std::memory_order_relaxed);
        return 0;
    }
    else if (nodes_since_time_check++ >= Config::TIME_CHECK_NODES)
    {
        nodes_since_time_check = 0;

        if (search_clock_expired(t0))   // the hard limit, or TM_ITER_CAP's iteration cap
        {
            time_up.store(true, std::memory_order_relaxed);
        }
    }
    // pv_length[cur_depth] = 0;
    BoardState current_state = state_history.back();
    if (Config::CONT_FORM)
        cf_push_incoming(cur_depth, previousMove, current_state);   // the root move, for the deeper plies' contexts

    // Mate-distance bounds: the best this side can reach is mating at the next ply, the worst is being mated here
    FIXCNT_NODE(beta <= -9999999 + (static_cast<int>(state_history.size()) + 1) ||
                alpha >= 9999999 - static_cast<int>(state_history.size()));
    // FIX_MDP: when those bounds alone settle the window, return the bound. Not at ply 1, whose returns must fill out_entry.
    if (Config::FIX_MDP && cur_depth > 1)
    {
        const int g = static_cast<int>(state_history.size());
        if (beta <= -9999999 + (g + 1))
            return beta;
        if (alpha >= 9999999 - g)
            return alpha;
    }

    // Throwaway containers for the singular exclusion re-search — minimizer's signature takes second-level
    // score/move lists + a RootScore by reference, which carry root bookkeeping; the exclusion search must
    // not touch them, so it gets its own dummies.
    std::vector<int> sing_dummy_ints;
    std::vector<Move> sing_dummy_moves;
    RootScore sing_dummy_entry;

    // Leaky capture-chain density (for the capture-chain LMR guard): rise on a capture into this node,
    // decay on a quiet move so a forcing sequence keeps its score across the odd quiet interruption.
    g_captureChain[cur_depth] = last_move_was_capture ? g_captureChain[cur_depth - 1] + 1 : std::max(0, g_captureChain[cur_depth - 1] - 1);

    // RAW (uncorrected) node-entry static eval, hoisted to function scope so the corrhist update at node
    // exit can reuse it. The node-entry eval is computed inside the non-root branch below, whose scope ends
    // before the update site; node entry and node exit are the same position, so the value stays valid.
    int rfp_raw_eval = NO_STATIC_EVAL;

    /* if (depth_limit >= 24) {
        std::cout << "EE: " << std::endl;
    } */

    /* if (num_iterations % DECAY_INTERVAL == 0)
        decayHistoryHeuristics();

    if ((num_iterations % (DECAY_INTERVAL * 32)) == 0)
        decayCounterMoveHeuristics(); */

    if (cur_depth >= depth_limit)
    {

        if (USE_Q_SEARCH /* && depth_limit >= 6 */)
        {
            if (use_q_precautions.load(std::memory_order_relaxed))
            {
                if (depth_limit >= 6)
                {
                    int result = get_q_search_eval(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, previousMove, num_iterations, false);
                    return result;
                }
            }
            else
            {
                int result = get_q_search_eval(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, previousMove, num_iterations, false);
                return result;
            }

            /* int result = qSearch(alpha, beta, cur_depth, 0, t0, state_history, position_count, zobrist, previousMove, num_iterations, false);

            int num_plies = state_history.size();
            int max_cache_size;
            // Code segment to control cache size
            if(num_plies < 30){
                max_cache_size = 2000000;
            }else if(num_plies < 50){
                max_cache_size = 4000000;
            }else if(num_plies < 75){
                max_cache_size = 8000000;
            }else{
                max_cache_size = 16000000;
            }

            TTFlag flag;
            if (result <= alpha)
                flag = TTFlag::UPPERBOUND;
            else if (result >= beta)
                flag = TTFlag::LOWERBOUND;
            else
                flag = TTFlag::EXACT;

            addToQCache(zobrist, max_cache_size * Config::ACTIVE->cache_size_multiplier, QCacheEntry(result,flag), current_state.castling_rights, current_state.ep_square);
            addToQCache(zobrist, max_cache_size * Config::ACTIVE->cache_size_multiplier, result, current_state.castling_rights, current_state.ep_square);
            if(current_state.occupied == 3539934878248206336 && current_state.queens == 0){
            //if (depth_limit >= 11){
                std::cout << "EVAL- min: " << " "
                << result << " "
                << " | " << relevant_pin_exists(state_history, false) << " | " << depth_limit
                << std::endl;

                std::cout << "EVAL PREV IN MIN: " << "(" << ((previousMove.from_square & 7) + 1) << ","
                << ((previousMove.from_square >> 3) + 1) << ") -> ("
                << ((previousMove.to_square & 7) + 1) << ","
                << ((previousMove.to_square >> 3) + 1) << ") " << depth_limit
                << std::endl;
            //}
            } */
            // return result;
        }
        int result = get_board_evaluation(state_history, zobrist, num_iterations);
        if (current_state.occupied == 3539934878248206336 && current_state.queens == 0)
        {
            // if (depth_limit >= 11){
            std::cout << "EVAL- min: " << " "
                      << result << " "
                      << " | " << relevant_pin_exists(state_history, false) << " | " << depth_limit
                      << std::endl;

            std::cout << "EVAL PREV IN MIN: " << "(" << ((previousMove.from_square & 7) + 1) << ","
                      << ((previousMove.from_square >> 3) + 1) << ") -> ("
                      << ((previousMove.to_square & 7) + 1) << ","
                      << ((previousMove.to_square >> 3) + 1) << ") " << depth_limit
                      << std::endl;
            //}
        }
        return result;
    }

    increment_node_count_with_decay(num_iterations);

    uint64_t cur_hash = zobrist;

    int lowest_score = 9999999 - static_cast<int>(state_history.size());
    int score = lowest_score;
    int beta_orig = beta;
    int alpha_orig = alpha;

    Move best_move;

    bool all_moves_pruned = true;
    Move best_futility_move;
    bool using_tt = false;
    bool using_fp = false;
    bool is_exact_hit = false;
    int best_early_eval = 9999999 - static_cast<int>(state_history.size());

    /*
    int razor_threshold;

    if (depth_limit  == 3) {
        razor_threshold = std::max(static_cast<int>(2000 * std::pow(0.75, depth_limit - 4)), 200);
    } else {
        razor_threshold = std::max(static_cast<int>(1500 * std::pow(0.75, depth_limit - 4)), 50);
    }
    */
    /* if (create_fen(current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks,
                                 current_state.queens, current_state.kings, current_state.occupied, current_state.occupied_colour[true],
                                 current_state.occupied_colour[false], current_state.promoted, current_state.castling_rights,
                                 current_state.ep_square, current_state.turn) == "8/8/3R3P/4P1P1/5PK1/8/2k5/2q1b3 b - - 0 1"){
                                     std::cout << "BBB" << std::endl;

     } */

    if (cur_depth == 1)
    {
        if (is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, current_state) || fifty_move_draw(current_state))
        {
            ++g_draw_empty_ply1_min;
            // alpha_beta indexes scores[i].second_moves for every root move with no bounds or emptiness
            // guard, so this early return must not leave the ply-1 list empty. Carry the incoming list
            // through; regenerate only when it is itself empty, which pre_minimizer's own draw return can
            // produce. Masked today because the draw re-fires identically next iteration, but a persisted
            // root table would carry the empty entry into a position where the draw no longer holds.
            if (!second_level_moves_list.empty())
                out_entry.second_moves = second_level_moves_list;
            else
                out_entry.second_moves = buildMoveListFromReordered(state_history, zobrist, cur_depth, previousMove);
            is_draw = true;
            return 0;
        }
        std::vector<int> cur_second_level_preliminary_scores;
        cur_second_level_preliminary_scores.reserve(64);

        ascending_sort(second_level_preliminary_scores, second_level_moves_list);
        out_entry.second_moves = second_level_moves_list;
        bool currently_in_check = is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops, current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]);

        // Node-level cuts at the reply node of a root move searched with a null window (PLY1_NODE_PRUNE): bit 2 the
        // interior's reverse futility, bit 1 its null move, with the same gates and reductions. A root move whose reply node
        // cuts here is dismissed without searching its refutation, the way the giants' ply-1 cut nodes dismiss late root
        // moves. Default 0 = byte-identical. Every return here leaves the carried reply list in out_entry.
        if (Config::PLY1_NODE_PRUNE && (beta - alpha) == 1 && !currently_in_check && alpha > -9000000 && alpha < 9000000)
        {
            const int rem = depth_limit - cur_depth;
            const bool want_rfp = (Config::PLY1_NODE_PRUNE & 2) && Config::ENABLE_RFP && rem >= Config::RFP_MIN_DEPTH && rem <= Config::RFP_MAX_DEPTH;
            const bool want_null = (Config::PLY1_NODE_PRUNE & 1) && Config::ENABLE_NULLMOVE && depth_limit >= 5 && !last_move_was_capture &&
                                   !last_move_was_null_move && !isUnsafeForNullMovePruning(current_state);
            int p1_eval = NO_STATIC_EVAL;
            if (want_rfp || (want_null && Config::ENABLE_NULL_EVAL_GATE))
            {
                p1_eval = eval_by_mode(Config::RFP_EVAL_MODE, state_history, zobrist, num_iterations);
                if (Config::ENABLE_CORR_HIST)
                    p1_eval += corrhist_correction(current_state, 0);
                if (Config::CORR2)
                    p1_eval += corr2_root(current_state, 0);
            }
            if (want_rfp && p1_eval + Config::RFP_MARGIN * rem <= alpha)
            {
                ++g_ply1_rfp_cuts;
                if (Config::RFP_RETURN_BLEND > 0)
                    return (Config::RFP_RETURN_BLEND * alpha + (100 - Config::RFP_RETURN_BLEND) * p1_eval) / 100;
                return p1_eval;
            }
            if (want_null && (!Config::ENABLE_NULL_EVAL_GATE || p1_eval <= alpha))
            {
                ++g_ply1_null_tries;
                const LazyPly lazy_keep = g_lazy_ply[state_history.size() & 2047];
#ifdef LAZY_PROBE
                const LzPly lz_keep = g_lz_ply[state_history.size() & 2047];
#endif
                state_history.back().turn = !state_history.back().turn;
                const int cur_ep_square = state_history.back().ep_square;
                state_history.back().ep_square = -1;
                updateZobristHashForNullMove(zobrist);

                int reduced_depth = depth_reduction(depth_limit) - Config::NULLMOVE_EXTRA;
                if (depth_limit >= 10)
                    reduced_depth -= 1;
                if (Config::ENABLE_NULLMOVE_EVAL_R && p1_eval != NO_STATIC_EVAL)
                {
                    const int extra_R = std::min((alpha - p1_eval) / Config::NULLMOVE_R_DIV, Config::NULLMOVE_R_CAP);
                    if (extra_R > 0)
                        reduced_depth -= extra_R;
                }
                if (Config::NULLMOVE_PROGRESSIVE)
                {
                    const int base_depth = depth_limit - g_check_extensions;
                    if (base_depth >= 12)
                        reduced_depth -= 1;
                    if (base_depth >= 14)
                        reduced_depth -= 1;
                }

                int null_move_score = 0;
                bool null_from_tt = false;
                TTEntry *entry = accessSearchEvalCache(zobrist, state_history.back().castling_rights, state_history.back().ep_square);
                if (entry != nullptr && entry->depth >= (reduced_depth - cur_depth) && entry->flag == TTFlag::EXACT)
                {
                    null_move_score = tt_score_from_entry(entry->score, static_cast<int>(state_history.size()));
                    null_from_tt = true;
                    increment_node_count_with_decay(num_iterations);
                }
                if (!null_from_tt)
                {
                    Move dummyMove;
                    if (Config::ENABLE_CONT_HIST_2PLY && cur_depth < MAX_PLY)
                        g_searchStack[cur_depth] = dummyMove;
                    null_move_score = Config::SEARCH_ARM
                                          ? sv2::negamax<true>(cur_depth + 1, reduced_depth, alpha, alpha + 1, t0, state_history, position_count, zobrist, dummyMove, num_iterations, false, true, true)
                                          : maximizer(cur_depth + 1, reduced_depth, alpha, alpha + 1, t0, state_history, position_count, zobrist, dummyMove, num_iterations, false, true, true);
                }

                state_history.back().turn = !state_history.back().turn;
                state_history.back().ep_square = cur_ep_square;
                zobrist = cur_hash;
                if (Config::LAZY_V2_KEEP)
                    g_lazy_ply[state_history.size() & 2047] = lazy_keep;
#ifdef LAZY_PROBE
                if (Config::LAZY_V2_KEEP)
                    g_lz_ply[state_history.size() & 2047] = lz_keep;
#endif
                if (time_up.load(std::memory_order_relaxed))
                    return 0;
                if (null_move_score <= alpha)
                {
                    ++g_ply1_null_cuts;
                    if (Config::ENABLE_NULL_MATE_CLAMP && null_move_score <= -9000000)
                        return alpha;
                    return null_move_score;
                }
            }
        }

        MalusList malus_quiets, malus_captures; // history-gravity malus lists (empty = no cost when gravity off)
        std::vector<Move> &searched_quiets = malus_quiets.v, &searched_captures = malus_captures.v;
        for (size_t i = 0; i < second_level_moves_list.size(); ++i)
        {
            Move &move = second_level_moves_list[i];
            // DEBUG: this is the crash site — a corrupt second_level_moves_list (lost correspondence
            // with the parent moves_list upstream) feeds an illegal move into make_move/update_state.
            // When CHESS_DEBUG_INVARIANTS=1, log it and skip instead of throwing, so the run finishes.
            if (dbg_bad_move("minimizer", (int)i, move, current_state))
                continue;
            using_tt = false;
            using_fp = false;
            is_exact_hit = false;
            /*
            // Razoring
            if (i < second_level_preliminary_scores.size()) {
                if ((second_level_preliminary_scores[i] - beta > razor_threshold)) {
                    continue;
                }
            }
            */

            bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

            // Acquire the zobrist hash for the new position if the given move was made
            bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

            updateZobristHashForMove(
                zobrist,
                move.from_square,
                move.to_square,
                capture_move,
                current_state.pawns,
                current_state.knights,
                current_state.bishops,
                current_state.rooks,
                current_state.queens,
                current_state.kings,
                current_state.occupied_colour[true],
                current_state.occupied_colour[false],
                move.promotion);

            make_move(state_history, position_count, move, zobrist, capture_move);
            g_best_mated = lowest_score >= 9000000;
            // SEARCH_ARM=1: search v2 scores the move, in the minimizer's frame.
            if (Config::SEARCH_ARM)
                sv2::g_mate_threat = false;   // this node runs no v2 null search, so it carries no mate threat (SV2_NULL_THREAT)
            if (Config::SEARCH_ARM)
                score = -sv2::score_move<false>(-beta, -alpha, -beta_orig, -alpha_orig, (int)i, cur_depth, depth_limit, capture_move, currently_in_check, move, previousMove,
                                                position_count, zobrist, t0, state_history, current_state, using_fp, num_iterations, is_in_null_search);
            else
                score = get_score_for_minimizer(alpha, beta, alpha_orig, beta_orig, i, cur_depth, depth_limit, capture_move, currently_in_check, move, previousMove, last_move_was_capture,
                                                position_count, zobrist, t0, state_history, current_state, using_fp, num_iterations, is_in_null_search, is_exact_hit);
            if (Config::ENABLE_HISTORY_MALUS || Config::ENABLE_CUTCAL_LOG || Config::ENABLE_QCUT)
                (capture_move ? searched_captures : searched_quiets).push_back(move);

            unmake_move(state_history, position_count, zobrist);
            if (current_state.occupied == 10658118197365045909 && current_state.queens == 144119586122366976)
            {
                // if (depth_limit >= 11){
                std::cout << "BBBB- min 0: " << i << " "
                          << score << " "
                          << "(" << ((move.from_square & 7) + 1) << ","
                          << ((move.from_square >> 3) + 1) << ") -> ("
                          << ((move.to_square & 7) + 1) << ","
                          << ((move.to_square >> 3) + 1) << ") " << using_tt << " | " << relevant_pin_exists(state_history, false) << " | " << depth_limit
                          << std::endl;
                //}
            }
            if (time_up.load(std::memory_order_relaxed))
                return 0;

            zobrist = cur_hash;
            cur_second_level_preliminary_scores.push_back(score);

            if (score < lowest_score)
            {
                lowest_score = score;
                best_move = move;

                // Update the PV on a move that is not a fail-low in this minimizer's own frame: below beta, in-window or a
                // cutoff (SF's rule; PV_FIX bit PV_FIX_SIDES, S2-18). Today: above alpha, i.e. every improving move that is not a
                // cutoff, the fail-lows included.
                PVCNT_MIN(score > alpha && score >= beta && !is_exact_hit, score <= alpha && !is_exact_hit);
                if (((Config::PV_FIX & Config::PV_FIX_SIDES) ? score < beta : score > alpha) && !is_exact_hit)
                    updatePV(move, cur_depth);
            }

            beta = std::min(beta, lowest_score);

            // Check for a beta cutoff
            if (beta <= alpha)
            {
                ++g_fh_total;
                if (i == 0)
                    ++g_fh_first;
                g_cutoff_histogram[i < 3 ? (int)i : (i < 8 ? 3 : 4)]++;
                if (Config::ENABLE_CUTOFF_CLASS)
                    g_cutoff_class_hist[cutoff_move_class(move, current_state, cur_depth, previousMove)][i < 3 ? (int)i : (i < 8 ? 3 : 4)]++;
                // std::cout <<score << std::endl;
                out_entry.second_scores = cur_second_level_preliminary_scores;

                if (!capture_move)
                {
                    if (Config::ENABLE_CUTCAL_LOG && (depth_limit - cur_depth) >= 2)
                    {
                        Move p2c = (cur_depth >= 2) ? g_searchStack[cur_depth - 2] : Move{};
                        bool tn = current_state.turn;
                        long ssc = cutcal_statscore(move, previousMove, p2c, tn, current_state);
                        cutcal_record(ssc, true);
                        if (ssc >= 0 && ssc < SS_BUCKET_W)
                            g_cutcal.tf_cut[std::min(g_tf_count[tn][move.from_square][move.to_square], 3L)]++;
                        for (const Move &q : searched_quiets)
                        {
                            if (q == move)
                                continue;
                            long ssq = cutcal_statscore(q, previousMove, p2c, tn, current_state);
                            cutcal_record(ssq, false);
                            if (ssq >= 0 && ssq < SS_BUCKET_W)
                                g_cutcal.tf_fail[std::min(g_tf_count[tn][q.from_square][q.to_square], 3L)]++;
                            g_tf_count[tn][q.from_square][q.to_square]++;
                        }
                    }
                    storeKillerMove(cur_depth, move);
                    counterMoves[previousMove.from_square][previousMove.to_square] = move;
                    int b = hist_bonus(depth_limit - cur_depth);
                    if (Config::ENABLE_QCUT)
                    {
                        qcut_update(g_qcut[current_state.turn][move.from_square][move.to_square], b, Config::QCUT_MAX);
                        for (const Move &q : searched_quiets)
                            if (!(q == move))
                                qcut_update(g_qcut[current_state.turn][q.from_square][q.to_square], -b / Config::QCUT_MALUS_DIV, Config::QCUT_MAX);
                    }
                    Move p2 = (cur_depth >= 2) ? g_searchStack[cur_depth - 2] : Move{};
                    bool p2v = Config::ENABLE_CONT_HIST_2PLY && p2.from_square != p2.to_square;
                    if (Config::ENABLE_HISTORY_SATURATION)
                    {
                        hist_update(historyHeuristics[current_state.turn][move.from_square][move.to_square], b);
                        hist_update(cmh_ref(current_state.turn, previousMove, move, current_state), b);
                        if (p2v)
                            hist_update(ch2_ref(current_state.turn, p2, move, current_state), b / Config::CONT2_GRAVITY_DIV);
                        if (Config::ENABLE_PIECE_CONTHIST)
                            hist_update(pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(move, current_state)], b);
                    }
                    else
                    {
                        historyHeuristics[current_state.turn][move.from_square][move.to_square] += b;
                        cmh_ref(current_state.turn, previousMove, move, current_state) += 4 * b;
                        if (p2v)
                            ch2_ref(current_state.turn, p2, move, current_state) += 4 * b;
                        if (Config::ENABLE_PIECE_CONTHIST)
                            pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(move, current_state)] += 4 * b;
                    }
                    threat_hist_on_cutoff(current_state, move, searched_quiets, b, Config::ENABLE_HISTORY_SATURATION, Config::MALUS_DIV, Config::ENABLE_HISTORY_MALUS);
                    if (Config::ENABLE_HISTORY_MALUS)
                    {
                        for (const Move &q : searched_quiets)
                        {
                            if (q == move)
                                continue;
                            if (Config::ENABLE_HISTORY_SATURATION)
                            {
                                hist_update(historyHeuristics[current_state.turn][q.from_square][q.to_square], -b / Config::MALUS_DIV);
                                hist_update(cmh_ref(current_state.turn, previousMove, q, current_state), -b / Config::MALUS_DIV);
                                if (p2v)
                                    hist_update(ch2_ref(current_state.turn, p2, q, current_state), -b / Config::CONT2_GRAVITY_DIV / Config::MALUS_DIV);
                                if (Config::ENABLE_PIECE_CONTHIST)
                                    hist_update(pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(q, current_state)], -b / Config::MALUS_DIV);
                            }
                            else
                            {
                                historyHeuristics[current_state.turn][q.from_square][q.to_square] -= b / Config::MALUS_DIV;
                                cmh_ref(current_state.turn, previousMove, q, current_state) -= 4 * b / Config::MALUS_DIV;
                                if (p2v)
                                    ch2_ref(current_state.turn, p2, q, current_state) -= 4 * b / Config::MALUS_DIV;
                                if (Config::ENABLE_PIECE_CONTHIST)
                                    pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(q, current_state)] -= 4 * b / Config::MALUS_DIV;
                            }
                        }
                    }
                }
                else if (Config::ENABLE_CAPTURE_HIST)
                {
                    int b = hist_bonus(depth_limit - cur_depth);
                    if (Config::ENABLE_HISTORY_SATURATION)
                        hist_update(capture_hist_ref(current_state.turn, move.from_square, move.to_square, current_state), b);
                    else
                        capture_hist_ref(current_state.turn, move.from_square, move.to_square, current_state) += b;
                    if (Config::ENABLE_HISTORY_MALUS)
                    {
                        for (const Move &q : searched_captures)
                        {
                            if (q == move)
                                continue;
                            if (Config::ENABLE_HISTORY_SATURATION)
                                hist_update(capture_hist_ref(current_state.turn, q.from_square, q.to_square, current_state), -b / Config::MALUS_DIV);
                            else
                                capture_hist_ref(current_state.turn, q.from_square, q.to_square, current_state) -= b / Config::MALUS_DIV;
                        }
                    }
                }
                return lowest_score;
            }
        }

        // Check if no moves are available, inidicating a game ending move was made previously
        if (lowest_score == 9999999 - static_cast<int>(state_history.size()))
        {

            out_entry.second_scores = cur_second_level_preliminary_scores;

            if (is_checkmate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns,
                             current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
            {
                return 9999999 - static_cast<int>(state_history.size());
            }
            else if (is_stalemate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns,
                                  current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
            {
                return 0;
            }
            else if (all_moves_pruned)
            {
                /* if (score > alpha)
                    updatePV(best_futility_move, cur_depth); */
                return best_early_eval;
            }
        }
        out_entry.second_scores = cur_second_level_preliminary_scores;
    }
    else
    {
        bool currently_in_check = is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops, current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]);
        if (Config::ENABLE_IMPROVING && cur_depth < MAX_PLY)
            g_evalStack[cur_depth] = (!currently_in_check && (depth_limit - cur_depth) <= Config::IMPROVING_EVAL_WINDOW)
                                         ? static_eval_for_improving(state_history, zobrist)
                                         : NO_STATIC_EVAL;
        // Node-entry static eval, shared by RFP and the null-move eval gate (computed only when needed).
        // rfp_raw_eval keeps the UNCORRECTED value: the corrhist update at node exit trains the residual
        // against the raw eval, and node exit is the SAME position as node entry, so holding the raw value
        // here lets that site reuse it instead of calling eval_by_mode a second time.
        int rfp_static_eval = NO_STATIC_EVAL;
        bool rfp_want_eval = !currently_in_check &&
                             ((Config::ENABLE_RFP && (beta - alpha) == 1 &&
                               (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH) ||
                              Config::ENABLE_NULL_EVAL_GATE);
        if (rfp_want_eval)
        {
            // Lazy eval (LAZY_V2 bit 2): only when the reverse-futility prune below is checked; it returns at once on the value.
            const bool lazy_rfp = (Config::LAZY_V2 & 2) && Config::ENABLE_RFP && (beta - alpha) == 1 && alpha > -9000000 && alpha < 9000000 &&
                                  (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH;
            // The corrections are read before the eval, so a lazy exit is decided on the corrected value (see lazy_request).
            // The eval does not touch the correction tables, so the values are the same as read after it.
            const int corr_ch = Config::ENABLE_CORR_HIST ? corrhist_correction(current_state, 0) : 0;
            const int corr_c2 = Config::CORR2 ? corr2_root(current_state, 0) : 0;
            if (lazy_rfp)
                lazy_request(false, alpha - Config::RFP_MARGIN * (depth_limit - cur_depth) - corr_ch - corr_c2, LAZY_SITE_RFP);
            LAZY_SITE(LZ_RFP, alpha, beta, depth_limit - cur_depth, Config::RFP_MARGIN * (depth_limit - cur_depth), false);
            rfp_static_eval = eval_by_mode(Config::RFP_EVAL_MODE, state_history, zobrist, num_iterations);
            LAZY_SITE_END();
            if (lazy_rfp)
                lazy_request_end();
            rfp_raw_eval = rfp_static_eval;
            rfp_static_eval += corr_ch;
            if (Config::CORR2)
            {
                rfp_static_eval += corr_c2;
                const int rfp_bound = alpha - Config::RFP_MARGIN * (depth_limit - cur_depth);
                ++g_corr2_rfp_seen;
                g_corr2_rfp_flips += (rfp_raw_eval <= rfp_bound) != (rfp_static_eval <= rfp_bound);
            }
            if (lazy_rfp && g_lazy_fired && rfp_static_eval + Config::RFP_MARGIN * (depth_limit - cur_depth) > alpha)
                ++g_lazy_nocut;
        }

        // Reverse futility (static null): so far below alpha a quiet move is assumed to hold.
        if (Config::ENABLE_RFP && rfp_static_eval != NO_STATIC_EVAL &&
            (beta - alpha) == 1 && alpha > -9000000 && alpha < 9000000 &&
            (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH &&
            rfp_static_eval + Config::RFP_MARGIN * (depth_limit - cur_depth) <= alpha)
        {
            if (Config::ENABLE_PRUNE_LOG)
                log_prune_fire("RFP_MIN", current_state, alpha, beta, depth_limit - cur_depth, rfp_static_eval,
                               cheap_eval(current_state.pawns, current_state.knights, current_state.bishops,
                                          current_state.rooks, current_state.queens, current_state.kings,
                                          current_state.occupied_colour[true], current_state.occupied_colour[false]));
            // Pull the returned score toward the bound rather than trusting the unverified static eval (SF16+).
            if (Config::RFP_RETURN_BLEND > 0)
                return (Config::RFP_RETURN_BLEND * alpha + (100 - Config::RFP_RETURN_BLEND) * rfp_static_eval) / 100;
            return rfp_static_eval;
        }

        // Null Move Pruning
        if (Config::ENABLE_NULLMOVE && cur_depth >= Config::NULLMOVE_CURDEPTH_MINI && depth_limit >= 5 && !last_move_was_capture && !last_move_was_null_move && !currently_in_check && !isUnsafeForNullMovePruning(current_state) && (!Config::ENABLE_NULL_EVAL_GATE || rfp_static_eval <= alpha))
        {
            // Lazy eval (LAZY_V2_KEEP): the null search reuses this history slot, so keep this node's record and put it back.
            const LazyPly lazy_keep = g_lazy_ply[state_history.size() & 2047];
#ifdef LAZY_PROBE
            const LzPly lz_keep = g_lz_ply[state_history.size() & 2047];
#endif
            state_history.back().turn = !state_history.back().turn;

            int cur_ep_square = state_history.back().ep_square;
            state_history.back().ep_square = -1;
            updateZobristHashForNullMove(zobrist);

            int reduced_depth = depth_reduction(depth_limit);
            reduced_depth -= Config::NULLMOVE_EXTRA;

            if (depth_limit >= 10)
                reduced_depth -= 1;
            // Eval-scaled null reduction (LOW side): the further the pre-null static eval sits BELOW alpha,
            // the more confidently the null holds -> reduce more. Only when the static eval is already valid.
            if (Config::ENABLE_NULLMOVE_EVAL_R && rfp_static_eval != NO_STATIC_EVAL)
            {
                int extra_R = std::min((alpha - rfp_static_eval) / Config::NULLMOVE_R_DIV, Config::NULLMOVE_R_CAP);
                if (extra_R > 0)
                    reduced_depth -= extra_R;
            }
            if (Config::NULLMOVE_PROGRESSIVE)
            {
                // Gate on the genuine iteration depth, not the check-extension-inflated depth_limit, so the
                // extra reduction only fires when the search is really at depth >=12 (not on shallow lines
                // that a check extension pushed there). g_check_extensions = active extensions on this path.
                int base_depth = depth_limit - g_check_extensions;
                if (base_depth >= 12)
                    reduced_depth -= 1;
                if (base_depth >= 14)
                    reduced_depth -= 1;
            }

            /* if ((reduced_depth <= cur_depth + 1) && relevant_pin_exists(state_history, false)){
                reduced_depth = cur_depth + 2;
            }
            reduced_depth = std::min(depth_limit,reduced_depth); */
            // reduced_depth = std::max(2,reduced_depth);
            TTEntry *entry = accessSearchEvalCache(zobrist, state_history.back().castling_rights, state_history.back().ep_square);

            int null_move_score;
            if (entry != nullptr)
            {
                // TTEntry entry = entry_opt.value();
                if (entry->depth >= (reduced_depth - cur_depth))
                {
                    if (entry->flag == TTFlag::EXACT)
                    {
                        null_move_score = tt_score_from_entry(entry->score, static_cast<int>(state_history.size()));
                        using_tt = true;
                        increment_node_count_with_decay(num_iterations);
                    }
                    // use_tt_entry(entry, score, using_tt, alpha, alpha + 1, num_iterations, true);
                }
            }
            if (!using_tt)
            {
                Move dummyMove;
                if (Config::ENABLE_CONT_HIST_2PLY && cur_depth < MAX_PLY)
                    g_searchStack[cur_depth] = dummyMove; // null move breaks the 2-ply continuation chain
                null_move_score = maximizer(cur_depth + 1, reduced_depth, alpha, alpha + 1, t0, state_history, position_count, zobrist, dummyMove, num_iterations, false, true, true);
            }

            /* if(current_state.occupied == 3539934878248206336 && current_state.queens == 0){
            //if (depth_limit >= 11){
                std::cout << "NULL MOVE- min: " << " "
                << null_move_score << " "
                << using_tt << " | " << relevant_pin_exists(state_history, false) << " | " << depth_limit
                << std::endl;

                std::cout << "NULL PREV IN MIN: " << "(" << ((previousMove.from_square & 7) + 1) << ","
                << ((previousMove.from_square >> 3) + 1) << ") -> ("
                << ((previousMove.to_square & 7) + 1) << ","
                << ((previousMove.to_square >> 3) + 1) << ") " << depth_limit
                << std::endl;
            //}
            } */

            state_history.back().turn = !state_history.back().turn;
            state_history.back().ep_square = cur_ep_square;
            zobrist = cur_hash;
            if (Config::LAZY_V2_KEEP)
                g_lazy_ply[state_history.size() & 2047] = lazy_keep;
#ifdef LAZY_PROBE
            if (Config::LAZY_V2_KEEP)
                g_lz_ply[state_history.size() & 2047] = lz_keep;
#endif

            if (null_move_score <= alpha)
            {
                if (Config::ENABLE_QUIET_PROBE && null_move_score <= -9000000) { ++g_null_unproven_mate; if (cur_depth <= 2) ++g_null_unproven_mate_root; }
                if (Config::ENABLE_NULL_MATE_CLAMP && null_move_score <= -9000000) return alpha; // unproven mate -> bound
                return null_move_score; // fail-high cutoff
            }
        }

        // IIR: reduce this node's search depth by 1 when it has no cached ordering evidence (movegen-cache
        // miss = first visit) and depth to spare, so the shallow pass seeds a good first move for the
        // re-search. Off => byte-identical.
        if (Config::ENABLE_IIR && !currently_in_check && (depth_limit - cur_depth) >= Config::IIR_MIN_DEPTH && !moveGenCacheHasMoves(zobrist, current_state.castling_rights, current_state.ep_square))
            depth_limit -= 1;

        std::vector<Move> &moves_list = buildMoveListFromReordered(state_history, zobrist, cur_depth, previousMove);
        MalusList malus_quiets, malus_captures; // history-gravity malus lists (empty = no cost when gravity off)
        std::vector<Move> &searched_quiets = malus_quiets.v, &searched_captures = malus_captures.v;

        // OTV needs the node's OWN static eval as the phantom reference. Compute it once here, at the node
        // position before any child move is made, when OTV is eligible and RFP/null-gate did not already.
        // Gated on ENABLE_OTV, so the default build computes no extra eval and stays byte-identical.
        if (Config::ENABLE_OTV && rfp_static_eval == NO_STATIC_EVAL && !g_in_verify && !currently_in_check &&
            (!Config::OTV_PV_ONLY || (beta - alpha) > 1) &&
            (depth_limit - cur_depth) >= Config::OTV_MIN_REMAINING)
            rfp_static_eval = eval_by_mode(Config::RFP_EVAL_MODE, state_history, zobrist, num_iterations);

        // ProbCut: at a non-PV node with depth to spare, a shallow null-window search a margin BELOW alpha
        // on the strong captures/promos confirms the position is losing enough to skip the full-depth search.
        // Self-verifying (the child re-searches), so it holds despite an imperfect static eval. Minimizing
        // side wants the score LOW -> push the window DOWN: a confirmed fail-low past alpha-PROBCUT_MARGIN
        // means the true score is at most alpha, so we can cut here.
        if (Config::ENABLE_PROBCUT && !g_in_verify && !currently_in_check && (beta - alpha) == 1 &&
            (depth_limit - cur_depth) >= Config::PROBCUT_MIN_DEPTH &&
            alpha > -9000000 && alpha < 9000000 && beta > -9000000 && beta < 9000000)
        {
            int probcut_alpha = alpha - Config::PROBCUT_MARGIN;
            int probcut_tried = 0;
            for (size_t i = 0; i < moves_list.size() && probcut_tried < Config::PROBCUT_CANDIDATES; ++i)
            {
                Move &move = moves_list[i];
                bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
                bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);
                if (!(capture_move || move.promotion != 1))
                    continue;
                if (see(move.to_square, current_state.turn, current_state) < 0)
                    continue;
                ++probcut_tried;

                updateZobristHashForMove(zobrist, move.from_square, move.to_square, capture_move,
                                         current_state.pawns, current_state.knights, current_state.bishops,
                                         current_state.rooks, current_state.queens, current_state.kings,
                                         current_state.occupied_colour[true], current_state.occupied_colour[false], move.promotion);
                make_move(state_history, position_count, move, zobrist, capture_move);
                bool prev_no_store = g_no_tt_store;
                if (Config::ENABLE_PROBCUT_NO_TT_STORE)
                    g_no_tt_store = true;
                int probcut_score = maximizer(cur_depth + 1, depth_limit - Config::PROBCUT_DEPTH_REDUCTION, probcut_alpha, probcut_alpha + 1, t0,
                                              state_history, position_count, zobrist, move,
                                              num_iterations, capture_move, false, is_in_null_search);
                g_no_tt_store = prev_no_store;
                unmake_move(state_history, position_count, zobrist);
                zobrist = cur_hash;

                if (time_up.load(std::memory_order_relaxed))
                    return 0;

                if (probcut_score <= probcut_alpha && probcut_score > -9000000)
                    return probcut_score;
            }
        }

        // Singular node-entry probe (read-only): the TT-move to verify + its value/depth/bound. excluding =
        // we are inside an exclusion re-search of THIS node (skip the tested move + don't re-fire singular).
        bool excluding = Config::ENABLE_SINGULAR && (g_excluded_move[cur_depth].from_square != g_excluded_move[cur_depth].to_square);
        Move ttMove;
        int ttScore = 0, ttDepth = -1;
        TTFlag ttFlag = TTFlag::EXACT;
        bool haveTT = false;
        if (Config::ENABLE_SINGULAR && !excluding)
        {
            TTEntry *nodeTT = accessSearchEvalCache(zobrist, current_state.castling_rights, current_state.ep_square);
            if (nodeTT != nullptr)
            {
                ttMove = nodeTT->move;
                ttScore = tt_score_from_entry(nodeTT->score, static_cast<int>(state_history.size()));
                ttDepth = nodeTT->depth;
                ttFlag = nodeTT->flag;
                haveTT = true;
            }
            if (haveTT && ttMove.from_square != ttMove.to_square)
                ++g_sing_eligible;
        }

        MG_COUNT(++g_mg_seen_nodes);
        // Killers are refutations of THIS node's position, so a child ply's slots must not still hold a
        // sibling subtree's. Ours are cleared only at search start, so a killer can survive across
        // unrelated siblings and dilute the marker `guard_killer` keys on (AUC 0.750 pre-ship). Caissa
        // clears ply+1 at every node entry; this is that.
        if (Config::ENABLE_KILLER_CHILD_CLEAR && cur_depth + 1 < MAX_PLY)
        {
            killerMoves[cur_depth + 1][0] = Move{};
            killerMoves[cur_depth + 1][1] = Move{};
        }
        for (size_t i = 0; i < moves_list.size(); ++i)
        {
            MG_COUNT(++g_mg_seen_moves);
            Move &move = moves_list[i];
            if (excluding && move == g_excluded_move[cur_depth])
                continue;
            using_tt = false;
            using_fp = false;
            is_exact_hit = false;
            /* if(current_state.occupied == 10497113652010869597 && current_state.queens == 1125899906842632){
            //if (depth_limit >= 11){
                std::cout << "AAAA- min: "<< i << " "
                << score << " "
                << "(" << ((move.from_square & 7) + 1) << ","
                << ((move.from_square >> 3) + 1) << ") -> ("
                << ((move.to_square & 7) + 1) << ","
                << ((move.to_square >> 3) + 1) << ") " << beta << " | " << relevant_pin_exists(state_history, false) << " | " << depth_limit
                << std::endl;
            //}
            }   */
            bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

            // Acquire the zobrist hash for the new position if the given move was made
            bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

            // Singular extension (min side): if this is the TT-move (a fail-low UPPERBOUND) and a shallow
            // exclusion search of the OTHER moves cannot reach ttScore + margin (stay as low), the move is
            // uniquely good -> extend it one ply. The exclusion re-searches THIS node (same cur_depth, half
            // depth, null window at sb) with the move skipped via g_excluded_move; child-store => no TT poison.
            int singular_extra = 0;
            if (Config::ENABLE_SINGULAR && !excluding && haveTT && !currently_in_check && move == ttMove &&
                ttMove.from_square != ttMove.to_square && (depth_limit - cur_depth) >= Config::SINGULAR_MIN_DEPTH &&
                ttDepth >= (depth_limit - cur_depth) - 3 && ttScore > -9000000 && ttScore < 9000000 &&
                ttFlag == TTFlag::UPPERBOUND && g_singular_extensions < Config::SINGULAR_MAX_EXT)
            {
                ++g_sing_gatepass;
                int rem = depth_limit - cur_depth;
                int sb = ttScore + Config::SINGULAR_MARGIN * rem;
                g_excluded_move[cur_depth] = move;
                int v = minimizer(cur_depth, cur_depth + rem / 2, sb, sb + 1, t0, sing_dummy_ints, sing_dummy_moves, sing_dummy_entry, state_history, position_count, zobrist, previousMove, num_iterations, last_move_was_capture, false, is_in_null_search);
                g_excluded_move[cur_depth] = Move();
                if (v > sb)
                {
                    ++g_sing_fire;
                    singular_extra = 1;
                }
            }

            // Assuming `updateZobristHashForMove` is defined elsewhere and works similarly
            updateZobristHashForMove(
                zobrist,
                move.from_square,
                move.to_square,
                capture_move,
                current_state.pawns,
                current_state.knights,
                current_state.bishops,
                current_state.rooks,
                current_state.queens,
                current_state.kings,
                current_state.occupied_colour[true],
                current_state.occupied_colour[false],
                move.promotion);

            make_move(state_history, position_count, move, zobrist, capture_move);
            {
                // Count this singular extension on the path for the duration of its child search so a chain
                // of singular moves is bounded by SINGULAR_MAX_EXT.
                SingularExtensionGuard seg(singular_extra > 0);
                g_best_mated = lowest_score >= 9000000;
                score = get_score_for_minimizer(alpha, beta, alpha_orig, beta_orig, i, cur_depth, depth_limit + singular_extra, capture_move, currently_in_check, move, previousMove, last_move_was_capture,
                                                position_count, zobrist, t0, state_history, current_state, using_fp, num_iterations, is_in_null_search, is_exact_hit);
            }
            // A pruned move comes back as futility (using_fp) or the +9999999 sentinel; real mated scores are never exactly that
            FIXCNT_PRUNE(using_fp || score == 9999999, lowest_score >= 9000000);
            if (Config::ENABLE_HISTORY_MALUS)
                (capture_move ? searched_captures : searched_quiets).push_back(move);

            if (current_state.occupied == 7199354783056128661 && current_state.queens == 144119586122366976)
            {
                // if (depth_limit >= 11){
                std::cout << "BBBB- min 2: " << i << " "
                          << score << " "
                          << "(" << ((move.from_square & 7) + 1) << ","
                          << ((move.from_square >> 3) + 1) << ") -> ("
                          << ((move.to_square & 7) + 1) << ","
                          << ((move.to_square >> 3) + 1) << ") " << using_tt << " | " << relevant_pin_exists(state_history, false) << " | " << using_fp << " | " << depth_limit << " | " << cur_depth
                          << std::endl;

                /* std::cout << "PREV IN MIN: " << "(" << ((previousMove.from_square & 7) + 1) << ","
                << ((previousMove.from_square >> 3) + 1) << ") -> ("
                << ((previousMove.to_square & 7) + 1) << ","
                << ((previousMove.to_square >> 3) + 1) << ") " << depth_limit
                << std::endl; */
                //}
            }
            /*
            if(current_state.occupied == 3539934878248206336 && current_state.queens == 0){
            //if (depth_limit >= 11){
                std::cout << "BBBB- min 2: "<< i << " "
                << score << " "
                << "(" << ((move.from_square & 7) + 1) << ","
                << ((move.from_square >> 3) + 1) << ") -> ("
                << ((move.to_square & 7) + 1) << ","
                << ((move.to_square >> 3) + 1) << ") " << using_tt << " | " << relevant_pin_exists(state_history, false) << " | " << using_fp << " | " << depth_limit << " | " << cur_depth
                << std::endl;

            //}
            }
            if(current_state.occupied == 3539934946665824256 && current_state.queens == 0){
            //if (depth_limit >= 11){
                std::cout << "AAAA- min 4: "<< i << " "
                << score << " "
                << "(" << ((move.from_square & 7) + 1) << ","
                << ((move.from_square >> 3) + 1) << ") -> ("
                << ((move.to_square & 7) + 1) << ","
                << ((move.to_square >> 3) + 1) << ") " << using_tt << " | " << relevant_pin_exists(state_history, false) << " | " << using_fp << " | " << depth_limit << " | " << cur_depth
                << std::endl;

            //}
            } */
            if (using_fp)
            {
                best_early_eval = std::min(best_early_eval, score);
                best_futility_move = move;
                unmake_move(state_history, position_count, zobrist);
                zobrist = cur_hash;
                continue;
            }
            else
            {
                all_moves_pruned = false;
            }

            // Optimism-triggered verification (minimizing node): this child's score is about to be trusted
            // (become the new best / cause the cutoff) and it UNDERSHOOTS the node's own static eval by more
            // than OTV_MARGIN -- the phantom signature here, a score too LOW = the minimizing side is
            // over-optimistic. Re-search the child (still on the board) with reductions off for the first
            // OTV_PLIES plies of its subtree; the existing best-score logic below then runs on the corrected
            // score. Same callee/args as the node's normal full child search, so a fail-high hits the same
            // full-depth re-search chain.
            bool verified_this_move = false;
            if (Config::ENABLE_OTV && !g_in_verify && !verified_this_move &&
                g_verify_count < Config::OTV_PATH_CAP &&
                rfp_static_eval != NO_STATIC_EVAL && score < lowest_score &&
                (!Config::OTV_PV_ONLY || (beta - alpha) > 1) &&
                (depth_limit - cur_depth) >= Config::OTV_MIN_REMAINING &&
                (rfp_static_eval - score) > Config::OTV_MARGIN)
            {
                VerifyGuard vg(cur_depth, Config::OTV_PLIES);
                g_best_mated = lowest_score >= 9000000;
                score = get_score_for_minimizer(alpha, beta, alpha_orig, beta_orig, i, cur_depth, depth_limit, capture_move, currently_in_check, move, previousMove, last_move_was_capture,
                                                position_count, zobrist, t0, state_history, current_state, using_fp, num_iterations, is_in_null_search, is_exact_hit);
                verified_this_move = true;
            }

            unmake_move(state_history, position_count, zobrist);

            if (time_up.load(std::memory_order_relaxed))
                return 0;
            zobrist = cur_hash;

            // lowest_score = std::min(score,lowest_score);
            if (score < lowest_score)
            {

                lowest_score = score;
                best_move = move;

                // Beta improved — update PV
                /* if (score > alpha && !is_in_null_search)
                    updatePV(move, cur_depth); */

                if (score > alpha && !is_in_null_search /* && !is_exact_hit */)
                {
                    updatePV(move, cur_depth);
                }
            }
            beta = std::min(beta, lowest_score);

            // Check for a beta cutoff
            if (beta <= alpha)
            {
                ++g_fh_total;
                if (i == 0)
                    ++g_fh_first;
                g_cutoff_histogram[i < 3 ? (int)i : (i < 8 ? 3 : 4)]++;
                if (Config::ENABLE_CUTOFF_CLASS)
                    g_cutoff_class_hist[cutoff_move_class(move, current_state, cur_depth, previousMove)][i < 3 ? (int)i : (i < 8 ? 3 : 4)]++;
                // Node-local best-move populate (singular's TT-move): stamp this node's cutoff move onto its
                // OWN TT entry (key-verified), so singular can verify/exclude it. Move-only write — touches
                // nothing the search reads until singular or TT-move ordering does, and the SF move-rule in
                // tt_store preserves it against the parent's later child-keyed score store. ENABLE_TT_MOVE
                // shares the store because it is the only other consumer of this field; with both flags off
                // the write never happens = byte-identical.
                // Skip while excluding so a min exclusion re-search doesn't overwrite the node's real TT-move.
                if ((Config::ENABLE_SINGULAR || Config::ENABLE_TT_MOVE) && !excluding)
                {
                    TTEntry *nodeEntry = accessSearchEvalCache(zobrist, current_state.castling_rights, current_state.ep_square);
                    if (nodeEntry != nullptr)
                        nodeEntry->move = move;
                }
                if (i != 0)
                    updateMoveCacheForBetaCutoff(zobrist, current_state.castling_rights, current_state.ep_square, move, moves_list, state_history);

                if (!capture_move)
                {
                    storeKillerMove(cur_depth, move);
                    counterMoves[previousMove.from_square][previousMove.to_square] = move;
                    int b = hist_bonus(depth_limit - cur_depth);
                    Move p2 = (cur_depth >= 2) ? g_searchStack[cur_depth - 2] : Move{};
                    bool p2v = Config::ENABLE_CONT_HIST_2PLY && p2.from_square != p2.to_square;
                    if (Config::ENABLE_HISTORY_SATURATION)
                    {
                        hist_update(historyHeuristics[current_state.turn][move.from_square][move.to_square], b);
                        hist_update(cmh_ref(current_state.turn, previousMove, move, current_state), b);
                        if (p2v)
                            hist_update(ch2_ref(current_state.turn, p2, move, current_state), b / Config::CONT2_GRAVITY_DIV);
                        if (Config::ENABLE_PIECE_CONTHIST)
                            hist_update(pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(move, current_state)], b);
                    }
                    else
                    {
                        historyHeuristics[current_state.turn][move.from_square][move.to_square] += b;
                        cmh_ref(current_state.turn, previousMove, move, current_state) += 4 * b;
                        if (p2v)
                            ch2_ref(current_state.turn, p2, move, current_state) += 4 * b;
                        if (Config::ENABLE_PIECE_CONTHIST)
                            pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(move, current_state)] += 4 * b;
                    }
                    threat_hist_on_cutoff(current_state, move, searched_quiets, b, Config::ENABLE_HISTORY_SATURATION, Config::MALUS_DIV, Config::ENABLE_HISTORY_MALUS);
                    if (Config::ENABLE_HISTORY_MALUS)
                    {
                        for (const Move &q : searched_quiets)
                        {
                            if (q == move)
                                continue;
                            if (Config::ENABLE_HISTORY_SATURATION)
                            {
                                hist_update(historyHeuristics[current_state.turn][q.from_square][q.to_square], -b / Config::MALUS_DIV);
                                hist_update(cmh_ref(current_state.turn, previousMove, q, current_state), -b / Config::MALUS_DIV);
                                if (p2v)
                                    hist_update(ch2_ref(current_state.turn, p2, q, current_state), -b / Config::CONT2_GRAVITY_DIV / Config::MALUS_DIV);
                                if (Config::ENABLE_PIECE_CONTHIST)
                                    hist_update(pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(q, current_state)], -b / Config::MALUS_DIV);
                            }
                            else
                            {
                                historyHeuristics[current_state.turn][q.from_square][q.to_square] -= b / Config::MALUS_DIV;
                                cmh_ref(current_state.turn, previousMove, q, current_state) -= 4 * b / Config::MALUS_DIV;
                                if (p2v)
                                    ch2_ref(current_state.turn, p2, q, current_state) -= 4 * b / Config::MALUS_DIV;
                                if (Config::ENABLE_PIECE_CONTHIST)
                                    pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(q, current_state)] -= 4 * b / Config::MALUS_DIV;
                            }
                        }
                    }
                }
                else if (Config::ENABLE_CAPTURE_HIST)
                {
                    int b = hist_bonus(depth_limit - cur_depth);
                    if (Config::ENABLE_HISTORY_SATURATION)
                        hist_update(capture_hist_ref(current_state.turn, move.from_square, move.to_square, current_state), b);
                    else
                        capture_hist_ref(current_state.turn, move.from_square, move.to_square, current_state) += b;
                    if (Config::ENABLE_HISTORY_MALUS)
                    {
                        for (const Move &q : searched_captures)
                        {
                            if (q == move)
                                continue;
                            if (Config::ENABLE_HISTORY_SATURATION)
                                hist_update(capture_hist_ref(current_state.turn, q.from_square, q.to_square, current_state), -b / Config::MALUS_DIV);
                            else
                                capture_hist_ref(current_state.turn, q.from_square, q.to_square, current_state) -= b / Config::MALUS_DIV;
                        }
                    }
                }

                store_node_tt(zobrist, current_state, state_history, lowest_score, cur_depth, depth_limit, alpha_orig, beta_orig, best_move);
                return lowest_score;
            }
        }

        // Check if no moves are available, inidicating a game ending move was made previously
        if (lowest_score == 9999999 - static_cast<int>(state_history.size()))
        {
            /* if (current_state.occupied == 11089329065645372309){
                    std::cout << "MINIMIZER FROM: " << " SCORE: " << score << " LOWEST SCORE: " << lowest_score << std::endl;
                } */
            if (is_checkmate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns,
                             current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
            {

                return 9999999 - static_cast<int>(state_history.size());
            }
            else if (is_stalemate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns,
                                  current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
            {
                return 0;
            }
            else if (all_moves_pruned)
            {
                /* if (score > alpha)
                    updatePV(best_futility_move, cur_depth); */
                return best_early_eval;
            }
            /* if (current_state.occupied == 197633){
                    std::cout << "MINIMIZER FROM: " << " SCORE: " << score << " LOWEST SCORE: " << lowest_score << std::endl;
                } */
        }
    }
    bool en_passant_move = is_en_passant(best_move.from_square, best_move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
    bool capture_move = is_capture(best_move.from_square, best_move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

    if (!capture_move)
    {
        if (!(Config::HIST_H1 & 1))
            historyHeuristics[current_state.turn][best_move.from_square][best_move.to_square] += (depth_limit - cur_depth);
        else if (lowest_score < beta_in)   // only a best move that improved the bound, through the saturating update
            hist_update(historyHeuristics[current_state.turn][best_move.from_square][best_move.to_square], hist_bonus(depth_limit - cur_depth));
        if ((Config::ENABLE_CORR_HIST || Config::ENABLE_CORRHIST_LOG || Config::CORR2) && std::abs(lowest_score) < 9000000 &&
            !is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops, current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]))
        {
            // Reuse the RAW node-entry eval when this node already computed one (same position, and
            // eval_by_mode is a deterministic function of the position, so the recompute could only ever
            // return the same number). Falls back to a fresh eval on nodes that never needed one.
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
            if (Config::ENABLE_CORR_HIST)
                corrhist_update(current_state, 0, se, lowest_score);
            if (Config::CORR2)
                corr2_update(current_state, 0, se, lowest_score, depth_limit - cur_depth, alpha_orig, beta_orig);
            if (Config::ENABLE_CORRHIST_LOG)
                corrhist_log(current_state, 0, se, lowest_score, depth_limit - cur_depth, alpha_orig, beta_orig);
        }
    }

    store_node_tt(zobrist, current_state, state_history, lowest_score, cur_depth, depth_limit, alpha_orig, beta_orig, best_move);
    return lowest_score;
}

int maximizer(int cur_depth, int depth_limit, int alpha, int beta, const TimePoint &t0, std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count,
              uint64_t zobrist, Move previousMove, int &num_iterations, bool last_move_was_capture, bool last_move_was_null_move, bool is_in_null_search)
{
    // Classify this node for the accuracy map before the window is narrowed by the move loop.
    if (Config::ENABLE_CUTNODE_PROBE)
        note_node_type(cur_depth, alpha, beta);

    BoardState current_state = state_history.back();

    // Leaky capture-chain density (for the capture-chain LMR guard): rise on a capture into this node,
    // decay on a quiet move so a forcing sequence keeps its score across the odd quiet interruption.
    g_captureChain[cur_depth] = last_move_was_capture ? g_captureChain[cur_depth - 1] + 1 : std::max(0, g_captureChain[cur_depth - 1] - 1);

    if (time_up.load(std::memory_order_relaxed))
    {
        return 0;
    }
    else if (Config::NODE_LIMIT > 0 && num_iterations >= Config::NODE_LIMIT)
    {
        time_up.store(true, std::memory_order_relaxed);
        return 0;
    }
    else if (nodes_since_time_check++ >= Config::TIME_CHECK_NODES)
    {
        nodes_since_time_check = 0;

        if (search_clock_expired(t0))   // the hard limit, or TM_ITER_CAP's iteration cap
        {
            time_up.store(true, std::memory_order_relaxed);
        }
    }

    // pv_length[cur_depth] = 0;
    /* if (num_iterations % DECAY_INTERVAL == 0)
        decayHistoryHeuristics();

    if ((num_iterations % (DECAY_INTERVAL * 32)) == 0)
        decayCounterMoveHeuristics(); */

    // Mate-distance bounds: the best this side can reach is mating at the next ply, the worst is being mated here
    FIXCNT_NODE(alpha >= 9999999 - (static_cast<int>(state_history.size()) + 1) ||
                beta <= -9999999 + static_cast<int>(state_history.size()));
    // FIX_MDP: when those bounds alone settle the window, return the bound
    if (Config::FIX_MDP)
    {
        const int g = static_cast<int>(state_history.size());
        if (alpha >= 9999999 - (g + 1))
            return alpha;
        if (beta <= -9999999 + g)
            return beta;
    }

    if (cur_depth >= depth_limit)
    {

        if (USE_Q_SEARCH /* && depth_limit >= 6 */)
        {
            if (use_q_precautions.load(std::memory_order_relaxed))
            {
                if (depth_limit >= 6)
                {
                    int result = get_q_search_eval(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, previousMove, num_iterations, true);
                    return result;
                }
            }
            else
            {
                int result = get_q_search_eval(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, previousMove, num_iterations, true);
                return result;
            }
            /* if(current_state.occupied == 7199916633497922197 && current_state.queens == 144119586122366976){
                //if (depth_limit >= 11){
                    std::cout << "NULL- MAX 3: "<< " "
                    << result << std::endl;


                //}
            } */
            /* int result = qSearch(alpha, beta, cur_depth, 0, t0, state_history, position_count, zobrist, previousMove, num_iterations, true);

            int num_plies = state_history.size();
            int max_cache_size;
            // Code segment to control cache size
            if(num_plies < 30){
                max_cache_size = 2000000;
            }else if(num_plies < 50){
                max_cache_size = 4000000;
            }else if(num_plies < 75){
                max_cache_size = 8000000;
            }else{
                max_cache_size = 16000000;
            }

            TTFlag flag;
            if (result <= alpha)
                flag = TTFlag::UPPERBOUND;
            else if (result >= beta)
                flag = TTFlag::LOWERBOUND;
            else
                flag = TTFlag::EXACT;

            addToQCache(zobrist, max_cache_size * Config::ACTIVE->cache_size_multiplier, QCacheEntry(result,flag), current_state.castling_rights, current_state.ep_square);
            addToQCache(zobrist, max_cache_size * Config::ACTIVE->cache_size_multiplier, result, current_state.castling_rights, current_state.ep_square); */

            // return result;
        }

        return get_board_evaluation(state_history, zobrist, num_iterations);
    }

    increment_node_count_with_decay(num_iterations);

    uint64_t cur_hash = zobrist;

    int highest_score = -9999999 + static_cast<int>(state_history.size());
    int score = highest_score;
    int beta_orig = beta;
    int alpha_orig = alpha;

    Move best_move;

    std::vector<int> dummy_ints;
    std::vector<Move> dummy_moves;
    RootScore dummy_entry;

    bool all_moves_pruned = true;
    Move best_futility_move;
    bool using_tt = false;
    bool using_fp = false;
    bool is_exact_hit = false;
    int best_early_eval = -9999999 + static_cast<int>(state_history.size());
    ;
    bool currently_in_check = is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops, current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]);
    if (Config::ENABLE_IMPROVING && cur_depth < MAX_PLY)
        g_evalStack[cur_depth] = (!currently_in_check && (depth_limit - cur_depth) <= Config::IMPROVING_EVAL_WINDOW)
                                     ? static_eval_for_improving(state_history, zobrist)
                                     : NO_STATIC_EVAL;

    // Node-entry static eval, shared by RFP and the null-move eval gate (computed only when needed).
    // rfp_raw_eval keeps the UNCORRECTED value for reuse by the corrhist update at node exit (same position).
    int rfp_static_eval = NO_STATIC_EVAL;
    int rfp_raw_eval = NO_STATIC_EVAL;
    bool rfp_want_eval = !currently_in_check &&
                         ((Config::ENABLE_RFP && (beta - alpha) == 1 &&
                           (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH) ||
                          Config::ENABLE_NULL_EVAL_GATE);
    if (rfp_want_eval)
    {
        // Lazy eval (LAZY_V2 bit 2): only when the reverse-futility prune below is checked; it returns at once on the value.
        const bool lazy_rfp = (Config::LAZY_V2 & 2) && Config::ENABLE_RFP && (beta - alpha) == 1 && beta > -9000000 && beta < 9000000 &&
                              (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH;
        // The corrections are read before the eval, so a lazy exit is decided on the corrected value (see lazy_request).
        const int corr_ch = Config::ENABLE_CORR_HIST ? corrhist_correction(current_state, 1) : 0;
        const int corr_c2 = Config::CORR2 ? corr2_root(current_state, 1) : 0;
        if (lazy_rfp)
            lazy_request(true, beta + Config::RFP_MARGIN * (depth_limit - cur_depth) - corr_ch - corr_c2, LAZY_SITE_RFP);
        LAZY_SITE(LZ_RFP, alpha, beta, depth_limit - cur_depth, Config::RFP_MARGIN * (depth_limit - cur_depth), true);
        rfp_static_eval = eval_by_mode(Config::RFP_EVAL_MODE, state_history, zobrist, num_iterations);
        LAZY_SITE_END();
        if (lazy_rfp)
            lazy_request_end();
        rfp_raw_eval = rfp_static_eval;
        rfp_static_eval += corr_ch;
        if (Config::CORR2)
        {
            rfp_static_eval += corr_c2;
            const int rfp_bound = beta + Config::RFP_MARGIN * (depth_limit - cur_depth);
            ++g_corr2_rfp_seen;
            g_corr2_rfp_flips += (rfp_raw_eval >= rfp_bound) != (rfp_static_eval >= rfp_bound);
        }
        if (lazy_rfp && g_lazy_fired && rfp_static_eval - Config::RFP_MARGIN * (depth_limit - cur_depth) < beta)
            ++g_lazy_nocut;
    }

    // Reverse futility (static null): so far above beta a quiet move is assumed to hold.
    if (Config::ENABLE_RFP && rfp_static_eval != NO_STATIC_EVAL &&
        (beta - alpha) == 1 && beta > -9000000 && beta < 9000000 &&
        (depth_limit - cur_depth) >= Config::RFP_MIN_DEPTH && (depth_limit - cur_depth) <= Config::RFP_MAX_DEPTH &&
        rfp_static_eval - Config::RFP_MARGIN * (depth_limit - cur_depth) >= beta)
    {
        if (Config::ENABLE_PRUNE_LOG)
            log_prune_fire("RFP_MAX", current_state, alpha, beta, depth_limit - cur_depth, rfp_static_eval,
                           cheap_eval(current_state.pawns, current_state.knights, current_state.bishops,
                                      current_state.rooks, current_state.queens, current_state.kings,
                                      current_state.occupied_colour[true], current_state.occupied_colour[false]));
        // Pull the returned score toward the bound rather than trusting the unverified static eval (SF16+).
        if (Config::RFP_RETURN_BLEND > 0)
            return (Config::RFP_RETURN_BLEND * beta + (100 - Config::RFP_RETURN_BLEND) * rfp_static_eval) / 100;
        return rfp_static_eval;
    }

    // Null Move Pruning
    if (Config::ENABLE_NULLMOVE && cur_depth >= Config::NULLMOVE_CURDEPTH_MAXI && depth_limit >= 5 && !last_move_was_capture && !last_move_was_null_move && !currently_in_check && !isUnsafeForNullMovePruning(current_state) && (!Config::ENABLE_NULL_EVAL_GATE || rfp_static_eval >= beta))
    {
        // Lazy eval (LAZY_V2_KEEP): the null search reuses this history slot, so keep this node's record and put it back.
        const LazyPly lazy_keep = g_lazy_ply[state_history.size() & 2047];
#ifdef LAZY_PROBE
        const LzPly lz_keep = g_lz_ply[state_history.size() & 2047];
#endif
        state_history.back().turn = !state_history.back().turn;

        int cur_ep_square = state_history.back().ep_square;
        state_history.back().ep_square = -1;
        updateZobristHashForNullMove(zobrist);

        int reduced_depth = depth_reduction(depth_limit);
        reduced_depth -= Config::NULLMOVE_EXTRA;

        if (depth_limit >= 10)
            reduced_depth -= 1;
        // Eval-scaled null reduction (HIGH side): the further the pre-null static eval sits ABOVE beta,
        // the more confidently the null holds -> reduce more. Only when the static eval is already valid.
        if (Config::ENABLE_NULLMOVE_EVAL_R && rfp_static_eval != NO_STATIC_EVAL)
        {
            int extra_R = std::min((rfp_static_eval - beta) / Config::NULLMOVE_R_DIV, Config::NULLMOVE_R_CAP);
            if (extra_R > 0)
                reduced_depth -= extra_R;
        }
        if (Config::NULLMOVE_PROGRESSIVE)
        {
            // Gate on the genuine iteration depth, not the check-extension-inflated depth_limit (see the
            // minimizer block): only fire the extra reduction when the search is really at depth >=12.
            int base_depth = depth_limit - g_check_extensions;
            if (base_depth >= 12)
                reduced_depth -= 1;
            if (base_depth >= 14)
                reduced_depth -= 1;
        }

        /* if ((reduced_depth <= cur_depth + 1) && relevant_pin_exists(state_history, false)){
            reduced_depth = cur_depth + 2;
        }
        reduced_depth = std::min(depth_limit,reduced_depth); */
        // reduced_depth = std::max(2,reduced_depth);
        TTEntry *entry = accessSearchEvalCache(zobrist, state_history.back().castling_rights, state_history.back().ep_square);
        int null_move_score;

        if (entry != nullptr)
        {
            // TTEntry entry = entry_opt.value();
            if (entry->depth >= (reduced_depth - cur_depth))
            {
                if (entry->flag == TTFlag::EXACT)
                {
                    null_move_score = tt_score_from_entry(entry->score, static_cast<int>(state_history.size()));
                    using_tt = true;
                    increment_node_count_with_decay(num_iterations);
                }
                // use_tt_entry(entry, score, using_tt, alpha, alpha + 1, num_iterations, true);
            }
        }
        if (!using_tt)
        {
            Move dummyMove;
            if (Config::ENABLE_CONT_HIST_2PLY && cur_depth < MAX_PLY)
                g_searchStack[cur_depth] = dummyMove; // null move breaks the 2-ply continuation chain
            // A4 (FIX_MAX_NULL): the cut below tests >= beta, so the null search must probe (beta-1, beta); legacy probed
            // (alpha, alpha+1) — identical at non-PV nodes (beta = alpha+1), the wrong bound at PV max nodes.
            null_move_score = minimizer(cur_depth + 1, reduced_depth, Config::FIX_MAX_NULL ? beta - 1 : alpha, Config::FIX_MAX_NULL ? beta : alpha + 1, t0, dummy_ints, dummy_moves, dummy_entry, state_history, position_count, zobrist, dummyMove, num_iterations, false, true, true);
        }

        state_history.back().turn = !state_history.back().turn;
        state_history.back().ep_square = cur_ep_square;
        zobrist = cur_hash;
        if (Config::LAZY_V2_KEEP)
            g_lazy_ply[state_history.size() & 2047] = lazy_keep;
#ifdef LAZY_PROBE
        if (Config::LAZY_V2_KEEP)
            g_lz_ply[state_history.size() & 2047] = lz_keep;
#endif

        /* if(current_state.occupied == 10515685296490865501 && current_state.queens == 1125899906842632){
            //if (depth_limit >= 11){
                std::cout << "NULL: " << " "
                << null_move_score << " " << reduced_depth
                << " | " << depth_limit
                << std::endl;
            //}
        } */

        if (null_move_score >= beta)
        {
            if (Config::ENABLE_QUIET_PROBE && null_move_score >= 9000000) { ++g_null_unproven_mate; if (cur_depth <= 2) ++g_null_unproven_mate_root; }
            if (Config::ENABLE_NULL_MATE_CLAMP && null_move_score >= 9000000) return beta; // unproven mate -> bound
            return null_move_score; // fail-high cutoff
        }
    }

    // IIR: reduce this node's search depth by 1 when it has no cached ordering evidence (movegen-cache
    // miss = first visit) and depth to spare, so the shallow pass seeds a good first move for the
    // re-search. Off => byte-identical.
    if (Config::ENABLE_IIR && !currently_in_check && (depth_limit - cur_depth) >= Config::IIR_MIN_DEPTH && !moveGenCacheHasMoves(zobrist, current_state.castling_rights, current_state.ep_square))
        depth_limit -= 1;

    std::vector<Move> &moves_list = buildMoveListFromReordered(state_history, zobrist, cur_depth, previousMove);
    MalusList malus_quiets, malus_captures; // history-gravity malus lists (empty = no cost when gravity off)
    std::vector<Move> &searched_quiets = malus_quiets.v, &searched_captures = malus_captures.v;

    // OTV needs the node's OWN static eval as the phantom reference. Compute it once here, at the node
    // position before any child move is made, when OTV is eligible and RFP/null-gate did not already.
    // Gated on ENABLE_OTV, so the default build computes no extra eval and stays byte-identical.
    if (Config::ENABLE_OTV && rfp_static_eval == NO_STATIC_EVAL && !g_in_verify && !currently_in_check &&
        (!Config::OTV_PV_ONLY || (beta - alpha) > 1) &&
        (depth_limit - cur_depth) >= Config::OTV_MIN_REMAINING)
        rfp_static_eval = eval_by_mode(Config::RFP_EVAL_MODE, state_history, zobrist, num_iterations);
    /* if (create_fen(current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks,
                                current_state.queens, current_state.kings, current_state.occupied, current_state.occupied_colour[true],
                                current_state.occupied_colour[false], current_state.promoted, current_state.castling_rights,
                                current_state.ep_square, current_state.turn) == "8/8/3R3P/4P1P1/5P2/5K2/2k5/2q1b3 w - - 0 1"){
                                    std::cout << "AAAA" << std::endl;

    } */

    // ProbCut: at a non-PV node with depth to spare, a shallow null-window search a margin ABOVE beta on
    // the strong captures/promos confirms the position is winning enough to skip the full-depth search.
    // Self-verifying (the child re-searches), so it holds despite an imperfect static eval. Maximizing side
    // wants the score HIGH -> push the window UP: a confirmed fail-high past beta+PROBCUT_MARGIN means the
    // true score is at least beta, so we can cut here.
    if (Config::ENABLE_PROBCUT && !g_in_verify && !currently_in_check && (beta - alpha) == 1 &&
        (depth_limit - cur_depth) >= Config::PROBCUT_MIN_DEPTH &&
        alpha > -9000000 && alpha < 9000000 && beta > -9000000 && beta < 9000000)
    {
        int probcut_beta = beta + Config::PROBCUT_MARGIN;
        int probcut_tried = 0;
        for (size_t i = 0; i < moves_list.size() && probcut_tried < Config::PROBCUT_CANDIDATES; ++i)
        {
            Move &move = moves_list[i];
            bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
            bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);
            if (!(capture_move || move.promotion != 1))
                continue;
            if (see(move.to_square, current_state.turn, current_state) < 0)
                continue;
            ++probcut_tried;

            updateZobristHashForMove(zobrist, move.from_square, move.to_square, capture_move,
                                     current_state.pawns, current_state.knights, current_state.bishops,
                                     current_state.rooks, current_state.queens, current_state.kings,
                                     current_state.occupied_colour[true], current_state.occupied_colour[false], move.promotion);
            make_move(state_history, position_count, move, zobrist, capture_move);
            bool prev_no_store = g_no_tt_store;
            if (Config::ENABLE_PROBCUT_NO_TT_STORE)
                g_no_tt_store = true;
            int probcut_score = minimizer(cur_depth + 1, depth_limit - Config::PROBCUT_DEPTH_REDUCTION, probcut_beta - 1, probcut_beta, t0,
                                          dummy_ints, dummy_moves, dummy_entry, state_history, position_count, zobrist, move,
                                          num_iterations, capture_move, false, is_in_null_search);
            g_no_tt_store = prev_no_store;
            unmake_move(state_history, position_count, zobrist);
            zobrist = cur_hash;

            if (time_up.load(std::memory_order_relaxed))
                return 0;

            if (probcut_score >= probcut_beta && probcut_score < 9000000)
                return probcut_score;
        }
    }

    // Singular node-entry probe (read-only): the TT-move to verify + its value/depth/bound. excluding = we
    // are inside an exclusion re-search of THIS node (skip the tested move + don't re-fire singular).
    bool excluding = Config::ENABLE_SINGULAR && (g_excluded_move[cur_depth].from_square != g_excluded_move[cur_depth].to_square);
    Move ttMove;
    int ttScore = 0, ttDepth = -1;
    TTFlag ttFlag = TTFlag::EXACT;
    bool haveTT = false;
    if (Config::ENABLE_SINGULAR && !excluding)
    {
        TTEntry *nodeTT = accessSearchEvalCache(zobrist, current_state.castling_rights, current_state.ep_square);
        if (nodeTT != nullptr)
        {
            ttMove = nodeTT->move;
            ttScore = tt_score_from_entry(nodeTT->score, static_cast<int>(state_history.size()));
            ttDepth = nodeTT->depth;
            ttFlag = nodeTT->flag;
            haveTT = true;
        }
        if (haveTT && ttMove.from_square != ttMove.to_square)
            ++g_sing_eligible;
    }

    MG_COUNT(++g_mg_seen_nodes);
    // Maximizer twin of the minimizer's child-ply killer clear. Missing it left only EVEN plies cleared,
    // so the knob measured a half-applied feature.
    if (Config::ENABLE_KILLER_CHILD_CLEAR && cur_depth + 1 < MAX_PLY)
    {
        killerMoves[cur_depth + 1][0] = Move{};
        killerMoves[cur_depth + 1][1] = Move{};
    }
    for (size_t i = 0; i < moves_list.size(); ++i)
    {
        MG_COUNT(++g_mg_seen_moves);
        Move &move = moves_list[i];
        if (excluding && move == g_excluded_move[cur_depth])
            continue;
        if (dbg_bad_move("maximizer", (int)i, move, current_state))
            continue;
        using_tt = false;
        using_fp = false;
        is_exact_hit = false;
        /* if(current_state.occupied == 11233439855674717077 && current_state.queens == 576460752320200704){
            //if (depth_limit >= 11){
                std::cout << "AAAA: "<< i << " "
                << score << " "
                << "(" << ((move.from_square & 7) + 1) << ","
                << ((move.from_square >> 3) + 1) << ") -> ("
                << ((move.to_square & 7) + 1) << ","
                << ((move.to_square >> 3) + 1) << ") " << using_tt << " | " << relevant_pin_exists(state_history, true) << " | " << depth_limit
                << std::endl;
            //}
        } */

        bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

        // Acquire the zobrist hash for the new position if the given move was made
        bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

        // Singular extension (max side): if this is the TT-move (a fail-high LOWERBOUND) and a shallow
        // exclusion search of the OTHER moves cannot reach ttScore - margin, the move is uniquely good ->
        // extend it one ply. The exclusion re-searches THIS node (same cur_depth, half depth, null window at
        // sb) with the move skipped via g_excluded_move; our child-store architecture => no TT poison.
        int singular_extra = 0;
        if (Config::ENABLE_SINGULAR && !excluding && haveTT && !currently_in_check && move == ttMove &&
            ttMove.from_square != ttMove.to_square && (depth_limit - cur_depth) >= Config::SINGULAR_MIN_DEPTH &&
            ttDepth >= (depth_limit - cur_depth) - 3 && ttScore > -9000000 && ttScore < 9000000 &&
            ttFlag == TTFlag::LOWERBOUND && g_singular_extensions < Config::SINGULAR_MAX_EXT)
        {
            ++g_sing_gatepass;
            int rem = depth_limit - cur_depth;
            int sb = ttScore - Config::SINGULAR_MARGIN * rem;
            g_excluded_move[cur_depth] = move;
            int v = maximizer(cur_depth, cur_depth + rem / 2, sb - 1, sb, t0, state_history, position_count, zobrist, previousMove, num_iterations, last_move_was_capture, false, is_in_null_search);
            g_excluded_move[cur_depth] = Move();
            if (v < sb)
            {
                ++g_sing_fire;
                singular_extra = 1;
            }
        }

        // Assuming `updateZobristHashForMove` is defined elsewhere and works similarly
        updateZobristHashForMove(
            zobrist,
            move.from_square,
            move.to_square,
            capture_move,
            current_state.pawns,
            current_state.knights,
            current_state.bishops,
            current_state.rooks,
            current_state.queens,
            current_state.kings,
            current_state.occupied_colour[true],
            current_state.occupied_colour[false],
            move.promotion);

        make_move(state_history, position_count, move, zobrist, capture_move);
        {
            // Count this singular extension on the path for the duration of its child search so a chain
            // of singular moves is bounded by SINGULAR_MAX_EXT.
            SingularExtensionGuard seg(singular_extra > 0);
            g_best_mated = highest_score <= -9000000;
            score = get_score_for_maximizer(alpha, beta, alpha_orig, beta_orig, i, cur_depth, depth_limit + singular_extra, capture_move, currently_in_check, move, previousMove, last_move_was_capture,
                                            position_count, zobrist, t0, state_history, current_state, using_fp, num_iterations, is_in_null_search, is_exact_hit);
        }
        // A pruned move comes back as futility (using_fp) or the -9999999 sentinel; real mated scores are never exactly that
        FIXCNT_PRUNE(using_fp || score == -9999999, highest_score <= -9000000);
        if (Config::ENABLE_HISTORY_MALUS)
            (capture_move ? searched_captures : searched_quiets).push_back(move);

        if (using_fp)
        {
            best_early_eval = std::max(best_early_eval, score);
            best_futility_move = move;
            unmake_move(state_history, position_count, zobrist);
            zobrist = cur_hash;
            continue;
        }
        else
        {
            all_moves_pruned = false;
        }

        // Optimism-triggered verification (maximizing node): this child's score is about to be trusted
        // (become the new best / cause the cutoff) and it OVERSHOOTS the node's own static eval by more than
        // OTV_MARGIN -- the phantom signature here, a score too HIGH = the maximizing side is over-optimistic.
        // Re-search the child (still on the board) with reductions off for the first OTV_PLIES plies of its
        // subtree; the existing best-score logic below then runs on the corrected score. Same callee/args as
        // the node's normal full child search, so a fail-high hits the same full-depth re-search chain.
        bool verified_this_move = false;
        if (Config::ENABLE_OTV && !g_in_verify && !verified_this_move &&
            g_verify_count < Config::OTV_PATH_CAP &&
            rfp_static_eval != NO_STATIC_EVAL && score > highest_score &&
            (!Config::OTV_PV_ONLY || (beta - alpha) > 1) &&
            (depth_limit - cur_depth) >= Config::OTV_MIN_REMAINING &&
            (score - rfp_static_eval) > Config::OTV_MARGIN)
        {
            VerifyGuard vg(cur_depth, Config::OTV_PLIES);
            g_best_mated = highest_score <= -9000000;
            score = get_score_for_maximizer(alpha, beta, alpha_orig, beta_orig, i, cur_depth, depth_limit, capture_move, currently_in_check, move, previousMove, last_move_was_capture,
                                            position_count, zobrist, t0, state_history, current_state, using_fp, num_iterations, is_in_null_search, is_exact_hit);
            verified_this_move = true;
        }

        /* if(current_state.occupied == 11089329074235302805){
            std::cout << score << " | " << using_tt << " | " << !relevant_pin_exists(state_history) << " | " << std::endl;
        }  */
        unmake_move(state_history, position_count, zobrist);

        if (current_state.occupied == 10658119296876669589 && current_state.queens == 144119586122366976)
        {
            // if (depth_limit >= 11){
            std::cout << "MAX 1: " << i << " "
                      << score << " "
                      << "(" << ((move.from_square & 7) + 1) << ","
                      << ((move.from_square >> 3) + 1) << ") -> ("
                      << ((move.to_square & 7) + 1) << ","
                      << ((move.to_square >> 3) + 1) << ") " << using_tt << " | " << relevant_pin_exists(state_history, false) << " | " << depth_limit << " | " << cur_depth
                      << std::endl;

            /* std::cout << "PREV IN MAX: " << "(" << ((previousMove.from_square & 7) + 1) << ","
            << ((previousMove.from_square >> 3) + 1) << ") -> ("
            << ((previousMove.to_square & 7) + 1) << ","
            << ((previousMove.to_square >> 3) + 1) << ") " << depth_limit
            << std::endl; */
            //}
        }

        if (current_state.occupied == 7199916633497922197 && current_state.queens == 144119586122366976)
        {
            // if (depth_limit >= 11){
            std::cout << "BBBB- MAX 3: " << i << " "
                      << score << " "
                      << "(" << ((move.from_square & 7) + 1) << ","
                      << ((move.from_square >> 3) + 1) << ") -> ("
                      << ((move.to_square & 7) + 1) << ","
                      << ((move.to_square >> 3) + 1) << ") " << using_tt << " | " << relevant_pin_exists(state_history, false) << " | " << using_fp << " | " << depth_limit << " | " << cur_depth
                      << std::endl;

            //}
        }
        /*
        if(current_state.occupied == 3611992540703752192 && current_state.queens == 0){
            //if (depth_limit >= 11){
                std::cout << "BBBB- MAX 5: "<< i << " "
                << score << " "
                << "(" << ((move.from_square & 7) + 1) << ","
                << ((move.from_square >> 3) + 1) << ") -> ("
                << ((move.to_square & 7) + 1) << ","
                << ((move.to_square >> 3) + 1) << ") " << using_tt << " | " << relevant_pin_exists(state_history, false) << " | " << using_fp << " | " << depth_limit << " | " << cur_depth
                << std::endl;
            //}
        }

        if(current_state.occupied == 3611992540167799296 && current_state.queens == 0){
            //if (depth_limit >= 11){
                std::cout << "BBBB- MAX 7: "<< i << " "
                << score << " "
                << "(" << ((move.from_square & 7) + 1) << ","
                << ((move.from_square >> 3) + 1) << ") -> ("
                << ((move.to_square & 7) + 1) << ","
                << ((move.to_square >> 3) + 1) << ") " << using_tt << " | " << relevant_pin_exists(state_history, false) << " | " << using_fp << " | " << depth_limit << " | " << cur_depth
                << std::endl;
            //}
        } */

        if (time_up.load(std::memory_order_relaxed))
            return 0;

        zobrist = cur_hash;
        // highest_score = std::max(score,highest_score);

        if (score > highest_score)
        {

            /* if (current_state.occupied == 16909313){
                std::cout << "MAXIMIZER FROM: " << (int)move.from_square << " TO: " << (int)move.to_square << std::endl;
            } */
            highest_score = score;
            best_move = move;

            // Alpha improved — update PV
            /* if (score > alpha && !is_in_null_search)
                updatePV(move, cur_depth); */

            if (score > alpha && !is_in_null_search /* && !is_exact_hit */)
            {
                updatePV(move, cur_depth);
            }
        }

        alpha = std::max(alpha, highest_score);

        // Check for a beta cutoff
        if (beta <= alpha)
        {
            ++g_fh_total;
            if (i == 0)
                ++g_fh_first;
            g_cutoff_histogram[i < 3 ? (int)i : (i < 8 ? 3 : 4)]++;
            if (Config::ENABLE_CUTOFF_CLASS)
                g_cutoff_class_hist[cutoff_move_class(move, current_state, cur_depth, previousMove)][i < 3 ? (int)i : (i < 8 ? 3 : 4)]++;
            // Node-local best-move populate (singular's TT-move) — see the minimizer cutoff for rationale.
            // Skip while excluding so a max exclusion re-search doesn't overwrite the node's real TT-move.
            if ((Config::ENABLE_SINGULAR || Config::ENABLE_TT_MOVE) && !excluding)
            {
                TTEntry *nodeEntry = accessSearchEvalCache(zobrist, current_state.castling_rights, current_state.ep_square);
                if (nodeEntry != nullptr)
                    nodeEntry->move = move;
            }
            if (i != 0)
                updateMoveCacheForBetaCutoff(zobrist, current_state.castling_rights, current_state.ep_square, move, moves_list, state_history);

            if (!capture_move)
            {
                storeKillerMove(cur_depth, move);
                counterMoves[previousMove.from_square][previousMove.to_square] = move;
                int b = hist_bonus(depth_limit - cur_depth);
                Move p2 = (cur_depth >= 2) ? g_searchStack[cur_depth - 2] : Move{};
                bool p2v = Config::ENABLE_CONT_HIST_2PLY && p2.from_square != p2.to_square;
                if (Config::ENABLE_HISTORY_SATURATION)
                {
                    hist_update(historyHeuristics[current_state.turn][move.from_square][move.to_square], b);
                    hist_update(cmh_ref(current_state.turn, previousMove, move, current_state), b);
                    if (p2v)
                        hist_update(ch2_ref(current_state.turn, p2, move, current_state), b / Config::CONT2_GRAVITY_DIV);
                    if (Config::ENABLE_PIECE_CONTHIST)
                        hist_update(pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(move, current_state)], b);
                }
                else
                {
                    historyHeuristics[current_state.turn][move.from_square][move.to_square] += b;
                    cmh_ref(current_state.turn, previousMove, move, current_state) += 4 * b;
                    if (p2v)
                        ch2_ref(current_state.turn, p2, move, current_state) += 4 * b;
                    if (Config::ENABLE_PIECE_CONTHIST)
                        pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(move, current_state)] += 4 * b;
                }
                threat_hist_on_cutoff(current_state, move, searched_quiets, b, Config::ENABLE_HISTORY_SATURATION, Config::MALUS_DIV, Config::ENABLE_HISTORY_MALUS);
                if (Config::ENABLE_HISTORY_MALUS)
                {
                    for (const Move &q : searched_quiets)
                    {
                        if (q == move)
                            continue;
                        if (Config::ENABLE_HISTORY_SATURATION)
                        {
                            hist_update(historyHeuristics[current_state.turn][q.from_square][q.to_square], -b / Config::MALUS_DIV);
                            hist_update(cmh_ref(current_state.turn, previousMove, q, current_state), -b / Config::MALUS_DIV);
                            if (p2v)
                                hist_update(ch2_ref(current_state.turn, p2, q, current_state), -b / Config::CONT2_GRAVITY_DIV / Config::MALUS_DIV);
                            if (Config::ENABLE_PIECE_CONTHIST)
                                hist_update(pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(q, current_state)], -b / Config::MALUS_DIV);
                        }
                        else
                        {
                            historyHeuristics[current_state.turn][q.from_square][q.to_square] -= b / Config::MALUS_DIV;
                            cmh_ref(current_state.turn, previousMove, q, current_state) -= 4 * b / Config::MALUS_DIV;
                            if (p2v)
                                ch2_ref(current_state.turn, p2, q, current_state) -= 4 * b / Config::MALUS_DIV;
                            if (Config::ENABLE_PIECE_CONTHIST)
                                pieceContHist[current_state.turn][pcont_ctx_key(previousMove, current_state)][pcont_ent_key(q, current_state)] -= 4 * b / Config::MALUS_DIV;
                        }
                    }
                }
            }
            else if (Config::ENABLE_CAPTURE_HIST)
            {
                int b = hist_bonus(depth_limit - cur_depth);
                if (Config::ENABLE_HISTORY_SATURATION)
                    hist_update(capture_hist_ref(current_state.turn, move.from_square, move.to_square, current_state), b);
                else
                    capture_hist_ref(current_state.turn, move.from_square, move.to_square, current_state) += b;
                if (Config::ENABLE_HISTORY_MALUS)
                {
                    for (const Move &q : searched_captures)
                    {
                        if (q == move)
                            continue;
                        if (Config::ENABLE_HISTORY_SATURATION)
                            hist_update(capture_hist_ref(current_state.turn, q.from_square, q.to_square, current_state), -b / Config::MALUS_DIV);
                        else
                            capture_hist_ref(current_state.turn, q.from_square, q.to_square, current_state) -= b / Config::MALUS_DIV;
                    }
                }
            }

            store_node_tt(zobrist, current_state, state_history, highest_score, cur_depth, depth_limit, alpha_orig, beta_orig, best_move);
            return highest_score;
        }
    }

    /* if (all_moves_pruned){
        return best_early_eval;
    } */

    // Check if no moves are available, inidicating a game ending move was made previously
    if (highest_score == -9999999 + static_cast<int>(state_history.size()))
    {

        if (is_checkmate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns,
                         current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
        {
            return highest_score;
        }
        else if (is_stalemate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns,
                              current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
        {
            return 0;
        }
        else if (all_moves_pruned)
        {
            /* if (score > alpha)
                updatePV(best_futility_move, cur_depth); */

            return best_early_eval;
        }
    }

    bool en_passant_move = is_en_passant(best_move.from_square, best_move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
    bool capture_move = is_capture(best_move.from_square, best_move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

    if (!capture_move)
    {
        historyHeuristics[current_state.turn][best_move.from_square][best_move.to_square] += (depth_limit - cur_depth);
        if ((Config::ENABLE_CORR_HIST || Config::ENABLE_CORRHIST_LOG || Config::CORR2) && std::abs(highest_score) < 9000000 &&
            !is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops, current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]))
        {
            // Reuse the RAW node-entry eval when this node already computed one (see the minimizer site).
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
            if (Config::ENABLE_CORR_HIST)
                corrhist_update(current_state, 1, se, highest_score);
            if (Config::CORR2)
                corr2_update(current_state, 1, se, highest_score, depth_limit - cur_depth, alpha_orig, beta_orig);
            if (Config::ENABLE_CORRHIST_LOG)
                corrhist_log(current_state, 1, se, highest_score, depth_limit - cur_depth, alpha_orig, beta_orig);
        }
    }

    store_node_tt(zobrist, current_state, state_history, highest_score, cur_depth, depth_limit, alpha_orig, beta_orig, best_move);
    return highest_score;
}

SearchData reorder_legal_moves(int alpha, int beta, int depth_limit, const TimePoint &t0, uint64_t zobrist, const SearchData &previous_search_data, std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count, int &num_iterations)
{

    increment_node_count_with_decay(num_iterations);

    BoardState current_state = state_history.back();

    SearchData returnData;
    SearchData current_search_data;

    int score = -99999999;
    int highest_score = -99999999;
    // Pre-search depth. Reducing it shrinks the shallow root pass, but it must stay >= 2 so pre_minimizer
    // recurses past its leaf branch and actually generates the second-level move lists the real search consumes
    // (a depth <= 1 pass returns an EMPTY list -> sentinel leak). Low ID iterations (depth_limit <= 2) keep the
    // original depth_limit-1; reduction=1 is byte-identical everywhere.
    int depth = depth_limit - 1;
    if (depth >= 2)
        depth = std::max(2, depth_limit - Config::ROOT_PRESEARCH_REDUCTION);
    // zobrist = generateZobristHash(current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.occupied_colour[true], current_state.occupied_colour[false], current_state.turn);
    uint64_t cur_hash = zobrist;

    std::vector<Move> moves_list;

    Move dummyMove;

    if (previous_search_data.moves_list.empty())
    {
        moves_list = buildMoveListFromReordered(state_history, zobrist, 0, dummyMove);
    }
    else
    {
        moves_list = previous_search_data.moves_list;
    }

    // Hard-off path: skip the pre_minimizer tree and reuse the previous iteration's REAL second-level data as
    // the ordering hint. Every root move needs a RootScore with a NON-EMPTY legal second_moves list, and the
    // scores vector must stay full-length (alpha_beta indexes second_moves per root move) — so heuristic-fill
    // any move the previous iteration razored away (its scores vector is shorter than moves_list), and all
    // moves on the first iteration. second_scores may be empty (ascending_sort only needs moves >= scores).
    const bool presearch_active = Config::ENABLE_ROOT_PRESEARCH && (Config::PRESEARCH_OFF_FROM_DEPTH <= 0 || depth_limit < Config::PRESEARCH_OFF_FROM_DEPTH);
    if (!presearch_active)
    {
        SearchData rd;
        rd.moves_list = moves_list;
        size_t reuse = previous_search_data.moves_list.empty()
                           ? 0
                           : std::min(previous_search_data.scores.size(), moves_list.size());
        // Mode 3 razors against STATIC EVAL for every root move rather than against carried-forward search
        // scores. Reusing nothing sends every move through the fill loop below, and marking none of them
        // synthetic leaves them all razorable -- the point being that a stale score from iteration N-1 is
        // differenced against iteration N's alpha, which grows with depth, so the deficit is inflated by
        // construction. A static eval is at least commensurate with itself at every iteration.
        if (Config::PRESEARCH_OFF_FILL == 3)
            reuse = 0;
        rd.scores.reserve(moves_list.size());
        int off_floor = 0;
        bool have_off_floor = false;
        for (size_t i = 0; i < reuse; ++i)
        {
            rd.scores.push_back(previous_search_data.scores[i]);
            int s = previous_search_data.scores[i].top_score;
            if (!have_off_floor || s < off_floor)
            {
                off_floor = s;
                have_off_floor = true;
            }
        }
        for (size_t i = reuse; i < moves_list.size(); ++i)
        {
            Move &move = moves_list[i];
            bool ep = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
            bool cap = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], ep);
            updateZobristHashForMove(zobrist, move.from_square, move.to_square, cap,
                                     current_state.pawns, current_state.knights, current_state.bishops,
                                     current_state.rooks, current_state.queens, current_state.kings,
                                     current_state.occupied_colour[true], current_state.occupied_colour[false],
                                     move.promotion);
            make_move(state_history, position_count, move, zobrist, cap);
            RootScore rs;
            // Rank an unscored move at the WORST real score we hold, never at 0. Zero means "equal
            // material", so in any position we are behind it sorts every unknown move ABOVE every known one
            // -- we would try the moves we know least about first, exactly when losing. It also makes
            // alpha - top_score enormous, which is what razors the whole root loop away (the historical
            // "57/300 collapse" attributed to this path). Falls back to 0 only when nothing is known yet.
            if (Config::PRESEARCH_OFF_FILL != 0)
            {
                // We are standing on the child (make_move above), so this is that move's own static eval --
                // a real, current-depth number for a move the previous iteration never proved a value for.
                int se = eval_by_mode(0, state_history, zobrist, num_iterations);
                rs.top_score = (Config::PRESEARCH_OFF_FILL == 2) ? -se : se;
            }
            else
                rs.top_score = have_off_floor ? off_floor : 0;
            rs.second_moves = buildMoveListFromReordered(state_history, zobrist, 1, move); // copies out of g_moveBuf[1]
            rd.scores.push_back(std::move(rs));
            unmake_move(state_history, position_count, zobrist);
            zobrist = cur_hash;
        }
        // Restore the root ordering the pre-search would otherwise have supplied. Stockfish stable-sorts
        // its root list after EVERY root search (SF18 search.cpp:383, again at :424; SF11 :462/:506), so
        // move 0 is always the previous iteration's best. This path returned the list untouched, leaving
        // move 0 arbitrary: the one full-window search went to a move that is usually not best, and every
        // scout afterwards ran against an alpha seeded by it. Only the REAL-scored prefix [0, reuse) is
        // permuted, so `synthetic_from` keeps its meaning and root razoring still skips exactly the fill
        // entries. Ranking by the carried-forward score is SF's `previousScore` key.
        if (Config::ENABLE_PRESEARCH_OFF_SORT && reuse > 1)
        {
            std::vector<size_t> order(reuse);
            for (size_t i = 0; i < reuse; ++i)
                order[i] = i;
            // MODE 1 ranks on `top_score` alone. That key carries a sentinel whenever a move was not proved
            // this iteration, so it ranks fail-low bounds against measured values -- the same defect that
            // makes root razoring unsound on bounds.
            // MODE 2 tiers by PROVENANCE instead, and never compares across depths (the invariant the
            // prev_score field documents): moves proved this iteration first, then moves revivable from an
            // earlier proof (deeper proof ranked first, since a shallow score must never outrank a deep
            // one), then moves nothing has ever measured -- which keep the move-gen heuristic order they
            // arrived in, because stable_sort preserves it. Tier 2 is the pre-search's REVIVAL role: a move
            // razored away at a later iteration still carries the score it earned at an earlier one.
            // ⚠️ Tiers 1-2 need `verified` / `last_real` / `last_real_depth`, which are only maintained
            // under ENABLE_ROOT_TABLE; without it every move falls to tier 3 and mode 2 is inert.
            std::stable_sort(order.begin(), order.end(),
                             [&rd](size_t a, size_t b)
                             {
                                 if (Config::PRESEARCH_OFF_SORT_MODE < 2)
                                     return rd.scores[a].top_score > rd.scores[b].top_score;
                                 // ⚠️ MODE 2 RANKS TIER 1 ON `last_real`, WHICH IS A FAIL-SOFT BOUND.
                                 // root_table_store writes last_real/last_real_depth UNCONDITIONALLY, before
                                 // its `proven` check -- kept that way so the razor has a value to read, with
                                 // the sort expected to keep treating the move as unproven. Ranking on it
                                 // breaks that: an unproven move sorts by whatever bound the LAST aspiration
                                 // attempt produced against THAT attempt's alpha, so the root order becomes a
                                 // function of the widening history. Mode 4 ranks tier 1 on `prev_score`
                                 // instead -- the previous call's top_score, i.e. a PROOF or the sentinel --
                                 // so proven moves sort by evidence and unproven ones tie and keep their
                                 // prior order under the stable sort. That is SF's previousScore semantics.
                                 // Mode 5 ranks the revival tier on `last_proven`: the proof-only twin of
                                 // `last_real`, written only under root_table_store's `proven` branch and
                                 // inherited across iterations. It exists because modes 2 and 4 fail in
                                 // OPPOSITE ways -- `last_real` is dense but dirty (bounds), `prev_score` is
                                 // clean but resets to the sentinel every call, so most moves collapse into
                                 // tier 3 and the revival tier is too sparse to rank. `last_proven` is both
                                 // persistent AND proof-only, so a move keeps the last score a search actually
                                 // PROVED for it however many iterations ago, which is the evidence the tier
                                 // was designed around. Depth stays the primary key, preserving the
                                 // never-compare-across-depths invariant -- now over proofs rather than bounds.
                                 const int sort_mode = Config::PRESEARCH_OFF_SORT_MODE;
                                 auto revival_key = [&rd, sort_mode](size_t i) -> int
                                 {
                                     if (sort_mode >= 5)
                                         return rd.scores[i].last_proven;
                                     if (sort_mode >= 4)
                                         return rd.scores[i].prev_score;
                                     return rd.scores[i].last_real;
                                 };
                                 auto tier = [&rd, &revival_key](size_t i) -> int
                                 {
                                     if (rd.scores[i].verified)
                                         return 0;
                                     if (revival_key(i) != ROOT_SCORE_UNPROVEN)
                                         return 1;
                                     return 2;
                                 };
                                 const int ta = tier(a), tb = tier(b);
                                 if (ta != tb)
                                     return ta < tb;
                                 if (ta == 0)
                                     return rd.scores[a].top_score > rd.scores[b].top_score;
                                 if (ta == 1)
                                 {
                                     if (sort_mode >= 5)
                                     {
                                         if (rd.scores[a].last_proven_depth != rd.scores[b].last_proven_depth)
                                             return rd.scores[a].last_proven_depth > rd.scores[b].last_proven_depth;
                                         return rd.scores[a].last_proven > rd.scores[b].last_proven;
                                     }
                                     if (sort_mode >= 4)
                                         return rd.scores[a].prev_score > rd.scores[b].prev_score;
                                     if (rd.scores[a].last_real_depth != rd.scores[b].last_real_depth)
                                         return rd.scores[a].last_real_depth > rd.scores[b].last_real_depth;
                                     return rd.scores[a].last_real > rd.scores[b].last_real;
                                 }
                                 // Tier 3 has no measured value. Mode 2 keeps the move-gen heuristic order it
                                 // arrived in; mode 3 ranks it on `top_score`, which under PRESEARCH_OFF_FILL
                                 // 1/2 carries that move's own STATIC EVAL. A static eval cannot license
                                 // razoring (zero-ply vs an iteration-depth alpha is the 39/300 commensurability
                                 // failure), but ORDERING only needs a ranking, so the two questions are
                                 // separable and this tests the ordering half alone.
                                 if (Config::PRESEARCH_OFF_SORT_MODE >= 3)
                                     return rd.scores[a].top_score > rd.scores[b].top_score;
                                 return false;
                             });
            std::vector<Move> sorted_moves;
            std::vector<RootScore> sorted_scores;
            sorted_moves.reserve(reuse);
            sorted_scores.reserve(reuse);
            for (size_t i = 0; i < reuse; ++i)
            {
                sorted_moves.push_back(rd.moves_list[order[i]]);
                sorted_scores.push_back(std::move(rd.scores[order[i]]));
            }
            for (size_t i = 0; i < reuse; ++i)
            {
                rd.moves_list[i] = sorted_moves[i];
                rd.scores[i] = std::move(sorted_scores[i]);
            }
        }
        // Mode 3+ additionally ranks the SYNTHETIC region [reuse, N) among itself, by the fill value --
        // under PRESEARCH_OFF_FILL 1/2 that is each move's own static eval. Sorting this region SEPARATELY
        // is what keeps `synthetic_from` meaningful: the boundary stays at `reuse`, so razoring still skips
        // exactly the unproven entries, while the moves nothing has ever measured are at least ordered by a
        // real (if zero-ply) signal instead of raw move-gen order.
        if (Config::ENABLE_PRESEARCH_OFF_SORT && Config::PRESEARCH_OFF_SORT_MODE >= 3 &&
            rd.scores.size() - reuse > 1)
        {
            const size_t tail_n = rd.scores.size() - reuse;
            std::vector<size_t> torder(tail_n);
            for (size_t i = 0; i < tail_n; ++i)
                torder[i] = reuse + i;
            std::stable_sort(torder.begin(), torder.end(),
                             [&rd](size_t a, size_t b) { return rd.scores[a].top_score > rd.scores[b].top_score; });
            std::vector<Move> tmoves;
            std::vector<RootScore> tscores;
            tmoves.reserve(tail_n);
            tscores.reserve(tail_n);
            for (size_t i = 0; i < tail_n; ++i)
            {
                tmoves.push_back(rd.moves_list[torder[i]]);
                tscores.push_back(std::move(rd.scores[torder[i]]));
            }
            for (size_t i = 0; i < tail_n; ++i)
            {
                rd.moves_list[reuse + i] = tmoves[i];
                rd.scores[reuse + i] = std::move(tscores[i]);
            }
        }
        // Everything from `reuse` on carries a synthetic score. Both sorts above permute only WITHIN their
        // own region, so the boundary survives to alpha_beta unchanged and root razoring can skip exactly
        // those entries.
        rd.synthetic_from = (Config::PRESEARCH_OFF_FILL == 3) ? rd.scores.size() : reuse;
        dbg_searchdata("reorder_legal_moves(no-presearch)", rd);
        return rd;
    }
    // std::cout <<"BBB2" << std::endl;

    bool en_passant_move = is_en_passant(moves_list[0].from_square, moves_list[0].to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

    // Acquire the zobrist hash for the new position if the given move was made
    bool capture_move = is_capture(moves_list[0].from_square, moves_list[0].to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

    updateZobristHashForMove(
        zobrist,
        moves_list[0].from_square,
        moves_list[0].to_square,
        capture_move,
        current_state.pawns,
        current_state.knights,
        current_state.bishops,
        current_state.rooks,
        current_state.queens,
        current_state.kings,
        current_state.occupied_colour[true],
        current_state.occupied_colour[false],
        moves_list[0].promotion);

    make_move(state_history, position_count, moves_list[0], zobrist, capture_move);
    pvChildReset(0);   // PV_FIX bit PV_FIX_RESET: also in the pre-search, whose PV alpha_beta discards

    // Boundary between list 1 (root moves the previous iteration left a real score for) and list 2 (the
    // tail). Move 0 is always searched in full: it seeds alpha for every scout below.
    const size_t presearch_prev_len = previous_search_data.scores.size();
    // Worst real score the previous iteration retained -- the floor an unknown tail move is ranked at under
    // PRESEARCH_TAIL_MODE 2. Filling with 0 instead is the historical "57/300 collapse": it makes
    // alpha - top_score enormous and razors the whole root loop away.
    int trusted_floor = 0;
    bool have_trusted_floor = false;
    for (size_t k = 0; k < presearch_prev_len; ++k)
    {
        int s = previous_search_data.scores[k].top_score;
        if (!have_trusted_floor || s < trusted_floor)
        {
            trusted_floor = s;
            have_trusted_floor = true;
        }
    }
    // Tail handling only applies once we actually have previous data; the first iteration (depth_limit 3,
    // pre-search depth 2) has none and stays on the full pass, which costs almost nothing.
    const bool tail_active = have_trusted_floor && Config::PRESEARCH_TAIL_MODE > 0;
    const size_t tail_start = presearch_prev_len + static_cast<size_t>(std::max(0, Config::PRESEARCH_CHUNK));

    std::vector<int> preliminary_scores;
    std::vector<Move> preliminary_moves;
    highest_score = pre_minimizer(1, depth, alpha, beta, t0, preliminary_scores, preliminary_moves, state_history, position_count, zobrist, moves_list[0], num_iterations);
    // std::cout <<"BBB3" << std::endl;
    BoardState updated_state = state_history.back();
    // std::vector<Move> line(pv_table[1], pv_table[1] + pv_length[1]);
    // HYG2_FIX bit HYG2_PS_TIME (S2-20): a pass cut short by the stop stores nothing.
    if (!((Config::HYG2_FIX & Config::HYG2_PS_TIME) && time_up.load(std::memory_order_relaxed)))
        addToSearchEvalCache(zobrist, state_history.size(), highest_score, (Config::ENABLE_TT_DEPTH_FIX ? depth : depth_limit), root_tt_flag(highest_score, alpha, beta), alpha, beta /* , line */, updated_state.castling_rights, updated_state.ep_square);
    unmake_move(state_history, position_count, zobrist);

    if (time_up.load(std::memory_order_relaxed))
    {
        return previous_search_data;
    }
    zobrist = cur_hash;

    if (score > alpha)
        updatePV(moves_list[0], 0);

    alpha = std::max(alpha, highest_score);

    current_search_data.scores.push_back(RootScore{highest_score, std::move(preliminary_moves), std::move(preliminary_scores)});

    for (size_t i = 1; i < moves_list.size(); ++i)
    {
        Move &move = moves_list[i];

        // Prefix: the previous iteration already scored this move at full depth, and the merge below throws
        // the pre-search's version away. Reuse the real entry instead of re-deriving it -- and seed alpha
        // from it, so the tail scouts below keep the tight window the skipped pass would have produced.
        if (Config::ENABLE_PRESEARCH_SUBSET && i < presearch_prev_len)
        {
            ++g_prefix_skipped;
            current_search_data.scores.push_back(previous_search_data.scores[i]);
            highest_score = std::max(highest_score, previous_search_data.scores[i].top_score);
            // Stored root scores are mostly PVS bounds, not values, so raising alpha to one directly can
            // mis-set the window for every scout below. The margin backs off from it; a very large margin
            // disables seeding from skipped moves entirely.
            alpha = std::max(alpha, highest_score - Config::PRESEARCH_SUBSET_ALPHA_MARGIN);
            continue;
        }

        // std::cout <<"BBB4-0" << std::endl;
        bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

        // Acquire the zobrist hash for the new position if the given move was made
        bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);
        // std::cout <<"BBB4-1" << std::endl;
        //  Assuming `updateZobristHashForMove` is defined elsewhere and works similarly
        updateZobristHashForMove(
            zobrist,
            move.from_square,
            move.to_square,
            capture_move,
            current_state.pawns,
            current_state.knights,
            current_state.bishops,
            current_state.rooks,
            current_state.queens,
            current_state.kings,
            current_state.occupied_colour[true],
            current_state.occupied_colour[false],
            move.promotion);
        // std::cout <<"BBB4-2" << std::endl;

        make_move(state_history, position_count, move, zobrist, capture_move);
        pvChildReset(0);
        // std::cout <<"BBB4-3" << std::endl;
        std::vector<int> preliminary_scores;
        std::vector<Move> preliminary_moves;

        // Tail moves (no previous-iteration score, past the chunk the root loop actually reaches) can be
        // served three ways. Mode 2 skips the search entirely and takes move_gen's own ordering, which is
        // what produces the main search's 86% first-move-cutoff rate at interior nodes.
        if (tail_active && i >= tail_start)
        {
            if (Config::PRESEARCH_TAIL_MODE == 2)
            {
                ++g_tail_heuristic;
                preliminary_moves = buildMoveListFromReordered(state_history, zobrist, 1, move);
                // A CONSTANT, deliberately. Stepping the score down by index preserves move_gen's ordering
                // through the (unstable) sort, and that was MEASURED WORSE: -12 WAC solves and -44 STS at
                // CHUNK 4. move_gen ranks by killer/history/countermove signal tuned for interior nodes; one
                // ply from a fresh root it is apparently worse than no signal, so letting the tied entries
                // fall arbitrarily beats imposing that order.
                score = trusted_floor;
            }
            else if (Config::PRESEARCH_TAIL_MODE == 3)
            {
                // Same search as mode 0 -- identical warming and ply-1 list -- but the root score is
                // replaced. Any node delta versus base is therefore attributable to the SCORE alone.
                ++g_tail_heuristic;
                score = pre_minimizer(1, depth, alpha, alpha + 1, t0, preliminary_scores, preliminary_moves, state_history, position_count, zobrist, move, num_iterations);
                if (alpha < score && score < beta)
                {
                    preliminary_scores.clear();
                    preliminary_moves.clear();
                    score = pre_minimizer(1, depth, alpha, beta, t0, preliminary_scores, preliminary_moves, state_history, position_count, zobrist, move, num_iterations);
                }
                score = trusted_floor;
            }
            else
            {
                ++g_tail_reduced;
                int tail_depth = std::max(2, depth - Config::PRESEARCH_TAIL_REDUCTION);
                score = pre_minimizer(1, tail_depth, alpha, alpha + 1, t0, preliminary_scores, preliminary_moves, state_history, position_count, zobrist, move, num_iterations);
                if (alpha < score && score < beta)
                {
                    preliminary_scores.clear();
                    preliminary_moves.clear();
                    score = pre_minimizer(1, tail_depth, alpha, beta, t0, preliminary_scores, preliminary_moves, state_history, position_count, zobrist, move, num_iterations);
                }
            }
        }
        else
        {
            ++g_tail_full;
            score = pre_minimizer(1, depth, alpha, alpha + 1, t0, preliminary_scores, preliminary_moves, state_history, position_count, zobrist, move, num_iterations);
            //  If the score is within the window, re-search with full window
            if (alpha < score && score < beta)
            {

                preliminary_scores.clear();
                preliminary_moves.clear();
                score = pre_minimizer(1, depth, alpha, beta, t0, preliminary_scores, preliminary_moves, state_history, position_count, zobrist, move, num_iterations);
            }
        }
        // std::cout <<"BBB5-0" << std::endl;
        current_search_data.scores.push_back(RootScore{score, std::move(preliminary_moves), std::move(preliminary_scores)});
        // std::cout <<"BBB5-1" << std::endl;
        updated_state = state_history.back();
        // std::vector<Move> line(pv_table[1], pv_table[1] + pv_length[1]);
        // HYG2_FIX bit HYG2_PS_TIME (S2-20): a pass cut short by the stop stores nothing.
        if (!((Config::HYG2_FIX & Config::HYG2_PS_TIME) && time_up.load(std::memory_order_relaxed)))
            addToSearchEvalCache(zobrist, state_history.size(), score, (Config::ENABLE_TT_DEPTH_FIX ? depth : depth_limit), root_tt_flag(score, alpha, beta), alpha, beta /* , line */, updated_state.castling_rights, updated_state.ep_square);

        unmake_move(state_history, position_count, zobrist);

        if (time_up.load(std::memory_order_relaxed))
        {
            return previous_search_data;
        }
        // std::cout <<"BBB5-2" << std::endl;
        zobrist = cur_hash;
        // highest_score = std::max(score,highest_score);

        if (score > highest_score)
        {
            highest_score = score;
            // Alpha improved — update PV

            if (score > alpha)
                updatePV(move, 0);
        }

        alpha = std::max(alpha, highest_score);
        // std::cout <<"BBB5-3" << std::endl;
    }

    /* bool side = current_state.turn;
    for (int i = 0; i < pv_length[0]; i++) {

        Move move = pv_table[0][i];
        int bonus = (((depth - 1) * (depth - 1)) * (pv_length[0] - i) * (pv_length[0] - i)) >> 2;
        moveFrequency[side][move.from_square][move.to_square] += bonus;
        side = !side;
    } */
    // std::cout <<"BBB5" << std::endl;
    if (previous_search_data.moves_list.empty())
    {

        returnData = current_search_data;
        returnData.moves_list = moves_list;
        for (RootScore &s : returnData.scores)
            s.from_presearch = true;

        sortSearchDataByScore(returnData);
    }
    else
    {
        returnData = previous_search_data;
        returnData.moves_list = moves_list;

        descending_sort_wrapper(current_search_data, returnData);
    }
    // std::cout <<"BBB6" << std::endl;
    dbg_searchdata("reorder_legal_moves", returnData);
    return returnData;
}

// HIST_H1 bit 1: the pre-search's cutoff history through the saturating update with the interior's bonus (in place of the
// unbounded ply^2 / ply^3 additions). The pre-search keeps no list of the quiets it tried, so there is no malus here.
static inline void presearch_cutoff_history_h1(const BoardState &cs, const Move &move, const Move &prevMove, int cur_depth, int depth_limit,
                                               bool capture_move)
{
    const int b = hist_bonus(depth_limit - cur_depth);
    if (!capture_move)
    {
        storeKillerMove(cur_depth, move);
        counterMoves[prevMove.from_square][prevMove.to_square] = move;
        hist_update(historyHeuristics[cs.turn][move.from_square][move.to_square], b);
        if (Config::ENABLE_THREAT_HIST)
            threat_hist_update(cs.turn, node_threats_of(cs), move.from_square, move.to_square, b, true);
        hist_update(cmh_ref(cs.turn, prevMove, move, cs), b);
        if (Config::ENABLE_PIECE_CONTHIST)
            hist_update(pieceContHist[cs.turn][pcont_ctx_key(prevMove, cs)][pcont_ent_key(move, cs)], b);
        if (Config::ENABLE_CONT_HIST_2PLY && cur_depth >= 2)
        {
            const Move p2 = g_searchStack[cur_depth - 2];
            if (p2.from_square != p2.to_square)
                hist_update(ch2_ref(cs.turn, p2, move, cs), b / Config::CONT2_GRAVITY_DIV);
        }
    }
    else if (Config::ENABLE_CAPTURE_HIST)
        hist_update(capture_hist_ref(cs.turn, move.from_square, move.to_square, cs), b);
}

int pre_minimizer(int cur_depth, int depth_limit, int alpha, int beta, const TimePoint &t0, std::vector<int> &preliminary_scores, std::vector<Move> &pre_moves_list, std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, Move prevMove, int &num_iterations)
{
    const int beta_in = beta;   // HIST_H1 bit 1: the end-of-node history credit needs the bound the node was searched with

    BoardState current_state = state_history.back();
    if (Config::CONT_FORM)
        cf_push_incoming(cur_depth, prevMove, current_state);   // the root move, for the deeper plies' contexts

    // The preliminary pass has no incoming capture context; start its capture-chain density fresh.
    g_captureChain[cur_depth] = 0;

    if (is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, current_state) || fifty_move_draw(current_state))
    {
        if (cur_depth == 1)
        {
            ++g_draw_empty_ply1_pre;
            // Same contract as minimizer's draw return: reorder_legal_moves stores this list in a RootScore
            // that alpha_beta later indexes unguarded, so it must not be left empty.
            if (pre_moves_list.empty())
                pre_moves_list = buildMoveListFromReordered(state_history, zobrist, cur_depth, prevMove);
            is_draw = true;
        }
        return 0;
    }

    /* if (num_iterations % DECAY_INTERVAL == 0)
        decayHistoryHeuristics();

    if ((num_iterations % (DECAY_INTERVAL * 32)) == 0)
        decayCounterMoveHeuristics(); */

    if (cur_depth >= depth_limit)
    {

        if (USE_Q_SEARCH /* && depth_limit >= 6 */)
        {
            if (use_q_precautions.load(std::memory_order_relaxed))
            {
                if (depth_limit >= 6)
                {
                    int result = get_q_search_eval(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, prevMove, num_iterations, false);
                    return result;
                }
            }
            else
            {
                int result = get_q_search_eval(alpha, beta, cur_depth, t0, state_history, current_state, position_count, zobrist, prevMove, num_iterations, false);
                return result;
            }

            /* int result = qSearch(alpha, beta, cur_depth, 0, t0, state_history, position_count, zobrist, prevMove, num_iterations, false);

            int num_plies = state_history.size();
            int max_cache_size;
            // Code segment to control cache size
            if(num_plies < 30){
                max_cache_size = 2000000;
            }else if(num_plies < 50){
                max_cache_size = 4000000;
            }else if(num_plies < 75){
                max_cache_size = 8000000;
            }else{
                max_cache_size = 16000000;
            }
            TTFlag flag;
            if (result <= alpha)
                flag = TTFlag::UPPERBOUND;
            else if (result >= beta)
                flag = TTFlag::LOWERBOUND;
            else
                flag = TTFlag::EXACT;

            addToQCache(zobrist, max_cache_size * Config::ACTIVE->cache_size_multiplier, QCacheEntry(result,flag), current_state.castling_rights, current_state.ep_square);

            addToQCache(zobrist, max_cache_size * Config::ACTIVE->cache_size_multiplier, result, current_state.castling_rights, current_state.ep_square); */
        }
        return get_board_evaluation(state_history, zobrist, num_iterations);
    }

    increment_node_count_with_decay(num_iterations);

    // zobrist = generateZobristHash(current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.occupied_colour[true], current_state.occupied_colour[false], current_state.turn);
    uint64_t cur_hash = zobrist;

    int lowest_score = 9999999 - static_cast<int>(state_history.size());
    int score;
    int beta_orig = beta;
    int alpha_orig = alpha;
    bool using_tt = false;

    Move best_move;

    std::vector<Move> moves_list = buildMoveListFromReordered(state_history, zobrist, cur_depth, prevMove);
    pre_moves_list = moves_list;
    bool currently_in_check = is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops, current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]);
    for (size_t i = 0; i < moves_list.size(); ++i)
    {
        Move &move = moves_list[i];
        using_tt = false;
        /*
        // Razoring
        if (i < second_level_preliminary_scores.size()) {
            if ((second_level_preliminary_scores[i] - beta > razor_threshold)) {
                continue;
            }
        }
        */

        bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

        // Acquire the zobrist hash for the new position if the given move was made
        bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

        // Assuming `updateZobristHashForMove` is defined elsewhere and works similarly
        updateZobristHashForMove(
            zobrist,
            move.from_square,
            move.to_square,
            capture_move,
            current_state.pawns,
            current_state.knights,
            current_state.bishops,
            current_state.rooks,
            current_state.queens,
            current_state.kings,
            current_state.occupied_colour[true],
            current_state.occupied_colour[false],
            move.promotion);

        make_move(state_history, position_count, move, zobrist, capture_move);
        pvChildReset(cur_depth);   // PV_FIX bit PV_FIX_RESET: also in the pre-search, whose PV alpha_beta discards

        BoardState updated_state = state_history.back();
        if (is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, updated_state) || fifty_move_draw(updated_state))
        {
            score = 0;
        }
        else
        {

            TTEntry *entry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);
            tt_visits++;
            if (entry != nullptr)
            {
                // TTEntry entry = entry_opt.value();
                tt_probes++;
                if (entry->depth >= (depth_limit - cur_depth))
                {
                    use_tt_entry(*entry, score, using_tt, alpha, beta, num_iterations, false, true, updated_state.halfmove_clock, static_cast<int>(state_history.size()));
                    /* if(entry.flag == TTFlag::EXACT){
                        score = entry.score;
                        using_tt = true;
                        increment_node_count_with_decay(num_iterations);
                    }else if (entry.flag == TTFlag::LOWERBOUND && entry.score >= beta && entry.beta >= beta) {
                        score = entry.score;
                        using_tt = true;
                        increment_node_count_with_decay(num_iterations);
                    }else if (entry.flag == TTFlag::UPPERBOUND && entry.score <= alpha) {
                        score = entry.score;
                        using_tt = true;
                        increment_node_count_with_decay(num_iterations);

                        unmake_move(state_history, position_count, zobrist);
                        preliminary_scores.push_back(score);
                        updateMoveCacheForBetaCutoff(cur_hash, current_state.castling_rights, current_state.ep_square, move, moves_list, state_history);
                        if (Config::HIST_H1 & 1)
                            presearch_cutoff_history_h1(current_state, move, prevMove, cur_depth, depth_limit, capture_move);
                        else if(!capture_move){
                            storeKillerMove(cur_depth, move);
                            historyHeuristics[current_state.turn][move.from_square][move.to_square] += cur_depth * cur_depth;
                            if (Config::ENABLE_THREAT_HIST) threat_hist_update(current_state.turn, node_threats_of(current_state), move.from_square, move.to_square, cur_depth * cur_depth, false);
                            counterMoves[prevMove.from_square][prevMove.to_square] = move;
                            cmh_ref(current_state.turn, prevMove, move, current_state) += cur_depth * cur_depth * cur_depth;
                            if (Config::ENABLE_PIECE_CONTHIST) pieceContHist[current_state.turn][pcont_ctx_key(prevMove, current_state)][pcont_ent_key(move, current_state)] += cur_depth * cur_depth * cur_depth;
                            if (Config::ENABLE_CONT_HIST_2PLY && cur_depth >= 2)
                            {
                                Move p2 = g_searchStack[cur_depth - 2];
                                if (p2.from_square != p2.to_square)
                                    ch2_ref(current_state.turn, p2, move, current_state) += cur_depth * cur_depth * cur_depth;
                            }
                        }
                        else if (Config::ENABLE_CAPTURE_HIST)
                        {
                            capture_hist_ref(current_state.turn, move.from_square, move.to_square, current_state) += cur_depth * cur_depth;
                        }

                        pv_table[cur_depth][0] = move;
                        for (int j = 0; j < pv_length[cur_depth + 1]; ++j)
                            pv_table[cur_depth][j + 1] = pv_table[cur_depth + 1][j];
                        pv_length[cur_depth] = pv_length[cur_depth + 1] + 1;
                        return score;
                    } */
                }
            }

            if (!using_tt)
            {
                bool move_is_check = is_check(updated_state.turn, updated_state.occupied, updated_state.queens | updated_state.rooks, updated_state.queens | updated_state.bishops, updated_state.kings, updated_state.knights, updated_state.pawns, updated_state.occupied_colour[!updated_state.turn]);
                bool do_lmr = Config::ENABLE_LMR && (i != 0 && !capture_move && !move_is_check && !currently_in_check && move.promotion == 1);
                // Keep reductions off inside an OTV verification window (inert while g_verify_no_reduce_until < 0).
                do_lmr = do_lmr && !(g_verify_no_reduce_until >= 0 && cur_depth <= g_verify_no_reduce_until);
                if (Config::ENABLE_LMR_COUNTERS && do_lmr)
                    g_lmr_applied++;

                if (do_lmr)
                {
                    bool is_in_relavent_pin = relevant_pin(state_history);
                    int reduced_depth = reduced_search_depth(depth_limit, cur_depth, is_in_relavent_pin, i, current_state);
                    // int reduced_depth = depth_reduction(depth_limit);
                    // The reduced scout's window is (sa, sa + 1). PS_SCOUT_FIX (S2-10): this minimizing node's own question,
                    // whether the reply scores below beta as narrowed so far (sa = beta - 1); otherwise whether it refutes the
                    // root move outright (sa = alpha). The same window in a null-window call.
                    const int sa = Config::PS_SCOUT_FIX ? beta - 1 : alpha;

                    TTEntry *entry = accessSearchEvalCache(zobrist, updated_state.castling_rights, updated_state.ep_square);

                    if (entry != nullptr)
                    {
                        // TTEntry entry = entry_opt.value();
                        tt_probes++;
                        if (entry->depth >= (reduced_depth - cur_depth))
                        {
                            // PS_TT_PROBE_FIX (S2-4's partner): any entry whose bound decides the scout at the scout's own
                            // window answers it, as in the main search's reduced probe; otherwise an EXACT entry only.
                            if (Config::PS_TT_PROBE_FIX)
                                use_tt_entry(*entry, score, using_tt, sa, sa + 1, num_iterations, false, false, updated_state.halfmove_clock,
                                             static_cast<int>(state_history.size()));
                            else if (entry->flag == TTFlag::EXACT)
                            {
                                score = tt_score_from_entry(entry->score, static_cast<int>(state_history.size()));
                                using_tt = true;
                                increment_node_count_with_decay(num_iterations);
                            }
                            // use_tt_entry(entry, score, using_tt, alpha, alpha + 1, num_iterations, false);
                        }
                    }
                    if (!using_tt)
                    {
                        score = Config::SEARCH_ARM ? sv2::negamax<true>(cur_depth + 1, reduced_depth, sa, sa + 1, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, false)
                                                   : maximizer(cur_depth + 1, reduced_depth, sa, sa + 1, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, false);

                        if (cur_depth < reduced_depth - 1)
                        {
                            TTFlag flag;
                            if (score <= sa)
                            {
                                flag = TTFlag::UPPERBOUND;
                                // std::vector<Move> line(pv_table[cur_depth + 1], pv_table[cur_depth + 1] + pv_length[cur_depth + 1]);
                                addToSearchEvalCache(zobrist, state_history.size(), score, reduced_depth - cur_depth, flag, sa, sa + 1 /* , line */, updated_state.castling_rights, updated_state.ep_square);
                            }
                            else if (score >= sa + 1)
                            {
                                flag = TTFlag::LOWERBOUND;
                                // std::vector<Move> line(pv_table[cur_depth + 1], pv_table[cur_depth + 1] + pv_length[cur_depth + 1]);
                                addToSearchEvalCache(zobrist, state_history.size(), score, reduced_depth - cur_depth, flag, sa, sa + 1 /* , line */, updated_state.castling_rights, updated_state.ep_square);
                            }
                        }
                    }
                    else
                    {
                        tt_hits++;
                    }
                    if (score < beta)
                    {
                        using_tt = false;

                        if (!using_tt)
                        {
                            score = Config::SEARCH_ARM ? sv2::negamax<true>(cur_depth + 1, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, false)
                                           : maximizer(cur_depth + 1, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, false);
                            if (cur_depth < depth_limit - 1)
                            {
                                // PS_TT_FLAG_FIX (S2-4): the child ran on the narrowed (alpha, beta), so flag against it.
                                TTFlag flag;
                                if (score <= (Config::PS_TT_FLAG_FIX ? alpha : alpha_orig))
                                {
                                    flag = TTFlag::UPPERBOUND;
                                }
                                else if (score >= (Config::PS_TT_FLAG_FIX ? beta : beta_orig))
                                {
                                    flag = TTFlag::LOWERBOUND;
                                }
                                else
                                {
                                    flag = TTFlag::EXACT;
                                }
                                // std::vector<Move> line(pv_table[cur_depth + 1], pv_table[cur_depth + 1] + pv_length[cur_depth + 1]);
                                if (Config::ENABLE_LMR_COUNTERS)
                                {
                                    ++g_ps_store;
                                    g_ps_exact_mislabel += (flag == TTFlag::EXACT && score >= beta);   // S2-4 (count only)
                                }
                                addToSearchEvalCache(zobrist, state_history.size(), score, depth_limit - cur_depth, flag, alpha_orig, beta_orig /* , line */, updated_state.castling_rights, updated_state.ep_square);
                            }
                        }
                    }
                }
                else
                {

                    if (!using_tt)
                    {
                        score = Config::SEARCH_ARM ? sv2::negamax<true>(cur_depth + 1, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, false)
                                           : maximizer(cur_depth + 1, depth_limit, alpha, beta, t0, state_history, position_count, zobrist, move, num_iterations, capture_move, false, false);
                        if (cur_depth < depth_limit - 1)
                        {
                            // PS_TT_FLAG_FIX (S2-4): the child ran on the narrowed (alpha, beta), so flag against it.
                            TTFlag flag;
                            if (score <= (Config::PS_TT_FLAG_FIX ? alpha : alpha_orig))
                            {
                                flag = TTFlag::UPPERBOUND;
                            }
                            else if (score >= (Config::PS_TT_FLAG_FIX ? beta : beta_orig))
                            {
                                flag = TTFlag::LOWERBOUND;
                            }
                            else
                            {
                                flag = TTFlag::EXACT;
                            }
                            // std::vector<Move> line(pv_table[cur_depth + 1], pv_table[cur_depth + 1] + pv_length[cur_depth + 1]);
                            if (Config::ENABLE_LMR_COUNTERS)
                            {
                                ++g_ps_store;
                                g_ps_exact_mislabel += (flag == TTFlag::EXACT && score >= beta);   // S2-4 (count only)
                            }
                            addToSearchEvalCache(zobrist, state_history.size(), score, depth_limit - cur_depth, flag, alpha_orig, beta_orig /* , line */, updated_state.castling_rights, updated_state.ep_square);
                        }
                    }
                }
            }
            else
            {
                tt_hits++;
            }
        }

        unmake_move(state_history, position_count, zobrist);
        zobrist = cur_hash;

        // HYG2_FIX bit HYG2_PS_TIME (S2-20): after the stop every remaining child returns 0, so the minimum and any cutoff
        // from here on are fake; leave before they reach the scores, killers, histories or the move-cache order. The root
        // discards a pass cut short (reorder_legal_moves returns the previous data).
        if ((Config::HYG2_FIX & Config::HYG2_PS_TIME) && time_up.load(std::memory_order_relaxed))
            return lowest_score;

        preliminary_scores.push_back(score);

        // lowest_score = std::min(score,lowest_score);
        if (score < lowest_score)
        {
            lowest_score = score;
            best_move = move;
            // Beta improved — update PV
            if (score > alpha)
                updatePV(move, cur_depth);
        }

        beta = std::min(beta, lowest_score);

        // Check for a beta cutoff
        if (beta <= alpha)
        {
            if (i != 0)
                updateMoveCacheForBetaCutoff(zobrist, current_state.castling_rights, current_state.ep_square, move, moves_list, state_history);

            if (Config::HIST_H1 & 1)
                presearch_cutoff_history_h1(current_state, move, prevMove, cur_depth, depth_limit, capture_move);
            else if (!capture_move)
            {
                storeKillerMove(cur_depth, move);
                historyHeuristics[current_state.turn][move.from_square][move.to_square] += (depth_limit - cur_depth) * (depth_limit - cur_depth);
                if (Config::ENABLE_THREAT_HIST)
                    threat_hist_update(current_state.turn, node_threats_of(current_state), move.from_square, move.to_square, (depth_limit - cur_depth) * (depth_limit - cur_depth), false);
                counterMoves[prevMove.from_square][prevMove.to_square] = move;
                cmh_ref(current_state.turn, prevMove, move, current_state) += 4 * (depth_limit - cur_depth) * (depth_limit - cur_depth);
                if (Config::ENABLE_PIECE_CONTHIST)
                    pieceContHist[current_state.turn][pcont_ctx_key(prevMove, current_state)][pcont_ent_key(move, current_state)] += 4 * (depth_limit - cur_depth) * (depth_limit - cur_depth);
            }
            else if (Config::ENABLE_CAPTURE_HIST)
            {
                capture_hist_ref(current_state.turn, move.from_square, move.to_square, current_state) += (depth_limit - cur_depth) * (depth_limit - cur_depth);
            }

            return lowest_score;
        }
    }

    // Check if no moves are available, inidicating a game ending move was made previously
    if (lowest_score == 9999999 - static_cast<int>(state_history.size()))
    {

        if (is_checkmate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns,
                         current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
        {
            return lowest_score;
        }
        else if (is_stalemate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns,
                              current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
        {
            return 0;
        }
    }

    bool en_passant_move = is_en_passant(best_move.from_square, best_move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
    bool capture_move = is_capture(best_move.from_square, best_move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

    if (!capture_move)
    {
        if (!(Config::HIST_H1 & 1))
            historyHeuristics[current_state.turn][best_move.from_square][best_move.to_square] += (depth_limit - cur_depth);
        else if (lowest_score < beta_in)   // only a best move that improved the bound, through the saturating update
            hist_update(historyHeuristics[current_state.turn][best_move.from_square][best_move.to_square], hist_bonus(depth_limit - cur_depth));
    }

    return lowest_score;
}

int qSearch(int alpha, int beta, int cur_depth, int qDepth, const TimePoint &t0, std::vector<BoardState> &state_history, std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, Move prevMove, int &num_iterations, bool is_maximizing)
{
    qsearchVisits++;
    if (is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, state_history.back()))
    {
        return 0;
    }
    if (time_up.load(std::memory_order_relaxed))
    {
        return 0;
    }
    else if (Config::NODE_LIMIT > 0 && num_iterations >= Config::NODE_LIMIT)
    {
        time_up.store(true, std::memory_order_relaxed);
        return 0;
    }
    else if (nodes_since_time_check++ >= Config::TIME_CHECK_NODES)
    {
        nodes_since_time_check = 0;

        if (search_clock_expired(t0))   // the hard limit, or TM_ITER_CAP's iteration cap
        {
            time_up.store(true, std::memory_order_relaxed);
        }
    }

    if (qDepth >= Config::MAX_QDEPTH)
    {
        // A checkmated position at the q-depth cap must score as mate, not as a static eval (the in-check test below is
        // never reached from here). Same mate convention as the in-check branch.
        if (Config::FIX_QS_CHECK)
        {
            const BoardState &hs = state_history.back();
            if (is_check(hs.turn, hs.occupied, hs.queens | hs.rooks, hs.queens | hs.bishops, hs.kings, hs.knights, hs.pawns, hs.occupied_colour[!hs.turn]) &&
                buildMoveListFromReordered(state_history, zobrist, cur_depth + qDepth, prevMove).empty())
            {
                ++g_fixcnt_qsmate;
                const int plies = static_cast<int>(state_history.size());
                int eval = hs.turn ? 9999999 - plies : -9999999 + plies;
                if (Config::side_to_play)
                    eval = -eval;
                return eval;
            }
        }
        LAZY_SITE(LZ_QHORIZON, alpha, beta, -qDepth, 0, is_maximizing);
        int horizon_eval = eval_by_mode(Config::QSTANDPAT_EVAL_MODE, state_history, zobrist, num_iterations);
        LAZY_SITE_END();
        if (Config::ENABLE_CORR_HIST && Config::ENABLE_CORRHIST_QSEARCH)
            horizon_eval += corrhist_correction(state_history.back(), is_maximizing ? 1 : 0);
        if (Config::CORR2 && Config::CORR2_QS)
            horizon_eval += corr2_root(state_history.back(), is_maximizing ? 1 : 0);
        if (Config::ENABLE_QUIET_PROBE) {
            ++g_qterm_horizon; g_qterm_horizon_tsum += g_capg_tension;
            if (g_capg_tension > 0) ++g_qterm_horizon_active;
        }
        return horizon_eval;
    }

    BoardState current_state = state_history.back();
    increment_node_count_with_decay(num_iterations);
    int cache_result;
    if (!Config::DISABLE_QCACHE && probeQCache(zobrist, current_state.castling_rights, current_state.ep_square, alpha, beta, cache_result))
    {
        return cache_result;
    }

    int moveNum = static_cast<int>(state_history.size());
    uint64_t cur_hash = zobrist;

    bool currently_in_check = is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops, current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]);

    if (currently_in_check)
    {
        std::vector<Move> &moves_list = buildMoveListFromReordered(state_history, zobrist, cur_depth + qDepth, prevMove);

        if (moves_list.empty())
        {
            int eval = 0;

            if (is_stalemate(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns,
                             current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn))
            {
                return 0;
            }

            if (current_state.turn)
            {
                eval = 9999999 - moveNum;
            }
            else
            {
                eval = -9999999 + moveNum;
            }
            if (Config::side_to_play)
                eval = -eval;

            return eval;
        }
        int best = is_maximizing ? -9999999 + moveNum : 9999999 - moveNum;

        for (size_t i = 0; i < moves_list.size(); ++i)
        {
            Move &move = moves_list[i];

            bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

            // Acquire the zobrist hash for the new position if the given move was made
            bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

            // Assuming `updateZobristHashForMove` is defined elsewhere and works similarly
            updateZobristHashForMove(
                zobrist,
                move.from_square,
                move.to_square,
                capture_move,
                current_state.pawns,
                current_state.knights,
                current_state.bishops,
                current_state.rooks,
                current_state.queens,
                current_state.kings,
                current_state.occupied_colour[true],
                current_state.occupied_colour[false],
                move.promotion);

            // bool currently_in_check = is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops, current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]);
            make_move(state_history, position_count, move, zobrist, capture_move);
            int score = qSearch(alpha, beta, cur_depth, qDepth + 1, t0, state_history, position_count, zobrist, move, num_iterations, !is_maximizing);
            unmake_move(state_history, position_count, zobrist);

            zobrist = cur_hash;

            if (is_maximizing)
            {
                if (score > best)
                    best = score;
                if (best > alpha)
                    alpha = best;
                if (best >= beta)
                    return best; // beta cutoff
            }
            else
            {
                if (score < best)
                    best = score;
                if (best < beta)
                    beta = best;
                if (best <= alpha)
                    return best; // alpha cutoff
            }
        }
        return best;
    }

    // Lazy eval (LAZY_V2 bit 1): the stand-pat cutoff below may take the eval's estimate, and cuts at once with it.
    const bool lazy_qs = (Config::LAZY_V2 & 1) && !((Config::LAZY_V2_GUARDS & 2) && beta - alpha > 1);
    // The corrections are read before the eval, so a lazy exit is decided on the corrected value (see lazy_request).
    const int qcorr_ch = (Config::ENABLE_CORR_HIST && Config::ENABLE_CORRHIST_QSEARCH) ? corrhist_correction(current_state, is_maximizing ? 1 : 0) : 0;
    const int qcorr_c2 = (Config::CORR2 && Config::CORR2_QS) ? corr2_root(current_state, is_maximizing ? 1 : 0) : 0;
    if (lazy_qs)
        lazy_request(is_maximizing, (is_maximizing ? beta : alpha) - qcorr_ch - qcorr_c2, LAZY_SITE_QS);
    LAZY_SITE(LZ_QS, alpha, beta, -qDepth, 0, is_maximizing);
    int static_eval = eval_by_mode(Config::QSTANDPAT_EVAL_MODE, state_history, zobrist, num_iterations);
    LAZY_SITE_END();
    if (lazy_qs)
        lazy_request_end();
    static_eval += qcorr_ch;
    if (Config::CORR2 && Config::CORR2_QS)
    {
        const int raw = static_eval;
        static_eval += qcorr_c2;
        ++g_corr2_sp_seen;
        g_corr2_sp_flips += is_maximizing ? ((raw >= beta) != (static_eval >= beta)) : ((raw <= alpha) != (static_eval <= alpha));
    }
    if (lazy_qs && g_lazy_fired && (is_maximizing ? static_eval < beta : static_eval > alpha))
        ++g_lazy_nocut;
    // Quietness probe: capture THIS node's tension before the move loop recurses and overwrites the global.
    int qprobe_tension = Config::ENABLE_QUIET_PROBE ? g_capg_tension : 0;
    if (is_maximizing)
    {
        if (static_eval >= beta)
        {
            if (Config::ENABLE_QUIET_PROBE) { ++g_qterm_standpat; g_qterm_standpat_tsum += qprobe_tension; if (qprobe_tension > 0) ++g_qterm_standpat_active; }
            return static_eval; // Fail-hard beta cutoff
        }
        if (static_eval > alpha)
            alpha = static_eval;
        if (Config::ENABLE_QDELTA && !Config::ENABLE_QDELTA_PERMOVE && static_eval < alpha - Config::DELTA_MARGIN)
            return static_eval; // Optional delta pruning
    }
    else
    {
        if (static_eval <= alpha)
        {
            if (Config::ENABLE_QUIET_PROBE) { ++g_qterm_standpat; g_qterm_standpat_tsum += qprobe_tension; if (qprobe_tension > 0) ++g_qterm_standpat_active; }
            return static_eval; // Fail-hard alpha cutoff
        }
        if (static_eval < beta)
            beta = static_eval;
        if (Config::ENABLE_QDELTA && !Config::ENABLE_QDELTA_PERMOVE && static_eval > beta + Config::DELTA_MARGIN)
            return static_eval; // Optional delta pruning
    }

    int best = is_maximizing ? -9999999 + moveNum : 9999999 - moveNum;
    // Stand-pat seed (ENABLE_QSTANDPAT_SEED): SF seeds bestValue = static_eval so a node that searches
    // captures but improves on nothing still returns the value the mover could get by STANDING PAT, and a
    // node that futility-prunes every move never returns a phantom ±mate. Ours left `best` at ±mate, which
    // (measured) returns short-of-standpat on 14% of searched nodes and a fake-mate on ~59%. Off = the
    // ±mate init = byte-identical.
    if (Config::ENABLE_QSTANDPAT_SEED) best = static_eval;

    std::vector<Move> &moves_list = buildNoisyMoveList(zobrist, state_history, cur_depth + qDepth, qDepth, prevMove);

    for (size_t i = 0; i < moves_list.size(); ++i)
    {
        Move &move = moves_list[i];

        bool en_passant_move = is_en_passant(move.from_square, move.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);

        // Acquire the zobrist hash for the new position if the given move was made
        bool capture_move = is_capture(move.from_square, move.to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

        // Per-capture futility: skip a capture only when even WINNING THE VICTIM cannot reach the bound, so
        // the margin sits ON TOP of the captured value instead of replacing it. Placed before the zobrist
        // update so a skip leaves the hash untouched. Promotions and en-passant are exempt (their swing is not
        // the value standing on the destination square); in-check nodes never reach here (handled above).
        // move.promotion == 1 means "not a promotion" (move_gen.h pushes 1 for every non-promotion and
        // 2..5 for the real thing) -- testing against 0 here made this block unreachable.
        if (Config::ENABLE_QDELTA_PERMOVE && Config::ENABLE_QDELTA && capture_move && !en_passant_move && move.promotion <= 1)
        {
            int victim = get_value_at(move.to_square, current_state);
            int pm_margin = Config::QDELTA_PERMOVE_MARGIN > 0 ? Config::QDELTA_PERMOVE_MARGIN : Config::DELTA_MARGIN;
            ++g_qdelta_permove_seen;
            if (is_maximizing)
            {
                if (static_eval + pm_margin + victim <= alpha)
                {
                    ++g_qdelta_permove_fires;
                    // SF: a pruned move still contributes its optimistic bound to best (fail-soft correctness).
                    if (Config::ENABLE_QSTANDPAT_SEED && static_eval + pm_margin + victim > best)
                        best = static_eval + pm_margin + victim;
                    continue;
                }
            }
            else
            {
                if (static_eval - pm_margin - victim >= beta)
                {
                    ++g_qdelta_permove_fires;
                    if (Config::ENABLE_QSTANDPAT_SEED && static_eval - pm_margin - victim < best)
                        best = static_eval - pm_margin - victim;
                    continue;
                }
            }
        }

        // Assuming `updateZobristHashForMove` is defined elsewhere and works similarly
        updateZobristHashForMove(
            zobrist,
            move.from_square,
            move.to_square,
            capture_move,
            current_state.pawns,
            current_state.knights,
            current_state.bishops,
            current_state.rooks,
            current_state.queens,
            current_state.kings,
            current_state.occupied_colour[true],
            current_state.occupied_colour[false],
            move.promotion);
        // std::cout << (int)move.from_square << " | " << (int)move.to_square << std::endl;
        // bool currently_in_check = is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops, current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]);
        make_move(state_history, position_count, move, zobrist, capture_move);
        // int test_score = get_board_evaluation(state_history, zobrist, num_iterations);
        int score = qSearch(alpha, beta, cur_depth, qDepth + 1, t0, state_history, position_count, zobrist, move, num_iterations, !is_maximizing);
        unmake_move(state_history, position_count, zobrist);

        /* if(score < 0){
            std::cout << test_score << " | " << score << " | " << create_fen(current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks,
                                current_state.queens, current_state.kings, current_state.occupied, current_state.occupied_colour[true],
                                current_state.occupied_colour[false], current_state.promoted, current_state.castling_rights,
                                current_state.ep_square, current_state.turn) << std::endl;
        }
        std::cout << std::endl;*/
        zobrist = cur_hash;

        if (is_maximizing)
        {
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
                return best; // beta cutoff
            }
        }
        else
        {
            if (score < best)
                best = score;
            if (best < beta)
                beta = best;
            if (best <= alpha)
            {
                ++g_q_fh_total;
                if (i == 0)
                    ++g_q_fh_first;
                g_q_cut_idx_sum += (long)i;
                return best; // alpha cutoff
            }
        }
    }

    if (moves_list.empty())
    {
        if (Config::ENABLE_QUIET_PROBE) ++g_qterm_quiet;   // no captures existed => genuinely quiet
        return static_eval;
    }
    if (Config::ENABLE_QUIET_PROBE) {
        ++g_qterm_searched; g_qterm_searched_tsum += qprobe_tension; if (qprobe_tension > 0) ++g_qterm_searched_active;
        // Bug (a)/(b) sizing: would SF's `bestValue=static_eval` seed have changed this return?
        bool fake_mate = is_maximizing ? (best <= -9000000 + 100000) : (best >= 9000000 - 100000);
        bool short_of_standpat = is_maximizing ? (best < static_eval) : (best > static_eval);
        if (fake_mate) ++g_qbug_fakemate;
        else if (short_of_standpat) { ++g_qbug_short; g_qbug_short_gap += std::abs(static_eval - best); }
    }
    return best;
}

inline void sortSearchDataByScore(SearchData &data)
{
    // moves_list and the grouped scores must be the same length for the index reorder below. They are
    // equal whenever this is called (the grouping makes the old three-way drift impossible), so clamping
    // to the shorter is a safety net that is byte-identical in practice.
    size_t n = std::min(data.moves_list.size(), data.scores.size());

    // Create index vector
    std::vector<size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);

    // Sort indices based on scores (descending). Under the persistent table this becomes SF's two-level
    // key: this iteration's score first, the previous iteration's as the tiebreak. Level 1 is entirely
    // this-iteration and level 2 entirely previous-iteration, so depths are never compared against each
    // other and a shallow score cannot outrank a deep one. stable_sort so equal keys -- in particular the
    // block of unproven sentinels -- keep the order the previous iteration left them in.
    if (Config::ENABLE_ROOT_TABLE)
    {
        // Level-2 choice matters more than it looks. SF's `previousScore` is last iteration's top_score,
        // which for a chronic fail-low move is ITSELF the sentinel -- so the whole fail-low block ties on
        // both levels and stable_sort merely freezes the previous order, discarding the fine-grained
        // ordering those moves used to get from their real fail-soft scores. Keying level 2 on last_real
        // instead orders the block by the most recent MEASURED value, which still never compares against a
        // this-iteration score because level 1 has already separated the two groups.
        const bool l2_last_real = Config::ROOT_SORT_L2_LASTREAL;
        const bool l1_last_real = Config::ROOT_SORT_L1_LASTREAL;
        std::stable_sort(indices.begin(), indices.end(),
                         [&](size_t a, size_t b)
                         {
                             // Level 1 by most recent measured score: keeps the table's bookkeeping but
                             // restores value ordering among the fail-low majority, which the sentinel key
                             // flattens into a single block.
                             if (l1_last_real)
                             {
                                 if (data.scores[a].last_real != data.scores[b].last_real)
                                     return data.scores[a].last_real > data.scores[b].last_real;
                                 return data.scores[a].top_score > data.scores[b].top_score;
                             }
                             if (data.scores[a].top_score != data.scores[b].top_score)
                                 return data.scores[a].top_score > data.scores[b].top_score;
                             if (l2_last_real)
                                 return data.scores[a].last_real > data.scores[b].last_real;
                             return data.scores[a].prev_score > data.scores[b].prev_score;
                         });
    }
    else
    {
        std::sort(indices.begin(), indices.end(),
                  [&](size_t a, size_t b)
                  {
                      return data.scores[a].top_score > data.scores[b].top_score;
                  });
    }

    // Helper lambda to reorder any vector by indices
    auto reorder = [&](auto &vec)
    {
        using T = typename std::decay<decltype(vec[0])>::type;
        std::vector<T> temp(n);
        for (size_t i = 0; i < n; ++i)
            temp[i] = std::move(vec[indices[i]]);
        vec = std::move(temp);
    };

    // Reorder the moves and their grouped scores together (one permutation each instead of four).
    reorder(data.moves_list);
    reorder(data.scores);
    dbg_searchdata("sortSearchDataByScore", data);
}

/*
    Sorts [lo, hi) of a SearchData descending by top_score, keeping moves and grouped scores parallel.
    Same index-permutation form as sortSearchDataByScore, restricted to a sub-range so the root tail's
    two provenance groups can be ordered without ever being compared against each other.
*/
inline void sortSearchDataRange(SearchData &data, size_t lo, size_t hi)
{
    size_t n = std::min(data.moves_list.size(), data.scores.size());
    if (hi > n)
        hi = n;
    if (lo >= hi)
        return;

    std::vector<size_t> indices(hi - lo);
    std::iota(indices.begin(), indices.end(), lo);
    std::sort(indices.begin(), indices.end(),
              [&](size_t a, size_t b)
              {
                  return data.scores[a].top_score > data.scores[b].top_score;
              });

    std::vector<Move> moves_tmp(indices.size());
    std::vector<RootScore> scores_tmp(indices.size());
    for (size_t i = 0; i < indices.size(); ++i)
    {
        moves_tmp[i] = std::move(data.moves_list[indices[i]]);
        scores_tmp[i] = std::move(data.scores[indices[i]]);
    }
    for (size_t i = 0; i < indices.size(); ++i)
    {
        data.moves_list[lo + i] = std::move(moves_tmp[i]);
        data.scores[lo + i] = std::move(scores_tmp[i]);
    }
}

inline void descending_sort_wrapper(const SearchData &preSearchData, SearchData &mainSearchData)
{
    // mainSearchData carries the previous iteration's full move list (moves_list) with its real searched
    // scores (cutoff length <= N); preSearchData holds a fresh shallow pre-pass score for every move.
    // Keep main's first `count` real entries, fill the rest of the tail from the pre-pass, then sort the
    // tail. Grouping the scores makes the move<->score correspondence atomic, so the old length-drift and
    // out-of-bounds swap/copy (the corruption crash) are structurally impossible. Bail if nothing to do.
    size_t common = std::min(mainSearchData.scores.size(), mainSearchData.moves_list.size());
    if (common == 0)
        return;

    // Find the max-scoring entry among the real searched prefix and swap it (move + grouped scores) to
    // the front. Searching only the common prefix keeps the swap in bounds.
    int max_index = 0;
    int max_value = mainSearchData.scores[0].top_score;
    for (size_t i = 1; i < common; ++i)
    {
        if (mainSearchData.scores[i].top_score > max_value)
        {
            max_value = mainSearchData.scores[i].top_score;
            max_index = static_cast<int>(i);
        }
    }
    if (max_index != 0)
    {
        std::swap(mainSearchData.moves_list[0], mainSearchData.moves_list[max_index]);
        std::swap(mainSearchData.scores[0], mainSearchData.scores[max_index]);
    }

    // Number of real searched entries to keep from main; the tail beyond it comes from the pre-pass.
    size_t count = std::min(mainSearchData.scores.size(), preSearchData.scores.size());

    // Build the tail (everything after the front): main's remaining moves, paired with main's real
    // searched scores for the first count-1 of them and the fresh pre-pass scores beyond that.
    std::vector<Move> moves_sub(mainSearchData.moves_list.begin() + 1, mainSearchData.moves_list.end());
    std::vector<RootScore> scores_sub(mainSearchData.scores.begin() + 1, mainSearchData.scores.end());
    if (preSearchData.scores.size() > count)
    {
        const size_t first_pre = scores_sub.size();
        scores_sub.insert(scores_sub.end(), preSearchData.scores.begin() + count, preSearchData.scores.end());
        for (size_t k = first_pre; k < scores_sub.size(); ++k)
            scores_sub[k].from_presearch = true;
    }

    // Keep the scores parallel to the moves (drop any score-only overhang). No-op in the normal case.
    if (scores_sub.size() > moves_sub.size())
        scores_sub.resize(moves_sub.size());

    SearchData sub_data;
    sub_data.moves_list = std::move(moves_sub);
    sub_data.scores = std::move(scores_sub);

    // Sort the tail descending by top_score. Split mode orders the two provenance groups separately and
    // concatenates trusted-first: entries carrying the previous iteration's real searched scores occupy
    // sub_data[0, real_len), pre-pass entries the remainder, and the two are never compared. Note this
    // also stops a previously-searched move that failed low (upper bound near alpha, i.e. known bad) from
    // sinking below an unscored move, which the single sort does today.
    if (Config::ENABLE_ROOT_SORT_SPLIT)
    {
        size_t real_len = mainSearchData.scores.empty() ? 0 : mainSearchData.scores.size() - 1;
        if (real_len > sub_data.moves_list.size())
            real_len = sub_data.moves_list.size();
        sortSearchDataRange(sub_data, 0, real_len);
        sortSearchDataRange(sub_data, real_len, sub_data.moves_list.size());
    }
    else
    {
        sortSearchDataByScore(sub_data);
    }

    // Write the sorted tail back after the front entry, growing main to the full length if needed.
    if (mainSearchData.scores.size() < sub_data.scores.size() + 1)
        mainSearchData.scores.resize(sub_data.scores.size() + 1);

    std::copy(sub_data.moves_list.begin(), sub_data.moves_list.end(), mainSearchData.moves_list.begin() + 1);
    std::copy(sub_data.scores.begin(), sub_data.scores.end(), mainSearchData.scores.begin() + 1);
    dbg_searchdata("descending_sort_wrapper", mainSearchData);
}

inline void ascending_sort(std::vector<int> &values, std::vector<Move> &moves)
{
    size_t count = values.size(); // number of valid entries
    if (moves.size() < count)
    {
        throw std::runtime_error("Mismatch: 'moves' must be at least as long as 'values'");
    }

    // Generate sorted indices for the valid prefix
    std::vector<size_t> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(),
              [&](size_t a, size_t b)
              {
                  return values[a] < values[b];
              });

    // Reorder moves[0:count] based on sorted indices
    std::vector<Move> sorted_moves(count);
    for (size_t i = 0; i < count; ++i)
    {
        sorted_moves[i] = std::move(moves[indices[i]]);
    }

    // Place sorted prefix back into moves[0:count]
    std::move(sorted_moves.begin(), sorted_moves.end(), moves.begin());

    // values is unchanged in size and content, so no need to touch it
}

inline uint8_t get_piece_type(uint8_t square, std::vector<BoardState> &state_history)
{

    BoardState current_state = state_history.back();
    uint64_t mask = (BB_SQUARES[square]);

    if (current_state.pawns & mask)
    {
        return PAWN;
    }
    else if (current_state.knights & mask)
    {
        return KNIGHT;
    }
    else if (current_state.bishops & mask)
    {
        return BISHOP;
    }
    else if (current_state.rooks & mask)
    {
        return ROOK;
    }
    else if (current_state.queens & mask)
    {
        return QUEEN;
    }
    else if (current_state.kings & mask)
    {
        return KING;
    }
    else
    {
        return 0;
    }
}

inline bool relevant_pin_exists(std::vector<BoardState> &state_history, bool probe)
{

    BoardState current_state = state_history.back();

    // uint64_t relevant_pins = 0;
    uint64_t bb = ~current_state.kings;
    uint64_t candidates = 0;

    uint8_t white_king = __builtin_ctzll(current_state.kings & current_state.occupied_colour[true]);
    uint64_t queen_attacks_from_square = (BB_DIAG_ATTACKS[white_king][BB_DIAG_MASKS[white_king] & current_state.occupied] | BB_RANK_ATTACKS[white_king][BB_RANK_MASKS[white_king] & current_state.occupied] |
                                          BB_FILE_ATTACKS[white_king][BB_FILE_MASKS[white_king] & current_state.occupied]) /* & current_state.occupied_colour[true] */;

    candidates |= queen_attacks_from_square;
    /* while(queen_attacks_from_square){
        uint8_t current_square = __builtin_ctzll(queen_attacks_from_square);
        queen_attacks_from_square &= queen_attacks_from_square - 1;

        relevant_pawns |= BB_SQUARES[current_square];
    } */

    uint8_t black_king = __builtin_ctzll(current_state.kings & current_state.occupied_colour[false]);
    queen_attacks_from_square = (BB_DIAG_ATTACKS[black_king][BB_DIAG_MASKS[black_king] & current_state.occupied] | BB_RANK_ATTACKS[black_king][BB_RANK_MASKS[black_king] & current_state.occupied] |
                                 BB_FILE_ATTACKS[black_king][BB_FILE_MASKS[black_king] & current_state.occupied]) /*  & current_state.occupied_colour[false] */;

    candidates |= queen_attacks_from_square;
    /* while(queen_attacks_from_square){
uint8_t current_square = __builtin_ctzll(queen_attacks_from_square);
queen_attacks_from_square &= queen_attacks_from_square - 1;

relevant_pawns |= BB_SQUARES[current_square];
} */

    if (current_state.occupied_colour[true] & current_state.queens)
    {
        uint8_t white_queen = __builtin_ctzll(current_state.queens & current_state.occupied_colour[true]);
        queen_attacks_from_square = (BB_DIAG_ATTACKS[white_queen][BB_DIAG_MASKS[white_queen] & current_state.occupied] | BB_RANK_ATTACKS[white_queen][BB_RANK_MASKS[white_queen] & current_state.occupied] |
                                     BB_FILE_ATTACKS[white_queen][BB_FILE_MASKS[white_queen] & current_state.occupied]) /*  & current_state.occupied_colour[true] */;
        candidates |= queen_attacks_from_square;
        /* if(probe)
            std::cout << "CANDIDATES:" << candidates << "; " << queen_attacks_from_square << ";" << std::endl; */
    }

    if (current_state.occupied_colour[false] & current_state.queens)
    {
        uint8_t black_queen = __builtin_ctzll(current_state.queens & current_state.occupied_colour[false]);
        queen_attacks_from_square = (BB_DIAG_ATTACKS[black_queen][BB_DIAG_MASKS[black_queen] & current_state.occupied] | BB_RANK_ATTACKS[black_queen][BB_RANK_MASKS[black_queen] & current_state.occupied] |
                                     BB_FILE_ATTACKS[black_queen][BB_FILE_MASKS[black_queen] & current_state.occupied]) /* & current_state.occupied_colour[false] */;
        candidates |= queen_attacks_from_square;
        /* if(probe)
            std::cout << "CANDIDATES:" << candidates << "; " << queen_attacks_from_square << ";" << std::endl; */
    }

    bb &= candidates & current_state.occupied;
    if (probe)
        std::cout << "BITMASK:" << bb << ";" << std::endl;
    while (bb)
    {
        uint8_t current_square = __builtin_ctzll(bb);
        bb &= bb - 1;

        bool is_white = current_state.occupied_colour[true] & BB_SQUARES[current_square];

        uint64_t own_pieces = is_white ? current_state.occupied_colour[true] : current_state.occupied_colour[false];
        uint64_t opp_pieces = is_white ? current_state.occupied_colour[false] : current_state.occupied_colour[true];

        // Get sliding attackers
        uint64_t rank_pieces = BB_RANK_MASKS[current_square] & current_state.occupied;
        uint64_t file_pieces = BB_FILE_MASKS[current_square] & current_state.occupied;
        uint64_t diag_pieces = BB_DIAG_MASKS[current_square] & current_state.occupied;

        uint64_t attackers = ((BB_RANK_ATTACKS[current_square][rank_pieces] & (current_state.queens | current_state.rooks)) |
                              (BB_FILE_ATTACKS[current_square][file_pieces] & (current_state.queens | current_state.rooks)) |
                              (BB_DIAG_ATTACKS[current_square][diag_pieces] & (current_state.queens | current_state.bishops))) &
                             opp_pieces;

        while (attackers)
        {
            uint8_t attacker_square = __builtin_ctzll(attackers);
            attackers &= attackers - 1;

            uint8_t attacker_type = get_piece_type(attacker_square, state_history);
            uint64_t behind_mask = attacks_mask(!is_white, current_state.occupied ^ BB_SQUARES[current_square], attacker_square, attacker_type) &
                                   ~attacks_mask(!is_white, current_state.occupied, attacker_square, attacker_type) & own_pieces;

            while (behind_mask)
            {
                uint8_t pinned_to_sq = __builtin_ctzll(behind_mask);
                behind_mask &= behind_mask - 1;

                uint8_t pinned_piece_type = get_piece_type(current_square, state_history);
                uint8_t pinned_to_piece_type = get_piece_type(pinned_to_sq, state_history);
                // Consider it relevant if pinned to king, queen, or rook
                if (pinned_piece_type == PAWN)
                {
                    if (pinned_to_piece_type == KING)
                    {
                        if (probe)
                            std::cout << (int)pinned_to_sq << " | " << (int)current_square << std::endl;
                        return true;
                    }
                }
                else if (pinned_to_piece_type == KING || pinned_to_piece_type == QUEEN || pinned_to_piece_type == ROOK)
                {
                    if (probe)
                        std::cout << (int)pinned_to_sq << " | " << (int)current_square << std::endl;
                    return true;
                    // relevant_pins |= BB_SQUARES[current_square];
                }
            }
        }
    }
    return false;
    // return relevant_pins;
}

// Empty-board rook and bishop lines through each square, for the sniper alignment test below. Built on first use, which is
// always after the attack tables are filled.
struct SliderLines
{
    uint64_t rook[64], bishop[64];
    SliderLines()
    {
        for (int s = 0; s < 64; ++s)
        {
            rook[s] = BB_RANK_ATTACKS[s][0] | BB_FILE_ATTACKS[s][0];
            bishop[s] = BB_DIAG_ATTACKS[s][0];
        }
    }
};

/* relevant_pin_exists seen from the other end. The scan finds a piece P on a king or queen line that an enemy slider attacks,
   with an own king, queen or rook T directly behind it (only a king, if P is a pawn). That is P being the only piece between T
   and an enemy slider on T's line, so for each such T: enemy sliders on its empty-board lines, and the single piece between.
   A piece next to a king, or to each side's lowest-square queen, is on the scan's candidate lines by construction; for any
   other target the candidate lines are built (as the scan builds them) and checked. */
inline bool relevant_pin_exists_fast(const BoardState &s)
{
    static const SliderLines lines;
    const uint64_t occ = s.occupied;
    uint64_t candidates = 0;
    bool candidates_built = false;
    for (int side = 0; side < 2; ++side)
    {
        const bool white = side != 0;
        const uint64_t own = s.occupied_colour[white], opp = s.occupied_colour[!white];
        const uint64_t enemy_rook_like = (s.queens | s.rooks) & opp, enemy_bishop_like = (s.queens | s.bishops) & opp;
        if (!(enemy_rook_like | enemy_bishop_like))
            continue;
        const uint64_t own_queens = s.queens & own;
        const uint64_t first_queen = own_queens & (0 - own_queens);
        for (uint64_t targets = (s.kings | s.queens | s.rooks) & own; targets; targets &= targets - 1)
        {
            const uint8_t t = __builtin_ctzll(targets);
            uint64_t snipers = (lines.rook[t] & enemy_rook_like) | (lines.bishop[t] & enemy_bishop_like);
            uint64_t pinned = 0;
            for (; snipers; snipers &= snipers - 1)
            {
                const uint64_t b = betweenPieces(t, __builtin_ctzll(snipers)) & occ;
                if (b && !(b & (b - 1)))
                    pinned |= b;
            }
            const uint64_t t_bb = BB_SQUARES[t];
            const bool to_king = (t_bb & s.kings) != 0;
            pinned &= own & ~s.kings;
            if (!to_king)
                pinned &= ~s.pawns;
            if (!pinned)
                continue;
            if (to_king || t_bb == first_queen)
                return true;
            if (!candidates_built)
            {
                const uint8_t kings_sq[2] = {(uint8_t)__builtin_ctzll(s.kings & s.occupied_colour[true]), (uint8_t)__builtin_ctzll(s.kings & s.occupied_colour[false])};
                for (uint8_t k : kings_sq)
                    candidates |= BB_DIAG_ATTACKS[k][BB_DIAG_MASKS[k] & occ] | BB_RANK_ATTACKS[k][BB_RANK_MASKS[k] & occ] | BB_FILE_ATTACKS[k][BB_FILE_MASKS[k] & occ];
                for (int c = 1; c >= 0; --c)
                    if (s.occupied_colour[c] & s.queens)
                    {
                        const uint8_t q = __builtin_ctzll(s.queens & s.occupied_colour[c]);
                        candidates |= BB_DIAG_ATTACKS[q][BB_DIAG_MASKS[q] & occ] | BB_RANK_ATTACKS[q][BB_RANK_MASKS[q] & occ] | BB_FILE_ATTACKS[q][BB_FILE_MASKS[q] & occ];
                    }
                candidates_built = true;
            }
            if (pinned & candidates)
                return true;
        }
    }
    return false;
}

// The LMR pin test on the position after the move. PIN_FAST picks the targeted form; 2 runs both and aborts on any difference.
inline bool relevant_pin(std::vector<BoardState> &state_history)
{
    if (!Config::PIN_FAST)
        return relevant_pin_exists(state_history, false);
    const bool fast = relevant_pin_exists_fast(state_history.back());
    if (Config::PIN_FAST == 2 && fast != relevant_pin_exists(state_history, false))
    {
        BoardState s = state_history.back();   // create_fen takes non-const references
        std::cerr << "PIN_FAST mismatch (fast " << fast << ") at " << create_fen(s.pawns, s.knights, s.bishops, s.rooks, s.queens, s.kings, s.occupied,
                     s.occupied_colour[true], s.occupied_colour[false], s.promoted, s.castling_rights, s.ep_square, s.turn) << std::endl;
        std::abort();
    }
    return fast;
}

// `ply` is the probed position's game ply (state_history.size() with it on top), which converts a stored mate back
// from its distance form (FIX_TT_MATE; a no-op otherwise).
inline void use_tt_entry(TTEntry &entry, int &score, bool &using_tt, int alpha, int beta, int &num_iterations, bool is_maximizing, bool use_extra_precautions,
                         int halfmove_clock, int ply)
{
    using_tt = false;

    // FIX_TT_R50: near the 50-move limit whether the draw arrives depends on the path, so a stored score may not hold here
    if (Config::FIX_TT_R50 && halfmove_clock >= 90)
        return;

    const int stored = tt_score_from_entry(entry.score, ply);
    if (entry.flag == TTFlag::EXACT)
    {
        score = stored;
        using_tt = true;
        increment_node_count_with_decay(num_iterations);
        FIXCNT_TT_CUT(alpha, beta);
        return;
    }

    if (entry.flag == TTFlag::LOWERBOUND && stored >= beta)
    {
        score = stored;
        using_tt = true;
        increment_node_count_with_decay(num_iterations);
        FIXCNT_TT_CUT(alpha, beta);
        return;
    }

    if (entry.flag == TTFlag::UPPERBOUND && stored <= alpha)
    {
        score = stored;
        using_tt = true;
        increment_node_count_with_decay(num_iterations);
        FIXCNT_TT_CUT(alpha, beta);
        return;
    }
}

inline void use_tt_entry1(TTEntry &entry, int &score, bool &using_tt, int alpha, int beta, int &num_iterations, bool is_maximizing, bool use_extra_precautions)
{
    using_tt = false;

    /* if(!(use_extra_precautions && entry.alpha <= alpha && entry.beta >= beta)){
        return;
    } */
    if (entry.flag == TTFlag::EXACT)
    {
        score = entry.score;
        using_tt = true;
        increment_node_count_with_decay(num_iterations);
        return;
    }
    else
    {
        if (is_maximizing)
        {
            if (entry.flag == TTFlag::LOWERBOUND && entry.score >= beta /* && entry.beta >= beta */)
            {
                score = entry.score;
                using_tt = true;
                increment_node_count_with_decay(num_iterations);
                return;
            }
            else if (entry.flag == TTFlag::UPPERBOUND && entry.score <= alpha && entry.alpha <= alpha)
            {
                score = entry.score;
                using_tt = true;
                increment_node_count_with_decay(num_iterations);
                return;
            }
        }
        else
        {
            if (entry.flag == TTFlag::LOWERBOUND && entry.score >= beta && entry.beta >= beta)
            {
                score = entry.score;
                using_tt = true;
                increment_node_count_with_decay(num_iterations);
                return;
            }
            else if (entry.flag == TTFlag::UPPERBOUND && entry.score <= alpha /* && entry.alpha <= alpha */)
            {
                score = entry.score;
                using_tt = true;
                increment_node_count_with_decay(num_iterations);
                return;
            }
        }
    }
}

inline void increment_node_count_with_decay(int &num_iterations)
{
    num_iterations++;
    if (!Config::ENABLE_HISTORY_DECAY)
        return;
    if (num_iterations % Config::DECAY_INTERVAL != 0)
        return;
    if (!(Config::HIST_H1 & 4))   // HIST_H1 bit 4 ages these two once per search instead (ageHistoryPerSearch)
    {
        decayHistoryHeuristics();
        if (Config::ENABLE_CAPTURE_HIST)
            decayCaptureHistory();
    }

    // A multiple of DECAY_INTERVAL * 16 is also a multiple of DECAY_INTERVAL, so this test only needs to run here.
    if ((num_iterations % (Config::DECAY_INTERVAL * 16)) == 0)
    {
        if (Config::CONT_FORM)
            decayContHistF();
        else
            decayCounterMoveHeuristics();
        if (Config::ENABLE_CONT_HIST_2PLY)
            decayContHist2();
        if (Config::ENABLE_PIECE_CONTHIST)
            decayPieceContHist();
        if (Config::ENABLE_THREAT_HIST)
            decayThreatHist();
    }
}

// The repetition test for a position's repetition key (is_repetition below builds the key from the position's own castling
// rights and en passant square; search v2's early pruning builds it from the move before the move is made).
inline bool is_repetition_key(const std::unordered_map<uint64_t, int> &position_count, uint64_t key, const int repetition_count)
{
    int count = 0;
    if (!(Config::REP_FILTER && g_rep_in_search) || rep_filter_has(key))
    {
        auto it = position_count.find(key);
        count = (it == position_count.end()) ? 0 : it->second;
    }
    else if (Config::REP_FILTER == 2)
    {
        auto it = position_count.find(key);
        if (it != position_count.end() && it->second > 0)
        {
            std::cerr << "REP_FILTER miss: key " << key << " count " << it->second << std::endl;
            std::abort();
        }
    }
    int pre_root = -1;   // occurrences before the root; resolved lazily below in map mode
    if (Config::REP_STACK && g_rep_in_search)
    {
        // HYG_FIX bit HYG_REP_NULL (S2-11): inside a null-move search only the path after the innermost null counts, and
        // the game before the root does not (g_rep_null_floor is set only under that bit).
        int scan_floor = 0;
        if (g_rep_null_floor >= 0)
        {
            scan_floor = g_rep_null_floor;
            count = 0;
        }
        // The map holds only the game before the root; add this position's occurrences on the current search path.
        pre_root = count;
        for (int i = g_rep_len - 1; i >= scan_floor; --i)
        {
            count += (g_rep_path[i].key == key);
            if (g_rep_path[i].irreversible)
                break;
        }
    }
    if (count < repetition_count)
        return false;
    if (!(Config::FIX_REP_KEY & 2) || count > repetition_count)
        return ++g_fixcnt_rep, true;
    // Exactly repetition_count occurrences: a draw only if all of them lie inside the search. An occurrence from the game
    // before the root can still be avoided by the opponent, so it needs one more repeat.
    if (pre_root < 0)
    {
        auto pre = g_pre_root_counts.find(key);
        pre_root = (pre == g_pre_root_counts.end()) ? 0 : pre->second;
    }
    const bool rep = pre_root == 0;
    g_fixcnt_rep += rep;
    return rep;
}

inline bool is_repetition(const std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist_key, const int repetition_count, const BoardState &state)
{
    PROF_BLOCK(PROF_REPETITION);
    return is_repetition_key(position_count, repetition_key(zobrist_key, state.castling_rights, state.ep_square), repetition_count);
}

inline bool isUnsafeForNullMovePruning(BoardState current_state)
{

    // 1. In check? Disable null move pruning
    /* if (is_check(current_state.turn, current_state.occupied, current_state.queens | current_state.rooks, current_state.queens | current_state.bishops, current_state.kings, current_state.knights, current_state.pawns, current_state.occupied_colour[!current_state.turn]))
        return true; */

    // 2. Low material check — define material weight function
    /* int material = 0;

    material += __builtin_popcountll(current_state.occupied_colour[current_state.turn] & current_state.pawns) * values[PAWN];
    material += __builtin_popcountll(current_state.occupied_colour[current_state.turn] & current_state.knights) * values[KNIGHT];
    material += __builtin_popcountll(current_state.occupied_colour[current_state.turn] & current_state.bishops) * values[BISHOP];
    material += __builtin_popcountll(current_state.occupied_colour[current_state.turn] & current_state.rooks) * values[ROOK];
    material += __builtin_popcountll(current_state.occupied_colour[current_state.turn] & current_state.queens) * values[QUEEN];


    if (material < MIN_MATERIAL_FOR_NULL_MOVE) {
        // Very low material — risky for null move pruning
        return true;
    } */

    // 3. Additional zugzwang heuristics (optional)

    // Acquire the number of pieces on the board not including the kings
    int pieceNum = __builtin_popcountll(current_state.occupied_colour[current_state.turn]) - 1;

    const bool legacy_unsafe = ((current_state.occupied_colour[current_state.turn] & current_state.queens) == 0)
                                   ? (pieceNum < 7)
                                   : (pieceNum < 4);
    if (Config::NULL_NPM_GUARD == 0)
        return legacy_unsafe;

    // Non-pawn material guard (POT brief §5.1): pawns never count, as in v2's phase. Counters record only the
    // positions where the new rule DISAGREES with the legacy one, i.e. exactly where it changes the search.
    bool unsafe;
    if (Config::NULL_NPM_GUARD == 3)
    {
        const uint64_t mine = current_state.occupied_colour[current_state.turn];
        const int npm = 3250 * __builtin_popcountll(mine & current_state.knights) +
                        3450 * __builtin_popcountll(mine & current_state.bishops) +
                        5000 * __builtin_popcountll(mine & current_state.rooks) +
                        10000 * __builtin_popcountll(mine & current_state.queens);
        unsafe = npm < Config::NULL_NPM_MIN;
    }
    else
    {
        unsafe = pe_pawns_only(current_state);
        if (Config::NULL_NPM_GUARD == 2)
            unsafe = unsafe || legacy_unsafe;
    }
    if (unsafe && !legacy_unsafe)
        ++g_pe_null_refused;
    else if (!unsafe && legacy_unsafe)
        ++g_pe_null_allowed;
    if (unsafe)
        return true;

    // 4. (Optional) Check for fortress / locked structure heuristics

    // Passed all checks — safe to null prune
    return false;
}

/*
 * The material scale of the LMR product schedule: 1.5 with most material on the board, rising to 2.25 near the endgame,
 * 2.0 neutral (the product is multiplied by 2.0 / scale). Light endgames (phase_score >= 117: pawn endings, minor endings,
 * a single rook) return 0, meaning "keep the old depth table", unless FIX_LMR_EG gives them a scale.
 */
inline double lmr_phase_scale(const BoardState &cs)
{
    int phase = 0;
    phase += 4 * __builtin_popcountll(cs.queens);
    phase += 2 * __builtin_popcountll(cs.rooks);
    phase += 1 * __builtin_popcountll(cs.bishops | cs.knights);

    const int phase_score = 128 * (MAX_PHASE - phase) / MAX_PHASE;
    if (phase_score <= 24)
        return 1.5;
    if (phase_score <= 64)
        return 1.75;
    if (phase_score <= 96)
        return 2.0;
    if (phase_score < 117)
        return 2.25;
    return Config::FIX_LMR_EG ? Config::FIX_LMR_EG / 100.0 : 0.0;
}

inline int reduced_search_depth(int depth_limit, int cur_depth, bool is_in_relavent_pin, int move_number, BoardState current_state)
{

    /* if(is_in_relavent_pin && depth_limit < 5)
        return depth_limit; */

    if (depth_limit < 4)
        return depth_limit; // No reduction for shallow depths

    // Adjust move number so 1 and 2 map to no reduction
    int adjusted_move = std::max(move_number - 2, 1);
    int base = depth_reduction(depth_limit);

    // Re-derive the base from the node's own remaining depth (see ENABLE_LMR_REMDEPTH). The same tuned
    // curve supplies the reduction in plies, scaled, and is never allowed to consume the child's last ply.
    if (Config::ENABLE_LMR_REMDEPTH)
    {
        int rem = std::clamp(depth_limit - cur_depth, 0, 63);
        int red = (rem - Config::ACTIVE->DEPTH_REDUCTION[rem]) * Config::LMR_REMDEPTH_SCALE / 100;
        red = std::clamp(red, 0, std::max(rem - 2, 0));
        base = depth_limit - red;
    }

    const double scale = lmr_phase_scale(current_state);
    if (scale == 0.0)
        return base;   // a light endgame keeps the old depth table
    if (Config::LMR_SHAPE == 1)
    {
        // Classical Stockfish schedule: reduction = log(remaining) x log(move number), keyed on the node's
        // OWN remaining depth. log(rem) collapses the reduction toward zero near the horizon by itself --
        // which is what makes remaining-depth indexing affordable -- while the product amplifies it where
        // there is depth left to give back. The phase modulation is kept, normalised so scale 2.0 is neutral.
        int rem = std::clamp(depth_limit - cur_depth, 0, 63);
        int red = LMR_PRODUCT_RED[rem][std::min(adjusted_move, 63)];
        red = static_cast<int>(red * 2.0 / scale);
        red = std::clamp(red, 0, std::max(rem - 2, 0));
        int rp = depth_limit - red - Config::LMR_EXTRA;
        if (is_in_relavent_pin)
        {
            if (rp <= cur_depth + 1)
                rp = cur_depth + 2;
            rp = std::min(depth_limit, rp);
        }
        return std::max(rp, 2);
    }

    double move_factor = std::log2(adjusted_move);
    int r = static_cast<int>(base - (move_factor / scale)) - Config::LMR_EXTRA;

    if (is_in_relavent_pin)
    {
        if (r <= cur_depth + 1)
        {
            r = cur_depth + 2;
        }
        r = std::min(depth_limit, r);
    }

    return std::max(r, 2); // Ensure at least 4 ply is searched
}

/*
 * LMR_FRAC 2 (S5 Stack D, Stage 2): the depth-graded target depth of a reduced move. The log product at LMR_FRAC_DIV's
 * scale in 1/1024 ply (LMR_FRAC_RED), times the material scale, less the history term h1024 (1/1024 ply, positive =
 * reduce less), clamped so the child keeps at least one ply, then rounded once to the nearest ply. Where
 * reduced_search_depth applies no product (shallow nodes, light endgames, LMR_SHAPE 0) it returns depth_limit: no
 * graded reduction.
 */
inline int lmr_frac_graded_target(int depth_limit, int cur_depth, int move_number, const BoardState &cs, int h1024)
{
    const int rem = std::clamp(depth_limit - cur_depth, 0, 63);
    if (depth_limit < 4 || rem < 3 || Config::LMR_SHAPE != 1)
        return depth_limit;
    const double scale = lmr_phase_scale(cs);
    if (scale == 0.0)
        return depth_limit;
    const int adjusted_move = std::max(move_number - 2, 1);
    long g = static_cast<long>(LMR_FRAC_RED[rem][std::min(adjusted_move, 63)] * 2.0 / scale) - h1024;
    g = std::clamp(g, 0L, 1024L * (rem - 2));
    return depth_limit - static_cast<int>((g + 512) >> 10);
}

inline void updatePV(Move move, int cur_depth)
{
#ifdef FIXCNT_BUILD
    {
        ++g_cnt_pv_copies;
        const int n = pv_length[cur_depth + 1];
        if (!g_pv_written[cur_depth + 1] && n > 0)
        {
            ++g_cnt_pv_stale;
            g_cnt_pv_stale_moves += n;
            g_pv_stale_from[cur_depth] = 1;
        }
        else
            g_pv_stale_from[cur_depth] = (g_pv_written[cur_depth + 1] && g_pv_stale_from[cur_depth + 1] >= 0) ? g_pv_stale_from[cur_depth + 1] + 1 : -1;
        g_pv_written[cur_depth] = true;
    }
#endif
    pv_table[cur_depth][0] = move;
    for (int j = 0; j < pv_length[cur_depth + 1]; ++j)
        pv_table[cur_depth][j + 1] = pv_table[cur_depth + 1][j];
    pv_length[cur_depth] = pv_length[cur_depth + 1] + 1;
}

// Promote a move from the list to a given index (if found beyond that index)
inline void promoteMove(std::vector<Move> &moves, const Move &move, size_t promoteToIndex, size_t &indexIncrement)
{
    auto it = std::find(moves.begin(), moves.end(), move);
    if (it != moves.end())
    {
        size_t foundIndex = std::distance(moves.begin(), it);
        if (foundIndex > promoteToIndex + indexIncrement)
        {
            Move temp = *it;
            moves.erase(it);
            moves.insert(moves.begin() + promoteToIndex + indexIncrement, temp);
            indexIncrement++;
        }
    }
}

/*
    Promotes a transposition-table cutoff move within the QUIET region of an already-ordered move list.

    The list arrives captures-first (SEE/MVV-ordered) with quiets after. A TT move that is itself a capture
    is deliberately left where it is: hoisting it ahead of better-scoring captures is the shape the
    2026-07-03 ordering audit identified as the reason the original TT-move experiment failed. A quiet TT
    move moves to the front of the quiet region -- ahead of the killer/counter promotions, behind every
    capture.

    Parameters:
        moves         - ordered move list, modified in place
        move          - the TT cutoff move (callers skip the default {0,0,0} "no move")
        current_state - the board state the list was generated from, for capture detection
    Returns: true when the move was found and repositioned.
*/
inline bool promoteMoveWithinQuiets(std::vector<Move> &moves, const Move &move, const BoardState &current_state)
{
    auto it = std::find(moves.begin(), moves.end(), move);
    if (it == moves.end())
        return false;

    size_t quiet_start = moves.size();
    for (size_t i = 0; i < moves.size(); ++i)
    {
        if (!is_capture(moves[i].from_square, moves[i].to_square, current_state.occupied_colour[!current_state.turn], is_en_passant(moves[i].from_square, moves[i].to_square, current_state.ep_square, current_state.occupied, current_state.pawns)))
        {
            quiet_start = i;
            break;
        }
    }

    // Below quiet_start the move is a capture (leave it); at quiet_start it already leads the quiets.
    size_t foundIndex = std::distance(moves.begin(), it);
    if (foundIndex <= quiet_start)
        return false;

    Move temp = *it;
    moves.erase(it);
    moves.insert(moves.begin() + quiet_start, temp);
    return true;
}

// FIX_KILLER_SPLICE: on a move-gen cache hit, insert killer 1, killer 2 and the counter move (in that order; past ply 63 the counter
// alone, as before) at the first slots after the leading move and the captures that follow it. The moves in between shift down one
// place, so the best quiet and every capture keep their order instead of being swapped back to a killer's old slot. Sets
// firstNonCapture / indexIncrement as the swap splice does (indexIncrement counts the killers placed, not the counter).
static inline void insert_killers_after_captures(std::vector<Move> &moves, const BoardState &s, int cur_ply, const Move &prevMove,
                                                 size_t &firstNonCapture, size_t &indexIncrement)
{
    firstNonCapture = 1;
    while (firstNonCapture < moves.size() &&
           is_capture(moves[firstNonCapture].from_square, moves[firstNonCapture].to_square, s.occupied_colour[!s.turn],
                      is_en_passant(moves[firstNonCapture].from_square, moves[firstNonCapture].to_square, s.ep_square, s.occupied, s.pawns)))
        ++firstNonCapture;
    auto place = [&](const Move &m)
    {
        const size_t slot = firstNonCapture + indexIncrement;
        if (slot >= moves.size())
            return false;
        auto it = std::find(moves.begin() + slot, moves.end(), m);
        if (it == moves.end())
            return false;
        std::rotate(moves.begin() + slot, it, it + 1);
        return true;
    };
    const Move counter = counterMoves[prevMove.from_square][prevMove.to_square];
    if (cur_ply > 63)
    {
        place(counter);
        return;
    }
    indexIncrement += place(killerMoves[cur_ply][0]);
    indexIncrement += place(killerMoves[cur_ply][1]);
    if (!(counter == killerMoves[cur_ply][0]) && !(counter == killerMoves[cur_ply][1]))
        place(counter);
}

inline std::vector<Move> &buildMoveListFromReordered(std::vector<BoardState> &state_history, uint64_t zobrist, int cur_ply, Move prevMove)
{
    PROF_BLOCK(PROF_MG_CACHE); // whole main-search move-list build; MOVEGEN (a cache miss) is nested inside

    move_gen_visits++;
    BoardState current_state = state_history.back();
    // uint64_t zobrist2 = zobrist;
    // zobrist = generateZobristHash(current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.occupied_colour[true], current_state.occupied_colour[false], current_state.turn);

    // if (zobrist != zobrist2)
    // std::cout << create_fen(current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[false], current_state.promoted, current_state.castling_rights, current_state.ep_square, current_state.turn) << std::endl;

    // Per-ply working buffer: this node's move list lives here for its whole lifetime; deeper nodes
    // use deeper buffers, so it is never overwritten while we iterate it. fillMoveGenCache takes a
    // synchronous snapshot of the cache into it (no surviving reference into the cache slot). A ply
    // beyond the pool (cannot happen at real depth) falls back to a shared buffer.
    std::vector<Move> &cached_moves =
        (cur_ply >= 0 && cur_ply < MOVE_POOL_PLIES) ? g_moveBuf[cur_ply] : g_moveBufFallback;
    fillMoveGenCache(zobrist, current_state.castling_rights, current_state.ep_square, cached_moves);
    // A capture-only list left by search v2's lazy generation is not this position's full list: regenerate it.
    if (Config::SV2_LAZY_GEN && cached_moves.size() != 0 && moveGenCacheState(zobrist, current_state.castling_rights, current_state.ep_square) == 2)
        cached_moves.clear();
    if (cached_moves.size() != 0)
    {
        move_gen_cache_hits++;
        if (cached_moves.size() > 1)
        {
            FIXCNT_SPLICE_HIT();

            size_t firstNonCapture = 0;
            // int firstKillerMoveUsed = false;
            size_t indexIncrement = 0;

            if (Config::FIX_KILLER_SPLICE)
                insert_killers_after_captures(cached_moves, current_state, cur_ply, prevMove, firstNonCapture, indexIncrement);
            else
            {
                for (size_t i = 0; i < cached_moves.size(); ++i)
                {
                    if (!is_capture(cached_moves[i].from_square, cached_moves[i].to_square, current_state.occupied_colour[!current_state.turn], is_en_passant(cached_moves[i].from_square, cached_moves[i].to_square, current_state.ep_square, current_state.occupied, current_state.pawns)))
                    {
                        firstNonCapture = static_cast<int>(i);
                        break;
                    }
                }

                if (firstNonCapture == 0)
                    firstNonCapture = 1;

                if (cur_ply > 63)
                {
                    auto cm = std::find(cached_moves.begin(), cached_moves.end(), counterMoves[prevMove.from_square][prevMove.to_square]);

                    if (cm != cached_moves.end())
                    {
                        size_t foundIndex = std::distance(cached_moves.begin(), cm);
                        if (foundIndex > firstNonCapture)
                        {
                            FIXCNT_SPLICE(cached_moves[firstNonCapture + indexIncrement], current_state);
                            std::iter_swap(cm, cached_moves.begin() + firstNonCapture + indexIncrement);
                        }
                    }
                }
                else
                {
                    auto km1 = std::find(cached_moves.begin(), cached_moves.end(), killerMoves[cur_ply][0]);

                    if (km1 != cached_moves.end())
                    {
                        size_t foundIndex = std::distance(cached_moves.begin(), km1);
                        if (foundIndex > firstNonCapture)
                        {
                            FIXCNT_SPLICE(cached_moves[firstNonCapture], current_state);
                            std::iter_swap(km1, cached_moves.begin() + firstNonCapture);
                            indexIncrement++;
                        }
                    }

                    auto km2 = std::find(cached_moves.begin(), cached_moves.end(), killerMoves[cur_ply][1]);

                    if (km2 != cached_moves.end())
                    {
                        size_t foundIndex = std::distance(cached_moves.begin(), km2);
                        if (foundIndex > firstNonCapture)
                        {
                            FIXCNT_SPLICE(cached_moves[firstNonCapture + indexIncrement], current_state);
                            std::iter_swap(km2, cached_moves.begin() + firstNonCapture + indexIncrement);
                            indexIncrement++;
                        }
                    }

                    if (!(counterMoves[prevMove.from_square][prevMove.to_square] == killerMoves[cur_ply][0]) && !(counterMoves[prevMove.from_square][prevMove.to_square] == killerMoves[cur_ply][1]))
                    {
                        auto cm = std::find(cached_moves.begin(), cached_moves.end(), counterMoves[prevMove.from_square][prevMove.to_square]);

                        if (cm != cached_moves.end())
                        {
                            size_t foundIndex = std::distance(cached_moves.begin(), cm);
                            if (foundIndex > firstNonCapture)
                            {
                                FIXCNT_SPLICE(cached_moves[firstNonCapture + indexIncrement], current_state);
                                std::iter_swap(cm, cached_moves.begin() + firstNonCapture + indexIncrement);
                            }
                        }
                    }
                }
            }

            // Lazy re-sort of the stale quiet tail (everything after the pinned captures + killers/counter).
            // The cached order was frozen when this node was first searched; when LMP prunes the late quiets,
            // re-rank them against the CURRENT history so genuinely-good quiets escape the pruned tail. The
            // cheap path bubbles the top-K to the front. Both act on the returned copy only (the cached order
            // is left intact and refreshed by beta-cutoff promotion).
            //
            // The full stable_sort never runs: RESORT_AFTER_REUSES defaults to a reuse count no node reaches.
            // That is deliberate -- whenever it is lowered enough to fire it WORSENS ordering, costing nodes at
            // fixed depth (4 reuses: WAC 243->241, +7.3% nodes; 16: 240, +0.8%; 64: byte-identical, never fires).
            // The frozen cached order carries this node's own beta-cutoff promotions, which rank quiets better
            // here than a global history table does; re-sorting discards that node-local signal.
            if (Config::ENABLE_LAZY_RESORT)
            {
                uint64_t mvKey = make_move_cache_key(zobrist, current_state.castling_rights, current_state.ep_square);
                MoveEntry &entry = accessMutableMoveGenCache(mvKey, current_state.castling_rights, current_state.ep_square);
                int lci = entry.last_cutoff_index;
                size_t quiet_start = firstNonCapture + indexIncrement;
                bool do_topk = (lci > Config::LAZY_RESORT_MIN_CUTOFF_IDX);
                bool do_full = (entry.reuse_count >= Config::RESORT_AFTER_REUSES) &&
                               (lci < 0 || lci > Config::LAZY_RESORT_MIN_CUTOFF_IDX);
                if ((do_topk || do_full) && quiet_start + 1 < cached_moves.size())
                {
                    int enemy_king_sq = -1;
                    if (Config::ENABLE_CHECK_ORDER)
                    {
                        uint64_t ek = current_state.kings & current_state.occupied_colour[!current_state.turn];
                        if (ek)
                            enemy_king_sq = 63 - __builtin_clzll(ek);
                    }
                    uint64_t node_threats = 0;
                    if (Config::ENABLE_THREAT_HIST)
                    {
                        uint64_t opp = current_state.occupied_colour[!current_state.turn];
                        node_threats = opponent_threats(!current_state.turn, current_state.pawns & opp, current_state.knights & opp,
                                                        current_state.bishops & opp, current_state.rooks & opp, current_state.queens & opp,
                                                        current_state.kings & opp, current_state.occupied);
                    }
                    size_t qn = cached_moves.size() - quiet_start;
                    thread_local std::vector<int> qs_reused;
                    std::vector<int> qs_own;
                    std::vector<int> &qs = Config::SCRATCH_REUSE ? qs_reused : qs_own;
                    qs.assign(qn, 0);
                    for (size_t t = 0; t < qn; ++t)
                    {
                        const Move &m = cached_moves[quiet_start + t];
                        qs[t] = score_quiet(m.from_square, m.to_square, m.promotion, current_state.turn, cur_ply, prevMove,
                                            current_state.occupied, current_state.pawns, current_state.knights,
                                            current_state.bishops, current_state.rooks, current_state.queens, enemy_king_sq, node_threats);
                    }
                    if (do_full)
                    {
                        std::vector<size_t> ord(qn);
                        std::iota(ord.begin(), ord.end(), 0);
                        std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b)
                                         { return qs[a] > qs[b]; });
                        std::vector<Move> reordered;
                        reordered.reserve(qn);
                        for (size_t t : ord)
                            reordered.push_back(cached_moves[quiet_start + t]);
                        std::copy(reordered.begin(), reordered.end(), cached_moves.begin() + quiet_start);
                        entry.reuse_count = 0;
                    }
                    else
                    {
                        int K = Config::PROMOTE_TOP_K;
                        for (int k = 0; k < K && (size_t)k < qn; ++k)
                        {
                            size_t best = (size_t)k;
                            for (size_t j = (size_t)k + 1; j < qn; ++j)
                                if (qs[j] > qs[best])
                                    best = j;
                            if (best != (size_t)k)
                            {
                                std::iter_swap(cached_moves.begin() + quiet_start + k, cached_moves.begin() + quiet_start + best);
                                std::swap(qs[k], qs[best]);
                            }
                        }
                    }
                }
                entry.reuse_count++;
            }

            /* if (cur_ply > 63) {
                Move cmove = counterMoves[prevMove.from_square][prevMove.to_square];
                promoteMove(cached_moves, cmove, firstNonCapture, indexIncrement);
            } else {
                Move k1 = killerMoves[cur_ply][0];
                Move k2 = killerMoves[cur_ply][1];
                Move cmove = counterMoves[prevMove.from_square][prevMove.to_square];

                // Promote killer 1
                promoteMove(cached_moves, k1, firstNonCapture, indexIncrement);


                // Promote killer 2 (skip if same as killer 1)
                if (!(k2 == k1)) {
                    promoteMove(cached_moves, k2, firstNonCapture, indexIncrement);
                }

                // Promote counter move if it's not equal to either killer
                if (!(cmove == k1) && !(cmove == k2)) {
                    promoteMove(cached_moves, cmove, firstNonCapture, indexIncrement);
                }
            } */
        }
        if (Config::ENABLE_TT_MOVE)
        {
            // Reads TTEntry::move, where the cutoff move has actually lived since the 07-08 store rework.
            // The former source, g_ttMoveTable, has no write site anywhere in the engine -- every lookup
            // returned the default {0,0,0}, which is why enabling this flag was byte-identical.
            TTEntry *tte = accessSearchEvalCache(zobrist, current_state.castling_rights, current_state.ep_square);
            if (tte != nullptr && tte->move.from_square != tte->move.to_square)
            {
                if (Config::TT_MOVE_POLICY == Config::TT_MOVE_POLICY_FRONT)
                {
                    promoteMoveToFront(cached_moves, tte->move);
                    ++g_tt_move_promotions;
                }
                else if (promoteMoveWithinQuiets(cached_moves, tte->move, current_state))
                    ++g_tt_move_promotions;
            }
        }
        return cached_moves;
    }

    // Cache miss: fillMoveGenCache cleared cached_moves; generate into the per-ply buffer (no alloc).
    cached_moves.reserve(64);

    generateLegalMovesReordered(cached_moves, current_state.castling_rights, ~0ULL, ~0ULL,
                                current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns, current_state.knights,
                                current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn, cur_ply, prevMove);

    MG_COUNT(++g_mg_gen_calls);
    MG_COUNT(g_mg_gen_moves += (long)cached_moves.size());

    /* int num_plies = static_cast<int>(state_history.size());
    int max_cache_size;
    // Code segment to control cache size
    if(num_plies < 30){
        max_cache_size = 1000000;
    }else if(num_plies < 50){
        max_cache_size = 1500000;
    }else if(num_plies < 75){
        max_cache_size = 2000000;
    }else{
        max_cache_size = 2500000;
    } */

    addToMoveGenCache(zobrist, /* max_cache_size * Config::ACTIVE->cache_size_multiplier ,*/ cached_moves, current_state.castling_rights, current_state.ep_square);
    if (Config::ENABLE_TT_MOVE)
    {
        TTEntry *tte = accessSearchEvalCache(zobrist, current_state.castling_rights, current_state.ep_square);
        if (tte != nullptr && tte->move.from_square != tte->move.to_square)
        {
            if (Config::TT_MOVE_POLICY == Config::TT_MOVE_POLICY_FRONT)
            {
                promoteMoveToFront(cached_moves, tte->move);
                ++g_tt_move_promotions;
            }
            else if (promoteMoveWithinQuiets(cached_moves, tte->move, current_state))
                ++g_tt_move_promotions;
        }
    }
    return cached_moves;
}

/*
    Decides whether a quiet checking move is worth searching in qsearch.

    Qsearch already admits captures only when see() >= 0; quiet checks are the one noisy category taken
    unconditionally, and most of the junk ones simply hang the checking piece -- the opponent captures and the
    line dies after we have paid to search it. see() cannot be reused here: it is keyed on the SQUARE and
    starts from get_value_at(to_square), which is zero for a quiet destination, so it does not know which piece
    is being moved. This applies the same intent with bitboard tests and no board copy, keeping the
    ENABLE_QCHECK_MASK path's advantage over the simulate path.

    A check is rejected when the destination is attacked by an enemy pawn (any non-pawn mover loses material
    outright), or when it is attacked at all and we do not defend it.

    Parameters:
        current_state - board state the move is generated from
        m             - the quiet checking move under consideration
    Returns: true when the check looks materially survivable and should be searched.
*/
inline bool quietCheckIsSafe(const BoardState &current_state, const Move &m)
{
    uint64_t from_bb = BB_SQUARES[m.from_square];
    uint8_t to = m.to_square;
    // Vacate the origin so a slider behind the mover is seen correctly through the square it leaves.
    uint64_t occ = current_state.occupied & ~from_bb;
    uint64_t enemy = current_state.occupied_colour[!current_state.turn] & occ;
    uint64_t own = current_state.occupied_colour[current_state.turn] & occ;

    // A pawn of the side to move standing on `to` would attack the same squares an enemy pawn attacks it
    // from, so the reverse mask locates the enemy pawns bearing on the destination.
    uint64_t enemy_pawn_attackers = BB_PAWN_ATTACKS[current_state.turn][to] & current_state.pawns & enemy;
    if (enemy_pawn_attackers != 0 && (current_state.pawns & from_bb) == 0)
        return false;

    // Level 1 stops here. The attacked-and-undefended rule below rejects checks the opponent can simply
    // take, but a check that hangs its piece is frequently a sacrifice and therefore the whole point of the
    // line -- at level 2 it costs more in solved tactics than it saves in nodes.
    if (Config::QCHECK_SAFE_LEVEL < Config::QCHECK_SAFE_UNDEFENDED)
        return true;

    uint64_t queens_and_rooks = (current_state.queens | current_state.rooks) & occ;
    uint64_t queens_and_bishops = (current_state.queens | current_state.bishops) & occ;
    uint64_t enemy_attackers = attackersMask(!current_state.turn, to, occ, queens_and_rooks, queens_and_bishops,
                                             current_state.kings & occ, current_state.knights & occ,
                                             current_state.pawns & occ, enemy);
    if (enemy_attackers == 0)
        return true;

    uint64_t own_defenders = attackersMask(current_state.turn, to, occ, queens_and_rooks, queens_and_bishops,
                                           current_state.kings & occ, current_state.knights & occ,
                                           current_state.pawns & occ, own);
    return own_defenders != 0;
}

/*
    Reports whether a quiet move gives check, including DISCOVERED checks, without copying the board.

    ENABLE_QCHECK_MASK tests only the moving piece's attacks from its destination, so it is structurally
    blind to a discovery -- moving a piece off a ray and letting a slider behind it give check. The simulate
    path would catch those, but only once its own defect is fixed (update_state takes `turn` BY VALUE, so the
    caller's copy never flips and is_check ends up asking whether the MOVER is in check), and it pays a full
    board update per quiet move.

    This rebuilds only the moving piece's type mask with the bit relocated from->to and asks who attacks the
    enemy king under that occupancy, which answers both cases in one query at close to mask cost.

    ⚠️ Castling is NOT covered: a quiet king move that castles delivers check with the ROOK, and only the
    king's from/to are modelled here. The mask path shares this gap; it is a known exclusion, not a silent
    one, and it is rare enough not to justify the extra branch in the hot loop.

    A plain capture is answered correctly too (qsearch's delta pruning asks it under HYG_FIX bit 1): the victim
    leaves its type mask first, so it is never read as one of the mover's attackers. En passant (the victim is
    not on the destination) and promotions (the mover is modelled as a pawn) are not covered.

    Parameters:
        current_state - board state the move is generated from
        m             - the quiet move (or plain capture) under consideration
    Returns: true when the move leaves the enemy king attacked.
*/
inline bool moveGivesCheckFast(const BoardState &current_state, const Move &m)
{
    uint64_t from_bb = BB_SQUARES[m.from_square];
    uint64_t to_bb = BB_SQUARES[m.to_square];
    uint64_t moved = from_bb | to_bb;
    uint64_t occ = (current_state.occupied & ~from_bb) | to_bb;

    uint8_t enemy_king = __builtin_ctzll(current_state.kings & current_state.occupied_colour[!current_state.turn]);

    // Lift a captured piece off its type mask (a quiet move's destination is empty, so nothing changes for it), then
    // relocate the mover inside whichever type mask holds it; the others pass through untouched.
    const uint64_t keep = ~to_bb;
    uint64_t pawns = current_state.pawns & keep;
    uint64_t knights = current_state.knights & keep;
    uint64_t bishops = current_state.bishops & keep;
    uint64_t rooks = current_state.rooks & keep;
    uint64_t queens = current_state.queens & keep;
    uint64_t kings = current_state.kings & keep;
    if (pawns & from_bb)
        pawns ^= moved;
    else if (knights & from_bb)
        knights ^= moved;
    else if (bishops & from_bb)
        bishops ^= moved;
    else if (rooks & from_bb)
        rooks ^= moved;
    else if (queens & from_bb)
        queens ^= moved;
    else
        kings ^= moved;

    uint64_t movers = (current_state.occupied_colour[current_state.turn] & ~from_bb) | to_bb;

    return attackersMask(current_state.turn, enemy_king, occ, (queens | rooks) & occ, (queens | bishops) & occ,
                         kings & occ, knights & occ, pawns & occ, movers & occ) != 0;
}

inline std::vector<Move> &buildNoisyMoveList(uint64_t zobrist, std::vector<BoardState> &state_history, int cur_ply, int qDepth, Move prevMove)
{
    PROF_BLOCK(PROF_QGEN); // whole qsearch move-list build (any generation it calls is nested inside)

    // Per-ply buffers (see g_moveBuf/g_noisyBuf): the returned noisy list lives in g_noisyBuf[ply]
    // for the caller's qsearch loop; the full list is snapshotted into g_moveBuf[ply] transiently to
    // filter from. Deeper qsearch nodes use deeper buffers, so neither is overwritten mid-iteration.
    bool in_pool = (cur_ply >= 0 && cur_ply < MOVE_POOL_PLIES);
    std::vector<Move> &noisy_moves = in_pool ? g_noisyBuf[cur_ply] : g_noisyBufFallback;
    noisy_moves.clear();

    // Parallel sort keys for the optional SEE re-sort (ENABLE_QSEE_RESORT). Only populated when enabled.
    std::vector<int> noisy_scores;
    if (Config::ENABLE_QSEE_RESORT)
        noisy_scores.reserve(16);

    BoardState current_state = state_history.back();

    std::vector<Move> &moves_list = in_pool ? g_moveBuf[cur_ply] : g_moveBufFallback;
    fillMoveGenCache(zobrist, current_state.castling_rights, current_state.ep_square, moves_list);
    // A capture-only list left by search v2's lazy generation lacks the losing captures, quiet promotions and en passant.
    if (Config::SV2_LAZY_GEN && moves_list.size() != 0 && moveGenCacheState(zobrist, current_state.castling_rights, current_state.ep_square) == 2)
        moves_list.clear();
    if (moves_list.size() == 0)
    {
        auto gen = [&](std::vector<Move> &out, bool noisy_only) {
            generateLegalMovesReordered(out, current_state.castling_rights, ~0ULL, ~0ULL,
                                        current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns, current_state.knights,
                                        current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn, cur_ply, prevMove, noisy_only);
        };
        gen(moves_list, Config::QGEN_NOISY_ONLY && !Config::QGEN_VERIFY);
        moves_list.reserve(64);
        if (Config::QGEN_VERIFY)
        {
            // The full list's noisy subset, in order, must equal the noisy-only list exactly.
            thread_local std::vector<Move> noisy_gen;
            noisy_gen.clear();
            gen(noisy_gen, true);
            std::vector<Move> expected;
            for (const Move &m : moves_list)
            {
                const bool ep = is_en_passant(m.from_square, m.to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
                if (m.promotion != 1 || is_capture(m.from_square, m.to_square, current_state.occupied_colour[!current_state.turn], ep))
                    expected.push_back(m);
            }
            bool same = expected.size() == noisy_gen.size();
            for (size_t k = 0; same && k < expected.size(); ++k)
                same = expected[k] == noisy_gen[k];
            ++g_qgen_verify_lists;
            if (!same && g_qgen_verify_mismatch++ == 0)
                std::cerr << "[qgen_verify] FIRST MISMATCH at " << create_fen(current_state.pawns, current_state.knights, current_state.bishops,
                             current_state.rooks, current_state.queens, current_state.kings, current_state.occupied, current_state.occupied_colour[true],
                             current_state.occupied_colour[false], current_state.promoted, current_state.castling_rights, current_state.ep_square,
                             current_state.turn) << " expected " << expected.size() << " moves, noisy-only " << noisy_gen.size() << std::endl;
        }
    }

    for (size_t i = 0; i < moves_list.size(); ++i)
    {

        bool en_passant_move = is_en_passant(moves_list[i].from_square, moves_list[i].to_square, current_state.ep_square, current_state.occupied, current_state.pawns);
        bool capture_move = is_capture(moves_list[i].from_square, moves_list[i].to_square, current_state.occupied_colour[!current_state.turn], en_passant_move);

        if (moves_list[i].promotion != 1)
        {
            noisy_moves.push_back(moves_list[i]);
            if (Config::ENABLE_QSEE_RESORT)
                noisy_scores.push_back(900000);
        }
        else if (capture_move)
        {
            if (en_passant_move)
            {
                noisy_moves.push_back(moves_list[i]);
                if (Config::ENABLE_QSEE_RESORT)
                    noisy_scores.push_back(500000);
            }
            else
            {
                // the square's exchange value, or this capture's own (SEE_PER_MOVE bit 2)
                int sv = (Config::SEE_PER_MOVE & 2) ? see_move(moves_list[i].from_square, moves_list[i].to_square, current_state.turn, current_state)
                                                    : see(moves_list[i].to_square, current_state.turn, current_state);
                if (sv >= 0)
                {
                    noisy_moves.push_back(moves_list[i]);
                    if (Config::ENABLE_QSEE_RESORT)
                        noisy_scores.push_back(500000 + sv);
                }
            }
        }
        else if (Config::ENABLE_QCHECK_DEPTH0 && qDepth > 0)
        {
            // Quiet move dropped past the first q-ply. Counted so the guard's reachability is provable
            // rather than inferred from an output fingerprint: a zero here means the branch never runs.
            ++g_qcheck_d0_skipped;
        }
        else
        {
            // Default (neither detector knob): quiet moves never enter qsearch. The former simulate-and-test path asked whether the
            // mover's own king was in check after a legal move, which is never true, so it admitted nothing while costing a board
            // update and an attack test per quiet move. Skipping quiets here gives the same result without that work.
            if (!Config::ENABLE_QCHECK_FULL && !Config::ENABLE_QCHECK_MASK)
                continue;
            // Quiet move: include it only if it gives check. ENABLE_QCHECK_DEPTH0 (the guard above)
            // drops quiet checks past the first q-ply. ENABLE_QCHECK_MASK detects a DIRECT check with a
            // bitboard attack test from the destination square (the moving piece's attacks from `to`
            // with `from` vacated, vs the enemy king) -- no board copy; misses discovered checks (the
            // standard accepted tradeoff). Default off = the original simulate-and-test path.
            bool move_is_check;
            if (Config::ENABLE_QCHECK_FULL)
            {
                // Direct AND discovered checks, no board copy. Counted against what the mask arm would have
                // found so the capability increment is observable rather than assumed.
                move_is_check = moveGivesCheckFast(current_state, moves_list[i]);
                if (Config::ENABLE_QCHECK_MASK_COMPARE)
                {
                    uint64_t from_bb = BB_SQUARES[moves_list[i].from_square];
                    uint8_t to = moves_list[i].to_square;
                    uint64_t occ_nomove = current_state.occupied & ~from_bb;
                    uint8_t ek = __builtin_ctzll(current_state.kings & current_state.occupied_colour[!current_state.turn]);
                    uint64_t atk = 0;
                    if (current_state.knights & from_bb)
                        atk = BB_KNIGHT_ATTACKS[to];
                    else if (current_state.pawns & from_bb)
                        atk = BB_PAWN_ATTACKS[current_state.turn][to];
                    else if (current_state.bishops & from_bb)
                        atk = BB_DIAG_ATTACKS[to][BB_DIAG_MASKS[to] & occ_nomove];
                    else if (current_state.rooks & from_bb)
                        atk = BB_RANK_ATTACKS[to][BB_RANK_MASKS[to] & occ_nomove] | BB_FILE_ATTACKS[to][BB_FILE_MASKS[to] & occ_nomove];
                    else if (current_state.queens & from_bb)
                        atk = BB_DIAG_ATTACKS[to][BB_DIAG_MASKS[to] & occ_nomove] | BB_RANK_ATTACKS[to][BB_RANK_MASKS[to] & occ_nomove] | BB_FILE_ATTACKS[to][BB_FILE_MASKS[to] & occ_nomove];
                    // Both directions. A non-zero missed count means the full detector is WRONG, not merely
                    // different -- the mask arm is a strict subset (direct checks) and must never win.
                    bool mask_says_check = (atk & BB_SQUARES[ek]) != 0;
                    if (move_is_check && !mask_says_check)
                        ++g_q_discovered_checks;
                    else if (!move_is_check && mask_says_check)
                        ++g_q_checks_missed;
                }
            }
            else // ENABLE_QCHECK_MASK (the only other way past the guard above)
            {
                uint64_t fromBB = BB_SQUARES[moves_list[i].from_square];
                uint8_t to = moves_list[i].to_square;
                uint64_t occ = current_state.occupied & ~fromBB;
                uint8_t enemy_king = __builtin_ctzll(current_state.kings & current_state.occupied_colour[!current_state.turn]);
                uint64_t atk = 0;
                if (current_state.knights & fromBB)
                    atk = BB_KNIGHT_ATTACKS[to];
                else if (current_state.pawns & fromBB)
                    atk = BB_PAWN_ATTACKS[current_state.turn][to];
                else if (current_state.bishops & fromBB)
                    atk = BB_DIAG_ATTACKS[to][BB_DIAG_MASKS[to] & occ];
                else if (current_state.rooks & fromBB)
                    atk = BB_RANK_ATTACKS[to][BB_RANK_MASKS[to] & occ] | BB_FILE_ATTACKS[to][BB_FILE_MASKS[to] & occ];
                else if (current_state.queens & fromBB)
                    atk = BB_DIAG_ATTACKS[to][BB_DIAG_MASKS[to] & occ] | BB_RANK_ATTACKS[to][BB_RANK_MASKS[to] & occ] | BB_FILE_ATTACKS[to][BB_FILE_MASKS[to] & occ];
                move_is_check = (atk & BB_SQUARES[enemy_king]) != 0;
            }

            if (move_is_check && Config::ENABLE_QCHECK_SAFE && !quietCheckIsSafe(current_state, moves_list[i]))
            {
                ++g_q_quiet_checks_unsafe;
            }
            else if (move_is_check)
            {
                // Quiet checks entering qsearch. Counted on the rare (taken) branch only: if this stays at
                // zero the noisy list is captures-only and ENABLE_QCHECK_DEPTH0 can have nothing to drop.
                ++g_q_quiet_checks_added;
                noisy_moves.push_back(moves_list[i]);
                if (Config::ENABLE_QSEE_RESORT)
                    noisy_scores.push_back(0);
            }
        }
    }

    // Optional SEE re-sort: promotions, then captures by SEE-descending, then quiet checks, for earlier
    // qsearch stand-pat cutoffs. Stable to preserve the main sort's tie-breaks within equal-score groups.
    if (Config::ENABLE_QSEE_RESORT && noisy_moves.size() > 1)
    {
        std::vector<size_t> idx(noisy_moves.size());
        for (size_t k = 0; k < idx.size(); ++k)
            idx[k] = k;
        std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b)
                         { return noisy_scores[a] > noisy_scores[b]; });
        std::vector<Move> sorted;
        sorted.reserve(noisy_moves.size());
        for (size_t k : idx)
            sorted.push_back(noisy_moves[k]);
        noisy_moves.swap(sorted);
    }

    return noisy_moves;
}

inline int get_q_search_eval(int alpha, int beta, int cur_depth, const TimePoint &t0, std::vector<BoardState> &state_history, BoardState current_state, std::unordered_map<uint64_t, int> &position_count, uint64_t zobrist, Move prevMove, int &num_iterations, bool is_maximizing)
{

    /* int cache_result = accessQCache(zobrist, current_state.castling_rights, current_state.ep_square);

    if (cache_result != 0){
        //eval_cache_hits++;
        num_iterations++;
        return cache_result;
    } */

    int result = qSearch(alpha, beta, cur_depth, 0, t0, state_history, position_count, zobrist, prevMove, num_iterations, is_maximizing);

    // Tag the q-search result with its bound type relative to the search window
    // so probeQCache can reuse it soundly.
    TTFlag flag;
    if (result <= alpha)
        flag = TTFlag::UPPERBOUND;
    else if (result >= beta)
        flag = TTFlag::LOWERBOUND;
    else
        flag = TTFlag::EXACT;

    // A fabricated abort value or a path-dependent draw must not be cached as an evaluation of the
    // position (see QCACHE_SOUND_STORE). qSearch returns a bare 0 on every path this guards, so a
    // non-zero result cannot be one of them -- testing that first keeps is_repetition, a hash lookup,
    // off the per-qsearch-entry hot path.
    bool unsound_store = Config::QCACHE_SOUND_STORE && (time_up.load(std::memory_order_relaxed) || (result == 0 && is_repetition(position_count, zobrist, Config::REPETITION_THRESHOLD, current_state)));

    if (!Config::DISABLE_QCACHE && !unsound_store)
        addToQCache(zobrist, result, flag, current_state.castling_rights, current_state.ep_square);

    return result;
}

inline int get_board_evaluation(std::vector<BoardState> &state_history, uint64_t zobrist, int &num_iterations)
{

    increment_node_count_with_decay(num_iterations);
    BoardState current_state = state_history.back();

    int cache_result = 0;

    /* if (USE_Q_SEARCH){
        cache_result = accessQCache(zobrist, current_state.castling_rights, current_state.ep_square);

        if (cache_result != 0){
            //eval_cache_hits++;
            return cache_result;
        }
    } */

    eval_visits++;
    // EVAL_CACHE_FORM (v2 only; v1 and its shadow arm keep form 0 as the frozen control):
    //   0 = the cache holds the value as returned (side_to_play flip and noise applied), so a value cached while searching
    //       for one side comes back with the wrong sign for the other (a bench that keeps the cache across positions of
    //       both colours sees it);
    //   1 = the cache holds the fixed Black-positive value; the flip and noise are applied after reading it;
    //   2 = 1, and a checkmate score is not cached (it holds the ply it was found at, wrong at any other ply).
    const int cache_form = (Config::EVAL_ARM == 1) ? Config::EVAL_CACHE_FORM : 0;
    // cache_result = accessCache(zobrist);
    // Lazy eval (Config::LAZY_V2, v2 cache forms only): the cache entry also carries the position's positional part.
    const bool lazy_on = Config::LAZY_V2 != 0 && cache_form != 0;
    int16_t cache_pos = INT16_MIN;
    if (!g_eval_light && (lazy_on ? accessCacheNewPos(eval_cache_key(zobrist, current_state.castling_rights, current_state.ep_square), cache_result, cache_pos)
                                  : accessCacheNew(eval_cache_key(zobrist, current_state.castling_rights, current_state.ep_square), cache_result)))
    {
        eval_cache_hits++;
        if (lazy_on)
            lazy_record(state_history, cache_pos == INT16_MIN ? LAZY_POS_NA : (int)cache_pos);
#ifdef LAZY_PROBE
        lazy_probe_hit(state_history, eval_cache_key(zobrist, current_state.castling_rights, current_state.ep_square));
#endif
        if (cache_form == 0)
            return cache_result;
        int r = Config::side_to_play ? -cache_result : cache_result;
        if (Config::EVAL_NOISE_SIGMA > 0 && r < 9000000 && r > -9000000)
            r += eval_noise(zobrist, Config::EVAL_NOISE_SIGMA);
        return r;
    }

    int total = 0;
    int moveNum = static_cast<int>(state_history.size());
    bool lazy_full = false;   // a full v2 eval ran, so g_v2_last_pos is this position's positional part

    const int mate = mate_state(zobrist, current_state.castling_rights, current_state.occupied, current_state.occupied_colour[true], current_state.occupied_colour[!current_state.turn], current_state.occupied_colour[current_state.turn], current_state.pawns,
                                current_state.knights, current_state.bishops, current_state.rooks, current_state.queens, current_state.kings, current_state.ep_square, current_state.turn);
    if (mate == 1)
    {
        if (current_state.turn)
        {
            total = 9999999 - moveNum;
        }
        else
        {
            total = -9999999 + moveNum;
        }
    }
    else if (mate == 2)
    {
        return 0;
    }
    else
    {
        // SF-oracle substitution (see namespace Oracle). Memoized by zobrist so only cache MISSES pay a
        // UCI round trip. An in-check position, an unavailable binary, or an unparsable reply all fall
        // back to our own eval and are counted -- never silently mixed.
        bool used_oracle = false;
        if (Config::ENABLE_ORACLE_EVAL)
        {
            auto it = Oracle::g_memo.find(zobrist);
            if (it != Oracle::g_memo.end())
            {
                total = it->second;
                used_oracle = true;
                ++Oracle::g_hits;
            }
            else if (Oracle::start())
            {
                std::string fen = create_fen(current_state.pawns, current_state.knights, current_state.bishops,
                                             current_state.rooks, current_state.queens, current_state.kings,
                                             current_state.occupied, current_state.occupied_colour[true],
                                             current_state.occupied_colour[false], current_state.promoted,
                                             current_state.castling_rights, current_state.ep_square,
                                             current_state.turn);
                double sf_pawns = 0.0;
                ++Oracle::g_calls;
                if (Oracle::eval_pawns(fen, sf_pawns))
                {
                    // SF: pawns, White-POV. Ours: millipawns, ABSOLUTE Black-positive (the side_to_play
                    // flip is applied below, by the shared path). Hence the negation.
                    // ORACLE_SCALE re-expresses SF's value on OUR eval's scale, so that our absolute
                    // pruning margins bite the same way they do on our own eval (see the knob's comment).
                    total = -(int)(sf_pawns * 1000.0 * (double)Config::ORACLE_SCALE / 100.0);
                    Oracle::g_memo[zobrist] = total;
                    used_oracle = true;
                }
                else
                    ++Oracle::g_fails;
            }
            if (!used_oracle)
                ++Oracle::g_fallbacks;
        }
        if (!used_oracle)
        {
            bool lazy_ask = lazy_on && g_lazy_req.active;
            if (lazy_ask && Config::LAZY_V2_GATE && lazy_gated(state_history))
            {
                lazy_ask = false;
                ++g_lazy_gated;
            }
            if (lazy_ask)
            {
                g_lazy_req.parent_pos = lazy_parent_pos(state_history);
                g_lazy_req.armed = true;
                g_lazy_fired = false;
                ++g_lazy_asks;
                g_lazy_asks_parent += g_lazy_req.parent_pos != LAZY_POS_NA;
                ++g_lazy_site_asks[g_lazy_site_id];
            }
            total = placement_and_piece_eval(moveNum, current_state.turn, current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks,
                                             current_state.queens, current_state.kings, current_state.occupied_colour[true], current_state.occupied_colour[false], current_state.occupied,
                                             current_state.castling_rights);
            if (lazy_ask)
                g_lazy_req.armed = false;
            if (lazy_ask && g_lazy_fired)
            {
                // A lazy estimate: the site takes it as its bound and cuts or prunes, so it is not cached, and this position
                // has no positional part on record for children (it will have none: nothing is searched under it).
                ++g_lazy_fires;
                ++g_lazy_site_fires[g_lazy_site_id];
                lazy_record(state_history, LAZY_POS_NA);
                return Config::side_to_play ? -total : total;
            }
            lazy_full = true;
        }
    }

    const int fixed_total = total;   // Black-positive, before the side flip and noise (what forms 1 and 2 cache)
    if (Config::side_to_play)
        total = -total;

    // Margin-sensitivity experiment (see eval_noise). Applied BEFORE the cache store so the hit and miss
    // paths agree. Mate scores are exempt -- perturbing a proven mate is not an eval-accuracy question.
    if (Config::EVAL_NOISE_SIGMA > 0 && total < 9000000 && total > -9000000)
        total += eval_noise(zobrist, Config::EVAL_NOISE_SIGMA);

    /* if(total == 23939){
        std::cout << create_fen(current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks,
                                current_state.queens, current_state.kings, current_state.occupied, current_state.occupied_colour[true],
                                current_state.occupied_colour[false], current_state.promoted, current_state.castling_rights,
                                current_state.ep_square, current_state.turn) << std::endl;
    } */

    /* if (create_fen(current_state.pawns, current_state.knights, current_state.bishops, current_state.rooks,
                                current_state.queens, current_state.kings, current_state.occupied, current_state.occupied_colour[true],
                                current_state.occupied_colour[false], current_state.promoted, current_state.castling_rights,
                                current_state.ep_square, current_state.turn) == "8/8/3R3P/4P1P1/5PK1/8/2k5/2q1b3 b - - 0 1"){
                                    std::cout << total << std::endl;

    } */

    /* int num_plies = moveNum;
    int max_cache_size;
    // Code segment to control cache size
    if(num_plies < 30){
        max_cache_size = 4000000;
    }else if(num_plies < 50){
        max_cache_size = 8000000;
    }else if(num_plies < 75){
        max_cache_size = 16000000;
    }else{
        max_cache_size = 32000000;
    } */

    // addToCache(zobrist, max_cache_size * Config::ACTIVE->cache_size_multiplier, total);
    if (!g_eval_light)
    {
        if (cache_form == 0)
            addToCacheNew(eval_cache_key(zobrist, current_state.castling_rights, current_state.ep_square), total);
        else if (!(cache_form == 2 && mate == 1))
        {
            if (lazy_on)
            {
                const int lp = lazy_full ? g_v2_last_pos : LAZY_POS_NA;
                const int16_t lp16 = (lp == LAZY_POS_NA || lp < -32767 || lp > 32767) ? INT16_MIN : (int16_t)lp;
                addToCacheNewPos(eval_cache_key(zobrist, current_state.castling_rights, current_state.ep_square), fixed_total, lp16);
            }
            else
                addToCacheNew(eval_cache_key(zobrist, current_state.castling_rights, current_state.ep_square), fixed_total);
        }
    }
    if (lazy_on)
        lazy_record(state_history, lazy_full ? g_v2_last_pos : LAZY_POS_NA);
#ifdef LAZY_PROBE
    lazy_probe_log(state_history, zobrist, eval_cache_key(zobrist, current_state.castling_rights, current_state.ep_square), moveNum, total);
#endif
    return total;
}

// Search v2 (SEARCH_ARM=1): included here, after every helper and table it uses (see search_v2.h).
#include "search_v2.cpp"
