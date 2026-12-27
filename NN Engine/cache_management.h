
#ifndef CACHE_MANAGEMENT_H
#define CACHE_MANAGEMENT_H


#include "cpp_bitboard.h"
#include "search_engine.h"
#include <vector>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cassert>
#include <iostream>
#include <thread>
#include <mutex>
#include <unordered_map>
#include <omp.h>
#include <numeric>
#include <execution>
#include <random>
#include <deque>
#include <string>
#include <cstring>
#include <optional>
#include <sstream>
#include <cstdlib>
#include <new>
#include <memory>
#if defined(__linux__)
#include <sys/mman.h>
#endif

// Define zobrist table, cache and insertion order for efficient hashing
extern uint64_t zobristTable[12][64];
extern uint64_t zobristTurn;

extern uint64_t castling_hash[4];
extern uint64_t ep_hash[65];

/* extern size_t CACHE_SIZE;  // example: 1M entries
extern uint64_t CACHE_MASK; */

/*
	Allocator for the large, randomly accessed tables (TT, q-cache, eval cache, move-gen cache). On Linux, memory is 2 MB
	aligned and marked MADV_HUGEPAGE before the vector first writes to it, so the kernel can back it with 2 MB pages: a random
	probe then needs far fewer TLB entries than with 4 KB pages. Elsewhere it is a plain allocation. Layout and contents are the
	same either way, so search results are identical on every platform.
*/
template <class T>
struct HugePageAllocator {
    using value_type = T;
    HugePageAllocator() noexcept = default;
    template <class U> HugePageAllocator(const HugePageAllocator<U> &) noexcept {}
#if defined(__linux__)
    T *allocate(std::size_t n) {
        constexpr std::size_t HUGE_PAGE = std::size_t(2) << 20;
        const std::size_t bytes = (n * sizeof(T) + HUGE_PAGE - 1) / HUGE_PAGE * HUGE_PAGE;
        void *p = std::aligned_alloc(HUGE_PAGE, bytes);
        if (!p)
            throw std::bad_alloc();
#ifdef MADV_HUGEPAGE
        madvise(p, bytes, MADV_HUGEPAGE);
#endif
        return static_cast<T *>(p);
    }
    void deallocate(T *p, std::size_t) noexcept { std::free(p); }
#else
    T *allocate(std::size_t n) { return std::allocator<T>{}.allocate(n); }
    void deallocate(T *p, std::size_t n) noexcept { std::allocator<T>{}.deallocate(p, n); }
#endif
    template <class U> bool operator==(const HugePageAllocator<U> &) const noexcept { return true; }
    template <class U> bool operator!=(const HugePageAllocator<U> &) const noexcept { return false; }
};
template <class T>
using HugeVector = std::vector<T, HugePageAllocator<T>>;

struct EvalEntry {
    uint64_t key = 0;
    int value = 0;
    bool valid = false;
    int16_t pos = INT16_MIN;   // lazy eval (Config::LAZY_V2): the position's positional part (full - cheap), INT16_MIN = unknown.
                               // Sits in the entry's padding, so the entry stays 16 bytes.
};

struct MoveEntry {
    uint64_t key = 0;
    std::vector<Move> moves;
    int last_cutoff_index = -1;   // index of the move that caused the last beta cutoff here (pre-promotion); -1 = unknown
    int reuse_count = 0;          // cache hits since the last full lazy re-sort / cutoff refresh (staleness gauge)
    bool valid = false;
    bool quiets_pending = false;  // the list holds only the leading good captures of a node that cut before its quiet moves
                                  // were generated (Config::SV2_LAZY_GEN); readers that need the full list regenerate it
};

extern HugeVector<EvalEntry> evalCacheNew;
extern HugeVector<MoveEntry> moveGenCache;

extern std::unordered_map<uint64_t, int> evalCache;
extern std::deque<uint64_t> insertionOrder;

/* extern std::unordered_map<uint64_t, int> quiesceEvalCache;
extern std::deque<uint64_t> quiesceinsertionOrder; */

/* extern std::unordered_map<uint64_t, std::vector<Move>> moveGenCache;
extern std::deque<uint64_t> moveGenInsertionOrder; */

enum class TTFlag : uint8_t {
    EXACT,        // Score is exact
    LOWERBOUND,   // Score is a lower bound (fail-high)
    UPPERBOUND    // Score is an upper bound (fail-low)
};

// A move in 16 bits, as the TT keeps it: 6 bits a square, 4 for the promotion. All zero = no move, as Move{0,0,0}.
struct PackedMove {
    uint16_t from : 6;
    uint16_t to : 6;
    uint16_t promo : 4;

    PackedMove(const Move &m = Move()) : from(m.from_square), to(m.to_square), promo(m.promotion) {}
    operator Move() const { return Move(from, to, promo); }
    bool real() const { return from != to; }
};

// The transposition table's entry: 16 bytes, four per cache line, so the default 2^22 entries take 64 MB. The full key and the
// full score are kept: nothing is rounded, and the search is the same as with a wider entry.
struct TTEntry {
    static constexpr int GEN_MASK = 31;   // the bits of g_tt_gen an entry keeps

    uint64_t key = 0;
    int score = 0;          // Evaluated score
    int8_t depth = 0;       // Depth at which this score was obtained (remaining plies, below MAX_PLY)
    uint8_t bound : 2;      // TTFlag: type of score
    uint8_t valid : 1;
    uint8_t gen : 5;        // g_tt_gen of the search that stored the score, modulo 32 (TT_REPL_FIX bit TT_REPL_AGE)
    PackedMove move;        // Node's best/cutoff move (ordering, singular verification)

    TTEntry() : bound(0), valid(0), gen(0) {}
    TTFlag flag() const { return static_cast<TTFlag>(bound); }
};
static_assert(sizeof(TTEntry) == 16, "TTEntry must stay 16 bytes (four per cache line)");
static_assert(MAX_PLY < 128, "TTEntry::depth is 8 bits");

// Search generation: advanced once per root search (get_engine_move), wrapping at 256. Stored with every TT score so the
// replacement rule can tell an entry left by an earlier search (TT_REPL_FIX bit TT_REPL_AGE).
inline uint8_t g_tt_gen = 0;

/* struct TTEntry {
    uint64_t key = 0;
    int score;             // Evaluated score
    int depth;             // Depth at which this score was obtained
    TTFlag flag;           // Type of score
    int alpha; // NEW
    int beta;  // NEW
    bool valid = false;

	TTEntry() : score(0), depth(0), flag(TTFlag::EXACT) {}

    TTEntry(int s, int d, TTFlag f, int a = -9999999, int b = 9999999)
        : score(s), depth(d), flag(f), alpha(a), beta(b) {}
}; */

/* struct TTEntry {
    int score;
    int depth;
    TTFlag flag;
    int alpha;
    int beta;    

    std::array<Move, 8> pv;  // Short principal variation
    int pv_length;

	TTEntry() : score(0), depth(0), flag(TTFlag::EXACT) {}

	TTEntry(int s, int d, TTFlag f, int a, int b, const std::vector<Move>& pv_line)
        : score(s), depth(d), flag(f), alpha(a), beta(b), pv_length(std::min((int)pv_line.size(), 8)) {
        std::copy_n(pv_line.begin(), pv_length, pv.begin());
		}
}; */


struct QCacheEntry {
    int score;
    TTFlag flag;           // Type of score
    
	QCacheEntry() : score(0), flag(TTFlag::EXACT) {}

    QCacheEntry(int s, TTFlag f)
        : score(s), flag(f) {}
};

// Direct-mapped quiescence cache slot. Carries the bound flag so a cached
// q-search result is reused only when valid for the probing [alpha, beta]
// window (same gating the main TT uses via use_tt_entry). Replaces the prior
// raw-score EvalEntry, which handed back fail-high/fail-low bounds as if exact.
struct QTTEntry {
    uint64_t key = 0;
    int score = 0;
    TTFlag flag = TTFlag::EXACT;
    bool valid = false;
};

extern HugeVector<QTTEntry> quiesceEvalCache;

extern HugeVector<TTEntry> searchEvalCache;
extern bool g_no_tt_store;   // when true, addToSearchEvalCache is a no-op (ProbCut store-off diagnostic)

// Index masks of the large tables, fixed once at startup by initTableSizes(). The defaults equal the compile-time sizes, so a
// search is unchanged unless a size knob (TT_LOG2, EVAL_LOG2, QCACHE_LOG2, MGCACHE_LOG2 = log2 of the entry count) is set.
extern uint64_t g_tt_mask, g_eval_mask, g_q_mask, g_mg_mask;
extern size_t g_tt_size;
void initTableSizes();

//extern std::vector<TTEntry> searchEvalCache;

extern uint64_t pawns, knights, bishops, rooks, queens, kings, occupied_white, occupied_black, occupied;

extern Move killerMoves[MAX_PLY][2];
extern Move counterMoves[64][64];

extern int counterMoveHeuristics[2][4096][4096];
extern int historyHeuristics[2][64][64];
extern int moveFrequency[2][64][64];

extern int contHist2[2][4096][4096];

// Correction history: a per-pawn-structure online de-biaser of the static eval. Keyed [maxbit][pawnKey & mask]
// where maxbit = 1 at maximizer (root-side) nodes, 0 at minimizer nodes (the eval frame is root-relative, so
// the maxbit distinguishes the two). Each entry holds an EMA of the residual (searchBestScore - staticEval) in
// the same root-relative frame; the correction is added to the node-entry static eval before RFP/null gates.
// Gated by Config::ENABLE_CORR_HIST (off = never read or written = byte-identical). Phase-0 signal-verified
// (pawn x maxbit, NET +3-4% held-out on quiet positions). See dev_notes/archive/search/corrhist-feasibility-plan-2026-07-15.md.
constexpr int CORR_SIZE = 16384;   // power of two -> index by & (CORR_SIZE-1)
extern int pawnCorrHist[2][CORR_SIZE];

// Piece-type×to continuation history (SF-style). This is a SEPARATE additive ordering term that COEXISTS
// with the from×to counterMoveHeuristics/contHist2 above — it is NOT a re-keying of them. The dense piece×to
// abstraction generalizes across transposing (mostly tactical) lines that share "which piece lands where",
// while the from×to tables retain the origin-square specificity that strategic maneuvering needs. Indexed
// [side][ctx][ent] where ctx = piece_at(prevMove.to)*64 + prevMove.to and ent = piece_at(move.from)*64 +
// move.to (piece index 1..6, so both fit in [512]). Gated by Config::ENABLE_PIECE_CONTHIST (off = never read
// or written = byte-identical). See dev_notes/archive/search/search-ordering-pruning-map-2026-07-14.md (Step 2).
constexpr int PCONT_DIM = 512;
extern int pieceContHist[2][PCONT_DIM][PCONT_DIM];

// Threat-conditioned butterfly quiet history (Ethereal/Caissa style): the from×to butterfly split 4 ways by
// whether the from-square and to-square are attacked by the opponent (a "threats" bitboard computed once per
// node). Keeps origin-square specificity (unlike a piece×to re-key) while learning "does this quiet work when
// escaping / stepping into an attacked square" separately. Additive ordering term, gated ENABLE_THREAT_HIST
// (off = never read/written = byte-identical). Index [side][threat_from][threat_to][from][to].
extern int threatHist[2][2][2][64][64];

// Continuation-history keying helpers. These are UNCONDITIONALLY from×to (byte-identical to the historical
// inline `X.from_square*64 + X.to_square`); they key counterMoveHeuristics/contHist2. The piece×to term uses
// the separate pcont_* helpers below.
inline int piece_type_at(const BoardState &st, uint8_t sq)
{
    uint64_t b = 1ULL << sq;
    if (st.pawns & b)   return 1;
    if (st.knights & b) return 2;
    if (st.bishops & b) return 3;
    if (st.rooks & b)   return 4;
    if (st.queens & b)  return 5;
    if (st.kings & b)   return 6;
    return 0;
}
inline int cont_ent_key(const Move &m, const BoardState &)   // current move → entry index (from×to)
{
    return m.from_square * 64 + m.to_square;
}
inline int cont_ctx_key(const Move &prev, const BoardState &) // previous/2-ply move → context index (from×to)
{
    return prev.from_square * 64 + prev.to_square;
}
// piece×to keys for the coexisting pieceContHist term (BoardState available at the search cutoff sites).
inline int pcont_ent_key(const Move &m, const BoardState &st)   // current move → piece×to entry
{
    return piece_type_at(st, m.from_square) * 64 + m.to_square;
}
inline int pcont_ctx_key(const Move &prev, const BoardState &st) // previous/2-ply move → piece×to context
{
    return piece_type_at(st, prev.to_square) * 64 + prev.to_square;
}
// Mask-based variants for move ordering (move_gen.h), where only the raw piece bitboards are in scope (no
// BoardState). Piece keys are computed identically to the BoardState helpers so an ordering READ lands on the
// same pieceContHist index the search WRITE used for the same position.
inline int piece_type_at_bb(uint8_t sq, uint64_t pawnsM, uint64_t knightsM, uint64_t bishopsM,
                            uint64_t rooksM, uint64_t queensM, uint64_t kingsM)
{
    uint64_t b = 1ULL << sq;
    if (pawnsM & b)   return 1;
    if (knightsM & b) return 2;
    if (bishopsM & b) return 3;
    if (rooksM & b)   return 4;
    if (queensM & b)  return 5;
    if (kingsM & b)   return 6;
    return 0;
}
inline int pcont_ent_key_bb(uint8_t from, uint8_t to, uint64_t pawnsM, uint64_t knightsM, uint64_t bishopsM,
                            uint64_t rooksM, uint64_t queensM, uint64_t kingsM)
{
    return piece_type_at_bb(from, pawnsM, knightsM, bishopsM, rooksM, queensM, kingsM) * 64 + to;
}
inline int pcont_ctx_key_bb(const Move &prev, uint64_t pawnsM, uint64_t knightsM, uint64_t bishopsM,
                            uint64_t rooksM, uint64_t queensM, uint64_t kingsM)
{
    return piece_type_at_bb(prev.to_square, pawnsM, knightsM, bishopsM, rooksM, queensM, kingsM) * 64 + prev.to_square;
}
extern int counterMoveHeuristicsP[2][PCONT_DIM][PCONT_DIM];
extern int contHist2P[2][PCONT_DIM][PCONT_DIM];
// Continuation-history keying. counterMoveHeuristics/contHist2 are [side][from x to][from x to] =
// 4096x4096 = 134MB EACH: 16.7M contexts of which only a handful occur in any one search, and a working
// set far beyond any L3. CONT_HIST_PIECE_KEY=1 re-keys both to piece x to (PCONT_DIM=512), 2MB each --
// 114x smaller, and every context is one that actually recurs. Same argument that made the capture-history
// victim re-key pay: denser keys generalise, and a resident table is not a cache miss on every probe.
// NOTE this is a RE-KEYING of the existing terms, distinct from ENABLE_PIECE_CONTHIST which adds a
// SEPARATE piece x to term alongside them (measured neutral twice, closed).
// Both tables are kept and every access funnels through these refs so the keyings cannot drift.
// Default 0 => the from x to tables are used verbatim => byte-identical.
//
// Chunks of the from x to counterMoveHeuristics that may hold a non-zero value: bit (entry >> 6) of word
// [side * 4096 + context] covers the 64 consecutive ints of that context row. Every write goes through cmh_ref,
// which sets the bit, so an unmarked chunk is all zero and the periodic decay and the clear can skip it (a search
// touches a small part of the 134 MB table). Reads use cmh_get, which does not mark. Cleared with the table.
extern uint64_t g_cmh_dirty[2 * 4096];
extern long long g_gate_mismatch;   // verify mode of HIST_DIRTY_GATE / MF_PRESENCE: gated reads that would have differed

// CONT_FORM 1: continuation history in the reference form. ONE table, [side to move][context][entry], read at plies 1, 2, 4
// and 6 as Stockfish does. A context is the move made k plies back, keyed by its piece and destination: block 0 is the null
// / no-move sentinel, blocks 1-6 are the mover's own pieces (even k), 7-12 the opponent's (odd k), so a ply-1 context never
// shares a block with an own-move context. An entry is this move's piece (1-6) and destination. 3 MB in all, against 134 MB
// for each from x to table. Ply 1 goes through cmh_ref / cmh_get (so every ply-1 site reads and writes this table when the
// form is on); plies 2, 4 and 6 through cf_more_sum / cf_more_update / cf_ply, from the per-ply stacks g_searchStack and
// g_searchPiece (each node writes its incoming move and that move's piece on entry, cf_push_incoming).
constexpr int CF_CTX = 13 * 64;
constexpr int CF_ENT = 7 * 64;
extern int contHistF[2][CF_CTX][CF_ENT];
extern uint8_t g_searchPiece[MAX_PLY];
inline int cf_key(int piece, int to, bool opponent)
{
    return piece ? (piece + (opponent ? 6 : 0)) * 64 + to : 0;
}
// The ply-1 context: the previous move's piece is the one standing on its destination now (0 for a null move).
inline int cf_ctx1(const Move &prev, int piece_on_to)
{
    return prev.from_square != prev.to_square ? cf_key(piece_on_to, prev.to_square, true) : 0;
}

inline int &cmh_ref(int side, const Move &ctx, const Move &ent, const BoardState &st)
{
    if (Config::CONT_FORM)
        return contHistF[side][cf_ctx1(ctx, piece_type_at(st, ctx.to_square))][pcont_ent_key(ent, st)];
    if (Config::CONT_HIST_PIECE_KEY)
        return counterMoveHeuristicsP[side][pcont_ctx_key(ctx, st)][pcont_ent_key(ent, st)];
    const int c = cont_ctx_key(ctx, st), e = cont_ent_key(ent, st);
    g_cmh_dirty[side * 4096 + c] |= 1ULL << (e >> 6);
    return counterMoveHeuristics[side][c][e];
}
// Read of the from x to table at [side][c][e]. With HIST_DIRTY_GATE an unmarked chunk is known to be zero, so the 134 MB
// table is not touched for it (one 64-bit dirty word per context row, the same word for every move of a node).
inline int cmh_read_gated(int side, int c, int e)
{
    if (Config::HIST_DIRTY_GATE)
    {
        const bool marked = (g_cmh_dirty[side * 4096 + c] >> (e >> 6)) & 1;
        if (Config::HIST_DIRTY_GATE == 2)
        {
            const int v = counterMoveHeuristics[side][c][e];
            if (!marked && v != 0)
                ++g_gate_mismatch;
            return v;
        }
        if (!marked)
            return 0;
    }
    return counterMoveHeuristics[side][c][e];
}
inline int cmh_get(int side, const Move &ctx, const Move &ent, const BoardState &st)
{
    if (Config::CONT_FORM)
        return contHistF[side][cf_ctx1(ctx, piece_type_at(st, ctx.to_square))][pcont_ent_key(ent, st)];
    if (Config::CONT_HIST_PIECE_KEY)
        return counterMoveHeuristicsP[side][pcont_ctx_key(ctx, st)][pcont_ent_key(ent, st)];
    return cmh_read_gated(side, cont_ctx_key(ctx, st), cont_ent_key(ent, st));
}
inline int &ch2_ref(int side, const Move &ctx, const Move &ent, const BoardState &st)
{
    if (Config::CONT_HIST_PIECE_KEY)
        return contHist2P[side][pcont_ctx_key(ctx, st)][pcont_ent_key(ent, st)];
    return contHist2[side][cont_ctx_key(ctx, st)][cont_ent_key(ent, st)];
}

// from×to keys for counterMoveHeuristics/contHist2 in the ordering path (mask args unused; present for a
// uniform call shape with the pcont_* variants). Unconditionally from×to = byte-identical to the inline form.
inline int cont_ent_key_bb(uint8_t from, uint8_t to, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
    return from * 64 + to;
}
inline int cont_ctx_key_bb(const Move &prev, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
    return prev.from_square * 64 + prev.to_square;
}
extern int captureHistory[2][64][64];
extern int captureHistoryV[2][7][7][64];
// Capture-history keying. Ours is [side][from][to], which cannot tell Rxe5-takes-a-PAWN from
// Rxe5-takes-a-QUEEN -- the victim, the single most informative fact about a capture, is absent.
// Ethereal keys [piece][threat_from][threat_to][to][captured] and Caissa [stm][piece][captured][to]:
// both carry the VICTIM and both DROP the from-square, i.e. the exact inverse of our choice.
// CAPTURE_HIST_VICTIM=1 switches to [side][attacker][victim][to] -- 24.5KB vs 32KB, smaller AND denser.
// BOTH arrays are kept and EVERY access funnels through these two refs so the keyings cannot drift.
// Default 0 => the old table is used verbatim => byte-identical.
// NOTE: en-passant reads victim 0 at `to` (the pawn sits elsewhere); it shares the [.][.][0][to] slot.
inline int &capture_hist_ref(int side, uint8_t from, uint8_t to, const BoardState &st)
{
    if (Config::CAPTURE_HIST_VICTIM)
        return captureHistoryV[side][piece_type_at(st, from)][piece_type_at(st, to)][to];
    return captureHistory[side][from][to];
}
// Mask-based twin for the ordering READ in move_gen.h (no BoardState in scope there). Keys are computed
// identically to the BoardState form so an ordering read lands on the slot the search write used.
inline int &capture_hist_ref_bb(int side, uint8_t from, uint8_t to, uint64_t pawnsM, uint64_t knightsM,
                                uint64_t bishopsM, uint64_t rooksM, uint64_t queensM, uint64_t kingsM)
{
    if (Config::CAPTURE_HIST_VICTIM)
        return captureHistoryV[side]
                              [piece_type_at_bb(from, pawnsM, knightsM, bishopsM, rooksM, queensM, kingsM)]
                              [piece_type_at_bb(to,   pawnsM, knightsM, bishopsM, rooksM, queensM, kingsM)][to];
    return captureHistory[side][from][to];
}

// Per-ply move stack (single-threaded search): g_searchStack[d] = the move played to descend from
// depth d to d+1. A node at depth `ply` reads g_searchStack[ply-2] as the move 2 plies back (the
// 2-ply continuation key) without threading a previousMove2 param through the search.
extern Move g_searchStack[MAX_PLY];

// Per-ply singular-exclusion move: g_excluded_move[d] = the TT-move currently being verified at depth d
// (the singular exclusion search re-enters the node's search with this move skipped). {0,0,0}=none = not
// excluding. Default all-none, so the move-loop skip and the pruning guards are inert until singular fires.
extern Move g_excluded_move[MAX_PLY];
// Singular diagnostics (default off; printed under ENABLE_SINGULAR): eligible TT-move nodes, gate passes,
// and actual fires (extensions). The null-result confound detector — a low fire rate means TT starvation,
// not "singular doesn't help".
extern long g_sing_eligible, g_sing_gatepass, g_sing_fire;

// Per-ply static-eval stack for the improving heuristic: g_evalStack[d] = node-entry static eval at
// depth d (NO_STATIC_EVAL when in-check or outside the improving window). A node reads [d] vs [d-2].
extern int g_evalStack[MAX_PLY];

// Per-ply capture-chain density for the capture-chain LMR guard: g_captureChain[d] is a leaky counter
// along the search path -- +1 for a capture into node d, -1 (floored at 0) for a quiet move -- so it
// rises inside a capture-heavy sequence (back-to-back chains AND captures interspersed with the odd
// quiet) and decays once the tactics stop. A node reads [d] to decide whether it sits deep enough
// inside a forcing sequence to protect a quiet move from LMR.
extern int g_captureChain[MAX_PLY];

// Per-ply move-list buffers (see definitions in cpp_bitboard.cpp). Indexed by the node's ply so a
// node can hold a reference to its list across its child-search recursion without a per-node alloc.
extern std::vector<Move> g_moveBuf[MOVE_POOL_PLIES];
extern std::vector<Move> g_noisyBuf[MOVE_POOL_PLIES];
extern std::vector<Move> g_moveBufFallback;
extern std::vector<Move> g_noisyBufFallback;

// Light-eval flag (see cpp_bitboard.cpp): skip the heavy dynamic eval terms for a fast stand-pat/futility eval.
extern bool g_eval_light;

/*
	Set of functions used to cache data
*/
inline void initializeZobrist() {
	
	/*
		Function to initialize the Zobrist table
	*/	
	
	// Random number generator
    std::mt19937_64 rng;  
    for (int pieceType = 0; pieceType < 12; ++pieceType) {
        for (int square = 0; square < 64; ++square) {
			
			// Assign a random number to the table
            zobristTable[pieceType][square] = rng();
        }
    }

	for (int i = 0; i < 4; i++){
		castling_hash[i] = rng();
	}

	for (int i = 0; i < 65; i++){
		ep_hash[i] = rng();
	}

	zobristTurn = rng();
}

inline uint64_t generateZobristHash(uint64_t pawnsMask, uint64_t knightsMask, uint64_t bishopsMask, uint64_t rooksMask, uint64_t queensMask, uint64_t kingsMask, uint64_t occupied_whiteMask, uint64_t occupied_blackMask, bool whiteToMove) {
    
	/*
		Function to generate a Zobrist hash for the current board state
		
		Parameters:
		- pawnsMask: The mask containing only pawns
		- knightsMask: The mask containing only knights
		- bishopsMask: The mask containing only bishops
		- rooksMask: The mask containing only rooks
		- queensMask: The mask containing only queens
		- kingsMask: The mask containing only kings
		- occupied_whiteMask: The mask containing only white pieces
		- occupied_blackMask: The mask containing only black pieces
		
		Returns:
		A hash of the starting position
	*/
	
	// Define the hash
	uint64_t hash = 0;
	
	// Set the global mask variables
	pawns = pawnsMask;
	knights = knightsMask;
	bishops = bishopsMask;
	rooks = rooksMask;
	queens = queensMask;
	kings = kingsMask;
	occupied_white = occupied_whiteMask;
	occupied_black = occupied_blackMask;
	
	// Define vectors to hold the pieces of each colour
	std::vector<uint8_t> blackPieces;
	std::vector<uint8_t> whitePieces;
	
	// Call the function to fill the vector with the squares of the black pieces
	scan_reversed(occupied_black,blackPieces);
    uint8_t size = blackPieces.size();
	
	// Loop through the pieces 
    for (uint8_t square = 0; square < size; square++) {        
		// Adjust the piece type for the black pieces and use the xor operation to set the hash given the piece type and location
		uint8_t pieceType = piece_type_at(blackPieces[square]) + 5;
		hash ^= zobristTable[pieceType][blackPieces[square]];
    }
	
	// Call the function to fill the vector with the squares of the black pieces
	scan_reversed(occupied_white,whitePieces);
    size = whitePieces.size();
	
	// Loop through the pieces 
    for (uint8_t square = 0; square < size; square++) {        
	
		// Adjust the piece type for the white pieces and use the xor operation to set the hash given the piece type and location
		uint8_t pieceType = piece_type_at(whitePieces[square]) - 1;
		hash ^= zobristTable[pieceType][whitePieces[square]];
    }
	
    if (!whiteToMove) {
        hash ^= zobristTurn;
    }
    return hash;
}

inline void updateZobristHashForMove(uint64_t& hash, uint8_t fromSquare, uint8_t toSquare, bool isCapture, uint64_t pawnsMask, uint64_t knightsMask, uint64_t bishopsMask, uint64_t rooksMask, uint64_t queensMask, uint64_t kingsMask, uint64_t occupied_whiteMask, uint64_t occupied_blackMask, int promotion) {
    
/*
		Function to generate a Zobrist hash for the current board state for caching position evaluations
		
		Parameters:
		- hash: The current hash before the move is made, passed by reference
		- fromSquare: The square from which the move will be made
		- toSquare: The destination square of the move
		- isCapture: A boolean describing if the move is a capture
		- pawnsMask: The mask containing only pawns
		- knightsMask: The mask containing only knights
		- bishopsMask: The mask containing only bishops
		- rooksMask: The mask containing only rooks
		- queensMask: The mask containing only queens
		- kingsMask: The mask containing only kings
		- occupied_whiteMask: The mask containing only white pieces
		- occupied_blackMask: The mask containing only black pieces
		- promotion: An integer describing the promotion piece (-1 if none)
		
		Returns:
		A hash of the starting position
	*/
	
	pawns = pawnsMask;
	knights = knightsMask;
	bishops = bishopsMask;
	rooks = rooksMask;
	queens = queensMask;
	kings = kingsMask;
	occupied_white = occupied_whiteMask;
	occupied_black = occupied_blackMask;
	
	// Acquire the piece type and colour
	bool fromSquareColour = bool(occupied_white & (1ULL << fromSquare));	
	uint8_t pieceType = piece_type_at(fromSquare) - 1;
	
	// If the piece is black, adjust the piece type
	if (!fromSquareColour){
		pieceType += 6;
	}

	// XOR the moving piece out of its old position
    hash ^= zobristTable[pieceType][fromSquare];
    
	/*
		This section of code checks for castling moves and adjusts the hash for the rook move
	*/
	if (pieceType == 5) { // White king
		if (fromSquare == 4) {
			if (toSquare == 6) { // White kingside castling
				hash ^= zobristTable[3][7]; // remove rook from h1
				hash ^= zobristTable[3][5]; // add rook to f1
			} else if (toSquare == 2) { // White queenside castling
				hash ^= zobristTable[3][0]; // remove rook from a1
				hash ^= zobristTable[3][3]; // add rook to d1
			}
		}
	} else if (pieceType == 11) { // Black king
		if (fromSquare == 60) {
			if (toSquare == 62) { // Black kingside castling
				hash ^= zobristTable[9][63]; // remove rook from h8
				hash ^= zobristTable[9][61]; // add rook to f8
			} else if (toSquare == 58) { // Black queenside castling
				hash ^= zobristTable[9][56]; // remove rook from a8
				hash ^= zobristTable[9][59]; // add rook to d8
			}
		}
	}    
	
    // If a piece was captured, XOR the captured piece out of its position
    if (isCapture) {
		
		// Acquire the captured piece
		int capturedPieceType = piece_type_at(toSquare) - 1;

		// If the capture piece does not exist at the destination, it's because the capture was by en passent
		if (capturedPieceType == -1){
			
			// Handle removing the pawn captured through en passent
			if (fromSquareColour){

				hash ^= zobristTable[6][toSquare - 8];
			} else{
				hash ^= zobristTable[0][toSquare + 8];
			}

            
		// Else the capture is regular
		} else{
			
			// If the piece is black, adjust the piece type
			if (fromSquareColour){
				capturedPieceType += 6;
			}
			
			// XOR the captured piece out
			hash ^= zobristTable[capturedPieceType][toSquare];			
		}
    }
    
	// If there exists a promotion piece, then handle it
	if (promotion != 1){
		
		// Acquire the promotion piece type
		pieceType = promotion - 1;
		
		// If the piece is black, adjust the piece type
		if (!fromSquareColour){
			pieceType += 6;
		}
		
		// XOR the piece into its new position
		hash ^= zobristTable[pieceType][toSquare];
	} else{
		
		// XOR the piece into its new position
		hash ^= zobristTable[pieceType][toSquare];
	} 

	// Switch the turn
	hash ^= zobristTurn;
}

inline void updateZobristHashForNullMove(uint64_t& hash){
	hash ^= zobristTurn;
}

/*
	Pawn-only Zobrist key: a hash of just the pawn placement (both colours), reusing the same
	zobristTable randoms as the full hash (white pawn = index 0, black pawn = index 6) so it is a
	strict subset of it. Side-to-move is deliberately excluded — pawn structure is turn-independent,
	so positions differing only in whose move it is share a pawn key (the point, for structure caching
	and correction history). Cheap enough (<=16 XORs) to recompute per eval rather than maintain
	incrementally.
*/
inline uint64_t generatePawnKey(uint64_t pawnsMask, uint64_t occupied_whiteMask, uint64_t occupied_blackMask) {
	uint64_t key = 0;
	uint64_t wp = pawnsMask & occupied_whiteMask;
	while (wp) {
		key ^= zobristTable[0][__builtin_ctzll(wp)];
		wp &= wp - 1;
	}
	uint64_t bp = pawnsMask & occupied_blackMask;
	while (bp) {
		key ^= zobristTable[6][__builtin_ctzll(bp)];
		bp &= bp - 1;
	}
	return key;
}

/*
	Structural sub-keys for correction history, in the SAME style as generatePawnKey: XOR the shared
	zobristTable randoms over one piece subset, side-to-move deliberately excluded. Index convention matches
	generateZobristHash — white piece = piece_type-1 (P0 N1 B2 R3 Q4 K5), black = piece_type+5.

	These exist so the offline signal gate can ask WHICH key family carries predictable static-eval residual
	BEFORE any table is allocated for it. Multi-keying is the expensive hypothesis; this makes it a log
	column instead of an implementation. Unused unless the corrhist logger is on => default byte-identical.
*/
inline uint64_t corr_xor_mask(uint64_t mask, int zobristIndex) {
	uint64_t key = 0;
	while (mask) {
		key ^= zobristTable[zobristIndex][__builtin_ctzll(mask)];
		mask &= mask - 1;
	}
	return key;
}

// Minor pieces (knights + bishops), both colours.
inline uint64_t generateMinorKey(uint64_t knightsMask, uint64_t bishopsMask, uint64_t occW, uint64_t occB) {
	return corr_xor_mask(knightsMask & occW, 1) ^ corr_xor_mask(bishopsMask & occW, 2)
	     ^ corr_xor_mask(knightsMask & occB, 7) ^ corr_xor_mask(bishopsMask & occB, 8);
}

// Major pieces (rooks + queens), both colours.
inline uint64_t generateMajorKey(uint64_t rooksMask, uint64_t queensMask, uint64_t occW, uint64_t occB) {
	return corr_xor_mask(rooksMask & occW, 3) ^ corr_xor_mask(queensMask & occW, 4)
	     ^ corr_xor_mask(rooksMask & occB, 9) ^ corr_xor_mask(queensMask & occB, 10);
}

// All non-pawn material of ONE colour (knights, bishops, rooks, queens, king) -- Weiss keys these per side.
inline uint64_t generateNonPawnKey(uint64_t knightsMask, uint64_t bishopsMask, uint64_t rooksMask,
                                   uint64_t queensMask, uint64_t kingsMask, uint64_t occSide, bool white) {
	int base = white ? 0 : 6; // white N=1..K=5 ; black N=7..K=11
	return corr_xor_mask(knightsMask & occSide, base + 1) ^ corr_xor_mask(bishopsMask & occSide, base + 2)
	     ^ corr_xor_mask(rooksMask   & occSide, base + 3) ^ corr_xor_mask(queensMask  & occSide, base + 4)
	     ^ corr_xor_mask(kingsMask   & occSide, base + 5);
}

inline int accessCache(uint64_t key) {
	
	/*
		Function to access the position cache
		
		Parameters:
		- key: The hash for the given position
		
		Returns:
		The stored evaluation for the position if it exists
	*/
	
    auto it = evalCache.find(key);
    if (it != evalCache.end()) {
		// Return the value if the key exists
        return it->second;  
    }
	
	// Return the default value if the key doesn't exist
    return 0;   
}

inline bool accessCacheNew(uint64_t key, int& out) {
    size_t idx = key & g_eval_mask;
    /* assert(idx < CACHE_SIZE);
    assert(idx >= 0); */
    EvalEntry &entry = evalCacheNew[idx];

    if (entry.valid && entry.key == key) {
        out = entry.value;  // Cache hit -- value may legitimately be 0 (draws / dead-equal)
        return true;
    }
    return false;  // Cache miss
}

inline void addToCacheNew(uint64_t key, int value) {
    size_t idx = key & g_eval_mask;
    /* assert(idx < CACHE_SIZE);
    assert(idx >= 0); */
    EvalEntry& entry = evalCacheNew[idx];
    entry.key = key;
    entry.value = value;
    entry.valid = true;
}

// The same two with the positional part (lazy eval only; see EvalEntry::pos).
inline bool accessCacheNewPos(uint64_t key, int& out, int16_t& pos) {
    const EvalEntry &entry = evalCacheNew[key & g_eval_mask];
    if (entry.valid && entry.key == key) {
        out = entry.value;
        pos = entry.pos;
        return true;
    }
    return false;
}

inline void addToCacheNewPos(uint64_t key, int value, int16_t pos) {
    EvalEntry& entry = evalCacheNew[key & g_eval_mask];
    entry.key = key;
    entry.value = value;
    entry.valid = true;
    entry.pos = pos;
}


inline void addToCache(uint64_t key,int max_size, int value) {
	
	/*
		Function to add to the position cache
		
		Parameters:
		- key: The hash for the given position
		- value: The value to be associated with the given key
	*/
	
	// Add the key-value pair to the cache as well as the key to the move order.
	// Only record insertion order for genuinely new keys — pushing on every update
	// lets a hot key accumulate stale deque copies and be evicted from the map
	// while a fresher copy is still live
	bool isNewEntry = (evalCache.find(key) == evalCache.end());
    evalCache[key] = value;
	if (isNewEntry)
		insertionOrder.push_back(key);

    if (static_cast<int>(evalCache.size()) > max_size && !insertionOrder.empty()) {
        uint64_t oldestKey = insertionOrder.front();
        insertionOrder.pop_front();
        evalCache.erase(oldestKey);
    }
}



inline int printCacheStats() {
	
	/*
		Function to print the position cache size as well as return it
		
		Returns:
		The number of entries in the cache
	*/
	
    // Get the number of entries in the map
    int num_entries = evalCache.size();

    // Estimate the memory usage in bytes: each entry is a pair of (key, value)
    int size_in_bytes = num_entries * (sizeof(int64_t) + sizeof(int));

    // Print the results
    std::cout << "EVAL CACHE: "<< std::endl;
    std::cout << "Number of entries: " << num_entries << std::endl;
    std::cout << "Estimated size in bytes: " << size_in_bytes << std::endl;
	std::cout << "Estimated size in Megabytes: " << (size_in_bytes >> 20) << std::endl;
	
	return num_entries;
}

inline int printQCacheStats() {
	
	/*
		Function to print the position cache size as well as return it
		
		Returns:
		The number of entries in the cache
	*/
	
    // Get the number of entries in the map
    int num_entries = quiesceEvalCache.size();

    // Estimate the memory usage in bytes: each entry is a pair of (key, value)
    int size_in_bytes = num_entries * (sizeof(int64_t) + sizeof(int));

    // Print the 
    std::cout << "Q CACHE: "<< std::endl;
    std::cout << "Number of entries: " << num_entries << std::endl;
    std::cout << "Estimated size in bytes: " << size_in_bytes << std::endl;
	std::cout << "Estimated size in Megabytes: " << (size_in_bytes >> 20) << std::endl;
	
	return num_entries;
}


// XOR of castling_hash[i] over the rook squares whose right is set. Branch-free: (0 - bit) is all ones when the
// right is set and zero otherwise, so each term is either the key or nothing. Called several times per node.
inline uint64_t hash_castling(uint64_t castling_rights) {
    return (castling_hash[0] & (0 - ((castling_rights >> rook_squares[0]) & 1)))
         ^ (castling_hash[1] & (0 - ((castling_rights >> rook_squares[1]) & 1)))
         ^ (castling_hash[2] & (0 - ((castling_rights >> rook_squares[2]) & 1)))
         ^ (castling_hash[3] & (0 - ((castling_rights >> rook_squares[3]) & 1)));
}

inline uint64_t make_move_cache_key(uint64_t zobrist_base, uint64_t castling_rights, int ep_square) {
    uint64_t key = zobrist_base;
    key ^= hash_castling(castling_rights);

    if (ep_square != -1 && ep_square >= 0 && ep_square < 64) {
        key ^= ep_hash[ep_square];
    }


    return key;
}

/*
	Key under which a position is counted for repetition detection.
	FIX_REP_KEY bit 1 off: placement + side to move only, so positions differing only in castling rights or ep square
	collide (Ke1-f1-e1 after giving up the rights reads as a repeat). Bit 1 on: both are mixed in, as for the move-gen
	cache key. Every count site (root history, make/unmake, the repetition test) must use this same key.
*/
inline uint64_t repetition_key(uint64_t zobrist, uint64_t castling_rights, int ep_square) {
    return (Config::FIX_REP_KEY & 1) ? make_move_cache_key(zobrist, castling_rights, ep_square) : zobrist;
}


inline std::vector<Move> accessMoveGenCache(uint64_t key, uint64_t castling_rights, int ep_square) {
	
	/*
		Function to access the position cache
		
		Parameters:
		- key: The hash for the given position
		
		Returns:
		The stored evaluation for the position if it exists
	*/

	uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
	size_t idx = updatedKey & g_mg_mask;
    /* assert(idx < CACHE_SIZE);
    assert(idx >= 0); */

    MoveEntry &entry = moveGenCache[idx];

    if (entry.valid && entry.key == updatedKey) {
        return entry.moves;  // Cache hit
    }
    std::vector<Move> dummy;
	return dummy;  // Cache miss (or default value)

    /* auto it = moveGenCache.find(updatedKey);
*/}

// True iff the move-gen cache holds a non-empty move list for `key`. Lets callers that only need
// existence (is_checkmate / is_stalemate short-circuit on a cached non-empty list) skip copying the
// cached vector out of the slot, avoiding the by-value alloc+memcpy+free on the hot path.
inline bool moveGenCacheHasMoves(uint64_t key, uint64_t castling_rights, int ep_square) {
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
    size_t idx = updatedKey & g_mg_mask;
    MoveEntry &entry = moveGenCache[idx];
    return entry.valid && entry.key == updatedKey && !entry.moves.empty();
}

// What the move-gen cache holds for `key`: 0 = nothing, 1 = the complete list, 2 = only the leading good captures of a node
// that cut before its quiet moves were generated (Config::SV2_LAZY_GEN).
inline int moveGenCacheState(uint64_t key, uint64_t castling_rights, int ep_square) {
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
    const MoveEntry &entry = moveGenCache[updatedKey & g_mg_mask];
    if (!entry.valid || entry.key != updatedKey)
        return 0;
    return entry.quiets_pending ? 2 : 1;
}

// Marks the cached list for `key` as holding only the leading good captures (Config::SV2_LAZY_GEN); a no-op when the slot
// holds another position.
inline void markMoveGenCacheQuietsPending(uint64_t key, uint64_t castling_rights, int ep_square) {
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
    MoveEntry &entry = moveGenCache[updatedKey & g_mg_mask];
    if (entry.valid && entry.key == updatedKey)
        entry.quiets_pending = true;
}

// Snapshot the cached move list for `key` into the caller-owned buffer `out` (reusing out's existing
// capacity), or clear `out` on a miss. The copy is synchronous -- no reference into the cache slot
// survives the call, so later cache churn cannot touch `out`. Lets a caller reuse a per-ply buffer
// instead of heap-allocating a fresh vector per node, while keeping the defensive snapshot semantics.
inline void fillMoveGenCache(uint64_t key, uint64_t castling_rights, int ep_square, std::vector<Move>& out) {
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
    size_t idx = updatedKey & g_mg_mask;
    MoveEntry &entry = moveGenCache[idx];
    if (entry.valid && entry.key == updatedKey) {
        out = entry.moves;   // snapshot copy (reuses out's capacity)
    } else {
        out.clear();
    }
}

/* dead tail of the old by-value accessMoveGenCache:
    auto it = moveGenCache.find(updatedKey);
    if (it != moveGenCache.end()) {
		// Return the value if the key exists
        return it->second;  
    }
	
	// Return the default value if the key doesn't exist
    std::vector<Move> dummy;
	return dummy;    */


/* inline std::vector<Move>& accessMutableMoveGenCache(uint64_t key, uint64_t castling_rights, int ep_square) {
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
    //return moveGenCache[updatedKey];  // If not present, creates empty vector by default
    size_t idx = updatedKey & g_mg_mask;
    
    MoveEntry &entry = moveGenCache[idx];
    // If the entry is valid and belongs to the current position, return it
    if (entry.valid && entry.key == updatedKey) {
        return entry.moves;
    }

    // Otherwise, overwrite the entry
    entry.key = updatedKey;
    entry.valid = true;
    entry.moves.clear();  // Clear previous moves (for a different position!)
    return entry.moves;
} */

inline MoveEntry& accessMutableMoveGenCache(uint64_t updatedKey, uint64_t castling_rights, int ep_square) {
    
    //return moveGenCache[updatedKey];  // If not present, creates empty vector by default
    size_t idx = updatedKey & g_mg_mask;
    /* assert(idx < CACHE_SIZE);
    assert(idx >= 0); */
    MoveEntry& entry = moveGenCache[idx];
    // If the entry is valid and belongs to the current position, return it
    if (entry.valid && entry.key == updatedKey) {
        return entry;
    }

    // Otherwise, overwrite the entry
    entry.key = updatedKey;
    entry.valid = true;
    entry.quiets_pending = false;
    entry.moves.clear();  // Clear previous moves (for a different position!)
    return entry;
}

// Copies into the slot's own vector, reusing its capacity: no allocation once the slot has held a list this long.
inline void addToMoveGenCache(uint64_t key, const std::vector<Move> &reorderedMoves, uint64_t castling_rights, int ep_square) {
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
    MoveEntry& moveEntry = accessMutableMoveGenCache(updatedKey, castling_rights, ep_square);
    moveEntry.moves.assign(reorderedMoves.begin(), reorderedMoves.end());
    moveEntry.quiets_pending = false;
}



/* inline bool probeQCache(uint64_t key, uint64_t castling_rights, int ep_square, int alpha, int beta, int& outScore) {
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
	auto it = quiesceEvalCache.find(updatedKey);
    if (it == quiesceEvalCache.end()) return false;

    const QCacheEntry& entry = it->second;

    switch (entry.flag) {
        case TTFlag::EXACT:
            outScore = entry.score;
            return true;

        case TTFlag::LOWERBOUND:
            if (entry.score >= beta) {
                outScore = entry.score;
                return true;
            }
            break;

        case TTFlag::UPPERBOUND:
            if (entry.score <= alpha) {
                outScore = entry.score;
                return true;
            }
            break;
    }
    return false; // Not safe to use this entry for this window
} */


inline bool probeQCache(uint64_t key, uint64_t castling_rights, int ep_square, int alpha, int beta, int& outScore) {

	/*
		Probe the quiescence cache, returning a stored score only when its bound
		flag is valid for the current window: EXACT is always usable, a
		LOWERBOUND on a beta cutoff (score >= beta), an UPPERBOUND on an alpha
		cutoff (score <= alpha). This prevents reusing a fail-high/fail-low value
		as if it were exact in an incompatible window.
	*/

    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
	size_t idx = updatedKey & g_q_mask;
    QTTEntry &entry = quiesceEvalCache[idx];

	if (!entry.valid || entry.key != updatedKey)
		return false;

	switch (entry.flag) {
		case TTFlag::EXACT:
			outScore = entry.score;
			return true;
		case TTFlag::LOWERBOUND:
			if (Config::QCACHE_EXACT_ONLY) break;
			if (entry.score >= beta) { outScore = entry.score; return true; }
			break;
		case TTFlag::UPPERBOUND:
			if (Config::QCACHE_EXACT_ONLY) break;
			if (entry.score <= alpha) { outScore = entry.score; return true; }
			break;
	}
	return false;
}

inline void addToQCache(uint64_t key, int score, TTFlag flag, uint64_t castling_rights, int ep_square) {

	// Skip mate scores — stored without ply adjustment, as the main TT does. HYG_FIX bit HYG_QCACHE_ZERO (S2-16): skip a score
	// of 0 too, as the main TT does: a draw found below the q-root (a perpetual among the evasions) belongs to that path.
    if (score >= 9000000 || score <= -9000000 || (score == 0 && (Config::HYG_FIX & Config::HYG_QCACHE_ZERO)))
		return;
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
	size_t idx = updatedKey & g_q_mask;
    QTTEntry& entry = quiesceEvalCache[idx];
    entry.key = updatedKey;
    entry.score = score;
    entry.flag = flag;
    entry.valid = true;
}


/* inline TTEntry* accessSearchEvalCache(uint64_t key, uint64_t castling_rights, int ep_square) {
   
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
    //return moveGenCache[updatedKey];  // If not present, creates empty vector by default
    size_t idx = updatedKey & g_tt_mask;
    
    TTEntry &entry = searchEvalCache[idx];
    // If the entry is valid and belongs to the current position, return it
    if (entry.valid && entry.key == updatedKey) {
        return &entry;
    }

    // Return an empty optional if not found
    return nullptr;
    
}


inline void addToSearchEvalCache(uint64_t key, int num_plies, int score, int depth_used, TTFlag flag, int alpha_orig, int beta_orig, uint64_t castling_rights, int ep_square) {	

	if (score >= 9000000 || score <= -9000000 || (score == 0 && !Config::ENABLE_TT_STORE_DRAW))
		return;
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
    
    size_t idx = updatedKey & g_tt_mask;
    
    TTEntry& entry = searchEvalCache[idx];
    if((updatedKey != entry.key) || (entry.depth <= depth_used)){
        entry.key = updatedKey;
        entry.score = score;
        entry.depth = depth_used;
        entry.flag = flag;
        entry.alpha = alpha_orig;
        entry.beta = beta_orig;
        entry.valid = true;
    }
    
} */

inline TTEntry* accessSearchEvalCache(uint64_t key, uint64_t castling_rights, int ep_square) {
    PROF_BLOCK(PROF_TT_PROBE);
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);

    if (Config::TT_WAYS <= 1) {
        size_t idx = updatedKey & g_tt_mask;
        TTEntry& entry = searchEvalCache[idx];
        if (entry.valid && entry.key == updatedKey)
            return &entry;
        return nullptr;
    }

    // N-way set-associative: the index selects a bucket of TT_WAYS contiguous entries.
    size_t base = (updatedKey & (g_tt_size / Config::TT_WAYS - 1)) * Config::TT_WAYS;
    for (int i = 0; i < Config::TT_WAYS; ++i) {
        TTEntry& entry = searchEvalCache[base + i];
        if (entry.valid && entry.key == updatedKey)
            return &entry;
    }
    return nullptr;
}

// Software-prefetch the TT slot that accessSearchEvalCache(key, castling_rights, ep_square) will read,
// so a caller that knows a position a few instructions before probing it can hide the DRAM latency.
// The index math mirrors accessSearchEvalCache exactly (kept co-located so the two cannot drift).
inline void prefetchSearchEvalCache(uint64_t key, uint64_t castling_rights, int ep_square) {
    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);
    size_t idx = (Config::TT_WAYS <= 1)
        ? (updatedKey & g_tt_mask)
        : (updatedKey & (g_tt_size / Config::TT_WAYS - 1)) * Config::TT_WAYS;
    __builtin_prefetch(&searchEvalCache[idx], 0, 1);
}


/*
	Mate scores are in the game-ply frame: white mating at game ply G scores 9999999 - G, black mating -9999999 + G, the
	same value from every node. Stored as they are, a transposition reached at another ply would read a wrong mate
	distance, so mates are never stored by default. FIX_TT_MATE stores a mate as its distance from the stored position
	(game ply `ply`, i.e. state_history.size() with that position on top) and converts it back at the reader's ply. A
	mate-range value naming a ply before the stored position is a window bound (the scouts' sentinel windows), not a mate,
	and is still not stored.
*/
inline bool tt_score_storable(int score, int ply) {
    if (score > -9000000 && score < 9000000)
        return true;
    if (!Config::FIX_TT_MATE)
        return false;
    return score > 0 ? score <= 9999999 - ply : score >= -9999999 + ply;
}

inline int tt_score_to_entry(int score, int ply) {
    if (!Config::FIX_TT_MATE)
        return score;
    return score >= 9000000 ? score + ply : score <= -9000000 ? score - ply : score;
}

inline int tt_score_from_entry(int score, int ply) {
    if (!Config::FIX_TT_MATE)
        return score;
    return score >= 9000000 ? score - ply : score <= -9000000 ? score + ply : score;
}

// A store for the position the slot already holds replaces its score when the new search is at least as deep, or (TT_REPL_FIX,
// S2-29) on one of SF18's exceptions to depth preference: the new result is exact, it is fewer than TT_REPL_SLACK plies
// shallower, or the entry was stored by an earlier search.
inline bool tt_same_position_replaces(const TTEntry& e, int depth_used, TTFlag flag) {
    if (e.depth <= depth_used)
        return true;
    const int f = Config::TT_REPL_FIX;
    if (f == 0)
        return false;
    return ((f & Config::TT_REPL_EXACT) && flag == TTFlag::EXACT) ||
           ((f & Config::TT_REPL_NEAR) && depth_used > e.depth - Config::TT_REPL_SLACK) ||
           ((f & Config::TT_REPL_AGE) && e.gen != (g_tt_gen & TTEntry::GEN_MASK));
}

// S2-29 counts (counter build only, EXTRA_FLAGS=-DFIXCNT_BUILD; printed as TTSCNT with FIX_COUNT_LOG): stores reaching a slot,
// those for the position the slot holds, and those today's rule refuses because the entry is deeper, split by which of
// TT_REPL_FIX's exceptions would have taken them and by whether the new bound differs in kind from the kept one.
#ifdef FIXCNT_BUILD
inline long g_cnt_tts_store = 0, g_cnt_tts_same = 0, g_cnt_tts_kept = 0, g_cnt_tts_kept_exact = 0, g_cnt_tts_kept_near = 0,
            g_cnt_tts_kept_old = 0, g_cnt_tts_kept_flip = 0;
inline void ttsCount(const TTEntry& e, uint64_t key, int depth_used, TTFlag flag) {
    ++g_cnt_tts_store;
    if (!e.valid || e.key != key)
        return;
    ++g_cnt_tts_same;
    if (e.depth <= depth_used)
        return;
    ++g_cnt_tts_kept;
    g_cnt_tts_kept_exact += (flag == TTFlag::EXACT);
    g_cnt_tts_kept_near += (depth_used > e.depth - Config::TT_REPL_SLACK);
    g_cnt_tts_kept_old += (e.gen != (g_tt_gen & TTEntry::GEN_MASK));
    g_cnt_tts_kept_flip += (flag != e.flag());
}
#define TTS_COUNT(e, k, d, f) ttsCount(e, k, d, f)
#else
#define TTS_COUNT(e, k, d, f) ((void)0)
#endif

inline void addToSearchEvalCache(uint64_t key, int num_plies, int score, int depth_used, TTFlag flag, int alpha_orig, int beta_orig, uint64_t castling_rights, int ep_square, Move move = Move()) {

	if (g_no_tt_store)
		return;
	if (!tt_score_storable(score, num_plies) || (score == 0 && !Config::ENABLE_TT_STORE_DRAW))
		return;
	score = tt_score_to_entry(score, num_plies);   // num_plies = the stored position's game ply at every call site

    uint64_t updatedKey = make_move_cache_key(key, castling_rights, ep_square);

    // Best-move field (SF rule): store a REAL move, or reset it when the slot now holds a DIFFERENT position;
    // done independently of the depth-preferred score gate below so the deepest same-position entries still
    // receive the node's move (else singular starves on exactly the best entries). A no-move store on the
    // SAME key preserves the existing move (a child-keyed score store must not erase a node-local move).
    // move stays {0,0,0}=none for every caller until the node-local accept-point stores populate it, so this
    // is inert (byte-identical) until singular reads it.
    bool real_move = (move.from_square != move.to_square);

    if (Config::TT_WAYS <= 1) {
        size_t idx = updatedKey & g_tt_mask;
        TTEntry& entry = searchEvalCache[idx];

        TTS_COUNT(entry, updatedKey, depth_used, flag);
        if (real_move || (updatedKey != entry.key))
            entry.move = move;

        // Take the slot on a new/colliding key, or replace a same-position entry when the new search is equal-or-deeper
        // (depth-preferred) or on a TT_REPL_FIX exception.
        if ((updatedKey != entry.key) || tt_same_position_replaces(entry, depth_used, flag)) {
            entry.key = updatedKey;
            entry.score = score;
            entry.depth = depth_used;
            entry.bound = static_cast<uint8_t>(flag);
            entry.valid = true;
            entry.gen = g_tt_gen & TTEntry::GEN_MASK;
        }
        return;
    }

    // N-way set-associative: pick the target slot (empty, same-position, or shallowest victim), then apply
    // the same move + depth-preferred score rules. Non-same-position victims are always taken (cross-position
    // eviction); same-position score is kept when the existing entry is deeper.
    size_t base = (updatedKey & (g_tt_size / Config::TT_WAYS - 1)) * Config::TT_WAYS;
    TTEntry* victim = nullptr;
    for (int i = 0; i < Config::TT_WAYS; ++i) {
        TTEntry& e = searchEvalCache[base + i];
        if (!e.valid) { victim = &e; break; }
        if (e.key == updatedKey) { victim = &e; break; }
        if (victim == nullptr || e.depth < victim->depth)
            victim = &e;
    }
    TTEntry& entry = *victim;
    TTS_COUNT(entry, updatedKey, depth_used, flag);

    if (real_move || (updatedKey != entry.key))
        entry.move = move;

    if ((updatedKey != entry.key) || tt_same_position_replaces(entry, depth_used, flag)) {
        entry.key = updatedKey;
        entry.score = score;
        entry.depth = depth_used;
        entry.bound = static_cast<uint8_t>(flag);
        entry.valid = true;
        entry.gen = g_tt_gen & TTEntry::GEN_MASK;
    }
}


inline int printSearchEvalCacheStats() {
	
	/*
		Function to print the position cache size as well as return it
		
		Returns:
		The number of entries in the cache
	*/
	
    // Direct-mapped array: number of slots (capacity), like the Q / move-gen caches
    int num_entries = searchEvalCache.size();

    // Estimate the memory usage in bytes
    size_t size_in_bytes = (size_t)num_entries * sizeof(TTEntry);

    // Print the results
    std::cout << "TT CACHE: "<< std::endl;
    std::cout << "Number of entries: " << num_entries << std::endl;
    std::cout << "Estimated size in bytes: " << size_in_bytes << std::endl;
	std::cout << "Estimated size in Megabytes: " << (size_in_bytes >> 20) << std::endl;
	
	return num_entries;
}


inline void updateMoveCacheForBetaCutoff(uint64_t zobrist, uint64_t castling, uint64_t ep_square, Move move, const std::vector<Move>& node_moves, std::vector<BoardState>& state_history){
    // With SCRATCH_REUSE a missing slot copies the node's list into its own storage (no allocation once the slot has held a
    // list this long) and a present slot needs no copy at all; otherwise every call takes a private copy, as it always did.
    std::vector<Move> own_copy;
    if (!Config::SCRATCH_REUSE)
        own_copy = node_moves;
    const std::vector<Move>& moves = Config::SCRATCH_REUSE ? node_moves : own_copy;
    uint64_t updatedKey = make_move_cache_key(zobrist, castling, ep_square);
    // Read the slot directly: accessMutableMoveGenCache would stamp the key first,
    // making the miss below undetectable and silently discarding the move list
    size_t idx = updatedKey & g_mg_mask;
    MoveEntry& moveEntry = moveGenCache[idx];

    if (!moveEntry.valid || moveEntry.key != updatedKey){
        /* auto it = std::find(moves.begin(), moves.end(), move);
        if (it != moves.end() && it != moves.begin()) {
            std::iter_swap(it, moves.begin());
        } */
        moveEntry.key = updatedKey;
        moveEntry.valid = true;
        moveEntry.quiets_pending = false;   // the caller marks a lazy node's capture-only list again (Config::SV2_LAZY_GEN)
        // Record where the cutoff move sat in the freshly generated list (a cutoff deep in the
        // list flags a poorly-ordered node for the lazy re-sort). Gated: off = no extra find.
        if (Config::ENABLE_LAZY_RESORT) {
            auto it = std::find(moves.begin(), moves.end(), move);
            moveEntry.last_cutoff_index = (it != moves.end()) ? (int)std::distance(moves.begin(), it) : -1;
            moveEntry.reuse_count = 0;
        }
        if (Config::SCRATCH_REUSE) {
            moveEntry.moves.assign(moves.begin(), moves.end());
            promoteMoveToFront(moveEntry.moves, move);
        } else {
            promoteMoveToFront(own_copy, move);
            moveEntry.moves = std::move(own_copy);
        }

        /* int num_plies = static_cast<int>(state_history.size());
        int max_cache_size;
        // Code segment to control cache size
        if(num_plies < 30){
            max_cache_size = 800000;         
        }else if(num_plies < 50){
            max_cache_size = 1600000;
        }else if(num_plies < 75){
            max_cache_size = 2400000; 
        }else{
            max_cache_size = 3000000; 
        } */
        //addToMoveGenCache(zobrist, /* max_cache_size * Config::ACTIVE->cache_size_multiplier, */ moves, castling, ep_square);
        return;
    }

    /* auto it = std::find(moveList.begin(), moveList.end(), move);
    if (it != moveList.end() && it != moveList.begin()) {
        std::iter_swap(it, moveList.begin());
    } */

    if (Config::ENABLE_LAZY_RESORT) {
        auto it = std::find(moveEntry.moves.begin(), moveEntry.moves.end(), move);
        moveEntry.last_cutoff_index = (it != moveEntry.moves.end()) ? (int)std::distance(moveEntry.moves.begin(), it) : -1;
        moveEntry.reuse_count = 0;
    }

    promoteMoveToFront(moveEntry.moves, move);
}

inline void storeKillerMove(int ply, Move move) {
    if (!(killerMoves[ply][0] == move)) {
        killerMoves[ply][1] = killerMoves[ply][0];
        killerMoves[ply][0] = move;
    }
}

inline int killerBonus(int ply, Move move) {
    if (ply > 63)
        return 0;

    if (killerMoves[ply][0] == move)
		return 10000;

	if (killerMoves[ply][1] == move)
		return 9000;	
	return 0;
}

inline void decayHistoryHeuristics() {
    for (int side = 0; side < 2; ++side) {
        for (int from = 0; from < 64; ++from) {
            for (int to = 0; to < 64; ++to) {
                historyHeuristics[side][from][to] >>= DECAY_FACTOR;
            }
        }
    }
}

// Mask-based twins for the ordering path (move_gen.h has no BoardState in scope).
inline int &cmh_ref_bb(int side, const Move &ctx, uint8_t from, uint8_t to, uint64_t pM, uint64_t nM,
                       uint64_t bM, uint64_t rM, uint64_t qM, uint64_t kM)
{
    if (Config::CONT_FORM)
        return contHistF[side][cf_ctx1(ctx, piece_type_at_bb(ctx.to_square, pM, nM, bM, rM, qM, kM))]
                               [pcont_ent_key_bb(from, to, pM, nM, bM, rM, qM, kM)];
    if (Config::CONT_HIST_PIECE_KEY)
        return counterMoveHeuristicsP[side][pcont_ctx_key_bb(ctx, pM, nM, bM, rM, qM, kM)]
                                          [pcont_ent_key_bb(from, to, pM, nM, bM, rM, qM, kM)];
    return counterMoveHeuristics[side][cont_ctx_key_bb(ctx, pM, nM, bM, rM, qM, kM)]
                                     [cont_ent_key_bb(from, to, pM, nM, bM, rM, qM, kM)];
}
// Read-only twin of cmh_ref_bb for move ordering, through the HIST_DIRTY_GATE read.
inline int cmh_get_bb(int side, const Move &ctx, uint8_t from, uint8_t to, uint64_t pM, uint64_t nM,
                      uint64_t bM, uint64_t rM, uint64_t qM, uint64_t kM)
{
    if (Config::CONT_FORM)
        return contHistF[side][cf_ctx1(ctx, piece_type_at_bb(ctx.to_square, pM, nM, bM, rM, qM, kM))]
                               [pcont_ent_key_bb(from, to, pM, nM, bM, rM, qM, kM)];
    if (Config::CONT_HIST_PIECE_KEY)
        return counterMoveHeuristicsP[side][pcont_ctx_key_bb(ctx, pM, nM, bM, rM, qM, kM)]
                                          [pcont_ent_key_bb(from, to, pM, nM, bM, rM, qM, kM)];
    return cmh_read_gated(side, cont_ctx_key_bb(ctx, pM, nM, bM, rM, qM, kM), cont_ent_key_bb(from, to, pM, nM, bM, rM, qM, kM));
}
// moveFrequency read through the MF_PRESENCE map. A decayed entry keeps its bit and still reads the table.
extern uint64_t g_mf_present[2][64];
inline int mf_get(int side, int from, int to)
{
    if (Config::MOVE_FREQ_PCT != 100)   // the weight knob; at 100 the read below is unchanged
        return Config::MOVE_FREQ_PCT == 0 ? 0 : moveFrequency[side][from][to] * Config::MOVE_FREQ_PCT / 100;
    if (Config::MF_PRESENCE)
    {
        const bool present = (g_mf_present[side][from] >> to) & 1;
        if (Config::MF_PRESENCE == 2)
        {
            const int v = moveFrequency[side][from][to];
            if (!present && v != 0)
                ++g_gate_mismatch;
            return v;
        }
        if (!present)
            return 0;
    }
    return moveFrequency[side][from][to];
}
inline int &ch2_ref_bb(int side, const Move &ctx, uint8_t from, uint8_t to, uint64_t pM, uint64_t nM,
                       uint64_t bM, uint64_t rM, uint64_t qM, uint64_t kM)
{
    if (Config::CONT_HIST_PIECE_KEY)
        return contHist2P[side][pcont_ctx_key_bb(ctx, pM, nM, bM, rM, qM, kM)]
                               [pcont_ent_key_bb(from, to, pM, nM, bM, rM, qM, kM)];
    return contHist2[side][cont_ctx_key_bb(ctx, pM, nM, bM, rM, qM, kM)]
                          [cont_ent_key_bb(from, to, pM, nM, bM, rM, qM, kM)];
}

inline void decayCounterMoveHeuristics() {
    if (Config::CONT_HIST_PIECE_KEY) {
        for (int side = 0; side < 2; ++side)
            for (int c = 0; c < PCONT_DIM; ++c)
                for (int e = 0; e < PCONT_DIM; ++e)
                    counterMoveHeuristicsP[side][c][e] >>= DECAY_FACTOR;
        return;
    }
    // Only chunks marked in g_cmh_dirty can be non-zero; the rest stay 0 under the shift.
    int *base = &counterMoveHeuristics[0][0][0];
    for (int w = 0; w < 2 * 4096; ++w) {
        for (uint64_t bits = g_cmh_dirty[w]; bits; bits &= bits - 1) {
            int *p = base + (size_t)w * 4096 + 64 * __builtin_ctzll(bits);
            for (int k = 0; k < 64; ++k)
                p[k] >>= DECAY_FACTOR;
        }
    }
}

// Zero the from x to counterMoveHeuristics: the marked chunks, then the marks.
inline void clearCounterMoveHeuristics() {
    int *base = &counterMoveHeuristics[0][0][0];
    for (int w = 0; w < 2 * 4096; ++w) {
        for (uint64_t bits = g_cmh_dirty[w]; bits; bits &= bits - 1)
            std::fill(base + (size_t)w * 4096 + 64 * __builtin_ctzll(bits),
                      base + (size_t)w * 4096 + 64 * __builtin_ctzll(bits) + 64, 0);
        g_cmh_dirty[w] = 0;
    }
}

inline void decayContHist2() {
    if (Config::CONT_HIST_PIECE_KEY) {
        for (int side = 0; side < 2; ++side)
            for (int c = 0; c < PCONT_DIM; ++c)
                for (int e = 0; e < PCONT_DIM; ++e)
                    contHist2P[side][c][e] >>= DECAY_FACTOR;
        return;
    }
    for (int side = 0; side < 2; ++side) {
        for (int from = 0; from < 4096; ++from) {
            for (int to = 0; to < 4096; ++to) {
                contHist2[side][from][to] >>= DECAY_FACTOR;
            }
        }
    }
}

inline void decayPieceContHist() {
    for (int side = 0; side < 2; ++side) {
        for (int ctx = 0; ctx < PCONT_DIM; ++ctx) {
            for (int ent = 0; ent < PCONT_DIM; ++ent) {
                pieceContHist[side][ctx][ent] >>= DECAY_FACTOR;
            }
        }
    }
}

inline void decayThreatHist() {
    for (int side = 0; side < 2; ++side)
        for (int tf = 0; tf < 2; ++tf)
            for (int tt = 0; tt < 2; ++tt)
                for (int from = 0; from < 64; ++from)
                    for (int to = 0; to < 64; ++to)
                        threatHist[side][tf][tt][from][to] >>= DECAY_FACTOR;
}

inline void decayCaptureHistory() {
    for (int side = 0; side < 2; ++side) {
        for (int from = 0; from < 64; ++from) {
            for (int to = 0; to < 64; ++to) {
                captureHistory[side][from][to] >>= DECAY_FACTOR;
            }
        }
    }
    if (Config::CAPTURE_HIST_VICTIM) {
        for (int side = 0; side < 2; ++side)
            for (int a = 0; a < 7; ++a)
                for (int v = 0; v < 7; ++v)
                    for (int to = 0; to < 64; ++to)
                        captureHistoryV[side][a][v][to] >>= DECAY_FACTOR;
    }
}

// Saturating "gravity" update for the cutoff-history tables: h moves toward delta but can never exceed
// +-MAX_HISTORY (the h*|delta|/MAX term cancels the gain near the bound). Used with +bonus on the move
// that caused the beta cutoff and -bonus (malus) on the moves tried-and-failed before it.
inline void hist_update(int &h, int delta) {
    if (delta > Config::MAX_HISTORY) delta = Config::MAX_HISTORY;
    else if (delta < -Config::MAX_HISTORY) delta = -Config::MAX_HISTORY;
    int ad = delta < 0 ? -delta : delta;
    h += delta - h * ad / Config::MAX_HISTORY;
}

// The history bonus of a cutoff at remaining depth rd: rd^2 x HISTORY_BONUS_SCALE / 100 as built, or with HIST_H1 bit 2 the
// capped linear form of the reference engines (never below 0).
inline int hist_bonus(int rd) {
    if (Config::HIST_H1 & 2)
        return std::max(0, std::min(Config::HIST_BONUS_C1 * rd + Config::HIST_BONUS_C0, Config::HIST_BONUS_CAP));
    return (rd * rd * Config::HISTORY_BONUS_SCALE) / 100;
}

// CONT_FORM: a node at ply `ply` records its incoming move and that move's piece (the piece now on its destination; 0 for a
// null move) in the per-ply stacks, so the contexts 2, 4 and 6 plies back are always the current path's.
inline void cf_push_incoming(int ply, const Move &prev, const BoardState &st)
{
    if (ply < 1 || ply > MAX_PLY)
        return;
    g_searchStack[ply - 1] = prev;
    g_searchPiece[ply - 1] = prev.from_square != prev.to_square ? (uint8_t)piece_type_at(st, prev.to_square) : 0;
}
// CONT_FORM: the context block of the move made k plies before a node at `ply` (k even = the mover's own move), or -1.
// qsearch orders at plies up to MAX_PLY + MAX_QDEPTH, past the stacks' end: those slots have no context.
inline int cf_ctx_back(int ply, int k)
{
    const int d = ply - k;
    if (d < 0 || d >= MAX_PLY || !g_searchPiece[d])
        return -1;
    return cf_key(g_searchPiece[d], g_searchStack[d].to_square, k & 1);
}
// CONT_FORM: the table's value for an entry at one ply back (0 when that ply has no move).
inline int cf_ply(int side, int ply, int k, int ent)
{
    const int c = cf_ctx_back(ply, k);
    return c < 0 ? 0 : contHistF[side][c][ent];
}
// CONT_FORM: the ordering's plies 2, 4 and 6, weighted CF_W2 / CF_W4 / CF_W6 percent of the ply-1 term (Stockfish: half each).
inline int cf_more_sum(int side, int ply, int ent)
{
    static constexpr int K[3] = {2, 4, 6};
    const int w[3] = {Config::CF_W2, Config::CF_W4, Config::CF_W6};
    int s = 0;
    for (int j = 0; j < 3; ++j)
    {
        if (!w[j])
            continue;
        const int c = cf_ctx_back(ply, K[j]);
        if (c >= 0)
            s += contHistF[side][c][ent] * w[j] / 100;
    }
    return s;
}
// CONT_FORM: a cutoff's bonus (or a malus, delta < 0) at plies 2, 4 and 6, the same delta at each ply as in Stockfish 15; a ply
// whose ordering weight is 0 is neither read nor written.
inline void cf_more_update(int side, int ply, int ent, int delta)
{
    static constexpr int K[3] = {2, 4, 6};
    const int w[3] = {Config::CF_W2, Config::CF_W4, Config::CF_W6};
    for (int j = 0; j < 3; ++j)
    {
        if (!w[j])
            continue;
        const int c = cf_ctx_back(ply, K[j]);
        if (c >= 0)
            hist_update(contHistF[side][c][ent], delta);
    }
}
// CONT_FORM: the periodic halving, where the from x to counter-move table is halved.
inline void decayContHistF() {
    int *p = &contHistF[0][0][0];
    for (long i = 0; i < 2L * CF_CTX * CF_ENT; ++i)
        p[i] >>= DECAY_FACTOR;
}

// HIST_H1 bit 4: history ages once per search (x HIST_AGE / 1024) on the butterfly and capture tables, in place of the
// node-count halving. The victim-keyed capture table (CAPTURE_HIST_VICTIM) is the capture table in use when that knob is
// on, so it ages with them; the node-count halving covers it the same way (decayCaptureHistory).
inline void ageHistoryPerSearch() {
    for (int side = 0; side < 2; ++side) {
        for (int from = 0; from < 64; ++from) {
            for (int to = 0; to < 64; ++to) {
                historyHeuristics[side][from][to] = historyHeuristics[side][from][to] * Config::HIST_AGE / 1024;
                captureHistory[side][from][to] = captureHistory[side][from][to] * Config::HIST_AGE / 1024;
            }
        }
    }
    if (Config::CAPTURE_HIST_VICTIM) {
        for (int side = 0; side < 2; ++side)
            for (int a = 0; a < 7; ++a)
                for (int v = 0; v < 7; ++v)
                    for (int to = 0; to < 64; ++to)
                        captureHistoryV[side][a][v][to] = captureHistoryV[side][a][v][to] * Config::HIST_AGE / 1024;
    }
}

inline void decayMoveFrequency() {
    for (int side = 0; side < 2; ++side) {
        for (int from = 0; from < 64; ++from) {
            for (int to = 0; to < 64; ++to) {
                moveFrequency[side][from][to] >>= 2;
            }
        }
    }
}



inline int printMoveGenCacheStats() {
    /*
        Function to print stats for the move generation cache.

        Parameters:
        

        Returns:
        - Number of entries in the cache
    */

    int num_entries = moveGenCache.size();
    //std::cout << "Move cache stats:" << std::endl;
    //std::cout << "Number of entries: " << num_entries << std::endl;
    
    size_t total_moves = 0;

    for (const auto& entry : moveGenCache) {
        total_moves += entry.moves.size();
    }

    size_t size_of_keys = num_entries * sizeof(uint64_t);
    size_t size_of_vectors = num_entries * sizeof(std::vector<Move>);
    size_t size_of_moves = total_moves * sizeof(Move);

    size_t total_bytes = size_of_keys + size_of_vectors + size_of_moves;

    std::cout << "MOVE GEN:" << std::endl;
    std::cout << "Number of entries: " << num_entries << std::endl;
    std::cout << "Total moves stored: " << total_moves << std::endl;
    std::cout << "Estimated size in bytes: " << total_bytes << std::endl;
    std::cout << "Estimated size in megabytes: " << (total_bytes >> 20) << std::endl;
    

    return num_entries;
}

#endif