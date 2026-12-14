/* cpp_wrapper.cpp

@author: Ranuja Pinnaduwage

This file contains c++ code to emulate the python-chess components for generating legal moves as well as functions for evaluating a position

Code augmented from python-chess: https://github.com/niklasf/python-chess/tree/5826ef5dd1c463654d2479408a7ddf56a91603d6

*/

#include "cpp_bitboard.h"
#include "search_engine.h"
#include "cache_management.h"
#include "eval_v2.h"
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
#include <immintrin.h>
#include <stdint.h>


// Define masks for move generation
std::array<uint64_t, NUM_SQUARES> BB_KNIGHT_ATTACKS;
std::array<uint64_t, NUM_SQUARES> BB_KING_ATTACKS;
// 2-ring around each king square = the exact set of squares the king-zone loops in setAttackingLayer
// read; used as the midgame attack-layer cache key (built in initialize_attack_tables).
std::array<uint64_t, NUM_SQUARES> king_ring2;
// Pawn-shield masks for the attack-unit king-safety term: the three files (king file +/- 1) on the two
// ranks immediately in front of the king (toward the enemy). Friendly pawns intersecting this mask are
// the king's shield. Built in initialize_attack_tables.
std::array<uint64_t, NUM_SQUARES> white_king_shield;
std::array<uint64_t, NUM_SQUARES> black_king_shield;
// King-safety attack ZONE (tighter than king_ring2 to weight real attacks near the king over distant
// proximity): the king's square + its 8 neighbours (ring-1) plus those neighbours pushed one rank toward
// the enemy (the forward staging squares an attack lands on). Colour-specific via the forward push.
std::array<uint64_t, NUM_SQUARES> white_king_ks_zone;
std::array<uint64_t, NUM_SQUARES> black_king_ks_zone;
// Clamped variants (ENABLE_KS_ZONE_CLAMP): the ring is built around a king-square whose file/rank are pulled
// in one from the board edge (SF-style clamp file B..G, rank 2..7), so a corner/edge king gets a FULL 9-square
// ring instead of the geometrically-tiny raw one -- it then sees attackers a cornered king really faces
// (Bb5->f1, Ne5->f3) that the raw ring misses. Selected by the gate; raw tables remain the default.
std::array<uint64_t, NUM_SQUARES> white_king_ks_zone_clamped;
std::array<uint64_t, NUM_SQUARES> black_king_ks_zone_clamped;
// Forward 3-file span ahead of a pawn on each square (its own file + both neighbours, all ranks toward
// promotion). A pawn is passed iff no enemy pawn occupies this span. Mirrors getPPIncrement's mask shape;
// built in initialize_attack_tables and consumed by the search's passed-pawn pruning exemption.
std::array<uint64_t, NUM_SQUARES> passed_span_white;
std::array<uint64_t, NUM_SQUARES> passed_span_black;
// Latent pawn-support masks (up to 3 squares on the adjacent file, in the pawn's own rearward
// direction), indexed [is_white][square]. Pure functions of (square, colour) -> precomputed once.
std::array<std::array<uint64_t, NUM_SQUARES>, 2> latent_support_left_table;
std::array<std::array<uint64_t, NUM_SQUARES>, 2> latent_support_right_table;
std::array<std::array<uint64_t, NUM_SQUARES>, 2> BB_PAWN_ATTACKS;
std::vector<uint64_t> BB_DIAG_MASKS;
SlidingTable BB_DIAG_ATTACKS;
std::vector<uint64_t> BB_FILE_MASKS;
SlidingTable BB_FILE_ATTACKS;
std::vector<uint64_t> BB_RANK_MASKS;
SlidingTable BB_RANK_ATTACKS;
std::vector<std::vector<uint64_t>> BB_RAYS;


// Define global masks for piece placement
uint64_t pawns, knights, bishops, rooks, queens, kings, occupied_white, occupied_black, occupied;

// Passers flagged ONLY via the SF candidate path (ENABLE_PASSER_DETECT_SF) -- they still have an un-won
// stopper pawn, so evaluate_passers docks their realizability. Reset per position alongside the passed masks.
uint64_t candidate_passed_pawns = 0;

// Define global variables for offensive, defensive and piece value scores
int whiteOffensiveScore, blackOffensiveScore, whiteDefensiveScore, blackDefensiveScore;
int blackPieceVal, whitePieceVal;
// Per-side attacked-square counts, populated from attack_bitmasks after the piece loops when
// KS_MOB_EDGE is on. SF adds mg(mobility[Them] - mobility[Us]) into kingDanger (evaluate.cpp:452):
// a king is in more danger when the attacker's pieces are freer than its own defenders. Our mobility
// currently stays inside each per-piece evaluator's local total and reaches no other term, so this
// edge does not exist here. Zero and unread when the knob is off.
int g_mob_white = 0, g_mob_black = 0;
// Castling rights for the position under evaluation (python-chess rook-square bitboard), published once per
// eval by placement_and_piece_eval. SF11 reads castling rights in three places that are live only at high
// material -- shelter's MAX over both castling destinations, TrappedRook's doubling, and the
// shelter->kingDanger discount -- and our eval has never had access to any of it. Currently WRITTEN ONLY:
// no consumer reads it yet, so it costs one store per eval and changes nothing.
uint64_t g_castling_rights = 0;

// Per-piece MOBILITY (Config::ENABLE_PIECE_MOBILITY). "Safe" mobility area (own K/Q/pawns + enemy-pawn-attacked
// squares excluded) is computed once per side per eval; each piece adds MobilityBonus[popcount(attacks & area)]
// to its own return (blended by the mid/end dispatch). Nonlinear (diminishing returns), milli-pawn units,
// PACE/SPSA-tuned. Default-off => tables never read => byte-identical.
uint64_t mobilityArea_white, mobilityArea_black;
static constexpr int MobilityBonus_Knight[9]  = {-50,-25,-5,10,22,32,40,46,50};
static constexpr int MobilityBonus_Bishop[14] = {-40,-18,0,12,22,30,37,43,48,52,55,58,60,62};
static constexpr int MobilityBonus_Rook[15]   = {-40,-20,-4,6,14,20,26,31,35,38,41,44,46,48,50};
static constexpr int MobilityBonus_Queen[28]  = {-20,-14,-8,-3,2,7,11,15,18,21,24,27,29,31,33,35,
                                             37,39,41,43,45,47,49,51,53,55,57,59};


int central_score;

// Phase-0 light-eval gap probe accumulators (Config::LIGHT_GAP_PROBE). Recording only; never alters eval.
long long g_lge_n = 0;
long long g_lge_hist[7] = {0, 0, 0, 0, 0, 0, 0};
long long g_lge_abs_capture = 0, g_lge_abs_passed = 0, g_lge_abs_latent = 0, g_lge_abs_adv = 0;

// Phase-A SEE-frequency counter (Config::SEE_COUNT). Cumulative across a run.
long long see_calls = 0;

// SEE cache (Config::ENABLE_SEE_CACHE): per-position, keyed by [side][square], generation-validated.
uint64_t g_see_gen = 0;
uint64_t see_cache_gen[2][64] = {};
int see_cache_val[2][64] = {};
long long g_see_hits = 0, g_see_miss = 0;

/*
	Define a set of lookup tables
*/

// Define zobrist table, cache and insertion order for efficient hashing
uint64_t zobristTable[12][64];
uint64_t zobristTurn;

uint64_t castling_hash[4];
uint64_t ep_hash[65];


HugeVector<EvalEntry> evalCacheNew(CACHE_SIZE);

std::unordered_map<uint64_t, int> evalCache;
std::deque<uint64_t> insertionOrder;

/* std::unordered_map<uint64_t, int> quiesceEvalCache;
std::deque<uint64_t> quiesceinsertionOrder; */


HugeVector<MoveEntry> moveGenCache(CACHE_SIZE);
HugeVector<QTTEntry> quiesceEvalCache(CACHE_SIZE);
/* std::unordered_map<uint64_t, std::vector<Move>> moveGenCache;
std::deque<uint64_t> moveGenInsertionOrder; */

HugeVector<TTEntry> searchEvalCache(TT_CACHE_SIZE);

uint64_t g_tt_mask = TT_CACHE_MASK, g_eval_mask = CACHE_MASK, g_q_mask = CACHE_MASK, g_mg_mask = CACHE_MASK;
size_t g_tt_size = TT_CACHE_SIZE;

/*
	Resize the large tables once, from optional log2 entry-count knobs (TT_LOG2, EVAL_LOG2, QCACHE_LOG2, MGCACHE_LOG2, each
	clamped to 10..26). Unset knobs keep the compile-time size, so the default engine is unchanged. A changed size changes
	collisions and therefore the search tree. Reallocation uses a swap so a smaller table really releases its memory.
*/
void initTableSizes()
{
	static bool done = false;
	if (done)
		return;
	done = true;
	auto log2_knob = [](const char *name) -> int {
		const char *v = std::getenv(name);
		if (!v || !*v)
			return -1;
		return std::clamp(std::atoi(v), 10, 26);
	};
	bool changed = false;
	const int tt = log2_knob("TT_LOG2"), ev = log2_knob("EVAL_LOG2"), q = log2_knob("QCACHE_LOG2"), mg = log2_knob("MGCACHE_LOG2");
	if (tt >= 0 && (size_t(1) << tt) != g_tt_size)
	{
		g_tt_size = size_t(1) << tt;
		g_tt_mask = g_tt_size - 1;
		HugeVector<TTEntry>(g_tt_size).swap(searchEvalCache);
		changed = true;
	}
	if (ev >= 0 && (uint64_t(1) << ev) - 1 != g_eval_mask)
	{
		g_eval_mask = (uint64_t(1) << ev) - 1;
		HugeVector<EvalEntry>(size_t(1) << ev).swap(evalCacheNew);
		changed = true;
	}
	if (q >= 0 && (uint64_t(1) << q) - 1 != g_q_mask)
	{
		g_q_mask = (uint64_t(1) << q) - 1;
		HugeVector<QTTEntry>(size_t(1) << q).swap(quiesceEvalCache);
		changed = true;
	}
	if (mg >= 0 && (uint64_t(1) << mg) - 1 != g_mg_mask)
	{
		g_mg_mask = (uint64_t(1) << mg) - 1;
		HugeVector<MoveEntry>(size_t(1) << mg).swap(moveGenCache);
		changed = true;
	}
	if (changed)
		std::cerr << "[tables] tt=" << searchEvalCache.size() << " eval=" << evalCacheNew.size() << " q=" << quiesceEvalCache.size()
		          << " movegen=" << moveGenCache.size() << " entries" << std::endl;
}

// When true, addToSearchEvalCache is a no-op: used to run a ProbCut verification subtree WITHOUT
// polluting the shared TT (diagnostic for the +17.5-node / -83-lightning split). Default false.
bool g_no_tt_store = false;

alignas(64) Move killerMoves[MAX_PLY][2];

alignas(64) Move counterMoves[64][64];

alignas(64) int counterMoveHeuristics[2][4096][4096] = {};
uint64_t g_cmh_dirty[2 * 4096] = {};   // non-zero chunks of counterMoveHeuristics (see cmh_ref)
long long g_gate_mismatch = 0;          // HIST_DIRTY_GATE / MF_PRESENCE verify mode (see cmh_read_gated, mf_get)

alignas(64) int historyHeuristics[2][64][64] = {};

alignas(64) int moveFrequency[2][64][64] = {};
alignas(64) uint64_t g_mf_present[2][64] = {};   // written moveFrequency entries: bit `to` of [side][from] (see mf_get)

alignas(64) int contHist2[2][4096][4096] = {};
alignas(64) int counterMoveHeuristicsP[2][PCONT_DIM][PCONT_DIM] = {};  // piece x to twin (CONT_HIST_PIECE_KEY)
alignas(64) int contHist2P[2][PCONT_DIM][PCONT_DIM] = {};              // piece x to twin (CONT_HIST_PIECE_KEY)

alignas(64) int pieceContHist[2][PCONT_DIM][PCONT_DIM] = {};
alignas(64) int contHistF[2][CF_CTX][CF_ENT] = {};   // the reference-form continuation table (CONT_FORM)

alignas(64) int threatHist[2][2][2][64][64] = {};

alignas(64) int pawnCorrHist[2][CORR_SIZE] = {};

alignas(64) int captureHistory[2][64][64] = {};
alignas(64) int captureHistoryV[2][7][7][64] = {};   // [side][attacker][victim][to] (CAPTURE_HIST_VICTIM)

alignas(64) Move g_searchStack[MAX_PLY] = {};
alignas(64) uint8_t g_searchPiece[MAX_PLY] = {};   // the piece of g_searchStack[d]'s move (CONT_FORM), 0 = none
alignas(64) Move g_excluded_move[MAX_PLY] = {};
long g_sing_eligible = 0, g_sing_gatepass = 0, g_sing_fire = 0;
alignas(64) int g_evalStack[MAX_PLY] = {};
alignas(64) int g_captureChain[MAX_PLY] = {};

// Per-ply move-list buffers: a node at ply d builds its (re)ordered move list in g_moveBuf[d] and
// its noisy/qsearch list in g_noisyBuf[d]. Children search at deeper plies (deeper buffers), so a
// node's buffer is never overwritten while it iterates -- this replaces the per-node heap alloc with
// reused storage. The *Fallback buffers handle a ply beyond the pool (cannot occur at real depth).
std::vector<Move> g_moveBuf[MOVE_POOL_PLIES];
std::vector<Move> g_noisyBuf[MOVE_POOL_PLIES];
std::vector<Move> g_moveBufFallback;
std::vector<Move> g_noisyBufFallback;
// Light-eval flag: when set, placement_and_piece_eval SKIPS the heavy dynamic terms (capture_gains,
// passed-pawn support, latent_threat, advanced_endgame) for a fast approximate eval at quiescent
// decision sites (qsearch stand-pat / futility). Default false = full eval = byte-identical.
bool g_eval_light = false;





// Define a heat map for attacks
alignas(64) std::array<std::array<std::array<int, 8>, 8>, 2> attackingLayer;

// Define heat maps for piece placement for both white and black
alignas(64) std::array<std::array<std::array<int, 8>, 8>, 6> whitePlacementLayerBase = {{
    {{ // Pawns
        {{0,20,7,7,10,15,20,0}},
        {{0,20,5,5,7,15,20,0}},
        {{0,15,15,30,25,35,30,0}},
        {{0,0,20,50,60,35,30,0}},
        {{0,0,20,50,60,35,30,0}},
        {{0,15,15,30,25,35,30,0}},
        {{0,20,5,5,7,15,20,0}},
        {{0,20,7,7,10,15,20,0}}
    }},
    {{ // Knights 
		{{  0,  5, 10, 15, 15, 10,  5,  0 }}, // File A
		{{  5, 10, 20, 25, 25, 20, 10,  5 }}, // File B
		{{ 10, 20, 30, 35, 35, 30, 20, 10 }}, // File C
		{{ 15, 25, 35, 40, 40, 35, 25, 15 }}, // File D (center)
		{{ 15, 25, 35, 40, 40, 35, 25, 15 }}, // File E (center)
		{{ 10, 20, 30, 35, 35, 30, 20, 10 }}, // File F
		{{  5, 10, 20, 25, 25, 20, 10,  5 }}, // File G
		{{  0,  5, 10, 15, 15, 10,  5,  0 }}  // File H
	}},
    {{ // Bishops
        {{10,10,20,20,25,25,15,20}},
        {{10,20,20,35,20,25,20,20}},
        {{10,20,25,35,35,25,20,20}},
        {{10,25,25,35,35,25,20,20}},
        {{10,25,25,35,35,25,20,20}},
        {{10,20,25,35,35,25,20,20}},
        {{10,20,20,35,20,25,20,20}},
        {{10,10,20,20,25,25,15,20}}
    }},
    {{ // Rooks
        {{0,0,0,0,0,0,0,0}},
        {{0,0,3,10,10,2,0,0}},
        {{0,0,3,15,15,5,0,0}},
        {{0,0,3,20,25,5,0,0}},
        {{0,0,3,20,25,5,0,0}},
        {{0,0,3,15,15,5,0,0}},
        {{0,0,3,10,10,2,0,0}},
        {{0,0,0,0,0,0,0,0}}
    }},
    {{ // Queens
        {{40,20,40,40,35,20,15,20}},
		{{40,30,60,60,55,25,20,20}},
		{{40,40,65,65,60,20,20,20}},
		{{40,45,65,65,60,25,20,20}},
		{{40,45,65,65,60,25,20,20}},
		{{40,40,65,65,60,20,20,20}},
		{{40,30,60,60,55,20,20,20}},
		{{40,20,40,40,35,20,20,20}}
    }},
    {{ // Kings - Endgame
		{{  0,  5,  5,  5,  5,  5,  5,  0 }},
		{{  5, 10, 15, 20, 20, 15, 10,  5 }},
		{{  5, 15, 25, 30, 30, 25, 15,  5 }},
		{{  5, 20, 30, 35, 35, 30, 20,  5 }},
		{{  5, 20, 30, 35, 35, 30, 20,  5 }},
		{{  5, 15, 25, 30, 30, 25, 15,  5 }},
		{{  5, 10, 15, 20, 20, 15, 10,  5 }},
		{{  0,  5,  5,  5,  5,  5,  5,  0 }}
	}}
}};

alignas(64) std::array<std::array<std::array<int, 8>, 8>, 6> blackPlacementLayerBase = {{
    {{ // Pawns
		{{ 0, 20, 15, 10,  7,  7, 20,  0 }},
		{{ 0, 20, 15,  7,  5,  5, 20,  0 }},
		{{ 0, 30, 35, 25, 30, 15, 15,  0 }},
		{{ 0, 30, 35, 60, 50, 20,  0,  0 }},
		{{ 0, 30, 35, 60, 50, 20,  0,  0 }},
		{{ 0, 30, 35, 25, 30, 15, 15,  0 }},
		{{ 0, 20, 15,  7,  5,  5, 20,  0 }},
		{{ 0, 20, 15, 10,  7,  7, 20,  0 }}
	}},
    {{ // Knights 
		{{  0,  5, 10, 15, 15, 10,  5,  0 }}, // File A
		{{  5, 10, 20, 25, 25, 20, 10,  5 }}, // File B
		{{ 10, 20, 30, 35, 35, 30, 20, 10 }}, // File C
		{{ 15, 25, 35, 40, 40, 35, 25, 15 }}, // File D (center)
		{{ 15, 25, 35, 40, 40, 35, 25, 15 }}, // File E (center)
		{{ 10, 20, 30, 35, 35, 30, 20, 10 }}, // File F
		{{  5, 10, 20, 25, 25, 20, 10,  5 }}, // File G
		{{  0,  5, 10, 15, 15, 10,  5,  0 }}  // File H
	}},
    {{ // Bishops
        {{20,15,25,25,20,20,10,10}},
		{{20,20,25,20,35,20,20,10}},
		{{20,20,25,35,35,25,20,10}},
		{{20,20,25,35,35,25,25,10}},
		{{20,20,25,35,35,25,25,10}},
		{{20,20,25,35,35,25,20,10}},
		{{20,20,25,20,35,20,20,10}},
		{{20,15,25,25,20,20,10,10}}
    }},
    {{ // Rooks
        {{0,0,0,0,0,0,0,0}},
        {{0,0,2,10,10,3,0,0}},
        {{0,0,5,15,15,3,0,0}},
        {{0,0,5,25,20,3,0,0}},
        {{0,0,5,25,20,3,0,0}},
        {{0,0,5,15,15,3,0,0}},
        {{0,0,2,10,10,3,0,0}},
        {{0,0,0,0,0,0,0,0}}
    }},
    {{ // Queens
        {{20,15,20,35,40,40,20,40}},
		{{20,20,25,55,60,60,30,40}},
		{{20,20,20,60,65,65,40,40}},
		{{20,20,25,60,65,65,45,40}},
		{{20,20,25,60,65,65,45,40}},
		{{20,20,20,60,65,65,40,40}},
		{{20,20,20,55,60,60,30,40}},
		{{20,20,20,35,40,40,20,40}}
    }},
    {{ // Kings - Endgame
		{{  0,  5,  5,  5,  5,  5,  5,  0 }},
		{{  5, 10, 15, 20, 20, 15, 10,  5 }},
		{{  5, 15, 25, 30, 30, 25, 15,  5 }},
		{{  5, 20, 30, 35, 35, 30, 20,  5 }},
		{{  5, 20, 30, 35, 35, 30, 20,  5 }},
		{{  5, 15, 25, 30, 30, 25, 15,  5 }},
		{{  5, 10, 15, 20, 20, 15, 10,  5 }},
		{{  0,  5,  5,  5,  5,  5,  5,  0 }}
	}}

}};

// Working placement layers the eval hot path reads. Rebuilt from the *Base arrays scaled by the
// per-piece SCALE_PLACE_* knobs at init (rebuild_scaled_placement), so the hot path is a plain array
// read with NO per-read division. Default knobs (100) reproduce the base arrays exactly (byte-identical).
// Static-ordering tiebreaker instrumentation (declared in move_gen.h).
long g_static_order_eligible = 0;
long g_static_order_fires = 0;

// Declared extern in move_gen.h so move ordering can score quiets from the same tables the eval uses.
alignas(64) std::array<std::array<std::array<int, 8>, 8>, 6> whitePlacementLayer = whitePlacementLayerBase;
alignas(64) std::array<std::array<std::array<int, 8>, 8>, 6> blackPlacementLayer = blackPlacementLayerBase;

void rebuild_scaled_placement(){
	// Index order matches whitePlacementLayer[pieceType-1]: 0=pawn,1=knight,2=bishop,3=rook,4=queen,5=king.
	// Rook PST is dead code (never read) -> scale 100. King placement is endgame-only (SCALE_PLACE_KING_EG).
	const int sc[6] = { Config::SCALE_PLACE_PAWN, Config::SCALE_PLACE_KNIGHT, Config::SCALE_PLACE_BISHOP,
	                    100, Config::SCALE_PLACE_QUEEN, Config::SCALE_PLACE_KING_EG };
	for (int p = 0; p < 6; ++p)
		for (int x = 0; x < 8; ++x)
			for (int y = 0; y < 8; ++y){
				whitePlacementLayer[p][x][y] = whitePlacementLayerBase[p][x][y] * sc[p] / 100;
				blackPlacementLayer[p][x][y] = blackPlacementLayerBase[p][x][y] * sc[p] / 100;
			}

	// The queen PST is the one table here whose files are not mirrors: A disagrees with H on rank 7
	// (15 vs 20) and B with G on rank 6 (25 vs 20), 5 mp each, in both colour tables. Those two cells
	// are the whole of the residual file-mirror violation class. Both repair directions are themselves
	// symmetric, so the choice is a tuning question rather than a correctness one and is left to a knob:
	// 1 keeps the larger value, 2 keeps the smaller, 3 mirrors the kingside half onto the queenside.
	// Mode 0 leaves the tables untouched and byte-identical.
	if (Config::QUEEN_PST_FILE_SYM_MODE){
		constexpr int QUEEN_PST = 4;
		for (int x = 0; x < 4; ++x)
			for (int y = 0; y < 8; ++y){
				int &wq = whitePlacementLayer[QUEEN_PST][x][y];
				int &wk = whitePlacementLayer[QUEEN_PST][7 - x][y];
				int &bq = blackPlacementLayer[QUEEN_PST][x][y];
				int &bk = blackPlacementLayer[QUEEN_PST][7 - x][y];
				const int w = Config::QUEEN_PST_FILE_SYM_MODE == 1 ? std::max(wq, wk)
				            : Config::QUEEN_PST_FILE_SYM_MODE == 2 ? std::min(wq, wk) : wk;
				const int b = Config::QUEEN_PST_FILE_SYM_MODE == 1 ? std::max(bq, bk)
				            : Config::QUEEN_PST_FILE_SYM_MODE == 2 ? std::min(bq, bk) : bk;
				wq = wk = w;
				bq = bk = b;
			}
	}
}

// Working pawn-structure tables the eval hot path reads. Rebuilt from the *_base arrays scaled by the
// SCALE_PAWN_* knobs at init (rebuild_scaled_pawn_tables), so the hot path is a plain array read with NO
// per-read division. Initialised to the base values so they are byte-identical before init runs; the
// wall/chain working arrays widen to int (a scaled value can exceed the uint8_t base range).
std::array<int, 8>  default_midgame_pawn_rank_bonus = default_midgame_pawn_rank_bonus_base;
std::array<int, 8>  passed_midgame_pawn_rank_bonus  = passed_midgame_pawn_rank_bonus_base;
std::array<int, 8>  endgame_pawn_rank_bonus         = endgame_pawn_rank_bonus_base;
std::array<int, 11> pawn_wall_file_bonus = []{
	std::array<int, 11> a{};
	for (size_t i = 0; i < a.size(); ++i) a[i] = pawn_wall_file_bonus_base[i];
	return a;
}();
std::array<int, 8>  pawn_chain_file_bonus = []{
	std::array<int, 8> a{};
	for (size_t i = 0; i < a.size(); ++i) a[i] = pawn_chain_file_bonus_base[i];
	return a;
}();

void rebuild_scaled_pawn_tables(){
	// Whole-table SCALE_* first, then the PER-RANK percentage on top: the whole-table knob moves the level,
	// the per-rank knobs move the SHAPE. Both default to 100, so the product is the base value unchanged.
	for (size_t i = 0; i < 8; ++i){
		default_midgame_pawn_rank_bonus[i] = default_midgame_pawn_rank_bonus_base[i] * Config::SCALE_PAWN_RANK    / 100
		                                     * Config::RANK_DEF_PCT[i] / 100;
		passed_midgame_pawn_rank_bonus[i]  = passed_midgame_pawn_rank_bonus_base[i]  * Config::SCALE_PASSED_RANK   / 100
		                                     * Config::RANK_PSD_PCT[i] / 100;
		endgame_pawn_rank_bonus[i]         = endgame_pawn_rank_bonus_base[i]         * Config::SCALE_ENDGAME_RANK  / 100
		                                     * Config::RANK_EG_PCT[i] / 100;
		pawn_chain_file_bonus[i]           = pawn_chain_file_bonus_base[i]           * Config::SCALE_PAWN_CHAIN     / 100
		                                     * Config::CHAIN_F_PCT[i] / 100;
	}
	for (size_t i = 0; i < 11; ++i)
		pawn_wall_file_bonus[i] = pawn_wall_file_bonus_base[i] * Config::SCALE_PAWN_WALL / 100
		                          * Config::WALL_F_PCT[i] / 100;
}

// King-safety working tables the eval hot path reads. ks_safety_table maps clamped attack-units to a
// danger value (the non-linear "additive pressure" curve, danger = min(units,KS_CAP)^2 / KS_DIVISOR);
// ks_phase_taper maps phase_score 0..128 to a /256 fade so king safety is at full weight in the
// midgame and fades toward the deep endgame (to KS_PHASE_FLOOR, default 0). Both are rebuilt once at init
// from the KS_* knobs (rebuild_ks_tables), so the hot path is a plain array read with NO per-eval division.
// Initialised to zero -> king safety contributes nothing until init runs. NOTE: KING_SAFETY_MAG defaults to
// 3000 (NOT 0), so midgame KS is LIVE in the shipped default; the tables carry that live term.
std::array<int, KS_MAX_UNITS + 1> ks_safety_table = {};
std::array<int, 129>              ks_phase_taper  = {};

void rebuild_ks_tables(){
	const int divisor = std::max(1, Config::KS_DIVISOR);
	const int cap     = std::clamp(Config::KS_CAP, 0, KS_MAX_UNITS);
	const int knee    = std::clamp(Config::KS_KNEE, 1, KS_MAX_UNITS);
	// Quadratic up to the knee, then linear (continuous slope = d/du[u^2/divisor] = 2*knee/divisor) so a
	// crowded king zone ramps gently instead of exploding via unbounded u^2. knee>=cap => pure quadratic.
	const int knee_val   = knee * knee / divisor;
	const int knee_slope = (2 * knee) / divisor;
	for (int u = 0; u <= KS_MAX_UNITS; ++u){
		int c = std::min(u, cap);
		ks_safety_table[u] = (c <= knee) ? (c * c / divisor)
		                                 : (knee_val + knee_slope * (c - knee));
	}
	// Smooth linear taper: full weight (256) at/below KS_PHASE_FULL, KS_PHASE_FLOOR at/above KS_PHASE_ZERO,
	// ramped between. phase_score is 0=full material/opening .. 128=bare kings/endgame, so FULL <= ZERO; king
	// danger is a midgame concern, so it is full in the opening/midgame and fades out toward the endgame.
	// KS_PHASE_FLOOR default 0 => fades to a hard 0 (byte-identical); >0 keeps a small SF-style residual so KS
	// never fully zeroes in the deep endgame.
	const int full  = std::clamp(Config::KS_PHASE_FULL, 0, 128);
	const int zero  = std::clamp(Config::KS_PHASE_ZERO, 0, 128);
	const int floor = std::clamp(Config::KS_PHASE_FLOOR, 0, 256);
	for (int ps = 0; ps <= 128; ++ps){
		int t;
		if (ps <= full)        t = 256;
		else if (ps >= zero)   t = floor;
		else if (zero <= full) t = (ps <= full) ? 256 : floor;  // degenerate: hard step at FULL
		else                   t = floor + (256 - floor) * (zero - ps) / (zero - full);
		ks_phase_taper[ps] = t;
	}
}

// Define array to hold the piece type
alignas(64) std::array<uint8_t, 64> pieceTypeLookUp = {};

std::array<uint64_t, 64> attack_bitmasks = {0ULL};


std::array<int, 64> pressure_white = {0};
std::array<int, 64> support_white = {0};
std::array<int, 64> pressure_black = {0};
std::array<int, 64> support_black = {0};

std::array<int, 64> num_attackers = {0};
std::array<int, 64> num_supporters = {0};

// Tactical-tension detector for capture_gains conditioning: the number of viable (SEE>=0) captures
// approximate_capture_gains found this position = how much material is genuinely in the crossfire.
// High => keep capg at full (real horizon work); ~0 => quiet position, capg over-fires -> dampen.
// Set as a byproduct inside approximate_capture_gains (near-free); read at the two capg apply sites.
int g_capg_tension = 0;

// capture_gains weight (percent) for THIS position. Default (ENABLE_CAPG_COND off) = the flat
// SCALE_CAPTURE_GAINS -> byte-identical. When on, slide from CAPG_LO_SCALE (quiet, tension<=LO) up to
// CAPG_HI_SCALE (tactical, tension>=HI) by the viable-capture count g_capg_tension. Conservative by
// design: HI should be small so ANY real tension keeps capg high; only confidently-quiet dampens.
inline int capg_conditioned_scale() {
	if (!Config::ENABLE_CAPG_COND) return Config::SCALE_CAPTURE_GAINS;
	const int t = g_capg_tension;
	const int lo = Config::CAPG_TENSION_LO, hi = Config::CAPG_TENSION_HI;
	const int los = Config::CAPG_LO_SCALE, his = Config::CAPG_HI_SCALE;
	if (hi <= lo || t >= hi) return (t >= hi) ? his : los;
	if (t <= lo) return los;
	return los + (his - los) * (t - lo) / (hi - lo);
}

// Diagnostic-only lazy-capgains probe (env CAPG_LAZY_PROBE). approximate_capture_gains is the most expensive
// term per call (~766 cycles vs 126 for a pawn), yet capg_conditioned_scale already damps its result to
// CAPG_LO_SCALE% in quiet positions -- i.e. we pay full price for a number we then throw most of away. This
// records the tension distribution and the resulting |capture_gains| so we can size how often the simulation
// could be SKIPPED before building anything. Read-only: never alters eval or the returned score.
static long long g_capgp_calls = 0, g_capgp_bucket[6] = {0}, g_capgp_small[6] = {0};
inline void capg_lazy_probe(int cg)
{
	static const bool on = std::getenv("CAPG_LAZY_PROBE") != nullptr;
	if (!on) return;
	int b = g_capg_tension > 4 ? 5 : (g_capg_tension < 0 ? 0 : g_capg_tension);
	++g_capgp_calls; ++g_capgp_bucket[b];
	if (std::abs(cg) < 50) ++g_capgp_small[b];      // "worth ~nothing": under a twentieth of a pawn
	if ((g_capgp_calls % 250000) == 0) {
		std::fprintf(stderr, "[CAPGP] calls=%lld", g_capgp_calls);
		for (int i = 0; i < 6; ++i)
			std::fprintf(stderr, "  t%d=%.1f%%(tiny %.0f%%)", i,
			             100.0 * g_capgp_bucket[i] / g_capgp_calls,
			             g_capgp_bucket[i] ? 100.0 * g_capgp_small[i] / g_capgp_bucket[i] : 0.0);
		std::fprintf(stderr, "\n");
	}
}

// Net midgame rook open-file/7th/connected bonus already folded into `total` this eval (Black-positive:
// White's rook-file edge is negative). Accumulated in evaluate_rooks_midgame; used post-capg to apply a
// tension-conditioned rescale. Endgame uses a different rook evaluator, so this stays 0 there (midgame-only).
int g_rook_file_bonus = 0;

// Rook-file weight (percent) for THIS position. Default (ENABLE_ROOK_TENSION_COND off) = 100 -> byte-identical.
// The rook's open-file/7th edge is worth MORE in quiet positions (no captures competing for the move) and should
// stay at default in tactical ones (a flat boost over-rewards it in sharp positions -> regresses Recapturing).
// Reuses the capg tension detector: slide from ROOK_COND_QUIET_SCALE (quiet, tension<=LO) down to 100 (tactical,
// tension>=HI). Conservative: any real tension pulls back toward default.
inline int rook_tension_scale() {
	if (!Config::ENABLE_ROOK_TENSION_COND) return 100;
	const int t = g_capg_tension;
	const int lo = Config::ROOK_COND_TENSION_LO, hi = Config::ROOK_COND_TENSION_HI;
	const int qs = Config::ROOK_COND_QUIET_SCALE;
	if (hi <= lo || t >= hi) return (t >= hi) ? 100 : qs;
	if (t <= lo) return qs;
	return qs + (100 - qs) * (t - lo) / (hi - lo);
}

std::array<int, 64> square_values = {0};

// Under ENABLE_PASSER_V3 the midgame passed-pawn rank bonus is not added inside the pawn loop (where
// attack_bitmasks is still incomplete); its unweighted value is stashed here per passer square and priced
// once post-loop, gated by the board-driven realizability R. Reset to 0 each eval; a 0 entry means "no
// deferred passer bonus for this square". Only ever written under the V3 gate, so V3-off is byte-identical.
std::array<int, 64> g_passer_mid_deferred = {0};
// Endgame twin of g_passer_mid_deferred (the endgame passed rank bonus, ppIncrement>=300 branch). Priced once
// post-loop × R so a higher endgame magnitude reaches realizable passers but not stopped ones. Reset per eval.
std::array<int, 64> g_passer_end_deferred = {0};

// The ONE priced value per passer square, exported by evaluate_passers() (ENABLE_PASSER_V3). Read by
// approximate_capture_gains so capture-ordering and eval agree on the same pawn's worth. Reset per eval.
std::array<int, 64> priced_passer = {0};

// Diagnostic-only static-eval term attribution (see EvalBreakdown in cpp_bitboard.h). Off during search.
EvalBreakdown g_eval_breakdown = {};
bool g_capture_eval_breakdown = false;
int g_ks_units_white = 0;  // diagnostic-only (set under g_capture_eval_breakdown): raw KS attack-units per king,
int g_ks_units_black = 0;  // exposed so the KS_FLOOR deadzone can be MEASURED from helped/hurt unit distributions.
// Scratch for advanced_endgame_eval's internal deltas (published into g_eval_breakdown only when capturing).
int g_ae_matedrive = 0;
int g_ae_passer = 0;

constexpr std::array<std::array<int, 7>, 7> support_weights = {{
    //             None  Pawn  Knight  Bishop  Rook  Queen  King
    /* None   */ {  0,    0,      0,      0,     0,     0,     0 },
    /* Pawn   */ {  0,   85,     20,     20,    15,     4,     0 }, 
    /* Knight */ {  0,   16,     13,     13,    11,     3,     0 }, 
    /* Bishop */ {  0,   15,     12,     12,    10,     3,     0 }, 
    /* Rook   */ {  0,   10,      8,     10,     7,     2,     0 }, 
    /* Queen  */ {  0,    5,      5,      5,     5,     1,     0 },
    /* King   */ {  0,    2,      1,      1,     1,     1,     0 }
}};

constexpr std::array<std::array<int, 7>, 7> pressure_weights = {{
    //             None  Pawn  Knight  Bishop  Rook  Queen  King
    /* None   */ {  0,    0,      0,      0,     0,     0,     0 },
    /* Pawn   */ {  0,   85,    100,    105,   125,   150,     0 }, 
    /* Knight */ {  0,   15,     13,     20,    50,   100,     0 }, 
    /* Bishop */ {  0,   14,     19,     12,    48,   100,     0 }, 
    /* Rook   */ {  0,   10,     10,     10,     7,    50,     0 }, 
    /* Queen  */ {  0,    5,      5,      5,     5,     1,     0 }, 
    /* King   */ {  0,    5,      5,      5,     5,     5,     0 } 
}};

constexpr int decrement_lookup[7] = {0,  5, 35, 35, 100, 150, 1000};  // [piece_type]
constexpr int pressure_increase_lookup[7] = {0,  5, 10, 10, 20,  30,  30};



bool horizon_mitigation_flag = false;
bool get_horizon_mitigation_flag(){return horizon_mitigation_flag;}

/*
	Set of functions to initialize masks for move generation
*/
void initialize_attack_tables() {
	
	/*
		Function to initialize attack tables for move generation
	*/
	
	// Define the position deltas for knights, kings and pawn moves
    std::vector<int8_t> knight_deltas = {17, 15, 10, 6, -17, -15, -10, -6};
    std::vector<int8_t> king_deltas = {9, 8, 7, 1, -9, -8, -7, -1};
    std::vector<int8_t> white_pawn_deltas = {-7, -9};
    std::vector<int8_t> black_pawn_deltas = {7, 9};
	
	// Fill up the tables for all possible knight, king and pawn moves
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        BB_KNIGHT_ATTACKS[sq] = sliding_attacks(sq, ~0ULL, knight_deltas);
        BB_KING_ATTACKS[sq] = sliding_attacks(sq, ~0ULL, king_deltas);
		BB_PAWN_ATTACKS[0][sq] = sliding_attacks(sq, ~0ULL, white_pawn_deltas);
        BB_PAWN_ATTACKS[1][sq] = sliding_attacks(sq, ~0ULL, black_pawn_deltas);
    }

    // Build the king 2-ring (king move squares + their neighbours) = the squares setAttackingLayer's
    // king-zone loops touch, used as the midgame attack-layer cache key.
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        uint64_t ring = BB_KING_ATTACKS[sq];
        uint64_t inner = BB_KING_ATTACKS[sq];
        while (inner) {
            ring |= BB_KING_ATTACKS[__builtin_ctzll(inner)];
            inner &= inner - 1;
        }
        king_ring2[sq] = ring;
    }

    // Build the pawn-shield masks: the three files around the king on the two ranks in front of it
    // (toward the enemy back rank). king_safety_score subtracts units for each friendly pawn here.
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        int x = sq & 7;
        int y = sq >> 3;
        uint64_t shield_white = 0;
        uint64_t shield_black = 0;
        for (int f = x - 1; f <= x + 1; ++f) {
            if (f < 0 || f > 7) continue;
            for (int d = 1; d <= 2; ++d) {
                int yw = y + d;  // white king shelters on the ranks above it
                int yb = y - d;  // black king shelters on the ranks below it
                if (yw <= 7) shield_white |= BB_SQUARES[yw * 8 + f];
                if (yb >= 0) shield_black |= BB_SQUARES[yb * 8 + f];
            }
        }
        white_king_shield[sq] = shield_white;
        black_king_shield[sq] = shield_black;

        // King-safety zone: ring-1 (king + neighbours) plus that ring pushed one rank toward the enemy.
        uint64_t ring1 = BB_KING_ATTACKS[sq] | BB_SQUARES[sq];
        uint64_t fwd_white = (ring1 << 8);   // toward rank 8 (white king's forward staging squares)
        uint64_t fwd_black = (ring1 >> 8);   // toward rank 1 (black king's)
        white_king_ks_zone[sq] = ring1 | fwd_white;
        black_king_ks_zone[sq] = ring1 | fwd_black;

        // Clamped-center variant: pull the ring center in one from each edge so a corner/edge king still gets a
        // full 9-square ring (SF clamps file to B..G, rank to 2..7).
        int cf = std::clamp(sq & 7, 1, 6);
        int cr = std::clamp(sq >> 3, 1, 6);
        uint8_t csq = (uint8_t)(cr * 8 + cf);
        uint64_t cring1 = BB_KING_ATTACKS[csq] | BB_SQUARES[csq];
        white_king_ks_zone_clamped[sq] = cring1 | (cring1 << 8);
        black_king_ks_zone_clamped[sq] = cring1 | (cring1 >> 8);
    }

    // Build the passed-pawn forward spans: for each square, the union over its own file and both
    // neighbouring files of every rank strictly ahead of the pawn (toward promotion). A pawn is passed
    // iff the enemy-pawn bitboard does not intersect this span. Shape mirrors getPPIncrement.
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        int x = sq & 7;
        int y = sq >> 3;
        uint64_t span_white = 0;
        uint64_t span_black = 0;
        for (int f = x - 1; f <= x + 1; ++f) {
            if (f < 0 || f > 7) continue;
            // White advances toward rank 8: every rank above y. y==7 has nothing ahead (avoid the UB shift).
            span_white |= BB_FILES[f] & (y < 7 ? ~((1ULL << ((y + 1) * 8)) - 1) : 0ULL);
            // Black advances toward rank 1: every rank below y. y==0 yields 0 naturally.
            span_black |= BB_FILES[f] & ((1ULL << (y * 8)) - 1);
        }
        passed_span_white[sq] = span_white;
        passed_span_black[sq] = span_black;
    }

    // Precompute the latent pawn-support masks (mirrors latent_support_mask_left/right): the adjacent
    // file's squares up to 3 ranks in the pawn's rearward direction. Indexed [is_white][square].
    for (int c = 0; c < 2; ++c) {
        bool is_white = (c == 1);
        for (int sq = 0; sq < NUM_SQUARES; ++sq) {
            int file = sq % 8;
            int rank = sq / 8;
            uint64_t lmask = 0ULL, rmask = 0ULL;
            for (int dr = 1; dr <= 3; ++dr) {
                int r = is_white ? (rank - dr) : (rank + dr);
                if (r < 0 || r > 7) break;
                if (file > 0) lmask |= BB_SQUARES[r * 8 + (file - 1)];
                if (file < 7) rmask |= BB_SQUARES[r * 8 + (file + 1)];
            }
            latent_support_left_table[c][sq] = lmask;
            latent_support_right_table[c][sq] = rmask;
        }
    }

	// Call the function to fill up the tables for all possible queen and rook moves
	attack_table({-9, -7, 7, 9},BB_DIAG_MASKS,BB_DIAG_ATTACKS);
	attack_table({-8, 8},BB_FILE_MASKS,BB_FILE_ATTACKS);
	attack_table({-1, 1},BB_RANK_MASKS,BB_RANK_ATTACKS);

#ifdef PEXT_SELFCHECK
	// Prove the PEXT row lookup returns identical attack sets to the reference
	// generator for every square and every masked-occupancy subset.
	{
		const std::vector<int8_t> diag_deltas = {-9, -7, 7, 9};
		const std::vector<int8_t> file_deltas = {-8, 8};
		const std::vector<int8_t> rank_deltas = {-1, 1};
		for (int sq = 0; sq < NUM_SQUARES; ++sq) {
			std::vector<uint64_t> subsets;
			carry_rippler(BB_DIAG_MASKS[sq], subsets);
			for (uint64_t s : subsets) assert(BB_DIAG_ATTACKS[sq][s] == sliding_attacks(sq, s, diag_deltas));
			subsets.clear();
			carry_rippler(BB_FILE_MASKS[sq], subsets);
			for (uint64_t s : subsets) assert(BB_FILE_ATTACKS[sq][s] == sliding_attacks(sq, s, file_deltas));
			subsets.clear();
			carry_rippler(BB_RANK_MASKS[sq], subsets);
			for (uint64_t s : subsets) assert(BB_RANK_ATTACKS[sq][s] == sliding_attacks(sq, s, rank_deltas));
		}
	}
#endif

	rays(BB_RAYS);
}

void attack_table(const std::vector<int8_t>& deltas, std::vector<uint64_t> &mask_table, SlidingTable &attack_table) {

	/*
		Function to initialize attack mask tables for diagonal, file and rank attacks

		Parameters:
		- deltas: A vector of position delta values, passed by reference
		- mask_table: An empty vector to hold the sliding attacks masks, passed by reference
		- attack_table: The table to fill, passed by reference

		Each square's attacks fill one block of the table's flat array: the masked occupancy subset is compressed
		with _pext_u64 into a dense index within the block (see SlidingTable).
	*/

	uint32_t next = 0;

	// Loop through all squares
    for (int square = 0; square < 64; ++square) {

		// Acquire sliding attacks mask for the given deltas
        uint64_t mask = sliding_attacks(square, 0ULL, deltas) & ~edges(square);

		const uint32_t size = 1u << __builtin_popcountll(mask);
		if (next + size > SlidingTable::CAPACITY) {
			std::cerr << "attack_table: SlidingTable::CAPACITY " << SlidingTable::CAPACITY << " too small" << std::endl;
			std::abort();
		}
		attack_table.mask[square] = mask;
		attack_table.offset[square] = next;

		// Acquire subsets of attacks mask and loop through them to form the attack table
		std::vector<uint64_t> subsets;
		carry_rippler(mask,subsets);
        for (uint64_t subset : subsets) {
            attack_table.data[next + _pext_u64(subset, mask)] = sliding_attacks(square, subset, deltas);
        }
		next += size;

		// Push the current mask to the full set
        mask_table.push_back(mask);
    }
}

uint64_t sliding_attacks(uint8_t square, uint64_t occupied, const std::vector<int8_t>& deltas) {
	
	/*
		Function to calculate sliding attacks
		
		Parameters:
		- square: The starting square
		- uint64_t: The mask of occupied pieces
		- deltas: A vector of position delta values, passed by reference
		
		Returns:
		A bitboard mask representing the sliding attacks possible from the given square with the given deltas
	*/
	
    uint64_t attacks = 0ULL;

	// Loop through the deltas
    for (int8_t delta : deltas) {
        uint8_t sq = square;

		// Keep applying the delta
        while (true) {
			
			// Check if the current square either wraps around or goes outside the board to break the loop
            sq += delta;
            if (!(0 <= sq && sq < 64) || square_distance(sq, sq - delta) > 2) {
                break;
            }

			// Add the square to the attacks mask
            attacks |= (1ULL << sq);

			// If the square is occupied, the attack stops there
            if (occupied & (1ULL << sq)) {
                break;
            }
        }
    }
    return attacks;
}

void carry_rippler(uint64_t mask, std::vector<uint64_t> &subsets) {
    
	/*
		Function to generate subsets of a given mask
		
		Parameters:
		- mask: The mask to create subsets of
		- subsets: An empty vector to hold the ssubsets, passed by reference		
	*/
	
	// Generates all subsets of the bitmask iteratively    
	uint64_t subset = 0ULL;
    do {
		// This operation flips bits in subset and ensures only bits set in mask are retained.
        subsets.push_back(subset);
        subset = (subset - mask) & mask;
    } while (subset);
    
}

void rays(std::vector<std::vector<uint64_t>> &rays) {
    
	/*
		Function to attack rays
		
		Parameters:
		- rays: An empty vector to hold the vectors of squares representing each ray, passed by reference
	*/
	
	// Loop through all squares to represent starting points
    for (size_t a = 0; a < 64; ++a) {
        std::vector<uint64_t> rays_row;
        uint64_t bb_a = 1ULL << a;
		
		// Loop through all squares to represent ending points
        for (size_t b = 0; b < 64; ++b) {
            uint64_t bb_b = 1ULL << b;
			
			// Get all diagonal, rank and file attacks for the given points
            if (BB_DIAG_ATTACKS[a][0] & bb_b) {
                rays_row.push_back((BB_DIAG_ATTACKS[a][0] & BB_DIAG_ATTACKS[b][0]) | bb_a | bb_b);
            } else if (BB_RANK_ATTACKS[a][0] & bb_b) {
                rays_row.push_back(BB_RANK_ATTACKS[a][0] | bb_a);
            } else if (BB_FILE_ATTACKS[a][0] & bb_b) {
                rays_row.push_back(BB_FILE_ATTACKS[a][0] | bb_a);
            } else {
                rays_row.push_back(0ULL);
            }
        }
		
		// Push each ray to the vector
        rays.push_back(rays_row);
    }    
}

uint64_t edges(uint8_t square) {
	
	/*
		Function to get a bitmask of the edges
		
		Parameters:
		- rays: An empty vector to hold the vectors of squares representing each ray, passed by reference
	*/
	
    uint8_t rank = square >> 3;  
    uint8_t file = square & 7;      

    uint64_t rank_mask = (0xFFULL | 0xFF00000000000000ULL) & ~(0xFFULL << (8 * rank));
    uint64_t file_mask = (0x0101010101010101ULL | 0x8080808080808080ULL) & ~(0x0101010101010101ULL << file);

    return rank_mask | file_mask;
}


/*
	Set of functions directly used to evaluate the position
*/

/*
	Weight, 0..256, on the PASSED rank table versus the ordinary one, from how obstructed the pawn is.

	`ppIncrement` (getPPIncrement) is already a graded obstruction score -- it starts from a base, is docked
	per enemy pawn stopping the promotion path and per blockade, and is credited for a clear path and for
	support -- but both pawn evaluators collapsed it to a boolean at one threshold, discarding the grading.
	Measured against SF18 that boolean sits in the wrong place: a pawn whose only stopper is on an adjacent
	file ahead scores ppIncrement 75, just under the midgame threshold of 100, yet is worth about as much as
	a true passer (+258..+329 vs +240..+273 at the 6th rank). SF15.1 classes that same shape as passed
	(pawns.cpp: `passed = !(stoppers ^ lever) || ...`), while routing it to the ordinary table pays 9 cp at
	the 7th rank where the passed table pays 108.

	Parameters:
	- ppIncrement: the graded obstruction score for this pawn
	- threshold: the legacy switch point, used when blending is off
	- lo, hi: ppIncrement span over which the tables interpolate

	Returns:
	0 = ordinary table outright, 256 = passed table outright. With blending off this returns only 0 or 256,
	reproducing the original switch exactly.
*/
static inline int passer_table_weight(int ppIncrement, int threshold, int lo, int hi) {
	if (!Config::ENABLE_PAWN_OBSTRUCTION_BLEND)
		return ppIncrement >= threshold ? 256 : 0;
	// A degenerate or inverted span is treated as a plain threshold rather than a division by zero, so a
	// mistuned pair can never produce garbage -- it just reproduces the legacy behaviour at `hi`.
	if (hi <= lo)
		return ppIncrement >= hi ? 256 : 0;
	return std::clamp((ppIncrement - lo) * 256 / (hi - lo), 0, 256);
}

inline int evaluate_pawns_midgame(uint8_t square, uint64_t& white_passed_pawns, uint64_t& black_passed_pawns, int& pawn_rank_bonus){
	// Initialize the evaluation
    int total = 0;
	int structural_bonus = 0;
	int positional_bonus = 0;
	
	// Initialize the maximum increment for pawn placement
	int ppIncrement = 200;
 	bool colour = bool(occupied_white & (BB_SQUARES[square])); 
    
	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;
    uint8_t x = square & 7;

	// If the piece is white (add negative values for evaluation)
    if (colour) {
		
		// First subtract the piece value
        total -= values[PAWN];
        whitePieceVal += values[PAWN];

		// Subtract the placement layer for the given piece at that square
		positional_bonus += whitePlacementLayer[PAWN - 1][x][y];

		// Subtract the score based on the attack of the opposing position and defense of white's own position
		positional_bonus += attackingLayer[0][x][y];
		positional_bonus += attackingLayer[1][x][y];
		
		// Similar to above, increment the absolute offensive and defensive scores
		// Bit shift to reduce global scores
		whiteOffensiveScore += attackingLayer[0][x][y] >> 1;
		whiteDefensiveScore += attackingLayer[1][x][y] >> 2;

		update_global_central_scores(-((whitePlacementLayer[PAWN - 1][x][y]) << 1), BB_SQUARES[square]);
		//central_score -= whitePlacementLayer[PAWN - 1][x][y] << 2;

		// Lower white's score for more than one white pawn being on the same file
		total += 125 * (__builtin_popcountll(BB_FILES[x] & (occupied_white & pawns)) > 1);
		
		// Call the function to acquire an extra boost for passed and semi passed pawns
		{ PROF_BLOCK(PROF_PAWN_PPINC);
		ppIncrement = getPPIncrement(colour, (occupied_black & pawns), ppIncrement, x, y, occupied_black, occupied_white, white_passed_pawns, black_passed_pawns, true); }
		ppIncrement = std::min(ppIncrement, 400); // cap runaway boosts

		int rank = y;
		//total -= ((rank * 15) * (ppIncrement < 200)) + (((rank * 50) + (rank * rank * 15) + (ppIncrement >> 3)) * (ppIncrement >= 200));
		int obs_w = passer_table_weight(ppIncrement, 100, Config::PAWN_OBS_LO, Config::PAWN_OBS_HI);
		int ord_bonus = default_midgame_pawn_rank_bonus[rank] + (ppIncrement >> 3);
		int psd_bonus = passed_midgame_pawn_rank_bonus[rank] + (ppIncrement >> 3);
		pawn_rank_bonus = -((ord_bonus * (256 - obs_w) + psd_bonus * obs_w) >> 8);
		// Deferring DISCARDS the value (g_passer_mid_deferred is written and never read); evaluate_passers
		// independently pays every pawn in the passed bitboard. So the deferred set must be exactly the
		// flagged set: route an unflagged pawn here and its rank bonus vanishes, inline-add for a flagged
		// one and it is paid twice. `ENABLE_PASSER_DEFER_ON_FLAG` keys on the bitboard directly; the default
		// keeps the ppIncrement threshold, which coincides with the flagged set in the midgame only because
		// base 200 - PP_BLOCKADE_PEN 100 = exactly 100.
		if (Config::ENABLE_PASSER_V3 && (Config::ENABLE_PASSER_DEFER_ON_FLAG
		                                 ? ((white_passed_pawns & BB_SQUARES[square]) != 0)
		                                 : (ppIncrement >= 100))) {
			// Defer the passer bonus: priced once post-loop, gated by board realizability (full attack_bitmasks).
			g_passer_mid_deferred[square] = pawn_rank_bonus;
		} else {
			total += Config::ENABLE_PASSER_V3 ? pawn_rank_bonus : std::max(pawn_rank_bonus,-275);
		}
		
		/*
			This section acquires the squares to the left and right of a given pawn, accounting for wrap arounds
		*/
		
		uint64_t left = ((BB_SQUARES[square]) >> 1) & ~BB_FILE_H & occupied_white & pawns;
		uint64_t right = ((BB_SQUARES[square]) << 1) & ~BB_FILE_A & occupied_white & pawns;
		uint64_t sw  = (BB_SQUARES[square] >> 9) & ~BB_FILE_H & occupied_white & pawns;
		uint64_t se = (BB_SQUARES[square] >> 7) & ~BB_FILE_A & occupied_white & pawns;

		uint64_t latent_left_support_mask = latent_support_mask_left(square, colour);
		uint64_t latent_right_support_mask = latent_support_mask_right(square, colour);
		
		structural_bonus += pawn_wall_file_bonus[x]     * (left  != 0); // for pawn on file x-1
		structural_bonus += pawn_wall_file_bonus[x + 2] * (right != 0); // for pawn on file x+1
		
		structural_bonus += (pawn_chain_file_bonus[x] + 15) * (sw != 0);
		structural_bonus += (pawn_chain_file_bonus[x] + 15) * (se != 0);
		
		structural_bonus += 30 * (sw == 0) * ((latent_left_support_mask & occupied_white & pawns) != 0) * ((latent_left_support_mask & occupied_black) == 0);
		structural_bonus += 30 * (se == 0) * ((latent_right_support_mask & occupied_white & pawns) != 0) * ((latent_right_support_mask & occupied_black) == 0);  
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_PAWN_ATTACKS[colour][square];	
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);		
			
			uint64_t square_mask = BB_SQUARES[r];

			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & (square_mask) & ~kings){				
				update_pressure_and_support_tables(r, PAWN, 0, colour, bool(occupied_white & (square_mask)));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
							
			// Subtract the score based on the attack of the opposing position and defense of white's own position
			positional_bonus += attackingLayer[0][x][y];
			positional_bonus += attackingLayer[1][x][y];

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			whiteOffensiveScore += attackingLayer[0][x][y] >> 1;
			whiteDefensiveScore += attackingLayer[1][x][y] >> 2;

			update_global_central_scores(-(attackingLayer[0][x][y] << 1), square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total -= 100;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total -= 100;
			}

			//central_score -= attackingLayer[0][x][y] << 2;
			/*
				In this section, award pawn chains where pawns are supporting eachother defensively
			*/
			structural_bonus += pawn_chain_file_bonus[x] * ((square_mask & occupied_white & pawns)  != 0);
								
			bb &= bb - 1;		
		}
		//std::cout << total << std::endl;
		// Rank- and opposed-sensitivity for the structural bonuses. Ours carried no rank term at all; SF's
		// connected bonus is rank-indexed and scaled by (2 + phalanx - opposed). `opposed` means an enemy
		// pawn ahead on our OWN file -- computed here because getPPIncrement detects it and then discards
		// it through an early return. All defaults 100 => byte-identical.
		{
			int smul = Config::STRUCT_R_MG_PCT[rank];
			// Short-circuited: the mask work only runs when the knob is actually engaged. Computing
			//  unconditionally cost an array lookup + two ANDs PER PAWN PER EVAL even at the
			// default, and byte-identity cannot detect added work -- only added output change.
			if (Config::STRUCT_OPPOSED_MG_PCT != 100
			    && (passed_span_white[square] & BB_FILES[square & 7] & (occupied_black & pawns)))
				smul = smul * Config::STRUCT_OPPOSED_MG_PCT / 100;
			if (smul != 100) structural_bonus = structural_bonus * smul / 100;
		}
		record_pawn_clamp(square, true, false, structural_bonus, positional_bonus, Config::PAWN_CLAMP_MID);
		total -= std::min(Config::PAWN_CLAMP_MID, structural_bonus + positional_bonus);
		//std::cout << structural_bonus << " | " << positional_bonus<< std::endl;
	}else{
		
		// First add the piece value
        total += values[PAWN];
		blackPieceVal += values[PAWN];
		            
		// Add the placement layer for the given piece at that square
		positional_bonus += blackPlacementLayer[PAWN - 1][x][y];

		// Subtract the score based on the attack of the opposing position and defense of black's own position
		positional_bonus += attackingLayer[1][x][y];
		positional_bonus += attackingLayer[0][x][y];
		
		// Similar to above, increment the absolute offensive and defensive scores
		// Bit shift to reduce global scores
		blackOffensiveScore += attackingLayer[1][x][y] >> 1;
		blackDefensiveScore += attackingLayer[0][x][y] >> 2;

		update_global_central_scores(((blackPlacementLayer[PAWN - 1][x][y]) << 1), BB_SQUARES[square]);
		//central_score += blackPlacementLayer[PAWN - 1][x][y] << 2;
						
		// Lower black's score for more than one black pawn being on the same file						
		total -= 125 * (__builtin_popcountll(BB_FILES[x] & (occupied_black & pawns)) > 1);
		
		{ PROF_BLOCK(PROF_PAWN_PPINC);
		ppIncrement = getPPIncrement(colour, (occupied_white & pawns), ppIncrement, x, y, occupied_white, occupied_black, white_passed_pawns, black_passed_pawns, true); }
		ppIncrement = std::min(ppIncrement, 400); // cap runaway boosts
		
		int rank = 7 - y;
		//total += ((rank * 15) * (ppIncrement < 200)) + (((rank * 50) + (rank * rank * 15) + (ppIncrement >> 3)) * (ppIncrement >= 200));		
		
		int obs_w = passer_table_weight(ppIncrement, 100, Config::PAWN_OBS_LO, Config::PAWN_OBS_HI);
		int ord_bonus = default_midgame_pawn_rank_bonus[rank] + (ppIncrement >> 3);
		int psd_bonus = passed_midgame_pawn_rank_bonus[rank] + (ppIncrement >> 3);
		pawn_rank_bonus = (ord_bonus * (256 - obs_w) + psd_bonus * obs_w) >> 8;
		// See the White twin.
		if (Config::ENABLE_PASSER_V3 && (Config::ENABLE_PASSER_DEFER_ON_FLAG
		                                 ? ((black_passed_pawns & BB_SQUARES[square]) != 0)
		                                 : (ppIncrement >= 100))) {
			// Defer the passer bonus: priced once post-loop, gated by board realizability (full attack_bitmasks).
			g_passer_mid_deferred[square] = pawn_rank_bonus;
		} else {
			total += Config::ENABLE_PASSER_V3 ? pawn_rank_bonus : std::min(pawn_rank_bonus,275);
		}
		/*
			This section acquires the squares to the left and right of a given pawn, accounting for wrap arounds
		*/
				
		uint64_t left = ((BB_SQUARES[square]) >> 1) & ~BB_FILE_H & occupied_black & pawns;
		uint64_t right = ((BB_SQUARES[square]) << 1) & ~BB_FILE_A & occupied_black & pawns;
		uint64_t ne  = (BB_SQUARES[square] << 9) & ~BB_FILE_A & occupied_black & pawns;
		uint64_t nw = (BB_SQUARES[square] << 7) & ~BB_FILE_H & occupied_black & pawns;
		
		uint64_t latent_left_support_mask = latent_support_mask_left(square, colour);
		uint64_t latent_right_support_mask = latent_support_mask_right(square, colour);

		structural_bonus += pawn_wall_file_bonus[x]     * (left  != 0); // for pawn on file x-1
		structural_bonus += pawn_wall_file_bonus[x + 2] * (right != 0); // for pawn on file x+1
		
		structural_bonus += (pawn_chain_file_bonus[x] + 15) * (nw != 0);
		structural_bonus += (pawn_chain_file_bonus[x] + 15) * (ne != 0);

		structural_bonus += 30 * (nw == 0) * ((latent_left_support_mask & occupied_black & pawns) != 0) * ((latent_left_support_mask & occupied_white) == 0);
		structural_bonus += 30 * (ne == 0) * ((latent_right_support_mask & occupied_black & pawns) != 0) * ((latent_right_support_mask & occupied_white) == 0);  
		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
        uint64_t pieceAttackMask = BB_PAWN_ATTACKS[colour][square];	
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb); 

			uint64_t square_mask = BB_SQUARES[r];
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & (square_mask) & ~kings){
				//if (r == 27){std::cout << (int)piece_type << "  "<< (int)(square) <<std::endl;}
				update_pressure_and_support_tables(r, PAWN, 0, colour, bool(occupied_white & (BB_SQUARES[r])));
			} */
			
			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
							
			// Subtract the score based on the attack of the opposing position and defense of black's own position
			positional_bonus += attackingLayer[1][x][y];
			positional_bonus += attackingLayer[0][x][y];

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			blackOffensiveScore += attackingLayer[1][x][y] >> 1;
			blackDefensiveScore += attackingLayer[0][x][y] >> 2;

			update_global_central_scores((attackingLayer[1][x][y] << 1), square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total += 100;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total += 100;
			}
			//central_score += attackingLayer[1][x][y] << 2;
			/*
				In this section, award pawn chains where pawns are supporting eachother defensively
			*/
			
			// Increase the boost as the attacked pawn is closer to the center files			 
			structural_bonus += pawn_chain_file_bonus[x] * ((square_mask & occupied_black & pawns) != 0);

			bb &= bb - 1; 
		}
		//std::cout << total << std::endl;
		// See the White twin. Black's forward span is passed_span_black; `rank` here is already 7 - y.
		{
			int smul = Config::STRUCT_R_MG_PCT[rank];
			// Short-circuited: the mask work only runs when the knob is actually engaged. Computing
			//  unconditionally cost an array lookup + two ANDs PER PAWN PER EVAL even at the
			// default, and byte-identity cannot detect added work -- only added output change.
			if (Config::STRUCT_OPPOSED_MG_PCT != 100
			    && (passed_span_black[square] & BB_FILES[square & 7] & (occupied_white & pawns)))
				smul = smul * Config::STRUCT_OPPOSED_MG_PCT / 100;
			if (smul != 100) structural_bonus = structural_bonus * smul / 100;
		}
		record_pawn_clamp(square, false, false, structural_bonus, positional_bonus, Config::PAWN_CLAMP_MID);
		total += std::min(Config::PAWN_CLAMP_MID, structural_bonus + positional_bonus);
		//std::cout << structural_bonus << " | " << positional_bonus<< std::endl;
	}	
	return total;
}

/* inline int pawns_simd_initializer(uint64_t bb, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	uint8_t  x[16] = {};
    int32_t  rank[16] = {};
    int32_t  ppIncrement_simd[16]  = {0};
    int32_t  attack_score[16] = {0};
    //int32_t  left_mask[16];
    //int32_t  right_mask[16];
	int32_t pawn_val[16] = {0};
	int32_t placement_val[16] = {0};
	int32_t double_pawn_val[16] = {0};

	int32_t pawn_wall_file_bonus_val[16] = {0};	

    int32_t  is_white[16] = {0};
    //int32_t  pawn_wall_file_bonus[11];  // LUT
    int32_t  result[16] = {0};

	int ppIncrement = 200;
	int count = 0;

	int total = 0;

	// pawnsMask
	while (bb) {
		
		uint8_t r = __builtin_ctzll(bb);  
		
		uint8_t square_file = r & 7; 
		uint8_t square_rank = r >> 3;

		bool colour = bool(occupied_white & (BB_SQUARES[r]));

		x[count] = square_file;

		if (colour){
			
			ppIncrement = getPPIncrement(colour, (occupied_white & pawns), ppIncrement, square_file, square_rank, occupied_white, occupied_black, white_passed_pawns, black_passed_pawns, true);
			ppIncrement = std::min(ppIncrement, 400);
			
			ppIncrement_simd[count] = ppIncrement;
			rank[count] = r >> 3;


			// First subtract the piece value
			pawn_val[count] = -values[PAWN];
			
			// Subtract the placement layer for the given piece at that square
			placement_val[count] = -(whitePlacementLayer[PAWN - 1][square_file][square_rank]);
						
			// Lower white's score for more than one white pawn being on the same file
			double_pawn_val[count] = 200 * (__builtin_popcountll(BB_FILES[square_file] & (occupied_white & pawns)) > 1);
									
			uint64_t left = ((BB_SQUARES[r]) >> 1) & ~BB_FILE_H & occupied_white & pawns;
			uint64_t right = ((BB_SQUARES[r]) << 1) & ~BB_FILE_A & occupied_white & pawns;	

			pawn_wall_file_bonus_val[count] -= pawn_wall_file_bonus[square_file]     * (left  != 0); // for pawn on file x-1
			pawn_wall_file_bonus_val[count] -= pawn_wall_file_bonus[square_file + 2] * (right != 0); // for pawn on file x-1

			is_white[count] = true;

		} else {
			ppIncrement = getPPIncrement(colour, (occupied_black & pawns), ppIncrement, square_file, square_rank, occupied_black, occupied_white, white_passed_pawns, black_passed_pawns, true);
			ppIncrement = std::min(ppIncrement, 400);
			
			ppIncrement_simd[count] = ppIncrement;
			rank[count] = 7 - (r >> 3);


			// First subtract the piece value
			pawn_val[count] = values[PAWN];
			
			// Subtract the placement layer for the given piece at that square
			placement_val[count] = blackPlacementLayer[PAWN - 1][square_file][square_rank];
						
			// Lower black's score for more than one black pawn being on the same file		
			double_pawn_val[count] = -200 * (__builtin_popcountll(BB_FILES[square_file] & (occupied_black & pawns)) > 1);						
			
			uint64_t left = ((BB_SQUARES[r]) >> 1) & ~BB_FILE_H & occupied_black & pawns;
			uint64_t right = ((BB_SQUARES[r]) << 1) & ~BB_FILE_A & occupied_black & pawns;	

			pawn_wall_file_bonus_val[count] += pawn_wall_file_bonus[square_file]     * (left  != 0); // for pawn on file x-1
			pawn_wall_file_bonus_val[count] += pawn_wall_file_bonus[square_file + 2] * (right != 0); // for pawn on file x-1

			is_white[count] = false;
		}
		int dummy_int;		
		int result = evaluate_pawns_midgame(r, white_passed_pawns, black_passed_pawns,dummy_int);
		attack_score[count] = result;
		square_values[r] = 1000;
		total += result;

		// Clear the least significant set bit
		bb &= bb - 1; 
		count++; 
	}

	int result_sum = 0;
	int simd_iters = (count + 7) / 8;

	for (int i = 0; i < simd_iters; i++) {
		int offset = i * 8;

		__m256i x_vec          = _mm256_loadu_si256((__m256i*)(x + offset));
		__m256i rank_vec       = _mm256_loadu_si256((__m256i*)(rank + offset));
		__m256i ppi_vec        = _mm256_loadu_si256((__m256i*)(ppIncrement_simd + offset));

		__m256i pawn_val_vec        = _mm256_loadu_si256((__m256i*)(pawn_val + offset));
		__m256i placement_val_vec        = _mm256_loadu_si256((__m256i*)(placement_val + offset));
		__m256i double_pawn_val_vec        = _mm256_loadu_si256((__m256i*)(double_pawn_val + offset));
		__m256i pawn_wall_file_bonus_val_vec        = _mm256_loadu_si256((__m256i*)(pawn_wall_file_bonus_val + offset));

		__m256i attack_score_vec       = _mm256_loadu_si256((__m256i*)(attack_score + offset));
		__m256i white_vec      = _mm256_loadu_si256((__m256i*)(is_white + offset));



		__m256i wscale = _mm256_sub_epi32(_mm256_set1_epi32(1), _mm256_slli_epi32(white_vec, 1));

		__m256i rank_sq = _mm256_mullo_epi32(rank_vec, rank_vec);
		__m256i term1 = _mm256_mullo_epi32(rank_vec, _mm256_set1_epi32(50));
		__m256i term2 = _mm256_mullo_epi32(rank_sq, _mm256_set1_epi32(15));
		__m256i term3 = _mm256_srli_epi32(ppi_vec, 3);
		__m256i bonus = _mm256_add_epi32(_mm256_add_epi32(term1, term2), term3);
		__m256i fallback = _mm256_mullo_epi32(rank_vec, _mm256_set1_epi32(15));

		__m256i ppi_threshold = _mm256_cmpgt_epi32(ppi_vec, _mm256_set1_epi32(199));
		__m256i passed_term = _mm256_blendv_epi8(fallback, bonus, ppi_threshold);
		__m256i passed_term_scaled = _mm256_mullo_epi32(passed_term, wscale);


		__m256i intermediate_score_1 = _mm256_add_epi32(attack_score_vec, passed_term_scaled);
		__m256i intermediate_score_2 = _mm256_add_epi32(placement_val_vec, intermediate_score_1);
		__m256i intermediate_score_3 = _mm256_add_epi32(double_pawn_val_vec, intermediate_score_2);
		__m256i intermediate_score_4 = _mm256_add_epi32(pawn_wall_file_bonus_val_vec, intermediate_score_3);

		__m256i final_score = _mm256_add_epi32(pawn_val_vec, intermediate_score_4);

		__m128i low128 = _mm256_castsi256_si128(final_score);
		__m128i high128 = _mm256_extracti128_si256(final_score, 1);
		__m128i sum128 = _mm_add_epi32(low128, high128);
		__m128i shuffle1 = _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1));
		__m128i sum2 = _mm_add_epi32(sum128, shuffle1);
		__m128i shuffle2 = _mm_shuffle_epi32(sum2, _MM_SHUFFLE(1, 0, 3, 2));
		__m128i final_sum = _mm_add_epi32(sum2, shuffle2);

		result_sum += _mm_cvtsi128_si32(final_sum);
	}
	total += result_sum;	
	return total;
} */

inline int evaluate_knights_midgame(uint8_t square, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	// Initialize the evaluation
    int total = 0;
    
	bool colour = bool(occupied_white & (BB_SQUARES[square])); 
    
	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;
    uint8_t x = square & 7;

	// If the piece is white (add negative values for evaluation)
    if (colour) {
		
		// First subtract the piece value
        total -= values[KNIGHT];
        whitePieceVal += values[KNIGHT];
		     
		// Subtract the placement layer for the given piece at that square
		total -= whitePlacementLayer[KNIGHT - 1][x][y];

		// Subtract the score based on the attack of the opposing position and defense of white's own position				
		total -= attackingLayer[0][x][y] >> 1;   
		total -= attackingLayer[1][x][y] >> 1;  
		
		// Similar to above, increment the absolute offensive and defensive scores
		// Bit shift to reduce global scores
		whiteOffensiveScore += attackingLayer[0][x][y];
		whiteDefensiveScore += attackingLayer[1][x][y];

		//std::cout << total << std::endl;
		update_global_central_scores(-(whitePlacementLayer[KNIGHT - 1][x][y]), BB_SQUARES[square]);
		
		// Subtract extra value for the existence of a bishop or knight in the midgame		
		//total -= 150;	

		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_KNIGHT_ATTACKS[square];
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);		

			uint64_t square_mask = BB_SQUARES[r];
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){				
				update_pressure_and_support_tables(r, KNIGHT, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of white's own position				
			total -= attackingLayer[0][x][y] >> 1;
			total -= attackingLayer[1][x][y] >> 1;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			whiteOffensiveScore += attackingLayer[0][x][y];
			whiteDefensiveScore += attackingLayer[1][x][y];

			update_global_central_scores(-(attackingLayer[0][x][y] * 3) / 2, square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total -= 100;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total -= 100;
			}

			// If each square doesn't contain a white piece, boost the score for mobility
			if (!(Config::ENABLE_CHEAP_KNIGHT_MOBILITY || g_eval_light) && !((occupied_white & square_mask))){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_black) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_black) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_black);

				if (!attacked_by_lower_value_piece) {
		
					total -= 20;

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) & ~BB_SQUARES[r]; // Remove piece from both square and r
						simulatedOccupied |= BB_SQUARES[r]; // Place piece at r

						uint64_t secondAttackMask = BB_KNIGHT_ATTACKS[r];
						//uint64_t secondAttackMask = attacks_mask(colour,simulatedOccupied,r,QUEEN);
						uint64_t bb_second = secondAttackMask;
						while (bb_second) {
				
							// Get the position of the least significant set bit of the mask							
							uint8_t secondary = __builtin_ctzll(bb_second);							
							uint64_t second_sq = BB_SQUARES[secondary];

							// If each square doesn't contain a white piece, boost the score for mobility
							if (!(simulatedOccupied & second_sq)){
								total -= 5;
								//std::cout << (int)secondary << " | " << BB_SQUARES[secondary] <<std::endl;								
							}
							bb_second &= bb_second - 1;		
						}
					}
				}
			}
			//std::cout << (int)r << " | " << total << std::endl;								
			bb &= bb - 1;		
		}
		// Cheap mobility: scale the popcount of reachable non-own squares (skips the per-square attacker test + 2nd-order scan)
		if ((Config::ENABLE_CHEAP_KNIGHT_MOBILITY || g_eval_light)){
			total -= Config::CHEAP_KNIGHT_MOB * __builtin_popcountll(pieceAttackMask & ~occupied_white);
		}
		total = std::max(total, -Config::MG_CLAMP_KNIGHT);
	}else{
		// First add the piece value
        total += values[KNIGHT];
		blackPieceVal += values[KNIGHT];
		            
		// Add the placement layer for the given piece at that square
		total += blackPlacementLayer[KNIGHT - 1][x][y];

		// Subtract the score based on the attack of the opposing position and defense of black's own position
		total += attackingLayer[1][x][y] >> 1;
		total += attackingLayer[0][x][y] >> 1;
		
		// Similar to above, increment the absolute offensive and defensive scores
		// Bit shift to reduce global scores
		blackOffensiveScore += attackingLayer[1][x][y];
		blackDefensiveScore += attackingLayer[0][x][y];

		update_global_central_scores(blackPlacementLayer[KNIGHT - 1][x][y], BB_SQUARES[square]);
		
		// Add extra value for the existence of a bishop or knight in the midgame
		//total += 150;

		//std::cout << total << std::endl;	

		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
        uint64_t pieceAttackMask = BB_KNIGHT_ATTACKS[square];
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);
			
			uint64_t square_mask = BB_SQUARES[r];
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				//if (r == 27){std::cout << (int)piece_type << "  "<< (int)(square) <<std::endl;}
				update_pressure_and_support_tables(r, KNIGHT, 0, colour, bool(occupied_white & square_mask));
			} */
			
			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
						
			// Subtract the score based on the attack of the opposing position and defense of black's own position
			total += attackingLayer[1][x][y] >> 1;
			total += attackingLayer[0][x][y] >> 1;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			blackOffensiveScore += attackingLayer[1][x][y];
			blackDefensiveScore += attackingLayer[0][x][y];

			update_global_central_scores((attackingLayer[1][x][y] * 3) / 2, square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total += 100;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total += 100;
			}
								
			// If each square doesn't contain a black piece, boost the score for mobility  			
			if (!(Config::ENABLE_CHEAP_KNIGHT_MOBILITY || g_eval_light) && !((occupied_black & square_mask))){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_white) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_white) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_white);
				//std::cout << (int)r << " | " << attacked_by_lower_value_piece << " | " << total << std::endl;
				if (!attacked_by_lower_value_piece) {

					total += 20;

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) & ~BB_SQUARES[r]; // Remove piece from both square and r
						simulatedOccupied |= BB_SQUARES[r]; // Place piece at r

						uint64_t secondAttackMask = BB_KNIGHT_ATTACKS[r];
						//uint64_t secondAttackMask = attacks_mask(colour,simulatedOccupied,r,QUEEN);
						uint64_t bb_second = secondAttackMask;
						while (bb_second) {
				
							// Get the position of the least significant set bit of the mask
							uint8_t secondary = __builtin_ctzll(bb_second);							
							uint64_t second_sq = BB_SQUARES[secondary];
							
							// If each square doesn't contain a white piece, boost the score for mobility							
							if (!(simulatedOccupied & second_sq)){
								total += 5;								
							}
							bb_second &= bb_second - 1;		
						}
					}
				}
			}								
			//std::cout << (int)r << " | " << total << std::endl;	
			bb &= bb - 1; 
		}            
		// Cheap mobility: scale the popcount of reachable non-own squares (skips the per-square attacker test + 2nd-order scan)
		if ((Config::ENABLE_CHEAP_KNIGHT_MOBILITY || g_eval_light)){
			total += Config::CHEAP_KNIGHT_MOB * __builtin_popcountll(pieceAttackMask & ~occupied_black);
		}
		total = std::min(total, Config::MG_CLAMP_KNIGHT);
	}
	return total;
}

inline int get_latent_bishop_activity_score(uint64_t originalAttackMask, uint8_t square, bool colour, uint64_t opposingPieces, uint64_t ourPieces){
	int total = 0;

	// Loop through the attacks mask
	uint8_t r = 0;
	uint64_t bb = ~originalAttackMask & BB_DIAG_ATTACKS[square][BB_DIAG_MASKS[square] & (occupied & ~(originalAttackMask & ourPieces))];
	while (bb) {
		
		// Get the position of the least significant set bit of the mask
		r = __builtin_ctzll(bb);		

		uint64_t square_mask = BB_SQUARES[r];		

		// Get the x and y coordinates for the given square
		uint8_t y = r >> 3;
		uint8_t x = r & 7;
					
		if(colour){
			// Subtract the score based on the attack of the opposing position and defense of white's own position				
			total -= attackingLayer[0][x][y] / 3;
			total -= attackingLayer[1][x][y] / 3;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			whiteOffensiveScore += attackingLayer[0][x][y] >> 1;
			whiteDefensiveScore += attackingLayer[1][x][y] >> 1;
			update_global_central_scores(-attackingLayer[0][x][y], square_mask);
		}else{
			// Subtract the score based on the attack of the opposing position and defense of black's own position
			total += attackingLayer[1][x][y] / 3;
			total += attackingLayer[0][x][y] / 3;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			blackOffensiveScore += attackingLayer[1][x][y] >> 1;
			blackDefensiveScore += attackingLayer[0][x][y] >> 1;
			update_global_central_scores(attackingLayer[1][x][y], square_mask);
		}
		
		int mobility_increment = 0;
		
		// If each square doesn't contain a white piece, boost the score for mobility
		if (!(ourPieces & square_mask) && (BB_PAWN_ATTACKS[colour][r] & pawns & opposingPieces)){
			mobility_increment += Config::BISHOP_MOB_PAWN_ATTACK;

			if (bool(~opposingPieces & square_mask)){

				uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) | square_mask;
				uint64_t secondAttackMask = BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & simulatedOccupied];
		
				while (secondAttackMask) {
		
					// Get the position of the least significant set bit of the mask
					uint8_t secondary = __builtin_ctzll(secondAttackMask);		
					
					// If each square doesn't contain a white piece, boost the score for mobility
					if (bool(~simulatedOccupied & (BB_SQUARES[secondary]))){
						mobility_increment += Config::BISHOP_MOB_SECONDARY;
					}
					secondAttackMask &= secondAttackMask - 1;		
				}
			}
		}	
		total += (colour ? mobility_increment * -1 : mobility_increment);
		bb &= bb - 1;		
	}
	//std::cout << total << std::endl;
	return total;
}


inline bool is_white_square(int square) {
    int file = square % 8;
    int rank = square / 8;
    return (file + rank) % 2 == 1;
}

// Pick the next square so the scan order is colour-mirror-symmetric. White scans low square first;
// Black scans the vertically-mirrored order (byteswap flips ranks but preserves file order within a
// rank, ^56 maps the chosen bit back to its real square). This keeps the bishop reach/depth scan an
// exact mirror between colours, so eval(P) == -eval(mirror(P)) holds for the colour-complex term.
inline uint8_t mirror_aware_lsb(uint64_t bb, bool colour) {
    return colour ? static_cast<uint8_t>(__builtin_ctzll(bb))
                  : static_cast<uint8_t>(__builtin_ctzll(__builtin_bswap64(bb)) ^ 56);
}

inline uint64_t bishop_floodfill_fast(uint8_t start_sq, uint64_t occupied, uint64_t our_pawns, uint64_t our_pieces, std::array<uint8_t, 64>& depth_map, bool colour) {
    uint64_t visited = 0ULL;
    uint64_t queue = BB_SQUARES[start_sq];
    uint64_t result = 0ULL;

	std::fill(depth_map.begin(), depth_map.end(), 255); // 255 = unreachable

	depth_map[start_sq] = 0;

    while (queue) {
        uint8_t sq = mirror_aware_lsb(queue, colour);
        queue &= ~BB_SQUARES[sq]; // pop

        //if (visited & (1ULL << sq)) continue;
        visited |= BB_SQUARES[sq];
        result |= BB_SQUARES[sq];

        for (int delta : {9, 7, -7, -9}) {
            int dir_sq = sq;
            int blockers = 0;
			
			//std::cout << "AAAA: " << dir_sq << " | " << delta << " | " << queue << std::endl;
            while (true) {
				bool blocker_check_flag = false;
				
                int next = dir_sq + delta;

				if (next < 0 || next >= 64) break;
                if (abs((next % 8) - (dir_sq % 8)) != 1) break;

				if(depth_map[next] > depth_map[sq] + blockers + 1){
					blocker_check_flag = true;
					depth_map[next] = depth_map[sq] + blockers + 1;
				}
					
                //std::cout << "BBBB: " << dir_sq << " | " << next << " | " << queue << std::endl;
				

                uint64_t m = BB_SQUARES[next];                                                

                if (occupied & m) {
					if (our_pawns & m) {
						visited |= m;
						break; // ❌ Stop immediately — pawn blocks
					}else if (our_pieces & m) {
						// Non-pawn friendly blocker
						//std::cout << "DDDD: " << dir_sq << " | " << next << " | "  << blockers << " | " << queue << std::endl;
						if (blockers == 0) {
							++blockers;
							if (blocker_check_flag)
								depth_map[next]++;
							if (visited & m) break;
							queue |= m; // ✅ Allow going THROUGH the first non-pawn blocker
							result |= m;
							
							//std::cout << "EEE: " << dir_sq << " | " << next << " | "  << blockers << " | " << result << " | " << queue << std::endl;						
							// Also mark this square as reachable
						} else {
							visited |= m;
							break; // ❌ Second friendly blocker — stop
						}
					}else {
						// Opponent piece: we can take it, but can't go beyond
						//result |= m; // ✅ Mark square as reachable (capture)
						visited |= m;
						break;
					}
				}else {
					if (visited & m) break;
					queue |= m; // ✅ Empty square — 
					result |= m;
				}
				visited |= m;
                dir_sq = next;
            }
        }
    }

    return result;
}

inline int eval_bishop_influence_score(int increment) {
    

    if (increment <= BAD_THRESHOLD) {
        // Penalty: scale from 0 to -100
        return (increment - BAD_THRESHOLD) * 2;  // e.g. -50 at 75
    } else if (increment <= NEUTRAL_THRESHOLD) {
        return 0;  // Flat zone
    } else if (increment <= MAX_THRESHOLD) {
        // Scale bonus: 0 to +150
        return ((increment - NEUTRAL_THRESHOLD) * MAX_BONUS) / (MAX_THRESHOLD - NEUTRAL_THRESHOLD);
    } else {
        return MAX_BONUS;  // Cap
    }
}


// Defined below beside endgame_convertibility_scale; declared here because the bishop colour-complex
// term (the single payer for the bishop's closedness signal) consumes it thousands of lines earlier.
inline int pawn_closedness();

inline int get_bishop_colour_complex_score(bool colour, uint8_t square, uint64_t attack_mask){
	
	int increment = 0;
	int same_half_count = 0;
	int other_half_count = 0;
	int king_zone_count = 0;

	bool is_light = is_white_square(square);

	if (Config::ENABLE_CHEAP_BISHOP_COMPLEX) {
		// Cheap popcount surrogate for the flood-fill below (see ENABLE_CHEAP_BISHOP_COMPLEX). Bad bishop =
		// own pawns on the bishop's colour; activity = the bishop's current diagonal scope, weighted extra
		// for squares in the enemy half and the enemy king zone. The flood-fill path has no global
		// side-effects, so returning a value here is a clean drop-in. Clamped to the term's usual envelope.
		uint64_t colour_mask = is_light ? LIGHT_SQUARES : DARK_SQUARES;
		uint64_t our_pieces = colour ? occupied_white : occupied_black;
		uint64_t far_half = colour ? (BB_RANK_5 | BB_RANK_6 | BB_RANK_7 | BB_RANK_8)
		                           : (BB_RANK_1 | BB_RANK_2 | BB_RANK_3 | BB_RANK_4);
		uint64_t enemy_king_zone = colour
		    ? king_zone_at(false, __builtin_ctzll(occupied_black & kings) & 7)
		    : king_zone_at(true, __builtin_ctzll(occupied_white & kings) & 7);

		int block = __builtin_popcountll(pawns & our_pieces & colour_mask);
		int mob   = __builtin_popcountll(attack_mask);
		int fwd   = __builtin_popcountll(attack_mask & far_half);
		int kingp = __builtin_popcountll(attack_mask & enemy_king_zone);

		int raw = Config::CHEAP_BISHOP_MOB * mob
		        + Config::CHEAP_BISHOP_FWD * fwd
		        + Config::CHEAP_BISHOP_KING * kingp
		        - Config::CHEAP_BISHOP_BLOCK * block;
		// Closedness modulates the bishop through the term that ALREADY owns the signal, rather than via
		// a second additive table like the knight and rook get. `block` and `mob` above are both already
		// closedness-sensitive, so an independent bishop table would pay twice for one effect.
		if (Config::ENABLE_CLOSEDNESS){
			int pct = Config::CLOSED_B_PCT[pawn_closedness()];
			if (pct != 100) raw = raw * pct / 100;
		}
		return std::max(-2 * BAD_THRESHOLD, std::min(MAX_BONUS, raw));
	}

	uint64_t white_king_zone = king_zone_at(true, __builtin_ctzll(occupied_white&kings) & 7) & ~BB_RANK_4 & ~BB_RANK_5;
	uint64_t black_king_zone = king_zone_at(false, __builtin_ctzll(occupied_black&kings) & 7) & ~BB_RANK_4 & ~BB_RANK_5;

	uint64_t base_zone = colour
    ? (is_light ? WHITE_LIGHT_BISHOP_ZONE : WHITE_DARK_BISHOP_ZONE)
    : (is_light ? BLACK_LIGHT_BISHOP_ZONE : BLACK_DARK_BISHOP_ZONE);

	uint64_t opposingPieces = colour ? occupied_black : occupied_white;
	uint64_t ourPieces = colour ? occupied_white : occupied_black;

	uint64_t included = 0;

	base_zone |= attack_mask | BB_SQUARES[square];

	std::array<uint8_t, 64> depth_map;
	uint64_t reachable = bishop_floodfill_fast(square, occupied, pawns & ourPieces, ourPieces, depth_map, colour);
	uint64_t bb = base_zone & reachable;

	//std::cout << bb << std::endl;
	//std::cout << reachable << std::endl;
	while (bb) {
		// Scan in colour-mirror order so the first-claim attribution below is colour-symmetric
		uint8_t r = mirror_aware_lsb(bb, colour);
		
		//uint64_t square_mask = BB_SQUARES[r];	

		uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;
		bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & opposingPieces) ||
													(BB_KNIGHT_ATTACKS[r] & knights & opposingPieces) ||
													(BB_DIAG_ATTACKS[r][diag_pieces] & bishops & opposingPieces);
		//std::cout << (int)r << " | " << depth_map[r] << std::endl;
		/* std::cout << (occupied & square_mask) << std::endl;
		std::cout << attacked_by_lower_value_piece << std::endl;
		std::cout << std::endl; */
		if (!(/* (occupied & square_mask) || */ attacked_by_lower_value_piece)){

			
			uint64_t raw_attacks = BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & (occupied & ~BB_SQUARES[square])];

			uint64_t forward_mask;
			// 🐛 The legacy masks say "ranks" but mask by SQUARE INDEX, so for a staging square on e4
			// (28) White's `~0ULL << 29` also picks up f4/g4/h4 -- SAME RANK, to the right -- while
			// excluding a4-d4. "Forward" therefore means "higher index", conflating rank with file
			// position inside the rank. Wrong on its own terms (same-rank squares are not forward), and
			// NOT file-mirror invariant: a square counted forward for being to the right stops being
			// forward once the board is flipped a<->h. That is the residual 24 mp file-mirror class,
			// localised to pt_bishops on 2bkr3/1r6/7R/8/4n3/3BN3/8/1R2K3 w.
			if (Config::ENABLE_BISHOP_FWD_RANK_FIX) {
				const int rk = r >> 3;
				forward_mask = colour ? ((rk < 7) ? (~0ULL << ((rk + 1) << 3)) : 0ULL)
				                      : ((rk > 0) ? ((1ULL << (rk << 3)) - 1)   : 0ULL);
			} else if (colour) {
				// White — forward = upward ranks (higher square indices)
				forward_mask = (r < 63) ? (~0ULL << (r + 1)) : 0ULL;
			} else {
				// Black — forward = downward ranks (lower square indices)
				forward_mask = (r > 0) ? ((1ULL << r) - 1) : 0ULL;
			}


			uint64_t forward_attacks = raw_attacks & forward_mask & ~(ourPieces & ~BB_SQUARES[square]);
			
			//std::cout << "FORWARD: " << forward_attacks << std::endl;
			while (forward_attacks) {
				// Get the position of the least significant set bit of the mask
				
				uint8_t staging_square = __builtin_ctzll(forward_attacks);
				//std::cout << (int)r << " | " << (int)staging_square << " | " << depth_map[r] << std::endl;
				uint64_t staging_square_mask = BB_SQUARES[staging_square];
				if(!(staging_square_mask & included)){
					included |= staging_square_mask;	
					//increment += 5;
					int move_depth = depth_map[r];
					increment += std::max(0, 11 - 2 * move_depth);
					same_half_count++;
					if(colour){
						//std::cout << (int)r << " | "  << (int)staging_square << " | " << (occupied & ~square_mask) << " | " << raw_attacks << std::endl;
						if(staging_square_mask & (BB_RANK_8 | BB_RANK_7 | BB_RANK_6 | BB_RANK_5)){
							//increment += 5;
							increment += std::max(0, 11 - 2 * move_depth);
							same_half_count--;
							other_half_count++;
						}

						if(staging_square_mask & black_king_zone){
							//increment += 5;							
							increment += std::max(0, 11 - 2 * move_depth);
							king_zone_count++;
						}
							
					}else{
						if(staging_square_mask & (BB_RANK_1 | BB_RANK_2 | BB_RANK_3 | BB_RANK_4)){
							//increment += 5;
							increment += std::max(0, 11 - 2 * move_depth);
							same_half_count--;
							other_half_count++;
						}

						if(staging_square_mask & white_king_zone){
							//increment += 5;
							increment += std::max(0, 11 - 2 * move_depth);
							king_zone_count++;
						}
					}
				}					
				forward_attacks &= forward_attacks - 1;
			}
		}
		bb &= ~BB_SQUARES[r];
	}
	/* std::cout << same_half_count << std::endl;
	std::cout << other_half_count << std::endl;
	std::cout << king_zone_count << std::endl; 
	std::cout << std::endl;
	std::cout << "Increment: " << increment << std::endl;*/
	
	int final_value = eval_bishop_influence_score(increment);
	//std::cout << "final value: " << final_value << std::endl;
	
	return final_value;
}


inline int evaluate_bishops_midgame(uint8_t square, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	// Initialize the evaluation
    int total = 0;
    
	bool colour = bool(occupied_white & (BB_SQUARES[square])); 
	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;
    uint8_t x = square & 7;

	if(colour){
		// First subtract the piece value
        total -= values[BISHOP];
        whitePieceVal += values[BISHOP];
		            
		// Subtract the placement layer for the given piece at that square
		total -= whitePlacementLayer[BISHOP - 1][x][y];

		// Subtract the score based on the attack of the opposing position and defense of white's own position				
		total -= attackingLayer[0][x][y] >> 1;   
		total -= attackingLayer[1][x][y] >> 1;  
		
		// Similar to above, increment the absolute offensive and defensive scores
		// Bit shift to reduce global scores
		whiteOffensiveScore += attackingLayer[0][x][y];
		whiteDefensiveScore += attackingLayer[1][x][y];

		update_global_central_scores(-(whitePlacementLayer[BISHOP - 1][x][y]), BB_SQUARES[square]);
		
		// Subtract extra value for the existence of a bishop or knight in the midgame            
		//total -= 200;

		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_DIAG_ATTACKS[square][BB_DIAG_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);		

			uint64_t square_mask = BB_SQUARES[r];
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){				
				update_pressure_and_support_tables(r, BISHOP, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			 			
			// Subtract the score based on the attack of the opposing position and defense of white's own position				
			total -= attackingLayer[0][x][y] >> 1;
			total -= attackingLayer[1][x][y] >> 1;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			whiteOffensiveScore += attackingLayer[0][x][y];
			whiteDefensiveScore += attackingLayer[1][x][y];

			update_global_central_scores(-(attackingLayer[0][x][y] * 3) / 2, square_mask);

			// Remove the piece from the occupied mask copy
			occupiedCopy &= ~(square_mask);
			
			if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total -= 100;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total -= 100;
			}

			// If each square doesn't contain a white piece, boost the score for mobility
			if (!((occupied_white & square_mask)) && (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_black)){
				total -= 20;

				if (bool(~occupied_black & square_mask)){

					uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) | square_mask;
					uint64_t secondAttackMask = BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & simulatedOccupied];
			
					while (secondAttackMask) {
			
						// Get the position of the least significant set bit of the mask
						uint8_t secondary = __builtin_ctzll(secondAttackMask);		
						
						// If each square doesn't contain a white piece, boost the score for mobility
						if (bool(~simulatedOccupied & (BB_SQUARES[secondary]))){
							total -= 5;
						}
						secondAttackMask &= secondAttackMask - 1;		
					}
				}
			}	
			bb &= bb - 1;		
		}
		//if (piece_type == 6){std::cout << "Total: " << total << " Type: " << int(piece_type) << " Colour: " << bool(colour) << " x: " << (int)(square & 7) << " y: " << (int)(square >> 3) << " rook increment: " << rookIncrement << std::endl;}
		/*
			In this section, the scores for x-ray attacks are acquired
		*/
			
		/* handle_batteries_for_pressure_and_support_tables(square, BISHOP, pieceAttackMask, colour); */

		// Create an attack mask that consists of the attack on non-white pieces that would occur behind the blocking piece
		uint64_t unBlockedMask = attacks_mask(colour,occupiedCopy,square,BISHOP);
		uint64_t xRayMask = (~pieceAttackMask & unBlockedMask) & ~occupied_white;

		// Loop through the attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			total -= attackingLayer[0][x][y] >> 2;

			// If a black piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r]; 
			if (xRayPieceType != 0){
				total -= values[xRayPieceType] >> 6;					
			}				
			bb &= bb - 1;
		}            
		{
			PROF_BLOCK(PROF_BISHOP_ACTIVITY);
			total += get_latent_bishop_activity_score(pieceAttackMask, square, colour, occupied_black, occupied_white);
		}
		total = std::max(total, -Config::MG_CLAMP_BISHOP_A);
		{
			PROF_BLOCK(PROF_BISHOP_COLOUR);
			total -= get_bishop_colour_complex_score(colour, square, pieceAttackMask);
		}
		total = std::max(total, -Config::MG_CLAMP_BISHOP_B);
	}else{
		// First add the piece value
        total += values[BISHOP];
		blackPieceVal += values[BISHOP];
		            
		// Add the placement layer for the given piece at that square
		total += blackPlacementLayer[BISHOP - 1][x][y];

		// Subtract the score based on the attack of the opposing position and defense of black's own position
		total += attackingLayer[1][x][y] >> 1;
		total += attackingLayer[0][x][y] >> 1;
		
		// Similar to above, increment the absolute offensive and defensive scores
		// Bit shift to reduce global scores
		blackOffensiveScore += attackingLayer[1][x][y];
		blackDefensiveScore += attackingLayer[0][x][y];	

		update_global_central_scores(blackPlacementLayer[BISHOP - 1][x][y], BB_SQUARES[square]);
		
		// Add extra value for the existence of a bishop or knight in the midgame            
		//total += 200;

		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
        uint64_t pieceAttackMask = BB_DIAG_ATTACKS[square][BB_DIAG_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;		
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb); 

			uint64_t square_mask = BB_SQUARES[r];
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				//if (r == 27){std::cout << (int)piece_type << "  "<< (int)(square) <<std::endl;}
				update_pressure_and_support_tables(r, BISHOP, 0, colour, bool(occupied_white & square_mask));
			} */
			
			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
						
			// Subtract the score based on the attack of the opposing position and defense of black's own position
			total += attackingLayer[1][x][y] >> 1;
			total += attackingLayer[0][x][y] >> 1;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			blackOffensiveScore += attackingLayer[1][x][y];
			blackDefensiveScore += attackingLayer[0][x][y];

			update_global_central_scores((attackingLayer[1][x][y] * 3) / 2, square_mask);

			// Remove the piece from the occupied mask copy
			occupiedCopy &= ~(BB_SQUARES[r]);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total += 100;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total += 100;
			}
			
			// If each square doesn't contain a black piece, boost the score for mobility											
			if (!((occupied_black & square_mask)) && (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_white)){
				total += 20;

				if (bool(~occupied_white & square_mask)){

					uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) | square_mask;

					uint64_t secondAttackMask = BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & simulatedOccupied];
			
					while (secondAttackMask) {
			
						// Get the position of the least significant set bit of the mask
						uint8_t secondary = __builtin_ctzll(secondAttackMask);		
						
						// If each square doesn't contain a white piece, boost the score for mobility
						if (bool(~simulatedOccupied & (BB_SQUARES[secondary]))){
							total += 5;
						}
						secondAttackMask &= secondAttackMask - 1;		
					}
				}
			}
										
			bb &= bb - 1; 
		}
		//if (piece_type == 6){std::cout << "Total: " << total << " Type: " << int(piece_type) << " Colour: " << bool(colour) << " x: " << (int)(square & 7) << " y: " << (int)(square >> 3) << " rook increment: " << rookIncrement << std::endl;}
		/*
			In this section, the scores for x-ray attacks are acquired
		*/
					
		/* handle_batteries_for_pressure_and_support_tables(square, BISHOP, pieceAttackMask, colour); */

		// Create an attack mask that consists of the attack on non-black pieces that would occur behind the blocking piece
		uint64_t unBlockedMask = attacks_mask(colour,occupiedCopy,square,BISHOP);
		uint64_t xRayMask = (~pieceAttackMask & unBlockedMask) & ~occupied_black;
		
		// Loop through the xray attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece
			
			total += attackingLayer[1][x][y] >> 2;
						
			// If a white piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r]; 
			if (xRayPieceType != 0){
				total += values[xRayPieceType] >> 6;								
			}
			bb &= bb - 1; 
		}			         
		{
			PROF_BLOCK(PROF_BISHOP_ACTIVITY);
			total += get_latent_bishop_activity_score(pieceAttackMask, square, colour, occupied_white, occupied_black);
		}
		total = std::min(total, Config::MG_CLAMP_BISHOP_A);
		{
			PROF_BLOCK(PROF_BISHOP_COLOUR);
			total += get_bishop_colour_complex_score(colour, square, pieceAttackMask);
		}
		total = std::min(total, Config::MG_CLAMP_BISHOP_B);
	}
	
	return total;
}

inline int get_latent_rook_activity_score(uint8_t square){
	int total = 0;

	bool colour = bool(occupied_white & (BB_SQUARES[square])); 

	uint64_t opposingPieces = colour ? occupied_black : occupied_white;
	uint64_t ourPieces = colour ? occupied_white : occupied_black;

	// Acquire the attacks mask for the current piece and make a copy of the occupied mask
	uint64_t originalAttackMask = BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied] | BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied];

	// Loop through the attacks mask
	uint8_t r = 0;
	uint64_t hypothetical_occupied = (occupied & ~(originalAttackMask & ourPieces & ~pawns));
	uint64_t bb = ~originalAttackMask & (BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & hypothetical_occupied] | BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & hypothetical_occupied]);
	while (bb) {
		
		// Get the position of the least significant set bit of the mask
		r = __builtin_ctzll(bb);		

		uint64_t square_mask = BB_SQUARES[r];		

		// Get the x and y coordinates for the given square
		uint8_t y = r >> 3;
		uint8_t x = r & 7;
					
		if(colour){
			// Subtract the score based on the attack of the opposing position and defense of white's own position
			total -= attackingLayer[0][x][y] / 3;
			total -= attackingLayer[1][x][y] / 3;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			whiteOffensiveScore += attackingLayer[0][x][y] >> 1;
			whiteDefensiveScore += attackingLayer[1][x][y] >> 1;
			update_global_central_scores(-(attackingLayer[0][x][y]), square_mask);
		}else{
			// Subtract the score based on the attack of the opposing position and defense of black's own position
			total += attackingLayer[1][x][y] / 3;
			total += attackingLayer[0][x][y] / 3;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			blackOffensiveScore += attackingLayer[1][x][y] >> 1;
			blackDefensiveScore += attackingLayer[0][x][y] >> 1;
			update_global_central_scores((attackingLayer[1][x][y]), square_mask);
		}
		
		int mobility_increment = 0;
		
		// If each square doesn't contain a white piece, boost the score for mobility
		if (!(ourPieces & square_mask) && (BB_PAWN_ATTACKS[colour][r] & pawns & opposingPieces)){
			mobility_increment += 10;

			if (bool(~opposingPieces & square_mask)){

				uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) | square_mask;
				// 🐛 This second-order scan used BB_DIAG_ATTACKS — DIAGONAL rays, copy-pasted from
				// get_latent_bishop_activity_score — for a ROOK. The same function computes rook rays
				// correctly at :2237/:2242 (BB_RANK_ATTACKS | BB_FILE_ATTACKS). Off = byte-identical.
				uint64_t secondAttackMask = Config::ENABLE_ROOK_LATENT_RAY_FIX
					? (BB_RANK_ATTACKS[r][BB_RANK_MASKS[r] & simulatedOccupied]
					 | BB_FILE_ATTACKS[r][BB_FILE_MASKS[r] & simulatedOccupied])
					: BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & simulatedOccupied];
		
				while (secondAttackMask) {
		
					// Get the position of the least significant set bit of the mask
					uint8_t secondary = __builtin_ctzll(secondAttackMask);		
					
					// If each square doesn't contain a white piece, boost the score for mobility
					if (bool(~simulatedOccupied & (BB_SQUARES[secondary]))){
						mobility_increment += 5;
					}
					secondAttackMask &= secondAttackMask - 1;		
				}
			}
		}	
		total += (colour ? mobility_increment * -1 : mobility_increment);
		bb &= bb - 1;		
	}
	//std::cout << total << std::endl;
	return total;
}


inline int evaluate_rooks_midgame(uint8_t square, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	// Initialize the evaluation
    int total = 0;
	int mobility_bonus = 0;

	// Define the maximum increment for rook-file positioning and attack mask
	int rookIncrement = Config::ROOK_OPEN_BASE;
    uint64_t rooks_mask = 0ULL;
    
	bool colour = bool(occupied_white & (BB_SQUARES[square])); 
	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;
    uint8_t x = square & 7;

	if (colour){

		// First subtract the piece value
        total -= values[ROOK];
        whitePieceVal += values[ROOK];

		// Subtract the score based on the attack of the opposing position and defense of white's own position				
		total -= attackingLayer[0][x][y] >> 1;   
		total -= attackingLayer[1][x][y] >> 2;  
		
		// Similar to above, increment the absolute offensive and defensive scores
		// Bit shift to reduce global scores
		whiteOffensiveScore += attackingLayer[0][x][y];
		whiteDefensiveScore += attackingLayer[1][x][y];

		// Boost the score if a rook is placed on the 7th Rank
		if (y >= 6){
			rookIncrement += Config::ROOK_7TH;
		}

		if (((BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied]) & (occupied_white & rooks)) != 0){
			rookIncrement += Config::ROOK_CONNECTED;
		} else if (((BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied]) & (occupied_white & rooks)) != 0){
			rookIncrement += Config::ROOK_SEMI;
		}
		
		// Aqcuire the rooks mask as all occupied pieces on the same file as the rook
		rooks_mask |= BB_FILES[x] & occupied;            
		
		// Loop through the occupied pieces
		uint8_t r = 0;
		uint64_t bb = rooks_mask;
		while (bb) {
			
			// Get the current square as the max bit of the current mask
			r = __builtin_ctzll(bb);							
			uint8_t att_square = r;
			bb &= bb - 1;  
			
			// Check if the attacked square is up the board from the rook
			if (att_square > square){
				
				// Get the piece type and colour
				uint8_t temp_piece_type = pieceTypeLookUp [att_square];
				bool temp_colour = bool(occupied_white & (BB_SQUARES[att_square]));
									
				/*
					In this section, update the rook increment based on how open the file is
					This includes pieces and pawns in the way of both colours
				*/
				
				// Check if the occupied piece is white (same as the rook)
				if (temp_colour){
					
					// Check if the piece is the rook's own pawn
					if (temp_piece_type == 1){     

						if (white_passed_pawns & BB_SQUARES[att_square]){
							if (!Config::ENABLE_PASSER_V3) rookIncrement += (att_square >> 3) * Config::ROOK_PASSER_OWN;
						}else{
							// If the pawn is within its own (first) half, lower the rook's increment and break the loop
							if ((att_square >> 3) < 5){
								rookIncrement -= (Config::ROOK_OWN_PAWN_BASE + ((3 - (att_square >> 3)) * Config::ROOK_OWN_PAWN_RAMP));
								break;
							}
						}

					// If a white knight or bishop is in the way, lower the rook increment
					} else if(temp_piece_type == 2 || temp_piece_type == 3){
						rookIncrement -= Config::ROOK_MINOR_BLOCK;
					}
				
				// Check if the occupied piece is black (opposite of the rook)
				}else{
					
					// Check if the piece is the opponents (black) pawn
					if (temp_piece_type == 1){
						
						if (black_passed_pawns & BB_SQUARES[att_square]){
							if (!Config::ENABLE_PASSER_V3) rookIncrement += (7 - (att_square >> 3)) * Config::ROOK_PASSER_ENEMY;
						}else{
							// If the pawn is within the opponent's (second) half, lower the rook's increment
							// 🐛 COLOUR ASYMMETRY: this window is ranks 5-7 (three ranks) but the BLACK twin
							// uses `< 5` = ranks 0-4 (FIVE ranks). White's window mirrors to black ranks
							// {0,1,2} = `< 3`, so black fires on two extra ranks. Worth exactly
							// ROOK_ENEMY_PAWN_PEN = 50 mp, which is precisely the constant 50 that every
							// pt_rooks violation measured. Same defect class as ENABLE_ROOK_RANKWIN_FIX
							// (that one is the OWN-pawn window; this is the ENEMY-pawn one).
							// MODE 1 widens White to match Black; MODE 2 narrows Black to match White.
							if ((att_square >> 3) > (Config::ROOK_ENEMY_RANKWIN_MODE == 1 ? 2 : 4)){
								rookIncrement -= Config::ROOK_ENEMY_PAWN_PEN;
							}
						}

					// If a black knight or bishop is in the way, lower the rook increment
					}else if(temp_piece_type == 2 || temp_piece_type == 3){
						rookIncrement -= Config::ROOK_MINOR_BLOCK;
					// If a black rook is in the way, lower the rook increment
					}else if(temp_piece_type == 4){
						rookIncrement -= Config::ROOK_ROOK_BLOCK;
					}
				}
			}
		}
		// Finally use the rook increment
		total -= std::min(rookIncrement, Config::ROOK_OPEN_CAP);
		g_rook_file_bonus -= std::min(rookIncrement, Config::ROOK_OPEN_CAP);

		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied] | BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;
		
		// Loop through the attacks mask
		r = 0;
		bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);	
			
			uint64_t square_mask = BB_SQUARES[r];
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){				
				update_pressure_and_support_tables(r, ROOK, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
							
			// Subtract the score based on the attack of the opposing position and defense of white's own position				
			total -= attackingLayer[0][x][y] >> 1;
			total -= attackingLayer[1][x][y] >> 2;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			whiteOffensiveScore += attackingLayer[0][x][y];
			whiteDefensiveScore += attackingLayer[1][x][y];

			update_global_central_scores(-attackingLayer[0][x][y], square_mask);
			
			// Remove the piece from the occupied mask copy
			occupiedCopy &= ~(square_mask);
			
			if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total -= 25;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total -= 25;
			}

			// If each square doesn't contain a white piece, boost the score for mobility
			if (!Config::ENABLE_CHEAP_ROOK_MOBILITY && !((occupied_white & square_mask))){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;
				uint64_t rank_pieces = BB_RANK_MASKS[r] & occupied;
				uint64_t file_pieces = BB_FILE_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_black) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_black) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_black) ||
													 (BB_RANK_ATTACKS[r][rank_pieces] & rooks & occupied_black) ||
     												 (BB_FILE_ATTACKS[r][file_pieces] & rooks & occupied_black);

				if (!attacked_by_lower_value_piece) {

					mobility_bonus += 15;

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) | square_mask;

						uint64_t secondAttackMask = BB_RANK_ATTACKS[r][BB_RANK_MASKS[r] & simulatedOccupied] | BB_FILE_ATTACKS[r][BB_FILE_MASKS[r] & simulatedOccupied];
				
						while (secondAttackMask) {
				
							// Get the position of the least significant set bit of the mask
							uint8_t secondary = __builtin_ctzll(secondAttackMask);		
							
							// If each square doesn't contain a white piece, boost the score for mobility
							if (!(simulatedOccupied & BB_SQUARES[secondary])){
								mobility_bonus += 10;
							}
							secondAttackMask &= secondAttackMask - 1;		
						}
					}
				}
			}
			bb &= bb - 1;		
		}
		//if (piece_type == 6){std::cout << "Total: " << total << " Type: " << int(piece_type) << " Colour: " << bool(colour) << " x: " << (int)(square & 7) << " y: " << (int)(square >> 3) << " rook increment: " << rookIncrement << std::endl;}
		/*
			In this section, the scores for x-ray attacks are acquired
		*/
		
					
		/* handle_batteries_for_pressure_and_support_tables(square, ROOK, pieceAttackMask, colour); */

		// Create an attack mask that consists of the attack on non-white pieces that would occur behind the blocking piece
		uint64_t unBlockedMask = attacks_mask(colour,occupiedCopy,square,ROOK);
		uint64_t xRayMask = (~pieceAttackMask & unBlockedMask) & ~occupied_white;

		// Boost score for semi connected rooks
		if ((unBlockedMask & (occupied_white & rooks)) != 0){
			total -= Config::ROOK_SEMI_CONNECTED;
		}

		// Loop through the attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece
			total -= attackingLayer[0][x][y] >> 3;

			// If a black piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r];
			if (xRayPieceType != 0){
				total -= values[xRayPieceType] >> 7;
			}
			bb &= bb - 1;
		}
		// Cheap mobility: scale popcounts of reachable non-own squares + forward zone (skips the per-square attacker test + 2nd-order scan)
		if (Config::ENABLE_CHEAP_ROOK_MOBILITY){
			uint64_t mob_sq = pieceAttackMask & ~occupied_white;
			mobility_bonus = Config::CHEAP_ROOK_MOB * __builtin_popcountll(mob_sq)
						   + Config::CHEAP_ROOK_FWD * __builtin_popcountll(mob_sq & (BB_RANK_5 | BB_RANK_6 | BB_RANK_7 | BB_RANK_8));
		}
		total -= std::min(mobility_bonus, 225);
		//std::cout << mobility_bonus  << std::endl;
	}else{
		// First add the piece value
        total += values[ROOK];
		blackPieceVal += values[ROOK];

		// Subtract the score based on the attack of the opposing position and defense of black's own position
		total += attackingLayer[1][x][y] >> 1;
		total += attackingLayer[0][x][y] >> 2;
		
		// Similar to above, increment the absolute offensive and defensive scores
		// Bit shift to reduce global scores
		blackOffensiveScore += attackingLayer[1][x][y];
		blackDefensiveScore += attackingLayer[0][x][y];
		
		// Boost the score if a rook is placed on the 2nd Rank
		if (y <= 1){
			rookIncrement += Config::ROOK_7TH;
		}

		// Boost the score if rooks are connected
		if (((BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied]) & (occupied_black & rooks)) != 0){
			rookIncrement += Config::ROOK_CONNECTED;
		} else if (((BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied]) & (occupied_black & rooks)) != 0){
			rookIncrement += Config::ROOK_SEMI;
		}

		// Aqcuire the rooks mask as all occupied pieces on the same file as the rook
		rooks_mask |= BB_FILES[x] & occupied;            
		
		// Loop through the occupied pieces
		uint8_t r = 0;
		uint64_t bb = rooks_mask;
		while (bb) {
			
			// Get the current square as the max bit of the current mask
			r = 64 - __builtin_clzll(bb) - 1;
			uint8_t att_square = r;
			bb ^= (BB_SQUARES[r]);
			
			// Check if the attacked square is down the board from the rook
			if (att_square < square){
				
				// Get the piece type and colour
				uint8_t temp_piece_type = pieceTypeLookUp [att_square];
				bool temp_colour = bool(occupied_white & (BB_SQUARES[att_square]));
				
				/*
					In this section, update the rook increment based on how open the file is
					This includes pieces and pawns in the way of both colours
				*/
				
				// Check if the occupied piece is white (opposite of the rook)					
				if (temp_colour){
					
					// Check if the piece is the opponents (white) pawn
					if (temp_piece_type == 1){    
						 
						if (white_passed_pawns & BB_SQUARES[att_square]){
							if (!Config::ENABLE_PASSER_V3) rookIncrement += (att_square >> 3) * Config::ROOK_PASSER_ENEMY;
						}else{
							// If the pawn is within the opponent's (first) half, lower the rook's increment
							// See the WHITE twin: these two windows are not mirrors (3 ranks vs 5).
							if ((att_square >> 3) < (Config::ROOK_ENEMY_RANKWIN_MODE == 2 ? 3 : 5)){
								rookIncrement -= Config::ROOK_ENEMY_PAWN_PEN;
							}
						}	
												
					// If a white knight or bishop is in the way, lower the rook increment
					}else if(temp_piece_type == 2 || temp_piece_type == 3){
						rookIncrement -= Config::ROOK_MINOR_BLOCK;
					// If a white rook is in the way, lower the rook increment
					}else if(temp_piece_type == 4){
						rookIncrement -= Config::ROOK_ROOK_BLOCK;
					}
				}else{
					
					// Check if the piece is the rook's own pawn
					if (temp_piece_type == 1){

						if (black_passed_pawns & BB_SQUARES[att_square]){
							if (!Config::ENABLE_PASSER_V3) rookIncrement += (7 - (att_square >> 3)) * Config::ROOK_PASSER_OWN;
						}else{
							// If the pawn is within its own (second) half, lower the rook's increment and break the loop
							if ((att_square >> 3) > (Config::ENABLE_ROOK_RANKWIN_FIX ? 2 : 4)){
								rookIncrement -= (Config::ROOK_OWN_PAWN_BASE + (((att_square / 8) - 4) * Config::ROOK_OWN_PAWN_RAMP));								
								break;
							}
						}
											
					// If a white knight or bishop is in the way, lower the rook increment
					}else if(temp_piece_type == 2 || temp_piece_type == 3){
						rookIncrement -= Config::ROOK_MINOR_BLOCK;
					}
				}
			}
		}
		// Finally use the rook increment
		total += std::min(rookIncrement, Config::ROOK_OPEN_CAP);
		g_rook_file_bonus += std::min(rookIncrement, Config::ROOK_OPEN_CAP);

		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
        uint64_t pieceAttackMask = BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied] | BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;		
		
		// Loop through the attacks mask
		r = 0;
		bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb); 

			uint64_t square_mask = BB_SQUARES[r];
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			if (occupied & square_mask & ~kings){
				//if (r == 27){std::cout << (int)piece_type << "  "<< (int)(square) <<std::endl;}
				update_pressure_and_support_tables(r, ROOK, 0, colour, bool(occupied_white & square_mask));
			}
			
			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of black's own position
			total += attackingLayer[1][x][y] >> 1;
			total += attackingLayer[0][x][y] >> 2;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			blackOffensiveScore += attackingLayer[1][x][y];
			blackDefensiveScore += attackingLayer[0][x][y];

			update_global_central_scores(attackingLayer[1][x][y], square_mask);

			// Remove the piece from the occupied mask copy
			occupiedCopy &= ~(square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total += 25;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total += 25;
			}
			
			// If each square doesn't contain a black piece, boost the score for mobility
			if (!Config::ENABLE_CHEAP_ROOK_MOBILITY && !((occupied_black & square_mask))){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;
				uint64_t rank_pieces = BB_RANK_MASKS[r] & occupied;
				uint64_t file_pieces = BB_FILE_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_white) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_white) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_white) ||
													 (BB_RANK_ATTACKS[r][rank_pieces] & rooks & occupied_white) ||
     												 (BB_FILE_ATTACKS[r][file_pieces] & rooks & occupied_white);

				if (!attacked_by_lower_value_piece) {

					mobility_bonus += 15;

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) | square_mask;

						uint64_t secondAttackMask = BB_RANK_ATTACKS[r][BB_RANK_MASKS[r] & simulatedOccupied] | BB_FILE_ATTACKS[r][BB_FILE_MASKS[r] & simulatedOccupied];
				
						while (secondAttackMask) {
				
							// Get the position of the least significant set bit of the mask
							uint8_t secondary = __builtin_ctzll(secondAttackMask);		
							
							// If each square doesn't contain a white piece, boost the score for mobility
							
							if (!(simulatedOccupied & BB_SQUARES[secondary])){
								mobility_bonus += 10;
							}
							secondAttackMask &= secondAttackMask - 1;		
						}
					}
				}
			}			
			bb &= bb - 1; 
		}
		//if (piece_type == 6){std::cout << "Total: " << total << " Type: " << int(piece_type) << " Colour: " << bool(colour) << " x: " << (int)(square & 7) << " y: " << (int)(square >> 3) << " rook increment: " << rookIncrement << std::endl;}
		/*
			In this section, the scores for x-ray attacks are acquired
		*/
				
		/* handle_batteries_for_pressure_and_support_tables(square, ROOK, pieceAttackMask, colour); */

		// Create an attack mask that consists of the attack on non-black pieces that would occur behind the blocking piece
		uint64_t unBlockedMask = attacks_mask(colour,occupiedCopy,square,ROOK);
		uint64_t xRayMask = (~pieceAttackMask & unBlockedMask) & ~occupied_black;

		// Boost score for semi connected rooks
		if ((unBlockedMask & (occupied_black & rooks)) != 0){
			total += Config::ROOK_SEMI_CONNECTED;
		}
		
		// Loop through the xray attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece			
			total += attackingLayer[1][x][y] >> 3;			
			
			// If a white piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r]; 
			if (xRayPieceType != 0){				
				total += values[xRayPieceType] >> 7;								
			}
			bb &= bb - 1; 
		}			       
	
		// Cheap mobility: scale popcounts of reachable non-own squares + forward zone (skips the per-square attacker test + 2nd-order scan)
		if (Config::ENABLE_CHEAP_ROOK_MOBILITY){
			uint64_t mob_sq = pieceAttackMask & ~occupied_black;
			mobility_bonus = Config::CHEAP_ROOK_MOB * __builtin_popcountll(mob_sq)
						   + Config::CHEAP_ROOK_FWD * __builtin_popcountll(mob_sq & (BB_RANK_1 | BB_RANK_2 | BB_RANK_3 | BB_RANK_4));
		}
		total += std::min(mobility_bonus, 225);
		//std::cout << mobility_bonus  << std::endl;
	}
	return total;	
}

inline int evaluate_queens_midgame(uint8_t square, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	// Initialize the evaluation
    int total = 0;
    
	bool colour = bool(occupied_white & (BB_SQUARES[square])); 
    
	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;
    uint8_t x = square & 7;

	if(colour){
		// First subtract the piece value
        total -= values[QUEEN];
        whitePieceVal += values[QUEEN];
		
		// Subtract the placement layer for the given piece at that square
		total -= whitePlacementLayer[QUEEN - 1][x][y];

		// Adjust the score by bit shifting heavily so that the queen's ability to attack many squares isn't overrated
		total -= attackingLayer[0][x][y] >> 2;				
		total -= attackingLayer[1][x][y] >> 3;
		
		// Similar to above, increment the absolute offensive and defensive scores
		// Bit shift to reduce global scores
		whiteOffensiveScore += attackingLayer[0][x][y] >> 1;
		whiteDefensiveScore += attackingLayer[1][x][y] >> 2;
            
        update_global_central_scores(-(whitePlacementLayer[QUEEN - 1][x][y]), BB_SQUARES[square]);
        //if (piece_type == 6){std::cout << "Total: " << total << " Type: " << int(piece_type) << " Colour: " << bool(colour) << " x: " << (int)(square & 7) << " y: " << (int)(square >> 3) << " rook increment: " << rookIncrement << std::endl;}
		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_DIAG_ATTACKS[square][BB_DIAG_MASKS[square] & occupied] | BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied] | BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);
			
			uint64_t square_mask = BB_SQUARES[r];
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){				
				update_pressure_and_support_tables(r, QUEEN, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of white's own position
			// Adjust the score by bit shifting heavily so that the queen's ability to attack many squares isn't overrated
			total -= attackingLayer[0][x][y] >> 2;
			total -= attackingLayer[1][x][y] >> 3;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			whiteOffensiveScore += attackingLayer[0][x][y] >> 1;
			whiteDefensiveScore += attackingLayer[1][x][y] >> 2;

			update_global_central_scores(-(attackingLayer[0][x][y] >> 1), square_mask);
			
			// Remove pieces from the copy of the occupied mask
			occupiedCopy &= ~(square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total -= 25;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total -= 25;
			}
			
			// If each square doesn't contain a white piece, boost the score for mobility			
			if (!(Config::ENABLE_CHEAP_QUEEN_MOBILITY || g_eval_light) && !(occupied_white & square_mask)){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;
				uint64_t rank_pieces = BB_RANK_MASKS[r] & occupied;
				uint64_t file_pieces = BB_FILE_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_black) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_black) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & (queens | bishops) & occupied_black) ||
													 (BB_RANK_ATTACKS[r][rank_pieces] & (queens | rooks) & occupied_black) ||
     												 (BB_FILE_ATTACKS[r][file_pieces] & (queens | rooks) & occupied_black);

				if (!attacked_by_lower_value_piece) {
					total -= Config::QUEEN_MOB_SAFE_MG;
				}
			}

			bb &= bb - 1;		
		}
		//if (piece_type == 6){std::cout << "Total: " << total << " Type: " << int(piece_type) << " Colour: " << bool(colour) << " x: " << (int)(square & 7) << " y: " << (int)(square >> 3) << " rook increment: " << rookIncrement << std::endl;}
		/*
			In this section, the scores for x-ray attacks are acquired
		*/
			
		/* handle_batteries_for_pressure_and_support_tables(square, QUEEN, pieceAttackMask, colour); */

		// Cheap mobility: scale the popcount of reachable non-own squares (skips the per-square attacker test)
		if ((Config::ENABLE_CHEAP_QUEEN_MOBILITY || g_eval_light)){
			total -= Config::CHEAP_QUEEN_MOB_MG * __builtin_popcountll(pieceAttackMask & ~occupied_white);
		}

		// Create an attack mask that consists of the attack on non-white pieces that would occur behind the blocking piece
		uint64_t unBlockedMask = attacks_mask(colour,occupiedCopy,square,QUEEN);
		uint64_t xRayMask = (~pieceAttackMask & unBlockedMask) & ~occupied_white;

		// Loop through the attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece			
			total -= attackingLayer[0][x][y] >> 3;

			// If a black piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r];
			if (xRayPieceType != 0){
				total -= values[xRayPieceType] >> 8;
			}
			bb &= bb - 1;
		}
		
	}else{
		// First add the piece value
        total += values[QUEEN];
		blackPieceVal += values[QUEEN];
	
		// Add the placement layer for the given piece at that square
		total += blackPlacementLayer[QUEEN - 1][x][y];

		// Adjust the score by bit shifting heavily so that the queen's ability to attack many squares isn't overrated
		total += attackingLayer[1][x][y] >> 2;
		total += attackingLayer[0][x][y] >> 3;
		
		// Similar to above, increment the absolute offensive and defensive scores
		// Bit shift to reduce global scores
		blackOffensiveScore += attackingLayer[1][x][y] >> 1;
		blackDefensiveScore += attackingLayer[0][x][y] >> 2;

		update_global_central_scores(blackPlacementLayer[QUEEN - 1][x][y], BB_SQUARES[square]);
		
		//if (piece_type == 6){std::cout << "Total: " << total << " Type: " << int(piece_type) << " Colour: " << bool(colour) << " x: " << (int)(square & 7) << " y: " << (int)(square >> 3) << " rook increment: " << rookIncrement << std::endl;}
		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
        uint64_t pieceAttackMask = BB_DIAG_ATTACKS[square][BB_DIAG_MASKS[square] & occupied] | BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied] | BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;		
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb); 

			uint64_t square_mask = BB_SQUARES[r];
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				//if (r == 27){std::cout << (int)piece_type << "  "<< (int)(square) <<std::endl;}
				update_pressure_and_support_tables(r, QUEEN, 0, colour, bool(occupied_white & square_mask));
			} */
			
			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
						
			// Add the score based on the attack of the opposing position and defense of black's own position
			// Adjust the score by bit shifting heavily so that the queen's ability to attack many squares isn't overrated
			total += attackingLayer[1][x][y] >> 2;
			total += attackingLayer[0][x][y] >> 3;

			// Similar to above, increment the absolute offensive and defensive scores
			// Bit shift to reduce global scores
			blackOffensiveScore += attackingLayer[1][x][y] >> 1;
			blackDefensiveScore += attackingLayer[0][x][y] >> 2;

			update_global_central_scores(attackingLayer[1][x][y] >> 1, square_mask);
			
			// Remove pieces from the copy of the occupied mask
			occupiedCopy &= ~(BB_SQUARES[r]);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total += 25;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total += 25;
			}
			
			// If each square doesn't contain a black piece, boost the score for mobility
						
			if (!(Config::ENABLE_CHEAP_QUEEN_MOBILITY || g_eval_light) && !(occupied_black & square_mask)){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;
				uint64_t rank_pieces = BB_RANK_MASKS[r] & occupied;
				uint64_t file_pieces = BB_FILE_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_white) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_white) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & (queens | bishops) & occupied_white) ||
													 (BB_RANK_ATTACKS[r][rank_pieces] & (queens | rooks) & occupied_white) ||
     												 (BB_FILE_ATTACKS[r][file_pieces] & (queens | rooks) & occupied_white);

				if (!attacked_by_lower_value_piece) {
					total += Config::QUEEN_MOB_SAFE_MG;
				}
			}
			
			bb &= bb - 1; 
		}
		//if (piece_type == 6){std::cout << "Total: " << total << " Type: " << int(piece_type) << " Colour: " << bool(colour) << " x: " << (int)(square & 7) << " y: " << (int)(square >> 3) << " rook increment: " << rookIncrement << std::endl;}
		/*
			In this section, the scores for x-ray attacks are acquired
		*/
		
		/* handle_batteries_for_pressure_and_support_tables(square, QUEEN, pieceAttackMask, colour); */

		// Cheap mobility: scale the popcount of reachable non-own squares (skips the per-square attacker test)
		if ((Config::ENABLE_CHEAP_QUEEN_MOBILITY || g_eval_light)){
			total += Config::CHEAP_QUEEN_MOB_MG * __builtin_popcountll(pieceAttackMask & ~occupied_black);
		}

		// Create an attack mask that consists of the attack on non-black pieces that would occur behind the blocking piece
		uint64_t unBlockedMask = attacks_mask(colour,occupiedCopy,square,QUEEN);
		uint64_t xRayMask = (~pieceAttackMask & unBlockedMask) & ~occupied_black;

		
		// Loop through the xray attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece			
			total += attackingLayer[1][x][y] >> 3;
						
			// If a white piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r]; 
			if (xRayPieceType != 0){				
				total += values[xRayPieceType] >> 8;								
			}
			bb &= bb - 1; 
		}					
	}
	return total;
}

inline int evaluate_kings_midgame(uint8_t square, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	// Initialize the evaluation
    int total = 0;
        	
	bool colour = bool(occupied_white & (BB_SQUARES[square])); 
    
	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;
    uint8_t x = square & 7;

	// If the piece is white (add negative values for evaluation)
    if (colour) {
		
		// First subtract the piece value
        total -= values[KING];
        whitePieceVal += values[KING];

		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_KING_ATTACKS[square];
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);		
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & (BB_SQUARES[r]) & ~kings){				
				update_pressure_and_support_tables(r, KING, 0, colour, bool(occupied_white & (BB_SQUARES[r])));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
									
			uint8_t kingRank = square >> 3;
			uint64_t r_mask = BB_SQUARES[r];

			bool isWhitePawn = pieceTypeLookUp[r] == 1 && (occupied_white & r_mask);
			bool isInfront = y == kingRank + 1;
			bool isShielding = isWhitePawn && isInfront;

			// Subtract the score based on the attack of the opposing position and absolute offensive score				
			total -= attackingLayer[0][x][y];   
			whiteOffensiveScore += attackingLayer[0][x][y];
			
			// Boost the king score for having the protection of its own pawns
			// Otherwise keep the local and global defensive score as normal
			
			int baseIncrement = attackingLayer[1][x][y];
			if (kingRank == 0) {									
				bool isPartialShielding = (isInfront && (BB_SQUARES[r + 8] & occupied_white & pawns) != 0);					
				if (isShielding) {
					whiteDefensiveScore += (baseIncrement << 2);
					total -= (baseIncrement << 2) + (Config::ENABLE_KS_V2 ? (Config::KS_SHELTER_FULL * Config::KS_SHELTER_MAG / 100) : (Config::KS_CONSOLIDATE ? 0 : 185));
				}else if(isPartialShielding){
					whiteDefensiveScore += (baseIncrement << 1);
					total -= (baseIncrement << 1) + (Config::ENABLE_KS_V2 ? (Config::KS_SHELTER_PARTIAL * Config::KS_SHELTER_MAG / 100) : (Config::KS_CONSOLIDATE ? 0 : 75));
				}else {
					whiteDefensiveScore += baseIncrement;
					total += baseIncrement >> 2;
				}
				
			} else {
				if (isShielding) {
					whiteDefensiveScore += baseIncrement;
					total -= baseIncrement;				
				} else {
					whiteDefensiveScore -= (baseIncrement << 1) / 2;
					total += baseIncrement << 1;
				}
			}					
			bb &= bb - 1;		
		}
	} else{
		// First add the piece value
        total += values[KING];
		blackPieceVal += values[KING];

		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
        uint64_t pieceAttackMask = BB_KING_ATTACKS[square];
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb); 
			
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & (BB_SQUARES[r]) & ~kings){
				//if (r == 27){std::cout << (int)piece_type << "  "<< (int)(square) <<std::endl;}
				update_pressure_and_support_tables(r, KING, 0, colour, bool(occupied_white & (BB_SQUARES[r])));
			} */
			
			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
							
			uint8_t kingRank = square >> 3;
			uint64_t r_mask = BB_SQUARES[r];

			bool isBlackPawn = pieceTypeLookUp[r] == 1 && (occupied_black & r_mask);
			bool isInfront = y == kingRank - 1;
			bool isShielding = isBlackPawn && isInfront;			

			// Subtract the score based on the attack of the opposing position and absolute offensive score				
			total += attackingLayer[1][x][y];
			blackOffensiveScore += attackingLayer[1][x][y];
			
			int baseIncrement = attackingLayer[0][x][y];
			if (kingRank == 7) {
				bool isPartialShielding = (isInfront && (BB_SQUARES[r - 8] & occupied_black & pawns) != 0);					
				if (isShielding) {
					blackDefensiveScore += (baseIncrement << 2);
					total += (baseIncrement << 2) + (Config::ENABLE_KS_V2 ? (Config::KS_SHELTER_FULL * Config::KS_SHELTER_MAG / 100) : (Config::KS_CONSOLIDATE ? 0 : 185));									
				}else if(isPartialShielding){
					blackDefensiveScore += (baseIncrement << 1);
					total += (baseIncrement << 1) + (Config::ENABLE_KS_V2 ? (Config::KS_SHELTER_PARTIAL * Config::KS_SHELTER_MAG / 100) : (Config::KS_CONSOLIDATE ? 0 : 75));
				}else {
					blackDefensiveScore += baseIncrement;
					total -= baseIncrement >> 2;
				}
			} else {
				if (isShielding) {
					blackDefensiveScore += baseIncrement;
					total += baseIncrement;				
				} else {
					blackDefensiveScore -= (baseIncrement << 1) / 2;
					total -= baseIncrement << 1;
				}
			}			
			bb &= bb - 1; 
		}
	}
	return total;
}


inline int evaluate_pawns_endgame(uint8_t square, uint64_t& white_passed_pawns, uint64_t& black_passed_pawns, int& pawn_rank_bonus){
	
	// Initialize the evaluation
    int total = 0;
	int structural_bonus = 0;
	
	// Initialize the maximum increment for pawn placement
    int ppIncrement = 400;	
    
	bool colour = bool(occupied_white & (BB_SQUARES[square]));     

	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;	
    uint8_t x = square & 7;

	if(colour){
		// First subtract the piece value and increment the global white piece value
        total -= values[PAWN];		
        whitePieceVal += values[PAWN];

		// Subtract the score based on the attack of the opposing position and defense of white's own position
		total -= attackingLayer[0][x][y];
		total -= attackingLayer[1][x][y] >> 1;

		// Lower white's score for more than one white pawn being on the same file
		total += 150 * (__builtin_popcountll(BB_FILES[x] & (occupied_white & pawns)) > 1);
			
		// Call the function to acquire an extra pawn squared based on the position of opposing pawns
		// Only consider this if the pawn is above the 3rd rank
		
		{ PROF_BLOCK(PROF_PAWN_PPINC);
		ppIncrement = getPPIncrement(colour, (occupied_black & pawns), ppIncrement, x, y, occupied_black, occupied_white, white_passed_pawns, black_passed_pawns, true); }
		ppIncrement = std::min(ppIncrement, 600); // cap runaway boosts

		int rank = y;		
		
		int obs_w = passer_table_weight(ppIncrement, 300, Config::PAWN_OBS_LO_EG, Config::PAWN_OBS_HI_EG);
		int ord_bonus = 3 * default_midgame_pawn_rank_bonus[rank];
		int psd_bonus = endgame_pawn_rank_bonus[rank] + (ppIncrement >> 2);
		pawn_rank_bonus = -((ord_bonus * (256 - obs_w) + psd_bonus * obs_w) >> 8);
		// Endgame twin. Here the threshold and the flagged set genuinely DIVERGE: an unsupported passer
		// caps at ppIncrement 250 and keeps the inline base, a supported one reaches 475 and loses it.
		if (Config::ENABLE_PASSER_V3 && (Config::ENABLE_PASSER_DEFER_ON_FLAG
		                                 ? ((white_passed_pawns & BB_SQUARES[square]) != 0)
		                                 : (ppIncrement >= 300))) {
			// Defer the endgame passer bonus: priced once post-loop, gated by board realizability R.
			g_passer_end_deferred[square] = pawn_rank_bonus;
		} else {
			total += pawn_rank_bonus;
		}
		/*
			This section acquires the squares to the left and right of a given pawn, accounting for wrap arounds
		*/
		
		uint64_t left = ((BB_SQUARES[square]) >> 1) & ~BB_FILE_H & occupied_white & pawns;
		uint64_t right = ((BB_SQUARES[square]) << 1) & ~BB_FILE_A & occupied_white & pawns;
		uint64_t sw  = (BB_SQUARES[square] >> 9) & ~BB_FILE_H & occupied_white & pawns;
		uint64_t se = (BB_SQUARES[square] >> 7) & ~BB_FILE_A & occupied_white & pawns;

		uint64_t latent_left_support_mask = latent_support_mask_left(square, colour);
		uint64_t latent_right_support_mask = latent_support_mask_right(square, colour);

		structural_bonus += Config::EG_PHALANX * (left != 0);
		structural_bonus += Config::EG_PHALANX * (right != 0);

		structural_bonus += Config::EG_SUPPORT * (sw != 0);
		structural_bonus += Config::EG_SUPPORT * (se != 0);

		structural_bonus += Config::EG_LATENT * (sw == 0) * ((latent_left_support_mask & occupied_white & pawns) != 0) * ((latent_left_support_mask & occupied_black) == 0);
		structural_bonus += Config::EG_LATENT * (se == 0) * ((latent_right_support_mask & occupied_white & pawns) != 0) * ((latent_right_support_mask & occupied_black) == 0);
		//std::cout << total << std::endl;
		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_PAWN_ATTACKS[colour][square];	
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									
			uint64_t square_mask = BB_SQUARES[r];
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & (BB_SQUARES[r]) & ~kings){
				update_pressure_and_support_tables(r, PAWN, 0, colour, bool(occupied_white & (BB_SQUARES[r])));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of white's own position
            total -= attackingLayer[0][x][y];
			total -= attackingLayer[1][x][y] >> 1;	
			
			if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total -= 200;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total -= 100;
			}			
			
			/*
				In this section, award pawn chains where pawns are supporting eachother defensively
			*/
			structural_bonus += Config::EG_DEFEND * ((BB_SQUARES[r] & occupied_white & pawns) != 0);

			bb &= bb - 1;
		}
		// Rank / opposed sensitivity, endgame twin. The endgame carries its OWN curve: with two separate
		// evaluators the phases need not share a shape, and SF's endgame connected term is far more
		// rank-sensitive than its midgame one.
		{
			int smul = Config::STRUCT_R_EG_PCT[rank];
			// Short-circuited: the mask work only runs when the knob is actually engaged. Computing
			//  unconditionally cost an array lookup + two ANDs PER PAWN PER EVAL even at the
			// default, and byte-identity cannot detect added work -- only added output change.
			if (Config::STRUCT_OPPOSED_EG_PCT != 100
			    && (passed_span_white[square] & BB_FILES[square & 7] & (occupied_black & pawns)))
				smul = smul * Config::STRUCT_OPPOSED_EG_PCT / 100;
			if (smul != 100) structural_bonus = structural_bonus * smul / 100;
		}
		record_pawn_clamp(square, true, true, structural_bonus, 0, Config::PAWN_CLAMP_EG);
		total -= std::min(Config::PAWN_CLAMP_EG, structural_bonus);
		//std::cout << structural_bonus<< std::endl;
	}else{
		// First subtract the piece value and increment the global white piece value
        total += values[PAWN];
		blackPieceVal += values[PAWN];

		// Subtract the score based on the attack of the opposing position and defense of black's own position
		total += attackingLayer[1][x][y];
		total += attackingLayer[0][x][y] >> 1;
		
		// Lower white's score for more than one white pawn being on the same file
		total -= 150 * (__builtin_popcountll(BB_FILES[x] & (occupied_black & pawns)) > 1);
		
		// Call the function to acquire an extra pawn squared based on the position of opposing pawns
		// Only consider this if the pawn is below the 6th rank
		{ PROF_BLOCK(PROF_PAWN_PPINC);
		ppIncrement = getPPIncrement(colour, (occupied_white & pawns), ppIncrement, x, y, occupied_white, occupied_black, white_passed_pawns, black_passed_pawns, true); }
		ppIncrement = std::min(ppIncrement, 600); // cap runaway boosts

		int rank = 7 - y;
				
		int obs_w = passer_table_weight(ppIncrement, 300, Config::PAWN_OBS_LO_EG, Config::PAWN_OBS_HI_EG);
		int ord_bonus = 3 * default_midgame_pawn_rank_bonus[rank];
		int psd_bonus = endgame_pawn_rank_bonus[rank] + (ppIncrement >> 2);
		pawn_rank_bonus = (ord_bonus * (256 - obs_w) + psd_bonus * obs_w) >> 8;
		// Endgame twin. Here the threshold and the flagged set genuinely DIVERGE: an unsupported passer
		// caps at ppIncrement 250 and keeps the inline base, a supported one reaches 475 and loses it.
		if (Config::ENABLE_PASSER_V3 && (Config::ENABLE_PASSER_DEFER_ON_FLAG
		                                 ? ((black_passed_pawns & BB_SQUARES[square]) != 0)
		                                 : (ppIncrement >= 300))) {
			// Defer the endgame passer bonus: priced once post-loop, gated by board realizability R.
			g_passer_end_deferred[square] = pawn_rank_bonus;
		} else {
			total += pawn_rank_bonus;
		}
		
		/*
			This section acquires the squares to the left and right of a given pawn, accounting for wrap arounds
		*/		
		uint64_t left = ((BB_SQUARES[square]) >> 1) & ~BB_FILE_H & occupied_black & pawns;
		uint64_t right = ((BB_SQUARES[square]) << 1) & ~BB_FILE_A & occupied_black & pawns;
		// 🐛 The two file-wrap guards are SWAPPED here. `<<9` (up-RIGHT) wraps onto file A, so it must be
		// masked with ~BB_FILE_A; `<<7` (up-LEFT) wraps onto file H, so it needs ~BB_FILE_H. As written,
		// each one fails to filter its real wrap AND deletes a legitimate supporter on the guarded file
		// (b5 supported by a6 reads as unsupported). Not a judgement call: the MIDGAME twin at the top of
		// this file and the sibling at ~9047 both use the correct pairing -- this site is the odd one out.
		// Costs EG_SUPPORT (135) and then wrongly pays EG_LATENT (50, gated on the support being absent),
		// i.e. exactly the −85 mp measured on `8/8/p4k2/1p6/8/8/8/5K2 w`.
		uint64_t ne  = (BB_SQUARES[square] << 9) & (Config::ENABLE_PAWN_SUPPORT_WRAP_FIX ? ~BB_FILE_A : ~BB_FILE_H) & occupied_black & pawns;
		uint64_t nw = (BB_SQUARES[square] << 7) & (Config::ENABLE_PAWN_SUPPORT_WRAP_FIX ? ~BB_FILE_H : ~BB_FILE_A) & occupied_black & pawns;

		uint64_t latent_left_support_mask = latent_support_mask_left(square, colour);
		uint64_t latent_right_support_mask = latent_support_mask_right(square, colour);
		
		structural_bonus += Config::EG_PHALANX * (left != 0);
		structural_bonus += Config::EG_PHALANX * (right != 0);
		structural_bonus += Config::EG_SUPPORT * (nw != 0);
		structural_bonus += Config::EG_SUPPORT * (ne != 0);
		structural_bonus += Config::EG_LATENT * (nw == 0) * ((latent_left_support_mask & occupied_black & pawns) != 0) * ((latent_left_support_mask & occupied_white) == 0);
		structural_bonus += Config::EG_LATENT * (ne == 0) * ((latent_right_support_mask & occupied_black & pawns) != 0) * ((latent_right_support_mask & occupied_white) == 0);

		/*
			In this section, the scores for piece attacks are acquired
		*/
		//std::cout << total << std::endl;
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_PAWN_ATTACKS[colour][square];		
        		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									
			uint64_t square_mask = BB_SQUARES[r];
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & (BB_SQUARES[r]) & ~kings){
				update_pressure_and_support_tables(r, PAWN, 0, colour, bool(occupied_white & (BB_SQUARES[r])));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of black's own position
            total += attackingLayer[1][x][y];
			total += attackingLayer[0][x][y] >> 1;

			if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total += 200;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total += 100;
			}
			
			/*
				In this section, award pawn chains where pawns are supporting eachother defensively
			*/											
			structural_bonus += Config::EG_DEFEND * ((BB_SQUARES[r] & occupied_black & pawns) != 0);

			bb &= bb - 1;
		}
		// See the White twin: endgame-specific rank curve and opposed modulation.
		{
			int smul = Config::STRUCT_R_EG_PCT[rank];
			// Short-circuited: the mask work only runs when the knob is actually engaged. Computing
			//  unconditionally cost an array lookup + two ANDs PER PAWN PER EVAL even at the
			// default, and byte-identity cannot detect added work -- only added output change.
			if (Config::STRUCT_OPPOSED_EG_PCT != 100
			    && (passed_span_black[square] & BB_FILES[square & 7] & (occupied_white & pawns)))
				smul = smul * Config::STRUCT_OPPOSED_EG_PCT / 100;
			if (smul != 100) structural_bonus = structural_bonus * smul / 100;
		}
		record_pawn_clamp(square, false, true, structural_bonus, 0, Config::PAWN_CLAMP_EG);
		total += std::min(Config::PAWN_CLAMP_EG, structural_bonus);
		//std::cout << structural_bonus<< std::endl;
	}	
	return total;			        
}

inline int evaluate_knights_endgame(uint8_t square, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	// Initialize the evaluation
    int total = 0;
	    
	bool colour = bool(occupied_white & (BB_SQUARES[square]));     
	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;	
    uint8_t x = square & 7;

	if(colour){
		// First subtract the piece value and increment the global white piece value
        total -= values[KNIGHT];		
        whitePieceVal += values[KNIGHT];

		// Subtract the score based on the attack of the opposing position and defense of white's own position
		total -= attackingLayer[0][x][y];
		total -= attackingLayer[1][x][y] >> 1;

		total -= Config::EG_EXIST_KNIGHT;
		/*
			In this section, the scores for piece attacks are acquired
		*/

		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_KNIGHT_ATTACKS[square];

		// Cheap mobility: scale the popcount of reachable non-own squares (skips the per-square attacker test + 2nd-order scan)
		if ((Config::ENABLE_CHEAP_KNIGHT_MOBILITY || g_eval_light)){
			total -= Config::CHEAP_KNIGHT_MOB * __builtin_popcountll(pieceAttackMask & ~occupied_white);
		}
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);
			
			uint64_t square_mask = BB_SQUARES[r];

			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				update_pressure_and_support_tables(r, KNIGHT, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of white's own position
            total -= attackingLayer[0][x][y];
			total -= attackingLayer[1][x][y] >> 1;			

			if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total -= 150;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total -= 100;
			}
				
			// If each square doesn't contain a white piece, boost the score for mobility			
			if (!(Config::ENABLE_CHEAP_KNIGHT_MOBILITY || g_eval_light) && !((occupied_white & square_mask))){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_black) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_black) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_black);

				if (!attacked_by_lower_value_piece) {

					total -= (Config::ENABLE_KNIGHT_MOB_SYM_UP ? 15 : 10);

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) & ~BB_SQUARES[r]; // Remove piece from both square and r
						simulatedOccupied |= BB_SQUARES[r]; // Place piece at r

						uint64_t secondAttackMask = BB_KNIGHT_ATTACKS[r];
						//uint64_t secondAttackMask = attacks_mask(colour,simulatedOccupied,r,QUEEN);
						uint64_t bb_second = secondAttackMask;
						while (bb_second) {

							// Get the position of the least significant set bit of the mask
							uint8_t secondary = __builtin_ctzll(bb_second);

							uint64_t second_sq = BB_SQUARES[secondary];
							// If each square doesn't contain a white piece, boost the score for mobility
							if (!(simulatedOccupied & second_sq)){
								total -= 10;
								//std::cout << (int)secondary << " | " << BB_SQUARES[secondary] <<std::endl;								
							}
							bb_second &= bb_second - 1;		
						}
					}
				}
			}		
			
			bb &= bb - 1;   	
		}
		
	}else{
		
		// First subtract the piece value and increment the global white piece value
        total += values[KNIGHT];
		blackPieceVal += values[KNIGHT];

		// Subtract the score based on the attack of the opposing position and defense of black's own position
		total += attackingLayer[1][x][y];
		total += attackingLayer[0][x][y] >> 1;

		total += Config::EG_EXIST_KNIGHT;
		/*
			In this section, the scores for piece attacks are acquired
		*/

		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_KNIGHT_ATTACKS[square];

		// Cheap mobility: scale the popcount of reachable non-own squares (skips the per-square attacker test + 2nd-order scan)
		if ((Config::ENABLE_CHEAP_KNIGHT_MOBILITY || g_eval_light)){
			total += Config::CHEAP_KNIGHT_MOB * __builtin_popcountll(pieceAttackMask & ~occupied_black);
		}
        		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);	
			
			uint64_t square_mask = BB_SQUARES[r];

			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				update_pressure_and_support_tables(r, KNIGHT, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of black's own position
            total += attackingLayer[1][x][y];
			total += attackingLayer[0][x][y] >> 1;

			if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total += 150;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total += 100;
			}
			
			// If each square doesn't contain a black piece, boost the score for mobility  			
			if (!(Config::ENABLE_CHEAP_KNIGHT_MOBILITY || g_eval_light) && !((occupied_black & square_mask))){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;
				//uint64_t rank_pieces = BB_RANK_MASKS[r] & occupied;
				//uint64_t file_pieces = BB_FILE_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_white) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_white) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_white);

				if (!attacked_by_lower_value_piece) {

					total += (Config::ENABLE_KNIGHT_MOB_FIX ? 10 : 15);

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) & ~BB_SQUARES[r]; // Remove piece from both square and r
						simulatedOccupied |= BB_SQUARES[r]; // Place piece at r

						uint64_t secondAttackMask = BB_KNIGHT_ATTACKS[r];
						//uint64_t secondAttackMask = attacks_mask(colour,simulatedOccupied,r,QUEEN);
						uint64_t bb_second = secondAttackMask;
						while (bb_second) {
				
							// Get the position of the least significant set bit of the mask							
							uint8_t secondary = __builtin_ctzll(bb_second);
															
							uint64_t second_sq = BB_SQUARES[secondary];
							// If each square doesn't contain a white piece, boost the score for mobility							
							if (!(simulatedOccupied & second_sq)){
								total += 10;								
							}
							bb_second &= bb_second - 1;		
						}
					}
				}
			}
						
			bb &= bb - 1;
		}
	}
	// Bound the endgame accumulator the way the midgame twin is bounded by MG_CLAMP_KNIGHT. White
	// accumulates negative, black positive, so the clamp is applied per colour to bound magnitude.
	if (Config::EG_CLAMP_KNIGHT){
		total = colour ? std::max(total, -Config::EG_CLAMP_KNIGHT)
		               : std::min(total,  Config::EG_CLAMP_KNIGHT);
	}
	return total;
}

inline int evaluate_bishops_endgame(uint8_t square, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	// Initialize the evaluation
    int total = 0;
	
	bool colour = bool(occupied_white & (BB_SQUARES[square]));     

	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;	
    uint8_t x = square & 7;
        
	// If the piece is white (add negative values for evaluation)
    if (colour) {
		
		// First subtract the piece value and increment the global white piece value
        total -= values[BISHOP];		
        whitePieceVal += values[BISHOP];

		// Subtract the score based on the attack of the opposing position and defense of white's own position
		total -= attackingLayer[0][x][y];
		total -= attackingLayer[1][x][y] >> 1;	
		
		// Boost the scores for the existence of a bishop or knight
		total -= Config::EG_EXIST_BISHOP;
		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_DIAG_ATTACKS[square][BB_DIAG_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);		
			
			uint64_t square_mask = BB_SQUARES[r];

			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				update_pressure_and_support_tables(r, BISHOP, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of white's own position
            total -= attackingLayer[0][x][y];
			total -= attackingLayer[1][x][y] >> 1;			
							
			// Remove the piece from the occupied mask copy
			occupiedCopy &= ~(BB_SQUARES[r]);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total -= 150;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total -= 100;
			}
			
			// If each square doesn't contain a white piece, boost the score for mobility			
			if (!((occupied_white & square_mask))){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_black) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_black) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_black);

				if (!attacked_by_lower_value_piece) {
		
					total -= 10;

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) & ~BB_SQUARES[r]; // Remove piece from both square and r
						simulatedOccupied |= BB_SQUARES[r]; // Place piece at r

						uint64_t secondAttackMask = BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & simulatedOccupied];
						//uint64_t secondAttackMask = attacks_mask(colour,simulatedOccupied,r,QUEEN);
						uint64_t bb_second = secondAttackMask;
						while (bb_second) {
				
							// Get the position of the least significant set bit of the mask							
							uint8_t secondary = __builtin_ctzll(bb_second);
							
							uint64_t second_sq = BB_SQUARES[secondary];
							// If each square doesn't contain a white piece, boost the score for mobility
							if (!(simulatedOccupied & second_sq)){
								total -= 10;
								//std::cout << (int)secondary << " | " << BB_SQUARES[secondary] <<std::endl;
								
								if ((second_sq & BB_RANK_8) != 0 || (second_sq & BB_RANK_7) != 0) {
									total -= 5;
								}
							}
							bb_second &= bb_second - 1;		
						}
					}
				}
			}
			
			bb &= bb - 1;   	
		}		
			
		/* handle_batteries_for_pressure_and_support_tables(square, BISHOP, pieceAttackMask, colour); */

		// Create an attack mask that consists of the attack on non-white pieces that would occur behind the blocking piece
		uint64_t xRayMask = (~pieceAttackMask & attacks_mask(colour,occupiedCopy,square,BISHOP)) & ~occupied_white;
		
		// Loop through the attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece				
			total -= attackingLayer[0][x][y] >> 1;
			
			// If a white piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r]; 
			if (xRayPieceType != 0){
				total -= values[xRayPieceType] >> 6;
			}
			bb &= bb - 1; 	
		}
		
	}else{
		// First subtract the piece value and increment the global white piece value
        total += values[BISHOP];
		blackPieceVal += values[BISHOP];

		// Subtract the score based on the attack of the opposing position and defense of black's own position
		total += attackingLayer[1][x][y];
		total += attackingLayer[0][x][y] >> 1;
		
		// Boost the scores for the existence of a bishop or knight
        total += Config::EG_EXIST_BISHOP;
		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_DIAG_ATTACKS[square][BB_DIAG_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;
        		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);
			
			uint64_t square_mask = BB_SQUARES[r];

			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				update_pressure_and_support_tables(r, BISHOP, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of black's own position
            total += attackingLayer[1][x][y];
			total += attackingLayer[0][x][y] >> 1;
			
			// Remove the piece from the occupied mask copy
			occupiedCopy &= ~(square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total += 150;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total += 100;
			}
			
			// If each square doesn't contain a black piece, boost the score for mobility  			
			if (!((occupied_black & square_mask))){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_white) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_white) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_white);

				if (!attacked_by_lower_value_piece) {

					total += 10;

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) & ~BB_SQUARES[r]; // Remove piece from both square and r
						simulatedOccupied |= BB_SQUARES[r]; // Place piece at r

						uint64_t secondAttackMask = BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & simulatedOccupied];
						//uint64_t secondAttackMask = attacks_mask(colour,simulatedOccupied,r,QUEEN);
						uint64_t bb_second = secondAttackMask;
						while (bb_second) {
				
							// Get the position of the least significant set bit of the mask
							
							uint8_t secondary = __builtin_ctzll(bb_second);
							
								
							uint64_t second_sq = BB_SQUARES[secondary];
							// If each square doesn't contain a white piece, boost the score for mobility							
							if (!(simulatedOccupied & second_sq)){
								total += 10;
								
								if ((second_sq & BB_RANK_1) != 0 || (second_sq & BB_RANK_2) != 0) {
									total += 5;
								}
							}
							bb_second &= bb_second - 1;		
						}
					}
				}
			}
						
			bb &= bb - 1; 
		}		
			
		/* handle_batteries_for_pressure_and_support_tables(square, BISHOP, pieceAttackMask, colour); */

		// Create an attack mask that consists of the attack on non-black pieces that would occur behind the blocking piece
		uint64_t xRayMask = (~pieceAttackMask & attacks_mask(colour,occupiedCopy,square,BISHOP)) & ~occupied_black;
		
		// Loop through the attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece
			total += attackingLayer[1][x][y] >> 1;
			
			// If a white piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r]; 
			if (xRayPieceType != 0){
				total += values[xRayPieceType] >> 6;
			}
			bb &= bb - 1;
		}
	}
	// Bound the endgame accumulator the way the midgame twin is bounded by MG_CLAMP_BISHOP_A/B.
	if (Config::EG_CLAMP_BISHOP){
		total = colour ? std::max(total, -Config::EG_CLAMP_BISHOP)
		               : std::min(total,  Config::EG_CLAMP_BISHOP);
	}
	return total;
}

inline int evaluate_rooks_endgame(uint8_t square, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	// Initialize the evaluation
    int total = 0;
	int mobility_bonus = 0;
	
	// Define the maximum increment for rook-file positioning and attack mask
    int rookIncrement = 200;
	uint64_t rooks_mask = 0ULL;
	
	bool colour = bool(occupied_white & (BB_SQUARES[square]));     

	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;	
    uint8_t x = square & 7;
        
	// If the piece is white (add negative values for evaluation)
    if (colour) {
		
		// First subtract the piece value and increment the global white piece value
        total -= values[ROOK];		
        whitePieceVal += values[ROOK];

		// Subtract the score based on the attack of the opposing position and defense of white's own position
		total -= attackingLayer[0][x][y];
		total -= attackingLayer[1][x][y] >> 1;	
		
		// Boost the score for the existence of a rook in the endgame
		total -= Config::EG_EXIST_ROOK;

		
		// Aqcuire the rooks mask as all occupied pieces on the same file as the rook
		rooks_mask |= BB_FILES[x] & occupied;            
		
		// Loop through the occupied pieces
		uint8_t r = 0;
		uint64_t bb = rooks_mask;
		while (bb) {
			
			// Get the current square as the max bit of the current mask
			r = __builtin_ctzll(bb);							
			uint8_t att_square = r;
			
			// Get the piece type and colour
			uint8_t temp_piece_type = pieceTypeLookUp [att_square];
			bool temp_colour = bool(occupied_white & (BB_SQUARES[att_square]));
			
			// Check if the piece is a pawn
			if (temp_piece_type == 1){
				
				// Up the board from the white rook
				if (att_square > square){ 
				
					// Check if the pawn is white 
					if (temp_colour){ 
						if (white_passed_pawns & BB_SQUARES[att_square]){
							if (!Config::ENABLE_PASSER_V3) rookIncrement += (att_square / 8) * 75;
						}else{
							// Increment rook for supporting the white pawn
							rookIncrement += (att_square / 8) * 35; 
						}						
					
					// Check if the pawn is black
					}else{
						if (black_passed_pawns & BB_SQUARES[att_square]){
							if (!Config::ENABLE_PASSER_V3) rookIncrement += (7 - (att_square / 8)) * 75;
						}else{
							// Increment rook for blockading black pawn  
							rookIncrement += (7 - (att_square / 8)) * 50; 
						}						
					}		
					break;		
				// Down the board from the white rook
				}else { 
					// Check if the pawn is white
					if (temp_colour){ 
						if (att_square / 8 > 3){
							
							// Decrement rook for blocking own pawn
							rookIncrement -= 50 + ((att_square / 8) - 3) * 50; 
						}
					
					// Check if the pawn is black
					}else{ 
					
						// Increment rook for attacking black pawn from behind

						rookIncrement += (Config::ENABLE_ROOK_DBLCOUNT_SYM_UP ? (7 - (att_square / 8)) * 35 : 0);

						if (black_passed_pawns & BB_SQUARES[att_square]){
							if (!Config::ENABLE_PASSER_V3) rookIncrement += (7 - (att_square / 8)) * 75;
						}else{							
							rookIncrement += (7 - (att_square / 8)) * 35; 
						}
					}
				}
			}
			bb &= bb - 1;   
		}
		
		// Finally use the increment
		total -= (Config::ENABLE_ROOK_ENDGAME_CAP ? std::min(rookIncrement, Config::ROOK_ENDGAME_CAP) : rookIncrement);
        		
		/*
			In this section, the scores for piece attacks are acquired
		*/		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied] | BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;
		
		// Loop through the attacks mask
		r = 0;
		bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);
			
			uint64_t square_mask = BB_SQUARES[r];

			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				update_pressure_and_support_tables(r, ROOK, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of white's own position
            total -= attackingLayer[0][x][y];
			total -= attackingLayer[1][x][y] >> 1;			
				
			// Remove the piece from the occupied mask copy
			occupiedCopy &= ~(square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total -= 50;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total -= 25;
			}
			
			// If each square doesn't contain a white piece, boost the score for mobility
			if (!Config::ENABLE_CHEAP_ROOK_MOBILITY && !((occupied_white & square_mask))){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;
				uint64_t rank_pieces = BB_RANK_MASKS[r] & occupied;
				uint64_t file_pieces = BB_FILE_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_black) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_black) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_black) ||
													 (BB_RANK_ATTACKS[r][rank_pieces] & rooks & occupied_black) ||
     												 (BB_FILE_ATTACKS[r][file_pieces] & rooks & occupied_black);

				if (!attacked_by_lower_value_piece) {

					mobility_bonus += 5;

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) | square_mask;

						uint64_t secondAttackMask = BB_RANK_ATTACKS[r][BB_RANK_MASKS[r] & simulatedOccupied] | BB_FILE_ATTACKS[r][BB_FILE_MASKS[r] & simulatedOccupied];
				
						while (secondAttackMask) {
				
							// Get the position of the least significant set bit of the mask
							uint8_t secondary = __builtin_ctzll(secondAttackMask);		
							
							
							// If each square doesn't contain a piece, boost the score for mobility
							uint64_t sq = BB_SQUARES[secondary];
							if (!(simulatedOccupied & sq)){
								mobility_bonus += 5;
								
								if ((sq & BB_RANK_8) || (sq & BB_RANK_7)) {
									mobility_bonus += 5;
								}
							}
							secondAttackMask &= secondAttackMask - 1;		
						}
					}
				}
			}
			
			bb &= bb - 1;   	
		}
							
		/* handle_batteries_for_pressure_and_support_tables(square, ROOK, pieceAttackMask, colour); */

		// Create an attack mask that consists of the attack on non-white pieces that would occur behind the blocking piece
		uint64_t xRayMask = (~pieceAttackMask & attacks_mask(colour,occupiedCopy,square,ROOK)) & ~occupied_white;
		
		// Loop through the attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece				
			total -= attackingLayer[0][x][y] >> 1;
			
			// If a white piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r]; 
			if (xRayPieceType != 0){
				total -= values[xRayPieceType] >> 6;
			}
			bb &= bb - 1; 	
		}
		
		// Cheap mobility: scale popcounts of reachable non-own squares + forward zone (skips the per-square attacker test + 2nd-order scan)
		if (Config::ENABLE_CHEAP_ROOK_MOBILITY){
			uint64_t mob_sq = pieceAttackMask & ~occupied_white;
			mobility_bonus = Config::CHEAP_ROOK_MOB * __builtin_popcountll(mob_sq)
						   + Config::CHEAP_ROOK_FWD * __builtin_popcountll(mob_sq & (BB_RANK_7 | BB_RANK_8));
		}
		total -= std::min(mobility_bonus, 350);
		//std::cout << mobility_bonus  << std::endl;
	// Else the piece is black (positive values for evaluation)
    }else{
		
		// First subtract the piece value and increment the global white piece value
        total += values[ROOK];
		blackPieceVal += values[ROOK];

		// Subtract the score based on the attack of the opposing position and defense of black's own position
		total += attackingLayer[1][x][y];
		total += attackingLayer[0][x][y] >> 1;
				
		// Boost the score for the existence of a rook in the endgame
		total += Config::EG_EXIST_ROOK;
		// Aqcuire the rooks mask as all occupied pieces on the same file as the rook
		rooks_mask |= BB_FILES[x] & occupied;            
		
		// Loop through the occupied pieces		
		uint8_t r = 0;
		uint64_t bb = rooks_mask;
		while (bb) {
			
			// Get the current square as the max bit of the current mask
			r = 64 - __builtin_clzll(bb) - 1;			
			uint8_t att_square = r;
			
			// Get the piece type and colour
			uint8_t temp_piece_type = pieceTypeLookUp [att_square];
			bool temp_colour = bool(occupied_white & (BB_SQUARES[att_square]));
			
			// Check if the piece is a pawn
			if (temp_piece_type == 1){    
			
				// Down the board from the black rook
				if (att_square < square){ 
					
					// If the pawn is white
					if (temp_colour){ 
						if (white_passed_pawns & BB_SQUARES[att_square]){
							if (!Config::ENABLE_PASSER_V3) rookIncrement += (att_square / 8) * 75;
						}else{
							// Increment rook for blockading white pawn
							rookIncrement += (att_square / 8) * 50;      
						}									                  
					// If the pawn is black
					}else{
						if (black_passed_pawns & BB_SQUARES[att_square]){
							if (!Config::ENABLE_PASSER_V3) rookIncrement += (7 - (att_square / 8)) * 75;
						}else{
							// Increment rook for supporting the black pawn
							rookIncrement += (7 - (att_square / 8)) * 35; 
						}							
					}
					break;
				// Up the board from the black rook
				}else{ 
				
					// If the pawn is white
					if (temp_colour){ 
					
						// Increment rook for attacking white pawn from behind
						rookIncrement += (Config::ENABLE_ROOK_DBLCOUNT_FIX ? 0 : (att_square / 8) * 35); 

						if (white_passed_pawns & BB_SQUARES[att_square]){
							if (!Config::ENABLE_PASSER_V3) rookIncrement += (att_square / 8) * 75;
						}else{							
							rookIncrement += (att_square / 8) * 35;      
						}	
					// If the pawn is black
					}else{ 
						if (att_square / 8 < 4){
							
							// Decrement rook for blocking own pawn
							rookIncrement -= 50 + (4 - (att_square / 8)) * 50; 
						}
					}
				}
			}
			bb ^= (BB_SQUARES[r]);			
		}	

		// Finally use the increment
		total += (Config::ENABLE_ROOK_ENDGAME_CAP ? std::min(rookIncrement, Config::ROOK_ENDGAME_CAP) : rookIncrement);
		
		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied] | BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;
        		
		// Loop through the attacks mask
		r = 0;
		bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);	
			
			uint64_t square_mask = BB_SQUARES[r];

			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				update_pressure_and_support_tables(r, ROOK, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of black's own position
            total += attackingLayer[1][x][y];
			total += attackingLayer[0][x][y] >> 1;
			
			// Remove the piece from the occupied mask copy
			occupiedCopy &= ~(square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total += 50;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total += 25;
			}
			
			// If each square doesn't contain a black piece, boost the score for mobility
			if (!Config::ENABLE_CHEAP_ROOK_MOBILITY && !((occupied_black & square_mask))){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;
				uint64_t rank_pieces = BB_RANK_MASKS[r] & occupied;
				uint64_t file_pieces = BB_FILE_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_white) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_white) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_white) ||
													 (BB_RANK_ATTACKS[r][rank_pieces] & rooks & occupied_white) ||
     												 (BB_FILE_ATTACKS[r][file_pieces] & rooks & occupied_white);

				if (!attacked_by_lower_value_piece) {

					mobility_bonus += 5;

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) | square_mask;

						uint64_t secondAttackMask = BB_RANK_ATTACKS[r][BB_RANK_MASKS[r] & simulatedOccupied] | BB_FILE_ATTACKS[r][BB_FILE_MASKS[r] & simulatedOccupied];
				
						while (secondAttackMask) {
				
							// Get the position of the least significant set bit of the mask
							uint8_t secondary = __builtin_ctzll(secondAttackMask);		
							
							// If each square doesn't contain a white piece, boost the score for mobility
							uint64_t sq = BB_SQUARES[secondary];
							if (!(simulatedOccupied & sq)){
								mobility_bonus += 5;
								
								if ((sq & BB_RANK_1) || (sq & BB_RANK_2)) {
									mobility_bonus += 5;
								}
							}
							secondAttackMask &= secondAttackMask - 1;		
						}
					}
				}
			}
						
			bb &= bb - 1; 
		}
		
			
		/* handle_batteries_for_pressure_and_support_tables(square, ROOK, pieceAttackMask, colour); */

		// Create an attack mask that consists of the attack on non-black pieces that would occur behind the blocking piece
		uint64_t xRayMask = (~pieceAttackMask & attacks_mask(colour,occupiedCopy,square,ROOK)) & ~occupied_black;
		
		// Loop through the attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece
			total += attackingLayer[1][x][y] >> 1;
			
			// If a white piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r]; 
			if (xRayPieceType != 0){
				total += values[xRayPieceType] >> 6;
			}
			bb &= bb - 1;  
		}
    
		// Cheap mobility: scale popcounts of reachable non-own squares + forward zone (skips the per-square attacker test + 2nd-order scan)
		if (Config::ENABLE_CHEAP_ROOK_MOBILITY){
			uint64_t mob_sq = pieceAttackMask & ~occupied_black;
			mobility_bonus = Config::CHEAP_ROOK_MOB * __builtin_popcountll(mob_sq)
						   + Config::CHEAP_ROOK_FWD * __builtin_popcountll(mob_sq & (BB_RANK_1 | BB_RANK_2));
		}
		total += std::min(mobility_bonus, 350);
		//std::cout << mobility_bonus  << std::endl;
	}
	// Bound the endgame accumulator; the rook has no midgame clamp twin, so this is its only bound
	// beyond the per-term mobility cap above.
	if (Config::EG_CLAMP_ROOK){
		total = colour ? std::max(total, -Config::EG_CLAMP_ROOK)
		               : std::min(total,  Config::EG_CLAMP_ROOK);
	}
	return total;
}

inline int evaluate_queens_endgame(uint8_t square, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	// Initialize the evaluation
    int total = 0;
	
	bool colour = bool(occupied_white & (BB_SQUARES[square]));     

	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;	
    uint8_t x = square & 7;
        
	// If the piece is white (add negative values for evaluation)
    if (colour) {
		
		// First subtract the piece value and increment the global white piece value
        total -= values[QUEEN];		
        whitePieceVal += values[QUEEN];

		// Subtract the score based on the attack of the opposing position and defense of white's own position
		total -= attackingLayer[0][x][y];
		total -= attackingLayer[1][x][y] >> 1;	

		// Boost the score for the existence of a queen in the endgame
		total -= Config::EG_EXIST_QUEEN;
		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_DIAG_ATTACKS[square][BB_DIAG_MASKS[square] & occupied] | BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied] | BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);		
			
			uint64_t square_mask = BB_SQUARES[r];

			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				update_pressure_and_support_tables(r, QUEEN, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of white's own position
            total -= attackingLayer[0][x][y];
			total -= attackingLayer[1][x][y] >> 1;			
				
			// Remove the piece from the occupied mask copy
			occupiedCopy &= ~(square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total -= 100;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total -= 50;
			}
			
			// If each square doesn't contain a white piece, boost the score for mobility			
			if (!(Config::ENABLE_CHEAP_QUEEN_MOBILITY || g_eval_light) && !(occupied_white & square_mask)){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;
				uint64_t rank_pieces = BB_RANK_MASKS[r] & occupied;
				uint64_t file_pieces = BB_FILE_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_black) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_black) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_black) ||
													 (BB_RANK_ATTACKS[r][rank_pieces] & rooks & occupied_black) ||
     												 (BB_FILE_ATTACKS[r][file_pieces] & rooks & occupied_black);

				if (!attacked_by_lower_value_piece) {
		
					total -= 5;

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) & ~BB_SQUARES[r]; // Remove piece from both square and r
						simulatedOccupied |= BB_SQUARES[r]; // Place piece at r

						uint64_t secondAttackMask = BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & simulatedOccupied] | BB_RANK_ATTACKS[r][BB_RANK_MASKS[r] & simulatedOccupied] | BB_FILE_ATTACKS[r][BB_FILE_MASKS[r] & simulatedOccupied];
						//uint64_t secondAttackMask = attacks_mask(colour,simulatedOccupied,r,QUEEN);
						uint64_t bb_second = secondAttackMask;
						while (bb_second) {
				
							// Get the position of the least significant set bit of the mask							
							uint8_t secondary = __builtin_ctzll(bb_second);
							
							uint64_t second_sq = BB_SQUARES[secondary];
							// If each square doesn't contain a white piece, boost the score for mobility
							if (!(simulatedOccupied & second_sq)){
								total -= 5;
								//std::cout << (int)secondary << " | " << BB_SQUARES[secondary] <<std::endl;
								
								if ((second_sq & BB_RANK_8) != 0 || (second_sq & BB_RANK_7) != 0) {
									total -= 5;
								}
							}
							bb_second &= bb_second - 1;		
						}
					}
				}
			}
			
			bb &= bb - 1;   	
		}
				
		/* handle_batteries_for_pressure_and_support_tables(square, QUEEN, pieceAttackMask, colour); */

		// Cheap mobility: scale the popcount of reachable non-own squares (skips the per-square attacker test + 2nd-order scan)
		if ((Config::ENABLE_CHEAP_QUEEN_MOBILITY || g_eval_light)){
			total -= Config::CHEAP_QUEEN_MOB_EG * __builtin_popcountll(pieceAttackMask & ~occupied_white);
		}

		// Create an attack mask that consists of the attack on non-white pieces that would occur behind the blocking piece
		uint64_t xRayMask = (~pieceAttackMask & attacks_mask(colour,occupiedCopy,square,QUEEN)) & ~occupied_white;
		
		// Loop through the attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece				
			total -= attackingLayer[0][x][y] >> 1;
			
			// If a white piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r]; 
			if (xRayPieceType != 0){
				total -= values[xRayPieceType] >> 6;
			}
			bb &= bb - 1; 	
		}
		
	// Else the piece is black (positive values for evaluation)
    }else{
		
		// First subtract the piece value and increment the global white piece value
        total += values[QUEEN];
		blackPieceVal += values[QUEEN];

		// Subtract the score based on the attack of the opposing position and defense of black's own position
		total += attackingLayer[1][x][y];
		total += attackingLayer[0][x][y] >> 1;

		// Boost the score for the existence of a queen in the endgame
		total += Config::EG_EXIST_QUEEN;
		
		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_DIAG_ATTACKS[square][BB_DIAG_MASKS[square] & occupied] | BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied] | BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied];
		uint64_t occupiedCopy = occupied;
        		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);		
			
			uint64_t square_mask = BB_SQUARES[r];

			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & square_mask & ~kings){
				update_pressure_and_support_tables(r, QUEEN, 0, colour, bool(occupied_white & square_mask));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;
			
			// Subtract the score based on the attack of the opposing position and defense of black's own position
            total += attackingLayer[1][x][y];
			total += attackingLayer[0][x][y] >> 1;
				
			// Remove the piece from the occupied mask copy
			occupiedCopy &= ~(square_mask);

			if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
				total += 100;
			} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
				total += 50;
			}
			
			// If each square doesn't contain a black piece, boost the score for mobility  			
			if (!(Config::ENABLE_CHEAP_QUEEN_MOBILITY || g_eval_light) && !(occupied_black & square_mask)){

				uint64_t diag_pieces = BB_DIAG_MASKS[r] & occupied;
				uint64_t rank_pieces = BB_RANK_MASKS[r] & occupied;
				uint64_t file_pieces = BB_FILE_MASKS[r] & occupied;

				bool attacked_by_lower_value_piece = (BB_PAWN_ATTACKS[colour][r] & pawns & occupied_white) ||
													 (BB_KNIGHT_ATTACKS[r] & knights & occupied_white) ||
													 (BB_DIAG_ATTACKS[r][diag_pieces] & bishops & occupied_white) ||
													 (BB_RANK_ATTACKS[r][rank_pieces] & rooks & occupied_white) ||
     												 (BB_FILE_ATTACKS[r][file_pieces] & rooks & occupied_white);

				if (!attacked_by_lower_value_piece) {

					total += 5;

					if (!(occupied & square_mask)){

						uint64_t simulatedOccupied = (occupied & ~BB_SQUARES[square]) & ~BB_SQUARES[r]; // Remove piece from both square and r
						simulatedOccupied |= BB_SQUARES[r]; // Place piece at r

						uint64_t secondAttackMask = BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & simulatedOccupied] | BB_RANK_ATTACKS[r][BB_RANK_MASKS[r] & simulatedOccupied] | BB_FILE_ATTACKS[r][BB_FILE_MASKS[r] & simulatedOccupied];
						//uint64_t secondAttackMask = attacks_mask(colour,simulatedOccupied,r,QUEEN);
						uint64_t bb_second = secondAttackMask;
						while (bb_second) {
				
							// Get the position of the least significant set bit of the mask
							
							uint8_t secondary = __builtin_ctzll(bb_second);
							
								
							uint64_t second_sq = BB_SQUARES[secondary];
							// If each square doesn't contain a white piece, boost the score for mobility							
							if (!(simulatedOccupied & second_sq)){
								total += 5;
								
								if ((second_sq & BB_RANK_1) != 0 || (second_sq & BB_RANK_2) != 0) {
									total += 5;
								}
							}
							bb_second &= bb_second - 1;		
						}
					}
				}
			}
						
			bb &= bb - 1; 
		}
		
		/* handle_batteries_for_pressure_and_support_tables(square, QUEEN, pieceAttackMask, colour); */

		// Cheap mobility: scale the popcount of reachable non-own squares (skips the per-square attacker test + 2nd-order scan)
		if ((Config::ENABLE_CHEAP_QUEEN_MOBILITY || g_eval_light)){
			total += Config::CHEAP_QUEEN_MOB_EG * __builtin_popcountll(pieceAttackMask & ~occupied_black);
		}

		// Create an attack mask that consists of the attack on non-black pieces that would occur behind the blocking piece
		uint64_t xRayMask = (~pieceAttackMask & attacks_mask(colour,occupiedCopy,square,QUEEN)) & ~occupied_black;
		
		// Loop through the attacks mask
		r = 0;
		bb = xRayMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									

			// Get the x and y coordinates for the given square
			y = r >> 3;
			x = r & 7;
			
			// Subtract a reduced score for square attacks behind a piece
			total += attackingLayer[1][x][y] >> 1;
			
			// If a white piece exists behind the blockers, subtract a reduced piece value
			uint8_t xRayPieceType = pieceTypeLookUp[r]; 
			if (xRayPieceType != 0){
				total += values[xRayPieceType] >> 6;
			}
			bb &= bb - 1;
		}
    }
	// Bound the endgame accumulator; the queen has no midgame clamp twin.
	if (Config::EG_CLAMP_QUEEN){
		total = colour ? std::max(total, -Config::EG_CLAMP_QUEEN)
		               : std::min(total,  Config::EG_CLAMP_QUEEN);
	}
	return total;
}

inline int evaluate_kings_endgame(uint8_t square, uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	// Initialize the evaluation
    int total = 0;
	
	bool colour = bool(occupied_white & (BB_SQUARES[square]));     

	// Acquire the x and y coordinates of the given square
    uint8_t y = square >> 3;	
    uint8_t x = square & 7;
        
	// If the piece is white (add negative values for evaluation)
    if (colour) {
		
		// First subtract the piece value and increment the global white piece value
        total -= values[KING];		
        whitePieceVal += values[KING];

		// Add the placement layer for the given piece at that square
		total -= whitePlacementLayer[KING - 1][x][y];

		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_KING_ATTACKS[square];
		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									
			uint64_t square_mask = BB_SQUARES[r];
			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & (BB_SQUARES[r]) & ~kings){
				update_pressure_and_support_tables(r, KING, 0, colour, bool(occupied_white & (BB_SQUARES[r])));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;

			if (!Config::ENABLE_PASSER_V2) {  // v2: king-vs-passer owned solely by passer_realizability_delta (pillar 2)
				if (!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
					total -= 150;
				} else if(!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
					total -= 125;
				}
			}
			
			// Subtract the score based on the attack of the opposing position and defense of white's own position
            total -= attackingLayer[0][x][y];
			total -= attackingLayer[1][x][y] >> 1;			
			
			bb &= bb - 1;   	
		}
				
	// Else the piece is black (positive values for evaluation)
    }else{
		
		// First subtract the piece value and increment the global white piece value
        total += values[KING];
		blackPieceVal += values[KING];

		total += blackPlacementLayer[KING - 1][x][y];
		/*
			In this section, the scores for piece attacks are acquired
		*/
		
		// Acquire the attacks mask for the current piece and make a copy of the occupied mask
		uint64_t pieceAttackMask = BB_KING_ATTACKS[square];
        		
		// Loop through the attacks mask
		uint8_t r = 0;
		uint64_t bb = pieceAttackMask;
		while (bb) {
			// Get the position of the least significant set bit of the mask
			r = __builtin_ctzll(bb);									
			uint64_t square_mask = BB_SQUARES[r];

			attack_bitmasks[r] |= BB_SQUARES[square];

			/* if (occupied & (BB_SQUARES[r]) & ~kings){
				update_pressure_and_support_tables(r, KING, 0, colour, bool(occupied_white & (BB_SQUARES[r])));
			} */

			// Get the x and y coordinates for the given square
			y = r >> 3;
            x = r & 7;

			if (!Config::ENABLE_PASSER_V2) {  // v2: king-vs-passer owned solely by passer_realizability_delta (pillar 2)
				if (!Config::ENABLE_PASSER_V3 && (square_mask & black_passed_pawns)){
					total += 150;
				} else if(!Config::ENABLE_PASSER_V3 && (square_mask & white_passed_pawns)){
					total += 125;
				}
			}
			
			// Subtract the score based on the attack of the opposing position and defense of black's own position
            total += attackingLayer[1][x][y];
			total += attackingLayer[0][x][y] >> 1;
					
			bb &= bb - 1; 
		}
	}
	//std::cout << "Total: " << total << " Type: " << int(piece_type) << " Colour: " << bool(colour) << " x: " << (int)(square & 7) << " y: " << (int)(square >> 3) << std::endl;
	return total;
}


inline uint64_t latent_support_mask_left(int square, bool is_white) {
    return latent_support_left_table[is_white][square];
}

inline uint64_t latent_support_mask_right(int square, bool is_white) {
    return latent_support_right_table[is_white][square];
}


inline void update_global_central_scores(int base_increment, uint64_t square_mask){
	if (square_mask & central_squares){
		// Default path uses the exact original arithmetic (no division); the /100 runs only when the
		// center knob is tuned off-default (and only at central-square sites — low frequency).
		central_score += (Config::CENTER_INNER_MULT == 200) ? (base_increment * 2) : (base_increment * Config::CENTER_INNER_MULT / 100);
	}else if(square_mask & extended_central_squares){
		central_score += (Config::CENTER_OUTER_MULT == 150) ? ((base_increment * 3) / 2) : (base_increment * Config::CENTER_OUTER_MULT / 100);
	}
}

inline void update_pressure_and_support_tables(uint8_t current_square, uint8_t attacking_piece_type, uint8_t decrement, bool attacking_piece_colour, bool current_piece_colour){
	
	if (attacking_piece_colour){
		if (current_piece_colour){
			support_white[current_square] += support_weights[attacking_piece_type][pieceTypeLookUp[current_square]] - decrement;
			num_supporters[current_square] += 1;
		} else {
			pressure_white[current_square] += pressure_weights[attacking_piece_type][pieceTypeLookUp[current_square]] - decrement;
			num_attackers[current_square] += 1;
		}
	} else {
		if (current_piece_colour){
			pressure_black[current_square] += pressure_weights[attacking_piece_type][pieceTypeLookUp[current_square]] - decrement;
			num_attackers[current_square] += 1;			
		} else {
			support_black[current_square] += support_weights[attacking_piece_type][pieceTypeLookUp[current_square]] - decrement;
			num_supporters[current_square] += 1;
		}
	}		
}

inline void handle_batteries_for_pressure_and_support_tables(uint8_t attacking_piece_square, uint8_t attacking_piece_type, uint64_t prev_attack_mask, bool attacking_piece_colour){

	uint64_t file_and_rank_attacks = 0;
	uint64_t diagonal_attacks = 0;	
	uint64_t removal_set = 0;
	uint64_t current_colour_mask = attacking_piece_colour ? occupied_white
                         : occupied_black;
	
	while(true){
		if (attacking_piece_type == 5){

			diagonal_attacks = (~diagonal_attacks) & BB_DIAG_ATTACKS[attacking_piece_square][BB_DIAG_MASKS[attacking_piece_square] & (occupied & ~removal_set)];
			file_and_rank_attacks = (~file_and_rank_attacks) & (BB_RANK_ATTACKS[attacking_piece_square][BB_RANK_MASKS[attacking_piece_square] & (occupied & ~removal_set)] |
									BB_FILE_ATTACKS[attacking_piece_square][BB_FILE_MASKS[attacking_piece_square] & (occupied & ~removal_set)]);

			// Determine blockers: same-color bishops or queens on the diagonal
			uint64_t same_colour_diagonal_sliders = diagonal_attacks & (bishops | queens) & current_colour_mask & ~removal_set;
			uint64_t same_colour_file_and_rank_sliders = file_and_rank_attacks & (rooks | queens) & current_colour_mask & ~removal_set;
			
			if ((same_colour_diagonal_sliders | same_colour_file_and_rank_sliders) == 0) {
				break;
			}

			// Add them to the removal set
			removal_set |= (same_colour_diagonal_sliders | same_colour_file_and_rank_sliders);

			loop_and_update((diagonal_attacks | file_and_rank_attacks) & (occupied & ~removal_set) & (~prev_attack_mask), attacking_piece_type, attacking_piece_colour, 0);

		} else if (attacking_piece_type == 4){
			file_and_rank_attacks = (~file_and_rank_attacks) & (BB_RANK_ATTACKS[attacking_piece_square][BB_RANK_MASKS[attacking_piece_square] & (occupied & ~removal_set)] |
									BB_FILE_ATTACKS[attacking_piece_square][BB_FILE_MASKS[attacking_piece_square] & (occupied & ~removal_set)]);

			// Determine blockers: same-color bishops or queens on the diagonal
			uint64_t same_colour_file_and_rank_sliders = file_and_rank_attacks & (rooks | queens) & current_colour_mask & ~removal_set;
			
			if (same_colour_file_and_rank_sliders == 0) {
				break;
			}

			// Add them to the removal set
			removal_set |= same_colour_file_and_rank_sliders;

			loop_and_update(file_and_rank_attacks & (occupied & ~removal_set) & (~prev_attack_mask), attacking_piece_type, attacking_piece_colour, 5);
				
		} else if (attacking_piece_type == 3){
			diagonal_attacks = (~diagonal_attacks) & BB_DIAG_ATTACKS[attacking_piece_square][BB_DIAG_MASKS[attacking_piece_square] & (occupied & ~removal_set)];

			// Determine blockers: same-color bishops or queens on the diagonal
			uint64_t same_colour_diagonal_sliders = diagonal_attacks & (bishops | queens) & current_colour_mask & ~removal_set;
			
			if (same_colour_diagonal_sliders == 0) {
				break;
			}

			// Add them to the removal set
			removal_set |= same_colour_diagonal_sliders;

			loop_and_update(diagonal_attacks & (occupied & ~removal_set) & (~prev_attack_mask), attacking_piece_type, attacking_piece_colour, 5);			
		}
	}	
}

inline void loop_and_update(uint64_t bb, uint8_t attacking_piece_type, bool attacking_piece_colour, int decrement) {
    uint8_t r = 0;
	while (bb) {
        r = __builtin_ctzll(bb);
        update_pressure_and_support_tables(r, attacking_piece_type, decrement, attacking_piece_colour, bool(occupied_white & (BB_SQUARES[r])));
        bb &= bb - 1;
    }
}

inline void adjust_pressure_and_support_tables_for_pins(uint64_t bb){

	while (bb) {
        uint8_t current_square = __builtin_ctzll(bb);
    	bb &= bb - 1;
		
		bool current_square_colour = bool(occupied_white & (BB_SQUARES[current_square])); 
		uint8_t current_square_piece = pieceTypeLookUp[current_square];
		
		uint64_t currentSidePieces = current_square_colour ? occupied_white : occupied_black;
		uint64_t opposingPieces = current_square_colour ? occupied_black : occupied_white;
		
		// Acquire the masks of the pieces on the same rank, file and diagonal as the given square
		uint64_t rank_pieces = BB_RANK_MASKS[current_square] & occupied;
		uint64_t file_pieces = BB_FILE_MASKS[current_square] & occupied;
		uint64_t diag_pieces = BB_DIAG_MASKS[current_square] & occupied;

		// Acquire all attack masks for each piece type
		uint64_t attackers = (
			(BB_RANK_ATTACKS[current_square][rank_pieces] & (queens | rooks)) |
			(BB_FILE_ATTACKS[current_square][file_pieces] & (queens | rooks)) |
			(BB_DIAG_ATTACKS[current_square][diag_pieces] & (queens | bishops))
		);

		// Perform a bitwise and with the opposing pieces 
		uint64_t sliding_attackers_mask = attackers & opposingPieces;
		uint64_t sliding_attackers = sliding_attackers_mask & (queens | rooks | bishops);

		uint8_t sliding_attacker = 0;
		uint8_t target = 0;

		int decrement = 0;
		int pressure_increase = 0;

		while (sliding_attackers) {
			sliding_attacker = __builtin_ctzll(sliding_attackers);
			sliding_attackers &= sliding_attackers - 1;

			uint8_t pinning_piece_type = pieceTypeLookUp[sliding_attacker];
			uint64_t attacked_pieces_behind_target = ~(BB_SQUARES[current_square]) & attacks_mask(!current_square_colour,occupied & ~(BB_SQUARES[current_square]),sliding_attacker ,pinning_piece_type) & currentSidePieces;
			//std::cout << "Pinned: " << (int)current_square << " Pinner " << int(sliding_attacker) << " attacked_pieces_behind_target: " << attacked_pieces_behind_target <<" | " <<  sliding_attackers_mask << std::endl;
			while (attacked_pieces_behind_target) {
				target = __builtin_ctzll(attacked_pieces_behind_target);
				attacked_pieces_behind_target &= attacked_pieces_behind_target - 1;

				uint8_t pinned_to_piece_type = pieceTypeLookUp[target];		

				if (pinned_to_piece_type == 6){
					decrement += decrement_lookup[pinned_to_piece_type];
					pressure_increase += pressure_increase_lookup[pinned_to_piece_type];
					continue;
				}
				
				int new_pressure = pressure_weights[pinning_piece_type][pinned_to_piece_type];
				int pressure = current_square_colour ? pressure_black[target] + new_pressure: pressure_white[target] + new_pressure;
				int support = current_square_colour ? support_white[target] : support_black[target];
				bool high_pressure = pressure >= support;
				
				if (high_pressure){
					decrement += decrement_lookup[pinned_to_piece_type];
					pressure_increase += pressure_increase_lookup[pinned_to_piece_type];
				}
				//std::cout << "Pinned: " << (int)current_square << " Pinner " << int(sliding_attacker) << " target: " << (int)target << " Decrement: " << decrement << " P_increase: " << pressure_increase << std::endl;
			}
		}

		if (current_square_colour){
			pressure_black[current_square] += pressure_increase;
		} else {
			pressure_white[current_square] += pressure_increase;
		}	

		uint64_t current_piece_attacks = attacks_mask(current_square_colour,occupied,current_square,current_square_piece) & occupied;
		uint8_t attacked_square = 0;
		while (current_piece_attacks) {
			attacked_square = __builtin_ctzll(current_piece_attacks);
			current_piece_attacks &= current_piece_attacks - 1;

			uint8_t attacked_piece_type = pieceTypeLookUp[attacked_square];

			if (current_square_colour){
				if ((occupied_white & (BB_SQUARES[attacked_square])) != 0){
					support_white[attacked_square] += std::min(support_weights[current_square_piece][attacked_piece_type], decrement);				
				} else {
					pressure_white[attacked_square] += std::min(pressure_weights[current_square_piece][attacked_piece_type], decrement);
				}
			} else {
				if ((occupied_white & (BB_SQUARES[attacked_square])) != 0){
					pressure_black[attacked_square] += std::min(pressure_weights[current_square_piece][attacked_piece_type], decrement);	
				} else {
					support_black[attacked_square] += std::min(support_weights[current_square_piece][attacked_piece_type], decrement);
				}
			}	
		}
	}
}

// Mate-drive (king->enemy-king proximity + drive-to-edge) is scaled by the winner's MATERIAL margin:
// no drive below ~1.5 pawns, full by ~a rook. Material is the reliable winning signal (the positional
// total is inflated and must not gate its own amplifier); a defending queen zeroes it.
constexpr int MATE_DRIVE_LO = 1500;
constexpr int MATE_DRIVE_HI = 5000;

// Per-passer king-race realizability, extracted from advanced_endgame_eval's passer block so it can
// also run in the midgame (gated ENABLE_PASSER_KRACE_MG). Returns the net Black-positive delta: an
// enemy king far from / own king near the promotion square, and an unstoppable (king-can't-catch)
// passer, RAISE the danger; scaled by advancement (getPPIncrement) and both kings' separation. Every
// term favours the passer's owner (no defender credit). Logic mirrors the in-AE block verbatim.
inline int passer_realizability_delta(bool turn){
	uint8_t whiteKingSquare = __builtin_ctzll(occupied_white & kings);
	uint8_t blackKingSquare = __builtin_ctzll(occupied_black & kings);
	uint64_t firstHalf  = BB_RANK_1 | BB_RANK_2 | BB_RANK_3 | BB_RANK_4;
	uint64_t secondHalf = BB_RANK_5 | BB_RANK_6 | BB_RANK_7 | BB_RANK_8;
	int blackKing_pawnSeparation = 0, whiteKing_pawnSeparation = 0, kingDist = 0, pawnDist = 0;
	bool kingCanCatch;
	int ppIncrement = 0, blockModifier = 0, passedBonus = 0;
	uint64_t dummy;
	int delta = 0;
	uint8_t r = 0;
	uint64_t bb = firstHalf & occupied_black & pawns;
	while (bb) {
		r = __builtin_ctzll(bb);
		uint8_t file = r & 7;
		uint8_t rank = r >> 3;
		uint8_t promotionSquare = file;
		blackKing_pawnSeparation = square_distance(r, blackKingSquare);
		whiteKing_pawnSeparation = square_distance(r, whiteKingSquare);
		ppIncrement = getPPIncrement(false, (occupied_white & pawns), 100, file, rank, occupied_white, occupied_black, dummy, dummy);
		kingDist = square_distance(whiteKingSquare, promotionSquare);
		pawnDist = rank;
		kingCanCatch = (turn) ? (kingDist <= pawnDist + 1) : (kingDist <= pawnDist);
		blockModifier = 0;
		if (!kingCanCatch) { blockModifier = ppIncrement >> 1; }
		else { int diff = (turn) ? (pawnDist + 1 - kingDist) : (pawnDist - kingDist); blockModifier = -diff * (ppIncrement >> 2); }
		passedBonus = ((((7 - rank) * (ppIncrement + blockModifier)) >> 4) * Config::PASSER_KRACE_MAG) / 100;
		delta += (7 - blackKing_pawnSeparation) * passedBonus;
		delta += whiteKing_pawnSeparation * passedBonus;
		bb &= bb - 1;
	}
	r = 0;
	bb = secondHalf & occupied_white & pawns;
	while (bb) {
		r = __builtin_ctzll(bb);
		uint8_t file = r & 7;
		uint8_t rank = r >> 3;
		uint8_t promotionSquare = 56 + file;
		blackKing_pawnSeparation = square_distance(r, blackKingSquare);
		whiteKing_pawnSeparation = square_distance(r, whiteKingSquare);
		ppIncrement = getPPIncrement(true, (occupied_black & pawns), 100, file, rank, occupied_black, occupied_white, dummy, dummy);
		kingDist = square_distance(blackKingSquare, promotionSquare);
		pawnDist = 7 - rank;
		kingCanCatch = (!turn) ? (kingDist <= pawnDist + 1) : (kingDist <= pawnDist);
		blockModifier = 0;
		if (!kingCanCatch) { blockModifier = ppIncrement >> 1; }
		else { int diff = (turn) ? (pawnDist + 1 - kingDist) : (pawnDist - kingDist); blockModifier = -diff * (ppIncrement >> 2); }
		passedBonus = (((rank * (ppIncrement + blockModifier)) >> 4) * Config::PASSER_KRACE_MAG) / 100;
		delta -= blackKing_pawnSeparation * passedBonus;
		delta -= (7 - whiteKing_pawnSeparation) * passedBonus;
		bb &= bb - 1;
	}
	return delta;
}

/* One passer's king-race magnitude, owner-oriented POSITIVE (the amount favouring the passer's owner). Same
 * math as passer_realizability_delta but for a single passer square, so evaluate_passers() can add it
 * soft-gated by R (× max(R, R_FLOOR) / 256) rather than as an ungated aggregate. The caller applies the
 * Black-positive sign. */
inline int passer_king_race_one(int sq, bool white, bool turn) {
	uint8_t whiteKingSquare = __builtin_ctzll(occupied_white & kings);
	uint8_t blackKingSquare = __builtin_ctzll(occupied_black & kings);
	uint8_t file = sq & 7;
	uint8_t rank = sq >> 3;
	int bkSep = square_distance(sq, blackKingSquare);
	int wkSep = square_distance(sq, whiteKingSquare);
	uint64_t dummy;
	if (!white) {
		int ppIncrement = getPPIncrement(false, (occupied_white & pawns), 100, file, rank, occupied_white, occupied_black, dummy, dummy);
		int kingDist = square_distance(whiteKingSquare, file); // black promotes on rank 0; promo square = file
		int pawnDist = rank;
		bool kingCanCatch = (turn) ? (kingDist <= pawnDist + 1) : (kingDist <= pawnDist);
		int blockModifier = kingCanCatch ? -((turn ? (pawnDist + 1 - kingDist) : (pawnDist - kingDist)) * (ppIncrement >> 2))
		                                 : (ppIncrement >> 1);
		int passedBonus = ((((7 - rank) * (ppIncrement + blockModifier)) >> 4) * Config::PASSER_KRACE_MAG) / 100;
		return (7 - bkSep) * passedBonus + wkSep * passedBonus;
	} else {
		int ppIncrement = getPPIncrement(true, (occupied_black & pawns), 100, file, rank, occupied_black, occupied_white, dummy, dummy);
		int kingDist = square_distance(blackKingSquare, 56 + file); // white promotes on rank 7
		int pawnDist = 7 - rank;
		bool kingCanCatch = (!turn) ? (kingDist <= pawnDist + 1) : (kingDist <= pawnDist);
		// Catcher is BLACK on this branch, so the tempo credit keys on `!turn`, matching kingCanCatch
		// above. It read `turn` -- the polarity belonging to the black-passer branch, where the catcher
		// is White -- so a White passer was docked a tempo penalty its mirrored Black passer escaped.
		// Measured on the pre-V3 twin of this code: Black's bonus came out exactly 4/3 of White's.
		int blockModifier = kingCanCatch ? -(((!turn) ? (pawnDist + 1 - kingDist) : (pawnDist - kingDist)) * (ppIncrement >> 2))
		                                 : (ppIncrement >> 1);
		int passedBonus = (((rank * (ppIncrement + blockModifier)) >> 4) * Config::PASSER_KRACE_MAG) / 100;
		return bkSep * passedBonus + (7 - wkSep) * passedBonus;
	}
}

inline int advanced_endgame_eval(int total, bool turn){
	//std::cout << total <<std::endl;
	// Acquire the square positions of each king
	uint8_t whiteKingSquare = __builtin_ctzll(occupied_white&kings);
	uint8_t blackKingSquare = __builtin_ctzll(occupied_black&kings);
	
	// Acquire the separation between the kings
	uint8_t kingSeparation = square_distance(whiteKingSquare,blackKingSquare);

	// Pre-drive total, for the optional material-scaled mate-drive (ENABLE_MATE_DRIVE_SCALE) below.
	int mate_drive_before = total;
	
	// Check if the black side has a 2000 point advantage or greater
	if (total > 2000){
		
		// Increment black side for having the black king closer to the white king
		total += (7-kingSeparation)*200;
					
		// Get the x and y coordinates for the white king
		uint8_t y = whiteKingSquare >> 3;
		uint8_t x = whiteKingSquare & 7;
		
		/*
			In this code section, lower white's score if it's king is closer to the board's edge
		*/
		if (x >= 4){
			if (y >= 4){
				total += (x + y) * 45;
			}else{
				total += (x + (7 - y)) * 45;
			}					
		} else{
			if (y >= 4){
				total += ((7 - x) + y) * 45;
			}else{
				total += ((7 - x) + (7 - y)) * 45;
			}					
		}
		
	// Check if the white side has a 2000 point advantage or greater	
	}else if (total < -2000){
		
		// Increment white side for having the white king closer to the black king
		total -= (7-kingSeparation)*200;
		
		// Get the x and y coordinates for the black king
		uint8_t y = blackKingSquare >> 3;
		uint8_t x = blackKingSquare & 7;
		
		/*
			In this code section, lower black's score if it's king is closer to the board's edge
		*/
		if (x >= 4){
			if (y >= 4){
				total -= (x + y) * 45;
			}else{
				total -= (x + (7 - y)) * 45;
			}					
		} else{
			if (y >= 4){
				total -= ((7 - x) + y) * 45;
			}else{
				total -= ((7 - x) + (7 - y)) * 45;
			}					
		}
	}

	// Optionally scale the mate-drive just added by the winner's MATERIAL margin (env-gated, default
	// off = byte-identical). A defending queen zeroes it; keeps real KX-K mates at full strength, stops
	// amplifying sharp/compensated leads where driving the king to the edge is not a mating plan.
	if (Config::ENABLE_MATE_DRIVE_SCALE && (mate_drive_before > 2000 || mate_drive_before < -2000)){
		int whiteMat = __builtin_popcountll(occupied_white & pawns)   * values[PAWN]
		             + __builtin_popcountll(occupied_white & knights) * values[KNIGHT]
		             + __builtin_popcountll(occupied_white & bishops) * values[BISHOP]
		             + __builtin_popcountll(occupied_white & rooks)   * values[ROOK]
		             + __builtin_popcountll(occupied_white & queens)  * values[QUEEN];
		int blackMat = __builtin_popcountll(occupied_black & pawns)   * values[PAWN]
		             + __builtin_popcountll(occupied_black & knights) * values[KNIGHT]
		             + __builtin_popcountll(occupied_black & bishops) * values[BISHOP]
		             + __builtin_popcountll(occupied_black & rooks)   * values[ROOK]
		             + __builtin_popcountll(occupied_black & queens)  * values[QUEEN];
		bool black_winning = (mate_drive_before > 2000);
		int margin = black_winning ? (blackMat - whiteMat) : (whiteMat - blackMat);
		bool defender_has_queen = black_winning ? bool(occupied_white & queens) : bool(occupied_black & queens);
		double drive_scale = defender_has_queen ? 0.0 :
			std::max(0.0, std::min(1.0, double(margin - MATE_DRIVE_LO) / double(MATE_DRIVE_HI - MATE_DRIVE_LO)));
		total = mate_drive_before + (int)((total - mate_drive_before) * drive_scale);
	}
	//std::cout<< "Inner " << total << std::endl;
	if (g_capture_eval_breakdown) g_ae_matedrive = total - mate_drive_before;
	int ae_passer_start = total;
	// When ENABLE_PASSER_KRACE_MG is on, the all-phases passer_realizability_delta() call in
	// placement_and_piece_eval covers this (at full weight in deep endgame), so skip the in-AE copy
	// to avoid double-counting. Default off -> this inline block runs as before (byte-identical).
	if (!Config::ENABLE_PASSER_KRACE_MG && !Config::ENABLE_PASSER_V2 && !Config::ENABLE_PASSER_V3) {
	// Create bitmasks for the first and second half of the board
	uint64_t firstHalf = BB_RANK_1 | BB_RANK_2 | BB_RANK_3 | BB_RANK_4;
	uint64_t secondHalf = BB_RANK_5 | BB_RANK_6 | BB_RANK_7 | BB_RANK_8;
	
	// Define variables for separation variables for each king and each coloured pawns and passed pawn bonuses
	int blackKing_pawnSeparation = 0;
	int whiteKing_pawnSeparation = 0;
	int kingDist = 0;
	int pawnDist = 0;

	bool kingCanCatch;
	
	int ppIncrement = 0;
	int blockModifier = 0;
	int passedBonus = 0;
	
	// Loop through the mask containing black pawns in the first half
	uint64_t dummy;

	uint8_t r = 0;
	uint64_t bb = firstHalf & occupied_black & pawns;
	//std::cout << total <<std::endl;
	while (bb) {
		
		// Get the position of the least significant set bit of the mask
		r = __builtin_ctzll(bb);	

		uint8_t file = r & 7;
		uint8_t rank = r >> 3;

		// Black promotes on rank 0; square index = file (since rank * 8 + file = 0 * 8 + file)
		uint8_t promotionSquare = file;

		// Find the distance between each king and the black pawn
		blackKing_pawnSeparation = square_distance(r,blackKingSquare);
		whiteKing_pawnSeparation = square_distance(r,whiteKingSquare);
		
		ppIncrement = getPPIncrement(false, (occupied_white & pawns), 100, file, rank, occupied_white, occupied_black,dummy,dummy);
		
		kingDist = square_distance(whiteKingSquare, promotionSquare);
		pawnDist = rank;

		kingCanCatch = (turn) ? (kingDist <= pawnDist + 1) : (kingDist <= pawnDist);

		// Defensive penalty for not being able to catch enemy pawn
		blockModifier = 0;
		if (!kingCanCatch) {
			blockModifier = ppIncrement >> 1; // can't stop it, big problem
		} else {
			int diff = (turn) ? (pawnDist + 1 - kingDist) : (pawnDist - kingDist);
			blockModifier = -diff * (ppIncrement >> 2); // the closer we are, the better
		}

		passedBonus = ((((7 - rank) * (ppIncrement + blockModifier)) >> 4) * Config::PASSER_KRACE_MAG) / 100;

		total += (7 - blackKing_pawnSeparation) * passedBonus;
		//std::cout << total << " | " << ppIncrement << " | " << passedBonus << " | "<< blockModifier << " | " << int(r) <<std::endl;
		total += whiteKing_pawnSeparation * passedBonus;
		//std::cout << total <<std::endl;	
		bb &= bb - 1;
	}
	//std::cout << total <<std::endl;	
	// Loop through the mask containing white pawns in the second half
	r = 0;
	bb = secondHalf & occupied_white & pawns;
	while (bb) {
		
		// Get the position of the least significant set bit of the mask
		r = __builtin_ctzll(bb);	
		
		uint8_t file = r & 7;
		uint8_t rank = r >> 3;

		// White promotes on rank 7; square index = 56 + file = 7 * 8 + file
		uint8_t promotionSquare = 56 + file;
		
		// Find the distance between each king and the white pawns
		blackKing_pawnSeparation = square_distance(r,blackKingSquare);
		whiteKing_pawnSeparation = square_distance(r,whiteKingSquare);
		
		ppIncrement = getPPIncrement(true, (occupied_black & pawns), 100, file, rank, occupied_black, occupied_white,dummy,dummy);
		
		kingDist = square_distance(blackKingSquare, promotionSquare);

		pawnDist = 7 - rank;
		kingCanCatch = (!turn) ? (kingDist <= pawnDist + 1) : (kingDist <= pawnDist);

		// Defensive penalty for not being able to catch enemy pawn
		blockModifier = 0;
		if (!kingCanCatch) {
			blockModifier = ppIncrement >> 1; // can't stop it, big problem
		} else {
			// The catcher here is BLACK, so the tempo credit keys on `!turn` -- matching kingCanCatch
			// directly above. It previously read `turn`, the polarity used by the black-pawn loop where
			// the catcher is White, which docked White's passer a tempo its mirrored Black passer kept
			// and made Black's bonus exactly 4/3 of White's on ranks 5-8 (measured 1.32/1.31/1.33 at
			// b5/c6/d7). Colour-antisymmetry violation, not a tuning choice.
			int diff = (!turn) ? (pawnDist + 1 - kingDist) : (pawnDist - kingDist);
			blockModifier = -diff * (ppIncrement >> 2); // the closer we are, the better
		}
		
		passedBonus = (((rank * (ppIncrement + blockModifier)) >> 4) * Config::PASSER_KRACE_MAG) / 100;

		total -= blackKing_pawnSeparation * passedBonus;
		//std::cout << total << " | " << ppIncrement << " | " << passedBonus << " | "<< blockModifier << " | " << blackKing_pawnSeparation << " | " << int(r) <<std::endl;
		total -= (7 - whiteKing_pawnSeparation) * passedBonus;
		//std::cout << total <<std::endl;
		bb &= bb - 1;
	}
	}
	//std::cout <<"Inner2 "<< total <<std::endl;
	if (g_capture_eval_breakdown) g_ae_passer = total - ae_passer_start;
	return total;

}



/*
	Attack-unit king danger for ONE king (the side whose king is `white_king`). Accumulates enemy
	pressure on the king's 2-ring as ATTACK UNITS, then maps them through the precomputed non-linear
	ks_safety_table (danger = clamp(units)^2 / KS_DIVISOR) so two attackers are worth far more than
	twice one. Reuses attack_bitmasks (per-square OR-mask of all attackers, already populated by the
	per-piece eval loops) to derive the enemy attacker SET over the zone with no fresh attack generation.

	Components (this build): attacker-set-by-type, attacked-zone-square count, weak (undefended attacked)
	squares, defender count (subtract), pawn shield (subtract), open/semi-open files, enemy pawn storm,
	and SAFE CHECKS. Optional wider zone (KS_ZONE2) and a per-king dynamic magnitude (KS_DYN) scaling the
	danger by its attack-signature co-occurrence. Battery (KS_BATTERY) recovers rear x-ray sliders (below).
*/
inline int mod_gain(int k1, int sig1, int sh1, int k2, int sig2, int sh2);  // defined below; used for KS_DYN

// ── square_control primitive (2026-08-12, KS step 1) ────────────────────────────────────────────────
// Least-valuable-attacker ordinal for the pieces in `mask` on one square (1=pawn .. 6=king, 99=none). Uses
// piece TYPE only (colour-blind), NEVER a square value — a capgains colour bug came from square-order tie-
// breaks, so this must key on type to stay colour-symmetric. Reads the file-scope piece bitboards.
static inline int ks_lva(uint64_t mask){
	if (mask & pawns)   return 1;
	if (mask & knights) return 2;
	if (mask & bishops) return 3;
	if (mask & rooks)   return 4;
	if (mask & queens)  return 5;
	if (mask & kings)   return 6;
	return 99;
}
// Value-aware "does the ATTACKER break through square s" — the square_control verdict that replaces the raw
// popcount contest (`#attackers > #defenders`). The attacker controls the square iff it is undefended, OR its
// cheapest attacker is strictly cheaper than the cheapest defender (wins the exchange — and a pawn beating a
// piece-only guard is pawn-exclusion for free; a queen bearing on a pawn-guarded square does NOT break through),
// OR it is attacked twice with at most one defender (attackedBy2 overwhelm). Cheap: a few AND + popcount, NO
// SEE simulation. Colour-blind (type-only). This is the honest-inputs upgrade for weak/defaware/check_safe.
static inline bool ks_sqc_breaks(uint64_t am, uint64_t dm){
	if (!am) return false;
	if (!dm) return true;
	if (ks_lva(am) < ks_lva(dm)) return true;
	if (__builtin_popcountll(am) >= 2 && __builtin_popcountll(dm) <= 1) return true;
	return false;
}
inline int king_safety_danger(uint8_t king_square, bool white_king, bool defensive){
	// Clamp the ring center in from the edge (C) only for an UNDER-sheltered king: a well-castled king with its
	// own pawns still in the ring is genuinely safe and the wider clamped ring would wake false danger (sign
	// flips). Gate on the own-pawn count in the raw ring-1 <= KS_CLAMP_SHELTER, so exposed corners (FEN-1 h1)
	// clamp while a 2-3 pawn shelter does not.
	uint64_t own_here  = white_king ? occupied_white : occupied_black;
	bool use_clamp = Config::ENABLE_KS_ZONE_CLAMP
	              && __builtin_popcountll(pawns & own_here & BB_KING_ATTACKS[king_square]) <= Config::KS_CLAMP_SHELTER;
	uint64_t zone      = use_clamp
	                   ? (white_king ? white_king_ks_zone_clamped[king_square] : black_king_ks_zone_clamped[king_square])
	                   : (white_king ? white_king_ks_zone[king_square]         : black_king_ks_zone[king_square]);
	uint64_t enemy     = white_king ? occupied_black : occupied_white;
	uint64_t own        = white_king ? occupied_white : occupied_black;
	uint64_t own_pawns = pawns & own;
	// Pin awareness (KS_PIN_MODE, 2026-08-12 detector upgrade): a defender pinned to its OWN king cannot leave
	// the pin ray to actually cover a zone square, so it is NOT a real defender. Exclude own-king-pinned pieces
	// from the defender masks -> a genuinely-attacked king whose defence is pinned reads HIGHER units (this
	// closes part of the measured detection gap, where SF18 sees danger but our defender count masks it). A real
	// detection capability, not a reweight. slider_blockers loops over snipers only (cheap). 0 = OFF = byte-id.
	uint64_t own_pinned = Config::KS_PIN_MODE
	                    ? slider_blockers(king_square, queens | rooks, queens | bishops, enemy, own, occupied)
	                    : 0ULL;
	// Optionally widen the zone to the full king 2-ring so attackers staging one square further out are
	// still detected (the narrow ring1+one-rank zone reads 0 when real pieces sit in the second ring).
	if (Config::KS_ZONE2) zone |= king_ring2[king_square];

	// Pinned-ATTACKER clipping (KS_PIN_ATT): an enemy piece absolutely pinned to its OWN king cannot
	// deliver an attack off the pin line, so crediting it for zone squares away from that line is phantom
	// offense. SF clips the same way at generation (`b &= LineBB[ksq][s]`), and `ray()` is our equivalent of
	// LineBB -- the FULL line through both squares, so attacks ALONG the pin (including legal checks) are
	// kept and only the off-ray ones are dropped. Pawns are excluded, matching SF, whose pawn attacks come
	// unclipped from the pawn hash. Removes credit only. 0 = OFF = pinatt_n stays 0 => byte-identical.
	uint64_t pinatt_bit[8]; uint64_t pinatt_line[8]; int pinatt_n = 0; uint64_t pinatt_any = 0;
	if (Config::KS_PIN_ATT && (kings & enemy)) {
		uint8_t eksq = (uint8_t)__builtin_ctzll(kings & enemy);
		uint64_t ep = slider_blockers(eksq, queens | rooks, queens | bishops, own, enemy, occupied) & ~pawns;
		while (ep && pinatt_n < 8) {
			uint8_t p = __builtin_ctzll(ep); ep &= ep - 1;
			pinatt_bit[pinatt_n]  = BB_SQUARES[p];
			pinatt_line[pinatt_n] = ray(eksq, p);
			pinatt_any |= BB_SQUARES[p];
			++pinatt_n;
		}
	}

	// Uncontestable-square pruning (KS_SQPRUNE_MODE): a zone square an enemy piece merely TOUCHES is charged
	// as danger today no matter how unbreakable its defence is, which is the quiet-position over-read. Modes
	// 1-2 use SF11's rule (a square defended twice by the king's own pawns carries no danger); modes 3-4 use
	// our own value-aware square-control verdict inside the scan loop below and need no mask. Guard the
	// diagonal shifts by masking the PAWNS before the shift: <<7/>>9 lose a file, <<9/>>7 gain one, so the
	// edge file must be dropped first or the attack wraps onto the opposite side.
	uint64_t dbl_pawn_def = 0;
	if (Config::KS_SQPRUNE_MODE == 1 || Config::KS_SQPRUNE_MODE == 2) {
		uint64_t pl = white_king ? ((own_pawns & ~BB_FILES[0]) << 7) : ((own_pawns & ~BB_FILES[7]) >> 7);
		uint64_t pr = white_king ? ((own_pawns & ~BB_FILES[7]) << 9) : ((own_pawns & ~BB_FILES[0]) >> 9);
		dbl_pawn_def = pl & pr;
		if (Config::KS_SQPRUNE_MODE == 1) zone &= ~dbl_pawn_def;   // SF11 reference: drop them from the whole zone
	}

	// ── Battery x-ray feeder (KS_BATTERY) ──────────────────────────────────────────────────────────────
	// A doubled slider whose ray to the king zone is blocked by a FRIENDLY (attacker-side) slider of matching
	// motion type is a real attacker the occupancy-blocked attack_bitmasks misses (the rear rook of a b-file
	// battery reads as 0). Recover it as a LOCAL footprint overlay so attackers_sq, weak, contested AND the
	// defaware swap all price it as a first-class attacker -- adding it to attackers_sq ALONE nets 0 under the
	// shipped KS_DEFAWARE_MODE=1 (its zone footprint is 0, so it is skipped in `daware` while `legacy_att`
	// still counts it). Type-only geometry (no colour-conditional shifts), commutative ORs. Gated: default
	// KS_BATTERY=0 => batt_n stays 0 => every consumer below is byte-identical.
	uint64_t batt_xray[8]; uint8_t batt_sq[8]; int batt_n = 0;
	if (Config::KS_BATTERY && zone) {
		uint64_t occ = occupied;
		uint64_t enemy_line = enemy & (rooks | queens);    // orthogonal (file/rank) battery rears
		uint64_t enemy_diag = enemy & (bishops | queens);  // diagonal (Q+B) battery rears
		uint64_t cand = enemy_line;
		while (cand && batt_n < 8) {
			uint8_t r = __builtin_ctzll(cand); cand &= cand - 1;
			uint64_t real = BB_RANK_ATTACKS[r][BB_RANK_MASKS[r] & occ]
			              | BB_FILE_ATTACKS[r][BB_FILE_MASKS[r] & occ];
			if (real & zone) continue;                     // already a DIRECT zone attacker => in attackers_sq
			uint64_t fronts = real & enemy_line;           // its first blocker(s) that are attacker-side R/Q
			if (!fronts) continue;
			uint64_t xray = BB_RANK_ATTACKS[r][BB_RANK_MASKS[r] & (occ ^ fronts)]
			              | BB_FILE_ATTACKS[r][BB_FILE_MASKS[r] & (occ ^ fronts)];
			uint64_t revealed = (xray & ~real) & zone;     // NEW zone squares seen only past the battery front
			if (revealed) { batt_xray[batt_n] = revealed; batt_sq[batt_n] = r; ++batt_n; }
		}
		cand = enemy_diag;
		while (cand && batt_n < 8) {
			uint8_t r = __builtin_ctzll(cand); cand &= cand - 1;
			uint64_t real = BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & occ];
			if (real & zone) continue;
			uint64_t fronts = real & enemy_diag;
			if (!fronts) continue;
			uint64_t xray = BB_DIAG_ATTACKS[r][BB_DIAG_MASKS[r] & (occ ^ fronts)];
			uint64_t revealed = (xray & ~real) & zone;
			if (revealed) { batt_xray[batt_n] = revealed; batt_sq[batt_n] = r; ++batt_n; }
		}
	}

	// Enemy attacker SET over the zone + own defender SET (the attacker-vs-defender balance detector) +
	// count of zone squares the enemy attacks (additive pressure). attack_bitmasks[s] is the OR-mask of
	// all pieces attacking s; intersect with each side to split attackers from defenders.
	uint64_t attackers_sq = 0;
	uint64_t defenders_sq = 0;
	int attacked_zone_squares = 0;
	int attacked_zone_grade = 0;   // contest-graded proximity count (KS_SQPRUNE_MODE 4), in KS_SQ_GRADE_UNIT-ths of a square
	int king_adj_attacks = 0;      // attack instances on squares the king itself defends (KS_ADJACENCY)
	int weak_squares = 0;
	int weak_val_sum = 0;   // value-coupled weak count (KS_WEAK_VAL_MODE): each weak square weighted by its heaviest attacker
	int overload_sum = 0;   // per-square sum of max(0, #attackers - #defenders): the discriminative breakthrough signal
	int breakthrough_sq = 0;  // DIAGNOSTIC: count of zone squares where attackers > defenders (per-square breakthrough)
	uint64_t contested_zone = 0;  // bitmask of zone squares where enemy attackers > own defenders (for KS_DEFAWARE_MODE)
	uint64_t z = zone;
	while (z) {
		uint8_t s = __builtin_ctzll(z);
		z &= z - 1;
		uint64_t bm = attack_bitmasks[s];
		uint64_t am = bm & enemy;  // enemy pieces attacking this zone square
		// Battery overlay: add any recovered rear battery piece whose x-ray reaches this square, so it is
		// seen by attackers_sq / attacked_zone_squares / overload / weak / contested as a first-class attacker.
		if (batt_n) { for (int bi = 0; bi < batt_n; ++bi) if (batt_xray[bi] & BB_SQUARES[s]) am |= BB_SQUARES[batt_sq[bi]]; }
		// Drop pinned enemy attackers that cannot reach THIS square along their pin line (after the battery
		// overlay, since a recovered rear slider can itself be pinned).
		if (pinatt_n && (am & pinatt_any))
			for (int pi = 0; pi < pinatt_n; ++pi)
				if ((am & pinatt_bit[pi]) && !(pinatt_line[pi] & BB_SQUARES[s])) am &= ~pinatt_bit[pi];
		uint64_t dm = bm & own & ~own_pinned;    // own pieces covering this zone square (pinned defenders excluded when KS_PIN_MODE; own_pinned=0 off => byte-id)
		defenders_sq |= dm;
		if (am) {
			attackers_sq |= am;
			// How much does a merely-TOUCHED square contribute to the proximity + weak counts? Mode 2 drops
			// SF's double-pawn-defended squares, mode 3 drops any square the value-aware square-control
			// verdict says the attacker cannot break into (a strict superset of mode 2), mode 4 keeps every
			// square but grades it by how contested it is. Modes 0/1 leave both counts alone => byte-identical
			// (mode 1 has already pruned the zone itself, so it never reaches here on a pruned square).
			bool count_sq = true;
			if (Config::KS_SQPRUNE_MODE == 2)      count_sq = !(dbl_pawn_def & BB_SQUARES[s]);
			else if (Config::KS_SQPRUNE_MODE == 3) count_sq = ks_sqc_breaks(am, dm);
			else if (Config::KS_SQPRUNE_MODE == 4) {
				int na = __builtin_popcountll(am), nd = __builtin_popcountll(dm);
				attacked_zone_grade += (KS_SQ_GRADE_UNIT * na) / (na + nd);   // na >= 1 here, so the divisor is never 0
			}
			if (count_sq) attacked_zone_squares++;
			// Adjacency (KS_ADJACENCY): attacks landing on squares the KING ITSELF defends are the geometry
			// that actually separates a real attack from a piece merely grazing the zone extension. SF prices
			// these per ATTACK INSTANCE and steeply (69 each) alongside its ring count; we charge one flat
			// unit per zone square regardless. Counted here, priced below.
			if (Config::KS_ADJACENCY && (BB_KING_ATTACKS[king_square] & BB_SQUARES[s]))
				king_adj_attacks += __builtin_popcountll(am);
			int ov = __builtin_popcountll(am) - __builtin_popcountll(dm);   // attackers minus defenders on this sq
			if (ov > 0) { overload_sum += ov; breakthrough_sq++; }
				// contested_zone (feeds KS_DEFAWARE): raw popcount contest (default) OR the value-aware
				// square_control verdict when KS_SQC_MODE is on (least-valuable-attacker + pawn-exclusion +
				// attackedBy2). KS_SQC_MODE=0 => raw `ov>0` exactly as before => byte-identical.
				if (Config::KS_SQC_MODE ? ks_sqc_breaks(am, dm) : (ov > 0)) contested_zone |= BB_SQUARES[s];
			// Weak = enemy-attacked hole. Baseline: no own defender. SF11: UNDER-defended = at most one
			// defender and only the king or queen (a pawn/minor/rook defender disqualifies).
			bool weak;
			if (Config::ENABLE_KS_SF_WEAK)
				weak = (__builtin_popcountll(dm) <= 1) && ((dm & (knights | bishops | rooks | pawns)) == 0);
			else
				weak = !dm;
			if (Config::ENABLE_KS_WEAK_ATT2 && !weak
				    && __builtin_popcountll(am) >= 2 && __builtin_popcountll(dm) <= 1)
					weak = true;   // attackedBy2 (SF & Ethereal): double-attacked, <=1 defender square is weak. Off = byte-id.
				if (weak && count_sq) { weak_squares++;
					// value-coupling: a weak king-square a QUEEN/ROOK bears on is far more dangerous than
					// one only a minor attacks. Weight the weak square by its heaviest attacker (redistributive:
					// minor-weak unchanged, heavy-weak amplified). Consumed only when KS_WEAK_VAL_MODE is on.
					weak_val_sum += (am & queens) ? 3 : (am & rooks) ? 2 : 1; }
			// Diagnostic per-square trace (gated; byte-identical for production): shows why weak fires or not.
			if (g_capture_eval_breakdown && std::getenv("KS_TRACE"))
				std::fprintf(stderr, "  ZS[%c] sq=%d attby=N%dB%dR%dQ%d  ndef=%d defN%dB%dR%dP%dK%dQ%d  weak=%d\n",
					white_king ? 'W' : 'B', (int)s,
					(int)__builtin_popcountll(am & knights), (int)__builtin_popcountll(am & bishops),
					(int)__builtin_popcountll(am & rooks), (int)__builtin_popcountll(am & queens),
					(int)__builtin_popcountll(dm),
					(int)__builtin_popcountll(dm & knights), (int)__builtin_popcountll(dm & bishops),
					(int)__builtin_popcountll(dm & rooks), (int)__builtin_popcountll(dm & pawns),
					(int)__builtin_popcountll(dm & kings), (int)__builtin_popcountll(dm & queens), (int)weak);
		}
	}
	uint64_t pieces_nk = knights | bishops | rooks | queens;  // defenders counted among real pieces (not king/pawn)

	// Optional density normalization (Ethereal-style, KS_ZONE_NORM): scale the raw attacked-square COUNT to a
	// fixed-size reference ring (KS_ZONE_NORM squares) so a king with a geometrically larger zone (e.g. the
	// clamped corner ring) is not charged more merely for having more squares to be attacked. Default 0 = off
	// = raw count = byte-identical.
	int attack_count_units = (Config::KS_SQPRUNE_MODE == 4)
	                       ? (Config::KS_ATTACK_COUNT * attacked_zone_grade) / KS_SQ_GRADE_UNIT
	                       : Config::KS_ATTACK_COUNT * attacked_zone_squares;
	if (Config::KS_ZONE_NORM) {
		int zsz = __builtin_popcountll(zone);
		if (zsz > 0) attack_count_units = attack_count_units * Config::KS_ZONE_NORM / zsz;
	}

	// Coordination gate (KS_COORD_GATE_MODE, 2026-08-12 detector upgrade): replace flat attacker SUM with
	// count × weight PRODUCT so that a lone/few-attacker position can't clear the threshold (the "when-to-fire"
	// gate). A lone piece contributes less per-unit; multiple pieces amplify danger super-linearly. MODE 0 = OFF
	// = byte-id (flat sum); MODE 1+ = product-based coordination gate. Gated before defaware1 so the product
	// feeds into contested_zone correctly.
	int attacker_units = 0;
	if (Config::KS_COORD_GATE_MODE) {
		int att_pieces = __builtin_popcountll(attackers_sq & pieces_nk);
		int att_wsum = Config::KS_ATT_KNIGHT * __builtin_popcountll(attackers_sq & knights)
		             + Config::KS_ATT_BISHOP * __builtin_popcountll(attackers_sq & bishops)
		             + Config::KS_ATT_ROOK   * __builtin_popcountll(attackers_sq & rooks)
		             + Config::KS_ATT_QUEEN  * __builtin_popcountll(attackers_sq & queens);
		// Product: (count of attackers) * (sum of attacker weights) / normalizer. Normalizer (default 4)
		// keeps the scale roughly equivalent to the flat sum while introducing coordination super-linearity.
		attacker_units = (att_pieces * att_wsum) / std::max(1, Config::KS_COORD_DIVISOR);
	} else {
		// Flat sum (default, byte-id)
		attacker_units = Config::KS_ATT_KNIGHT * __builtin_popcountll(attackers_sq & knights)
		               + Config::KS_ATT_BISHOP * __builtin_popcountll(attackers_sq & bishops)
		               + Config::KS_ATT_ROOK   * __builtin_popcountll(attackers_sq & rooks)
		               + Config::KS_ATT_QUEEN  * __builtin_popcountll(attackers_sq & queens);
	}

	int units = attacker_units
	          + attack_count_units
	          + Config::KS_ADJACENCY * king_adj_attacks   // king-adjacent pressure, priced apart from generic zone squares; default 0 = byte-identical
	          + Config::KS_WEAK * (Config::KS_WEAK_VAL_MODE ? weak_val_sum : weak_squares)
	          + Config::KS_OVERLOAD * overload_sum   // per-square breakthrough (attackers-defenders); default 0 = byte-id
	          - Config::KS_DEFENDER * __builtin_popcountll(defenders_sq & pieces_nk);

	// Defender-aware attacker weighting (KS_DEFAWARE_MODE): the legacy attacker term above counts each
	// attacking piece fully by mere PRESENCE, even when every zone square it hits is defended (the diagnosed
	// proximity over-read). Swap it for a weight scaled by how CONTESTED each piece's zone footprint is
	// (per-square attackers > defenders, captured in contested_zone). A fully-defended proximity attacker
	// decays toward 0; a breakthrough attacker keeps full weight. Graded per-square contest -- finer than the
	// giants' binary attackedBy2, redistributive, and a READ of existing bitmasks (KS-local, no ripple).
	//   MODE 1 = contested-FRACTION (ceiling = legacy weight); MODE 2 = breakthrough-COUNT (>> KS_DEFAWARE_COUNT_SHR).
	// Default 0 = OFF = the legacy sum is left untouched = byte-identical.
	if (Config::KS_DEFAWARE_MODE) {
		int legacy_att = Config::KS_ATT_KNIGHT * __builtin_popcountll(attackers_sq & knights)
		               + Config::KS_ATT_BISHOP * __builtin_popcountll(attackers_sq & bishops)
		               + Config::KS_ATT_ROOK   * __builtin_popcountll(attackers_sq & rooks)
		               + Config::KS_ATT_QUEEN  * __builtin_popcountll(attackers_sq & queens);
		int daware = 0;
		uint64_t atk = attackers_sq & pieces_nk;
		while (atk) {
			uint8_t ps = __builtin_ctzll(atk); atk &= atk - 1;
			uint64_t pbit = BB_SQUARES[ps];
			int w = (pbit & knights) ? Config::KS_ATT_KNIGHT
			      : (pbit & bishops) ? Config::KS_ATT_BISHOP
			      : (pbit & rooks)   ? Config::KS_ATT_ROOK
			      :                    Config::KS_ATT_QUEEN;   // queen (only remaining pieces_nk type)
			int foot = 0, contested = 0;
			// A recovered battery piece has NO entry in attack_bitmasks (its ray is occupancy-blocked), so its
			// footprint is its x-ray overlay mask; without this it reads foot=0 and defaware cancels it (5477).
			uint64_t px = 0;
			if (batt_n) { for (int bi = 0; bi < batt_n; ++bi) if (batt_sq[bi] == ps) px |= batt_xray[bi]; }
			uint64_t zz = zone;
			while (zz) {
				uint8_t s = __builtin_ctzll(zz); zz &= zz - 1;
				if ((attack_bitmasks[s] & pbit) || (px & BB_SQUARES[s])) { foot++; if (contested_zone & BB_SQUARES[s]) contested++; }
			}
			if (foot == 0) continue;   // piece bears on the OR-zone but not the (possibly clamped) scan zone
			if (Config::KS_DEFAWARE_MODE == 1) daware += w * contested / foot;
			else                               daware += (w * contested) >> Config::KS_DEFAWARE_COUNT_SHR;
		}
		units += daware - legacy_att;
	}

	// Flank-attack BREADTH (KS_FLANK_MODE, 2026-08-12 detector upgrade): SF's single strongest KS discriminator
	// (flank_attack AUC 0.72) — the BREADTH of the enemy's attack across the king's whole flank within its own
	// half (camp), not just the narrow ring. Count enemy-attacked flank-camp squares, +1 for a double-attacked
	// one. A genuinely NEW detection FEATURE (breadth), not a reweight. 0 = OFF = byte-identical.
	if (Config::KS_FLANK_MODE) {
		int kfl = king_square & 7;
		uint64_t flank_files = (kfl <= 2) ? (BB_FILES[0]|BB_FILES[1]|BB_FILES[2]|BB_FILES[3])
		                     : (kfl >= 5) ? (BB_FILES[4]|BB_FILES[5]|BB_FILES[6]|BB_FILES[7])
		                     :              (BB_FILES[2]|BB_FILES[3]|BB_FILES[4]|BB_FILES[5]);
		uint64_t camp = white_king ? 0x000000FFFFFFFFFFULL : 0xFFFFFFFFFF000000ULL;   // king's own half (ranks 1-5 / 4-8)
		uint64_t flank_sq = flank_files & camp;
		int flank_attack = 0;
		while (flank_sq) {
			uint8_t s = __builtin_ctzll(flank_sq); flank_sq &= flank_sq - 1;
			uint64_t a = attack_bitmasks[s] & enemy;
			if (!a) continue;
			// MODE 1 = SF-style raw BREADTH (every enemy-attacked flank square). MODE 2 = uniquely-ours
			// CONTEST-weighted breadth: only flank squares the enemy actually CONTROLS (square_control:
			// least-valuable-attacker > defender), so mere touched-but-defended squares (the quiet-inflation
			// source) do NOT count -> distinctive AND compound-safer. A/B decides which is stronger.
			if (Config::KS_FLANK_MODE == 2 && !ks_sqc_breaks(a, attack_bitmasks[s] & own & ~own_pinned)) continue;
			flank_attack++;
			if (__builtin_popcountll(a) >= 2) flank_attack++;
		}
		units += Config::KS_FLANK * flank_attack;
	}

	// Pawn shield: friendly pawns in front of the king reduce danger.
	uint64_t shield_mask = white_king ? white_king_shield[king_square] : black_king_shield[king_square];
	units -= Config::KS_SHIELD * __builtin_popcountll(own_pawns & shield_mask);

	// Open / semi-open files on and adjacent to the king file (no friendly pawn = exposed king).
	uint8_t kf = king_square & 7;
	int open_files = 0;
	for (int df = -1; df <= 1; ++df) {
		int ff = (int)kf + df;
		if (ff < 0 || ff > 7) continue;
		if (!(own_pawns & BB_FILES[ff])) open_files++;
	}
	units += Config::KS_OPEN_FILE * open_files;

	// Enemy pawn storm: enemy pawns on the king's three files, weighted by how far they have advanced
	// toward the king (the f/g/h avalanche SF weights heavily and our piece-only count reads as 0).
	// Cheap: scan the few enemy pawns on those files; rank distance toward the king is the weight.
	if (Config::KS_STORM) {
		uint64_t enemy_pawns = pawns & enemy;
		int storm = 0;
		for (int df = -1; df <= 1; ++df) {
			int ff = (int)kf + df;
			if (ff < 0 || ff > 7) continue;
			uint64_t fp = enemy_pawns & BB_FILES[ff];
			while (fp) {
				uint8_t ps = __builtin_ctzll(fp);
				fp &= fp - 1;
				int adv = white_king ? (7 - (ps >> 3)) : (ps >> 3);  // ranks the enemy pawn has come toward our king
				if (adv > 1) storm += adv - 1;
			}
		}
		units += Config::KS_STORM * storm;
	}

	// Safe checks: squares from which the enemy could deliver CHECK and not be immediately recaptured.
	// The check-FROM squares are the king's own slider/knight attack rays (a checker sits where the king
	// "sees" it); an enemy piece of the matching type that attacks such a square can move there to check,
	// and it is SAFE iff our side does not defend that square. This is the strongest genuine-danger signal
	// (it fires on real attacks, not mere proximity). attack_bitmasks gives, per square, who attacks it.
	int safe_checks = 0;  // hoisted to function scope so the per-king dynamic factor can read it (below)
	int sc_q = 0, sc_r = 0, sc_b = 0, sc_n = 0;  // per-type safe-check counts (per-type weighting, KS_CHECK_V2)
	if (Config::KS_SAFE_CHECK || Config::KS_SAFE_CHECK_DEF) {
		uint64_t occ = occupied;
		uint64_t knight_from = BB_KNIGHT_ATTACKS[king_square];
		uint64_t bishop_from = BB_DIAG_ATTACKS[king_square][BB_DIAG_MASKS[king_square] & occ];
		uint64_t rook_from   = BB_RANK_ATTACKS[king_square][BB_RANK_MASKS[king_square] & occ]
		                     | BB_FILE_ATTACKS[king_square][BB_FILE_MASKS[king_square] & occ];
		uint64_t enemy_knights = enemy & knights;
		uint64_t enemy_diag    = enemy & (bishops | queens);
		uint64_t enemy_line    = enemy & (rooks | queens);
		// A checker moves ONTO the check square, so it cannot be an enemy-occupied square. Baseline: safe iff
		// our side does not cover it (attack_bitmasks[S] & own == 0 -> no recapture, the king included). SF11
		// also counts an OVERWHELMED square: weak (<=1 defender, K/Q only) AND attacked twice by the enemy.
		auto check_safe = [&](uint64_t bm) -> bool {
			uint64_t dmS = bm & own;
			if (!Config::ENABLE_KS_SF_SAFECHECK) return dmS == 0;
			bool weakS = (__builtin_popcountll(dmS) <= 1) && ((dmS & (knights | bishops | rooks | pawns)) == 0);
			return dmS == 0 || (weakS && __builtin_popcountll(bm & enemy) >= 2);
		};
		bool sc_trace = g_capture_eval_breakdown && std::getenv("KS_SAFECHK_TRACE");
		auto sc_dump = [&](char ty, uint8_t S, uint64_t bm){ if (sc_trace) std::fprintf(stderr,
			"SCHK %c type=%c sq=%d def=%d att=%d\n", white_king?'W':'B', ty, (int)S,
			(int)__builtin_popcountll(bm & own), (int)__builtin_popcountll(bm & enemy)); };
		// A check square lies on EITHER the king's diagonal OR its rank/file, never both, so a queen matched in
		// the diag/line scan is counted exactly once (its distinct diagonal and orthogonal check squares are
		// separate S). Split the queen out for its own weight; bishops/rooks keep theirs.
		uint64_t cc = knight_from & ~enemy;
		while (cc) { uint8_t S = __builtin_ctzll(cc); cc &= cc - 1; uint64_t bm = attack_bitmasks[S];
		             if ((bm & enemy_knights) && check_safe(bm)) { safe_checks++; sc_n++; sc_dump('N',S,bm); } }
		cc = bishop_from & ~enemy;
		while (cc) { uint8_t S = __builtin_ctzll(cc); cc &= cc - 1; uint64_t bm = attack_bitmasks[S];
		             if ((bm & enemy_diag) && check_safe(bm)) { safe_checks++;
		                 if (bm & enemy & queens) sc_q++; else sc_b++; sc_dump('B',S,bm); } }
		cc = rook_from & ~enemy;
		while (cc) { uint8_t S = __builtin_ctzll(cc); cc &= cc - 1; uint64_t bm = attack_bitmasks[S];
		             if ((bm & enemy_line) && check_safe(bm)) { safe_checks++;
		                 if (bm & enemy & queens) sc_q++; else sc_r++; sc_dump('R',S,bm); } }
		// Per-type SATURATED weighting (SF15 SafeCheck[pt][more_than_one]): each check TYPE contributes its
		// weight ONCE (a lone queen/rook safe-check is genuine danger, sized to clear KS_FLOOR on its own merit
		// -- the floor stays; targeting is emergent from the weights, no branch), plus a single graded bump when
		// that type has a SECOND safe square; further squares add nothing. Counting once per type avoids the
		// per-square stacking that over-charges multi-check positions (the phantom over-read).
		if (Config::ENABLE_KS_CHECK_V2) {
			int base = Config::KS_CHK_QUEEN * (sc_q > 0) + Config::KS_CHK_ROOK * (sc_r > 0)
			         + Config::KS_CHK_BISHOP * (sc_b > 0) + Config::KS_CHK_KNIGHT * (sc_n > 0);
			int multi = Config::KS_CHK_MULTI * ((sc_q > 1) + (sc_r > 1) + (sc_b > 1) + (sc_n > 1));
			units += base + multi;
		} else {
			units += (defensive ? Config::KS_SAFE_CHECK_DEF : Config::KS_SAFE_CHECK) * safe_checks;
		}
	}

	// Latent king-AIM (Front A): an enemy slider ALIGNED with the king through EXACTLY ONE blocker reads ZERO
	// in the line-of-sight zone scan above (its obstruction sits outside the narrow zone; attack_bitmasks never
	// x-rays). Reuse the empty-board king rays (index 0, as slider_blockers does) to get the enemy sliders on
	// the king's lines, then betweenPieces to keep only the single-blocker (discovered/latent) case. Iterates
	// only the 0-3 aligned sliders -- no new per-piece loop. Weighted per aiming-piece type, scaled DOWN vs a
	// direct attacker (aim is latent). Default off (ENABLE_KS_AIM) = byte-identical.
	if (Config::ENABLE_KS_AIM) {
		uint64_t qr = enemy & (queens | rooks);
		uint64_t qb = enemy & (queens | bishops);
		uint64_t aligned = (BB_RANK_ATTACKS[king_square][0] & qr)
		                 | (BB_FILE_ATTACKS[king_square][0] & qr)
		                 | (BB_DIAG_ATTACKS[king_square][0] & qb);
		while (aligned) {
			uint8_t s = __builtin_ctzll(aligned); aligned &= aligned - 1;
			if (__builtin_popcountll(betweenPieces(king_square, s) & occupied) == 1)
				units += (BB_SQUARES[s] & queens) ? Config::KS_AIM_QUEEN
				       : (BB_SQUARES[s] & rooks)  ? Config::KS_AIM_ROOK
				       :                            Config::KS_AIM_BISHOP;
		}
	}

	// Super-linear "coffin" interaction: the units above sum undefended pressure, open lines and attacker
	// presence INDEPENDENTLY, but a king attacked through OPEN lines by REAL pieces with too few defenders in
	// the zone is far more dangerous than that sum — in a closed position the defenders can't arrive despite
	// the pawn shelter. Multiplicative, so it contributes ONLY when all three co-occur; a quiet/closed/defended
	// king leaves at least one factor at 0. Detectors are already computed above (no extra scan). Gated:
	// KS_INTERACT default 0 => no contribution => byte-identical.
	if (Config::KS_INTERACT) {
		int def_cnt = __builtin_popcountll(defenders_sq & pieces_nk);
		int att_cnt = __builtin_popcountll(attackers_sq & pieces_nk);
		int undefended = attacked_zone_squares - def_cnt;
		if (undefended > 0 && att_cnt > 0)
			units += (Config::KS_INTERACT * undefended * (open_files + 1) * att_cnt) >> 4;
	}

	// No-enemy-queen discount (SF11 -873 on its scale; ours is on the 0..KS_CAP unit scale, single-digit).
	// Attacks without an enemy queen rarely mate, so drop the danger; keyed on the ENEMY's queen only.
	// In KS_ACCUM_MODE the LARGE derived KS_NQ_SUP suppressor owns this signal, so the small one is gated off
	// to avoid double-counting (the && !KS_ACCUM_MODE is inert at MODE=0 => byte-identical).
	if (Config::KS_NO_QUEEN && !(queens & enemy) && !Config::KS_ACCUM_MODE) units -= Config::KS_NO_QUEEN;

	// Optional SF-style coordination product: super-linear in the number/weight of COORDINATING attackers
	// (a group is far more than the sum of its parts). Default KS_ATT_PRODUCT=0 => no contribution => byte-id.
	if (Config::KS_ATT_PRODUCT) {
		int att_pieces = __builtin_popcountll(attackers_sq & pieces_nk);
		int att_wsum = Config::KS_ATT_KNIGHT * __builtin_popcountll(attackers_sq & knights)
		             + Config::KS_ATT_BISHOP * __builtin_popcountll(attackers_sq & bishops)
		             + Config::KS_ATT_ROOK   * __builtin_popcountll(attackers_sq & rooks)
		             + Config::KS_ATT_QUEEN  * __builtin_popcountll(attackers_sq & queens);
		units += (Config::KS_ATT_PRODUCT * att_pieces * att_wsum) >> 4;
	}

	// SF's mobility -> kingDanger edge (evaluate.cpp:452). Them = the side attacking THIS king. Danger rises
	// when the attacker's pieces are freer than the defender's; a cramped attacker is less dangerous at the
	// same attacker count. Scaled down hard: our units run 0..KS_CAP(80) behind a KS_FLOOR(13) deadzone where
	// SF's danger is a 0..~1500 scale, so a raw square-count difference would swamp every other feeder.
	// KS_MOB_EDGE=0 => no contribution => byte-identical.
	if (Config::KS_MOB_EDGE) {
		int mob_them = white_king ? g_mob_black : g_mob_white;
		int mob_us   = white_king ? g_mob_white : g_mob_black;
		units += (Config::KS_MOB_EDGE * (mob_them - mob_us)) >> 6;
	}

	if (units < 0) units = 0;
	if (g_capture_eval_breakdown) { if (white_king) g_ks_units_white = units; else g_ks_units_black = units; }

	int danger;
	if (Config::KS_ACCUM_MODE) {
		// ── Signed-accumulator "WHEN-to-fire" object ──────────────────────────────────────────────
		// `units` is the positive side already net of shield/defender (the small no-queen is gated off
		// above). Apply the LARGE derived suppressors, then the per-position threshold (replaces the
		// blanket KS_FLOOR: a queenless/sheltered king self-nets below the bar; an exposed king with a
		// queen clears it), then the map. Square-after-gate is CONDITIONAL (KS_ACCUM_SQUARE, default off)
		// so we never square a signal that has not been shown to discriminate (the 0-for-9 law).
		int net = units;
		if (!(queens & enemy)) net -= Config::KS_NQ_SUP;                 // no-queen suppressor (derived large)
		if (Config::KS_WIN_SUP) {
			// already-winning discount: damp when the DEFENDING king's own side is materially ahead
			// (a side up material rarely gets mated). Black-positive eval; this king = white_king.
			int own_edge = white_king ? (whitePieceVal - blackPieceVal) : (blackPieceVal - whitePieceVal);
			if (own_edge > 0) net -= (Config::KS_WIN_SUP * own_edge) / 1000;
		}
		if (net < Config::KS_ACCUM_THRESH) return 0;                    // per-position threshold (the "when")
		int over = net - Config::KS_ACCUM_THRESH;
		if (over > KS_MAX_UNITS) over = KS_MAX_UNITS;
		danger = Config::KS_ACCUM_SQUARE ? (over * over) / std::max(1, Config::KS_ACCUM_DIV)  // square-after-gate
		                                 : (over * Config::KS_ACCUM_LIN) / 16;                 // linear map
	} else {
		// Attacker-count DISCRIMINATION gate (Ethereal-style): a lone piece near the king is not danger — require a
		// coordinating group of >= KS_MIN_ATTACKERS enemy pieces (the bar drops by one when the enemy has a queen,
		// which alone still threatens). This is the discriminator that lets KS_FLOOR come down without waking calm
		// positions (0-1 attackers -> 0 danger). Default KS_MIN_ATTACKERS=0 => gate off => byte-identical.
		if (Config::KS_MIN_ATTACKERS > 0) {
			// Attacker count for the gate. ENABLE_KS_RING_GATE: count enemy pieces attacking the TIGHT king
			// ring (ring-1 = king + neighbours) — the giants' kingAttackersCount, which separates quiet from
			// attack. The default broad-zone count never binds (minor pieces near the king are ubiquitous).
			int att_pieces;
			if (Config::ENABLE_KS_RING_GATE) {
				// SF's kingRing count: the king zone (ring-1 expanded one rank toward the enemy) MINUS squares two
				// of our own pawns defend (a pawn-fortress square is not attackable, so pieces bearing on it are not
				// real attackers). The raw-zone count never binds; the double-pawn exclusion is the discriminator
				// that lets it separate quiet from attack. Pawn diag-attack wrap masks per colour (recurring bug shape).
				uint64_t ring = white_king ? white_king_ks_zone[king_square] : black_king_ks_zone[king_square];
				uint64_t l, r;
				if (white_king) { l = (own_pawns & ~BB_FILES[0]) << 7; r = (own_pawns & ~BB_FILES[7]) << 9; }
				else            { l = (own_pawns & ~BB_FILES[7]) >> 7; r = (own_pawns & ~BB_FILES[0]) >> 9; }
				ring &= ~(l & r);
				uint64_t ring_att = 0;
				while (ring) { uint8_t s = __builtin_ctzll(ring); ring &= ring - 1; ring_att |= attack_bitmasks[s]; }
				att_pieces = __builtin_popcountll(ring_att & enemy & pieces_nk);
			} else {
				att_pieces = __builtin_popcountll(attackers_sq & pieces_nk);
			}
			int min_att = (queens & enemy) ? std::max(1, Config::KS_MIN_ATTACKERS - 1) : Config::KS_MIN_ATTACKERS;
			if (att_pieces < min_att) return 0;
		}
		// Deadzone: trivial king-danger (units below the floor) contributes ZERO, so a barely-present "attack"
		// can't perturb non-king positions (the def1 passer bleed). Gated; default KS_FLOOR=0 => byte-identical.
		if (units < Config::KS_FLOOR) return 0;
		if (units > KS_MAX_UNITS) units = KS_MAX_UNITS;
		danger = ks_safety_table[units];
		// Continuous onset (KS_ONSET_MODE): re-zero the curve at the gate so crossing it costs nothing and
		// danger grows from there, instead of jumping straight to the table's value at KS_FLOOR. Keeps the
		// deadzone's silencing, removes its step, and prices everything above the gate lower than before.
		if (Config::KS_ONSET_MODE) {
			int gate_val = ks_safety_table[std::clamp(Config::KS_FLOOR, 0, KS_MAX_UNITS)];
			danger -= gate_val;
			if (danger < 0) danger = 0;
			// MODE 2 additionally RESCALES the shortened range back over the full one, so removing the step
			// does not also shrink every firing position. Mode 1 shifts the curve down by gate_val, which
			// under-reads exactly the attacks we already detect (we sit at ~0.45 of SF's magnitude); mode 2
			// keeps the top of the range where it was and only re-zeroes the bottom.
			if (Config::KS_ONSET_MODE == 2) {
				int top = ks_safety_table[std::clamp(Config::KS_CAP, 0, KS_MAX_UNITS)];
				int span = top - gate_val;
				if (span > 0) danger = (int)(((long long)danger * top) / span);
			}
		}
	}

	// Per-king dynamic magnitude: the REALNESS of an attack is the CO-OCCURRENCE of independent danger
	// dimensions (real pieces attacking THROUGH open lines and undefended holes), which the additive unit
	// sum under-weights. Scale this king's danger UP when several co-occur, DOWN when the signature is thin.
	// Applied per king, so the genuinely-attacked king scales up while the safe king scales down -> the
	// netted king_safety_score reflects the true asymmetry. mod_gain clamps to [0.5x, 2.0x]. Default off.
	if (Config::KS_DYN) {
		int att_cnt = __builtin_popcountll(attackers_sq & pieces_nk);
		// Realness = real attackers acting THROUGH the danger channels (open lines + undefended holes) —
		// co-occurrence, not the additive unit sum. (Folding safe_checks in here over-boosted and lost the
		// ksattack gain — disconfirmed at the tuned coefficient; the gentle open+weak signal is the lever.)
		int realness = att_cnt * (open_files + weak_squares) - Config::KS_DYN_PIVOT;
		danger = (danger * mod_gain(Config::KS_DYN, realness, Config::KS_DYN_SHIFT, 0, 0, 0)) >> 8;
	}
	// Diagnostic-only component dump (default-off; only under the breakdown flag + KS_DEBUG_DUMP env). Byte-
	// identical for production: the guard is false in the search path, so this never runs in a real game.
	if (g_capture_eval_breakdown && std::getenv("KS_DEBUG_DUMP")) {
		int att_pieces = __builtin_popcountll(attackers_sq & (knights | bishops | rooks | queens));
		int def_pieces = __builtin_popcountll(defenders_sq & pieces_nk);
		std::fprintf(stderr, "KSD %c attsq=%d weak=%d safe=%d attpc=%d defpc=%d openf=%d bkru=%d over=%d units=%d danger=%d\n",
		             white_king ? 'W' : 'B', attacked_zone_squares, weak_squares, safe_checks,
		             att_pieces, def_pieces, open_files, breakthrough_sq, overload_sum, units, danger);
	}
	return danger;
}

/*
	Attack-unit king safety for the whole position, Black-positive (matching `total`): a dangerous WHITE
	king favours Black (+), a dangerous BLACK king favours White (-). Phase-tapered to ~0 by the deep
	endgame via the precomputed ks_phase_taper (full weight in the midgame). Early-out in the deep
	endgame where the taper is ~0 so the term costs nothing exactly where it does not matter.
*/
inline int king_safety_score(uint8_t white_king_square, uint8_t black_king_square, int phase_score, bool turn){
	// Deep-endgame early-out (speed): above KS_PHASE_ZERO the taper is 0 so KS contributes nothing. Only valid
	// when there is no residual floor; with KS_PHASE_FLOOR>0 the taper is nonzero there and we must NOT short-circuit.
	if (Config::KS_PHASE_FLOOR == 0 && phase_score >= Config::KS_PHASE_ZERO) return 0;
	// The side-to-move's OWN king is the "defensive" one (the over-confident/collapsing side we want cautious).
	int danger_white = king_safety_danger(white_king_square, true, turn);
	int danger_black = king_safety_danger(black_king_square, false, !turn);
	// Carry the side-to-move king's danger harder (counter our capgains-hot material). 100 = byte-identical.
	if (Config::KS_DEF_MAG != 100) {
		if (turn) danger_white = danger_white * Config::KS_DEF_MAG / 100;
		else      danger_black = danger_black * Config::KS_DEF_MAG / 100;
	}
	int ks = danger_white - danger_black;
	return ks * ks_phase_taper[phase_score] / 256;
}

/*
	Consolidated king-safety HOME. Owns the whole "oncoming-storm" king-danger budget: the tapered unit-KS
	danger (king_safety_score) conditioned by the material-backing / control modulators, plus (under
	ENABLE_KS_V2) the re-homed pawn-shelter credit that otherwise lives as flat constants in
	evaluate_kings_midgame. Returns the Black-positive contribution to add into `total`. Reads the file-scope
	piece-value and offensive/defensive accumulators directly. This is a pure extraction of the former inline
	KS block; with ENABLE_KS_V2 off and the new shelter knobs at their identity values it is byte-identical.
	The placement lens (attackingLayer) and the long-term OvD lens are untouched here by design.
*/
inline int evaluate_king_safety(uint8_t white_king_square, uint8_t black_king_square, int phase_score, bool turn){
	int ks = king_safety_score(white_king_square, black_king_square, phase_score, turn);
	// Condition the king-danger on whether the attacking side actually backs the attack, so a flat magnitude
	// stops over-firing on under-backed "fantasy" attacks. ks is Black-positive: ks>0 => White king in danger.
	if (Config::MOD_KS_BACKING){
		int threat_side_edge = (ks >= 0) ? (blackPieceVal - whitePieceVal) : (whitePieceVal - blackPieceVal);
		int sig = std::min(0, threat_side_edge);   // <0 = attacking side under-backed -> damp only
		// 🐛 See MOD_KS_REALIZ below: `>>` on a SIGNED ks rounds toward -inf, so +ks and -ks do not round
		// to negatives of each other. Latent here (MOD_KS_BACKING defaults 0) but the same defect.
		ks = Config::ENABLE_KS_ROUND_FIX ? (ks * mod_gain(Config::MOD_KS_BACKING, sig, 12, 0, 0, 0)) / 256
		                                 : (ks * mod_gain(Config::MOD_KS_BACKING, sig, 12, 0, 0, 0)) >> 8;
	}
	if (Config::MOD_KS_CONTROL){
		// Attacker's board-control edge over the defender (the imbalance-term signal): a real, space-backed
		// attack boosts the danger, a control-less one damps it (two-sided).
		int control_edge = (ks >= 0) ? (blackOffensiveScore - std::max(whiteDefensiveScore, 0))
		                             : (whiteOffensiveScore - std::max(blackDefensiveScore, 0));
		ks = Config::ENABLE_KS_ROUND_FIX ? (ks * mod_gain(Config::MOD_KS_CONTROL, control_edge, 8, 0, 0, 0)) / 256
		                                 : (ks * mod_gain(Config::MOD_KS_CONTROL, control_edge, 8, 0, 0, 0)) >> 8;
	}
	// Whole-budget realizability gate: damp the consolidated king-danger by the attacking side's material
	// backing, with its OWN floor so it can cut BELOW the shared MOD_FLOOR (0.5x) that MOD_KS_BACKING saturates
	// at -- the lever to fully control the fantasy over-read. Damp-only, default off (byte-identical).
	if (Config::MOD_KS_REALIZ){
		int threat_side_edge = (ks >= 0) ? (blackPieceVal - whitePieceVal) : (whitePieceVal - blackPieceVal);
		int sig = std::min(0, threat_side_edge);   // <0 = attacking side under-backed
		int g = 256 + ((Config::MOD_KS_REALIZ * sig) >> 12);
		if (g < Config::KS_REALIZ_FLOOR) g = Config::KS_REALIZ_FLOOR;
		if (g > 256) g = 256;                       // damp-only (never boost)
		// 🐛 COLOUR ASYMMETRY: `>>` on a SIGNED value is an ARITHMETIC shift -- it rounds toward -inf,
		// not toward zero. So (v)>>8 = floor(v/256) while (-v)>>8 = -ceil(v/256): the two differ by ONE
		// unit whenever v is not a multiple of 256, and `ks` is Black-positive so it flips sign under a
		// mirror. C++ integer DIVISION truncates toward zero, which IS antisymmetric.
		// Every king_safety violation measured exactly 30 mp because KING_SAFETY_MAG=3000 turns the
		// final `MAG * ks / 100` into 30*ks -- one unit of rounding becomes exactly 30 mp, every time.
		ks = Config::ENABLE_KS_ROUND_FIX ? (ks * g) / 256 : (ks * g) >> 8;
	}
	// Deep-endgame material taper (KS_EG_MAT_GATE): move-regret maps on BOTH cross-sets show KS is net-HARMFUL at
	// low non-pawn material (<=12: bare-king / minor-piece endings), net-HELPFUL at high material. Smoothly scale
	// KS down as non-pawn material falls below KS_EG_MAT_HI, toward KS_EG_MAT_FLOOR% at zero. Material-based (robust
	// to whacky), subtractive, no cliff. SF's endgame KS is likewise a tiny function. Default gate 0 => byte-id.
	if (Config::KS_EG_MAT_GATE) {
		int npm = 3 * __builtin_popcountll(knights) + 3 * __builtin_popcountll(bishops)
		        + 5 * __builtin_popcountll(rooks)   + 9 * __builtin_popcountll(queens);
		int lo = Config::KS_EG_MAT_LO, hi = Config::KS_EG_MAT_HI;
		int scale;
		if (npm >= hi)      scale = 100;                                                   // full KS at high material
		else if (npm <= lo) scale = Config::KS_EG_MAT_FLOOR;                               // FLAT strong cut in the harmful band
		else scale = Config::KS_EG_MAT_FLOOR + (100 - Config::KS_EG_MAT_FLOOR) * (npm - lo) / std::max(1, hi - lo); // ramp back
		if (scale < 100) ks = ks * scale / 100;
	}
	return Config::KING_SAFETY_MAG * ks / 100;
}

/*
	SF11-style STATIC piece-on-piece threats (no motif finders — search does tactics). For each side, score the
	enemy's WEAK non-pawn pieces (attacked by us and undefended / attacked more than defended / attacked by a pawn),
	by the type of our attacker (minor / rook / king / pawn) scaled by the target's value, plus a Hanging bonus.
	Reuses attackersMask (attackers of a square by a colour). Returns Black-positive milli-pawns: a threat BY White
	is good for White -> subtracts; a threat BY Black adds. Raw magnitudes are SF-shaped; the SCALE knob (fit-set)
	sets the level. This is representation our king-directed latent_threat lacks.
*/
// Target-value weight by piece type of the threatened piece: [_, knight, bishop, rook, queen].
static constexpr int THREAT_MINOR[5]   = {0, 550, 550, 850, 800};
static constexpr int THREAT_ROOK_TBL[5]= {0, 400, 400, 450, 850};
static constexpr int THREAT_HANGING[5] = {0, 500, 500, 700, 750};
static constexpr int THREAT_KING_VAL   = 250;
// SAFE_PAWN is by far the largest single contribution (1600 vs 850 for the next), and every
// THREAT_PER_TARGET_CAP value that helped is BELOW it -- so "cap the stack" and "cut SAFE_PAWN" are
// confounded. Knob-ised so the two can be separated; Config default 1600 keeps it byte-identical.

inline int threats_by(bool by_white){
	uint64_t our       = by_white ? occupied_white : occupied_black;
	uint64_t enemy     = by_white ? occupied_black : occupied_white;
	uint64_t our_pawns = pawns & our;
	uint64_t our_minor = (knights | bishops) & our;
	uint64_t our_rooks = rooks & our;
	uint64_t our_king  = kings & our;
	uint64_t q_and_r   = queens | rooks;
	uint64_t q_and_b   = queens | bishops;

	int score = 0;
	uint64_t targets = enemy & ~pawns & ~kings;   // weak-piece candidates: enemy non-pawn, non-king
	while (targets){
		uint8_t s = __builtin_ctzll(targets);
		targets &= targets - 1;
		uint64_t attackers = attackersMask(by_white, s, occupied, q_and_r, q_and_b, kings, knights, pawns, our);
		if (!attackers) continue;
		uint64_t defenders = attackersMask(!by_white, s, occupied, q_and_r, q_and_b, kings, knights, pawns, enemy);
		// SF "weak" = attacked by us and NOT strongly protected by an ENEMY PAWN (a piece defended only by other
		// pieces is still a threat target). The v1 under-defended test was far too strict — it fired on 7k
		// positions vs SF's 33k. Excluding only pawn-defended pieces matches SF's coverage.
		uint64_t enemy_pawns = pawns & enemy;
		// SF splits the enemy into TWO sets and pays them differently (evaluate.cpp:494-519):
		// `stronglyProtected` = pawn-defended OR defended-twice-while-we-attack-once; `defended` is the
		// non-pawn enemies inside it, `weak` is everything outside it that we attack. ThreatByMinor scores
		// `defended | weak` -- a minor bearing down on a pawn-defended piece is still worth paying for --
		// while ThreatByRook, ThreatByKing and Hanging are `weak`-ONLY.
		// We collapse both sets into one `continue`, so the whole target is dropped and the minor's
		// contribution is lost with it. THREAT_MINOR_ON_DEFENDED keeps the target alive and pays the MINOR
		// leg only, matching SF's split. Off = byte-identical (the continue fires at the same point).
		const bool prot_pawn = (defenders & enemy_pawns) != 0;
		if (prot_pawn && !Config::THREAT_MINOR_ON_DEFENDED) continue;

		bool by_pawn = (attackers & our_pawns) != 0;
		int na = __builtin_popcountll(attackers), nd = __builtin_popcountll(defenders);
		// SF's second strongly-protected clause (attackedBy2[Them] & ~attackedBy2[Us]): a target the enemy
		// defends twice while we attack it once is protected in the same sense as a pawn-defended one, and
		// SF scores no threat against it. The pawn-only test above is the first clause alone.
		const bool prot_att2 = Config::THREAT_ATT2_PROTECT && nd >= 2 && na < 2;
		if (prot_att2 && !Config::THREAT_MINOR_ON_DEFENDED) continue;
		const bool strongly_protected = prot_pawn || prot_att2;

		// SF's ThreatBySafePawn requires the ATTACKING PAWN to stand on a safe square
		// (`safe = ~attackedBy[Them] | attackedBy[Us]`, evaluate.cpp:530-535). We apply no such test, so we
		// pay the stack's LARGEST single contribution (1600mp; SF's S(173,94) is the same magnitude) for a
		// pawn that is itself hanging and cannot make the threat good. This is a RESTRICTION, not an
		// addition -- the only shape that has ever won in this family. Off = byte-identical.
		bool pawn_safe = by_pawn;
		if (by_pawn && Config::THREAT_SAFE_PAWN_REQUIRE_SAFE) {
			pawn_safe = false;
			uint64_t pa = attackers & our_pawns;
			while (pa) {
				uint8_t ps = __builtin_ctzll(pa);
				pa &= pa - 1;
				if (!attackersMask(!by_white, ps, occupied, q_and_r, q_and_b, kings, knights, pawns, enemy)
				    || attackersMask(by_white, ps, occupied, q_and_r, q_and_b, kings, knights, pawns, our)){
					pawn_safe = true;
					break;
				}
			}
		}
		uint64_t sm = BB_SQUARES[s];
		// Target-type index. PAWN targets are deliberately absent: SF pays them S(6,32)/S(3,44), i.e. ~0 in
		// the MIDGAME against 59-90 for pieces, so they are an ENDGAME term and irrelevant to the
		// high-material stratum this term is aimed at.
		int tgt = (sm & knights) ? 1 : (sm & bishops) ? 2 : (sm & rooks) ? 3 : 4;   // queen = 4
		// Accumulate this target's contribution separately so it can be bounded: the stack below is otherwise
		// unbounded, and one misjudged target can dominate the whole term.
		int t = 0;
		if (attackers & our_minor) t += THREAT_MINOR[tgt];
		if (!strongly_protected){
			if (attackers & our_rooks)  t += THREAT_ROOK_TBL[tgt];
			if (attackers & our_king)   t += THREAT_KING_VAL;
			if (by_pawn && pawn_safe)   t += Config::THREAT_SAFE_PAWN;
			if (!Config::THREATS_STANDING_ONLY && (nd == 0 || na > nd)) t += THREAT_HANGING[tgt];   // Hanging (volatile) = fenced out under STANDING_ONLY
		}
		score += Config::THREAT_PER_TARGET_CAP ? std::min(t, Config::THREAT_PER_TARGET_CAP) : t;
	}
	return score;
}

// Black-positive milli-pawns (before SCALE): threats by Black (favour Black, +) minus threats by White.
inline int get_static_threats_score(){
	return threats_by(false) - threats_by(true);
}

/*
 * Scaled threat term for the eval add sites: SCALE_THREATS, then an optional TENSION GATE.
 *
 * Why the gate: the per-position profile of the capped threat term shows it REPAIRS the positions we get
 * most wrong (worst decile: mean -28 win%^2, 69 better vs 34 worse) while TAXING the ones we already score
 * well (best decile +2.9, 21 better vs 58 worse) -- and the one tier it worsens is sts_guard, i.e. exactly
 * what the bench measures. Tactical tension separates those regimes, so damp the term when nothing is
 * pending rather than applying it uniformly.
 *
 * @return Black-positive milli-pawns, scaled.
 * NOTE: g_capg_tension is an OUTPUT of approximate_capture_gains, which runs immediately before both add
 * sites -- but is SKIPPED when SCALE_CAPTURE_GAINS==0, in which case the tension read is stale. The gate is
 * only meaningful with capture-gains live (the default).
 */
inline int threats_term_scaled(){
	int th = get_static_threats_score();
	if (Config::SCALE_THREATS != 100)
		th = Config::SCALE_THREATS * th / 100;
	const int lo = Config::THREATS_TENSION_LO, hi = Config::THREATS_TENSION_HI;
	if (Config::THREATS_QUIET_PCT != 100 && hi > lo) {
		const int t = g_capg_tension;
		int pct;
		if (t <= lo)
			pct = Config::THREATS_QUIET_PCT;
		else if (t >= hi)
			pct = 100;
		else
			pct = Config::THREATS_QUIET_PCT + (100 - Config::THREATS_QUIET_PCT) * (t - lo) / (hi - lo);
		th = pct * th / 100;
	}
	return th;
}

inline int get_latent_threat_score(uint8_t white_king_square, uint8_t black_king_square){

	uint64_t white_king_zone = king_zone_at(true, white_king_square & 7);
	uint64_t black_king_zone = king_zone_at(false, black_king_square & 7);

	int black_increment = 0;
	int white_increment = 0;
	
	int num_attackers_in_white_zone = 0;
	int num_attackers_in_black_zone = 0;

	int num_defenders_in_white_zone = 0;
	int num_defenders_in_black_zone = 0;

	int num_attacked_squares_in_white_zone = 0;
	int num_attacked_squares_in_black_zone = 0;

	int num_defended_squares_in_white_zone = 0;
	int num_defended_squares_in_black_zone = 0;

	int white_zone_attack_increment = Config::THREAT_ATTACK_MULT;
	int white_zone_presence_increment = Config::THREAT_PRESENCE_MULT;

	int black_zone_attack_increment = Config::THREAT_ATTACK_MULT;
	int black_zone_presence_increment = Config::THREAT_PRESENCE_MULT;

	uint64_t bb = white_king_zone;
	uint8_t r = 0;
	while (bb) {		
		r = __builtin_ctzll(bb);  

		uint64_t mask = BB_SQUARES[r];

		if(occupied_white & mask){
			num_defenders_in_white_zone++;

			if (pawns & mask) {
				white_zone_presence_increment -= 2;
			} else if (knights & mask){
				white_zone_presence_increment -= 5;
			} else if (bishops & mask){
				white_zone_presence_increment -= 3;
			} else if (rooks & mask){
				white_zone_presence_increment -= 1;
			} else if (queens & mask){
				white_zone_presence_increment -= 2;
			}

		}else if(occupied_black & BB_SQUARES[r]){
			num_attackers_in_white_zone++;

			if (pawns & mask) {
				white_zone_presence_increment += Config::THREAT_PAWN;
			} else if (knights & mask){
				white_zone_presence_increment += Config::THREAT_KNIGHT;
			} else if (bishops & mask){
				white_zone_presence_increment += Config::THREAT_BISHOP;
			} else if (rooks & mask){
				white_zone_presence_increment += Config::THREAT_ROOK;
			} else if (queens & mask){
				white_zone_presence_increment += Config::THREAT_QUEEN;
			}
		}

		uint64_t attack_mask = attack_bitmasks[r];
		while (attack_mask) {		
			uint8_t attack_square = __builtin_ctzll(attack_mask);  
			attack_mask &= attack_mask - 1;

			uint64_t attack_square_mask = BB_SQUARES[attack_square];
			if (attack_square_mask & occupied_white){
				num_defended_squares_in_white_zone++;

				if (pawns & attack_square_mask) {
					white_zone_attack_increment -= 2;
				} else if (knights & attack_square_mask){
					white_zone_attack_increment -= 10;
				} else if (bishops & attack_square_mask){
					white_zone_attack_increment -= 7;
				} else if (rooks & attack_square_mask){
					white_zone_attack_increment -= 1;
				} else if (queens & attack_square_mask){
					white_zone_attack_increment -= 2;
				}
			} else{
				num_attacked_squares_in_white_zone++;

				if (pawns & attack_square_mask) {
					white_zone_attack_increment += 10;
				} else if (knights & attack_square_mask){
					white_zone_attack_increment += 7;
				} else if (bishops & attack_square_mask){
					white_zone_attack_increment += 7;
				} else if (rooks & attack_square_mask){
					white_zone_attack_increment += 5;
				} else if (queens & attack_square_mask){
					white_zone_attack_increment += 5;
				}
			}
		}	
		
		bb &= bb - 1;  
	}

	bb = black_king_zone;
	r = 0;
	while (bb) {		
		r = __builtin_ctzll(bb);  

		uint64_t mask = BB_SQUARES[r];

		if(occupied_white & mask){
			num_attackers_in_black_zone++;

			if (pawns & mask) {
				black_zone_presence_increment += Config::THREAT_PAWN;
			} else if (knights & mask){
				black_zone_presence_increment += Config::THREAT_KNIGHT;
			} else if (bishops & mask){
				black_zone_presence_increment += Config::THREAT_BISHOP;
			} else if (rooks & mask){
				black_zone_presence_increment += Config::THREAT_ROOK;
			} else if (queens & mask){
				black_zone_presence_increment += Config::THREAT_QUEEN;
			}

		}else if(occupied_black & BB_SQUARES[r]){
			num_defenders_in_black_zone++;

			if (pawns & mask) {
				black_zone_presence_increment -= 2;
			} else if (knights & mask){
				black_zone_presence_increment -= 5;
			} else if (bishops & mask){
				black_zone_presence_increment -= 3;
			} else if (rooks & mask){
				black_zone_presence_increment -= 1;
			} else if (queens & mask){
				black_zone_presence_increment -= 2;
			}
		}

		uint64_t attack_mask = attack_bitmasks[r];
		while (attack_mask) {		
			uint8_t attack_square = __builtin_ctzll(attack_mask);  
			attack_mask &= attack_mask - 1;

			uint64_t attack_square_mask = BB_SQUARES[attack_square];
			if (attack_square_mask & occupied_white){
				num_attacked_squares_in_black_zone ++;

				if (pawns & attack_square_mask) {
					black_zone_attack_increment += 10;
				} else if (knights & attack_square_mask){
					black_zone_attack_increment += 7;
				} else if (bishops & attack_square_mask){
					black_zone_attack_increment += 7;
				} else if (rooks & attack_square_mask){
					black_zone_attack_increment += 5;
				} else if (queens & attack_square_mask){
					black_zone_attack_increment += 5;
				}
			} else{
				num_defended_squares_in_black_zone++;

				if (pawns & attack_square_mask) {
					black_zone_attack_increment -= 2;
				} else if (knights & attack_square_mask){
					black_zone_attack_increment -= 10;
				} else if (bishops & attack_square_mask){
					black_zone_attack_increment -= 7;
				} else if (rooks & attack_square_mask){
					black_zone_attack_increment -= 1;
				} else if (queens & attack_square_mask){
					black_zone_attack_increment -= 2;
				}
			}
		}	
		
		bb &= bb - 1;  
	}

	int white_defended_threshold = (num_defended_squares_in_white_zone >> 3) * 5;
	int black_defended_threshold = (num_defended_squares_in_black_zone >> 3) * 5;

	if (num_attacked_squares_in_white_zone > white_defended_threshold){
		black_increment += (num_attacked_squares_in_white_zone - white_defended_threshold) * white_zone_attack_increment;
	}
	//std::cout << "black_increment: " << black_increment << std::endl;
	black_increment += std::max(0, (num_attackers_in_white_zone - num_defenders_in_white_zone + 4) * white_zone_presence_increment);

	if (num_attacked_squares_in_black_zone > black_defended_threshold){
		white_increment += (num_attacked_squares_in_black_zone - black_defended_threshold) * black_zone_attack_increment;
	}

	white_increment += std::max(0, (num_attackers_in_black_zone - num_defenders_in_black_zone + 4) * black_zone_presence_increment); 

	//black_increment = (num_attacked_squares_in_white_zone - num_defended_squares_in_white_zone + 7) * 100 + (num_attackers_in_white_zone - num_defenders_in_white_zone + 6) * 100;
	//white_increment = (num_attacked_squares_in_black_zone - num_defended_squares_in_black_zone + 7) * 100 + (num_attackers_in_black_zone - num_defenders_in_black_zone + 6) * 100;

	/* std::cout << "black_increment: " << black_increment << std::endl;
	std::cout << "white_increment: " << white_increment << std::endl; */
	if(num_defenders_in_black_zone <= (num_defended_squares_in_black_zone - 4) / 4)
		white_increment *= 2;

	if(num_defenders_in_white_zone <= (num_defended_squares_in_white_zone - 4) / 4)
		black_increment *= 2;

	if(num_attackers_in_black_zone <= num_attacked_squares_in_black_zone / 4)
		white_increment /= 3;

	if(num_attackers_in_white_zone <= num_attacked_squares_in_white_zone / 4)
		black_increment /= 3;


	/* // For black_increment
std::cout << "num_attacked_squares_in_white_zone: " << num_attacked_squares_in_white_zone << std::endl;
std::cout << "num_defended_squares_in_white_zone: " << num_defended_squares_in_white_zone << std::endl;
std::cout << "num_attackers_in_white_zone: " << num_attackers_in_white_zone << std::endl;
std::cout << "num_defenders_in_white_zone: " << num_defenders_in_white_zone << std::endl;
std::cout << "black_increment: " << black_increment << std::endl;

// For white_increment
std::cout << "num_attacked_squares_in_black_zone: " << num_attacked_squares_in_black_zone << std::endl;
std::cout << "num_defended_squares_in_black_zone: " << num_defended_squares_in_black_zone << std::endl;
std::cout << "num_attackers_in_black_zone: " << num_attackers_in_black_zone << std::endl;
std::cout << "num_defenders_in_black_zone: " << num_defenders_in_black_zone << std::endl;
std::cout << "white_increment: " << white_increment << std::endl; */

	// Snapshot both increments first so the two king-file bonuses are order-independent
	// (otherwise the first one to fire changes the other's condition, breaking color symmetry).
	int white_increment_pre = white_increment;
	int black_increment_pre = black_increment;

	if((black_king_square & 7) == 3 || (black_king_square & 7) == 4){
		if (white_increment_pre <= 0){
			black_increment += 75;
		}
	}

	if((white_king_square & 7) == 3 || (white_king_square & 7) == 4){
		if (black_increment_pre <= 0){
			white_increment += 75;
		}
	}

	if (Config::ENABLE_KS_DEBUG) {
		std::cout << "[KSDBG] attack-on-BLACK-king: att=" << num_attackers_in_black_zone
		          << " def=" << num_defenders_in_black_zone
		          << " att_sq=" << num_attacked_squares_in_black_zone
		          << " def_sq=" << num_defended_squares_in_black_zone
		          << " => white_inc=" << white_increment << "\n";
		std::cout << "[KSDBG] attack-on-WHITE-king: att=" << num_attackers_in_white_zone
		          << " def=" << num_defenders_in_white_zone
		          << " att_sq=" << num_attacked_squares_in_white_zone
		          << " def_sq=" << num_defended_squares_in_white_zone
		          << " => black_inc=" << black_increment << "\n";
		std::cout << "[KSDBG] MOD signals: matEdge(W-B)=" << (whitePieceVal - blackPieceVal)
		          << " offW=" << whiteOffensiveScore << " defW=" << whiteDefensiveScore
		          << " offB=" << blackOffensiveScore << " defB=" << blackDefensiveScore
		          << " | NET ks(b-w)=" << (black_increment - white_increment) << "\n";
	}

	return black_increment - white_increment;
}

inline int boost_pieces_for_supporting_passed_pawns(uint64_t white_passed_pawns, uint64_t black_passed_pawns, const std::array<int, 64>& pawn_rank_bonuses, bool isEndGame){

	int black_adjustment = 0;
	int white_adjustment = 0;
	int adjustment = 0;
	if (white_passed_pawns){

		uint64_t bb = white_passed_pawns;
		int r = 0;

		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			black_adjustment = 0;
			white_adjustment = 0;

			int y = r >> 3;		
			int scale = 2;
			if(y >= 4 && isEndGame){
				scale = 1;
			}				

			if (y > 2){
				for (int i = r + 8; i <= 63; i += 8){
					uint64_t cur_mask = BB_SQUARES[i];

					if (cur_mask & occupied_white){
						white_adjustment += (y * Config::PPS_OWN_BLOCK) / scale;
						//square_values[i] -= (y * 100);
						
					}else if(cur_mask & occupied_black){
						{ int blk = (y * Config::PPS_ENEMY_BLOCK) / scale; if (Config::PASSER_BLOCK_ADV && y >= 5) blk -= blk * Config::PASSER_BLOCK_ADV / 100; black_adjustment += blk; }
						//square_values[i] += (y * 125);
						
					} else{

						// Acquire the masks of the pieces on the same rank, file and diagonal as the given square
						uint64_t rank_pieces = BB_RANK_MASKS[i] & occupied;
						uint64_t file_pieces = BB_FILE_MASKS[i] & occupied;
						uint64_t diag_pieces = BB_DIAG_MASKS[i] & occupied;

						// Acquire all attack masks for each piece type
						uint64_t attackers = (
							(BB_KING_ATTACKS[i] & kings) |
							(BB_KNIGHT_ATTACKS[i] & knights) |
							(BB_RANK_ATTACKS[i][rank_pieces] & (queens | rooks)) |
							(BB_FILE_ATTACKS[i][file_pieces] & (queens | rooks)) |
							(BB_DIAG_ATTACKS[i][diag_pieces] & (queens | bishops))
						);

						if (attackers){
							while (attackers) {			
								uint8_t attacker = __builtin_ctzll(attackers); 
								if (BB_SQUARES[attacker] & occupied_white){
									white_adjustment -= (y * Config::PPS_OWN_ATTACK) / scale;
									//std::cout << "WHITE: " << (int)attacker << std::endl;
									//square_values[attacker] += (y * 75);
								}else{
									black_adjustment += (y * Config::PPS_ENEMY_ATTACK) / scale;
									//std::cout << "BLACK: " << (int)attacker << std::endl;
									//square_values[attacker] += (y * 60);
								}
								attackers &= attackers - 1;  
							}
						}
					}					
				}
			}
			adjustment += white_adjustment + (std::min(-pawn_rank_bonuses[r],black_adjustment) * Config::PASSER_ENEMY_CREDIT_PCT) / 100;
			bb &= bb - 1;  
		}
	}
	//std::cout << "ADJUSTMENT for white pp: " << adjustment << std::endl;
	if (black_passed_pawns){
		uint64_t bb = black_passed_pawns;
		int r = 0;

		while (bb) {
			
			r = __builtin_ctzll(bb);  

			black_adjustment = 0;
			white_adjustment = 0;
			
			int y = r >> 3;
			int scale = 2;
			if(y <= 3 && isEndGame){
				scale = 1;
			}			

			if (y < 5){
				for (int i = r - 8; i >= 0; i -= 8){
					uint64_t cur_mask = BB_SQUARES[i];

					if (cur_mask & occupied_white){
						{ int blk = ((7 - y) * Config::PPS_ENEMY_BLOCK) / scale; if (Config::PASSER_BLOCK_ADV && y <= 2) blk -= blk * Config::PASSER_BLOCK_ADV / 100; white_adjustment -= blk; }
						//square_values[i] += ((7 - y) * 125);					
					}else if(cur_mask & occupied_black){
						black_adjustment -= ((7 - y) * Config::PPS_OWN_BLOCK) / scale;
						//square_values[i] -= ((7 - y) * 100);						
					} else{

						// Acquire the masks of the pieces on the same rank, file and diagonal as the given square
						uint64_t rank_pieces = BB_RANK_MASKS[i] & occupied;
						uint64_t file_pieces = BB_FILE_MASKS[i] & occupied;
						uint64_t diag_pieces = BB_DIAG_MASKS[i] & occupied;

						// Acquire all attack masks for each piece type
						uint64_t attackers = (
							(BB_KING_ATTACKS[i] & kings) |
							(BB_KNIGHT_ATTACKS[i] & knights) |
							(BB_RANK_ATTACKS[i][rank_pieces] & (queens | rooks)) |
							(BB_FILE_ATTACKS[i][file_pieces] & (queens | rooks)) |
							(BB_DIAG_ATTACKS[i][diag_pieces] & (queens | bishops))
						);

						if (attackers){
							while (attackers) {			
								uint8_t attacker = __builtin_ctzll(attackers); 
								if (BB_SQUARES[attacker] & occupied_white){
									white_adjustment -= ((7 - y) * Config::PPS_ENEMY_ATTACK) / scale;
									//square_values[attacker] += ((7 - y) * 60);
								}else{
									black_adjustment += ((7 - y) * Config::PPS_OWN_ATTACK) / scale;
									//square_values[attacker] += ((7 - y) * 75);
								}
								attackers &= attackers - 1;  
							}
						}
					}
				}
			}
			adjustment += black_adjustment + (std::max(-pawn_rank_bonuses[r],white_adjustment) * Config::PASSER_ENEMY_CREDIT_PCT) / 100;
			bb &= bb - 1;  
		}
	}

	return adjustment;
}



inline int chebyshev_distance(int from_sq, int to_sq) {
    int fx = from_sq % 8, fy = from_sq / 8;
    int tx = to_sq % 8, ty = to_sq / 8;
    return std::max(abs(fx - tx), abs(fy - ty));
}

/* Midgame passer-danger (gated by Config::ENABLE_PASSER_DANGER; see search_engine.h). A passer within
 * 3 steps of promotion is worth far more than the linear rank bonus prices it -- a supported passer two
 * steps out with a passive defender is worth close to a rook. Priced as base[s] * realizability(R) / 256:
 * R starts at 256 and is docked for a quality blockade on the stop square (D1), for each defender-controlled
 * uncontested path square (D2), and credited when the defender king is too far to help (D4). Reuses the
 * precomputed attack_bitmasks (populated by the piece evaluators that run before this), so no new attack
 * generation. Absolute Black-positive convention: a black passer contributes +danger, a white passer
 * -danger. Caller gates on !isEndGame && !g_eval_light. Returns 0 when the gate is off (default). */
/* Per-pawn passer realizability R for the passer at `sq` (`white` = the passer's colour). R starts at 256
 * (fully realizable) and is docked for a quality blockade on the stop square, for each defender-controlled
 * uncontested square along the promotion path, and credited when the defender king is too far to help. Reads
 * the fully-populated attack_bitmasks, so it is only meaningful AFTER all piece evaluators have run (i.e. from
 * the post-loop passes). Returns R in [0, 384]. Shared by passer_danger (near-promotion base pricing) and the
 * ENABLE_PASSER_V3 midgame rank-bonus gate, so both channels price the same board-driven realizability. */
// Blockade quality of the canonical blockader (a knight); also the normaliser for the residual-value scale.
constexpr int PASSER_BLOCK_MAX = 140;

// Diagnostic-only per-passer attribution (see PasserRec in cpp_bitboard.h). Off in search.
PasserRec g_passer_recs[16];
int g_passer_nrec = 0;
bool g_passer_probe = false;
int g_passer_rawR = 0;

void passer_probe_begin(){ g_passer_nrec = 0; g_passer_probe = true; }
void passer_probe_end(){ g_passer_probe = false; }
int passer_probe_count(){ return g_passer_nrec; }
PasserRec passer_probe_get(int i){ return g_passer_recs[i]; }

// Diagnostic-only per-pawn clamp attribution (see PawnClampRec in cpp_bitboard.h). Off in search.
PawnClampRec g_pawn_clamp_recs[16];
int g_pawn_clamp_nrec = 0;
bool g_pawn_clamp_probe = false;

void pawn_clamp_probe_begin(){ g_pawn_clamp_nrec = 0; g_pawn_clamp_probe = true; }
void pawn_clamp_probe_end(){ g_pawn_clamp_probe = false; }
int pawn_clamp_probe_count(){ return g_pawn_clamp_nrec; }
PawnClampRec pawn_clamp_probe_get(int i){ return g_pawn_clamp_recs[i]; }

/*
 * Blockade quality of a passer's stop square: how PERMANENTLY the pawn is held.
 *
 * @param sq     square of the passed pawn
 * @param white  true if the passer is White's
 * @return       0 (stop square empty) .. PASSER_BLOCK_MAX (a knight, the canonical blockader); heavy pieces
 *               score low because they must eventually move. Halved when the blockader is attacked by the
 *               passer's own side, since it can be captured or evicted.
 */
inline int passer_block_quality(int sq, bool white) {
	// Blockade quality by the piece type on the stop square (1=P..6=K): a knight is the canonical blockader,
	// heavy pieces are poor ones. Index 0 = empty stop square (no blockade).
	static constexpr int BLOCK[7] = {0, 100, PASSER_BLOCK_MAX, 110, 60, 50, 100};
	int stop = white ? sq + 8 : sq - 8;
	if (stop < 0 || stop > 63 || !(occupied & BB_SQUARES[stop]))
		return 0;
	int blk = BLOCK[pieceTypeLookUp[stop]];
	if (attack_bitmasks[stop] & (white ? occupied_white : occupied_black))
		blk >>= 1; // the defender's blocker can be captured/evicted
	return blk;
}

inline int passer_realizability_R(int sq, bool white) {
	int R = 256;
	int file = sq & 7;
	if (white) {
		int s = 7 - (sq >> 3);
		int stop = sq + 8;
		int promo = 56 + (sq & 7);
		R -= passer_block_quality(sq, true);
		if (Config::ENABLE_PASSER_V3) {
			// GRADED path safety: net (enemy attackers - own defenders) per path square, stop square weighted
			// worst. Uses our attacker/defender COUNTS (popcount of attack_bitmasks) — SF's binary k made continuous.
			for (int i = stop; i <= promo; i += 8) {
				int contest = std::clamp(__builtin_popcountll(attack_bitmasks[i] & occupied_black)
				                       - __builtin_popcountll(attack_bitmasks[i] & occupied_white), 0, 3);
				R -= (i == stop ? Config::PASSER_CONTEST_STOP : Config::PASSER_CONTEST_PATH) * contest;
			}
			// REAR-FILE control: the first heavy piece behind the passer on its file (clear line). Enemy R/Q
			// holds the passer (dock); own R/Q supports the push (credit).
			for (int rr = (sq >> 3) - 1; rr >= 0; --rr) {
				int rsq = rr * 8 + file;
				if (occupied & BB_SQUARES[rsq]) {
					int pt = pieceTypeLookUp[rsq];
					if (pt == 4 || pt == 5)
						R += (BB_SQUARES[rsq] & occupied_black) ? -Config::PASSER_REAR_ENEMY : Config::PASSER_REAR_OWN;
					break;
				}
			}
			// KING PROXIMITY to the stop square (enemy-king-far dominates; own-king-near helps).
			int ekDist = std::min(chebyshev_distance(__builtin_ctzll(kings & occupied_black), stop), 5);
			int okDist = std::min(chebyshev_distance(__builtin_ctzll(kings & occupied_white), stop), 5);
			R += Config::PASSER_KING_FAR * ekDist - Config::PASSER_KING_HELP * okDist;
		} else {
			for (int i = stop; i <= promo; i += 8)
				if ((attack_bitmasks[i] & occupied_black) && !(attack_bitmasks[i] & occupied_white))
					R -= Config::PASSER_DANGER_D2;
			int dK = chebyshev_distance(__builtin_ctzll(kings & occupied_black), promo);
			if (!Config::ENABLE_PASSER_V2)  // king dimension owned solely by passer_realizability_delta
				R += std::clamp((dK - s - 1) * Config::PASSER_DANGER_D4, 0, 96);
		}
	} else {
		int s = sq >> 3;
		int stop = sq - 8;
		int promo = sq & 7;
		R -= passer_block_quality(sq, false);
		if (Config::ENABLE_PASSER_V3) {
			for (int i = stop; i >= promo; i -= 8) {
				int contest = std::clamp(__builtin_popcountll(attack_bitmasks[i] & occupied_white)
				                       - __builtin_popcountll(attack_bitmasks[i] & occupied_black), 0, 3);
				R -= (i == stop ? Config::PASSER_CONTEST_STOP : Config::PASSER_CONTEST_PATH) * contest;
			}
			for (int rr = (sq >> 3) + 1; rr <= 7; ++rr) {
				int rsq = rr * 8 + file;
				if (occupied & BB_SQUARES[rsq]) {
					int pt = pieceTypeLookUp[rsq];
					if (pt == 4 || pt == 5)
						R += (BB_SQUARES[rsq] & occupied_white) ? -Config::PASSER_REAR_ENEMY : Config::PASSER_REAR_OWN;
					break;
				}
			}
			int ekDist = std::min(chebyshev_distance(__builtin_ctzll(kings & occupied_white), stop), 5);
			int okDist = std::min(chebyshev_distance(__builtin_ctzll(kings & occupied_black), stop), 5);
			R += Config::PASSER_KING_FAR * ekDist - Config::PASSER_KING_HELP * okDist;
		} else {
			for (int i = stop; i >= promo; i -= 8)
				if ((attack_bitmasks[i] & occupied_white) && !(attack_bitmasks[i] & occupied_black))
					R -= Config::PASSER_DANGER_D2;
			int dK = chebyshev_distance(__builtin_ctzll(kings & occupied_white), promo);
			if (!Config::ENABLE_PASSER_V2)  // king dimension owned solely by passer_realizability_delta
				R += std::clamp((dK - s - 1) * Config::PASSER_DANGER_D4, 0, 96);
		}
	}
	g_passer_rawR = R;   // diagnostic only: the clamp below erases how far past 0 the assessment went
	return std::clamp(R, 0, Config::PASSER_R_MAX);
}

inline int passer_danger(uint64_t white_passed_pawns, uint64_t black_passed_pawns) {
	const int base[4] = {0, Config::PASSER_DANGER_BASE1, Config::PASSER_DANGER_BASE2, Config::PASSER_DANGER_BASE3};
	int danger = 0;

	// White passers promote toward rank 7; steps-to-promote s = 7 - rank.
	uint64_t bb = white_passed_pawns;
	while (bb) {
		int sq = __builtin_ctzll(bb); bb &= bb - 1;
		int s = 7 - (sq >> 3);
		if (s < 1 || s > 3)
			continue;
		int R = passer_realizability_R(sq, true);
		danger -= std::min((base[s] * R) >> 8, 4000); // white passer favours White (negative)
	}

	// Black passers promote toward rank 0; steps-to-promote s = rank.
	bb = black_passed_pawns;
	while (bb) {
		int sq = __builtin_ctzll(bb); bb &= bb - 1;
		int s = sq >> 3;
		if (s < 1 || s > 3)
			continue;
		int R = passer_realizability_R(sq, false);
		danger += std::min((base[s] * R) >> 8, 4000); // black passer favours Black (positive)
	}

	return danger;
}

/* Centralized passed-pawn valuation (ENABLE_PASSER_V3). One home for the passer's worth: base rank magnitude,
 * phase-blended (eg >> mg like SF/Ethereal), gated multiplicatively by the per-pawn board realizability R
 * (path-safety + blockade + — folded in later — rear-file control and king-proximity). Runs post-loop so
 * attack_bitmasks + the passed bitboards are complete. Exports each passer's priced value into priced_passer[]
 * (the single source of truth capgains reads). Absolute Black-positive: a white passer contributes NEGATIVE,
 * a black passer POSITIVE. Returns the aggregate. Additive king-race / support terms are added in later,
 * themselves R-gated so nothing leaks past a dead (R~0) passer. */
inline int evaluate_passers(uint64_t white_passed_pawns, uint64_t black_passed_pawns, int phase_score, bool turn) {
	int agg = 0;
	uint64_t bb = white_passed_pawns | black_passed_pawns;
	while (bb) {
		int sq = __builtin_ctzll(bb); bb &= bb - 1;
		bool white = BB_SQUARES[sq] & occupied_white;
		// Advancement rank 0..7 toward promotion (white promotes at rank 7, black at rank 0).
		int rank = white ? (sq >> 3) : (7 - (sq >> 3));
		// Base magnitude: blend the midgame and endgame passer rank tables by phase (0=open .. 128=deep eg).
		int mag = ((passed_midgame_pawn_rank_bonus[rank] * (128 - phase_score)
		         + endgame_pawn_rank_bonus[rank] * phase_score) / 128) * Config::PASSER_MAG_SCALE / 100;
		// Per-pawn realizability, upside kept conservative to start (over-valuation is the historical failure).
		int R = std::min(passer_realizability_R(sq, white), Config::PASSER_R_CAP);
		// Candidate passers (flagged only via the SF path) still face an un-won stopper pawn, which R never
		// docks (it scores enemy pieces, not pawns); dock them here so they are not priced as clean passers.
		if (candidate_passed_pawns & BB_SQUARES[sq]) R = std::max(0, R - Config::PASSER_CANDIDATE_DOCK);
		// Floor-first for ADVANCED passers: SF11/SF15/Ethereal grant the rank table UNCONDITIONALLY (realizability
		// is additive upside, never a total discount) -- a pawn one step from promotion stays dangerous even when
		// contested. Our multiplicative R can drop to ~0, blinding us to enemy runners. Keep a rank-rising floor:
		// index 6 = 7th rank (most advanced), 5 = 6th. Default 0 = byte-identical.
		if (rank >= 5) {
			int rf = (rank >= 6) ? Config::PASSER_RFLOOR_R6 : Config::PASSER_RFLOOR_R5;
			if (R < rf) R = rf;
		}
		// UNCONDITIONAL base, matching SF11 and SF15.1 (invariant across both): `bonus = PassedRank[r]` is
		// granted outright and the ENTIRE safety analysis sits inside `if (pos.empty(blockSq))`, so SF
		// WITHHOLDS the advancement bonus when the stop square is occupied but never SUBTRACTS. It has no
		// blockade penalty at all -- our `BLOCK[]` docking has no counterpart there.
		// ⚠️ Deliberately NOT scaled by blockade quality: the first attempt scaled the residual by
		// (BLOCK_MAX - blk), which gave the residual to UNBLOCKED passers (already high R) and withheld it
		// from blockaded ones -- exactly inverted from SF, and it degraded held-out accuracy monotonically.
		int base = mag * Config::PASSER_RESID_PCT / 100;
		// ORDINARY-PAWN FLOOR. Under V3 the pawn loop DEFERS the rank bonus for a flagged passer and pays
		// nothing, so `mag * R/256` is the sole payer -- and once R falls below ~21/256 the passer collects
		// LESS than the same pawn would have earned for NOT being passed (measured: w1's f2 on the 6th took
		// 6 mp where default_midgame_pawn_rank_bonus[6] = 90). Being recognised as passed must never make a
		// pawn worth less. R then interpolates between ordinary-pawn value and full passer value instead of
		// between ZERO and it, which is what "realizability scales the passer BONUS" was always meant to say.
		// ⚠️ Aggregate-neutral by construction: healthy passers already exceed the floor, so only the
		// collapsed tail moves, and the CEILING is untouched (unlike every failed unconditional-base arm).
		if (Config::ENABLE_PASSER_ORD_FLOOR) {
			int ord = default_midgame_pawn_rank_bonus[rank];
			if (base < ord) base = std::min(ord, mag);   // never exceed the passer's own magnitude
		}
		int val = base + (mag - base) * R / 256;
		// King-race, added SOFT-GATED by R so it cannot leak past a stopped passer but a mostly-realizable one
		// still gets it (fable's operator fix). Owner-oriented positive magnitude; sign applied below.
		val += passer_king_race_one(sq, white, turn) * std::max(R, Config::PASSER_R_FLOOR) / 256;
		// Branch-hinted like record_pawn_clamp: this sits in the per-passer loop, so the DISABLED path must
		// cost one predictable test. passer_block_quality() is called inside the block, never when off.
		if (__builtin_expect(g_passer_probe, 0) && g_passer_nrec < 16) {
			PasserRec &pr = g_passer_recs[g_passer_nrec++];
			pr.sq = sq; pr.white = white ? 1 : 0; pr.rank = rank;
			pr.mag = mag; pr.R = R; pr.rawR = g_passer_rawR;
			pr.blk = passer_block_quality(sq, white); pr.val = val;
		}
		priced_passer[sq] = val;
		agg += white ? -val : val;
	}
	return agg;
}

inline bool is_practically_drawn(int pieceNum) {
    uint64_t no_king_mask = occupied & ~kings;
	//std::cout << "AAA: " << pieceNum<< std::endl;
    
	// King vs. King, King+Bishop vs. King, King+Knight vs. King
	if (__builtin_popcountll(occupied_white) == __builtin_popcountll(occupied_black)) {
		if (no_king_mask == bishops || no_king_mask == knights)
			return true;
	}

	// King + one minor piece vs King
	if (__builtin_popcountll(bishops) == 1 && no_king_mask == bishops)
		return true;

	if (__builtin_popcountll(knights) == 1 && no_king_mask == knights)
		return true;

	/* bool white_has_minor = (__builtin_popcountll(knights & occupied_white) == 1 ||
                        __builtin_popcountll(bishops & occupied_white) == 1);
	bool black_has_minor = (__builtin_popcountll(knights & occupied_black) == 1 ||
							__builtin_popcountll(bishops & occupied_black) == 1);

	bool white_has_pawn = (__builtin_popcountll(pawns & occupied_white) == 1);
	bool black_has_pawn = (__builtin_popcountll(pawns & occupied_black) == 1);

	// No other material on the board
	bool only_minor_and_pawn_exist = __builtin_popcountll(occupied & ~(kings | pawns | knights | bishops)) == 0;

	// Now apply draw condition
	if (only_minor_and_pawn_exist) {
		if ((white_has_minor && black_has_pawn) ||
			(black_has_minor && white_has_pawn)) {
			return true; // minor piece vs lone pawn is practically drawn
		}
	} */


	if (no_king_mask == 0)
		return true;

	// King + lone Rook Pawn vs King — the basic rook-pawn draw, absent from the bishop/knight rook-pawn
	// cases below. Drawn when the defending king reaches the promotion corner no later than the pawn or
	// the attacking king (chebyshev opposition); the attacker has no room on the rook-file edge to evict
	// it. Validated against a full KPvK retrograde oracle: no won position is flagged drawn.
	if (Config::ENABLE_RP_KPK_DRAW &&
		no_king_mask == pawns &&
		__builtin_popcountll(pawns) == 1 &&
		((pawns & BB_FILE_A) || (pawns & BB_FILE_H)))
	{
		bool pawn_is_white = (pawns & occupied_white);
		int pawn_square = __builtin_ctzll(pawns);
		int promotion_square = (pawns & BB_FILE_A) ?
								(pawn_is_white ? 56 : 0) :
								(pawn_is_white ? 63 : 7);

		uint64_t white_king_bb = kings & occupied_white;
		uint64_t black_king_bb = kings & occupied_black;
		int white_king_sq = __builtin_ctzll(white_king_bb);
		int black_king_sq = __builtin_ctzll(black_king_bb);

		int attacker_king_sq = pawn_is_white ? white_king_sq : black_king_sq;
		int defender_king_sq = pawn_is_white ? black_king_sq : white_king_sq;

		int defender_dist = chebyshev_distance(defender_king_sq, promotion_square);
		int attacker_dist = chebyshev_distance(attacker_king_sq, promotion_square);
		int pawn_dist = chebyshev_distance(pawn_square, promotion_square);

		if (defender_dist <= std::min(pawn_dist, attacker_dist))
			return true;
	}

	// Bishop + Rook Pawn special case
	//std::cout << "AAA" << std::endl;
	if ((no_king_mask == (bishops | pawns)) &&
		(__builtin_popcountll(bishops) == 1) &&
		(__builtin_popcountll(pawns) == 1)) {
		//std::cout << "BBB" << std::endl;
		//bool bishop_is_white = (bishops & occupied_white);
		bool pawn_is_white = (pawns & occupied_white);

		int bishop_square = __builtin_ctzll(bishops);
		bool bishop_square_color = is_white_square(bishop_square);

		int pawn_square = __builtin_ctzll(pawns);
		int promotion_square = (pawns & BB_FILE_A) ?
								(pawn_is_white ? 56 : 0) :
								(pawn_is_white ? 63 : 7);

		if (!((pawns & BB_FILE_A) || (pawns & BB_FILE_H)))
			return false; // Not a rook pawn
		//std::cout << "CCC" << std::endl;
		bool promotion_color = is_white_square(promotion_square);
		if (bishop_square_color != promotion_color) {
			// Now check king proximity
			uint64_t white_king_bb = kings & occupied_white;
			uint64_t black_king_bb = kings & occupied_black;

			int white_king_sq = __builtin_ctzll(white_king_bb);
			int black_king_sq = __builtin_ctzll(black_king_bb);

			int attacker_king_sq = pawn_is_white ? white_king_sq : black_king_sq;
			int defender_king_sq = pawn_is_white ? black_king_sq : white_king_sq;

			int defender_dist = chebyshev_distance(defender_king_sq, promotion_square);
			int attacker_dist = chebyshev_distance(attacker_king_sq, promotion_square);
			int pawn_dist = chebyshev_distance(pawn_square, promotion_square);
			//std::cout << "DDD" << std::endl;
			if (defender_dist <= std::min(pawn_dist, attacker_dist))
				return true; // Drawn by opposition
			//std::cout << "EEE" << std::endl;
		}
	}

	// Rook and Bishop vs Rook — known theoretical draw in most cases
	if (__builtin_popcountll(no_king_mask) == 3 &&
		__builtin_popcountll(rooks) == 2 &&
		__builtin_popcountll(bishops) == 1)
	{
		int white_rooks = __builtin_popcountll(rooks & occupied_white);
		int black_rooks = __builtin_popcountll(rooks & occupied_black);
		int white_bishops = __builtin_popcountll(bishops & occupied_white);
		int black_bishops = __builtin_popcountll(bishops & occupied_black);

		if ((white_rooks == 1 && white_bishops == 1 && black_rooks == 1 && black_bishops == 0) ||
			(black_rooks == 1 && black_bishops == 1 && white_rooks == 1 && white_bishops == 0))
		{
			return true;
		}
	}

	// Rook and Knight vs Rook — known theoretical draw in most cases
	if (__builtin_popcountll(no_king_mask) == 3 &&
		__builtin_popcountll(rooks) == 2 &&
		__builtin_popcountll(knights) == 1)
	{
		int white_rooks = __builtin_popcountll(rooks & occupied_white);
		int black_rooks = __builtin_popcountll(rooks & occupied_black);
		int white_knights = __builtin_popcountll(knights & occupied_white);
		int black_knights = __builtin_popcountll(knights & occupied_black);

		if ((white_rooks == 1 && white_knights == 1 && black_rooks == 1 && black_knights == 0) ||
			(black_rooks == 1 && black_knights == 1 && white_rooks == 1 && white_knights == 0))
		{
			return true;
		}
	}

	// Bare rook vs bare minor (KRKN / KRKB) — a theoretical draw; the lone minor + king holds
	if (__builtin_popcountll(no_king_mask) == 2 &&
		__builtin_popcountll(rooks) == 1 &&
		(__builtin_popcountll(knights) == 1 || __builtin_popcountll(bishops) == 1))
	{
		uint64_t minor = knights | bishops;
		bool rook_is_white  = (rooks & occupied_white) != 0;
		bool minor_is_white = (minor & occupied_white) != 0;
		// Opposite sides => one side has the lone rook, the other the lone minor (drawn). Same side
		// would be R+minor vs lone king (a win), which this guard correctly leaves un-flagged.
		if (rook_is_white != minor_is_white)
			return true;
	}

	// Bishop vs Pawn (where the pawn cannot promote)
	if (__builtin_popcountll(no_king_mask) == 2 &&
		__builtin_popcountll(bishops) == 1 &&
		__builtin_popcountll(pawns) == 1)
	{
		bool bishop_is_white = (bishops & occupied_white);
		bool pawn_is_white = (pawns & occupied_white);

		// Must be opposite colors for bishop vs pawn
		if (bishop_is_white != pawn_is_white)
		{
			int bishop_square = __builtin_ctzll(bishops);
			int pawn_square = __builtin_ctzll(pawns);
			bool bishop_square_color = is_white_square(bishop_square);

			// Check if pawn is on rook file (A or H)
			if ((pawns & BB_FILE_A) || (pawns & BB_FILE_H)) {
				int promotion_square = (pawns & BB_FILE_A) ?
										(pawn_is_white ? 56 : 0) :
										(pawn_is_white ? 63 : 7);

				bool promotion_square_color = is_white_square(promotion_square);

				// If bishop is on opposite color as promotion square
				if (bishop_square_color != promotion_square_color) {

					// Get king squares
					uint64_t white_king_bb = kings & occupied_white;
					uint64_t black_king_bb = kings & occupied_black;
					int white_king_sq = __builtin_ctzll(white_king_bb);
					int black_king_sq = __builtin_ctzll(black_king_bb);

					int attacker_king_sq = pawn_is_white ? white_king_sq : black_king_sq;
					int defender_king_sq = pawn_is_white ? black_king_sq : white_king_sq;

					int defender_dist = chebyshev_distance(defender_king_sq, promotion_square);
					int attacker_dist = chebyshev_distance(attacker_king_sq, promotion_square);
					int pawn_dist = chebyshev_distance(pawn_square, promotion_square);

					// Defender has opposition or equal distance to block promotion
					if (defender_dist <= std::min(pawn_dist, attacker_dist)) {
						return true; // Practically drawn
					}
				}
			}
		}
	}

	// Knight vs Pawn (where the pawn cannot promote)
	if (__builtin_popcountll(no_king_mask) == 2 &&
		__builtin_popcountll(knights) == 1 &&
		__builtin_popcountll(pawns) == 1)
	{
		bool knight_is_white = (knights & occupied_white);
		bool pawn_is_white = (pawns & occupied_white);

		// Must be opposite sides
		if (knight_is_white != pawn_is_white)
		{
			int knight_square = __builtin_ctzll(knights);
			int pawn_square = __builtin_ctzll(pawns);

			// Only consider rook pawns
			if ((pawns & BB_FILE_A) || (pawns & BB_FILE_H)) {
				int promotion_square = (pawns & BB_FILE_A) ?
										(pawn_is_white ? 56 : 0) :
										(pawn_is_white ? 63 : 7);

				// Get kings
				uint64_t white_king_bb = kings & occupied_white;
				uint64_t black_king_bb = kings & occupied_black;
				int white_king_sq = __builtin_ctzll(white_king_bb);
				int black_king_sq = __builtin_ctzll(black_king_bb);

				int attacker_king_sq = pawn_is_white ? white_king_sq : black_king_sq;
				int defender_king_sq = pawn_is_white ? black_king_sq : white_king_sq;

				int defender_dist = chebyshev_distance(defender_king_sq, promotion_square);
				int attacker_dist = chebyshev_distance(attacker_king_sq, promotion_square);
				int pawn_dist = chebyshev_distance(pawn_square, promotion_square);

				// If defender controls promotion square and attacker too far
				if (defender_dist <= std::min(pawn_dist, attacker_dist) &&
					chebyshev_distance(knight_square, promotion_square) > 2) {
					return true;
				}
			}
		}
	}


    
    return false;
}



inline void print_bitboard(uint64_t bb, const std::string& label) {
    std::cout << label << ":\n";
    for (int rank = 7; rank >= 0; --rank) {
        for (int file = 0; file < 8; ++file) {
            int sq = rank * 8 + file;
            std::cout << ((bb >> sq) & 1ULL ? "1 " : ". ");
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}


/*
	Position-complexity scalar: how CONVERTIBLE is a nominal advantage here?

	Ported form, our constants. Every input is a structural convertibility signal -- pawns to make a
	passer from, wings to attack on, king geometry, whether any pieces remain. None of them measures
	attacking chances, which is why Stockfish renamed its own version from `initiative` to `winnable`.
	Returns raw complexity units; the caller converts to millipawns and applies the sign-preserving cap.

	Cold tail: called once per eval, integer only, no allocation.
*/
inline int position_complexity(uint64_t white_passed_pawns, uint64_t black_passed_pawns){

	const uint64_t queen_side = BB_FILES[0] | BB_FILES[1] | BB_FILES[2] | BB_FILES[3];
	const uint64_t king_side  = BB_FILES[4] | BB_FILES[5] | BB_FILES[6] | BB_FILES[7];

	int passed_count = __builtin_popcountll(white_passed_pawns | black_passed_pawns);
	int pawn_count   = __builtin_popcountll(pawns);
	bool both_flanks = (pawns & queen_side) && (pawns & king_side);

	uint8_t wk = __builtin_ctzll(occupied_white & kings);
	uint8_t bk = __builtin_ctzll(occupied_black & kings);
	int wk_file = wk & 7, wk_rank = wk >> 3;
	int bk_file = bk & 7, bk_rank = bk >> 3;

	// SF15.1's revision: file distance plus a SIGNED rank difference, so this knows WHICH king is
	// advanced rather than only how far apart they are. SF11 used minus the absolute rank distance.
	int outflanking = std::abs(wk_file - bk_file) + (wk_rank - bk_rank);
	bool infiltration = (wk_rank > 3) || (bk_rank < 4);
	bool almost_unwinnable = (outflanking < 0) && !both_flanks;

	int npm = __builtin_popcountll(knights) * values[KNIGHT]
	        + __builtin_popcountll(bishops) * values[BISHOP]
	        + __builtin_popcountll(rooks)   * values[ROOK]
	        + __builtin_popcountll(queens)  * values[QUEEN];

	return Config::WINNAB_PASSED   * passed_count
	     + Config::WINNAB_PAWNS    * pawn_count
	     + Config::WINNAB_OUTFLANK * outflanking
	     + Config::WINNAB_FLANKS   * (both_flanks ? 1 : 0)
	     + Config::WINNAB_INFILT   * (infiltration ? 1 : 0)
	     + Config::WINNAB_NO_NPM   * (npm == 0 ? 1 : 0)
	     - Config::WINNAB_UNWINNABLE * (almost_unwinnable ? 1 : 0)
	     + Config::WINNAB_TENSION  * g_capg_tension
	     - Config::WINNAB_BASE;
}

/*
	Pawn-structure closedness index, 0 (wide open) .. 8 (fully closed).

	Ethereal's form; Stockfish has no analogue. Drives the knight/rook imbalance tables and the bishop
	colour-complex modulator. Rammed pawns are pawns directly blocked by an enemy pawn -- a shift and a
	mask; open files are counted over the eight file masks. Cold tail, once per eval.
*/
inline int pawn_closedness(){
	uint64_t wp = occupied_white & pawns;
	uint64_t bp = occupied_black & pawns;
	int rammed = __builtin_popcountll(wp & (bp >> 8));      // white pawns with a black pawn directly ahead
	int open_files = 0;
	for (int f = 0; f < 8; f++)
		if (!(pawns & BB_FILES[f])) open_files++;
	int c = (__builtin_popcountll(pawns) + 3 * rammed - 4 * open_files) / 3;
	return std::max(0, std::min(8, c));
}

// Continuous endgame convertibility scale in [DRAW_SCALE_FLOOR, 1] — the graded companion to
// is_practically_drawn (env-gated; see ENABLE_ENDGAME_SCALE). Damps a material/placement lead toward
// draw when the remaining force can't realistically convert it (a bare minor, opposite-coloured
// bishops), and pulls back toward 1 when the winning side has an advanced passed pawn (the primary
// conversion mechanism). It is multiplied into `total`, so a balanced (~0) eval is untouched, and any
// edge above a minor (KQ/KR/KBN vs K) keeps s=1 — genuine wins are never damped.
constexpr double DRAW_SCALE_FLOOR = 0.25;

inline double endgame_convertibility_scale(uint64_t white_passed_pawns, uint64_t black_passed_pawns){
	int wNP = __builtin_popcountll(occupied_white & knights) * values[KNIGHT]
	        + __builtin_popcountll(occupied_white & bishops) * values[BISHOP]
	        + __builtin_popcountll(occupied_white & rooks)   * values[ROOK]
	        + __builtin_popcountll(occupied_white & queens)  * values[QUEEN];
	int bNP = __builtin_popcountll(occupied_black & knights) * values[KNIGHT]
	        + __builtin_popcountll(occupied_black & bishops) * values[BISHOP]
	        + __builtin_popcountll(occupied_black & rooks)   * values[ROOK]
	        + __builtin_popcountll(occupied_black & queens)  * values[QUEEN];
	int wP = __builtin_popcountll(occupied_white & pawns);
	int bP = __builtin_popcountll(occupied_black & pawns);

	// The materially-stronger side (whose lead we're judging); ties broken by pawn count.
	bool white_stronger = (wNP != bNP) ? (wNP > bNP) : (wP >= bP);
	int edge = wNP > bNP ? (wNP - bNP) : (bNP - wNP);
	int winnerPawns = white_stronger ? wP : bP;
	uint64_t winnerPassers = white_stronger ? white_passed_pawns : black_passed_pawns;
	int totalPawns = wP + bP;

	double s = 1.0;

	// A lead of at most one minor (but a real lead, not equal material), with little/no pawns: can't
	// mate, can't promote -> hard damp. Equal material (edge == 0) is left to the OCB rule below.
	if (edge > 0 && edge <= values[BISHOP]){
		if (winnerPawns == 0)
			s = std::min(s, DRAW_SCALE_FLOOR);
		else if (winnerPawns <= 2)
			s = std::min(s, 0.45 + 0.18 * winnerPawns);
	}

	// Opposite-coloured bishops (one each, opposite colours, no other pieces): drawish, climbs with pawns.
	if (wNP == values[BISHOP] && bNP == values[BISHOP] && __builtin_popcountll(bishops) == 2 &&
	    is_white_square(__builtin_ctzll(occupied_white & bishops)) !=
	    is_white_square(__builtin_ctzll(occupied_black & bishops)))
		s = std::min(s, 0.35 + 0.09 * totalPawns);

	// A winning passed pawn is the main conversion lever -> pull back toward 1 by its advancement.
	if (winnerPassers){
		int best = 0;
		uint64_t bb = winnerPassers;
		while (bb){
			int rank = __builtin_ctzll(bb) >> 3;
			int adv = white_stronger ? rank : (7 - rank);   // 0..6, 6 = one square from promotion
			if (adv > best) best = adv;
			bb &= bb - 1;
		}
		if (best >= 6) return 1.0;
		if (best >= 5) s = std::max(s, 0.85);
		else if (best >= 4) s = std::max(s, 0.65);
	}

	return s < DRAW_SCALE_FLOOR ? DRAW_SCALE_FLOOR : (s > 1.0 ? 1.0 : s);
}

// Realizability factor (over 256; 256 = full) that scales down the offense-vs-defense IMBALANCE bonus when
// the attack is unconvertible. Composed as a SUM of cheap signal discounts; each signal's knob defaults to 0
// so discount=0 -> R=256 -> byte-identical. Shift-based (no division); the caller gates on the knobs so an
// all-default build never calls this. attacker_material_edge is the attacking side's (own - enemy) material.
inline int realizability_factor(int attacker_material_edge, int phase_score){
	int discount = 0;                                                          // in /256 units
	int mat_def = std::max(0, Config::REALIZ_MAT_THRESH - attacker_material_edge);   // under-backed attack
	discount += (Config::REALIZ_MAT_K   * mat_def)     >> 12;                  // pawn=1000 -> /256 units
	discount += (Config::REALIZ_PHASE_K * phase_score) >> 7;                   // phase_score 0..128
	return std::max(Config::REALIZ_FLOOR, 256 - discount);                     // discount>=0 -> R<=256
}

/*
	Offense-vs-defense IMBALANCE ("who wins the pressure battle"), from the O/D accumulators built during
	the per-piece loop. The legacy form is LINEAR and UNBOUNDED (diff * IMBALANCE_SCALE), which makes it
	proportional to -- and thus COLLINEAR with -- the same attackingLayer cells already added to `total`
	per-piece: the fit cannot separate the two, and the term reshuffles moves without adding net signal.
	The bounded modes keep the idea (reward the dominant side) but SATURATE, so the term stops tracking the
	raw magnitude and becomes a genuinely different-shaped signal (identifiable + situationally distinct).
	  MODE 0 = legacy linear (default, byte-identical)
	  MODE 1 = dominance RATIO: CAP * diff / (off + def), floored -> scale-invariant across phase/material
	  MODE 2 = dynamic KNEE by phase: CAP * diff / (diff + KNEE*(128-phase)/128) -> saturates, threshold
	           shrinks toward the endgame where the raw pressure sums are smaller
	Realizability (convertibility + phase discount) multiplies the result in every mode; gated off => 256.
	`off`/`def` are the attacker's offense vs the defender's defense; `mat_edge` is the attacker's material
	edge for realizability. Callers gate on off>def, so diff>0 at every call.
*/
inline int ovd_imbalance(int off, int def, int phase_score, int mat_edge){
	int diff = off - std::max(def, 0);
	if (diff <= 0) return 0;
	int imb;
	if (Config::OVD_BOUNDED_MODE == 1){
		int denom = off + std::max(def, 0);
		if (denom < Config::OVD_DENOM_FLOOR) denom = Config::OVD_DENOM_FLOOR;
		imb = Config::OVD_CAP * diff / denom;                              // bounded [0, CAP]
	} else if (Config::OVD_BOUNDED_MODE == 2){
		int knee = Config::OVD_KNEE * (128 - phase_score) / 128;           // larger opening, smaller endgame
		if (knee < 1) knee = 1;
		imb = Config::OVD_CAP * diff / (diff + knee);                      // saturates toward CAP
	} else {
		imb = diff * Config::IMBALANCE_SCALE;                              // MODE 0: legacy linear (byte-id)
	}
	if (Config::REALIZ_MAT_K | Config::REALIZ_PHASE_K)
		imb = (imb * realizability_factor(mat_edge, phase_score)) >> 8;
	return imb;
}

// Bounded/saturating CENTRAL differential (gated CENTRAL_BOUNDED_MODE). MODE 0 is handled at the call site
// (the exact legacy phase-stepped hard clamp -> byte-identical). The regime probe (2026-08-10,
// diagnostics/_central_regime.py, diverse_corpus) found central is already SATURATED in the opening (75%)
// but LINEAR/collinear in the midgame (66%) and ÷4-attenuated in the endgame -- so the phase SLOPE
// (×3/2 .. ÷4) is legitimate phase weighting and is PRESERVED; only the HARD CAP is replaced by a smooth
// knee, which rounds the sub-cap regime so the term stops being exactly proportional to central_score
// (de-correlated from the base placement cells -> identifiable for the retune).
//   MODE 1 = fixed knee   : cap * mag / (mag + KNEE)
//   MODE 2 = dynamic knee : cap * mag / (mag + KNEE*(128-phase)/128) -> later saturation in the opening
//            (where central control is most decisive), sharper in the endgame (already attenuated)
// CENTRAL_CAP scales the ceiling (100 = the legacy 400/350/300/300). Result carries central_score's sign.
inline int central_bounded(int raw, int phase_score){
	int pre, cap;
	if (phase_score < 20)      { pre = (raw * 3) / 2; cap = 400; }
	else if (phase_score < 31) { pre = raw;           cap = 350; }
	else if (phase_score < 45) { pre = raw / 2;       cap = 300; }
	else                       { pre = raw / 4;       cap = 300; }
	cap = cap * Config::CENTRAL_CAP / 100;
	int mag = pre < 0 ? -pre : pre;
	int knee = Config::CENTRAL_KNEE;
	if (Config::CENTRAL_BOUNDED_MODE == 2){
		knee = Config::CENTRAL_KNEE * (128 - phase_score) / 128;   // larger opening, smaller endgame
		if (knee < 1) knee = 1;
	}
	int sat = (mag + knee) ? (cap * mag / (mag + knee)) : 0;       // 0..cap, saturating
	return pre < 0 ? -sat : sat;
}

// Dynamic conditional-eval layer: a generic term-gain (over 256; 256 = neutral) that blends up to two
// cheap detector signals onto a 256 base, clamped to [MOD_FLOOR, MOD_CEIL]. Each signal contributes
// (knob * signal) >> shift; a zero knob contributes nothing. Integer/bitwise (no division, no float).
// Callers gate on the relevant knob(s) so an all-default build never invokes this -> byte-identical.
// Apply at a universal-term accumulation site as: termval = (termval * mod_gain(...)) >> 8.
inline int mod_gain(int k1, int sig1, int sh1, int k2, int sig2, int sh2){
	int g = 256 + ((k1 * sig1) >> sh1) + ((k2 * sig2) >> sh2);
	if (g < Config::MOD_FLOOR) g = Config::MOD_FLOOR;
	if (g > Config::MOD_CEIL)  g = Config::MOD_CEIL;
	return g;
}

int cheap_eval(uint64_t pawnsMask, uint64_t knightsMask, uint64_t bishopsMask, uint64_t rooksMask, uint64_t queensMask, uint64_t kingsMask, uint64_t occupied_whiteMask, uint64_t occupied_blackMask){

	/*
		Cheap static-eval surrogate: material + piece-square tables only. Skips every expensive term
		(attack layer, per-piece mobility, capture gains, latent threat, advanced endgame) and their
		global-state machinery, so it is far cheaper than placement_and_piece_eval. Black-positive, in
		the same convention as the full eval BEFORE the Config::side_to_play flip (white subtracts value
		+ placement, black adds). Used ONLY for the improving heuristic, which needs the SIGN of the eval
		trend (rising vs 2 plies ago), not an accurate value -- so the dropped terms don't matter.
	*/

	int total = 0;
	const uint64_t typeMasks[6] = {pawnsMask, knightsMask, bishopsMask, rooksMask, queensMask, kingsMask};
	for (int t = 0; t < 6; ++t){
		uint64_t wb = typeMasks[t] & occupied_whiteMask;
		while (wb){
			uint8_t sq = __builtin_ctzll(wb);
			wb &= wb - 1;
			total -= values[t + 1];
			total -= whitePlacementLayer[t][sq & 7][sq >> 3];
		}
		uint64_t bb = typeMasks[t] & occupied_blackMask;
		while (bb){
			uint8_t sq = __builtin_ctzll(bb);
			bb &= bb - 1;
			total += values[t + 1];
			total += blackPlacementLayer[t][sq & 7][sq >> 3];
		}
	}
	return total;
}

/*
	Static-eval ARM dispatch (Config::EVAL_ARM). Returns ABSOLUTE Black-positive milli-pawns for a
	NON-TERMINAL position, exactly as v1 always has -- mate/stalemate are resolved by the caller and the
	single side-to-move flip happens once, outside, at search_engine.cpp:8910.

	WHY THE DISPATCH LIVES HERE and not at get_board_evaluation, where the oracle intercepts: search reaches
	the eval through get_board_evaluation, but ~172 files in diagnostics/ and selfplay/ reach it through
	ChessAI.ev / ChessAI.ev_breakdown instead. Gating at the search seam would leave every one of those
	instruments measuring v1 while reporting "no change" -- a silent false pass on the very tools that judge
	the rebuild. Dispatching here switches BOTH doors with one knob and needs no call-site edits.

	Arm 0 is byte-identical: v1's body below is unchanged text, this dispatcher writes nothing and allocates
	nothing, and Config::EVAL_ARM is assigned only inside initialize_engine's once-guard, before any eval.

	⚠️ A plain branch, deliberately, not a function pointer: we build -Ofast -flto
	-fno-semantic-interposition so cross-TU calls stay direct and IPA-visible, and an indirect call through a
	mutable global is opaque at all 16 search call sites -- that would risk cost in the arm required to be
	free, to buy an immutability the initialize_engine once-guard already provides.

	Cost: one predicted compare per eval on the default arm.
*/
int placement_and_piece_eval(int moveNum, bool turn, uint64_t pawnsMask, uint64_t knightsMask, uint64_t bishopsMask, uint64_t rooksMask, uint64_t queensMask, uint64_t kingsMask, uint64_t occupied_whiteMask, uint64_t occupied_blackMask, uint64_t occupiedMask, uint64_t castlingRights){

	if (__builtin_expect(Config::EVAL_ARM == 0, 1))
		return placement_and_piece_eval_v1(moveNum, turn, pawnsMask, knightsMask, bishopsMask, rooksMask, queensMask, kingsMask, occupied_whiteMask, occupied_blackMask, occupiedMask, castlingRights);

	if (Config::EVAL_ARM == 2){
		// SHADOW. v1 runs FIRST and its value is what we return, so search behaviour is v1's exactly; v2 is
		// then run purely for the delta record. ☠️ If v2 writes any global v1 reads, v1's result moves and
		// the bench falls off 35,310,778 -- that divergence IS the purity test, so never "fix" it by
		// reordering these two calls or by snapshotting state between them.
		int v1 = placement_and_piece_eval_v1(moveNum, turn, pawnsMask, knightsMask, bishopsMask, rooksMask, queensMask, kingsMask, occupied_whiteMask, occupied_blackMask, occupiedMask, castlingRights);
		int v2 = placement_and_piece_eval_v2(moveNum, turn, pawnsMask, knightsMask, bishopsMask, rooksMask, queensMask, kingsMask, occupied_whiteMask, occupied_blackMask, occupiedMask, castlingRights);
		eval_v2_shadow_record(v1, v2);
		return v1;
	}

	return placement_and_piece_eval_v2(moveNum, turn, pawnsMask, knightsMask, bishopsMask, rooksMask, queensMask, kingsMask, occupied_whiteMask, occupied_blackMask, occupiedMask, castlingRights);
}

int placement_and_piece_eval_v1(int moveNum, bool turn, uint64_t pawnsMask, uint64_t knightsMask, uint64_t bishopsMask, uint64_t rooksMask, uint64_t queensMask, uint64_t kingsMask, uint64_t occupied_whiteMask, uint64_t occupied_blackMask, uint64_t occupiedMask, uint64_t castlingRights){
	// PLUMBING ONLY (2026-09-09): published for consumers, read by NOTHING yet, so this is byte-identical.
	// The gate that uses it ships separately -- bundling the plumbing with its first consumer would make a
	// layout-driven NPS shift and an accuracy change arrive together, and neither would be attributable.
	g_castling_rights = castlingRights;

	/*
		Function to acquire a positional evaluation
		
		Parameters:
		- moveNum: The current move number
		- turn: The current side who's turn it is to move
		- pawnsMask: The mask containing only pawns
		- knightsMask: The mask containing only knights
		- bishopsMask: The mask containing only bishops
		- rooksMask: The mask containing only rooks
		- queensMask: The mask containing only queens
		- kingsMask: The mask containing only kings
		- prevKingsMask: The mask containing the position of the kings at the previous move in-game
		- occupied_whiteMask: The mask containing only white pieces
		- occupied_blackMask: The mask containing only black pieces
		- occupiedMask: The mask containing all pieces
		
		Returns:
		A position evaluation
	*/
	
	// Define the total
	int total = 0;

	// Reset the per-eval rook-file bonus accumulator (tension-conditioned rook boost; midgame-only).
	g_rook_file_bonus = 0;

	// Diagnostic-only term-attribution accumulators. These only ever READ `total` and write to locals/globals;
	// they never feed back into `total`, so the search tree is byte-identical whether capture is on or off.
	int br_run = 0;
	int br_pieces = 0, br_capture = 0, br_passed = 0, br_latent = 0, br_central = 0, br_king_safety = 0, br_threats = 0;
	int br_imbalance_white = 0, br_imbalance_black = 0, br_pairs = 0, br_pv_boost = 0, br_kaufman = 0;
	int br_advanced_total = 0;
	int br_ae_input = 0;
	bool br_advanced_fired = false;
	// Per-piece-type contribution to `pieces` (midgame path), for color-mirror localization.
	int br_pt_pawns = 0, br_pt_knights = 0, br_pt_bishops = 0, br_pt_rooks = 0, br_pt_queens = 0, br_pt_kings = 0;

	// Set the masks for each piece and for all white and black pieces globally
	pawns = pawnsMask;
	knights = knightsMask;
	bishops = bishopsMask;
	rooks = rooksMask;
	queens = queensMask;
	kings = kingsMask;
	occupied_white = occupied_whiteMask;
	occupied_black = occupied_blackMask;
	occupied = occupiedMask;
	
	// Initialize the global offensive and defensive scores
	whiteOffensiveScore = 0;
	blackOffensiveScore = 0;
	whiteDefensiveScore = 0;
	blackDefensiveScore = 0;	
	
	// Initialize the global piece values
	blackPieceVal = 0;
	whitePieceVal = 0;
	g_mob_white = 0; g_mob_black = 0;

	// Initialize central score
	central_score = 0;

	// Initialize piece attack arrays
	attack_bitmasks.fill(0ULL);

	// Reset the ENABLE_PASSER_V3 deferred-passer stashes (priced post-loop, once attack_bitmasks is complete).
	g_passer_mid_deferred.fill(0);
	g_passer_end_deferred.fill(0);
	priced_passer.fill(0);

	uint64_t white_passed_pawns = 0;
	uint64_t black_passed_pawns = 0;
	candidate_passed_pawns = 0;

	pressure_white.fill(0);
	support_white.fill(0);
	pressure_black.fill(0);
	support_black.fill(0);

	num_attackers.fill(0);
	num_supporters.fill(0);

	square_values.fill(0);

	horizon_mitigation_flag = false;
	
	// Acquire the number of pieces on the board not including the kings
	int pieceNum = __builtin_popcountll(occupied) - 2;
	
	// Determine if the game is at the endgame phase as well as an advanced endgame phase
	bool isEndGame;
	// Assigned ONLY in the phase_score > 96 branch below, but READ at the advanced_endgame_eval gate inside
	// the `else` (endgame) branch, which covers ALL of phase_score > 64. For 65..96 it was therefore an
	// UNINITIALISED READ -- undefined behaviour deciding whether a major eval transform fires.
	// Measured: the stack garbage was reliably TRUTHY, so advanced_endgame_eval has been running in NORMAL
	// endgames all along, and every tuning decision was made against that behaviour. Initialising to `false`
	// (the code's apparent intent) is NOT byte-identical -- it reads 249 / 35,657,971 vs 250 / 35,791,173.
	// So preserve the REAL behaviour explicitly here and treat "gate above 96 as intended" as a separate
	// candidate that needs games, not as a bug fix.
	bool isNearGameEnd = true;

	bool boost_white_for_piece_value_advantage = false;
	bool boost_black_for_piece_value_advantage = false;

	// Indexed by square (0-63); a zero entry means "no bonus" for that square,
	// matching the old unordered_map's value-initialized miss. Zero-initialized
	// per eval so unwritten squares read 0.
	std::array<int, 64> pawn_rank_bonuses{};

	// Call the function to initialize global piece values
	{
		PROF_BLOCK(PROF_INIT_PIECE_VALUES);
		initializePieceValues(occupied);
	}
	// If the queens are off the board, then it can be considered an endgame at a higher piece value
	/* if (queens == 0){
		isEndGame = pieceNum < 18;
		isNearGameEnd = pieceNum < 12;
	} */
	
	int phase = 0;
	phase += 4 * __builtin_popcountll(queensMask);
	phase += 2 * __builtin_popcountll(rooksMask);
	phase += 1 * __builtin_popcountll(bishopsMask | knightsMask);

	int phase_score = 128 * (MAX_PHASE - phase) / MAX_PHASE; // 0 to 128

	if (phase_score <= 64) {
    	// Midgame
		isEndGame = false;
	} else if (phase_score <= 96) {
		// Normal endgame
		isEndGame = true;
	} else {
		// Advanced endgame
		//setAttackingLayer(5, true);
		isEndGame = true;
		isNearGameEnd = true;
	}
/* 	print_bitboard(WHITE_LIGHT_BISHOP_ZONE, "WHITE_LIGHT_BISHOP_ZONE");
	print_bitboard(WHITE_DARK_BISHOP_ZONE,  "WHITE_DARK_BISHOP_ZONE");
	print_bitboard(BLACK_LIGHT_BISHOP_ZONE, "BLACK_LIGHT_BISHOP_ZONE");
	print_bitboard(BLACK_DARK_BISHOP_ZONE,  "BLACK_DARK_BISHOP_ZONE"); */

	// If the game is not in endgame phase
	if (!isEndGame){

		// Update the attacking layer based on the position of the king
		{
			PROF_BLOCK(PROF_ATTACK_LAYER);
			setAttackingLayer(5, isEndGame);
		}
		if (Config::ENABLE_PIECE_MOBILITY){
			uint64_t wpawn = pawns & occupied_white, bpawn = pawns & occupied_black;
			uint64_t wpa = ((wpawn & ~BB_FILE_A) << 7) | ((wpawn & ~BB_FILE_H) << 9);
			uint64_t bpa = ((bpawn & ~BB_FILE_A) >> 9) | ((bpawn & ~BB_FILE_H) >> 7);
			mobilityArea_white = ~(((kings | queens | pawns) & occupied_white) | bpa);
			mobilityArea_black = ~(((kings | queens | pawns) & occupied_black) | wpa);
		}
		//std::cout << total << std::endl;
		uint64_t bb = pawnsMask;
		uint8_t r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			bb &= bb - 1;  
			
			PROF_BLOCK(PROF_PAWNS);
			int blended_score;
			if (phase_score <= Config::PHASE_BLEND_LO) {
				int pawn_rank_bonus = 0;
				int result_mid = evaluate_pawns_midgame(r, white_passed_pawns, black_passed_pawns, pawn_rank_bonus);
				pawn_rank_bonuses[r] = pawn_rank_bonus;
				blended_score = result_mid;
			} else {
				// NOTE: this blend is reached only inside `if (!isEndGame)`, i.e. phase_score <= 64, so
				// `end_weight = phase_score - 40` tops out at 24 and never exceeds `blend_range` -- the
				// weights cannot go out of range here. (The sibling ROOK block carries an extra
				// `phase_score >= 70 -> pure endgame` branch; that is defensive, not a fix for a missing
				// case. The endgame path calls evaluate_pawns_endgame directly instead of blending.)
				int pawn_rank_bonus_mid = 0;
				int pawn_rank_bonus_end = 0;

				int result_mid = evaluate_pawns_midgame(r, white_passed_pawns, black_passed_pawns, pawn_rank_bonus_mid);
				int result_end = evaluate_pawns_endgame(r, white_passed_pawns, black_passed_pawns, pawn_rank_bonus_end);

				// 🐛 The ramp does not complete: this blend is only reached inside `!isEndGame`
				// (phase_score <= 64), so with the default LO=40/RANGE=30 the endgame weight tops out at
				// 24/30 = 80% and then jumps to 100% when isEndGame flips -- a ~20% step of
				// (result_end - result_mid) at the boundary. RANGE=24 closes it. Defaults reproduce the
				// original behaviour exactly; max(1,...) keeps a zero RANGE from dividing by zero.
				int blend_range = std::max(1, Config::PHASE_BLEND_RANGE);
				// Clamped so a RANGE below the reachable span (e.g. 24, which closes the step) cannot
				// drive mid_weight negative. Inert at the defaults, where end_weight spans 1..24 < 30.
				int end_weight = std::max(0, std::min(blend_range, phase_score - Config::PHASE_BLEND_LO));
				int mid_weight = blend_range - end_weight;
				blended_score = (mid_weight * result_mid + end_weight * result_end) / blend_range;

				pawn_rank_bonuses[r] = (mid_weight * pawn_rank_bonus_mid + end_weight * pawn_rank_bonus_end) / blend_range;
			}

			total += blended_score;
			br_pt_pawns += blended_score;

			//std::cout << "PAWNS: " << int(r) << " | " << blended_score << std::endl;					
		}

		//total += pawns_simd_initializer(bb);
		//std::cout << total << std::endl;
		
		bb = knightsMask;
		r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			// Call the midgame knights evaluation function
			PROF_BLOCK(PROF_KNIGHTS);
			int result = evaluate_knights_midgame(r, white_passed_pawns, black_passed_pawns);
			square_values[r] = abs(result);
			total += result;
			br_pt_knights += result;
			//std::cout << "KNIGHTS: " << int(r) << " | " << result << std::endl;
			
			// Clear the least significant set bit
			bb &= bb - 1;  
		}
		
		//std::cout << total << std::endl;
		bb = bishopsMask;
		r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			// Call the midgame knights evaluation function 
			PROF_BLOCK(PROF_BISHOPS);
			int result = evaluate_bishops_midgame(r, white_passed_pawns, black_passed_pawns);
			square_values[r] = abs(result);
			total += result;
			br_pt_bishops += result;
			//std::cout << "BISHOPS: " << int(r) << " | " << result << std::endl;
			
			// Clear the least significant set bit
			bb &= bb - 1;  
		}

		//std::cout << total << std::endl;
		bb = rooksMask;
		r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			// Call the midgame knights evaluation function 
			/* int result = evaluate_rooks_midgame(r);
			square_values[r] = abs(result);
			total += result;
			std::cout << "ROOKS: " << int(r) << " | " << result << std::endl; */

			PROF_BLOCK(PROF_ROOKS);
			int blended_score;
			if (phase_score <= Config::PHASE_BLEND_LO) {
				int result_mid = evaluate_rooks_midgame(r, white_passed_pawns, black_passed_pawns);
				blended_score = result_mid;
			} else if (phase_score >= Config::PHASE_BLEND_LO + Config::PHASE_BLEND_RANGE) {
				int result_end = evaluate_rooks_endgame(r, white_passed_pawns, black_passed_pawns);
				blended_score = result_end;
			} else {
				int result_mid = evaluate_rooks_midgame(r, white_passed_pawns, black_passed_pawns);
				int result_end = evaluate_rooks_endgame(r, white_passed_pawns, black_passed_pawns);

				// 🐛 The ramp does not complete: this blend is only reached inside `!isEndGame`
				// (phase_score <= 64), so with the default LO=40/RANGE=30 the endgame weight tops out at
				// 24/30 = 80% and then jumps to 100% when isEndGame flips -- a ~20% step of
				// (result_end - result_mid) at the boundary. RANGE=24 closes it. Defaults reproduce the
				// original behaviour exactly; max(1,...) keeps a zero RANGE from dividing by zero.
				int blend_range = std::max(1, Config::PHASE_BLEND_RANGE);
				// Clamped so a RANGE below the reachable span (e.g. 24, which closes the step) cannot
				// drive mid_weight negative. Inert at the defaults, where end_weight spans 1..24 < 30.
				int end_weight = std::max(0, std::min(blend_range, phase_score - Config::PHASE_BLEND_LO));
				int mid_weight = blend_range - end_weight;
				blended_score = (mid_weight * result_mid + end_weight * result_end) / blend_range;
			}

			{
				PROF_BLOCK(PROF_ROOK_ACTIVITY);
				blended_score += get_latent_rook_activity_score(r);
			}

			if(blended_score < 0){
				blended_score = std::max(blended_score, -5600);
			}else{
				blended_score = std::min(blended_score, 5600);
			}
			// 🐛 The rook MIDGAME loop is the only piece/phase that never writes square_values (the endgame
			// rook loop does, :7921). After the per-eval fill(0) at :7321 a midgame rook therefore reads as
			// value 0, so get_least_valuable_attacker picks it as the CHEAPEST attacker in the capture-gains
			// gather (:9031 — live, since ENABLE_CAPG_LVA_STATIC=false). Off = byte-identical.
			if (Config::ENABLE_CAPG_ROOK_SQVAL) square_values[r] = abs(blended_score);
			total += blended_score;
			br_pt_rooks += blended_score;
			//std::cout << "ROOKS: " << int(r) << " | " << blended_score << std::endl;
			// Clear the least significant set bit
			bb &= bb - 1;  
		}
		//std::cout << total << std::endl;
		bb = queensMask;
		r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			// Call the midgame knights evaluation function 
			PROF_BLOCK(PROF_QUEENS);
			int result = evaluate_queens_midgame(r, white_passed_pawns, black_passed_pawns);
			square_values[r] = abs(result);
			total += result;
			br_pt_queens += result;
			//std::cout << "QUEENS: " << int(r) << " | " << result << std::endl;

			/* int blended_score;
			if (phase_score <= Config::PHASE_BLEND_LO) {
				int result_mid = evaluate_queens_midgame(r);
				blended_score = result_mid;
			} else if (phase_score >= Config::PHASE_BLEND_LO + Config::PHASE_BLEND_RANGE) {
				int result_end = evaluate_queens_endgame(r);
				blended_score = result_end;
			} else {
				int result_mid = evaluate_queens_midgame(r);
				int result_end = evaluate_queens_endgame(r);

				// 🐛 The ramp does not complete: this blend is only reached inside `!isEndGame`
				// (phase_score <= 64), so with the default LO=40/RANGE=30 the endgame weight tops out at
				// 24/30 = 80% and then jumps to 100% when isEndGame flips -- a ~20% step of
				// (result_end - result_mid) at the boundary. RANGE=24 closes it. Defaults reproduce the
				// original behaviour exactly; max(1,...) keeps a zero RANGE from dividing by zero.
				int blend_range = std::max(1, Config::PHASE_BLEND_RANGE);
				// Clamped so a RANGE below the reachable span (e.g. 24, which closes the step) cannot
				// drive mid_weight negative. Inert at the defaults, where end_weight spans 1..24 < 30.
				int end_weight = std::max(0, std::min(blend_range, phase_score - Config::PHASE_BLEND_LO));
				int mid_weight = blend_range - end_weight;
				blended_score = (mid_weight * result_mid + end_weight * result_end) / blend_range;
			}

			//square_values[r] = abs(blended_score);
			total += blended_score;
			std::cout << "QUEENS: " << int(r) << " | " << blended_score << std::endl; */
			
			// Clear the least significant set bit
			bb &= bb - 1;  
		}
		//std::cout << total << std::endl;
		bb = kingsMask;
		r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			// Call the midgame knights evaluation function 
			
			PROF_BLOCK(PROF_KINGS);
			int blended_score;
			if (phase_score <= Config::PHASE_BLEND_LO) {
				int result_mid = evaluate_kings_midgame(r, white_passed_pawns, black_passed_pawns);
				blended_score = result_mid;
			} else if (phase_score >= Config::PHASE_BLEND_LO + Config::PHASE_BLEND_RANGE) {
				int result_end = evaluate_kings_endgame(r, white_passed_pawns, black_passed_pawns);
				blended_score = result_end;
			} else {
				int result_mid = evaluate_kings_midgame(r, white_passed_pawns, black_passed_pawns);
				int result_end = evaluate_kings_endgame(r, white_passed_pawns, black_passed_pawns);

				// 🐛 The ramp does not complete: this blend is only reached inside `!isEndGame`
				// (phase_score <= 64), so with the default LO=40/RANGE=30 the endgame weight tops out at
				// 24/30 = 80% and then jumps to 100% when isEndGame flips -- a ~20% step of
				// (result_end - result_mid) at the boundary. RANGE=24 closes it. Defaults reproduce the
				// original behaviour exactly; max(1,...) keeps a zero RANGE from dividing by zero.
				int blend_range = std::max(1, Config::PHASE_BLEND_RANGE);
				// Clamped so a RANGE below the reachable span (e.g. 24, which closes the step) cannot
				// drive mid_weight negative. Inert at the defaults, where end_weight spans 1..24 < 30.
				int end_weight = std::max(0, std::min(blend_range, phase_score - Config::PHASE_BLEND_LO));
				int mid_weight = blend_range - end_weight;
				blended_score = (mid_weight * result_mid + end_weight * result_end) / blend_range;
			}

			square_values[r] = abs(blended_score);
			total += blended_score;
			br_pt_kings += blended_score;
			//std::cout << "KINGS: " << int(r) << " | " << blended_score << std::endl;
			/* int result = evaluate_kings_midgame(r);
			square_values[r] = abs(result);
			total += result; */

			// Clear the least significant set bit
			bb &= bb - 1;  
		}
		//std::cout << total << std::endl;
		//adjust_pressure_and_support_tables_for_pins(occupied & ~kings);
		
		BoardState state(
			pawnsMask,
			knightsMask,
			bishopsMask,
			rooksMask,
			queensMask,
			kingsMask,
			occupied_whiteMask,
			occupied_blackMask,
			occupiedMask,
			1,
			turn,                  
			0,
			0,                          
			0,                           
			0    
		);
		//std::cout << total << std::endl;
		// The per-piece evaluators accumulate whitePieceVal/blackPieceVal as a SIDE EFFECT, and the
		// phase-blend path calls BOTH the midgame and endgame variant for the same square -- the returned
		// scores are blended, the side effect is not, so pawns/rooks/queens/kings are counted twice whenever
		// phase_score > 40. Recompute both sums from the bitboards here: after every piece loop, before any
		// consumer of the material edge (capture-gains realizability, latent threat, king-safety backing).
		if (Config::ENABLE_MATERIAL_COUNT_FIX) {
			whitePieceVal = __builtin_popcountll(pawns   & occupied_white) * values[PAWN]
			              + __builtin_popcountll(knights & occupied_white) * values[KNIGHT]
			              + __builtin_popcountll(bishops & occupied_white) * values[BISHOP]
			              + __builtin_popcountll(rooks   & occupied_white) * values[ROOK]
			              + __builtin_popcountll(queens  & occupied_white) * values[QUEEN]
			              + __builtin_popcountll(kings   & occupied_white) * values[KING];
			blackPieceVal = __builtin_popcountll(pawns   & occupied_black) * values[PAWN]
			              + __builtin_popcountll(knights & occupied_black) * values[KNIGHT]
			              + __builtin_popcountll(bishops & occupied_black) * values[BISHOP]
			              + __builtin_popcountll(rooks   & occupied_black) * values[ROOK]
			              + __builtin_popcountll(queens  & occupied_black) * values[QUEEN]
			              + __builtin_popcountll(kings   & occupied_black) * values[KING];
		}
		br_pieces = total; br_run = total;
		// A zero-weighted capture-gains term contributes nothing, so skip the (most expensive per call in the
		// whole eval) simulation entirely rather than computing a number that is then multiplied by zero.
		// Byte-identical at any nonzero SCALE_CAPTURE_GAINS; SCALE=0 also drops its piece-value side effect.
		if (!g_eval_light && Config::SCALE_CAPTURE_GAINS != 0) {
			PROF_BLOCK(PROF_CAPTURE_GAINS);
			int cg = approximate_capture_gains(occupied & ~kings, turn, state, pawn_rank_bonuses);
			capg_lazy_probe(cg);
				// King-attack realizability (CAPG_KS_DAMP): if the side this capture credit FAVOURS has its own
				// king in real danger, the static melee that booked the material is unreliable (checks and
				// deflections change what is actually capturable), so discount it. cg is Black-positive, so cg>0
				// favours Black; key on that side's own king danger (same defensive convention as
				// king_safety_score). Only the favoured side's king is scanned. 0 = OFF = byte-identical.
				if (Config::CAPG_KS_DAMP && cg != 0) {
					int dgr = (cg > 0)
						? king_safety_danger(__builtin_ctzll(occupied_black & kings), false, !turn)
						: king_safety_danger(__builtin_ctzll(occupied_white & kings), true,  turn);
					if (dgr > 0) {
						int cut = (Config::CAPG_KS_DAMP * dgr) / std::max(1, Config::CAPG_KS_DAMP_PIVOT);
						if (cut > Config::CAPG_KS_DAMP) cut = Config::CAPG_KS_DAMP;
						cg -= cg * cut / 100;
					}
				}
				int cgs = capg_conditioned_scale();
				// Realizability: discount the pre-booked capture material when the GAINING side can't convert it
				// (under-backed / wrong phase), reusing the imbalance term's realizability_factor. cg is Black-
				// positive, so cg>=0 favours Black. Gated + REALIZ_* default 0 => factor 256 => byte-identical.
				if (Config::ENABLE_CAPG_REALIZ)
					cgs = cgs * realizability_factor((cg >= 0) ? (blackPieceVal - whitePieceVal)
					                                           : (whitePieceVal - blackPieceVal), phase_score) / 256;
				total += (cgs == 100) ? cg : (cgs * cg / 100);
		}
		// approximate_capture_gains above mutates whitePieceVal/blackPieceVal (pieces it simulates off the
		// board leave the accumulators), which silently undoes the ENABLE_MATERIAL_COUNT_FIX recompute done
		// before it. Re-establish RAW material here so the later consumers of the material edge see the
		// pieces actually on the board. Default off => byte-identical.
		if (Config::PIECEVAL_RECOMPUTE_LATE) {
			whitePieceVal = __builtin_popcountll(pawns   & occupied_white) * values[PAWN]
			              + __builtin_popcountll(knights & occupied_white) * values[KNIGHT]
			              + __builtin_popcountll(bishops & occupied_white) * values[BISHOP]
			              + __builtin_popcountll(rooks   & occupied_white) * values[ROOK]
			              + __builtin_popcountll(queens  & occupied_white) * values[QUEEN]
			              + __builtin_popcountll(kings   & occupied_white) * values[KING];
			blackPieceVal = __builtin_popcountll(pawns   & occupied_black) * values[PAWN]
			              + __builtin_popcountll(knights & occupied_black) * values[KNIGHT]
			              + __builtin_popcountll(bishops & occupied_black) * values[BISHOP]
			              + __builtin_popcountll(rooks   & occupied_black) * values[ROOK]
			              + __builtin_popcountll(queens  & occupied_black) * values[QUEEN]
			              + __builtin_popcountll(kings   & occupied_black) * values[KING];
		}
		br_capture = total - br_run; br_run = total;
		//std::cout << total << std::endl;

		// SF11-style piece-on-piece static threats — runs in ALL phases (endgame immediate threats are real:
		// +0.0010 held-out outcome, unlike the midgame-only king terms). Beside capture_gains in both the midgame
		// and endgame branches, before the PV-boost / advanced_endgame reads of total. Default-off => byte-id.
		if (Config::ENABLE_THREATS && !g_eval_light){
			total += threats_term_scaled();
		}
		br_threats = total - br_run; br_run = total;

		if (!g_eval_light) {
			PROF_BLOCK(PROF_PASSED_SUPPORT);
			int pp = boost_pieces_for_supporting_passed_pawns(white_passed_pawns, black_passed_pawns, pawn_rank_bonuses, isEndGame);
				total += (Config::SCALE_PASSED_PAWN == 100) ? pp : (Config::SCALE_PASSED_PAWN * pp / 100);
				if ((Config::ENABLE_PASSER_DANGER && !isEndGame) || Config::ENABLE_PASSER_V2)
					total += passer_danger(white_passed_pawns, black_passed_pawns);
				// Centralized passer valuation (owns rank magnitude × R + its own phase blend).
				if (Config::ENABLE_PASSER_V3)
					total += evaluate_passers(white_passed_pawns, black_passed_pawns, phase_score, turn);
		}
		br_passed = total - br_run; br_run = total;
		//std::cout << total << std::endl;
		if (!g_eval_light && !Config::ENABLE_KS_REPLACE_LT) {
			PROF_BLOCK(PROF_LATENT_THREAT);
			int lt = get_latent_threat_score(__builtin_ctzll(occupied_white&kings), __builtin_ctzll(occupied_black&kings));
			lt = (Config::SCALE_LATENT_THREAT == 100) ? lt : (Config::SCALE_LATENT_THREAT * lt / 100);
			// Dynamic backing: discount the king-pressure of the side it favours when that side is DOWN
			// material (an unbacked attack is fantasy). lt>0 favours Black (Black-positive eval). Gated.
			if (Config::MOD_LT_BACKING){
				int threat_side_edge = (lt >= 0) ? (blackPieceVal - whitePieceVal) : (whitePieceVal - blackPieceVal);
				int sig = std::min(0, threat_side_edge);   // <0 = threatening side under-backed
				lt = (lt * mod_gain(Config::MOD_LT_BACKING, sig, 12, 0, 0, 0)) >> 8;
			}
			total += lt;
		}
		br_latent = total - br_run; br_run = total;
		//std::cout << total << std::endl;

		// (threats moved to the both-phase region after capture_gains — immediate threats are all-phase, unlike
		//  the midgame-only king terms above. See the get_static_threats_score() call further down.)

		// Attack-unit king safety. SHIPPED LIVE: KING_SAFETY_MAG=3000 and ENABLE_KS_REPLACE_LT=true, so this
		// REPLACES latent_threat (skipped above) and is the sole attack-unit king-danger term. (The previous
		// comment here claimed "Default-off (KING_SAFETY_MAG=0, ENABLE_KS_REPLACE_LT=false)" — stale since the
		// structural swap shipped.)
		// Per-side attacked-square counts for the SF mobility->kingDanger edge, computed once here because
		// attack_bitmasks is fully populated only after the piece loops and KS is the first consumer.
		if (Config::KS_MOB_EDGE) {
			for (int sq = 0; sq < 64; ++sq){
				uint64_t a = attack_bitmasks[sq]; if (!a) continue;
				uint64_t bit = 1ULL << sq;
				if ((a & occupied_white) && !(bit & occupied_white)) g_mob_white++;
				if ((a & occupied_black) && !(bit & occupied_black)) g_mob_black++;
			}
		}
		if (!g_eval_light) {
			bool ks_active = Config::ENABLE_KS_REPLACE_LT || Config::KING_SAFETY_MAG != 0; if (ks_active || g_capture_eval_breakdown) {
				PROF_BLOCK(PROF_KING_SAFETY);
				int ks_contrib = evaluate_king_safety(__builtin_ctzll(occupied_white&kings), __builtin_ctzll(occupied_black&kings), phase_score, turn);
				if (ks_active) total += ks_contrib;
			}
		} else if (Config::KS_LIGHT_MAG != 0) {
			// Light-eval king-pressure SURROGATE: the cheap attack-unit king_safety_score stands in for the
			// omitted latent_threat at standing evals, giving the light value a king-danger signal without the
			// heavy term. Default KS_LIGHT_MAG = 0 => light still omits => byte-identical.
			int ks = king_safety_score(__builtin_ctzll(occupied_white&kings), __builtin_ctzll(occupied_black&kings), phase_score, turn);
			total += Config::KS_LIGHT_MAG * ks / 100;
		}
		br_king_safety = total - br_run; br_run = total;

		//std::cout << phase_score << std::endl;
		int central_add;
		if (Config::CENTRAL_BOUNDED_MODE == 0){
			// Legacy phase-stepped hard clamp -- byte-identical default path.
			if(phase_score < 20){
				central_add = std::max(std::min((central_score * 3) / 2, 400), -400);
			} else if (phase_score < 31){
				central_add = std::max(std::min(central_score, 350), -350);
			} else if (phase_score < 45){
				central_add = std::max(std::min(central_score / 2, 300), -300);
			} else{
				central_add = std::max(std::min(central_score / 4, 300), -300);
			}
		} else {
			central_add = central_bounded(central_score, phase_score);
		}
		total += (Config::SCALE_CENTRAL == 100) ? central_add : (Config::SCALE_CENTRAL * central_add / 100);
		br_central = total - br_run; br_run = total;

		if(total <= -Config::PV_BOOST_TRIGGER){
			boost_white_for_piece_value_advantage = true;
		}else if(total >= Config::PV_BOOST_TRIGGER){
			boost_black_for_piece_value_advantage = true;
		}

		//std::cout << total << std::endl;


		// Boost the score for the side with more piece value proportional to how many pieces are on the board	    
		
		//std::cout << total << " black:" << blackPieceVal << "  white: " << whitePieceVal  << " diff: " << (int)(((whitePieceVal - blackPieceVal)/ (1.0 * whitePieceVal)) * 10000) << std::endl;
		

		
		// Boost the scores of both sides based on how poor the side's defense is relative to the opponent's offense
		
		//std::cout << occupied << " black:" << blackOffensiveScore << "  white: " << whiteDefensiveScore  << " diff: " << ((blackOffensiveScore - std::max(whiteDefensiveScore, 0)) * 3)<< std::endl;
		//std::cout << occupied << " black:" << blackDefensiveScore << "  white: " << whiteOffensiveScore  << " diff: " << ((whiteOffensiveScore - std::max(blackDefensiveScore, 0)) * 3) << std::endl;
		if (whiteOffensiveScore > blackDefensiveScore){
			total -= ovd_imbalance(whiteOffensiveScore, blackDefensiveScore, phase_score, whitePieceVal - blackPieceVal);
		}
		br_imbalance_white = total - br_run; br_run = total;

		if (blackOffensiveScore > whiteDefensiveScore){
			total += ovd_imbalance(blackOffensiveScore, whiteDefensiveScore, phase_score, blackPieceVal - whitePieceVal);
		}
		br_imbalance_black = total - br_run; br_run = total;

	// Else the game is in endgame phase
	}else{
		
		if (is_practically_drawn(pieceNum))
			return 0;

		// Update the attacking layer based on the position of the king
		{
			PROF_BLOCK(PROF_ATTACK_LAYER);
			setAttackingLayer(10, isEndGame);
		}
		if (Config::ENABLE_PIECE_MOBILITY){
			uint64_t wpawn = pawns & occupied_white, bpawn = pawns & occupied_black;
			uint64_t wpa = ((wpawn & ~BB_FILE_A) << 7) | ((wpawn & ~BB_FILE_H) << 9);
			uint64_t bpa = ((bpawn & ~BB_FILE_A) >> 9) | ((bpawn & ~BB_FILE_H) >> 7);
			mobilityArea_white = ~(((kings | queens | pawns) & occupied_white) | bpa);
			mobilityArea_black = ~(((kings | queens | pawns) & occupied_black) | wpa);
		}
		//std::cout << total << std::endl;
		uint64_t bb = pawnsMask;
		uint8_t r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			int pawn_rank_bonus = 0;
			// Call the midgame pawns evaluation function 
			PROF_BLOCK(PROF_PAWNS);
			int result = evaluate_pawns_endgame(r, white_passed_pawns, black_passed_pawns, pawn_rank_bonus);
			square_values[r] = abs(result);
			pawn_rank_bonuses[r] = pawn_rank_bonus;
			total += result;
			br_pt_pawns += result;
			//std::cout << "PAWNS: " << int(r) << " | " << result << std::endl;
			// Clear the least significant set bit
			bb &= bb - 1;  
		}
		//std::cout << total << std::endl;		
		bb = knightsMask;
		r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			// Call the midgame knights evaluation function 
			PROF_BLOCK(PROF_KNIGHTS);
			int result = evaluate_knights_endgame(r, white_passed_pawns, black_passed_pawns);
			square_values[r] = abs(result);
			total += result;
			br_pt_knights += result;
			//std::cout << "KNIGHTS: " << int(r) << " | " << result << std::endl;
			// Clear the least significant set bit
			bb &= bb - 1;  
		}
		//std::cout << total << std::endl;		
		bb = bishopsMask;
		r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			// Call the midgame knights evaluation function 
			PROF_BLOCK(PROF_BISHOPS);
			int result = evaluate_bishops_endgame(r, white_passed_pawns, black_passed_pawns);
			square_values[r] = abs(result);
			total += result;
			br_pt_bishops += result;
			//std::cout << "BISHOPS: " << int(r) << " | " << result << std::endl;
			// Clear the least significant set bit
			bb &= bb - 1;  
		}
		//std::cout << total << std::endl;		
		bb = rooksMask;
		r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			// Call the midgame knights evaluation function 
			PROF_BLOCK(PROF_ROOKS);
			int result = evaluate_rooks_endgame(r, white_passed_pawns, black_passed_pawns);
			square_values[r] = abs(result);
			total += result;
			br_pt_rooks += result;
			//std::cout << "ROOKS: " << int(r) << " | " << result << std::endl;
			// Clear the least significant set bit
			bb &= bb - 1;  
		}
		//std::cout << total << std::endl;		
		bb = queensMask;
		r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			// Call the midgame knights evaluation function 
			PROF_BLOCK(PROF_QUEENS);
			int result = evaluate_queens_endgame(r, white_passed_pawns, black_passed_pawns);
			square_values[r] = abs(result);
			total += result;
			br_pt_queens += result;
			//std::cout << "QUEENS: " << int(r) << " | " << result << std::endl;
			// Clear the least significant set bit
			bb &= bb - 1;  
		}
		//std::cout << total << std::endl;		
		bb = kingsMask;
		r = 0;
		while (bb) {
			
			r = __builtin_ctzll(bb);  
			
			
			PROF_BLOCK(PROF_KINGS);
			int blended_score;
			if (phase_score <= Config::PHASE_BLEND_LO) {
				int result_mid = evaluate_kings_midgame(r, white_passed_pawns, black_passed_pawns);
				blended_score = result_mid;
			} else if (phase_score >= Config::PHASE_BLEND_LO + Config::PHASE_BLEND_RANGE) {
				int result_end = evaluate_kings_endgame(r, white_passed_pawns, black_passed_pawns);
				blended_score = result_end;
			} else {
				int result_mid = evaluate_kings_midgame(r, white_passed_pawns, black_passed_pawns);
				int result_end = evaluate_kings_endgame(r, white_passed_pawns, black_passed_pawns);

				// 🐛 The ramp does not complete: this blend is only reached inside `!isEndGame`
				// (phase_score <= 64), so with the default LO=40/RANGE=30 the endgame weight tops out at
				// 24/30 = 80% and then jumps to 100% when isEndGame flips -- a ~20% step of
				// (result_end - result_mid) at the boundary. RANGE=24 closes it. Defaults reproduce the
				// original behaviour exactly; max(1,...) keeps a zero RANGE from dividing by zero.
				int blend_range = std::max(1, Config::PHASE_BLEND_RANGE);
				// Clamped so a RANGE below the reachable span (e.g. 24, which closes the step) cannot
				// drive mid_weight negative. Inert at the defaults, where end_weight spans 1..24 < 30.
				int end_weight = std::max(0, std::min(blend_range, phase_score - Config::PHASE_BLEND_LO));
				int mid_weight = blend_range - end_weight;
				blended_score = (mid_weight * result_mid + end_weight * result_end) / blend_range;
			}

			square_values[r] = abs(blended_score);
			total += blended_score;
			br_pt_kings += blended_score;

			// Clear the least significant set bit
			bb &= bb - 1;
		}

		//adjust_pressure_and_support_tables_for_pins(occupied & ~kings);
		
		BoardState state(
			pawnsMask,
			knightsMask,
			bishopsMask,
			rooksMask,
			queensMask,
			kingsMask,
			occupied_whiteMask,
			occupied_blackMask,
			occupiedMask,
			1,
			turn,                  
			0,
			0,                          
			0,                           
			0    
		);
		//std::cout << total << std::endl;
		// The per-piece evaluators accumulate whitePieceVal/blackPieceVal as a SIDE EFFECT, and the
		// phase-blend path calls BOTH the midgame and endgame variant for the same square -- the returned
		// scores are blended, the side effect is not, so pawns/rooks/queens/kings are counted twice whenever
		// phase_score > 40. Recompute both sums from the bitboards here: after every piece loop, before any
		// consumer of the material edge (capture-gains realizability, latent threat, king-safety backing).
		if (Config::ENABLE_MATERIAL_COUNT_FIX) {
			whitePieceVal = __builtin_popcountll(pawns   & occupied_white) * values[PAWN]
			              + __builtin_popcountll(knights & occupied_white) * values[KNIGHT]
			              + __builtin_popcountll(bishops & occupied_white) * values[BISHOP]
			              + __builtin_popcountll(rooks   & occupied_white) * values[ROOK]
			              + __builtin_popcountll(queens  & occupied_white) * values[QUEEN]
			              + __builtin_popcountll(kings   & occupied_white) * values[KING];
			blackPieceVal = __builtin_popcountll(pawns   & occupied_black) * values[PAWN]
			              + __builtin_popcountll(knights & occupied_black) * values[KNIGHT]
			              + __builtin_popcountll(bishops & occupied_black) * values[BISHOP]
			              + __builtin_popcountll(rooks   & occupied_black) * values[ROOK]
			              + __builtin_popcountll(queens  & occupied_black) * values[QUEEN]
			              + __builtin_popcountll(kings   & occupied_black) * values[KING];
		}
		br_pieces = total; br_run = total;
		// A zero-weighted capture-gains term contributes nothing, so skip the (most expensive per call in the
		// whole eval) simulation entirely rather than computing a number that is then multiplied by zero.
		// Byte-identical at any nonzero SCALE_CAPTURE_GAINS; SCALE=0 also drops its piece-value side effect.
		if (!g_eval_light && Config::SCALE_CAPTURE_GAINS != 0) {
			PROF_BLOCK(PROF_CAPTURE_GAINS);
			int cg = approximate_capture_gains(occupied & ~kings, turn, state, pawn_rank_bonuses);
			capg_lazy_probe(cg);
				// King-attack realizability (CAPG_KS_DAMP): if the side this capture credit FAVOURS has its own
				// king in real danger, the static melee that booked the material is unreliable (checks and
				// deflections change what is actually capturable), so discount it. cg is Black-positive, so cg>0
				// favours Black; key on that side's own king danger (same defensive convention as
				// king_safety_score). Only the favoured side's king is scanned. 0 = OFF = byte-identical.
				if (Config::CAPG_KS_DAMP && cg != 0) {
					int dgr = (cg > 0)
						? king_safety_danger(__builtin_ctzll(occupied_black & kings), false, !turn)
						: king_safety_danger(__builtin_ctzll(occupied_white & kings), true,  turn);
					if (dgr > 0) {
						int cut = (Config::CAPG_KS_DAMP * dgr) / std::max(1, Config::CAPG_KS_DAMP_PIVOT);
						if (cut > Config::CAPG_KS_DAMP) cut = Config::CAPG_KS_DAMP;
						cg -= cg * cut / 100;
					}
				}
				int cgs = capg_conditioned_scale();
				// Realizability: discount the pre-booked capture material when the GAINING side can't convert it
				// (under-backed / wrong phase), reusing the imbalance term's realizability_factor. cg is Black-
				// positive, so cg>=0 favours Black. Gated + REALIZ_* default 0 => factor 256 => byte-identical.
				if (Config::ENABLE_CAPG_REALIZ)
					cgs = cgs * realizability_factor((cg >= 0) ? (blackPieceVal - whitePieceVal)
					                                           : (whitePieceVal - blackPieceVal), phase_score) / 256;
				total += (cgs == 100) ? cg : (cgs * cg / 100);
		}
		// approximate_capture_gains above mutates whitePieceVal/blackPieceVal (pieces it simulates off the
		// board leave the accumulators), which silently undoes the ENABLE_MATERIAL_COUNT_FIX recompute done
		// before it. Re-establish RAW material here so the later consumers of the material edge see the
		// pieces actually on the board. Default off => byte-identical.
		if (Config::PIECEVAL_RECOMPUTE_LATE) {
			whitePieceVal = __builtin_popcountll(pawns   & occupied_white) * values[PAWN]
			              + __builtin_popcountll(knights & occupied_white) * values[KNIGHT]
			              + __builtin_popcountll(bishops & occupied_white) * values[BISHOP]
			              + __builtin_popcountll(rooks   & occupied_white) * values[ROOK]
			              + __builtin_popcountll(queens  & occupied_white) * values[QUEEN]
			              + __builtin_popcountll(kings   & occupied_white) * values[KING];
			blackPieceVal = __builtin_popcountll(pawns   & occupied_black) * values[PAWN]
			              + __builtin_popcountll(knights & occupied_black) * values[KNIGHT]
			              + __builtin_popcountll(bishops & occupied_black) * values[BISHOP]
			              + __builtin_popcountll(rooks   & occupied_black) * values[ROOK]
			              + __builtin_popcountll(queens  & occupied_black) * values[QUEEN]
			              + __builtin_popcountll(kings   & occupied_black) * values[KING];
		}
		br_capture = total - br_run; br_run = total;
		//std::cout << total << std::endl;

		// SF11-style piece-on-piece static threats — runs in ALL phases (endgame immediate threats are real:
		// +0.0010 held-out outcome, unlike the midgame-only king terms). Beside capture_gains in both the midgame
		// and endgame branches, before the PV-boost / advanced_endgame reads of total. Default-off => byte-id.
		if (Config::ENABLE_THREATS && !g_eval_light){
			total += threats_term_scaled();
		}
		br_threats = total - br_run; br_run = total;

		if (!g_eval_light) {
			PROF_BLOCK(PROF_PASSED_SUPPORT);
			int pp = boost_pieces_for_supporting_passed_pawns(white_passed_pawns, black_passed_pawns, pawn_rank_bonuses, isEndGame);
				total += (Config::SCALE_PASSED_PAWN == 100) ? pp : (Config::SCALE_PASSED_PAWN * pp / 100);
				if ((Config::ENABLE_PASSER_DANGER && !isEndGame) || Config::ENABLE_PASSER_V2)
					total += passer_danger(white_passed_pawns, black_passed_pawns);
				// Centralized passer valuation (same function as the midgame branch; phase blend inside).
				if (Config::ENABLE_PASSER_V3)
					total += evaluate_passers(white_passed_pawns, black_passed_pawns, phase_score, turn);
		}
		br_passed = total - br_run; br_run = total;
		//std::cout << " after pp: " << total << std::endl;

		// Endgame arm of the unified king-safety term (the midgame arm runs at the KS site inside `!isEndGame`).
		// The attack-unit KS term is normally midgame-only (behind the isEndGame branch), so it cliffs to 0 at
		// phase_score=65 and the endgame has no king-danger model. Running the SAME term here lets the existing
		// ks_phase_taper fade it smoothly (giant/SF shape: compute always, fade by phase) instead of cliffing.
		// attack_bitmasks was reset (once, before the phase branch) and repopulated by the endgame piece loops
		// above, so its inputs are valid. ENABLE_KS_UNIFIED makes this always-on; KS_EXTEND_EG is the legacy alias.
		// Default (both 0) => not added => byte-identical.
		if ((Config::KS_EXTEND_EG || Config::ENABLE_KS_UNIFIED) && !g_eval_light
		    && (Config::ENABLE_KS_REPLACE_LT || Config::KING_SAFETY_MAG != 0)) {
			total += evaluate_king_safety(__builtin_ctzll(occupied_white&kings), __builtin_ctzll(occupied_black&kings), phase_score, turn);
		}

		if(total <= -Config::PV_BOOST_TRIGGER){
			boost_white_for_piece_value_advantage = true;
		}else if(total >= Config::PV_BOOST_TRIGGER){
			boost_black_for_piece_value_advantage = true;
		}

		// Check if the position is an advanced endgame
		if (isNearGameEnd && !g_eval_light){
			br_ae_input = total;
			{
				PROF_BLOCK(PROF_ADV_ENDGAME);
				total = advanced_endgame_eval(total, turn);
			}
			br_advanced_fired = true;
			br_advanced_total = total;
			br_run = total;
		}
	}
	
	// Gap-P: passer king-race realizability in ALL phases (gated). Lifts the danger of an advancing
	// passer (king-race + getPPIncrement) out of the deep-endgame-only advanced_endgame_eval gate so
	// it fires in the midgame too, where the Tal-bot a-pawn marched unchecked. Phase-ramped: full
	// weight in deep endgame (phase_score~128, = the old AE behavior, which is skipped when this is on)
	// down to PASSER_KRACE_MG_PCT in the pure midgame. Default off = byte-identical.
	// Under V3 the king-race is priced per-passer, soft-gated by R, inside evaluate_passers() — so the aggregate
	// delta must NOT also fire (V3 removed from this guard to avoid double-counting).
	if (Config::ENABLE_PASSER_KRACE_MG || Config::ENABLE_PASSER_V2){
		int krace = passer_realizability_delta(turn);
		int kpct = Config::PASSER_KRACE_MG_PCT + (100 - Config::PASSER_KRACE_MG_PCT) * phase_score / 128;
		total += (krace * kpct) / 100;
	}

	/*
		In this code section, boost both white and blacks score based on the existence of bishop and knight pairs
	*/
	// Dynamic openness: the bishop pair is worth more in OPEN positions (few pawns). Gated -> byte-identical.
	// Kaufman imbalance (below) owns bishop-pair + knight-redundancy; skip the flat pair bonuses when it is on.
	if (!Config::ENABLE_KAUFMAN_IMBALANCE) {
		int pair_gain = 256;
		if (Config::MOD_PAIR_OPEN)
			pair_gain = mod_gain(Config::MOD_PAIR_OPEN, 12 - __builtin_popcountll(pawns), 3, 0, 0, 0);
		if (__builtin_popcountll(occupied_white&bishops) == 2){
			total -= Config::MOD_PAIR_OPEN ? ((Config::BISHOP_PAIR_BONUS * pair_gain) >> 8) : Config::BISHOP_PAIR_BONUS;
		}
		if (__builtin_popcountll(occupied_white&knights) == 2){
			total -= Config::KNIGHT_PAIR_BONUS;
		}
		if (__builtin_popcountll(occupied_black&bishops) == 2){
			total += Config::MOD_PAIR_OPEN ? ((Config::BISHOP_PAIR_BONUS * pair_gain) >> 8) : Config::BISHOP_PAIR_BONUS;
		}
		if (__builtin_popcountll(occupied_black&knights) == 2){
			total += Config::KNIGHT_PAIR_BONUS;
		}
	}
	br_pairs = total - br_run; br_run = total;

	// Kaufman quadratic material-imbalance (public model; coefficients fit from our data, kaufman_fit.py 800 50).
	// A single scalar re-pricing material by the whole piece census. Counts index: 0=bishop-pair pseudo-piece,
	// 1=P 2=N 3=B 4=R 5=Q. scalar (White-POV, milli-pawn) = sum over pt2<=pt1 of OURS*(cw1*cw2 - cb1*cb2) +
	// THEIRS*(cw1*cb2 - cb1*cw2); total is Black-positive so subtract. Gated default-off = byte-identical.
	if (Config::ENABLE_KAUFMAN_IMBALANCE) {
		static constexpr int KAUFMAN_OURS[6][6] = {
			{    26,     0,     0,     0,     0,     0 },  // PAIR
			{    -3,    13,     0,     0,     0,     0 },  // P
			{     4,   178,   -28,     0,     0,     0 },  // N
			{    53,  -106,   162,    29,     0,     0 },  // B
			{    11,   -80,  -108,    98,   -90,     0 },  // R
			{   -23,   163,   131,   152,    -3,    38 },  // Q
		};
		static constexpr int KAUFMAN_THEIRS[6][6] = {
			{     0,     0,     0,     0,     0,     0 },  // PAIR
			{   -89,     0,     0,     0,     0,     0 },  // P
			{    54,  -104,     0,     0,     0,     0 },  // N
			{   -47,     7,   120,     0,     0,     0 },  // B
			{   -29,   226,   -81,  -102,     0,     0 },  // R
			{    39,   120,   -11,   -88,   113,     0 },  // Q
		};
		int cw[6], cb[6];
		cw[0] = (__builtin_popcountll(occupied_white & bishops) >= 2);
		cb[0] = (__builtin_popcountll(occupied_black & bishops) >= 2);
		cw[1] = __builtin_popcountll(occupied_white & pawns);   cb[1] = __builtin_popcountll(occupied_black & pawns);
		cw[2] = __builtin_popcountll(occupied_white & knights); cb[2] = __builtin_popcountll(occupied_black & knights);
		cw[3] = __builtin_popcountll(occupied_white & bishops); cb[3] = __builtin_popcountll(occupied_black & bishops);
		cw[4] = __builtin_popcountll(occupied_white & rooks);   cb[4] = __builtin_popcountll(occupied_black & rooks);
		cw[5] = __builtin_popcountll(occupied_white & queens);  cb[5] = __builtin_popcountll(occupied_black & queens);
		long kauf = 0;
		for (int pt1 = 0; pt1 < 6; ++pt1)
			for (int pt2 = 0; pt2 <= pt1; ++pt2)
				kauf += (long)KAUFMAN_OURS[pt1][pt2]   * (cw[pt1]*cw[pt2] - cb[pt1]*cb[pt2])
				      + (long)KAUFMAN_THEIRS[pt1][pt2] * (cw[pt1]*cb[pt2] - cb[pt1]*cw[pt2]);
		total -= (int)(kauf * Config::KAUFMAN_SCALE / 100);   // White-POV milli-pawn -> Black-positive total
		br_kaufman = total - br_run; br_run = total;
	}

	// S4: placement-confidence shrinkage in LEVEL-material MIDGAME positions. Large placement claims there are
	// over-confident / collapse-prone (level_sep.py: lost level-positions over-fire placement ~2x vs healthy).
	// Shrink the placement snapshot (br_pieces) toward 0 in proportion to its excess over a floor. Integer/
	// bitwise, cold tail (once per eval), gated default-off = byte-identical.
	if (Config::MOD_PIECES_LEVEL && !isEndGame){
		int matedge = blackPieceVal - whitePieceVal;
		if (matedge < 0) matedge = -matedge;
		if (matedge <= Config::MOD_PIECES_MAT_THRESH){
			int ap = br_pieces < 0 ? -br_pieces : br_pieces;
			int excess = ap - Config::MOD_PIECES_FLOOR;
			if (excess > 0){
				int cut = (Config::MOD_PIECES_LEVEL * excess) >> 8;
				if (cut > ap) cut = ap;                       // never flip the placement sign
				total -= (br_pieces > 0) ? cut : -cut;        // pull the placement contribution toward 0
			}
		}
	}

	// Placement-confidence conditioning on the offensive-vs-defensive CONTROL balance (the same board-info
	// detector king-safety reads): the placement claim favours one side; damp it toward 0 when THAT side's
	// activity is not backed by a board-control edge (phantom activity over-credited = the midgame
	// over-optimism collapse pattern). Damp-only (gain <= 256 for an unbacked edge), integer/bitwise, cold
	// tail (once per eval), gated default-off = byte-identical.
	if (Config::MOD_PIECES_CONTROL && !isEndGame){
		int control_edge = (br_pieces > 0) ? (blackOffensiveScore - std::max(whiteDefensiveScore, 0))
		                                   : (whiteOffensiveScore - std::max(blackDefensiveScore, 0));
		int g = mod_gain(Config::MOD_PIECES_CONTROL, std::min(0, control_edge), 8, 0, 0, 0);
		int adj = (br_pieces * g) >> 8;
		total += adj - br_pieces;                             // apply the (toward-0) delta on the unbacked claim
	}

	// Greed-under-attack conditioning (failure-classification cluster: grabbing/pushing while DEFENDING
	// HEAVILY). The placement claim favours one side; a side that is itself under attack cannot cash a
	// static placement edge, so damp it by the OPPONENT's offensive pressure on the favoured side. Distinct
	// detector from MOD_PIECES_CONTROL (which reads the favoured side's OWN unbacked activity): this reads
	// the opponent's attack ON the favoured side. Damp-only, integer/bitwise, cold tail, gated default-off.
	if (Config::MOD_PIECES_DEFEND && !isEndGame){
		// Net attack ON the favoured side = opponent offense MINUS the favoured side's own offense. Floored
		// at 0 so the damp fires ONLY when the favoured side is being out-attacked (genuinely on the
		// defensive) and NOT when it is itself the aggressor — there the advanced placement is earned. This
		// two-detector gate is the data-derived fix to the single-signal version (which helped defenders but
		// hurt attackers); it keeps the helps and drops the collateral.
		int net_attack = (br_pieces > 0) ? (whiteOffensiveScore - blackOffensiveScore)
		                                 : (blackOffensiveScore - whiteOffensiveScore);
		// Deadzone: only damp once net_attack clears MOD_PIECES_DEFEND_THRESH, so marginal/sharp positions
		// (small net imbalance, where placement is load-bearing and a damp scatters move choice) are left
		// untouched and only clearly-on-the-defensive positions are conditioned. THRESH=0 = no deadzone.
		int net_def = std::max(0, net_attack - Config::MOD_PIECES_DEFEND_THRESH);
		int g = mod_gain(Config::MOD_PIECES_DEFEND, -net_def, 8, 0, 0, 0);
		int adj = (br_pieces * g) >> 8;
		total += adj - br_pieces;                             // pull the placement claim toward 0 under net attack
	}

	// Whole-board mobility imbalance (piece activity) -- the SF-style term our eval lacks. Count squares each
	// side attacks (from the already-built attack_bitmasks, excluding own-occupied), net Black-positive. Our
	// PST placement over-credits our pieces' squares while blind to the opponent out-activating us (validated:
	// the post-refutation leaf over-read correlates -0.5 with our attacked-square edge). ADDITIVE (shifts the
	// feature ratio, not a damp) and SLOW (moves with the material resolution) => volatility-safe. Default-off.
	if (Config::ENABLE_MOBILITY){
		int wmob = 0, bmob = 0;
		for (int sq = 0; sq < 64; ++sq){
			uint64_t a = attack_bitmasks[sq];
			if (!a) continue;
			uint64_t bit = 1ULL << sq;
			if ((a & occupied_whiteMask) && !(bit & occupied_whiteMask)) wmob++;
			if ((a & occupied_blackMask) && !(bit & occupied_blackMask)) bmob++;
		}
		total += (bmob - wmob) * Config::MOBILITY_SCALE;   // Black-positive: opponent's activity edge discounts our nominal lead
	}

	// Realizability damp on the pawn-placement credit (br_pt_pawns) when a pawn/positional lead is NOT
	// backed by a non-pawn (piece) material edge. The fantasy-vs-real discriminator: real wins are up
	// ~a piece (npedge large); fantasy wins are pawn-only/positional (npedge ~0) and don't convert. A
	// clamped linear ramp (not a hard gate: npedge jumps on every trade, so a cliff would let the search
	// game the boundary). Midgame-only -- a pure pawn endgame has npedge~0 yet converts (KPK), so the
	// endgame draw-scale lane owns that case; gating here spares winning pawn endgames. Damp-only, cold
	// tail (once per eval), integer/bitwise, gated default-off = byte-identical.
	if (((Config::ENABLE_NPEDGE_DAMP && !isEndGame) || (Config::ENABLE_NPEDGE_DAMP_EG && isEndGame)) && br_pt_pawns != 0){
		int wnp = __builtin_popcountll(knightsMask & occupied_whiteMask) * values[KNIGHT]
		        + __builtin_popcountll(bishopsMask & occupied_whiteMask) * values[BISHOP]
		        + __builtin_popcountll(rooksMask   & occupied_whiteMask) * values[ROOK]
		        + __builtin_popcountll(queensMask  & occupied_whiteMask) * values[QUEEN];
		int bnp = __builtin_popcountll(knightsMask & occupied_blackMask) * values[KNIGHT]
		        + __builtin_popcountll(bishopsMask & occupied_blackMask) * values[BISHOP]
		        + __builtin_popcountll(rooksMask   & occupied_blackMask) * values[ROOK]
		        + __builtin_popcountll(queensMask  & occupied_blackMask) * values[QUEEN];
		// Non-pawn material edge for the side the pawn-placement claim favours (br_pt_pawns is Black-positive).
		int npedge = (br_pt_pawns > 0) ? (bnp - wnp) : (wnp - bnp);
		// Endgame guard: the DEFENDER (side without the pawn-placement claim) must still hold real piece material,
		// else this is a pure pawn endgame that converts (KPK) and must not be damped. Midgame path is unguarded.
		int defender_np = (br_pt_pawns > 0) ? wnp : bnp;
		bool eg_pawn_endgame = isEndGame && defender_np < Config::NPEDGE_EG_PIECE_FLOOR;
		// Clamped linear ramp: 0 (fully unbacked, full damp) at/below LO, 256 (fully backed, no damp) at/above HI.
		int fnp;
		if (npedge <= Config::NPEDGE_DAMP_LO) fnp = 0;
		else if (npedge >= Config::NPEDGE_DAMP_HI) fnp = 256;
		else fnp = (256 * (npedge - Config::NPEDGE_DAMP_LO)) / (Config::NPEDGE_DAMP_HI - Config::NPEDGE_DAMP_LO);
		int damp = (Config::NPEDGE_DAMP_MAX * (256 - fnp)) >> 8; // damp depth in /256, capped at NPEDGE_DAMP_MAX
		// Tactical-tension gate (quiet-only): ramp the damp to zero as pending captures rise, so it fires only
		// in quiet positions and never disturbs the search's tactical resolution (the sts-stratum leak). 0 = off.
		if (Config::NPEDGE_DAMP_TQUIET > 0){
			int tq = Config::NPEDGE_DAMP_TQUIET;
			int tg = (g_capg_tension >= tq) ? 0 : (256 * (tq - g_capg_tension)) / tq; // /256, 256 at tension 0
			damp = (damp * tg) >> 8;
		}
		int gain = 256 - damp;                                  // retained fraction of the pawn-placement claim
		int scaled = (br_pt_pawns * gain) >> 8;
		if (!eg_pawn_endgame)
			total += scaled - br_pt_pawns;                      // pull the unbacked pawn-placement claim toward 0
	}

	// Closedness imbalance (env-gated, default off = byte-identical). Shifts knight and rook value by
	// pawn-structure closedness -- a Kaufman-family question (which piece is better in this structure?)
	// rather than a convertibility one. Bishops are deliberately absent here and are handled inside
	// get_bishop_colour_complex_score instead, which already owns that signal via `block` and `mob`.
	if (Config::ENABLE_CLOSEDNESS){
		int c = pawn_closedness();
		int net_n = __builtin_popcountll(occupied_white & knights) - __builtin_popcountll(occupied_black & knights);
		int net_r = __builtin_popcountll(occupied_white & rooks)   - __builtin_popcountll(occupied_black & rooks);
		// Black-positive convention: a White edge must LOWER the total, hence the subtraction.
		total -= net_n * Config::CLOSED_N[c] + net_r * Config::CLOSED_R[c];
	}

	// Winnability (env-gated, default off = byte-identical). Applied ONCE to the summed total and BEFORE
	// the convertibility scale below, matching SF's ordering (initiative -> scale factor -> boost).
	// Sign-preserving: bounded below by -|total|, so it can drive a score to zero but never past it.
	// We hold one blended total rather than an (mg,eg) pair, so SF's "damp-only in mg, two-way in eg"
	// becomes a phase blend of those two forms -- the boost half fades out toward the opening.
	if (Config::ENABLE_WINNABILITY){
		int cx = position_complexity(white_passed_pawns, black_passed_pawns);
		int mg_form = std::min(cx + Config::WINNAB_MG_OFFSET, 0);   // damp-only, never a midgame bonus
		int eg_form = cx;                                           // two-way in the endgame
		int ph = std::max(0, std::min(128, phase_score));
		int units = (mg_form * (128 - ph) + eg_form * ph) / 128;
		int delta = units * Config::WINNAB_SCALE;
		int mag = std::abs(total);
		int sign = (total > 0) - (total < 0);
		total += sign * std::max(delta, -mag);
	}

	// Endgame convertibility scale (env-gated, default off = byte-identical). Damp an unconvertible
	// material/placement lead toward draw, and scale the piece-value boost below by the same factor so
	// the material-conversion bonus is damped coherently. A balanced (~0) total is unaffected; conv_s
	// stays 1.0 in the midgame and whenever the flag is off, so the boost expression is unchanged then.
	double conv_s = 1.0;
	if (Config::ENABLE_ENDGAME_SCALE && isEndGame){
		conv_s = endgame_convertibility_scale(white_passed_pawns, black_passed_pawns);
		total = (int)(total * conv_s);
	}
	//std::cout << " before boost: "<< total << std::endl;
	// Calibrated magnitude for the material-domination boost. At default (PV_BOOST_MAG=10000,
	// PV_BOOST_PHASE_K=0) mag = 10000.0 and the boost expression is the exact original (byte-identical).
	// When PV_BOOST_PHASE_K != 0, damp the boost harder as material thins (phase_score 0=midgame ..
	// 128=endgame) to counter the (matDiff/leaderMat) escalation. Cold tail (once per eval), gated.
	double mag = Config::PV_BOOST_MAG;
	if (Config::PV_BOOST_PHASE_K){
		int damp = (Config::PV_BOOST_MAG * Config::PV_BOOST_PHASE_K * phase_score) >> 14;
		mag = std::max(0, Config::PV_BOOST_MAG - damp);
	}
	// Dynamic contextual material: condition the domination boost on convertibility context the
	// (matDiff/leaderMat) ratio ignores -- pawn count and opposite-coloured bishops. Gated -> byte-identical.
	int mat_gain = 256;
	if (Config::MOD_MAT_PAWNS | Config::MOD_MAT_OPPB){
		int wb = __builtin_popcountll(occupied_white & bishops);
		int bb = __builtin_popcountll(occupied_black & bishops);
		int opp_b = (wb == 1 && bb == 1 &&
			(((occupied_white & bishops) & LIGHT_SQUARES) != 0) != (((occupied_black & bishops) & LIGHT_SQUARES) != 0)) ? 1 : 0;
		mat_gain = mod_gain(Config::MOD_MAT_PAWNS, __builtin_popcountll(pawns) - 12, 3, Config::MOD_MAT_OPPB, opp_b, 0);
	}
	// Mobility edge (cheap, once, gated): a material lead is CRAMPED/illusory if our pieces are not more mobile
	// than the opponent's (the collapse discriminator: +4p material yet -0.8 mobility). Computed only when the
	// mobility conditioner is on -> default byte-identical.
	int pv_wmob = 0, pv_bmob = 0;
	if (Config::MOD_PVBOOST_MOB){
		for (int sq = 0; sq < 64; ++sq){
			uint64_t a = attack_bitmasks[sq]; if (!a) continue;
			uint64_t bit = 1ULL << sq;
			if ((a & occupied_white) && !(bit & occupied_white)) pv_wmob++;
			if ((a & occupied_black) && !(bit & occupied_black)) pv_bmob++;
		}
	}
	if (blackPieceVal > whitePieceVal){
		if(boost_black_for_piece_value_advantage){
			int boost = (int)(((blackPieceVal - whitePieceVal)/ (1.0 * blackPieceVal)) * mag * conv_s);
			if (Config::MOD_MAT_PAWNS | Config::MOD_MAT_OPPB) boost = (boost * mat_gain) >> 8;
			// Compensation: a material lead is worth LESS when the opponent has an unmatched attack we are
			// ignoring (the collapse over-read). Damp the boost by the opponent's offense-vs-our-defense edge.
			if (Config::MOD_PVBOOST_COMP){
				int comp = whiteOffensiveScore - std::max(blackDefensiveScore, 0);
				boost = (boost * mod_gain(Config::MOD_PVBOOST_COMP, -std::max(0, comp), 8, 0, 0, 0)) >> 8;
			}
			// Mobility: damp the lead when OUR (the leader's) mobility edge is not positive = cramped material,
			// but ONLY when we are not out-attacking (low offense edge) -- committed-to-attack low mobility is
			// "engaged", not "cramped", and damping it wrongly discourages correct attacks (King-Activity regress).
			if (Config::MOD_PVBOOST_MOB && (blackOffensiveScore - whiteOffensiveScore) <= 0)
				boost = (boost * mod_gain(Config::MOD_PVBOOST_MOB, std::min(0, pv_bmob - pv_wmob), 0, 0, 0, 0)) >> 8;
			total += boost;
		}

	}else if (whitePieceVal > blackPieceVal){
		if(boost_white_for_piece_value_advantage){
			int boost = (int)(((whitePieceVal - blackPieceVal)/ (1.0 * whitePieceVal)) * mag * conv_s);
			if (Config::MOD_MAT_PAWNS | Config::MOD_MAT_OPPB) boost = (boost * mat_gain) >> 8;
			if (Config::MOD_PVBOOST_COMP){
				int comp = blackOffensiveScore - std::max(whiteDefensiveScore, 0);
				boost = (boost * mod_gain(Config::MOD_PVBOOST_COMP, -std::max(0, comp), 8, 0, 0, 0)) >> 8;
			}
			if (Config::MOD_PVBOOST_MOB && (whiteOffensiveScore - blackOffensiveScore) <= 0)
				boost = (boost * mod_gain(Config::MOD_PVBOOST_MOB, std::min(0, pv_wmob - pv_bmob), 0, 0, 0, 0)) >> 8;
			total -= boost;
		}
	}
	br_pv_boost = total - br_run; br_run = total;
	//std::cout << total << std::endl;
	//std::cout << "AAAA: " << approximate_capture_gains1(occupied & ~kings, turn) << " occupied: " << (occupied & ~kings) << " turn: " << turn <<  std::endl;
	//std::cout << total << " " << whiteOffensiveScore << " " << whiteDefensiveScore << " " <<  blackOffensiveScore << " " << blackDefensiveScore << " " <<std::endl;

	// Pawn-majority / candidate-passer bonus. A wing pawn majority (queenside files a-d or kingside
	// e-h) can force a passed pawn before one exists; the rest of the eval rewards a pawn only once it
	// is ACTUALLY passed, so pawn-up positions are under-read. Per surplus pawn, with PACE-tunable
	// modulators (advancement / outside / blockade). Added here (after the advanced-endgame replace) so
	// it survives into the final total. base MAG = 0 = off = byte-identical (modulators then inert).
	if (Config::PAWN_MAJORITY_MAG_MG > 0 || Config::PAWN_MAJORITY_MAG_EG > 0){
		uint64_t wp = pawnsMask & occupied_whiteMask;
		uint64_t bp = pawnsMask & occupied_blackMask;
		constexpr uint64_t QUEENSIDE = BB_FILES[0] | BB_FILES[1] | BB_FILES[2] | BB_FILES[3];
		constexpr uint64_t KINGSIDE  = BB_FILES[4] | BB_FILES[5] | BB_FILES[6] | BB_FILES[7];
		int wq = __builtin_popcountll(wp & QUEENSIDE), bq = __builtin_popcountll(bp & QUEENSIDE);
		int wk = __builtin_popcountll(wp & KINGSIDE),  bk = __builtin_popcountll(bp & KINGSIDE);
		// Enemy minors can blockade the would-be passer (knight especially); contextual discount.
		int w_blockers = __builtin_popcountll((knightsMask | bishopsMask) & occupied_blackMask);
		int b_blockers = __builtin_popcountll((knightsMask | bishopsMask) & occupied_whiteMask);
		// Enemy king file, for the outside-majority (passer drags the king) test. Default to centre.
		uint64_t wkbb = kingsMask & occupied_whiteMask, bkbb = kingsMask & occupied_blackMask;
		bool wking_qs = wkbb ? ((__builtin_ctzll(wkbb) & 7) <= 3) : false;
		bool bking_qs = bkbb ? ((__builtin_ctzll(bkbb) & 7) <= 3) : false;
		// Linear MG->EG blend by phase (0 = midgame .. 128 = deep endgame).
		int unit = (Config::PAWN_MAJORITY_MAG_MG * (128 - phase_score) + Config::PAWN_MAJORITY_MAG_EG * phase_score) / 128;
		// Advancement of a wing's spearhead pawn (0..7 from the owner's side; more = closer to promoting).
		auto white_adv = [](uint64_t m) -> int { return m ? ((63 - __builtin_clzll(m)) >> 3) : 0; };
		auto black_adv = [](uint64_t m) -> int { return m ? (7 - ((__builtin_ctzll(m)) >> 3)) : 0; };
		auto wing_bonus = [&](int surplus, int lead_adv, bool outside, int blockers) -> int {
			if (surplus <= 0 || unit <= 0) return 0;
			int b = unit * surplus;
			b += Config::PAWN_MAJORITY_ADV_K * lead_adv * surplus;
			if (outside) b += Config::PAWN_MAJORITY_OUTSIDE_K * surplus;
			b -= Config::PAWN_MAJORITY_BLOCKADE_K * blockers * surplus;
			return b > 0 ? b : 0;
		};
		// total is Black-positive: a White majority is White's advantage -> subtract.
		total -= wing_bonus(wq - bq, white_adv(wp & QUEENSIDE), !bking_qs, w_blockers);
		total -= wing_bonus(wk - bk, white_adv(wp & KINGSIDE),   bking_qs, w_blockers);
		total += wing_bonus(bq - wq, black_adv(bp & QUEENSIDE), !wking_qs, b_blockers);
		total += wing_bonus(bk - wk, black_adv(bp & KINGSIDE),   wking_qs, b_blockers);
	}
	int br_pawn_majority = total - br_run; br_run = total;

	// Pawn-structure weaknesses. ISOLATED: no friendly pawn on either adjacent file. BACKWARD: adjacent
	// friendly pawns exist but all are more advanced (none at/behind this rank) AND the stop square is
	// attacked by an enemy pawn -> can't advance safely. Gated: both PEN=0 => byte-identical. total is
	// Black-positive (a White weakness -> +, a Black weakness -> -). White pawns advance to higher squares.
	if (Config::ISOLATED_PAWN_PEN > 0 || Config::BACKWARD_PAWN_PEN > 0){
		uint64_t wp = pawnsMask & occupied_whiteMask;
		uint64_t bp = pawnsMask & occupied_blackMask;
		uint64_t w_att = ((wp & ~BB_FILE_A) << 7) | ((wp & ~BB_FILE_H) << 9);   // squares White pawns attack
		uint64_t b_att = ((bp & ~BB_FILE_A) >> 9) | ((bp & ~BB_FILE_H) >> 7);   // squares Black pawns attack
		uint64_t t = wp;
		while (t){
			uint8_t s = __builtin_ctzll(t); t &= t - 1;
			uint8_t x = s & 7, y = s >> 3;
			uint64_t adj = ((x > 0) ? BB_FILES[x - 1] : 0ULL) | ((x < 7) ? BB_FILES[x + 1] : 0ULL);
			if ((adj & wp) == 0){
				total += Config::ISOLATED_PAWN_PEN;
			} else if (Config::BACKWARD_PAWN_PEN > 0 && y < 7){
				uint64_t below_incl = (1ULL << ((y + 1) << 3)) - 1;            // ranks 0..y
				// SF gates backwardness on (leverPush | blocked): the stop square is either ATTACKED by an
				// enemy pawn or OCCUPIED by one. We previously tested only the attacked half, so a pawn
				// frozen by a pawn directly in front was never flagged.
				if ((adj & wp & below_incl) == 0
				    && ((b_att & BB_SQUARES[s + 8]) || (bp & BB_SQUARES[s + 8])))
					total += Config::BACKWARD_PAWN_PEN;
			}
		}
		t = bp;
		while (t){
			uint8_t s = __builtin_ctzll(t); t &= t - 1;
			uint8_t x = s & 7, y = s >> 3;
			uint64_t adj = ((x > 0) ? BB_FILES[x - 1] : 0ULL) | ((x < 7) ? BB_FILES[x + 1] : 0ULL);
			if ((adj & bp) == 0){
				total -= Config::ISOLATED_PAWN_PEN;
			} else if (Config::BACKWARD_PAWN_PEN > 0 && y > 0){
				uint64_t above_incl = ~((1ULL << (y << 3)) - 1);              // ranks y..7
				if ((adj & bp & above_incl) == 0
				    && ((w_att & BB_SQUARES[s - 8]) || (wp & BB_SQUARES[s - 8])))
					total -= Config::BACKWARD_PAWN_PEN;
			}
		}
	}
	int br_pawn_struct = total - br_run; br_run = total;

	// Minor-piece OUTPOSTS: a knight/bishop in the enemy half, defended by an own pawn, that no enemy pawn on an
	// adjacent file can ever advance to attack. Gated: both = 0 => byte-identical. total is Black-positive, so a
	// White outpost (White's advantage) subtracts, a Black outpost adds. White outpost ranks 4-6 (y 3..5).
	if (Config::OUTPOST_KNIGHT > 0 || Config::OUTPOST_BISHOP > 0){
		uint64_t wp = pawnsMask & occupied_whiteMask;
		uint64_t bp = pawnsMask & occupied_blackMask;
		uint64_t w_att = ((wp & ~BB_FILE_A) << 7) | ((wp & ~BB_FILE_H) << 9);
		uint64_t b_att = ((bp & ~BB_FILE_A) >> 9) | ((bp & ~BB_FILE_H) >> 7);
		uint64_t t = (knightsMask | bishopsMask) & occupied_whiteMask;
		while (t){
			uint8_t s = __builtin_ctzll(t); t &= t - 1;
			uint8_t x = s & 7, y = s >> 3;
			if (y < 3 || y > 5) continue;                       // enemy half (ranks 4-6)
			if (!(w_att & BB_SQUARES[s])) continue;             // must be defended by an own pawn
			uint64_t adj = ((x > 0) ? BB_FILES[x - 1] : 0ULL) | ((x < 7) ? BB_FILES[x + 1] : 0ULL);
			uint64_t above = ~((1ULL << ((y + 1) << 3)) - 1);   // ranks strictly ahead (an enemy pawn could advance)
			if ((adj & bp & above) != 0) continue;
			total -= (knightsMask & BB_SQUARES[s]) ? Config::OUTPOST_KNIGHT : Config::OUTPOST_BISHOP;
		}
		t = (knightsMask | bishopsMask) & occupied_blackMask;
		while (t){
			uint8_t s = __builtin_ctzll(t); t &= t - 1;
			uint8_t x = s & 7, y = s >> 3;
			if (y < 2 || y > 4) continue;                       // enemy half (ranks 3-5, mirror)
			if (!(b_att & BB_SQUARES[s])) continue;
			uint64_t adj = ((x > 0) ? BB_FILES[x - 1] : 0ULL) | ((x < 7) ? BB_FILES[x + 1] : 0ULL);
			uint64_t below = (1ULL << (y << 3)) - 1;            // ranks strictly ahead for White (a White pawn could advance)
			if ((adj & wp & below) != 0) continue;
			total += (knightsMask & BB_SQUARES[s]) ? Config::OUTPOST_KNIGHT : Config::OUTPOST_BISHOP;
		}
	}
	int br_outpost = total - br_run; br_run = total;

	// SPACE: rank-progressive control of the enemy half by PAWNS and KNIGHTS (the piece types whose advanced
	// control is under-scored — rook/bishop forward reach is already in the cheap-mobility surrogates, the centre
	// in central/PSQT). Credits the improving quiet advance (pawn push, knight-to-outpost) a flat PSQT misses;
	// deeper control is worth more (rank weight 1/2/3). Gated: 0 => byte-identical. total is Black-positive, so
	// White's space subtracts and Black's adds.
	if ((Config::SPACE_MAG > 0 || Config::SPACE_KNIGHT_MAG > 0) && phase_score < Config::SPACE_PHASE_MAX){
		uint64_t wp = pawnsMask & occupied_whiteMask;
		uint64_t bp = pawnsMask & occupied_blackMask;
		uint64_t wpc = ((wp & ~BB_FILE_A) << 7) | ((wp & ~BB_FILE_H) << 9);   // white pawn attacks
		uint64_t bpc = ((bp & ~BB_FILE_A) >> 9) | ((bp & ~BB_FILE_H) >> 7);   // black pawn attacks
		uint64_t wnc = 0, bnc = 0;
		uint64_t t = knightsMask & occupied_whiteMask;
		while (t){ uint8_t s = __builtin_ctzll(t); t &= t - 1; wnc |= BB_KNIGHT_ATTACKS[s]; }
		t = knightsMask & occupied_blackMask;
		while (t){ uint8_t s = __builtin_ctzll(t); t &= t - 1; bnc |= BB_KNIGHT_ATTACKS[s]; }
		// Rank-weighted controlled-square counts (deeper = worth more), pawn and knight kept separate so each
		// carries its own magnitude — the knight component is noisier than the pawn component.
		int wp_s = __builtin_popcountll(wpc & BB_RANK_5) + __builtin_popcountll(wpc & BB_RANK_6) * 2 + __builtin_popcountll(wpc & BB_RANK_7) * 3;
		int bp_s = __builtin_popcountll(bpc & BB_RANK_4) + __builtin_popcountll(bpc & BB_RANK_3) * 2 + __builtin_popcountll(bpc & BB_RANK_2) * 3;
		int wn_s = __builtin_popcountll(wnc & BB_RANK_5) + __builtin_popcountll(wnc & BB_RANK_6) * 2 + __builtin_popcountll(wnc & BB_RANK_7) * 3;
		int bn_s = __builtin_popcountll(bnc & BB_RANK_4) + __builtin_popcountll(bnc & BB_RANK_3) * 2 + __builtin_popcountll(bnc & BB_RANK_2) * 3;
		total -= wp_s * Config::SPACE_MAG + wn_s * Config::SPACE_KNIGHT_MAG;
		total += bp_s * Config::SPACE_MAG + bn_s * Config::SPACE_KNIGHT_MAG;
	}
	int br_space = total - br_run; br_run = total;

	// Per-piece MOBILITY: popcount(piece attacks & the safe mobilityArea) -> nonlinear MobilityBonus, reusing the
	// cheap PEXT attack lookups. Gated: default-off => byte-identical (and mobilityArea only computed when on).
	// total is Black-positive: a White piece's mobility favours White (subtract), Black's adds.
	if (Config::ENABLE_PIECE_MOBILITY){
		uint64_t t = knights | bishops | rooks | queens;
		while (t){
			uint8_t s = __builtin_ctzll(t); t &= t - 1;
			uint64_t sq = BB_SQUARES[s];
			bool white = (occupied_white & sq) != 0;
			uint64_t att; const int* tbl;
			if (knights & sq){ att = BB_KNIGHT_ATTACKS[s]; tbl = MobilityBonus_Knight; }
			else if (bishops & sq){ att = BB_DIAG_ATTACKS[s][BB_DIAG_MASKS[s] & occupied]; tbl = MobilityBonus_Bishop; }
			else if (rooks & sq){ att = BB_RANK_ATTACKS[s][BB_RANK_MASKS[s] & occupied] | BB_FILE_ATTACKS[s][BB_FILE_MASKS[s] & occupied]; tbl = MobilityBonus_Rook; }
			else { att = BB_DIAG_ATTACKS[s][BB_DIAG_MASKS[s] & occupied] | BB_RANK_ATTACKS[s][BB_RANK_MASKS[s] & occupied] | BB_FILE_ATTACKS[s][BB_FILE_MASKS[s] & occupied]; tbl = MobilityBonus_Queen; }
			int b = tbl[__builtin_popcountll(att & (white ? mobilityArea_white : mobilityArea_black))];
			if (Config::SCALE_MOBILITY != 100) b = (b * Config::SCALE_MOBILITY) / 100;
			total += white ? -b : b;
		}
	}
	int br_mobility = total - br_run; br_run = total;

	// Tension-conditioned rook-file boost: amplify the midgame rook open-file/7th/connected edge (accumulated in
	// g_rook_file_bonus during the per-piece pass) in QUIET positions, leaving it at default in tactical ones. Uses
	// the capg tension detector (fresh only in full eval; capg runs earlier at !g_eval_light). g_rook_file_bonus is
	// 0 in the endgame (different rook evaluator), so this is midgame-only. Gated off => byte-identical.
	if (!g_eval_light && Config::ENABLE_ROOK_TENSION_COND){
		int rs = rook_tension_scale();
		if (rs != 100) total += g_rook_file_bonus * (rs - 100) / 100;
	}
	int br_rook_cond = total - br_run; br_run = total;

	// Diagnostic-only: publish the per-term attribution (read-only w.r.t. `total`; see EvalBreakdown).
	if (g_capture_eval_breakdown){
		g_eval_breakdown.total = total;
		g_eval_breakdown.pieces = br_pieces;
		g_eval_breakdown.material = blackPieceVal - whitePieceVal;
		g_eval_breakdown.capture_gains = br_capture;
		g_eval_breakdown.passed_pawn_support = br_passed;
		g_eval_breakdown.latent_threat = br_latent;
		g_eval_breakdown.threats = br_threats;
		g_eval_breakdown.king_safety = br_king_safety;
		g_eval_breakdown.central = br_central;
		g_eval_breakdown.imbalance_white = br_imbalance_white;
		g_eval_breakdown.imbalance_black = br_imbalance_black;
		g_eval_breakdown.pair_bonus = br_pairs;
		g_eval_breakdown.piece_value_boost = br_pv_boost;
		g_eval_breakdown.kaufman_imbalance = br_kaufman;
		g_eval_breakdown.pawn_majority = br_pawn_majority;
		g_eval_breakdown.pawn_struct = br_pawn_struct;
		g_eval_breakdown.outpost = br_outpost;
		g_eval_breakdown.space = br_space;
		g_eval_breakdown.mobility = br_mobility;
		g_eval_breakdown.rook_cond = br_rook_cond;
		g_eval_breakdown.phase_score = phase_score;
		g_eval_breakdown.is_endgame = isEndGame;
		g_eval_breakdown.advanced_endgame_fired = br_advanced_fired;
		g_eval_breakdown.advanced_endgame_total = br_advanced_total;
		g_eval_breakdown.pt_pawns = br_pt_pawns;
		g_eval_breakdown.pt_knights = br_pt_knights;
		g_eval_breakdown.pt_bishops = br_pt_bishops;
		g_eval_breakdown.pt_rooks = br_pt_rooks;
		g_eval_breakdown.pt_queens = br_pt_queens;
		g_eval_breakdown.pt_kings = br_pt_kings;
		g_eval_breakdown.ae_input     = br_advanced_fired ? br_ae_input   : 0;
		g_eval_breakdown.ae_matedrive = br_advanced_fired ? g_ae_matedrive : 0;
		g_eval_breakdown.ae_passer    = br_advanced_fired ? g_ae_passer    : 0;
		g_eval_breakdown.det_w_offense  = whiteOffensiveScore;
		g_eval_breakdown.det_b_offense  = blackOffensiveScore;
		g_eval_breakdown.det_w_defense  = whiteDefensiveScore;
		g_eval_breakdown.det_b_defense  = blackDefensiveScore;
		g_eval_breakdown.det_w_pieceval = whitePieceVal;
		g_eval_breakdown.det_b_pieceval = blackPieceVal;
		g_eval_breakdown.det_central    = central_score;
		g_eval_breakdown.det_pawn_count = __builtin_popcountll(pawns);
		g_eval_breakdown.det_ks_units_w = g_ks_units_white;
		g_eval_breakdown.det_ks_units_b = g_ks_units_black;
		int wmob = 0, bmob = 0;
		for (int sq = 0; sq < 64; ++sq){
			uint64_t a = attack_bitmasks[sq];
			if (!a) continue;
			uint64_t bit = 1ULL << sq;
			if ((a & occupied_white) && !(bit & occupied_white)) wmob++;
			if ((a & occupied_black) && !(bit & occupied_black)) bmob++;
		}
		g_eval_breakdown.det_w_mobility = wmob;
		g_eval_breakdown.det_b_mobility = bmob;
	}

	// Phase-0 light-eval gap probe: |sum of skippable tail terms| per eval, so the lazy margin/skip-rate can
	// be sized. Recording only -- `total` is already final and is returned unchanged.
	if (Config::LIGHT_GAP_PROBE){
		int adv_delta = br_advanced_fired ? (br_advanced_total - br_ae_input) : 0;
		int gap = br_capture + br_passed + br_latent + adv_delta;
		int ag = gap < 0 ? -gap : gap;
		int b = ag < 100 ? 0 : ag < 250 ? 1 : ag < 500 ? 2 : ag < 1000 ? 3 : ag < 2000 ? 4 : ag < 4000 ? 5 : 6;
		g_lge_hist[b]++;
		g_lge_n++;
		g_lge_abs_capture += br_capture  < 0 ? -br_capture  : br_capture;
		g_lge_abs_passed  += br_passed   < 0 ? -br_passed   : br_passed;
		g_lge_abs_latent  += br_latent   < 0 ? -br_latent   : br_latent;
		g_lge_abs_adv     += adv_delta   < 0 ? -adv_delta   : adv_delta;
	}

	return total;
}

EvalBreakdown eval_breakdown_capture(int moveNum, bool turn, uint64_t pawnsMask, uint64_t knightsMask, uint64_t bishopsMask, uint64_t rooksMask, uint64_t queensMask, uint64_t kingsMask, uint64_t occupied_whiteMask, uint64_t occupied_blackMask, uint64_t occupiedMask, uint64_t castlingRights){

	/*
		Diagnostic wrapper: run the REAL static eval with term capture enabled and return the per-term
		breakdown. The global is zeroed first so the practically-drawn early-return (which skips the publish
		block) still yields an honest all-zero / total-0 reading. Not reentrant; single-threaded diagnostic use.
	*/
	g_eval_breakdown = {};
	g_capture_eval_breakdown = true;
	int total = placement_and_piece_eval(moveNum, turn, pawnsMask, knightsMask, bishopsMask, rooksMask, queensMask, kingsMask, occupied_whiteMask, occupied_blackMask, occupiedMask, castlingRights);
	g_capture_eval_breakdown = false;
	g_eval_breakdown.total = total;
	// Arm provenance. v1 owns the full term taxonomy, so arm 0 declares every field published; a v2 rung
	// sets its own, narrower mask in its publish helper and that survives untouched here. ⚠️ On arm 2
	// (SHADOW) the returned value is v1's and so is the breakdown -- v2 deliberately does not publish.
	g_eval_breakdown.arm = Config::EVAL_ARM;
	if (Config::EVAL_ARM != 1)
		g_eval_breakdown.terms_valid = EB_ALL;
	return g_eval_breakdown;
}

uint8_t lowest_value_attacker(uint64_t attackers, bool attackedColour){
	uint64_t attackingSidePieces = (attackedColour ? occupied_black : occupied_white) & attackers;
	
	if ((attackingSidePieces & pawns) != 0)
        return __builtin_ctzll(attackingSidePieces & pawns); // pawn
    else if ((attackingSidePieces & knights) != 0)
        return __builtin_ctzll(attackingSidePieces & knights);  // knight
    else if ((attackingSidePieces & bishops) != 0)
        return __builtin_ctzll(attackingSidePieces & bishops);  // bishop
    else if ((attackingSidePieces & rooks) != 0)
        return __builtin_ctzll(attackingSidePieces & rooks);  // rook
    else if ((attackingSidePieces & queens) != 0)
        return __builtin_ctzll(attackingSidePieces & queens);  // queen
    else
        return 0; // or INT_MAX, or some sentinel for "no attacker"
}

void apply_basic_capture(uint8_t from, uint8_t to, uint64_t& white_pieces, uint64_t& black_pieces, bool white_to_move) {
	uint64_t from_mask = BB_SQUARES[from];
	uint64_t to_mask   = BB_SQUARES[to];

	if (white_to_move) {
		// Remove piece from 'from' square
		white_pieces &= ~from_mask;

		// Move it to 'to' square
		white_pieces |= to_mask;

		// Remove captured black piece
		black_pieces &= ~to_mask;
	} else {
		// Black's move
		black_pieces &= ~from_mask;
		black_pieces |= to_mask;
		white_pieces &= ~to_mask;
	}
}

inline CaptureInfo* find_last_viable_capture(CaptureStack& captures, uint64_t& white_pieces, uint64_t& black_pieces, bool captureColour) {
	
	uint64_t from_side = captureColour ? white_pieces : black_pieces;
    uint64_t to_side   = captureColour ? black_pieces : white_pieces;

    for (int i = static_cast<int>(captures.size()) - 1; i >= 0; --i) {
        CaptureInfo& cur = captures[i];

        uint8_t from = cur.from;
        uint8_t to   = cur.to;

        bool isValid = ((from_side & BB_SQUARES[from]) != 0) &&
                       ((to_side   & BB_SQUARES[to])   != 0);

        if (isValid) {
            return &cur;
        }
    }

    return nullptr;
}

inline std::optional<CaptureInfo> find_and_pop_last_viable_capture(CaptureStack& captures, uint64_t white_pieces, uint64_t black_pieces, bool captureColour) {
    uint64_t from_side = captureColour ? white_pieces : black_pieces;
    uint64_t to_side   = captureColour ? black_pieces : white_pieces;

    while (!captures.empty()) {
        CaptureInfo cur = captures.back();
        uint8_t from = cur.from;
        uint8_t to   = cur.to;

        bool isValid = ((from_side & BB_SQUARES[from]) != 0) &&
                       ((to_side   & BB_SQUARES[to])   != 0);

        captures.pop_back();  // Always pop, whether valid or not

        if (isValid) {
            return cur;  // Return the valid capture
        }
    }

    return std::nullopt;  // No valid capture found
}

inline bool can_evade(uint8_t target_square, bool target_colour){
	
	// Acquire the attacks mask for the current piece
	uint64_t ourPieces = target_colour ? occupied_white : occupied_black;

	uint64_t pieceAttackMask = attacks_mask(target_colour,occupied,target_square,pieceTypeLookUp[target_square]) & ~ourPieces;

	uint64_t opposingPieces = target_colour ? occupied_black : occupied_white;

	// Loop through the attacks mask
	uint8_t to_square = 0;
	uint64_t bb = pieceAttackMask;
	while (bb) {
		
		// Get the position of the least significant set bit of the mask
		to_square = __builtin_ctzll(bb);	
		bb &= bb - 1;
		//std::cout << int(to_square)<< " "<<  attack_bitmasks[to_square]<< std::endl;
		if (g_capture_eval_breakdown && std::getenv("EVADE_TRACE"))
			std::fprintf(stderr, "  EVADE[%c] from=%d to=%d attackers=%llu safe=%d\n",
			             target_colour ? 'W' : 'B', (int)target_square, (int)to_square,
			             (unsigned long long)(attack_bitmasks[to_square] & opposingPieces),
			             (int)((attack_bitmasks[to_square] & opposingPieces) == 0));
		if ((attack_bitmasks[to_square] & opposingPieces) == 0){
			return true;
		}
	}
	return false;
}

inline int approximate_capture_gains1(uint64_t bb, bool turn) {
    int black_gains = 0;
    int white_gains = 0;

	CaptureStack white_captures;
	CaptureStack black_captures;

    while (bb) {
        uint8_t r = __builtin_ctzll(bb);
        bb &= bb - 1;

        bool current_colour = (occupied_white & (BB_SQUARES[r])) != 0;

        int attackers = num_attackers[r];
        int supporters = num_supporters[r];
        int pressure   = current_colour ? pressure_black[r] : pressure_white[r];
        int support    = current_colour ? support_white[r]  : support_black[r];

        if (attackers == 0)
            continue;

		if (pressure > support) {
			if (supporters == 0) {
				uint8_t from = __builtin_ctzll(attack_bitmasks[r]);
				CaptureInfo newCapture(from, r, square_values[r]);
				//std::cout << "AAFrom: " << (int)from << " to " << int(r) << " value: " << newCapture.value_gained << "  "<< attackers << "  " << supporters << std::endl;
				if (current_colour)
					black_captures.push_back(newCapture);
				else
					white_captures.push_back(newCapture);
			} else {
				uint8_t from = lowest_value_attacker(attack_bitmasks[r], current_colour);
				CaptureInfo newCapture(from, r,  std::max(square_values[r] - square_values[from], 0));
				//std::cout << "BBBFrom: " << (int)from << " to " << int(r) << " value: " << newCapture.value_gained<< "  " << attack_bitmasks[r] << "  "<< attackers << "  " << supporters << std::endl;
				if (current_colour)
					black_captures.push_back(newCapture);
				else
					white_captures.push_back(newCapture);
			}     
        } 
    }

	// 🐛 COLOUR ASYMMETRY: sorting on value_gained ALONE is invariant, but std::sort is NOT STABLE and
	// there is no tie-break, so equal-valued captures keep their insertion order -- which is `ctz`
	// ascending, i.e. SQUARE order, which reverses under a mirror. The consumer takes back(), so the two
	// orientations pick DIFFERENT captures whenever the top entries tie.
	//   base   white {13 P->20 val=1000, 41 R->42 val=1000}  back = 41, the ROOK capture
	//   mirror black {17 R->18 val=1000, 53 P->44 val=1000}  back = 53, the PAWN capture
	// Mirroring maps 41->17 and 13->53, so the tied pair reverses. Only a non-pawn capturing a pawn
	// enters the pawn-rank-bonus branch, so the mirror silently loses it -- base tracked
	// CAPG_PAWN_RANK_CLAMP exactly while the mirror sat at the bare pawn value at EVERY clamp setting.
	// Fix: break ties on (a) least valuable attacker -- MVV-LVA, colour-blind and chess-sensible -- then
	// (b) OWN-PERSPECTIVE square (sq for white, sq^56 for black) so no tie can ever fall back on raw
	// square order again. back() is the chosen capture, so "better" must sort LAST.
	// The own-perspective square tie-break below is invariant under the COLOUR mirror it was built for
	// (a rank flip), but not under a FILE mirror, which leaves ranks alone and reverses file order --
	// so two equal-valued captures on the same rank fall straight back to file order and the flipped
	// position picks the other one. Repro `5k2/8/8/p3Rp2/8/8/6P1/7K w`: Re5 takes two undefended pawns
	// worth exactly 1000 each, base chooses f5 and the flip chooses h5 where mirror(f5) is c5.
	// Attacker-to-target distance is preserved by BOTH mirrors, so ranking on it first removes the
	// file dependence; the square order stays underneath purely as a determinism backstop.
	auto capg_less = [](const CaptureInfo& a, const CaptureInfo& b, bool white_side) {
		// Net gain outranks raw gain when ENABLE_CAPG_NET_SELECT is on; net_gain defaults to
		// value_gained, so this line is inert whenever the net pass did not run.
		if (Config::ENABLE_CAPG_NET_SELECT && a.net_gain != b.net_gain) return a.net_gain < b.net_gain;
		if (a.value_gained != b.value_gained) return a.value_gained < b.value_gained;
		if (!Config::ENABLE_CAPG_INVARIANT_ORDER) return false;   // legacy: no tie-break at all
		const int av = values[pieceTypeLookUp[a.from]], bv = values[pieceTypeLookUp[b.from]];
		if (av != bv) return av > bv;                              // cheaper attacker sorts LATER -> chosen
		if (Config::ENABLE_CAPG_FILE_INVARIANT_TIEBREAK) {
			const int ad = capture_span(a.from, a.to), bd = capture_span(b.from, b.to);
			if (ad != bd) return ad > bd;                          // nearer capture sorts LATER -> chosen
		}
		const int af = white_side ? a.from : (a.from ^ 56), bf = white_side ? b.from : (b.from ^ 56);
		if (af != bf) return af > bf;
		const int at = white_side ? a.to : (a.to ^ 56), bt = white_side ? b.to : (b.to ^ 56);
		return at > bt;
	};

	// Skipped when net selection is on: net_gain is not populated yet, so this pass would order by
	// value_gained and then be immediately superseded by the sort inside the net block below. Sorting
	// twice cost ~5% peak NPS in the first prototype for no behavioural difference.
	if (!Config::ENABLE_CAPG_NET_SELECT) {
		std::sort(black_captures.begin(), black_captures.end(), [&](const CaptureInfo& a, const CaptureInfo& b) {
			return capg_less(a, b, false);
		});

		std::sort(white_captures.begin(), white_captures.end(), [&](const CaptureInfo& a, const CaptureInfo& b) {
			return capg_less(a, b, true);
		});
	}

	bool current_turn = turn;
	uint64_t black_pieces = occupied_black;
	uint64_t white_pieces = occupied_white;
	
	while (!white_captures.empty() || !black_captures.empty()) {
		bool evading = false;

		CaptureStack& own_captures = current_turn ? white_captures : black_captures;
		CaptureStack& opp_captures = current_turn ? black_captures : white_captures;

		// Step 1: Evaluate evasion option
		if (!opp_captures.empty()) {
			CaptureInfo* cur_side_capture = find_last_viable_capture(own_captures, white_pieces, black_pieces, current_turn);
			
			
			if (cur_side_capture != nullptr){
				uint64_t black_pieces_copy = black_pieces;
				uint64_t white_pieces_copy = white_pieces;

				apply_basic_capture(cur_side_capture->from, cur_side_capture->to, white_pieces_copy, black_pieces_copy, current_turn);
				CaptureInfo* opp_side_capture = find_last_viable_capture(opp_captures, white_pieces_copy, black_pieces_copy, !current_turn);
				
				if (opp_side_capture != nullptr){
					if (opp_side_capture->value_gained > cur_side_capture->value_gained){
						//std::cout << "CCCFrom: " << (int)opp_side_capture->from << " to " << int(opp_side_capture->to) << " value: " << opp_side_capture->value_gained << std::endl;
						if (can_evade(opp_side_capture->to, current_turn)){				
							evading = true;
							find_and_pop_last_viable_capture(opp_captures, white_pieces_copy, black_pieces_copy,
						                                 Config::ENABLE_CAPG_EVADE_POLARITY_FIX ? !current_turn : current_turn);										
						}
					}
				}
				
			} else {
				CaptureInfo* opp_side_capture = find_last_viable_capture(opp_captures, white_pieces, black_pieces, !current_turn);
				if (opp_side_capture != nullptr && can_evade(opp_side_capture->to, current_turn)){
					evading = true;
					// ⚠️ The polarity here looks wrong and ISN'T SAFE TO "FIX". opp_captures belongs to
					// the other side, and find_last_viable_capture above tests it with !current_turn, so
					// this reads as a bug -- with current_turn the side masks are swapped, isValid fails
					// for every entry, and since this helper pops unconditionally it DRAINS the whole
					// opponent stack rather than removing one capture. Changing it to !current_turn was
					// tried and MEASURED: colour asymmetry got worse (capture_gains 43 positions/583mp
					// -> 50/688, total 82,264 -> 92,450). Something downstream depends on the draining
					// behaviour. Leave it; if it is ever revisited, re-measure with _eval_symmetry.py.
					// ↩️ RE-MEASURED 2026-08-08 and that warning is RETIRED. Under
					// ENABLE_CAPG_EVADE_POLARITY_FIX the polarity change is asymmetry-NEUTRAL: it moves
					// the eval on 58/1500 positions (max 5768 mp, so the knob is provably live) yet
					// leaves the colour-symmetry statistics IDENTICAL to the digit -- 102 violations,
					// 6475 mass, every term unchanged. The old "made asymmetry worse" reading was
					// almost certainly picking up the unstable-sort tie-break defect in this same
					// function (see ENABLE_CAPG_INVARIANT_ORDER), which has since been fixed.
					// ⇒ Whether this polarity is right is a CAPTURE-SIMULATION question, not a colour
					// one, and needs its own bench/games justification. It is NOT a symmetry fix.
					find_and_pop_last_viable_capture(opp_captures, white_pieces, black_pieces,
					                                 Config::ENABLE_CAPG_EVADE_POLARITY_FIX ? !current_turn : current_turn);
				}
			}
		}

		// Step 2: Perform a capture if not evading
		if (!evading) {
			std::optional<CaptureInfo> cur_side_capture = find_and_pop_last_viable_capture(own_captures, white_pieces, black_pieces, current_turn);
			if (cur_side_capture) {
				apply_basic_capture(cur_side_capture->from, cur_side_capture->to, white_pieces, black_pieces, current_turn);
				if (current_turn){
					white_gains += cur_side_capture->value_gained;
					blackPieceVal -= cur_side_capture->value_gained;
				} else {
					black_gains += cur_side_capture->value_gained;
					whitePieceVal -= cur_side_capture->value_gained;
				}
			}
		}

		// Flip the turn
		current_turn = !current_turn;
	}
    return black_gains - white_gains;
}

inline int approximate_capture_gains(uint64_t bb, bool turn, const BoardState& state, const std::array<int, 64>& pawn_rank_bonuses) {
    int black_gains = 0;
    int white_gains = 0;

	CaptureStack white_captures;
	CaptureStack black_captures;

	// Absolute-pin awareness (gated): a piece that is the sole blocker between an enemy slider and its own
	// king may only capture ALONG the pin ray. slider_blockers gives that per-side pinned mask (loops over
	// snipers only), so the gather below can drop an illegal off-ray pinned capture SEE would count.
	// Computed LAZILY on first use: the masks are consumed only by the pin guard inside the
	// `static_exchange_eval >= 0` branch, and roughly half of corpus positions never reach it -- 10% have
	// no attacked piece at all, and more have attacked squares that all fail SEE. Computing both masks up
	// front paid for work that was then discarded. Same values, same order, just deferred.
	uint64_t blockers_white = 0, blockers_black = 0;
	uint8_t white_king = 0, black_king = 0;
	bool pin_masks_ready = false;
	if (Config::ENABLE_CAPG_PIN && !Config::ENABLE_CAPG_LAZY_PIN) {
		white_king = __builtin_ctzll(kings & occupied_white);
		black_king = __builtin_ctzll(kings & occupied_black);
		blockers_white = slider_blockers(white_king, queens | rooks, queens | bishops, occupied_black, occupied_white, occupied);
		blockers_black = slider_blockers(black_king, queens | rooks, queens | bishops, occupied_white, occupied_black, occupied);
		pin_masks_ready = true;
	}

    while (bb) {
        uint8_t r = __builtin_ctzll(bb);
        bb &= bb - 1;

        bool current_colour = (occupied_white & (BB_SQUARES[r])) != 0;

        // Enemy attackers of square r. Cached here because the see() call below is opaque to the
        // optimizer (it could alias the global attack_bitmasks), which would otherwise force this
        // mask to be recomputed for the get_least_valuable_attacker call.
        uint64_t attacker_mask = attack_bitmasks[r] & state.occupied_colour[!current_colour];
        int attackers = __builtin_popcountll(attacker_mask);


        if (attackers == 0)
            continue;
		//std::cout << std::endl;
		//std::cout <<(int)r << std::endl;
		int static_exchange_eval;
		{
			PROF_BLOCK(PROF_SEE);
			static_exchange_eval = see (r, !current_colour, state);
		}
		//std::cout << static_exchange_eval << std::endl;
		if (static_exchange_eval >= 0) {

			// 🐛 COLOUR ASYMMETRY: get_least_valuable_attacker ranks by square_values[] -- the EVAL
			// MAGNITUDE on that square, not the piece's material value. Eval magnitudes are per-square
			// contributions, so "least valuable" resolves DIFFERENTLY in mirrored positions: on
			// 3q1rk1/8/5n1b/2n5/2b5/3P4/8/2R3K1 w the target is attacked by a rook AND a pawn in both
			// orientations, and the gather picked the ROOK in base but the PAWN in the mirror. That
			// cascades -- base's rook capture vacates c1 and kills the opponent's larger threat so it
			// does not evade, while the mirror's pawn capture leaves its rook en prise so it evades and
			// plays nothing (capture_gains -2175 vs 0).
			// _static ranks by true piece TYPE, which is colour-blind and mirror-symmetric. This is the
			// same correction ENABLE_SEE_FIX already made inside see() -- see the note there about
			// "the stale eval-magnitude square_values[]"; the capture-gains GATHER was never updated.
			uint8_t from = Config::ENABLE_CAPG_LVA_STATIC ? get_least_valuable_attacker_static(attacker_mask, state)
			                                              : get_least_valuable_attacker(attacker_mask, state);

			bool attacker_white = !current_colour;                 // attacker is the opposite colour to r

			// Drop the capture when its attacker is absolutely pinned and the target is off the pin ray:
			// SEE would count this illegal move (e.g. a pinned bishop "winning" the enemy queen).
			if (Config::ENABLE_CAPG_PIN) {
				if (!pin_masks_ready) {
					white_king = __builtin_ctzll(kings & occupied_white);
					black_king = __builtin_ctzll(kings & occupied_black);
					blockers_white = slider_blockers(white_king, queens | rooks, queens | bishops, occupied_black, occupied_white, occupied);
					blockers_black = slider_blockers(black_king, queens | rooks, queens | bishops, occupied_white, occupied_black, occupied);
					pin_masks_ready = true;
				}
				uint64_t bl = attacker_white ? blockers_white : blockers_black;
				if ((bl >> from) & 1ULL) {
					uint8_t k = attacker_white ? white_king : black_king;
					if (!(BB_RAYS[k][from] & BB_SQUARES[r]))
						continue;
				}
			}

			int capture_gain = static_exchange_eval;

			// PROMOTION CREDIT (gated). A pawn capturing onto the last rank promotes, but the simulation
			// carries NO piece-type overlay -- apply_basic_capture updates occupancy only -- so a
			// recapture on that square is still priced as if a PAWN stood there. Crediting the promotion
			// unconditionally would book queen-minus-pawn with no way to charge the recapture that pays
			// for it: on `promo_gxR` the credit is +9000 while the reply would be valued at 1000.
			// So credit ONLY when the promotion square has no defender left -- then the new queen lives,
			// there is no recapture, and the full value is real. Defended squares keep today's behaviour,
			// which implicitly prices the promoted piece as a pawn; that is roughly right for the forced
			// recapture line, where the pawn effectively buys the recapturing piece.
			// ⚠️ Approximate by design: ignores x-rays revealed when the capturing pawn vacates its square.
			if (Config::ENABLE_CAPG_PROMO_CREDIT && pieceTypeLookUp[from] == PAWN) {
				const bool promotes = current_colour ? (r < 8) : (r >= 56);
				if (promotes && (attack_bitmasks[r] & state.occupied_colour[current_colour]) == 0)
					capture_gain += values[QUEEN] - values[PAWN];
			}

			CaptureInfo newCapture(from, r, capture_gain);

			if (current_colour)
				black_captures.push_back(newCapture);
			else
				white_captures.push_back(newCapture);
		}			
    }

	// 🐛 COLOUR ASYMMETRY: sorting on value_gained ALONE is invariant, but std::sort is NOT STABLE and
	// there is no tie-break, so equal-valued captures keep their insertion order -- which is `ctz`
	// ascending, i.e. SQUARE order, which reverses under a mirror. The consumer takes back(), so the two
	// orientations pick DIFFERENT captures whenever the top entries tie.
	//   base   white {13 P->20 val=1000, 41 R->42 val=1000}  back = 41, the ROOK capture
	//   mirror black {17 R->18 val=1000, 53 P->44 val=1000}  back = 53, the PAWN capture
	// Mirroring maps 41->17 and 13->53, so the tied pair reverses. Only a non-pawn capturing a pawn
	// enters the pawn-rank-bonus branch, so the mirror silently loses it -- base tracked
	// CAPG_PAWN_RANK_CLAMP exactly while the mirror sat at the bare pawn value at EVERY clamp setting.
	// Fix: break ties on (a) least valuable attacker -- MVV-LVA, colour-blind and chess-sensible -- then
	// (b) OWN-PERSPECTIVE square (sq for white, sq^56 for black) so no tie can ever fall back on raw
	// square order again. back() is the chosen capture, so "better" must sort LAST.
	// The own-perspective square tie-break below is invariant under the COLOUR mirror it was built for
	// (a rank flip), but not under a FILE mirror, which leaves ranks alone and reverses file order --
	// so two equal-valued captures on the same rank fall straight back to file order and the flipped
	// position picks the other one. Repro `5k2/8/8/p3Rp2/8/8/6P1/7K w`: Re5 takes two undefended pawns
	// worth exactly 1000 each, base chooses f5 and the flip chooses h5 where mirror(f5) is c5.
	// Attacker-to-target distance is preserved by BOTH mirrors, so ranking on it first removes the
	// file dependence; the square order stays underneath purely as a determinism backstop.
	auto capg_less = [](const CaptureInfo& a, const CaptureInfo& b, bool white_side) {
		// Net gain outranks raw gain when ENABLE_CAPG_NET_SELECT is on; net_gain defaults to
		// value_gained, so this line is inert whenever the net pass did not run.
		if (Config::ENABLE_CAPG_NET_SELECT && a.net_gain != b.net_gain) return a.net_gain < b.net_gain;
		if (a.value_gained != b.value_gained) return a.value_gained < b.value_gained;
		if (!Config::ENABLE_CAPG_INVARIANT_ORDER) return false;   // legacy: no tie-break at all
		const int av = values[pieceTypeLookUp[a.from]], bv = values[pieceTypeLookUp[b.from]];
		if (av != bv) return av > bv;                              // cheaper attacker sorts LATER -> chosen
		if (Config::ENABLE_CAPG_FILE_INVARIANT_TIEBREAK) {
			const int ad = capture_span(a.from, a.to), bd = capture_span(b.from, b.to);
			if (ad != bd) return ad > bd;                          // nearer capture sorts LATER -> chosen
		}
		const int af = white_side ? a.from : (a.from ^ 56), bf = white_side ? b.from : (b.from ^ 56);
		if (af != bf) return af > bf;
		const int at = white_side ? a.to : (a.to ^ 56), bt = white_side ? b.to : (b.to ^ 56);
		return at > bt;
	};

	// Skipped when net selection is on: net_gain is not populated yet, so this pass would order by
	// value_gained and then be immediately superseded by the sort inside the net block below. Sorting
	// twice cost ~5% peak NPS in the first prototype for no behavioural difference.
	if (!Config::ENABLE_CAPG_NET_SELECT) {
		std::sort(black_captures.begin(), black_captures.end(), [&](const CaptureInfo& a, const CaptureInfo& b) {
			return capg_less(a, b, false);
		});

		std::sort(white_captures.begin(), white_captures.end(), [&](const CaptureInfo& a, const CaptureInfo& b) {
			return capg_less(a, b, true);
		});
	}

	// Tactical tension = count of viable (SEE>=0) captures now pending for BOTH sides (captured before the
	// exchange sequence below consumes the stacks). Read at the capg apply sites for conditioning.
	// NET SELECTION (gated, computed AFTER the gather and BEFORE the sorts consume net_gain).
	// Ranking purely by value_gained is a greedy choice over items whose values INTERACT: taking capture
	// c can delete an opponent capture outright, because c may capture the very piece that was going to
	// make it. Greedy never looks at that, so it can prefer a capture that leaves an enemy counter-capture
	// standing over one that removes it.
	//   Repro `2R3r1/8/8/k7/8/8/6p1/3K3R b`: Black's g2xh1 and Rg8xc8 are both worth 5000. The LVA
	//   tie-break picks the PAWN capture, leaving White's c8 rook alive to "capture back", and the two net
	//   to zero -- so hanging a rook reads as free (our eval +6.77 vs SF18 d10 -9.62). Taking Rxc8 instead
	//   deletes White's reply entirely.
	// Rank instead by gain NET of the opponent's best reply that SURVIVES this capture. A reply dies iff
	// its attacker is the piece we just took, i.e. `reply.from == c.to` -- one integer compare.
	// ⚠️ Computed ONCE against the initial stacks, so this is a 1-ply netting; deeper chains stay
	// approximate on purpose, which is qsearch's job and keeps this cheap.
	if (Config::ENABLE_CAPG_NET_SELECT) {
		auto best_surviving = [](CaptureStack& opp, uint8_t captured_square) {
			int best = 0;
			for (int i = 0; i < opp.size(); i++) {
				if (opp[i].from == captured_square) continue;      // its attacker was just taken
				if (opp[i].value_gained > best) best = opp[i].value_gained;
			}
			return best;
		};
		for (int i = 0; i < white_captures.size(); i++) {
			CaptureInfo& c = white_captures[i];
			c.net_gain = c.value_gained - best_surviving(black_captures, c.to);
		}
		for (int i = 0; i < black_captures.size(); i++) {
			CaptureInfo& c = black_captures[i];
			c.net_gain = c.value_gained - best_surviving(white_captures, c.to);
		}
		// Re-sort now that net_gain is populated. The sorts above ran while net_gain still equalled
		// value_gained, so they produced exactly the legacy order and this is the only ordering that
		// reaches the consumer. Kept here rather than moved so the gate owns every behavioural change.
		std::sort(black_captures.begin(), black_captures.end(), [&](const CaptureInfo& a, const CaptureInfo& b) {
			return capg_less(a, b, false);
		});
		std::sort(white_captures.begin(), white_captures.end(), [&](const CaptureInfo& a, const CaptureInfo& b) {
			return capg_less(a, b, true);
		});
	}

	g_capg_tension = (int)(white_captures.size() + black_captures.size());

	// Diagnostic-only capture-sequence dump (default-off; only under the breakdown flag + CAPG_DEBUG_DUMP env).
	// Byte-identical for production: the guard is false in the search path, so this never runs in a real game.
	// Prints every PENDING SEE>=0 capture each side gathered (independent per square) so we can see the
	// multi-square over-resolution the exchange loop below sums into one score.
	if (g_capture_eval_breakdown && std::getenv("CAPG_DEBUG_DUMP")) {
		for (const CaptureInfo& c : white_captures)
			std::fprintf(stderr, "CAPG W from=%d(%d) to=%d(%d) val=%d\n",
			             (int)c.from, (int)pieceTypeLookUp[c.from], (int)c.to, (int)pieceTypeLookUp[c.to], c.value_gained);
		for (const CaptureInfo& c : black_captures)
			std::fprintf(stderr, "CAPG B from=%d(%d) to=%d(%d) val=%d\n",
			             (int)c.from, (int)pieceTypeLookUp[c.from], (int)c.to, (int)pieceTypeLookUp[c.to], c.value_gained);
	}

	bool current_turn = turn;
	//std::cout << current_turn << std::endl;
	uint64_t black_pieces = occupied_black;
	uint64_t white_pieces = occupied_white;

	while (!white_captures.empty() || !black_captures.empty()) {
		bool evading = false;

		CaptureStack& own_captures = current_turn ? white_captures : black_captures;
		CaptureStack& opp_captures = current_turn ? black_captures : white_captures;

		// Step 1: Evaluate evasion option
		if (!opp_captures.empty()) {
			CaptureInfo* cur_side_capture = find_last_viable_capture(own_captures, white_pieces, black_pieces, current_turn);
			
			
			if (cur_side_capture != nullptr){

				uint64_t black_pieces_copy = black_pieces;
				uint64_t white_pieces_copy = white_pieces;

				apply_basic_capture(cur_side_capture->from, cur_side_capture->to, white_pieces_copy, black_pieces_copy, current_turn);
				CaptureInfo* opp_side_capture = find_last_viable_capture(opp_captures, white_pieces_copy, black_pieces_copy, !current_turn);
				
				if (opp_side_capture != nullptr && opp_side_capture->value_gained > cur_side_capture->value_gained && can_evade(opp_side_capture->to, current_turn)){
					evading = true;
					// ⚠️ Same apparent polarity inversion as the sibling branch below, and likewise NOT
					// safe to "fix" -- switching both to !current_turn was measured and made colour
					// asymmetry worse, not better. See the note there.
					find_and_pop_last_viable_capture(opp_captures, white_pieces_copy, black_pieces_copy, current_turn);
					// The evasion spends this side's tempo (it moves the threatened piece instead of capturing),
					// so it does NOT also get to complete its own pending capture "for free" -- the opponent gets
					// the reply to defend that target. Forfeit the pending capture too. Gated => byte-identical off.
					if (Config::ENABLE_CAPG_TEMPO)
						find_and_pop_last_viable_capture(own_captures, white_pieces, black_pieces, current_turn);
				}
				
			} else {
				CaptureInfo* opp_side_capture = find_last_viable_capture(opp_captures, white_pieces, black_pieces, !current_turn);
				if (opp_side_capture != nullptr && can_evade(opp_side_capture->to, current_turn)){
					evading = true;
					// ⚠️ The polarity here looks wrong and ISN'T SAFE TO "FIX". opp_captures belongs to
					// the other side, and find_last_viable_capture above tests it with !current_turn, so
					// this reads as a bug -- with current_turn the side masks are swapped, isValid fails
					// for every entry, and since this helper pops unconditionally it DRAINS the whole
					// opponent stack rather than removing one capture. Changing it to !current_turn was
					// tried and MEASURED: colour asymmetry got worse (capture_gains 43 positions/583mp
					// -> 50/688, total 82,264 -> 92,450). Something downstream depends on the draining
					// behaviour. Leave it; if it is ever revisited, re-measure with _eval_symmetry.py.
					// ↩️ RE-MEASURED 2026-08-08 and that warning is RETIRED. Under
					// ENABLE_CAPG_EVADE_POLARITY_FIX the polarity change is asymmetry-NEUTRAL: it moves
					// the eval on 58/1500 positions (max 5768 mp, so the knob is provably live) yet
					// leaves the colour-symmetry statistics IDENTICAL to the digit -- 102 violations,
					// 6475 mass, every term unchanged. The old "made asymmetry worse" reading was
					// almost certainly picking up the unstable-sort tie-break defect in this same
					// function (see ENABLE_CAPG_INVARIANT_ORDER), which has since been fixed.
					// ⇒ Whether this polarity is right is a CAPTURE-SIMULATION question, not a colour
					// one, and needs its own bench/games justification. It is NOT a symmetry fix.
					find_and_pop_last_viable_capture(opp_captures, white_pieces, black_pieces,
					                                 Config::ENABLE_CAPG_EVADE_POLARITY_FIX ? !current_turn : current_turn);
				}
			}
		}

		// Step 2: Perform a capture if not evading
		if (!evading) {
			std::optional<CaptureInfo> cur_side_capture = find_and_pop_last_viable_capture(own_captures, white_pieces, black_pieces, current_turn);
			if (cur_side_capture) {
				//std::cout << (int)cur_side_capture->from << " | " << (int)cur_side_capture->to << " | " << (int)cur_side_capture->value_gained << std::endl;
				apply_basic_capture(cur_side_capture->from, cur_side_capture->to, white_pieces, black_pieces, current_turn);
				if (current_turn){
					int value_gained = cur_side_capture->value_gained;
					int prb = 0; bool fired = false;
					if(pieceTypeLookUp[cur_side_capture->to] == PAWN && pieceTypeLookUp[cur_side_capture->from] != PAWN){
						prb = pawn_rank_bonuses[cur_side_capture->to];
						if (Config::ENABLE_PASSER_V2 || Config::ENABLE_PASSER_V3) prb = std::clamp(prb, -Config::CAPG_PAWN_RANK_CLAMP, Config::CAPG_PAWN_RANK_CLAMP);
						// A CONTESTED SF candidate passer (ENABLE_PASSER_DETECT_SF) is still stopper-bound, so its
						// speculative passer rank bonus must not price this capture: fed through the turn-order-
						// dependent capture simulation it breaks colour symmetry. Bare pawn value only.
						if (candidate_passed_pawns & BB_SQUARES[cur_side_capture->to]) prb = 0;
						value_gained += prb;
						fired = true;
					}
					// Per-capture trace. The rank bonus measures as applied in ONE mirror orientation and
					// contributing exactly nothing in the other (base capture_gains tracks
					// CAPG_PAWN_RANK_CLAMP exactly while the mirror sits at the bare pawn value), and three
					// rounds of reading this code produced three wrong stories. Print the inputs instead.
					// ⚠️ The g_capture_eval_breakdown guard is LOAD-BEARING, not decoration: it is false in
					// the search path, so the getenv (a linear scan of environ) is short-circuited away.
					// Without it this ran per applied capture per eval in the hot loop.
					if (g_capture_eval_breakdown && std::getenv("CAPG_TRACE"))
						std::fprintf(stderr, "CAPG w from=%d to=%d ptTo=%d ptFrom=%d fired=%d prb=%d vg=%d\n",
						             (int)cur_side_capture->from, (int)cur_side_capture->to,
						             (int)pieceTypeLookUp[cur_side_capture->to],
						             (int)pieceTypeLookUp[cur_side_capture->from], (int)fired, prb, value_gained);
					white_gains += value_gained;
					blackPieceVal -= value_gained;


				} else {
					int value_gained = cur_side_capture->value_gained;
					int prb = 0; bool fired = false;
					if(pieceTypeLookUp[cur_side_capture->to] == PAWN && pieceTypeLookUp[cur_side_capture->from] != PAWN){
						prb = pawn_rank_bonuses[cur_side_capture->to];
						if (Config::ENABLE_PASSER_V2 || Config::ENABLE_PASSER_V3) prb = std::clamp(prb, -Config::CAPG_PAWN_RANK_CLAMP, Config::CAPG_PAWN_RANK_CLAMP);
						// A CONTESTED SF candidate passer (ENABLE_PASSER_DETECT_SF) is still stopper-bound, so its
						// speculative passer rank bonus must not price this capture: fed through the turn-order-
						// dependent capture simulation it breaks colour symmetry. Bare pawn value only.
						if (candidate_passed_pawns & BB_SQUARES[cur_side_capture->to]) prb = 0;
						value_gained += (Config::ENABLE_CAPGAIN_PAWN_FIX ? -prb : prb);
						fired = true;
					}
					// ⚠️ The g_capture_eval_breakdown guard is LOAD-BEARING, not decoration: it is false in
					// the search path, so the getenv (a linear scan of environ) is short-circuited away.
					// Without it this ran per applied capture per eval in the hot loop.
					if (g_capture_eval_breakdown && std::getenv("CAPG_TRACE"))
						std::fprintf(stderr, "CAPG b from=%d to=%d ptTo=%d ptFrom=%d fired=%d prb=%d vg=%d\n",
						             (int)cur_side_capture->from, (int)cur_side_capture->to,
						             (int)pieceTypeLookUp[cur_side_capture->to],
						             (int)pieceTypeLookUp[cur_side_capture->from], (int)fired, prb, value_gained);
					black_gains += value_gained;
					whitePieceVal -= value_gained;
				}
			}
		}

		// Flip the turn
		current_turn = !current_turn;
	}
	if (g_capture_eval_breakdown && std::getenv("CAPG_DEBUG_DUMP"))
		std::fprintf(stderr, "CAPG TOTALS black_gains=%d white_gains=%d net(B-W)=%d\n",
		             black_gains, white_gains, black_gains - white_gains);
    return black_gains - white_gains;
}

inline void initializePieceValues(uint64_t bb){
	
	/*
		Function to set piece types in a global array
		
		Parameters:
		- bb: The occupied piece mask		
	*/
	
	// Reset the global array as empty
	pieceTypeLookUp = {};

	// Scatter each piece bitboard into the mailbox directly, avoiding the per-square six-way
	// piece_type_at branch chain. Intersect with the occupied mask so only occupied squares are
	// written -- identical to the old occupied-loop + piece_type_at (each occupied square holds
	// exactly one piece type, so it is written once with the same value).
	uint64_t b;
	b = pawns   & bb; while (b) { pieceTypeLookUp[__builtin_ctzll(b)] = 1; b &= b - 1; }
	b = knights & bb; while (b) { pieceTypeLookUp[__builtin_ctzll(b)] = 2; b &= b - 1; }
	b = bishops & bb; while (b) { pieceTypeLookUp[__builtin_ctzll(b)] = 3; b &= b - 1; }
	b = rooks   & bb; while (b) { pieceTypeLookUp[__builtin_ctzll(b)] = 4; b &= b - 1; }
	b = queens  & bb; while (b) { pieceTypeLookUp[__builtin_ctzll(b)] = 5; b &= b - 1; }
	b = kings   & bb; while (b) { pieceTypeLookUp[__builtin_ctzll(b)] = 6; b &= b - 1; }
}



// One-entry endgame cache for setAttackingLayer (see ENABLE_ATTACK_LAYER_CACHE). In the endgame the
// per-square open/pawn-shield branches are skipped, so the layer is a pure function of the two king
// squares; a (wk,bk)-keyed single entry is therefore always correct and can never go stale.
static struct {
	bool valid = false;
	uint8_t wk = 0, bk = 0;
	std::array<std::array<std::array<int, 8>, 8>, 2> table;
} g_attack_layer_eg_cache;

// Split midgame half-caches (see ENABLE_ATTACK_LAYER_CACHE_MIDGAME). The white king-loop writes only
// attackingLayer[1] from (white king sq + white pieces/pawns in its 2-ring); the black loop only [0].
// Caching the two halves independently lets each survive moves the other side makes away from its king.
static struct {
	bool valid = false;
	uint8_t k = 0;
	uint64_t occ = 0, pawns = 0;
	std::array<std::array<int, 8>, 8> layer;
} g_al_mg_white, g_al_mg_black;

// Scale both king-zone attack maps by SCALE_ATTACK_LAYER (percent). Called at each setAttackingLayer
// finalization point (after the raw layer is assembled or copied from cache, before the eval reads it) so
// the ~96 attackingLayer read sites and the raw cache contents stay untouched and no per-read division is
// added. Default 100 -> early-out (byte-identical). Both layers share the one scale to preserve eval colour
// symmetry (the two maps swap under a colour mirror, so they must scale together).
inline void scale_attacking_layer(){
	if (Config::SCALE_ATTACK_LAYER == 100) return;
	for (int i = 0; i < 2; ++i)
		for (int x = 0; x < 8; ++x)
			for (int y = 0; y < 8; ++y)
				attackingLayer[i][x][y] = attackingLayer[i][x][y] * Config::SCALE_ATTACK_LAYER / 100;
}

inline void setAttackingLayer(int increment, bool isEndGame){

	/*
		Function to update the attacking layer relative to the king's positions
		
		Parameters:
		- square: The increment to be used to boost the required squares
		
		Returns:
		A unsigned char representing the piece type
	*/
	
	// Endgame layer depends only on the two king squares; reuse the cached one on a match (lossless)
	bool use_al_cache = Config::ENABLE_ATTACK_LAYER_CACHE && isEndGame;
	uint8_t al_wk = 0, al_bk = 0;
	if (use_al_cache){
		al_wk = 63 - __builtin_clzll(occupied_white & kings);
		al_bk = 63 - __builtin_clzll(occupied_black & kings);
		if (g_attack_layer_eg_cache.valid && g_attack_layer_eg_cache.wk == al_wk && g_attack_layer_eg_cache.bk == al_bk){
			attackingLayer = g_attack_layer_eg_cache.table;
			scale_attacking_layer();
			return;
		}
	}

	// Midgame layer also depends on own pieces/pawns in each king's 2-ring; cache the two halves independently
	bool use_mg_cache = Config::ENABLE_ATTACK_LAYER_CACHE_MIDGAME && !isEndGame;

	// Set the default attacking layer

	if (isEndGame){
		attackingLayer = {{
			{{
				{{0,3,3,3,3,3,3,10}},
				{{0,0,5,5,5,7,10,15}},
				{{0,0,5,15,20,30,10,15}},
				{{0,0,5,30,35,35,10,15}},
				{{0,0,5,30,35,35,10,15}},
				{{0,0,5,15,20,30,10,15}},
				{{0,0,5,5,5,7,10,15}},
				{{0,3,3,3,3,3,3,10}}
			}},
			{{
				{{10,3,3,3,3,3,3,0}},
				{{15,10,7,5,5,5,0,0}},
				{{15,10,30,20,15,5,0,0}},
				{{15,10,35,35,30,5,0,0}},
				{{15,10,35,35,30,5,0,0}},
				{{15,10,30,20,15,5,0,0}},
				{{15,10,7,5,5,5,0,0}},
				{{10,3,3,3,3,3,3,0}}
			}}
		}};
	} else {
		attackingLayer = {{
			{{
				{{0,3,3,3,5,7,10,10}},
				{{0,0,5,5,15,20,25,15}},
				{{0,0,5,30,45,40,25,15}},
				{{0,0,5,50,65,45,25,15}},
				{{0,0,5,50,65,45,25,15}},
				{{0,0,5,30,45,40,25,15}},
				{{0,0,5,5,15,20,25,15}},
				{{0,3,3,3,5,7,10,10}}
			}},
			{{
				{{10,10,7,5,3,3,3,0}},
				{{15,25,20,15,5,5,0,0}},
				{{15,25,40,45,30,5,0,0}},
				{{15,25,45,65,50,5,0,0}},
				{{15,25,45,65,50,5,0,0}},
				{{15,25,40,45,30,5,0,0}},
				{{15,25,20,15,5,5,0,0}},
				{{10,10,7,5,3,3,3,0}}
			}}
		}};
	}
	/* 
	
	// Acquire the number of pieces on the board excluding the kings
	int pieceNum = scan_reversed_size(occupied) - 2;
	
	// Determine if the position is in endgame based on the number 
	bool isEndGame = pieceNum < 16;
	if (queens == 0){
		isEndGame = pieceNum < 18;
	} */
	
	// Set variable for squares being open near the king
	bool squareOpen = true;

	bool pawnShield = false;
	
	// Set the multiplier for open square boosts
	int multiplier = Config::ATTACK_OPEN_MULT;

	// Scale the KING-DIRECTED boost (the king-ring/open-hole credit added below) independently of the base
	// central heatmap: now that the dedicated KS term owns the oncoming-storm king attack, this king-zone slice
	// of the attack layer double-counts (it also feeds OvD via the offensive/defensive scores). 100 = identity
	// (byte-id); lower reduces the king-zone stacking; 0 = de-king (attack layer = pure central/placement).
	int kinc = (increment * Config::KS_ZONE_ATTACK_PCT) / 100;
	
	// Define the x and y coordinates for each square
	uint8_t x,y;
	
	// White king half-layer: reuse attackingLayer[1] if its key (king sq + white pieces/pawns in the 2-ring) matches
	bool mg_white_hit = false;
	uint8_t mg_wk = 0; uint64_t mg_w_occ = 0, mg_w_pawns = 0;
	if (use_mg_cache){
		mg_wk = 63 - __builtin_clzll(occupied_white & kings);
		mg_w_occ = occupied_white & king_ring2[mg_wk];
		mg_w_pawns = (occupied_white & pawns) & king_ring2[mg_wk];
		if (g_al_mg_white.valid && g_al_mg_white.k == mg_wk && g_al_mg_white.occ == mg_w_occ && g_al_mg_white.pawns == mg_w_pawns){
			attackingLayer[1] = g_al_mg_white.layer;
			mg_white_hit = true;
		}
	}
	if (!mg_white_hit && Config::KS_ZONE_ATTACK_PCT > 0){   // fully de-kinged (PCT=0) -> skip the loop (speed)
	// Loop through the squares around the white king
	uint8_t r = 0;
	uint64_t bb = attacks_mask(true,0ULL,63 - __builtin_clzll(occupied_white&kings),6);
	while (bb) {
		
		// Get the position of the least significant set bit of the mask
		r = __builtin_ctzll(bb);								

		// Get the x and y coordinates for the given square
		y = r >> 3;
		x = r & 7;
		
		// Increment the area around the king
        attackingLayer[1][x][y] += kinc;
		
		// If the square is open around the king, boost the score further
        squareOpen = false;
		pawnShield = false;
		if (!isEndGame){
			if ((occupied_white & (BB_SQUARES[r])) == 0){
				attackingLayer[1][x][y] += kinc * multiplier;
				squareOpen = true;
			} else if ((occupied_white & pawns & (BB_SQUARES[r])) != 0){
				attackingLayer[1][x][y] -= kinc >> 1;
				pawnShield = true;
			}
		}
		
		// Loop through the squares around the current king move square
		uint8_t r_inner = 0;
		uint64_t bb_inner = attacks_mask(true,0ULL,r,6);
		while (bb_inner) {
			
			// Get the position of the least significant set bit of the mask			
			r_inner = __builtin_ctzll(bb_inner);
			
			// Get the x and y coordinates for the given square
			y = r_inner >> 3;
			x = r_inner & 7;
			
			// Increment the given square
			attackingLayer[1][x][y] += kinc;
			
			// If the square is open around the king, boost the score further
			if (!isEndGame){
				if (squareOpen && (occupied_white & (BB_SQUARES[r_inner])) == 0){					
					attackingLayer[1][x][y] += kinc * multiplier;					
				} else if (pawnShield){
					attackingLayer[1][x][y] -= kinc >> 1;
				}				
			}
			bb_inner &= bb_inner - 1;
		}
		
		bb &= bb - 1;
	}
		if (use_mg_cache){
			g_al_mg_white.valid = true; g_al_mg_white.k = mg_wk;
			g_al_mg_white.occ = mg_w_occ; g_al_mg_white.pawns = mg_w_pawns;
			g_al_mg_white.layer = attackingLayer[1];
		}
	}

	// Black king half-layer: reuse attackingLayer[0] if its key (king sq + black pieces/pawns in the 2-ring) matches
	bool mg_black_hit = false;
	uint8_t mg_bk = 0; uint64_t mg_b_occ = 0, mg_b_pawns = 0;
	if (use_mg_cache){
		mg_bk = 63 - __builtin_clzll(occupied_black & kings);
		mg_b_occ = occupied_black & king_ring2[mg_bk];
		mg_b_pawns = (occupied_black & pawns) & king_ring2[mg_bk];
		if (g_al_mg_black.valid && g_al_mg_black.k == mg_bk && g_al_mg_black.occ == mg_b_occ && g_al_mg_black.pawns == mg_b_pawns){
			attackingLayer[0] = g_al_mg_black.layer;
			mg_black_hit = true;
		}
	}
	if (!mg_black_hit && Config::KS_ZONE_ATTACK_PCT > 0){   // fully de-kinged (PCT=0) -> skip the loop (speed)
	// Loop through the squares around the black king
	uint8_t r = 0;
	uint64_t bb = attacks_mask(false,0ULL,63 - __builtin_clzll(occupied_black&kings),6);
	while (bb) {
		
		// Get the position of the least significant set bit of the mask
		r = __builtin_ctzll(bb);									

		// Get the x and y coordinates for the given square
		y = r >> 3;
		x = r & 7;
		
		// Increment the area around the king
        attackingLayer[0][x][y] += kinc;
		
		// If the square is open around the king, boost the score further
        squareOpen = false;
		pawnShield = false;
		if (!isEndGame){
			if ((occupied_black & (BB_SQUARES[r])) == 0){
				attackingLayer[0][x][y] += kinc * multiplier;
				squareOpen = true;
			} else if ((occupied_black & pawns & (BB_SQUARES[r])) != 0){
				attackingLayer[0][x][y] -= kinc >> 1;
				pawnShield = true;
			}
		}		
		// Loop through the squares around the current king move square
		uint8_t r_inner = 0;
		uint64_t bb_inner = attacks_mask(true,0ULL,r,6);
		while (bb_inner) {
			
			// Get the position of the least significant set bit of the mask
			r_inner = __builtin_ctzll(bb_inner);
			
			// Get the x and y coordinates for the given square
			y = r_inner >> 3;
			x = r_inner & 7;
			
			// Increment the given square
			attackingLayer[0][x][y] += kinc;
			
			// If the square is open around the king, boost the score further
						
			if (!isEndGame){
				if (squareOpen && (occupied_black & (BB_SQUARES[r_inner])) == 0){					
					attackingLayer[0][x][y] += kinc * multiplier;					
				} else if (pawnShield){
					attackingLayer[0][x][y] -= kinc >> 1;
				}				
			}			
			bb_inner &= bb_inner - 1;
		}		
		bb &= bb - 1;
	}
		if (use_mg_cache){
			g_al_mg_black.valid = true; g_al_mg_black.k = mg_bk;
			g_al_mg_black.occ = mg_b_occ; g_al_mg_black.pawns = mg_b_pawns;
			g_al_mg_black.layer = attackingLayer[0];
		}
	}

	// Store the freshly-computed endgame layer for the next (wk,bk)-matching call
	if (use_al_cache){
		g_attack_layer_eg_cache.valid = true;
		g_attack_layer_eg_cache.wk = al_wk;
		g_attack_layer_eg_cache.bk = al_bk;
		g_attack_layer_eg_cache.table = attackingLayer;
	}

	// Apply the uniform attack-layer magnitude scale last, so the caches above store the raw layer and the
	// working layer the eval reads is scaled exactly once (no double-scale on a later cache hit).
	scale_attacking_layer();
}

void printLayers(){
	
	/*
		Function to print the attacking layers for testing purposes		
	*/
	
	for (int i = 0; i < 2; i++){
		std::cout << "Layer " << i << ": " << std::endl;
		for (int j = 0; j < 8; j++){
			for (int k = 0; k < 8; k++){
				std::cout << attackingLayer[i][j][k] << " ";
			}
			std::cout << std::endl;
		}
		std::cout << std::endl;
	}
	
}

inline int getPPIncrement(bool colour, uint64_t opposingPawnMask, int ppIncrement, uint8_t x, uint8_t y, uint64_t opposingPieces, uint64_t curSidePieces, uint64_t& white_passed_pawns, uint64_t& black_passed_pawns, bool track_candidate) {
	
	/*
		Function to acquire the increment for a pawn being or having the potential to be a passed pawn
		
		Parameters:
		- colour: The colour of the current side
		- opposingPawnMask: The pawns of the opposing side
		- ppIncrement: The base increment to be adjusted
		- x: The starting x coordinate
		- y: The starting y coordinate
		- opposingPieces: The bit mask of the opposing side's pieces
		- curSidePieces: The bit mask of the current side's pieces		
		
		Returns:
		The final pawn increment
	*/
	
	// The file and rank if the given square
    uint8_t file = x;
    uint8_t rank = y;
		
	// Define a mask to hold the final mask to be analyzed
    uint64_t bitmask = 0;
	
	// Define a copy of the initial increment
	int incrementCopy = ppIncrement;
	
	// Define a mask that will represent the squares in the file directly in front of the pawn
	uint64_t infrontMask = 0;

	/*
		In this section, acquire all the squares in front of pawn including those on either side of it
	*/
	
	// The forward span (own file + both neighbours, ranks strictly ahead) is precomputed in
	// passed_span_white/black; the single-file forward mask is that span intersected with the pawn's
	// own file (the neighbouring-file bits drop out). Identical to the old three-file build for every
	// reachable pawn square (ranks 2-7), replacing the per-call file loop with two lookups.
	uint8_t span_sq = rank * 8 + file;
	bitmask = colour ? passed_span_white[span_sq] : passed_span_black[span_sq];
	infrontMask = bitmask & BB_FILES[file];

	// Of the squares in front of pawn, filter to only include opposing pawns. After this, `bitmask` is exactly
	// Stockfish's `stoppers` set: enemy pawns on the pawn's own or neighbouring files, strictly ahead of it.
    bitmask &= opposingPawnMask;

	// SF-style candidate-passer detection (gated). The stock rule below flags a pawn passed only when this
	// stopper set is EMPTY; Stockfish additionally accepts three contested cases -- (a) every stopper is a
	// pawn this pawn attacks, (b) every stopper is a pawn its pushed self would attack and the phalanx is at
	// least as large as those levers, (c) the only stopper is a same-file blocker this pawn out-supports from
	// the 5th rank up. Computed ONLY when the gate is on, so the default hot path is untouched.
	bool sf_passed = false;
	if (Config::ENABLE_PASSER_DETECT_SF) {
		constexpr int SF_PASSER_MIN_RANK = 5;   // SF grants the blocked-stopper case only from the 5th rank up
		uint64_t stoppers  = bitmask;
		uint64_t own_pawns = curSidePieces & pawns;
		uint64_t pawn_bb   = BB_SQUARES[rank * 8 + file];
		int rank_owner     = colour ? (rank + 1) : (8 - rank);

		// Same-rank neighbours (phalanx); colour-relative attack squares (lever), one-rank-back neighbours
		// (support), the square directly ahead (front), and the squares the pushed pawn would attack (leverPush)
		uint64_t phalanx = (((pawn_bb << 1) & ~BB_FILE_A) | ((pawn_bb >> 1) & ~BB_FILE_H)) & own_pawns;
		uint64_t lever, support, front, leverPush;
		if (colour) {
			lever     = (((pawn_bb << 7) & ~BB_FILE_H) | ((pawn_bb << 9) & ~BB_FILE_A)) & opposingPawnMask;
			support   = (((pawn_bb >> 9) & ~BB_FILE_H) | ((pawn_bb >> 7) & ~BB_FILE_A)) & own_pawns;
			front     = pawn_bb << 8;
			leverPush = (((front << 7) & ~BB_FILE_H) | ((front << 9) & ~BB_FILE_A)) & opposingPawnMask;
		} else {
			lever     = (((pawn_bb >> 9) & ~BB_FILE_H) | ((pawn_bb >> 7) & ~BB_FILE_A)) & opposingPawnMask;
			support   = (((pawn_bb << 7) & ~BB_FILE_H) | ((pawn_bb << 9) & ~BB_FILE_A)) & own_pawns;
			front     = pawn_bb >> 8;
			leverPush = (((front >> 9) & ~BB_FILE_H) | ((front >> 7) & ~BB_FILE_A)) & opposingPawnMask;
		}
		uint64_t blocked           = front & opposingPawnMask;
		uint64_t support_push_safe = (colour ? (support << 8) : (support >> 8)) & ~opposingPawnMask;

		bool case_lever     = ((stoppers ^ lever) == 0);
		bool case_leverpush = ((stoppers ^ leverPush) == 0)
		                      && (__builtin_popcountll(phalanx) >= __builtin_popcountll(leverPush));
		bool case_blocked   = (stoppers == blocked) && (stoppers != 0)
		                      && (rank_owner >= SF_PASSER_MIN_RANK) && (support_push_safe != 0);
		bool rear_doubled   = (infrontMask & pawns & (colour ? occupied_white : occupied_black)) != 0;
		sf_passed = (case_lever || case_leverpush || case_blocked) && !rear_doubled;
	}
	// A candidate passer must be flagged and scored even though the stock rule (below) would reject it for
	// having stoppers, so it bypasses the two early-return guards without disturbing the default path.
	bool sf_candidate = Config::ENABLE_PASSER_DETECT_SF && sf_passed;

	//std::cout << "PPMASK: " << bitmask << std::endl;
	// Loop through the bitmask
	uint8_t r = 0;
	uint64_t bb = bitmask;
	while (bb) {
		r = __builtin_ctzll(bb);

		// If there is a blocker directly in front of the pawn, then it has no potential to be a passed pawn.
		// A gated SF candidate keeps going and takes the contest docking instead of returning empty-handed.
		if ((r & 7) == x && !sf_candidate){
			return 0;
		}

		// Otherwise there is an opposing pawn defending the promotion path, thereby lowering the increment
		ppIncrement -= Config::PP_OPP_PAWN_PEN;
		bb &= bb - 1;
	}
	//if (y == 4 && x == 2){std::cout << bitmask  << " " << ppIncrement << " " << incrementCopy << std::endl;}
	// The minimum increment is 0 (a gated SF candidate is scored even when the contest docking drives it there)
	if (ppIncrement < 0 && !sf_candidate) {
		return 0;
	// Otherwise the increment survived un-docked (an un-contested passed pawn) or the pawn qualifies as a
	// contested SF candidate: either way, flag it passed and run the passed-pawn scoring block.
	} else if (ppIncrement == incrementCopy || sf_candidate){

		// A REAR doubled pawn (a friendly pawn stands ahead on its own file) can never promote, so it is not a
		// passer: skip the passed flag and route it to the default (non-passed) rank table. Gated; default off.
		if (Config::ENABLE_PASSER_V3 && (infrontMask & pawns & (colour ? occupied_white : occupied_black)))
			return 0;

		if (colour){
			white_passed_pawns |= BB_SQUARES[y * 8 + x];
		}else{
			black_passed_pawns |= BB_SQUARES[y * 8 + x];
		}

		// Flagged passed ONLY via the SF candidate path (a stopper pawn remains, i.e. `bitmask` non-empty):
		// mark it so evaluate_passers can dock its realizability for the un-won stopper. Only the main pawn
		// loop (track_candidate) sets this: the king-race helpers reuse getPPIncrement with throwaway masks
		// and must not write the shared global, or the write order (square-indexed) breaks colour symmetry.
		if (sf_candidate && bitmask && track_candidate){
			candidate_passed_pawns |= BB_SQUARES[y * 8 + x];
		}

		// Check if there exists a non-pawn blocker infront of the passed pawn
		if (Config::ENABLE_PASSER_BLOCKADE_QUALITY){
			// Blockade QUALITY: only a SECURE blockade (enemy minor on the STOP square -- hard to
			// dislodge) gets the full penalty. A rook/queen merely contesting the file ahead, or a
			// piece not on the stop square, is NOT a blockade -- the pawn still advances and the
			// contester is tied down -- so it gets only PASSER_CONTEST_PCT of the penalty. Fixes the
			// false-negative where any enemy piece on the file zeroed an advancing (e.g. rook-contested)
			// passer. Default gate off = the original branch below (byte-identical).
			int stop_sq = colour ? ((rank + 1) * 8 + file) : ((rank - 1) * 8 + file);
			uint64_t stopMask = BB_SQUARES[stop_sq];
			uint64_t opp_minors = (knights | bishops) & opposingPieces;
			if (stopMask & opposingPieces){
				if (stopMask & opp_minors)
					ppIncrement -= Config::PP_BLOCKADE_PEN;                                       // secure minor blockade
				else
					ppIncrement -= (Config::PP_BLOCKADE_PEN * Config::PASSER_CONTEST_PCT) / 100;   // major on stop sq = less secure
			} else if (infrontMask & opposingPieces){
				ppIncrement -= (Config::PP_BLOCKADE_PEN * Config::PASSER_CONTEST_PCT) / 100;       // file-contested ahead, not blockaded
			} else if (infrontMask & curSidePieces){
				// own piece in front, no enemy contest -> neither bonus nor penalty (matches original)
			} else {
				ppIncrement += Config::PP_UNBLOCKED;
			}
		} else if ((infrontMask & (opposingPieces | curSidePieces))){

			// If the piece is the that of the opponent, decrement the score as it is blockaded
			if ((infrontMask & opposingPieces)){
				ppIncrement -= Config::PP_BLOCKADE_PEN;
			}
		// Else no blocker exists, the passed pawn is un-impeded, earning a larger boost
		} else{
			ppIncrement += Config::PP_UNBLOCKED;
		}

		// Give more of a boost if the passed pawn has supporters on either side or is defended.
		uint8_t square = rank * 8 + file;
		uint64_t pawnBB = BB_SQUARES[square];

		uint64_t left = (pawnBB >> 1) & ~BB_FILE_H & pawns;
		uint64_t right = (pawnBB << 1) & ~BB_FILE_A & pawns;

		if (colour) {
			uint64_t sw = (pawnBB >> 9) & ~BB_FILE_H & pawns & occupied_white;
			uint64_t se = (pawnBB >> 7) & ~BB_FILE_A & pawns & occupied_white;
			//if (y == 4 && x == 2){std::cout << sw << " " << se <<  " " << left << " " << right << std::endl;}
			if (sw != 0){
				ppIncrement += Config::PP_DIAG_SUPPORT;
				if ((left & occupied_black) == 0){
					ppIncrement += Config::PP_FILE_CLEAR;
				}
			}

			if (se != 0){
				ppIncrement += Config::PP_DIAG_SUPPORT;
				if ((right & occupied_black) == 0){
					ppIncrement += Config::PP_FILE_CLEAR;
				}
			}

			if ((left & occupied_white) != 0){
					ppIncrement += Config::PP_HORIZ_SUPPORT;
			}

			if ((right & occupied_white) != 0){
					ppIncrement += Config::PP_HORIZ_SUPPORT;
			}				
		} else {
			uint64_t nw = (pawnBB << 7) & ~BB_FILE_H & pawns & occupied_black;
			uint64_t ne = (pawnBB << 9) & ~BB_FILE_A & pawns & occupied_black;
			
			if (nw != 0){
				ppIncrement += Config::PP_DIAG_SUPPORT;
				if ((left & occupied_white) == 0){
					ppIncrement += Config::PP_FILE_CLEAR;
				}
			}

			if (ne != 0){
				ppIncrement += Config::PP_DIAG_SUPPORT;
				if ((right & occupied_white) == 0){
					ppIncrement += Config::PP_FILE_CLEAR;
				}
			}

			if ((left & occupied_black) != 0){
					ppIncrement += Config::PP_HORIZ_SUPPORT;
			}

			if ((right & occupied_black) != 0){
					ppIncrement += Config::PP_HORIZ_SUPPORT;
			}	
		}
	}
	//std::cout << bitmask << " | " << ppIncrement << " | " << infrontMask << " | "<< incrementCopy << " x: " << (int)x << " y: " << (int)y << std::endl;
	return ppIncrement;
}

void update_bitmasks(uint64_t pawnsMask, uint64_t knightsMask, uint64_t bishopsMask, uint64_t rooksMask, uint64_t queensMask, uint64_t kingsMask, uint64_t occupied_whiteMask, uint64_t occupied_blackMask, uint64_t occupiedMask){
	pawns = pawnsMask;
	knights = knightsMask;
	bishops = bishopsMask;
	rooks = rooksMask;
	queens = queensMask;
	kings = kingsMask;
	occupied_white = occupied_whiteMask;
	occupied_black = occupied_blackMask;
	occupied = occupiedMask;
}

/*
	Compile-gated eval profiler implementation. The three entry points are defined
	unconditionally so the Cython bridge always links; their bodies are #ifdef-walled
	and become no-ops in a production build (no EVAL_PROFILE → byte-identical binary).
*/
#ifdef EVAL_PROFILE
uint64_t g_prof_cycles[NUM_PROF_TERMS];
uint64_t g_prof_calls[NUM_PROF_TERMS];

static const char* PROF_TERM_NAMES[NUM_PROF_TERMS] = {
	"PAWNS", "KNIGHTS", "BISHOPS", "ROOKS", "ROOK_ACTIVITY",
	"QUEENS", "KINGS", "ATTACK_LAYER", "CAPTURE_GAINS",
	"PASSED_SUPPORT", "LATENT_THREAT", "KING_SAFETY", "ADV_ENDGAME",
	"INIT_PIECE_VALUES",
	"SEE", "BISHOP_ACTIVITY", "BISHOP_COLOUR",
	"PAWN_PPINC", "PAWN_ATKLOOP",
	"MOVEGEN", "MAKEUNMAKE", "TT_PROBE",
	"MG_GEN", "MG_SCORE", "MG_SORT",
	"MG_PSEUDO", "MG_ISSAFE",
	"V2_EVAL", "V2_CONTEXT", "V2_ATTACK", "V2_KS", "V2_PAWNENTRY", "V2_PLACEMENT",
	"V2_RUNG0", "V2_KAUF", "V2_STRUCT", "V2_C3", "V2_PX", "V2_WIN",
	"MG_CACHE", "QGEN", "REPETITION",
	"SEARCH_ROOT"
};

// Terms PROF_PAWNS..PROF_ADV_ENDGAME are the top-level, mutually-exclusive call
// sites whose cycles sum to ~the instrumented eval; the remainder (SEE, the bishop
// helpers, and ROOK_ACTIVITY) are nested subsets and excluded from the %-share base.
static constexpr int PROF_NUM_EXCLUSIVE = PROF_INIT_PIECE_VALUES + 1;
#endif

void eval_profile_reset()
{
#ifdef EVAL_PROFILE
	for (int i = 0; i < NUM_PROF_TERMS; ++i) {
		g_prof_cycles[i] = 0;
		g_prof_calls[i] = 0;
	}
#endif
}

void eval_profile_dump(const char* label)
{
#ifdef EVAL_PROFILE
	uint64_t base = 0;
	for (int i = 0; i < PROF_NUM_EXCLUSIVE; ++i)
		base += g_prof_cycles[i];
	if (base == 0)
		base = 1; // avoid divide-by-zero on an empty run

	std::cerr << "[eval_profile] " << label << "\n";
	std::cerr << "  term             cycles            calls       cyc/call   %share\n";
	for (int i = 0; i < NUM_PROF_TERMS; ++i) {
		double share = 100.0 * (double)g_prof_cycles[i] / (double)base;
		double per_call = g_prof_calls[i] ? (double)g_prof_cycles[i] / (double)g_prof_calls[i] : 0.0;
		const char* tag = (i < PROF_NUM_EXCLUSIVE) ? "" : "  (nested)";
		std::cerr << "  " << PROF_TERM_NAMES[i];
		for (int p = (int)std::strlen(PROF_TERM_NAMES[i]); p < 16; ++p) std::cerr << ' ';
		std::cerr << g_prof_cycles[i] << "  " << g_prof_calls[i]
		          << "  " << (uint64_t)per_call << "  " << share << "%" << tag << "\n";
	}
	std::cerr << "  (base = sum of the " << PROF_NUM_EXCLUSIVE << " exclusive terms)\n";
#else
	(void)label;
#endif
}

void eval_profile_run(int moveNum, bool turn, uint64_t pawnsMask, uint64_t knightsMask, uint64_t bishopsMask, uint64_t rooksMask, uint64_t queensMask, uint64_t kingsMask, uint64_t occupied_whiteMask, uint64_t occupied_blackMask, uint64_t occupiedMask, uint64_t castlingRights, int reps)
{
#ifdef EVAL_PROFILE
	// The rep loop sits outside every ProfScope, so only the per-term work inside
	// placement_and_piece_eval is timed. A single volatile store after the loop
	// defeats dead-store elimination without timing the loop's own bookkeeping.
	int acc = 0;
	for (int i = 0; i < reps; ++i) {
		acc += placement_and_piece_eval(moveNum, turn, pawnsMask, knightsMask, bishopsMask, rooksMask,
		                                queensMask, kingsMask, occupied_whiteMask, occupied_blackMask, occupiedMask,
		                                castlingRights);
	}
	volatile int sink = acc;
	(void)sink;
#else
	(void)moveNum; (void)turn; (void)pawnsMask; (void)knightsMask; (void)bishopsMask; (void)rooksMask;
	(void)queensMask; (void)kingsMask; (void)occupied_whiteMask; (void)occupied_blackMask; (void)occupiedMask; (void)reps;
#endif
}

int eval_profile_num_terms()
{
#ifdef EVAL_PROFILE
	return NUM_PROF_TERMS;
#else
	return 0;
#endif
}

unsigned long long eval_profile_cycles(int term)
{
#ifdef EVAL_PROFILE
	if (term < 0 || term >= NUM_PROF_TERMS) return 0;
	return g_prof_cycles[term];
#else
	(void)term;
	return 0;
#endif
}

unsigned long long eval_profile_calls(int term)
{
#ifdef EVAL_PROFILE
	if (term < 0 || term >= NUM_PROF_TERMS) return 0;
	return g_prof_calls[term];
#else
	(void)term;
	return 0;
#endif
}

const char* eval_profile_name(int term)
{
#ifdef EVAL_PROFILE
	if (term < 0 || term >= NUM_PROF_TERMS) return "";
	return PROF_TERM_NAMES[term];
#else
	(void)term;
	return "";
#endif
}

int eval_profile_num_exclusive()
{
#ifdef EVAL_PROFILE
	return PROF_NUM_EXCLUSIVE;
#else
	return 0;
#endif
}



