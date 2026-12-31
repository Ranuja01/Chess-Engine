// uci_main.cpp — native UCI front end (2026-10-19; dev_notes/current/UCI-BINARY-DESIGN-2026-10-19.md). Built only by
// selfplay/build_uci.sh; the Cython module does not include it.
// M1: position / d / perft / divide.  M2: uci / isready / ucinewgame / setoption / go / stop / quit, info + bestmove.
// Debug prints of the engine go to stdout (std::cout) — at start-up std::cout is re-pointed at stderr, and UCI is written
// through `g_out` on the real stdout, so the UCI stream stays clean without touching any engine print.
#include <atomic>
#include <chrono>
#include <climits>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include "position.h"
#include "book.h"
#include <unistd.h>
#include <malloc.h>
#include "cpp_bitboard.h"
#include "cache_management.h"
#include "sv2_probe.h"
#include <cstring>

extern std::atomic<bool> time_up;   // search_engine.cpp
extern long long g_lazy_asks, g_lazy_fires;   // search_engine.cpp, lazy eval counters (Config::LAZY_V2)
extern long long g_lazy_asks_parent, g_lazy_site_asks[3], g_lazy_site_fires[3], g_lazy_gated, g_lazy_nocut;

namespace
{
    std::ostream *g_out = nullptr;
    // Debug=false (default): the engine's diagnostic prints (std::cout and std::cerr) go nowhere, so match logs stay clean;
    // Debug=true: both go to stderr, as the Cython path shows them.
    struct NullBuf : std::streambuf { int overflow(int c) override { return c; } } g_null;
    std::streambuf *g_err_buf = nullptr;
    void set_debug(bool on) { std::cout.rdbuf(on ? g_err_buf : &g_null); std::cerr.rdbuf(on ? g_err_buf : &g_null); }
    std::mutex g_out_mx;
    void say(const std::string &s)
    {
        std::lock_guard<std::mutex> lk(g_out_mx);
        *g_out << s << std::endl;
    }

    pos::Game g_game;
    bool g_have_pos = false;
    bool g_from_startpos = false;                      // the book is used only for games from the start position
    bool g_own_book = true;
    std::string g_book_file = "M11.2.bin";
    int g_book_max_ply = 30;                          // as ChessAI.pyx: len(move_stack) < 30

    // A relative BookFile is looked up in the working directory, then next to the engine sources (the binary lives in
    // NN Engine/build_uci/, the books in NN Engine/) — so a GUI may start the binary from any directory.
    std::string book_path()
    {
        if (g_book_file.empty() || g_book_file[0] == '/' || std::ifstream(g_book_file)) return g_book_file;
        char buf[4096];
        const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (n <= 0) return g_book_file;
        std::string exe(buf, n);
        const std::string dir = exe.substr(0, exe.rfind('/'));
        return dir + "/../" + g_book_file;
    }

    // ── engine initialisation (lazy: env knobs latch at the first initialize_engine) ─────────────────────────────────────
    bool g_inited = false;
    bool g_resign = false;
    int g_move_overhead_ms = 30;   // per-move allowance for GUI / transport latency, charged by the TM_MODE >= 1 clock rule
    std::string g_knobs;   // knobs latched through the Knobs option, echoed at init so a match log records what each side ran
    const ConfigData *g_base = nullptr;   // the preset `go` without limits plays exactly (parity with the UI / harness)
    int g_def_depth = 64, g_def_nodes = 0;
    int g_last_side = -1;

    void ensure_init()
    {
        if (g_inited) return;
        // The official ship unless a preset was chosen or the GUI asked for v1 (EvalArm 0): EvalArm 1 means v2 as shipped,
        // not the bare v2 skeleton, which an explicit `setoption name EvalArm value 1` used to give.
        if (!std::getenv("V2_PRESET"))
        {
            const char *arm = std::getenv("EVAL_ARM");
            if (!arm || std::strcmp(arm, "0") != 0)
                setenv("V2_PRESET", "shipped", 0);
        }
        BoardState s(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, true, 0, -1, 0, 1);
        std::string err;
        pos::parse_fen(pos::START_FEN, s, err);
        std::vector<BoardState> h;
        std::unordered_map<uint64_t, int> c;
        initialize_engine(h, c, s.pawns, s.knights, s.bishops, s.rooks, s.queens, s.kings, s.occupied, s.occupied_colour[1],
                          s.occupied_colour[0], s.promoted, s.castling_rights, s.ep_square, s.halfmove_clock, s.fullmove_number,
                          s.turn, true);
        if (!g_base) g_base = Config::ACTIVE;
        Config::TIME_CHECK_NODES = 2048;                 // clock-accurate (the Cython path keeps 200000)
        Config::PRINT_CACHE_STATS = 0;                   // skip the untimed per-move walk of the move-gen cache
        g_def_depth = Config::MAX_ITERATIVE_DEPTH;
        g_def_nodes = Config::NODE_LIMIT;
        g_inited = true;
        say("info string knobs " + (g_knobs.empty() ? std::string("(none)") : g_knobs));
    }

    // ── search thread ────────────────────────────────────────────────────────────────────────────────────────────────────
    std::thread g_worker;
    std::atomic<bool> g_searching{false};
    std::atomic<bool> g_iter_done{false};   // a stop interrupts only AFTER the first completed iteration (alpha_beta's first
                                            // pass cannot be cut safely — it has no move list yet)
    ConfigData g_cfg;
    std::chrono::steady_clock::time_point g_go_t0;

    std::string score_str(int score, int root_size)
    {
        const int a = score < 0 ? -score : score;
        if (a >= 9000000)
        {
            const int plies = 9999999 - a - root_size;
            if (plies >= 0) return "mate " + std::to_string(score > 0 ? (plies + 1) / 2 : -((plies + 1) / 2));
        }
        return "cp " + std::to_string(score / 10);
    }

    void on_iter(int depth, int score, long long nodes, const Move *pv, int pv_len, int root_size)
    {
        g_iter_done.store(true);
        if (g_uci_stop.load()) time_up.store(true);   // a stop that arrived during the first pass takes effect now
        const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - g_go_t0).count();
        std::string line = "info depth " + std::to_string(depth) + " score " + score_str(score, root_size) + " nodes " +
                           std::to_string(nodes) + " time " + std::to_string(ms) + " nps " +
                           std::to_string(ms > 0 ? nodes * 1000 / ms : 0);
        // The engine's PV table can hold stale entries past the real line ⇒ replay it from the root, stop at the first
        // move that is not legal there (a GUI rejects an illegal PV).
        if (pv_len > 0 && g_have_pos)
        {
            BoardState s = g_game.history.back();
            std::string pvs;
            for (int i = 0; i < pv_len; ++i)
            {
                Move m;
                if (!pos::parse_uci_move(s, pos::move_to_uci(pv[i]), m)) break;
                pvs += " " + pos::move_to_uci(m);
                s = pos::apply(s, m);
            }
            if (!pvs.empty()) line += " pv" + pvs;
        }
        say(line);
    }

    void wait_search()
    {
        if (g_worker.joinable()) g_worker.join();
    }

    void stop_search()
    {
        if (g_searching.load())
        {
            g_uci_stop.store(true);
            if (g_iter_done.load()) time_up.store(true);
        }
        wait_search();
    }

    // `go` parameters → the existing preset mechanism (design §4). Nothing given ⇒ the base preset unchanged.
    void cmd_go(std::istringstream &in)
    {
        stop_search();
        ensure_init();
        if (!g_have_pos) { std::string e; BoardState r(0,0,0,0,0,0,0,0,0,0,true,0,-1,0,1); pos::parse_fen(pos::START_FEN, r, e); pos::reset(g_game, r); g_have_pos = true; g_from_startpos = true; }
        long long wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1;
        int mtg = 0, depth = 0;
        long long nodes = 0;
        bool infinite = false;
        std::string t;
        while (in >> t)
        {
            if (t == "wtime") in >> wtime; else if (t == "btime") in >> btime;
            else if (t == "winc") in >> winc; else if (t == "binc") in >> binc;
            else if (t == "movestogo") in >> mtg; else if (t == "movetime") in >> movetime;
            else if (t == "depth") in >> depth; else if (t == "nodes") in >> nodes;
            else if (t == "infinite") infinite = true;
        }
        const BoardState &root = g_game.history.back();
        if (g_own_book && g_from_startpos && (int)g_game.history.size() - 1 < g_book_max_ply && !infinite)
        {
            const std::string bm = book::probe(book_path(), root);
            if (!bm.empty()) { say("info string book move"); say("bestmove " + bm); return; }
        }
        g_cfg = *g_base;
        Config::MAX_ITERATIVE_DEPTH = depth > 0 ? depth : g_def_depth;
        Config::NODE_LIMIT = nodes > 0 ? (int)std::min<long long>(nodes, INT_MAX) : g_def_nodes;
        const long long mine = root.turn ? wtime : btime, inc = root.turn ? winc : binc;
        const double overhead = 0.03;
        Config::TM_SOFT_LIMIT = -1.0;
        if (movetime >= 0)
        {
            const double s = std::max(0.01, movetime / 1000.0 - overhead);
            g_cfg.TIME_LIMIT = s;
            g_cfg.MOVE_TIMES.fill(s);
        }
        else if (mine >= 0 && Config::TM_MODE >= 1)
        {
            // Optimum / maximum allocation. The horizon is 50 moves (movestogo, when given, clamped to 50); the optimum is
            // 1/40 of the remaining time plus the increments of that horizon less the overhead, at most ~21% of the clock.
            // The search stops after any iteration that ends past the optimum; the maximum (5x the optimum, at most 80% of
            // the clock) is the hard stop inside an iteration.
            const double rem = mine / 1000.0, incs = inc / 1000.0, mo = g_move_overhead_ms / 1000.0;
            const int h = mtg > 0 ? std::min(mtg, 50) : 50;
            double left = std::max(0.001, rem + incs * (h - 1) - mo * (2 + h));
            // TM_LOWCLOCK: on a low clock without increment the reserve alone exceeds the clock; keep at least half of it.
            if (Config::TM_LOWCLOCK) left = std::max(left, 0.5 * rem);
            // TM_OPT_PLY: the sudden-death share grows with the game ply (later moves get more of what is left).
            const int ply = 2 * (std::max(1, (int)root.fullmove_number) - 1) + (root.turn ? 0 : 1);
            const double sd_share = Config::TM_OPT_PLY ? std::min(0.012 + std::pow(ply + 3.0, 0.45) * 0.0039, 0.2 * rem / left)
                                                       : std::min(0.025, 0.214 * rem / left);
            const double opt = (mtg > 0 ? std::min(0.95 / h, 0.88 * rem / left) : sd_share) * left;
            const double hard = std::max(0.01, std::min(5.0 * opt, 0.8 * rem - mo));
            g_cfg.TIME_LIMIT = hard;
            g_cfg.MOVE_TIMES.fill(hard);
            Config::TM_SOFT_LIMIT = std::min(opt, hard);
            if (Config::TM_SINGLE)
            {
                std::vector<Move> legal;
                pos::legal_moves(root, legal);
                if (legal.size() == 1) Config::TM_SOFT_LIMIT = 0.0;   // a forced move: stop after the first iteration
            }
        }
        else if (mine >= 0)
        {
            // PLACEHOLDER clock rule (design §4; the adaptive time manager replaces it later)
            const double rem = mine / 1000.0, incs = inc / 1000.0;
            const double budget = rem / (mtg > 0 ? mtg : 30) + 0.8 * incs;
            const double hard = std::max(0.01, std::min(4.0 * budget, rem / 4.0) - overhead);
            g_cfg.TIME_LIMIT = hard;
            for (int d = 0; d < 64; ++d)
                g_cfg.MOVE_TIMES[d] = std::min(hard, budget * g_base->MOVE_TIMES[d] / std::max(1e-9, g_base->TIME_LIMIT));
        }
        else if (infinite || depth > 0 || nodes > 0)
        {
            g_cfg.TIME_LIMIT = 1e9;
            g_cfg.MOVE_TIMES.fill(1e9);
        }
        Config::ACTIVE = &g_cfg;
        Config::RESIGN_THRESHOLD = g_resign ? -15000 : INT_MIN / 2;
        Config::side_to_play = root.turn;
        if (g_last_side != (int)root.turn) { if (g_last_side != -1) clearAllCaches(); g_last_side = root.turn; }

        g_uci_stop.store(false);
        g_iter_done.store(false);
        g_iter_callback = &on_iter;
        g_searching.store(true);
        g_go_t0 = std::chrono::steady_clock::now();
        std::vector<BoardState> hist = g_game.history;          // get_engine_move pushes its own move: search a copy
        std::unordered_map<uint64_t, int> counts = g_game.counts;
        g_worker = std::thread([hist = std::move(hist), counts = std::move(counts), root]() mutable {
            MoveData md = get_engine_move(hist, counts);
            std::vector<Move> legal;
            pos::legal_moves(root, legal);
            std::string best = "0000";
            if (md.a >= 1)
            {
                Move m((md.a - 1) + (md.b - 1) * 8, (md.c - 1) + (md.d - 1) * 8, 0);
                for (const Move &l : legal)
                    if (l.from_square == m.from_square && l.to_square == m.to_square &&
                        (md.promotion <= 1 ? l.promotion <= 1 : l.promotion == md.promotion)) { best = pos::move_to_uci(l); break; }
            }
            if (best == "0000" && !legal.empty()) best = pos::move_to_uci(legal[0]);   // never leave the GUI without a move
            g_iter_callback = nullptr;
            g_searching.store(false);
            say("bestmove " + best);
        });
    }

    void cmd_setoption(std::istringstream &in)
    {
        std::string t, name, value;
        in >> t;   // "name"
        while (in >> t && t != "value") name += (name.empty() ? "" : " ") + t;
        while (in >> t) value += (value.empty() ? "" : " ") + t;
        auto latch = [&](const char *env, const std::string &v) {
            if (g_inited) { say("info string " + name + " needs a restart (eval knobs latch at the first search)"); return; }
            setenv(env, v.c_str(), 1);
        };
        if (name == "EvalArm") { if (value == "0") { unsetenv("V2_PRESET"); latch("EVAL_ARM", "0"); } else latch("EVAL_ARM", value); }
        else if (name == "V2Preset") latch("V2_PRESET", value);
        else if (name == "Preset")
        {
            if (value == "LIGHTNING") g_base = &Configs::LIGHTNING;
            else if (value == "BLITZ") g_base = &Configs::BLITZ;
            else if (value == "STANDARD") g_base = &Configs::STANDARD;
            else if (value == "LONG_FORMAT") g_base = &Configs::LONG_FORMAT;
            else say("info string unknown Preset " + value);
        }
        else if (name == "Resign") g_resign = (value == "true");
        else if (name == "Move Overhead")
        {
            try { g_move_overhead_ms = std::max(0, std::min(5000, std::stoi(value))); }
            catch (...) { say("info string bad Move Overhead " + value); }
        }
        else if (name.rfind("Knob_", 0) == 0) latch(name.substr(5).c_str(), value);   // any env knob, e.g. Knob_FIX_RESEARCH
        else if (name == "Knobs")
        {
            // Comma-separated NAME=VALUE env knobs, e.g. FIX_MIN_SCOUT=1,FIX_RESEARCH=1. This is the DECLARED knob channel:
            // GUIs and fastchess drop options the engine does not advertise, and Knob_<NAME> cannot be advertised (2026-10-22:
            // every fastchess Knob_ match since 10-19 silently ran the same engine on both sides).
            std::istringstream kv(value);
            std::string item;
            while (std::getline(kv, item, ','))
            {
                const size_t eq = item.find('=');
                if (eq == std::string::npos || eq == 0) { say("info string bad knob '" + item + "' (expected NAME=VALUE)"); continue; }
                latch(item.substr(0, eq).c_str(), item.substr(eq + 1));
                if (!g_inited) g_knobs += (g_knobs.empty() ? "" : ",") + item;
            }
        }
        else if (name == "Hash")
        {
            // The transposition table: the largest power-of-two entry count that fits in Hash MB (64 = the default).
            // Latched like the other table knobs, so it must be set before the first search.
            const long long mb = std::max(1LL, std::atoll(value.c_str()));
            const unsigned long long entries = (unsigned long long)(mb << 20) / sizeof(TTEntry);
            const int lg = std::clamp(63 - __builtin_clzll(entries), 10, 26);
            latch("TT_LOG2", std::to_string(lg));
            if (!g_inited) g_knobs += (g_knobs.empty() ? "" : ",") + std::string("TT_LOG2=") + std::to_string(lg);
        }
        else if (name == "OwnBook") g_own_book = (value == "true");
        else if (name == "Debug") set_debug(value == "true");
        else if (name == "BookFile") g_book_file = value;
        else if (name == "BookMaxPly") g_book_max_ply = std::stoi(value);
        else say("info string unknown option " + name);
    }

    void cmd_position(std::istringstream &in)
    {
        std::string tok, fen;
        in >> tok;
        const bool from_start = tok == "startpos";
        if (tok == "startpos") { fen = pos::START_FEN; in >> tok; }
        else if (tok == "fen") { while (in >> tok && tok != "moves") fen += (fen.empty() ? "" : " ") + tok; }
        else { say("info string position: expected startpos or fen"); return; }
        BoardState root(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, true, 0, -1, 0, 1);
        std::string err;
        if (!pos::parse_fen(fen, root, err)) { say("info string bad FEN: " + err); return; }
        pos::Game g;
        pos::reset(g, root);
        if (tok == "moves")
            while (in >> tok)
            {
                Move m;
                if (!pos::parse_uci_move(g.history.back(), tok, m))
                {
                    say("info string illegal move " + tok + " in " + pos::to_fen(g.history.back()) + " (position unchanged)");
                    return;
                }
                pos::push(g, m);
            }
        g_game = std::move(g);
        g_have_pos = true;
        g_from_startpos = from_start;
    }

#ifdef SV2_CORR_PROBE
    // The correction history's accuracy counters so far (sv2_probe.h), one line a remaining-depth group and one for all.
    void say_corr_probe()
    {
        const Sv2CorrProbe &q = g_sv2_cp;
        static const char *const CLS[3] = {"cutoff", "exact", "fail-low"};
        std::string t = "info string corr taught";
        for (int c = 0; c < 3; ++c)
            t += std::string(" | ") + CLS[c] + " up " + std::to_string(q.taught[c][0]) + " down " + std::to_string(q.taught[c][1]) + " refused " +
                 std::to_string(q.refused[c]);
        say(t);
        static const char *const RD[4] = {"rd 1", "rd 2-3", "rd 4-6", "all"};
        for (int r = 0; r < 4; ++r)
        {
            // sums about each group's own mean (a constant per remaining depth and side taken out), pooled over the groups
            double n = 0, y = 0, raw = 0, yy = 0, pp = 0, ww = 0, pw = 0, py = 0, wy = 0;
            for (int g = r < 3 ? r : 0; g <= (r < 3 ? r : 2); ++g)
                for (int m = 0; m < 2; ++m)
                {
                    const double k = (double)q.n[g][m];
                    if (k < 1) continue;
                    n += k; y += q.y[g][m]; raw += q.yy[g][m];
                    yy += q.yy[g][m] - q.y[g][m] * q.y[g][m] / k;
                    pp += q.pp[g][m] - q.p[g][m] * q.p[g][m] / k;
                    ww += q.ww[g][m] - q.w[g][m] * q.w[g][m] / k;
                    pw += q.pw[g][m] - q.p[g][m] * q.w[g][m] / k;
                    py += q.py[g][m] - q.p[g][m] * q.y[g][m] / k;
                    wy += q.wy[g][m] - q.w[g][m] * q.y[g][m] / k;
                }
            if (n < 1 || yy <= 0) continue;
            const double det = pp * ww - pw * pw;
            const double fit_p = det > 0 ? (py * ww - wy * pw) / det : 0, fit_w = det > 0 ? (wy * pp - py * pw) / det : 0;
            const double wp = Config::CORR2_WP, wn = Config::CORR2_WN;
            const double cy = wp * py + wn * wy, cc = wp * wp * pp + 2 * wp * wn * pw + wn * wn * ww;
            char b[512];
            int k = std::snprintf(b, sizeof(b), "info string corr %s: n %.0f error mean %.0f, a constant takes %.1f%% of the square | beyond it: correlation %.3f, fitted weights pawn %.0f pieces %.0f take %.2f%% | left at k times this run's weights",
                                  RD[r], n, y / n, 100.0 * (raw - yy) / raw, cc > 0 ? cy / std::sqrt(cc * yy) : 0.0, fit_p, fit_w, 100.0 * (fit_p * py + fit_w * wy) / yy);
            for (const double f : {0.5, 1.0, 2.0, 4.0})
                k += std::snprintf(b + k, sizeof(b) - k, " %.1f: %.2f%%", f, 100.0 * (yy - 2 * f * cy + f * f * cc) / yy);
            say(b);
        }
        // each static cut: wrong cuts at the number of cuts the raw eval makes (bins from the top, the last one in part), then
        // the cuts and wrong cuts the correction makes at today's bar
        static const char *const SITE[2] = {"rfp", "stand-pat"};
        for (int t2 = 0; t2 < 2; ++t2)
        {
            double target = 0;
            for (int d = SV2_CP_BINS / 2; d < SV2_CP_BINS; ++d) target += q.cut_n[t2][0][d];
            std::string l = std::string("info string corr cut ") + SITE[t2] + ": cuts " + std::to_string((long long)target) + ", wrong at that many (and at today's bar) for k";
            for (int j = 0; j < 4; ++j)
            {
                double left = target, wrong = 0;
                for (int d = SV2_CP_BINS - 1; d >= 0 && left > 0; --d)
                {
                    const double nb = q.cut_n[t2][j][d], take = std::min(left, nb);
                    if (nb > 0) wrong += take * (nb - q.cut_held[t2][j][d]) / nb;
                    left -= take;
                }
                long long at_n = 0, at_w = 0;
                for (int d = SV2_CP_BINS / 2; d < SV2_CP_BINS; ++d) { at_n += q.cut_n[t2][j][d]; at_w += q.cut_n[t2][j][d] - q.cut_held[t2][j][d]; }
                char c[96];
                std::snprintf(c, sizeof(c), " | %.1f: %.0f (%lld of %lld)", SV2_CP_K[j], wrong, at_w, at_n);
                l += c;
            }
            say(l);
        }
        // razoring: for each margin below alpha, of the nodes it would razor, how many the node's own search contradicts (form 0:
        // the quiescence search's class differs from the search's; form 1, RAZOR_VERIFY: it failed low and the search did not),
        // and the share of the node's search the quiescence search costs
        for (int r = 0; r < SV2_CP_RAZOR_RD; ++r)
        {
            std::string l = "info string corr razor rd " + std::to_string(r + 1) + ": margin: razored, wrong form 0, wrong form 1, nodes q / full, nodes saved";
            for (const int m : {500, 1000, 1500, 2000, 3000, 4000})
            {
                long long n = 0, w0 = 0, w1 = 0, qn = 0, tn = 0;
                for (int b = m / SV2_CP_RAZOR_BIN; b < SV2_CP_RAZOR_BINS; ++b)
                {
                    const long long both = q.rz_both[r][b], ql = q.rz_qlow[r][b], tl = q.rz_tlow[r][b];
                    n += q.rz_n[r][b];
                    w0 += (ql - both) + (tl - both);   // one fails low and the other does not
                    w1 += ql - both;                   // the quiescence search failed low, the search did not
                    qn += q.rz_qnodes[r][b], tn += q.rz_tnodes[r][b];
                }
                char c[160];
                std::snprintf(c, sizeof(c), " | %d: %lld, %.2f%%, %.2f%%, %.3f, %lld", m, n, n ? 100.0 * w0 / n : 0.0, n ? 100.0 * w1 / n : 0.0, tn ? (double)qn / tn : 0.0,
                              tn - qn);
                l += c;
            }
            say(l);
        }
    }
#endif

    // `bench [file] [depth]` — the WAC fingerprint, reproducing diagnostics/tactical_test.py run_one per position: a fresh
    // history holding only the root, side_to_play = side to move, clearSearchTables() (NOT clearAllCaches — the Python run
    // keeps the eval / move-gen caches across positions), LONG_FORMAT preset, fixed depth, the default resign threshold,
    // positions in file order. Parity target (design §5.2): shipped 258 / 47,689,413 · EvalArm 0: 250 / 35,310,778.
    void cmd_bench(std::istringstream &in)
    {
        stop_search();
        ensure_init();
        std::string path = "diagnostics/suites/wac_uci.txt";
        int depth = 10;
        std::string a;
        if (in >> a) { if (std::isdigit((unsigned char)a[0])) depth = std::stoi(a); else { path = a; in >> depth; } }
        std::ifstream f(path);
        if (!f) { say("info string bench: cannot open " + path); return; }
        const ConfigData *saved = Config::ACTIVE;
        Config::ACTIVE = &Configs::LONG_FORMAT;
        Config::MAX_ITERATIVE_DEPTH = depth;
        Config::NODE_LIMIT = 0;
        Config::RESIGN_THRESHOLD = -15000;
        g_iter_callback = nullptr;
        g_uci_stop.store(false);
        long long nodes = 0;
        int n = 0, solved = 0;
        const bool per_pos = std::getenv("BENCH_PER_POS") != nullptr;
#ifdef SV2_NODE_EVAL_PROBE
        g_sv2_nep = Sv2NodeEvalProbe{};
#endif
#ifdef SV2_CORR_PROBE
        g_sv2_cp = Sv2CorrProbe{};
#endif
#ifdef SV2_RFP_VERIFY
        g_sv2_rv = Sv2RfpVerify{};
        g_sv2_lb = Sv2LmpBand{};
        g_sv2_lr = Sv2LmrClass{};
#endif
#ifdef SV2_MOVE_PROBE
        g_sv2_probe = Sv2MoveProbe{};
        std::memset(g_sv2_probe_slots, 0, sizeof(g_sv2_probe_slots));
#endif
#ifdef SV2_SING_CHECK
        g_sv2_sc = Sv2SingCheck{};
#endif
#ifdef SV2_SAVER_COUNT
        g_sv2_saver = Sv2SaverCount{};
        g_sv2_lc = Sv2LosingCaptures{};
#endif
        g_sing_eligible = g_sing_gatepass = g_sing_fire = 0;
        const auto t0 = std::chrono::steady_clock::now();
        double search_sec = 0;   // the searches alone: "time" also holds the clearing of every table before each position
        std::string line;
        while (std::getline(f, line))
        {
            if (line.empty() || line[0] == '#') continue;
            const size_t bar = line.find('|');
            if (bar == std::string::npos) continue;
            BoardState root(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, true, 0, -1, 0, 1);
            std::string err;
            if (!pos::parse_fen(line.substr(0, bar), root, err)) { say("info string bench: bad FEN " + err); continue; }
            std::istringstream bm(line.substr(bar + 1));
            std::vector<std::string> best;
            for (std::string m; bm >> m;) best.push_back(m);
            pos::Game g;
            pos::reset(g, root);
            Config::side_to_play = root.turn;
            clearSearchTables();
            const auto s0 = std::chrono::steady_clock::now();
            const MoveData md = get_engine_move(g.history, g.counts);
            search_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
            nodes += md.num_iterations;
            ++n;
            std::string u;
            bool ok = false;
            if (md.a >= 1)
            {
                u += char('a' + md.a - 1); u += char('0' + md.b); u += char('a' + md.c - 1); u += char('0' + md.d);
                if (md.promotion >= 2 && md.promotion <= 5) u += "pnbrqk"[md.promotion - 1];
                for (const std::string &b : best) if (b == u) { ok = true; break; }
            }
            solved += ok;
            // BENCH_PER_POS=1: each position's node count, move and verdict, to find where two runs part (a layout-dependent
            // wobble, or the positions one setting solves and another misses)
            if (per_pos)
                say("info string bench pos " + std::to_string(n) + " nodes " + std::to_string(md.num_iterations) + " move " +
                    (u.empty() ? std::string("none") : u) + (ok ? " ok" : " miss"));
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        Config::ACTIVE = saved;
        g_last_side = -1;
        say("bench: solved " + std::to_string(solved) + "/" + std::to_string(n) + " nodes " + std::to_string(nodes) +
            " time " + std::to_string((int)(sec * 1000)) + " ms nps " + std::to_string(sec > 0 ? (long long)(nodes / sec) : 0) +
            " search " + std::to_string((int)(search_sec * 1000)) + " ms");
#ifdef SV2_ORDER_PROBE
        {
            std::istringstream lines(sv2_order_text());
            for (std::string l; std::getline(lines, l);)
                say("info string " + l);
        }
#endif
#ifdef SV2_RFP_VERIFY
        {
            // per class [improving, not, unknown]: cuts, checked, wrong; then wrong / checked by remaining depth and by clearance
            const Sv2RfpVerify &v = g_sv2_rv;
            static const char *const CLS[3] = {"improving", "not improving", "unknown"};
            say("info string rfp verify: stride " + std::to_string(sv2_rv_stride()) + " · cuts inside verification searches " + std::to_string(v.nested));
            for (int c = 0; c < 3; ++c)
            {
                long long cu = 0, ch = 0, wr = 0;
                std::string by_rd, by_clear;
                for (int r = 0; r < 7; ++r)
                {
                    long long rch = 0, rwr = 0;
                    for (int k = 0; k < 3; ++k) { cu += v.cuts[c][r][k]; rch += v.checked[c][r][k]; rwr += v.wrong[c][r][k]; }
                    ch += rch; wr += rwr;
                    by_rd += " " + std::to_string(rwr) + "/" + std::to_string(rch);
                }
                for (int k = 0; k < 3; ++k)
                {
                    long long kch = 0, kwr = 0;
                    for (int r = 0; r < 7; ++r) { kch += v.checked[c][r][k]; kwr += v.wrong[c][r][k]; }
                    by_clear += " " + std::to_string(kwr) + "/" + std::to_string(kch);
                }
                char rate[32];
                std::snprintf(rate, sizeof(rate), "%.2f%%", ch > 0 ? 100.0 * wr / ch : 0.0);
                say("info string rfp verify " + std::string(CLS[c]) + ": cuts " + std::to_string(cu) + " checked " + std::to_string(ch) +
                    " wrong " + std::to_string(wr) + " (" + rate + ") | wrong/checked by rd 1..6,7+:" + by_rd +
                    " | by clearance <250, <1000, more:" + by_clear);
            }
            // near misses (missed the bar by at most one margin step): how often the node's own search still reached beta
            say("info string rfp near: lazy estimates skipped " + std::to_string(v.near_lazy));
            for (int c = 0; c < 3; ++c)
            {
                long long nn = 0, ch = 0, hd = 0;
                std::string by_rd, by_def;
                for (int r = 0; r < 7; ++r)
                {
                    long long rch = 0, rhd = 0;
                    for (int k = 0; k < 3; ++k) { nn += v.near[c][r][k]; rch += v.near_checked[c][r][k]; rhd += v.near_held[c][r][k]; }
                    ch += rch; hd += rhd;
                    by_rd += " " + std::to_string(rhd) + "/" + std::to_string(rch);
                }
                for (int k = 0; k < 3; ++k)
                {
                    long long kch = 0, khd = 0;
                    for (int r = 0; r < 7; ++r) { kch += v.near_checked[c][r][k]; khd += v.near_held[c][r][k]; }
                    by_def += " " + std::to_string(khd) + "/" + std::to_string(kch);
                }
                char rate[32];
                std::snprintf(rate, sizeof(rate), "%.2f%%", ch > 0 ? 100.0 * hd / ch : 0.0);
                say("info string rfp near " + std::string(CLS[c]) + ": near misses " + std::to_string(nn) + " checked " + std::to_string(ch) +
                    " held " + std::to_string(hd) + " (" + rate + ") | held/checked by rd 1..6,7+:" + by_rd +
                    " | by deficit (thirds of the margin):" + by_def);
            }
            // late-move pruning's band: moves a halved threshold would prune, as searched today; raised = beat alpha (a lost cutoff)
            for (int c = 0; c < 3; ++c)
            {
                const Sv2LmpBand &b = g_sv2_lb;
                long long se = 0, ra = 0;
                std::string by_rd;
                for (int r = 0; r < 6; ++r)
                {
                    se += b.searched[c][r]; ra += b.raised[c][r];
                    by_rd += " " + std::to_string(b.raised[c][r]) + "/" + std::to_string(b.searched[c][r]);
                }
                char rate[32];
                std::snprintf(rate, sizeof(rate), "%.2f%%", se > 0 ? 100.0 * ra / se : 0.0);
                say("info string lmp band " + std::string(CLS[c]) + ": searched " + std::to_string(se) + " raised alpha " + std::to_string(ra) +
                    " (" + rate + ") | raised/searched by rd 1..5,6+:" + by_rd);
            }
            // late-move reduction: reduced moves as searched today (re-searches included); raised = the final score beat alpha
            for (int c = 0; c < 3; ++c)
            {
                const Sv2LmrClass &l = g_sv2_lr;
                long long se = 0, ra = 0;
                std::string by_rd, by_r;
                for (int r = 0; r < 6; ++r)
                {
                    long long rse = 0, rra = 0;
                    for (int k = 0; k < 3; ++k) { rse += l.searched[c][r][k]; rra += l.raised[c][r][k]; }
                    se += rse; ra += rra;
                    by_rd += " " + std::to_string(rra) + "/" + std::to_string(rse);
                }
                for (int k = 0; k < 3; ++k)
                {
                    long long kse = 0, kra = 0;
                    for (int r = 0; r < 6; ++r) { kse += l.searched[c][r][k]; kra += l.raised[c][r][k]; }
                    by_r += " " + std::to_string(kra) + "/" + std::to_string(kse);
                }
                char rate[32];
                std::snprintf(rate, sizeof(rate), "%.2f%%", se > 0 ? 100.0 * ra / se : 0.0);
                say("info string lmr class " + std::string(CLS[c]) + ": reduced " + std::to_string(se) + " raised alpha " + std::to_string(ra) +
                    " (" + rate + ") | raised/reduced by rd 1..5,6+:" + by_rd + " | by plies removed 1, 2, 3+:" + by_r);
            }
        }
#endif
#ifdef SV2_CORR_PROBE
        say_corr_probe();
#endif
#ifdef SV2_PRUNE_VERIFY
        say("info string sv2 prune verify: checked " + std::to_string(g_sv2_prune_checked) + " mismatches " + std::to_string(g_sv2_prune_mismatch));
        say("info string futility_parent verify: checked " + std::to_string(g_sv2_fpar_checked) + " unreached " + std::to_string(g_sv2_fpar_unreached) +
            " kept " + std::to_string(g_sv2_fpar_kept));
#endif
#ifdef SV2_SEE_VERIFY
        say("info string see_move verify: checked " + std::to_string(g_sv2_see_checked) + " mismatches " + std::to_string(g_sv2_see_mismatch));
#endif
#ifdef MOVEGEN_FAST_VERIFY
        say("info string movegen_fast verify: checked " + std::to_string(g_mgf_checked) + " mismatches " + std::to_string(g_mgf_mismatch));
#endif
        if (Config::ENABLE_SINGULAR)
            say("info string singular: eligible " + std::to_string(g_sing_eligible) + " gatepass " + std::to_string(g_sing_gatepass) + " fire " +
                std::to_string(g_sing_fire));
#ifdef SV2_SING_CHECK
        say("info string singular list check: tests " + std::to_string(g_sv2_sc.tests) + " changed " + std::to_string(g_sv2_sc.changed) +
            " searched part changed " + std::to_string(g_sv2_sc.prefix) + " move at index changed " + std::to_string(g_sv2_sc.at_index) +
            " reallocated " + std::to_string(g_sv2_sc.realloc));
#endif
#ifdef SV2_SAVER_COUNT
        {
            const Sv2SaverCount &c = g_sv2_saver;
            say("info string savers, singular: untested for depth left " + std::to_string(c.drop_rem) + " entry depth " + std::to_string(c.drop_depth) +
                " bound " + std::to_string(c.drop_bound) + " | not extended: multicut " + std::to_string(c.multicut) + " (" + std::to_string(c.multicut_static) + " on the eval alone) negative " +
                std::to_string(c.negative) + " neither " + std::to_string(c.neither) + " | nodes in exclusion searches " + std::to_string(c.sing_nodes));
            say("info string savers, checks: quiet checks " + std::to_string(c.checks) + " losing " + std::to_string(c.losing) + " nodes under losing " +
                std::to_string(c.losing_nodes));
        }
        {
            // Losing captures by plies left (1 … 7, 8+): one line per loss band, then the capture-history split, then the slopes.
            const Sv2LosingCaptures &c = g_sv2_lc;
            auto row = [](auto get) { std::string s; for (int r = 0; r < SV2_LC_RD; ++r) s += " " + std::to_string(get(r)); return s; };
            for (int b = 0; b < SV2_LC_BANDS; ++b)
                say("info string lc band " + std::to_string(b) + " n" + row([&](int r) { return c.n[r][b]; }) + " raised" + row([&](int r) { return c.raised[r][b]; }) +
                    " nodes" + row([&](int r) { return c.nodes[r][b]; }) + " skipped" + row([&](int r) { return c.skipped[r][b]; }));
            say("info string lc checks searched" + row([&](int r) { return c.checks[r]; }) + " skipped" + row([&](int r) { return c.skipped_checks[r]; }) + " pv " +
                std::to_string(c.pv));
            say("info string lc hist n " + std::to_string(c.hist_n[0]) + " " + std::to_string(c.hist_n[1]) + " " + std::to_string(c.hist_n[2]) + " raised " +
                std::to_string(c.hist_raised[0]) + " " + std::to_string(c.hist_raised[1]) + " " + std::to_string(c.hist_raised[2]) + " reduced " +
                std::to_string(c.reduced) + " researched " + std::to_string(c.researched));
            for (int k = 0; k < SV2_LC_SLOPES; ++k)
                say("info string lc slope " + std::to_string(SV2_LC_SLOPE[k]) + " n" + row([&](int r) { return c.slope_n[k][r]; }) + " raised" +
                    row([&](int r) { return c.slope_raised[k][r]; }) + " nodes" + row([&](int r) { return c.slope_nodes[k][r]; }) + " back" +
                    row([&](int r) { return c.slope_back[k][r]; }));
        }
#endif
#ifdef SV2_NODE_EVAL_PROBE
        {
            const Sv2NodeEvalProbe &p = g_sv2_nep;
            auto row = [](const long long *a, int k) { std::string s; for (int j = 0; j < k; ++j) s += (j ? " " : "") + std::to_string(a[j]); return s; };
            for (int pv = 0; pv < 2; ++pv)
                say("info string nep " + std::string(pv ? "pv   " : "nonpv") + " rd[1..7,8+] nodes " + row(p.nodes[pv][0], 8) + " | in check " +
                    row(p.nodes[pv][1], 8) + " | with eval " + row(p.with_eval[pv], 8));
            say("info string nep null [eval>=beta, eval<beta, no eval] tried " + row(p.null_tried, 3) + " cut " + row(p.null_cut, 3));
            say("info string nep rfp [improving, not, unknown] tested " + row(p.rfp_test, 3) + " fired " + row(p.rfp_fire, 3));
            std::string f = "info string nep futility tests " + std::to_string(p.fut_tests) + " child prunes " + std::to_string(p.fut_prunes) +
                            " parent eval known " + std::to_string(p.fut_parent_known) + " | parent test (extra mp: [child no/parent no, no/yes, yes/no, yes/yes])";
            for (int m = 0; m < 4; ++m)
                f += " +" + std::to_string(SV2_NEP_EXTRA[m]) + ": " + std::to_string(p.fut_pred[m][0][0]) + " " + std::to_string(p.fut_pred[m][0][1]) + " " +
                     std::to_string(p.fut_pred[m][1][0]) + " " + std::to_string(p.fut_pred[m][1][1]);
            say(f);
        }
#endif
#ifdef SV2_SHADOW_LOG
        say("info string sv2shadow N " + std::to_string(g_sv2_shadow.n) + " eligible " + std::to_string(g_sv2_shadow.eligible) + " fired " +
            std::to_string(g_sv2_shadow.fired) + " written " + std::to_string(g_sv2_shadow.written) + " raised " + std::to_string(g_sv2_shadow.raised) +
            " discarded " + std::to_string(g_sv2_shadow.discarded));
#endif
#ifdef SV2_MOVE_PROBE
        {
            const Sv2MoveProbe &p = g_sv2_probe;
            auto arr = [](const long long *a, int k) { std::string s; for (int j = 0; j < k; ++j) s += (j ? " " : "") + std::to_string(a[j]); return s; };
            say("info string sv2probe lists " + std::to_string(p.lists) + " hit " + std::to_string(p.lists_hit) + " moves " + std::to_string(p.moves_main) +
                " | qlists " + std::to_string(p.q_lists) + " qmoves " + std::to_string(p.q_moves));
            say("info string sv2probe cut_hit [0 1 2 3-4 5-9 10+] " + arr(p.cut_hit, 6) + " nocut " + std::to_string(p.nocut_hit) +
                " | cut_miss " + arr(p.cut_miss, 6) + " nocut " + std::to_string(p.nocut_miss));
            say("info string sv2probe remembered miss: have " + std::to_string(p.rem_miss_have) + " at0 " + std::to_string(p.rem_miss_at0) +
                " cut_any " + std::to_string(p.rem_miss_cut_any) + " cut_on_it " + std::to_string(p.rem_miss_cut) + " cut_on_it_at0 " +
                std::to_string(p.rem_miss_cut_at0) + " | hit: have " + std::to_string(p.rem_hit_have) + " equals_head " + std::to_string(p.rem_hit_head));
            say("info string sv2probe scored " + std::to_string(p.scored) + " pruned by rd [1 2 3 4+]: lmp " + arr(p.pruned_lmp, 4) + " hist " +
                arr(p.pruned_hist, 4) + " see " + arr(p.pruned_see, 4) + " seec " + arr(p.pruned_seec, 4) + " fut " + arr(p.pruned_fut, 4));
            say("info string sv2probe see_branch " + std::to_string(p.see_branch) + " cheaper_attacker " + std::to_string(p.see_cheaper_attacker));
            say("info string sv2probe sorted_lists " + std::to_string(p.sorted_lists) + " quiet_above_good_capture " + std::to_string(p.quiet_above_good_capture));
            say("info string sv2probe lazy-gen miss_moves " + std::to_string(p.miss_moves) + " miss_quiets " + std::to_string(p.miss_quiets) +
                " noisy_lead " + std::to_string(p.miss_noisy_lead) + " no_noisy " + std::to_string(p.miss_no_noisy) + " cut_in_noisy " +
                std::to_string(p.miss_cut_in_noisy) + " quiets_unneeded " + std::to_string(p.miss_quiets_unneeded));
        }
#endif
        if (Config::LAZY_V2)
            say("info string lazy eval: " + std::to_string(g_lazy_fires) + " lazy returns of " + std::to_string(g_lazy_asks) +
                " evals asked; parent known on " + std::to_string(g_lazy_asks_parent) + "; returns/asks by site: stand-pat " +
                std::to_string(g_lazy_site_fires[0]) + "/" + std::to_string(g_lazy_site_asks[0]) + " rfp " +
                std::to_string(g_lazy_site_fires[1]) + "/" + std::to_string(g_lazy_site_asks[1]) + " futility " +
                std::to_string(g_lazy_site_fires[2]) + "/" + std::to_string(g_lazy_site_asks[2]) +
                (Config::LAZY_V2_GATE ? "; refused by the gate " + std::to_string(g_lazy_gated) : std::string()) +
                // printed only when a correction is on, the one case where a lazy return could fail to cut (must read 0)
                (Config::CORR2 || Config::ENABLE_CORR_HIST ? "; failed to cut " + std::to_string(g_lazy_nocut) : std::string()));
        if (Config::HIST_DIRTY_GATE == 2 || Config::MF_PRESENCE == 2)   // verify mode: gated reads that would have differed
            say("info string gate verify: " + std::to_string(g_gate_mismatch) + " mismatches (must be 0)");
    }

    void cmd_perft(std::istringstream &in, bool divide)
    {
        int depth = 0;
        in >> depth;
        if (!g_have_pos || depth < 1) { say("info string perft: set a position and a depth >= 1"); return; }
        const auto t0 = std::chrono::steady_clock::now();
        const BoardState &s = g_game.history.back();
        uint64_t total = 0;
        if (divide)
        {
            std::vector<Move> ms;
            pos::legal_moves(s, ms);
            for (const Move &m : ms)
            {
                const uint64_t n = pos::perft(pos::apply(s, m), depth - 1);
                say(pos::move_to_uci(m) + ": " + std::to_string(n));
                total += n;
            }
        }
        else total = pos::perft(s, depth);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        say("perft " + std::to_string(depth) + " " + std::to_string(total) + " time " + std::to_string((int)(sec * 1000)) + " ms");
    }
}

int main()
{
    static std::ostream real_out(std::cout.rdbuf());   // the real stdout, for UCI only
    g_out = &real_out;
    g_err_buf = std::cerr.rdbuf();
    set_debug(false);                                   // engine debug prints off (option Debug)
    initialize_attack_tables();
    initializeZobrist();
    std::string line;
    while (std::getline(std::cin, line))
    {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "uci")
        {
            say("id name AlphaUX (v2 gen 7.15)");
            say("id author Ranuja");
            say("option name Preset type combo default STANDARD var LIGHTNING var BLITZ var STANDARD var LONG_FORMAT");
            say("option name EvalArm type spin default 1 min 0 max 1");
            say("option name V2Preset type string default shipped");
            say("option name Resign type check default false");
            say("option name Move Overhead type spin default 30 min 0 max 5000");
            say("option name OwnBook type check default true");
            say("option name Debug type check default false");
            say("option name BookFile type string default M11.2.bin");
            say("option name BookMaxPly type spin default 30 min 0 max 200");
            say("option name Knobs type string default <empty>");
            say("option name Hash type spin default 64 min 1 max 4096");   // 2^22 entries of 16 bytes
            say("uciok");
        }
        else if (cmd == "isready") { ensure_init(); say("readyok"); }
        // ucinewgame: clear, then hand the freed cache memory back to the OS (2026-10-20: RSS grew ~80 MB/game at 1 s/move;
        // fastchess reuses engine processes ⇒ ~9 GB/process over a 300-game match ⇒ swapping ⇒ 8-s isready stalls)
        else if (cmd == "ucinewgame") { stop_search(); ensure_init(); clearAllCaches(); malloc_trim(0); g_last_side = -1; }
        else if (cmd == "setoption") cmd_setoption(in);
        else if (cmd == "position") { stop_search(); cmd_position(in); }
        else if (cmd == "go") cmd_go(in);
        else if (cmd == "stop") stop_search();
        else if (cmd == "quit") { stop_search(); break; }
#ifdef SV2_CORR_PROBE
        else if (cmd == "corrprobe") { wait_search(); say_corr_probe(); }
        else if (cmd == "trustmark")   // starts a new game in the trust log
        {
            wait_search();
            std::string tag;
            in >> tag;
            if (std::FILE *f = sv2_trust_file()) { std::fprintf(f, "G %s\n", tag.c_str()); std::fflush(f); }
        }
#endif
        else if (cmd == "d") say(g_have_pos ? pos::to_fen(g_game.history.back()) : std::string("(no position)"));
        else if (cmd == "perft") cmd_perft(in, false);
        else if (cmd == "divide") cmd_perft(in, true);
        else if (cmd == "bench") cmd_bench(in);
        else if (cmd == "key") { char k[17]; snprintf(k, sizeof k, "%016llx", g_have_pos ? (unsigned long long)book::key(g_game.history.back()) : 0ULL); say(std::string("polyglot key ") + k); }
        else if (!cmd.empty()) say("info string unknown command: " + cmd);
    }
    wait_search();
#ifdef SV2_ORDER_PROBE
    // The ordering profile with warm tables: each engine process of a match writes its counters when it quits.
    if (const char *dir = std::getenv("SV2_ORDER_DUMP"); dir && *dir)
        if (std::FILE *fp = std::fopen((std::string(dir) + "/order_" + std::to_string(getpid()) + ".txt").c_str(), "w"))
        {
            const std::string t = sv2_order_text();
            std::fwrite(t.data(), 1, t.size(), fp);
            std::fclose(fp);
        }
#endif
    return 0;
}
