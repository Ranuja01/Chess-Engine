# -*- coding: utf-8 -*-
"""DRAW CLASSIFIER ORACLE -- measure the FALSE-POSITIVE rate of endgame draw rules against 7-piece
tablebase ground truth, WEIGHTED BY HOW FAR AWAY THE WIN IS.

WHY THIS EXISTS (2026-09-13). A draw rule returns a hard 0 for the WHOLE eval, so a case that fires on a
position that is actually WON throws the win away. The owner's standing rule is asymmetric:
    ★ a won position flagged drawn is catastrophic; a missed draw only forfeits an opportunity.
The June 2026 fix that added R+N-vs-R / KRKN / KRKB was validated on MEAN BIAS against an NNUE trust gate,
which cannot see false positives at all. This closes that gap.

★★ WHY FALSE POSITIVES ARE WEIGHTED BY DTM (revised 2026-09-13).
"Zero false positives" is UNATTAINABLE for insufficient-material-style rules: KBvKB, KNvKN, KBvKN and KNNvK
each contain a handful of genuine tablebase wins -- forced mates where a king is boxed into a corner, often
by its own piece. Every reference (SF's generic rule, Weiss) draws these anyway. And they are nearly
harmless: SEARCH detects checkmate itself, so a forced mate within the horizon is found whatever the leaf
eval says. The false positives that actually cost games are LONG-TECHNIQUE wins beyond the horizon -- the
K+R+B vs K+R win in 21, K+R+N vs K+R in 25.
    ⇒ SHORT false positive (|dtm| <= SHORT plies): search finds it; reported, tolerated.
    ⇒ LONG  false positive (|dtm| >  SHORT, or dtm unknown): the rule discards a win search cannot see.
       This is the gate. Exit 1 iff any LONG false positive exists.

★ WHY THERE IS A CORNER-BIASED MODE. Uniform random placement essentially never generates the rare boxed-king
mates, so "0 in 382" on a uniform sample was true and proved nothing (the same trap as the rook-pawn rule
at 0-for-62, which a third seed then broke at 6.2%). EDGE=1 puts one king on a corner or corner-adjacent
square, where those mates live.

Ground truth: the Lichess tablebase HTTP API (authoritative to 7 pieces, no download). We have NO Syzygy
data on disk. Every result is cached to disk, so a re-run costs no network.
⚠️ Be a good citizen: modest samples, a small delay, cache everything.

  pyrun diagnostics/_draw_oracle.py [ARM=v1|v2|lone_minor] [N=60] [CASES=a,b] [SEED=] [EDGE=0|1] [SHORT=12] [DELAY=0.25]
  (ARM=wrong_bishop: a bishop and rook pawns that cannot win, the defender with pawns; the mirror of eval_v2.cpp wrong_bishop_corner.)
  (ARM=lone_minor: SF11's one-directional generic rule over LM_SIGS -- a false positive is a win for the CAPPED side.)

Exit 0 = no LONG false positive in any case tested. Exit 1 = a rule discards a win beyond the horizon.
"""
import os, sys, json, time, random, urllib.request, urllib.error

for _a in sys.argv[1:]:
    if '=' in _a:
        _k, _v = _a.split('=', 1)
        os.environ[_k] = _v

THIS  = os.path.dirname(os.path.abspath(__file__))
N     = int(os.environ.get("N", "60"))
DELAY = float(os.environ.get("DELAY", "0.25"))
CASES = os.environ.get("CASES", "all")
# Tracked FIXTURE, not scratch: today's published false-positive numbers were measured through it, tablebase answers
# never change so it cannot go stale, and it spares ~1,900 queries to a free public API on any re-run.
CACHE = os.environ.get("CACHE", os.path.join(THIS, "ks_sets", "tablebase_labels_draw.json"))
SEED  = int(os.environ.get("SEED", "20260913"))
EDGE  = os.environ.get("EDGE", "0") == "1"
SHORT = int(os.environ.get("SHORT", "12"))   # plies; our search reaches d12 in ~1s
API   = "https://tablebase.lichess.ovh/standard?fen="

try:
    import chess
except ImportError:
    print("python-chess required"); sys.exit(2)


# ---------------------------------------------------------------- v1 helpers, mirrored exactly
def is_white_square(sq):
    # cpp_bitboard.cpp:1665 -- (file + rank) % 2 == 1
    return ((sq % 8) + (sq // 8)) % 2 == 1

def cheb(a, b):
    # cpp_bitboard.cpp:6530
    return max(abs(a % 8 - b % 8), abs(a // 8 - b // 8))

FILE_A = 0x0101010101010101
FILE_H = 0x8080808080808080


def v1_case(bd):
    """Return the NAME of the is_practically_drawn case that fires, or None.

    Mirrors cpp_bitboard.cpp:6769-6995 in order. Reads only what the C++ reads.
    """
    occ   = int(bd.occupied)
    kings = int(bd.kings)
    pawns = int(bd.pawns)
    kn    = int(bd.knights)
    bi    = int(bd.bishops)
    ro    = int(bd.rooks)
    w     = int(bd.occupied_co[chess.WHITE])
    b     = int(bd.occupied_co[chess.BLACK])
    nk    = occ & ~kings
    pc    = lambda x: bin(x).count("1")

    # 1. equal piece count, only bishops or only knights
    if pc(w) == pc(b):
        if nk == bi or nk == kn:
            return "eq_only_minor"
    # 2. lone bishop / lone knight vs bare king
    if pc(bi) == 1 and nk == bi:
        return "KBvK"
    if pc(kn) == 1 and nk == kn:
        return "KNvK"
    # 3. bare kings
    if nk == 0:
        return "KvK"
    # 4. K + lone rook pawn vs K (ENABLE_RP_KPK_DRAW, default true)
    if nk == pawns and pc(pawns) == 1 and ((pawns & FILE_A) or (pawns & FILE_H)):
        pw   = bool(pawns & w)
        psq  = (pawns & -pawns).bit_length() - 1
        promo = (56 if pw else 0) if (pawns & FILE_A) else (63 if pw else 7)
        wk = (kings & w); bk = (kings & b)
        wks = (wk & -wk).bit_length() - 1
        bks = (bk & -bk).bit_length() - 1
        atk, dfd = (wks, bks) if pw else (bks, wks)
        if cheb(dfd, promo) <= min(cheb(psq, promo), cheb(atk, promo)):
            return "rookpawn_KPvK"
    # 5. bishop + rook pawn, bishop on the wrong colour
    if nk == (bi | pawns) and pc(bi) == 1 and pc(pawns) == 1:
        if (pawns & FILE_A) or (pawns & FILE_H):
            pw = bool(pawns & w)
            bsq = (bi & -bi).bit_length() - 1
            psq = (pawns & -pawns).bit_length() - 1
            promo = (56 if pw else 0) if (pawns & FILE_A) else (63 if pw else 7)
            if is_white_square(bsq) != is_white_square(promo):
                wk = (kings & w); bk = (kings & b)
                wks = (wk & -wk).bit_length() - 1
                bks = (bk & -bk).bit_length() - 1
                atk, dfd = (wks, bks) if pw else (bks, wks)
                if cheb(dfd, promo) <= min(cheb(psq, promo), cheb(atk, promo)):
                    return "wrongB_rookpawn"
    # 6. R+B vs R   ☠️ REFUTED 2026-09-13
    if pc(nk) == 3 and pc(ro) == 2 and pc(bi) == 1:
        if (pc(ro & w) == 1 and pc(bi & w) == 1 and pc(ro & b) == 1 and pc(bi & b) == 0) or \
           (pc(ro & b) == 1 and pc(bi & b) == 1 and pc(ro & w) == 1 and pc(bi & w) == 0):
            return "RB_vs_R"
    # 7. R+N vs R   ☠️ REFUTED 2026-09-13
    if pc(nk) == 3 and pc(ro) == 2 and pc(kn) == 1:
        if (pc(ro & w) == 1 and pc(kn & w) == 1 and pc(ro & b) == 1 and pc(kn & b) == 0) or \
           (pc(ro & b) == 1 and pc(kn & b) == 1 and pc(ro & w) == 1 and pc(kn & w) == 0):
            return "RN_vs_R"
    # 8. bare rook vs bare minor
    if pc(nk) == 2 and pc(ro) == 1 and (pc(kn) == 1 or pc(bi) == 1):
        minor = kn | bi
        if bool(ro & w) != bool(minor & w):
            return "R_vs_minor"
    # 9. bishop vs lone pawn (rook file, wrong-colour bishop, opposition)
    if pc(nk) == 2 and pc(bi) == 1 and pc(pawns) == 1:
        if bool(bi & w) != bool(pawns & w):
            if (pawns & FILE_A) or (pawns & FILE_H):
                pw = bool(pawns & w)
                bsq = (bi & -bi).bit_length() - 1
                psq = (pawns & -pawns).bit_length() - 1
                promo = (56 if pw else 0) if (pawns & FILE_A) else (63 if pw else 7)
                if is_white_square(bsq) != is_white_square(promo):
                    wk = (kings & w); bk = (kings & b)
                    wks = (wk & -wk).bit_length() - 1
                    bks = (bk & -bk).bit_length() - 1
                    atk, dfd = (wks, bks) if pw else (bks, wks)
                    if cheb(dfd, promo) <= min(cheb(psq, promo), cheb(atk, promo)):
                        return "B_vs_P"
    # 10. knight vs lone pawn -- same shape (the C++ tail continues past :6978)
    if pc(nk) == 2 and pc(kn) == 1 and pc(pawns) == 1:
        if bool(kn & w) != bool(pawns & w):
            return "N_vs_P_maybe"   # ⚠️ approximate: the C++ adds distance guards past :6978
    return None


# ---------------------------------------------------------------- position generation
# (pieces for WHITE, pieces for BLACK) -- kings implied
SIGS = {
    "KBvK":            ([chess.BISHOP], []),
    "KNvK":            ([chess.KNIGHT], []),
    "eq_only_minor":   ([chess.BISHOP], [chess.BISHOP]),
    "eq_only_minor_N": ([chess.KNIGHT], [chess.KNIGHT]),
    "rookpawn_KPvK":   ([chess.PAWN], []),
    "wrongB_rookpawn": ([chess.BISHOP, chess.PAWN], []),
    "RB_vs_R":         ([chess.ROOK, chess.BISHOP], [chess.ROOK]),
    "RN_vs_R":         ([chess.ROOK, chess.KNIGHT], [chess.ROOK]),
    "R_vs_minor":      ([chess.ROOK], [chess.BISHOP]),
    "R_vs_minor_N":    ([chess.ROOK], [chess.KNIGHT]),
    "B_vs_P":          ([chess.BISHOP], [chess.PAWN]),
    "N_vs_P_maybe":    ([chess.KNIGHT], [chess.PAWN]),
    # 2026-09-13 candidates for v2, adopted from the references and checked here before any C++:
    # 2026-09-19, slice-4 tier-2b WIN-PRESERVATION suite (EMIT_EPD): one pawn UPSTREAM of the pawnless
    # class. K+R+P vs K+minor is normally WON; lose the pawn and it collapses into the ~74%-drawn ending
    # that v2 still scores at ~+1.5 pawns -- so the base arm has no incentive to keep the pawn.
    "RP_vs_minor":     ([chess.ROOK, chess.PAWN], [chess.BISHOP]),
    "RP_vs_minor_N":   ([chess.ROOK, chess.PAWN], [chess.KNIGHT]),
    # ☠️ THE TWO ABOVE MEASURED NOTHING -- 24/24 for BOTH arms at depths 2/4/6/10 (2026-09-19). The
    # mechanism was wrong: dropping your own pawn is a 1000 mp swing that BOTH arms price identically, so
    # the over-read never changes the ranking. It can only flip a choice when it is reachable by a
    # MATERIAL-GAINING move, so the gain and the misvaluation COMPOUND. Hence these: the defender's pawn
    # is en prise, RxP looks free, and it liquidates into the ~74%-drawn pawnless ending that arm A reads
    # at ~+1550 and arm B at ~+130. Arm A should take and throw the win; arm B should decline.
    "R_vs_minorP":     ([chess.ROOK], [chess.BISHOP, chess.PAWN]),
    "R_vs_minorP_N":   ([chess.ROOK], [chess.KNIGHT, chess.PAWN]),
    # ── 2026-09-19: the HEADROOM SCREEN. Six concepts in a row died move-null, every one built BEFORE it
    # was screened. These exist to ask the prior question across the endgame-conversion family at once:
    # WHERE DOES THE BASE ENGINE ACTUALLY THROW A TABLEBASE WIN? A class where it is already perfect has no
    # headroom for ANY eval term, so no term aimed there can pay -- which is precisely what retired tier-2b
    # (33/33 on its own target class). ★ Screen first, build second.
    "RP_vs_R":         ([chess.ROOK, chess.PAWN], [chess.ROOK]),        # the commonest real ending
    "Q_vs_R":          ([chess.QUEEN], [chess.ROOK]),
    "QP_vs_Q":         ([chess.QUEEN, chess.PAWN], [chess.QUEEN]),
    "BP_vs_B":         ([chess.BISHOP, chess.PAWN], [chess.BISHOP]),
    "NP_vs_N":         ([chess.KNIGHT, chess.PAWN], [chess.KNIGHT]),
    "PP_vs_P":         ([chess.PAWN, chess.PAWN], [chess.PAWN]),
    "RPP_vs_R":        ([chess.ROOK, chess.PAWN, chess.PAWN], [chess.ROOK]),
    "KBvKN":           ([chess.BISHOP], [chess.KNIGHT]),          # Weiss draws it; v2 misses it
    "KNNvK":           ([chess.KNIGHT, chess.KNIGHT], []),        # every reference draws it (SF named Endgame<KNNK> = VALUE_DRAW; Weiss)
    "sf_wrongB":       ([chess.BISHOP, chess.PAWN], []),          # SF KBPsK fortress form, not v1's race
}


def v2_case(bd):
    """Return the case name from eval_v2.cpp's `draw_class`, or None.

    ★ This is the NARROWED set: only the cases that measured clean. It must stay in lockstep with
    eval_v2.cpp -- if they diverge, this oracle is validating something we do not ship.
    ⚠️ Deliberately narrower than v1 in one more way: the `n_nk > 2` early-out drops KBBvKBB / KNNvKNN,
    which the sweep never generated. An unmeasured case fails toward forfeiting a draw, never toward
    discarding a win.
    """
    occ   = int(bd.occupied); kings = int(bd.kings); pawns = int(bd.pawns)
    kn    = int(bd.knights);  bi    = int(bd.bishops)
    w     = int(bd.occupied_co[chess.WHITE]); b = int(bd.occupied_co[chess.BLACK])
    nk    = occ & ~kings
    pc    = lambda x: bin(x).count("1")

    if nk == 0:
        return "KvK"
    n_nk = pc(nk)
    if n_nk > 2:
        return None
    n_b, n_n, n_p = pc(bi), pc(kn), pc(pawns)
    if n_b == 1 and nk == bi:
        return "KBvK"
    if n_n == 1 and nk == kn:
        return "KNvK"
    if pc(w) == pc(b) and (nk == bi or nk == kn):
        return "eq_only_minor"
    # --- 2026-09-13 reference-derived cases; NOW IN eval_v2.cpp draw_class (keep these in lockstep) ---
    # Added after passing this oracle: KBvKN 0/400, KNNvK 0/400, sf_wrongB 0/286 (uniform + EDGE=1, 2 seeds).
    # KB vs KN (Weiss draws it): one bishop, one knight, opposite sides, nothing else.
    if n_b == 1 and n_n == 1 and nk == (bi | kn) and bool(bi & w) != bool(kn & w):
        return "KBvKN"
    # KNN vs K: every reference draws it -- SF named Endgame<KNNK> returns VALUE_DRAW (overrides the 4/64
    # generic scale an earlier comment wrongly cited); Weiss TrivialDraw.
    if n_n == 2 and nk == kn and (kn & w) in (0, kn):
        return "KNNvK"
    # SF KBPsK fortress form (endgame.cpp:356): bishop + rook pawn on the same side, wrong-coloured
    # bishop, and the defending king ALREADY within one square of the queening corner. A static
    # fortress, not v1's race -- v1's race version measured 10% false positives.
    if n_b == 1 and n_p == 1 and nk == (bi | pawns) and bool(bi & w) == bool(pawns & w) \
            and ((pawns & FILE_A) or (pawns & FILE_H)):
        sw   = bool(pawns & w)
        psq_ = (pawns & -pawns).bit_length() - 1
        bsq_ = (bi & -bi).bit_length() - 1
        qsq  = (56 if sw else 0) + (psq_ % 8)
        dk   = kings & (b if sw else w)
        dks  = (dk & -dk).bit_length() - 1
        if is_white_square(bsq_) != is_white_square(qsq) and cheb(dks, qsq) <= 1:
            return "sf_wrongB"
    if n_p != 1:
        return None
    psq   = (pawns & -pawns).bit_length() - 1
    p_w   = bool(pawns & w)
    file_a = bool(pawns & FILE_A)
    if not file_a and not (pawns & FILE_H):
        return None
    promo = (56 if p_w else 0) if file_a else (63 if p_w else 7)
    wk = (kings & w); bk = (kings & b)
    wks = (wk & -wk).bit_length() - 1
    bks = (bk & -bk).bit_length() - 1
    atk, dfd = (wks, bks) if p_w else (bks, wks)
    # ☠️ TEMPO CORRECTION. v1 compares raw chebyshev distances and IGNORES whose move it is, which is a
    # measured 6.2% false-positive source on KPvK alone (e.g. 8/8/8/8/8/2k1K2P/8/8 w -- all three
    # distances are 5, so `defender <= min(...)` fires, and White WINS because White moves first).
    # If the attacking side is on move it effectively gains a tempo, so the defender needs one more.
    attacker_to_move = (p_w == (bd.turn == chess.WHITE))
    d_def = cheb(dfd, promo) + (1 if attacker_to_move else 0)
    holds = d_def <= min(cheb(psq, promo), cheb(atk, promo))
    if nk == pawns:
        return "rookpawn_KPvK" if holds else None
    if n_nk == 2 and n_b == 1 and bool(bi & w) != p_w:
        bsq = (bi & -bi).bit_length() - 1
        if is_white_square(bsq) != is_white_square(promo) and holds:
            return "B_vs_P"
    return None


# ---------------------------------------------------------------- ARM=lone_minor (2026-11-29)
# SF11's generic material rule (material.cpp:198-204): a side with NO pawns and less than a rook of
# non-pawn material -- a lone minor, or nothing -- gets SCALE_FACTOR_DRAW whenever it is the side ahead.
# Unlike the draw classes above it is ONE-DIRECTIONAL: it caps only that side, so the other side keeps its
# whole eval (the pawns can still queen). A false positive is therefore a tablebase WIN FOR THE CAPPED SIDE
# only; a win for the pawn side is not one. Why now: UI game 57 (11-29), where the engine traded into
# K+N vs K+P reading +1.88 and threw a won game (EVAL-V2-PARKED-REGISTER, "Lone minor against pawns").
# v2 already carries this condition as the winnability cap POT_V2_WIN_LONEMINOR (eval_v2.cpp win_scale_adjust:
# leader with no pawns, no rook or queen, at most one minor; built 10-09, knob 0, never tablebase-checked);
# lm_capped below mirrors it, so this mode is that cap's correctness check.
# The lone minor is listed first (WHITE in generation; the tablebase is colour-symmetric).
LM_SIGS = {
    "N_v_P":    ([chess.KNIGHT], [chess.PAWN]),
    "B_v_P":    ([chess.BISHOP], [chess.PAWN]),
    "N_v_PP":   ([chess.KNIGHT], [chess.PAWN] * 2),
    "B_v_PP":   ([chess.BISHOP], [chess.PAWN] * 2),
    "N_v_PPP":  ([chess.KNIGHT], [chess.PAWN] * 3),
    "B_v_PPP":  ([chess.BISHOP], [chess.PAWN] * 3),
    "N_v_PPPP": ([chess.KNIGHT], [chess.PAWN] * 4),
    "B_v_PPPP": ([chess.BISHOP], [chess.PAWN] * 4),
    "N_v_NP":   ([chess.KNIGHT], [chess.KNIGHT, chess.PAWN]),
    "N_v_BP":   ([chess.KNIGHT], [chess.BISHOP, chess.PAWN]),
    "B_v_NP":   ([chess.BISHOP], [chess.KNIGHT, chess.PAWN]),
    "B_v_BP":   ([chess.BISHOP], [chess.BISHOP, chess.PAWN]),
    "N_v_NPP":  ([chess.KNIGHT], [chess.KNIGHT] + [chess.PAWN] * 2),
    "N_v_BPP":  ([chess.KNIGHT], [chess.BISHOP] + [chess.PAWN] * 2),
    "B_v_NPP":  ([chess.BISHOP], [chess.KNIGHT] + [chess.PAWN] * 2),
    "B_v_BPP":  ([chess.BISHOP], [chess.BISHOP] + [chess.PAWN] * 2),
}


def lm_capped(bd):
    """Colours SF11's generic rule would cap: no pawns, no queen or rook, at most one minor."""
    out = []
    for c in (chess.WHITE, chess.BLACK):
        if bd.pieces_mask(chess.PAWN, c) or bd.pieces_mask(chess.QUEEN, c) or bd.pieces_mask(chess.ROOK, c):
            continue
        if bin(bd.pieces_mask(chess.KNIGHT, c) | bd.pieces_mask(chess.BISHOP, c)).count("1") <= 1:
            out.append(c)
    return out


def lone_minor_main(rng, wanted):
    """One-directional false positives of SF11's lone-minor rule, plus each class's composition.

    Gate (the owner's asymmetric rule): ZERO LONG false positives -- a capped side's tablebase win beyond
    SHORT plies, or with no DTM (7 pieces), which search could not find under a capped eval.
    ⚠️ Random placement over-samples loose pieces and runaway pawns ⇒ the class composition is the
    sampler's, not real games'; the false-positive COUNT and its DTMs are what this answers.
    """
    # EVAL_V2=1 adds v2's STATIC read from the capped side's view (pass V2_PRESET=shipped): on the tablebase
    # DRAWS, how often v2 calls the lone minor a pawn or more ahead -- the misread the rule would remove.
    # Static only: random placement leaves pieces en prise that a search would resolve, so read it as a
    # size, not as the engine's verdict.
    ai = None
    if os.environ.get("EVAL_V2") == "1":
        sys.path.insert(0, os.path.dirname(THIS))
        os.chdir(os.path.dirname(THIS))
        import ChessAI
        _seed = chess.Board()
        ai = ChessAI.ChessAI(None, None, _seed, _seed.turn) if hasattr(ChessAI, "ChessAI") \
            else ChessAI(None, None, _seed, _seed.turn)
    PAWN_MP = 1000
    print("ARM = lone_minor  (SF11 material.cpp:198 generic rule, one-directional)   EDGE = %s   SHORT = %d plies\n"
          % (EDGE, SHORT))
    print("  %-10s %5s   %8s %7s %8s %7s   %5s %5s%s" % (
        "class", "n", "cap wins", "draws", "pawn wins", "cursed", "short", "LONG",
        "   v2 on draws: mean / >=+1P" if ai else ""))
    total_long, longs, shorts = 0, [], []
    all_draw_reads = []
    for signame, (wp, bp) in LM_SIGS.items():
        if wanted and signame not in wanted:
            continue
        n = capw = draws = otherw = cursed = fs = fl = 0
        tries = 0
        draw_reads = []
        while n < N and tries < N * 80:
            tries += 1
            bd = random_position(wp, bp, rng)
            if bd is None:
                continue
            capped = lm_capped(bd)
            if not capped:
                continue
            n += 1
            cat, dtm = tb_lookup(bd.fen())
            if cat is None or cat == "bad-fen":
                n -= 1
                continue
            if cat in ("cursed-win", "blessed-loss"):
                cursed += 1
                continue
            if cat == "draw":
                draws += 1
                if ai is not None:
                    # ☠️ ChessAI.ev is BLACK's view (positive = Black better, whoever is to move): measured
                    # 11-29, White a queen up reads -10193 with either side to move. Negate for White's view.
                    v = -ai.ev(bd)
                    draw_reads.append(v if capped[0] == chess.WHITE else -v)
                continue
            winner = bd.turn if cat == "win" else (not bd.turn)
            if winner in capped:
                capw += 1
                if dtm is not None and dtm <= SHORT:
                    fs += 1; shorts.append((signame, dtm, bd.fen()))
                else:
                    fl += 1; longs.append((signame, dtm, bd.fen()))
            else:
                otherw += 1
        total_long += fl
        extra = ""
        if ai is not None and draw_reads:
            all_draw_reads += draw_reads
            extra = "   %+6.2f / %3d%%" % (sum(draw_reads) / len(draw_reads) / PAWN_MP,
                                          round(100.0 * sum(1 for x in draw_reads if x >= PAWN_MP) / len(draw_reads)))
        print("  %-10s %5d   %8d %7d %8d %7d   %5d %5d  %s%s" % (
            signame, n, capw, draws, otherw, cursed, fs, fl, "✅" if not fl else "☠️", extra))
    save_cache()
    print("\n(%d new tablebase queries; cache: %s)" % (_net[0], CACHE))
    if all_draw_reads:
        print("v2 static on all %d tablebase draws, lone-minor side's view: mean %+.2f pawns; %d%% read >= +1 pawn"
              % (len(all_draw_reads), sum(all_draw_reads) / len(all_draw_reads) / PAWN_MP,
                 round(100.0 * sum(1 for x in all_draw_reads if x >= PAWN_MP) / len(all_draw_reads))))
    if shorts:
        print("\nSHORT false positives (capped side mates within %d plies; search finds these under a zero):" % SHORT)
        for s, d, f in shorts[:12]:
            print("      %-10s dtm=%-3s %s" % (s, d, f))
    if longs:
        print("\n☠️ %d LONG false positives -- the capped side wins beyond the horizon (or DTM unknown):" % total_long)
        for s, d, f in longs[:20]:
            print("      %-10s dtm=%-4s %s" % (s, d, f))
        return 1
    print("\n✅ No LONG false positives in any class tested.")
    return 0


# Corners and their edge-adjacent squares -- where boxed-king forced mates live.
EDGE_SQ = [0, 1, 8, 9, 7, 6, 15, 14, 56, 57, 48, 49, 63, 62, 55, 54]


# ---------------------------------------------------------------- ARM=wrong_bishop (2027-01-01)
# POT_V2_WIN_WRONGB caps the side with the bishop only, so a false positive is a tablebase win for THAT side. Positions are made where
# the rule speaks (White has the bishop; the board is colour-symmetric), and apart from them the ones its last condition leaves out
# (a defender's pawn on the next file ahead of the rook pawn), where SF11's KBPsK still says draw.
def wrong_bishop_position(rng, own, theirs):
    """A legal position with White's K + B + `own` rook pawns on one file against K + `theirs` pawns, Black's king at the corner."""
    for _ in range(4000):
        file_a = rng.random() < 0.5
        corner = chess.A8 if file_a else chess.H8
        bd = chess.Board(None)
        taken = set()

        def put(sq, piece, colour):
            if sq in taken:
                return False
            taken.add(sq)
            bd.set_piece_at(sq, chess.Piece(piece, colour))
            return True

        ok = put(rng.choice([q for q in chess.SQUARES if cheb(q, corner) <= 1]), chess.KING, chess.BLACK)
        ok = ok and put(rng.randrange(64), chess.KING, chess.WHITE)
        ok = ok and put(rng.choice([q for q in chess.SQUARES if is_white_square(q) != is_white_square(corner)]), chess.BISHOP, chess.WHITE)
        for _i in range(own):
            ok = ok and put(chess.square(0 if file_a else 7, rng.randrange(1, 7)), chess.PAWN, chess.WHITE)
        for _i in range(theirs):
            ok = ok and put(chess.square(rng.randrange(8), rng.randrange(1, 7)), chess.PAWN, chess.BLACK)
        bd.turn = rng.random() < 0.5
        if ok and bd.is_valid() and not bd.is_game_over():
            return bd, file_a
    return None, None


def wrong_bishop_left_out(bd, file_a):
    rear = min(chess.square_rank(q) for q in bd.pieces(chess.PAWN, chess.WHITE))
    return any(chess.square_file(q) == (1 if file_a else 6) and chess.square_rank(q) > rear for q in bd.pieces(chess.PAWN, chess.BLACK))


def wrong_bishop_main(rng):
    print("ARM = wrong_bishop   SHORT = %d plies\n" % SHORT)
    print("  %-10s %-34s %5s %9s %6s %9s" % ("class", "", "n", "bishop wins", "draws", "pawns win"))
    bad = []
    for name, own, theirs in (("BP_v_P", 1, 1), ("BP_v_PP", 1, 2), ("BP_v_PPP", 1, 3), ("BPP_v_P", 2, 1), ("BPP_v_PP", 2, 2)):
        for left_out in (False, True):
            n = win = draw = lost = 0
            want = N if not left_out else N // 3
            while n < want:
                bd, file_a = wrong_bishop_position(rng, own, theirs)
                if bd is None:
                    break
                if wrong_bishop_left_out(bd, file_a) != left_out:
                    continue
                cat, dtm = tb_lookup(bd.fen())
                if cat is None or cat == "bad-fen":
                    continue
                n += 1
                if cat in ("win", "loss") and (cat == "win") == (bd.turn == chess.WHITE):
                    win += 1
                    if not left_out:
                        bad.append((name, dtm, bd.fen()))
                elif cat in ("win", "loss"):
                    lost += 1
                else:
                    draw += 1
            print("  %-10s %-34s %5d %9d %6d %9d" % (name, "left out (SF11 calls it a draw)" if left_out else "the rule says draw", n, win, draw, lost), flush=True)
    save_cache()
    print("\n(%d new tablebase queries; cache: %s)" % (_net[0], CACHE))
    for x in bad[:20]:
        print("  the rule is wrong: %-10s dtm=%-4s %s" % x)
    longs = [x for x in bad if x[1] is None or abs(x[1]) > SHORT]
    print("%d wins among the rule's draws, %d of them beyond the horizon" % (len(bad), len(longs)))
    return 1 if longs else 0


def random_position(wp, bp, rng):
    """Place kings + the given pieces; return a legal Board or None.

    With EDGE=1 one king (either colour, at random) is forced onto a corner or corner-adjacent square.
    """
    bd = chess.Board.empty()
    n_extra = len(wp) + len(bp)
    if EDGE:
        boxed_white = rng.random() < 0.5
        ksq = rng.choice(EDGE_SQ)
        rest = [s for s in range(64) if s != ksq]
        others = rng.sample(rest, 1 + n_extra)
        wk, bk = (ksq, others[0]) if boxed_white else (others[0], ksq)
        squares = [wk, bk] + others[1:]
    else:
        squares = rng.sample(range(64), 2 + n_extra)
        wk, bk = squares[0], squares[1]
    if cheb(wk, bk) <= 1:
        return None
    bd.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    bd.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
    i = 2
    for pt in wp:
        sq = squares[i]; i += 1
        if pt == chess.PAWN and not (8 <= sq < 56):
            return None
        bd.set_piece_at(sq, chess.Piece(pt, chess.WHITE))
    for pt in bp:
        sq = squares[i]; i += 1
        if pt == chess.PAWN and not (8 <= sq < 56):
            return None
        bd.set_piece_at(sq, chess.Piece(pt, chess.BLACK))
    bd.turn = rng.choice([chess.WHITE, chess.BLACK])
    if not bd.is_valid():
        return None
    if bd.is_game_over():
        return None
    return bd


# ---------------------------------------------------------------- tablebase, cached
_cache = {}
if os.path.exists(CACHE):
    try:
        _cache = json.load(open(CACHE))
    except Exception:
        _cache = {}
_net = [0]


def tb_lookup(fen):
    """Return (category, |dtm| or None). Legacy cache entries stored only the category; a decisive one
    is re-queried once so its DTM is known, because DTM is what the gate is decided on."""
    hit = _cache.get(fen)
    if isinstance(hit, dict):
        # ⚠️ A DECISIVE entry carrying NO DTM is not final (2026-09-19). The gate is decided on DTM, and
        # entries written before the dtm field was captured stored {"c": "win", "m": None} -- which this
        # branch then returned forever, so those positions could never be split SHORT vs LONG. Fall through
        # and re-query them ONCE, exactly the self-heal the legacy-string branch below already performs.
        # Found via the 33 cached K+R-vs-K+minor wins, every one of which had m=None.
        if not (hit.get("c") in ("win", "loss") and hit.get("m") is None):
            return hit.get("c"), hit.get("m")
    elif isinstance(hit, str) and hit not in ("win", "loss"):
        return hit, None
    url = API + fen.replace(" ", "_")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                data = json.load(r)
            cat = data.get("category")
            dtm = data.get("dtm")
            m = abs(dtm) if isinstance(dtm, int) else None
            _cache[fen] = {"c": cat, "m": m}
            _net[0] += 1
            time.sleep(DELAY)
            return cat, m
        except urllib.error.HTTPError as e:
            if e.code == 400:
                _cache[fen] = {"c": "bad-fen", "m": None}
                return "bad-fen", None
            time.sleep(1.0 + attempt)
        except Exception:
            time.sleep(1.0 + attempt)
    return None, None


def tb_moves(fen):
    """Return {uci: category} for EVERY legal move, already flipped to the MOVER'S perspective.

    ☠️ SIGN TRAP -- verified empirically before this was written (2026-09-19). The API reports each move's
    `category` from the point of view of whoever is to move AFTER it, i.e. our OPPONENT. A move that KEEPS
    OUR WIN therefore comes back as "loss". Confirmed on `8/8/8/8/1k6/8/P1K5/R7 w` (position "win", all 15
    winning moves listed as "loss"). This inverts ONCE, here, so no caller has to remember it -- the same
    discipline that stopped `imbalance_white/black` from looking like the biggest defect in the symmetry gate.
    ⚠️ The existing cache CANNOT supply these: `tb_lookup` stored only {c, m} and discarded `moves[]`, so a
    position labelled before today still needs one query to acquire them. Cached under a separate key.
    """
    FLIP = {"win": "loss", "loss": "win", "cursed-win": "blessed-loss", "blessed-loss": "cursed-win"}
    hit = _cache.get(fen)
    if isinstance(hit, dict) and isinstance(hit.get("mv"), dict):
        return hit["mv"]
    url = API + fen.replace(" ", "_")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                data = json.load(r)
            mv = {}
            for m in data.get("moves", []):
                c = m.get("category")
                mv[m.get("uci")] = FLIP.get(c, c)          # -> OUR perspective
            ent = hit if isinstance(hit, dict) else {}
            ent.update({"c": data.get("category"),
                        "m": abs(data["dtm"]) if isinstance(data.get("dtm"), int) else ent.get("m"),
                        "mv": mv})
            _cache[fen] = ent
            _net[0] += 1
            time.sleep(DELAY)
            return mv
        except urllib.error.HTTPError as e:
            if e.code == 400:
                _cache[fen] = {"c": "bad-fen", "m": None, "mv": {}}
                return {}
            time.sleep(1.0 + attempt)
        except Exception:
            time.sleep(1.0 + attempt)
    return {}


def emit_epd(out, cases, per_case):
    """★★ Build a WIN-PRESERVATION suite: tablebase-won positions where the engine CAN still go wrong.

    WHY (2026-09-19). Tier-2b's defect is an OVER-READ: v2 scores pawnless K+R vs K+minor at ~+1.5 pawns
    when it is ~74% drawn, so the strong side is INDIFFERENT to losing its last pawn -- dropping it barely
    changes the score. Seed K+R+P vs K+minor, ask each arm for a move at fixed depth, and let the tablebase
    say whether that move still holds the win.
    ★ Emitted as a WAC-style EPD because `tactical_test.py`'s `load_epd` already parses `bm` as a SET and
    scores `solved = chosen in set` -- which IS "did the move preserve the win?". No new scoring code.
    ☠️ NON-VACUITY FILTER, and it is the whole reason this is not a free pass: a position where EVERY legal
    move preserves the win cannot be failed. The very first position sampled while building this had 15/15
    winning moves. Only positions with at least one WIN-PRESERVING and one WIN-THROWING move are emitted.
    ★ The suite also carries its OWN NULL: `c0` records preserving/total per position, so the expected score
    of a RANDOM legal mover is computable. Compare arms against that, not against 0.

      pyrun diagnostics/_draw_oracle.py EMIT_EPD=suites/t2b_winpres.epd CASES=RP_vs_minor,RP_vs_minor_N N=60
    """
    if not os.path.isabs(out):
        out = os.path.join(THIS, out)
    rng = random.Random(SEED)
    wanted = [c for c in (cases.split(",") if cases != "all" else sorted(SIGS)) if c in SIGS]
    lines, stats = [], {"gen": 0, "not_win": 0, "unspoilable": 0, "kept": 0}
    frac = []
    for signame in wanted:
        wp, bp = SIGS[signame]
        kept = tries = 0
        while kept < per_case and tries < per_case * 120:
            tries += 1
            strong_white = (tries % 2 == 0)
            bd = random_position(wp, bp, rng) if strong_white else random_position(bp, wp, rng)
            if bd is None:
                continue
            # The STRONG side must be to move: it is the one that can throw the win.
            bd.turn = chess.WHITE if strong_white else chess.BLACK
            if not bd.is_valid() or bd.is_game_over():
                continue
            stats["gen"] += 1
            # ⚠️ tb_moves FIRST, not tb_lookup: one API response carries the position category AND every
            # move's, so asking tb_lookup first would pay two queries for the same FEN. The category is
            # read back out of the cache entry tb_moves just wrote.
            mv = tb_moves(bd.fen())
            if not mv:
                continue
            if (_cache.get(bd.fen()) or {}).get("c") != "win":
                stats["not_win"] += 1
                continue
            keep = [u for u, c in mv.items() if c == "win"]
            drop = [u for u, c in mv.items() if c != "win"]
            if not keep or not drop:
                stats["unspoilable"] += 1
                continue
            moves = []
            for u in keep:
                try:
                    moves.append(chess.Move.from_uci(u))
                except Exception:
                    pass
            if not moves:
                continue
            stats["kept"] += 1
            kept += 1
            frac.append(len(keep) / float(len(mv)))
            # ☠️ EPD IS NOT FEN -- it has FOUR fields and no move counters. Hand-formatting with
            # board.fen() made `set_epd` try to read the halfmove counter "0" as an opcode, every line
            # was rejected, and the suite loaded as ZERO positions -- which surfaced as a perfectly
            # plausible "Solved 0/0" rather than an error (2026-09-19). Let python-chess format it.
            lines.append(bd.epd(bm=moves, id="t2b_wp.%s.%03d" % (signame, kept),
                                c0="%d/%d" % (len(keep), len(mv))))
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote %s\n  %d positions from %d generated" % (out, len(lines), stats["gen"]))
    print("  rejected: %d not a TB win, %d unspoilable (every legal move keeps the win)"
          % (stats["not_win"], stats["unspoilable"]))
    if frac:
        frac.sort()
        rand = sum(frac) / len(frac)
        print("  ★ RANDOM-MOVER NULL = %.1f%% (mean winning-move fraction; median %.1f%%, easiest %.1f%%,"
              " hardest %.1f%%)" % (100 * rand, 100 * frac[len(frac) // 2], 100 * frac[-1], 100 * frac[0]))
        print("    ⇒ an arm scoring near that is choosing no better than chance; read BOTH arms against it.")
    print("\n(%d new tablebase queries; cache: %s)" % (_net[0], CACHE))
    save_cache()
    return 0


def save_cache():
    try:
        json.dump(_cache, open(CACHE, "w"))
    except Exception as e:
        sys.stderr.write("cache save failed: %s\n" % e)


# ---------------------------------------------------------------- main
def mat_sig(fen):
    """K+R vs K+N style signature, strong side first, for grouping a labelled class."""
    c = {}
    for ch in fen.split()[0]:
        if ch.isalpha():
            c[ch] = c.get(ch, 0) + 1
    order = "KQRBNP"
    w = "".join(p * c.get(p, 0) for p in order)
    b = "".join(p * c.get(p.lower(), 0) for p in order)
    return "%s v %s" % (w, b) if w >= b else "%s v %s" % (b, w)


def label_fen_file(path, limit, cached_only):
    """★ CLASS GROUND TRUTH: label an explicit FEN list, independent of whether any draw rule fires.

    WHY THIS EXISTS (2026-09-19). The false-positive mode below only ever labels positions where a
    CLASSIFIER FIRES, so it cannot answer the question a technique VALUE has to answer: *how often is this
    material class actually won, and is the win inside the search horizon?* Slice-4 tier-2b returns a
    push-to-edge gradient for pawnless K+R vs K+minor, and whether its WON-case gradient earns anything
    depends entirely on DTM -- a win in <= SHORT plies is found by search regardless of the leaf eval.
    Reuses this file's cache, delay, schema and SHORT threshold; adds no new tool and no new ground truth.
    ⚠️ Good-citizen caps: LIMIT bounds NEW queries; CACHED_ONLY=1 adds none (it still refreshes a decisive
    entry missing its DTM, which is exactly what the tb_lookup self-heal is for).

      pyrun diagnostics/_draw_oracle.py FENS=ks_sets/t2b_corpus.csv [LIMIT=200] [CACHED_ONLY=1]
    """
    import csv as _csv
    if not os.path.isabs(path):
        path = os.path.join(THIS, path)
    fens = [r["fen"] for r in _csv.DictReader(open(path, newline="")) if r.get("fen")]
    print("CLASS GROUND TRUTH -- %s" % path)
    print("  %d FENs; SHORT = %d plies; LIMIT %d new queries; CACHED_ONLY = %s\n"
          % (len(fens), SHORT, limit, cached_only))

    groups, new = {}, 0
    for fen in fens:
        known = fen in _cache
        if cached_only and not known:
            continue
        if not known:
            if new >= limit:
                continue
            new += 1
        cat, dtm = tb_lookup(fen)
        g = groups.setdefault(mat_sig(fen), {"n": 0, "win": 0, "draw": 0, "cursed": 0,
                                             "short": 0, "long": 0, "nodtm": 0})
        g["n"] += 1
        if cat in ("win", "loss"):
            g["win"] += 1
            if dtm is None:
                g["nodtm"] += 1
            elif dtm <= SHORT:
                g["short"] += 1
            else:
                g["long"] += 1
        elif cat in ("cursed-win", "blessed-loss"):
            g["cursed"] += 1
        else:
            g["draw"] += 1
    save_cache()

    print("  %-16s %6s %7s %7s   %7s %7s %7s" % ("class", "n", "decisive", "drawn", "<=SHORT", ">SHORT", "no dtm"))
    for k in sorted(groups):
        g = groups[k]
        print("  %-16s %6d %6d%% %6d%%   %7d %7d %7d" % (
            k, g["n"], round(100.0 * g["win"] / max(1, g["n"])),
            round(100.0 * (g["draw"] + g["cursed"]) / max(1, g["n"])),
            g["short"], g["long"], g["nodtm"]))
    tot_long = sum(g["long"] for g in groups.values())
    tot_dec = sum(g["win"] for g in groups.values())
    print("\n  ★ %d of %d decisive positions are won BEYOND %d plies (%.0f%%) -- those are the ones a leaf"
          % (tot_long, tot_dec, SHORT, 100.0 * tot_long / max(1, tot_dec)))
    print("    eval gradient could help with; the rest search finds on its own.")
    print("\n(%d new tablebase queries; cache: %s)" % (_net[0], CACHE))
    return 0


def emit_corpus(out, cases, per_case):
    """★ Write an IN-CLASS corpus for a material signature, so a detector gate is not vacuous.

    WHY (2026-09-19). Slice-4 tier-2b's colour-symmetry gate read a clean 0/4000 on a corpus holding ONE
    in-class position out of 23,113 -- and no corpus in `ks_sets/` holds more than 9. A gate on a material
    class needs a corpus BUILT for that class; general positions cannot supply one at any size.
    ⚠️ Output is .gitignored (generated data), so this is how it is reproduced -- keep it deterministic.

      pyrun diagnostics/_draw_oracle.py EMIT=ks_sets/t2b_corpus.csv CASES=R_vs_minor,R_vs_minor_N N=150
    """
    import csv as _csv
    if not os.path.isabs(out):
        out = os.path.join(THIS, out)
    rng = random.Random(SEED)
    wanted = set(cases.split(",")) if cases != "all" else set(SIGS)
    seen, rows = set(), []
    # Anything this class already has tablebase labels for comes first: free ground truth, no queries.
    for fen in _cache:
        if any(mat_sig(fen) == mat_sig_of(sig) for sig in wanted if sig in SIGS) and fen not in seen:
            seen.add(fen); rows.append((fen, "cached"))
    global EDGE
    keep = EDGE
    for edge in (False, True):                       # uniform AND corner-biased; both colours strong
        EDGE = edge
        for signame in sorted(wanted):
            wp, bp = SIGS[signame]
            for a, b in ((wp, bp), (bp, wp)):
                got, tries = 0, 0
                while got < per_case and tries < per_case * 300:
                    tries += 1
                    bd = random_position(a, b, rng)
                    if bd is None:
                        continue
                    f = bd.fen()
                    if f in seen:
                        continue
                    seen.add(f); rows.append((f, "edge" if edge else "uniform")); got += 1
    EDGE = keep
    with open(out, "w", newline="") as fh:
        w = _csv.writer(fh); w.writerow(["fen", "source"]); w.writerows(rows)
    print("wrote %s\n  %d positions, %d classes: %s" % (out, len(rows), len(wanted), ", ".join(sorted(wanted))))
    return 0


def mat_sig_of(signame):
    """mat_sig() of a SIGS entry, for matching cached FENs to a requested class."""
    wp, bp = SIGS[signame]
    sym = {chess.PAWN: "P", chess.KNIGHT: "N", chess.BISHOP: "B", chess.ROOK: "R", chess.QUEEN: "Q"}
    order = "KQRBNP"
    w = "K" + "".join(sym[p] for p in wp)
    b = "K" + "".join(sym[p] for p in bp)
    w = "".join(c * w.count(c) for c in order if c in w)
    b = "".join(c * b.count(c) for c in order if c in b)
    return "%s v %s" % (w, b) if w >= b else "%s v %s" % (b, w)


def main():
    emit_ep = os.environ.get("EMIT_EPD", "")
    if emit_ep:
        return emit_epd(emit_ep, CASES, N)

    emit = os.environ.get("EMIT", "")
    if emit:
        return emit_corpus(emit, CASES, N)

    fen_file = os.environ.get("FENS", "")
    if fen_file:
        return label_fen_file(fen_file, int(os.environ.get("LIMIT", "200")),
                              os.environ.get("CACHED_ONLY", "0") == "1")

    rng = random.Random(SEED)
    wanted = None if CASES == "all" else set(CASES.split(","))
    which = os.environ.get("ARM", "v1")
    if which == "lone_minor":
        return lone_minor_main(rng, wanted)
    if which == "wrong_bishop":
        return wrong_bishop_main(rng)
    classifier = v2_case if which == "v2" else v1_case
    print("ARM = %s  (%s)   EDGE = %s   SHORT = %d plies\n" % (
        which, "eval_v2.cpp draw_class -- the NARROWED set" if which == "v2"
        else "v1 is_practically_drawn -- all ten cases", EDGE, SHORT))

    # category is from the SIDE TO MOVE's view. A false positive = decisive for EITHER side.
    # cursed-win / blessed-loss are 50-move-rule draws: theoretically won, practically drawn -- counted apart.
    DECISIVE = {"win", "loss"}
    CURSED   = {"cursed-win", "blessed-loss"}

    results = {}
    print("DRAW CLASSIFIER ORACLE -- vs Lichess 7-piece tablebase")
    print("gate: ZERO LONG false positives (a flagged-drawn position won beyond %d plies)\n" % SHORT)
    print("  %-18s %7s  %6s %6s %6s" % ("case", "flagged", "FP", "short", "LONG"))

    for signame, (wp, bp) in SIGS.items():
        if wanted and signame not in wanted:
            continue
        fp_short, fp_long, cursed = [], [], 0
        tested = tries = 0
        while tested < N and tries < N * 80:
            tries += 1
            bd = random_position(wp, bp, rng)
            if bd is None:
                continue
            case = classifier(bd)
            if case is None:
                continue
            tested += 1
            cat, dtm = tb_lookup(bd.fen())
            if cat in DECISIVE:
                if dtm is not None and dtm <= SHORT:
                    fp_short.append((bd.fen(), cat, case, dtm))
                else:
                    fp_long.append((bd.fen(), cat, case, dtm))
            elif cat in CURSED:
                cursed += 1
        results[signame] = (tested, fp_short, fp_long, cursed)
        mark = "✅" if not fp_long else "☠️"
        print("  %-18s %7d  %6d %6d %6d  %s%s" % (
            signame, tested, len(fp_short) + len(fp_long), len(fp_short), len(fp_long), mark,
            "   (cursed %d)" % cursed if cursed else ""))

    save_cache()
    print("\n(%d new tablebase queries; cache: %s)" % (_net[0], CACHE))

    any_short = any(r[1] for r in results.values())
    if any_short:
        print("\nSHORT false positives -- won, but within the horizon, so search finds the mate itself:")
        for signame, (tested, fs, fl, cu) in results.items():
            for fen, cat, case, dtm in fs[:4]:
                print("      %-18s %-5s dtm=%-3s %s" % (signame, cat, dtm, fen))

    total_long = sum(len(r[2]) for r in results.values())
    if total_long:
        print("\n☠️ %d LONG FALSE POSITIVES -- the rule discards a win search cannot see:" % total_long)
        for signame, (tested, fs, fl, cu) in results.items():
            if not fl:
                continue
            print("\n  %s -- %d/%d = %.1f%% of flagged positions" % (
                signame, len(fl), tested, 100.0 * len(fl) / max(1, tested)))
            for fen, cat, case, dtm in fl[:5]:
                print("      %-5s dtm=%-4s case=%-16s %s" % (cat, dtm, case, fen))
        print("\n★ Under the owner's asymmetric rule these cases CANNOT stay in a binary detector.")
        return 1

    print("\n✅ No LONG false positives in any case tested.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
