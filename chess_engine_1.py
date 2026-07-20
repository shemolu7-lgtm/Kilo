"""
Advanced Python Chess Engine (Optimized & Feature-Rich)
======================================================
Optimizations implemented:
 1. High-Performance Transposition Table (O(1) list with collision checking and replace-by-depth eviction)
 2. Mate Score Distance Correction (Critical chess engine bugfix for mate search loops)
 3. Bitboard-Accelerated Static Evaluation (Pre-computed PASSED_PAWN_MASK, ADJACENT_FILE_MASKS, FILE_MASKS)
 4. Native Push/Pop SEE Implementation (Avoids extremely slow board copies)
 5. Configurable Engine Toggles (For NMP, LMR, Futility, RFP, TT, Aspiration via UCI options)
 6. Structured Evaluation Export (JSON output for visual dashboard analysis)
 7. Polyglot Opening Book Support
"""

from __future__ import annotations

import sys
import time
import math
import os
import json
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict

import chess
import chess.polyglot
import numpy as np

# ---------------------------------------------------------------------------
# Constants & Engine Settings
# ---------------------------------------------------------------------------
MATE = 32000
MATE_IN_MAX = MATE - 256
INF = 10**9
MAX_PLY = 128

OPTIONS = {
    "NullMovePruning": True,
    "LateMoveReductions": True,
    "FutilityPruning": True,
    "ReverseFutilityPruning": True,
    "AspirationWindows": True,
    "UseTT": True,
    "UseBook": True,
}

# Piece values (midgame, endgame) in centipawns
PIECE_VALUES_MG = {
    chess.PAWN:   100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK:   500,
    chess.QUEEN:  900,
    chess.KING:     0,
}
PIECE_VALUES_EG = {
    chess.PAWN:   120,
    chess.KNIGHT: 290,
    chess.BISHOP: 310,
    chess.ROOK:   530,
    chess.QUEEN:  950,
    chess.KING:     0,
}

SEE_VALUES = {
    chess.PAWN:   100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK:   500,
    chess.QUEEN:  900,
    chess.KING: 10000,
}

# ---------------------------------------------------------------------------
# PeSTO Piece-Square Tables (midgame & endgame)
# ---------------------------------------------------------------------------
# fmt: off
_PST_PAWN_MG = np.array([
     0,   0,   0,   0,   0,   0,   0,   0,
    50,  50,  50,  50,  50,  50,  50,  50,
    10,  10,  20,  30,  30,  20,  10,  10,
     5,   5,  10,  25,  25,  10,   5,   5,
     0,   0,   0,  20,  20,   0,   0,   0,
     5,  -5, -10,   0,   0, -10,  -5,   5,
     5,  10,  10, -20, -20,  10,  10,   5,
     0,   0,   0,   0,   0,   0,   0,   0,
], dtype=np.int16)

_PST_KNIGHT_MG = np.array([
   -50, -40, -30, -30, -30, -30, -40, -50,
   -40, -20,   0,   0,   0,   0, -20, -40,
   -30,   0,  10,  15,  15,  10,   0, -30,
   -30,   5,  15,  20,  20,  15,   5, -30,
   -30,   0,  15,  20,  20,  15,   0, -30,
   -30,   5,  10,  15,  15,  10,   5, -30,
   -40, -20,   0,   5,   5,   0, -20, -40,
   -50, -40, -30, -30, -30, -30, -40, -50,
], dtype=np.int16)

_PST_BISHOP_MG = np.array([
   -20, -10, -10, -10, -10, -10, -10, -20,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -10,   0,   5,  10,  10,   5,   0, -10,
   -10,   5,   5,  10,  10,   5,   5, -10,
   -10,   0,  10,  10,  10,  10,   0, -10,
   -10,  10,  10,  10,  10,  10,  10, -10,
   -10,   5,   0,   0,   0,   0,   5, -10,
   -20, -10, -10, -10, -10, -10, -10, -20,
], dtype=np.int16)

_PST_ROOK_MG = np.array([
     0,   0,   0,   0,   0,   0,   0,   0,
     5,  10,  10,  10,  10,  10,  10,   5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
     0,   0,   0,   5,   5,   0,   0,   0,
], dtype=np.int16)

_PST_QUEEN_MG = np.array([
   -20, -10, -10,  -5,  -5, -10, -10, -20,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -10,   0,   5,   5,   5,   5,   0, -10,
    -5,   0,   5,   5,   5,   5,   0,  -5,
     0,   0,   5,   5,   5,   5,   0,  -5,
   -10,   5,   5,   5,   5,   5,   0, -10,
   -10,   0,   5,   0,   0,   0,   0, -10,
   -20, -10, -10,  -5,  -5, -10, -10, -20,
], dtype=np.int16)

_PST_KING_MG = np.array([
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -20, -30, -30, -40, -40, -30, -30, -20,
   -10, -20, -20, -20, -20, -20, -20, -10,
    20,  20,   0,   0,   0,   0,  20,  20,
    20,  30,  10,   0,   0,  10,  30,  20,
], dtype=np.int16)

_PST_PAWN_EG = np.array([
     0,   0,   0,   0,   0,   0,   0,   0,
    80,  80,  80,  80,  80,  80,  80,  80,
    50,  50,  50,  50,  50,  50,  50,  50,
    30,  30,  30,  30,  30,  30,  30,  30,
    20,  20,  20,  20,  20,  20,  20,  20,
    10,  10,  10,  10,  10,  10,  10,  10,
     5,   5,   5,   5,   5,   5,   5,   5,
     0,   0,   0,   0,   0,   0,   0,   0,
], dtype=np.int16)

_PST_KNIGHT_EG = np.array([
   -50, -40, -30, -30, -30, -30, -40, -50,
   -40, -20,   0,   0,   0,   0, -20, -40,
   -30,   0,  10,  15,  15,  10,   0, -30,
   -30,   5,  15,  20,  20,  15,   5, -30,
   -30,   0,  15,  20,  20,  15,   0, -30,
   -30,   5,  10,  15,  15,  10,   5, -30,
   -40, -20,   0,   5,   5,   0, -20, -40,
   -50, -40, -30, -30, -30, -30, -40, -50,
], dtype=np.int16)

_PST_BISHOP_EG = np.array([
   -20, -10, -10, -10, -10, -10, -10, -20,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -10,   0,   5,  10,  10,   5,   0, -10,
   -10,   5,   5,  10,  10,   5,   5, -10,
   -10,   0,  10,  10,  10,  10,   0, -10,
   -10,  10,  10,  10,  10,  10,  10, -10,
   -10,   5,   0,   0,   0,   0,   5, -10,
   -20, -10, -10, -10, -10, -10, -10, -20,
], dtype=np.int16)

_PST_ROOK_EG = np.array([
     0,   0,   0,   0,   0,   0,   0,   0,
     5,  10,  10,  10,  10,  10,  10,   5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
     0,   0,   0,   5,   5,   0,   0,   0,
], dtype=np.int16)

_PST_QUEEN_EG = np.array([
   -20, -10, -10,  -5,  -5, -10, -10, -20,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -10,   0,   5,   5,   5,   5,   0, -10,
    -5,   0,   5,   5,   5,   5,   0,  -5,
     0,   0,   5,   5,   5,   5,   0,  -5,
   -10,   5,   5,   5,   5,   5,   0, -10,
   -10,   0,   5,   0,   0,   0,   0, -10,
   -20, -10, -10,  -5,  -5, -10, -10, -20,
], dtype=np.int16)

_PST_KING_EG = np.array([
   -50, -40, -30, -20, -20, -30, -40, -50,
   -30, -20, -10,   0,   0, -10, -20, -30,
   -30, -10,  20,  30,  30,  20, -10, -30,
   -30, -10,  30,  40,  40,  30, -10, -30,
   -30, -10,  30,  40,  40,  30, -10, -30,
   -30, -10,  20,  30,  30,  20, -10, -30,
   -30, -30,   0,   0,   0,   0, -30, -30,
   -50, -30, -30, -30, -30, -30, -30, -50,
], dtype=np.int16)
# fmt: on


def _mirror_for_black(pst: np.ndarray) -> np.ndarray:
    return pst.reshape(8, 8)[::-1].reshape(64)


PST_MG = {
    (chess.WHITE, chess.PAWN):   _PST_PAWN_MG,
    (chess.WHITE, chess.KNIGHT): _PST_KNIGHT_MG,
    (chess.WHITE, chess.BISHOP): _PST_BISHOP_MG,
    (chess.WHITE, chess.ROOK):   _PST_ROOK_MG,
    (chess.WHITE, chess.QUEEN):  _PST_QUEEN_MG,
    (chess.WHITE, chess.KING):   _PST_KING_MG,
    (chess.BLACK, chess.PAWN):   _mirror_for_black(_PST_PAWN_MG),
    (chess.BLACK, chess.KNIGHT): _mirror_for_black(_PST_KNIGHT_MG),
    (chess.BLACK, chess.BISHOP): _mirror_for_black(_PST_BISHOP_MG),
    (chess.BLACK, chess.ROOK):   _mirror_for_black(_PST_ROOK_MG),
    (chess.BLACK, chess.QUEEN):  _mirror_for_black(_PST_QUEEN_MG),
    (chess.BLACK, chess.KING):   _mirror_for_black(_PST_KING_MG),
}
PST_EG = {
    (chess.WHITE, chess.PAWN):   _PST_PAWN_EG,
    (chess.WHITE, chess.KNIGHT): _PST_KNIGHT_EG,
    (chess.WHITE, chess.BISHOP): _PST_BISHOP_EG,
    (chess.WHITE, chess.ROOK):   _PST_ROOK_EG,
    (chess.WHITE, chess.QUEEN):  _PST_QUEEN_EG,
    (chess.WHITE, chess.KING):   _PST_KING_EG,
    (chess.BLACK, chess.PAWN):   _mirror_for_black(_PST_PAWN_EG),
    (chess.BLACK, chess.KNIGHT): _mirror_for_black(_PST_KNIGHT_EG),
    (chess.BLACK, chess.BISHOP): _mirror_for_black(_PST_BISHOP_EG),
    (chess.BLACK, chess.ROOK):   _mirror_for_black(_PST_ROOK_EG),
    (chess.BLACK, chess.QUEEN):  _mirror_for_black(_PST_QUEEN_EG),
    (chess.BLACK, chess.KING):   _mirror_for_black(_PST_KING_EG),
}

# ---------------------------------------------------------------------------
# Pre-computed bitboards for evaluation optimization
# ---------------------------------------------------------------------------
FILE_MASKS = [chess.BB_FILES[f] for f in range(8)]

ADJACENT_FILE_MASKS = []
for f in range(8):
    mask = 0
    if f > 0:
        mask |= chess.BB_FILES[f - 1]
    if f < 7:
        mask |= chess.BB_FILES[f + 1]
    ADJACENT_FILE_MASKS.append(mask)

PASSED_PAWN_MASK = {chess.WHITE: [0]*64, chess.BLACK: [0]*64}
for sq in range(64):
    f = chess.square_file(sq)
    r = chess.square_rank(sq)
    
    # White passed pawn mask
    w_mask = 0
    for file_offset in (-1, 0, 1):
        target_f = f + file_offset
        if 0 <= target_f < 8:
            for target_r in range(r + 1, 8):
                w_mask |= (1 << chess.square(target_f, target_r))
    PASSED_PAWN_MASK[chess.WHITE][sq] = w_mask
    
    # Black passed pawn mask
    b_mask = 0
    for file_offset in (-1, 0, 1):
        target_f = f + file_offset
        if 0 <= target_f < 8:
            for target_r in range(0, r):
                b_mask |= (1 << chess.square(target_f, target_r))
    PASSED_PAWN_MASK[chess.BLACK][sq] = b_mask

KING_SHIELD_MASKS: Dict[int, int] = {}
for sq in range(64):
    KING_SHIELD_MASKS[sq] = int(chess.BB_KING_ATTACKS[sq])

# ---------------------------------------------------------------------------
# Transposition Table with Zobrist Key Correction
# ---------------------------------------------------------------------------
TT_EXACT = 0
TT_ALPHA = 1  # upper bound
TT_BETA = 2   # lower bound


@dataclass
class TTEntry:
    key: int
    depth: int
    flag: int
    value: int
    best_move: Optional[chess.Move]
    age: int


class TranspositionTable:
    """Fixed-size lookup table preventing memory allocations and dynamic rehashing."""

    def __init__(self, size: int = 262144):  # ~256k entries, very memory safe and fast
        self.size = size
        self.table: List[Optional[TTEntry]] = [None] * size
        self.age = 0

    def probe(self, key: int) -> Optional[TTEntry]:
        idx = key % self.size
        entry = self.table[idx]
        if entry and entry.key == key:
            return entry
        return None

    def store(self, key: int, entry: TTEntry):
        idx = key % self.size
        existing = self.table[idx]
        # Replace-by-depth/age eviction policy
        if existing is None or entry.depth >= existing.depth or entry.age > existing.age:
            self.table[idx] = entry

    def new_search(self):
        self.age += 1

    def clear(self):
        self.table = [None] * self.size
        self.age = 0


def score_to_tt(score: int, ply: int) -> int:
    """Adjust mate score relative to current search depth."""
    if score > MATE_IN_MAX:
        return score + ply
    if score < -MATE_IN_MAX:
        return score - ply
    return score


def score_from_tt(score: int, ply: int) -> int:
    """Unadjust mate score relative to search depth."""
    if score > MATE_IN_MAX:
        return score - ply
    if score < -MATE_IN_MAX:
        return score + ply
    return score


# ---------------------------------------------------------------------------
# Static Exchange Evaluation (SEE) with Push/Pop optimizations
# ---------------------------------------------------------------------------
def see(board: chess.Board, move: chess.Move) -> int:
    """Return the SEE score of a move in centipawns. Uses Push/Pop to avoid Board.copy()."""
    if not board.is_capture(move):
        return 0

    from_sq = move.from_square
    to_sq = move.to_square

    attacker = board.piece_at(from_sq)
    if attacker is None:
        return 0
    captured = board.piece_at(to_sq)
    if captured is None and board.is_en_passant(move):
        captured_val = SEE_VALUES[chess.PAWN]
    else:
        captured_val = SEE_VALUES[captured.piece_type] if captured else 0

    balance = captured_val - SEE_VALUES[attacker.piece_type]

    # Perform Push on actual board state to save copying overhead
    board.push(move)
    gain = [captured_val, -balance]
    side = board.turn
    occ = board.occupied

    # We collect attackers using a fast loop
    while True:
        attackers = _attackers_to(board, to_sq, occ) & occ
        if not attackers:
            break
        side_attackers = attackers & (board.occupied_co[side])
        if not side_attackers:
            break
        
        # pick least valuable attacker
        found = False
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
            pieces = side_attackers & board.pieces_mask(pt, side)
            if pieces:
                att_sq = chess.lsb(pieces)
                if pt == chess.KING and (attackers & board.occupied_co[not side]):
                    # King can't capture into check
                    board.pop()
                    return _minimax_see(gain)
                occ &= ~chess.BB_SQUARES[att_sq]
                gain.append(SEE_VALUES[pt] - gain[-1])
                if pt == chess.KING:
                    board.pop()
                    return _minimax_see(gain)
                found = True
                break
        if not found:
            break
        side = not side

    board.pop()
    return _minimax_see(gain)


def _minimax_see(gain: List[int]) -> int:
    for i in range(len(gain) - 1, 0, -1):
        gain[i - 1] = -max(-gain[i - 1], gain[i])
    return gain[0]


def _attackers_to(board: chess.Board, sq: int, occupied: int) -> int:
    return board.attackers_mask(chess.WHITE, sq, occupied) | \
           board.attackers_mask(chess.BLACK, sq, occupied)


# ---------------------------------------------------------------------------
# Move ordering: MVV-LVA + Killer + History + TT + SEE
# ---------------------------------------------------------------------------
MVV_LVA_TABLE = np.zeros((7, 7), dtype=np.int32)
for victim in range(1, 7):
    for attacker in range(1, 7):
        MVV_LVA_TABLE[victim, attacker] = 10 * SEE_VALUES[victim] - SEE_VALUES[attacker]


def score_move(board: chess.Board, move: chess.Move,
               tt_move: Optional[chess.Move],
               killers: List[List[Optional[chess.Move]]],
               history: np.ndarray,
               ply: int) -> int:
    if tt_move and move == tt_move:
        return 10_000_000

    if board.is_capture(move):
        captured = board.piece_at(move.to_square)
        cap_pt = captured.piece_type if captured else chess.PAWN
        attacker_pt = board.piece_at(move.from_square).piece_type
        score = int(MVV_LVA_TABLE[cap_pt, attacker_pt])
        see_score = see(board, move)
        return 1_000_000 + score + see_score

    # Queen Promotions are scored very highly
    if move.promotion == chess.QUEEN:
        return 950_000

    if board.is_castling(move):
        return 900_000

    if ply < len(killers):
        if killers[ply][0] == move:
            return 800_000
        if killers[ply][1] == move:
            return 700_000

    return int(history[move.from_square][move.to_square])


def order_moves(board: chess.Board, moves: List[chess.Move],
                tt_move: Optional[chess.Move],
                killers: List[List[Optional[chess.Move]]],
                history: np.ndarray,
                ply: int) -> List[chess.Move]:
    scored = [(score_move(board, m, tt_move, killers, history, ply), m)
              for m in moves]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored]


# ---------------------------------------------------------------------------
# Fast Bitboard-Based Evaluation (Tapered PeSTO + Pawn/King/Mobility/Activity)
# ---------------------------------------------------------------------------
PHASE_VALUES_MG = {
    chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 1,
    chess.ROOK: 2, chess.QUEEN: 4, chess.KING: 0,
}
TOTAL_PHASE = 24


def game_phase(board: chess.Board) -> float:
    phase = 0
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        phase += len(board.pieces(pt, chess.WHITE)) * PHASE_VALUES_MG[pt]
        phase += len(board.pieces(pt, chess.BLACK)) * PHASE_VALUES_MG[pt]
    return max(0.0, min(1.0, 1.0 - phase / TOTAL_PHASE))


def evaluate(board: chess.Board) -> int:
    """Static evaluation. Returns white-relative score in centipawns."""
    if board.is_checkmate():
        return -MATE if board.turn == chess.WHITE else MATE
    if board.is_stalemate() or board.is_insufficient_material() or board.is_fifty_moves():
        return 0

    scores = evaluate_detailed(board)
    score = scores["total"]
    return score if board.turn == chess.WHITE else -score


def evaluate_detailed(board: chess.Board) -> dict:
    """Returns detailed evaluation breakdown components for UI visualization."""
    res = {
        "material_mg": 0, "material_eg": 0,
        "pst_mg": 0, "pst_eg": 0,
        "pawn_structure": 0, "king_safety": 0,
        "mobility": 0, "piece_activity": 0,
        "bishop_pair": 0, "tempo": 0, "total": 0
    }

    if board.is_checkmate():
        res["total"] = -MATE if board.turn == chess.WHITE else MATE
        return res

    w_pawns_bb = board.pieces_mask(chess.PAWN, chess.WHITE)
    b_pawns_bb = board.pieces_mask(chess.PAWN, chess.BLACK)

    mg_score = 0
    eg_score = 0

    # Material & PST via scanned bitboards (much faster than looping square values)
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
        # White
        for sq in chess.scan_forward(board.pieces_mask(pt, chess.WHITE)):
            res["material_mg"] += PIECE_VALUES_MG[pt]
            res["material_eg"] += PIECE_VALUES_EG[pt]
            res["pst_mg"] += int(PST_MG[(chess.WHITE, pt)][sq])
            res["pst_eg"] += int(PST_EG[(chess.WHITE, pt)][sq])
        # Black
        for sq in chess.scan_forward(board.pieces_mask(pt, chess.BLACK)):
            res["material_mg"] -= PIECE_VALUES_MG[pt]
            res["material_eg"] -= PIECE_VALUES_EG[pt]
            res["pst_mg"] -= int(PST_MG[(chess.BLACK, pt)][sq])
            res["pst_eg"] -= int(PST_EG[(chess.BLACK, pt)][sq])

    # Bishop Pairs
    w_bishops = bin(board.pieces_mask(chess.BISHOP, chess.WHITE)).count("1")
    b_bishops = bin(board.pieces_mask(chess.BISHOP, chess.BLACK)).count("1")
    if w_bishops >= 2: res["bishop_pair"] += 40
    if b_bishops >= 2: res["bishop_pair"] -= 40

    # Pawn Structure
    pawn_struct_score = _pawn_structure_score_bb(w_pawns_bb, b_pawns_bb)
    res["pawn_structure"] = pawn_struct_score

    # Piece Activity
    activity_score = _piece_activity_score_bb(board, w_pawns_bb, b_pawns_bb)
    res["piece_activity"] = activity_score

    # Mobility & Control
    mobility_score = _mobility_score_bb(board)
    res["mobility"] = mobility_score

    # King Safety
    king_safety_score = _king_safety_score_bb(board, w_pawns_bb, b_pawns_bb)
    res["king_safety"] = king_safety_score

    # Total summation
    mg_sum = res["material_mg"] + res["pst_mg"] + res["bishop_pair"] + \
             res["pawn_structure"] + res["piece_activity"] + \
             res["mobility"] + res["king_safety"]
    eg_sum = res["material_eg"] + res["pst_eg"] + res["bishop_pair"] + \
             res["pawn_structure"] + res["piece_activity"] + \
             res["mobility"]

    phase = game_phase(board)
    score = int((1 - phase) * mg_sum + phase * eg_sum)

    # Tempo
    tempo_val = 15
    if board.turn == chess.WHITE:
        score += tempo_val
        res["tempo"] = tempo_val
    else:
        score -= tempo_val
        res["tempo"] = -tempo_val

    res["total"] = score
    res["phase"] = phase
    return res


# ---------------------------------------------------------------------------
# Highly Optimized Bitboard Pawn Structure Evaluation
# ---------------------------------------------------------------------------
def _pawn_structure_score_bb(w_pawns: int, b_pawns: int) -> int:
    score = 0

    # Doubled pawns count
    for f in range(8):
        # White
        w_cnt = bin(w_pawns & FILE_MASKS[f]).count("1")
        if w_cnt > 1:
            score -= 15 * (w_cnt - 1)
        # Black
        b_cnt = bin(b_pawns & FILE_MASKS[f]).count("1")
        if b_cnt > 1:
            score += 15 * (b_cnt - 1)

    # Isolated pawns count
    for sq in chess.scan_forward(w_pawns):
        f = chess.square_file(sq)
        if not (w_pawns & ADJACENT_FILE_MASKS[f]):
            score -= 10
    for sq in chess.scan_forward(b_pawns):
        f = chess.square_file(sq)
        if not (b_pawns & ADJACENT_FILE_MASKS[f]):
            score += 10

    # Passed pawns count & supported bonus
    passed_bonus = [0, 5, 10, 20, 40, 70, 120, 200]
    for sq in chess.scan_forward(w_pawns):
        if not (b_pawns & PASSED_PAWN_MASK[chess.WHITE][sq]):
            r = chess.square_rank(sq)
            score += passed_bonus[r]
            # Protected passed pawn
            if r > 0 and (w_pawns & ADJACENT_FILE_MASKS[chess.square_file(sq)] & chess.BB_RANKS[r - 1]):
                score += passed_bonus[r] // 2

    for sq in chess.scan_forward(b_pawns):
        if not (w_pawns & PASSED_PAWN_MASK[chess.BLACK][sq]):
            r = chess.square_rank(sq)
            score -= passed_bonus[7 - r]
            # Protected passed pawn
            if r < 7 and (b_pawns & ADJACENT_FILE_MASKS[chess.square_file(sq)] & chess.BB_RANKS[r + 1]):
                score -= passed_bonus[7 - r] // 2

    # Backward pawns
    for sq in chess.scan_forward(w_pawns):
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        if r < 6:
            # support check
            support = ADJACENT_FILE_MASKS[f] & chess.BB_RANKS[r - 1]
            if not (w_pawns & support):
                # blocked or controlled by enemy pawn
                enemy_attacks = ADJACENT_FILE_MASKS[f] & chess.BB_RANKS[r + 2]
                if b_pawns & enemy_attacks:
                    score -= 15

    for sq in chess.scan_forward(b_pawns):
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        if r > 1:
            support = ADJACENT_FILE_MASKS[f] & chess.BB_RANKS[r + 1]
            if not (b_pawns & support):
                enemy_attacks = ADJACENT_FILE_MASKS[f] & chess.BB_RANKS[r - 2]
                if w_pawns & enemy_attacks:
                    score += 15

    return score


# ---------------------------------------------------------------------------
# Highly Optimized Bitboard Piece Activity Evaluation
# ---------------------------------------------------------------------------
def _piece_activity_score_bb(board: chess.Board, w_pawns: int, b_pawns: int) -> int:
    score = 0

    # Rook files open/semi-open
    w_files = {chess.square_file(sq) for sq in chess.scan_forward(w_pawns)}
    b_files = {chess.square_file(sq) for sq in chess.scan_forward(b_pawns)}

    # White Rooks
    for sq in chess.scan_forward(board.pieces_mask(chess.ROOK, chess.WHITE)):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        if f not in w_files and f not in b_files:
            score += 20
        elif f not in w_files:
            score += 10
        if r == 6:
            score += 25
        # Doubled rooks check
        if bin(board.pieces_mask(chess.ROOK, chess.WHITE) & FILE_MASKS[f]).count("1") > 1:
            score += 10

    # Black Rooks
    for sq in chess.scan_forward(board.pieces_mask(chess.ROOK, chess.BLACK)):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        if f not in w_files and f not in b_files:
            score -= 20
        elif f not in b_files:
            score -= 10
        if r == 1:
            score -= 25
        if bin(board.pieces_mask(chess.ROOK, chess.BLACK) & FILE_MASKS[f]).count("1") > 1:
            score -= 10

    # Knight Outposts (Safe from pawns, in enemy territory)
    for sq in chess.scan_forward(board.pieces_mask(chess.KNIGHT, chess.WHITE)):
        r = chess.square_rank(sq)
        if r >= 4:
            f = chess.square_file(sq)
            opp_pawn_attacks = ADJACENT_FILE_MASKS[f] & (0xFFFFFFFFFFFFFFFF << (8 * (r + 1)))
            if not (b_pawns & opp_pawn_attacks):
                score += 20
                if w_pawns & ADJACENT_FILE_MASKS[f] & chess.BB_RANKS[r - 1]:
                    score += 10

    for sq in chess.scan_forward(board.pieces_mask(chess.KNIGHT, chess.BLACK)):
        r = chess.square_rank(sq)
        if r <= 3:
            f = chess.square_file(sq)
            opp_pawn_attacks = ADJACENT_FILE_MASKS[f] & (0xFFFFFFFFFFFFFFFF >> (8 * (8 - r)))
            if not (w_pawns & opp_pawn_attacks):
                score -= 20
                if b_pawns & ADJACENT_FILE_MASKS[f] & chess.BB_RANKS[r + 1]:
                    score -= 10

    # Bad Bishop Penalty
    for sq in chess.scan_forward(board.pieces_mask(chess.BISHOP, chess.WHITE)):
        b_col = (chess.square_file(sq) + chess.square_rank(sq)) % 2
        # Count pawns on same color
        p_cnt = 0
        for ps in chess.scan_forward(w_pawns):
            if (chess.square_file(ps) + chess.square_rank(ps)) % 2 == b_col:
                p_cnt += 1
        if p_cnt >= 4:
            score -= 15

    for sq in chess.scan_forward(board.pieces_mask(chess.BISHOP, chess.BLACK)):
        b_col = (chess.square_file(sq) + chess.square_rank(sq)) % 2
        p_cnt = 0
        for ps in chess.scan_forward(b_pawns):
            if (chess.square_file(ps) + chess.square_rank(ps)) % 2 == b_col:
                p_cnt += 1
        if p_cnt >= 4:
            score += 15

    return score


# ---------------------------------------------------------------------------
# Highly Optimized Bitboard Mobility Evaluation
# ---------------------------------------------------------------------------
def _mobility_score_bb(board: chess.Board) -> int:
    center_squares = chess.BB_CENTER | chess.BB_BACKRANKS # Extend central square coverage
    mobility_weights = {
        chess.KNIGHT: 4,
        chess.BISHOP: 5,
        chess.ROOK:   2,
        chess.QUEEN:  1,
    }

    w_mob = 0
    b_mob = 0
    w_ctr = 0
    b_ctr = 0

    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        # White
        for sq in chess.scan_forward(board.pieces_mask(pt, chess.WHITE)):
            attacks = board.attacks(sq)
            w_mob += bin(attacks).count("1") * mobility_weights[pt]
            w_ctr += bin(attacks & center_squares).count("1") * 2
        # Black
        for sq in chess.scan_forward(board.pieces_mask(pt, chess.BLACK)):
            attacks = board.attacks(sq)
            b_mob += bin(attacks).count("1") * mobility_weights[pt]
            b_ctr += bin(attacks & center_squares).count("1") * 2

    return (w_mob - b_mob) + (w_ctr - b_ctr)


# ---------------------------------------------------------------------------
# Highly Optimized King Safety Evaluation
# ---------------------------------------------------------------------------
def _king_safety_score_bb(board: chess.Board, w_pawns: int, b_pawns: int) -> int:
    score = 0
    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    phase = game_phase(board)
    mg_weight = max(0.0, 1.0 - phase)

    if wk is not None:
        shield = _pawn_shield_penalty(wk, w_pawns, chess.WHITE)
        open_files = _open_file_penalty(wk, w_pawns, b_pawns)
        uncastled = _uncastled_penalty(wk, board, chess.WHITE)
        tropism = _king_tropism_score(wk, board, chess.WHITE)
        score += int((shield + open_files + uncastled + tropism) * mg_weight)

        if phase > 0.5:
            # Endgame King Centering
            center_dist = abs(chess.square_file(wk) - 3.5) + abs(chess.square_rank(wk) - 3.5)
            score += int((7 - center_dist) * 8 * phase)

    if bk is not None:
        shield = _pawn_shield_penalty(bk, b_pawns, chess.BLACK)
        open_files = _open_file_penalty(bk, w_pawns, b_pawns)
        uncastled = _uncastled_penalty(bk, board, chess.BLACK)
        tropism = _king_tropism_score(bk, board, chess.BLACK)
        score -= int((shield + open_files + uncastled + tropism) * mg_weight)

        if phase > 0.5:
            center_dist = abs(chess.square_file(bk) - 3.5) + abs(chess.square_rank(bk) - 3.5)
            score -= int((7 - center_dist) * 8 * phase)

    return score


def _pawn_shield_penalty(king_sq: int, pawns: int, color: chess.Color) -> int:
    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)
    forward = 1 if color == chess.WHITE else -1
    penalty = 0

    # Pawn shield immediate row
    for df in (-1, 0, 1):
        f = kf + df
        r = kr + forward
        if 0 <= f < 8 and 0 <= r < 8:
            sq = chess.square(f, r)
            if not (pawns & chess.BB_SQUARES[sq]):
                penalty -= 20

    # Pawn shield secondary row
    for df in (-1, 0, 1):
        f = kf + df
        r = kr + 2 * forward
        if 0 <= f < 8 and 0 <= r < 8:
            sq = chess.square(f, r)
            if not (pawns & chess.BB_SQUARES[sq]):
                penalty -= 8

    # Over-pushed shield penalty
    for df in (-1, 0, 1):
        f = kf + df
        r = kr + 3 * forward
        if 0 <= f < 8 and 0 <= r < 8:
            sq = chess.square(f, r)
            if pawns & chess.BB_SQUARES[sq]:
                penalty -= 12

    return penalty


def _open_file_penalty(king_sq: int, w_pawns: int, b_pawns: int) -> int:
    kf = chess.square_file(king_sq)
    penalty = 0

    for df in (-1, 0, 1):
        f = kf + df
        if 0 <= f < 8:
            file_mask = FILE_MASKS[f]
            w_exists = bool(w_pawns & file_mask)
            b_exists = bool(b_pawns & file_mask)
            if not w_exists and not b_exists:
                penalty -= 25
            elif not w_exists:
                penalty -= 12

    return penalty


def _uncastled_penalty(king_sq: int, board: chess.Board, color: chess.Color) -> int:
    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)
    if kf == 4 and ((color == chess.WHITE and kr <= 1) or (color == chess.BLACK and kr >= 6)):
        penalty = -40
        # If central files are open, penalty is increased
        w_pawns = board.pieces_mask(chess.PAWN, chess.WHITE)
        b_pawns = board.pieces_mask(chess.PAWN, chess.BLACK)
        for cf in (3, 4, 5):
            if not (w_pawns & FILE_MASKS[cf]) and not (b_pawns & FILE_MASKS[cf]):
                penalty -= 15
        return penalty
    return 0


def _king_tropism_score(king_sq: int, board: chess.Board, color: chess.Color) -> int:
    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)
    opp = not color
    penalty = 0

    piece_weights = {
        chess.QUEEN: 8, chess.ROOK: 5, chess.BISHOP: 4,
        chess.KNIGHT: 5, chess.PAWN: 1
    }

    for pt, weight in piece_weights.items():
        for sq in chess.scan_forward(board.pieces_mask(pt, opp)):
            dist = max(abs(chess.square_file(sq) - kf), abs(chess.square_rank(sq) - kr))
            if dist <= 4:
                penalty -= weight * (5 - dist)

    return penalty


# ---------------------------------------------------------------------------
# Search Algorithms (PVS, Aspiration, NMP, LMR, Futility, RFP)
# ---------------------------------------------------------------------------
@dataclass
class SearchInfo:
    nodes: int = 0
    start_time: float = 0.0
    time_limit: float = 0.0
    max_depth: int = 64
    stop: bool = False
    pv: Dict[int, List[chess.Move]] = None

    def __post_init__(self):
        if self.pv is None:
            self.pv = {}


class Search:
    def __init__(self):
        self.tt = TranspositionTable()
        self.killers: List[List[Optional[chess.Move]]] = [[None, None] for _ in range(MAX_PLY)]
        self.history: np.ndarray = np.zeros((64, 64), dtype=np.int32)

    def reset_heuristics(self):
        self.killers = [[None, None] for _ in range(MAX_PLY)]
        self.history.fill(0)

    def quiescence(self, board: chess.Board, alpha: int, beta: int, info: SearchInfo) -> int:
        info.nodes += 1
        if info.nodes & 2047 == 0 and time.time() - info.start_time > info.time_limit:
            info.stop = True
            return 0

        stand_pat = evaluate(board)
        if stand_pat >= beta:
            return beta
        if alpha < stand_pat:
            alpha = stand_pat

        delta = SEE_VALUES[chess.QUEEN]

        moves = list(board.generate_legal_captures())
        moves.sort(key=lambda m: MVV_LVA_TABLE[
            board.piece_at(m.to_square).piece_type if board.piece_at(m.to_square) else chess.PAWN,
            board.piece_at(m.from_square).piece_type
        ], reverse=True)

        for move in moves:
            if stand_pat + delta < alpha and not board.gives_check(move):
                continue
            if see(board, move) < 0:
                continue

            board.push(move)
            score = -self.quiescence(board, -beta, -alpha, info)
            board.pop()

            if info.stop:
                return 0
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    def pvs(self, board: chess.Board, depth: int, alpha: int, beta: int,
            ply: int, info: SearchInfo, allow_null: bool = True) -> int:
        if info.stop:
            return 0
        info.nodes += 1
        if info.nodes & 2047 == 0 and time.time() - info.start_time > info.time_limit:
            info.stop = True
            return 0

        # Draw checks
        if board.is_fifty_moves() or board.is_repetition(2) or board.is_insufficient_material():
            return 0

        # Mate distance pruning
        alpha = max(alpha, -MATE + ply)
        beta = min(beta, MATE - ply)
        if alpha >= beta:
            return alpha

        in_check = board.is_check()
        if in_check and depth > 0:
            depth += 1  # Check extension

        if depth <= 0:
            return self.quiescence(board, alpha, beta, info)

        is_pv = (beta - alpha) > 1
        key = chess.polyglot.zobrist_hash(board)
        tt_move: Optional[chess.Move] = None

        # 1. Transposition Table Probe
        if OPTIONS["UseTT"]:
            entry = self.tt.probe(key)
            if entry:
                tt_move = entry.best_move
                if entry.depth >= depth and not is_pv:
                    val = score_from_tt(entry.value, ply)
                    if entry.flag == TT_EXACT:
                        return val
                    if entry.flag == TT_ALPHA and val <= alpha:
                        return alpha
                    if entry.flag == TT_BETA and val >= beta:
                        return beta

        static_eval = evaluate(board)

        # 2. Reverse Futility Pruning (Static Null Move)
        if OPTIONS["ReverseFutilityPruning"] and not is_pv and not in_check and depth <= 3:
            margin = 120 * depth
            if static_eval - margin >= beta:
                return static_eval - margin

        # 3. Null Move Pruning
        if (OPTIONS["NullMovePruning"] and allow_null and not is_pv and not in_check
                and depth >= 3 and static_eval >= beta
                and not self._is_pawn_ending(board)):
            R = 3 + depth // 6
            board.push(chess.Move.null())
            score = -self.pvs(board, depth - 1 - R, -beta, -beta + 1, ply + 1, info, allow_null=False)
            board.pop()

            if info.stop:
                return 0
            if score >= beta:
                return beta

        # 4. Razoring
        if not is_pv and not in_check and depth == 1:
            if static_eval + 300 <= alpha:
                return self.quiescence(board, alpha, beta, info)

        moves = list(board.legal_moves)
        moves = order_moves(board, moves, tt_move, self.killers, self.history, ply)

        best_value = -INF
        best_move: Optional[chess.Move] = None
        moves_searched = 0
        flag = TT_ALPHA

        for move in moves:
            is_capture = board.is_capture(move)
            board.push(move)

            # 5. Futility Pruning
            if (OPTIONS["FutilityPruning"] and not is_pv and not in_check and depth <= 3
                    and moves_searched >= 1 and not board.is_check() and not is_capture):
                if static_eval + 150 * depth <= alpha:
                    board.pop()
                    continue

            # 6. Principal Variation Search + Late Move Reduction
            if moves_searched == 0:
                score = -self.pvs(board, depth - 1, -beta, -alpha, ply + 1, info, allow_null=True)
            else:
                reduction = 0
                if (OPTIONS["LateMoveReductions"] and depth >= 3 and moves_searched >= 3
                        and not is_capture and not board.is_check() and not in_check):
                    reduction = 1 + int(math.log(depth) * math.log(moves_searched + 1) / 2.5)
                    # Limit reduction
                    reduction = min(depth - 1, max(0, reduction))

                score = -self.pvs(board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, info, allow_null=True)
                
                if info.stop:
                    board.pop()
                    return 0

                # Re-search if LMR failed high
                if alpha < score < beta and reduction > 0:
                    score = -self.pvs(board, depth - 1, -alpha - 1, -alpha, ply + 1, info, allow_null=True)
                
                # Full PV Re-search
                if alpha < score < beta:
                    score = -self.pvs(board, depth - 1, -beta, -alpha, ply + 1, info, allow_null=True)

            board.pop()
            if info.stop:
                return 0

            moves_searched += 1

            if score > best_value:
                best_value = score
                best_move = move
                if score > alpha:
                    alpha = score
                    flag = TT_EXACT
                    info.pv[ply] = [move] + info.pv.get(ply + 1, [])
                    
                    if score >= beta:
                        # Record Killer & History for quiet move refutations
                        if not is_capture:
                            if self.killers[ply][0] != move:
                                self.killers[ply][1] = self.killers[ply][0]
                                self.killers[ply][0] = move
                            self.history[move.from_square][move.to_square] += depth * depth
                        flag = TT_BETA
                        break

        if moves_searched == 0:
            if in_check:
                return -MATE + ply
            return 0

        # 7. Store in Transposition Table with corrected score
        if OPTIONS["UseTT"]:
            self.tt.store(key, TTEntry(
                key=key,
                depth=depth,
                flag=flag,
                value=score_to_tt(best_value, ply),
                best_move=best_move,
                age=self.tt.age
            ))

        return best_value

    def _is_pawn_ending(self, board: chess.Board) -> bool:
        return not (board.pieces(chess.KNIGHT, chess.WHITE) or
                    board.pieces(chess.BISHOP, chess.WHITE) or
                    board.pieces(chess.ROOK, chess.WHITE) or
                    board.pieces(chess.QUEEN, chess.WHITE) or
                    board.pieces(chess.KNIGHT, chess.BLACK) or
                    board.pieces(chess.BISHOP, chess.BLACK) or
                    board.pieces(chess.ROOK, chess.BLACK) or
                    board.pieces(chess.QUEEN, chess.BLACK))

    def search(self, board: chess.Board, time_limit: float,
               max_depth: int = 64, on_iter=None) -> Tuple[Optional[chess.Move], int, SearchInfo]:
        info = SearchInfo(time_limit=time_limit, max_depth=max_depth)
        info.start_time = time.time()
        self.tt.new_search()
        self.reset_heuristics()

        # Opening book probe
        if OPTIONS["UseBook"]:
            book_move = self._probe_book(board)
            if book_move is not None:
                info.nodes = 1
                return book_move, 0, info

        best_move: Optional[chess.Move] = None
        best_score = 0
        prev_score = 0

        for depth in range(1, max_depth + 1):
            info.pv = {}
            
            # Aspiration Windows
            if OPTIONS["AspirationWindows"] and depth >= 5:
                window = 75
                alpha = prev_score - window
                beta = prev_score + window
            else:
                alpha = -INF
                beta = INF
                window = 75

            attempts = 0
            while True:
                score = self.pvs(board, depth, alpha, beta, 0, info)
                if info.stop:
                    break
                if score <= alpha:
                    window *= 2
                    alpha = max(-INF, score - window)
                    attempts += 1
                    if attempts > 4: alpha = -INF
                    continue
                if score >= beta:
                    window *= 2
                    beta = min(INF, score + window)
                    attempts += 1
                    if attempts > 4: beta = INF
                    continue
                break

            elapsed = time.time() - info.start_time
            if info.stop and depth > 1:
                break

            pv = info.pv.get(0, [])
            if pv:
                best_move = pv[0]
            else:
                if best_move is None:
                    best_move = next(iter(board.legal_moves), None)

            best_score = score
            prev_score = score

            if on_iter:
                on_iter(depth, score, info.nodes, elapsed, pv)

            if elapsed > time_limit * 0.55:
                break
            if abs(score) >= MATE_IN_MAX:
                break

        return best_move, best_score, info

    def _probe_book(self, board: chess.Board) -> Optional[chess.Move]:
        path = "book.bin"
        if not os.path.exists(path):
            return None
        try:
            with chess.polyglot.open_reader(path) as reader:
                entry = reader.weighted_choice(board)
                return entry.move if entry else None
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------
def format_eval(score: int) -> str:
    if abs(score) >= MATE_IN_MAX:
        moves_to_mate = (MATE - abs(score) + 1) // 2
        return f"M{moves_to_mate if score > 0 else -moves_to_mate}"
    return f"{score / 100:+.2f}"


def play_interactive():
    print("=" * 60)
    print("   Advanced Python Chess Engine (Optimized)")
    print("=" * 60)
    print("Optimizations active: Fast Bitboard Eval, O(1) TT, Mate Fix, etc.")
    print()

    color = ""
    while color not in ("w", "b", "white", "black"):
        color = input("Which colour do you want to play? (w/b): ").strip().lower()
    human_is_white = color in ("w", "white")

    time_limit = 2.0
    time_input = input("Time per engine move (seconds, default 2.0): ").strip()
    if time_input:
        try:
            time_limit = float(time_input)
        except ValueError:
            pass

    board = chess.Board()
    engine = Search()

    def on_iter(depth, score, nodes, elapsed, pv):
        nps = nodes / elapsed if elapsed > 0 else 0
        white_eval = score if board.turn == chess.WHITE else -score
        pv_str = " ".join(m.uci() for m in pv[:6])
        print(f"  info depth {depth:2d}  eval {format_eval(white_eval):>7}  "
              f"nodes {nodes:>9,}  nps {nps:>9,.0f}  time {elapsed:6.2f}s  "
              f"pv {pv_str}")

    while not board.is_game_over(claim_draw=True):
        print()
        print(board.unicode())
        print(f"  FEN: {board.fen()}")
        print()

        is_human_turn = (board.turn == chess.WHITE) == human_is_white
        if is_human_turn:
            legal = [m.uci() for m in board.legal_moves]
            while True:
                mv_str = input(f"Your move ({'white' if board.turn == chess.WHITE else 'black'}): ").strip().lower()
                if mv_str in ("quit", "exit"):
                    return
                if mv_str == "undo" and len(board.move_stack) >= 2:
                    board.pop(); board.pop()
                    break
                if mv_str == "fen":
                    print(board.fen()); continue
                try:
                    move = chess.Move.from_uci(mv_str)
                    if move in board.legal_moves:
                        piece = board.piece_at(move.from_square)
                        if piece and piece.piece_type == chess.PAWN:
                            if (piece.color == chess.WHITE and chess.square_rank(move.to_square) == 7) or \
                               (piece.color == chess.BLACK and chess.square_rank(move.to_square) == 0):
                                if move.promotion is None:
                                    move = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)
                        board.push(move)
                        break
                    else:
                        print(f"  Illegal. Legal moves: {', '.join(legal[:20])}")
                except ValueError:
                    print("  Invalid format. Use UCI, e.g. e2e4.")
        else:
            print(f"Engine thinking ({'white' if board.turn == chess.WHITE else 'black'})...")
            start = time.time()
            best_move, score, info = engine.search(board, time_limit, on_iter=on_iter)
            elapsed = time.time() - start
            if best_move is None:
                break
            
            nps = info.nodes / elapsed if elapsed > 0 else 0
            white_eval = score if board.turn == chess.WHITE else -score
            print("-" * 60)
            print(f"  Engine move    : {best_move.uci()}")
            print(f"  Eval (white)   : {format_eval(white_eval)}")
            print(f"  Nodes searched : {info.nodes:,}")
            pv = info.pv.get(0, [])
            print(f"  Depth reached  : {len(pv) if pv else 1}")
            print(f"  NPS            : {nps:,.0f}")
            print(f"  Time taken     : {elapsed:.3f}s")
            print("-" * 60)
            board.push(best_move)


# ---------------------------------------------------------------------------
# UCI Protocol Interface
# ---------------------------------------------------------------------------
class UCI:
    def __init__(self):
        self.board = chess.Board()
        self.engine = Search()

    def run(self):
        # We print engine identifier immediately on startup to allow client syncing
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                self.dispatch(line)
            except Exception as e:
                sys.stderr.write(f"error: {e}\n")

    def dispatch(self, line: str):
        tokens = line.split()
        cmd = tokens[0]
        if cmd == "uci":
            print("id name PyChessEngine_Optimized")
            print("id author AI Studio Build")
            # Expose options toggling capability to front-end
            for opt, val in OPTIONS.items():
                print(f"option name {opt} type check default {str(val).lower()}")
            print("uciok")
        elif cmd == "isready":
            print("readyok")
        elif cmd == "setoption":
            # setoption name NullMovePruning value false
            try:
                name_idx = tokens.index("name")
                val_idx = tokens.index("value")
                opt_name = tokens[name_idx + 1]
                opt_val = tokens[val_idx + 1].lower() == "true"
                if opt_name in OPTIONS:
                    OPTIONS[opt_name] = opt_val
            except Exception:
                pass
        elif cmd == "ucinewgame":
            self.engine.tt.clear()
            self.engine.reset_heuristics()
            self.board = chess.Board()
        elif cmd == "position":
            self._position(tokens[1:])
        elif cmd == "go":
            self._go(tokens[1:])
        elif cmd == "evaluate":
            # Expose detailed static evaluation to UCI interface as JSON
            details = evaluate_detailed(self.board)
            print("evaluation " + json.dumps(details), flush=True)
        elif cmd == "quit":
            sys.exit(0)
        elif cmd == "d":
            print(self.board.unicode())
        else:
            pass

    def _position(self, args):
        idx = 0
        if args[idx] == "startpos":
            self.board = chess.Board()
            idx += 1
        elif args[idx] == "fen":
            # FEN string spans 6 tokens
            fen = " ".join(args[1:7])
            self.board = chess.Board(fen)
            idx = 7
        if idx < len(args) and args[idx] == "moves":
            for m in args[idx + 1:]:
                self.board.push_uci(m)

    def _go(self, args):
        wtime = btime = winc = binc = movetime = None
        depth = None
        i = 0
        while i < len(args):
            if args[i] == "wtime":   wtime = int(args[i + 1]); i += 2
            elif args[i] == "btime": btime = int(args[i + 1]); i += 2
            elif args[i] == "winc":  winc  = int(args[i + 1]); i += 2
            elif args[i] == "binc":  binc  = int(args[i + 1]); i += 2
            elif args[i] == "movetime": movetime = int(args[i + 1]); i += 2
            elif args[i] == "depth": depth = int(args[i + 1]); i += 2
            else: i += 1

        if movetime is not None:
            time_limit = movetime / 1000.0
        elif wtime is not None or btime is not None:
            our_time = (wtime if self.board.turn == chess.WHITE else btime) or 0
            our_inc = (winc if self.board.turn == chess.WHITE else binc) or 0
            time_limit = max(0.05, our_time / 1000.0 / 30.0 + our_inc / 1000.0 * 0.5)
        else:
            time_limit = 2.0  # Safe fast default for interactive web response

        def on_iter(d, sc, nodes, elapsed, pv):
            nps = nodes / elapsed if elapsed > 0 else 0
            pv_str = " ".join(m.uci() for m in pv)
            print(f"info depth {d} score cp {sc} nodes {nodes} "
                  f"nps {int(nps)} time {int(elapsed * 1000)} pv {pv_str}",
                  flush=True)

        best, score, info = self.engine.search(self.board, time_limit,
                                               max_depth=depth or 64,
                                               on_iter=on_iter)
        if best is None:
            best = next(iter(self.board.legal_moves), None)
        print(f"bestmove {best.uci() if best else '0000'}", flush=True)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main():
    if "--uci" in sys.argv:
        UCI().run()
    else:
        play_interactive()


if __name__ == "__main__":
    main()
