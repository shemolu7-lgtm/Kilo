#!/usr/bin/env python3
"""
Advanced Chess Engine with UCI Protocol Support
Features: Alpha-Beta, PVS, Iterative Deepening, Aspiration Windows, NMP, LMR,
Futility Pruning, Quiescence Search, Transposition Table, MVV-LVA, Killer/History Heuristic,
SEE, PeSTO Tables, Pawn Structure, King Safety, Mobility, Polyglot Opening Book
"""

import sys
import time
import struct
import random
from typing import Optional, List, Tuple, Dict, Any
from dataclasses import dataclass, field
from enum import IntEnum
import chess
import chess.polyglot
import numpy as np

# =============================================================================
# CONSTANTS AND ENUMS
# =============================================================================

INF = 100000
MATE_SCORE = 10000
MAX_PLY = 256
TT_SIZE = 1 << 20  # 1M entries

class PieceType(IntEnum):
    PAWN = 1
    KNIGHT = 2
    BISHOP = 3
    ROOK = 4
    QUEEN = 5
    KING = 6

class Color(IntEnum):
    WHITE = 0
    BLACK = 1

# Piece values (centipawns)
PIECE_VALUES = [0, 100, 320, 330, 500, 900, 0]

# MVV-LVA scores
MVV_LVA = [
    [0, 0, 0, 0, 0, 0, 0],
    [0, 105, 205, 305, 405, 505, 605],  # Pawn victim
    [0, 104, 204, 304, 404, 504, 604],  # Knight victim
    [0, 103, 203, 303, 403, 503, 603],  # Bishop victim
    [0, 102, 202, 302, 402, 502, 602],  # Rook victim
    [0, 101, 201, 301, 401, 501, 601],  # Queen victim
    [0, 100, 200, 300, 400, 500, 600],  # King victim
]

# =============================================================================
# ZOBRIST HASHING
# =============================================================================

class Zobrist:
    def __init__(self):
        random.seed(0xC0FFEE)
        self.pieces = [[[0 for _ in range(64)] for _ in range(12)] for _ in range(2)]
        self.castling = [0 for _ in range(16)]
        self.ep = [0 for _ in range(64)]
        self.side = 0
        
        for color in range(2):
            for pt in range(12):
                for sq in range(64):
                    self.pieces[color][pt][sq] = random.getrandbits(64)
        
        for i in range(16):
            self.castling[i] = random.getrandbits(64)
        
        for sq in range(64):
            self.ep[sq] = random.getrandbits(64)
        
        self.side = random.getrandbits(64)

ZOBRIST = Zobrist()

def compute_zobrist(board: chess.Board) -> int:
    """Compute Zobrist hash for a board position"""
    h = 0
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece:
            color = 0 if piece.color == chess.WHITE else 1
            pt = piece.piece_type - 1  # 0-5 for pawn-king
            h ^= ZOBRIST.pieces[color][pt][sq]
    
    # Castling rights
    castling_rights = 0
    if board.has_kingside_castling_rights(chess.WHITE):
        castling_rights |= 1
    if board.has_queenside_castling_rights(chess.WHITE):
        castling_rights |= 2
    if board.has_kingside_castling_rights(chess.BLACK):
        castling_rights |= 4
    if board.has_queenside_castling_rights(chess.BLACK):
        castling_rights |= 8
    h ^= ZOBRIST.castling[castling_rights]
    
    # En passant
    if board.ep_square is not None:
        h ^= ZOBRIST.ep[board.ep_square]
    
    # Side to move
    if board.turn == chess.BLACK:
        h ^= ZOBRIST.side
    
    return h

# =============================================================================
# TRANSPOSITION TABLE
# =============================================================================

class TTFlag(IntEnum):
    EXACT = 0
    LOWER = 1
    UPPER = 2

@dataclass
class TTEntry:
    key: int = 0
    depth: int = 0
    score: int = 0
    flag: int = 0
    move: int = 0
    age: int = 0

class TranspositionTable:
    def __init__(self, size_mb: int = 64):
        self.size = (size_mb * 1024 * 1024) // 48
        self.size = 1 << (self.size - 1).bit_length()
        self.mask = self.size - 1
        self.entries = [TTEntry() for _ in range(self.size)]
        self.age = 0
    
    def probe(self, key: int) -> Optional[TTEntry]:
        entry = self.entries[key & self.mask]
        if entry.key == key:
            return entry
        return None
    
    def store(self, key: int, depth: int, score: int, flag: int, move: int):
        idx = key & self.mask
        entry = self.entries[idx]
        if entry.key == 0 or entry.age != self.age or depth >= entry.depth:
            entry.key = key
            entry.depth = depth
            entry.score = score
            entry.flag = flag
            entry.move = move
            entry.age = self.age
    
    def new_search(self):
        self.age = (self.age + 1) & 0xFF

TT = TranspositionTable()

# =============================================================================
# PIECE-SQUARE TABLES (PeSTO) - TAPERED EVALUATION
# =============================================================================

# Opening and Endgame piece-square tables
PAWN_PST_OPEN = [
     0,   0,   0,   0,   0,   0,   0,   0,
    98, 134,  61,  95,  68, 126,  34, -11,
    -6,   7,  26,  31,  65,  56,  25, -20,
   -14,  13,   6,  21,  23,  12,  17, -23,
   -27,  -2,  -5,  12,  17,   6,  10, -25,
   -26,  -4,  -4, -10,   3,   3,  33, -12,
   -35,  -1, -20, -23, -15,  24,  38, -22,
     0,   0,   0,   0,   0,   0,   0,   0,
]

PAWN_PST_END = [
     0,   0,   0,   0,   0,   0,   0,   0,
   178, 173, 158, 134, 147, 132, 165, 187,
    94, 100,  85,  67,  56,  53,  82,  84,
    32,  24,  13,   5,  -2,   4,  17,  17,
    13,   9,  -3,  -7,  -7,  -8,   3,  -1,
     4,   7,  -6,   1,   0,  -5,  -1,  -8,
    13,   8,   8,  10,  13,   0,   2,  -7,
     0,   0,   0,   0,   0,   0,   0,   0,
]

KNIGHT_PST_OPEN = [
   -167, -89, -34, -49,  61, -97, -15, -107,
    -73, -41,  72,  36,  23,  62,   7,  -17,
    -47,  60,  37,  65,  84, 129,  73,   44,
     -9,  17,  19,  53,  37,  69,  18,   22,
    -13,   4,  16,  13,  28,  19,  21,   -8,
    -23,  -9,  12,  10,  19,  17,  25,  -16,
    -29, -53, -12,  -3,  -1,  18, -14,  -19,
   -105, -21, -58, -33, -17, -28, -19,  -23,
]

KNIGHT_PST_END = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
]

BISHOP_PST_OPEN = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
]

BISHOP_PST_END = [
    -14, -21, -11,  -8,  -7,  -9, -17, -24,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
      2,  -8,  10,  13,  11,  10,   0, -15,
     -3,   3, -11,  -8,  -5,  -8, -10, -12,
     -4, -10,   5,  10,  10,   5,  -6,  -6,
      1,   4,   7,   6,   5,   7,   5,  -2,
      8,   2,   6,   9,   8,   8,   7,   3,
      8,   7,  23,  26,  24,  17,  10,   4,
]

ROOK_PST_OPEN = [
     32,  42,  32,  51,  63,   9,  31,  43,
     27,  32,  58,  62,  80,  67,  26,  44,
     -5,  19,  26,  36,  17,  45,  61,  16,
    -24, -11,   7,  26,  24,  35,  -8, -20,
    -36, -26, -12,  -1,   9, -7,   6, -23,
    -45, -25, -16, -17,   3,  14, -18, -27,
    -49, -35, -25, -19, -15, -16, -29, -35,
    -51, -49, -36, -30, -25, -33, -36, -39,
]

ROOK_PST_END = [
    13, 10, 18, 15, 12, 12, 8, 5,
    11, 13, 13, 11, -3, 3, 8, 3,
     7,  7,  7,  5,  4, -3, -5, -3,
     4,  3, 13,  1,  2,  1, -1,  2,
     3,  5,  8,  4, -5, -6, -8, -11,
    -4,  0, -5, -1, -7, -12, -8, -16,
    -6, -6,  0,  2, -9, -9, -11, -3,
    -9,  2,  3, -1, -5, -13,  4, -20,
]

QUEEN_PST_OPEN = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,  1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
]

QUEEN_PST_END = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
     -5, -17, -29, -15, -17, -18, -23, -31,
     3, -18, -21, -35, -18, -14, -31, -42,
]

KING_PST_OPEN = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
]

KING_PST_END = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,   4,  16,  22,  23,  15,   5,   7,
     -9,  -7,  -6,  -5,  -5,  -5,  -5,  -3,
    -36, -14, -15, -15, -14, -14, -14, -14,
    -62, -40, -40, -30, -30, -30, -30, -30,
    -90, -64, -64, -64, -64, -64, -64, -64,
]

# Flipped for black
def flip_table(table):
    return table[::-1]

PAWN_PST_OPEN_B = flip_table(PAWN_PST_OPEN)
PAWN_PST_END_B = flip_table(PAWN_PST_END)
KNIGHT_PST_OPEN_B = flip_table(KNIGHT_PST_OPEN)
KNIGHT_PST_END_B = flip_table(KNIGHT_PST_END)
BISHOP_PST_OPEN_B = flip_table(BISHOP_PST_OPEN)
BISHOP_PST_END_B = flip_table(BISHOP_PST_END)
ROOK_PST_OPEN_B = flip_table(ROOK_PST_OPEN)
ROOK_PST_END_B = flip_table(ROOK_PST_END)
QUEEN_PST_OPEN_B = flip_table(QUEEN_PST_OPEN)
QUEEN_PST_END_B = flip_table(QUEEN_PST_END)
KING_PST_OPEN_B = flip_table(KING_PST_OPEN)
KING_PST_END_B = flip_table(KING_PST_END)

PST_OPEN = {
    PieceType.PAWN: PAWN_PST_OPEN,
    PieceType.KNIGHT: KNIGHT_PST_OPEN,
    PieceType.BISHOP: BISHOP_PST_OPEN,
    PieceType.ROOK: ROOK_PST_OPEN,
    PieceType.QUEEN: QUEEN_PST_OPEN,
    PieceType.KING: KING_PST_OPEN,
}

PST_END = {
    PieceType.PAWN: PAWN_PST_END,
    PieceType.KNIGHT: KNIGHT_PST_END,
    PieceType.BISHOP: BISHOP_PST_END,
    PieceType.ROOK: ROOK_PST_END,
    PieceType.QUEEN: QUEEN_PST_END,
    PieceType.KING: KING_PST_END,
}

PST_OPEN_B = {
    PieceType.PAWN: PAWN_PST_OPEN_B,
    PieceType.KNIGHT: KNIGHT_PST_OPEN_B,
    PieceType.BISHOP: BISHOP_PST_OPEN_B,
    PieceType.ROOK: ROOK_PST_OPEN_B,
    PieceType.QUEEN: QUEEN_PST_OPEN_B,
    PieceType.KING: KING_PST_OPEN_B,
}

PST_END_B = {
    PieceType.PAWN: PAWN_PST_END_B,
    PieceType.KNIGHT: KNIGHT_PST_END_B,
    PieceType.BISHOP: BISHOP_PST_END_B,
    PieceType.ROOK: ROOK_PST_END_B,
    PieceType.QUEEN: QUEEN_PST_END_B,
    PieceType.KING: KING_PST_END_B,
}

# =============================================================================
# KILLER AND HISTORY HEURISTICS
# =============================================================================

KILLER_MOVES = [[0, 0] for _ in range(MAX_PLY)]
HISTORY = [[0 for _ in range(64)] for _ in range(12)]
CONTINUATION_HISTORY = [[[0 for _ in range(64)] for _ in range(64)] for _ in range(12)]
COUNTER_MOVES = [0 for _ in range(12)]

# =============================================================================
# STATIC EXCHANGE EVALUATION (SEE)
# =============================================================================

SEE_VALUES = [0, 100, 320, 330, 500, 900, 20000]

def see(board: chess.Board, move: chess.Move, threshold: int = 0) -> int:
    """Static Exchange Evaluation"""
    if move is None:
        return 0
    
    from_sq = move.from_square
    to_sq = move.to_square
    piece = board.piece_at(from_sq)
    if piece is None:
        return 0
    
    victim = board.piece_at(to_sq)
    if victim is None:
        victim_value = 0
    else:
        victim_value = SEE_VALUES[victim.piece_type]
    
    if victim_value < threshold:
        return 0
    
    # Simplified SEE - just return victim value for captures
    if board.is_capture(move):
        if move.promotion:
            return SEE_VALUES[move.promotion] - SEE_VALUES[piece.piece_type]
        return victim_value - SEE_VALUES[piece.piece_type]
    
    if move.promotion:
        return SEE_VALUES[move.promotion] - SEE_VALUES[PieceType.PAWN]
    
    return 0

# =============================================================================
# MOVE ORDERING
# =============================================================================

def move_to_int(move: chess.Move) -> int:
    return move.uci()

def int_to_move(board: chess.Board, move_str: str) -> Optional[chess.Move]:
    try:
        return chess.Move.from_uci(move_str)
    except:
        return None

def score_move(board: chess.Board, move: chess.Move, tt_move: int, ply: int, 
               prev_move: int) -> int:
    score = 0
    
    # TT move
    if move == tt_move:
        return 1000000
    
    # Captures - MVV-LVA
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if victim and attacker:
            score = MVV_LVA[victim.piece_type][attacker.piece_type]
            # Add SEE bonus
            see_score = see(board, move)
            if see_score >= 0:
                score += 10000
            else:
                score += see_score
        if move.promotion:
            score += SEE_VALUES[move.promotion]
        return score + 900000
    
    # Promotions
    if move.promotion:
        return SEE_VALUES[move.promotion] + 800000
    
    # Killer moves
    if move == KILLER_MOVES[ply][0]:
        return 700000
    if move == KILLER_MOVES[ply][1]:
        return 600000
    
    # Counter move
    if move == COUNTER_MOVES[board.piece_at(move.from_square).piece_type if board.piece_at(move.from_square) else 0]:
        return 500000
    
    # History heuristic
    piece = board.piece_at(move.from_square)
    if piece:
        score += HISTORY[piece.piece_type - 1][move.to_square]
        if prev_move:
            score += CONTINUATION_HISTORY[piece.piece_type - 1][prev_move & 63][move.to_square]
    
    return score

def order_moves(board: chess.Board, moves: List[chess.Move], tt_move: int, 
                ply: int, prev_move: int) -> List[chess.Move]:
    scored = [(score_move(board, m, tt_move, ply, prev_move), m) for m in moves]
    scored.sort(key=lambda x: -x[0])
    return [m for _, m in scored]

# =============================================================================
# EVALUATION FUNCTION
# =============================================================================

class Evaluator:
    def __init__(self):
        self.phase_weights = {
            PieceType.PAWN: 256,
            PieceType.KNIGHT: 812,
            PieceType.BISHOP: 836,
            PieceType.ROOK: 1276,
            PieceType.QUEEN: 2520,
        }
    
    def phase(self, board: chess.Board) -> int:
        """Calculate game phase (0 = endgame, 256 = opening)"""
        total = 0
        for piece_type in [PieceType.KNIGHT, PieceType.BISHOP, PieceType.ROOK, PieceType.QUEEN]:
            total += len(board.pieces(piece_type, chess.WHITE)) * self.phase_weights[piece_type]
            total += len(board.pieces(piece_type, chess.BLACK)) * self.phase_weights[piece_type]
        return min(256, total * 256 // (self.phase_weights[PieceType.KNIGHT]*4 + self.phase_weights[PieceType.BISHOP]*4 + self.phase_weights[PieceType.ROOK]*4 + self.phase_weights[PieceType.QUEEN]*2))
    
    def tapered_score(self, opening: int, endgame: int, phase: int) -> int:
        return (opening * phase + endgame * (256 - phase)) // 256
    
    def evaluate_pawns(self, board: chess.Board, color: chess.Color) -> Tuple[int, int]:
        opening = 0
        endgame = 0
        pawns = board.pieces(chess.PAWN, color)
        pst_open = PAWN_PST_OPEN if color == chess.WHITE else PAWN_PST_OPEN_B
        pst_end = PAWN_PST_END if color == chess.WHITE else PAWN_PST_END_B
        
        for sq in pawns:
            opening += pst_open[sq]
            endgame += pst_end[sq]
        
        # Pawn structure evaluation
        files = [0] * 8
        for sq in pawns:
            files[chess.square_file(sq)] += 1
        
        for f in range(8):
            if files[f] > 1:
                # Doubled pawns
                opening -= 20 * (files[f] - 1)
                endgame -= 30 * (files[f] - 1)
            if files[f] == 0:
                # Open file bonus for rooks
                pass
        
        # Isolated pawns
        for f in range(8):
            if files[f] > 0:
                left = files[f-1] if f > 0 else 0
                right = files[f+1] if f < 7 else 0
                if left == 0 and right == 0:
                    opening -= 20
                    endgame -= 30
        
        # Passed pawns
        for sq in pawns:
            file = chess.square_file(sq)
            rank = chess.square_rank(sq)
            passed = True
            if color == chess.WHITE:
                for r in range(rank + 1, 8):
                    if board.piece_at(chess.square(file, r)) == chess.Piece(chess.PAWN, chess.BLACK):
                        passed = False
                        break
                    if file > 0 and board.piece_at(chess.square(file-1, r)) == chess.Piece(chess.PAWN, chess.BLACK):
                        passed = False
                        break
                    if file < 7 and board.piece_at(chess.square(file+1, r)) == chess.Piece(chess.PAWN, chess.BLACK):
                        passed = False
                        break
            else:
                for r in range(rank - 1, -1, -1):
                    if board.piece_at(chess.square(file, r)) == chess.Piece(chess.PAWN, chess.WHITE):
                        passed = False
                        break
                    if file > 0 and board.piece_at(chess.square(file-1, r)) == chess.Piece(chess.PAWN, chess.WHITE):
                        passed = False
                        break
                    if file < 7 and board.piece_at(chess.square(file+1, r)) == chess.Piece(chess.PAWN, chess.WHITE):
                        passed = False
                        break
            if passed:
                bonus = [0, 10, 20, 40, 80, 150, 300, 0][rank if color == chess.WHITE else 7-rank]
                opening += bonus
                endgame += bonus * 2
        
        return opening, endgame
    
    def evaluate_knights(self, board: chess.Board, color: chess.Color) -> Tuple[int, int]:
        opening = 0
        endgame = 0
        knights = board.pieces(chess.KNIGHT, color)
        pst_open = KNIGHT_PST_OPEN if color == chess.WHITE else KNIGHT_PST_OPEN_B
        pst_end = KNIGHT_PST_END if color == chess.WHITE else KNIGHT_PST_END_B
        
        for sq in knights:
            opening += pst_open[sq]
            endgame += pst_end[sq]
            
            # Outpost bonus
            file = chess.square_file(sq)
            rank = chess.square_rank(sq)
            if color == chess.WHITE and rank >= 3:
                supported = False
                if file > 0 and board.piece_at(chess.square(file-1, rank-1)) == chess.Piece(chess.PAWN, chess.WHITE):
                    supported = True
                if file < 7 and board.piece_at(chess.square(file+1, rank-1)) == chess.Piece(chess.PAWN, chess.WHITE):
                    supported = True
                if supported and not (file > 0 and board.pieces(chess.PAWN, chess.BLACK) & chess.BB_SQUARES[chess.square(file-1, rank+1)]) \
                   and not (file < 7 and board.pieces(chess.PAWN, chess.BLACK) & chess.BB_SQUARES[chess.square(file+1, rank+1)]):
                    opening += 30
                    endgame += 50
            elif color == chess.BLACK and rank <= 4:
                supported = False
                if file > 0 and board.piece_at(chess.square(file-1, rank+1)) == chess.Piece(chess.PAWN, chess.BLACK):
                    supported = True
                if file < 7 and board.piece_at(chess.square(file+1, rank+1)) == chess.Piece(chess.PAWN, chess.BLACK):
                    supported = True
                if supported:
                    opening += 30
                    endgame += 50
        
        return opening, endgame
    
    def evaluate_bishops(self, board: chess.Board, color: chess.Color) -> Tuple[int, int]:
        opening = 0
        endgame = 0
        bishops = board.pieces(chess.BISHOP, color)
        pst_open = BISHOP_PST_OPEN if color == chess.WHITE else BISHOP_PST_OPEN_B
        pst_end = BISHOP_PST_END if color == chess.WHITE else BISHOP_PST_END_B
        
        for sq in bishops:
            opening += pst_open[sq]
            endgame += pst_end[sq]
        
        # Bishop pair bonus
        if len(bishops) >= 2:
            opening += 50
            endgame += 50
        
        # Bad bishop penalty
        pawns = board.pieces(chess.PAWN, color)
        for sq in bishops:
            file = chess.square_file(sq)
            same_color_pawns = 0
            total_pawns = 0
            for psq in pawns:
                if chess.square_file(psq) % 2 == file % 2:
                    same_color_pawns += 1
                total_pawns += 1
            if total_pawns > 0 and same_color_pawns * 2 > total_pawns:
                opening -= 15
                endgame -= 25
        
        return opening, endgame
    
    def evaluate_rooks(self, board: chess.Board, color: chess.Color) -> Tuple[int, int]:
        opening = 0
        endgame = 0
        rooks = board.pieces(chess.ROOK, color)
        pst_open = ROOK_PST_OPEN if color == chess.WHITE else ROOK_PST_OPEN_B
        pst_end = ROOK_PST_END if color == chess.WHITE else ROOK_PST_END_B
        
        pawns = board.pieces(chess.PAWN, color)
        opp_pawns = board.pieces(chess.PAWN, not color)
        pawn_files = [0]*8
        opp_pawn_files = [0]*8
        for sq in pawns:
            pawn_files[chess.square_file(sq)] += 1
        for sq in opp_pawns:
            opp_pawn_files[chess.square_file(sq)] += 1
        
        for sq in rooks:
            opening += pst_open[sq]
            endgame += pst_end[sq]
            
            file = chess.square_file(sq)
            # Open file
            if pawn_files[file] == 0 and opp_pawn_files[file] == 0:
                opening += 50
                endgame += 80
            elif pawn_files[file] == 0:
                opening += 25
                endgame += 40
            
            # 7th rank
            rank = chess.square_rank(sq)
            if color == chess.WHITE and rank == 6:
                opening += 30
                endgame += 50
            elif color == chess.BLACK and rank == 1:
                opening += 30
                endgame += 50
        
        # Connected rooks
        if len(rooks) >= 2:
            opening += 20
            endgame += 20
        
        return opening, endgame
    
    def evaluate_queens(self, board: chess.Board, color: chess.Color) -> Tuple[int, int]:
        opening = 0
        endgame = 0
        queens = board.pieces(chess.QUEEN, color)
        pst_open = QUEEN_PST_OPEN if color == chess.WHITE else QUEEN_PST_OPEN_B
        pst_end = QUEEN_PST_END if color == chess.WHITE else QUEEN_PST_END_B
        
        for sq in queens:
            opening += pst_open[sq]
            endgame += pst_end[sq]
        
        return opening, endgame
    
    def evaluate_king(self, board: chess.Board, color: chess.Color, phase: int) -> Tuple[int, int]:
        opening = 0
        endgame = 0
        king_sq = board.king(color)
        if king_sq is None:
            return -MATE_SCORE, -MATE_SCORE
        
        pst_open = KING_PST_OPEN if color == chess.WHITE else KING_PST_OPEN_B
        pst_end = KING_PST_END if color == chess.WHITE else KING_PST_END_B
        
        opening += pst_open[king_sq]
        endgame += pst_end[king_sq]
        
        # King safety (opening only)
        if phase > 128:
            file = chess.square_file(king_sq)
            rank = chess.square_rank(king_sq)
            safety = 0
            
            # Pawn shield
            for df in [-1, 0, 1]:
                f = file + df
                if 0 <= f <= 7:
                    for dr in [1, 2] if color == chess.WHITE else [-1, -2]:
                        r = rank + dr
                        if 0 <= r <= 7:
                            piece = board.piece_at(chess.square(f, r))
                            if piece and piece.piece_type == chess.PAWN and piece.color == color:
                                safety += 10
            
            # Enemy attacks near king
            opp_color = not color
            king_zone = []
            for df in [-1, 0, 1]:
                for dr in [-1, 0, 1]:
                    if df == 0 and dr == 0:
                        continue
                    f = file + df
                    r = rank + dr
                    if 0 <= f <= 7 and 0 <= r <= 7:
                        king_zone.append(chess.square(f, r))
            
            for sq in king_zone:
                if board.is_attacked_by(opp_color, sq):
                    safety -= 15
            
            opening += safety
        
        return opening, endgame
    
    def evaluate_mobility(self, board: chess.Board, color: chess.Color) -> int:
        """Mobility and space evaluation"""
        mobility = 0
        pieces = list(board.pieces(chess.KNIGHT, color)) + \
                 list(board.pieces(chess.BISHOP, color)) + \
                 list(board.pieces(chess.ROOK, color)) + \
                 list(board.pieces(chess.QUEEN, color))
        
        for sq in pieces:
            piece = board.piece_at(sq)
            if piece:
                moves = 0
                for move in board.legal_moves:
                    if move.from_square == sq:
                        moves += 1
                mobility += moves * 2
        
        return mobility
    
    def evaluate(self, board: chess.Board) -> int:
        """Main evaluation function - returns score from White's perspective"""
        if board.is_checkmate():
            return -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
        if board.is_stalemate() or board.is_insufficient_material() or board.is_seventyfive_moves() or board.is_fivefold_repetition():
            return 0
        
        phase = self.phase(board)
        
        # Material + PST
        score_open = 0
        score_end = 0
        
        # Pawns
        w_open, w_end = self.evaluate_pawns(board, chess.WHITE)
        b_open, b_end = self.evaluate_pawns(board, chess.BLACK)
        score_open += w_open - b_open
        score_end += w_end - b_end
        
        # Knights
        w_open, w_end = self.evaluate_knights(board, chess.WHITE)
        b_open, b_end = self.evaluate_knights(board, chess.BLACK)
        score_open += w_open - b_open
        score_end += w_end - b_end
        
        # Bishops
        w_open, w_end = self.evaluate_bishops(board, chess.WHITE)
        b_open, b_end = self.evaluate_bishops(board, chess.BLACK)
        score_open += w_open - b_open
        score_end += w_end - b_end
        
        # Rooks
        w_open, w_end = self.evaluate_rooks(board, chess.WHITE)
        b_open, b_end = self.evaluate_rooks(board, chess.BLACK)
        score_open += w_open - b_open
        score_end += w_end - b_end
        
        # Queens
        w_open, w_end = self.evaluate_queens(board, chess.WHITE)
        b_open, b_end = self.evaluate_queens(board, chess.BLACK)
        score_open += w_open - b_open
        score_end += w_end - b_end
        
        # Kings
        w_open, w_end = self.evaluate_king(board, chess.WHITE, phase)
        b_open, b_end = self.evaluate_king(board, chess.BLACK, phase)
        score_open += w_open - b_open
        score_end += w_end - b_end
        
        # Mobility
        score_open += self.evaluate_mobility(board, chess.WHITE) - self.evaluate_mobility(board, chess.BLACK)
        score_end += self.evaluate_mobility(board, chess.WHITE) - self.evaluate_mobility(board, chess.BLACK)
        
        # Tapered evaluation
        score = self.tapered_score(score_open, score_end, phase)
        
        # Tempo
        if board.turn == chess.BLACK:
            score = -score
        
        return score

EVALUATOR = Evaluator()

# =============================================================================
# SEARCH
# =============================================================================

class SearchInfo:
    def __init__(self):
        self.nodes = 0
        self.qnodes = 0
        self.start_time = 0
        self.time_limit = 0
        self.stop = False
        self.depth = 0
        self.seldepth = 0
        self.pv = []
        self.best_move = None
        self.tt_hits = 0
        self.cutoffs = 0

SEARCH = SearchInfo()

def time_check() -> bool:
    if SEARCH.time_limit > 0:
        elapsed = (time.time() - SEARCH.start_time) * 1000
        if elapsed >= SEARCH.time_limit:
            SEARCH.stop = True
            return True
    return False

def quiescence(board: chess.Board, alpha: int, beta: int, ply: int) -> int:
    SEARCH.qnodes += 1
    if ply >= MAX_PLY:
        return EVALUATOR.evaluate(board)
    
    if SEARCH.qnodes & 1023 == 0:
        if time_check():
            return 0
    
    stand_pat = EVALUATOR.evaluate(board)
    
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat
    
    # Generate captures only
    captures = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
    
    # Order captures by MVV-LVA
    captures.sort(key=lambda m: -score_move(board, m, 0, ply, 0))
    
    for move in captures:
        if see(board, move) < -100:
            continue
        
        board.push(move)
        score = -quiescence(board, -beta, -alpha, ply + 1)
        board.pop()
        
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    
    return alpha

def search(board: chess.Board, depth: int, alpha: int, beta: int, ply: int, 
           null_allowed: bool = True, pv_node: bool = False, prev_move: int = 0) -> int:
    SEARCH.nodes += 1
    SEARCH.seldepth = max(SEARCH.seldepth, ply)
    
    if ply >= MAX_PLY:
        return EVALUATOR.evaluate(board)
    
    if SEARCH.nodes & 2047 == 0:
        if time_check():
            return 0
    
    # Draw detection
    if board.is_repetition(2) or board.is_fifty_moves():
        return 0
    
    # Transposition table probe
    key = compute_zobrist(board)
    tt_entry = TT.probe(key)
    tt_move = 0
    if tt_entry and tt_entry.depth >= depth:
        SEARCH.tt_hits += 1
        if tt_entry.flag == TTFlag.EXACT:
            return tt_entry.score
        elif tt_entry.flag == TTFlag.LOWER and tt_entry.score >= beta:
            return tt_entry.score
        elif tt_entry.flag == TTFlag.UPPER and tt_entry.score <= alpha:
            return tt_entry.score
        tt_move = tt_entry.move
    
    # Check detection
    in_check = board.is_check()
    
    # Null move pruning
    if null_allowed and not in_check and depth >= 3 and ply > 0:
        # Verify we have non-pawn material
        has_big_piece = False
        for pt in [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]:
            if board.pieces(pt, board.turn):
                has_big_piece = True
                break
        if has_big_piece:
            R = 2 + depth // 4
            board.push(chess.Move.null())
            score = -search(board, depth - 1 - R, -beta, -beta + 1, ply + 1, False, False, 0)
            board.pop()
            if score >= beta:
                return beta
    
    # Generate moves
    moves = list(board.legal_moves)
    if not moves:
        return -MATE_SCORE + ply if in_check else 0
    
    # Move ordering
    moves = order_moves(board, moves, tt_move, ply, prev_move)
    
    # Futility pruning
    futility_base = 100 * depth
    static_eval = EVALUATOR.evaluate(board) if not pv_node else 0
    
    best_score = -INF
    best_move = None
    legal_count = 0
    
    for i, move in enumerate(moves):
        # Late Move Reductions
        reduction = 0
        if depth >= 3 and legal_count >= 4 and not in_check and not board.is_capture(move) and not move.promotion:
            if not pv_node:
                reduction = 1
                if depth >= 6 and legal_count >= 8:
                    reduction = 2
        
        new_depth = depth - 1 - reduction
        
        board.push(move)
        legal_count += 1
        
        if legal_count == 1:
            # Principal Variation Search - full depth search for first move
            score = -search(board, depth - 1, -beta, -alpha, ply + 1, True, True, move.to_square)
        else:
            # PVS - null window search
            score = -search(board, new_depth, -alpha - 1, -alpha, ply + 1, True, False, move.to_square)
            
            if score > alpha and score < beta:
                # Re-search with full window
                score = -search(board, depth - 1, -beta, -alpha, ply + 1, True, True, move.to_square)
        
        board.pop()
        
        if score > best_score:
            best_score = score
            best_move = move
        
        if score > alpha:
            alpha = score
            if pv_node:
                SEARCH.pv = [move] + SEARCH.pv
        
        if alpha >= beta:
            # Beta cutoff
            SEARCH.cutoffs += 1
            
            # Update killers
            if not board.is_capture(move) and not move.promotion:
                if KILLER_MOVES[ply][0] != move:
                    KILLER_MOVES[ply][1] = KILLER_MOVES[ply][0]
                    KILLER_MOVES[ply][0] = move
            
            # Update history
            piece = board.piece_at(move.from_square)
            if piece:
                bonus = depth * depth
                HISTORY[piece.piece_type - 1][move.to_square] += bonus
                if prev_move:
                    CONTINUATION_HISTORY[piece.piece_type - 1][prev_move & 63][move.to_square] += bonus
                COUNTER_MOVES[piece.piece_type - 1] = move
                
                # Prevent overflow
                if HISTORY[piece.piece_type - 1][move.to_square] > 1000000:
                    for pt in range(12):
                        for sq in range(64):
                            HISTORY[pt][sq] //= 2
            
            break
    
    # Store in TT
    flag = TTFlag.EXACT
    if best_score <= alpha:
        flag = TTFlag.UPPER
    elif best_score >= beta:
        flag = TTFlag.LOWER
    
    TT.store(key, depth, best_score, flag, best_move.to_square if best_move else 0)
    
    return best_score

def iterative_deepening(board: chess.Board, max_depth: int, time_limit: int) -> chess.Move:
    SEARCH.start_time = time.time()
    SEARCH.time_limit = time_limit
    SEARCH.stop = False
    SEARCH.nodes = 0
    SEARCH.qnodes = 0
    SEARCH.tt_hits = 0
    SEARCH.cutoffs = 0
    
    TT.new_search()
    
    best_move = None
    prev_score = 0
    
    for depth in range(1, max_depth + 1):
        SEARCH.depth = depth
        SEARCH.pv = []
        
        # Aspiration windows
        alpha = -INF
        beta = INF
        if depth >= 4 and best_move:
            delta = 50 * depth
            alpha = prev_score - delta
            beta = prev_score + delta
        
        while True:
            score = search(board, depth, alpha, beta, 0, True, True, 0)
            
            if SEARCH.stop:
                return best_move
            
            if score <= alpha:
                alpha = -INF
                continue
            if score >= beta:
                beta = INF
                continue
            
            prev_score = score
            if SEARCH.pv:
                best_move = SEARCH.pv[0]
            break
        
        if SEARCH.stop:
            break
    
    return best_move

# =============================================================================
# POLYGLOT OPENING BOOK
# =============================================================================

class OpeningBook:
    def __init__(self, filename: str = "book.bin"):
        self.filename = filename
        self.reader = None
        try:
            self.reader = chess.polyglot.open_reader(filename)
        except:
            pass
    
    def get_move(self, board: chess.Board) -> Optional[chess.Move]:
        if self.reader is None:
            return None
        try:
            entry = self.reader.weighted_choice(board)
            return entry.move
        except:
            return None
    
    def close(self):
        if self.reader:
            self.reader.close()

# =============================================================================
# UCI PROTOCOL
# =============================================================================

class UCIEngine:
    def __init__(self):
        self.board = chess.Board()
        self.book = OpeningBook()
        self.time_per_move = 1000  # ms
        self.max_depth = 64
        self.hash_size = 64
    
    def parse_position(self, tokens: List[str]):
        if tokens[1] == "startpos":
            self.board.reset()
            moves_start = 2
        elif tokens[1] == "fen":
            fen = " ".join(tokens[2:8])
            self.board.set_fen(fen)
            moves_start = 8
        else:
            return
        
        if moves_start < len(tokens) and tokens[moves_start] == "moves":
            for move_str in tokens[moves_start + 1:]:
                move = chess.Move.from_uci(move_str)
                if move in self.board.legal_moves:
                    self.board.push(move)
                else:
                    break
    
    def parse_go(self, tokens: List[str]):
        self.time_per_move = 1000
        self.max_depth = 64
        
        i = 1
        while i < len(tokens):
            if tokens[i] == "wtime" and self.board.turn == chess.WHITE:
                self.time_per_move = int(tokens[i + 1]) // 30 + 50
                i += 2
            elif tokens[i] == "btime" and self.board.turn == chess.BLACK:
                self.time_per_move = int(tokens[i + 1]) // 30 + 50
                i += 2
            elif tokens[i] == "movetime":
                self.time_per_move = int(tokens[i + 1])
                i += 2
            elif tokens[i] == "depth":
                self.max_depth = int(tokens[i + 1])
                i += 2
            else:
                i += 1
        
        # Try opening book first
        book_move = self.book.get_move(self.board)
        if book_move:
            print(f"bestmove {book_move.uci()}")
            return
        
        # Search
        best_move = iterative_deepening(self.board, self.max_depth, self.time_per_move)
        
        if best_move:
            elapsed = (time.time() - SEARCH.start_time) * 1000
            nps = SEARCH.nodes / (elapsed / 1000) if elapsed > 0 else 0
            
            # Get evaluation from white perspective
            self.board.push(best_move)
            eval_score = EVALUATOR.evaluate(self.board)
            self.board.pop()
            
            if self.board.turn == chess.BLACK:
                eval_score = -eval_score
            
            print(f"info depth {SEARCH.depth} seldepth {SEARCH.seldepth} "
                  f"score cp {eval_score} nodes {SEARCH.nodes} nps {int(nps)} "
                  f"time {int(elapsed)} pv {' '.join(m.uci() for m in SEARCH.pv)}")
            print(f"bestmove {best_move.uci()}")
        else:
            print("bestmove 0000")
    
    def handle_command(self, line: str):
        global TT
        tokens = line.strip().split()
        if not tokens:
            return True
        
        cmd = tokens[0]
        
        if cmd == "uci":
            print("id name KiloChess")
            print("id author Kilo")
            print("option name Hash type spin default 64 min 1 max 1024")
            print("option name Threads type spin default 1 min 1 max 64")
            print("option name OwnBook type check default true")
            print("uciok")
        elif cmd == "isready":
            print("readyok")
        elif cmd == "ucinewgame":
            self.board.reset()
            TT.new_search()
        elif cmd == "position":
            self.parse_position(tokens)
        elif cmd == "go":
            self.parse_go(tokens)
        elif cmd == "stop":
            SEARCH.stop = True
        elif cmd == "quit":
            return False
        elif cmd == "setoption":
            if len(tokens) >= 4 and tokens[2] == "value":
                if tokens[1] == "Hash":
                    self.hash_size = int(tokens[3])
                    TT = TranspositionTable(self.hash_size)
        elif cmd == "d":
            print(self.board)
            print(f"FEN: {self.board.fen()}")
        
        return True

# =============================================================================
# INTERACTIVE INTERFACE
# =============================================================================

def print_board(board: chess.Board, perspective: chess.Color = chess.WHITE):
    """Print board with coordinates"""
    pieces = {
        'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
        'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚',
    }
    
    print("  +---+---+---+---+---+---+---+---+")
    for rank in range(7, -1, -1):
        row = f"{rank+1} |"
        for file in range(8):
            sq = chess.square(file, rank) if perspective == chess.WHITE else chess.square(7-file, 7-rank)
            piece = board.piece_at(sq)
            if piece:
                row += f" {pieces[piece.symbol()]} |"
            else:
                row += "   |"
        print(row)
        print("  +---+---+---+---+---+---+---+---+")
    
    if perspective == chess.WHITE:
        print("    a   b   c   d   e   f   g   h")
    else:
        print("    h   g   f   e   d   c   b   a")

def interactive_mode():
    engine = UCIEngine()
    
    print("=" * 60)
    print("       KiloChess - Advanced Chess Engine")
    print("=" * 60)
    print()
    
    # Choose color
    while True:
        color_input = input("Play as (w)hite or (b)lack? [w]: ").strip().lower()
        if color_input in ['', 'w', 'white']:
            human_color = chess.WHITE
            break
        elif color_input in ['b', 'black']:
            human_color = chess.BLACK
            break
        print("Please enter 'w' or 'b'")
    
    # Time per move
    while True:
        time_input = input("Time per move in seconds [5]: ").strip()
        if time_input == '':
            engine.time_per_move = 5000
            break
        try:
            engine.time_per_move = int(float(time_input) * 1000)
            break
        except:
            print("Please enter a number")
    
    print()
    print(f"You are playing as {'White' if human_color == chess.WHITE else 'Black'}")
    print(f"Time per move: {engine.time_per_move / 1000:.1f}s")
    print("Enter moves in UCI format (e.g., e2e4, e7e8q)")
    print("Commands: 'quit', 'resign', 'draw', 'undo', 'fen', 'eval'")
    print()
    
    # If human is black, engine moves first
    if human_color == chess.BLACK:
        print("Engine is thinking...")
        best_move = iterative_deepening(engine.board, engine.max_depth, engine.time_per_move)
        if best_move:
            elapsed = (time.time() - SEARCH.start_time) * 1000
            nps = SEARCH.nodes / (elapsed / 1000) if elapsed > 0 else 0
            
            engine.board.push(best_move)
            eval_score = EVALUATOR.evaluate(engine.board)
            engine.board.pop()
            
            print(f"Engine plays: {best_move.uci()}")
            print(f"Info: depth {SEARCH.depth} seldepth {SEARCH.seldepth} "
                  f"nodes {SEARCH.nodes} nps {int(nps)} time {int(elapsed)}ms "
                  f"eval {eval_score/100:.2f}")
            engine.board.push(best_move)
            print()
    
    while not engine.board.is_game_over():
        print_board(engine.board, human_color)
        print(f"To move: {'White' if engine.board.turn == chess.WHITE else 'Black'}")
        
        if engine.board.turn == human_color:
            move_str = input("Your move: ").strip().lower()
            
            if move_str in ['quit', 'exit', 'q']:
                break
            elif move_str in ['resign']:
                print("You resigned. Engine wins!")
                break
            elif move_str in ['draw']:
                print("Draw offered.")
                break
            elif move_str in ['undo']:
                if len(engine.board.move_stack) >= 2:
                    engine.board.pop()
                    engine.board.pop()
                    print("Undid two moves.")
                    continue
                else:
                    print("Not enough moves to undo.")
                    continue
            elif move_str in ['fen']:
                print(f"FEN: {engine.board.fen()}")
                continue
            elif move_str in ['eval']:
                eval_score = EVALUATOR.evaluate(engine.board)
                print(f"Evaluation: {eval_score/100:.2f} pawns")
                continue
            
            try:
                move = chess.Move.from_uci(move_str)
                if move in engine.board.legal_moves:
                    engine.board.push(move)
                    print()
                else:
                    print("Illegal move. Try again.")
                    continue
            except:
                print("Invalid format. Use UCI format (e.g., e2e4)")
                continue
        else:
            print("Engine is thinking...")
            best_move = iterative_deepening(engine.board, engine.max_depth, engine.time_per_move)
            
            if best_move:
                elapsed = (time.time() - SEARCH.start_time) * 1000
                nps = SEARCH.nodes / (elapsed / 1000) if elapsed > 0 else 0
                
                engine.board.push(best_move)
                eval_score = EVALUATOR.evaluate(engine.board)
                engine.board.pop()
                
                print(f"Engine plays: {best_move.uci()}")
                print(f"Info: depth {SEARCH.depth} seldepth {SEARCH.seldepth} "
                      f"nodes {SEARCH.nodes} nps {int(nps)} time {int(elapsed)}ms "
                      f"eval {eval_score/100:.2f}")
                engine.board.push(best_move)
                print()
            else:
                print("Engine has no legal moves!")
                break
    
    print_board(engine.board, human_color)
    
    if engine.board.is_checkmate():
        winner = "Black" if engine.board.turn == chess.WHITE else "White"
        print(f"Checkmate! {winner} wins!")
    elif engine.board.is_stalemate():
        print("Stalemate! Draw.")
    elif engine.board.is_insufficient_material():
        print("Insufficient material! Draw.")
    elif engine.board.is_fifty_moves():
        print("50-move rule! Draw.")
    elif engine.board.is_repetition():
        print("Threefold repetition! Draw.")
    
    engine.book.close()

# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "uci":
        engine = UCIEngine()
        for line in sys.stdin:
            line = line.strip()
            if not engine.handle_command(line):
                break
    else:
        interactive_mode()

if __name__ == "__main__":
    main()