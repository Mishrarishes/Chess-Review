"""Turn engine output into checkable facts about one move.

The language model only explains; it never calculates. Everything it is told about a position comes from
here or from Stockfish, so each claim in an explanation can be traced back to the board.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import chess

from .engine import PlyRecord

PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
# A king can only take an undefended piece, so as an attacker it never "wins" a defended one.
_ATTACKER_VALUE = {**PIECE_VALUE, chess.KING: 100}
_PIECE_ORDER = (chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN)

# Drop in the player's expected score (0..1) that makes a move worth reviewing. Starting points; tune to taste.
INACCURACY, MISTAKE, BLUNDER = 0.05, 0.10, 0.15
# Engine lines are shown up to this many plies, extended while the line is still capturing or checking.
LINE_PLIES = 8
# Other engine candidates within this expected score of the best move count as "about as good".
ALSO_GOOD = 0.03
# Below this much material in pieces (a queen's worth), the opponent cannot really attack a king.
KING_ATTACK_MATERIAL = 9
PLURALS = {"inaccuracy": "inaccuracies", "mistake": "mistakes", "blunder": "blunders"}


def classify(drop: float) -> str | None:
    if drop >= BLUNDER:
        return "blunder"
    if drop >= MISTAKE:
        return "mistake"
    if drop >= INACCURACY:
        return "inaccuracy"
    return None


def describe(board: chess.Board, square: chess.Square) -> str:
    piece = board.piece_at(square)
    return f"{chess.piece_name(piece.piece_type)} on {chess.square_name(square)}"


def material_balance(board: chess.Board, color: chess.Color) -> int:
    score = 0
    for piece in board.piece_map().values():
        score += PIECE_VALUE[piece.piece_type] * (1 if piece.color == color else -1)
    return score


def attacking_material(board: chess.Board, color: chess.Color) -> int:
    """Value of the side's pieces other than king and pawns."""
    return sum(
        PIECE_VALUE[p.piece_type] for p in board.piece_map().values()
        if p.color == color and p.piece_type not in (chess.KING, chess.PAWN)
    )


def is_underprotected(board: chess.Board, square: chess.Square) -> bool:
    """True if the piece can be taken for free, or by something cheaper than itself."""
    piece = board.piece_at(square)
    if piece is None or piece.piece_type == chess.KING:
        return False
    attackers = board.attackers(not piece.color, square)
    if not attackers:
        return False
    if not board.attackers(piece.color, square):
        return True
    cheapest = min(_ATTACKER_VALUE[board.piece_type_at(a)] for a in attackers)
    return cheapest < PIECE_VALUE[piece.piece_type]


def underprotected(board: chess.Board, color: chess.Color) -> set[chess.Square]:
    return {sq for sq in chess.SquareSet(board.occupied_co[color]) if is_underprotected(board, sq)}


def guarded_by(board: chess.Board, square: chess.Square) -> set[chess.Square]:
    """Squares of friendly pieces that the piece on `square` protects."""
    color = board.color_at(square)
    if color is None:
        return set()
    return {sq for sq in board.attacks(square) if board.color_at(sq) == color}


def king_zone_pressure(board: chess.Board, color: chess.Color) -> int:
    king = board.king(color)
    if king is None:
        return 0
    zone = chess.SquareSet(chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king])
    return sum(1 for sq in zone if board.is_attacked_by(not color, sq))


def pawn_weaknesses(board: chess.Board, color: chess.Color) -> dict[str, set[chess.Square]]:
    pawns = board.pieces(chess.PAWN, color)
    enemy = board.pieces(chess.PAWN, not color)
    files = [chess.square_file(sq) for sq in pawns]

    def passed(sq: chess.Square) -> bool:
        file, rank = chess.square_file(sq), chess.square_rank(sq)
        for e in enemy:
            ahead = chess.square_rank(e) > rank if color == chess.WHITE else chess.square_rank(e) < rank
            if abs(chess.square_file(e) - file) <= 1 and ahead:
                return False
        return True

    return {
        "doubled": {sq for sq in pawns if files.count(chess.square_file(sq)) > 1},
        "isolated": {sq for sq in pawns if not {chess.square_file(sq) - 1, chess.square_file(sq) + 1} & set(files)},
        "passed": {sq for sq in pawns if passed(sq)},
    }


def piece_list(board: chess.Board, color: chess.Color) -> str:
    parts = []
    for piece_type in _PIECE_ORDER:
        squares = sorted(board.pieces(piece_type, color))
        if squares:
            plural = "s" if len(squares) > 1 else ""
            parts.append(f"{chess.piece_name(piece_type)}{plural} " + " ".join(chess.square_name(s) for s in squares))
    return "; ".join(parts)


def _piece_tokens(board: chess.Board) -> set[str]:
    """'Nf3'-style names for every piece, so an explanation may say "your Nf3" without inventing a move."""
    return {
        f"{piece.symbol().upper()}{chess.square_name(sq)}"
        for sq, piece in board.piece_map().items()
        if piece.piece_type != chess.PAWN
    }


@dataclass(frozen=True)
class PlayedLine:
    text: str
    sans: tuple[str, ...]
    end: chess.Board
    tokens: frozenset[str]


def play_line(board: chess.Board, moves: Iterable[chess.Move], max_plies: int = LINE_PLIES) -> PlayedLine:
    b = board.copy()
    taken: list[chess.Move] = []
    sans: list[str] = []
    tokens = set(_piece_tokens(b))
    last_forcing = False
    for move in moves:
        if len(taken) >= max_plies + 4 or (len(taken) >= max_plies and not last_forcing):
            break
        if not b.is_legal(move):
            break
        last_forcing = b.is_capture(move) or b.gives_check(move)
        sans.append(b.san(move))
        b.push(move)
        taken.append(move)
        tokens |= _piece_tokens(b)
    text = board.variation_san(taken) if taken else ""
    return PlayedLine(text, tuple(sans), b, frozenset(tokens))


def eval_text(cp: int, mate: int | None) -> str:
    if mate is not None:
        return f"you mate in {mate}" if mate > 0 else f"opponent mates in {-mate}"
    return f"{cp / 100:+.1f}"


def _clock(seconds: float) -> str:
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}:{secs:02d}"


@dataclass
class CriticalMoment:
    ply: int
    label: str
    move_label: str
    played_san: str
    best_san: str
    fen_before: str
    played: chess.Move
    best: chess.Move
    win_before: float
    win_after: float
    eval_before: str
    eval_after: str
    best_line: str
    refutation_line: str
    alternatives: list[str]
    my_pieces: str
    their_pieces: str
    facts: list[str]
    clock_after: float | None = None
    time_spent: float | None = None
    allowed_moves: set[str] = field(default_factory=set)


def _facts(
    rec: PlyRecord,
    pov: chess.Color,
    played_san: str,
    best_san: str,
    best: chess.Move,
    best_line: PlayedLine,
    refutation: PlayedLine,
) -> list[str]:
    board, move = rec.board_before, rec.move
    me, opp = pov, not pov
    after = board.copy()
    after.push(move)
    best_after = board.copy()
    best_after.push(best)
    facts: list[str] = []
    mentioned: set[chess.Square] = set()

    if rec.after.mate is not None and rec.after.mate < 0:
        facts.append(f"After {played_san}, your opponent has a forced mate in {-rec.after.mate}.")
    if rec.before.mate is not None and rec.before.mate > 0 and (rec.after.mate is None or rec.after.mate <= 0):
        facts.append(f"Before this move you had a forced mate in {rec.before.mate}, starting with {best_san}.")

    # What the moved piece stopped protecting: the usual reason a quiet-looking move is bad.
    mover = board.piece_at(move.from_square)
    still_guarding = guarded_by(after, move.to_square)
    for sq in sorted(guarded_by(board, move.from_square) - still_guarding):
        if after.color_at(sq) == me and after.is_attacked_by(opp, sq):
            attacked, defended = len(after.attackers(opp, sq)), len(after.attackers(me, sq))
            facts.append(
                f"Your {chess.piece_name(mover.piece_type)} on {chess.square_name(move.from_square)} was protecting "
                f"your {describe(after, sq)}. After {played_san} it no longer does: that piece is attacked "
                f"{attacked} time(s) and defended {defended} time(s)."
            )
            mentioned.add(sq)

    loose_before, loose_after = underprotected(board, me), underprotected(after, me)
    for sq in sorted(loose_after - loose_before - mentioned):
        attackers = ", ".join(describe(after, a) for a in after.attackers(opp, sq))
        facts.append(f"After {played_san}, your {describe(after, sq)} can be won: it is attacked by the {attackers}.")
    # The moved piece leaves its old square, so it is never "still" loose there.
    for sq in sorted((loose_before & loose_after) - {move.from_square}):
        facts.append(f"Your {describe(after, sq)} was already under-protected, and {played_san} did not deal with that.")

    if board.is_capture(best):
        target = best.to_square if not board.is_en_passant(best) else chess.square(
            chess.square_file(best.to_square), chess.square_rank(best.from_square)
        )
        loose = " (it was under-protected)" if is_underprotected(board, target) else ""
        facts.append(f"The better move {best_san} captures the {describe(board, target)}{loose}.")
    if board.gives_check(best):
        facts.append(f"{best_san} gives check.")
    if best.from_square in loose_before and not is_underprotected(best_after, best.to_square):
        facts.append(f"The better move {best_san} moves your under-protected {describe(board, best.from_square)} to safety.")
    rescued = loose_before - underprotected(best_after, me) - {best.from_square}
    if rescued:
        names = ", ".join(describe(board, sq) for sq in sorted(rescued))
        facts.append(f"After {best_san}, your {names} is no longer under-protected.")
    if best_after.piece_at(best.to_square):
        targets = [
            sq for sq in best_after.attacks(best.to_square)
            if best_after.color_at(sq) == opp
            and (best_after.piece_type_at(sq) == chess.KING or PIECE_VALUE[best_after.piece_type_at(sq)] >= 3)
        ]
        if len(targets) >= 2:
            names = " and ".join(describe(best_after, sq) for sq in targets)
            facts.append(f"After {best_san}, that piece attacks the opponent's {names} at the same time.")

    if refutation.sans:
        reply = rec.after.lines[0].moves[0]
        after_reply = after.copy()
        after_reply.push(reply)
        what = []
        if after.is_capture(reply) and after.piece_at(reply.to_square):
            what.append(f"captures your {describe(after, reply.to_square)}")
        if after.gives_check(reply):
            what.append("gives check")
        targets = [
            sq for sq in after_reply.attacks(reply.to_square)
            if after_reply.color_at(sq) == me
            and (after_reply.piece_type_at(sq) == chess.KING or PIECE_VALUE[after_reply.piece_type_at(sq)] >= 3)
        ]
        if len(targets) >= 2:
            names = " and ".join(describe(after_reply, sq) for sq in targets)
            what.append(f"attacks your {names} at the same time (a double attack)")
        detail = f", which {' and '.join(what)}" if what else ""
        facts.append(f"Your opponent's best reply is {refutation.sans[0]}{detail}.")
        # A quiet move can be bad because the piece was standing in the way of an enemy line.
        for sq in after_reply.attacks(reply.to_square):
            if after_reply.color_at(sq) == me and chess.between(reply.to_square, sq) & chess.BB_SQUARES[move.from_square]:
                facts.append(
                    f"Your {chess.piece_name(mover.piece_type)} on {chess.square_name(move.from_square)} was blocking "
                    f"that line: after it moved, {refutation.sans[0]} reaches your {describe(after_reply, sq)} "
                    f"through {chess.square_name(move.from_square)}."
                )

    now = material_balance(board, me)
    after_refutation = material_balance(refutation.end, me)
    after_best = material_balance(best_line.end, me)
    if len({now, after_refutation, after_best}) > 1:
        facts.append(
            "Material from your side, in pawns (pawn=1, knight/bishop=3, rook=5, queen=9): "
            f"now {now:+d}; at the end of the engine line after your move {after_refutation:+d}; "
            f"at the end of the line after {best_san} {after_best:+d}."
        )

    # King shelter only matters while the opponent has pieces to attack with; in an endgame the king should be active.
    pressure_before, pressure_after = king_zone_pressure(board, me), king_zone_pressure(after, me)
    king_can_be_attacked = attacking_material(board, opp) >= KING_ATTACK_MATERIAL
    if king_can_be_attacked and pressure_after - pressure_before >= 2:
        facts.append(
            f"Squares around your king attacked by the opponent went from {pressure_before} to {pressure_after}."
        )
    king = board.king(me)
    if king_can_be_attacked and mover.piece_type == chess.PAWN and king is not None:
        near_file = abs(chess.square_file(move.from_square) - chess.square_file(king)) <= 1
        near_rank = abs(chess.square_rank(move.from_square) - chess.square_rank(king)) <= 2
        if near_file and near_rank:
            facts.append(f"{played_san} moves one of the pawns sheltering your king.")

    mine_before, mine_after = pawn_weaknesses(board, me), pawn_weaknesses(after, me)
    for kind in ("doubled", "isolated"):
        new = mine_after[kind] - mine_before[kind]
        if len(mine_after[kind]) > len(mine_before[kind]) and new:
            facts.append(f"{played_san} leaves you with {kind} pawns ({', '.join(chess.square_name(s) for s in sorted(new))}).")
    theirs_before, theirs_after = pawn_weaknesses(board, opp), pawn_weaknesses(after, opp)
    new_passed = theirs_after["passed"] - theirs_before["passed"]
    if new_passed:
        facts.append(f"{played_san} gives your opponent a passed pawn on {', '.join(chess.square_name(s) for s in sorted(new_passed))}.")

    # Where the two engine lines end up for passed pawns: often the whole story in an endgame.
    def passed_at(end: chess.Board, color: chess.Color) -> str:
        squares = sorted(pawn_weaknesses(end, color)["passed"])
        return ", ".join(chess.square_name(s) for s in squares) or "none"

    if refutation.sans and best_line.sans:
        theirs_refuted, theirs_best = passed_at(refutation.end, opp), passed_at(best_line.end, opp)
        mine_refuted, mine_best = passed_at(refutation.end, me), passed_at(best_line.end, me)
        if theirs_refuted != theirs_best:
            facts.append(
                f"Opponent's passed pawns at the end of the engine line after your move: {theirs_refuted}; "
                f"after the line with {best_san}: {theirs_best}."
            )
        if mine_refuted != mine_best:
            facts.append(
                f"Your passed pawns at the end of the engine line after your move: {mine_refuted}; "
                f"after the line with {best_san}: {mine_best}."
            )

    if rec.time_spent is not None and rec.clock_after is not None:
        facts.append(f"You spent {rec.time_spent:.0f}s on this move and had {_clock(rec.clock_after)} left.")
    return facts


def build_moment(rec: PlyRecord, pov: chess.Color, label: str) -> CriticalMoment:
    board, move = rec.board_before, rec.move
    played_san = board.san(move)
    after = board.copy()
    after.push(move)

    best_moves = rec.before.lines[0].moves if rec.before.lines else (move,)
    best = best_moves[0]
    best_san = board.san(best)
    best_line = play_line(board, best_moves)
    refutation = play_line(after, rec.after.lines[0].moves if rec.after.lines else ())

    alternatives: list[str] = []
    allowed = {played_san, best_san, *best_line.sans, *refutation.sans, *best_line.tokens, *refutation.tokens}
    for line in rec.before.lines[1:]:
        if not line.moves or line.moves[0] == move:
            continue
        alt = play_line(board, line.moves, max_plies=4)
        allowed |= set(alt.sans) | alt.tokens
        if rec.before.expectation - line.expectation <= ALSO_GOOD:
            note = "about as good as the best move"
        else:
            note = f"your winning chance {line.expectation * 100:.0f}%"
        alternatives.append(f"{alt.text} ({note})")

    return CriticalMoment(
        ply=rec.ply,
        label=label,
        move_label=f"{board.fullmove_number}{'.' if board.turn == chess.WHITE else '...'}",
        played_san=played_san,
        best_san=best_san,
        fen_before=board.fen(),
        played=move,
        best=best,
        win_before=rec.before.expectation * 100,
        win_after=rec.after.expectation * 100,
        eval_before=eval_text(rec.before.cp, rec.before.mate),
        eval_after=eval_text(rec.after.cp, rec.after.mate),
        best_line=best_line.text,
        refutation_line=refutation.text,
        alternatives=alternatives,
        my_pieces=piece_list(board, pov),
        their_pieces=piece_list(board, not pov),
        facts=_facts(rec, pov, played_san, best_san, best, best_line, refutation),
        clock_after=rec.clock_after,
        time_spent=rec.time_spent,
        allowed_moves={token.rstrip("+#") for token in allowed},
    )


def select_moments(records: list[PlyRecord], pov: chess.Color, limit: int) -> list[CriticalMoment]:
    """The player's `limit` costliest moves (by drop in expected score), in game order."""
    scored = []
    for rec in records:
        if rec.color != pov or not rec.before.lines or rec.move == rec.before.lines[0].moves[0]:
            continue
        drop = rec.before.expectation - rec.after.expectation
        label = classify(drop)
        if label:
            scored.append((drop, rec, label))
    worst = sorted(scored, key=lambda item: item[0], reverse=True)[:limit]
    return [build_moment(rec, pov, label) for _, rec, label in sorted(worst, key=lambda item: item[1].ply)]


def count_labels(records: list[PlyRecord], pov: chess.Color) -> dict[str, int]:
    counts = {"inaccuracy": 0, "mistake": 0, "blunder": 0}
    for rec in records:
        if rec.color != pov or not rec.before.lines or rec.move == rec.before.lines[0].moves[0]:
            continue
        label = classify(rec.before.expectation - rec.after.expectation)
        if label:
            counts[label] += 1
    return counts
