"""Turn engine output into checkable facts about one move.

The language model only explains; it never calculates. Everything it is told about a position comes from
here or from Stockfish, so each claim in an explanation can be traced back to the board.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Iterable

import chess

from .engine import PlyRecord

PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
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
# What can be going on in a reviewed move. Computed from the board like the facts, so games can be compared.
THEMES = (
    "allowed_mate", "missed_mate", "dropped_defender", "loose_piece", "missed_capture", "allowed_double_attack",
    "missed_double_attack", "opened_line", "weakened_king", "weakened_pawns",
)
# Knights, bishops, rooks and queens left on the whole board (16 at the start).
ENDGAME_PIECES = 6
OPENING_MOVES = 10
PHASES = ("opening", "middlegame", "endgame")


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


def phase(board: chess.Board) -> str:
    """Rough stage of the game: an endgame once few pieces are left, otherwise the first ten moves are the opening."""
    pieces = chess.popcount(board.occupied & ~board.pawns & ~board.kings)
    if pieces <= ENDGAME_PIECES:
        return "endgame"
    return "opening" if board.fullmove_number <= OPENING_MOVES else "middlegame"


def _able_to_reach(board: chess.Board, color: chess.Color, square: chess.Square) -> list[chess.Square]:
    """The side's pieces that attack or guard the square, without those pinned to their king by another line."""
    return [sq for sq in board.attackers(color, square) if square in board.pin(color, sq)]


def _wins_something(board: chess.Board, attacker: chess.Square, square: chess.Square) -> bool:
    """Whether taking with this piece gains material, looking no further than the first recapture.

    The capture is played out, because it can change who guards the square: a guard pinned by the attacker itself is
    free again afterwards, and a rook behind the attacker suddenly sees the square. The guards are not looked up among
    the legal moves: if the player is in check at the moment, those leave out guards that are there all the same.
    """
    color, kind = board.color_at(attacker), board.piece_type_at(attacker)
    if kind != chess.KING and PIECE_VALUE[kind] < PIECE_VALUE[board.piece_type_at(square)]:
        return True
    after = board.copy(stack=False)
    after.turn = color
    after.push(chess.Move(attacker, square))
    if kind == chess.KING:  # it may not even step onto a guarded square
        return not after.is_attacked_by(not color, square)
    guards = _able_to_reach(after, not color, square)
    if after.is_attacked_by(color, square):  # nor may the other king
        guards = [sq for sq in guards if after.piece_type_at(sq) != chess.KING]
    return not guards


def is_underprotected(board: chess.Board, square: chess.Square) -> bool:
    """True if the piece can be taken for free, or by something cheaper than itself."""
    piece = board.piece_at(square)
    if piece is None or piece.piece_type == chess.KING:
        return False
    return any(_wins_something(board, sq, square) for sq in _able_to_reach(board, not piece.color, square))


def underprotected(board: chess.Board, color: chess.Color) -> set[chess.Square]:
    return {sq for sq in chess.SquareSet(board.occupied_co[color]) if is_underprotected(board, sq)}


def takeable_now(board: chess.Board) -> set[chess.Square]:
    """Under-protected pieces that the side to move can take with a legal move, so not while it has to answer a check."""
    targets = {move.to_square for move in board.legal_moves}
    return underprotected(board, not board.turn) & targets


def _captured_square(board: chess.Board, move: chess.Move) -> chess.Square | None:
    if not board.is_capture(move):
        return None
    if board.is_en_passant(move):
        return chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
    return move.to_square


def _big_targets(board: chess.Board, square: chess.Square) -> list[chess.Square]:
    """Enemy king and pieces, not pawns, that the piece on `square` attacks."""
    color = board.color_at(square)
    return [
        sq for sq in board.attacks(square)
        if board.color_at(sq) == (not color)
        and (board.piece_type_at(sq) == chess.KING or PIECE_VALUE[board.piece_type_at(sq)] >= 3)
    ]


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
    themes: list[str]
    clock_after: float | None = None
    time_spent: float | None = None
    allowed_moves: set[str] = field(default_factory=set)

    def to_dict(self) -> dict:
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        return data | {"played": self.played.uci(), "best": self.best.uci(), "allowed_moves": sorted(self.allowed_moves)}

    @classmethod
    def from_dict(cls, data: dict) -> CriticalMoment:
        return cls(**data | {
            "played": chess.Move.from_uci(data["played"]),
            "best": chess.Move.from_uci(data["best"]),
            "allowed_moves": set(data["allowed_moves"]),
        })


@dataclass(frozen=True)
class PlayedMove:
    """One of the player's own moves, good or bad, so mistakes can be counted against all moves played."""

    ply: int
    win_before: float
    win_after: float
    label: str | None
    phase: str
    clock_after: float | None


def _facts(
    rec: PlyRecord,
    pov: chess.Color,
    played_san: str,
    best_san: str,
    best: chess.Move,
    best_line: PlayedLine,
    refutation: PlayedLine,
) -> tuple[list[str], list[str]]:
    """What can be said about the move, in words and as `THEMES`."""
    board, move = rec.board_before, rec.move
    me, opp = pov, not pov
    after = board.copy()
    after.push(move)
    best_after = board.copy()
    best_after.push(best)
    facts: list[str] = []
    themes: set[str] = set()
    mentioned: set[chess.Square] = set()

    if rec.after.mate is not None and rec.after.mate < 0:
        facts.append(f"After {played_san}, your opponent has a forced mate in {-rec.after.mate}.")
        if rec.before.mate is None or rec.before.mate > 0:  # otherwise the mate was there already
            themes.add("allowed_mate")
    if rec.before.mate is not None and rec.before.mate > 0 and (rec.after.mate is None or rec.after.mate <= 0):
        facts.append(f"Before this move you had a forced mate in {rec.before.mate}, starting with {best_san}.")
        themes.add("missed_mate")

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
            themes.add("dropped_defender")

    loose_before, loose_after = underprotected(board, me), takeable_now(after)
    taken = _captured_square(board, move)
    if taken is not None and PIECE_VALUE[board.piece_type_at(taken)] >= PIECE_VALUE[mover.piece_type]:
        loose_after.discard(move.to_square)  # taking back would only complete a fair trade
    if loose_after:
        themes.add("loose_piece")
    for sq in sorted(loose_after - loose_before - mentioned):
        attackers = ", ".join(describe(after, a) for a in _able_to_reach(after, opp, sq))
        facts.append(f"After {played_san}, your {describe(after, sq)} can be won: it is attacked by the {attackers}.")
    # The moved piece leaves its old square, so it is never "still" loose there.
    for sq in sorted((loose_before & loose_after) - {move.from_square}):
        facts.append(f"Your {describe(after, sq)} was already under-protected, and {played_san} did not deal with that.")

    target = _captured_square(board, best)
    if target is not None:
        loose = ""
        if is_underprotected(board, target):
            loose = " (it was under-protected)"
            if _captured_square(board, move) != target:  # otherwise it was taken, only with the wrong piece
                themes.add("missed_capture")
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
        targets = _big_targets(best_after, best.to_square)
        if len(targets) >= 2:
            names = " and ".join(describe(best_after, sq) for sq in targets)
            facts.append(f"After {best_san}, that piece attacks the opponent's {names} at the same time.")
            if len(_big_targets(after, move.to_square)) < 2:
                themes.add("missed_double_attack")

    if refutation.sans:
        reply = rec.after.lines[0].moves[0]
        after_reply = after.copy()
        after_reply.push(reply)
        what = []
        if after.is_capture(reply) and after.piece_at(reply.to_square):
            what.append(f"captures your {describe(after, reply.to_square)}")
        if after.gives_check(reply):
            what.append("gives check")
        targets = _big_targets(after_reply, reply.to_square)
        if len(targets) >= 2:
            names = " and ".join(describe(after_reply, sq) for sq in targets)
            what.append(f"attacks your {names} at the same time (a double attack)")
            themes.add("allowed_double_attack")
        detail = f", which {' and '.join(what)}" if what else ""
        facts.append(f"Your opponent's best reply is {refutation.sans[0]}{detail}.")
        # A quiet move can be bad because the piece was standing in the way of an enemy line. If the reply takes the piece
        # that moved, looking back to where it came from only matters if that wins more, or gives check.
        in_a_trade = reply.to_square == move.to_square
        taker = PIECE_VALUE[after_reply.piece_type_at(reply.to_square)]
        can_take_back = any(
            PIECE_VALUE[after_reply.piece_type_at(m.from_square)] <= taker or _wins_something(after_reply, m.from_square, m.to_square)
            for m in after_reply.generate_legal_moves(to_mask=chess.BB_SQUARES[reply.to_square])
        )
        for sq in after_reply.attacks(reply.to_square):
            if sq == move.to_square:
                continue  # the moved piece itself, further along the same line
            if in_a_trade and sq != after_reply.king(me) and (can_take_back or not is_underprotected(after_reply, sq)):
                continue
            if after_reply.color_at(sq) == me and chess.between(reply.to_square, sq) & chess.BB_SQUARES[move.from_square]:
                facts.append(
                    f"Your {chess.piece_name(mover.piece_type)} on {chess.square_name(move.from_square)} was blocking "
                    f"that line: after it moved, {refutation.sans[0]} reaches your {describe(after_reply, sq)} "
                    f"through {chess.square_name(move.from_square)}."
                )
                themes.add("opened_line")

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
        themes.add("weakened_king")
    king = board.king(me)
    # On the d- or e-file the king is usually still at home, and moving the centre pawns is what everybody does.
    sheltered = king is not None and chess.square_file(king) not in (3, 4)
    if king_can_be_attacked and mover.piece_type == chess.PAWN and sheltered:
        near_file = abs(chess.square_file(move.from_square) - chess.square_file(king)) <= 1
        near_rank = abs(chess.square_rank(move.from_square) - chess.square_rank(king)) <= 2
        if near_file and near_rank:
            facts.append(f"{played_san} moves one of the pawns sheltering your king.")
            themes.add("weakened_king")

    mine_before, mine_after = pawn_weaknesses(board, me), pawn_weaknesses(after, me)
    for kind in ("doubled", "isolated"):
        new = mine_after[kind] - mine_before[kind]
        if len(mine_after[kind]) > len(mine_before[kind]) and new:
            facts.append(f"{played_san} leaves you with {kind} pawns ({', '.join(chess.square_name(s) for s in sorted(new))}).")
            themes.add("weakened_pawns")
    theirs_before, theirs_after = pawn_weaknesses(board, opp), pawn_weaknesses(after, opp)
    new_passed = theirs_after["passed"] - theirs_before["passed"]
    if new_passed:
        facts.append(f"{played_san} gives your opponent a passed pawn on {', '.join(chess.square_name(s) for s in sorted(new_passed))}.")
        themes.add("weakened_pawns")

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
    return facts, [theme for theme in THEMES if theme in themes]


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

    facts, themes = _facts(rec, pov, played_san, best_san, best, best_line, refutation)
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
        facts=facts,
        themes=themes,
        clock_after=rec.clock_after,
        time_spent=rec.time_spent,
        allowed_moves={token.rstrip("+#") for token in allowed},
    )


def _label(rec: PlyRecord) -> str | None:
    if not rec.before.lines or rec.move == rec.before.lines[0].moves[0]:
        return None
    return classify(rec.before.expectation - rec.after.expectation)


def select_moments(records: list[PlyRecord], pov: chess.Color, limit: int) -> list[CriticalMoment]:
    """The player's `limit` costliest moves (by drop in expected score), in game order."""
    scored = [
        (rec.before.expectation - rec.after.expectation, rec, label)
        for rec in records if rec.color == pov and (label := _label(rec))
    ]
    worst = sorted(scored, key=lambda item: item[0], reverse=True)[:limit]
    return [build_moment(rec, pov, label) for _, rec, label in sorted(worst, key=lambda item: item[1].ply)]


def played_moves(records: list[PlyRecord], pov: chess.Color) -> list[PlayedMove]:
    return [
        PlayedMove(rec.ply, rec.before.expectation * 100, rec.after.expectation * 100, _label(rec),
                   phase(rec.board_before), rec.clock_after)
        for rec in records if rec.color == pov
    ]


def count_labels(moves: list[PlayedMove]) -> dict[str, int]:
    labels = [move.label for move in moves]
    return {label: labels.count(label) for label in PLURALS}
