"""Ask a language model to turn verified engine facts into plain-English explanations."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from . import models
from .facts import CriticalMoment
from .models import DEFAULT_MODEL, ExplainError, UnusableAnswer

log = logging.getLogger(__name__)

# Piece moves, captures and castling. Plain pawn pushes ("e4") are left out because they read the same as square names.
SAN_RE = re.compile(
    r"(?<![A-Za-z0-9])(O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[QRBN])?)(?![A-Za-z0-9])"
)

SYSTEM_PROMPT = """\
You are a chess coach reviewing one of your student's online games. The student is a club player who wants to \
understand why their moves were wrong, not just which move the engine preferred.

For each critical moment you get verified data: the position, the list of pieces, the move the student played, \
the engine's best move and lines, how the student's winning chances changed, and facts computed by a chess library.

How to explain:
- Lead with the concrete reason the played move is worse: what it allowed, what it stopped protecting, what it \
walked into, or what it missed. Tie it to the opponent's best reply when that reply is the point.
- If the played move looks harmless (a quiet move), say exactly what it changed: which piece lost a defender, \
which square or line opened, what the opponent can now do that they could not do before.
- Then explain the idea behind the better move in plain words: the plan or the threat, not just the move.
- Finish with one short lesson the student can reuse in other games, such as a habit or a question to ask \
themselves before moving.
- Mention the clock only if the facts show little time left or a very fast move.
- Speak to the student as "you". No engine jargon such as centipawns or "+1.3"; winning chances in percent are fine.
- Aim for 60 to 120 words per moment.

Accuracy rules, which matter more than style:
- The engine lines and the listed facts are the ground truth. Do not calculate your own variations.
- Only mention moves that appear in the lines given for that moment. Write moves in standard algebraic notation \
(Nxe5, O-O, exd5).
- Describe pieces by name and square ("your knight on f3"), and check the piece list before saying where a piece is.
- If the data does not show why a move is bad, describe what the engine line shows instead of inventing a reason.

After the moments, write a summary of two to four sentences about the patterns across this game."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "moments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ply": {"type": "integer"},
                    "headline": {"type": "string"},
                    "why_played_move_is_worse": {"type": "string"},
                    "idea_behind_better_move": {"type": "string"},
                    "lesson": {"type": "string"},
                },
                "required": ["ply", "headline", "why_played_move_is_worse", "idea_behind_better_move", "lesson"],
                "additionalProperties": False,
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["moments", "summary"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class GameContext:
    player: str
    color: str
    rating: int | None
    opponent: str
    opponent_rating: int | None
    time_control: str
    result: str


@dataclass
class Explanation:
    ply: int
    headline: str
    why: str
    idea: str
    lesson: str
    unverified_moves: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join((self.headline, self.why, self.idea, self.lesson))


@dataclass
class Review:
    model: str
    plies: list[int]
    summary: str
    explanations: dict[int, Explanation]
    input_tokens: int = 0
    output_tokens: int = 0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["explanations"] = [asdict(e) for e in self.explanations.values()]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Review:
        explanations = {e["ply"]: Explanation(**e) for e in data.get("explanations", [])}
        return cls(
            model=data["model"],
            plies=list(data["plies"]),
            summary=data.get("summary", ""),
            explanations=explanations,
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
        )


def unknown_moves(text: str, allowed: set[str]) -> list[str]:
    """Moves named in `text` that do not appear in the engine lines (or as a piece on the board)."""
    return sorted({token for token in SAN_RE.findall(text) if token not in allowed})


def build_prompt(moments: list[CriticalMoment], ctx: GameContext) -> str:
    rating = f", rated {ctx.rating}" if ctx.rating else ""
    opponent_rating = f", rated {ctx.opponent_rating}" if ctx.opponent_rating else ""
    parts = [
        # No usernames: the model does not need them, and free-tier prompts may be used by the provider.
        f"Game: the student (playing {ctx.color}{rating}) against an opponent{opponent_rating}. "
        f"Time control: {ctx.time_control}. Result for the student: {ctx.result}.",
        f"There are {len(moments)} critical moments. Return exactly one entry per moment, using its ply number.",
    ]
    for i, m in enumerate(moments, 1):
        lines = [
            f"## Moment {i} (ply {m.ply}): the student played {m.move_label}{m.played_san}, a {m.label}",
            f"Position before the move (FEN): {m.fen_before}",
            f"Student's pieces ({ctx.color}): {m.my_pieces}",
            f"Opponent's pieces: {m.their_pieces}",
            f"Student's winning chance: {m.win_before:.0f}% before the move, {m.win_after:.0f}% after it.",
            f"Engine's best move: {m.best_san}. Engine line: {m.best_line}",
        ]
        if m.alternatives:
            lines.append("Other engine candidates: " + "; ".join(m.alternatives))
        lines.append(f"Engine line after the student's move: {m.refutation_line or '(game over)'}")
        lines.append("Facts computed by a chess library:")
        lines.extend(f"- {fact}" for fact in m.facts or ["(none beyond the engine lines)"])
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _call(model: str, prompt: str, effort: str, client: Any = None) -> tuple[dict, int, int]:
    answer = models.ask(model, system=SYSTEM_PROMPT, prompt=prompt, schema=OUTPUT_SCHEMA, effort=effort, client=client)
    return _parse(answer.text, model), answer.input_tokens, answer.output_tokens


def _parse(text: str, model: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, RecursionError) as e:
        raise UnusableAnswer(f"{model} returned malformed JSON.") from e


def _clean(text: str) -> str:
    # JSON can hold half of a surrogate pair, which cannot be written to a file or an email.
    return text.encode("utf-8", "replace").decode("utf-8").strip()


TEXT_FIELDS = ("headline", "why_played_move_is_worse", "idea_behind_better_move", "lesson")


def _to_review(data: Any, model: str, moments: list[CriticalMoment], tokens_in: int, tokens_out: int) -> Review:
    """Keep every complete entry that matches a requested moment; say so in the log when some are missing."""
    if not isinstance(data, dict):
        raise UnusableAnswer(f"{model} returned JSON in the wrong shape.")
    by_ply = {m.ply: m for m in moments}
    items = data.get("moments")
    explanations: dict[int, Explanation] = {}
    for item in items if isinstance(items, list) else []:
        ply = item.get("ply") if isinstance(item, dict) else None
        moment = by_ply.get(ply) if isinstance(ply, (int, float)) else None
        if moment is None:
            continue
        texts = [item.get(name) for name in TEXT_FIELDS]
        if not all(isinstance(text, str) for text in texts) or not texts[1].strip():
            continue
        explanation = Explanation(moment.ply, *(_clean(text) for text in texts))
        explanation.unverified_moves = unknown_moves(explanation.text, moment.allowed_moves)
        explanations[moment.ply] = explanation
    if not explanations:
        raise UnusableAnswer(f"{model} returned no usable explanations.")
    missing = [f"{m.move_label}{m.played_san}" for m in moments if m.ply not in explanations]
    if missing:
        log.warning("%s left out %s; the page shows engine facts there instead", model, ", ".join(missing))
    summary = data.get("summary")
    summary = _clean(summary) if isinstance(summary, str) else ""
    return Review(model, [m.ply for m in moments], summary, explanations, tokens_in, tokens_out)


def _problems(review: Review) -> list[str]:
    return sorted({move for e in review.explanations.values() for move in e.unverified_moves})


def explain_moments(
    moments: list[CriticalMoment],
    ctx: GameContext,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = "high",
    client: Any = None,
) -> Review:
    """One model call for the whole game. Retries once if an explanation names moves outside the engine lines."""
    if not moments:
        return Review(model, [], "No significant mistakes in this game.", {})
    prompt = build_prompt(moments, ctx)
    data, tokens_in, tokens_out = _call(model, prompt, effort, client)
    review = _to_review(data, model, moments, tokens_in, tokens_out)

    bad = _problems(review)
    if bad:
        log.warning("Explanation mentioned moves outside the engine lines (%s); asking once more", ", ".join(bad))
        note = (
            f"\n\nA previous draft mentioned moves that are not in the lines provided ({', '.join(bad)}). "
            "Only use moves from each moment's own lines."
        )
        try:
            data, more_in, more_out = _call(model, prompt + note, effort, client)
            retry = _to_review(data, model, moments, tokens_in + more_in, tokens_out + more_out)
        except ExplainError as e:
            # The first answer is paid for and usable, so keep it; the page flags the moves in question.
            log.warning("The second attempt failed (%s); keeping the first answer", e)
        else:
            if len(_problems(retry)) <= len(bad) and len(retry.explanations) >= len(review.explanations):
                review = retry
            else:
                review.input_tokens, review.output_tokens = retry.input_tokens, retry.output_tokens

    log.info("%s", models.usage_note(model, review.input_tokens, review.output_tokens))
    return review
